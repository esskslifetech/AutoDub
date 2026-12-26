"""LipLock (M8): per-utterance mouth visibility and perceptual sync tolerances.

MediaPipe FaceLandmarker at 10 fps -> mouth openness velocity -> lip_visibility.
Tolerances: on-screen +/-40 ms, off-screen +/-120 ms, voiceover +/-250 ms.
When the face model is unavailable the visibility is a clearly-labelled default,
never a fabricated measurement.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from autodub.core.config import AutoDubConfig
from autodub.core.contracts import DubProject
from autodub.models.onnx_models import models_dir

_LOG = logging.getLogger(__name__)

FACE_MODEL = ("face_landmarker", "face_landmarker.task")
SAMPLE_FPS = 10.0
ONSCREEN_TOL_MS = 40.0
OFFSCREEN_TOL_MS = 120.0
VOICEOVER_TOL_MS = 250.0


SYNC_MODES = ("auto", "on_screen", "off_screen", "voiceover")


def tolerance_ms(
    visibility: float, is_voiceover: bool = False, mode: str = "auto"
) -> float:
    """Perceptual sync budget: earn tolerance where the eye cannot see.

    ``mode`` is the explicit override for material the face model cannot
    classify (for example a narration track): ``voiceover`` earns the full
    250 ms, ``on_screen`` forces 40 ms and ``off_screen`` forces 120 ms.
    ``auto`` uses measured mouth visibility and the optional per-utterance
    ``is_voiceover`` flag.
    """
    mode = str(mode or "auto").strip().lower()
    if mode not in SYNC_MODES:
        mode = "auto"
    if mode == "voiceover":
        return VOICEOVER_TOL_MS
    if mode == "on_screen":
        return ONSCREEN_TOL_MS
    if mode == "off_screen":
        return OFFSCREEN_TOL_MS
    if is_voiceover:
        return VOICEOVER_TOL_MS
    if visibility >= 0.5:
        return ONSCREEN_TOL_MS
    if visibility <= 0.1:
        return OFFSCREEN_TOL_MS
    # Linear interpolation between off-screen and on-screen budgets.
    t = (visibility - 0.1) / 0.4
    return OFFSCREEN_TOL_MS + t * (ONSCREEN_TOL_MS - OFFSCREEN_TOL_MS)


def _face_landmarker() -> Any | None:
    model = models_dir() / FACE_MODEL[0] / FACE_MODEL[1]
    if not model.is_file():
        return None
    try:
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision  # type: ignore[import-not-found]

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        return vision.FaceLandmarker.create_from_options(options)
    except Exception:
        _LOG.warning("MediaPipe FaceLandmarker unavailable", exc_info=True)
        return None


def _extract_frames(video_path: Path, out_dir: Path, fps: float = SAMPLE_FPS) -> list[Path]:
    if not shutil.which("ffmpeg"):
        return []
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", f"fps={fps},scale=320:-1", "-q:v", "4",
        str(out_dir / "frame_%05d.jpg"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if proc.returncode != 0:
        return []
    return sorted(out_dir.glob("frame_*.jpg"))


def _load_rgb(path: Path) -> np.ndarray | None:
    try:
        from PIL import Image  # type: ignore[import-not-found]

        return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    except Exception:
        try:
            import imageio.v3 as iio  # type: ignore[import-not-found]

            return np.asarray(iio.imread(path), dtype=np.uint8)[..., :3]
        except Exception:
            return None


def _mouth_openness(landmarks: list[Any]) -> float:
    """Inner-lip aperture normalized by mouth width (0 when no face)."""
    try:
        upper, lower = landmarks[13], landmarks[14]
        left, right = landmarks[61], landmarks[291]
        width = float(np.hypot(left.x - right.x, left.y - right.y)) + 1e-6
        aperture = float(np.hypot(upper.x - lower.x, upper.y - lower.y))
        return float(np.clip(aperture / width, 0.0, 1.0))
    except Exception:
        return 0.0


def measure_mouth_curve(video_path: str | Path, fps: float = SAMPLE_FPS) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (times_sec, mouth_openness) sampled at ``fps``; None if unmeasurable."""
    landmarker = _face_landmarker()
    video = Path(video_path)
    if landmarker is None or not video.exists():
        return None
    try:
        import mediapipe as mp  # type: ignore[import-not-found]
    except Exception:
        return None

    with tempfile.TemporaryDirectory(prefix="autodub-lip-") as tmp:
        frames = _extract_frames(video, Path(tmp), fps)
        if not frames:
            return None
        times: list[float] = []
        openness: list[float] = []
        for idx, frame_path in enumerate(frames):
            rgb = _load_rgb(frame_path)
            if rgb is None:
                continue
            try:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(idx * 1000.0 / fps))
                faces = result.face_landmarks or []
                openness.append(_mouth_openness(faces[0]) if faces else 0.0)
                times.append(idx / fps)
            except Exception:
                continue
        if not times:
            return None
        return np.asarray(times, dtype=np.float32), np.asarray(openness, dtype=np.float32)
    return None


def run_liplock(project: DubProject, config: AutoDubConfig, pool: Any = None) -> dict[str, Any]:
    """Populate Utterance.lip_visibility; return a QC summary with honest provenance.

    Face analysis is a heavy stage: when a StageProcessPool is given it runs in a
    one-worker subprocess so its model memory is released deterministically.
    """
    default_visibility = float(config.get("liplock", "default_visibility", 0.5))
    enabled = bool(config.get("liplock", "enabled", True))
    sync_mode = str(config.get("liplock", "sync_mode", "auto")).strip().lower()
    if sync_mode not in SYNC_MODES:
        sync_mode = "auto"
    curve = None
    if enabled and project.media.path:
        if pool is not None:
            try:
                curve = pool.run(measure_mouth_curve, project.media.path)
            except Exception:
                _LOG.warning("isolated LipLock failed; measuring in-process", exc_info=True)
                curve = measure_mouth_curve(project.media.path)
        else:
            curve = measure_mouth_curve(project.media.path)

    measured = False
    if curve is not None:
        times, openness = curve
        velocity = np.abs(np.diff(openness, prepend=openness[:1])) * SAMPLE_FPS
        for utt in project.utterances:
            s0, s1 = float(utt.start_sec), float(utt.end_sec)
            mask = (times >= s0) & (times <= s1)
            if not np.any(mask):
                utt.lip_visibility = 0.0
                continue
            local_open = float(np.mean(openness[mask]))
            local_motion = float(np.mean(velocity[mask]))
            # Speaking mouths are both open and moving; scale to 0..1.
            vis = np.clip(2.5 * local_open + 0.5 * local_motion, 0.0, 1.0)
            utt.lip_visibility = round(float(vis), 4)
        measured = True
    else:
        for utt in project.utterances:
            utt.lip_visibility = round(float(default_visibility), 4)

    return {
        "measured": measured,
        "method": "mediapipe-face-landmarker" if measured else "default",
        "default_visibility": default_visibility,
        "sync_mode": sync_mode,
        "utterances": {
            u.utt_id: {
                "lip_visibility": round(float(u.lip_visibility), 3),
                "tolerance_ms": round(
                    tolerance_ms(
                        float(u.lip_visibility), mode=sync_mode
                    ),
                    1,
                ),
            }
            for u in project.utterances
        },
    }
