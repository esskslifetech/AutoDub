"""Character voice conversion: turn neutral Hindi speech into the ACTUAL Walter / Saul / Jesse voices.

Each character is rendered by a retrieval-based voice-conversion model (RVC v2) that was trained on that
character's real speech from the show (generator + speaker embedding + retrieval index of the character's own
HuBERT/ContentVec frames).  The Hindi words/timing come from a neutral carrier; the *timbre* is entirely the
character's.  The pitch fed to the vocoder is the ORIGINAL VIDEO utterance's F0 trajectory, so register,
rise/fall and emphasis are the actor's, not the carrier's.
"""
from __future__ import annotations

import gc
import io
import os
import pickle
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RVC_DIR = Path(os.environ.get("AUTODUB_RVC_DIR", "/var/tmp/rvc_models"))
HF = "https://huggingface.co"

# speaker_id -> (character, model path, index-vector path)
CHARACTER_RVC = {
    "spk_00": {"name": "Walter White", "pth": "walter/walter-white.pth", "vecs": "walter_vecs.npy"},
    "spk_01": {"name": "Saul Goodman", "pth": "saul/saulgoodman_500e_12500s.pth", "vecs": "saul_vecs.npy"},
    "spk_02": {"name": "Jesse Pinkman", "pth": "jesse.pth", "vecs": "jesse_vecs.npy"},
}

_HUBERT = None
_VOICE_CACHE: dict[str, dict] = {}


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "autodub"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    tmp.rename(dst)


def ensure_assets() -> None:
    """Download + normalise the character voice models on first use (kept outside the workspace: ~400 MB)."""
    RVC_DIR.mkdir(parents=True, exist_ok=True)
    need_vecs = {k: RVC_DIR / v["vecs"] for k, v in CHARACTER_RVC.items()}

    if not (RVC_DIR / "walter/walter-white.pth").exists() or not (RVC_DIR / "walter_vecs.npy").exists():
        z = RVC_DIR / "walter.zip"
        _download(f"{HF}/Wilseus/WalterWhite/resolve/main/walter-white-rvc-v2-400-epochs.zip", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RVC_DIR / "walter")
        z.unlink()
    if not (RVC_DIR / "saul/saulgoodman_500e_12500s.pth").exists() or not (RVC_DIR / "saul_vecs.npy").exists():
        z = RVC_DIR / "saul.zip"
        _download(f"{HF}/vinnystop/saulgoodman/resolve/main/saul.zip", z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(RVC_DIR / "saul")
        z.unlink()
    if not (RVC_DIR / "jesse.pth").exists():
        _download(f"{HF}/binant/Jesse-Pinkman/resolve/main/model.pth", RVC_DIR / "jesse.pth")
    if not (RVC_DIR / "jesse_vecs.npy").exists() and not (RVC_DIR / "jesse.index").exists():
        _download(f"{HF}/binant/Jesse-Pinkman/resolve/main/model.index", RVC_DIR / "jesse.index")

    # Retrieval indexes -> float16 vector matrices (RAM-friendly, no faiss needed at inference).
    index_files = {
        "spk_00": RVC_DIR / "walter/added_IVF603_Flat_nprobe_1_walter-white_v2.index",
        "spk_01": RVC_DIR / "saul/saulgoodman.index",
        "spk_02": RVC_DIR / "jesse.index",
    }
    for spk, vp in need_vecs.items():
        if not vp.exists():
            import faiss

            idx = faiss.read_index(str(index_files[spk]))
            np.save(vp, idx.reconstruct_n(0, idx.ntotal).astype(np.float16))
            del idx
            gc.collect()

    if not (RVC_DIR / "hubert_clean.pt").exists():
        raw = RVC_DIR / "hubert_base.pt"
        if not raw.exists():
            _download(f"{HF}/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt", raw)
        from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict

        class _D:
            def __init__(self, *a, **k):
                pass

            def __setstate__(self, s):
                self.__dict__.update(s if isinstance(s, dict) else {})

        class _U(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith(("fairseq", "omegaconf")):
                    return _D
                return super().find_class(module, name)

        pm = types.ModuleType("pm")
        pm.Unpickler = _U
        pm.load = lambda f, **k: _U(f).load()
        ck = torch.load(str(raw), map_location="cpu", pickle_module=pm)
        st = {k: v for k, v in ck["model"].items() if not k.startswith(("label_embs", "final_proj"))}
        torch.save(_convert_state_dict(st), RVC_DIR / "hubert_clean.pt")
        del ck, st
        gc.collect()


def _get_hubert():
    global _HUBERT
    if _HUBERT is None:
        import torchaudio

        m = torchaudio.models.wav2vec2_base(aux_num_out=None)
        sd = torch.load(RVC_DIR / "hubert_clean.pt", map_location="cpu", mmap=True)
        m.load_state_dict(sd, strict=True)
        del sd
        gc.collect()
        _HUBERT = m.eval()
    return _HUBERT


def load_voice(spk_id: str) -> dict:
    if spk_id in _VOICE_CACHE:
        return _VOICE_CACHE[spk_id]
    from autodub.rvc.models import SynthesizerTrnMs768NSFsid

    spec = CHARACTER_RVC[spk_id]
    ck = torch.load(RVC_DIR / spec["pth"], map_location="cpu", weights_only=False)
    net = SynthesizerTrnMs768NSFsid(*ck["config"], is_half=False)
    del net.enc_q
    net.load_state_dict({k: v.float() for k, v in ck["weight"].items()}, strict=True)
    net.eval()
    net.remove_weight_norm()
    if os.environ.get("AUTODUB_USE_ADAPTER", "1") != "0":
        from autodub.rvc.adapt import adapter_path

        ap = adapter_path(spk_id)
        if ap.exists():
            ad = torch.load(ap, map_location="cpu")
            net.enc_p.load_state_dict({k: t.float() for k, t in ad["enc_p"].items()})
    sr = int(ck["config"][-1])
    vecs = torch.from_numpy(np.load(RVC_DIR / spec["vecs"]).astype(np.float32))
    v = {"net": net, "sr": sr, "vecs": vecs, "name": spec["name"]}
    _VOICE_CACHE.clear()  # keep only one character resident (1.9 GB RAM box)
    gc.collect()
    _VOICE_CACHE[spk_id] = v
    return v


def _praat_f0(x16: np.ndarray, n_frames: int) -> np.ndarray:
    import parselmouth

    f0 = parselmouth.Sound(x16.astype(np.float64), 16000).to_pitch_ac(
        time_step=0.01, voicing_threshold=0.6, pitch_floor=50, pitch_ceiling=500
    ).selected_array["frequency"]
    pad = (n_frames - len(f0) + 1) // 2
    if pad > 0 or n_frames - len(f0) - pad > 0:
        f0 = np.pad(f0, [[max(pad, 0), max(n_frames - len(f0) - pad, 0)]])
    return f0[:n_frames].astype(np.float32)


def remap_f0_to_video(raw_f0: np.ndarray, t_start: float, t_end: float, t_med: float) -> np.ndarray:
    """Keep the carrier's micro-intonation but move its register + slope onto the video actor's utterance."""
    out = raw_f0.copy()
    v = np.where(raw_f0 > 0)[0]
    if v.size < 4:
        return out
    n = max(2, int(0.3 * v.size))
    r_start = float(np.median(raw_f0[v[:n]]))
    r_end = float(np.median(raw_f0[v[-n:]]))
    # Video contour: straight onset->coda trajectory, re-centred so the median equals the video's median.
    tt = np.linspace(0.0, 1.0, v.size)
    tgt = t_start + (t_end - t_start) * tt
    tgt = tgt * (t_med / max(1.0, float(np.median(tgt))))
    # carrier deviation from its own straight trajectory (keeps stress/question intonation, drops declination)
    car = r_start + (r_end - r_start) * tt
    dev = np.log2(np.maximum(raw_f0[v], 1.0) / np.maximum(car, 1.0))
    # smooth to syllable scale (~120 ms) so only stress/question shape survives, then attenuate
    k = 12
    if dev.size > k:
        dev = np.convolve(np.pad(dev, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")[: v.size]
    dev = np.clip(dev - np.median(dev), -0.2, 0.2) * 0.5
    out[v] = np.clip(tgt * (2.0 ** dev), 55.0, 400.0)
    return out


def free_hubert() -> None:
    global _HUBERT
    _HUBERT = None
    gc.collect()


@torch.no_grad()
def prepare(audio: np.ndarray, sr_in: int) -> dict:
    """Phase A (HuBERT resident): content features + raw carrier F0 for one clip."""
    import torchaudio
    from scipy import signal

    hub = _get_hubert()
    x = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    x16 = torchaudio.functional.resample(x, sr_in, 16000).numpy()
    bh, ah = signal.butter(5, 48, btype="high", fs=16000)
    x16 = signal.filtfilt(bh, ah, x16).astype(np.float32)
    pad = 16000 // 2
    xp = np.pad(x16, (pad, pad), mode="reflect")
    p_len = xp.shape[0] // 160
    f0 = _praat_f0(xp, p_len)
    feats, _ = hub.extract_features(torch.from_numpy(xp).unsqueeze(0), num_layers=12)
    return {"feats": feats[-1].clone(), "f0": f0, "pad": pad, "p_len": p_len}


@torch.no_grad()
def render(prep: dict, spk_id: str, t_start: float, t_end: float, t_med: float,
           index_rate: float = 0.55, protect: float = 0.33, seed: int = 1234) -> tuple[np.ndarray, int]:
    """Phase B (character model resident): retrieval + pitch-locked vocoding in the actor's voice."""
    torch.manual_seed(seed)
    v = load_voice(spk_id)
    net, vecs = v["net"], v["vecs"]
    feats = prep["feats"]
    feats0 = feats.clone()
    p_len = prep["p_len"]
    f0 = remap_f0_to_video(prep["f0"], t_start, t_end, t_med)
    mel_min, mel_max = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    mel = 1127 * np.log(1 + f0 / 700)
    mel[mel > 0] = (mel[mel > 0] - mel_min) * 254 / (mel_max - mel_min) + 1
    coarse = np.rint(np.clip(mel, 1, 255)).astype(np.int64)
    if index_rate > 0:
        d = torch.cdist(feats[0], vecs)
        score, ix = torch.topk(d, k=8, largest=False)
        w = 1.0 / (score.square() + 1e-6)
        w = w / w.sum(dim=1, keepdim=True)
        retr = (vecs[ix] * w.unsqueeze(-1)).sum(dim=1)
        feats = retr.unsqueeze(0) * index_rate + (1 - index_rate) * feats
    feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
    p_len = min(p_len, feats.shape[1])
    pitch = torch.from_numpy(coarse[:p_len]).unsqueeze(0)
    pitchf = torch.from_numpy(f0[:p_len]).unsqueeze(0).float()
    if protect < 0.5:
        m = pitchf.clone()
        m[pitchf > 0] = 1.0
        m[pitchf < 1] = protect
        m = m.unsqueeze(-1)
        feats = feats[:, :p_len] * m[:, :p_len] + feats0[:, :p_len] * (1 - m[:, :p_len])
    feats = feats[:, :p_len]
    out = net.infer(feats, torch.tensor([p_len]).long(), pitch, pitchf, torch.tensor([0]).long())[0][0, 0]
    out = out.float().numpy()
    cut = int(round(prep["pad"] / 16000 * v["sr"]))
    out = out[cut:-cut] if out.size > 2 * cut + 10 else out
    return out, int(v["sr"])


def convert(audio, sr_in, spk_id, t_start, t_end, t_med, index_rate=0.55, protect=0.33, seed=1234):
    return render(prepare(audio, sr_in), spk_id, t_start, t_end, t_med, index_rate, protect, seed)
