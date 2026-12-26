# Auto-Dub v2 "TrueScene"

**One-liner:** Feed it a video, get it back dubbed into N languages with the same speaker identity, the same point in every line, and the timing locked where the eye can see it.

- **Identity is measured, never blended**: every gate reports `cos(SE(dub), SE(ref))`. There is no cosine→MOS mapping and no "4.75 MOS" headline.
- **Meaning outranks isometry**: a hard meaning gate runs before length fitting; the window is a soft optimizer, not the objective.
- **Perceptual sync budget**: on-screen ±40 ms, off-screen ±120 ms, voiceover ±250 ms, driven by measured mouth visibility. Narration material the face model cannot classify can pin the whole project to a tier via `liplock.sync_mode` (`auto | on_screen | off_screen | voiceover`), and `quality_bars.max_sync_drift_ms` remains a hard long-form cap.
- **CPU-first**: the default path is ONNX Runtime / CTranslate2 / llama.cpp on a 2-core i3-10110U with 8 GB RAM. PyTorch is not in the hot path.

---

## Architecture

```
ingest -> VAD(Silero-v5 ONNX) -> DIARIZE(pyannote-seg3 + CAM++) -> ASR(faster-whisper INT8)
       -> ALIGN(CTC Viterbi + RMS refine) -> DIRECTOR translation -> MEANINGGUARD
       -> DURATIONORACLE -> VOICEDNA -> CARRIERBUS -> IDENTITYLAYER + EMOTIONCURVE
       -> TIMELINE v2: L0 -> L1 -> L2 -> L2.5 PauseSqueeze -> L3 PhonemeElastic
                       -> L4 LipLock-aware gap borrow -> L5 flagged overflow
       -> STEMS(MDX-ONNX windowed) + NONVERBALKEEP + SCENEEQ -> mix
       -> SAFETY (HMAC verify, AudioSeal-ONNX, signed C2PA)
       -> mux + TRUESCORE QC + ABX pack
```

Every heavy model is optional. Missing weights produce a documented fallback and a QC note, never a fabricated metric.

---

## Install (WSL2, one command)

```bash
bash scripts/install_wsl.sh
```

For the 8 GB reference machine, copy `scripts/wslconfig.example` to `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.

Models live under `models/` (override with `AUTODUB_MODELS_DIR`). See `configs/carriers.yaml` for the carrier matrix and the license column for each engine.

---

## Quickstart

```bash
source .venv/bin/activate
export AUTODUB_PASSPORT_SECRET=...   # required; HMAC-signs VoicePassports

# Run the pipeline
autodub run input.mp4 --to hi,es --quality fast -o demo_output/run

# Enroll a consented voice
autodub enroll --subject alice --audio ref.wav --consent consent://signed/alice.pdf

# Inspect QC (identity cosine, WPM deviation, L5 ratio)
autodub qc demo_output/run/project.json

# API + Web Studio
autodub serve --port 8000
```

`AUTODUB_DEMO_MODE=1` enables the built-in demo signing key. It is for local demos and tests only.

---

## The L0–L5 ladder

1. **L0** natural fit.
2. **L1** isometric re-decode: candidates are ranked by the **DurationOracle**, gated by **MeaningGuard**.
3. **L2** carrier-side duration control (`rate = predicted/window`).
4. **L2.5 PauseSqueeze**: internal pauses >120 ms are compressed toward 60–90 ms; breaths keep ≥70%.
5. **L3 PhonemeElastic**: non-uniform stretch (vowels 1.0, nasals 0.7, fricatives 0.3, stops 0.15), weighted log-domain solve with exact total length. WSOLA / phase vocoder / PSOLA remain selectable.
6. **L4** gap borrowing, with LipLock-aware tolerances.
7. **L5** overflow is flagged, ducked and sent to review. It is never silently accepted.

---

## Honest quality reporting

| Report | Source |
|---|---|
| `identity_cosine` | `cos(SE(dub), SE(ref))` |
| `dnsmos_ovrl` | DNSMOS P.835 ONNX (or `null` when not installed) |
| `roundtrip_cer` | re-ASR of the dub vs. the intended target script |
| `wpm_deviation` | real word counts and timestamps |
| `emotion_cosine` | emotion embedding agreement |
| `f0_correlation` | DTW-aligned F0 |
| human MOS | **only** from the blind ABX panel (`POST /v1/abx`) |

Every boolean in `qc_report.json` is computed from a measurement. `rtf_target_met` compares the measured RTF against `quality_bars.target_rtf`.

**Identity adaptation, honestly measured.** Scene-local references use a 70/30 global/local centroid (`prosody.openvoice_scene_local_weight`), and AccentDial interpolates the *render* embedding toward the target-language carrier voice. Both change what the converter renders, never the reported score: `identity_cosine` is always `cos(SE(dub), SE(ref))` against the unblended speaker reference.

---

## Cache maintenance

Source analysis is content-addressed under `.autodub_cache/`. The pipeline runs a cheap GC before each render: entries older than `execution.cache_max_age_days` are removed, then the least-recently-used entries are evicted until `execution.cache_max_gb` fits.

```bash
autodub cache gc --dry-run
autodub cache gc
```

---

## Hardware tiers

| Tier | Runs | Cost |
|---|---|---|
| **L - Local (default)** | everything CPU-native: analysis, carriers, DSP, QC, mix | free, offline |
| **B - Burst** | free Colab/Kaggle T4 worker (`notebooks/autodub_burst_worker.ipynb`), consent-gated (`cloud_burst`), signed job manifests, hash-verified returns | free |
| **C - Cloud showcase** | paid API renders for demos only | paid |

The i3-10110U / 8 GB machine is the reference benchmark. `bench/run_bench.py` measures RTF and peak RSS and fails the memory budget check.

---

## Safety

- VoicePassports are HMAC-signed and **re-verified** (constant-time) before any synthesis.
- `AUTODUB_PASSPORT_SECRET` is required outside demo mode.
- AudioSeal-ONNX (when installed) + a payload-bearing spread-spectrum mark.
- C2PA 2.0 JSON sidecar is HMAC-signed; embedding into the media container uses `c2pa-python` when a signing certificate is configured.

---

## Tests

```bash
pytest -q                 # pure-Python tests; native modules auto-skip when no extension is built
./bench/run_bench.py      # RTF + peak RSS on your machine
bash scripts/build_cpp.sh # core + extension (when pybind11 exists) + DSP self-test
```

The native suite runs automatically once `python/autodub/_autodub_cpp*.so` (WSL/Linux) or `_autodub_cpp*.pyd` (Windows) is importable. `bin/autodub_dsp_selftest` and `bin/autodub_core_selftest` verify the elastic timeline, PauseSqueeze, STFT/stretch, WORLD, resampling/loudness and the L1–L5 ladder without pybind11 or GoogleTest.

`tests/fixtures/` holds the deterministic demo scene data (speaker turns, translation banks, register lexicon) that used to be hardcoded in production modules.
