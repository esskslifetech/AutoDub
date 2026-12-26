"""Isolated worker: converts carrier clips into the actual character voices.

Phase A (HuBERT resident) extracts content features for every clip; HuBERT is then freed.
Phase B loads one character model at a time and renders that character's clips.  Keeps peak RAM < ~900 MB.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import soundfile as sf
import torch


def _trim() -> None:
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def main(job_path: str) -> None:
    torch.set_num_threads(2)
    from autodub.rvc import convert as C

    jobs = json.load(open(job_path))
    C.ensure_assets()
    preps: dict[int, dict] = {}
    for i, j in enumerate(jobs):
        try:
            a, sr = sf.read(j["in"], dtype="float32")
            if a.ndim > 1:
                a = a.mean(axis=1)
            preps[i] = C.prepare(a, sr)
            _trim()
        except Exception as e:
            print("WORKER_FAIL_PREP", j["in"], repr(e), flush=True)
    C.free_hubert()

    import torchaudio

    for spk in sorted({j["spk"] for j in jobs}):
        for i, j in enumerate(jobs):
            if j["spk"] != spk or i not in preps:
                continue
            try:
                out, osr = C.render(preps.pop(i), spk, j["t_start"], j["t_end"], j["t_med"],
                                    index_rate=j.get("index_rate", 0.55), protect=j.get("protect", 0.33))
                if osr != 48000:
                    out = torchaudio.functional.resample(torch.from_numpy(out), osr, 48000).numpy()
                sf.write(j["out"], out.astype(np.float32), 48000, subtype="FLOAT")
            except Exception as e:
                print("WORKER_FAIL", j["in"], repr(e), flush=True)
            _trim()
        C._VOICE_CACHE.clear()


if __name__ == "__main__":
    main(sys.argv[1])
