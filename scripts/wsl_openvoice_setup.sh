#!/usr/bin/env bash
# Step 1: fetch OpenVoice V2 converter weights + prove ToneColorConverter runs on CPU.
set -uo pipefail
source /root/autodub-venv/bin/activate
DST="/root/autodub/models/openvoice_v2/converter"
mkdir -p "$DST"

echo "=== pip ensure huggingface_hub ==="
python -c "import huggingface_hub; print('hf_hub', huggingface_hub.__version__)" 2>/dev/null || pip install -q huggingface_hub

echo "=== download myshell-ai/OpenVoiceV2 (converter only) ==="
python - <<'PY'
import os, glob, shutil
from huggingface_hub import snapshot_download
d = snapshot_download("myshell-ai/OpenVoiceV2", allow_patterns=["converter/*"])
print("repo dir:", d)
src = os.path.join(d, "converter")
print("converter files:", os.listdir(src))
for f in ("checkpoint.pth", "config.json"):
    p = os.path.join(src, f)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join("/root/autodub/models/openvoice_v2/converter", f))
        print("staged", f, os.path.getsize(p), "bytes")
PY

echo "=== weights on disk now ==="
ls -la "$DST"

echo "=== smoke-test: load converter + convert one clip ==="
python - <<'PY'
import sys, pathlib
sys.path.insert(0, "/root/autodub/python/autodub")   # so `import openvoice` resolves
import numpy as np, soundfile as sf, librosa, torch
try:
    from openvoice.api import ToneColorConverter
except Exception as e:
    import traceback; traceback.print_exc(); print("IMPORT_FAIL:", e); sys.exit(3)

cfg = "/root/autodub/models/openvoice_v2/converter/config.json"
ck  = "/root/autodub/models/openvoice_v2/converter/checkpoint.pth"
tc = ToneColorConverter(cfg, device="cpu", enable_watermark=False)
tc.load_ckpt(ck)
print("converter loaded OK; version", getattr(tc, "version", "?"))

# pick two real clips: a character reference + a synthetic carrier, if present
ref = next(iter(sorted(pathlib.Path("/root/autodub/demo_output").glob("**/*_reference.wav"))), None)
car = next(iter(sorted(pathlib.Path("/root/autodub/demo_output").glob("**/neural_tts_cache/*.wav"))), None)
if ref is None or car is None:
    print("NO_TEST_CLIPS ref=", ref, "carrier=", car); sys.exit(0)
print("src(carrier)=", car, "\ntgt(ref)   =", ref)

src_se = tc.extract_se(str(car))
tgt_se = tc.extract_se(str(ref))
out = tc.convert(str(car), src_se, tgt_se, output_path=None, tau=0.5)
print("converted samples:", int(np.asarray(out).size), "duration(s):", round(float(np.asarray(out).size)/22050, 3))
sf.write("/tmp/ov_test_out.wav", np.asarray(out), 22050)
print("SMOKE_OK")
PY
echo "STEP1_DONE"
