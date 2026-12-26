#!/usr/bin/env bash
# Step 1b: install openvoice.text deps + re-run CPU conversion smoke test.
set -uo pipefail
source /root/autodub-venv/bin/activate

echo "=== install text deps ==="
pip install -q inflect unidecode eng_to_ipa pypinyin jieba cn2an

echo "=== smoke-test convert ==="
python - <<'PY'
import sys, pathlib
sys.path.insert(0, "/root/autodub/python/autodub")
import numpy as np, soundfile as sf
try:
    from openvoice.api import ToneColorConverter
except Exception as e:
    import traceback; traceback.print_exc(); print("IMPORT_FAIL:", e); sys.exit(3)

tc = ToneColorConverter("/root/autodub/models/openvoice_v2/converter/config.json",
                        device="cpu", enable_watermark=False)
tc.load_ckpt("/root/autodub/models/openvoice_v2/converter/checkpoint.pth")
print("converter loaded OK")

ref = next(iter(sorted(pathlib.Path("/root/autodub/demo_output").glob("**/*_reference.wav"))), None)
car = next(iter(sorted(pathlib.Path("/root/autodub/demo_output").glob("**/neural_tts_cache/*.wav"))), None)
if ref is None or car is None:
    print("NO_TEST_CLIPS ref=", ref, "carrier=", car); sys.exit(0)
print("src(carrier)=", car, "\ntgt(ref)   =", ref)
src_se = tc.extract_se(str(car)); tgt_se = tc.extract_se(str(ref))
import time
t0=time.time()
out = tc.convert(str(car), src_se, tgt_se, output_path=None, tau=0.5)
print("convert took %.2fs; samples=%d dur=%.2fs" % (time.time()-t0, int(np.asarray(out).size), float(np.asarray(out).size)/22050))
sf.write("/root/ov_test_out.wav", np.asarray(out), 22050)
print("SMOKE_OK")
PY
echo "STEP1B_DONE"
