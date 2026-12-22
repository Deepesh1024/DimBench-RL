"""Build the Kaggle dry-run bundle (kaggle/dryrun.sh): the scripts the 8B GD&T run uses, the NIST sheets, and only the
generated GD&T sheets the dry run reads. The full labels.json is kept, so item numbers are the real run's (SFT from
item 1000, RL from item 0). The paper and everything else in the repo stay out.

  python3 kaggle/make_bundle.py              # writes kaggle/dist/dimbench-dryrun.zip
  python3 kaggle/make_bundle.py --ns 16      # if dryrun.sh will run with NS=16 (same for --nr, --nt)

Upload the zip as a private Kaggle dataset and run kaggle/dryrun.ipynb with it.
"""
import argparse
import glob
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["common.py", "drawings.py", "scoring.py", "sft.py", "grpo.py", "gen_chunk.py", "eval_vllm.py", "compare.py",
        "analyze_outputs.py", "ocr_sheets.py", "requirements.txt", "serve/merge_lora.py",
        "dimbench_rfq/__init__.py", "dimbench_rfq/real.py", "dimbench_rfq/questions.py"]

a = argparse.ArgumentParser()
a.add_argument("--ns", type=int, default=8, help="SFT sheets (dryrun.sh NS)")
a.add_argument("--nr", type=int, default=8, help="RL sheets (dryrun.sh NR)")
a.add_argument("--nt", type=int, default=4, help="eval sheets per split (dryrun.sh NT)")
c = a.parse_args()

sys.path.insert(0, ROOT)
os.environ["REAL_DIR"] = os.path.join(ROOT, "real")
from dimbench_rfq import real  # noqa: E402

dist = os.path.join(ROOT, "kaggle", "dist")
out = os.path.join(dist, "dimbench-dryrun")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
for f in CODE:
    os.makedirs(os.path.dirname(os.path.join(out, f)) or out, exist_ok=True)
    shutil.copy2(os.path.join(ROOT, f), os.path.join(out, f))
shutil.copy2(os.path.join(ROOT, "kaggle", "dryrun.sh"), os.path.join(out, "dryrun.sh"))

src = os.path.join(ROOT, "real")
# NIST: the train sheets (mixed into training) and the first nt test sheets (evaluated), with the committed OCR.
# The full labels.json keeps item numbers as in the real run; sheets nobody reads are left out (10 MB upload limit).
nist = sorted({x["sheet"] for x in real._subset("nist", "train") + real._subset("nist", "test")[:c.nt]})
for d, ext in (("png", ".png"), ("ocr", ".json")):
    os.makedirs(os.path.join(out, "real", "nist", d))
    for s in nist:
        shutil.copy2(os.path.join(src, "nist", d, s + ext), os.path.join(out, "real", "nist", d, s + ext))
shutil.copy2(os.path.join(src, "nist", "labels.json"), os.path.join(out, "real", "nist", "labels.json"))

tr, te = real._subset("gdtgen", "train"), real._subset("gdtgen", "test")
sheets = sorted({x["sheet"] for x in tr[1000:1000 + c.ns] + tr[:c.nr] + te[:c.nt]})
os.makedirs(os.path.join(out, "real", "gdtgen", "png"))
shutil.copy2(os.path.join(src, "gdtgen", "labels.json"), os.path.join(out, "real", "gdtgen", "labels.json"))
for s in sheets:
    shutil.copy2(os.path.join(src, "gdtgen", "png", s + ".png"), os.path.join(out, "real", "gdtgen", "png", s + ".png"))

zpath = os.path.join(dist, "dimbench-dryrun.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True)):
        if os.path.isfile(p):
            z.write(p, os.path.relpath(p, dist))
print(f"{len(nist)} NIST sheets, {len(sheets)} generated sheets ({sheets[0]} ... {sheets[-1]}), {zpath} {os.path.getsize(zpath) / 1e6:.1f} MB")
