"""OCR every sheet of a real set once and save the text boxes, for the image-plus-OCR prompt (dimbench_rfq/real.py).

  pip install rapidocr_onnxruntime==1.4.4 pymupdf
  python ocr_sheets.py nist --render   # real/nist/pdf/<part>.pdf -> real/nist/png/<part>_p<N>.png, 2000 px wide
  python ocr_sheets.py nist            # writes real/nist/ocr/<sheet>.json

Each file is a list of {"text", "conf", "box": [x0, y0, x1, y1]}, with the box on a 0-1000 grid over the sheet, so it
does not depend on the resolution the model sees. The OCR runs on the full-size render in real/<set>/png. The output
is kept in git so every run reads the same OCR; rerun only with the pinned engine version above. Sheets that
already have an OCR file are skipped, so an interrupted run picks up where it stopped (delete ocr/ to redo all).

RapidOCR (PP-OCR models on onnxruntime, CPU) reads numbers and datum letters on the NIST sheets but turns GD&T
symbols into other characters (position into a CJK glyph, circled M into "@", the diameter sign into 0 or Q) and runs
words together, so the prompt tells the model to check it against the image.
"""
import json
import os
import sys

from PIL import Image

ROOT = os.environ.get("REAL_DIR", "real")


def render(name, width=2000):
    import pymupdf
    src, dst = os.path.join(ROOT, name, "pdf"), os.path.join(ROOT, name, "png")
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f.endswith(".pdf"):
            for n, page in enumerate(pymupdf.open(os.path.join(src, f)), 1):
                z = width / page.rect.width
                page.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False).save(os.path.join(dst, f"{f[:-4]}_p{n}.png"))


def main(name):
    from rapidocr_onnxruntime import RapidOCR  # only the OCR step needs it; --render needs only pymupdf
    eng = RapidOCR()
    src, dst = os.path.join(ROOT, name, "png"), os.path.join(ROOT, name, "ocr")
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith(".png"):
            continue
        path = os.path.join(src, f)
        if os.path.exists(os.path.join(dst, f[:-4] + ".json")):  # done in an earlier, interrupted run
            continue
        w, h = Image.open(path).size
        res, _ = eng(path)
        out = []
        for box, text, conf in res or []:
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            out.append({"text": text, "conf": round(float(conf), 3),
                        "box": [round(min(xs) * 1000 / w), round(min(ys) * 1000 / h),
                                round(max(xs) * 1000 / w), round(max(ys) * 1000 / h)]})
        json.dump(out, open(os.path.join(dst, f[:-4] + ".json"), "w"), ensure_ascii=False, indent=0)
        print(f, len(out), flush=True)


if __name__ == "__main__":
    render(sys.argv[1]) if "--render" in sys.argv else main(sys.argv[1])
