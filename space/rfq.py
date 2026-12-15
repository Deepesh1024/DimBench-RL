"""Questions and helpers for the DimBench-RL demo. No model or Gradio import, so it can be tested on its own.

The questions are worded exactly as in training (dimbench_rfq/questions.py in the GitHub repo)."""
import json
import re

from PIL import Image

DRAW = "This is a manufacturing drawing from a request for quotation."
TAIL = " Give only the JSON inside <answer></answer>."
LONG_SIDE = 1400  # drawings in training were 1400 x 990; real sheets were resized to this long side

QUESTIONS = {
    "Title block and notes": (
        'Read the title block and the notes of this drawing. JSON: {"title": str, "drawing_no": str, '
        '"revision": str, "material": str, "finish": str, "general_tolerance": str, "scale": str, '
        '"mass": str, "roughness": str, "projection": "first" or "third"}. '
        'Use null for any field that is not on the drawing.'),
    "Hole table": (
        'List every group of identical holes on this part. JSON: a list of {"kind": "plain", "tapped", '
        '"cbore" or "csink", "count": int, "dia": drilled or clearance diameter in mm (null for tapped '
        'holes), "thread": e.g. "M8x1.25" or null, "depth": "THRU" or the depth in mm (thread depth for '
        'tapped holes), "cbore_dia": mm or null, "cbore_depth": mm or null, "csk_dia": mm or null, '
        '"fit": e.g. "H7" or null, "pcd": bolt circle diameter in mm or null}.'),
    "Stock size": (
        'Is this a prismatic (milled) or a turned part, and what stock envelope does it need? JSON: '
        '{"type": "prismatic", "length": mm, "width": mm, "height": mm} or '
        '{"type": "turned", "length": mm, "max_dia": mm}.'),
    "Hole and thread callouts": (
        "List every line of text attached to a leader arrow on this drawing (hole, thread, groove and "
        "chamfer callouts), exactly as printed, one string per line. JSON: a list of strings."),
    "Dimensions": (
        "List every value printed on a dimension line of this drawing, exactly as printed, including Ø, "
        "tolerances and fits. Leave out hole and thread callouts, notes and the title block. A value "
        "printed twice is listed twice. JSON: a list of strings."),
    "Shaft profile (turned parts)": (
        'Describe the turned profile of this shaft. JSON: {"segments": [{"dia": mm, "length": mm, '
        '"tol": fit or tolerance as printed, or null}] from left to right as drawn, "thread": '
        '{"size": e.g. "M16x1.5", "length": mm, "end": "left" or "right"} or null, "groove": '
        '{"width": mm, "dia": mm, "x": mm from the left end to the groove} or null, "cross_hole": '
        '{"dia": mm, "x": mm from the left end to the hole centre} or null}.'),
}

# Benchmark task name -> demo question name, for picking examples from the dataset.
KIND_TO_NAME = {"read_title": "Title block and notes", "extract_holes": "Hole table", "extract_envelope": "Stock size",
                "read_callouts": "Hole and thread callouts", "read_dims": "Dimensions",
                "extract_profile": "Shaft profile (turned parts)"}


def prompt(question_name):
    return f"{DRAW} {QUESTIONS[question_name]}{TAIL}"


def prepare(image):
    """RGB on white, long side scaled to LONG_SIDE (up or down), as the model saw drawings in training."""
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        bg = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(bg, image)
    image = image.convert("RGB")
    w, h = image.size
    scale = LONG_SIDE / max(w, h)
    if abs(scale - 1) > 0.01:
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return image


def pdf_first_page(path):
    """Render page 1 of a PDF at a long side of LONG_SIDE pixels."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        page = pdf[0]
        w, h = page.get_size()  # points
        img = page.render(scale=LONG_SIDE / max(w, h)).to_pil()
    finally:
        pdf.close()
    return img


def parse(reply):
    """Return (parsed JSON or None, the text inside <answer>, or the whole reply)."""
    m = re.search(r"<answer>(.*?)</answer>", reply, re.S)
    body = (m.group(1) if m else reply).strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body)
    try:
        return json.loads(body), body
    except json.JSONDecodeError:
        return None, body


def null_fields(answer, prefix=""):
    """Paths of every null leaf, e.g. ["finish", "revision"] or ["[0].thread"]."""
    out = []
    if isinstance(answer, dict):
        for k, v in answer.items():
            out += null_fields(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(answer, list):
        for i, v in enumerate(answer):
            out += null_fields(v, f"{prefix}[{i}]")
    elif answer is None:
        out.append(prefix or "(answer)")
    return out


def summary(question_name, answer, seconds):
    """A short Markdown note under the JSON."""
    lines = [f"Answered in {seconds:.0f} s."]
    if answer is None:
        lines.append("The reply was not valid JSON; the raw text is shown above.")
        return "\n\n".join(lines)
    if question_name == "Title block and notes" and isinstance(answer, dict):
        empty = [k for k, v in answer.items() if v is None]
        if empty:
            lines.append("**Not on the drawing** (answered `null` instead of guessing): " +
                         ", ".join(f"`{k}`" for k in empty) + ". A quoting engineer would ask the customer for these.")
    elif isinstance(answer, list):
        lines.append(f"{len(answer)} entr{'y' if len(answer) == 1 else 'ies'}.")
    return "\n\n".join(lines)
