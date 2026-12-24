"""The "Build the 3D part" tab: drawing in, CadQuery program and 3D part out.

ask(image) is the model call and comes from app.py, so this file can be tested without a model."""
import base64
import hashlib
import html
import json
import re
import tempfile
import time
from pathlib import Path

import gradio as gr
from PIL import Image

import cad_part
import rfq

MODEL = "https://huggingface.co/deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora"
CODE = "https://github.com/Deepesh1024/DimBench-RL/tree/main/drawing_to_cad"
# word for word as in training (drawing_to_cad/prompt.py)
QUESTION = ("Write a CadQuery program that builds the part in this drawing. Sizes are in mm. For a milled block, length is along X, "
            "width along Y, height along Z, with a corner at the origin. For a turned part, the axis is X and the left end is at X = 0. "
            "Drill tapped holes at the drill diameter. Put the solid in a variable called result. Reply with the code only. "
            "The second image is the same drawing turned 90 degrees, so that its sideways text can be read.")
EXAMPLES = ["cad_examples/block.png", "cad_examples/shaft.png", "cad_examples/wrong.png"]
LABELS = ["Milled block (it gets this one right)", "Turned shaft (it gets this one right)", "Milled block (it gets this one partly wrong)"]



def pixels(image):
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def saved_answers():
    """The model's own answers for the test drawings, so that those need no GPU and always work."""
    try:
        return {pixels(Image.open(Path("cad_examples") / f)): code for f, code in json.loads(Path("cad_examples/saved.json").read_text()).items()}
    except Exception as e:
        print("No saved answers:", repr(e))
        return {}


SAVED = saved_answers()


def views(image):
    """The drawing as it is, and turned a quarter clockwise, as in training."""
    image = rfq.prepare(image)
    return [image, image.transpose(Image.Transpose.ROTATE_270)]


def view(glb=None, text="The 3D part appears here."):
    """The part in a small three.js page of its own (viewer.html), or an empty box with a line of text."""
    if glb is None:
        return f'<div style="height:420px;display:flex;align-items:center;justify-content:center;background:#f3eee3;color:#5c5e57;border-radius:8px">{text}</div>'
    page = (Path(__file__).parent / "viewer.html").read_text().replace("@@GLB@@", base64.b64encode(Path(glb).read_bytes()).decode())
    return (f'<iframe sandbox="allow-scripts" title="3D part: drag to turn it" srcdoc="{html.escape(page, quote=True)}" '
            'style="width:100%;height:420px;border:0;border-radius:8px"></iframe>')


def make(ask):
    def build(image, pdf):
        if pdf is not None:
            image = rfq.pdf_first_page(pdf if isinstance(pdf, str) else pdf.name)
        if image is None:
            raise gr.Error("Upload a drawing (PNG, JPG or PDF) or pick a test drawing first.")
        t, off = time.time(), gr.update(value=None, interactive=False)
        kept = SAVED.get(pixels(image))
        if kept is None:
            yield view(text="Reading the drawing..."), ("Reading the drawing and writing the program. This usually takes about 20 seconds, or up to a minute or two "
                                                        "when the shared GPU is busy."), gr.update(value="", visible=False), off
            try:
                kept = ask(views(image))
            except Exception as e:
                why = str(getattr(e, "message", None) or e)
                print("The model call failed:", why)
                if not re.search(r"quota|limit", why, re.I):  # stopped midway, or the shared GPU had a problem
                    yield view(text="No part this time."), ("**The shared GPU stopped before the model had finished.** Please try once more. "
                                                            "The three test drawings work without it."), gr.update(value="", visible=False), off
                    return
                again = re.search(r"Try again in (?:(\d+) days?, )?(\d+):(\d+)", why)
                wait = f" You can try again in about {int(again[1] or 0) * 24 + int(again[2])} h {int(again[3])} min." if again else ""
                yield view(text="No GPU time left right now."), (
                    f"**The free GPU time for your connection is used up.**{wait} Hugging Face gives every visitor a small amount a day. "
                    "[Signing in to Hugging Face](https://huggingface.co/spaces/deep1024/dimbench-rl-demo) (free) gives you more. "
                    "**The three test drawings still work**, because they use answers the model gave earlier."), gr.update(value="", visible=False), off
                return
            took = ""
        else:
            took = " This is the answer the model gave for this test drawing earlier, so it needed no GPU."
        code = cad_part.program(kept)
        shown = gr.update(value=code, visible=True)
        yield view(text="Building the part..."), "Building the part...", shown, off
        folder = Path(tempfile.mkdtemp(prefix="part_"))
        r = cad_part.build(code, folder)
        if not r["ok"]:
            yield view(text="No part this time."), (f"**No part this time:** {r['why']}. The program is below, so you can see what the model tried. "
                         "This is common with drawings unlike the ones it was trained on."), shown, off
            return
        x, y, z = (f"{v:g}" for v in r["size"])
        yield view(folder / "part.glb"), (
            f"**Overall size: {x} x {y} x {z} mm.** Compare this and every hole with the drawing: the model can't tell when it is wrong. "
            f"{took or f'Took {time.time() - t:.0f} s.'}".strip()), shown, gr.update(value=str(folder / "part.step"), interactive=True)
    return build


def tab(ask):
    gr.Markdown(
        "**Research preview.** A second model looks at the drawing and writes a [CadQuery](https://github.com/CadQuery/cadquery) program, "
        "which is then built into a 3D part you can turn around and download.\n\n"
        "It knows two kinds of part: **milled blocks** (holes, one pocket, corner chamfers or fillets) and **turned shafts** (steps, a groove, "
        "a cross hole). It was trained on computer-made drawings and gets 74 of 120 new ones exactly right. It has not been tested on real "
        "drawings, so expect many of those to come out wrong.\n\n"
        "**Known problem:** its training sheets showed the top view of first-angle blocks as a mirror image. If your drawing is first-angle, "
        f"check which side the holes are on ([details]({CODE}#mirrored-top-views)).\n\n[Model]({MODEL}) · [Code and tests]({CODE})")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Drawing (PNG or JPG): the whole sheet, sizes in mm", height=330)
            if all(Path(e).exists() for e in EXAMPLES):
                gr.Examples([[e] for e in EXAMPLES], inputs=[image], example_labels=LABELS, label="Or pick a test drawing it was not trained on")
            pdf = gr.File(file_types=[".pdf"], label="...or a PDF (page 1 is used)", height=110)
            go = gr.Button("Build the 3D part", variant="primary")
        with gr.Column():
            part = gr.HTML(view())
            note = gr.Markdown()
            step = gr.DownloadButton("Download the STEP file", interactive=False)
            code = gr.Code(language="python", label="The program the model wrote", wrap_lines=True, visible=False)
    go.click(make(ask), inputs=[image, pdf], outputs=[part, note, code, step], api_name="build_part")
