"""DimBench-RL demo: upload a machining drawing and the GRPO-trained Qwen3-VL-4B reads it into JSON.
A second tab writes the CadQuery program of the part with a LoRA on the same model, and builds it in 3D.

Runs on CPU (free Space hardware) or on ZeroGPU; the spaces.GPU decorator does nothing on CPU."""
import io
import json
import os
import time
from contextlib import nullcontext

import spaces  # before torch, as ZeroGPU requires

import gradio as gr
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import cad_tab
import rfq

REPO = "deep1024/dimbench-rfq-qwen3-vl-4b-grpo"
MAX_NEW_TOKENS = 512  # the training budget
CAD_REPO, CAD_REVISION = "deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora", "3ab5f92733172118665d10995eb3401c55f10529"  # version 3

ON_GPU = torch.cuda.is_available()
if not ON_GPU:
    torch.set_num_threads(os.cpu_count() or 2)
model = AutoModelForImageTextToText.from_pretrained(REPO, dtype=torch.bfloat16)
try:  # the drawing-to-CAD LoRA sits next to the reading model and is switched on only for its own tab
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, CAD_REPO, revision=CAD_REVISION, torch_device="cpu")  # ZeroGPU has no GPU yet at start-up
    HAS_CAD = True
except Exception as e:  # reading keeps working without it
    print("Drawing to CAD is off:", repr(e))
    HAS_CAD = False
model = model.to("cuda" if ON_GPU else "cpu").eval()
processor = AutoProcessor.from_pretrained(REPO)


def load_examples():
    """Three held-out drawings from the benchmark's rfq2 test split (the model never trained on them)."""
    path = hf_hub_download("deep1024/dimbench-rfq", "rfq2/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pd.read_parquet(path, columns=["image", "kind", "family", "answer"]).to_dict("records")
    picks = [
        next(r for r in rows if r["kind"] == "read_title" and None in json.loads(r["answer"]).values()),
        next(r for r in rows if r["kind"] == "extract_holes" and r["family"] == "block"),
        next(r for r in rows if r["kind"] == "extract_profile"),
    ]
    os.makedirs("examples", exist_ok=True)
    out = []
    for i, r in enumerate(picks):
        f = f"examples/{i}_{r['kind']}.png"
        Image.open(io.BytesIO(r["image"]["bytes"])).save(f)
        out.append([f, rfq.KIND_TO_NAME[r["kind"]]])
    return out


try:
    EXAMPLES = load_examples()
except Exception as e:  # the demo still works without examples
    print("Could not load examples:", e)
    EXAMPLES = []


@spaces.GPU(duration=45)  # what is reserved counts against the visitor's free time
def generate(image, question_name):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": rfq.prompt(question_name)}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode(), model.disable_adapter() if HAS_CAD else nullcontext():  # the reading model as released
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    return processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


@spaces.GPU(duration=25)  # answers have at most 294 tokens on the 401 test drawings
def write_program(images):
    """The CadQuery program of the part, from the two views of its drawing."""
    messages = [{"role": "user", "content": [{"type": "image"}] * len(images) + [{"type": "text", "text": cad_tab.QUESTION}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=400, do_sample=False)
    return processor.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def run(image, pdf, question_name):
    if pdf is not None:
        image = rfq.pdf_first_page(pdf if isinstance(pdf, str) else pdf.name)
    if image is None:
        raise gr.Error("Upload a drawing (PNG, JPG or PDF) or pick an example below.")
    image = rfq.prepare(image)
    t0 = time.time()
    reply = generate(image, question_name)
    answer, body = rfq.parse(reply)
    shown = answer if answer is not None else {"raw_reply": body}
    return shown, rfq.summary(question_name, answer, time.time() - t0)


SPEED = ("Runs on a GPU: an answer takes a few seconds." if ON_GPU else
         "Runs on a free CPU, so **one answer takes a few minutes**. For speed, use the "
         "[Colab notebook](https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb) "
         "on a free T4 GPU.")

with gr.Blocks(title="DimBench-RL: read an engineering drawing") as demo:
    intro = gr.Markdown(
        "# Read an engineering drawing into JSON\n"
        "A 4B vision-language model ([Qwen3-VL-4B trained with GRPO]"
        "(https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo)) that reads machining drawings the way a "
        "quoting engineer does: title block, hole table, stock size, callouts, dimensions and shaft profiles. "
        "When a title-block field is not on the drawing it answers `null` instead of guessing.\n\n"
        f"{SPEED}\n\n"
        "It was trained on milled blocks and turned shafts. It has not seen GD&T frames, section views, sheet metal "
        "or assemblies. **Check every value against the drawing before quoting.** "
        "To quote a whole part, open [CADGlance](https://cadglance.vercel.app): it reads the drawing with this model, "
        "checks it against the 3D model and maps the quote onto the part.\n\n"
        "[Results and examples](https://dimbench-rl.vercel.app) · "
        "[Code](https://github.com/Deepesh1024/DimBench-RL) · "
        "[Benchmark](https://huggingface.co/datasets/deep1024/dimbench-rfq)"
    )
    # Shown instead of the intro when the page is embedded with ?embed=1 (the host page explains the model).
    short_intro = gr.Markdown("Research model: **check every value against the drawing before quoting.**",
                              visible=False)
    with gr.Tabs() as tabs:
        with gr.Tab("Read the drawing", id="read"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="pil", label="Drawing (PNG or JPG): the whole sheet works best")
                    pdf = gr.File(file_types=[".pdf"], label="...or a PDF (page 1 is read)")
                    question = gr.Dropdown(list(rfq.QUESTIONS), value="Title block and notes", label="What to read")
                    go = gr.Button("Read the drawing", variant="primary")
                with gr.Column():
                    answer = gr.JSON(label="Model answer")
                    note = gr.Markdown()
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=[image, question], label="Held-out drawings from the benchmark")
            go.click(run, inputs=[image, pdf, question], outputs=[answer, note])
        if HAS_CAD:
            with gr.Tab("Build the 3D part (new)", id="3d"):
                cad_tab.tab(write_program)

    def layout(request: gr.Request):
        embedded = request.query_params.get("embed") == "1"
        tab = "3d" if HAS_CAD and request.query_params.get("tab") == "3d" else "read"  # ?tab=3d opens the second tab
        return gr.update(visible=not embedded), gr.update(visible=embedded), gr.Tabs(selected=tab)

    demo.load(layout, None, [intro, short_intro, tabs])

demo.queue(max_size=8)


# ---------------------------------------------------------------------------------------------------------------------
# CADGlance workspace API (https://github.com/Deepesh1024/cad-glance), served from this Space under /cadglance.
# The web app on Vercel proxies its /api calls here; drawing questions go straight to the model above.

def mount_cadglance(server):
    os.environ.setdefault("CADGLANCE_HOSTED", "1")
    os.environ.setdefault("CADGLANCE_READER", "space")
    from starlette.routing import Mount

    import api.app as cg
    from cadglance.model import SPACE_NAMES, SpaceClient

    class Reader:
        """Ask the model in this process; if ZeroGPU will not run it outside a Gradio request, go through the queue."""

        def __init__(self):
            self.remote = None

        def ask(self, image, kind):
            if self.remote is None:
                try:
                    return generate(rfq.prepare(image), SPACE_NAMES[kind])
                except Exception as e:
                    print("CADGlance: in-process read failed, using the Space API instead:", repr(e))
                    self.remote = SpaceClient(token=os.environ.get("HF_TOKEN") or None)
            return self.remote.ask(image, kind)

    cg.set_reader(Reader())
    server.router.routes.insert(0, Mount("/cadglance", app=cg.app))
    print("CADGlance API mounted at /cadglance")


demo.launch(prevent_thread_lock=True, ssr_mode=False)  # without SSR, Python serves the public port, so /cadglance is reachable
try:
    mount_cadglance(getattr(demo, "server_app", None) or demo.app)
except Exception as e:  # the drawing demo keeps working even if the workspace API cannot load
    import traceback
    traceback.print_exc()
demo.block_thread()
