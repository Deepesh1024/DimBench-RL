"""The question and the views of a drawing, shared by train_v2.py and answer.py so that both use exactly the same ones."""
from PIL import Image

ASK = "Write a CadQuery program that builds the part in this drawing. Sizes are in mm. For a milled block, length is along X, width along Y, height along Z, with a corner at the origin. For a turned part, the axis is X and the left end is at X = 0. Drill tapped holes at the drill diameter. Put the solid in a variable called result. Reply with the code only."
TWO = " The second image is the same drawing turned 90 degrees, so that its sideways text can be read."
FIRST, END = "import cadquery as cq\n", "<|im_end|>"


def turn(p, views=2):
    """The prompt as text, up to where the answer starts."""
    c = [{"type": "image"}] * views + [{"type": "text", "text": ASK + (TWO if views == 2 else "")}]
    return p.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)


def load(path, views=2):
    img = Image.open(path).convert("RGB")
    return [img] if views == 1 else [img, img.transpose(Image.Transpose.ROTATE_270)]  # a quarter turn clockwise
