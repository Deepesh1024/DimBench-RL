"""Render docs/samples.png: the same question types in the `test` and `hard` styles, side by side.

  python make_samples.py
"""
import os

from PIL import Image, ImageDraw, ImageFont

from drawings import make

HOW = {"hole_max": "nominal + tolerance", "pitch": "TYP spacing × (holes − 1)",
       "edge": "edge-to-centre − radius", "count": "count the circles"}


def first(split, kind):
    for i in range(500):
        e = make(split, i)
        if e["kind"] == kind:
            return e


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    W, H, cap = 640, 480, 64
    sheet = Image.new("RGB", (2 * W + 30, len(HOW) * (H + cap) + 50), "white")
    d = ImageDraw.Draw(sheet)
    f, fb = font(17), font(24)
    d.text((10, 10), "test — training style", fill="black", font=fb)
    d.text((W + 40, 10), "hard — unseen style", fill="black", font=fb)
    y = 50
    for k, how in HOW.items():
        for c, split in enumerate(("test", "hard")):
            e = first(split, k)
            x = c * (W + 30)
            sheet.paste(e["image"], (x, y))
            q = e["question"].split("mm. ")[1].split(" Think")[0]
            d.text((x + 5, y + H + 4), q, fill="black", font=f)
            d.text((x + 5, y + H + 28), f"answer = {e['answer']:g}   ({how})", fill=(0, 90, 180), font=f)
        d.line((0, y + H + cap - 6, 2 * W + 30, y + H + cap - 6), fill=(200, 200, 200))
        y += H + cap
    os.makedirs("docs", exist_ok=True)
    sheet.save("docs/samples.png", optimize=True)


if __name__ == "__main__":
    main()
