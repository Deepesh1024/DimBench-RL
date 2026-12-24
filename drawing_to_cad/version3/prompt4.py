"""The question for all part types, and the two views of a drawing."""
from PIL import Image

ASK = ("Write a CadQuery program that builds the part in this drawing. The program works in mm; if the drawing is in inches, multiply its sizes by 25.4. "
       "For a block, plate or bracket, length is along X, width along Y and height along Z, with a corner at the origin. For a shaft or bushing, the axis is X and "
       "the left end is at X = 0. For a flange, hub or collar, the axis is Z and the base is at Z = 0. Drill tapped holes at the drill diameter. Put the solid in a variable called "
       "result. Reply with the code only. The second image is the same drawing turned 90 degrees, so that its sideways text can be read.")


OLD = ("Write a CadQuery program that builds the part in this drawing. Sizes are in mm. For a milled block, length is along X, width along Y, height along Z, with a corner "
       "at the origin. For a turned part, the axis is X and the left end is at X = 0. Drill tapped holes at the drill diameter. Put the solid in a variable called result. "
       "Reply with the code only. The second image is the same drawing turned 90 degrees, so that its sideways text can be read.")


def load(path):
    img = Image.open(path).convert("RGB")
    return [img, img.transpose(Image.Transpose.ROTATE_270)]  # a quarter turn clockwise
