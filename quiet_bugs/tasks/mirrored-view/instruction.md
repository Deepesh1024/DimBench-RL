A machinist looked at our synthetic drawings and says that first-angle sheets of milled blocks are wrong: "In the view from above, the holes are
on the wrong side. If I drill from this drawing, I scrap the part." Third-angle sheets are fine.

The sheets come from `draw_block` in `/app/dimbench_rfq/v3.py`. Find out what is wrong with first-angle sheets and fix it, so that:

1. The view from above shows the block as you see it from above. It is not a mirror image.
2. The views are where first angle puts them: the view from above straight below the front view, the view from the left to the right of the front
   view, level with it.
3. Every size still measures what it says, from the left edge and from the front edge of the block (x = 0 and y = 0). Dimension lines do not run
   through a view or leave the sheet.
4. Every callout still points at its feature, on the hole's edge or on the cut corner.
5. The same sizes and the same hole table are printed as before, and texts do not overlap more often than today (`Sheet3.clash()`).
6. Third-angle sheets and turned shafts do not change by a single pixel.

Change only `/app/dimbench_rfq/v3.py`, and keep the names and arguments of its functions and classes. Python 3.12 with CadQuery, Matplotlib, NumPy
and Pillow. There is no internet access.

A quick look at one sheet:

```python
import random
from dimbench_rfq import v3
from dimbench_rfq.parts import sample
r = random.Random(101); c = v3.Conv(r, "extract_holes"); part = sample("block", r)
sheet, scale, holes, box = v3.draw_block(part, v3.solid_of(part, c), "first", c)
sheet.image().save("sheet.png")
```
