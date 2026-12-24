# Synthetic drawings of machined parts

`dimbench_rfq/v3.py` draws a random part as a workshop drawing on an A3 sheet: `make(split, i)` returns the picture, a question and the answer.

- Parts are solids built with CadQuery. A milled block has one corner at the origin: x along its length, y along its width, z up. The front is y = 0.
- A block is drawn in three views: from the front, from above and from one side. `draw_block` places them and adds sizes, hole callouts and marks.
- `projection` is `"first"` or `"third"`. The two conventions put the views in different places (ISO 5456-2).
- `dimbench_rfq/sheet.py` has the drawing tools and an older generator. Data that is already published was made with it, so it stays as it is.
