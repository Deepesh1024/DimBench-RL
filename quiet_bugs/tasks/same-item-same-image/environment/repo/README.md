# Synthetic drawings of plates

`drawings2.make(split, i)` draws item `i` of a split (`train`, `test` or `hard`) and returns the picture, a question and the exact answer.
Nothing is stored: training and evaluation both call `make()` and rely on getting the same item every time.

`hard` sheets look like a scanned print: slight rotation, blur, pixel noise, JPEG and tinted paper (`_scan`).
