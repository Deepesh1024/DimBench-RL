Items of our benchmark are drawn on demand by `/app/drawings2.py`: `make(split, i)` returns a picture, a question and the answer. We draw the
`hard` items on one machine and compare results from another, so the same item must always be the same picture. It is not:

```python
a, b = make("hard", 3)["image"], make("hard", 3)["image"]
a.tobytes() == b.tobytes()   # False
```

Find the cause and fix it in `/app/drawings2.py`:

1. `make(split, i)` returns exactly the same item every time: in a new process, after any other calls, in any order, and when several threads
   draw items at the same time.
2. Calling `make()` does not change the state of Python's `random` or of `numpy.random`. Our training code uses both.
3. Hard sheets keep their scanned look. For each item the rotation, the blur, the strength of the noise, the JPEG quality and the paper tint
   stay what they are now. Only the noise pattern itself may differ from today. It is still independent noise in every pixel, and different
   items have different patterns.
4. `train` and `test` pictures do not change at all. Questions, answers, kinds, groups and `meta` do not change for any split.

Change only `/app/drawings2.py`. Python 3.12 with Pillow and NumPy. There is no internet access.
