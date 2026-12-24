Read `/app/README.md` first. Write `/app/weak_spots.py` with a function that finds hidden weak spots in the results of a model:

```python
def find(rows):
    """rows: list of {"id": str, "kind": str, "ok": bool, "meta": {feature: value}}"""
    return [{"kind": "pitch", "feature": "holes"}]
```

A weak spot is a kind of question where the model is right much more often for some values of one feature than for the others:

- For a number, the good and the bad side are divided by one or two limits: more than 3, less than 12.5, or exactly 3 out of 2, 3, 4, 5 and 6.
- For text and true/false, some of the values are good and the rest are bad.
- Each side has at least 20 questions, and the shares of right answers differ by 0.5 or more.

What `find()` returns:

1. One entry for each weak spot, with the kind and the feature. At most one entry per kind.
2. An empty list if there is no weak spot. Some kinds are just harder than others, and small groups differ by chance. Neither is a weak spot.
3. If several features go together, for example the number of holes and the width, name the one that separates right from wrong best.

We will run it on hundreds of result files that you have not seen, from 200 to 1,200 questions each, with other kinds and other features. It
passes if

- at least 95% of the files without a weak spot give an empty list,
- at least 90% of the files with one or two weak spots give exactly those, no more and no less,
- one file takes less than 5 seconds on average.

A value can be missing (`null`, or no such key). Python 3.12 with NumPy. There is no internet access. `find()` must not print anything and must
give the same result every time. Change nothing else in `/app`.
