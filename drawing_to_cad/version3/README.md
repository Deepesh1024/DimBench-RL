# Drawing to CAD, version 3

The model now builds six more part types: slotted plates, flanges, bushings, L-brackets, stepped blocks and small hubs, on top of blocks and
shafts. It also reads inch sheets and section views, and it no longer mirrors blocks on first-angle drawings. All drawings are synthetic. On the
one real drawing that was tried, it is still wrong.

The questions, the test sets and the pass marks were fixed before training: [`PREREG.md`](PREREG.md).

![A test drawing that version 3 got exactly right](example.png)

## Results (24 December 2026)

One answer per drawing. **Exact** means less than 0.01% wrong material. **Detail** is 1 for the right part and 0 for its plain stock. 95% ranges in brackets.

| part type | drawings | version 3, exact | version 3, detail | version 2, exact |
|---|---|---|---|---|
| milled block | 80 | **43** | 71.4% | 37 |
| turned shaft | 40 | **34** | 97.6% | 32 |
| slotted plate | 40 | **19** | 63.7% | 0 |
| flange | 40 | **29** | 92.7% | 0 |
| bushing | 40 | **29** | 85.6% | 0 |
| L-bracket | 40 | **28** | 92.3% | 0 |
| stepped block | 40 | **20** | 86.6% | 0 |
| small hub | 40 | **33** | 91.8% | 0 |
| all trained types | 360 | **235, 65%** (60 to 70) | | 69 |
| U-bracket, never trained | 40 | 0 | 53.7% | 0 (detail 3.3%) |

Version 2 was only trained on blocks and shafts, so its zeros on the other types are expected. Both models see the corrected sheets here, and version 2
is asked with its own question. On the older sheets it was made for, version 2 gets 74 of the 120 blocks and shafts.

| set before training | answer | |
|---|---|---|
| H1 it learns the five new types | yes | 125 of 200 exact against 0, p = 5e-38 |
| H2 it keeps blocks and shafts | yes | 77 of 120; version 2 had 74 on its own sheets, at least 68 were needed |
| H3 it does better on a type it never saw | yes | U-bracket: detail 53.7% against 3.3%, p = 1e-5. None of the 40 is exact |
| H4 it learns the small hub | yes | 33 of 40 against 0, p = 2e-10 |
| H5 eight tries with a check beat one answer | yes | 219 of 320 exact against 202, p = 0.0076 |

**Eight tries.** `redraw.py` builds an answer, draws its views and tests whether every line lies on the drawing. It does not know the right part. The
first of eight answers that passes is taken, or else the plain answer. That helps on six of the seven types it was tried on, but stepped blocks go from 20
to 17. Of the answers that passed, 218 of 283 are exact. For 77 of the 360 drawings none of the eight passed. The hubs were not part of this test.

**First-angle drawings.** Versions 1 and 2 learned a mirrored top view ([why](../README.md#mirrored-top-views)). Version 3 was trained on corrected sheets: it gets 23 of 43
first-angle blocks exactly right, and 20 of 37 third-angle ones.

**One real drawing.** A pulley hub from the [Jubilee](https://github.com/machineagency/jubilee) project (Joshua Vasquez, CC BY 4.0). Version 2 built a rectangular block. Version 3 builds
the right 19 mm disc, but puts the four screw holes in the wrong place. Two of its eight tries have every size and hole right and add a 1.6 mm edge break that the
part does not have. The hub type was modelled on this drawing, so this is an example and no evidence that the model reads real drawings.

`python table.py` prints these numbers from the saved scores. It builds nothing and runs no model-written code.

## Run it

```bash
pip install cadquery matplotlib pillow numpy scipy torch transformers peft

# the test drawings (the same seeds give the same drawings on a Mac; other systems have other fonts)
python make4.py test 240 tests/test4
python make4.py hubtest 40 tests/test4hub
(cd .. && python make_set.py --n 120 --out version3/tests/set2b --seed 79000000 --fixed)

# the training drawings: 6,250 of the five types, 1,250 hubs, 1,750 blocks and shafts
python make4.py train 6250 train4
python make4.py hub 1250 train4hub
(cd .. && python make_set.py --n 1750 --out version3/train4_old --seed 78200000 --train --fixed)
python make_data4.py

# training carries on from version 2, then the answers
python train4.py --lora lora_v2 --data data4 --out lora_v3 --hours 8
python answer4.py --lora lora_v3 --set tests/test4 --name r3_test4 --ask new
python answer4.py --lora lora_v3 --set tests/test4 --name r3_test4_x8 --ask new --samples 8

# scores: needs the drawings, and the true parts (tar -xJf tests/true_parts.tar.xz -C tests)
python report4.py results out
```

The answers are built by `part4.py`, which carries out a short list of drawing steps and refuses everything else. No model-written code is run.

Version 3 trained for 1,148 steps on 9,186 drawings, with 64 more kept out to follow it, in 310 minutes on a shared NVIDIA A100. No test part was used in training.

## Limits

- Eight part types, all from the generator that made the training drawings. The scores say nothing about real drawings.
- A part type it has not seen comes out roughly right at best, never exactly in this test.
- Slotted plates are the weakest trained type: 19 of 40.
- One training run, one seed.

## Files

The 4 in the names is the number of the data set. It has no other meaning.

| | |
|---|---|
| `parts4.py`, `sheets4.py`, `gen4.py`, `make4.py` | the part types, how they are drawn, and the maker of the sheets |
| `make_data4.py` | puts the training data together |
| `prompt4.py`, `train4.py`, `answer4.py` | the question, the training, the answers |
| `part4.py`, `score4.py`, `redraw.py`, `report4.py` | the safe builder, the score, the redraw check, the full report |
| `table.py` | prints the results above |
| `lock.py` | the fingerprint of a test set |
| `tests/`, `results/` | the test parts, every answer and every score |
