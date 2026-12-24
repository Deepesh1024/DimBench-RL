# Drawing to CAD

A 4B model that looks at a machining drawing and writes the [CadQuery](https://github.com/CadQuery/cadquery) program that builds
the part. Version 3 knows eight part types and gets 235 of 360 new synthetic drawings exactly right (65%). It does not work on real drawings yet.

Model: [deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora](https://huggingface.co/deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora),
a LoRA adapter for the [DimBench reading model](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo). The model page has
the code to use it.

![A test drawing that version 3 got exactly right](version3/example.png)

## Version 3 (24 December 2026)

| | drawings | version 3, exact | version 2, exact |
|---|---|---|---|
| blocks and shafts | 120 | **77** | 69 |
| five new types: slotted plates, flanges, bushings, L-brackets, stepped blocks | 200 | **125** | 0 |
| small hubs, also new | 40 | **33** | 0 |
| U-brackets, never trained | 40 | 0 | 0 |

Version 2 was never trained on the new types. On the older sheets it was made for, it gets 74 of the 120 blocks and shafts. With eight tries and a check that
needs no answer key, version 3 goes from 202 to 219 of the 320 blocks, shafts and five new types.

On the one real drawing that was tried, a pulley hub, version 3 is still wrong: the right disc, with four holes in the wrong place.

All results by type, the tests set before training, the code and every answer: [`version3/`](version3/README.md).

The rest of this page is about versions 1 and 2.

## Versions 1 and 2: results

**Known problem of versions 1 and 2, found on 24 December 2026: blocks on first-angle drawings can come out mirrored.** Their training sheets showed the
top view as a mirror image, so on a real first-angle drawing they can put holes and pockets on the wrong side. Version 3 was trained on corrected sheets.
[Details below](#mirrored-top-views).

![A test drawing that version 2 got exactly right](example.png)

120 drawings that neither version was trained on or tuned with: 80 milled blocks and 40 turned shafts. One greedy answer each. Every
program was run and its solid compared with the true one.

| | version 2 | version 1 |
|---|---|---|
| program builds a solid | **99%** | 98% |
| overall size right | **90%** | 72% |
| detail (95% range) | **78.3%** (71 to 85) | 50.6% (42 to 59) |
| exactly right | **74 of 120** | 40 of 120 |
| exactly right, blocks | **42 of 80** | 18 of 80 |
| exactly right, shafts | **32 of 40** | 22 of 40 |

On the first 60 test drawings, whose mistakes led to version 2, it went from 13 to 27 exact parts (detail 35.9% to 68.6%). The
reading model it starts from and the untrained Qwen3-VL-4B get none of those 60 right.

**Detail** is 1 for the right part and 0 for its plain stock, a block or cylinder with no features. It is also 0 for an empty answer.
**Exact** means that the wrong material, extra plus missing, is less than 0.01% of the part. Plain overlap is misleading here: the stock alone already overlaps the true parts by 82%.

`python table.py` prints these numbers from the saved scores, without running any model-written code.

## What changed between the versions

Version 1 wrote valid programs but misread numbers, above all those printed sideways. Version 2 sees every drawing twice, the second
time turned 90 degrees, so that text is upright. On the 80 blocks:

| read correctly | version 1 | version 2 |
|---|---|---|
| length (usually printed upright) | 92% | 95% |
| width (usually printed sideways) | 86% | 98% |
| height (usually printed sideways) | 85% | 94% |
| hole positions across | 62% | 89% |
| hole positions up | 52% | 77% |

Version 2 was also trained for longer, so part of the gain comes from that. The two changes were not tested apart.

## Checks on the scorer

- The correct programs score 100% on all 120 parts, and plain stock scores 0%.
- For two nearly identical solids the geometry kernel sometimes says they have nothing in common. `solids.py` therefore checks its
  answer against 600 random points.
- Correction, 24 December 2026: "exact" first meant a detail of at least 0.99, and this page said 78 of 120 for version 2 and 42 for version 1.
  That rule was too soft: it passed four shafts of version 2 with one small mistake each, such as a missing cross hole or a groove 2 mm off. With
  the strict rule the counts are 74 and 40. On the first 60 drawings version 2 goes from 28 to 27. The detail scores do not change.
- Correction: detail was first compared with plain stock only, so on thin shafts an almost empty answer could earn points. With that
  fixed, version 1 went from 37.4% to 35.9% on the first 60 drawings. The exact parts did not change.

## Mirrored top views

On first-angle sheets the top view lies under the front view, with the front edge of the part at the bottom. The generator drew it
flipped, with the front edge next to the front view, which is a mirror image. The side view was right, so these sheets contradict
themselves. Third-angle sheets and turned shafts were drawn correctly.

- It concerns about half of the training blocks, 43 of the 120 test drawings and 22 of the first 60. On all 43 the mirror image is a
  different part.
- Version 2 gets 23 of those 43 exactly right, and 51 of the other 77. The 23 match the part that the sheet was made from. Someone who
  reads the top view by the standard would build its mirror image.
- On corrected sheets of the same 120 parts version 2 gets 69 exactly right instead of 74.
- `make_set.py` still draws the sheets this way, so that these test sets can be redrawn exactly. With `--fixed` it draws them as the standard says; version 3
  was trained and tested on such sheets.
- The first-angle block and flange sheets of DimBench-RFQ have the same mirrored view. Its questions ask for printed text, sizes and
  counts, never for the side a hole is on, so its answers and scores do not change.

## Run it

```bash
pip install cadquery matplotlib pillow numpy torch transformers peft

# the drawings (the same seeds give the same drawings on a Mac; other systems have other fonts)
python make_set.py --n 60  --out tests/set1 --seed 77000000
python make_set.py --n 120 --out tests/set2 --seed 79000000
python make_set.py --n 2400 --out train --seed 78000000 --train
python make_set.py --n 2400 --out train_more --seed 78100000 --train
python make_data_v2.py

# training: version 1 with one view, then version 2 with two
python train_v1.py --model deep1024/dimbench-rfq-qwen3-vl-4b-grpo --out lora_v1 --hours 1 --no-merge
python train_v2.py --lora lora_v1 --data data_v2 --out lora_v2 --hours 2.5

# answers, then scores
python answer.py --model deep1024/dimbench-rfq-qwen3-vl-4b-grpo --lora lora_v2 --views 2 --name v2_set2 --set tests/set2
python score.py --set tests/set2 --codes results/codes_v2_set2.jsonl
```

`score.py` runs code written by a model. Its time limit is not a sandbox, so use it only on a throwaway machine such as a Colab
session. If you did not draw the test sets yourself, unpack the true parts first with `tar -xJf tests/true_parts.tar.xz -C tests`.

Version 1 trained for 187 steps on 1,496 drawings (41 minutes) and version 2 for 408 more on 3,264 new ones (115 minutes), on one
shared NVIDIA A100. No test part was used in training.

## Limits of versions 1 and 2

- Two part types only: milled blocks (holes, one pocket, corner chamfers or fillets) and turned shafts (steps, one groove, one cross
  hole).
- Blocks on first-angle drawings can come out [mirrored](#mirrored-top-views).
- Training and test drawings come from the same generator. The scores say nothing about real drawings, scans or other drawing styles.
- 180 test drawings in all, one training run, one seed.

Do not make parts from its output without checking them against the drawing.

## Files

| | |
|---|---|
| `version3/` | everything for version 3 |
| `make_set.py`, `programs.py` | draw the sheets and write the program for each part |
| `make_data_v2.py` | puts together the training data of version 2 |
| `prompt.py` | the question and the two views |
| `train_v1.py`, `train_v2.py` | the two trainings |
| `answer.py` | writes the model's answers; runs none of them |
| `score.py`, `solids.py` | build each answer and compare it with the true part |
| `table.py` | prints the results above |
| `tests/` | the 180 test parts: their sizes, and the true solids as STEP files |
| `results/` | every answer, and the score of each answer of versions 1 and 2 |
