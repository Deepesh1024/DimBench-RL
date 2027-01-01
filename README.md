<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=190&color=0:0d1117,55:4c1d95,100:7c3aed&text=DimBench-RL&fontColor=ffffff&fontSize=50&fontAlignY=36&desc=Teaching%20small%20vision-language%20models%20to%20read%20engineering%20drawings&descSize=16&descAlignY=58" alt="DimBench-RL: teaching small vision-language models to read engineering drawings" width="100%"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=19&duration=3200&pause=900&color=A78BFA&center=true&vCenter=true&width=680&lines=38+new+real+drawings%3A+92.9%25;58+other+real+drawings%3A+85.2%25+vs+Qwen3-VL-8B%27s+59.6%25;Tolerance+frames%3A+85.7%25+vs+55.3%25;Drawing+to+CadQuery%3A+235+of+360+parts+exact;Its+mistakes+are+listed+too" alt="38 new real drawings: 92.9%. 58 other real drawings: 85.2% vs Qwen3-VL-8B's 59.6%. Tolerance frames: 85.7% vs 55.3%. Drawing to CadQuery: 235 of 360 parts exact. Its mistakes are listed too."/>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb"><img src="https://img.shields.io/badge/Try%20it%20free-Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Try the model free in Google Colab"/></a>
  <a href="https://huggingface.co/deep1024/DimReader-8B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-DimReader--8B-FF9D00?style=for-the-badge" alt="Model on Hugging Face: DimReader-8B"/></a>
  <a href="https://huggingface.co/deep1024/DimReader-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-DimReader--4B-FF9D00?style=for-the-badge" alt="Model on Hugging Face: DimReader-4B"/></a>
  <a href="https://huggingface.co/datasets/deep1024/dimbench-rfq"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-dimbench--rfq-FFD21E?style=for-the-badge" alt="Dataset on Hugging Face: dimbench-rfq"/></a>
  <a href="https://huggingface.co/deep1024/DimReader-CAD-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-DimReader--CAD--4B-FF9D00?style=for-the-badge" alt="Model on Hugging Face: DimReader-CAD-4B"/></a>
  <a href="https://huggingface.co/deep1024/DimReader-GDT-8B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-DimReader--GDT--8B-FF9D00?style=for-the-badge" alt="Model on Hugging Face: DimReader-GDT-8B"/></a>
  <a href="https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/dimbench_rfq"><img src="https://img.shields.io/badge/lmms--eval-dimbench__rfq-2563EB?style=for-the-badge" alt="Task in lmms-eval: dimbench_rfq"/></a>
  <a href="https://dimbench-rl.vercel.app"><img src="https://img.shields.io/badge/website-dimbench--rl.vercel.app-111827?style=for-the-badge" alt="Website: dimbench-rl.vercel.app"/></a>
  <a href="https://cadglance.vercel.app"><img src="https://img.shields.io/badge/app-CADGlance%20workspace-F47A35?style=for-the-badge" alt="App: CADGlance RFQ workspace"/></a>
</p>

<p align="center">
  <a href="RESULTS_RFQ.md"><img src="https://img.shields.io/badge/Qwen3--VL-2B%20%C2%B7%204B%20%C2%B7%208B-7C3AED?style=for-the-badge" alt="Qwen3-VL 2B, 4B, 8B"/></a>
  <a href="docs/ROUND1.md"><img src="https://img.shields.io/badge/GRPO%20%2B%20DPO-TRL-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="GRPO and DPO with TRL"/></a>
  <a href="docs/ROUND1.md#serving-the-grpo-model-vllm-034-one-l40s-dec-2026"><img src="https://img.shields.io/badge/served%20with-vLLM-30A2FF?style=for-the-badge" alt="Served with vLLM"/></a>
  <a href="RESULTS_3D.md"><img src="https://img.shields.io/badge/CAD-CadQuery%20%C2%B7%20OpenCascade-0EA5E9?style=for-the-badge" alt="CAD with CadQuery and OpenCascade"/></a>
  <a href="PREREG_RFQ.md"><img src="https://img.shields.io/badge/hypotheses-pre--registered-16A34A?style=for-the-badge" alt="Hypotheses pre-registered"/></a>
  <img src="https://img.shields.io/badge/NVIDIA-L40S%20%C2%B7%20A100-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="Trained on one NVIDIA L40S and a shared A100"/>
</p>

**Open models that read engineering drawings and return JSON.** Give DimReader an image of a 2D machining drawing and it extracts the title
block (part number, material, finish, revision), the printed sizes and tolerances, hole and thread callouts, radii, the hole table and the
stock size, which is the data a shop needs to quote a part. When a field is not on the drawing it should answer `null` instead of guessing.

## Latest results (31 December 2026)

<img src="docs/assets/latest-results.svg" alt="Grouped bar chart. 58 real drawings: Qwen3-VL-8B 59.6%, DimReader-4B v2 85.5%, DimReader-8B v2 85.2%. Tolerance frames on 25 real NIST sheets: Qwen3-VL-8B 55.3%, DimReader-8B v2 85.7%. DimBench-RFQ test: 81.9%, 94.8%, 94.9%. DimBench-RFQ hard: 70.6%, 82.5%, 89.5%." width="100%"/>

| model | 38 new real drawings | 58 other real drawings | DimBench-RFQ `test` | DimBench-RFQ `hard` | reads GD&T |
|---|---|---|---|---|---|
| [**DimReader-8B v2**](https://huggingface.co/deep1024/DimReader-8B) | **92.9%** | 85.2% | **94.9%** | **89.5%** | yes |
| [DimReader-8B v1](https://huggingface.co/deep1024/DimReader-8B/tree/main/v1) | 79.2% | 86.1% | 94.6% | 89.3% | yes |
| [DimReader-4B v2](https://huggingface.co/deep1024/DimReader-4B/tree/main/v2) | not run | 85.5% | 94.8% | 82.5% | no |
| Qwen3-VL-8B, as released | not run | 59.6% | 81.9% | 70.6% | |

- **Scores give partial credit:** a drawing with 9 of 10 values right counts as 90%. Only 8 of the 38 new drawings came back without a mistake,
  so check every value before you quote or make a part.
- **DimReader-8B v2 learned from 129 real drawings** of 14 open projects, next to generated ones. The 38 drawings are from 7 other projects.
  Part of its gain there is learning new questions, which ask for radii and stacked tolerances. On the 58 others there is no clear difference
  between the three DimReader models (8B v2 against 4B v2: -0.3 points, 90% range -4.3 to +3.7).
- **Which one to take:** DimReader-4B v2 is half the size, with no clear difference on the 58 real drawings. Take DimReader-8B for tolerance frames, radii or unusual sheets.
- The real drawings are not public. No model was trained on them. Limits and full tables are on the [model page](https://huggingface.co/deep1024/DimReader-8B).

Try DimReader-4B v2 on your own drawing in the [online demo](https://deep1024-dimbench-rl-demo.hf.space/?tab=places), or see the
[website](https://dimbench-rl.vercel.app). [Colab](https://colab.research.google.com/github/Deepesh1024/DimBench-RL/blob/main/demo.ipynb) runs v1 on a free T4 GPU. For a whole
request for quotation there is [CADGlance](https://cadglance.vercel.app) ([source](https://github.com/Deepesh1024/cad-glance)): it reads the drawing,
checks it against the customer's 3D model and maps the quote onto the part.

## What is in here

Machine shops get requests for quotation as PDF drawings. Someone has to read each one: the part's size, every hole, the tolerances, the
material and the finish. This project asks whether small open models (Qwen3-VL, 2B to 8B parameters) can learn to do that reading. Most of the
training drawings are generated from CAD parts, so every answer is known exactly and can be checked automatically.

| | what it does | where |
|---|---|---|
| **DimReader-8B** | reads drawings and tolerance frames (GD&T) | [model](https://huggingface.co/deep1024/DimReader-8B) |
| **DimReader-4B** | reads drawings, half the size | [model](https://huggingface.co/deep1024/DimReader-4B) |
| **DimReader-CAD-4B** | writes the [CadQuery](https://github.com/CadQuery/cadquery) program of a simple part from its drawing: 235 of 360 new synthetic drawings exactly right, not ready for real ones | [model](https://huggingface.co/deep1024/DimReader-CAD-4B), [`drawing_to_cad/`](drawing_to_cad/README.md) |
| **DimReader-GDT-8B** | the first GD&T model, 79.1% on the NIST sheets where DimReader-8B v2 now has 85.7% | [model](https://huggingface.co/deep1024/DimReader-GDT-8B), [`RESULTS_GDT8B.md`](RESULTS_GDT8B.md) |
| **DimBench-RFQ** | the benchmark: 5,000 drawings per version with exact answer keys and a held-out `hard` split | [dataset](https://huggingface.co/datasets/deep1024/dimbench-rfq), [lmms-eval task](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/dimbench_rfq) |
| **Quiet bugs** | five coding tasks for AI agents where nothing crashes and the result is wrong | [`quiet_bugs/`](quiet_bugs/README.md) |

## How it works

```mermaid
flowchart LR
    G["🛠️ Generator<br/>CAD part + parameters"] --> D["📐 Drawing<br/>PNG sheet"]
    G --> K["🔑 Answer key<br/>JSON"]
    D --> M["🤖 Qwen3-VL<br/>reads the drawing"]
    M --> A["📝 Answer<br/>JSON"]
    A --> S{"✅ Scorer<br/>partial credit<br/>per field"}
    K --> S
    S -- reward --> R["🔁 GRPO update"]
    R --> M
    classDef purple fill:#4c1d95,stroke:#a78bfa,color:#fff
    classDef dark fill:#161b22,stroke:#30363d,color:#e6edf3
    class M,R purple
    class G,D,K,A,S dark
```

Every synthetic result is measured on 500 drawings the model never saw. Most experiments also have a `hard` split
in a drawing style or part family that never appears in training. For the main experiments the hypotheses were
written down before training ([`PREREG_3D.md`](PREREG_3D.md), [`PREREG_RFQ.md`](PREREG_RFQ.md)).

## The drawings

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/samples_v2.png" alt="2D plate drawings: training style on top, unseen scanned style below"/><br/><sub><b>2D plates.</b> Training style (top) and the unseen scanned style used only for testing (bottom).</sub></td>
    <td width="50%" align="center"><img src="docs/samples_3d.png" alt="DimBench-3D: drawings of a plate, an L-bracket and the held-out stepped block, and the 3D matching task"/><br/><sub><b>DimBench-3D.</b> Every part is a CAD solid, so the drawing, the isometric views and the STEP file always agree.</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/parts_3d.png" alt="Shaded renders of one 3D part per family" width="85%"/><br/><sub><b>The 3D part families.</b> A plate, an L-bracket, and the stepped block that is held out for testing.</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/samples_rfq.png" alt="Quotation drawings: milled block, turned shaft, and the hard split's unseen flange and scanned DIN sheet" width="85%"/><br/><sub><b>Quotation drawings.</b> Milled blocks and turned shafts for training; flanges and a scanned bilingual DIN sheet only in <code>hard</code>.</sub></td>
  </tr>
</table>

## What we found along the way

These findings come from the earlier rounds, up to DimReader-4B v1 (December 2026). The newest scores are [at the top](#latest-results-31-december-2026).

<img src="docs/assets/small-beats-big.svg" alt="Grouped bar chart. 2D plates, training style: Qwen3-VL-4B 70.0%, Qwen3-VL-8B 71.4%, our earlier 4B for plates 81.6%. 2D plates, unseen style: 45.2%, 59.0%, 51.6%. Quotation drawings test: 79.6%, 82.0%, and DimReader-4B 90.0%. Quotation drawings hard: 64.7%, 71.8%, 72.3%. Real drawings: 81.7%, 80.9%, 87.7%." width="100%"/>

**1. On the kind of drawing it trained on, our 4B v1 beats Qwen3-VL-8B, twice its size.** This held in every round: by 10
points on 2D plates, and by 8 points on quotation drawings with partial credit (90.0% vs. 82.0%, p = 1e-05). The
trained model also writes shorter answers.

**2. The gain shrinks on anything training left out.** On a new sheet style Qwen3-VL-8B catches up (quotation
drawings, 72.3% vs. 71.8%) or stays ahead (2D plates, by 7 points). On a part family the model never saw (turned
flanges), it leaves the large centre bore out of the hole table, because no training part had one. Adding large
bores to rectangular blocks did not fix this.

**3. The model learns whatever the reward pays for, including shortcuts.** With a reward for the final number
only, it learned a spacing rule that is right only for 3-hole plates. On a "does this drawing match the CAD file?"
task it learned to answer "no difference", which was right half the time. For that reason the current benchmark
scores every field separately, charges every invented field and holds out whole part families.

<img src="docs/assets/invented-fields.svg" alt="Bar chart of invented title-block values on real drawings, out of 53 empty fields. Original question: Qwen3-VL-4B 33, Qwen3-VL-8B 41, our run 1 32. Question asking for null: Qwen3-VL-4B 12, Qwen3-VL-8B 8, our run 1 11, DimReader-4B 4." width="100%"/>

**4. On real drawings, the first problem was not reading but inventing.** On 10 real machining drawings from
open-hardware projects, all models filled empty title-block fields (finish, revision, tolerance) with nearby text.
For a quotation, inventing a value is worse than leaving it blank. Training on blank fields and decoy text cut
invented values from 32 of 53 to 4. It also put DimReader-4B v1 ahead of Qwen3-VL-4B on the real set (87.7%
vs. 81.7%, p = 0.008). Simply asking for `null` did most of the work for every model, though.

**5. On 34 new real drawings, labelled and pre-registered before any model saw them, DimReader-4B v1 still beats
Qwen3-VL-8B** (63.9% vs. 57.5%, p = 0.019) and Qwen3-VL-4B (57.9%, p = 0.0002). All of the gain is in hole
tables (68% vs. 36-41%); title, callout and envelope scores barely move, and the training on blank fields adds
nothing measurable over the first run. These drawings are much harder than the first 12: every model lists plain
dimensions as callouts, and on sheets with no projection symbol every model answers "first".

**6. Showing the drawing twice helps it build the part.** The drawing-to-CAD model misread numbers printed sideways. Its second
version also sees the drawing turned 90 degrees, and trained for longer: exact parts went from 40 to 74 of 120. The two changes
were not tested apart. The third version was trained on six more part types: it gets 125 of 200 parts of five new types and 33 of 40 small hubs exactly
right, and keeps the old ones, 77 of 120 ([details](drawing_to_cad/version3/README.md)).

**7. It runs cheaply.** Served with vLLM on one L40S, the 2B model keeps its offline accuracy. At 16 parallel
requests it handles 16 drawings a second with 95% of answers back within 1.4 s.

## Results of the earlier rounds

| benchmark | metric | our 4B, v1* | Qwen3-VL-4B | Qwen3-VL-8B | details |
|---|---|---|---|---|---|
| 2D plates v2, training style / unseen style | exact answers | **81.6%** / 51.6% | 70.0% / 45.2% | 71.4% / **59.0%** | [round 1](docs/ROUND1.md#v2-harder-drawings-qwen3-vl-4b-and-8b-one-l40s-dec-2026) |
| 3D CAD parts, test / unseen part family | exact answers | **36.4%** / **38.4%** | 24.2% / 23.6% | 23.4% / 16.8% | [`RESULTS_3D.md`](RESULTS_3D.md) |
| quotation drawings, test / hard | partial credit | **90.0%** / **72.3%** | 79.6% / 64.7% | 82.0% / 71.8% | [`RESULTS_RFQ.md`](RESULTS_RFQ.md) |
| real drawings, 35 questions | partial credit | **87.7%** | 81.7% | 80.9% | [`RESULTS_REAL.md`](RESULTS_REAL.md) |
| real drawings set 2, 113 unseen questions | partial credit | **63.9%** | 57.9% | 57.5% | [`RESULTS_REAL.md`](RESULTS_REAL.md#real-set-2-34-new-drawings-labelled-before-any-model-saw-them-10-dec-2026) |

\* DimReader-4B v1 in the quotation and real-drawing rows. The plates and CAD-part rows are earlier models of ours, each trained for that
task. All of them started from Qwen3-VL-4B. The two Qwen columns are the models as Qwen released them.

<details>
<summary><b>How to read this table</b></summary>
<br/>

- **3D row:** always giving each task's most common answer scores 22.4% / 27.6% there, so Qwen3-VL-8B is at
  chance level. Much of the trained model's lead comes from the two matching tasks, where it is itself at or below
  chance. The real reading gains are hole counting and sizes that are not printed
  ([details](RESULTS_3D.md#where-the-gain-over-the-8b-comes-from)).
- **Real-drawing rows:** the 35-question set is the 12 sheets on which the blank-field problem was found, so it is
  not a clean test. Set 2 is: 34 sheets from 6 other projects, labelled and pre-registered before any model ran.
  Its scores are on the labels as committed before the run; two label errors found afterwards are corrected in
  the write-up and change no conclusion.
- **All rows:** one training run with one seed. Significance comes from paired tests on the same items (sign-flip
  permutation for partial credit, exact McNemar for exact answers).

</details>

Drawing to CAD is a different task with its own score, so it is not in this table. See [`drawing_to_cad/`](drawing_to_cad/README.md).

## What's next

- [x] **A real test set labelled before any model sees it:** set 2, 113 questions from 34 drawings.
- [ ] **Exact text from the PDF, or OCR for scans,** given to the model with the image, so small digits are copied
  rather than read from pixels. The first user test misread `Ø2.00` as `Ø3.00` ([`USER_TEST_1.md`](USER_TEST_1.md)).
  Checking the answers against the PDF text afterwards is built ([CADGlance](https://github.com/Deepesh1024/cad-glance)),
  but on clean CAD PDFs it moves accuracy by under a point ([`PDF_CHECK.md`](PDF_CHECK.md)).
- [x] **Real drawings in the training:** 129 since DimReader-8B v2.
- [ ] **Many more projects:** those 129 drawings come from only 14 projects, and new projects matter more than more sheets.
- [ ] **Knowing when it is wrong:** the models can't yet say which value they are unsure of.
- [ ] **Real drawing habits in the generator:** ordinate dimensions, one callout per hole instead of `4X`, depth
  symbols, and dimensions on jogged leaders. These caused the callout and hole-table errors on the real set.
- [ ] **The flange gap:** round bored parts in training, or a question that asks for the centre bore outright.
- [x] **Drawing to CAD beyond two part types:** eight part types since v3.
- [ ] **Drawing to CAD on real drawings,** and on part types it was not trained on.
- [ ] **Later stages of the quoting workflow,** after reading: checking a drawing against its CAD file, choosing
  the process and its risks, then sequencing operations and estimating cycle time
  ([`docs/ROADMAP_R2.md`](docs/ROADMAP_R2.md)).

## The work in order

| | round | what changed | write-up |
|---|---|---|---|
| 1️⃣ | v1 | 2D plates and Qwen3-VL-2B; GRPO beat DPO, but two-thirds of the gain was the model learning to answer within its token budget | [`docs/ROUND1.md`](docs/ROUND1.md#v1-one-plate-style-qwen3-vl-2b) |
| 2️⃣ | v2 | harder plates with GD&T and scanned sheets; 4B and 8B | [`docs/ROUND1.md`](docs/ROUND1.md#v2-harder-drawings-qwen3-vl-4b-and-8b-one-l40s-dec-2026) |
| 🚀 | serving | the v1 model behind a vLLM endpoint, with throughput, latency and per-request logging | [`docs/ROUND1.md`](docs/ROUND1.md#serving-the-grpo-model-vllm-034-one-l40s-dec-2026) |
| 🧊 | 3D | parts built as CAD solids, so the drawing, the 3D views and the STEP file always agree | [`RESULTS_3D.md`](RESULTS_3D.md), [`docs/ROUND1.md`](docs/ROUND1.md#dimbench-3d-drawings-isometric-views-and-step-files-from-real-cad-solids) |
| 📋 | RFQ | quotation drawings (blocks, shafts, flanges), JSON answers with partial credit | [`RESULTS_RFQ.md`](RESULTS_RFQ.md), [`docs/DIMBENCH_RFQ.md`](docs/DIMBENCH_RFQ.md) |
| 🏭 | real | 10 real open-hardware drawings, a second run that trains `null` for blank fields, then 34 new drawings labelled and pre-registered before any model saw them | [`RESULTS_REAL.md`](RESULTS_REAL.md) |
| 🧪 | upstream | DimBench-RFQ added to lmms-eval as the `dimbench_rfq` task | [lmms-eval #1810](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1810) |
| 👤 | user test | a SolidWorks-certified robotics engineer runs the public demo on his own sheet-metal drawing: 11 of 14 dimensions read, no shaft invented, small digits and isometric dimensions still wrong; his advice is to take CAD files as input | [`USER_TEST_1.md`](USER_TEST_1.md) |
| 🔍 | software | [CADGlance](https://github.com/Deepesh1024/cad-glance): a one-page app that reads a drawing with the model and checks every printed value against the PDF's text; the check measured on both real sets | [`PDF_CHECK.md`](PDF_CHECK.md) |
| 📏 | GD&T | a model for tolerance frames, 55.3% to 79.1% on 25 real NIST sheets | [`RESULTS_GDT8B.md`](RESULTS_GDT8B.md) |
| 🎯 | v2 models | about 8,000 harder drawings, then 129 real ones: DimReader-4B v2, DimReader-8B v1 and v2 | [DimReader-4B](https://huggingface.co/deep1024/DimReader-4B), [DimReader-8B](https://huggingface.co/deep1024/DimReader-8B) |
| 📦 | drawing to CAD | a LoRA on the reading model that writes the CadQuery program of a part; 235 of 360 new synthetic parts of eight types exactly right | [`drawing_to_cad/`](drawing_to_cad/README.md) |

## Running it

**Score a model** with [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), which has DimBench-RFQ built in
(test and hard splits, same scorer as this repository):

```bash
python -m lmms_eval --model qwen3_vl --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct \
  --tasks dimbench_rfq --batch_size 1
```

Qwen3-VL-4B-Instruct scores 79.2 on test and 61.2 on hard there, within a point of the 78.5 and 62.0 in
[`RESULTS_RFQ.md`](RESULTS_RFQ.md). The small gap comes from lmms-eval's default system prompt and image size.

<details>
<summary><b>Train and evaluate on quotation drawings</b></summary>
<br/>

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
bash run_rfq.sh data        # 4000 train / 500 test / 500 hard drawings in outrfq/ (needs CadQuery)
bash run_rfq.sh baselines   # Qwen3-VL 2B / 4B / 8B as released -> results_rfq/summary.md
MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_rfq bash run_rfq.sh grpo
```

Earlier rounds use `run_l40.sh` (v1), `run_v2.sh` (v2) and `run_3d.sh` (3D); see [`docs/ROUND1.md`](docs/ROUND1.md).
The charts above are drawn by `python make_charts.py docs/assets`.

</details>

The earlier rounds ran on one NVIDIA L40S (48 GB). Drawing to CAD, the GD&T model, DimReader-4B v2 and both DimReader-8B versions were trained on a shared A100. A 4B GRPO run of 400 steps takes about 4 hours. For the earlier rounds every model answer
is saved next to its score in `results_*/outputs_*.jsonl`, so those numbers can be checked against what the
model actually wrote.

## Licence

The code is under the [MIT licence](LICENSE). The [dataset](https://huggingface.co/datasets/deep1024/dimbench-rfq) is
CC BY 4.0, and the models ([DimReader-8B](https://huggingface.co/deep1024/DimReader-8B), [DimReader-4B](https://huggingface.co/deep1024/DimReader-4B), [DimReader-CAD-4B](https://huggingface.co/deep1024/DimReader-CAD-4B)
and [DimReader-GDT-8B](https://huggingface.co/deep1024/DimReader-GDT-8B)) are Apache 2.0, like the Qwen3-VL models they are trained from.
