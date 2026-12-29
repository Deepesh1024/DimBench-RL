# DimBench-RFQ: the generator, the tasks and how to run it

Results are in [`RESULTS_RFQ.md`](../RESULTS_RFQ.md) (synthetic) and [`RESULTS_REAL.md`](../RESULTS_REAL.md) (real
drawings).

Round 1 rewarded only a final number, and the model learned shortcuts. Round 2 is a staged curriculum that follows
the quoting workflow (read, extract, reason, check, plan, route), with partial credit for every field read
correctly. The plan, including when the model is grown instead of replaced, is in
[`ROADMAP_R2.md`](ROADMAP_R2.md). Stages 1 (read) and 2 (extract) are built and have been trained twice.

![DimBench-RFQ samples: milled block, turned shaft, and the hard split's unseen flange and scanned DIN sheet](samples_rfq.png)

- **Parts** (`dimbench_rfq/parts.py`): milled blocks with plain, tapped (`M8x1.25-6H`), counterbored and countersunk
  hole patterns, pockets and corner chamfers; turned shafts with stepped diameters and fits (`Ø25 h6`), grooves,
  external threads, cross holes and end chamfers. Turned flanges with a bolt circle and a bored centre appear only
  in `hard`.
- **Sheets** (`dimbench_rfq/sheet.py`): first- or third-angle layouts with the ISO projection symbol, hidden lines
  from OpenCascade, tolerances and fits, hole and thread callouts, cosmetic threads, and a title block with material,
  finish, general tolerance (ISO 2768), scale and mass (from the CAD volume and the material's density). `hard` uses
  a bilingual German/English DIN-style sheet that shows the projection only as a symbol, printed and scanned.
- **Answers are JSON and scored with partial credit** (`scoring.py`): per field for the title block, envelope and
  turned profile; one-to-one matched records for the hole table; multiset F1 for "copy every dimension" and "copy
  every callout". Spelling variants (`Ø40` vs. `40`, `through` vs. `THRU`, `105 mm`) are accepted; every extra
  predicted field counts against.

| Task | Stage | Asks for |
|---|---|---|
| `read_title` | 1 | title, drawing number, revision, material, finish, general tolerance, scale, mass, roughness, projection |
| `read_dims` | 1 | every value on a dimension line, exactly as printed |
| `read_callouts` | 1 | every line of every hole, thread, groove and chamfer callout |
| `extract_holes` | 2 | the hole table: kind, count, diameter, thread, depth, counterbore, countersink, fit, bolt circle |
| `extract_envelope` | 2 | prismatic or turned, and the stock size |
| `extract_profile` | 2 | a shaft's diameters, lengths and fits left to right, thread, groove and cross hole |

```bash
bash run_rfq.sh data        # 4000 train / 500 test / 500 hard items in outrfq/
bash run_rfq.sh smoke       # 20 items through vLLM and 2 GRPO steps
bash run_rfq.sh baselines   # Qwen3-VL 2B / 4B / 8B as released -> results_rfq/summary.md (exact and mean score)
MODEL=Qwen/Qwen3-VL-4B-Instruct NAME=grpo4b_rfq bash run_rfq.sh grpo
```

Still missing from the generator: section and detail views, GD&T frames, sheet metal, and real-drawing habits such
as ordinate dimensions and one callout per hole. The real-drawing test set has 35 questions so far.
