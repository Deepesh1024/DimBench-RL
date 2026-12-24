---
title: DimBench-RL Drawing Reader
emoji: 📐
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
license: apache-2.0
short_description: Read engineering drawings into JSON with a 4B VLM
models:
- deep1024/dimbench-rfq-qwen3-vl-4b-grpo
- deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora
datasets:
- deep1024/dimbench-rfq
tags:
- engineering-drawings
- ocr
- document-understanding
- rfq
- cad
- manufacturing
- vision-language-model
---

Upload a machining drawing and get its title block, hole table, stock size, callouts, dimensions or shaft profile
back as JSON. The model is [deep1024/dimbench-rfq-qwen3-vl-4b-grpo](https://huggingface.co/deep1024/dimbench-rfq-qwen3-vl-4b-grpo),
Qwen3-VL-4B trained with GRPO on the [DimBench-RFQ](https://huggingface.co/datasets/deep1024/dimbench-rfq) benchmark.
Results, worked examples and a leaderboard are at [dimbench-rl.vercel.app](https://dimbench-rl.vercel.app); code is at
[github.com/Deepesh1024/DimBench-RL](https://github.com/Deepesh1024/DimBench-RL).

A second tab, "Build the 3D part", writes the [CadQuery](https://github.com/CadQuery/cadquery) program of a part (blocks, shafts, plates, flanges, bushings,
brackets, stepped blocks and small hubs) with [a LoRA on the same model](https://huggingface.co/deep1024/dimbench-drawing-to-cad-qwen3-vl-4b-lora) and builds it in 3D. The program is
never run as code: `cad_part.py` carries out only a short list of drawing steps and refuses everything else.

This is a research model: check its output against the drawing before using it to quote or make parts.
