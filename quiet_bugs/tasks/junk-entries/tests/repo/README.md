# Scoring for DimBench-RFQ

Models read machining drawings and reply with JSON inside `<answer></answer>`. `scoring.py` gives each reply a score from 0 to 1. The same
function is the reward in reinforcement learning (`reward_correct`), so it runs on whatever a half-trained model writes.

| scorer | the answer key is | example question |
|---|---|---|
| `fields` | an object | title block, turned profile |
| `envelope` | an object | stock size, length and width in either order |
| `records` | a list of objects | hole table |
| `multiset` | a list of strings | every dimension on the sheet, as printed |
| `gdt` | a list of objects | tolerance frames |

- `rescore.py --dir results_rfq2` scores saved replies again and rewrites the tables
- `compare.py --dir results_rfq2 --a grpo4b_rfq2_tok512 --b base8b_tok1024 --split test` compares two models on the same questions
