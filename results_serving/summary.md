# Serving the GRPO model: parity and load test

```
date: 2026-12-06T16:09:44Z
gpu: NVIDIA L40S, 49140 MiB, 580.95.05
vllm: 0.34.0  torch: 2.14.0+cu130
model: Qwen/Qwen3-VL-2B-Instruct + out/grpo/final (merged), bf16, gpu_memory_utilization=0.85
```

## Parity: same eval drawings through the server

| split | served acc [95% CI] | offline acc | same correctness | identical text | only offline right | only served right | McNemar p | errors |
|---|---|---|---|---|---|---|---|---|
| test | 80.0% [0.763, 0.833] | 0.798 | 0.986 | 0.358 | 3 | 4 | 1.0 | 0 |
| hard | 66.8% [0.626, 0.708] | 0.662 | 0.958 | 0.338 | 9 | 12 | 0.6636 | 0 |

## Load: closed loop, fresh drawings per level, 256 max new tokens, greedy

| concurrency | requests | req/s | drawings/hour | p50 s | p95 s | p99 s | TTFT p50 s | out tok/s | GPU util % | GPU mem MiB | $ per 1k | acc | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 32 | 1.79 | 6,455 | 0.534 | 0.972 | 1.268 | 0.047 | 185.1 | 89.8 | 41481.0 | 0.1549 | 75.0% | 0 |
| 2 | 32 | 2.98 | 10,714 | 0.612 | 1.263 | 1.344 | 0.046 | 329.4 | 94.1 | 41481.0 | 0.0933 | 75.0% | 0 |
| 4 | 32 | 5.25 | 18,901 | 0.616 | 1.478 | 1.567 | 0.049 | 597.4 | 90.2 | 41481.0 | 0.0529 | 75.0% | 0 |
| 8 | 64 | 10.47 | 37,700 | 0.702 | 1.236 | 1.646 | 0.049 | 1076.0 | 89.3 | 41481.0 | 0.0265 | 75.0% | 0 |
| 16 | 128 | 16.08 | 57,889 | 0.826 | 1.387 | 1.915 | 0.07 | 1544.0 | 88.8 | 41481.0 | 0.0173 | 75.0% | 0 |
| 32 | 256 | 25.71 | 92,547 | 1.069 | 2.107 | 2.657 | 0.076 | 2611.7 | 93.0 | 41481.0 | 0.0108 | 70.7% | 0 |
| 64 | 512 | 33.48 | 120,536 | 1.684 | 3.374 | 4.313 | 0.105 | 3500.9 | 96.1 | 41481.0 | 0.0083 | 71.9% | 0 |
| 128 | 512 | 37.38 | 134,559 | 2.893 | 6.008 | 7.593 | 0.166 | 3919.9 | 95.8 | 41481.0 | 0.0074 | 68.6% | 0 |

Peak throughput: 37.38 req/s (134,559 drawings/hour) at concurrency 128, p95 latency 6.008 s.
Best throughput with p95 <= 2 s: 16.08 req/s at concurrency 16.
Best throughput with p95 <= 5 s: 33.48 req/s at concurrency 64.
Cost assumes $1.0/hour for the GPU; it is GPU time only.
