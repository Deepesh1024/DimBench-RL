
## split: test

| model | tokens | exact [95% CI] | mean score | answered | hit token limit | mean tokens | extract_envelope | extract_holes | extract_profile | read_callouts | read_dims | read_title |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base2b_tok1024 | 1024 | 16.0% [0.13, 0.195] | 38.7% | 54% | 5% | 153 | 49% | 0% | 0% | 65% | 71% | 42% |
| base4b_tok1024 | 1024 | 37.2% [0.331, 0.415] | 79.6% | 100% | 0% | 86 | 71% | 65% | 62% | 93% | 90% | 95% |
| base8b_tok1024 | 1024 | 41.4% [0.372, 0.458] | 82.0% | 99% | 1% | 87 | 76% | 62% | 73% | 97% | 84% | 96% |
| grpo4b_rfq_tok512 | 512 | 56.6% [0.522, 0.609] | 89.8% | 100% | 0% | 78 | 83% | 86% | 80% | 98% | 94% | 98% |

## split: hard

| model | tokens | exact [95% CI] | mean score | answered | hit token limit | mean tokens | extract_envelope | extract_holes | extract_profile | read_callouts | read_dims | read_title |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base2b_tok1024 | 1024 | 4.4% [0.029, 0.066] | 19.4% | 47% | 4% | 127 | 23% | 0% | 0% | 52% | 45% | 0% |
| base4b_tok1024 | 1024 | 16.4% [0.134, 0.199] | 64.7% | 98% | 2% | 97 | 44% | 70% | 50% | 76% | 58% | 94% |
| base8b_tok1024 | 1024 | 23.8% [0.203, 0.277] | 71.8% | 100% | 0% | 85 | 36% | 71% | 68% | 92% | 76% | 95% |
| grpo4b_rfq_tok512 | 512 | 22.6% [0.192, 0.265] | 71.7% | 100% | 0% | 76 | 50% | 71% | 63% | 90% | 69% | 95% |
