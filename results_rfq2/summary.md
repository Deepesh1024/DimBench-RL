
## split: test

| model | tokens | exact [95% CI] | mean score | answered | hit token limit | mean tokens | extract_envelope | extract_holes | extract_profile | read_callouts | read_dims | read_title |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base4b_tok1024 | 1024 | 30.2% [0.263, 0.344] | 78.5% | 99% | 1% | 87 | 71% | 68% | 61% | 94% | 88% | 87% |
| base8b_tok1024 | 1024 | 36.8% [0.327, 0.411] | 81.9% | 100% | 0% | 74 | 76% | 66% | 71% | 96% | 90% | 89% |
| grpo4b_rfq_tok512 | 512 | 48.2% [0.439, 0.526] | 88.2% | 100% | 0% | 75 | 84% | 83% | 80% | 98% | 94% | 89% |
| grpo4b_rfq2_tok512 | 512 | 52.2% [0.478, 0.565] | 89.2% | 100% | 0% | 74 | 85% | 83% | 81% | 96% | 95% | 94% |

## split: hard

| model | tokens | exact [95% CI] | mean score | answered | hit token limit | mean tokens | extract_envelope | extract_holes | extract_profile | read_callouts | read_dims | read_title |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base4b_tok1024 | 1024 | 10.8% [0.084, 0.138] | 62.0% | 98% | 2% | 98 | 43% | 74% | 49% | 75% | 54% | 80% |
| base8b_tok1024 | 1024 | 17.6% [0.145, 0.212] | 70.6% | 100% | 0% | 84 | 41% | 71% | 68% | 90% | 75% | 85% |
| grpo4b_rfq_tok512 | 512 | 15.0% [0.121, 0.184] | 68.9% | 100% | 0% | 74 | 50% | 68% | 64% | 88% | 69% | 80% |
| grpo4b_rfq2_tok512 | 512 | 18.0% [0.149, 0.216] | 69.7% | 100% | 0% | 72 | 51% | 68% | 65% | 87% | 69% | 84% |
