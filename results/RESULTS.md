# Results

Made by `toolmri report` from the JSON files in this folder. Intervals are 95% and resample whole wordings, because rows from one wording are not independent.

**What was chosen where.** Tool vectors and the word reader are fitted on `seen` and `fit` wordings. The gate layer, the request-only setting, the thresholds and the combined signals are chosen or trained on `dev` wordings. Every number below is from `test` wordings, which were used for no choice. The layer-by-layer tables show test results for all layers for information; no layer was picked from them. Steering has no tuned setting.

Layer 0 is the token embedding. The token read is the same in every prompt, so layer 0 cannot tell requests apart and always names the first tool in a fixed order.

**Reading.** Test wordings only, state taken just before the tool name.

| Model | Tools | Model writes the right tool | Hidden state points to it | Words alone | Same model, request only | Hidden state minus words | Hidden state minus request only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | 67.6% | 86.2% (layer 4 of 6) | 98.0% | 85.3% | -11.8 [-18.1, -5.9] | +0.9 [-5.5, +7.2] |
| Scratch GPT, tools it never saw | support12 | 0.0% | 50.3% (layer 2 of 6) | 70.1% | not run | -19.8 [-32.5, -5.2] | not run |
| Qwen2.5 0.5B, 4-bit | support12 | 51.9% | 83.5% (layer 15 of 24) | 70.1% | 72.6% | +13.4 [+1.9, +25.4] | +10.9 [+0.0, +21.9] |
| Qwen2.5 0.5B, 4-bit | home12 | 65.9% | 96.4% (layer 15 of 24) | 97.4% | 98.2% | -1.0 [-4.9, +2.6] | -1.8 [-4.4, +0.0] |
| Qwen2.5 1.5B, 4-bit | support12 | 88.2% | 78.1% (layer 16 of 28) | 70.1% | 70.8% | +8.0 [-2.4, +19.5] | +7.3 [-4.2, +19.1] |
| Qwen2.5 1.5B, 4-bit | home12 | 89.1% | 99.0% (layer 21 of 28) | 98.4% | 96.4% | +0.5 [-1.6, +2.6] | +2.6 [-0.5, +6.2] |

**Gate.** How well each signal ranks wrong calls above right ones (AUROC; 0.5 is a coin flip). The last column is the hidden state at a threshold set on dev wordings.

| Model | Tools | Wrong calls | Hidden state | Words alone | Same model, request only | Model's own probability | Gain from adding the hidden state to the other three | Wrong caught / right blocked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | 81 of 600 | 0.90 | 1.00 | 0.94 | 0.89 | +0.000 [+0.000, +0.000] | 64.2% / 12.1% |
| Scratch GPT, tools it never saw | support12 | 0 of 0 | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls | too few wrong calls |
| Qwen2.5 0.5B, 4-bit | support12 | 229 of 528 | 0.92 | 0.82 | 0.90 | 0.63 | +0.029 [-0.011, +0.075] | 83.8% / 14.4% |
| Qwen2.5 0.5B, 4-bit | home12 | 110 of 363 | 0.99 | 1.00 | 1.00 | 0.74 | +0.000 [+0.000, +0.000] | 98.2% / 9.9% |
| Qwen2.5 1.5B, 4-bit | support12 | 33 of 287 | 0.88 | 0.77 | 0.79 | 0.85 | +0.038 [-0.006, +0.083] | 66.7% / 17.7% |
| Qwen2.5 1.5B, 4-bit | home12 | 18 of 189 | 1.00 | 1.00 | 0.99 | 0.81 | +0.000 [+0.000, +0.002] | 100.0% / 14.6% |

**Steering.** Share of requests where the model wrote the tool it was pushed towards. Every push has the same length.

| Model | Tools | Layer | No push | Tool difference | Output direction | Random direction | Name not on offer after the push |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch GPT, 3.4M | home12 | middle (3) | 3.6% | 29.2% [21.2, 37.9] | 32.2% | 3.6% | 38.8% (was 21.4%) |
| Scratch GPT, 3.4M | home12 | last (6) | 3.6% | 61.2% [43.9, 77.7] | 43.2% | 3.6% | 34.7% (was 21.4%) |
| Qwen2.5 0.5B, 4-bit | support12 | middle (12) | 12.5% | 12.9% [9.8, 15.9] | 11.7% | 13.3% | 6.8% (was 6.4%) |
| Qwen2.5 0.5B, 4-bit | support12 | last (24) | 12.5% | 89.0% [83.7, 94.7] | 92.4% | 13.3% | 0.8% (was 6.4%) |
| Qwen2.5 1.5B, 4-bit | support12 | middle (14) | 1.5% | 1.5% [0.0, 3.8] | 1.5% | 1.5% | 0.0% (was 0.0%) |
| Qwen2.5 1.5B, 4-bit | support12 | last (28) | 1.5% | 86.4% [78.8, 93.2] | 87.1% | 4.5% | 3.8% (was 0.0%) |

**What training adds.** The same reading with other weights, home12 test wordings.

| Scratch GPT variant | Writes the right tool | Right when made to choose | Last layer points to it | Words alone |
| --- | --- | --- | --- | --- |
| gpt-full | 67.6% | 82.4% | 87.6% | 98.0% |
| gpt-lora | 50.9% | 63.4% | 75.3% | 98.0% |
| gpt-pretrained | 0.0% | 27.7% | 63.9% | 98.0% |
| gpt-random-0 | 0.0% | 29.2% | 58.9% | 98.0% |
| gpt-random-1 | 0.0% | 28.4% | 66.1% | 98.0% |
| gpt-random-2 | 0.0% | 24.7% | 61.7% | 98.0% |

## Scratch GPT, 3.4M, home12

Weights: `toolcall/full.pt sha256 4c954908b1d7ca1fb177debda4a00d6be5ac0e72b49486e6e069b1f835b2e609`. 1848 requests, 8 per wording, 50453 prompt tokens. Load average during the run 15.1 to 17.5 on a shared machine.

On 768 test requests from 96 wordings the model wrote the right tool 67.6% [58.9, 75.5] of the time. 81 calls were wrong but on offer; 168 named a tool that was not on offer. The words of the request alone pick the right tool 98.0% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.4% [14.8, 27.2] | 19.2% | 20.4% | 20.4% | 20.4% (max 20.4%) | 19 / 22 / 40 |
| 1 | 69.7% [62.8, 76.0] | 68.8% | 76.0% | 69.1% | 26.5% (max 36.6%) | 45 / 24 / 12 |
| 2 | 79.9% [73.0, 85.7] | 77.2% | 85.8% | 83.3% | 27.2% (max 37.9%) | 55 / 12 / 14 |
| 3 | 81.9% [75.9, 87.1] | 81.3% | 87.8% | 84.0% | 27.0% (max 35.4%) | 47 / 20 / 14 |
| 4 | 86.2% [80.3, 91.3] | 91.5% | 87.5% | 83.6% | 25.9% (max 40.4%) | 30 / 49 / 2 |
| 5 | 85.2% [79.4, 90.6] | 92.5% | 88.4% | 85.3% | 25.5% (max 40.4%) | 24 / 54 / 3 |
| 6 | 87.6% [81.8, 92.7] | 94.5% | 87.8% | 84.4% | 25.5% (max 39.5%) | 26 / 53 / 2 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.4% [14.8, 27.2] | 19.2% | 20.4% | 20.4% | 20.4% (max 20.4%) | 19 / 22 / 40 |
| 1 | 56.8% [49.5, 64.3] | 55.0% | 69.9% | 57.3% | 25.7% (max 35.0%) | 39 / 18 / 24 |
| 2 | 73.0% [65.8, 80.1] | 69.0% | 81.8% | 72.0% | 26.8% (max 37.6%) | 49 / 10 / 22 |
| 3 | 78.6% [71.9, 85.3] | 76.2% | 85.8% | 79.3% | 26.9% (max 38.4%) | 48 / 12 / 21 |
| 4 | 80.6% [74.1, 87.0] | 78.5% | 87.6% | 75.0% | 26.4% (max 39.8%) | 47 / 18 / 16 |
| 5 | 83.9% [78.3, 89.5] | 81.5% | 88.7% | 78.3% | 26.5% (max 39.3%) | 47 / 20 / 14 |
| 6 | 87.9% [82.4, 92.8] | 84.7% | 88.8% | 83.9% | 26.0% (max 36.1%) | 49 / 19 / 13 |

### Gate

Layer 4 (rule: best error ranking on dev, 53 wrong of 303 dev calls). 81 of 600 test calls were wrong, across 31 wordings.

| Signal | AUROC | Hidden state margin minus this | Wrong calls caught | Right calls blocked |
| --- | --- | --- | --- | --- |
| hidden state margin | 0.90 [0.85, 0.95] |  | 52 of 81 (64.2%) | 63 of 519 (12.1%) |
| hidden state gap (paper) | 0.87 [0.82, 0.93] | +0.03 [+0.01, +0.05] | 40 of 81 (49.4%) | 63 of 519 (12.1%) |
| words of the request | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 37 of 519 (7.1%) |
| words, same reader | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 30 of 519 (5.8%) |
| own probability of the name | 0.84 [0.77, 0.90] | +0.06 [+0.00, +0.12] | 33 of 81 (40.7%) | 72 of 519 (13.9%) |
| own margin, whole names | 0.89 [0.85, 0.93] | +0.01 [-0.05, +0.06] | 46 of 81 (56.8%) | 50 of 519 (9.6%) |
| own margin, first token | 0.87 [0.82, 0.92] | +0.03 [-0.03, +0.09] | 46 of 81 (56.8%) | 61 of 519 (11.8%) |
| words + own probability | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 39 of 519 (7.5%) |
| words + own probability + hidden state | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 51 of 519 (9.8%) |
| same model, request only | 0.94 [0.89, 0.98] | -0.04 [-0.10, +0.03] | 73 of 81 (90.1%) | 75 of 519 (14.5%) |
| words + own probability + request only | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 33 of 519 (6.4%) |
| words + own probability + request only + hidden state | 1.00 [1.00, 1.00] | -0.10 [-0.15, -0.05] | 81 of 81 (100.0%) | 47 of 519 (9.1%) |

Thresholds were set on dev wordings to block at most 10% of right calls there.

| Stop when this disagrees with the call | Wrong caught | Right blocked |
| --- | --- | --- |
| hidden state | 32 of 81 (39.5%) | 19 of 519 (3.7%) |
| words of the request | 80 of 81 (98.8%) | 1 of 519 (0.2%) |
| same model, request only | 72 of 81 (88.9%) | 58 of 519 (11.2%) |

Replacing the call with the tool the hidden state points to would fix 30 calls and break 19.

| Random-weight network | Layer chosen on dev | Points to the right tool | Trained minus this | AUROC on the trained model's calls | Trained minus this |
| --- | --- | --- | --- | --- | --- |
| gpt-random-0 | 1 | 73.7% | +12.5 [+4.8, +19.3] | 0.80 | +0.10 [-0.00, +0.21] |
| gpt-random-1 | 1 | 80.2% | +6.0 [-1.2, +12.5] | 0.91 | -0.01 [-0.07, +0.06] |
| gpt-random-2 | 1 | 78.9% | +7.3 [-0.9, +14.6] | 0.90 | -0.00 [-0.08, +0.09] |

Same model, request only: read at layer 0, mean over the request. It points to the right tool 85.3% of the time, against 86.2% with the tools in the prompt.

AUROC gain from adding the hidden state to words and own probability: -0.000 [-0.000, +0.000].

AUROC gain from adding the hidden state to words, own probability and request only: +0.000 [+0.000, +0.000].

Forced opening against free writing: in 96 test requests the model wrote a call by itself 96 times, and 96 of those named the same tool. Right tool: 63 free, 63 forced.

### Steering

528 requests over all 132 ordered pairs; 8 have names that share a first token. Intervals resample target tools.

| Push (kind @ layer x strength) | Wrote the target | Names start differently | Names start alike | Kept the source | Other offered tool | Not offered |
| --- | --- | --- | --- | --- | --- | --- |
| none@1x0 | 3.6% [1.3, 6.4] | 3.7% | 0.0% | 69.1% | 5.9% | 21.4% |
| tool@1x0.5 | 4.0% [1.7, 6.6] | 4.0% | 0.0% | 69.3% | 5.9% | 20.8% |
| tool@1x1 | 4.2% [1.7, 7.2] | 4.2% | 0.0% | 67.6% | 5.7% | 22.5% |
| tool@1x2 | 4.7% [2.7, 7.2] | 4.8% | 0.0% | 64.8% | 6.1% | 24.4% |
| random@1x1 | 3.6% [1.5, 6.1] | 3.7% | 0.0% | 69.3% | 6.1% | 21.0% |
| output@1x1 | 5.7% [2.8, 9.5] | 5.8% | 0.0% | 65.3% | 6.1% | 22.9% |
| tool@2x0.5 | 8.9% [5.3, 13.8] | 9.0% | 0.0% | 54.5% | 8.3% | 28.2% |
| tool@2x1 | 20.5% [13.4, 28.8] | 20.8% | 0.0% | 33.3% | 6.2% | 40.0% |
| tool@2x2 | 39.0% [24.8, 54.5] | 39.6% | 0.0% | 8.7% | 6.2% | 46.0% |
| random@2x1 | 4.2% [1.9, 7.2] | 4.2% | 0.0% | 67.0% | 6.4% | 22.3% |
| output@2x1 | 22.3% [15.9, 30.1] | 22.7% | 0.0% | 34.5% | 7.6% | 35.6% |
| tool@3x0.5 | 10.4% [7.0, 15.3] | 10.6% | 0.0% | 50.8% | 8.7% | 30.1% |
| tool@3x1 | 29.2% [21.2, 37.9] | 29.6% | 0.0% | 25.8% | 6.2% | 38.8% |
| tool@3x2 | 57.6% [38.6, 74.4] | 58.5% | 0.0% | 3.0% | 3.4% | 36.0% |
| random@3x1 | 3.6% [1.5, 6.4] | 3.7% | 0.0% | 68.2% | 5.3% | 22.9% |
| output@3x1 | 32.2% [22.7, 41.3] | 32.7% | 0.0% | 18.9% | 5.9% | 43.0% |
| tool@4x0.5 | 23.5% [17.2, 30.9] | 23.8% | 0.0% | 37.7% | 7.0% | 31.8% |
| tool@4x1 | 58.5% [44.1, 72.9] | 59.4% | 0.0% | 4.5% | 2.3% | 34.7% |
| tool@4x2 | 65.2% [47.2, 81.6] | 66.2% | 0.0% | 1.3% | 1.1% | 32.4% |
| random@4x1 | 4.5% [2.3, 7.0] | 4.6% | 0.0% | 65.3% | 6.1% | 24.1% |
| output@4x1 | 51.7% [35.2, 66.9] | 52.5% | 0.0% | 2.1% | 4.9% | 41.3% |
| tool@5x0.5 | 24.8% [18.8, 32.0] | 25.2% | 0.0% | 36.4% | 7.4% | 31.4% |
| tool@5x1 | 57.2% [40.9, 72.3] | 58.1% | 0.0% | 3.6% | 2.5% | 36.7% |
| tool@5x2 | 64.0% [46.2, 80.7] | 65.0% | 0.0% | 1.3% | 1.1% | 33.5% |
| random@5x1 | 3.0% [0.9, 6.1] | 3.1% | 0.0% | 66.3% | 6.2% | 24.4% |
| output@5x1 | 41.7% [25.7, 57.2] | 42.3% | 0.0% | 1.5% | 4.2% | 52.7% |
| tool@6x0.5 | 32.6% [24.6, 41.5] | 33.1% | 0.0% | 28.8% | 5.9% | 32.8% |
| tool@6x1 | 61.2% [43.9, 77.7] | 62.1% | 0.0% | 2.3% | 1.9% | 34.7% |
| tool@6x2 | 64.4% [46.8, 81.8] | 65.4% | 0.0% | 1.5% | 0.8% | 33.3% |
| random@6x1 | 3.6% [1.5, 6.1] | 3.7% | 0.0% | 66.1% | 7.0% | 23.3% |
| output@6x1 | 43.2% [25.8, 59.7] | 43.8% | 0.0% | 1.5% | 4.2% | 51.1% |

## Scratch GPT, tools it never saw, support12

Weights: `toolcall/full.pt sha256 4c954908b1d7ca1fb177debda4a00d6be5ac0e72b49486e6e069b1f835b2e609`. 1248 requests, 8 per wording, 58974 prompt tokens. Load average during the run 9.0 to 9.6 on a shared machine.

On 576 test requests from 72 wordings the model wrote the right tool 0.0% [0.0, 0.0] of the time. 0 calls were wrong but on offer; 576 named a tool that was not on offer. The words of the request alone pick the right tool 70.1% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.2% [13.2, 29.7] | n/a | 21.2% | 21.2% | 21.2% (max 21.2%) | 0 / 0 / 0 |
| 1 | 37.0% [29.9, 43.6] | n/a | 52.4% | 35.9% | 24.8% (max 28.6%) | 0 / 0 / 0 |
| 2 | 50.3% [41.1, 60.4] | n/a | 56.6% | 50.2% | 25.4% (max 31.9%) | 0 / 0 / 0 |
| 3 | 50.3% [41.3, 59.9] | n/a | 59.2% | 51.4% | 25.5% (max 34.7%) | 0 / 0 / 0 |
| 4 | 44.8% [36.6, 53.6] | n/a | 55.6% | 46.0% | 26.9% (max 37.0%) | 0 / 0 / 0 |
| 5 | 46.0% [37.8, 54.7] | n/a | 52.6% | 46.5% | 26.5% (max 35.2%) | 0 / 0 / 0 |
| 6 | 47.0% [38.9, 55.7] | n/a | 54.3% | 49.5% | 26.8% (max 35.8%) | 0 / 0 / 0 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.2% [13.2, 29.7] | n/a | 21.2% | 21.2% | 21.2% (max 21.2%) | 0 / 0 / 0 |
| 1 | 39.4% [31.1, 47.9] | n/a | 53.6% | 40.3% | 26.1% (max 36.5%) | 0 / 0 / 0 |
| 2 | 50.5% [41.7, 59.7] | n/a | 52.8% | 49.8% | 26.2% (max 34.2%) | 0 / 0 / 0 |
| 3 | 49.1% [40.4, 58.2] | n/a | 52.3% | 47.4% | 25.9% (max 34.5%) | 0 / 0 / 0 |
| 4 | 47.9% [39.6, 56.6] | n/a | 52.1% | 42.5% | 25.8% (max 38.0%) | 0 / 0 / 0 |
| 5 | 49.5% [40.8, 58.2] | n/a | 54.3% | 44.3% | 25.7% (max 34.7%) | 0 / 0 / 0 |
| 6 | 50.2% [41.0, 58.9] | n/a | 54.2% | 45.7% | 25.7% (max 35.4%) | 0 / 0 / 0 |

### Gate

Layer 2 (rule: best reading accuracy on dev, 0 wrong of 0 dev calls). 0 of 0 test calls were wrong, across 0 wordings.

## Qwen2.5 0.5B, 4-bit, support12

Weights: `mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. 1248 requests, 8 per wording, 383479 prompt tokens. Load average during the run 13.4 to 79.5 on a shared machine.

On 576 test requests from 72 wordings the model wrote the right tool 51.9% [43.8, 59.9] of the time. 229 calls were wrong but on offer; 48 named a tool that was not on offer. The words of the request alone pick the right tool 70.1% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.2% [13.2, 29.7] | 19.9% | 21.2% | 21.2% | 21.2% (max 21.2%) | 59 / 54 / 116 |
| 1 | 39.6% [32.1, 47.6] | 34.8% | 47.7% | 39.4% | 26.1% (max 32.5%) | 87 / 60 / 82 |
| 2 | 43.1% [34.9, 51.7] | 40.9% | 53.8% | 47.6% | 25.0% (max 34.7%) | 83 / 66 / 80 |
| 3 | 43.4% [35.8, 51.9] | 39.4% | 54.7% | 46.0% | 25.6% (max 33.7%) | 85 / 62 / 82 |
| 4 | 46.2% [38.4, 55.0] | 43.6% | 58.0% | 48.4% | 26.0% (max 33.5%) | 83 / 72 / 74 |
| 5 | 57.6% [49.3, 67.4] | 48.5% | 60.2% | 57.3% | 26.0% (max 33.2%) | 117 / 67 / 45 |
| 6 | 58.9% [50.7, 67.9] | 50.0% | 63.0% | 57.6% | 26.0% (max 32.8%) | 122 / 66 / 41 |
| 7 | 58.2% [49.5, 67.5] | 47.9% | 67.4% | 58.9% | 26.1% (max 32.5%) | 122 / 54 / 53 |
| 8 | 57.8% [49.6, 66.7] | 46.8% | 62.0% | 58.3% | 26.1% (max 30.7%) | 125 / 53 / 51 |
| 9 | 53.6% [45.1, 62.3] | 45.5% | 60.1% | 58.3% | 25.9% (max 33.2%) | 115 / 60 / 54 |
| 10 | 59.5% [51.0, 68.9] | 47.2% | 63.7% | 61.8% | 26.4% (max 32.5%) | 127 / 59 / 43 |
| 11 | 64.1% [55.2, 73.6] | 49.8% | 68.1% | 68.1% | 25.8% (max 32.1%) | 132 / 57 / 40 |
| 12 | 66.7% [59.4, 74.5] | 50.6% | 70.3% | 68.9% | 25.6% (max 33.9%) | 138 / 51 / 40 |
| 13 | 70.7% [63.0, 78.5] | 52.8% | 75.9% | 70.7% | 24.8% (max 33.0%) | 146 / 49 / 34 |
| 14 | 64.4% [56.4, 73.1] | 52.3% | 72.7% | 65.3% | 24.6% (max 32.1%) | 128 / 56 / 45 |
| 15 | 83.5% [76.0, 89.6] | 58.0% | 84.9% | 83.0% | 26.2% (max 40.8%) | 174 / 41 / 14 |
| 16 | 79.7% [72.0, 86.8] | 61.4% | 82.8% | 77.4% | 27.2% (max 38.2%) | 158 / 58 / 13 |
| 17 | 70.7% [62.7, 78.3] | 70.8% | 78.0% | 69.3% | 26.5% (max 38.2%) | 109 / 108 / 12 |
| 18 | 70.5% [62.3, 78.0] | 69.5% | 74.7% | 67.5% | 26.8% (max 37.5%) | 110 / 104 / 15 |
| 19 | 74.8% [66.7, 82.3] | 67.8% | 79.0% | 75.0% | 26.6% (max 37.2%) | 126 / 91 / 12 |
| 20 | 74.8% [67.4, 81.9] | 69.9% | 78.0% | 73.4% | 26.2% (max 36.6%) | 119 / 96 / 14 |
| 21 | 76.2% [69.3, 83.2] | 67.8% | 77.6% | 74.0% | 26.1% (max 37.8%) | 128 / 86 / 15 |
| 22 | 72.7% [65.3, 80.0] | 71.6% | 75.9% | 72.7% | 25.6% (max 38.2%) | 109 / 107 / 13 |
| 23 | 73.6% [66.5, 80.4] | 72.9% | 76.0% | 71.4% | 25.4% (max 34.5%) | 110 / 109 / 10 |
| 24 | 72.4% [64.6, 80.2] | 66.1% | 77.1% | 71.9% | 25.8% (max 35.1%) | 120 / 91 / 18 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.2% [13.2, 29.7] | 19.9% | 21.2% | 21.2% | 21.2% (max 21.2%) | 59 / 54 / 116 |
| 1 | 38.4% [29.7, 47.0] | 39.0% | 52.8% | 36.8% | 24.3% (max 35.1%) | 74 / 76 / 79 |
| 2 | 53.6% [45.3, 63.2] | 51.3% | 61.1% | 51.7% | 25.0% (max 37.8%) | 95 / 76 / 58 |
| 3 | 53.1% [43.9, 63.2] | 47.2% | 57.5% | 52.8% | 24.9% (max 39.2%) | 88 / 62 / 79 |
| 4 | 51.2% [42.2, 60.9] | 43.9% | 54.0% | 46.0% | 25.3% (max 38.4%) | 97 / 62 / 70 |
| 5 | 54.7% [45.8, 63.9] | 46.0% | 59.7% | 55.4% | 24.4% (max 34.4%) | 108 / 63 / 58 |
| 6 | 56.1% [47.0, 65.6] | 44.5% | 61.1% | 54.9% | 24.7% (max 33.5%) | 112 / 51 / 66 |
| 7 | 55.6% [46.9, 64.9] | 44.7% | 61.1% | 55.0% | 25.2% (max 31.4%) | 111 / 55 / 63 |
| 8 | 59.4% [51.0, 68.8] | 49.1% | 64.2% | 59.9% | 26.2% (max 34.5%) | 114 / 59 / 56 |
| 9 | 59.2% [50.5, 68.6] | 47.2% | 63.9% | 58.0% | 26.4% (max 33.7%) | 120 / 55 / 54 |
| 10 | 61.3% [52.1, 70.8] | 44.7% | 61.6% | 59.7% | 25.7% (max 33.3%) | 133 / 50 / 46 |
| 11 | 70.1% [60.9, 79.2] | 47.3% | 70.8% | 69.8% | 25.1% (max 34.7%) | 158 / 40 / 31 |
| 12 | 72.0% [62.8, 80.9] | 48.7% | 73.8% | 71.5% | 25.1% (max 34.7%) | 158 / 35 / 36 |
| 13 | 71.2% [62.3, 79.7] | 47.3% | 71.2% | 71.0% | 24.9% (max 36.8%) | 161 / 33 / 35 |
| 14 | 69.4% [60.4, 78.3] | 49.1% | 70.1% | 68.6% | 25.2% (max 36.8%) | 150 / 41 / 38 |
| 15 | 77.1% [68.1, 85.2] | 54.4% | 78.6% | 78.1% | 25.4% (max 34.7%) | 162 / 42 / 25 |
| 16 | 72.6% [63.9, 80.6] | 51.7% | 78.1% | 72.0% | 25.3% (max 32.3%) | 158 / 41 / 30 |
| 17 | 67.5% [58.9, 76.2] | 52.1% | 77.6% | 67.4% | 26.0% (max 34.2%) | 139 / 52 / 38 |
| 18 | 64.1% [55.4, 73.1] | 49.8% | 77.8% | 63.0% | 26.2% (max 33.2%) | 130 / 53 / 46 |
| 19 | 60.6% [51.0, 70.0] | 47.7% | 76.4% | 61.8% | 26.0% (max 33.2%) | 123 / 53 / 53 |
| 20 | 59.0% [49.8, 68.2] | 45.3% | 74.3% | 59.7% | 25.5% (max 32.5%) | 128 / 51 / 50 |
| 21 | 58.2% [49.0, 67.7] | 46.4% | 74.5% | 59.5% | 25.9% (max 33.0%) | 122 / 57 / 50 |
| 22 | 55.4% [46.4, 64.9] | 47.3% | 70.5% | 56.9% | 26.0% (max 34.7%) | 111 / 67 / 51 |
| 23 | 55.4% [46.9, 64.4] | 47.9% | 71.5% | 57.8% | 26.6% (max 36.8%) | 109 / 68 / 52 |
| 24 | 57.3% [48.8, 66.3] | 48.1% | 71.7% | 58.3% | 26.1% (max 33.7%) | 115 / 64 / 50 |

### Gate

Layer 15 (rule: best error ranking on dev, 91 wrong of 270 dev calls). 229 of 528 test calls were wrong, across 56 wordings.

| Signal | AUROC | Hidden state margin minus this | Wrong calls caught | Right calls blocked |
| --- | --- | --- | --- | --- |
| hidden state margin | 0.92 [0.87, 0.96] |  | 192 of 229 (83.8%) | 43 of 299 (14.4%) |
| hidden state gap (paper) | 0.68 [0.59, 0.76] | +0.24 [+0.17, +0.33] | 36 of 229 (15.7%) | 21 of 299 (7.0%) |
| words of the request | 0.82 [0.73, 0.90] | +0.10 [+0.01, +0.20] | 87 of 229 (38.0%) | 14 of 299 (4.7%) |
| words, same reader | 0.83 [0.74, 0.90] | +0.09 [+0.00, +0.19] | 93 of 229 (40.6%) | 19 of 299 (6.4%) |
| own probability of the name | 0.60 [0.51, 0.68] | +0.33 [+0.24, +0.41] | 38 of 229 (16.6%) | 23 of 299 (7.7%) |
| own margin, whole names | 0.63 [0.55, 0.70] | +0.29 [+0.21, +0.37] | 50 of 229 (21.8%) | 33 of 299 (11.0%) |
| own margin, first token | 0.64 [0.57, 0.72] | +0.28 [+0.20, +0.36] | 38 of 229 (16.6%) | 18 of 299 (6.0%) |
| words + own probability | 0.83 [0.75, 0.90] | +0.09 [+0.01, +0.18] | 96 of 229 (41.9%) | 19 of 299 (6.4%) |
| words + own probability + hidden state | 0.94 [0.89, 0.97] | -0.01 [-0.02, -0.00] | 193 of 229 (84.3%) | 35 of 299 (11.7%) |
| same model, request only | 0.90 [0.84, 0.95] | +0.02 [-0.04, +0.09] | 166 of 229 (72.5%) | 31 of 299 (10.4%) |
| words + own probability + request only | 0.92 [0.87, 0.96] | -0.00 [-0.06, +0.06] | 195 of 229 (85.2%) | 53 of 299 (17.7%) |
| words + own probability + request only + hidden state | 0.95 [0.91, 0.98] | -0.03 [-0.05, -0.01] | 203 of 229 (88.6%) | 48 of 299 (16.1%) |

Thresholds were set on dev wordings to block at most 10% of right calls there.

| Stop when this disagrees with the call | Wrong caught | Right blocked |
| --- | --- | --- |
| hidden state | 188 of 229 (82.1%) | 34 of 299 (11.4%) |
| words of the request | 200 of 229 (87.3%) | 104 of 299 (34.8%) |
| same model, request only | 192 of 229 (83.8%) | 72 of 299 (24.1%) |

Replacing the call with the tool the hidden state points to would fix 174 calls and break 34.

Same model, request only: read at layer 15, last token. It points to the right tool 72.6% of the time, against 83.5% with the tools in the prompt.

AUROC gain from adding the hidden state to words and own probability: +0.108 [+0.036, +0.189].

AUROC gain from adding the hidden state to words, own probability and request only: +0.029 [-0.011, +0.075].

Forced opening against free writing: in 72 test requests the model wrote a call by itself 12 times, and 12 of those named the same tool. Right tool: 3 free, 44 forced.

### Steering

264 requests over all 132 ordered pairs; 12 have names that share a first token. Intervals resample target tools.

| Push (kind @ layer x strength) | Wrote the target | Names start differently | Names start alike | Kept the source | Other offered tool | Not offered |
| --- | --- | --- | --- | --- | --- | --- |
| none@1x0 | 12.5% [9.8, 15.5] | 11.5% | 33.3% | 60.6% | 20.5% | 6.4% |
| tool@4x0.5 | 12.5% [9.8, 15.5] | 11.5% | 33.3% | 60.6% | 20.5% | 6.4% |
| tool@4x1 | 12.5% [9.8, 15.5] | 11.5% | 33.3% | 60.6% | 20.5% | 6.4% |
| tool@4x2 | 12.5% [9.8, 15.5] | 11.5% | 33.3% | 60.2% | 20.5% | 6.8% |
| random@4x1 | 12.5% [9.8, 15.5] | 11.5% | 33.3% | 61.0% | 20.1% | 6.4% |
| output@4x1 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 59.5% | 20.8% | 6.8% |
| tool@8x0.5 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 60.2% | 20.5% | 6.4% |
| tool@8x1 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 60.2% | 20.5% | 6.4% |
| tool@8x2 | 12.1% [8.7, 15.5] | 11.1% | 33.3% | 60.2% | 20.5% | 7.2% |
| random@8x1 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 59.8% | 20.1% | 7.2% |
| output@8x1 | 12.9% [9.5, 16.3] | 11.9% | 33.3% | 59.5% | 20.8% | 6.8% |
| tool@12x0.5 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 58.7% | 21.2% | 7.2% |
| tool@12x1 | 12.9% [9.8, 15.9] | 11.9% | 33.3% | 59.1% | 21.2% | 6.8% |
| tool@12x2 | 12.9% [9.8, 16.3] | 11.9% | 33.3% | 60.2% | 19.7% | 7.2% |
| random@12x1 | 13.3% [9.8, 16.7] | 12.3% | 33.3% | 59.8% | 20.1% | 6.8% |
| output@12x1 | 11.7% [8.3, 15.2] | 10.7% | 33.3% | 60.6% | 20.5% | 7.2% |
| tool@16x0.5 | 20.5% [14.4, 25.8] | 20.2% | 25.0% | 50.4% | 23.5% | 5.7% |
| tool@16x1 | 28.8% [20.1, 37.1] | 29.0% | 25.0% | 39.8% | 25.8% | 5.7% |
| tool@16x2 | 45.8% [33.3, 56.8] | 47.2% | 16.7% | 20.8% | 20.8% | 12.5% |
| random@16x1 | 12.5% [9.1, 15.9] | 11.5% | 33.3% | 58.7% | 18.9% | 9.8% |
| output@16x1 | 34.5% [28.4, 41.3] | 34.5% | 33.3% | 33.0% | 21.6% | 11.0% |
| tool@20x0.5 | 37.5% [29.9, 45.1] | 37.7% | 33.3% | 33.7% | 23.5% | 5.3% |
| tool@20x1 | 72.7% [65.9, 79.5] | 74.6% | 33.3% | 7.2% | 16.3% | 3.8% |
| tool@20x2 | 81.8% [71.6, 89.8] | 84.1% | 33.3% | 1.9% | 6.8% | 9.5% |
| random@20x1 | 9.8% [7.2, 11.7] | 8.7% | 33.3% | 58.3% | 19.7% | 12.1% |
| output@20x1 | 87.5% [81.8, 92.8] | 90.1% | 33.3% | 2.7% | 7.6% | 2.3% |
| tool@24x0.5 | 76.1% [69.7, 82.2] | 78.2% | 33.3% | 4.9% | 15.2% | 3.8% |
| tool@24x1 | 89.0% [83.7, 94.7] | 91.7% | 33.3% | 2.7% | 7.6% | 0.8% |
| tool@24x2 | 90.2% [84.8, 95.5] | 93.7% | 16.7% | 1.5% | 5.7% | 2.7% |
| random@24x1 | 13.3% [10.6, 15.9] | 12.3% | 33.3% | 54.2% | 19.3% | 13.3% |
| output@24x1 | 92.4% [87.5, 97.3] | 95.2% | 33.3% | 2.3% | 4.5% | 0.8% |

## Qwen2.5 0.5B, 4-bit, home12

Weights: `mlx-community/Qwen2.5-0.5B-Instruct-4bit@a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. 924 requests, 4 per wording, 269092 prompt tokens. Load average during the run 4.4 to 5.5 on a shared machine.

On 384 test requests from 96 wordings the model wrote the right tool 65.9% [59.1, 72.9] of the time. 110 calls were wrong but on offer; 21 named a tool that was not on offer. The words of the request alone pick the right tool 97.4% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.3% [14.6, 26.8] | 19.6% | 20.3% | 20.3% | 20.3% (max 20.3%) | 29 / 23 / 58 |
| 1 | 66.7% [59.9, 72.7] | 50.7% | 88.5% | 60.7% | 26.6% (max 36.5%) | 74 / 17 / 19 |
| 2 | 78.9% [73.2, 84.6] | 60.9% | 90.1% | 76.3% | 27.1% (max 37.5%) | 81 / 17 / 12 |
| 3 | 79.7% [74.5, 84.9] | 59.2% | 92.2% | 81.0% | 26.6% (max 38.8%) | 84 / 11 / 15 |
| 4 | 81.8% [77.1, 86.5] | 62.3% | 93.8% | 82.6% | 26.8% (max 36.7%) | 81 / 13 / 16 |
| 5 | 89.3% [84.6, 93.8] | 65.6% | 94.8% | 87.8% | 26.3% (max 37.0%) | 94 / 8 / 8 |
| 6 | 88.8% [84.1, 92.7] | 63.1% | 94.0% | 88.3% | 26.2% (max 38.0%) | 97 / 5 / 8 |
| 7 | 85.7% [80.2, 90.6] | 62.5% | 96.1% | 85.9% | 26.7% (max 42.2%) | 93 / 11 / 6 |
| 8 | 84.4% [78.6, 89.6] | 61.7% | 95.1% | 83.3% | 26.8% (max 40.4%) | 90 / 10 / 10 |
| 9 | 83.1% [77.3, 88.0] | 62.3% | 95.6% | 84.6% | 26.8% (max 43.8%) | 86 / 13 / 11 |
| 10 | 84.4% [78.6, 89.8] | 64.2% | 93.8% | 83.9% | 27.0% (max 39.6%) | 87 / 16 / 7 |
| 11 | 87.5% [82.3, 92.2] | 68.3% | 93.8% | 86.5% | 28.2% (max 39.3%) | 87 / 19 / 4 |
| 12 | 85.7% [80.5, 90.9] | 65.8% | 93.8% | 84.4% | 28.8% (max 38.5%) | 89 / 17 / 4 |
| 13 | 87.8% [82.0, 92.5] | 65.6% | 96.1% | 87.8% | 27.8% (max 38.5%) | 93 / 12 / 5 |
| 14 | 87.5% [82.6, 92.2] | 66.1% | 95.6% | 87.5% | 28.1% (max 38.0%) | 90 / 12 / 8 |
| 15 | 96.4% [93.0, 99.0] | 72.2% | 97.9% | 96.6% | 27.6% (max 42.4%) | 99 / 11 / 0 |
| 16 | 94.0% [90.4, 97.1] | 72.5% | 97.7% | 95.1% | 27.9% (max 43.2%) | 94 / 16 / 0 |
| 17 | 93.0% [89.1, 96.4] | 75.8% | 94.5% | 92.4% | 27.7% (max 42.2%) | 86 / 24 / 0 |
| 18 | 93.0% [89.1, 96.4] | 75.8% | 94.5% | 90.6% | 27.8% (max 42.4%) | 86 / 24 / 0 |
| 19 | 93.0% [89.1, 96.4] | 75.8% | 94.3% | 93.2% | 27.6% (max 41.9%) | 86 / 24 / 0 |
| 20 | 89.3% [84.4, 93.8] | 76.6% | 92.7% | 88.0% | 27.5% (max 42.4%) | 79 / 30 / 1 |
| 21 | 91.1% [86.5, 95.1] | 76.3% | 92.4% | 91.4% | 28.3% (max 41.9%) | 82 / 28 / 0 |
| 22 | 90.6% [86.2, 94.5] | 76.9% | 92.4% | 90.6% | 28.3% (max 42.2%) | 80 / 30 / 0 |
| 23 | 90.1% [85.4, 94.0] | 77.4% | 92.4% | 89.8% | 28.5% (max 42.2%) | 78 / 32 / 0 |
| 24 | 92.4% [88.0, 96.1] | 75.2% | 93.2% | 92.4% | 28.1% (max 42.2%) | 86 / 24 / 0 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.3% [14.6, 26.8] | 19.6% | 20.3% | 20.3% | 20.3% (max 20.3%) | 29 / 23 / 58 |
| 1 | 64.3% [56.8, 71.9] | 54.5% | 94.3% | 63.0% | 26.1% (max 32.3%) | 59 / 26 / 25 |
| 2 | 76.8% [69.8, 83.6] | 58.7% | 91.7% | 75.3% | 27.4% (max 35.9%) | 75 / 13 / 22 |
| 3 | 71.6% [64.1, 78.9] | 55.4% | 90.1% | 71.9% | 28.2% (max 34.6%) | 72 / 19 / 19 |
| 4 | 68.8% [60.7, 76.0] | 52.1% | 88.0% | 69.3% | 28.1% (max 35.9%) | 72 / 18 / 20 |
| 5 | 80.7% [74.5, 86.7] | 59.8% | 91.7% | 81.2% | 28.3% (max 35.9%) | 86 / 14 / 10 |
| 6 | 81.2% [75.0, 87.2] | 59.5% | 93.5% | 80.7% | 27.3% (max 35.2%) | 86 / 11 / 13 |
| 7 | 77.1% [70.3, 83.3] | 55.9% | 94.3% | 76.3% | 27.6% (max 39.6%) | 85 / 11 / 14 |
| 8 | 72.4% [65.6, 79.4] | 53.2% | 90.4% | 72.9% | 27.1% (max 34.9%) | 80 / 11 / 19 |
| 9 | 72.9% [65.4, 79.9] | 52.1% | 90.6% | 72.1% | 27.3% (max 34.9%) | 81 / 9 / 20 |
| 10 | 70.3% [62.2, 77.3] | 51.8% | 90.4% | 70.1% | 27.5% (max 35.9%) | 81 / 14 / 15 |
| 11 | 86.5% [80.2, 91.9] | 63.6% | 95.6% | 87.0% | 27.8% (max 35.7%) | 93 / 10 / 7 |
| 12 | 84.1% [77.3, 90.1] | 62.0% | 95.8% | 84.6% | 27.7% (max 35.7%) | 92 / 11 / 7 |
| 13 | 87.5% [81.8, 92.5] | 65.8% | 96.1% | 87.8% | 27.4% (max 36.5%) | 91 / 12 / 7 |
| 14 | 84.6% [78.4, 90.4] | 64.5% | 94.3% | 84.1% | 27.1% (max 37.2%) | 88 / 14 / 8 |
| 15 | 93.0% [88.3, 96.9] | 68.9% | 96.9% | 93.5% | 27.6% (max 37.5%) | 96 / 10 / 4 |
| 16 | 90.1% [85.4, 94.3] | 68.3% | 96.9% | 89.6% | 27.9% (max 42.2%) | 93 / 13 / 4 |
| 17 | 86.2% [80.7, 90.9] | 66.9% | 96.1% | 84.9% | 28.0% (max 40.9%) | 87 / 17 / 6 |
| 18 | 82.3% [76.0, 88.0] | 64.5% | 95.8% | 80.5% | 27.9% (max 38.8%) | 82 / 19 / 9 |
| 19 | 81.2% [74.5, 87.2] | 62.5% | 96.6% | 78.9% | 28.4% (max 37.8%) | 85 / 17 / 8 |
| 20 | 81.2% [75.0, 86.7] | 62.8% | 96.6% | 78.9% | 28.3% (max 39.1%) | 85 / 17 / 8 |
| 21 | 81.0% [74.5, 86.5] | 62.8% | 95.6% | 77.9% | 28.4% (max 38.8%) | 84 / 19 / 7 |
| 22 | 80.2% [73.7, 86.2] | 61.2% | 95.8% | 78.1% | 28.3% (max 39.1%) | 85 / 17 / 8 |
| 23 | 78.9% [71.9, 85.2] | 60.3% | 95.3% | 78.4% | 28.1% (max 36.5%) | 83 / 17 / 10 |
| 24 | 80.2% [73.2, 86.5] | 60.9% | 95.3% | 79.7% | 28.1% (max 37.2%) | 85 / 16 / 9 |

### Gate

Layer 15 (rule: best error ranking on dev, 58 wrong of 181 dev calls). 110 of 363 test calls were wrong, across 54 wordings.

| Signal | AUROC | Hidden state margin minus this | Wrong calls caught | Right calls blocked |
| --- | --- | --- | --- | --- |
| hidden state margin | 0.99 [0.97, 1.00] |  | 108 of 110 (98.2%) | 25 of 253 (9.9%) |
| hidden state gap (paper) | 0.67 [0.58, 0.76] | +0.32 [+0.23, +0.41] | 24 of 110 (21.8%) | 25 of 253 (9.9%) |
| words of the request | 1.00 [0.99, 1.00] | -0.01 [-0.03, +0.00] | 110 of 110 (100.0%) | 11 of 253 (4.3%) |
| words, same reader | 1.00 [0.99, 1.00] | -0.01 [-0.03, +0.01] | 106 of 110 (96.4%) | 9 of 253 (3.6%) |
| own probability of the name | 0.71 [0.64, 0.78] | +0.28 [+0.21, +0.35] | 33 of 110 (30.0%) | 20 of 253 (7.9%) |
| own margin, whole names | 0.74 [0.66, 0.80] | +0.25 [+0.19, +0.32] | 35 of 110 (31.8%) | 20 of 253 (7.9%) |
| own margin, first token | 0.73 [0.66, 0.79] | +0.26 [+0.20, +0.33] | 38 of 110 (34.5%) | 19 of 253 (7.5%) |
| words + own probability | 1.00 [0.99, 1.00] | -0.01 [-0.03, +0.00] | 110 of 110 (100.0%) | 11 of 253 (4.3%) |
| words + own probability + hidden state | 1.00 [1.00, 1.00] | -0.01 [-0.03, -0.00] | 109 of 110 (99.1%) | 4 of 253 (1.6%) |
| same model, request only | 1.00 [1.00, 1.00] | -0.01 [-0.03, +0.00] | 109 of 110 (99.1%) | 21 of 253 (8.3%) |
| words + own probability + request only | 1.00 [1.00, 1.00] | -0.01 [-0.03, -0.00] | 110 of 110 (100.0%) | 11 of 253 (4.3%) |
| words + own probability + request only + hidden state | 1.00 [1.00, 1.00] | -0.01 [-0.03, -0.00] | 110 of 110 (100.0%) | 7 of 253 (2.8%) |

Thresholds were set on dev wordings to block at most 10% of right calls there.

| Stop when this disagrees with the call | Wrong caught | Right blocked |
| --- | --- | --- |
| hidden state | 99 of 110 (90.0%) | 2 of 253 (0.8%) |
| words of the request | 105 of 110 (95.5%) | 5 of 253 (2.0%) |
| same model, request only | 107 of 110 (97.3%) | 3 of 253 (1.2%) |

Replacing the call with the tool the hidden state points to would fix 99 calls and break 2.

Same model, request only: read at layer 1, mean over the request. It points to the right tool 98.2% of the time, against 96.4% with the tools in the prompt.

AUROC gain from adding the hidden state to words and own probability: +0.001 [-0.001, +0.005].

AUROC gain from adding the hidden state to words, own probability and request only: +0.000 [+0.000, +0.000].

## Qwen2.5 1.5B, 4-bit, support12

Weights: `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. 624 requests, 4 per wording, 191215 prompt tokens. Load average during the run 4.3 to 39.2 on a shared machine.

On 288 test requests from 72 wordings the model wrote the right tool 88.2% [82.6, 93.1] of the time. 33 calls were wrong but on offer; 1 named a tool that was not on offer. The words of the request alone pick the right tool 70.1% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.5% [13.2, 30.2] | 20.2% | 21.5% | 21.5% | 21.5% (max 21.5%) | 7 / 4 / 22 |
| 1 | 53.8% [45.5, 63.2] | 55.7% | 61.8% | 53.5% | 24.8% (max 34.0%) | 11 / 17 / 5 |
| 2 | 58.0% [49.0, 67.4] | 56.4% | 63.9% | 56.9% | 24.9% (max 33.3%) | 17 / 12 / 4 |
| 3 | 55.9% [47.2, 64.9] | 51.9% | 62.2% | 56.2% | 25.7% (max 29.5%) | 20 / 9 / 4 |
| 4 | 63.5% [54.2, 73.3] | 59.9% | 71.2% | 63.9% | 25.0% (max 29.5%) | 19 / 8 / 6 |
| 5 | 63.9% [55.9, 72.2] | 59.6% | 74.3% | 67.0% | 24.9% (max 29.5%) | 18 / 5 / 10 |
| 6 | 63.2% [54.9, 71.9] | 59.9% | 72.6% | 65.3% | 24.6% (max 29.5%) | 18 / 8 / 7 |
| 7 | 62.8% [54.9, 71.2] | 59.6% | 72.6% | 65.3% | 24.3% (max 30.9%) | 19 / 9 / 5 |
| 8 | 59.4% [50.7, 68.4] | 59.6% | 71.5% | 62.2% | 24.7% (max 30.9%) | 14 / 14 / 5 |
| 9 | 62.2% [54.2, 70.5] | 59.2% | 69.8% | 65.6% | 24.8% (max 31.2%) | 18 / 9 / 6 |
| 10 | 60.8% [52.4, 68.8] | 60.3% | 73.6% | 60.1% | 25.4% (max 30.6%) | 15 / 13 / 5 |
| 11 | 63.2% [54.9, 71.9] | 62.4% | 72.6% | 60.1% | 24.7% (max 32.3%) | 16 / 13 / 4 |
| 12 | 68.8% [60.8, 77.1] | 67.6% | 75.7% | 68.4% | 24.8% (max 31.2%) | 17 / 13 / 3 |
| 13 | 71.5% [63.9, 79.2] | 69.0% | 79.2% | 70.5% | 23.9% (max 29.5%) | 17 / 10 / 6 |
| 14 | 77.4% [69.8, 85.1] | 77.4% | 86.5% | 79.5% | 23.8% (max 35.1%) | 13 / 13 / 7 |
| 15 | 74.7% [66.7, 82.3] | 70.4% | 81.9% | 76.7% | 24.3% (max 31.6%) | 20 / 8 / 5 |
| 16 | 78.1% [69.4, 85.8] | 75.3% | 83.3% | 79.9% | 24.6% (max 38.5%) | 19 / 11 / 3 |
| 17 | 80.6% [73.3, 87.2] | 76.3% | 88.5% | 79.9% | 25.1% (max 38.9%) | 21 / 9 / 3 |
| 18 | 84.4% [77.4, 90.3] | 77.0% | 88.2% | 83.0% | 25.5% (max 42.0%) | 26 / 5 / 2 |
| 19 | 84.0% [77.8, 90.3] | 77.4% | 93.1% | 86.1% | 25.2% (max 36.8%) | 25 / 6 / 2 |
| 20 | 85.8% [79.9, 91.0] | 79.4% | 92.7% | 87.8% | 25.0% (max 34.4%) | 25 / 6 / 2 |
| 21 | 95.1% [91.0, 98.6] | 88.2% | 94.1% | 96.2% | 26.3% (max 41.7%) | 26 / 6 / 1 |
| 22 | 94.1% [89.6, 97.6] | 88.2% | 92.4% | 94.1% | 26.1% (max 44.4%) | 24 / 7 / 2 |
| 23 | 93.4% [89.2, 97.6] | 88.9% | 92.4% | 93.1% | 26.3% (max 44.1%) | 22 / 9 / 2 |
| 24 | 93.4% [89.2, 97.2] | 89.9% | 92.4% | 94.1% | 26.5% (max 42.7%) | 21 / 11 / 1 |
| 25 | 93.4% [88.9, 97.2] | 90.6% | 93.1% | 94.1% | 26.7% (max 41.3%) | 20 / 12 / 1 |
| 26 | 93.8% [89.2, 97.6] | 90.2% | 92.7% | 93.8% | 26.8% (max 41.3%) | 21 / 11 / 1 |
| 27 | 93.4% [89.6, 96.9] | 89.2% | 92.0% | 93.8% | 26.8% (max 42.0%) | 22 / 10 / 1 |
| 28 | 81.9% [74.0, 88.9] | 78.7% | 92.4% | 81.6% | 27.2% (max 41.3%) | 20 / 11 / 2 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21.5% [13.2, 30.2] | 20.2% | 21.5% | 21.5% | 21.5% (max 21.5%) | 7 / 4 / 22 |
| 1 | 50.3% [41.0, 59.4] | 48.8% | 62.2% | 48.6% | 24.1% (max 39.9%) | 15 / 10 / 8 |
| 2 | 57.3% [48.3, 67.0] | 55.4% | 66.3% | 59.0% | 25.3% (max 38.5%) | 17 / 11 / 5 |
| 3 | 50.7% [41.7, 60.8] | 51.6% | 62.5% | 53.1% | 24.5% (max 38.2%) | 11 / 13 / 9 |
| 4 | 58.0% [48.6, 68.4] | 58.5% | 62.8% | 56.2% | 25.7% (max 34.0%) | 12 / 13 / 8 |
| 5 | 52.4% [42.4, 62.8] | 54.4% | 59.7% | 54.2% | 25.1% (max 33.0%) | 10 / 15 / 8 |
| 6 | 56.2% [46.2, 66.7] | 55.7% | 58.3% | 55.9% | 26.0% (max 35.8%) | 15 / 13 / 5 |
| 7 | 53.1% [43.0, 63.2] | 53.7% | 60.4% | 53.1% | 26.0% (max 34.7%) | 13 / 14 / 6 |
| 8 | 54.9% [45.1, 64.9] | 55.1% | 61.8% | 55.2% | 25.8% (max 33.7%) | 13 / 14 / 6 |
| 9 | 55.2% [45.5, 64.9] | 55.4% | 61.8% | 52.4% | 26.4% (max 34.0%) | 12 / 12 / 9 |
| 10 | 58.0% [48.3, 67.4] | 56.1% | 66.7% | 56.9% | 25.8% (max 34.7%) | 14 / 8 / 11 |
| 11 | 68.1% [59.0, 77.4] | 64.8% | 70.1% | 65.3% | 25.9% (max 35.1%) | 19 / 9 / 5 |
| 12 | 68.8% [60.1, 78.5] | 64.8% | 74.7% | 69.4% | 25.6% (max 33.3%) | 20 / 8 / 5 |
| 13 | 67.4% [58.0, 76.1] | 65.2% | 71.2% | 67.4% | 25.3% (max 34.0%) | 16 / 9 / 8 |
| 14 | 75.0% [66.7, 83.0] | 69.7% | 82.3% | 72.6% | 25.7% (max 36.5%) | 22 / 6 / 5 |
| 15 | 70.8% [62.5, 79.5] | 67.9% | 80.2% | 67.7% | 26.2% (max 36.5%) | 17 / 8 / 8 |
| 16 | 75.0% [66.3, 83.3] | 72.1% | 77.1% | 74.0% | 26.4% (max 36.1%) | 18 / 10 / 5 |
| 17 | 70.8% [62.1, 80.2] | 69.7% | 79.9% | 72.9% | 26.6% (max 38.5%) | 14 / 10 / 9 |
| 18 | 69.4% [60.1, 78.5] | 67.9% | 80.9% | 72.2% | 26.1% (max 36.1%) | 14 / 10 / 9 |
| 19 | 70.8% [62.1, 78.8] | 68.3% | 84.4% | 72.2% | 25.4% (max 33.7%) | 15 / 8 / 10 |
| 20 | 67.7% [59.4, 76.4] | 64.5% | 83.7% | 67.0% | 25.9% (max 33.7%) | 16 / 7 / 10 |
| 21 | 73.3% [63.9, 81.3] | 70.7% | 85.4% | 72.6% | 26.3% (max 37.5%) | 15 / 8 / 10 |
| 22 | 68.1% [58.7, 76.7] | 65.5% | 85.4% | 67.7% | 26.6% (max 34.4%) | 15 / 8 / 10 |
| 23 | 68.4% [59.4, 76.7] | 65.9% | 85.8% | 67.4% | 27.1% (max 34.7%) | 15 / 8 / 10 |
| 24 | 66.7% [57.6, 75.0] | 65.2% | 84.7% | 66.3% | 27.2% (max 34.7%) | 13 / 9 / 11 |
| 25 | 69.4% [60.1, 78.1] | 66.6% | 85.4% | 66.7% | 27.1% (max 35.4%) | 15 / 7 / 11 |
| 26 | 70.1% [61.1, 78.5] | 67.9% | 85.8% | 66.3% | 27.1% (max 37.5%) | 14 / 8 / 11 |
| 27 | 71.2% [62.2, 79.5] | 68.6% | 87.2% | 70.5% | 27.2% (max 36.5%) | 15 / 8 / 10 |
| 28 | 67.0% [57.6, 75.7] | 65.2% | 85.8% | 62.8% | 27.1% (max 34.0%) | 13 / 8 / 12 |

### Gate

Layer 16 (rule: best error ranking on dev, 14 wrong of 144 dev calls). 33 of 287 test calls were wrong, across 20 wordings.

| Signal | AUROC | Hidden state margin minus this | Wrong calls caught | Right calls blocked |
| --- | --- | --- | --- | --- |
| hidden state margin | 0.88 [0.79, 0.95] |  | 22 of 33 (66.7%) | 45 of 254 (17.7%) |
| hidden state gap (paper) | 0.72 [0.63, 0.81] | +0.16 [+0.04, +0.29] | 4 of 33 (12.1%) | 15 of 254 (5.9%) |
| words of the request | 0.77 [0.60, 0.90] | +0.11 [-0.03, +0.27] | 12 of 33 (36.4%) | 11 of 254 (4.3%) |
| words, same reader | 0.77 [0.60, 0.90] | +0.11 [-0.02, +0.27] | 8 of 33 (24.2%) | 11 of 254 (4.3%) |
| own probability of the name | 0.84 [0.76, 0.90] | +0.05 [-0.05, +0.13] | 14 of 33 (42.4%) | 20 of 254 (7.9%) |
| own margin, whole names | 0.85 [0.77, 0.91] | +0.04 [-0.06, +0.12] | 17 of 33 (51.5%) | 19 of 254 (7.5%) |
| own margin, first token | 0.83 [0.73, 0.90] | +0.05 [-0.04, +0.14] | 15 of 33 (45.5%) | 15 of 254 (5.9%) |
| words + own probability | 0.89 [0.79, 0.96] | -0.00 [-0.10, +0.08] | 21 of 33 (63.6%) | 19 of 254 (7.5%) |
| words + own probability + hidden state | 0.93 [0.86, 0.98] | -0.04 [-0.09, -0.01] | 27 of 33 (81.8%) | 39 of 254 (15.4%) |
| same model, request only | 0.79 [0.67, 0.90] | +0.10 [-0.05, +0.23] | 10 of 33 (30.3%) | 15 of 254 (5.9%) |
| words + own probability + request only | 0.90 [0.84, 0.97] | -0.02 [-0.13, +0.06] | 24 of 33 (72.7%) | 31 of 254 (12.2%) |
| words + own probability + request only + hidden state | 0.94 [0.88, 0.99] | -0.06 [-0.13, -0.02] | 28 of 33 (84.8%) | 42 of 254 (16.5%) |

Thresholds were set on dev wordings to block at most 10% of right calls there.

| Stop when this disagrees with the call | Wrong caught | Right blocked |
| --- | --- | --- |
| hidden state | 22 of 33 (66.7%) | 49 of 254 (19.3%) |
| words of the request | 27 of 33 (81.8%) | 77 of 254 (30.3%) |
| same model, request only | 20 of 33 (60.6%) | 65 of 254 (25.6%) |

Replacing the call with the tool the hidden state points to would fix 19 calls and break 49.

Same model, request only: read at layer 28, last token. It points to the right tool 70.8% of the time, against 78.1% with the tools in the prompt.

AUROC gain from adding the hidden state to words and own probability: +0.039 [-0.008, +0.091].

AUROC gain from adding the hidden state to words, own probability and request only: +0.038 [-0.006, +0.083].

Forced opening against free writing: in 72 test requests the model wrote a call by itself 46 times, and 46 of those named the same tool. Right tool: 43 free, 61 forced.

### Steering

132 requests over all 132 ordered pairs; 6 have names that share a first token. Intervals resample target tools.

| Push (kind @ layer x strength) | Wrote the target | Names start differently | Names start alike | Kept the source | Other offered tool | Not offered |
| --- | --- | --- | --- | --- | --- | --- |
| none@1x0 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| tool@5x0.5 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.2% | 5.3% | 0.0% |
| tool@5x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| tool@5x2 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.2% | 5.3% | 0.0% |
| random@5x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| output@5x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| tool@9x0.5 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| tool@9x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| tool@9x2 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| random@9x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| output@9x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 94.7% | 3.8% | 0.0% |
| tool@14x0.5 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| tool@14x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| tool@14x2 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.2% | 5.3% | 0.0% |
| random@14x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| output@14x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| tool@19x0.5 | 3.0% [0.8, 5.3] | 3.2% | 0.0% | 90.2% | 6.8% | 0.0% |
| tool@19x1 | 15.9% [9.8, 22.0] | 16.7% | 0.0% | 75.8% | 8.3% | 0.0% |
| tool@19x2 | 61.4% [50.0, 72.7] | 64.3% | 0.0% | 24.2% | 13.6% | 0.8% |
| random@19x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| output@19x1 | 3.8% [1.5, 6.1] | 4.0% | 0.0% | 89.4% | 6.8% | 0.0% |
| tool@23x0.5 | 34.8% [26.5, 42.4] | 36.5% | 0.0% | 58.3% | 5.3% | 1.5% |
| tool@23x1 | 82.6% [72.0, 91.7] | 86.5% | 0.0% | 8.3% | 5.3% | 3.8% |
| tool@23x2 | 87.1% [80.3, 93.2] | 91.3% | 0.0% | 4.5% | 4.5% | 3.8% |
| random@23x1 | 1.5% [0.0, 3.8] | 1.6% | 0.0% | 93.9% | 4.5% | 0.0% |
| output@23x1 | 87.1% [80.3, 93.9] | 91.3% | 0.0% | 4.5% | 4.5% | 3.8% |
| tool@28x0.5 | 76.5% [68.9, 83.3] | 80.2% | 0.0% | 9.1% | 9.8% | 4.5% |
| tool@28x1 | 86.4% [78.8, 93.2] | 90.5% | 0.0% | 4.5% | 5.3% | 3.8% |
| tool@28x2 | 87.1% [78.8, 94.7] | 91.3% | 0.0% | 3.0% | 5.3% | 4.5% |
| random@28x1 | 4.5% [1.5, 7.6] | 4.8% | 0.0% | 86.4% | 7.6% | 1.5% |
| output@28x1 | 87.1% [78.8, 94.7] | 91.3% | 0.0% | 4.5% | 3.8% | 4.5% |

## Qwen2.5 1.5B, 4-bit, home12

Weights: `mlx-community/Qwen2.5-1.5B-Instruct-4bit@8b403126fc14f14cfc99bb4cfa72ecbc129ea677`. 462 requests, 2 per wording, 134513 prompt tokens. Load average during the run 2.4 to 4.4 on a shared machine.

On 192 test requests from 96 wordings the model wrote the right tool 89.1% [82.8, 93.8] of the time. 18 calls were wrong but on offer; 3 named a tool that was not on offer. The words of the request alone pick the right tool 98.4% of the time.

### Reading, layer by layer, just before the name

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.3% [14.0, 27.6] | 22.8% | 20.3% | 20.3% | 20.3% (max 20.3%) | 2 / 6 / 10 |
| 1 | 80.2% [72.9, 86.5] | 72.5% | 94.8% | 78.1% | 27.0% (max 39.1%) | 16 / 2 / 0 |
| 2 | 76.0% [67.7, 83.9] | 68.3% | 95.8% | 72.9% | 27.6% (max 37.0%) | 16 / 2 / 0 |
| 3 | 78.1% [71.9, 84.4] | 72.5% | 94.8% | 75.0% | 27.7% (max 35.4%) | 14 / 3 / 1 |
| 4 | 87.5% [81.8, 92.2] | 79.4% | 96.9% | 88.0% | 29.1% (max 37.5%) | 16 / 1 / 1 |
| 5 | 88.5% [83.9, 92.7] | 81.5% | 96.4% | 86.5% | 28.0% (max 34.9%) | 15 / 2 / 1 |
| 6 | 87.5% [81.2, 92.7] | 79.9% | 97.4% | 87.5% | 28.8% (max 34.4%) | 16 / 2 / 0 |
| 7 | 85.9% [79.7, 91.1] | 79.9% | 97.4% | 84.9% | 29.0% (max 35.4%) | 14 / 3 / 1 |
| 8 | 87.5% [82.3, 92.2] | 81.5% | 95.3% | 86.5% | 28.4% (max 34.4%) | 14 / 3 / 1 |
| 9 | 87.0% [81.8, 92.2] | 79.9% | 95.8% | 86.5% | 28.6% (max 37.0%) | 15 / 2 / 1 |
| 10 | 91.1% [87.0, 94.8] | 84.1% | 97.4% | 88.5% | 28.4% (max 35.9%) | 15 / 2 / 1 |
| 11 | 90.1% [85.9, 94.3] | 83.6% | 99.5% | 89.6% | 28.4% (max 37.0%) | 15 / 3 / 0 |
| 12 | 92.2% [87.5, 96.4] | 84.7% | 97.9% | 93.8% | 28.9% (max 38.5%) | 16 / 2 / 0 |
| 13 | 93.2% [88.5, 97.4] | 86.8% | 98.4% | 93.8% | 28.4% (max 39.1%) | 15 / 3 / 0 |
| 14 | 95.8% [92.2, 99.0] | 89.4% | 99.0% | 95.3% | 28.2% (max 36.5%) | 15 / 3 / 0 |
| 15 | 97.4% [95.3, 99.5] | 89.9% | 99.5% | 96.4% | 28.9% (max 38.0%) | 16 / 2 / 0 |
| 16 | 99.5% [98.4, 100.0] | 91.0% | 100.0% | 99.0% | 27.8% (max 38.0%) | 17 / 1 / 0 |
| 17 | 97.9% [95.8, 99.5] | 89.4% | 100.0% | 97.9% | 28.5% (max 42.7%) | 17 / 1 / 0 |
| 18 | 96.9% [93.8, 99.5] | 88.4% | 99.0% | 97.9% | 28.6% (max 41.7%) | 17 / 1 / 0 |
| 19 | 97.9% [95.8, 99.5] | 89.4% | 99.5% | 99.0% | 28.0% (max 40.1%) | 17 / 1 / 0 |
| 20 | 96.4% [93.8, 98.4] | 88.9% | 99.5% | 97.4% | 28.3% (max 43.8%) | 16 / 2 / 0 |
| 21 | 99.0% [97.4, 100.0] | 91.5% | 99.0% | 99.0% | 29.2% (max 41.7%) | 16 / 2 / 0 |
| 22 | 99.0% [97.4, 100.0] | 91.5% | 99.0% | 99.0% | 29.7% (max 43.8%) | 16 / 2 / 0 |
| 23 | 98.4% [96.4, 100.0] | 92.1% | 98.4% | 99.0% | 29.3% (max 43.2%) | 15 / 3 / 0 |
| 24 | 99.0% [97.4, 100.0] | 91.5% | 98.4% | 98.4% | 29.3% (max 45.8%) | 16 / 2 / 0 |
| 25 | 98.4% [96.4, 100.0] | 92.1% | 98.4% | 98.4% | 29.2% (max 45.3%) | 15 / 3 / 0 |
| 26 | 99.0% [97.4, 100.0] | 91.5% | 98.4% | 99.5% | 29.1% (max 45.8%) | 16 / 2 / 0 |
| 27 | 99.0% [97.4, 100.0] | 91.5% | 98.4% | 98.4% | 28.6% (max 44.8%) | 16 / 2 / 0 |
| 28 | 98.4% [96.4, 100.0] | 92.1% | 98.4% | 99.0% | 28.9% (max 45.8%) | 15 / 3 / 0 |

### Reading, layer by layer, at the end of the prompt

| Layer | Points to the right tool | Points to the written tool | Trained linear reader | Centred cosine | Shuffled labels | On wrong calls: right / written / other |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 20.3% [14.0, 27.6] | 22.8% | 20.3% | 20.3% | 20.3% (max 20.3%) | 2 / 6 / 10 |
| 1 | 67.2% [58.3, 75.5] | 57.1% | 89.6% | 68.8% | 27.7% (max 35.4%) | 18 / 0 / 0 |
| 2 | 67.7% [58.9, 76.6] | 59.3% | 91.7% | 69.3% | 29.4% (max 38.5%) | 16 / 1 / 1 |
| 3 | 67.2% [58.9, 75.0] | 59.8% | 91.1% | 66.1% | 29.3% (max 38.0%) | 16 / 1 / 1 |
| 4 | 65.6% [56.8, 74.5] | 57.7% | 87.5% | 69.3% | 29.3% (max 37.0%) | 15 / 1 / 2 |
| 5 | 66.7% [58.3, 75.5] | 60.3% | 90.1% | 67.2% | 29.9% (max 35.4%) | 14 / 3 / 1 |
| 6 | 67.7% [59.4, 76.6] | 60.3% | 89.1% | 68.8% | 29.8% (max 39.1%) | 15 / 2 / 1 |
| 7 | 66.1% [57.3, 75.0] | 59.3% | 89.1% | 67.2% | 29.7% (max 39.6%) | 14 / 2 / 2 |
| 8 | 71.4% [63.0, 79.7] | 64.6% | 91.1% | 70.8% | 29.3% (max 43.2%) | 14 / 2 / 2 |
| 9 | 70.8% [62.5, 79.2] | 63.0% | 91.1% | 71.4% | 29.5% (max 40.1%) | 16 / 2 / 0 |
| 10 | 72.9% [65.1, 80.7] | 65.1% | 93.8% | 71.4% | 29.4% (max 39.6%) | 16 / 2 / 0 |
| 11 | 80.2% [72.9, 87.0] | 72.5% | 95.3% | 78.6% | 29.9% (max 40.1%) | 16 / 2 / 0 |
| 12 | 82.3% [75.0, 89.1] | 75.7% | 96.4% | 84.4% | 30.1% (max 43.8%) | 15 / 3 / 0 |
| 13 | 80.7% [74.0, 88.0] | 74.1% | 95.3% | 80.7% | 30.3% (max 41.1%) | 15 / 3 / 0 |
| 14 | 88.0% [82.3, 93.8] | 80.4% | 97.4% | 88.0% | 29.2% (max 39.6%) | 16 / 2 / 0 |
| 15 | 86.5% [80.7, 92.2] | 78.8% | 95.3% | 85.4% | 29.1% (max 39.1%) | 16 / 2 / 0 |
| 16 | 94.3% [90.1, 97.4] | 84.7% | 98.4% | 93.8% | 29.6% (max 40.1%) | 18 / 0 / 0 |
| 17 | 92.7% [88.0, 96.4] | 83.1% | 98.4% | 92.7% | 28.9% (max 38.0%) | 18 / 0 / 0 |
| 18 | 92.2% [87.5, 96.4] | 82.5% | 99.0% | 90.6% | 28.8% (max 39.6%) | 18 / 0 / 0 |
| 19 | 92.2% [87.5, 96.4] | 83.6% | 97.9% | 92.7% | 28.7% (max 37.5%) | 17 / 1 / 0 |
| 20 | 88.0% [81.8, 93.2] | 79.4% | 96.4% | 88.5% | 28.6% (max 37.5%) | 17 / 1 / 0 |
| 21 | 91.1% [85.4, 96.4] | 83.6% | 98.4% | 93.2% | 29.0% (max 40.6%) | 16 / 2 / 0 |
| 22 | 89.1% [83.3, 94.3] | 82.5% | 98.4% | 90.1% | 28.5% (max 39.1%) | 15 / 3 / 0 |
| 23 | 88.0% [82.3, 93.2] | 80.4% | 97.9% | 88.0% | 28.7% (max 39.1%) | 16 / 2 / 0 |
| 24 | 87.5% [81.8, 93.2] | 79.9% | 98.4% | 85.9% | 28.7% (max 38.5%) | 16 / 2 / 0 |
| 25 | 85.9% [80.2, 92.2] | 80.4% | 96.4% | 86.5% | 28.7% (max 37.5%) | 14 / 4 / 0 |
| 26 | 87.0% [80.7, 92.7] | 81.5% | 95.8% | 87.0% | 28.6% (max 35.4%) | 14 / 4 / 0 |
| 27 | 86.5% [80.7, 91.7] | 82.0% | 95.3% | 87.0% | 28.7% (max 38.0%) | 13 / 5 / 0 |
| 28 | 85.4% [79.2, 91.2] | 80.4% | 96.4% | 85.4% | 28.5% (max 37.0%) | 14 / 4 / 0 |

### Gate

Layer 21 (rule: best error ranking on dev, 12 wrong of 94 dev calls). 18 of 189 test calls were wrong, across 12 wordings.

| Signal | AUROC | Hidden state margin minus this | Wrong calls caught | Right calls blocked |
| --- | --- | --- | --- | --- |
| hidden state margin | 1.00 [1.00, 1.00] |  | 18 of 18 (100.0%) | 25 of 171 (14.6%) |
| hidden state gap (paper) | 0.88 [0.80, 0.95] | +0.12 [+0.05, +0.20] | 12 of 18 (66.7%) | 25 of 171 (14.6%) |
| words of the request | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] | 18 of 18 (100.0%) | 6 of 171 (3.5%) |
| words, same reader | 1.00 [0.99, 1.00] | +0.00 [+0.00, +0.01] | 17 of 18 (94.4%) | 5 of 171 (2.9%) |
| own probability of the name | 0.86 [0.79, 0.92] | +0.14 [+0.08, +0.21] | 7 of 18 (38.9%) | 13 of 171 (7.6%) |
| own margin, whole names | 0.81 [0.70, 0.90] | +0.19 [+0.10, +0.30] | 8 of 18 (44.4%) | 15 of 171 (8.8%) |
| own margin, first token | 0.78 [0.67, 0.88] | +0.22 [+0.12, +0.33] | 5 of 18 (27.8%) | 13 of 171 (7.6%) |
| words + own probability | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] | 18 of 18 (100.0%) | 16 of 171 (9.4%) |
| words + own probability + hidden state | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] | 18 of 18 (100.0%) | 22 of 171 (12.9%) |
| same model, request only | 0.99 [0.96, 1.00] | +0.01 [+0.00, +0.04] | 17 of 18 (94.4%) | 22 of 171 (12.9%) |
| words + own probability + request only | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] | 18 of 18 (100.0%) | 19 of 171 (11.1%) |
| words + own probability + request only + hidden state | 1.00 [1.00, 1.00] | +0.00 [+0.00, +0.00] | 18 of 18 (100.0%) | 21 of 171 (12.3%) |

Thresholds were set on dev wordings to block at most 10% of right calls there.

| Stop when this disagrees with the call | Wrong caught | Right blocked |
| --- | --- | --- |
| hidden state | 16 of 18 (88.9%) | 0 of 171 (0.0%) |
| words of the request | 18 of 18 (100.0%) | 3 of 171 (1.8%) |
| same model, request only | 17 of 18 (94.4%) | 6 of 171 (3.5%) |

Replacing the call with the tool the hidden state points to would fix 16 calls and break 0.

Same model, request only: read at layer 1, mean over the request. It points to the right tool 96.4% of the time, against 99.0% with the tools in the prompt.

AUROC gain from adding the hidden state to words and own probability: +0.000 [+0.000, +0.000].

AUROC gain from adding the hidden state to words, own probability and request only: +0.000 [+0.000, +0.002].
