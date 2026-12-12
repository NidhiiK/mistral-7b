# Results

Fill this in with **your** runs. For each experiment: write the prediction first, then the measurement, then one sentence on why.

Always record: hardware, precision, batch size, date.

## 0. Correctness (CPU, fp32) · already verified

`pytest -q tests/` → 6 passed

| check | result |
|---|---|
| logits vs HF `MistralForCausalLM` (seq 40 > window 8) | max abs diff **0.0** |
| full-attention variant vs HF | < 1e-4 |
| rolling cache (8 slots), token-by-token == full forward | < 1e-4 |
| chunked prefill == full forward | < 1e-4 |
| greedy generation vs `hf.generate`, 30 tokens | **identical** |
| receptive field, W=8, 6 layers | 7, 14, 21, 28, 35, 42 tokens (exactly k·(W−1)) |
| 7B parameter count by formula | 7,241,732,096 |
| 7B KV cache at 32K, normal GQA vs rolling | 4.0 GiB vs 0.5 GiB (8×) |

## 1. Tiny Mistral (notebook 03)
Hardware: ____ · steps 3000 · batch 32 × 256 · time ____ min
| step | train loss | val loss |
|---|---|---|
| 1 | | |
| 500 | | |
| 3000 | | |

Best sample: 
> 

## 2. Real Mistral 7B in my code (notebook 04)
Hardware: Kaggle T4 × 2 · fp16
| metric | value |
|---|---|
| load time | |
| max logit diff vs HF | |
| top-1 agreement | |
| identical greedy tokens (3 prompts × 40) | |
| decode tok/s (batch 1) | |
| KV cache @12K tokens, rolling vs normal | |
| perplexity at W = 64 / 256 / 1024 / 4096 | |

## 3. Ablations (notebook 05)
| run | prediction | val loss | cache/token |
|---|---|---|---|
| MHA (6 KV) | | | |
| GQA (2 KV) | | | |
| MQA (1 KV) | | | |
| W=32 | | | |
| W=128 | | | |
| full | | | |

Break-it-on-purpose (val loss): intact __ · no RoPE __ · W→8 __ · minus layer 3 __ · reset final norm __

## 4. Mistral vs Llama 2 (notebook 06)
4-bit NF4, 200 questions each, zero-shot
| model | ARC-c | HellaSwag | tok/s | peak GiB |
|---|---|---|---|---|
| Mistral 7B | | | | |
| Llama 2 7B | | | | |
| Llama 2 13B | | | | |
| (Ministral 3 8B) | | | | |
