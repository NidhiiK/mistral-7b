# Mistral 7B, re-implemented from scratch

**Interactive lab:** [NidhiiK.github.io/mistral-7b/lab](https://NidhiiK.github.io/mistral-7b/lab/) · **Live demo:** _your Hugging Face Space link_

A from-scratch PyTorch implementation of [Mistral 7B](https://arxiv.org/abs/2310.06825) (Jiang et al., 2023). It is verified against Hugging Face's implementation, runs the official 7.24B weights, and comes with experiments that test the paper's claims and a visual lab you can play with.

```
token ids ─► embedding ─► 32 × [ RMSNorm → GQA attention (RoPE, sliding window W=4096) → + ─► RMSNorm → SwiGLU → + ] ─► RMSNorm ─► head
                                              ▲
                                   rolling buffer KV cache (W slots, slot = i mod W)
```

## What the paper claims, and what I checked

| Claim (paper) | How I checked it | Result |
|---|---|---|
| Architecture of Table 1 gives a 7.24B model | parameter count from the formula | 7,241,732,096 ✔ |
| GQA (32 Q heads / 8 KV heads) shrinks the KV cache 4× | formula + ablation (MHA vs GQA vs MQA) | 4× ✔ · quality: see `results/` |
| After k layers, sliding-window attention reaches ~k×W tokens (~131K for Mistral 7B) | gradient-based receptive field | exactly k·(W−1) per layer ✔ |
| Rolling buffer cache: 8× less memory at 32K tokens, no quality change | formula + test: W-slot decoding == full forward | 4.0 → 0.5 GiB, outputs identical ✔ |
| Chunked pre-fill gives the same result | test | identical ✔ |
| Beats Llama 2 13B on all benchmarks | own 4-bit eval on ARC-c / HellaSwag | see `results/`. Note: the paper's own Table 2 shows Natural Questions 28.8 vs 29.0 |

## What's inside

```
mistral_scratch/      the model, ~600 lines of heavily commented PyTorch
  config.py           Table 1 hyper-parameters, parameter counter
  rope.py             rotary positional embedding
  model.py            RMSNorm, SwiGLU, GQA + sliding-window attention, Transformer
  cache.py            rolling buffer KV cache
  generate.py         chunked pre-fill + decoding, sampling
  load_hf.py          loads official weights (meta device, multi-GPU split)
  experiments.py      KV-memory, receptive-field, decode-speed, attention maps
tests/                proof of equivalence with Hugging Face (CPU, seconds)
notebooks/            01 → 06, easiest to hardest
scripts/train_tiny.py train a 34M-param Mistral on TinyStories (free T4)
app/                  Gradio demo: generate, attention X-ray, KV-cache calculator
lab/                  interactive visual explainer (static HTML, GitHub Pages)
docs/                 the full learning path, from zero
results/              my numbers
```

## Run it

```bash
pip install -r requirements.txt
pytest -q                      # 6 tests: equivalence with HF, rolling cache, chunking, RoPE
```

| Notebook | Runs on | What you get |
|---|---|---|
| `01_foundations` | CPU | tensors → softmax → bigram LM → attention by hand |
| `02_build_mistral_piece_by_piece` | CPU | every component, with a check and a plot |
| `03_train_tiny_mistral` | free T4 (Kaggle/Colab) | your own small Mistral writing stories |
| `04_real_mistral_7b` | Kaggle T4 × 2 | official weights in this code, compared with HF word for word |
| `05_paper_experiments` | free T4 | ablations: GQA, window size, cache memory, decode speed, break-it-on-purpose |
| `06_mistral_vs_llama` | Kaggle T4 × 2 | Mistral 7B vs Llama 2 7B/13B with my own eval code |

Setup without paid GPUs: [`docs/00_SETUP.md`](docs/00_SETUP.md) · Study plan: [`docs/LEARNING_PATH.md`](docs/LEARNING_PATH.md) · Paper notes: [`docs/L5_mistral_paper.md`](docs/L5_mistral_paper.md) · Interview prep: [`docs/INTERVIEW_STORY.md`](docs/INTERVIEW_STORY.md) · What's next: [`docs/NEXT_PROJECT.md`](docs/NEXT_PROJECT.md)

## Results

See [`results/RESULTS.md`](results/RESULTS.md). Highlights:
- fp32 unit test vs HF: max logit difference **0.0**, greedy generation identical
- Real 7B in fp16 on 2× T4: max logit diff ___, top-1 agreement ___%, decoding ___ tok/s
- Tiny Mistral: val loss 10.4 → ___ in 3,000 steps

## What I learned
_Write 4–5 bullets in your own words after finishing. Example prompts: the RoPE weight-layout bug; why the rolling cache is exact; why decoding is memory-bound; what Table 2 actually shows._

## References
Jiang et al. 2023 (Mistral 7B) · Ainslie et al. 2023 (GQA) · Beltagy et al. 2020 (Longformer) · Su et al. 2021 (RoFormer) · Shazeer 2020 (GLU variants) · Zhang & Sennrich 2019 (RMSNorm) · Touvron et al. 2023 (Llama 2) · Eldan & Li 2023 (TinyStories)
