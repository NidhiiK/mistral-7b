# Learning path: from zero to "I re-implemented Mistral 7B"

Nine levels, easiest first. Each level has: **read** (a doc), **run** (a notebook), **prove** (a check you must pass before moving on), and **teach** (a 60-second explanation you should be able to give out loud).

The teaching test is the real one. If you can't explain it to a friend without notes, go back.

| Level | Topic | Read | Run | Time |
|---|---|---|---|---|
| 0 | Math & PyTorch you actually need | `L0_math_and_pytorch.md` | 01 §1–3 | 1 day |
| 1 | Language modeling, tokens, loss | `L1_language_modeling.md` | 01 §4 | 1 day |
| 2 | Attention and the Transformer | `L2_attention_and_transformers.md` | 01 §5 | 2 days |
| 3 | Modern LLM blocks: RMSNorm, RoPE, SwiGLU, pre-norm | `L3_modern_llm_blocks.md` | 02 §1–3 | 2 days |
| 4 | Inference: generation, sampling, KV cache | `L4_inference_and_kv_cache.md` | 02 §6 | 1 day |
| 5 | **The Mistral 7B paper**: GQA, SWA, rolling buffer, chunking, results, guardrails | `L5_mistral_paper.md` | 02 §4–8 | 2 days |
| 6 | Training a tiny Mistral yourself | `L6_training.md` | 03 | 1 day |
| 7 | Loading the real 7.24B weights into your code | `L7_real_weights.md` | 04 | 1 day |
| 8 | Experiments, evaluation, and the next papers | `L8_experiments.md` | 05, 06 | 2–3 days |

Roughly two weeks of evenings, or one focused week. The Instagram post said "a weekend": that's true only if you skip the understanding, which is the part that makes this worth putting on a resume.

## Checklist (copy into an issue on your repo and tick as you go)

- [ ] L0 I can predict the output shape of any `@` between two tensors
- [ ] L1 I can explain why a random 32k-vocab model starts at loss ≈ 10.37
- [ ] L2 I can write single-head causal attention from memory in 10 lines
- [ ] L3 I can show numerically that RoPE scores depend only on distance
- [ ] L4 I can explain why decoding is memory-bound and what the KV cache stores
- [ ] L5 I can draw Fig. 1 and Fig. 2 of the paper from memory and explain the 131K and 8× numbers
- [ ] L5 I can name the one Table 2 benchmark where Mistral 7B does **not** beat Llama 2 13B
- [ ] L6 My tiny model writes coherent stories; I have my loss curve
- [ ] L7 The official weights run in my code; I have logit-diff and identical-token numbers
- [ ] L8 I ran at least the GQA and window ablations and wrote what I expected vs. what happened
- [ ] `results/RESULTS.md` filled with my own numbers
- [ ] Demo link (Space or lab) at the top of my README
- [ ] `docs/INTERVIEW_STORY.md` rewritten in my own words

## How to study each level

1. Read the doc once quickly. Don't stop on what you don't get.
2. Run the notebook cell by cell. Before each cell, **guess** what it prints.
3. Re-read the doc slowly. Now the words attach to things you saw.
4. Close everything. Explain the level out loud (or record a voice note). Where you stumble is what to re-study.
5. Do the exercises at the end of the notebook.

## Papers in reading order

| # | Paper | Why |
|---|---|---|
| 1 | Vaswani et al. 2017, *Attention Is All You Need* (arXiv 1706.03762) | the Transformer |
| 2 | Radford et al. 2019, *GPT-2* | decoder-only language models |
| 3 | Su et al. 2021, *RoFormer* (arXiv 2104.09864) | RoPE |
| 4 | Shazeer 2020, *GLU Variants Improve Transformer* (arXiv 2002.05202) | SwiGLU |
| 5 | Zhang & Sennrich 2019, *Root Mean Square Layer Normalization* (arXiv 1910.07467) | RMSNorm |
| 6 | Touvron et al. 2023, *Llama 2* (arXiv 2307.09288) | the baseline Mistral beats |
| 7 | Beltagy et al. 2020, *Longformer* (arXiv 2004.05150) | sliding-window attention |
| 8 | Shazeer 2019, *Fast Transformer Decoding* (arXiv 1911.02150) | multi-query attention |
| 9 | Ainslie et al. 2023, *GQA* (arXiv 2305.13245) | grouped-query attention |
| 10 | Dao et al. 2022, *FlashAttention* (arXiv 2205.14135) | why SWA is fast in practice |
| 11 | **Jiang et al. 2023, *Mistral 7B* (arXiv 2310.06825)** | the paper |
| 12 | Jiang et al. 2024, *Mixtral of Experts* (arXiv 2401.04088) | what Mistral did next |
| 13 | Xiao et al. 2023, *StreamingLLM / Attention Sinks* (arXiv 2309.17453) | the next project |
