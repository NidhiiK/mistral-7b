# The interview story

These are the questions you'll be asked about this project, with answer skeletons. **Rewrite every answer in your own words and fill in your own numbers from `results/RESULTS.md`.** An answer you memorised from here sounds memorised.

---

### 1. "Why did you do this project?"

> "I use LLMs at work, but I wanted to understand one completely, down to every tensor. I picked Mistral 7B because it's short, it's the base of many models people deploy, and its two main ideas, grouped-query attention and sliding-window attention with a rolling cache, are about **inference cost**, which is what matters in production. My goal was to implement it from the paper, run the official weights in my own code, and check the paper's claims myself rather than trust them."

### 2. "What does the paper actually say?"

> "That a 7B model can beat Llama 2 13B if it's trained well and its attention is made cheaper to serve. Two changes: GQA, where 32 query heads share 8 key/value heads so the KV cache is 4× smaller, and a 4,096-token sliding window, which caps per-token attention cost; because of stacking, information can still travel about 32 × 4,096 ≈ 131K tokens. Since nothing older than the window is ever read, the cache becomes a ring buffer, 8× smaller at 32K tokens. It wins on 11 of 12 benchmarks in their Table 2. The exception is Natural Questions, 28.8 vs 29.0, which matches their own explanation that a smaller model stores less world knowledge."

### 3. "How did you implement it?"

> "Plain PyTorch, about 300 lines, no `transformers` model code: RMSNorm, RoPE, SwiGLU, GQA, the sliding-window mask, a rolling buffer KV cache and chunked prefill. I verified it in three stages. First, a unit test against Hugging Face's `MistralForCausalLM` on a small random config with a sequence longer than the window: logits identical in fp32, and greedy generation token-for-token identical. Second, I trained a 34M-parameter version on TinyStories on a free T4. Third, I loaded the official 7.24B weights into my model, split across two T4 GPUs, and compared with Hugging Face: [max logit diff, top-1 agreement, identical tokens]."

### 4. "What was hard?" (have 2 real stories)

Good candidates you'll likely hit:
- **RoPE layout.** HF checkpoints permute `wq`/`wk` rows so that a "rotate-half" RoPE works; the original reference code uses interleaved pairs. Wrong combination = fluent garbage.
- **Rolling cache correctness.** The buffer's slot order gets scrambled after wrap-around; it still works because keys are RoPE-rotated *before* caching, and attention is order-independent. Proven by a test: token-by-token decoding with W slots equals a full forward pass.
- **Off-by-one in the window.** Paper text says i−W…i; HF uses W positions including i. Matched HF to load its weights.
- **fp16 on T4.** No bf16 hardware, so norms and softmax are computed in fp32.

### 5. "What results did you get?"

Use a table, copied from `results/RESULTS.md`:

| what | number |
|---|---|
| unit test vs HF (fp32) | max logit diff 0.0, greedy tokens identical |
| real 7B vs HF (fp16, T4×2) | max logit diff __, top-1 agreement __%, identical greedy tokens __/40 |
| decoding speed (my code, 7B, T4×2, batch 1) | __ tok/s |
| KV cache at 12K tokens | rolling __ MB vs. normal __ MB |
| tiny model | val loss 10.4 → __ in 3,000 steps (__ min on T4) |
| GQA ablation | val loss MHA __ / GQA __ / MQA __ |
| benchmark check (4-bit, 200 q) | ARC-c: Mistral __ / Llama 2 7B __ / 13B __ |

### 6. "What would you do differently / next?"

> "Mistral itself dropped the sliding window in v0.2 and went to 32K full attention with a larger RoPE base, which suggests the window traded too much long-range quality. My next project tests that directly: I compare cache-eviction policies, Mistral's recent-window, StreamingLLM's attention sinks and H2O's heavy hitters, on Mistral 7B at fixed memory budgets, and check whether a model trained with a sliding window still develops attention sinks."

### 7. Rapid-fire questions to practise

1. Count Mistral 7B's parameters on a whiteboard. (7.24B: embed 131M + head 131M + 32 × 218M)
2. KV-cache bytes per token for Mistral 7B in fp16? (128 KiB)
3. Why `/ sqrt(d)` in attention?
4. Why is decoding memory-bound?
5. Why does RoPE give relative positions?
6. GQA vs MQA vs MHA?
7. What is the theoretical attention span and why is it "theoretical"?
8. Why is the rolling buffer exact, not an approximation?
9. What changed in Mistral v0.2 / v0.3?
10. Why did your fp16 generations diverge from HF's at token N, and why is that fine?
