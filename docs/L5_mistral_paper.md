# L5 · The Mistral 7B paper, section by section

Jiang et al., *Mistral 7B*, arXiv:2310.06825, October 2023. 9 pages. Read it with this file open next to it.

## The one-sentence thesis

A well-trained **7B** model, plus two attention tricks that make inference cheaper (**GQA** and **sliding-window attention**, with a **rolling buffer cache** to exploit it), can beat a **13B** model, so you get better quality *and* lower serving cost.

The paper is about the **cost/quality trade-off**, not only accuracy. Keep that framing in interviews.

## Section 2: Architecture (Table 1)

| parameter | value | what it means |
|---|---|---|
| dim | 4096 | width of every token vector |
| n_layers | 32 | blocks stacked |
| head_dim | 128 | size of one attention head |
| hidden_dim | 14336 | SwiGLU inner width |
| n_heads | 32 | query heads |
| n_kv_heads | 8 | key/value heads → GQA with groups of 4 |
| window_size | 4096 | W, sliding-window size |
| context_len | 8192 | training sequence length |
| vocab_size | 32000 | tokenizer size |

Check: `count_params(MISTRAL_7B_V01)` → **7.2417 B**. Do the arithmetic by hand once; it's a classic interview question.

### Idea 1: Grouped-Query Attention (GQA)

From Ainslie et al. 2023. 32 query heads but only 8 key/value heads: each group of 4 query heads shares one K/V head.

- KV cache 4× smaller than standard multi-head attention (128 KiB vs 512 KiB per token).
- Fewer bytes to read per decoding step → faster, and larger batches fit on one GPU → higher throughput.
- Quality close to full multi-head (MQA with 1 KV head loses more). You test this yourself in notebook 05 §D.

In code: `wk`, `wv` are `4096 → 1024` (8 × 128) instead of `4096 → 4096`, and `repeat_interleave(n_rep=4)` copies each KV head to its 4 query heads before the dot product.

### Idea 2: Sliding-Window Attention (SWA)

Each token attends only to the previous W = 4096 tokens at its layer, instead of all previous tokens.

**But information still travels further.** The hidden state at layer k already summarises W tokens of layer k−1, which each summarised W tokens of layer k−2... After k layers, information can come from up to about k × W tokens back. At the last layer: 32 × 4096 ≈ **131K tokens** of theoretical attention span (paper, Fig. 1). Notebook 02 makes this visible: a staircase, exactly W−1 more tokens per layer.

*Theoretical* is the honest word: information has to survive being squeezed through many hops, so the model's real recall of something 100K tokens back is far weaker than a full-attention model's. A good thing to say in an interview.

Speed: the paper reports that, with changes it contributed to FlashAttention and xFormers, SWA gives a **2× speed improvement over vanilla attention at 16K sequence length** with W = 4096. Compute per token is now bounded by W instead of growing with T.

*Off-by-one note:* the paper describes token i attending to positions i−W … i. Hugging Face's implementation (which we match, to load its weights) lets token i see exactly W positions including itself: i−W+1 … i. Same idea, one-token difference in convention.

### Idea 3: Rolling Buffer Cache (paper Fig. 2)

If attention never looks more than W back, keys and values older than W are dead weight. So the cache has **fixed size W**, and the key/value of position i is stored in slot **i mod W**, overwriting the one from position i − W.

- 32K-token sequence: cache memory reduced **8×** (32768 / 4096), with no change in quality (outputs are mathematically identical; our test `test_rolling_cache_equals_no_cache` proves it).
- Slot order is scrambled after wrap-around, and that's fine: each stored key was already rotated by RoPE for its own position, and attention is a weighted sum (order-independent). We only need a mask: "valid slot and inside the window".

Code: `cache.py`. 40 lines. Make sure you can explain every line.

### Idea 4: Pre-fill and chunking (paper Fig. 3)

The prompt is known in advance, so its K/V can be computed in one go. For a very long prompt, split it into chunks of size W. Each chunk attends to (a) the cache (previous chunk's keys, masked by the window) and (b) itself (causal mask). This bounds peak memory during prefill. Our `generate.py` does this; the test `test_chunked_prefill_equals_no_cache` shows chunked == unchunked.

## Section 3: Results (Table 2)

All models re-evaluated by Mistral with the same pipeline.

| | MMLU | HellaSwag | WinoG | PIQA | ARC-e | ARC-c | NQ | TriviaQA | HumanEval | MBPP | MATH | GSM8K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama 2 7B | 44.4 | 77.1 | 69.5 | 77.9 | 68.7 | 43.2 | 24.7 | 63.8 | 11.6 | 26.1 | 3.9 | 16.0 |
| Llama 2 13B | 55.6 | 80.7 | 72.9 | 80.8 | 75.2 | 48.8 | **29.0** | 69.6 | 18.9 | 35.4 | 6.0 | 34.3 |
| Code-Llama 7B | 36.9 | 62.9 | 62.3 | 72.8 | 59.4 | 34.5 | 11.0 | 34.9 | **31.1** | **52.5** | 5.2 | 20.8 |
| **Mistral 7B** | **60.1** | **81.3** | **75.3** | **83.0** | **80.0** | **55.5** | 28.8 | **69.9** | 30.5 | 47.5 | **13.1** | **52.2** |

**Read the table, not the headline.** The text says Mistral 7B surpasses Llama 2 13B across all metrics, and many posts repeat "every benchmark". The table shows one exception: **Natural Questions, 28.8 vs 29.0**. On world-knowledge benchmarks (NQ, TriviaQA) it is roughly on par. The paper itself explains why: a 7B model has fewer parameters to store facts. Spotting this is the kind of detail that makes an interviewer trust you read the paper.

**"Equivalent model size" (Fig. 5):** on reasoning, comprehension and MMLU, Mistral 7B matches a Llama 2 model more than 3× its size. On knowledge benchmarks the ratio is only 1.9×, consistent with the NQ point above.

Biggest jumps: math (GSM8K 52.2 vs 34.3; MATH 13.1 vs 6.0) and code (HumanEval 30.5 vs 18.9), almost matching Code-Llama 7B on code without being a code-specialised model.

## Section 4: Instruction fine-tuning

Mistral 7B Instruct: fine-tuned only on **public** instruction datasets from the Hugging Face hub, no proprietary data or tricks. It's a demonstration that the base model fine-tunes easily, not a state-of-the-art chat recipe.

- MT-Bench: **6.84** vs Llama 2 13B Chat 6.65.
- Chatbot Arena ELO 1031 vs 1012.
- Human evaluation (llmboxing.com): Mistral's answers preferred 5,020 times vs 4,143 for Llama 2 13B.

## Section 5: Guardrails

**System prompt.** A recommended system prompt asking the model to answer with care, respect and truth and to avoid harmful or prejudiced content. With it, the model declined **100% of 175 unsafe prompts** tested, at a small quality cost: MT-Bench 6.84 → 6.58 (the Llama 2 system prompt costs more: 6.38).

**Self-reflection content moderation.** Mistral 7B itself, prompted to classify whether a prompt or answer is acceptable, achieved **99.4% precision and 95.6% recall** (acceptable prompts counted as positives) on a balanced set of adversarial and standard prompts. Use: a cheap moderation layer built from the same model.

## What the paper does NOT tell you (and what you learn by implementing it)

- Training data, tokens seen, compute, learning-rate schedule: **not disclosed**.
- The HF weight layout permutes `wq`/`wk` rows for RoPE (L3).
- Later versions changed the architecture: v0.2 removed sliding window, set RoPE base to 1e6 and context to 32k; v0.3 extended the vocab to 32,768. Our `ModelArgs.from_hf_config` reads all of these from `config.json`, so the same code runs every version.
- The model was trained on 8,192-token sequences. Whether it stays good far beyond that, as the 131K "theoretical span" suggests, is not shown in the paper. "Theoretical span" ≠ "usable context", and testing that gap is exactly the next project (`NEXT_PROJECT.md`).

## Teach it (60 seconds)
"Mistral 7B is Llama-style, with two attention changes aimed at cheaper inference. Grouped-query attention lets groups of 4 query heads share one key/value head, which shrinks the KV cache 4×. Sliding-window attention lets each token attend to only the last 4,096 tokens; stacking 32 layers still lets information hop about 131K tokens back. Because nothing older than the window is ever read, the KV cache becomes a fixed-size ring buffer, 8× smaller at 32K tokens. With good training, this 7.2B model beats Llama 2 13B on almost every benchmark, Natural Questions being the exception, and is cheaper to serve."
