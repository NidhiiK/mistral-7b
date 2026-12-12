# L8 · Experiments, evaluation, and where to go next

## Claims → experiments (notebook 05)

| paper claim | experiment | expected result |
|---|---|---|
| rolling buffer: 8× less cache at 32k | exact formula, 7B config (§A) | 4.0 GiB → 0.5 GiB |
| ~k×W receptive field | gradients through a random model (§B) | straight lines, slope W−1 per layer |
| bounded cache → flat decode cost | ms/token vs. context (§C) | normal cache grows, rolling stays flat once context > W |
| GQA ≈ MHA quality | train 3 tiny models (§D) | MHA ≈ GQA ≤ MQA in loss; cache 6× / 2× / 1× |
| windows suffice for local text | train W = 32 / 128 / full (§E) | small gap on TinyStories (stories are local) |
| each component matters | remove it at inference (§F) | loss jumps; RoPE removal hurts most |

Write each prediction in `results/RESULTS.md` **before** running.

## How benchmark accuracy is actually computed (notebook 06)

A multiple-choice benchmark (ARC, HellaSwag, MMLU) doesn't ask the model to "write" the answer. For each choice, compute

```
score(choice) = Σ log P(choice tokens | question)
```
and pick the highest. HellaSwag divides by the choice's length ("acc_norm") so long endings aren't penalised. That's 20 lines of code in notebook 06. Libraries like `lm-evaluation-harness` add prompt formats, few-shot examples and many tasks, but this is the core.

Why your numbers won't match Table 2 exactly: 4-bit quantisation, 200 questions (±3.5 points of noise at 95% confidence), zero-shot vs. the paper's settings, prompt format. The **ordering** of models is what you're verifying.

## Measuring cost honestly

- **tokens/second** for decoding at batch 1 (latency)
- **peak GPU memory** (`torch.cuda.max_memory_allocated`)
- **KV-cache MB** at a given context
- Always state hardware, precision and batch size next to a number. "20 tok/s" means nothing alone.

## Papers that build directly on this one

| paper | relation to Mistral 7B | try it |
|---|---|---|
| **Mixtral of Experts** (2401.04088) | same block, but the FFN becomes 8 experts with a router picking 2 per token | swap `FeedForward` for an MoE layer in the tiny model |
| **StreamingLLM / Attention Sinks** (2309.17453) | sliding windows break when the very first tokens are evicted; keeping 4 "sink" tokens fixes it | the next project |
| **H2O: Heavy-Hitter Oracle** (2306.14048) | evict KV entries by accumulated attention, not by age | the next project |
| **FlashAttention 1/2** (2205.14135, 2307.08691) | how SWA's speed-up is realised in kernels | read, then use `F.scaled_dot_product_attention` |
| **Gemma 2** (2408.00118) | alternates sliding-window and global layers | add a `global_every=k` flag |
| **Ministral 3** (2601.08584) | Mistral's 2025 small models, made by pruning + distilling a 24B model | compare in notebook 06 |
