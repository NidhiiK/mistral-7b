# L4 · Inference: generation, sampling, and the KV cache

## Autoregressive generation

```
ids = tokenize(prompt)
repeat:
    logits = model(ids)[-1]          # scores for the next token
    next   = pick(logits)            # greedy / sampling
    ids.append(next)
    if next == EOS: stop
```
One forward pass per generated token. A 500-token answer = 500 passes.

## Picking the next token

- **Greedy** (`temperature=0`): always the argmax. Deterministic; tends to loop ("the the the").
- **Temperature**: divide logits by `T` before softmax. `T<1` sharper, `T>1` flatter.
- **Top-p (nucleus)**: keep only the smallest set of tokens whose probabilities add up to `p` (e.g. 0.95), renormalise, sample. Cuts off the long tail of nonsense.
- Code: `generate.py · sample_next`.

We use greedy for correctness tests (deterministic, comparable with Hugging Face) and temperature/top-p for stories.

## The waste in the naive loop, and the KV cache

At step `t`, the naive loop recomputes keys and values for all `t` previous tokens, though they haven't changed (causal attention: earlier tokens never see later ones). So we **cache** each layer's K and V. Each new step:
1. compute q, k, v for **one** new token
2. append its k, v to the cache
3. attend from its q over the whole cache

Compute per step drops from O(t) full passes to O(1) projections + one attention read.

**Cache size** (per sequence):
```
2 (K and V) × layers × kv_heads × head_dim × tokens × bytes
Mistral 7B, fp16:  2 × 32 × 8 × 128 × 2 bytes = 128 KiB per token
32k tokens → 4 GiB.   Without GQA (32 KV heads) → 16 GiB.
```
For a server handling 50 users, cache memory, not weights, limits throughput. That's the practical reason GQA and the rolling buffer exist.

## Two phases

| | prefill | decode |
|---|---|---|
| input | the whole prompt at once | 1 token |
| bottleneck | compute (big matrix multiplies) | **memory bandwidth** (read all 14.5 GB of weights + the cache to produce one token) |
| Mistral trick | **chunking**: prefill in chunks of W | **rolling buffer**: cache never exceeds W |

Why decode is memory-bound: producing one token needs every weight read from GPU memory once (14.5 GB) for about 2 × 7.24B ≈ 14.5 GFLOP of math. A T4 reads ~300 GB/s, so the ceiling is ~20 tokens/s for a single sequence in fp16, no matter how fast the math units are. Measure it yourself in notebook 04 and compare.

## Teach it (60 seconds)
"Generation runs the model once per new token. Old tokens' keys and values never change, so we cache them, and each step only computes the new token's query, key and value and reads the cache. The cache costs 2 × layers × KV heads × head dim × bytes per token, which for Mistral is 128 KB per token. Decoding is limited by memory bandwidth, so making the cache and the reads smaller makes generation faster and lets one GPU serve more users."
