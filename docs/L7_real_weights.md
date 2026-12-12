# L7 · Running the real Mistral 7B weights in your own code

Notebook 04 on Kaggle (GPU T4 x2). Code: `mistral_scratch/load_hf.py`.

## What's in a checkpoint

A Hugging Face model repo holds `config.json` (the numbers from Table 1) and `model-0000X-of-0000N.safetensors` files: a dictionary from **names** to **tensors**, nothing else. No code. Any implementation whose modules have the right shapes can use them.

`safetensors` vs. old `.bin` (pickle): safetensors can't execute code when loaded (pickle can) and can be memory-mapped, which means reading one tensor without loading the whole file.

## Name mapping

| Hugging Face | ours (= official mistral-src) |
|---|---|
| `model.embed_tokens.weight` | `tok_embeddings.weight` |
| `model.layers.{i}.self_attn.q_proj.weight` | `layers.{i}.attention.wq.weight` |
| `...k_proj / v_proj / o_proj` | `attention.wk / wv / wo` |
| `...mlp.gate_proj / up_proj / down_proj` | `feed_forward.w1 / w3 / w2` |
| `...input_layernorm` | `attention_norm` |
| `...post_attention_layernorm` | `ffn_norm` |
| `model.norm.weight` | `norm.weight` |
| `lm_head.weight` | `output.weight` |

## Fitting 14.5 GB onto two 15 GB GPUs

1. Build the model on the **meta** device: all shapes, zero bytes allocated.
2. Read each tensor from safetensors and move it straight to its target GPU: layers 0–15 → `cuda:0`; embedding there too; layers 16–31, final norm and output head → `cuda:1`.
3. `load_state_dict(..., assign=True)` puts those tensors into the module (no second copy).
4. In `forward`, when the hidden state reaches a layer on another device, `h.to(dev)` moves it. This is **naive pipeline parallelism**: GPU 0 idles while GPU 1 works, but it fits, and that's the goal.

## How to prove "word for word"

Two implementations of the same math in fp16 still differ by rounding (operation order, fused kernels). So:
- **max |logit difference|** on a probe sentence: expect ~1e-2 in fp16 (it's exactly 0.0 in the fp32 CPU unit test).
- **top-1 agreement**: % of positions where both pick the same most-likely token: expect ~100%.
- **identical greedy tokens**: count tokens until the two generations first differ. Usually all 40; a late split happens when two candidates are almost tied and rounding flips the order. If you see that, show the two logits, and you have an excellent interview explanation.

## Things that will go wrong (and what they teach)

| symptom | cause |
|---|---|
| fluent-looking nonsense | RoPE layout mismatch (interleaved vs. half split) |
| `NaN` / `inf` in fp16 | an op that should be fp32 (RMSNorm statistics, softmax) |
| CUDA OOM at load | building on CPU then copying (2 copies), or forgetting the meta device |
| OOM during long prompt | attention scores for a huge chunk; reduce `chunk_size` |
| logits off by a constant | forgot final `norm` before `output` |

## Teach it (60 seconds)
"A checkpoint is just named tensors. I built my model on PyTorch's meta device so it allocated nothing, streamed each tensor from safetensors straight onto one of two T4 GPUs, and split the 32 layers across them. Then I checked my implementation against Hugging Face's: in fp16 the max logit difference was about X, top-1 agreement Y%, and greedy generations matched for Z of 40 tokens."
