# L6 · Training a tiny Mistral

You cannot pre-train a 7B model (Mistral never disclosed the compute; it's thousands of GPU-days). You *can* train the identical architecture at 1/200 the size, and it teaches you everything about the training loop. Script: `scripts/train_tiny.py`. Notebook: 03.

## The loop, line by line

```python
x, y = batches(data, block=256, bs=32)          # y is x shifted by one token
with torch.autocast("cuda", dtype=torch.float16):
    logits = model(x)                            # (32, 256, 32000)
loss = cross_entropy(logits.view(-1, V), y.view(-1))
opt.zero_grad(); scaler.scale(loss).backward()   # gradients
scaler.unscale_(opt); clip_grad_norm_(params, 1.0)
scaler.step(opt); scaler.update()                # AdamW update
```

| piece | why |
|---|---|
| random crops of packed text | every batch is fresh; no padding waste |
| **AdamW**, β=(0.9, 0.95), weight decay 0.1 | the standard LLM optimiser; per-parameter adaptive step size, decoupled weight decay |
| **warm-up** 200 steps then **cosine decay** | big early steps on random weights blow up; slowly lowering the LR at the end polishes |
| **gradient clipping** at 1.0 | one bad batch can't explode the weights |
| **mixed precision** fp16 + GradScaler | 2× faster and half memory on a T4. The scaler multiplies the loss so tiny fp16 gradients don't round to zero |
| validation loss every 500 steps | the only honest signal; train loss can look good while the model memorises |

## What to watch

- Step 1 loss ≈ 10.4 = ln(32000). If not, your model or loss is wired wrong.
- Loss should drop fast to ~3 by step 500 (learning grammar and common words) then slowly.
- Train and validation close together → not overfitting (TinyStories is large relative to 34M params).
- Samples at loss ~1.8: grammatical simple stories with mostly consistent characters.

## Why TinyStories

Eldan & Li (2023) generated millions of short stories with a 3–4-year-old's vocabulary. Small models trained on it produce fluent text, so a 34M model is enough to see "real" language emerge instead of word salad. Using the real Mistral tokenizer (32k vocab) keeps everything compatible with the big model, at the cost of a 12M-parameter embedding table (a third of the tiny model).

## Ablations (notebook 05)

Change one thing, keep everything else fixed, compare validation loss:

| run | change | what you learn |
|---|---|---|
| mha / gqa / mqa | `--n_kv_heads 6 / 2 / 1` | GQA's quality vs. cache trade-off |
| w32 / w128 / full | `--window 32 / 128 / 0` | how much a short window hurts at context 256 |

Always write your **prediction before** running. Being wrong is the most informative outcome.

## Teach it (60 seconds)
"Training is next-token prediction on packed text: random crops, cross-entropy against the same sequence shifted by one. AdamW with warm-up and cosine decay, gradient clipping and mixed precision are the standard stabilisers. A model trained from scratch starts at ln(vocab) loss. My 34M-parameter Mistral, same architecture as the 7B, went from 10.4 to about X in 3,000 steps on a free T4 and writes coherent children's stories."
