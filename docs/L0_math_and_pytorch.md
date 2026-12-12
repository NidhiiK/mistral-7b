# L0 · The math and PyTorch you actually need

You do not need a math degree. You need five ideas, and you need them so well that you can see them inside the code.

## 1. Vectors: a list of numbers that means something

A token inside Mistral is a vector of 4,096 numbers. Think of it as a point in a 4,096-dimensional space. Nearby points mean similar things. "Paris" and "Lyon" end up close; "Paris" and "banana" far apart. Nobody programs this; training discovers it.

**Dot product**: `a · b = a₀b₀ + a₁b₁ + ...`. It answers "how much do these two point the same way?"
- large positive → aligned
- around 0 → unrelated
- negative → opposite

Attention is built entirely on dot products. When a query vector and a key vector have a large dot product, the model "pays attention".

**Length (norm)**: `‖a‖ = sqrt(a · a)`. Normalisation layers (RMSNorm) keep these lengths under control.

## 2. Matrices: a machine that transforms vectors

A matrix `W` of shape `(out, in)` turns an `in`-sized vector into an `out`-sized one. Every "linear layer" is one matrix. Mistral's query projection `wq` is a 4096 × 4096 matrix: it re-expresses each token from "what I am" into "what I'm looking for".

**Matrix multiplication** `A @ B`: shapes `(m, k) @ (k, n) → (m, n)`. The inner sizes must match. Entry `[i, j]` is the dot product of row `i` of A and column `j` of B.

Rule to memorise: **the last dim of the left must equal the second-to-last dim of the right; all leading dims are batch dims.**

```
(batch, seq, 4096) @ (4096, 1024) -> (batch, seq, 1024)
(B, heads, T, 128) @ (B, heads, 128, T) -> (B, heads, T, T)   # attention scores
```

## 3. Exponentials, logs, softmax

- `exp(x)` turns any number into a positive one, and exaggerates differences.
- `log` undoes `exp`. Log of a probability is negative; log(1) = 0.
- **Softmax** turns a list of scores into probabilities: `exp(zᵢ) / Σ exp(zⱼ)`.

You'll see softmax twice in every forward pass: inside attention (which tokens to read) and at the end (which word comes next).

## 4. Gradients: how a model learns

A model has parameters (Mistral: 7.24 billion). A **loss** is one number saying how wrong the model is. The **gradient** of the loss w.r.t. each parameter says "nudge this parameter up or down, and by how much, to reduce the loss". **Gradient descent** = repeat: compute loss, compute gradients, nudge every parameter a tiny step against its gradient.

PyTorch computes gradients for you (`loss.backward()`) by recording every operation and applying the chain rule backwards. You never write derivatives by hand, but you must know what they mean.

We use gradients in an unusual way in notebook 02: to *measure which input tokens can influence an output*. If the gradient is exactly zero, there's no path. That's how we visualise the sliding-window receptive field.

## 5. Floating point: why fp16, bf16, fp32 matter

| type | bytes | range | used for |
|---|---|---|---|
| fp32 | 4 | huge | reference, statistics inside RMSNorm and softmax |
| fp16 | 2 | ±65,504 | T4 GPUs (no bf16 hardware). Overflow risk |
| bf16 | 2 | like fp32, less precise | A100/H100 training and inference |
| int4 (NF4) | 0.5 | 16 levels | quantised models in notebook 06 |

7.24B parameters × 2 bytes = 14.5 GB. That one multiplication tells you which GPU you need.

## PyTorch survival kit

```python
x = torch.randn(2, 5, 8)        # random tensor, shape (2, 5, 8)
x.shape, x.dtype, x.device       # always know these three
x.view(2, 5, 2, 4)               # reshape without copying (8 -> 2 heads of 4)
x.transpose(1, 2)                # swap two dims
x.to("cuda"), x.half()           # move / change precision
torch.nn.Linear(8, 3)            # a learnable matrix
torch.nn.Embedding(32000, 4096)  # a learnable lookup table
torch.no_grad()                  # inference: don't record ops for gradients
```

Debugging habit: when something breaks, print `.shape` of everything. 90% of bugs in this project are shape bugs.

## Teach it (60 seconds)
"A model is a big function made of matrix multiplications. Each token is a vector; matrices transform vectors; dot products measure similarity; softmax turns scores into probabilities. Training means: measure how wrong the output is with one number, ask PyTorch for the gradient of that number with respect to every weight, and step every weight a little in the direction that reduces it."
