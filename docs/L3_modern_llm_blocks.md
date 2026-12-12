# L3 · Modern LLM building blocks (the parts the Mistral paper doesn't explain)

The Mistral paper is 9 pages because it assumes you know the Llama recipe. It only says Mistral is "based on a transformer architecture". These are the unstated parts. In the code: `mistral_scratch/model.py` and `rope.py`.

## 1. Pre-norm instead of post-norm

The 2017 Transformer normalised **after** adding the residual: `x = Norm(x + f(x))`. Modern LLMs normalise the **input** of each sub-layer: `x = x + f(Norm(x))`. The residual stream itself is never normalised until the very end, so a clean path runs from the embedding to the output. Deep models train more stably this way and need less learning-rate warm-up.

That's why there's one extra `norm` before the output head in our `Transformer`.

## 2. RMSNorm

```
y = x / sqrt(mean(x²) + ε) * g
```
LayerNorm also subtracts the mean and has a bias. RMSNorm drops both: fewer operations, same quality (Zhang & Sennrich 2019). `g` is a learned per-dimension gain (`weight`, 4096 numbers). We compute it in fp32 even when the model runs in fp16, because squaring fp16 numbers overflows easily.

## 3. RoPE: rotary positional embedding

**Problem:** attention is permutation-invariant. Shuffle the input and each token gets the same weighted sum. Position must be injected.

Old ways: add a learned or sinusoidal "position vector" to each embedding (GPT-2). Downsides: absolute positions, poor at lengths not seen in training.

**RoPE (Su et al. 2021):** don't add anything. Split each 128-dim query/key into 64 pairs. Treat pair `i` as a 2-D point and **rotate** it by angle `m · θᵢ`, where `m` is the token's position and

```
θᵢ = base^(-2i/d),   base = 10,000 (Mistral v0.1),  1,000,000 (v0.2+)
```

Rotation of `(a, b)` by angle `t` = `(a·cos t − b·sin t,  a·sin t + b·cos t)`.

**Why it works:** rotating `q` by `mθ` and `k` by `nθ` and taking the dot product gives the same as rotating by `(m−n)θ` once. Only the **relative distance** survives. Notebook 02 proves it numerically: positions (5, 2) and (1005, 1002) give identical scores.

Fast pairs (small `i`) spin quickly: they encode fine, local order. Slow pairs (large `i`) barely move over thousands of tokens: they encode coarse, long-range position. A larger `base` slows all of them, which helps very long contexts; that's why Mistral v0.2 moved to 1e6 when it dropped the sliding window and went to 32k.

**RoPE is applied to q and k only, never v**, and before the KV cache stores the key. That detail is what makes the rolling buffer cache work (L5).

**Two layouts, a real-world gotcha.** The original Meta/Mistral code rotates interleaved pairs `(x0,x1), (x2,x3)...`. Hugging Face rotates split halves `(x0, x64), (x1, x65)...` (`rotate_half`). They are equivalent only because HF's conversion script **permuted the rows of `wq` and `wk`**. We load HF checkpoints, so we use `rotate_half`. If you load the original `consolidated.safetensors` with `rotate_half`, the model outputs gibberish. Great interview story: "the math was right, the memory layout was wrong."

## 4. SwiGLU feed-forward

Classic FFN: `W2 · ReLU(W1 · x)`, hidden size 4×d.
SwiGLU (Shazeer 2020): `W2 · ( SiLU(W1·x) ⊙ (W3·x) )`

- `SiLU(z) = z · sigmoid(z)`: a smooth ReLU.
- `⊙` = element-wise product. `W1·x` passed through SiLU acts as a **gate** on `W3·x`: the network learns per feature how much should pass.
- Three matrices instead of two, so to keep the parameter count similar, the hidden size shrinks from 4d to about (8/3)·d. Mistral uses 14,336 = 3.5 × 4096 (rounded to a hardware-friendly multiple).

Names in code: `w1` = gate, `w3` = up, `w2` = down (HF: `gate_proj`, `up_proj`, `down_proj`).

## 5. No biases, untied embeddings

All Mistral linear layers have `bias=False`. The input embedding table and the output head are **separate** matrices (not tied), which is why the parameter count includes 131M twice.

## Teach it (60 seconds)
"Modern LLMs changed four things in the original Transformer. They normalise each sub-layer's input rather than its output, which keeps a clean residual path through deep stacks. They use RMSNorm, which only rescales and doesn't subtract the mean. They encode position by rotating query and key vectors by an angle proportional to the position, so attention scores depend only on relative distance. And they use a gated MLP, SwiGLU, where one projection decides how much of another passes through."
