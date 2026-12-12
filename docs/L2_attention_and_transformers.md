# L2 · Attention and the Transformer

## The problem attention solves

To predict the next word in *"The trophy didn't fit in the suitcase because **it** was too big"*, the model has to know "it" = the trophy. Information must move **between** token positions, and which positions matter depends on the content. Attention is a learned, content-based lookup.

## Queries, keys, values

Every token produces three vectors via three learned matrices:

| vector | question it answers | analogy |
|---|---|---|
| query `q` | what am I looking for? | your search query |
| key `k` | what do I offer? | a page title |
| value `v` | what do I hand over if chosen? | the page content |

```
score(i, j) = q_i · k_j / sqrt(d_head)
weights_i   = softmax over j of score(i, j)      (only j ≤ i: causal mask)
output_i    = Σ_j weights_i,j · v_j
```

The `/ sqrt(d)` keeps the scores' spread constant as `d` grows. Without it, large `d` makes softmax nearly one-hot and gradients vanish (exercise 3 in notebook 01).

**Causal mask**: set scores for future tokens to `-inf` before softmax → weight exactly 0. With `0` instead of `-inf` they'd still get `exp(0)=1` share of the weight.

## Multi-head attention

One head can only express one "kind" of relationship at a time. With `h` heads, each of size `d/h`, the model looks for several things in parallel: previous token, matching bracket, subject of the sentence... Implementation is just a reshape `(T, d) → (h, T, d/h)`, attention per head, reshape back, then an output matrix `wo` mixes the heads.

Mistral 7B: 32 query heads × 128 dims = 4096.

## The Transformer block (decoder-only, the GPT/Llama/Mistral kind)

```
x ──┬─► RMSNorm ─► Attention ─►(+)──┬─► RMSNorm ─► FeedForward ─►(+)──► next block
    └──────────────────────────────┘└─────────────────────────────────┘
          residual connection                 residual connection
```

- **Attention** moves information between positions.
- **Feed-forward** (an MLP applied to each position separately) processes it. Most of the parameters (and, many researchers think, most stored "facts") are here: 176M of the 218M per Mistral layer.
- **Residual connections** (`x + f(x)`): each block only adds a correction to a running "residual stream". This makes 32-layer-deep networks trainable, because gradients flow straight through the additions.
- **Normalisation** keeps the residual stream's scale stable.

Stack 32 blocks, put an embedding table before and a linear layer + softmax after: that is Mistral 7B.

## Cost: why long context is expensive

Attention compares every token with every earlier token: `T²/2` scores per head per layer. Double the context → 4× the attention compute and (naively) memory. This quadratic cost is what **sliding-window attention** (L5) attacks.

## Teach it (60 seconds)
"Each token emits a query, a key and a value. Its query is compared with every earlier token's key by dot product, the scores go through softmax, and the token receives a weighted mix of those tokens' values. Doing this with several heads in parallel lets the model track several kinds of relationship. A Transformer block is attention followed by a per-token MLP, each wrapped in a residual connection with normalisation, and an LLM is a stack of these blocks between an embedding table and an output layer."
