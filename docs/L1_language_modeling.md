# L1 · Language modeling: tokens, next-token prediction, loss

## What a language model is

A function that takes text so far and returns a probability for every possible next token. That's all. Chat, code completion and reasoning all come from calling it again and again.

`P("Paris" | "The capital of France is")` → high.
`P("banana" | "The capital of France is")` → tiny.

## Tokens and the tokenizer

Models don't see letters or words. They see **token ids**: integers from a fixed vocabulary.

Mistral uses a **SentencePiece BPE** tokenizer with **32,000** tokens and **byte fallback**.

- **BPE (byte-pair encoding)**: start from characters; repeatedly merge the most frequent adjacent pair into a new token. Frequent words become one token (`the`), rare words get split (`un`, `believ`, `able`).
- **SentencePiece** treats the space as a normal character, written `▁`. So `"Hello world"` → `["▁Hello", "▁world"]`. This is why decoding is lossless.
- **Byte fallback**: if a character was never seen (an emoji, Devanagari, a typo), it's encoded as its raw UTF-8 bytes (`<0xE0>` ...). Nothing is ever "unknown".
- Special tokens: `<s>` (BOS, id 1) starts every sequence, `</s>` (EOS, id 2) ends one.

Try in a notebook:
```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
tok.tokenize("Nidhi is reproducing Mistral 7B")
tok.encode("नमस्ते")   # watch byte fallback kick in
```

Why vocab size matters: the embedding table and the output layer are both `vocab × 4096`. At 32,000 that's 131M parameters each, 3.6% of the model. Mistral v0.3 grew the vocab to 32,768; Ministral 3 uses much bigger vocabularies for multilingual coverage.

## Training objective: predict the next token

Take a text of `T` tokens. Feed tokens `0..T-2`, ask for predictions at every position, compare to tokens `1..T-1`. One sequence gives `T-1` training examples at once. This is why the causal mask exists: position `i` must not see token `i+1` that it's supposed to predict.

## Cross-entropy loss

For each position: `loss = -log P(correct next token)`. Average over positions.

| model's probability on the right token | loss |
|---|---|
| 1.0 | 0 |
| 0.5 | 0.69 |
| 1/32000 (random guess) | **10.37** |

So a fresh model starts at ≈ 10.37, and the curve you see in notebook 03 is the model getting less surprised.

**Perplexity** = `exp(loss)`. Intuition: "the model is as unsure as if choosing uniformly among this many tokens". Loss 2.0 → perplexity 7.4.

## Base model vs. instruct model

- **Base** (`Mistral-7B-v0.1`): trained only on next-token prediction over web text. It continues text; it doesn't follow instructions.
- **Instruct** (`Mistral-7B-Instruct-v0.1`): base model further fine-tuned on instruction/answer pairs (the paper says they used public instruction datasets from the Hugging Face hub, no proprietary data). Uses a chat template with `[INST] ... [/INST]`.

We implement the architecture, which is identical for both. The weights differ.

## Teach it (60 seconds)
"Text is chopped into tokens using byte-pair encoding: common chunks become single tokens and anything unknown falls back to raw bytes. The model reads token ids and outputs a probability for every token in the vocabulary as the next one. Training minimises cross-entropy, minus log of the probability given to the real next token. A random model over 32k tokens scores ln(32000) ≈ 10.4, and training pushes that down."
