# The bigger project: **KV Cache Arena**
### *Can a 7B model read forever on a free GPU? Testing Mistral's sliding window against attention sinks and heavy hitters.*

## Why this project

Mistral 7B's rolling buffer is, underneath, a **KV-cache eviction policy**: "keep the most recent W tokens, throw away the oldest." Two other well-known papers propose different policies:

| policy | paper | what it keeps |
|---|---|---|
| **Full cache** | baseline | everything (memory grows forever) |
| **Recent window** | Mistral 7B (2310.06825), Longformer | last W tokens |
| **Sinks + window** | StreamingLLM, Xiao et al. 2023 (2309.17453) | first 4 tokens + last W−4 |
| **Heavy hitters** | H2O, Zhang et al. 2023 (2306.14048) | tokens that have received the most attention so far + recent ones |

StreamingLLM found that many LLMs dump a large share of attention onto the very first tokens ("attention sinks") even when they mean nothing, and that evicting them makes perplexity explode. Their abstract tests Llama-2, MPT, Falcon and Pythia: **not Mistral**. Mistral was *trained* with a sliding window, so its first tokens fall out of view during training. That suggests a question nobody hands you an answer to:

> **Does a model trained with sliding-window attention still form attention sinks? And which eviction policy gives the best quality per megabyte of cache?**

That's an original, measurable research question built on the code you already have. No RAG, no agents: pure model internals.

## What you build

1. **`kvarena/` library**: a `CachePolicy` interface with 4 implementations (full, window, sinks+window, H2O) that plugs into your `RollingKVCache` / `Attention`. Each policy decides which slots to evict when the cache is full.
   - StreamingLLM detail you must get right: positions are re-assigned *within the cache* (the sink tokens and the window get contiguous RoPE positions), otherwise the model sees position gaps it never trained on. Implement both variants and measure the difference.
2. **Experiments** on Mistral 7B (fp16 on Kaggle T4 x2) and your tiny model:
   - streaming perplexity over 20K–100K tokens of a long book (PG-19), every policy, same cache budget (e.g. 512, 1024, 2048 slots)
   - attention-sink detector: % of attention mass on token 0, per layer and head
   - needle-in-a-haystack: hide a fact at distance d, ask for it later, plot recall vs. d for each policy
   - memory and tokens/s per policy
3. **A visual, interactive arena** (static site on GitHub Pages, using results you precomputed + a live Gradio Space):
   - pick policy and budget → see perplexity curve, memory, speed
   - a timeline strip showing which tokens are kept/evicted as the text streams by
   - a heatmap of attention-to-first-token across layers for Mistral vs. a Llama-family model
4. **A write-up**: a short technical report / blog post with your findings, including negative results.

## Plan (4–6 weeks of evenings)

| week | milestone | done when |
|---|---|---|
| 1 | Policy interface + full & window policies (already exist) refactored | tests: window policy == current rolling cache |
| 2 | Sinks + window with in-cache positions; H2O | unit tests on the tiny model; small-scale perplexity run |
| 3 | Attention-sink detector on Mistral 7B and Llama 2 7B | heatmaps saved; first finding written down |
| 4 | Streaming perplexity + memory/speed on 7B, all policies | one chart per budget |
| 5 | Needle-in-a-haystack; web arena | site live on GitHub Pages |
| 6 | Report + README + 2-minute demo video | link it everywhere |

## What makes it strong on a resume

- A **question**, not a tutorial: "I tested whether a claim from one paper holds for a model from another."
- Concrete numbers: "at a 1,024-slot cache (8× less memory than full), policy X kept perplexity within Y% of the full cache over 50K tokens."
- A live artifact people can play with.

## Two alternatives, if you prefer

**B. Tiny-Mixtral: from dense to mixture-of-experts.** Mixtral (2401.04088) keeps Mistral's block but replaces each FFN with 8 experts and a router choosing 2 per token. Turn your tiny Mistral into a tiny Mixtral at equal *active* parameters, train both, and build a router visualiser: colour every token of a story by which experts it went to. Finding to look for: do experts specialise by syntax (punctuation, names) more than by topic, as the Mixtral paper reports?

**C. Your tiny model as a speculative-decoding draft for Mistral 7B.** Speculative decoding (Leviathan et al. 2023, arXiv 2211.17192): a small model guesses k tokens, the big model verifies them in one pass, and output is provably identical to the big model alone. Your tiny Mistral already uses the **same tokenizer** as Mistral 7B, which is the one hard requirement. Train the draft on general web text (or distill it from 7B outputs), then measure speed-up vs. acceptance rate. Visual: tokens coloured green (accepted from the draft) or red (rejected) as they stream.
