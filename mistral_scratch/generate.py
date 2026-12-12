"""
Text generation with the rolling KV cache.

Two phases:
  1. PREFILL: run the whole prompt through the model once (in chunks of size W,
     exactly like Section 2 "Pre-fill and Chunking" of the paper), filling the cache.
  2. DECODE:  feed one new token at a time; each step only computes ONE token's
     q/k/v and reads the (constant-size) cache for the rest.
"""
import time
from typing import Iterator, List, Optional

import torch
import torch.nn.functional as F

from .model import Transformer


def sample_next(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 1.0) -> torch.Tensor:
    """logits: (B, vocab). temperature 0 = greedy (always the most likely token)."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:  # nucleus sampling: keep the smallest set of tokens whose probs sum to top_p
        sorted_p, idx = probs.sort(-1, descending=True)
        cum = sorted_p.cumsum(-1)
        sorted_p[(cum - sorted_p) > top_p] = 0
        probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)
        probs = probs / probs.sum(-1, keepdim=True)
    return torch.multinomial(probs, 1).squeeze(-1)


@torch.no_grad()
def generate_ids(model: Transformer, prompt_ids: List[int], max_new_tokens: int = 64,
                 temperature: float = 0.0, top_p: float = 1.0, rolling: bool = True,
                 chunk_size: Optional[int] = None, eos_id: Optional[int] = None,
                 stats: Optional[dict] = None) -> Iterator[int]:
    """Yields new token ids one at a time (so a UI can stream them)."""
    dev = model.tok_embeddings.weight.device
    cache = model.new_cache(batch=1, rolling=rolling, max_len=len(prompt_ids) + max_new_tokens + 1)
    # any chunk size gives identical results; the paper uses W. 512 keeps memory low on a T4.
    chunk = chunk_size or min(model.args.sliding_window or 512, 512)

    t0 = time.time()
    ids = torch.tensor([prompt_ids], device=dev)
    for s in range(0, ids.shape[1], chunk):                 # chunked prefill
        logits = model(ids[:, s:s + chunk], cache=cache)
    t_prefill = time.time() - t0

    nxt = sample_next(logits[:, -1], temperature, top_p)
    t1 = time.time()
    n = 0
    for _ in range(max_new_tokens):
        tok = int(nxt.item())
        n += 1
        yield tok
        if eos_id is not None and tok == eos_id:
            break
        logits = model(nxt.view(1, 1).to(dev), cache=cache)  # decode: ONE token in, ONE token out
        nxt = sample_next(logits[:, -1], temperature, top_p)
    if stats is not None:
        dt = time.time() - t1
        stats.update(prefill_s=t_prefill, decode_s=dt, new_tokens=n,
                     tokens_per_s=n / dt if dt > 0 else float("nan"),
                     kv_cache_MB=cache.nbytes() / 2**20, cache_slots=cache.capacity)


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 64, **kw) -> str:
    ids = tokenizer.encode(prompt)               # HF tokenizer adds <s> (BOS) by default
    out = list(generate_ids(model, ids, max_new_tokens, eos_id=tokenizer.eos_token_id, **kw))
    return tokenizer.decode(out, skip_special_tokens=True)
