"""
Small, reusable experiments that turn the paper's claims into numbers and pictures.
Used by notebooks/05_paper_experiments.ipynb and the Gradio app.
"""
import time
from typing import Optional, Dict, List

import torch

from .config import ModelArgs
from .model import Transformer


# ---------------------------------------------------------------------------
# 1. KV cache memory: analytic formula
# ---------------------------------------------------------------------------
def kv_cache_bytes(args: ModelArgs, seq_len: int, batch: int = 1, bytes_per_value: int = 2,
                   n_kv_heads: Optional[int] = None, rolling: bool = True) -> int:
    """
    2 (K and V) x layers x kv_heads x head_dim x cached_tokens x batch x bytes
    rolling=True caps cached_tokens at the window W.
    """
    kv = n_kv_heads or args.n_kv_heads
    tokens = min(seq_len, args.sliding_window) if (rolling and args.sliding_window) else seq_len
    return 2 * args.n_layers * kv * args.head_dim * tokens * batch * bytes_per_value


def kv_memory_table(args: ModelArgs, seq_lens: List[int]) -> List[Dict]:
    """MHA vs GQA vs GQA+rolling buffer, in GiB. Reproduces the paper's '8x on 32k' claim."""
    rows = []
    for T in seq_lens:
        rows.append(dict(
            seq_len=T,
            MHA_full_GiB=kv_cache_bytes(args, T, n_kv_heads=args.n_heads, rolling=False) / 2**30,
            GQA_full_GiB=kv_cache_bytes(args, T, rolling=False) / 2**30,
            GQA_rolling_GiB=kv_cache_bytes(args, T, rolling=True) / 2**30,
        ))
    return rows


# ---------------------------------------------------------------------------
# 2. Receptive field: how far back can information travel after k layers?
#    Paper claim: after k layers a token can see ~ k x W tokens back.
# ---------------------------------------------------------------------------
def receptive_field(model: Transformer, seq_len: int, out_pos: Optional[int] = None) -> torch.Tensor:
    """
    For each layer k, which INPUT positions influence the hidden state at out_pos?
    We take the gradient of ||h_k[out_pos]|| w.r.t. the input embeddings.
    Exactly zero gradient = no path for information = outside the receptive field.
    Returns a (n_layers, seq_len) tensor of gradient norms.
    """
    model.eval()
    out_pos = seq_len - 1 if out_pos is None else out_pos
    dev = model.tok_embeddings.weight.device
    tokens = torch.randint(0, model.args.vocab_size, (1, seq_len), device=dev)
    emb = model.tok_embeddings(tokens).detach().requires_grad_(True)
    _, hiddens = model(None, embeds=emb, return_hidden=True)
    rows = []
    for k in range(1, len(hiddens)):
        g, = torch.autograd.grad(hiddens[k][0, out_pos].norm(), emb, retain_graph=True)
        rows.append(g[0].norm(dim=-1).detach().cpu())
    return torch.stack(rows)


def reach_per_layer(rf: torch.Tensor, out_pos: int) -> List[int]:
    """How many tokens back does each layer reach? (count of non-zero gradient positions)"""
    reach = []
    for row in rf:
        nz = (row > 0).nonzero().flatten()
        reach.append(int(out_pos - nz.min().item()) if len(nz) else 0)
    return reach


# ---------------------------------------------------------------------------
# 3. Decode speed: rolling cache vs. growing cache
# ---------------------------------------------------------------------------
@torch.no_grad()
def decode_speed(model: Transformer, context_lens: List[int], rolling: bool, steps: int = 16) -> List[Dict]:
    """Time per generated token after a prompt of each length."""
    dev = model.tok_embeddings.weight.device
    out = []
    for T in context_lens:
        cache = model.new_cache(rolling=rolling, max_len=T + steps + 1)
        ids = torch.randint(0, model.args.vocab_size, (1, T), device=dev)
        chunk = model.args.sliding_window or T
        for s in range(0, T, chunk):
            model(ids[:, s:s + chunk], cache=cache)
        tok = ids[:, -1:]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(steps):
            model(tok, cache=cache)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / steps
        out.append(dict(context=T, ms_per_token=dt * 1000, cache_MB=cache.nbytes() / 2**20))
    return out


# ---------------------------------------------------------------------------
# 4. Attention maps for visualisation
# ---------------------------------------------------------------------------
@torch.no_grad()
def attention_maps(model: Transformer, ids: torch.Tensor):
    """Returns a list (one per layer) of (heads, T, T) attention probability matrices."""
    _, attns = model(ids, return_attn=True)
    return [a[0].float().cpu() for a in attns]
