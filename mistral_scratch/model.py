"""
Mistral 7B in plain PyTorch. One file, no magic.

Data flow for one forward pass:

  token ids ─► embedding ─► [ Block × 32 ] ─► RMSNorm ─► linear head ─► logits
                               │
     Block:  x = x + Attention(RMSNorm(x))      # GQA + RoPE + sliding window
             x = x + FeedForward(RMSNorm(x))    # SwiGLU

Parameter names match the official mistral-src reference implementation
(tok_embeddings, attention.wq, feed_forward.w1, ...). See load_hf.py for the
mapping from Hugging Face names.
"""
import math
from typing import Optional, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelArgs
from .rope import rope_cos_sin, apply_rope
from .cache import RollingKVCache


class RMSNorm(nn.Module):
    """
    Root-Mean-Square LayerNorm (Zhang & Sennrich 2019).
    LayerNorm subtracts the mean and divides by std. RMSNorm skips the mean:
        y = x / sqrt(mean(x^2) + eps) * weight
    Cheaper, and works just as well in practice.
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()                                              # do the statistics in fp32 for stability
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class FeedForward(nn.Module):
    """
    SwiGLU feed-forward (Shazeer 2020):  w2( silu(w1 x) * (w3 x) )
    w1 = "gate", w3 = "up", w2 = "down". The gate decides how much of each
    hidden feature passes through.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.w1 = nn.Linear(args.dim, args.hidden_dim, bias=False)
        self.w2 = nn.Linear(args.hidden_dim, args.dim, bias=False)
        self.w3 = nn.Linear(args.dim, args.hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Attention(nn.Module):
    """
    Grouped-Query Attention (Ainslie et al. 2023) + RoPE + Sliding Window (Beltagy et al. 2020).

    n_heads query heads, but only n_kv_heads key/value heads. Each KV head is
    shared by n_rep = n_heads / n_kv_heads query heads. For Mistral 7B that is
    32 / 8 = 4, so the KV cache is 4x smaller than ordinary multi-head attention.
    """
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.n_heads, self.n_kv, self.hd = args.n_heads, args.n_kv_heads, args.head_dim
        self.wq = nn.Linear(args.dim, self.n_heads * self.hd, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv * self.hd, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv * self.hd, bias=False)
        self.wo = nn.Linear(self.n_heads * self.hd, args.dim, bias=False)

    use_sdpa = True   # flip to False to force the hand-written path everywhere

    def args_use_sdpa(self):
        return Attention.use_sdpa

    def forward(self, x, cos, sin, positions, mask=None, cache: Optional[RollingKVCache] = None,
                layer_idx: int = 0, return_attn: bool = False):
        B, T, _ = x.shape
        # 1. project to queries, keys, values and split into heads -> (B, heads, T, hd)
        q = self.wq(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)

        # 2. rotate q and k by their position (RoPE). v is NOT rotated.
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        # 3. with a cache: prepend old keys/values and get the matching mask
        if cache is not None:
            keys, vals, mask = cache.attend_inputs(layer_idx, k, v, positions)
            cache.write(layer_idx, k, v, positions)
        else:
            keys, vals = k, v

        # 4. GQA: copy each KV head n_rep times so shapes line up with the query heads
        keys = keys.repeat_interleave(self.args.n_rep, dim=1)
        vals = vals.repeat_interleave(self.args.n_rep, dim=1)

        # 5. scaled dot-product attention
        if return_attn or not self.args_use_sdpa():
            # written out by hand: this is what you should understand line by line
            scores = (q @ keys.transpose(-2, -1)) / math.sqrt(self.hd)        # (B, H, T, S)
            scores = scores.masked_fill(~mask[None, None], float("-inf"))      # forbid future / out-of-window
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            out = probs @ vals                                                  # (B, H, T, hd)
        else:
            # same math, fused kernel (FlashAttention / memory-efficient attention when available)
            probs = None
            out = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask[None, None])

        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.hd)    # merge heads back
        return self.wo(out), (probs if return_attn else None)


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention_norm = RMSNorm(args.dim, args.norm_eps)
        self.attention = Attention(args)
        self.ffn_norm = RMSNorm(args.dim, args.norm_eps)
        self.feed_forward = FeedForward(args)

    def forward(self, x, cos, sin, positions, mask, cache, layer_idx, return_attn=False):
        a, attn = self.attention(self.attention_norm(x), cos, sin, positions, mask, cache, layer_idx, return_attn)
        h = x + a                                          # residual connection #1 (pre-norm)
        out = h + self.feed_forward(self.ffn_norm(h))      # residual connection #2
        return out, attn


def sliding_window_mask(q_pos: torch.Tensor, k_pos: torch.Tensor, window: Optional[int]) -> torch.Tensor:
    """True where query at q_pos may look at key at k_pos."""
    q, k = q_pos[:, None], k_pos[None, :]
    m = k <= q                                  # causal: no peeking at the future
    if window is not None:
        m &= k > q - window                     # only the last W tokens (including itself)
    return m


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([TransformerBlock(args) for _ in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

    # ---------- helpers ----------
    def layer_devices(self) -> List[torch.device]:
        return [blk.attention.wq.weight.device for blk in self.layers]

    def new_cache(self, batch: int = 1, rolling: bool = True, max_len: Optional[int] = None) -> RollingKVCache:
        """rolling=True -> W slots (the Mistral way). rolling=False -> one slot per token (classic cache)."""
        a = self.args
        if rolling and a.sliding_window is not None:
            cap = a.sliding_window
        else:
            cap = max_len or a.max_seq_len
        dtype = self.tok_embeddings.weight.dtype
        return RollingKVCache(a.n_layers, batch, a.n_kv_heads, a.head_dim, cap, a.sliding_window,
                              dtype, self.layer_devices())

    # ---------- forward ----------
    def forward(self, tokens: torch.Tensor, cache: Optional[RollingKVCache] = None,
                return_attn: bool = False, return_hidden: bool = False,
                embeds: Optional[torch.Tensor] = None):
        """
        tokens: (B, T) token ids. With a cache, these are the NEXT tokens after
                everything the cache has already seen.
        returns logits (B, T, vocab) [+ list of attention maps] [+ list of hidden states]
        embeds: optional (B, T, dim) input vectors instead of token ids
        """
        B, T = tokens.shape[:2] if tokens is not None else embeds.shape[:2]
        start = cache.seen if cache is not None else 0
        dev0 = (tokens if tokens is not None else embeds).device
        positions = torch.arange(start, start + T, device=dev0)

        # embeds lets experiments feed (and differentiate w.r.t.) input vectors directly
        h = self.tok_embeddings(tokens) if embeds is None else embeds
        attns, hiddens = [], [h]
        cos = sin = None
        mask = None
        for i, layer in enumerate(self.layers):
            dev = layer.attention.wq.weight.device
            if h.device != dev or cos is None or cos.device != dev:   # layers may sit on different GPUs
                h = h.to(dev)
                cos, sin = rope_cos_sin(positions, self.args.head_dim, self.args.rope_theta, h.dtype, dev)
                if cache is None:
                    p = positions.to(dev)
                    mask = sliding_window_mask(p, p, self.args.sliding_window)
            h, a = layer(h, cos, sin, positions.to(dev), mask, cache, i, return_attn)
            if return_attn:
                attns.append(a)
            if return_hidden:
                hiddens.append(h)
        if cache is not None:
            cache.seen += T
        h = h.to(self.norm.weight.device)
        logits = self.output(self.norm(h)).float()

        out = [logits]
        if return_attn:
            out.append(attns)
        if return_hidden:
            out.append(hiddens)
        return out[0] if len(out) == 1 else tuple(out)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
