"""
Rolling Buffer KV Cache (Mistral 7B paper, Section 2, Figure 2).

Why a KV cache at all?
  When generating token t, the keys/values of tokens 0..t-1 do not change
  (causal attention). Recomputing them every step is wasted work, so we store them.

Why ROLLING?
  With sliding-window attention of size W, token t only looks at tokens
  t-W+1 .. t. Anything older is never read again. So the cache only needs W
  slots. Token at position i is written to slot (i mod W), overwriting the
  token from position i-W, which has just fallen out of the window.
  Memory stays constant no matter how long the sequence gets.

Why the slot order does not matter:
  RoPE is applied to keys BEFORE they are cached, so each key already "knows"
  its own position. Attention is a weighted sum, which is order-independent.
  We only need a mask saying which slots are valid and inside the window.
"""
from typing import Optional
import torch


class RollingKVCache:
    def __init__(self, n_layers: int, batch: int, n_kv_heads: int, head_dim: int,
                 capacity: int, window: Optional[int], dtype, devices):
        """
        capacity: number of slots. = W for sliding window, = max_seq_len for full attention.
        window:   W, or None for full causal attention.
        devices:  one torch.device per layer (lets layers live on different GPUs).
        """
        self.capacity, self.window = capacity, window
        self.k = [torch.zeros(batch, n_kv_heads, capacity, head_dim, dtype=dtype, device=devices[i])
                  for i in range(n_layers)]
        self.v = [torch.zeros_like(t) for t in self.k]
        # absolute position stored in each slot; -1 = empty
        self.slot_pos = [torch.full((capacity,), -1, dtype=torch.long, device=devices[i])
                         for i in range(n_layers)]
        self.seen = 0  # how many tokens have gone through the model so far

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def attend_inputs(self, layer: int, k_new, v_new, q_pos: torch.Tensor):
        """
        Combine cached keys with the new chunk's keys and build the attention mask.
        k_new, v_new: (B, KV, n_new, hd) already RoPE-rotated
        q_pos:        (n_new,) absolute positions of the new tokens
        returns keys, values, boolean mask (n_new, n_cached + n_new) where True = may attend
        """
        keys = torch.cat([self.k[layer], k_new], dim=2)
        vals = torch.cat([self.v[layer], v_new], dim=2)
        k_pos = torch.cat([self.slot_pos[layer], q_pos.to(self.slot_pos[layer].device)])
        q = q_pos.to(k_pos.device)[:, None]
        kp = k_pos[None, :]
        mask = (kp >= 0) & (kp <= q)                  # slot is filled, and causal
        if self.window is not None:
            mask &= kp > q - self.window              # inside the sliding window
        return keys, vals, mask

    def write(self, layer: int, k_new, v_new, q_pos: torch.Tensor):
        """Store the new keys/values. Only the last `capacity` of them can survive."""
        n = k_new.shape[2]
        keep = min(n, self.capacity)
        pos = q_pos[-keep:].to(self.slot_pos[layer].device)
        slots = pos % self.capacity                   # THE rolling buffer trick: i mod W
        self.k[layer][:, :, slots] = k_new[:, :, -keep:]
        self.v[layer][:, :, slots] = v_new[:, :, -keep:]
        self.slot_pos[layer][slots] = pos
