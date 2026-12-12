"""
Rotary Positional Embedding (RoPE), Su et al. 2021 (arXiv:2104.09864).

Idea in one line: instead of ADDING a position vector to each token, we ROTATE
the query and key vectors by an angle proportional to the token's position.
Then the dot product q_m . k_n only depends on (m - n): relative position for free.

Two equivalent layouts exist:
  * "interleaved" pairs (x0,x1), (x2,x3), ...  -> original Meta / Mistral reference code
  * "half split"  pairs (x0, x_{d/2}), (x1, x_{d/2+1}), ... -> Hugging Face
We use the half-split layout because we load Hugging Face checkpoints, whose
wq/wk rows were permuted during conversion so that this layout gives identical results.
"""
import torch


def rope_frequencies(head_dim: int, theta: float = 10000.0) -> torch.Tensor:
    """theta_i = base^(-2i/d) for i = 0 .. d/2-1. Fast-spinning pairs first, slow ones last."""
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype, device):
    """
    positions: (seq,) absolute token positions (ints)
    returns cos, sin: (seq, head_dim)
    """
    inv_freq = rope_frequencies(head_dim, theta).to(device)
    angles = positions.to(device).float()[:, None] * inv_freq[None, :]   # (seq, d/2): m * theta_i
    angles = torch.cat([angles, angles], dim=-1)                         # (seq, d): same angle for both halves
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1). Together with cos/sin this is a 2-D rotation of each pair."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x:   (batch, heads, seq, head_dim)
    cos: (seq, head_dim)
    Rotation of a 2-D point (a, b) by angle t:  (a cos t - b sin t,  b cos t + a sin t)
    """
    return x * cos[None, None] + rotate_half(x) * sin[None, None]
