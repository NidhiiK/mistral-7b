"""
Model hyper-parameters.

Every number in MISTRAL_7B_V01 comes from Table 1 of the Mistral 7B paper
(arXiv:2310.06825) and from the official config.json on Hugging Face.
"""
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class ModelArgs:
    dim: int = 4096              # width of the residual stream (d_model)
    n_layers: int = 32           # how many transformer blocks are stacked
    head_dim: int = 128          # size of one attention head
    hidden_dim: int = 14336      # inner width of the SwiGLU feed-forward
    n_heads: int = 32            # query heads
    n_kv_heads: int = 8          # key/value heads (GQA: 32 / 8 = 4 query heads share 1 KV head)
    vocab_size: int = 32000      # SentencePiece BPE vocabulary
    norm_eps: float = 1e-5       # epsilon inside RMSNorm
    sliding_window: Optional[int] = 4096   # W in the paper. None = ordinary full causal attention
    max_seq_len: int = 32768     # longest position we precompute RoPE for
    rope_theta: float = 10000.0  # RoPE base frequency

    @property
    def n_rep(self) -> int:
        """How many query heads share one KV head."""
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        return self.n_heads // self.n_kv_heads

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_hf_config(cls, cfg: dict) -> "ModelArgs":
        """Build ModelArgs from a Hugging Face config.json (as a dict)."""
        rope_theta = cfg.get("rope_theta")
        if rope_theta is None:  # newer transformers nest it under rope_parameters
            rope_theta = (cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0)
        return cls(
            dim=cfg["hidden_size"],
            n_layers=cfg["num_hidden_layers"],
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"],
            hidden_dim=cfg["intermediate_size"],
            n_heads=cfg["num_attention_heads"],
            n_kv_heads=cfg["num_key_value_heads"],
            vocab_size=cfg["vocab_size"],
            norm_eps=cfg.get("rms_norm_eps", 1e-5),
            sliding_window=cfg.get("sliding_window"),
            max_seq_len=cfg.get("max_position_embeddings", 32768),
            rope_theta=float(rope_theta),
        )


# The real thing. 7.24B parameters.
MISTRAL_7B_V01 = ModelArgs()

# A pocket-size Mistral with the SAME architecture, small enough to train on a free T4
# in ~30 minutes. Uses the real Mistral tokenizer (vocab 32000).
TINY_MISTRAL = ModelArgs(
    dim=384, n_layers=6, head_dim=64, hidden_dim=1024,
    n_heads=6, n_kv_heads=2, vocab_size=32000,
    sliding_window=128, max_seq_len=1024,
)


def count_params(args: ModelArgs) -> dict:
    """Count parameters by hand. Good exercise: do this on paper first."""
    d, L, hd, H, KV, F, V = (args.dim, args.n_layers, args.head_dim,
                             args.n_heads, args.n_kv_heads, args.hidden_dim, args.vocab_size)
    attn = d * (H * hd) + 2 * d * (KV * hd) + (H * hd) * d   # wq + wk + wv + wo
    ffn = 3 * d * F                                           # w1 + w2 + w3 (SwiGLU has 3 matrices)
    norms = 2 * d                                             # two RMSNorm weight vectors per block
    per_layer = attn + ffn + norms
    embed = V * d
    head = V * d                                              # Mistral does NOT tie embeddings
    total = embed + L * per_layer + d + head
    return {"attention_per_layer": attn, "ffn_per_layer": ffn, "per_layer": per_layer,
            "embedding": embed, "lm_head": head, "total": total}


if __name__ == "__main__":
    for name, a in [("Mistral 7B", MISTRAL_7B_V01), ("Tiny Mistral", TINY_MISTRAL)]:
        c = count_params(a)
        print(f"{name}: {c['total']/1e9:.3f} B params")
