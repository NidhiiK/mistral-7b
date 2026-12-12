"""
Load real Mistral weights from a Hugging Face checkpoint into OUR Transformer.

Nothing here uses transformers' model code. We only read the raw tensors from
the .safetensors files and put them into our own nn.Modules.
"""
import json
import os
from typing import Dict, List, Optional

import torch

from .config import ModelArgs
from .model import Transformer

# Hugging Face name  ->  our name (same as the official mistral-src reference)
HF_TO_OURS = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    "lm_head.weight": "output.weight",
}
HF_LAYER_MAP = {
    "self_attn.q_proj.weight": "attention.wq.weight",
    "self_attn.k_proj.weight": "attention.wk.weight",
    "self_attn.v_proj.weight": "attention.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
}


def hf_key_to_ours(k: str) -> Optional[str]:
    if k in HF_TO_OURS:
        return HF_TO_OURS[k]
    if k.startswith("model.layers."):
        _, _, idx, rest = k.split(".", 3)
        if rest in HF_LAYER_MAP:
            return f"layers.{idx}.{HF_LAYER_MAP[rest]}"
    return None  # e.g. rotary inv_freq buffers in old checkpoints: we compute those ourselves


def convert_hf_state_dict(hf_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in hf_sd.items():
        nk = hf_key_to_ours(k)
        if nk is not None:
            out[nk] = v
    return out


def device_for(name: str, n_layers: int, devices: List[torch.device]) -> torch.device:
    """Split layers evenly over the given devices (simple pipeline parallelism)."""
    if name.startswith("layers."):
        i = int(name.split(".")[1])
        return devices[min(i * len(devices) // n_layers, len(devices) - 1)]
    if name.startswith("tok_embeddings"):
        return devices[0]
    return devices[-1]  # norm + output head live with the last layers


def load_mistral_from_hf(repo_or_path: str = "mistralai/Mistral-7B-v0.1",
                         dtype=torch.float16,
                         devices: Optional[List[str]] = None,
                         token: Optional[str] = None) -> Transformer:
    """
    repo_or_path: HF repo id or a local folder with config.json + model-*.safetensors
    devices: e.g. ["cuda:0", "cuda:1"] on Kaggle T4 x2. Layers 0-15 go to GPU 0, 16-31 to GPU 1.
    """
    from safetensors import safe_open

    if os.path.isdir(repo_or_path):
        folder = repo_or_path
    else:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(repo_or_path, token=token,
                                   allow_patterns=["config.json", "model-*.safetensors",
                                                   "model.safetensors", "*.json", "tokenizer*"])
    with open(os.path.join(folder, "config.json")) as f:
        args = ModelArgs.from_hf_config(json.load(f))

    devices = [torch.device(d) for d in (devices or ["cpu"])]

    # Build the model on the "meta" device: shapes only, zero memory.
    with torch.device("meta"):
        model = Transformer(args)

    # Read each tensor straight onto its final device, so we never hold two copies.
    state = {}
    files = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors")
                   and (f.startswith("model-") or f == "model.safetensors"))
    for fname in files:
        with safe_open(os.path.join(folder, fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                nk = hf_key_to_ours(k)
                if nk is None:
                    continue
                state[nk] = f.get_tensor(k).to(dtype).to(device_for(nk, args.n_layers, devices))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected, unexpected
    assert not missing, f"missing weights: {missing[:5]}"
    model.eval()
    return model
