"""
Proof that our implementation computes EXACTLY what Hugging Face's MistralForCausalLM computes.

We build a tiny random Mistral in transformers, copy its weights into our model,
and compare outputs. Sequence length (40) > sliding window (8), so the
sliding-window logic is really exercised. Runs on CPU in a few seconds.

    pytest -q tests/
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from mistral_scratch import Transformer, ModelArgs, convert_hf_state_dict, generate_ids

transformers = pytest.importorskip("transformers")
torch.manual_seed(0)

WINDOW = 8
SEQ = 40


def make_pair(window=WINDOW):
    cfg = transformers.MistralConfig(
        vocab_size=500, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=2, head_dim=16,
        sliding_window=window, max_position_embeddings=256, rms_norm_eps=1e-5,
        rope_theta=10000.0, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "eager"
    hf = transformers.MistralForCausalLM(cfg).eval()
    # random init leaves norms at 1.0; perturb them so the test is not trivially easy
    with torch.no_grad():
        for n, p in hf.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * 0.1)
    ours = Transformer(ModelArgs.from_hf_config(cfg.to_dict())).eval()
    ours.load_state_dict(convert_hf_state_dict(hf.state_dict()), strict=True)
    return hf, ours


@torch.no_grad()
def test_logits_match_full_forward():
    hf, ours = make_pair()
    x = torch.randint(0, 500, (2, SEQ))
    ref = hf(x).logits
    got = ours(x)
    diff = (ref - got).abs().max().item()
    print(f"max |logit diff| = {diff:.2e}")
    assert diff < 1e-4


@torch.no_grad()
def test_full_attention_variant_matches():
    hf, ours = make_pair(window=None)
    x = torch.randint(0, 500, (1, SEQ))
    assert (hf(x).logits - ours(x)).abs().max() < 1e-4


@torch.no_grad()
def test_rolling_cache_equals_no_cache():
    """Decode token-by-token with only W cache slots == one big forward pass."""
    _, ours = make_pair()
    x = torch.randint(0, 500, (1, SEQ))
    ref = ours(x)
    cache = ours.new_cache(rolling=True)
    assert cache.capacity == WINDOW
    outs = [ours(x[:, :5], cache=cache)]                  # prefill 5 tokens
    for t in range(5, SEQ):                               # then one token at a time
        outs.append(ours(x[:, t:t + 1], cache=cache))
    got = torch.cat(outs, dim=1)
    assert (ref - got).abs().max() < 1e-4


@torch.no_grad()
def test_chunked_prefill_equals_no_cache():
    """Paper Section 2: prefill the prompt in chunks of size W."""
    _, ours = make_pair()
    x = torch.randint(0, 500, (1, SEQ))
    ref = ours(x)
    cache = ours.new_cache(rolling=True)
    got = torch.cat([ours(x[:, s:s + WINDOW], cache=cache) for s in range(0, SEQ, WINDOW)], dim=1)
    assert (ref - got).abs().max() < 1e-4


@torch.no_grad()
def test_greedy_generation_matches_hf_generate():
    hf, ours = make_pair()
    prompt = torch.randint(0, 500, (1, 12))
    ref = hf.generate(prompt, max_new_tokens=30, do_sample=False, min_new_tokens=30)[0, 12:].tolist()
    got = list(generate_ids(ours, prompt[0].tolist(), max_new_tokens=30))
    assert ref == got


def test_rope_is_relative():
    """q_m . k_n must depend only on m - n."""
    from mistral_scratch.rope import rope_cos_sin, apply_rope
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    def score(m, n):
        cm, sm = rope_cos_sin(torch.tensor([m]), 16, 10000.0, torch.float32, "cpu")
        cn, sn = rope_cos_sin(torch.tensor([n]), 16, 10000.0, torch.float32, "cpu")
        return (apply_rope(q, cm, sm) * apply_rope(k, cn, sn)).sum().item()
    assert abs(score(10, 7) - score(103, 100)) < 1e-4
    assert abs(score(10, 7) - score(10, 2)) > 1e-3
