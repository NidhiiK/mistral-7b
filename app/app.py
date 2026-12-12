"""
Mistral-from-scratch demo app (Gradio).

Runs anywhere:
  * Kaggle / Colab:   python app/app.py --share        (temporary public link, free)
  * Hugging Face Space on ZeroGPU (free accounts: up to 2 ZeroGPU Spaces)  -> see docs/00_SETUP.md
  * Laptop CPU:       MODEL=tiny python app/app.py

Env vars:
  MODEL      = tiny | mistral-7b          (default: tiny)
  TINY_REPO  = your-hf-user/tiny-mistral-tinystories   (folder with model.pt + config.json)
  HF_TOKEN   = token for gated downloads
"""
import io, json, os, sys, time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # when mistral_scratch is copied next to app.py
from mistral_scratch import Transformer, ModelArgs, load_mistral_from_hf, generate_ids  # noqa: E402
from mistral_scratch.experiments import kv_cache_bytes  # noqa: E402

try:                      # ZeroGPU: GPU is attached only inside functions decorated with @spaces.GPU
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn=None, **_):
        return fn if fn else (lambda f: f)

from transformers import AutoTokenizer  # noqa: E402

MODEL = os.environ.get("MODEL", "tiny")
TOKEN = os.environ.get("HF_TOKEN")
device = "cuda" if (torch.cuda.is_available() or os.environ.get("SPACES_ZERO_GPU")) else "cpu"
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1", token=TOKEN)

if MODEL == "mistral-7b":
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = load_mistral_from_hf("mistralai/Mistral-7B-v0.1", dtype=dtype, devices=[device], token=TOKEN)
else:
    from huggingface_hub import snapshot_download
    folder = os.environ.get("TINY_DIR") or snapshot_download(os.environ.get("TINY_REPO", "YOUR_HF_USERNAME/tiny-mistral-tinystories"))
    args = ModelArgs(**json.load(open(os.path.join(folder, "config.json"))))
    model = Transformer(args)
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu"))
    model = model.to(device)
model.eval()
TRAINED_W = model.args.sliding_window


def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    from PIL import Image
    return Image.open(buf)


@gpu(duration=60)
def run_generate(prompt, max_new, temperature, rolling, window):
    model.args.sliding_window = int(window) if window else TRAINED_W
    stats = {}
    ids = tok.encode(prompt)
    out = list(generate_ids(model, ids, int(max_new), temperature=float(temperature), top_p=0.95,
                            rolling=rolling, eos_id=tok.eos_token_id, stats=stats))
    model.args.sliding_window = TRAINED_W
    text = tok.decode(out, skip_special_tokens=True)
    info = (f"**{stats['new_tokens']} tokens** at **{stats['tokens_per_s']:.1f} tok/s**  ·  "
            f"KV cache **{stats['kv_cache_MB']:.2f} MB** ({stats['cache_slots']} slots/layer)  ·  "
            f"prompt {len(ids)} tokens, window W = {int(window) if window else TRAINED_W}")
    return prompt + text, info


@gpu(duration=60)
def run_xray(prompt, layer, head, window):
    model.args.sliding_window = int(window) if window else TRAINED_W
    ids = torch.tensor([tok.encode(prompt)[:96]], device=device)
    with torch.no_grad():
        _, attns = model(ids, return_attn=True)
    model.args.sliding_window = TRAINED_W
    layer = min(int(layer), len(attns) - 1)
    head = min(int(head), attns[layer].shape[1] - 1)
    a = attns[layer][0, head].float().cpu()
    labels = [tok.decode([t]) for t in ids[0].tolist()]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(a, cmap="magma")
    if len(labels) <= 40:
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_title(f"layer {layer}, head {head}  (rows: query, cols: key)")
    return fig_to_img(fig)


def kv_calc(n_layers, n_heads, n_kv, head_dim, seq_len, window):
    a = ModelArgs(n_layers=int(n_layers), n_heads=int(n_heads), n_kv_heads=int(n_kv), head_dim=int(head_dim),
                  sliding_window=int(window))
    T = int(seq_len)
    vals = {"MHA, normal cache": kv_cache_bytes(a, T, n_kv_heads=int(n_heads), rolling=False),
            f"GQA ({int(n_kv)} KV heads)": kv_cache_bytes(a, T, rolling=False),
            "GQA + rolling buffer": kv_cache_bytes(a, T, rolling=True)}
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(list(vals), [v / 2**30 for v in vals.values()], color=["#999", "#4a7", "#e60"])
    ax.set_xlabel("GiB (fp16, batch 1)")
    for i, v in enumerate(vals.values()):
        ax.text(v / 2**30, i, f" {v/2**30:.2f}", va="center")
    return fig_to_img(fig)


with gr.Blocks(title="Mistral from scratch") as demo:
    gr.Markdown(f"# Mistral 7B, re-implemented from scratch\nModel loaded: **{MODEL}** "
                f"({model.num_params()/1e6:.0f}M params, W = {TRAINED_W}). Every forward pass runs through my own PyTorch code.")
    with gr.Tab("Generate"):
        p = gr.Textbox("Once upon a time", label="Prompt", lines=3)
        with gr.Row():
            n = gr.Slider(8, 256, 96, step=8, label="max new tokens")
            t = gr.Slider(0, 1.5, 0.7, step=0.05, label="temperature (0 = greedy)")
            w = gr.Number(0, label="override window W (0 = as trained)")
            r = gr.Checkbox(True, label="rolling buffer cache")
        out, info = gr.Textbox(label="Output", lines=8), gr.Markdown()
        gr.Button("Generate", variant="primary").click(run_generate, [p, n, t, r, w], [out, info])
    with gr.Tab("Attention X-ray"):
        p2 = gr.Textbox("Lily had a red ball. She threw the ball to her dog, and the dog brought it back to Lily.", label="Text", lines=3)
        with gr.Row():
            L = gr.Slider(0, model.args.n_layers - 1, model.args.n_layers - 1, step=1, label="layer")
            H = gr.Slider(0, model.args.n_heads - 1, 0, step=1, label="head")
            w2 = gr.Number(16, label="window W for this view (0 = as trained)")
        img = gr.Image(label="attention map")
        gr.Button("Show attention").click(run_xray, [p2, L, H, w2], img)
    with gr.Tab("KV-cache calculator"):
        gr.Markdown("Defaults = Mistral 7B. Move the sliders and watch why GQA + rolling buffer matter.")
        with gr.Row():
            cl = gr.Slider(1, 80, 32, step=1, label="layers"); ch = gr.Slider(1, 64, 32, step=1, label="query heads")
            ck = gr.Slider(1, 64, 8, step=1, label="KV heads"); cd = gr.Slider(32, 256, 128, step=32, label="head dim")
        with gr.Row():
            cs = gr.Slider(1024, 131072, 32768, step=1024, label="sequence length"); cw = gr.Slider(256, 32768, 4096, step=256, label="window W")
        img2 = gr.Image(label="memory")
        gr.Button("Compute").click(kv_calc, [cl, ch, ck, cd, cs, cw], img2)

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
