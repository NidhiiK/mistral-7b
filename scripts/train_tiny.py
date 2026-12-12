"""
Train a pocket-size Mistral (same architecture, smaller numbers) on TinyStories.

Free T4 (Kaggle or Colab): ~25-35 minutes for the default settings, and it writes
readable little stories at the end.

    python scripts/train_tiny.py --steps 3000 --out checkpoints/tiny
    # ablations used in notebook 05:
    python scripts/train_tiny.py --n_kv_heads 6 --out checkpoints/mha   # ordinary multi-head attention
    python scripts/train_tiny.py --n_kv_heads 1 --out checkpoints/mqa   # multi-query attention
    python scripts/train_tiny.py --window 32 --out checkpoints/w32       # tiny sliding window
"""
import argparse, json, math, os, sys, time
from dataclasses import replace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mistral_scratch import Transformer, TINY_MISTRAL, generate_ids  # noqa: E402


def get_data(tokenizer_name: str, n_stories: int, cache_path: str):
    """Tokenize TinyStories once and keep it as one long 1-D tensor of token ids."""
    if os.path.exists(cache_path):
        return torch.load(cache_path)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    data = {}
    for split, n in [("train", n_stories), ("validation", 2000)]:
        ds = load_dataset("roneneldan/TinyStories", split=f"{split}[:{n}]")
        # datasets>=4 returns a lazy Column for ds["text"], not a list; the tokenizer
        # only accepts real str / list[str], so materialise it (and drop empty rows).
        texts = [t for t in ds["text"] if isinstance(t, str) and t.strip()]
        flat = []
        for i in range(0, len(texts), 10_000):   # tokenize in chunks to keep memory flat
            enc = tok(texts[i:i + 10_000], add_special_tokens=False)["input_ids"]
            for ids in enc:                      # <s> story </s> <s> story </s> ...
                flat += [tok.bos_token_id] + ids + [tok.eos_token_id]
        data[split] = torch.tensor(flat, dtype=torch.int32)
        print(f"{split}: {len(flat)/1e6:.1f}M tokens")
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(data, cache_path)
    return data


def batches(data: torch.Tensor, block: int, bs: int, device):
    """Random crops of length block+1: input = first block tokens, target = shifted by one."""
    ix = torch.randint(0, len(data) - block - 1, (bs,))
    x = torch.stack([data[i:i + block] for i in ix]).long()
    y = torch.stack([data[i + 1:i + block + 1] for i in ix]).long()
    return x.to(device), y.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--n_kv_heads", type=int, default=TINY_MISTRAL.n_kv_heads)
    p.add_argument("--window", type=int, default=TINY_MISTRAL.sliding_window)
    p.add_argument("--n_layers", type=int, default=TINY_MISTRAL.n_layers)
    p.add_argument("--n_stories", type=int, default=300_000)
    p.add_argument("--tokenizer", default="mistralai/Mistral-7B-v0.1")
    p.add_argument("--out", default="checkpoints/tiny")
    p.add_argument("--data_cache", default="data/tinystories_tok.pt")
    a = p.parse_args()

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = replace(TINY_MISTRAL, n_kv_heads=a.n_kv_heads, sliding_window=a.window or None, n_layers=a.n_layers)
    model = Transformer(args).to(device)
    print(f"params: {model.num_params()/1e6:.1f}M | {args}")

    data = get_data(a.tokenizer, a.n_stories, a.data_cache)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    # T4 has no bfloat16, so we use float16 + a gradient scaler. A100/H100: bf16, no scaler needed.
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=(device == "cuda" and not use_bf16))

    def lr_at(step):  # linear warm-up, then cosine decay to 10%
        warm = 200
        if step < warm:
            return a.lr * step / warm
        prog = (step - warm) / max(1, a.steps - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    @torch.no_grad()
    def val_loss(n=20):
        model.eval()
        tot = 0.0
        for _ in range(n):
            x, y = batches(data["validation"], a.block, a.batch, device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(x)
            tot += torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
        model.train()
        return tot / n

    log = []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = batches(data["train"], a.block, a.batch, device)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
            logits = model(x)
        # next-token prediction = cross-entropy between predicted distribution and the real next token
        loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 100 == 0 or step == 1:
            entry = dict(step=step, train_loss=loss.item(), lr=lr_at(step), elapsed_s=time.time() - t0)
            if step % 500 == 0 or step == a.steps:
                entry["val_loss"] = val_loss()
            log.append(entry)
            print(entry)

    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(args.to_dict(), f, indent=2)
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)

    # quick sample
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model.eval()
    ids = tok.encode("Once upon a time")
    out = list(generate_ids(model, ids, 120, temperature=0.8, top_p=0.95, eos_id=tok.eos_token_id))
    print("\nSAMPLE:", tok.decode(ids + out, skip_special_tokens=True))


if __name__ == "__main__":
    main()
