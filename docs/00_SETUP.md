# 00 · Setup: accounts, tools, and where each part runs

You do **not** need Colab Pro or RunPod. Everything below is free.

## Where each part of the project runs

| Part | Needs | Free option | Notebook |
|---|---|---|---|
| Foundations, building the model, all tests | CPU | your laptop, or any free notebook | 01, 02 |
| Train tiny Mistral, ablations | 1 small GPU, ~2 h total | **Kaggle** (GPU T4 x2, ~30 h/week) or Colab free T4 | 03, 05 |
| Load the real 7.24B weights in fp16 | ~15 GB GPU memory | **Kaggle GPU T4 x2** (2 × 15 GB). Our loader splits layers 0–15 / 16–31 over the 2 GPUs | 04 |
| Mistral vs Llama 2 comparison | 4-bit models on a T4 | Kaggle | 06 |
| Live chat demo | a GPU for 7B, or CPU for the tiny model | Hugging Face **ZeroGPU** Space, or `--share` link from Kaggle | `app/` |
| Interactive visual lab | nothing (static HTML) | **GitHub Pages** | `lab/` |

Why Kaggle over Colab free: Kaggle shows you a fixed weekly GPU quota (around 30 hours) and gives two T4s at once, which is exactly what a 14.5 GB fp16 model needs. Colab's free tier gives at most one T4 with no published quota, so the 7B notebook won't fit there in fp16.

## Step 1 · Accounts (30 minutes, once)

1. **GitHub**: you have one. Create an empty public repo named `mistral-7b-from-scratch` (no README, we bring our own).
2. **Kaggle**: sign up at kaggle.com → Settings → **Phone verification** (required for GPU and internet in notebooks).
3. **Hugging Face**: sign up → Settings → Access Tokens → create a **read** token. Copy it.
   - Open `huggingface.co/mistralai/Mistral-7B-v0.1` and accept the terms if a form appears.
   - Open `huggingface.co/meta-llama/Llama-2-7b-hf` and request access (needed only for notebook 06; approval usually takes a few hours).
4. Put the token in Kaggle: in any notebook, **Add-ons → Secrets → Add → name `HF_TOKEN`**. Tick it for each notebook that needs it.

## Step 2 · Put this repo on your GitHub

On your laptop (Git installed):

```bash
unzip mistral-7b-from-scratch.zip && cd mistral-7b-from-scratch
git init && git add . && git commit -m "Mistral 7B from scratch: model, tests, notebooks, lab"
git branch -M main
git remote add origin https://github.com/<you>/mistral-7b-from-scratch.git
git push -u origin main
```

Then replace `NidhiiK` in the notebooks' first cell (one find-and-replace across the repo) and push again.

Run the tests locally to see everything is wired:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q          # 6 passed
```

## Step 3 · Open notebooks on Kaggle or Colab straight from GitHub

- **Kaggle**: Create → New Notebook → File → **Import Notebook** → GitHub tab → paste your repo URL → pick a notebook. Then right panel: **Accelerator: GPU T4 x2**, **Internet: On**, Secrets: `HF_TOKEN`.
- **Colab**: open `https://colab.research.google.com/github/<you>/mistral-7b-from-scratch/blob/main/notebooks/03_train_tiny_mistral.ipynb`. Runtime → Change runtime type → T4 GPU. Add `HF_TOKEN` in the key icon (Secrets) panel.

The first cell of every notebook clones your repo, so the `mistral_scratch` package is importable.

Saving results back: download the `results/` files from the notebook's output panel and commit them, or (Kaggle) **Save Version** so the run is public and linkable from your README.

## Step 4 · The live demo

**Option A, ZeroGPU Space (best for a public link).** Hugging Face now lets free personal accounts host up to **2 Gradio Spaces on ZeroGPU** if the account has a verified email and is older than 30 days. Free CPU Gradio Spaces now need a paid plan, so pick ZeroGPU.

```bash
pip install -U huggingface_hub && hf auth login
hf repos create <you>/mistral-from-scratch --type space --space-sdk gradio --flavor zero-a10g
git clone https://huggingface.co/spaces/<you>/mistral-from-scratch space && cd space
cp ../app/app.py ../app/requirements.txt . && cp -r ../mistral_scratch .
echo "spaces" >> requirements.txt
```
Add a `README.md` header in the Space (title, `sdk: gradio`, `app_file: app.py`), then in Space Settings add secrets `HF_TOKEN` and variable `MODEL=mistral-7b` (or `MODEL=tiny` with `TINY_REPO=<you>/tiny-mistral-tinystories`). `git push`. If the hardware menu differs from these names when you do it, follow what the Space's settings page shows; Hugging Face changed these plans during 2026.

**Option B, zero accounts.** At the end of notebook 03 or 04 on Kaggle: `!python app/app.py --share` gives a public gradio.live link for ~72 hours. Good for a live interview demo.

## Step 5 · The visual lab on GitHub Pages

Repo → Settings → Pages → Source: **Deploy from a branch** → `main` / `/ (root)`. Your lab is then at `https://<you>.github.io/mistral-7b-from-scratch/lab/`. Put that link at the top of your README.

## Should you use Claude Code?

Yes, for the **typing**, not the **thinking**. A good split:

| You do yourself | Let Claude Code help |
|---|---|
| Read each `docs/L*.md`, do the exercises by hand | Boilerplate: plotting, argparse, file I/O |
| Re-type `model.py` from memory once, then diff it against this one | Explaining an error message or a failing test |
| Predict every experiment's result **before** running it | Refactors, docstrings, README polish |
| Write `results/RESULTS.md` in your own words | Writing extra tests for edge cases you thought of |

Install it by following the Claude Code quickstart on docs.claude.com, then run `claude` inside the repo folder. Good first prompt: *"Read mistral_scratch/model.py and tests/. Quiz me with 10 questions on how sliding-window attention and the rolling cache interact, one at a time, and don't give answers until I reply."*

## Optional paid fallback

If Kaggle's quota runs out, a 24 GB GPU (RTX 3090/4090/A5000 class) on RunPod or similar costs well under a dollar an hour, and notebook 04 runs in under an hour there. Not needed for this project.
