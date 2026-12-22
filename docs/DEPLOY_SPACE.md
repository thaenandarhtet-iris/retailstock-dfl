# Deploying the demo to Hugging Face Spaces

The `demo/` folder is a complete Space: `app.py`, `requirements.txt`, `README.md` (its header configures the Space)
and `data/`. It runs on the free CPU tier and needs no secrets.

## 1. Regenerate the demo data (only if results changed)

```bash
python -m src.export_demo
```

## 2. Try it locally

```bash
pip install -r demo/requirements.txt
python demo/app.py
```

Open http://localhost:7860.

## 3. Create the Space

1. Sign in at huggingface.co and go to **New Space** (huggingface.co/new-space).
2. Space name: `retailstock-dfl` (any name works). License: MIT.
3. SDK: **Gradio**. Hardware: **CPU basic (free)**. Visibility: **Public**.
4. Click **Create Space**.

## 4. Upload the files

**Option A, in the browser (simplest):** on the new Space, open **Files**, choose **Add file → Upload files**, and
drag in the *contents* of `demo/`: `app.py`, `requirements.txt`, `README.md` and the `data` folder. Commit. Replace
the README Hugging Face created with this one.

**Option B, from the terminal:** create a write token at huggingface.co/settings/tokens, then:

```bash
pip install -U huggingface_hub
hf auth login
hf upload <your-username>/retailstock-dfl demo . --repo-type=space
```

The build takes a minute or two. The Space's **Logs** tab shows errors if it fails.

## 5. Link it

Put the Space URL in the repo README (badge plus a link above the results table), and in the GitHub repo's
"About" website field.
