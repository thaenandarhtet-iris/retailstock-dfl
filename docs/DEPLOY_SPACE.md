# Deploying the demo to Hugging Face Spaces

The live demo is a **static** Space: `space/index.html` draws the charts in the browser (Chart.js) from
`space/data/decisions.csv` and `space/data/sensitivity.csv`. Static Spaces are free. Hugging Face now requires a PRO
subscription to host Gradio apps on CPU, so the Gradio version in `demo/` is for running locally only.

Live: https://huggingface.co/spaces/iris-htet/retailstock-dfl

## Update it after results change

```bash
python -m src.export_demo          # rewrites demo/data/ and space/data/
hf auth login                      # once per machine, with a write token from huggingface.co/settings/tokens
hf upload iris-htet/retailstock-dfl space . --repo-type=space
```

## Try it locally

```bash
cd space && python -m http.server 8000     # then open http://localhost:8000
```

The page has to be served over HTTP (not opened as a file), because it fetches the CSV files.
