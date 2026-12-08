# multixtract + local vision models (fully offline)

Run the full extract → vision → chunk pipeline with a local HuggingFace vision model. No API key, no cloud, no internet connection after the first model download.

## Models

| Flag | Model | Extra | RAM / VRAM | CPU-friendly? |
|---|---|---|---|---|
| `--model smolvlm` | SmolVLM-2.2B-Instruct | `smolvlm` | ~5 GB RAM | **Yes** (default) |
| `--model qwen` | Qwen2.5-VL-7B-Instruct | `qwen2vl` | ~15 GB VRAM | Slow; GPU recommended |
| `--model llama` | Llama-3.2-11B-Vision-Instruct | `llama` | ~22 GB VRAM | GPU required |

## Install

```bash
# CPU-friendly default (recommended for laptops / VMs without GPU)
pip install "multixtract[pdf,smolvlm]"

# GPU — Qwen2.5-VL (better document/chart accuracy)
pip install "multixtract[pdf,qwen2vl]"

# GPU — Llama 3.2 Vision (highest accuracy, needs ≥16 GB VRAM)
pip install "multixtract[pdf,llama]"

# Optional: 4-bit quantisation (halves VRAM, needs bitsandbytes)
pip install bitsandbytes
```

## Run

```bash
# SmolVLM on CPU — inline, no output files
python ingest.py report.pdf

# SmolVLM on CPU — write JSON output to ./results
python ingest.py report.pdf --output ./results

# Qwen2.5-VL on GPU
python ingest.py report.pdf --model qwen --output ./results

# Llama 3.2 in 4-bit (halves VRAM)
python ingest.py report.pdf --model llama --load-in-4bit --output ./results

# Override the model checkpoint (e.g. smaller Qwen variant)
python ingest.py report.pdf --model qwen --model-id Qwen/Qwen2.5-VL-3B-Instruct
```

## How it works

1. `extract_document()` pulls text, tables, and images from the file.
2. The selected local vision model runs `analyze()` on each image, producing captions, OCR text, and descriptions — same output format as the cloud providers.
3. `chunk_document()` produces sliding-window text and structured chunks, with vision descriptions embedded in image chunks.
4. With `--output`, results are written to disk via `Pipeline`; without it, the pipeline runs inline and prints sample captions.

Models are downloaded from HuggingFace Hub on first use. Set `HF_HOME` to a persistent directory to cache weights between runs.
