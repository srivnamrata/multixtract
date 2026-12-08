"""
multixtract + local vision models (fully offline)
==================================================
Runs the full extract → vision → chunk pipeline with a local HuggingFace
vision model — no API key, no cloud, no internet after the first model download.

Three models are supported; pick the one that fits your hardware:

  Model              Extra             VRAM    CPU-friendly?
  ---------          -----             ------  -------------
  SmolVLM-2.2B       smolvlm           ~5 GB   Yes (recommended for CPU)
  Qwen2.5-VL-7B      qwen2vl           ~15 GB  Slow; GPU recommended
  Llama-3.2-11B      llama             ~22 GB  GPU required (≥16 GB VRAM)

Install (pick one):
    pip install "multixtract[pdf,smolvlm]"    # CPU-friendly default
    pip install "multixtract[pdf,qwen2vl]"    # GPU recommended
    pip install "multixtract[pdf,llama]"      # GPU required

    # For 4-bit quantisation (halves VRAM):
    pip install bitsandbytes

Run:
    python examples/local_vision/ingest.py report.pdf
    python examples/local_vision/ingest.py report.pdf --model qwen
    python examples/local_vision/ingest.py report.pdf --model llama --load-in-4bit
    python examples/local_vision/ingest.py report.pdf --output ./results
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

_MODELS = {
    "smolvlm": {
        "class":      "SmolVLMVisionModel",
        "module":     "multixtract.providers.smolvlm",
        "default_id": "HuggingFaceTB/SmolVLM-2.2B-Instruct",
        "extra":      "smolvlm",
        "note":       "2.2B — CPU-friendly, ~5 GB RAM",
    },
    "qwen": {
        "class":      "Qwen2VLVisionModel",
        "module":     "multixtract.providers.qwen2vl",
        "default_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "extra":      "qwen2vl",
        "note":       "7B — GPU recommended, ~15 GB VRAM",
    },
    "llama": {
        "class":      "Llama32VisionModel",
        "module":     "multixtract.providers.llama",
        "default_id": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "extra":      "llama",
        "note":       "11B — GPU required, ≥16 GB VRAM",
    },
}


def load_vision_model(model_key: str, model_id: str | None, load_in_4bit: bool):
    cfg = _MODELS[model_key]
    try:
        import importlib
        mod = importlib.import_module(cfg["module"])
        cls = getattr(mod, cfg["class"])
    except ImportError:
        print(
            f"Error: {cfg['class']} requires extra '{cfg['extra']}'.\n"
            f"  pip install 'multixtract[{cfg['extra']}]'"
        )
        sys.exit(1)

    kwargs = {"load_in_4bit": load_in_4bit}
    if model_id:
        kwargs["model_id"] = model_id

    print(f"Loading {cfg['class']} ({cfg['note']}) …")
    if load_in_4bit:
        print("  4-bit quantisation enabled (needs bitsandbytes)")
    return cls(**kwargs)


def ingest(doc_path: str, vision, output_dir: str | None) -> None:
    from multixtract import Pipeline, chunk_document, extract_document
    from multixtract.providers.storage import LocalDiskStore

    base_name = os.path.splitext(os.path.basename(doc_path))[0]

    if output_dir:
        # Full pipeline — writes JSON to disk
        pipeline = Pipeline(
            vision=vision,
            embedder=None,       # no embeddings — purely offline
            store=LocalDiskStore(output_dir),
        )
        print(f"\nProcessing: {doc_path}")
        result = pipeline.process(doc_path)
        print(f"  {len(result.document['pgs'])} pages")
        print(f"  {len(result.image_index)} images analysed by vision model")
        print(f"  {len(result.chunks)} chunks written to {output_dir}/")

        # Show sample captions
        captioned = [img for img in result.image_index if img.get("caption")]
        if captioned:
            print(f"\nSample captions ({min(3, len(captioned))} of {len(captioned)}):")
            for img in captioned[:3]:
                print(f"  [{img['img_id']}] {img['caption']}")
    else:
        # Lightweight — extract, run vision inline, chunk; no output files
        print(f"\nExtracting: {doc_path}")
        document, images = extract_document(doc_path)
        print(f"  {len(document['pgs'])} pages  |  {len(images)} images")

        print("  Running vision model on images …")
        for img in images:
            result = vision.analyze(img["image_bytes"], ext=img.get("ext", "png"))
            if result.caption:
                print(f"  [{img['image_id']}] {result.caption}")

        chunks = chunk_document(
            document,
            base_name=base_name,
            file_path=os.path.abspath(doc_path),
            file_name=os.path.basename(doc_path),
        )
        print(f"\n  {len(chunks)} chunks (use --output to persist to disk)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "multixtract + local vision model: fully offline extract → vision → chunk pipeline."
        )
    )
    parser.add_argument("doc_path", help="Path to document (PDF, DOCX, PPTX, …)")
    parser.add_argument(
        "--model", choices=list(_MODELS), default="smolvlm",
        help="Vision model to use (default: smolvlm — CPU-friendly).",
    )
    parser.add_argument(
        "--model-id", default=None,
        help="Override the HuggingFace model ID (e.g. Qwen/Qwen2.5-VL-3B-Instruct).",
    )
    parser.add_argument(
        "--load-in-4bit", action="store_true",
        help="Load the model in 4-bit (needs bitsandbytes). Halves VRAM usage.",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Write JSON output to this directory. Omit to run inline without saving.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.doc_path):
        print(f"File not found: {args.doc_path}")
        sys.exit(1)

    vision = load_vision_model(args.model, args.model_id, args.load_in_4bit)
    ingest(args.doc_path, vision, args.output)
