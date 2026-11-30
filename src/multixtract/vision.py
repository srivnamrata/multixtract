"""Vendor-neutral vision helpers.

These utilities are reused by concrete VisionModel providers:
  * a default system prompt that yields CAPTION / OCR_TEXT / DESCRIPTION
  * base64 data-URL encoding with a fast path + PIL resize fallback
  * a parser that turns the structured response into a VisionResult
  * helpers for detecting and counting per-element inventory entries

No vendor SDK is imported here — only Pillow (already a core dependency).
"""
from __future__ import annotations

import base64
import io
import re
from typing import Dict

from PIL import Image

from .interfaces import VisionResult

# Default prompt — providers may override. Produces a strict, parseable format.
# Works across vision backends (GPT-4o, Azure OpenAI, local Llama / Qwen / SmolVLM).
#
# Three-step design:
#   Step 1 — INVENTORY: enumerate every distinct visual element before describing anything.
#             Forces element-boundary awareness on pages with multiple figures.
#   Step 2 — ELEMENT descriptions inside DESCRIPTION: each element gets its own block,
#             typed and described with the detail appropriate for that element type.
#   Step 3 — Self-audit: cross-check OCR_TEXT against DESCRIPTION so no numbers are lost.
#
# DESCRIPTION may span many lines; parse_vision_response captures the full block.
DEFAULT_SYSTEM_PROMPT = (
    "You are a meticulous image-analysis assistant for technical documents, "
    "presentations, datasheets, reports, academic papers, and any other visual "
    "content. Respond using EXACTLY the three labelled sections below — "
    "CAPTION, OCR_TEXT, DESCRIPTION — in this order, with nothing before or after.\n\n"

    "CAPTION: <one concise sentence naming the overall image or page>\n\n"

    "OCR_TEXT: <every piece of visible text verbatim — titles, labels, numbers with "
    "units, axis ticks, legend entries, callouts, table cells, annotations, footnotes; "
    "separate items with semicolons; write NONE if there is no text>\n\n"

    "DESCRIPTION:\n"
    "INVENTORY — First, list every distinct visual element present. Use one line per "
    "element. Never collapse two separate charts, tables, or diagrams into one entry.\n"
    "  ELEMENT 1: <type: chart/table/diagram/photograph/text-block/screenshot/map/other>"
    " — <one-line factual description>\n"
    "  ELEMENT 2: <type> — <one-line factual description>\n"
    "  (continue for every element)\n\n"
    "Then describe each element in full, labelled ELEMENT 1:, ELEMENT 2:, etc.:\n"
    "  • Chart or plot — chart type (line/bar/scatter/histogram/etc.), x-axis name and "
    "unit, y-axis name and unit, approximate data range, number of series or traces, "
    "reference lines or thresholds, overall trend or pattern.\n"
    "  • Table — transcribe as a Markdown table with exact column headers; include every "
    "row; write — for blank cells.\n"
    "  • Diagram, schematic, or engineering drawing — components and their arrangement, "
    "flow direction or relationships, any visible dimensions, tolerances, or part labels.\n"
    "  • Photograph — subject, orientation, notable visible features.\n"
    "  • Text-block or form — all key-value pairs and numeric fields.\n"
    "  • Other — describe what is shown and any structured data visible.\n"
    "Do NOT invent details that are not visible in the image.\n\n"
    "SELF-AUDIT — After completing the element descriptions, scan your OCR_TEXT. "
    "Every numeric value and label in OCR_TEXT must appear somewhere in the element "
    "descriptions above. If any are missing, add them under 'Additional values:'."
)

# Regex to identify ELEMENT N: entries in a DESCRIPTION block.
#
# Design note — why max(N) rather than len(matches):
#   The structured prompt instructs the model to use "ELEMENT N:" labels in TWO
#   distinct sections within DESCRIPTION:
#     1. The INVENTORY list  ("ELEMENT 1: chart — bar chart of revenue")
#     2. The per-element detail blocks ("ELEMENT 1: Bar chart with X-axis = ...")
#   A page with N real elements therefore produces 2N (or more) "ELEMENT N:"
#   occurrences.  Counting raw occurrences would return 2N and cause the
#   dense-page crop pass to slice the image into twice as many strips as needed.
#
#   The correct quantity — number of distinct elements — equals the highest
#   sequential index seen.  The model assigns consecutive integers starting at 1,
#   so max(N across all matches) == element count regardless of how many times
#   each label appears across the INVENTORY and detail sections.
#
# The negative lookahead (?![\s]*<) excludes template placeholder lines such as
# "ELEMENT 1: <type: chart/table/...>" that a prompt-parroting model echoes
# verbatim — those are not real inventory entries.
_INVENTORY_ELEMENT_RE = re.compile(r"ELEMENT\s+(\d+)\s*:\s*(?![\s]*<)", re.IGNORECASE)


def count_inventory_elements(description: str) -> int:
    """Return the number of distinct elements identified in a vision DESCRIPTION.

    Derives the count from the maximum ``ELEMENT N`` index seen across the full
    DESCRIPTION block rather than counting raw occurrences.  This is correct
    because the structured prompt produces ``ELEMENT N:`` labels in both the
    INVENTORY list and the per-element detail sections — a page with N elements
    produces 2N label occurrences but the highest index is always N.

    Template placeholder lines (e.g. ``ELEMENT 1: <type: chart/...>``) are
    excluded by the negative lookahead in the regex and do not affect the result.

    Returns 0 for empty or ``None`` input.
    """
    matches = _INVENTORY_ELEMENT_RE.findall(description or "")
    return max((int(m) for m in matches), default=0)


# MIME types commonly supported natively by vision models via data URL.
_SUPPORTED_MIME: Dict[str, str] = {
    "png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg",
    "gif": "image/gif", "webp": "image/webp",
}

_MAX_VISION_DIM = 2048  # Typical internal cap for "high" detail mode.


def to_data_url(image_bytes: bytes, ext: str, width: int = 0, height: int = 0) -> str:
    """Convert raw image bytes to a base64 data URL.

    Fast path: when dimensions are known, the format is supported, and the
    image is within the size cap, skip PIL entirely (pure base64 encode).
    Slow path: open with PIL to resize (> max dim) or convert unsupported
    formats to PNG.
    """
    mime = _SUPPORTED_MIME.get(ext.lower())

    if mime and width > 0 and height > 0 and max(width, height) <= _MAX_VISION_DIM:
        return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"

    img = Image.open(io.BytesIO(image_bytes))
    try:
        width, height = img.size
        if max(width, height) > _MAX_VISION_DIM or mime is None:
            orig = img
            img = orig.convert("RGB")
            orig.close()
            if max(width, height) > _MAX_VISION_DIM:
                img.thumbnail((_MAX_VISION_DIM, _MAX_VISION_DIM), Image.Resampling.LANCZOS)
            png_buffer = io.BytesIO()
            img.save(png_buffer, format="PNG")
            image_bytes = png_buffer.getvalue()
            mime = "image/png"
    finally:
        img.close()

    return f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"


def parse_vision_response(text: str) -> VisionResult:
    """Parse a structured CAPTION/OCR_TEXT/DESCRIPTION response.

    Each section may span multiple lines (common with local vision models);
    a section runs until the next labelled marker. Falls back to using the whole
    response as the description if the model did not follow the format.
    """
    result = VisionResult()
    key_map = {"CAPTION": "caption", "OCR_TEXT": "ocr_text", "DESCRIPTION": "description"}
    buffers: Dict[str, list] = {"caption": [], "ocr_text": [], "description": []}

    current = None
    seen: set = set()   # sections already opened — each is valid exactly once
    for raw in (text or "").strip().splitlines():
        line = raw.strip()
        marker = None
        for prefix, attr in key_map.items():
            if attr not in seen and line.upper().startswith(f"{prefix}:"):
                marker = attr
                buffers[attr].append(line.split(":", 1)[1].strip())
                break
        if marker is not None:
            current = marker
            seen.add(marker)
        elif current is not None and line:
            buffers[current].append(line)

    for attr, parts in buffers.items():
        # CAPTION and OCR_TEXT are single-line fields — join with spaces.
        # DESCRIPTION may contain structured multi-line content (Markdown tables,
        # ELEMENT N: blocks) — join with newlines to preserve structure.
        sep = "\n" if attr == "description" else " "
        value = sep.join(p for p in parts if p).strip()
        if value:
            setattr(result, attr, value)

    # Treat explicit "none" OCR sentinel as empty.
    if result.ocr_text.strip().upper() in {"NONE", "N/A"}:
        result.ocr_text = ""

    if not result.description:
        result.description = (text or "").strip()
    return result
