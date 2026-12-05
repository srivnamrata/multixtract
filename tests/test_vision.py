"""Unit tests for vision.py — to_data_url, parse_vision_response, and dense-page helpers."""
from __future__ import annotations

import base64
import io

from PIL import Image

from multixtract.vision import (
    DEFAULT_SYSTEM_PROMPT,
    count_inventory_elements,
    parse_vision_response,
    to_data_url,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _png_bytes(width: int, height: int, color=(100, 150, 200)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(width: int = 100, height: int = 80) -> bytes:
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# to_data_url — fast path
# ---------------------------------------------------------------------------

def test_to_data_url_fast_path_for_small_png():
    data = _png_bytes(100, 80)
    url = to_data_url(data, "png", width=100, height=80)
    assert url.startswith("data:image/png;base64,")
    decoded = base64.b64decode(url.split(",", 1)[1])
    assert decoded == data


def test_to_data_url_fast_path_for_jpeg():
    data = _jpeg_bytes(200, 150)
    url = to_data_url(data, "jpeg", width=200, height=150)
    assert url.startswith("data:image/jpeg;base64,")


def test_to_data_url_fast_path_for_jpg_extension():
    data = _jpeg_bytes(50, 50)
    url = to_data_url(data, "jpg", width=50, height=50)
    assert url.startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# to_data_url — PIL slow path (lines 63-79)
# ---------------------------------------------------------------------------

def test_to_data_url_slow_path_no_dimensions():
    """width=0, height=0 forces the PIL slow path even for a small PNG."""
    data = _png_bytes(50, 50)
    url = to_data_url(data, "png", width=0, height=0)
    assert url.startswith("data:image/png;base64,") or url.startswith("data:image/")


def test_to_data_url_slow_path_unsupported_extension():
    """An unsupported extension (e.g. 'bmp') forces PIL conversion to PNG."""
    img = Image.new("RGB", (60, 60), color=(10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    data = buf.getvalue()
    url = to_data_url(data, "bmp", width=60, height=60)
    # Should be converted to PNG
    assert url.startswith("data:image/png;base64,")


def test_to_data_url_slow_path_oversized_image():
    """An image > 2048px must be resized down via thumbnail."""
    data = _png_bytes(3000, 2500)
    url = to_data_url(data, "png", width=3000, height=2500)
    assert url.startswith("data:image/png;base64,")
    # Decode and verify the image was actually resized
    decoded = base64.b64decode(url.split(",", 1)[1])
    result_img = Image.open(io.BytesIO(decoded))
    assert max(result_img.size) <= 2048


# ---------------------------------------------------------------------------
# parse_vision_response
# ---------------------------------------------------------------------------

def test_parse_all_three_sections():
    text = "CAPTION: a bar chart\nOCR_TEXT: Q1;Q2;Q3\nDESCRIPTION: bar chart of revenue"
    result = parse_vision_response(text)
    assert result.caption == "a bar chart"
    assert result.ocr_text == "Q1;Q2;Q3"
    assert result.description == "bar chart of revenue"


def test_parse_multiline_description():
    text = "CAPTION: fig 1\nOCR_TEXT: NONE\nDESCRIPTION: first line\nsecond line\nthird line"
    result = parse_vision_response(text)
    assert "first line" in result.description
    assert "second line" in result.description
    assert result.ocr_text == ""  # NONE sentinel cleared


def test_parse_ocr_none_sentinel_cleared():
    for sentinel in ("NONE", "N/A"):
        text = f"CAPTION: x\nOCR_TEXT: {sentinel}\nDESCRIPTION: desc"
        result = parse_vision_response(text)
        assert result.ocr_text == "", f"sentinel '{sentinel}' should clear ocr_text"


def test_parse_falls_back_to_full_text_when_no_markers():
    text = "The image shows a complex schematic diagram."
    result = parse_vision_response(text)
    assert result.description == text


def test_parse_empty_string():
    result = parse_vision_response("")
    assert result.caption == ""
    assert result.ocr_text == ""
    assert result.description == ""


def test_parse_none_input():
    result = parse_vision_response(None)  # type: ignore[arg-type]
    assert result.description == ""


def test_parse_case_insensitive_markers():
    text = "caption: small caps\nocr_text: text\ndescription: a diagram"
    result = parse_vision_response(text)
    assert result.caption == "small caps"


# ---------------------------------------------------------------------------
# DEFAULT_SYSTEM_PROMPT structure
# ---------------------------------------------------------------------------

def test_default_prompt_contains_inventory_instruction():
    assert "INVENTORY" in DEFAULT_SYSTEM_PROMPT
    assert "ELEMENT" in DEFAULT_SYSTEM_PROMPT


def test_default_prompt_contains_self_audit():
    assert "SELF-AUDIT" in DEFAULT_SYSTEM_PROMPT or "self-audit" in DEFAULT_SYSTEM_PROMPT.lower()


def test_default_prompt_covers_all_element_types():
    prompt_lower = DEFAULT_SYSTEM_PROMPT.lower()
    for element_type in ("chart", "table", "diagram", "photograph", "text-block"):
        assert element_type in prompt_lower, f"prompt missing element type: {element_type}"


def test_default_prompt_preserves_three_section_format():
    for section in ("CAPTION:", "OCR_TEXT:", "DESCRIPTION:"):
        assert section in DEFAULT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# count_inventory_elements
# ---------------------------------------------------------------------------

def test_count_inventory_elements_empty():
    assert count_inventory_elements("") == 0
    assert count_inventory_elements(None) == 0  # type: ignore[arg-type]


def test_count_inventory_elements_no_elements():
    assert count_inventory_elements("A line chart showing revenue over time.") == 0


def test_count_inventory_elements_one():
    desc = "ELEMENT 1: chart — line chart of temperature vs time"
    assert count_inventory_elements(desc) == 1


def test_count_inventory_elements_multi_inventory_only():
    desc = (
        "ELEMENT 1: chart — bar chart of Q1 sales\n"
        "ELEMENT 2: table — quarterly results\n"
        "ELEMENT 3: photograph — lab equipment"
    )
    assert count_inventory_elements(desc) == 3


def test_count_inventory_elements_case_insensitive():
    desc = "element 1: chart\nElement 2: table\nELEMENT 3: diagram"
    assert count_inventory_elements(desc) == 3


def test_count_inventory_elements_high_numbers():
    desc = "\n".join(f"ELEMENT {i}: chart — chart {i}" for i in range(1, 8))
    assert count_inventory_elements(desc) == 7


def test_count_inventory_elements_concrete_format():
    # The prompt uses concrete examples, not angle-bracket placeholders.
    # All ELEMENT N: lines from a well-behaved model response are real entries.
    desc = (
        "ELEMENT 1: bar chart — quarterly revenue 2020-2023\n"
        "ELEMENT 2: table — bill of materials with part numbers\n"
        "ELEMENT 3: photograph — front view of assembled PCB"
    )
    assert count_inventory_elements(desc) == 3


def test_count_inventory_elements_model_uses_angle_brackets():
    # A model that wraps real content in angle brackets (e.g. some local models)
    # should still be counted — the prompt no longer uses <placeholder> syntax
    # so any angle-bracket content after ELEMENT N: is real output.
    desc = (
        "ELEMENT 1: <bar chart of revenue>\n"
        "ELEMENT 2: <table of quarterly results>"
    )
    assert count_inventory_elements(desc) == 2


def test_count_inventory_elements_full_prompt_format_not_doubled():
    # The DEFAULT_SYSTEM_PROMPT produces "ELEMENT N:" in BOTH the INVENTORY list
    # and the per-element detail blocks.  A 3-element page yields 6 "ELEMENT N:"
    # occurrences in the DESCRIPTION — but there are only 3 distinct elements.
    # count_inventory_elements must return 3, not 6.
    desc = (
        "INVENTORY —\n"
        "  ELEMENT 1: chart — bar chart of Q1 revenue\n"
        "  ELEMENT 2: table — quarterly results by region\n"
        "  ELEMENT 3: photograph — lab equipment overview\n\n"
        "ELEMENT 1: Bar chart. X-axis: Quarter (Q1-Q4). Y-axis: Revenue (USD M).\n"
        "Trend: upward. 2 series.\n\n"
        "ELEMENT 2: | Region | Q1 | Q2 | Q3 |\n"
        "| --- | --- | --- | --- |\n"
        "| North | 10 | 12 | 14 |\n\n"
        "ELEMENT 3: Photograph of centrifuge and microscope on lab bench.\n\n"
        "SELF-AUDIT — Q1, Q2, Q3, North, 10, 12, 14 all present above."
    )
    assert count_inventory_elements(desc) == 3


def test_count_inventory_elements_full_format_single_element():
    # Single-element page: INVENTORY has ELEMENT 1, detail has ELEMENT 1 — 2 occurrences, 1 element.
    desc = (
        "INVENTORY —\n"
        "  ELEMENT 1: chart — scatter plot of temperature vs pressure\n\n"
        "ELEMENT 1: Scatter plot. X-axis: Temperature (°C, 20–80). "
        "Y-axis: Pressure (kPa, 100–400). Positive correlation. 50 data points.\n\n"
        "SELF-AUDIT — temperature, pressure, 20, 80, 100, 400 all present."
    )
    assert count_inventory_elements(desc) == 1


def test_count_inventory_elements_full_format_five_elements():
    # 5-element page produces 10 "ELEMENT N:" occurrences — result must be 5.
    inventory = "\n".join(f"  ELEMENT {i}: chart — chart {i}" for i in range(1, 6))
    details = "\n\n".join(f"ELEMENT {i}: Detailed description of chart {i}." for i in range(1, 6))
    desc = f"INVENTORY —\n{inventory}\n\n{details}\n\nSELF-AUDIT — all values present."
    assert count_inventory_elements(desc) == 5



# ---------------------------------------------------------------------------
# parse_vision_response — multi-element DESCRIPTION
# ---------------------------------------------------------------------------

def test_parse_multi_element_description_preserved():
    desc_body = (
        "ELEMENT 1: bar chart of monthly revenue. X-axis: Month; Y-axis: Revenue (USD).\n"
        "ELEMENT 2: table showing quarterly totals. | Q | Revenue | Margin |\n"
        "ELEMENT 3: photograph of the factory floor."
    )
    text = f"CAPTION: Dense page\nOCR_TEXT: Jan;Feb;Q1;Q2\nDESCRIPTION: {desc_body}"
    result = parse_vision_response(text)
    assert "ELEMENT 1" in result.description
    assert "ELEMENT 2" in result.description
    assert "ELEMENT 3" in result.description
    assert result.caption == "Dense page"
    assert "Jan" in result.ocr_text
