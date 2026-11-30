from typing import List, Tuple

from multixtract.chunking import chunk_document
from multixtract.extractors import excel as excel_ext


def test_row_to_kv_and_metadata_detection():
    headers = ["A", "B", "C"]
    row = ("1", None, "x")
    assert "A: 1" in excel_ext._row_to_kv(headers, row)
    assert excel_ext._is_metadata_row(("Report:", "", None)) is True
    assert excel_ext._is_metadata_row((None, "", "")) is False


def test_sheet_to_text_renders_header_and_rows():
    rows = [("Report:",), ("Col1", "Col2"), ("v1", "v2"), (None, "")]
    txt = excel_ext._sheet_to_text("Sheet1", rows)
    assert "Sheet: Sheet1" in txt
    assert "Col1" in txt


# ---------------------------------------------------------------------------
# _trim_trailing_empty_cols
# ---------------------------------------------------------------------------

def test_trim_trailing_empty_cols_removes_sparse_tail():
    rows: List[Tuple] = [
        ("A", "B", "", "", ""),
        ("1", "2", "", "", ""),
    ]
    trimmed = excel_ext._trim_trailing_empty_cols(rows)
    assert all(len(r) == 2 for r in trimmed)


def test_trim_trailing_empty_cols_all_empty_returns_empty():
    rows: List[Tuple] = [("", ""), ("", "")]
    trimmed = excel_ext._trim_trailing_empty_cols(rows)
    assert trimmed == []


def test_trim_trailing_empty_cols_empty_input():
    assert excel_ext._trim_trailing_empty_cols([]) == []


# ---------------------------------------------------------------------------
# _hidden_col_indices
# ---------------------------------------------------------------------------

def test_hidden_col_indices_no_attr_returns_empty():
    class FakeWS:
        pass
    assert excel_ext._hidden_col_indices(FakeWS()) == set()


# ---------------------------------------------------------------------------
# _full_link_url
# ---------------------------------------------------------------------------

def test_full_link_url_combines_target_and_location():
    from types import SimpleNamespace
    hl = SimpleNamespace(target="https://host/stages/", location="/workspace/123")
    assert excel_ext._full_link_url(hl) == "https://host/stages/#/workspace/123"


def test_full_link_url_strips_existing_fragment_before_location():
    from types import SimpleNamespace
    hl = SimpleNamespace(target="https://host/page#old", location="new")
    assert excel_ext._full_link_url(hl) == "https://host/page#new"


def test_full_link_url_target_only():
    from types import SimpleNamespace
    hl = SimpleNamespace(target="https://example.com/", location="")
    assert excel_ext._full_link_url(hl) == "https://example.com/"


def test_full_link_url_returns_empty_for_none():
    assert excel_ext._full_link_url(None) == ""


# ---------------------------------------------------------------------------
# _sheet_to_text truncation flag
# ---------------------------------------------------------------------------

def test_sheet_to_text_truncation_note_in_header():
    rows = [("Col1", "Col2"), ("a", "b")]
    txt = excel_ext._sheet_to_text("Sheet1", rows, truncated=True)
    assert f"truncated to {excel_ext._MAX_ROWS_PER_SHEET}" in txt


def test_sheet_to_text_no_truncation_note_when_false():
    rows = [("Col1", "Col2"), ("a", "b")]
    txt = excel_ext._sheet_to_text("Sheet1", rows, truncated=False)
    assert "truncated" not in txt


# ---------------------------------------------------------------------------
# chunk_document: sheet context in Excel chunks
# ---------------------------------------------------------------------------

def _make_excel_doc(sheet_name: str = "Results", txt: str = "Col: Val", hyperlinks=None):
    return {
        "pgs": [{
            "pg_num":     1,
            "kind":       "sheet",
            "title":      sheet_name,
            "txt":        txt,
            "tables":     [],
            "hyperlinks": hyperlinks or [],
            "imgs":       [],
        }]
    }


def test_excel_text_chunk_carries_sheet_prefix():
    doc = _make_excel_doc(sheet_name="Force Data", txt="Load: 450 | Disp: 12")
    chunks = chunk_document(doc, base_name="report")
    text_chunks = [c for c in chunks if c["chunk_type"] == "text"]
    assert text_chunks
    assert text_chunks[0]["content"].startswith("Sheet: Force Data")


def test_excel_hyperlinks_appear_in_text_chunk():
    doc = _make_excel_doc(
        txt="Some data.",
        hyperlinks=["https://standard.org/spec", "https://supplier.com/data"],
    )
    chunks = chunk_document(doc, base_name="report")
    text_chunks = [c for c in chunks if c["chunk_type"] == "text"]
    combined = " ".join(c["content"] for c in text_chunks)
    assert "https://standard.org/spec" in combined
    assert "Links:" in combined


def test_excel_table_chunk_carries_sheet_prefix():
    doc = {
        "pgs": [{
            "pg_num":     1,
            "kind":       "sheet",
            "title":      "Material Properties",
            "txt":        "",
            "tables":     [[["Material", "UTS"], ["Steel", "500 MPa"]]],
            "hyperlinks": [],
            "imgs":       [],
        }]
    }
    chunks = chunk_document(doc, base_name="report")
    table_chunks = [c for c in chunks if c["chunk_type"] == "table"]
    assert table_chunks
    assert table_chunks[0]["content"].startswith("Sheet: Material Properties")


def test_docx_page_no_kind_no_prefix():
    """DOCX pages have kind='page' and no title — must not get a Sheet:/Slide: prefix."""
    doc = {
        "pgs": [{
            "pg_num": 1,
            "kind":   "page",
            "txt":    "Some paragraph text here.",
            "tables": [],
            "imgs":   [],
        }]
    }
    chunks = chunk_document(doc, base_name="doc")
    text_chunks = [c for c in chunks if c["chunk_type"] == "text"]
    assert text_chunks
    assert not text_chunks[0]["content"].startswith("Sheet:")
    assert not text_chunks[0]["content"].startswith("Slide:")


# ---------------------------------------------------------------------------
# _full_link_url: internal link (location only)
# ---------------------------------------------------------------------------

def test_full_link_url_location_only_returns_hash_prefix():
    from types import SimpleNamespace
    hl = SimpleNamespace(target="", location="Sheet2!A1")
    assert excel_ext._full_link_url(hl) == "#Sheet2!A1"


# ---------------------------------------------------------------------------
# _named_ranges_text
# ---------------------------------------------------------------------------

def test_named_ranges_text_formats_names():
    class FakeDefn:
        attr_text = "Sheet1!$A$1:$B$10"

    class FakeNames:
        def items(self):
            return [("INPUT_RANGE", FakeDefn()), ("OUTPUT_TABLE", FakeDefn())]

    class FakeWB:
        defined_names = FakeNames()

    txt = excel_ext._named_ranges_text(FakeWB())
    assert txt.startswith("Named Ranges:")
    assert "INPUT_RANGE" in txt
    assert "OUTPUT_TABLE" in txt
    assert "Sheet1!$A$1:$B$10" in txt


def test_named_ranges_text_empty_when_none_defined():
    class FakeNames:
        def items(self):
            return []

    class FakeWB:
        defined_names = FakeNames()

    assert excel_ext._named_ranges_text(FakeWB()) == ""


def test_named_ranges_text_empty_when_no_attr():
    class FakeWB:
        pass

    assert excel_ext._named_ranges_text(FakeWB()) == ""


# ---------------------------------------------------------------------------
# chunk_document: named ranges appear in chunked text
# ---------------------------------------------------------------------------

def test_named_ranges_appear_in_text_chunks():
    doc = {
        "pgs": [{
            "pg_num":     1,
            "kind":       "sheet",
            "title":      "Data",
            "txt":        "Col1: val\n\nNamed Ranges:\nINPUT_RANGE: Sheet1!$A$1:$B$10",
            "tables":     [],
            "hyperlinks": [],
            "imgs":       [],
        }]
    }
    chunks = chunk_document(doc, base_name="wb")
    combined = " ".join(c["content"] for c in chunks if c["chunk_type"] == "text")
    assert "INPUT_RANGE" in combined
    assert "Named Ranges" in combined


# ---------------------------------------------------------------------------
# build_sheet_media_map (existing test, unchanged)
# ---------------------------------------------------------------------------

def test_build_sheet_media_map_handles_missing_files(tmp_path):
    # Create a minimal workbook.xml with one sheet but no rels
    import zipfile
    zfpath = tmp_path / "wb.zip"
    with zipfile.ZipFile(zfpath, "w") as zf:
        wb = ('<?xml version="1.0" encoding="UTF-8"?>'
              '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
              '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        zf.writestr("xl/workbook.xml", wb)
    with zipfile.ZipFile(zfpath, "r") as zf:
        mapping = excel_ext._build_sheet_media_map(zf)
    assert isinstance(mapping, dict)
