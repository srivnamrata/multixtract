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
# _extract_hyperlinks
# ---------------------------------------------------------------------------

class _FakeLink:
    """Minimal openpyxl hyperlink stub for testing."""
    def __init__(self, ref, target, location="", display=""):
        self.ref = ref
        self.target = target
        self.location = location
        self.display = display


class _FakeCell:
    def __init__(self, coordinate, value=None, hyperlink=None):
        self.coordinate = coordinate
        self.value = value
        self.hyperlink = hyperlink


class _FakeWS:
    """Minimal worksheet stub exposing _hyperlinks and iter_rows."""
    def __init__(self, links=None, cells=None, use_private=True):
        self._links = links or []
        self._cells = cells or []
        self.max_row = len(self._cells)
        self.max_column = 1
        if use_private:
            self._hyperlinks = self._links
        else:
            self.hyperlinks = self._links

    def iter_rows(self, max_row=None, max_col=None):
        for cell in self._cells:
            yield [cell]


def test_extract_hyperlinks_reads_display_text():
    link = _FakeLink("A1", "https://example.com/", display="Example Site")
    ws = _FakeWS(links=[link])
    result = excel_ext._extract_hyperlinks(ws, set())
    assert result == [{"cell": "A1", "target": "https://example.com/", "display": "Example Site"}]


def test_extract_hyperlinks_returns_empty_display_when_no_display():
    # _extract_hyperlinks leaves display="" when link.display is absent;
    # the row loop in _extract_xlsx enriches it from cell.value or the URL.
    link = _FakeLink("B2", "https://nolabel.com/", display="")
    ws = _FakeWS(links=[link])
    result = excel_ext._extract_hyperlinks(ws, set())
    assert result[0]["display"] == ""


def test_extract_hyperlinks_uses_public_attribute_fallback():
    link = _FakeLink("C3", "https://public.com/", display="Public")
    ws = _FakeWS(links=[link], use_private=False)
    result = excel_ext._extract_hyperlinks(ws, set())
    assert len(result) == 1
    assert result[0]["target"] == "https://public.com/"


def test_extract_hyperlinks_cell_level_not_in_sheet_collection():
    # Cell-level hyperlink collection is handled in the _extract_xlsx row loop,
    # NOT in _extract_hyperlinks — so a ws with no sheet-level links returns [].
    cell_link = _FakeLink("D4", "https://celllevel.com/", display="Cell Link")
    cell = _FakeCell("D4", value="some text", hyperlink=cell_link)
    ws = _FakeWS(links=[], cells=[cell])
    result = excel_ext._extract_hyperlinks(ws, set())
    assert result == []


def test_extract_hyperlinks_no_duplicate_between_sheet_and_cell():
    # Same coordinate in both sources — must appear only once.
    link = _FakeLink("E5", "https://dup.com/", display="Sheet level")
    cell_link = _FakeLink("E5", "https://dup.com/", display="Cell level")
    cell = _FakeCell("E5", hyperlink=cell_link)
    ws = _FakeWS(links=[link], cells=[cell])
    result = excel_ext._extract_hyperlinks(ws, set())
    assert len(result) == 1
    assert result[0]["display"] == "Sheet level"


def test_extract_hyperlinks_excludes_internal_links():
    # Links whose URL starts with '#' are internal sheet references and must be excluded.
    link = _FakeLink("F6", "", location="Sheet2!A1", display="")
    ws = _FakeWS(links=[link])
    result = excel_ext._extract_hyperlinks(ws, set())
    assert result == []


def test_extract_hyperlinks_excludes_hidden_columns():
    # Column A is 0-based index 0; mark it as hidden.
    link = _FakeLink("A1", "https://hidden.com/", display="Hidden")
    ws = _FakeWS(links=[link])
    result = excel_ext._extract_hyperlinks(ws, hidden_cols={0})
    assert result == []


def test_extract_hyperlinks_empty_sheet():
    ws = _FakeWS(links=[], cells=[])
    assert excel_ext._extract_hyperlinks(ws, set()) == []


# ---------------------------------------------------------------------------
# build_sheet_media_map (existing test, unchanged)
# ---------------------------------------------------------------------------

def _make_xlsx_with_hyperlinks(tmp_path, cell_only: bool = False) -> str:
    """Create a minimal xlsx with hyperlinks for integration testing.

    cell_only=True: link registered only on cell.hyperlink, NOT in ws._hyperlinks.
    cell_only=False: link registered in sheet-level collection AND on the cell.
    """
    import openpyxl
    from openpyxl.styles import Font

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["A1"] = "Header"
    ws["B1"] = "Link"
    ws["A2"] = "Row1"
    ws["B2"] = "Click here"

    if cell_only:
        # Register only on cell — bypasses sheet-level collection
        from openpyxl.worksheet.hyperlink import Hyperlink as OxHyperlink
        hl = OxHyperlink(ref="B2", target="https://celllevel.example.com/")
        ws["B2"].hyperlink = hl
        # Do NOT add to ws._hyperlinks — that's the point
    else:
        ws["B2"].hyperlink = "https://sheetlevel.example.com/"
        ws["B2"].font = Font(color="0563C1", underline="single")

    path = str(tmp_path / "test.xlsx")
    wb.save(path)
    return path


def test_cell_level_hyperlink_captured_via_row_loop(tmp_path):
    """Cell-only links (not in sheet-level collection) must appear in sheet_links
    and be inlined into the row text — both via the row-loop cell fallback."""
    path = _make_xlsx_with_hyperlinks(tmp_path, cell_only=True)
    extractor = excel_ext.ExcelExtractor()
    doc, _ = extractor.extract(path)
    page = doc["pgs"][0]

    # Must be in sheet_links
    targets = [lnk["target"] for lnk in page["hyperlinks"]]
    assert any("celllevel.example.com" in t for t in targets), (
        f"cell-level link not in sheet_links: {page['hyperlinks']}"
    )
    # Must be inlined in row text
    assert "celllevel.example.com" in page["txt"], (
        "cell-level URL not inlined in row text"
    )


def test_sheet_level_display_enriched_from_cell_value(tmp_path):
    """When a sheet-level link has no link.display, the row loop fills it
    from cell.value — not from the raw URL."""
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws["A1"] = "Name"
    ws["A2"] = "Spec Document"
    # Assign hyperlink with no display text
    ws["A2"].hyperlink = "https://specs.example.com/doc"
    path = str(tmp_path / "nodisplay.xlsx")
    wb.save(path)

    extractor = excel_ext.ExcelExtractor()
    doc, _ = extractor.extract(path)
    page = doc["pgs"][0]

    link = next(
        (lnk for lnk in page["hyperlinks"] if "specs.example.com" in lnk["target"]),
        None,
    )
    assert link is not None, f"link not found in {page['hyperlinks']}"
    # display should be the cell text, not the URL
    assert link["display"] == "Spec Document", (
        f"expected 'Spec Document', got {link['display']!r}"
    )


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
