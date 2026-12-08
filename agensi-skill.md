# Agensi Skill Packaging Plan

## Context

Joeri Brons (Agensi.io) reached out to list multixtract as a skill on their AI agent marketplace.
Key confirmed points from email exchange (Nov 2026):
- Skills instruct the **buyer's own agent** (Claude Code, Codex, Cursor) — code runs locally on their machine
- Listing is **non-exclusive** — multixtract stays open source on PyPI and GitHub
- Listing is **free**; pricing is set by the creator per sale or per tool call
- Agensi suggests tools from uploaded files at upload time (private catalog may show more than the public /tools page)

---

## Catalog Research (Dec 2026)

Checked `agensi.io/tools` — 3,033 tools across categories.

**No standalone embedding tools are publicly visible.** The "Gen AI" section (38 tools) advertises "Embeddings, research agents and evaluators" but only lists:
- Judge evidence with Gemini Decision 1 — $0.0007/call
- Judge evidence with Jev — $0.0007/call
- Ploid Research Agent — $0.13/result

Embedding tools may surface during the upload flow (Agensi suggests tools from your files).

**Decision:** Launch free tier first without Agensi tool dependencies. Add embedding tool reference once confirmed in the upload flow.

---

## Skill Structure

Folder name and `name` field in SKILL.md **must match exactly** (Agensi requirement).

**Tier 1 (free):** folder `multixtract/` — matches the PyPI package name, maximises marketplace discoverability
**Tier 2 (paid):** folder `multixtract-pro/` — clear upgrade path, distinct listing

```
multixtract/
├── SKILL.md        ← required: frontmatter + agent instructions
├── ingest.py       ← thin wrapper script the agent runs
└── README.md       ← human-facing setup notes (optional)
```

Packaged as a `.zip` (max 50 MB) and uploaded at `agensi.io/sell`.

---

## SKILL.md Format (confirmed from agensi.io/learn/skill-md-format-reference)

**Tier 1 (free):**
```yaml
---
name: multixtract
description: Extracts text, tables, and images from PDF, Word, PowerPoint, Excel,
             and other document formats, then outputs RAG-ready JSON chunks with
             token counts, page numbers, and chunk types. Use when the user wants
             to ingest local documents into a vector store or RAG pipeline.
---
```

**Tier 2 (paid):**
```yaml
---
name: multixtract-pro
description: Extracts text, tables, and images from PDF, Word, PowerPoint, Excel,
             and other document formats, generates embeddings, and outputs fully
             vectorised JSON chunks ready to upsert into any vector store. Use
             when the user wants end-to-end RAG ingest including embeddings.
---
```

Required fields: `name` (lowercase + hyphens, matches folder name), `description` (1-3 sentences).
Optional fields supported: `when_to_use`, `allowed-tools`, `effort`.

---

## Two-Tier Listing Strategy

### Tier 1 — Free: "multixtract"

- **What it does:** Extraction + chunking only, no cloud calls
- **Provider flag:** `--provider none`
- **Buyer requirements:** Python 3.9+, LibreOffice (optional — only needed for legacy `.doc`/`.ppt` files)
- **No API keys needed**
- **Output:** Per-chunk JSON with `chunk_id`, `content`, `pg_num`, `chunk_type`, `token_cnt`, type-specific metadata
- **Image behaviour with `--provider none`:** Image chunks are still created with `img_path` and `caption` from the extractor; `description` and `ocr_text` will be empty (no vision model call). Images are not skipped entirely.
- **Resume-safe:** Re-running on the same output folder skips already-processed documents (`skip_if_exists=True` default) — safe to restart after interruption
- **Purpose:** Entry point, audience building

### Tier 2 — Paid: "multixtract-pro"

- **What it does:** Extraction + chunking + embeddings
- **Embeddings via:** Buyer's own OpenAI/Azure key (initially); switch to Agensi embedding tool once confirmed in upload flow
- **Buyer requirements:** Python 3.9+, `OPENAI_API_KEY` or Azure credentials
- **Output:** Same JSON chunks + `embedding` field (float array) ready to upsert into any vector store
- **Hold until:** Agensi embedding tools confirmed in upload flow, OR launch with buyer-key approach now
- **Submit as a separate listing** — do not update Tier 1 after review; avoids a second review cycle

---

## ingest.py Design

Thin wrapper (~40 lines) around `multixtract.Pipeline`. Agent is told to run:

```
python ingest.py --source <path> --output <dir> [options]
```

Arguments the agent should collect from the user before running:

| Arg | Default | Notes |
|-----|---------|-------|
| `--source` | *(required)* | File path, directory, or multiple paths |
| `--output` | `./output_folder` | Matches CLI default |
| `--provider` | `none` | `none` / `openai` / `azure-openai` |
| `--split-chunks` | off | Also write individual per-chunk JSON files (useful for per-chunk upsert loops) |

**Chunk size** is not a CLI flag in multixtract. Expose it via env var per library convention:

```
MULTIXTRACT_CHUNK_TARGET_TOKENS=800 python ingest.py --source ./docs
MULTIXTRACT_CHUNK_OVERLAP_TOKENS=100 python ingest.py --source ./docs
```

Other tunable env vars to document in README:
- `MULTIXTRACT_VISION_WORKERS` — parallel vision calls (default: 6)
- `MULTIXTRACT_DENSE_PAGE_THRESHOLD` — element count that triggers image re-crop (default: 3)

---

## Supported Formats (to list in skill description)

| Format | Extensions |
|--------|-----------|
| PDF | `.pdf` |
| Word | `.docx`, `.doc` (via LibreOffice) |
| PowerPoint | `.pptx`, `.ppt` (via LibreOffice) |
| Excel / CSV | `.xlsx`, `.xlsm`, `.csv` |
| Images | `.png`, `.jpg`, `.jpeg`, `.tiff`, `.webp`, `.bmp` |
| Email | `.eml` |
| Text / Markdown | `.txt`, `.md`, `.log` |
| HTML | `.html`, `.htm` |
| RTF / EPUB | `.rtf`, `.epub` |

LibreOffice is **optional** — only required for legacy `.doc`, `.ppt`, `.odt`, `.odp`, `.ods`, `.xls` files. All modern formats work without it.

---

## Output Schema (per chunk)

```json
{
  "chunk_id": "report__pg1__txt0",
  "doc_id": "report",
  "chunk_type": "text | table | image",
  "pg_num": 1,
  "chunk_idx": 0,
  "token_cnt": 312,
  "content": "...",
  "embedding": null,
  "metadata": {
    // text chunks:  "total_txt_chunks_on_pg": 3
    // table chunks: "num_rows": 5, "num_col": 4
    // image chunks: "img_id": "report__img1", "img_path": "extracted_images/..."
  }
}
```

**Partial failure field (`degradations`):** When using the Python API directly, check `ExtractionResult.degradations` after processing — it lists any images where the vision call failed. The pipeline continues processing; degradations are non-fatal.

---

## Agensi Upload Form — Field Reference

Captured from UI screenshots (Dec 2026). Fill these in order at `agensi.io/sell`.

### Step 1 — Skill ZIP Upload
- Upload the `.zip` (max 50 MB); SKILL.md frontmatter auto-populates name and description
- **Agensi tools (optional):** Search and add tools the skill calls on Agensi's keys. Embedding tools not yet publicly visible — check at upload time. For Tier 1 (free), leave empty.

### Step 2 — Media & Listing Copy
| Field | Tier 1 value | Notes |
|-------|-------------|-------|
| Skill logo | multixtract logo (512×512 px, max 5 MB) | Required for conversion — "listings with a logo get noticeably more uses" |
| Screenshots | Up to 6, 10 MB each; first = cover image | Show: before/after (raw docs → JSON chunks), sample output, CLI run |
| Demo video | MP4/WebM max 50 MB, or YouTube/Loom link | "30-second demo doubles conversion" — record terminal run on a PDF |
| **Skill Name** | `multixtract — Document Extractor for RAG` | Max 60 chars; plain language, buyer-searchable |
| **Summary** | `Extracts text, tables, and images from PDF, Word, PowerPoint, Excel and 10+ other formats into structured JSON chunks ready for any vector store or RAG pipeline.` | Max 300 chars, one line |
| **What it does** (3–6 bullets, start with a verb) | See below | Shown on listing card |
| **Who it's for** (up to 4 buyer types) | See below | Each entry: type + what they get + example prompt |
| **Full Description** | See below | Rich text; covers problem, how it works, frameworks, why vs. prompting yourself, use cases, known limits |
| **Technical details** | `Built for Claude Code, Codex CLI, Cursor, and any SKILL.md-compatible agent. Requires Python 3.9+. Runs entirely on the buyer's machine — no cloud setup needed for Tier 1.` | Shown collapsed on listing |

**What it does — bullets:**
- Extracts text, tables, and images from PDF, Word, PowerPoint, Excel, HTML, email, and 10+ formats
- Chunks content into token-sized pieces with page numbers and chunk types preserved
- Outputs structured JSON ready to upsert into any vector store (Chroma, pgvector, Azure AI Search, Pinecone, etc.)
- Handles mixed inputs — single files, whole directories, or combined
- Resumes safely — skips already-processed documents on re-run
- Works fully offline — no API keys or cloud setup required (Tier 1)

**Who it's for:**
1. **Developers building RAG apps** — Get document chunks into your vector store without writing a parser. Try: "Extract all PDFs in ./docs and chunk them for my Chroma index."
2. **Data scientists** — Batch-ingest research papers, reports, or datasets for embedding and retrieval. Try: "Process these 50 papers and give me RAG-ready JSON."
3. **Enterprise teams** — Ingest Word/PowerPoint internal docs into a search index without cloud dependencies. Try: "Extract our policy docs folder and output chunks."
4. **AI app prototypers** — Go from raw documents to a working RAG pipeline in one command. Try: "Run multixtract on this folder so I can build a Q&A bot over it."

### Step 3 — See it in action (Demo)
- **The request (what buyer types):** `Extract all documents in ./sample-docs and output RAG-ready JSON chunks to ./output`
- **The result (what agent delivers):** Paste real terminal output showing pages/chunks/images summary + first 2–3 chunk JSON objects. Aim for 700+ characters. Include next steps: "Now upsert chunks to your vector store using the `content` and `embedding` fields."

### Step 4 — Compatibility
- **Compatibility standard:** Universal SKILL.md Standard (pre-selected)
- **Compatibility note:** `Requires Python 3.9+. Best with Claude Code 1.2+. LibreOffice optional (only for .doc/.ppt legacy formats). Tested on Windows, macOS, Linux.`

### Step 5 — Pricing
- **Tier 1:** Free
- **Tier 2:** One-time (single purchase) — price TBD after checking comparable listings

### Step 6 — Permissions
**Tools used (check all that apply):**
- [x] Terminal / Shell — runs `pip install multixtract` and `python ingest.py`
- [x] Write Files — writes JSON output to `./output_folder`
- [x] Read Files — reads source documents from buyer's machine
- [ ] Browser — not needed
- [ ] Network Access — not needed for Tier 1 (no cloud calls)
- [ ] Environment Variables — optional (for chunk size tuning via `MULTIXTRACT_*` vars)

**Requires (what buyers need):**
- Python 3.9+
- LibreOffice *(optional — legacy .doc/.ppt only)*

**File scopes:**
- `**/*.pdf`, `**/*.docx`, `**/*.pptx`, `**/*.xlsx`, `**/*.csv` — input documents
- `output_folder/**` — JSON output

**Note for buyers:** "On Windows, install Python from python.org. For legacy .doc or .ppt files, install LibreOffice (free) and ensure it's on your PATH."

---

## Execution Sequence

- [ ] 1. Write `ingest.py` — Pipeline wrapper with `--source`, `--output`, `--provider`, `--split-chunks` args
- [ ] 2. Write `SKILL.md` — frontmatter + step-by-step agent instructions (include env var tuning, resume behaviour, image chunk note)
- [ ] 3. Write `README.md` — human-facing setup: Python 3.9+, LibreOffice note (optional), env vars table
- [ ] 4. Create skill logo (512×512 px) and record 30-second demo video (terminal run on a PDF)
- [ ] 5. Prepare 2–3 screenshots showing raw docs → JSON output
- [ ] 6. Test locally in a fresh venv: `pip install multixtract`, run script end-to-end on a sample PDF and DOCX
- [ ] 7. Zip the `multixtract/` folder (confirm < 50 MB)
- [ ] 8. Upload at `agensi.io/sell` — fill all form fields per Step reference above; note which embedding tools Agensi suggests
- [ ] 9. If embedding tool surfaces: draft Tier 2 skill files, zip as `multixtract-pro/`
- [ ] 10. Submit **Tier 1** (free) for review — 24–48h turnaround
- [ ] 11. Submit **Tier 2** (paid) as a separate listing once embedding tool is confirmed

---

## Open Questions

- Which Agensi embedding tool will be suggested on upload? (blocked until step 8)
- Pricing for Tier 2: what do comparable RAG/extraction skills charge? (check marketplace before setting)
- Should `--workers` (batch concurrency, default 4) be exposed as an `ingest.py` arg for buyers with large document sets?
