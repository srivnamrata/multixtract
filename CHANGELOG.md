# Changelog

All notable changes to this project will be documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] — 2026-12-07

### Added

- **Dense-page re-analysis** — when the initial vision call detects ≥ `dense_page_threshold` elements, the pipeline crops the image into horizontal strips and re-analyzes each independently; `PipelineConfig.dense_page_threshold: int = 3` (env `MULTIXTRACT_DENSE_PAGE_THRESHOLD`; `0` disables)
- **`count_inventory_elements(description) -> int`** — counts distinct `ELEMENT N:` entries in a vision description; exported from `multixtract.vision`
- **`DEFAULT_SYSTEM_PROMPT`** — three-step structure: INVENTORY (one line per visual element), per-ELEMENT typed descriptions (chart/table/diagram/photograph/text-block/other), SELF-AUDIT (cross-check OCR values); concrete examples used throughout — no angle-bracket placeholders; domain-neutral; CAPTION / OCR_TEXT / DESCRIPTION format preserved
- **`VisionModel` protocol** — documented system prompt contract: custom prompts must use concrete examples for `ELEMENT N:` lines to avoid template-echo inflating the element count
- **Directory & batch support** — `Pipeline.process_batch(*inputs, max_workers=4)`; `BatchProcessor` with `BatchConfig`, `BatchResult`, `DocumentFailure`; `InputResolver` / `FileSource` / `DirectorySource` / `discover()` for lazy recursive discovery; `SUPPORTED_EXTENSIONS` frozenset; CLI accepts directories and mixed inputs; `--workers N` flag
- **`BatchConfig.submission_window`** — cap on live + queued futures (defaults to `max_workers`); set higher to enable deliberate prefetching
- **`ProgressCallback` / `PipelineLike`** — typed protocols in `multixtract.batch`; `BatchProcessor` now accepts any object matching `PipelineLike` rather than a concrete `Pipeline`
- **`get_supported_extensions() -> FrozenSet[str]`** — dynamic alternative to `SUPPORTED_EXTENSIONS`; reads the live registry so custom extractors are included; `SUPPORTED_EXTENSIONS` is preserved as a lazy module-level alias
- **CLI flags** — `--api-key`, `--azure-endpoint`, `--azure-api-version`, `--vision-model` (default `gpt-4o`), `--embed-model` (default `text-embedding-3-large`); `_build_ai_providers` wires these into the vision/embedder instances
- **`AzureAISearchFormatter`** (`multixtract.formatters`) — `from_result()`, `from_chunks_file()`, `index_schema(index_name, vector_dim)` (hybrid keyword + vector; deferred import of `azure-search-documents`)
- **`ExtractionResult.degradations: list[dict]`** — records partial failures (`stage`, `id`, `error`) without aborting the run; `VisionModel.analyze` now raises on failure instead of returning empty
- **`BatchConfig.on_progress: ProgressCallback`** — called after every document (succeeded, skipped, or failed); callback exceptions are swallowed so a crashing callback never aborts a batch
- **`PipelineConfig.from_env(prefix="MULTIXTRACT_")`** — reads env vars, coerces integers, falls back to dataclass defaults
- **Token counting** — `count_tokens(text) -> int` (tiktoken `cl100k_base` when installed, heuristic fallback); `estimate_tokens` retained for the split hot path; `[tiktoken]` extra; both exported from top-level `multixtract`
- **`chunk_document()` `doc_id` parameter** — explicit document identifier stamped onto every chunk; defaults to `base_name`; `build_index_document` reads it directly, falls back to parsing `chunk_id` for older chunks
- **Retry support** — `max_retries=2` on all OpenAI/Azure providers; forwarded to the SDK client (header-aware backoff, correct 4xx/5xx discrimination)
- **Image deduplication** — `_deduplicate_image_content` applied at creation time inside `build_image_content`; `build_index_document` retains a defensive pass for external files

### Changed

- **Token defaults raised** (prompt now produces longer responses; prior defaults caused silent truncation on dense pages):

  | Provider | Parameter | Old | New |
  |---|---|---|---|
  | `OpenAIVisionModel` / `AzureOpenAIVisionModel` | `max_tokens` | 1500 | 2500 |
  | `Qwen2VLVisionModel` / `SmolVLMVisionModel` / `Llama32VisionModel` | `max_new_tokens` | 1024 | 2048 |

- **`parse_vision_response`** — description lines joined with `\n` (was `" "`) to preserve Markdown table structure and `ELEMENT N:` block boundaries
- **`_run_vision`** — partial crop failures recorded in `degradations` with `stage="vision_crop"`
- **`_INVENTORY_ELEMENT_RE`** — simplified to `r"ELEMENT\s+(\d+)\s*:"` (negative lookahead removed; prompt no longer uses placeholders)
- **`ImageFilterPipeline`** — dimension check runs before PIL decode when no reference images are loaded; with reference images, logo check still precedes dimension so small logos are attributed to `ref_logo` not `dimension`
- **`InputResolver.iter_paths`** — deduplicates by resolved absolute path; overlapping inputs no longer process the same document twice
- **CLI `--provider`** — `"auto"` is now an explicit documented choice; unrecognised `MULTIXTRACT_PROVIDER` values log a warning and fall back to `auto`
- **`_crop_and_reanalyze`** — image-open errors caught separately from the strip loop; `crop.close()` and `img.close()` moved to `finally` blocks; dense-page pass now frees bytes for non-candidate images immediately after candidate identification, then releases candidate bytes per-image after re-cropping
- **OpenAI SDK constraint** — `openai>=1.57.0,<4.0` (was `<3.0`)
- **Hand-rolled retry removed** — `_retry` / `_is_permanent` removed from OpenAI providers; SDK retry is authoritative
- **Python minimum** — `>=3.10`; CI matrix tests 3.10, 3.11, 3.12

### Fixed

- **Hyperlink `display` text lost** — `_extract_hyperlinks(ws, hidden_cols)` now reads `link.display` directly (falls back to URL); probes `ws._hyperlinks` then `ws.hyperlinks` for openpyxl 3.x compatibility; second pass over `ws.iter_rows` picks up `cell.hyperlink` entries absent from the sheet collection; hidden-column links excluded; external URLs inlined as `display (url)`
- **`ingest.py` field names** — corrected to `id` / `content_vector` (were `chunk_id` / `embedding`); spurious kwargs removed from `Pipeline.process()`

### Examples

- **`examples/llamaindex/`** — LlamaIndex `VectorStoreIndex` integration: extract → chunk → index → query engine
- **`examples/pgvector/`** — PostgreSQL + pgvector integration: extract → embed → cosine similarity search
- **`examples/semantic_kernel/`** — Semantic Kernel in-memory store + prompt function RAG
- **`examples/local_vision/`** — fully offline vision pipeline: SmolVLM (CPU), Qwen2.5-VL (GPU), or Llama 3.2 Vision; `--model` / `--load-in-4bit` flags

### Tests

- `count_inventory_elements`: added tests for full 3-step format (pins no double-count), boundary (1 element), and scale (5 elements)
- Dense-page: updated to full-format descriptions; asserts 3 crops (not 6) and `Strip N` headers
- 8 unit tests for `_extract_hyperlinks`: display text, URL fallback, `ws.hyperlinks` fallback, cell-level fallback, no duplicates, internal/hidden exclusion, empty sheet
- Fixed 3 pre-existing failures: xlsx mock updated for `values_only=False`; CLI provider tests use real instantiation; batch backpressure test corrected
- Updated chunking tests for `doc_id` field on all chunk types; vision and pipeline tests updated for concrete-example prompt format

## [0.1.2] — 2026-08-15

### Added

**Individual chunk splitting**
- `Pipeline.process()` — new `split_chunks: bool = False` parameter; when `True`, automatically splits `_chunks.json` into individual per-chunk documents after processing and populates `result.split_stats`
- `Pipeline.split_chunks_file(chunks_data, timestamp, skip_if_exists, upload_workers)` — standalone method to split any `_chunks.json` dict into individual flat documents; parallel writes via `upload_workers` (default 4)
- `build_index_document(chunk, header, timestamp)` — public function that transforms a raw chunk dict into a flat, AI-Search-optimized document: renames `embedding` → `content_vector`, promotes `metadata` fields to top level, adds `id`, `doc_id`, `file_name`, `file_path`, `file_type`, `total_pgs`, `last_updated`
- `SplitStats` dataclass — returned by `split_chunks_file`; fields: `created`, `skipped`, `failed`, `deduped`

**`ExtractionResult`**
- New optional field `split_stats: SplitStats | None` — populated when `split_chunks=True`

**`PipelineConfig`**
- New field `individual_chunks_subdir: str = "individual_chunks"` — storage sub-folder for per-chunk documents

**Public API**
- `safe_index_key(s)` — sanitizes any string to a valid Azure AI Search document key (`[A-Za-z0-9_\-=]`); applied automatically to all `chunk_id` and `id` values
- `build_index_document`, `SplitStats`, `safe_index_key` exported from top-level `multixtract`

**Chunking internals**
- `_chunks.json` schema: `{"_header": {"file_path", "file_name", "total_pgs"}, "chunks": [...]}`; each chunk has `chunk_id`, `chunk_type`, `pg_num`, `chunk_idx`, `content`, `token_cnt`, `metadata` (nested, type-specific), `embedding`
- Token count computed once per chunk (no double `estimate_tokens` call)
- `_splits_from_buffer()` internal helper returns `(content, token_cnt)` pairs; both code paths (elements + legacy) share it

### Fixed

**Excel extractor**
- `_is_metadata_row`: replaced double `str(c).strip()` evaluation with a walrus-operator assignment so the stripped string is computed once and reused in the filter — eliminates a subtle correctness risk when the cell value has side effects and improves readability.
- `_extract_hyperlinks`: probes `ws.hyperlinks` for accessibility before iterating; falls back to per-cell `.hyperlink` attribute scanning when the collection is unavailable or raises, preventing silent data loss on worksheets with unusual hyperlink formats.
- Type narrowing in `_build_pages` (`_pg` intermediate variable) — removes a mypy `int | None` incompatible-assignment error that appeared on Python 3.10.

**Memory / OOM guards** (all extractors, pipeline, image utilities)
- CSV extractor: switched from eager full-file load to streaming row-by-row read; honours `_MAX_ROWS_PER_SHEET` with early `break` so large CSVs never materialise fully in memory.
- PDF extractor: changed `converted[key]` and `raster_cache[key]` lookups to `.pop()` so raw image bytes are released immediately after use instead of persisting for the lifetime of the page loop.
- DOCX / PPTX / XLSX extractors: call `.clear()` on `vector_items` and `wdp_items` lists after the LibreOffice batch conversion returns; use `.pop()` when consuming the `converted` dict so each image's bytes are freed as soon as they are encoded.
- Pipeline vision worker: releases `image_bytes` per-future (inside `as_completed`) rather than after all futures complete, reducing peak memory proportional to `vision_workers`.
- `_image_utils.py` — `batch_convert_vectors_to_png`: deletes `raw` bytes after writing to the temp directory (bytes are now on disk; no need to keep them in RAM before spawning LibreOffice); `decode_wdp_to_png`: deletes the intermediate numpy array returned by `imagecodecs.jpegxr_decode` before PIL takes ownership of the same pixel data.

### Changed

- **Coverage configuration** (`pyproject.toml`): added `[tool.coverage.report] exclude_lines` patterns for GPU-dependent model-loading branches (`AutoProcessor.from_pretrained`, `MllamaForConditionalGeneration.from_pretrained`, `Qwen2_5_VLForConditionalGeneration.from_pretrained`, `AutoModelForVision2Seq.from_pretrained`, CUDA device/dtype selection). Provider source files remain annotation-free; exclusions are declared centrally in config.

### Tests

- Replaced hollow mock-heavy tests in `tests/test_coverage_gaps.py` with 53 honest tests that exercise real code paths using actual fixture files and in-memory inputs.
- New fixtures: `tests/fixtures/hidden_cols.xlsx` (XLSX with a hidden column to verify exclusion), `tests/fixtures/large.xlsx` and `tests/fixtures/large.csv` (10 001-row files to verify truncation behaviour).
- Adopted correct `monkeypatch.setitem(sys.modules, …)` pattern for optional-dependency absence tests; import class before patching to preserve class identity in registry assertions; no module reloads.

## [0.1.1] — 2026-08-01

### Added

**Core extraction**
- `extract_document()` — text, tables, and filtered images from PDF, Word (.docx), PowerPoint (.pptx), Excel/CSV (.xlsx/.csv)
- Legacy `.doc` / `.ppt` support via headless LibreOffice conversion
- `chunk_document()` — sliding-window text chunks, per-table Markdown chunks, per-image chunks
- `split_text_into_chunks()` — standalone sentence-boundary-aware text splitter
- `table_to_markdown()` — serialize extracted tables to Markdown

**Image filtering (`ImageFilterPipeline`)**
- Dimension filter (configurable major/minor pixel thresholds)
- Solid-colour and tiny-icon rejection (perceptual quality checks)
- Reference-logo deduplication via perceptual hash (`reference_img_dir`)
- Cross-page duplicate tracking via xref/media-path deduplication
- Vector image pre-conversion (EMF/WMF/SVG → PNG via LibreOffice)
- JPEG-XR / WDP decoding via `imagecodecs` (`[imaging]` extra)

**Pipeline (`Pipeline`, `PipelineConfig`)**
- End-to-end orchestration: extract → filter → vision → chunk → embed → store
- All providers optional: `vision=None`, `embedder=None`, `store=None`
- Parallel vision calls (`vision_workers`), batched embeddings
- Resume support via `skip_if_exists` (skips documents already in the store)
- Configurable storage sub-folder layout

**Vision providers** (cloud)
- `OpenAIVisionModel` — GPT-4o and compatible models (`[openai]`)
- `AzureOpenAIVisionModel` — Azure OpenAI deployment (`[azure]`)
- Custom `system_prompt`, `max_tokens`, `temperature`, shared `client` support

**Vision providers** (local / offline)
- `Qwen2VLVisionModel` — Qwen2.5-VL-7B/3B, recommended for document understanding (`[qwen2vl]`)
- `SmolVLMVisionModel` — SmolVLM 2.2B, CPU-friendly (`[smolvlm]`)
- `Llama32VisionModel` — Llama 3.2 Vision 11B/90B (`[llama]`)

**Embedding providers**
- `OpenAIEmbedder` — OpenAI embeddings API (`[openai]`)
- `AzureOpenAIEmbedder` — Azure OpenAI embeddings deployment (`[azure]`)

**Storage providers**
- `LocalDiskStore` — writes JSON and image files to the local filesystem
- `AzureBlobStore` — Azure Blob Storage with key, service principal, or `DefaultAzureCredential` auth (`[azure]`)

**Extensibility**
- `DocumentExtractor` protocol — add any file format with `register_extractor()`
- `VisionModel` protocol — plug in any vision model (Tesseract, Claude, Gemini, …)
- `Embedder` protocol — plug in any embedding model (sentence-transformers, Cohere, …)
- `BlobStore` protocol — plug in any storage backend (S3, GCS, …)

**CLI**
- `multixtract <file>` — extract any supported document to JSON; vision/embeddings enabled when `OPENAI_API_KEY` is set

**Packaging**
- `py.typed` marker — fully typed, compatible with mypy and pyright
- Optional extras: `[pdf]`, `[docx]`, `[pptx]`, `[xlsx]`, `[imaging]`, `[openai]`, `[azure]`, `[qwen2vl]`, `[smolvlm]`, `[llama]`, `[dev]`, `[all]`
- Core dependencies: Pillow, ImageHash only
