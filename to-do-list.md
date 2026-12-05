# Pending Fixes

## Completed
- [x] **Finding #1** — `pipeline.py:97` crop exception propagates uncaught: merged crop.save + vision.analyze into one try/except/finally per strip
- [x] **Finding #2** — `chunking.py:390` doc_id stored as raw base_name: applied `safe_index_key()` to `_doc_id`
- [x] **Finding #3** — `pipeline.py:350` misleading comment about bytes release timing: corrected comment
- [x] **Finding #4** — `pipeline.py:354` `img_by_id` built unconditionally when threshold==0: moved inside `if threshold > 0` block
- [x] **Finding #5** — `vision.py:81` no contract on custom prompt syntax: added system prompt contract to `VisionModel` protocol docstring in `interfaces.py`

---

- [x] **Finding #6** — `filters.py:136` logo stats mis-attributed for small images: when reference images are loaded, defer the pre-decode dimension check until after the logo check; no-op when no reference images are configured
- [x] **Finding #7** — `chunking.py:273` empty-string doc_id falsy fallthrough: replaced `or` chain with explicit `"doc_id" in chunk` key check
- [x] **Finding #8** — `cli.py` unrecognised MULTIXTRACT_PROVIDER env var: added `_VALID_PROVIDERS` check in `_resolve_provider` with a warning and auto-detect fallback
