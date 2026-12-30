# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Dependencies are managed with [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync                                                       # install/sync deps
uv run local-llm-pdf-ocr input.pdf [output.pdf]                         # CLI OCR (DP align + crop-refine, auto dense-mode)
uv run local-llm-pdf-ocr input.pdf --pages 1-3,5 --dpi 300              # page range + DPI
uv run local-llm-pdf-ocr input.pdf --concurrency 3                      # parallel LLM calls
uv run local-llm-pdf-ocr input.pdf --no-refine                          # skip crop re-OCR (faster, less robust)
uv run local-llm-pdf-ocr input.pdf --text-only --concurrency 8          # fast text dump: full-page OCR per page, no Surya/DP/refine (auto-names input_ocr.txt)
uv run local-llm-pdf-ocr input.pdf --max-image-dim 640                  # smaller VLM context (needed for GLM-OCR:1.1B)
uv run local-llm-pdf-ocr input.pdf --dense-mode always --concurrency 5  # force per-box OCR every page (handwriting / dense)
uv run local-llm-pdf-ocr input.pdf --dense-threshold 40                 # auto-mode kicks in earlier (default 60 boxes/page)
uv run local-llm-pdf-ocr input.pdf --api-base http://localhost:11434/v1 --model glm-ocr:latest --max-image-dim 640   # Ollama + GLM-OCR
uv run local-llm-pdf-ocr input.pdf --grounded --model qwen/qwen3-vl-8b  # grounded path: bbox-native VLM, no Surya
uv run local-llm-pdf-ocr photo.avif                                     # AVIF input (native via Pillow ≥11.3)
uv run local-llm-pdf-ocr input.pdf --page-timeout 600 --crop-timeout 120  # longer LLM deadlines for slow GPUs (also --page-max-tokens / --crop-max-tokens)
uv run local-llm-pdf-ocr input.pdf --no-verify-model                    # skip pre-flight model check (Ollama / non-/v1/models servers)
uv run local-llm-pdf-ocr input.pdf --format html                        # HTML output with external sidecar JPEGs (auto-named input_ocr.html + input_ocr_p<N>.jpg)
uv run local-llm-pdf-ocr input.pdf --format html --html-inline-images   # single self-contained HTML (page images as base64 data: URLs)
uv run local-llm-pdf-ocr input.pdf --format html --html-mode letter-spacing  # opt back into the original stretched-glyph overlay mode
uv run local-llm-pdf-ocr input.pdf --format html --html-invert-dark       # HTML with dark-mode page inversion (opt-in)
uv run local-llm-pdf-ocr input.pdf --format html --html-hover-text        # HTML where hovering a region reveals its bound text (opt-in)
uv run local-llm-pdf-ocr input.pdf --min-box-confidence 0.2               # drop boxes weaker than 20% of each page's best before alignment
uv run local-llm-pdf-ocr input.pdf out.md                               # Markdown output (extension wins over --format)
uv run local-llm-pdf-ocr input.pdf -v                                   # verbose debug logging
uv run local-llm-pdf-ocr serve                                 # web UI at http://localhost:8000, opens the browser (--port, --host, --no-open, --reload)
```

Debug/inspection tools live in `scripts/` (`visualize_bboxes.py`, `debug_alignment.py`, `verify_output.py`, `inspect_pdf.py`, etc.) and are run with `uv run scripts/<name>.py <args>`.

### Tests

```bash
uv run pytest                     # full suite (~60s, loads Surya once; 394 fast + 29 slow)
uv run pytest -m "not slow"       # fast tier only (~25s; 394 tests)
uv run pytest -m slow             # integration: real Surya + example PDFs + geometry floors (~30s; 29 tests)
uv run pytest tests/test_aligner.py -v   # single file
```

Tests live under `tests/`. `pytest-asyncio` is in auto mode so `async def test_...` works without decorators. Markers: `slow` (loads Surya), `live_llm` (hits a real LLM endpoint — not wired yet). Integration tests use the on-disk `examples/*.pdf` with a stubbed LLM to validate the full detect→align→embed path end-to-end.

### Confidence evaluation

`scripts/confidence_eval.py` scores either pipeline path against the ground-truth fixtures in `tests/fixtures/ground_truth_*.json`. Requires a live LLM. Metrics are decomposed per axis (`ConfidenceReport.to_metrics_dict()`): geometry — block recall/precision/hmean at the IoU threshold via optimal Hungarian matching (`--matching greedy` reproduces legacy reports), recall@0.5, matched-IoU average; text — per-match CER (jiwer) plus assignment-free bag-of-words F1; structure — split/merge-tolerant pseudo-character coverage (CLEval-style PCC, in-repo); plus binary per-document checks from `evals/checks/<stem>.jsonl` (present/absent/order facts, olmOCR-bench style). Each run appends `evals/history.csv` and compares against committed `evals/baselines/<doc>__<path>.json` (tolerance 0.02 on deterministic geometry/checks axes, 0.04 on the LLM-sampled text axes; regressions exit 1); `--update-baselines` ratchets them in a reviewed commit. Detector-only geometry floors run offline in `tests/test_eval_regression.py` (slow tier).

```bash
uv run scripts/confidence_eval.py --path grounded --grounded-model qwen/qwen3-vl-8b
uv run scripts/confidence_eval.py --path hybrid --hybrid-model allenai/olmocr-2-7b
uv run scripts/confidence_eval.py --path both    # both, side by side
```

Fixture axis-order is auto-detected (`src/pdf_ocr/evaluation.py::_detect_bbox_axis_order`) since `handwritten.pdf`'s fixture uses `[x0,y0,x1,y1]` while `hybrid.pdf` and `digital.pdf` fixtures use `[y0,x0,y1,x1]`. Normalization uses each fixture's declared page dimensions.

## Configuration

The endpoint defaults to `http://localhost:1234/v1`; the model defaults to `lightonai/LightOnOCR-3-4B` for every mode (`DEFAULT_MODEL` in `inference.py`). Per-model conventions live in `src/pdf_ocr/core/model_profiles.json` (README: Model profiles). Override these through `.env`, environment variables, or CLI options `--api-base` / `--model` (explicit options take precedence). A configured `LLM_MODEL` applies to every mode. Any server exposing OpenAI-compatible vision chat completions can be used. `LLMConfig` in `inference.py` is the shared configuration source; `VisionClient` is the injectable transport contract for both OCR paths.

```
# LLM_API_BASE=http://localhost:1234/v1  # optional endpoint override
# LLM_MODEL=your-served-vision-model    # optional override for every mode
# LLM_API_KEY=your-server-key  # optional bearer authentication
OCR_CONCURRENCY=2          # server.py — in-flight LLM requests (KV-cache VRAM on parallel-slot servers; queued by servers that serialize inference)
OCR_VERIFY_MODEL=0         # server.py — opt out of pre-flight model check (default: on)
```

### Pre-flight model verification (issue #7)

Both entry points verify the advertised model catalog before loading Surya or rendering pages. `ensure_model_available()` delegates to the shared `VisionClient`; missing IDs raise `ModelNotAvailableError`, also exported under the compatibility name `ModelNotLoadedError`. Catalog membership does not imply loaded weights. Disable verification with `--no-verify-model` or `OCR_VERIFY_MODEL=0` (server only) when a server has no usable model catalog. The same catalog sets the default page-image size: when `--max-image-dim` (web: *Max image dim*) is unset, `resolve_max_image_dim()` caps the profile's `max_image_dim` so the image (28×28 px per token), the page output budget and a 512-token prompt reserve fit the advertised window (`max_model_len` / `max_input_tokens` / `context_length`); without one the profile size stands. Both entry points close their owned adapters after each run. Injected clients remain caller-owned. Web endpoint overrides never receive the configured endpoint's environment key.

## Architecture

Hybrid pipeline: **Surya** does fast layout *detection only* (no recognition), a **local vision LLM** (served through the configured vision client) produces text content, and a **Needleman-Wunsch DP** binds LLM lines to detected boxes. Boxes the DP cannot confidently populate are re-OCR'd individually via per-box image crops. **Dense pages** (>`dense_threshold` detected boxes, default 60) skip the full-page LLM call entirely and OCR each Surya box individually — bypasses the loop / hallucination failure modes that full-page OCR exhibits on dense handwritten content. PyMuPDF writes a "sandwich" PDF: PDF inputs keep each source page unchanged (no image re-encoding) with invisible selectable text added; image inputs become one page per frame.

```
                ┌── (sparse) ── LLM full-page OCR ── DP line→box alignment ── crop re-OCR for gaps ──┐
PDF → images ──┤                                                                                       ├── output_writer → searchable PDF
                └── (dense)  ── per-box OCR (each Surya box → one LLM crop call) ──────────────────────┘
```

### Alignment algorithm (`HybridAligner.align_text`)

Both sequences (LLM lines, Surya boxes) arrive in reading order, so alignment is a **monotonic** Needleman-Wunsch DP over `(N lines, M boxes)`:

- **Match cost**: relative character-count mismatch between the LLM line's length and each box's estimated capacity. Capacity is proportional to box area (width × height in normalized space), with total capacity scaled to total LLM chars — so what matters is each box's *share* of the page's text.
- **Skip ops**: `skip_line` (line unmatched; attached to the nearest matched box to preserve searchability) and `skip_box` (box left empty; cheap — many detected boxes are rules/decorations).
- **Output**: one `(box, text)` tuple per input box, in input order. Empty strings flag boxes the DP could not match — those are the refine-stage candidates.

### Refine stage (per-box crop re-OCR)

After DP, any empty box passing `_is_refinable` (~40pt × 6pt at 200 DPI) is cropped from the page image, upscaled to ≥256 px, and sent to the LLM with a minimal "transcribe only this text" prompt. Boxes carrying an honored tilted quad (tilt ≥ `ANGLE_FLATTEN_DEG`) are perspective-rectified flat before the blank check and LLM call — the axis-aligned envelope of a tilted line swallows its neighbours above and below, and the warp also presents sideways (±90°) runs upright via the quad's corner order. The same rectification applies to dense-mode per-box crops (both go through `crop_for_ocr`). On **dense-print pages** (`pipeline.py::_page_is_dense_print`: median box height under ~1.3% of the page, under 5% of boxes tilted) axis-aligned crops **mask the page's other detected boxes** to paper-white (`mask_boxes=`; neighbour-minus-target regions only, so overlapping detections never erase shared content) — tightly stacked small print stays readable in the crop's padding margin, and without masking the VLM transcribes those slivers and duplicates neighbour content across boxes. Neighbours mostly contained in the target stay visible (`_maskable_neighbors`): a paragraph box must read its own line boxes' content so the overlap dedup can collapse the pair, while each line box still masks the paragraph's remainder and reads only itself. Handwriting-like pages never mask: strokes routinely extend past their detected box, so masking would amputate the target's own ink — and a clipped sliver of a handwritten neighbour is illegible anyway. Crop padding itself stays page-relative (never capped to the box's size — that measurably degrades handwriting reads). Before the LLM call, `is_blank_crop` (`utils/image.py`) checks pixel stddev — notebook dot grids and other low-variance regions short-circuit because OlmOCR-2 hallucinates the canonical pangram ("The quick brown fox...") on blank input. The check runs on the masked crop, so a box that was non-blank only via neighbour ink is correctly skipped. The crop response is also filtered against `_HALLUCINATION_PATTERNS` so any pangram or "lorem ipsum" that slips through is dropped. This catches tables, multi-column layouts, and figure captions while staying cheap on clean prose. Disable refine entirely with `--no-refine`.

### Dense-page detection / per-box OCR

When `dense_mode` is `"auto"` (default) and a page exceeds `dense_threshold` boxes (default 60), `OCRPipeline._ocr_per_box` skips full-page OCR and reads each detected region. Table/diagram front matter also selects this path. On single-column pages with at least eight boxes, any skipped line or box triggers region OCR: even a nearly complete alignment can shift all later form fields. Multi-column layouts retain page context unless fewer than half the boxes match. `AlignmentResult.match_count`, `unmatched_line_count` and `multi_column` expose this evidence. An isolated heading retains page context only after its crop agrees with the candidate text. OlmOCR retries unexpected mathematics/code formatting on a source-pixel square canvas capped at 1024 pixels; ordinary crops retain strip detail. Refine skips pages already read per region. `dense_mode="always"` forces region OCR; `"never"` retains full-page alignment. Region OCR costs more requests, bounded by `--concurrency`.

Per-box results then pass through `_drop_overlap_duplicates`: Surya sometimes emits the same region at two granularities (a paragraph box plus its line boxes, a table-row box plus its cell boxes), and transcribing each independently puts the same content in the text layer twice at the same position — PDF text extraction then interleaves the copies word-by-word into muddle. When two boxes overlap ≥30% of the smaller and one's normalized text contains the other's, the contained copy is cleared (identical reads keep the tighter box). Containment-only, never fuzzy similarity: dense forms legitimately repeat near-identical labels at different positions, and those must survive.

### Photo preprocessing (`utils/preprocess.py`)

Hybrid-path pages that look like camera captures (convex page outline covering 18–97% of the frame, perspective deviation ≥1.5% of the diagonal) are perspective-rectified + illumination-flattened **for detection/OCR only**; boxes are mapped back through the inverse homography right before the writers run, arriving as `OrientedBox` quads in original-photo space. Writers always rasterize the original input, so only coordinates need mapping. Flat scans / rasterized PDF pages find no page quad and pass through byte-identical. CLI `--preprocess auto|always|never` (default auto); grounded path unaffected (its backend rasterizes internally).

### LLM stability defenses (`OCRProcessor`)

Local VLMs occasionally fall into runaway-generation loops on dense or unusual pages. Without bounds the openai client default-waits 600s before erroring, so the pipeline appears to hang. Three layered defenses:

- **Token / time caps**: page calls default to `PAGE_MAX_TOKENS=6144` / `PAGE_TIMEOUT_S=240`; crop calls to `CROP_MAX_TOKENS=256` / `CROP_TIMEOUT_S=60`. Override per run with `OCRProcessor(page_timeout_s=, page_max_tokens=, crop_timeout_s=, crop_max_tokens=)` (None keeps the default; instance attributes shadow the class constants), CLI `--page-timeout` / `--page-max-tokens` / `--crop-timeout` / `--crop-max-tokens`, or the web form fields of the same names (blank = default; the server rejects non-positive values and caps them at 3600 s / 65536 / 3600 s / 8192). Grounded mode receives the page values as `timeout_s` / `max_tokens`.
- **Runaway-repetition stripper** (`_strip_runaway_repetition`): caps any single response line at 20 occurrences. Admits legitimate repeated structure (HTML table rows, separators) while clipping "(6) result" × 869-style loops. Logs a warning naming the worst offender so the user knows to lower `--max-image-dim` or swap `--model`.
- **Pangram / placeholder filter**: crop responses containing `_HALLUCINATION_PATTERNS` ("the quick brown fox jumps over the lazy dog", "lorem ipsum") are dropped to empty strings. Defense in depth for crops that pass the blank check but still confuse the model.

`_chat` wraps any underlying exception in `LLMCallError` with a message naming the api-base + model so connection / model-not-loaded failures are diagnosable from the CLI output without a full stack trace.

### OlmOCR prompt / YAML parsing

`OCRProcessor.perform_ocr` selects a general transcription prompt, or for model IDs containing `olmocr`, the canonical `build_no_anchoring_v4_yaml_prompt()` string from `olmocr.prompts` (the model is RL-trained on that exact prompt). Responses are markdown with YAML front matter (`primary_language`, `is_rotation_valid`, ...); `_strip_yaml_front_matter` removes the front matter before returning the body. `perform_ocr_on_crop` uses a distinct minimal prompt since per-region metadata is nonsensical.

### The orchestration seam: `src/pdf_ocr/pipeline.py`

`OCRPipeline` is the single shared driver used by both `main.py` and `server.py`. Three execution paths:

- **Hybrid** (default): `convert → detect → ocr → refine → embed` — Surya gives boxes, LLM transcribes whole page, DP binds lines to boxes, crop re-OCR fills gaps. Per-page strategy: pages with ≤ `dense_threshold` boxes use full-page OCR; pages above the threshold (or all pages when `dense_mode="always"`) skip full-page and run per-box OCR via `_ocr_per_box`. Refine is only invoked for pages that took the full-page route.
- **Grounded** (`grounded_backend=...`): `grounded → embed` — a bbox-native VLM (Qwen2.5-VL, Qwen3-VL, etc.) returns `(bbox, text)` pairs directly. Skips Surya, DP, and refine entirely. `src/pdf_ocr/core/grounded.py::PromptedGroundedOCR` is the default implementation; it rasterizes pages, calls the VLM with `DEFAULT_GROUNDING_PROMPT` (which explicitly demands one element per visual line so wrapped phrases stay separated), parses the JSON, normalizes pixel bboxes to 0..1. Honors `LLM_API_BASE` / `LLM_MODEL` from `.env` like `OCRProcessor` does. Text-free pages (issue #39) are reported in `GroundedResponse.blank_pages` and kept as image-only pages with a "No text was found on page N; skipped." warning, instead of failing the document. This needs a completed empty answer plus corroboration from `utils/blank.py::PageMarks` (character-sized marks, ignoring noise, shading and isolated specks): no marks, or marks in which Surya finds no text line (Surya is loaded only for that conflict on JSON/Paddle models). LightOnOCR may also have one or two detected lines inside its own image markers when their rereads are empty. An empty answer on a page with a supported text line is still an error. The hybrid and text-only paths use the same evidence (`page_is_blank`) to skip the model, which otherwise invents text, and drop "no text in the image" remarks.
- **Text-only** (`text_only=True`, CLI `--text-only` / web "Text only · fast"): `convert → ocr → embed` via `_run_text_only` — one full-page LLM call per page (concurrent under `Semaphore(concurrency)`), no Surya, no DP, no refine, no per-box work. Needs only `ocr_processor` + `pdf_handler` (the CLI/server skip constructing `HybridAligner`, so there's no detection-model load). Each page is emitted as a single full-page block (`[0,0,1,1]`) carrying the newline-joined text; output defaults to `.txt` (the `TextHandler` writer) but routes through whatever writer the output extension resolves to. Trades searchable-PDF positioning for raw extracted text at a fraction of the wall-clock and setup cost.

Both paths take the same **injected components** so extensions can swap any phase without touching the CLI or web handlers:

| Parameter       | Contract                                                               | Default                               |
|-----------------|------------------------------------------------------------------------|---------------------------------------|
| `aligner`       | `get_detected_boxes_batch(list[bytes])` + `align_text(structured, text)` | `HybridAligner` (Surya-only)          |
| `ocr_processor` | async `perform_ocr(image_base64) -> list[str]`                         | `OCRProcessor` (OpenAI-compat LLM)    |
| `pdf_handler`   | `convert_to_images(path, dpi, max_image_dim, *, pages=None) -> dict[int, b64]`                       | `PDFHandler`                          |
| `output_writer` | `callable(input_path, output_path, pages_data, dpi) -> None`           | resolved from output extension via `pdf_ocr.output.resolve_output_writer` (`.pdf` → `PDFHandler`, `.html`/`.htm` → `HTMLHandler`, `.md`/`.markdown` → `MarkdownHandler`, `.txt` → `TextHandler`); falls back to `pdf_handler.embed_structured_text` |

`OCRPipeline.run(...)` is async, uses `asyncio.as_completed` + a `Semaphore(concurrency)` for per-page LLM work (so `concurrency=1` is the degenerate sequential case), and drives an optional progress callback:

```python
async def progress(stage: str, current: int, total: int, message: str) -> None
# stages: "convert" | "detect" | "ocr" | "refine" | "embed"
```

The `"ocr"` stage label is suffixed with a dense/sparse split when both kinds of pages exist on a run (`OCR (3 dense / 17 sparse)`) so the user can see which pages took the per-box path. `main.py` maps this callback onto Rich progress tasks; `server.py` maps it onto WebSocket percent updates via `_STAGE_WEIGHTS`.

Page selections are resolved before OCR rendering in every path, including multi-frame image inputs. Images and grounded blocks retain original zero-based source indices. `GroundedResponse.page_indices` aligns with `page_sizes` and includes selected pages with empty results so validation reports the original page numbers. PDF/HTML writers retain the full source document; Markdown/text include only selected pages. See `docs/inference.md` for client ownership and extension contracts.

### Core classes (`src/pdf_ocr/core/`)

| Class           | File        | Role                                                                          |
|-----------------|-------------|-------------------------------------------------------------------------------|
| `PDFHandler`    | `pdf.py`    | PDF↔image conversion; `embed_structured_text` copies each source page (`insert_pdf`, rotation baked in with `remove_rotation`), removes any earlier invisible text layer, skips OCR boxes at least half covered by the page's own visible text, and overlays invisible text with `render_mode=3`. `_draw_invisible_text` auto-sizes font per box. `IMAGE_EXTENSIONS` includes `.avif` alongside JPEG/PNG/TIFF/BMP/WebP — AVIF decoding is native to Pillow ≥11.3 (the pyproject.toml floor). |
| `HTMLHandler`   | `html.py`   | HTML output with OCR text overlaid as absolutely-positioned invisible `<span>`s. By default page images are referenced as external files (the input file itself for single-frame browser-native images JPEG/PNG/WebP/AVIF/GIF; sidecar JPEGs `<output_stem>_p<N>.jpg` — zero-padded page numbers, plain `<output_stem>.jpg` for single-page inputs — for PDFs and multi-frame inputs). `inline_images=True` (CLI: `--html-inline-images`) inlines page images as base64 data URLs for a single self-contained file. `invert_dark=True` (CLI: `--html-invert-dark`) adds CSS `filter: invert() hue-rotate(180deg)` that activates under `prefers-color-scheme: dark`, inverting scanned white-background pages for night reading. Default sizing mode is `scaled` (server-side fit + page-load `canvas.measureText` script setting per-span `--scale-x`, the PDF.js textLayer approach; degrades to the server-side fit without JS); `letter-spacing` and `full-height` are still available via `mode=` / `--html-mode`. Tilted detector quads (`OrientedBox.is_rotated`) anchor spans at the quad's top-left with `--quad` (the quad's edge unit vectors), applied by the stylesheet's `transform: matrix(var(--quad)) scaleX(var(--scale-x))` — exact for parallelograms at every zoom with no JS, since the affine components are dimensionless. Keystone-distorted quads (perspective residual > 1.5 px: photo-path boxes, trapezoidal handwriting polygons) additionally carry `data-quad` corners, and a conditionally-emitted script upgrades them to an exact CSS `matrix3d()` homography after the fit + measure passes (no-JS fallback: the affine approximation). `hover_text=True` (CLI: `--html-hover-text`) adds opt-in hover/focus text reveal. Tall axis-aligned boxes (≥2× taller than wide, 2+ chars, `scaled` mode only) render as vertical runs via `writing-mode: vertical-rl` (upright for mostly-CJK text, `text-orientation: sideways` otherwise) and are skipped by the measure script. Spans carry `data-conf` with the detector confidence when the box provides one. Supports both PDF and image inputs. |
| `MarkdownHandler` | `markdown.py` | Plain Markdown export. `# OCR output: <input>` top-level header, `## Page N` per page, one block per non-empty box in reading order. No bbox math, no rasterization. |
| `TextHandler`   | `text.py`   | Plain-text export — the simplest writer. Non-empty box texts joined by newline per page, pages separated by a blank line; no header, no bbox math, no rasterization. Default output of the `--text-only` / `text_only=True` fast path. |
| `OCRProcessor`  | `ocr.py`    | `AsyncOpenAI` client against the local LLM; `perform_ocr` returns a list of lines. Per-call `max_tokens` + `timeout` caps prevent runaway generation. Output runs through `_strip_runaway_repetition` (caps any single line at 20 occurrences) and crop responses through the pangram filter. |
| `HybridAligner` | `aligner.py`| Wraps Surya's `DetectionPredictor`; `get_detected_boxes_batch` returns `OrientedBox`es (list-compatible AABBs carrying Surya's min-area-rect `quad`, pixel-space `angle`, and per-page-normalized `confidence`) in row-major order; `align_text` runs the DP twice (row-major + column-major from `_reading_order_indices`) and picks the lower-cost result, returning an `AlignmentResult` (list + `match_count` diagnostic for the pipeline's per-box retry). |
| `OrientedBox` etc. | `geometry.py` | Shared oriented-geometry types: `OrientedBox(list)` (AABB + quad/angle/confidence, JSON-serializes as a plain array), `quad_angle_deg` / `quad_edge_lengths` / `quad_affine_components` / `quad_perspective_residual_px` (pixel-space math — normalized space distorts angles/lengths on non-square pages), and `ANGLE_FLATTEN_DEG` (writers treat tilt below it as horizontal; min-area rects wobble 1-3° on straight printed text). |
| `_layout` helpers | `_layout.py` | Pure helpers shared by every output writer: `is_full_page_fallback` (detect aligner's `[0,0,1,1]+\n` fallback bbox) and `split_multi_line_bbox` (proportional vertical split for `\n`-joined lines in one bbox). PDF and HTML writers call them so edge-case handling stays identical across formats. |

### Coordinate and text conventions
- Bounding boxes are normalized `[nx0, ny0, nx1, ny1]` in `0..1` and only scaled to PDF points inside `embed_structured_text`. Don't scale them anywhere else.
- `get_detected_boxes_batch` returns boxes in stable **row-major** order (top-to-bottom, left-to-right) — a deterministic default for visualization and downstream tools.
- `align_text` is **model-agnostic**: it runs the DP twice — once with row-major boxes and once with column-major (via `_reading_order_indices`) — and picks the lower-cost result. VLMs disagree on emission order (OlmOCR-2 → column-major on multi-column pages; some others → row-major), and OlmOCR's prompt is RL-locked so we can't normalize via prompt. The DP cost itself is the signal for which ordering matches the LLM's emission.
- If `align_text` receives zero detected boxes, it falls back to a single full-page box containing all LLM text so search still works.
- In `embed_structured_text`, multi-line text in a box is treated as a full-page fallback block; single-line text is placed with `insert_text(point, render_mode=3)` (PyMuPDF maintainer-recommended for invisible OCR layers — `insert_textbox` mis-sizes single-line glyphs).

### Surya progress-bar silencing
`src/pdf_ocr/utils/tqdm_patch.py` is applied at the top of `aligner.py` (`tqdm_patch.apply()`) to stop Surya's internal tqdm bars from colliding with Rich. Do not remove this import — it must run before `from surya.detection import DetectionPredictor`. `main.py` also sets `TQDM_DISABLE=1` via `os.environ.setdefault` before the lazy import path loads Surya.

### Entry points

- **`main.py`** — argparse + lazy imports of heavy modules (Surya, PyMuPDF) so `--help` stays fast; wires a Rich progress adapter into `OCRPipeline`.
- **`server.py`** — FastAPI with `POST /process`, `GET /text/{job_id}`, `WS /ws/{client_id}`. The WebSocket is for live progress; the pipeline callback is translated to a single 0-100 percent via `_STAGE_WEIGHTS`.

### Extension points

Common forks / extensions map cleanly onto the injection points above:

- **Alternative layout model** (e.g. DETR): implement an aligner exposing `get_detected_boxes_batch` + `align_text` and pass it to `OCRPipeline`.
- **Alternative output format** (e.g. EPUB): write a function `writer(input_path, output_path, pages_data, dpi)` and pass it as `output_writer=`. The CLI / server use `pdf_ocr.output.resolve_output_writer` for extension-based dispatch — extend it to plug a new format into the standard format table (`SUPPORTED_FORMATS`).
- **Different OCR backend**: implement `perform_ocr(image_base64) -> list[str]` and pass as `ocr_processor=`.

No entry-point edits required in any of these cases.
