<a id="top"></a>

<div align="center">

<img src="./docs/promo.gif" alt="local-llm-pdf-ocr — searchable PDFs from scans, 100% local" width="820" />

<h1><img src="src/pdf_ocr/static/logo.svg" alt="" width="40" height="40" align="absmiddle"> Local LLM PDF OCR</h1>

**Turn scanned PDFs and images into fully searchable, selectable documents — with a local vision LLM.**<br/>
Connect any OpenAI-compatible vision server. Run it locally to keep documents on your machine.

<br/>

[![Python](https://img.shields.io/badge/python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-A78BFA?style=flat-square)](LICENSE)
[![100% Local](https://img.shields.io/badge/AI-100%25_local-E0A43C?style=flat-square&logo=ollama&logoColor=white)](#configuration)
[![Stars](https://img.shields.io/github/stars/ahnafnafee/local-llm-pdf-ocr?style=flat-square&color=E0A43C)](https://github.com/ahnafnafee/local-llm-pdf-ocr/stargazers)
[![Issues](https://img.shields.io/github/issues/ahnafnafee/local-llm-pdf-ocr?style=flat-square)](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues)

**[Features](#-features) · [Getting Started](#-getting-started) · [Usage](#-usage) · [Architecture](#-architecture) · [Benchmark](#-benchmark) · [Performance](#-performance)**

</div>

> **Local LLM PDF OCR** uses vision models such as `olmOCR`, `Qwen3-VL`, or `GLM-OCR` to transcribe documents and add a selectable text layer to the original page images. Choose a server that exposes an OpenAI-compatible vision API, then use the **web UI** or **CLI**. Python applications can inject their own inference client.

<br/>

<details>
<summary><b>📑 Table of Contents</b></summary>

- [✨ Features](#-features)
- [🖥️ The Interface](#️-the-interface)
- [🏗️ Architecture](#-architecture)
- [🚀 Getting Started](#-getting-started)
- [📖 Usage](#-usage)
  - [Web Interface](#1--web-interface-recommended)
  - [Command Line](#2--command-line-interface-cli)
  - [Two pipeline paths](#two-pipeline-paths)
- [📁 Project Structure](#-project-structure)
- [🛠️ Tech Stack](#️-tech-stack)
- [📊 Benchmark](#-benchmark)
- [⚡ Performance](#-performance)
- [🧪 Testing](#-testing)
- [🤝 Contributing](#-contributing)

</details>

---

## ✨ Features

- **🧠 AI-Powered Vision** — Advanced VLMs transcribe text with high accuracy, even on complex layouts or noisy scans.
- **🎛️ Fully Configurable — CLI *and* Web** — Pick the **engine**, choose the **model** (auto-discovered from your running server), point at any **endpoint**, and tune every advanced knob. The web UI now exposes the same surface the CLI does ([#21](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues/21)).
- **🤝 DP-Based Text↔Box Alignment** — **Surya** detects layout boxes; a **local LLM** transcribes the whole page; a Needleman–Wunsch dynamic-programming aligner binds LLM lines to the correct boxes in reading order, with a per-box crop re-OCR fallback for boxes the DP can't confidently populate.
- **🛰️ Grounded Path (opt-in)** — Use a vision model with a supported grounding format to obtain text and coordinates without Surya or DP alignment. Incomplete or malformed responses receive bounded recovery on smaller source regions.
- **⚡ Text-Only Fast Path (opt-in)** — OCRs each page's full text and dumps it as plain text: no Surya, no alignment, no detection-model load. Trades searchable-PDF positioning for raw text at a fraction of the time.
- **🖼️ PDF or Raw Image Input** — Accepts **`.pdf`, `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`/`.tiff`, `.avif`** — in *both* the CLI and the web UI. Multi-frame TIFFs become multi-page output.
- **🔒 Local & Private** — Run offline with your own vision model server. [Ollama](https://ollama.com), vLLM, llama.cpp, and other servers can provide the OpenAI-compatible API; no particular application is required.
- **🔍 Four Output Formats** — Searchable sandwich **PDF** (default), **HTML** overlay, plain **Markdown**, or plain **text**. Pick via `--format`, the output extension, or the web dropdown.
- **📚 Dense-Page Mode** — Auto-detects densely-laid-out pages (default > 60 boxes) and switches to per-box OCR — bypassing the loops / hallucination that full-page OCR exhibits on dense handwritten content.
- **🧪 Tested** — Local unit and Surya integration tests cover alignment, crop handling, embedding geometry, native model formats, evaluation metrics, CLI dispatch, and server options. Opt-in live tests exercise actual recognition; see the [2026 model comparison](evals/model-comparison-2026-10.md).

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🖥️ The Interface

The web UI keeps the common path short: lay your files on the glass, pick an engine and a model, and run. The **full CLI option surface** is one click away under **Advanced options**. Light and dark themes follow your system, and a toggle switches them.

<div align="center">
<img src="./examples/screenshots/web_ui_light.png" width="49%" alt="Web UI in the light theme, ready for files" />
<img src="./examples/screenshots/web_ui_dark.png" width="49%" alt="Web UI in the dark theme with three files selected" />
<br/><br/>
<em>Progress follows the real pipeline stages: convert, detect, read, refine and embed. Each file gets its own result row, and a failed file does not stop the others.</em>
<br/><br/>
<img src="./examples/screenshots/web_ui_processing.png" width="49%" alt="Processing screen with per-stage progress" />
<img src="./examples/screenshots/web_ui_results.png" width="49%" alt="Results for three files, one of which failed" />
<br/><br/>
<em>Engine, model, endpoint, DPI, pages, concurrency, LLM limits, dense mode, preprocessing and HTML tuning, grouped and shown only when they apply.</em>
<br/><br/>
<img src="./examples/screenshots/web_ui_advanced.png" width="74%" alt="Web UI with Advanced options open" />
</div>

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🏗️ Architecture

The tool has two execution paths behind `OCRPipeline` (`src/pdf_ocr/pipeline.py`). The default **hybrid path** combines layout detection with vision transcription; the opt-in **grounded path** requests text and coordinates together, with bounded region recovery when needed. LightOnOCR-3 shares a source-region recovery layer across both paths: detector-guided crops recover dense handwriting and text inside diagrams, while local coordinates anchor to detected lines. Other model presets retain their existing alignment and recovery strategies.

Both paths use an injectable `VisionClient` for inference. `OpenAICompatibleClient` owns the HTTP/SDK integration, while `OCRProcessor` and `PromptedGroundedOCR` own prompts and response parsing. `LLMConfig` resolves endpoint, model, and authentication consistently for the CLI, web UI, and model discovery. See [inference configuration and extension points](docs/inference.md).

```mermaid
graph TD
    A[Input: PDF / JPEG / PNG / TIFF / AVIF] --> B[Render selected pages]
    B -->|--grounded| Z[Grounded VLM: text+bbox<br/>bounded region recovery]
    Z --> EMB

    B -->|default| C[Surya DetectionPredictor<br/>batch, detection-only]
    C --> NM{Native model coordinates?}
    NM -->|yes| NG[Page OCR with coordinates<br/>bounded recovery]
    NG --> NA[Anchor unambiguous lines<br/>retain text and table cells]
    NA --> EMB
    NM -->|no| DM{Dense?<br/>boxes/page > threshold}
    DM -->|sparse| D[LLM full-page OCR<br/>OlmOCR / GLM-OCR / etc.]
    DM -->|dense| P[Per-box OCR<br/>each Surya box → LLM crop]
    D --> F[Plain text with line breaks]
    C --> E[Layout boxes in reading order]
    E --> G[Needleman-Wunsch DP aligner<br/>line ↔ box, auto row/column-major]
    F --> G
    G --> H{Boxes the DP<br/>left empty?}
    H -->|yes| R[Per-box crop re-OCR<br/>refine stage]
    H -->|no| EMB[Sandwich PDF writer]
    R --> EMB
    P --> EMB
    EMB --> L[Searchable PDF output]
```

### How It Works

1. **Input** — PDFs *or* raw images. Multi-frame TIFFs expand to one page per frame. Images skip the PDF round-trip and feed straight into the pipeline.

2. **Batch Layout Detection** *(hybrid path)* — Surya's `DetectionPredictor` processes selected page images in one call, ~10-21× faster than running full recognition.

3. **LLM Text Extraction** *(hybrid path)* — LightOnOCR-3 reads the page with native coordinates and bounded recovery, preserving the context around handwriting and form fields. Other presets use full-page transcription, with automatic per-box OCR for dense pages (> 60 detected boxes by default). On dense machine-print pages, crops mask neighboring boxes to prevent duplicated text. Handwriting retains neighboring strokes, and overlapping detections are deduplicated afterwards.

4. **Text Placement** *(hybrid path)* — Native page coordinates anchor to Surya lines when overlap or nearby single-column row order is unambiguous; unmatched content keeps its model coordinates. For recognizers without native coordinates, Needleman-Wunsch alignment compares character-count fit under row-major and column-major orderings. Unmatched lines attach to the nearest matched box, and uncertain alignments can request crop recognition.

5. **Refine Fallback** *(hybrid path, optional)* — Any sizeable box the DP couldn't populate gets its image crop re-OCR'd individually. A pre-OCR blank-crop check (pixel stddev) skips dotted notebook backgrounds to avoid the model's "The quick brown fox..." pangram fallback. Disable with `--no-refine`.

6. **Grounded Path** *(opt-in alternative)* — A vision model returns text and boxes without DP alignment. LightOnOCR-3 also uses Surya line geometry to select and place recovery regions. Other grounded profiles do not require a detector. Malformed, truncated or severely incomplete responses are retried on smaller source regions within the page deadline. See [generation limits and recovery](docs/inference.md#generation-limits-and-grounded-recovery).

7. **Sandwich PDF** — The page is rasterized as a background image and invisible text is overlaid at the recognized positions. Table cells retain separate columns, and supported LaTeX expressions become searchable Unicode text. Font fallback preserves Greek letters and mathematical operators during PDF extraction.

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🚀 Getting Started

### Prerequisites

1. **Python 3.10+**
2. **A vision model served through an OpenAI-compatible API**. Choose your server and use the defaults below or configure its endpoint and model ID. Examples include [Ollama](https://docs.ollama.com/api/openai-compatibility), [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/), and [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). The model must accept image inputs; grounded mode also requires text and bounding boxes in its response.

### Configuration

LightOnOCR-3 is the default recognition model. The local endpoint remains unchanged:

| Setting | Default |
| --- | --- |
| API base URL | `http://localhost:1234/v1` |
| Hybrid and text-only model | `lightonai/LightOnOCR-3-4B` |
| Grounded model | `lightonai/LightOnOCR-3-4B` |

The [October 2026 comparison](evals/model-comparison-2026-10.md) includes
LightOnOCR-3, PaddleOCR-VL-1.6, Unlimited-OCR, Chandra OCR 2 and Qwen3.5-9B.
Those results preserve the earlier configurations and their recognition errors.
The [LightOnOCR-3 validation](evals/lighton-layout-2026-10-24.md) records the current
native-layout pipeline, repeated live tests, and PP-DocLayoutV3 experiments.
Model defaults can be overridden independently of the server application.

For LightOnOCR-3, serve the [official chat template](https://huggingface.co/lightonai/LightOnOCR-3-4B/blob/main/chat_template.jinja)
with thinking disabled. The model expects an image followed by either an empty
transcription prompt or `grounding`; the built-in preset supplies these conventions.
Some GGUF conversions inherit a thinking template from their base model. With
llama.cpp, use `--chat-template-file path/to/chat_template.jinja --reasoning off`
and `--alias lightonai/LightOnOCR-3-4B`. Otherwise OCR may arrive in the server's
reasoning field with no normal content. A custom served name can select the same
conventions with `--model-profile lightonocr-3`.

#### Model profiles

Each model has a profile in [`model_profiles.json`](src/pdf_ocr/core/model_profiles.json) that sets its prompt order, decoding, page image size and output conventions. The first profile whose pattern matches the served model ID applies; a model that matches none uses `generic`. Choose one explicitly for a custom alias with `--model-profile` or Advanced → Model preset.

| Profile | Matches | Page image | Conventions |
| --- | --- | --- | --- |
| `lightonocr-3` (default) | `lightonocr-3` | 2048 px | Image first, native coordinates, LightOn grounding markers, greedy decoding |
| `olmocr` | `olmocr` | 1024 px | The RL-trained olmOCR prompt with YAML front matter; mathematics retries on a square canvas |
| `glm-ocr` | `glm-ocr` | 1024 px | Image first, greedy decoding with repetition penalty 1.1, as in the official GLM-OCR pipeline |
| `paddleocr-vl` | `paddleocr-vl` | 1536 px | Image first, PaddleOCR-VL spotting tokens for grounding |
| `oxr` | `oxr` | 1024 px | Image first, greedy decoding, as in the official OXR client |
| `qwen3.5` | `qwen3.5` | 1024 px | Image first; grounded sampling as Qwen recommends |
| `qwen3-vl` | `qwen3` | 1024 px | Prompted bbox JSON grounding; grounded sampling as Qwen recommends |
| `generic` | anything else | 1024 px | General transcription prompt |

Every profile converts LaTeX math and HTML table markup in the model's answer to plain text, because a searchable text layer must hold what a reader would type. Profiles can also set crop padding and the page and crop token and time limits; explicit CLI or web values always win.

These are configurable connection settings, with no dependency on a particular server application. To use another endpoint or model, copy `.env.example` to `.env` and uncomment the relevant overrides. For example, a local Ollama configuration is:

```env
LLM_API_BASE=http://localhost:11434/v1
LLM_MODEL=qwen3-vl:8b
# LLM_API_KEY=your-key-if-required
```

The CLI (`--api-base` / `--model`) and web UI (saved servers and the Model picker) override the environment per run, and environment settings override the built-in defaults. `LLM_MODEL` applies to every OCR mode when set. `LLM_API_KEY` supplies optional bearer authentication without putting secrets in command-line arguments.

The preflight check verifies that the endpoint advertises the model; it does not assume that weights are already in memory. Use `--no-verify-model` or untick verification in the UI when a server does not expose a model catalog.

### Installation

**One-line install** (CLI and web server as a [`uv`](https://github.com/astral-sh/uv) tool; installs uv too when it is missing):

```bash
# macOS / Linux
curl -fsSL https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.sh | sh
```

```powershell
# Windows PowerShell
irm https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.ps1 | iex
```

Pass a release number to pin one: `sh -s 0.4.0` on macOS or Linux, or `& ([scriptblock]::Create((irm <url>))) 0.4.0` in PowerShell. Then run `local-llm-pdf-ocr --help` or `local-llm-pdf-ocr-server` in a new terminal.

**From source**, managed with [`uv`](https://github.com/astral-sh/uv) for lightning-fast dependency management:

1. **Install `uv`** (if not installed):

   ```bash
   # macOS / Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   # …or, if you already have Python:
   pip install uv
   ```

2. **Clone the repository**:

   ```bash
   git clone https://github.com/ahnafnafee/local-llm-pdf-ocr.git
   cd local-llm-pdf-ocr
   ```

3. **Sync dependencies**:

   ```bash
   uv sync                       # CLI only
   uv sync --extra web           # CLI + FastAPI server
   ```

> **Heads up:** Surya downloads its detection model from Hugging Face Hub on first run (~500 MB, cached afterwards). Start your configured vision inference server before running OCR.

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 📖 Usage

### 1. 🌐 Web Interface (Recommended)

A local web app with light and dark themes, live per-stage progress, a text preview and the **full option surface**. It loads no third-party resources: the Google Sans font ships with the package.

```bash
uv run local-llm-pdf-ocr-server --port 8000
```

Open `http://localhost:8000`, then:

1. **Drop** PDFs or images on the glass. Add more at any time, and remove any file from the list before you run.
2. **Pick an engine**: Hybrid, Grounded or Text only. Advanced options show only the groups that apply.
3. **Choose a server and a model**. The model list comes from the selected server, and **Other model…** accepts any name. The **+** button opens the server manager, where you add, test, edit or remove OpenAI-compatible servers with their API keys. Servers are saved on the machine that runs the web server (`servers.json` in the user's config folder, or the path in `OCR_SERVERS_FILE`); keys are never sent back to the page, and changing a server's URL drops its saved key unless you enter a new one. Servers can be added or changed only from this machine's own address (`localhost`, or the address given to `--host`); list other names in `OCR_ALLOWED_HOSTS` when the server is bound to `0.0.0.0`.
4. **Tune** DPI, pages, concurrency, LLM limits, dense mode, preprocessing and HTML overlay options, or press **Run OCR**.
5. **Watch** each stage complete, then **Download** each result or press **View text** to read the extracted text. With two or more files, you can also download all the text as one Markdown file.

### 2. 💻 Command Line Interface (CLI)

Perfect for developers, scripting, and batch automation.

```bash
uv run local-llm-pdf-ocr input.pdf output_ocr.pdf
```

**Options**:

| Option                    | Description                                                           |
| ------------------------- | --------------------------------------------------------------------- |
| `input`                   | Path to a PDF **or** image file (`.jpg`/`.jpeg`/`.png`/`.bmp`/`.webp`/`.tif`/`.tiff`/`.avif`). Required. Multi-frame TIFFs expand to multiple output pages. |
| `output`                  | Path to output file (optional). Format is inferred from the extension: `.pdf` (default, searchable PDF), `.html` / `.htm` (HTML overlay), `.md` / `.markdown` (Markdown text), `.txt` (plain text). Defaults to `<input_stem>_ocr.<format>`. |
| `--format {pdf,html,md,txt}` | Output format. Used to pick the extension when `output` is omitted, OR to override an unrecognized extension. If `output` has a recognized extension, the extension wins. `--text-only` defaults this to `txt`. |
| `--html-mode {letter-spacing,full-height,scaled}` | Sizing strategy for HTML overlay spans (ignored for pdf/md). `scaled` (default) fits the font to the box server-side, then a page-load script measures each span in its rendered font and stretches it to the exact box width via CSS `scaleX` (the PDF.js textLayer approach); without JavaScript the server-side fit still applies. `letter-spacing` stretches glyphs to fill the bbox via letter-spacing. `full-height` uses natural monospace width — text may overflow the bbox right edge. |
| `--html-inline-images`    | Embed page images as base64 `data:` URLs inside the HTML (single self-contained file at ~35% size inflation). Default behaviour writes external images: a relative reference to the input file for single-frame browser-native images, or sidecar JPEGs named `<output_stem>_p<N>.jpg` next to the output HTML for PDFs and multi-frame inputs. |
| `--html-invert-dark`      | Invert page images in dark mode (HTML output only). Adds CSS `filter: invert() hue-rotate(180deg)` that activates when the OS / browser is in dark colour scheme. |
| `--html-hover-text`       | Reveal the invisible OCR text on hover/focus (HTML output only): hovering a region shows its bound text white on a dark backdrop, for inspecting the OCR layer. |
| `-v`, `--verbose`         | Enable debug logging (alignment details, box counts)                  |
| `-q`, `--quiet`           | Suppress all output except errors                                     |
| `--dpi <int>`             | DPI for image rendering (default: 200)                                |
| `--pages <range>`         | Pages or image frames to OCR, e.g., `1-3,5` (default: all). Selection occurs before OCR rendering in hybrid, grounded, and text-only mode. PDF/HTML output retains all source pages; only selected pages receive OCR text. Markdown/text contain selected pages only. |
| `--concurrency <int>`     | Parallel in-flight LLM requests (default: 2), including grounded mode. Queuing servers hold excess requests; servers that run requests in parallel need more KV-cache memory. Raise cautiously when your server has headroom. |
| `--no-refine`             | Skip per-box crop re-OCR (faster, less robust on tables/multi-column) |
| `--text-only`             | Fast path: OCR each page's full text and write it as plain text, skipping Surya layout detection, DP alignment, and crop re-OCR entirely (no detection-model load). Naturally parallel (raise `--concurrency`). Output defaults to `<input_stem>_ocr.txt`. |
| `--max-image-dim <int>`   | Longest-edge px cap for page images (default: auto; see note below)   |
| `--dense-mode {auto,always,never}` | `auto` (default) switches to per-box OCR for dense pages, table/diagram layouts, or ambiguous alignment. Single-column pages retry after any alignment gap; column layouts retry below half their boxes matched (both require at least eight boxes). `always` forces per-box OCR; `never` keeps the full-page path. Region OCR costs more requests but avoids shifting text into neighboring form fields. |
| `--dense-threshold <int>` | In `auto` dense-mode, pages with more than this many detected boxes use per-box OCR (default: 60). |
| `--min-box-confidence <float>` | Drop detected layout boxes below this confidence before alignment and per-box OCR (hybrid path only; default: keep all). Surya's confidence is normalized per page. Cuts junk detections that mislead alignment and burn LLM calls in dense mode. |
| `--preprocess {auto,always,never}` | Photo rectification (hybrid path). `auto` (default): pages with a confidently-detected tilted page outline are perspective-corrected and illumination-flattened for recognition, then mapped back onto the original photo for output. `always` rectifies whenever a page outline is found; `never` disables. |
| `--grounded`              | Request text and coordinates together, skipping Surya and DP. Uses bounded source-region recovery when needed. Requires a supported grounding format via `--model`. |
| `--page-timeout <sec>` / `--page-max-tokens <int>` | Deadline and output-token cap for each full-page LLM call (defaults: 240 s, 6144). In grounded mode they apply per page. Raise the timeout on slow GPUs; raise the token cap for very dense pages. Also under Advanced → LLM limits in the web UI. |
| `--crop-timeout <sec>` / `--crop-max-tokens <int>` | Deadline and output-token cap for each crop/region LLM call (defaults: 60 s, 256). A region's total deadline is twice the crop timeout, including retries. |
| `--api-base <url>`        | Override LLM API base URL                                             |
| `--model <name>`          | Override LLM model name                                               |
| `--model-profile <name>`  | Select native prompt/output conventions for a custom server alias: `auto`, `generic`, `lightonocr-3`, `olmocr`, `glm-ocr`, `paddleocr-vl`, `oxr`, `qwen3.5`, or `qwen3-vl`. See [Model profiles](#model-profiles). Also available under Advanced → Model preset. |
| `--no-verify-model`       | Skip checking the server's advertised model catalog. Use when the server lacks `/models` or does not advertise every usable model. |

**Examples**:

```bash
# Basic (auto-generates scan_ocr.pdf, uses your configured server and model)
uv run local-llm-pdf-ocr scan.pdf

# Specific pages, higher rendering DPI
uv run local-llm-pdf-ocr document.pdf output.pdf --pages 1-5 --dpi 300

# Explicit endpoint and model: Ollama + GLM-OCR
uv run local-llm-pdf-ocr scan.pdf \
    --api-base http://localhost:11434/v1 \
    --model glm-ocr:latest --max-image-dim 640

# Grounded path: bbox-native VLM (Qwen2.5-VL / Qwen3-VL)
uv run local-llm-pdf-ocr scan.pdf --grounded \
    --api-base http://localhost:11434/v1 --model qwen3-vl:8b --pages 1-3

# Raw image input — JPEG/PNG/BMP/WebP/AVIF, and multi-page TIFFs
uv run local-llm-pdf-ocr scan.png scan_ocr.pdf
uv run local-llm-pdf-ocr photo.avif photo_ocr.pdf

# Dense handwriting: force per-box OCR everywhere with extra concurrency
uv run local-llm-pdf-ocr notes.pdf --dense-mode always --concurrency 5

# HTML overlay, self-contained single file
uv run local-llm-pdf-ocr scan.pdf --format html --html-inline-images

# Text-only fast path (no Surya load)
uv run local-llm-pdf-ocr scan.pdf --text-only --concurrency 8
```

> **Note on `--max-image-dim`**: by default the cap is the model profile's size (2048 pixels for LightOnOCR-3, 1024 for other models), reduced when the server's model catalog advertises a context window too small for that image plus the page output budget (vLLM `max_model_len`, LiteLLM `max_input_tokens`). An explicit value, or the web UI's *Max image dim* field, always wins. Set it for models whose image tokens cover fewer than 28×28 pixels, or for small VLMs that fail on large inputs.

### Two pipeline paths

| Path | Flag | Detection | Text | Alignment | Refine | When to use |
|------|------|-----------|------|-----------|--------|-------------|
| **Hybrid / native** (default) | _none_ | Surya | Page and contextual regions | Native coordinates anchored to detected lines | Shared region recovery | LightOnOCR-3 |
| **Hybrid / plain text** | `--model …` | Surya | LLM full-page | DP (auto row/column-major) | Per-box crop (with blank-skip) | Plain-text model profiles such as olmOCR and GLM-OCR |
| **Hybrid + dense** (auto) | `--dense-mode` | Surya | LLM per-box (each Surya box → one crop call) | — | — | Dense handwriting / multi-column where full-page OCR loops or hallucinates |
| **Grounded** | `--grounded` | Surya for native region recovery | VLM returns text and coordinates | Native coordinates | Bounded recovery | Supported JSON or native grounding models |

LightOnOCR-3 uses native coordinates and shared source-region recovery in both paths; hybrid mode reuses its existing line detections. Other hybrid profiles accept plain text and use DP alignment. Grounded mode requires a supported grounding format: prompted `{"bbox_2d": [...], "content": "..."}` JSON, LightOnOCR-3 grounding markers, or PaddleOCR-VL spotting tokens. Model profiles select those conventions independently of the serving application. See [inference configuration](docs/inference.md) for server requirements and bounded recovery when a response is truncated or malformed.

If any selected page returns no grounded text blocks, processing stops with an error before writing output. This includes empty or unparseable model responses and blank pages, so an empty grounded result cannot silently produce an image-only PDF. The error lists the original source page numbers. Ranges that select no valid pages fail before OCR rendering or inference. For models that return only plain text or Markdown, use hybrid mode: omit `--grounded` in the CLI, select **Hybrid** in the web UI, or send `engine=hybrid` to `/process`.

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 📁 Project Structure

```
local-llm-pdf-ocr/
├── src/pdf_ocr/
│   ├── cli.py                 # CLI entry point (`local-llm-pdf-ocr`)
│   ├── server.py              # FastAPI web server (`local-llm-pdf-ocr-server`, requires [web] extra)
│   ├── pipeline.py            # OCRPipeline orchestration seam (hybrid + grounded + text-only)
│   ├── output.py              # Output-format dispatch (pdf / html / md / txt)
│   ├── core/
│   │   ├── aligner.py         # HybridAligner: Surya detect + Needleman-Wunsch DP
│   │   ├── ocr.py             # OCRProcessor: OpenAI-compat LLM client + crop OCR
│   │   ├── pdf.py             # PDFHandler: PDF/image I/O + sandwich-PDF embedding
│   │   ├── html.py            # HTMLHandler: invisible-text overlay writer
│   │   └── grounded.py        # Grounded backends (PromptedGroundedOCR, …) + parsers
│   ├── static/                # Web UI (HTML, CSS, JS, logo, bundled Google Sans) shipped in the wheel
│   └── utils/                 # Crop / preprocess / image helpers
├── promo/                     # Remotion promo video (isolated Node subproject)
├── tests/                     # 455 fast + 29 Surya-integration tests
├── examples/                  # Sample PDFs + UI screenshots
└── pyproject.toml             # PEP 621 metadata, build backend, console scripts
```

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🛠️ Tech Stack

- **Backend** — FastAPI (async web framework) + WebSocket progress
- **Frontend** — Vanilla JS + CSS variables (no build step)
- **PDF Processing** — PyMuPDF (Fitz)
- **Layout Detection** — Surya OCR (detection-only mode)
- **AI Integration** — OpenAI client (compatible with any local LLM server)
- **CLI UI** — Rich (terminal formatting)
- **Promo** — [Remotion](https://remotion.dev) (see [`promo/`](./promo))

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 📊 Benchmark

Hybrid path, each model with its own profile, scored by [`scripts/confidence_eval.py`](scripts/confidence_eval.py) against the references in `tests/fixtures/` (December 2026). All but the digital reference were checked against their source pages. A document's score is the mean of text accuracy (1 - CER), bag-of-words F1 and the pass rate of its content checks; 1.0 is a perfect read. Punctuation is ignored when comparing text.

| Model | Score | Digital | Form | Handwritten | Dense notebook | Lecture notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightOnOCR-3-4B** (default) | **0.905** | 0.999 | 0.900 | 0.935 | 0.842 | 0.848 |
| olmOCR-2-7B | 0.900 | 0.970 | 0.928 | 0.922 | 0.811 | 0.868 |
| GLM-OCR | 0.884 | 0.971 | 0.919 | 0.860 | 0.853 | 0.818 |
| PaddleOCR-VL-1.8 | 0.875 | 0.982 | 0.913 | 0.869 | 0.766 | 0.842 |
| OXR | 0.855 | 0.971 | 0.824 | 0.841 | 0.805 | 0.833 |
| OCRmyPDF (Tesseract), for comparison | 0.485 | 0.910 | 0.547 | 0.189 | 0.349 | 0.429 |

Differences under about 0.01 are within run-to-run noise: the models sample, and Surya's boxes shift with the page image size. The remaining gaps on handwriting are the models' own misreads. The handwriting references are small (the one-page `handwritten.pdf` has 15 blocks), so treat per-document differences there as indicative.

Reproduce a row with a running server:

```bash
uv run scripts/confidence_eval.py --path hybrid --hybrid-model lightonai/LightOnOCR-3-4B
```

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## ⚡ Performance

Timing depends on the model, page density and server capacity. LightOnOCR-3 reads each page and may make additional region calls for dense text or diagrams. Start with `--concurrency 1` on a server with one inference slot, and increase it only when the endpoint can process requests in parallel. The [current validation report](evals/dense-notebook-2026-10-24.md) records actual runs and their limits.

The table below retains historical measurements with OlmOCR-2-7B on a single GPU and Surya already loaded. Its per-box strategy describes that earlier model profile.

| Phase | Time / page | Notes |
|---|---|---|
| Rasterize PDF → image | ~0.3 s | Linear in pages |
| Surya batch detection | ~0.5 s | Amortized across all pages in one call |
| **LLM full-page OCR** *(sparse pages)* | **~2–4 s** | Dominant sparse-page cost in that run |
| **Per-box OCR** *(dense pages, auto-mode)* | **~0.2–0.4 s × box count** | Historical 150-box run: ~30 s at concurrency 5 |
| Per-box refine (sparse pages, if needed) | ~0.5–1 s × empty boxes | Typically 0–2 s; blank-crop check skips most empties; `--no-refine` to disable |
| PDF assembly | ~0.2 s | Linear in pages |
| Cold-start Surya load | +5–10 s (once) | Hybrid and native LightOn grounding load a detector; other grounded profiles can skip it |

On the three example PDFs (hybrid path, `allenai/olmocr-2-7b`, warm): digital ≈ 14 s, hybrid ≈ 5 s, handwritten ≈ 4 s.

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🧪 Testing

```bash
uv run pytest -m "not live_llm"               # offline suite, including Surya integration
uv run pytest -m "not slow and not live_llm"  # fast tier
uv run pytest tests/test_aligner.py -v
```

Confidence evaluation (needs a live LLM endpoint):

```bash
uv run scripts/confidence_eval.py --path both \
    --grounded-model lightonai/LightOnOCR-3-4B \
    --hybrid-model lightonai/LightOnOCR-3-4B \
    --baseline-dir .cache/lightonocr-3-baselines
```

Scores either path against the fixtures in `tests/fixtures/ground_truth_*.json`, decomposed by axis: geometry (block recall/precision/hmean via optimal Hungarian matching), text (per-match CER + assignment-free bag-of-words F1), structure (split/merge-tolerant pseudo-character coverage), and per-document content checks. Runs append to `evals/history.csv` and compare compatible per-document baselines where available; missing baselines do not imply a regression pass. Failed content checks and missing pages return nonzero. The [latest live validation](evals/dense-notebook-2026-10-24.md) records the actual LightOnOCR-3 results and their limitations. The existing olmOCR controls are incompatible with this model; select a separate `--baseline-dir` for a content-check run without that cross-model comparison.

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request — see the [issues](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues) for ideas, or open a new one to discuss.

**License**: [MIT](LICENSE)

<div align="center"><sub>Built for people who'd rather their documents never touched a cloud.</sub></div>
