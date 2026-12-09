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
[![100% Local](https://img.shields.io/badge/AI-100%25_local-E0A43C?style=flat-square&logo=ollama&logoColor=white)](docs/user-guide.md#configuration)
[![Stars](https://img.shields.io/github/stars/ahnafnafee/local-llm-pdf-ocr?style=flat-square&color=E0A43C)](https://github.com/ahnafnafee/local-llm-pdf-ocr/stargazers)
[![Issues](https://img.shields.io/github/issues/ahnafnafee/local-llm-pdf-ocr?style=flat-square)](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues)

**[Features](#-features) · [Quick Start](#-quick-start) · [User Guide](docs/user-guide.md) · [Architecture](docs/user-guide.md#️-architecture) · [Benchmark](#-benchmark) · [Performance](docs/user-guide.md#-performance)**

</div>

> **Local LLM PDF OCR** uses vision models such as `olmOCR`, `Qwen3-VL`, or `GLM-OCR` to transcribe documents and add a selectable text layer to the original page images. Choose a server that exposes an OpenAI-compatible vision API, then use the **web UI** or **CLI**. Python applications can inject their own inference client.

<br/>

<details>
<summary><b>📑 Table of Contents</b></summary>

- [✨ Features](#-features)
- [🖥️ The Interface](#️-the-interface)
- [🚀 Quick Start](#-quick-start)
- [📊 Benchmark](#-benchmark)
- [📚 Documentation](#-documentation)
- [🤝 Contributing](#-contributing)

</details>

---

## ✨ Features

- **🧠 AI-Powered Vision** — Advanced VLMs transcribe text with high accuracy, even on complex layouts or noisy scans.
- **🎛️ Fully Configurable — CLI *and* Web** — Pick the **engine** and the **model** (listed from your server), save several **servers** with their API keys, and tune every advanced knob. The web UI exposes the same options as the CLI ([#21](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues/21)).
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

The web UI keeps the common path short: lay your files on the glass, pick an engine, a server and a model, and run. The **full CLI option surface** is one click away under **Advanced options**. Light and dark themes follow your system, and a toggle switches them.

<div align="center">
<img src="./examples/screenshots/web_ui_light.png" width="49%" alt="Web UI in the light theme, ready for files" />
<img src="./examples/screenshots/web_ui_dark.png" width="49%" alt="Web UI in the dark theme with three files selected" />
<br/><br/>
<em>More screens (the server manager, live progress, results and Advanced options) are in the <a href="docs/user-guide.md#web-ui-screens">user guide</a>.</em>
</div>

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🚀 Quick Start

You need a vision model served through an OpenAI-compatible API, such as [Ollama](https://docs.ollama.com/api/openai-compatibility), [vLLM](https://docs.vllm.ai/en/latest/serving/online_serving/) or [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). By default the tool uses `http://localhost:1234/v1` and `lightonai/LightOnOCR-3-4B`.

Install the `local-llm-pdf-ocr` CLI as a [`uv`](https://github.com/astral-sh/uv) tool. The installer adds uv when it is missing, and the CLI includes the web dashboard:

```bash
# macOS / Linux
curl -fsSL https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.sh | sh
```

```powershell
# Windows PowerShell
irm https://github.com/ahnafnafee/local-llm-pdf-ocr/releases/latest/download/install.ps1 | iex
```

Then, in a new terminal, use the CLI either way:

```bash
local-llm-pdf-ocr serve      # open the web dashboard in your browser
local-llm-pdf-ocr scan.pdf   # or OCR a file directly: writes the searchable scan_ocr.pdf
```

`serve` starts the dashboard on `http://localhost:8000` and opens it once it is ready; `--port`, `--host` and `--no-open` change that. The CLI runs on Linux, macOS and Windows, and CI checks it on all three.

To use another server or model, add it in the web UI's server manager, set it in `.env`, or pass `--api-base` and `--model`. See [configuration](docs/user-guide.md#configuration), [installation from source](docs/user-guide.md#installation) and the [full CLI reference](docs/user-guide.md#2--command-line-interface-cli).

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

## 📚 Documentation

- **[User guide](docs/user-guide.md)**: configuration, model profiles, the web UI and CLI in full, pipeline paths, architecture, performance and testing
- **[Inference configuration](docs/inference.md)**: server requirements, generation limits, grounded recovery and extension points
- **[Model comparison](evals/model-comparison-2026-10.md)** and **[LightOnOCR-3 validation](evals/lighton-layout-2026-10-24.md)**: measured results behind the defaults

<div align="right"><sub><a href="#top">↑ back to top</a></sub></div>

---

## 🤝 Contributing

Contributions are welcome. See the [issues](https://github.com/ahnafnafee/local-llm-pdf-ocr/issues) for ideas, or open one to discuss a change before a pull request.

**License**: [MIT](LICENSE)

<div align="center"><sub>Built for people who'd rather their documents never touched a cloud.</sub></div>
