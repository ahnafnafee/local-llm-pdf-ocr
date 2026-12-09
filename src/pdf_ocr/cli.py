#!/usr/bin/env python3
"""
Local LLM PDF OCR - Command Line Interface.

Process PDF documents through a local LLM vision model to create searchable PDFs.
"""

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

from pdf_ocr.core.profiles import profile_names

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


def _positive(cast):
    """argparse type: a number of type ``cast`` that is greater than zero."""
    def parse(raw: str):
        try:
            value = cast(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected a {cast.__name__}, got {raw!r}")
        if not 0 < value < float("inf"):  # rejects NaN and inf too
            raise argparse.ArgumentTypeError(f"must be a finite number greater than 0, got {raw!r}")
        return value
    parse.__name__ = cast.__name__
    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OCR with Local LLM - turn scanned PDFs or raw images into searchable PDFs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s serve                          # Open the web dashboard (--port, --host, --no-open)
  %(prog)s input.pdf output_ocr.pdf
  %(prog)s scan.png                       # Image input - auto-generates scan_ocr.pdf
  %(prog)s pages.tiff                     # Multi-frame TIFF - one output page per frame
  %(prog)s input.pdf                      # Auto-generates input_ocr.pdf
  %(prog)s input.pdf --format html        # Auto-generates input_ocr.html
  %(prog)s input.pdf out.md               # Markdown output (extension wins)
  %(prog)s input.pdf output.pdf --verbose
  %(prog)s input.pdf output.pdf --pages 1-3,5
  %(prog)s input.pdf output.pdf --dpi 300 --api-base http://localhost:8000/v1 --model vision-model
        """,
    )
    parser.add_argument(
        "input_pdf",  # kwarg name kept for internal stability; accepts PDFs *and* images.
        metavar="input",
        help="Path to a PDF or image file (JPEG/PNG/TIFF/BMP/WebP/AVIF). "
             "Multi-frame TIFFs expand to multiple output pages.",
    )
    parser.add_argument(
        "output_pdf", nargs="?",
        metavar="output",
        help="Path to output file. Format is inferred from the extension "
             "(.pdf, .html / .htm, .md / .markdown, or .txt). Defaults to "
             "<input_stem>_ocr.<format-suffix>; the format defaults to "
             "pdf unless --format / --text-only is given.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose debug logging")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress all output except errors")
    parser.add_argument("--dpi", type=int, default=200, help="DPI for image rendering (default: 200)")
    parser.add_argument("--pages", help="Page range to process, e.g., '1-3,5' (default: all)")
    parser.add_argument(
        "--model-profile", default=None,
        choices=("auto", *profile_names()),
        help="Model prompt/output conventions; auto detects known model IDs. "
             "Use an explicit profile for server aliases (or set LLM_MODEL_PROFILE).",
    )
    parser.add_argument(
        "--concurrency", type=int, default=2,
        help="Parallel in-flight LLM requests (default: 2). This never "
             "loads extra model copies — queuing servers "
             "hold excess requests at zero VRAM cost, "
             "while parallel-slot servers (vLLM, num_parallel>1) spend "
             "KV-cache VRAM per active request, so the default stays "
             "conservative. Raise to 4-5 for per-box dense pages when "
             "your server has headroom; set 1 to strictly serialize.",
    )
    parser.add_argument(
        "--no-refine", dest="refine", action="store_false",
        help="Skip per-box crop re-OCR for low-confidence boxes (faster, less accurate on complex layouts)",
    )
    parser.add_argument(
        "--max-image-dim", type=_positive(int), default=None,
        help="Longest-edge px cap for page images sent to the LLM. Default: the model "
             "profile's size (1024; 2048 for LightOnOCR-3), reduced to fit the context "
             "window the server advertises. Set ~640 for small VLMs like GLM-OCR:1.1B.",
    )
    parser.add_argument(
        "--dense-threshold", type=int, default=60,
        help="In --dense-mode auto, pages with more than this many detected boxes "
             "use per-box OCR instead of full-page (default: 60). Per-box is more "
             "accurate on dense handwritten content where the LLM otherwise loops "
             "or hallucinates.",
    )
    parser.add_argument(
        "--dense-mode", choices=("auto", "always", "never"), default="auto",
        help="auto (default): per-box OCR for pages above --dense-threshold, "
             "plus an automatic per-box retry for pages whose line-to-box "
             "alignment matched too few boxes (forms are the typical case). "
             "always: per-box for every page (slow but most accurate). "
             "never: original full-page OCR everywhere, no retry.",
    )
    parser.add_argument(
        "--preprocess", choices=("auto", "always", "never"), default="auto",
        help="Photo rectification before OCR (hybrid path). auto "
             "(default): pages with a confidently-detected tilted page "
             "outline are perspective-corrected and illumination-"
             "flattened for recognition, with all coordinates mapped "
             "back onto the original photo for output; flat scans pass "
             "through untouched. always: rectify whenever a page "
             "outline is found. never: disable.",
    )
    parser.add_argument(
        "--min-box-confidence", dest="min_box_confidence",
        type=float, default=None, metavar="FLOAT",
        help="Drop detected layout boxes below this confidence before "
             "alignment and per-box OCR (hybrid path only; default: keep "
             "all). Surya's confidence is normalized per page — the "
             "strongest box on each page scores 1.0 — so e.g. 0.2 drops "
             "boxes weaker than 20%% of that page's best box. Cuts junk "
             "detections (specks, texture) that mislead the line-to-box "
             "alignment and burn LLM calls in dense mode.",
    )
    parser.add_argument(
        "--grounded", action="store_true",
        help="Use a bbox-native VLM (Qwen2.5-VL / Qwen3-VL / etc.) that returns text WITH "
             "bounding boxes in one call. Skips Surya + DP + refine. Requires --model to be "
             "a vision LLM that supports grounded output.",
    )
    parser.add_argument(
        "--format", dest="format", choices=("pdf", "html", "md", "txt"),
        help="Output format. Used when no explicit `output` path is given "
             "(picks the auto-name's extension) AND when the explicit "
             "`output` extension is unrecognized. If both --format and an "
             "explicit `output` with a recognized extension are given, "
             "the extension wins. Default: pdf (txt when --text-only).",
    )
    parser.add_argument(
        "--text-only", dest="text_only", action="store_true",
        help="Fast path: OCR each page's full text and write it as plain "
             "text, skipping layout detection, line-to-box alignment, and "
             "crop re-OCR. No searchable-PDF positioning — just the "
             "extracted text. Much faster (no Surya model load) and "
             "naturally parallel: raise --concurrency for more in-flight "
             "pages. Output defaults to <input_stem>_ocr.txt.",
    )
    parser.add_argument(
        "--html-mode", dest="html_mode",
        choices=("letter-spacing", "full-height", "scaled"), default="scaled",
        help="Span sizing strategy for HTML output (ignored for pdf/md). "
             "scaled (default): font fits the box server-side, then a "
             "page-load script measures each span in its rendered font "
             "and stretches it to the exact box width via CSS scaleX "
             "(without JavaScript the server-side fit still applies). "
             "letter-spacing: font "
             "sized to bbox height, chars stretched to fill bbox width "
             "via letter-spacing (negative spacing can make characters "
             "overlap and become hard to read). full-height: font = "
             "bbox height with natural monospace width, may overflow the "
             "bbox right edge.",
    )
    parser.add_argument(
        "--html-inline-images", dest="html_inline_images",
        action="store_true",
        help="Embed page images as base64 data: URLs inside the HTML "
             "(produces a single self-contained file, +~35% size). "
             "Default behaviour writes external images: a relative "
             "reference to the input file for single-frame "
             "browser-native images (JPEG/PNG/WebP/AVIF/GIF), or "
             "sidecar JPEGs named <stem>_p<N>.jpg next to the output "
             "HTML for PDFs and multi-frame inputs.",
    )
    parser.add_argument(
        "--html-invert-dark", dest="html_invert_dark",
        action="store_true",
        help="Invert page images in dark mode (HTML output only). "
             "Adds CSS ``filter: invert() hue-rotate(180deg)`` that "
             "activates when the OS / browser is in dark colour scheme, "
             "so scanned white-background documents appear dark. "
             "Without this flag the page image is shown as-is in all "
             "colour schemes.",
    )
    parser.add_argument(
        "--html-hover-text", dest="html_hover_text",
        action="store_true",
        help="Reveal the invisible OCR text on hover/focus (HTML output "
             "only): hovering a region shows its bound text white on a "
             "dark backdrop, for inspecting what the OCR layer contains. "
             "Selection and search behave the same with or without the "
             "flag.",
    )
    for flag, cast, default, what in (
        ("--page-timeout", float, 240, "Seconds allowed per full-page LLM call (grounded: per page, including recovery)"),
        ("--page-max-tokens", int, 6144, "Output token cap per full-page LLM call"),
        ("--crop-timeout", float, 60, "Seconds allowed per crop/region LLM call"),
        ("--crop-max-tokens", int, 256, "Output token cap per crop/region LLM call"),
    ):
        parser.add_argument(
            flag, type=_positive(cast), default=None, metavar=cast.__name__.upper(),
            help=f"{what} (default: {default}). Raise the timeouts on slow GPUs.",
        )
    parser.add_argument("--api-base", help="OpenAI-compatible API base URL (or set LLM_API_BASE)")
    parser.add_argument("--model", help="Vision model ID served by the endpoint (or set LLM_MODEL)")
    parser.add_argument(
        "--no-verify-model", dest="verify_model", action="store_false",
        help="Skip checking whether the endpoint advertises --model. "
             "Use this for servers without /models or with incomplete model catalogs. "
             "The check does not require model weights to be loaded in memory.",
    )
    parser.set_defaults(refine=True, verify_model=True)
    return parser


def format_duration(seconds: float) -> str:
    """Human-readable elapsed time: ``12.3s`` under a minute, ``1m 23s`` over."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s"


def configure_logging(verbose: bool, quiet: bool) -> None:
    if quiet:
        level = logging.ERROR
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.WARNING
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stderr)


def resolve_output_path(
    input_pdf: str,
    output_pdf: str | None,
    fmt: str | None = None,
) -> str:
    """Pick the output path.

    - If `output_pdf` is given, use it verbatim. The format is inferred
      from its extension downstream (`.pdf` / `.html` / `.md` / `.txt`);
      `fmt` is ignored, so the explicit path always wins.
    - Otherwise auto-generate `<input_stem>_ocr.<suffix>` using `fmt`'s
      suffix (default: `.pdf`).
    """
    if output_pdf:
        return output_pdf
    # Lazy import to keep cli.py's --help fast.
    from pdf_ocr.output import suffix_for_format
    suffix = suffix_for_format(fmt) if fmt else ".pdf"
    p = Path(input_pdf)
    return str(p.parent / f"{p.stem}_ocr{suffix}")


async def run(args: argparse.Namespace, console: Console) -> None:
    # Lazy imports: heavy modules load AFTER argparse so --help stays fast.
    os.environ.setdefault("TQDM_DISABLE", "1")
    from pdf_ocr import (
        HybridAligner, OCRPipeline, OCRProcessor, PDFHandler,
        PromptedGroundedOCR,
    )

    from pdf_ocr.output import resolve_output_writer

    # Text-only mode dumps plain text — default the auto-name to .txt
    # unless the user picked an explicit format or output path.
    fmt = args.format
    if args.text_only and fmt is None:
        fmt = "txt"
    output_path = resolve_output_path(args.input_pdf, args.output_pdf, fmt)
    output_writer = resolve_output_writer(
        output_path,
        html_mode=args.html_mode,
        html_inline_images=args.html_inline_images,
        html_invert_dark=args.html_invert_dark,
        html_hover_text=args.html_hover_text,
    )

    is_grounded = args.grounded and not args.text_only
    if is_grounded:
        backend = PromptedGroundedOCR(
            api_base=args.api_base, model=args.model,
            max_image_dim=args.max_image_dim, dpi=args.dpi,
            concurrency=args.concurrency,
            **({"profile": args.model_profile} if args.model_profile else {}),
            **({"timeout_s": args.page_timeout} if args.page_timeout else {}),
            **({"max_tokens": args.page_max_tokens} if args.page_max_tokens else {}),
        )
    else:
        backend = OCRProcessor(api_base=args.api_base, model=args.model,
                               page_timeout_s=args.page_timeout, page_max_tokens=args.page_max_tokens,
                               crop_timeout_s=args.crop_timeout, crop_max_tokens=args.crop_max_tokens,
                               **({"profile": args.model_profile} if args.model_profile else {}))

    try:
        # Validate configuration and model availability before loading Surya.
        if args.verify_model:
            await backend.ensure_model_available()
        args.max_image_dim = await backend.fit_image_dim(args.max_image_dim)
        pipeline = OCRPipeline(
            aligner=HybridAligner() if not (args.text_only or is_grounded) else None,
            ocr_processor=None if is_grounded else backend,
            grounded_backend=backend if is_grounded else None,
            pdf_handler=PDFHandler(),
            output_writer=output_writer,
        )
        await _run_pipeline(args, console, pipeline, output_path)
    finally:
        await backend.aclose()


async def _run_pipeline(args, console, pipeline, output_path) -> None:
    console.print(f"[bold cyan]Processing '{args.input_pdf}'...[/bold cyan]")

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )

    start = time.perf_counter()
    with progress:
        tasks: dict[str, int] = {}

        async def on_progress(stage: str, current: int, total: int, message: str) -> None:
            if stage not in tasks:
                tasks[stage] = progress.add_task(f"[cyan]{message}", total=total)
            progress.update(tasks[stage], total=total, completed=current, description=f"[cyan]{message}")

        await pipeline.run(
            args.input_pdf, output_path,
            dpi=args.dpi, pages=args.pages,
            concurrency=args.concurrency,
            refine=args.refine,
            max_image_dim=args.max_image_dim,
            dense_threshold=args.dense_threshold,
            dense_mode=args.dense_mode,
            preprocess=args.preprocess,
            min_box_confidence=args.min_box_confidence,
            text_only=args.text_only,
            progress=on_progress,
        )

    elapsed = time.perf_counter() - start
    console.print(
        f"[bold green]Done! Saved to '{output_path}' "
        f"in {format_duration(elapsed)}[/bold green]"
    )


def _serve(argv: list[str]) -> None:
    try:
        from pdf_ocr.server import main as serve
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] in {"fastapi", "uvicorn", "starlette", "multipart", "python_multipart"}:
            Console(stderr=True).print(
                "The dashboard needs the web extra. Reinstall with the one-line installer, "
                "or run: uv tool install 'local-llm-pdf-ocr[web]'", markup=False)
            sys.exit(1)
        raise
    serve(argv, prog="local-llm-pdf-ocr serve", open_browser=True)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    # `serve` opens the dashboard; a file that happens to be named "serve" is still OCR input.
    if argv[:1] == ["serve"] and not Path("serve").exists():
        _serve(argv[1:])
        return
    args = build_parser().parse_args(argv)
    configure_logging(args.verbose, args.quiet)
    console = Console(quiet=args.quiet)
    try:
        asyncio.run(run(args, console))
    except Exception as exc:
        Console(stderr=True).print(f"Error: {exc}", markup=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
