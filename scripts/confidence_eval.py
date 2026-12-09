#!/usr/bin/env python3
"""
Confidence evaluation: run each pipeline path against the example PDFs and
score the output against the ground-truth fixtures.

Usage:
    uv run scripts/confidence_eval.py                            # both paths
    uv run scripts/confidence_eval.py --path grounded            # just grounded
    uv run scripts/confidence_eval.py --path hybrid              # just hybrid
    uv run scripts/confidence_eval.py --hybrid-model your-served-model

Requires a configured OpenAI-compatible endpoint serving the target vision model.
Prints a per-document summary and flags the worst unmatched GT blocks.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console safety

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from pdf_ocr import (  # noqa: E402
    HybridAligner,
    OCRPipeline,
    OCRProcessor,
    PDFHandler,
    PromptedGroundedOCR,
)
from pdf_ocr.evaluation import (  # noqa: E402
    PageAwareBlocks,
    compute_report,
    load_doc_checks,
    load_ground_truth,
    run_doc_checks,
)
from pdf_ocr.core.profiles import resolve_profile  # noqa: E402
from pdf_ocr.inference import DEFAULT_MODEL, DEFAULT_GROUNDED_MODEL  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
EXAMPLES = ROOT / "examples"
CHECKS_DIR = ROOT / "evals" / "checks"
BASELINES_DIR = ROOT / "evals" / "baselines"
HISTORY_CSV = ROOT / "evals" / "history.csv"

# A metric may drop this much below its committed baseline before the
# run is declared a regression. Baselines move only via
# --update-baselines, reviewed like code.
#
# Geometry and checks are deterministic (Surya detection + fixed rules),
# so they get the tight bound. The text axes ride on LLM sampling, which
# wobbles a few hundredths between identical runs on large handwriting
# documents (measured: +/-0.03 on the 477-block notebook with an
# unchanged pipeline) — their tolerance sits just above that noise
# floor so the gate flags drift, not dice rolls.
REGRESSION_TOLERANCE = 0.02
_AXIS_TOLERANCE = {
    "text_sim": 0.04,
    "avg_cer": 0.04,
    "bow_f1": 0.04,
}
_LOWER_IS_BETTER = {"avg_cer"}

JOBS = [
    ("digital.pdf", "ground_truth_digital.json"),
    ("hybrid.pdf", "ground_truth_hybrid.json"),
    ("handwritten.pdf", "ground_truth_handwritten.json"),
    # These began as OCR output; version 2 transcriptions were audited
    # against source pixels. The original layout geometry is retained.
    ("dense.pdf", "ground_truth_dense.json"),
    ("notes.pdf", "ground_truth_notes.json"),
]


# ---------------------------------------------------------------------------


async def run_grounded(pdf: Path, api_base: str, model: str, max_dim: int,
                       concurrency: int = 1):
    backend = PromptedGroundedOCR(
        api_base=api_base,
        model=model,
        max_image_dim=max_dim,
        concurrency=concurrency,
    )
    # Use ocr_document directly — no need to write an output PDF for scoring.
    try:
        response = await backend.ocr_document(str(pdf))
    finally:
        await backend.aclose()
    selected = response.page_indices
    if selected is None:
        selected = list(range(len(response.page_sizes)))
    recognized = {b.page_index for b in response.blocks if b.text.strip()}
    missing = [i + 1 for i in selected if i not in recognized]
    if missing:
        errors = getattr(response, "page_errors", {})
        details = "; ".join(f"page {p}: {errors[p - 1]}" for p in missing if p - 1 in errors)
        raise RuntimeError(f"Grounded OCR returned no text on source page(s) {missing}. {details}")
    return PageAwareBlocks(
        [(b.bbox, b.text) for b in response.blocks],
        page_indices=[b.page_index for b in response.blocks],
    )


async def run_hybrid(pdf: Path, api_base: str, model: str, max_dim: int,
                     concurrency: int = 1, page_timeout: float | None = None,
                     dense_mode: str = "auto"):
    # Run pipeline to a throwaway file; we only need pages_structured data.
    # Smuggle the alignment result out via a custom output_writer.
    captured: dict = {}

    def capture_writer(_in, _out, pages_data, _dpi):
        captured["pages_data"] = pages_data

    processor = OCRProcessor(api_base=api_base, model=model, page_timeout_s=page_timeout)
    try:
        pipe = OCRPipeline(
            aligner=HybridAligner(
                cache_dir=os.environ.get("SURYA_DETECTION_CACHE"),
                detect_url=os.environ.get("SURYA_DETECT_URL"),
                api_key=os.environ.get("SURYA_API_KEY") or os.environ.get("LLM_API_KEY"),
            ), ocr_processor=processor,
            pdf_handler=PDFHandler(), output_writer=capture_writer,
        )
        await pipe.run(
            str(pdf), str(pdf.with_suffix(".scoring.pdf")),
            max_image_dim=max_dim, concurrency=concurrency, refine=True,
            dense_mode=dense_mode,
        )
    finally:
        await processor.aclose()
    blocks = []
    page_indices = []
    for page_num, page_blocks in sorted(captured.get("pages_data", {}).items()):
        for bbox, text in page_blocks:
            if text.strip():
                blocks.append((bbox, text))
                page_indices.append(page_num)
    return PageAwareBlocks(blocks, page_indices=page_indices)


# ---------------------------------------------------------------------------


def render_report(console: Console, reports: list):
    table = Table(title="Confidence evaluation", show_lines=True)
    table.add_column("document")
    table.add_column("path")
    table.add_column("GT", justify="right")
    table.add_column("Pipe", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("R@0.5", justify="right")
    table.add_column("Hmean", justify="right")
    table.add_column("IoU", justify="right")
    table.add_column("Sim", justify="right")
    table.add_column("CER", justify="right")
    table.add_column("BoW F1", justify="right")
    table.add_column("ChrR/P", justify="right")
    table.add_column("Checks", justify="right")

    for path, report, checks in reports:
        table.add_row(
            report.document,
            path,
            str(report.gt_count),
            str(report.pipeline_count),
            f"{report.block_recall:.2f}",
            f"{report.recall_at(0.5):.2f}",
            f"{report.hmean:.2f}",
            f"{report.avg_iou:.2f}",
            f"{report.avg_text_similarity:.2f}",
            f"{report.avg_cer:.2f}",
            f"{report.bow_f1:.2f}",
            f"{report.char_recall:.2f}/{report.char_precision:.2f}",
            "-" if checks is None else f"{checks[0]}/{checks[1]}",
        )
    console.print(table)

    # Unmatched-blocks detail. Misses are marked by a missing pipeline
    # pairing — their `iou` field is a best-available diagnostic that can
    # legitimately exceed the threshold under optimal matching.
    for path, report, checks in reports:
        unmatched = [m for m in report.matches if m.pipeline_text is None]
        if unmatched:
            console.print(
                f"\n[yellow]Unmatched GT blocks in {report.document} ({path}):[/]"
            )
            for m in unmatched[:6]:
                snippet = m.gt_text[:80].replace("\n", " ")
                console.print(f"  - {snippet!r}  (best_iou={m.iou:.2f})")
            if len(unmatched) > 6:
                console.print(f"  ... and {len(unmatched) - 6} more.")
        if checks is not None and checks[2]:
            console.print(
                f"[yellow]Failed checks in {report.document} ({path}):[/]"
            )
            for why in checks[2]:
                console.print(f"  - {why}")


# --- baseline ratchet + history --------------------------------------------


def _metrics_row(report, checks) -> dict[str, float]:
    row = report.to_metrics_dict()
    if checks is not None and checks[1] > 0:
        row["checks_pass_rate"] = round(checks[0] / checks[1], 4)
    return row


def _baseline_path(document: str, path_label: str) -> Path:
    stem = Path(document).stem
    return BASELINES_DIR / f"{stem}__{path_label}.json"


def evaluation_context(document, fixture, checks, *, model, max_dim=1024,
                       iou_threshold=0.3, matching="hungarian") -> dict:
    """Identify the inputs and scoring semantics that make scores comparable."""
    def digest(path):
        path = Path(path)
        if not path.exists():
            return None
        data = (path.read_text(encoding="utf-8").encode("utf-8")
                if path.suffix in {".json", ".jsonl"} else path.read_bytes())
        return hashlib.sha256(data).hexdigest()
    return {
        "protocol": "page-aware-v2", "document_sha256": digest(document),
        "fixture_sha256": digest(fixture), "checks_sha256": digest(checks),
        "model": model, "max_image_dim": max_dim,
        "iou_threshold": iou_threshold, "matching": matching,
    }


def compare_to_baseline(document: str, path_label: str, metrics: dict, *,
                        context: dict | None = None) -> list[str]:
    """Return regression descriptions vs the committed baseline, if any."""
    bp = _baseline_path(document, path_label)
    if not bp.exists():
        return []
    baseline = json.loads(bp.read_text(encoding="utf-8"))
    if "context" not in baseline or "metrics" not in baseline:
        return [f"{document}/{path_label}: baseline lacks reference/scoring provenance; "
                "replay a saved control against the current references before comparing scores"]
    def same(key):
        mine, theirs = (context or {}).get(key), baseline["context"].get(key)
        if key == "model" and mine and theirs:
            mine, theirs = mine.lower(), theirs.lower()
            # Servers publish one checkpoint as "org/name" or "name"; two
            # different publishers' names stay distinct.
            if ("/" in mine) != ("/" in theirs):
                return mine.rsplit("/", 1)[-1] == theirs.rsplit("/", 1)[-1]
        return mine == theirs
    changed = sorted(k for k in set(context or {}) | set(baseline["context"]) if not same(k))
    if changed:
        return [f"{document}/{path_label}: incompatible baseline context ({', '.join(changed)})"]
    regressions = []
    for key, base_val in baseline["metrics"].items():
        if key not in metrics:
            continue
        cur = metrics[key]
        tol = _AXIS_TOLERANCE.get(key, REGRESSION_TOLERANCE)
        if key in _LOWER_IS_BETTER:
            if cur > base_val + tol:
                regressions.append(
                    f"{document}/{path_label}: {key} {cur:.3f} worse than "
                    f"baseline {base_val:.3f} (+{cur - base_val:.3f})"
                )
        elif cur < base_val - tol:
            regressions.append(
                f"{document}/{path_label}: {key} {cur:.3f} below "
                f"baseline {base_val:.3f} (-{base_val - cur:.3f})"
            )
    return regressions


def write_baseline(document: str, path_label: str, metrics: dict, *,
                   context: dict, provenance: dict | None = None) -> Path:
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    bp = _baseline_path(document, path_label)
    bp.write_text(json.dumps({"context": context, "metrics": metrics,
                              "provenance": provenance or {"kind": "live"}}, indent=2) + "\n",
                  encoding="utf-8")
    return bp


_HISTORY_KEYS = ("timestamp", "document", "path", "model", "max_image_dim")


def append_history(rows: list[dict]) -> None:
    """Append rows; widen the header (keeping old rows) when new columns appear."""
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(_HISTORY_KEYS) + sorted(
        {k for r in rows for k in r if k not in _HISTORY_KEYS}
    )
    old_rows: list[dict] = []
    if HISTORY_CSV.exists():
        with open(HISTORY_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            if set(fieldnames) <= set(old_fields):
                fieldnames, old_rows = old_fields, None
            else:
                old_rows = list(reader)
                fieldnames = old_fields + [k for k in fieldnames if k not in old_fields]
    with open(HISTORY_CSV, "a" if old_rows is None else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if old_rows is not None:
            writer.writeheader()
            writer.writerows(old_rows)
        writer.writerows(rows)


# ---------------------------------------------------------------------------


async def main() -> int:
    global BASELINES_DIR, HISTORY_CSV
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=["both", "grounded", "hybrid"], default="both")
    parser.add_argument("--api-base", default=None,
                        help="API base URL; defaults to LLM_API_BASE or http://localhost:1234/v1")
    parser.add_argument("--grounded-model", default=DEFAULT_GROUNDED_MODEL)
    parser.add_argument("--hybrid-model", default=DEFAULT_MODEL)
    parser.add_argument("--max-image-dim", type=int, default=None,
                        help="Page-image cap; default: each model profile's size, as the pipeline uses.")
    parser.add_argument("--baseline-dir", type=Path,
                        help="Separate baseline directory for a different model/configuration. "
                             "Missing baselines run content checks without a regression comparison.")
    parser.add_argument("--save-outputs", type=Path,
                        help="Write each document's OCR blocks here as JSON, for offline rescoring.")
    parser.add_argument("--dense-mode", choices=("auto", "always", "never"), default="auto",
                        help="Hybrid region-OCR policy (default auto).")
    parser.add_argument("--history", type=Path,
                        help="Append run rows here instead of evals/history.csv.")
    parser.add_argument("--page-timeout", type=float, default=None,
                        help="Hybrid full-page deadline in seconds (default: the processor's).")
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument(
        "--matching", choices=["hungarian", "greedy"], default="hungarian",
        help="Box-assignment strategy. hungarian (default): globally "
             "optimal one-to-one matching. greedy: legacy order-dependent "
             "matching, for comparison against historical reports.",
    )
    parser.add_argument(
        "--concurrency", type=int, default=1,
        help="Parallel LLM requests per document (crop calls dominate "
             "per-box pages; local servers queue excess requests).",
    )
    parser.add_argument(
        "--update-baselines", action="store_true",
        help="Write this run's per-axis metrics to evals/baselines/ as the "
             "new regression floor. Commit the result — baselines move "
             "only through reviewed updates.",
    )
    args = parser.parse_args()
    if args.baseline_dir is not None:
        BASELINES_DIR = args.baseline_dir.resolve()
    if args.history is not None:
        HISTORY_CSV = args.history.resolve()

    console = Console()
    reports = []
    contexts = {}
    failures: list[str] = []

    def doc_checks(pdf_name: str, out) -> tuple[int, int, list[str]] | None:
        rules_path = CHECKS_DIR / f"{Path(pdf_name).stem}.jsonl"
        if not rules_path.exists():
            return None
        text = "\n".join(t for _b, t in out if t.strip())
        return run_doc_checks(text, load_doc_checks(rules_path))

    def add_report(mode, report, out):
        if args.save_outputs is not None:
            args.save_outputs.mkdir(parents=True, exist_ok=True)
            (args.save_outputs / f"{Path(report.document).stem}__{mode}.json").write_text(json.dumps({
                "document": report.document, "blocks": [[list(b), t] for b, t in out],
                "page_indices": getattr(out, "page_indices", None),
            }, ensure_ascii=False), encoding="utf-8")
        checks = doc_checks(report.document, out)
        reports.append((mode, report, checks))
        if checks and checks[0] != checks[1]:
            failures.extend(f"{report.document}/{mode}: content check failed: {reason}"
                            for reason in checks[2])

    dims = {mode: args.max_image_dim or resolve_profile(getattr(args, f"{mode}_model")).max_image_dim
            for mode in ("hybrid", "grounded")}
    for pdf_name, fixture_name in JOBS:
        pdf = EXAMPLES / pdf_name
        fixture = FIXTURES / fixture_name
        for mode in ("hybrid", "grounded"):
            contexts[(pdf_name, mode)] = evaluation_context(
                pdf, fixture, CHECKS_DIR / f"{Path(pdf_name).stem}.jsonl",
                model=getattr(args, f"{mode}_model"), max_dim=dims[mode],
                iou_threshold=args.iou_threshold, matching=args.matching,
            )
        gt, (fw, fh) = load_ground_truth(fixture)
        console.print(f"\n[bold]>> {pdf_name}[/]  (GT: {len(gt)} blocks, {fw}x{fh})")

        if args.path in ("both", "grounded"):
            console.print("   [cyan]grounded[/]...")
            try:
                out = await run_grounded(pdf, args.api_base, args.grounded_model,
                                         dims["grounded"], args.concurrency)
                if not out:
                    failures.append(f"{pdf_name}/grounded: OCR returned no text blocks")
                report = compute_report(pdf_name, gt, out, iou_threshold=args.iou_threshold,
                                        matching=args.matching,
                                        pipeline_page_indices=getattr(out, "page_indices", None))
                add_report("grounded", report, out)
                console.print(f"   {report.summary_line()}")
            except Exception as e:
                failures.append(f"{pdf_name}/grounded: {type(e).__name__}: {e}")
                console.print(f"   [red]grounded failed: {type(e).__name__}: {e}[/]")

        if args.path in ("both", "hybrid"):
            console.print("   [cyan]hybrid[/]...")
            try:
                out = await run_hybrid(pdf, args.api_base, args.hybrid_model,
                                       dims["hybrid"], args.concurrency, args.page_timeout,
                                       args.dense_mode)
                if not out:
                    failures.append(f"{pdf_name}/hybrid: OCR returned no text blocks")
                report = compute_report(pdf_name, gt, out, iou_threshold=args.iou_threshold,
                                        matching=args.matching,
                                        pipeline_page_indices=getattr(out, "page_indices", None))
                add_report("hybrid", report, out)
                console.print(f"   {report.summary_line()}")
            except Exception as e:
                failures.append(f"{pdf_name}/hybrid: {type(e).__name__}: {e}")
                console.print(f"   [red]hybrid failed: {type(e).__name__}: {e}[/]")

    # Baseline ratchet + run history.
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    history_rows = []
    all_regressions: list[str] = []
    for path_label, report, checks in reports:
        metrics = _metrics_row(report, checks)
        context = contexts[(report.document, path_label)]
        history_rows.append(
            {"timestamp": timestamp, "document": report.document, "path": path_label,
             "model": context["model"], "max_image_dim": context["max_image_dim"], **metrics}
        )
        if args.update_baselines and not failures:
            bp = write_baseline(report.document, path_label, metrics,
                                context=contexts[(report.document, path_label)])
            display_path = bp.relative_to(ROOT) if bp.is_relative_to(ROOT) else bp
            console.print(f"[green]baseline written:[/] {display_path}")
        elif not args.update_baselines:
            if not _baseline_path(report.document, path_label).exists():
                console.print(f"[yellow]{report.document}/{path_label}: no baseline; "
                              "content checks only, regression comparison not run.[/]")
            all_regressions.extend(
                compare_to_baseline(report.document, path_label, metrics,
                                     context=contexts[(report.document, path_label)])
            )
    if history_rows:
        append_history(history_rows)
    # Rendered after history so a display failure cannot discard the run.
    console.print()
    render_report(console, reports)

    if failures:
        console.print("\n[red bold]OCR FAILURES:[/]")
        for failure in failures:
            console.print(f"  - {failure}", markup=False)
        if args.update_baselines:
            console.print("Baselines were not updated because OCR failed.")

    if all_regressions:
        console.print("\n[red bold]REGRESSIONS vs selected baselines:[/]")
        for r in all_regressions:
            console.print(f"  [red]- {r}[/]")
    return 1 if failures or all_regressions else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
