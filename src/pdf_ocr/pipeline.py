"""
OCRPipeline - Shared orchestration for CLI and web entry points.

Pipeline phases:
    1. convert: rasterize the PDF to base64 images            (PDFHandler)
    2. detect:  batch-detect layout boxes                     (aligner)
    3. ocr:     LLM OCR + DP line-to-box alignment, per page  (OCRProcessor + aligner)
    4. refine:  per-box crop re-OCR for low-confidence boxes  (OCRProcessor, optional)
    5. embed:   emit the output file                          (output_writer)

Components are injected so extensions can swap any phase:
    - aligner: `get_detected_boxes_batch(list[bytes]) -> list[list[BBox]]`
      and `align_text(structured, llm_text) -> list[(BBox, str)]`
    - ocr_processor: async `perform_ocr(image_base64) -> list[str]` and
      `perform_ocr_on_crop(image_base64) -> str`
    - pdf_handler: `convert_to_images(path, dpi, max_image_dim, *, pages=None)`
      returns `dict[source_page_index, b64]`
    - output_writer: callable(input_path, output_path, pages_data, dpi) -> None
      (defaults to `pdf_handler.embed_structured_text`)

Progress reporting via optional async callback:
    async def progress(stage: str, current: int, total: int, message: str) -> None
    stages: "convert" | "detect" | "ocr" | "refine" | "embed"
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Awaitable, Callable, Optional

from pdf_ocr.core.geometry import ANGLE_FLATTEN_DEG
from pdf_ocr.core.grounded import GroundedOCRBackend
from pdf_ocr.inference import IncompleteCompletionError
from pdf_ocr.utils.blank import drop_non_text, is_no_text_remark, page_is_blank
from pdf_ocr.utils.image import crop_for_ocr
from pdf_ocr.utils.pages import parse_page_range  # re-export for existing callers


def _blank_source_loader(pdf_handler, input_path, p_num, dpi, max_image_dim):
    render = getattr(pdf_handler, "render_page_source", None)
    if render is None:
        return None
    return lambda: render(input_path, p_num, dpi, max_image_dim=max(2048, max_image_dim))

# DP-confidence retry (dense_mode="auto" only): even one skipped visual
# line can shift every later field in a single column. Column layouts often
# merge wrapped text, so retain their page context unless most bindings fail.
# The floor keeps near-trivial pages
# (title page with three boxes) on the cheap path, where a low rate is
# noise rather than evidence of misbinding.
_DP_RETRY_MIN_BOXES = 8
_DP_RETRY_MATCH_RATE = 0.5

# Per-box overlap dedup thresholds: two boxes are "the same region" when
# their intersection covers at least _OVERLAP_DUP_MIN_RATIO of the
# smaller box. The char floor keeps tiny strings ("£ p" column headers,
# enumeration marks) out of containment checks — they coincidentally
# appear inside almost any row's text.
_OVERLAP_DUP_MIN_RATIO = 0.3
_OVERLAP_DUP_MIN_CHARS = 8

# Neighbour masking applies only on pages that look like dense machine
# print. There it is both needed and safe: tightly stacked small print
# stays readable in a crop's padding margin, so the VLM transcribes the
# neighbouring lines into the wrong box — and printed glyphs sit fully
# inside their detected boxes, so erasing the neighbours' regions
# can't touch the target's ink. On handwriting both properties flip:
# strokes routinely wander outside their detected box (masking a
# neighbour's region amputates parts of the target's own ink), and a
# clipped sliver of a handwritten neighbour is illegible anyway, so
# there is no duplication to prevent. Dense print is recognized by its
# detector signature — many short lines (median box height under ~1.3%
# of the page, roughly 11pt body text on A4) that are almost all
# straight. Handwriting pages measure taller and tilt a noticeable
# fraction of their lines.
_MASK_PAGE_MAX_MEDIAN_HEIGHT = 0.013
_MASK_PAGE_MAX_TILT_FRAC = 0.05

ProgressCallback = Callable[[str, int, int, str], Awaitable[None]]
OutputWriter = Callable[[str, str, dict, int], None]


class OCRPipeline:
    def __init__(
        self,
        aligner=None,
        ocr_processor=None,
        pdf_handler=None,
        output_writer: Optional[OutputWriter] = None,
        grounded_backend: Optional[GroundedOCRBackend] = None,
    ):
        """
        When `grounded_backend` is provided, `run()` skips Surya detection,
        LLM OCR, DP alignment, and the refine stage — the backend returns
        `(bbox, text)` pairs directly. `aligner` and `ocr_processor` are
        only required for the hybrid (default) path.
        """
        self.aligner = aligner
        self.ocr_processor = ocr_processor
        self.pdf_handler = pdf_handler
        self.grounded_backend = grounded_backend
        if pdf_handler is None:
            raise ValueError("pdf_handler is required (used for output writing)")
        self.output_writer = output_writer or pdf_handler.embed_structured_text

    async def run(
        self,
        input_path: str,
        output_path: str,
        *,
        dpi: int = 200,
        pages: Optional[str] = None,
        concurrency: int = 1,
        refine: bool = True,
        max_image_dim: int | None = None,
        dense_threshold: int = 60,
        dense_mode: str = "auto",
        preprocess: str = "auto",
        min_box_confidence: Optional[float] = None,
        text_only: bool = False,
        progress: Optional[ProgressCallback] = None,
    ) -> dict[int, list[str]]:
        """
        Execute the full pipeline and return raw LLM text per processed page.

        If a `grounded_backend` is configured, runs the grounded path:
            backend.ocr_document(pdf) → embed (bbox, text) tuples directly.
            `concurrency`/`refine`/`max_image_dim` are ignored; `dpi` is
            still forwarded to `output_writer` (used by the default
            `PDFHandler.embed_structured_text` to rasterize the page
            background at the requested resolution).
        Otherwise runs the hybrid path (Surya + LLM + DP + optional refine).

        Args:
            refine: when True (default), re-OCR sizeable boxes that the DP
                aligner could not populate, by cropping them and sending
                each crop to the LLM. Covers table/multi-column/figure
                cases where line-to-box DP leaves gaps.
            max_image_dim: longest-edge cap (px) for page images sent to the
                LLM. Drop to ~640 for small local VLMs (e.g. GLM-OCR:1.1B)
                that crash on larger inputs.
            dense_threshold: in `dense_mode="auto"`, pages with more than
                this many detected Surya boxes use per-box OCR instead of
                full-page OCR. Full-page OCR fails on dense handwritten
                pages because the LLM hallucinates / loops; per-box bypasses
                the issue at the cost of N more LLM calls per page.
            dense_mode: ``"auto"`` (default) picks per-box OCR when a page
                exceeds ``dense_threshold`` boxes; ``"always"`` forces
                per-box for every page; ``"never"`` keeps the original
                full-page path even on dense content.
            min_box_confidence: when set, detected boxes below this
                confidence are dropped before alignment, dense-mode
                counting, and per-box OCR (hybrid path only; default
                off). Surya's confidence is normalized per page — the
                strongest box on each page scores 1.0 — so the cut is
                relative to each page's best box, not absolute. Boxes
                without a confidence (plain lists, custom aligners) are
                always kept.
            text_only: fast path — OCR each page's full text and dump it,
                skipping layout detection, DP alignment, and crop re-OCR
                (and Surya entirely; no `aligner` needed). Trades the
                searchable-PDF positioning for raw extracted text at a
                fraction of the wall-clock and setup cost. `dense_*`,
                `refine`, `preprocess`, and `min_box_confidence` are
                ignored; `concurrency` still bounds in-flight page calls.
        """
        if max_image_dim is None:
            max_image_dim = getattr(getattr(self.ocr_processor, "profile", None), "max_image_dim", 1024)
        if text_only:
            return await self._run_text_only(
                input_path, output_path,
                dpi=dpi, pages=pages, concurrency=concurrency,
                max_image_dim=max_image_dim, progress=progress,
            )
        if dense_mode not in ("auto", "always", "never"):
            raise ValueError(
                f"dense_mode must be one of 'auto', 'always', 'never'; got {dense_mode!r}"
            )
        if preprocess not in ("auto", "always", "never"):
            raise ValueError(
                f"preprocess must be one of 'auto', 'always', 'never'; got {preprocess!r}"
            )

        if self.grounded_backend is not None:
            return await self._run_grounded(
                input_path, output_path, dpi=dpi, pages=pages, progress=progress,
            )

        if self.aligner is None or self.ocr_processor is None:
            raise ValueError(
                "Hybrid pipeline requires both `aligner` and `ocr_processor`. "
                "Pass a `grounded_backend=...` instead to use the grounded path."
            )

        native_layout = bool(getattr(self.ocr_processor, "native_layout", False))
        profile = getattr(self.ocr_processor, "profile", None)
        source_dim = getattr(profile, "source_image_dim", None) if native_layout else None
        source_dpi = getattr(profile, "source_dpi", None) if native_layout else None
        await _notify(progress, "convert", 0, 1, "Converting PDF to images...")
        images_dict = await asyncio.to_thread(
            self.pdf_handler.convert_to_images, input_path, dpi, max_image_dim,
            **({"pages": pages} if pages else {}),
            **({"lossless": True} if native_layout else {}),
        )
        page_nums = sorted(images_dict.keys())
        total_pages = len(page_nums)

        # Photo preprocessing: pages with a confidently-detected tilted
        # page outline are perspective-rectified (and illumination-
        # flattened) for DETECTION and OCR only. Their boxes are mapped
        # back through the inverse homography before output, so the
        # writers — which always rasterize the original input — overlay
        # the photo the user actually has. Flat scans find no page quad
        # and pass through untouched.
        rect_maps: dict = {}
        if preprocess != "never":
            from pdf_ocr.utils.preprocess import rectify_page_images

            images_dict, rect_maps = await asyncio.to_thread(
                rectify_page_images, images_dict, page_nums, preprocess,
            )
            if rect_maps:
                await _notify(
                    progress, "convert", 1, 1,
                    f"Rectified {len(rect_maps)} photographed page(s).",
                )
        await _notify(progress, "convert", 1, 1, f"Converted {total_pages} pages.")

        # --- Phase 1: batch layout detection ---
        await _notify(progress, "detect", 0, 1, f"Detecting layout for {len(page_nums)} pages...")
        image_bytes = [base64.b64decode(images_dict[p]) for p in page_nums]
        batch_boxes = await asyncio.to_thread(
            self.aligner.get_detected_boxes_batch, image_bytes
        )
        pages_structured: dict[int, list] = {
            p: [(box, "") for box in batch_boxes[i]] for i, p in enumerate(page_nums)
        }
        await _notify(progress, "detect", 1, 1, "Layout detection complete.")

        # Optional pre-alignment confidence cut: junk detections (specks,
        # texture) inflate the DP's box set and burn per-box LLM calls in
        # dense mode. Applied before the dense decision so box counts
        # reflect what will actually be OCR'd.
        if min_box_confidence is not None:
            for p_num in page_nums:
                kept = []
                dropped = 0
                for box, txt in pages_structured[p_num]:
                    conf = getattr(box, "confidence", None)
                    if conf is not None and conf < min_box_confidence:
                        dropped += 1
                    else:
                        kept.append((box, txt))
                if dropped:
                    logging.info(
                        "Dropped %d of %d detected box(es) below confidence "
                        "%.2f on page %d.",
                        dropped, dropped + len(kept),
                        min_box_confidence, p_num + 1,
                    )
                pages_structured[p_num] = kept

        # Recognizers invent text or commentary for an empty page, so pages
        # without character-sized marks never reach the model.
        blank_pages: set[int] = set()
        for i, p_num in enumerate(page_nums):
            load_source = (None if p_num in rect_maps else
                           _blank_source_loader(self.pdf_handler, input_path, p_num, dpi, max_image_dim))
            if await asyncio.to_thread(page_is_blank, images_dict[p_num], batch_boxes[i],
                                       load_source=load_source):
                blank_pages.add(p_num)
                pages_structured[p_num] = []
                logging.warning("No text was found on page %d; skipped.", p_num + 1)

        # Decide per-box vs full-page OCR per page. Per-box is more
        # accurate on dense content but costs N times the LLM calls.
        # Sparse pages can still be promoted later by the DP-confidence
        # retry inside process_page.
        per_box_pages: set[int] = set()
        for p_num in page_nums:
            n_boxes = len(pages_structured[p_num])
            if dense_mode == "always" or (
                dense_mode == "auto" and not native_layout and n_boxes > dense_threshold
            ):
                per_box_pages.add(p_num)

        # Pages whose crops mask out the other detected boxes (dense
        # print only — see _MASK_PAGE_* above).
        mask_pages: set[int] = {
            p for p in page_nums
            if _page_is_dense_print([b for b, _ in pages_structured[p]])
        }

        # --- Phase 2: concurrent OCR (per-page strategy) ---
        pages_text: dict[int, list[str]] = {}
        semaphore = asyncio.Semaphore(max(1, concurrency))
        total = len(page_nums)
        crop_images = {}

        async def crop_page_image(p_num):
            render = getattr(self.pdf_handler, "render_page_for_crops", None)
            if render is None or p_num in rect_maps:
                # Rectified boxes belong to the rectified frame. Keep that
                # image unless the renderer can apply its exact homography.
                return images_dict[p_num]
            if p_num not in crop_images:
                crop_images[p_num] = await asyncio.to_thread(render, input_path, p_num, dpi)
            return crop_images[p_num]

        async def process_regions(p_num, page_lines=None):
            per_box_pages.add(p_num)  # refinement must not OCR these twice
            structured = pages_structured[p_num]
            aligned = await self._ocr_per_box(
                await crop_page_image(p_num), structured, semaphore,
                mask_neighbors=p_num in mask_pages,
            )
            if page_lines:
                aligned = _restore_page_context(aligned, page_lines)
            return p_num, [t for _, t in aligned if t], aligned

        async def process_page(p_num: int):
            if p_num in blank_pages:
                return p_num, [], []
            if p_num in per_box_pages:
                # _ocr_per_box manages its own concurrency by acquiring
                # `semaphore` once per box. Wrapping the call in another
                # `async with semaphore:` here would deadlock when
                # concurrency=1 (outer holder waits for inner acquire).
                return await process_regions(p_num)
            try:
                async with semaphore:
                    recognize = (self.ocr_processor.perform_ocr_with_layout if native_layout
                                 else self.ocr_processor.perform_ocr)
                    native_options = {}
                    if native_layout:
                        native_options = {"detected_boxes": [b for b, _ in pages_structured[p_num]],
                                          "max_image_dim": max_image_dim}
                        native_options["layout_detector"] = self.aligner.get_detected_boxes_batch
                        renderer = getattr(self.pdf_handler, "render_page_source", None)
                        if renderer is not None and p_num not in rect_maps and source_dim:
                            native_options["source_loader"] = lambda: renderer(
                                input_path, p_num, max(dpi, source_dpi or dpi), max_image_dim=source_dim)
                    llm_lines = await recognize(images_dict[p_num], **native_options)
            except IncompleteCompletionError:
                if dense_mode != "auto":
                    raise
                logging.warning(
                    "Page %d exceeded the page transcription token limit; retrying per-box.",
                    p_num + 1,
                )
                return await process_regions(p_num)
            native_blocks = getattr(llm_lines, "grounded_blocks", None)
            if native_blocks is None and not pages_structured[p_num]:
                llm_lines = drop_non_text(llm_lines)
            if not llm_lines:
                # A native reader already rechecked its detected lines.
                return p_num, llm_lines, [] if native_blocks is not None else pages_structured[p_num]
            if native_blocks is not None:
                # Native geometry keeps page context and bypasses length-only
                # DP guesses. Do not reread its words as isolated line images.
                from pdf_ocr.core.native_layout import anchor_native_blocks

                aligned = anchor_native_blocks(native_blocks, [b for b, _ in pages_structured[p_num]])
                per_box_pages.add(p_num)  # complete page: no crop refinement
                return p_num, llm_lines, aligned
            if (dense_mode == "auto" and pages_structured[p_num]
                    and getattr(llm_lines, "requires_region_ocr", False)):
                logging.info("Page %d contains a table or diagram; transcribing regions.", p_num + 1)
                return await process_regions(p_num, llm_lines)
            aligned = await asyncio.to_thread(
                self.aligner.align_text, pages_structured[p_num], llm_lines
            )
            # Any skipped line/box leaves subsequent positions ambiguous:
            # character-count costs cannot tell a label from its value.
            # Re-read regions rather than trusting a mostly complete mapping.
            # Pages with only a handful of boxes skip the retry: the DP is rarely
            # the bottleneck there and the redo would mostly re-OCR
            # decorations.
            n_boxes = len(pages_structured[p_num])
            match_count = getattr(aligned, "match_count", None)
            if (
                dense_mode == "auto"
                and match_count is not None
                and n_boxes >= _DP_RETRY_MIN_BOXES
                and (
                    match_count < _DP_RETRY_MATCH_RATE * n_boxes
                    or (not getattr(aligned, "multi_column", False)
                        and (match_count < n_boxes or getattr(aligned, "unmatched_line_count", 0)))
                )
            ):
                logging.warning(
                    "DP alignment left gaps on page %d (%d/%d boxes matched, "
                    "%d unmatched lines); transcribing regions.",
                    p_num + 1, match_count, n_boxes, getattr(aligned, "unmatched_line_count", 0),
                )
                return await process_regions(p_num, llm_lines)
            return p_num, llm_lines, aligned

        completed = 0
        ocr_label = (
            "OCR" if not per_box_pages
            else f"OCR ({len(per_box_pages)} dense / "
                 f"{total - len(per_box_pages)} sparse)"
        )
        await _notify(progress, "ocr", 0, total, f"{ocr_label} (0/{total})...")
        tasks = [asyncio.create_task(process_page(p)) for p in page_nums]
        try:
            for coro in asyncio.as_completed(tasks):
                p_num, llm_lines, aligned = await coro
                pages_text[p_num] = llm_lines
                pages_structured[p_num] = aligned
                completed += 1
                await _notify(
                    progress, "ocr", completed, total, f"{ocr_label} ({completed}/{total})"
                )
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        # --- Phase 3: per-box crop re-OCR for low-confidence boxes ---
        # Skip refine for pages that already went through per-box OCR —
        # every box on those pages was already individually OCR'd.
        if refine:
            sparse_structured = {
                p: pages_structured[p] for p in page_nums if p not in per_box_pages
            }
            if sparse_structured:
                refine_images = dict(images_dict)
                for p_num, blocks in sparse_structured.items():
                    if any(not t.strip() and _is_refinable(b) for b, t in blocks):
                        refine_images[p_num] = await crop_page_image(p_num)
                await self._refine_uncertain(
                    sparse_structured, refine_images, semaphore, progress,
                    mask_pages=mask_pages,
                )

        # --- Phase 4: write output ---
        await _notify(progress, "embed", 0, 1, "Writing output...")
        if rect_maps:
            from pdf_ocr.utils.preprocess import map_structured_to_original

            pages_structured = await asyncio.to_thread(
                map_structured_to_original, pages_structured, rect_maps,
            )
        await asyncio.to_thread(
            self.output_writer, input_path, output_path, pages_structured, dpi
        )
        await _notify(progress, "embed", 1, 1, "Done.")
        return pages_text

    async def _run_text_only(
        self,
        input_path: str,
        output_path: str,
        *,
        dpi: int,
        pages: Optional[str],
        concurrency: int,
        max_image_dim: int,
        progress: Optional[ProgressCallback],
    ) -> dict[int, list[str]]:
        """
        Text-only fast path: full-page OCR every page, dump the text.

        No Surya, no DP alignment, no crop re-OCR — just one LLM call per
        page, all in flight up to ``concurrency``. Each page's bound box
        is the full-page sentinel so non-text writers (if one is wired up
        anyway) treat it as a single fallback block; the text writer
        ignores boxes entirely. Returns raw LLM text per page like the
        other paths.
        """
        if self.ocr_processor is None:
            raise ValueError("text_only mode requires an `ocr_processor`.")

        await _notify(progress, "convert", 0, 1, "Converting PDF to images...")
        images_dict = await asyncio.to_thread(
            self.pdf_handler.convert_to_images, input_path, dpi, max_image_dim,
            **({"pages": pages} if pages else {}),
        )
        page_nums = sorted(images_dict.keys())
        await _notify(progress, "convert", 1, 1, f"Converted {len(page_nums)} pages.")

        semaphore = asyncio.Semaphore(max(1, concurrency))
        total = len(page_nums)
        pages_text: dict[int, list[str]] = {}

        async def ocr_page(p_num: int):
            load_source = _blank_source_loader(self.pdf_handler, input_path, p_num, dpi, max_image_dim)
            async with semaphore:
                if await asyncio.to_thread(page_is_blank, images_dict[p_num], load_source=load_source):
                    logging.warning("No text was found on page %d; skipped.", p_num + 1)
                    return p_num, []
                lines = await self.ocr_processor.perform_ocr(images_dict[p_num])
            return p_num, [] if is_no_text_remark(lines) else lines

        completed = 0
        await _notify(progress, "ocr", 0, total, f"OCR text-only (0/{total})...")
        for coro in asyncio.as_completed([ocr_page(p) for p in page_nums]):
            p_num, lines = await coro
            pages_text[p_num] = lines
            completed += 1
            await _notify(
                progress, "ocr", completed, total,
                f"OCR text-only ({completed}/{total})",
            )

        await _notify(progress, "embed", 0, 1, "Writing output...")
        pages_structured = {
            p: [([0.0, 0.0, 1.0, 1.0], "\n".join(pages_text[p]))]
            for p in page_nums
        }
        await asyncio.to_thread(
            self.output_writer, input_path, output_path, pages_structured, dpi
        )
        await _notify(progress, "embed", 1, 1, "Done.")
        return pages_text

    async def _run_grounded(
        self,
        input_path: str,
        output_path: str,
        *,
        dpi: int,
        pages: Optional[str],
        progress: Optional[ProgressCallback],
    ) -> dict[int, list[str]]:
        """
        Grounded path: the backend returns (bbox, text) pairs directly.
        No Surya, no DP, no refine — the model already knows where the text is.

        Emits the `"ocr"` progress stage (not a separate `"grounded"` stage)
        so downstream progress adapters — e.g. `server._STAGE_WEIGHTS` —
        map cleanly without a dedicated weight entry. The backend is
        responsible for per-page tick emission; we forward the callback
        directly so the user sees granular progress instead of a 0 → 100
        jump during multi-page grounded runs.

        Reject empty pages before calling any output writer: otherwise a
        non-grounding model can produce an image-only PDF that looks successful.
        """
        response = await self.grounded_backend.ocr_document(
            input_path, progress=progress, **({"pages": pages} if pages else {}),
        )

        pages_data: dict[int, list] = defaultdict(list)
        pages_text: dict[int, list[str]] = defaultdict(list)
        for block in response.blocks:
            if not block.text.strip():
                continue
            pages_data[block.page_index].append((block.bbox, block.text))
            pages_text[block.page_index].append(block.text)

        # Sparse selections retain source indices, including selected pages
        # with no blocks. Older backends report contiguous page_sizes only.
        expected_pages = (
            response.page_indices if response.page_indices is not None
            else range(len(response.page_sizes))
        )
        # Pages the backend judged text-free (blank, picture-only) are not
        # failures; the writers keep them as image-only pages.
        blank = set(getattr(response, "blank_pages", None) or ())
        missing = [p for p in expected_pages if not pages_data.get(p) and p not in blank]
        empty_pages = [str(p + 1) for p in missing]
        if empty_pages or not (pages_data or blank):
            location = f"page(s) {', '.join(empty_pages)}" if empty_pages else "the document"
            errors = getattr(response, "page_errors", {})
            details = "; ".join(f"page {p + 1}: {errors[p]}" for p in missing if p in errors)
            detail_text = f"{details}. " if details else ""
            raise RuntimeError(
                f"Grounded OCR returned no text blocks for {location}. "
                f"{detail_text}"
                "No output was written. Grounded mode requires a model that "
                "returns text with bounding boxes in its configured format; the model may not "
                "support grounding, or the page may be blank. Use a "
                "grounding-capable model or switch to hybrid mode "
                "(omit --grounded in the CLI, select Hybrid in the web UI, "
                "or set engine=hybrid in /process)."
            )

        await _notify(progress, "embed", 0, 1, "Writing output...")
        await asyncio.to_thread(
            self.output_writer, input_path, output_path, dict(pages_data), dpi
        )
        await _notify(progress, "embed", 1, 1, "Done.")
        return dict(pages_text)

    async def _ocr_per_box(
        self,
        image_b64: str,
        structured: list[tuple[list[float], str]],
        semaphore: asyncio.Semaphore,
        *,
        mask_neighbors: bool = False,
    ) -> list[tuple[list[float], str]]:
        """
        OCR every detected box on a page individually.

        Used in dense-mode for pages where full-page OCR is unreliable
        (the LLM loops, hallucinates, or just gets confused by the volume
        of content). Each box becomes a small focused crop the model can
        transcribe accurately.

        Two filters apply *before* the LLM call:
          - :func:`_is_refinable` rejects thin rules / tiny decorations
            (same guard the refine stage uses — Surya emits boxes for
            section dividers etc. on dense handwritten pages, and
            sending those to the LLM produces hallucinated text).
          - :func:`crop_for_ocr` decodes the page once, crops the padded
            region, runs a stddev-based blank check on the *same* padded
            crop, and returns ``None`` for near-uniform regions. With
            ``mask_neighbors`` (dense-print pages only) each crop also
            paints the page's other boxes paper-white first.

        One filter applies *after* all calls return:
          - :func:`_drop_overlap_duplicates` clears text duplicated
            across spatially-overlapping boxes. Surya sometimes emits
            both a paragraph/row box and its constituent line/cell boxes
            for the same region; transcribing each independently puts
            the same content in the text layer twice at the same
            location, which extraction interleaves into muddle.

        Returns ``[(bbox, text), ...]`` in the same order as ``structured``.
        Boxes that come back blank, filtered, or deduplicated get an
        empty string.
        """
        boxes_only = [bbox for bbox, _ in structured] if mask_neighbors else None

        async def ocr_one(idx: int, bbox: list[float]):
            async with semaphore:
                if not _is_refinable(bbox):
                    return idx, ""
                # On dense-print pages (`mask_neighbors`), the other
                # boxes are painted out of the crop: stacked print stays
                # readable in the padding margin, and the VLM would
                # transcribe the neighbouring lines too.
                neighbors = (
                    _maskable_neighbors(idx, boxes_only)
                    if boxes_only is not None else None
                )
                text = await self._ocr_region(image_b64, bbox, neighbors)
                return idx, text

        tasks = [
            asyncio.create_task(ocr_one(i, bbox))
            for i, (bbox, _) in enumerate(structured)
        ]
        results: dict[int, str] = {}
        try:
            for fut in asyncio.as_completed(tasks):
                idx, text = await fut
                results[idx] = text.strip()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        out = [(bbox, results.get(i, "")) for i, (bbox, _) in enumerate(structured)]
        await self._trim_confirmed_bleed(image_b64, out, semaphore)
        cleared = _drop_overlap_duplicates(out)
        if cleared:
            logging.info(
                "Cleared %d per-box OCR result(s) whose text was duplicated "
                "by an overlapping box.", cleared,
            )
        return out

    async def _trim_confirmed_bleed(
        self, image_b64: str, out: list[tuple[list[float], str]], semaphore: asyncio.Semaphore,
    ) -> int:
        """Apply each bleed candidate only when a re-read of that box, with
        the suspected neighbor painted out, still reads the kept words but
        no longer the shared ones. Anything less is inconclusive and keeps
        the original text. Mutates ``out``; returns the number of boxes trimmed."""
        candidates = {}
        for cand in _neighbor_bleed_candidates(out):
            candidates.setdefault(cand[0], cand)  # one confirmation per box

        async def confirm(idx, kept, other, shared, at_end):
            box = out[idx][0]
            # Tilted-quad crops are rectified without masks, so their re-read proves nothing.
            if getattr(box, "quad", None) is not None and abs(getattr(box, "angle", 0.0)) >= ANGLE_FLATTEN_DEG:
                return idx, kept, False
            # Bleed can only come from a neighbor inside the padded crop; one
            # outside it neither bled nor changes the masked re-read.
            pad = getattr(getattr(getattr(self, "ocr_processor", None), "profile", None), "crop_padding", 0.005)
            nb = out[other][0]
            if (nb[0] >= box[2] + pad or nb[2] <= box[0] - pad
                    or nb[1] >= box[3] + pad or nb[3] <= box[1] - pad):
                return idx, kept, False
            async with semaphore:
                reread = await self._ocr_region(image_b64, box, [nb])
            norm = [n for _, n in _bleed_words(reread)[1]]
            kept_norm = [n for _, n in _bleed_words(kept)[1]]
            # Any shared word the kept text does not explain, or an empty or
            # unrelated re-read, leaves ownership ambiguous.
            residue = any(w in norm for w in shared if w not in kept_norm)
            agrees = bool(norm) and 2 * sum(w in norm for w in kept_norm) >= len(kept_norm)
            return idx, kept, agrees and not residue

        trimmed = 0
        for idx, kept, confirmed in await asyncio.gather(*(confirm(*c) for c in candidates.values())):
            if confirmed:
                out[idx] = (out[idx][0], kept)
                trimmed += 1
        return trimmed

    async def _refine_uncertain(
        self,
        pages_structured: dict[int, list],
        images_dict: dict[int, str],
        semaphore: asyncio.Semaphore,
        progress: Optional[ProgressCallback],
        *,
        mask_pages: frozenset[int] | set[int] = frozenset(),
    ) -> None:
        """
        Re-OCR boxes the DP aligner couldn't populate.

        A box is flagged for refinement when:
          - Its aligned text is empty, AND
          - It is large enough to plausibly contain readable text
            (filters out thin rule lines, tiny decorative boxes).

        The crop+LLM call is done concurrently under the same semaphore as
        the page-level OCR.
        """
        targets: list[tuple[int, int, list[float]]] = []
        for p_num, aligned in pages_structured.items():
            for idx, (bbox, text) in enumerate(aligned):
                if not text.strip() and _is_refinable(bbox):
                    targets.append((p_num, idx, bbox))

        if not targets:
            return

        total = len(targets)
        await _notify(progress, "refine", 0, total, f"Refining {total} uncertain boxes...")

        async def refine_one(p_num: int, idx: int, bbox: list[float]):
            async with semaphore:
                # crop_for_ocr decodes once and runs the blank check on
                # the same padded crop the LLM would receive — returns
                # None for near-uniform regions (notebook background,
                # margins) so we skip the LLM call without polluting
                # the text layer with the model's pangram fallback.
                # On dense-print pages the other boxes are painted out
                # of the crop so the re-OCR can't transcribe a
                # neighbouring line and duplicate text the DP already
                # bound elsewhere.
                neighbors = None
                if p_num in mask_pages:
                    page_boxes = [b for b, _ in pages_structured[p_num]]
                    neighbors = _maskable_neighbors(idx, page_boxes)
                text = await self._ocr_region(images_dict[p_num], bbox, neighbors)
                return p_num, idx, text

        completed = 0
        refined_indices: dict[int, set[int]] = defaultdict(set)
        for coro in asyncio.as_completed(
            [refine_one(p, i, b) for p, i, b in targets]
        ):
            p_num, idx, text = await coro
            bbox_cur, _ = pages_structured[p_num][idx]
            pages_structured[p_num][idx] = (bbox_cur, text.strip())
            refined_indices[p_num].add(idx)
            completed += 1
            await _notify(
                progress, "refine", completed, total,
                f"Refining boxes ({completed}/{total})",
            )

        # Post-refine dedup: refine sometimes produces text already present
        # in a vertically-nearby matched box, e.g. when Surya emits two
        # overlapping bboxes for the same content, or when the DP misaligned
        # a line via skip_line attachment and refine then re-OCR'd the
        # original location. Without dedup the OCR text layer ends up with
        # the same line twice, which surfaces as duplicated lines on
        # copy-paste from the output PDF.
        for p_num, idxs in refined_indices.items():
            _drop_refined_duplicates(pages_structured[p_num], idxs)

    async def _ocr_region(self, page_image, bbox, mask_boxes=None):
        # Native-region support lets a recognizer choose an alternate view
        # without changing the transport or requiring it of injected processors.
        region_ocr = getattr(self.ocr_processor, "perform_ocr_on_region", None)
        if region_ocr is not None:
            return await region_ocr(page_image, bbox, mask_boxes=mask_boxes)
        image = await asyncio.to_thread(
            crop_for_ocr, page_image, bbox, mask_boxes=mask_boxes,
            canvas_size=getattr(self.ocr_processor, "crop_canvas_size", None),
        )
        return await self.ocr_processor.perform_ocr_on_crop(image) if image is not None else ""


# --- helpers ----------------------------------------------------------------


def _restore_page_context(regions, page_lines, *, min_score: float = 0.88, margin: float = 0.08):
    """Recover context only when a region identifies a unique page-text span.

    Crop recognition anchors the location; length-only DP never supplies it.
    Small spelling differences can then use the complete page's context. Keep
    the crop when multiple page spans are plausible, or when their agreement
    is weak. Never populate a blank region from page text alone.
    """
    normalize = lambda value: "".join(c for c in value.casefold() if c.isalnum())
    page_text = " ".join(page_lines)
    words = list(re.finditer(r"\w+", page_text))
    result = []
    for bbox, crop in regions:
        normalized = normalize(crop)
        # Short labels and numbers have too little evidence to correct safely.
        if len(normalized) < 6:
            result.append((bbox, crop))
            continue
        count = len(re.findall(r"\w+", crop))
        ranked = []
        for start in range(len(words)):
            for length in range(max(1, count - 1), count + 2):
                end = start + length
                if end > len(words):
                    break
                text = page_text[words[start].start():words[end - 1].end()]
                candidate = normalize(text)
                if (abs(len(candidate) - len(normalized)) > max(2, len(normalized) * 0.15)
                        or re.findall(r"\d+", text) != re.findall(r"\d+", crop)):
                    continue
                score = SequenceMatcher(None, normalized, candidate, autojunk=False).ratio()
                ranked.append((score, text, start, end, candidate))
        ranked.sort(reverse=True)
        if ranked:
            score, text, start, end, candidate = ranked[0]
            # Overlapping windows are alternative boundaries of the same
            # anchor. A different nearby field must be a clearly worse match.
            competing = [r[0] for r in ranked[1:]
                         if r[4] != candidate and (r[3] <= start or r[2] >= end)]
            if (score >= min_score and candidate != normalized
                    and (not competing or score - max(competing) >= margin)):
                crop = text
        result.append((bbox, crop))
    return result


def _normalize_for_dedup(text: str) -> str:
    """Lowercased, whitespace-collapsed form for substring comparison."""
    return " ".join(text.lower().split())


def _page_is_dense_print(boxes: list) -> bool:
    """True when a page's detected boxes carry the dense-print
    signature that makes neighbour masking worthwhile (see the
    ``_MASK_PAGE_*`` constants for the full rationale): many short
    lines, almost all straight."""
    if not boxes:
        return False
    heights = sorted(b[3] - b[1] for b in boxes)
    if heights[len(heights) // 2] >= _MASK_PAGE_MAX_MEDIAN_HEIGHT:
        return False
    tilted = sum(
        1 for b in boxes
        if abs(getattr(b, "angle", 0.0)) >= ANGLE_FLATTEN_DEG
    )
    return tilted / len(boxes) < _MASK_PAGE_MAX_TILT_FRAC


# A neighbour mostly inside the target is the target's own content at
# a finer detection granularity (a paragraph box sees its line boxes, a
# row box its cell boxes). Fraction of the NEIGHBOUR's area that must
# fall inside the target for the neighbour to stay visible in the
# target's crop.
_MASK_EXCLUDE_CONTAINED_FRAC = 0.45


def _maskable_neighbors(idx: int, boxes: list) -> list:
    """The page boxes worth painting out of box ``idx``'s crop: every
    other box EXCEPT those mostly contained in the target.

    A contained neighbour is the target's own content at finer
    granularity — the target must still read it, and leaving it visible
    keeps the pair's transcriptions in the containment relationship
    :func:`_drop_overlap_duplicates` needs to collapse them. The
    exclusion is deliberately asymmetric: the smaller box of such a
    pair still masks the larger one (everything outside the small box
    is the LARGE box's responsibility), so each box reads exactly its
    own region and the dedup keeps the superset."""
    tx0, ty0, tx1, ty1 = boxes[idx][0], boxes[idx][1], boxes[idx][2], boxes[idx][3]
    out = []
    for k, b in enumerate(boxes):
        if k == idx:
            continue
        ix0, iy0 = max(b[0], tx0), max(b[1], ty0)
        ix1, iy1 = min(b[2], tx1), min(b[3], ty1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area_n = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        if area_n > 0 and inter / area_n >= _MASK_EXCLUDE_CONTAINED_FRAC:
            continue
        out.append(b)
    return out


def _box_overlap_ratio(a: list[float], b: list[float]) -> float:
    """Intersection area as a fraction of the smaller box's area (0..1)."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    smaller = min(
        max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]),
        max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]),
    )
    if smaller <= 0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0) / smaller


def _bleed_words(text: str) -> tuple[list[str], list[tuple[int, str]]]:
    # (token index, normalized word); punctuation-only tokens carry no word.
    tokens = text.split()
    normed = ((k, re.sub(r"\W+", "", t.lower())) for k, t in enumerate(tokens))
    return tokens, [(k, n) for k, n in normed if n]


def _neighbor_bleed_candidates(
    page_boxes: list[tuple[list[float], str]],
) -> list[tuple[int, str, int, list[str], bool]]:
    """
    Find reads that may hold a vertically adjacent line's text.

    A crop's padding (and unmasked handwriting pages) can show the top of
    the next line or the bottom of the previous one, and the VLM then
    transcribes it too: box A reads "...does not have an upper bound"
    while box B below reads "have an upper bound". When A's words end with
    all of B's words (or B's start with all of A's), A (or B) may have
    borrowed them. Shared words alone do not prove it ("Total amount"
    above "Total amount due"), so each candidate needs confirmation before
    the trim is applied. Exact word matching only, at least two words,
    never a whole read.

    Returns ``(index, trimmed_text, neighbor_index, shared_words, at_end)``
    tuples; ``at_end`` says the shared words end the read rather than start it.
    """
    candidates = []
    for i, (a_box, a_text) in enumerate(page_boxes):
        for j, (b_box, b_text) in enumerate(page_boxes):
            a_h, b_h = a_box[3] - a_box[1], b_box[3] - b_box[1]
            x_overlap = min(a_box[2], b_box[2]) - max(a_box[0], b_box[0])
            narrower = min(a_box[2] - a_box[0], b_box[2] - b_box[0])
            # B is the next line below A: they share at most a sliver of height
            # (more is one region read twice, which the overlap dedup handles).
            v_overlap = a_box[3] - b_box[1]
            if (i == j or narrower <= 0 or x_overlap < 0.5 * narrower or b_box[1] <= a_box[1]
                    or not -0.5 * min(a_h, b_h) < v_overlap < 0.5 * min(a_h, b_h)):
                continue
            a_tokens, a_words = _bleed_words(a_text)
            b_tokens, b_words = _bleed_words(b_text)
            a_norm, b_norm = [n for _, n in a_words], [n for _, n in b_words]
            if len(b_norm) >= 2 and len(a_norm) > len(b_norm) and a_norm[-len(b_norm):] == b_norm:
                candidates.append((i, " ".join(a_tokens[:a_words[-len(b_norm)][0]]), j, b_norm, True))
            elif len(a_norm) >= 2 and len(b_norm) > len(a_norm) and b_norm[:len(a_norm)] == a_norm:
                candidates.append((j, " ".join(b_tokens[b_words[len(a_norm) - 1][0] + 1:]), i, a_norm, False))
    return candidates


def _drop_overlap_duplicates(
    page_boxes: list[tuple[list[float], str]],
) -> int:
    """
    Mutate ``page_boxes`` in place: when two boxes cover the same region
    (overlap >= ``_OVERLAP_DUP_MIN_RATIO`` of the smaller) and one box's
    text is contained in the other's, clear the contained copy. Returns
    the number of boxes cleared.

    Why this exists: detectors emit overlapping boxes for the same
    content at different granularities — a multi-line paragraph box plus
    its constituent line boxes, or a table-row box plus its cell boxes.
    Per-box OCR transcribes each independently, so the region's text
    lands in the output layer two or more times at the same position,
    and PDF text extraction interleaves the copies word-by-word.

    Decision rules, in order:
      - identical text: keep the tighter (smaller-area) box — it carries
        the same content at the more precise position;
      - one text contained in the other: keep the superset — it holds
        content the contained read lacks.

    Containment is checked on normalized text (case-folded, whitespace-
    collapsed), never fuzzy similarity: dense forms legitimately repeat
    near-identical labels, and those must survive. The spatial-overlap
    gate keeps repeated labels at *different* positions safe even when
    their texts match exactly.
    """
    cleared = 0
    n = len(page_boxes)
    for i in range(n):
        for j in range(i + 1, n):
            bbox_i, text_i = page_boxes[i]
            bbox_j, text_j = page_boxes[j]
            ni = _normalize_for_dedup(text_i)
            nj = _normalize_for_dedup(text_j)
            if min(len(ni), len(nj)) < _OVERLAP_DUP_MIN_CHARS:
                continue
            if _box_overlap_ratio(bbox_i, bbox_j) < _OVERLAP_DUP_MIN_RATIO:
                continue
            if ni == nj:
                area_i = (bbox_i[2] - bbox_i[0]) * (bbox_i[3] - bbox_i[1])
                area_j = (bbox_j[2] - bbox_j[0]) * (bbox_j[3] - bbox_j[1])
                drop = i if area_i > area_j else j
            elif ni in nj:
                drop = i
            elif nj in ni:
                drop = j
            else:
                continue
            page_boxes[drop] = (page_boxes[drop][0], "")
            cleared += 1
    return cleared


def _drop_refined_duplicates(
    page_boxes: list[tuple[list[float], str]],
    refined_indices: set[int],
    *,
    radius: int = 4,
) -> None:
    """
    Mutate ``page_boxes`` in place: clear the text of any refined box
    whose content already appears (as a substring or exact match) in a
    non-refined matched box within ``radius`` index positions.

    Why refined-only one-way: matched text came from the DP and reflects
    the LLM's reading-order emission for the page; refined text came
    from a per-box crop and is more vulnerable to neighbor-content
    bleed-through (Surya bboxes can overlap, and small crops give the
    VLM less context). When the two collide, the matched version is the
    safer keep.

    Comparison is case-insensitive and whitespace-collapsed so trivial
    formatting differences don't defeat the dedup.
    """
    for r_idx in sorted(refined_indices):
        r_bbox, r_text = page_boxes[r_idx]
        if not r_text:
            continue
        r_norm = _normalize_for_dedup(r_text)
        if not r_norm:
            continue
        lo = max(0, r_idx - radius)
        hi = min(len(page_boxes), r_idx + radius + 1)
        for o_idx in range(lo, hi):
            if o_idx == r_idx or o_idx in refined_indices:
                continue
            _, o_text = page_boxes[o_idx]
            if not o_text:
                continue
            o_norm = _normalize_for_dedup(o_text)
            if r_norm in o_norm:
                page_boxes[r_idx] = (r_bbox, "")
                break


def _is_refinable(bbox: list[float]) -> bool:
    """
    Only trigger per-box re-OCR for boxes large enough to plausibly contain
    readable text. Cutoffs are in normalized (0..1) page coordinates, tuned
    so horizontal rules and tiny marks get skipped.
    """
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    # At ~200 DPI Letter this is roughly 40pt wide x 6pt tall — a comfortable
    # floor for "could be a word". Adjust if docs use very small type.
    return width > 0.03 and height > 0.008


async def _notify(cb: Optional[ProgressCallback], stage, current, total, message):
    if cb is not None:
        await cb(stage, current, total, message)
