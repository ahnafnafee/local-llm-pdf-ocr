"""
PDFHandler - PDF processing utilities.

Handles PDF to image conversion and text embedding for creating searchable
PDFs. Also accepts raw image inputs (JPEG/PNG/TIFF/BMP/WebP/AVIF) —
including multi-page TIFF — so single-scan-per-file workflows don't need
a PDF wrap step first. AVIF support is provided natively by Pillow ≥
11.3 (the `pyproject.toml` constraint enforces that floor).
"""

import base64
import io
import logging
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageSequence

from pdf_ocr.core._layout import is_full_page_fallback, split_multi_line_bbox, searchable_text, table_cell_segments
from pdf_ocr.core.geometry import ANGLE_FLATTEN_DEG
from pdf_ocr.utils.pages import select_pages


IMAGE_EXTENSIONS = frozenset({
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".avif",
})


def _is_image_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def _insert_searchable_line(page, origin, text, fontsize, morph):
    if text.isascii():
        page.insert_text(origin, text, fontsize=fontsize, fontname="helv",
                         render_mode=3, color=(0, 0, 0), morph=morph)
    else:
        # insert_text's built-in Helvetica encoding replaces unsupported
        # characters with dots. TextWriter embeds Unicode fallback fonts,
        # preserving Greek letters, mathematical operators and subscripts.
        writer = fitz.TextWriter(page.rect)
        writer.append(origin, text, font=fitz.Font("helv"), fontsize=fontsize)
        writer.write_text(page, render_mode=3, color=(0, 0, 0), morph=morph)


def _save_searchable(doc, path) -> None:
    """Save with embedded fonts cut to the glyphs the text layer uses."""
    try:
        doc.subset_fonts()  # a math fallback font is ~200 KB whole, a few KB subset
    except Exception as exc:  # a full font is larger but still correct
        logging.getLogger(__name__).warning("Font subsetting failed; saving full fonts: %s", exc)
    doc.save(path, garbage=3, deflate=True)


def _covered_fraction(rect_coords, rects, width, height) -> float:
    """Share of a normalized box's area that the given page-space rects cover."""
    nx0, ny0, nx1, ny1 = rect_coords
    box = fitz.Rect(nx0 * width, ny0 * height, nx1 * width, ny1 * height)
    if box.is_empty or not rects:
        return 0.0
    covered = sum(abs(box & r) for r in rects)  # shortcut: overlapping spans double-count; fine for a 50% gate
    return min(1.0, covered / abs(box))


class PDFHandler:
    """
    PDF processing handler for OCR workflows.

    Handles:
    - Converting selected pages to base64 images
    - Embedding an invisible text layer to produce a "sandwich" PDF
      (image background + selectable/searchable text overlay)
    """

    def convert_to_images(
        self,
        pdf_path,
        dpi: int = 150,
        max_image_dim: int = 1024,
        *,
        pages: str | None = None,
        lossless: bool = False,
    ) -> dict[int, str]:
        """
        Render selected pages to base64 images, capped at `max_image_dim`
        pixels on the longest edge so the image fits the VLM's context window.

        Accepts either a PDF or a raw image file
        (JPEG/PNG/TIFF/BMP/WebP/AVIF). Multi-page TIFFs are expanded to one
        page per frame. For images the `dpi` argument is ignored — the file
        is used at its native resolution, capped by `max_image_dim`.

        Smaller caps are required by some local VLMs:
          - OlmOCR-2 (Qwen2.5-VL base): 1024 is sufficient
          - GLM-OCR:1.1B (Ollama): ~640 — larger images crash the runner
          - Florence-2 / MinerU: see their docs

        `pages` is a 1-indexed range (e.g. "1-3,5"); None selects all pages.
        Returns {source_page_index: base64_str}, keeping original 0-based
        indices even for noncontiguous selections. Unselected pages are
        never rasterized for OCR.

        By default, PDF thumbnails retain the established JPEG preprocessing used by
        layout detection and full-page transcription. Region OCR has a
        separate lossless source renderer; changing detection pixels also
        changes its boxes and must be validated independently. Native page
        recognizers can request `lossless=True` to retain fine image detail.
        """
        if _is_image_path(pdf_path):
            return self._images_from_image_file(pdf_path, max_image_dim, pages=pages)

        images: dict[int, str] = {}
        doc = fitz.open(pdf_path)
        try:
            for page_num in select_pages(pages, len(doc)):
                page = doc[page_num]
                pix = page.get_pixmap(dpi=dpi)
                img = (Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                       if lossless else Image.open(io.BytesIO(pix.tobytes("jpg", jpg_quality=50))))
                img.thumbnail((max_image_dim, max_image_dim))

                buffer = io.BytesIO()
                img.save(buffer, format="PNG" if lossless else "JPEG", quality=50)
                images[page_num] = base64.b64encode(buffer.getvalue()).decode("utf-8")
        finally:
            doc.close()
        return images

    def render_page_for_crops(self, path, page_index: int, dpi: int = 200) -> str:
        """Retain source detail for region OCR, independently of thumbnails.

        Called lazily for processed pages needing crops. Normalized detection
        coordinates still map to this image, without enlarging JPEG artifacts
        from the context-limited full-page image.
        """
        image = self.render_page_source(path, page_index, dpi, max_image_dim=2048)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    def render_page_source(self, path, page_index: int, dpi: int = 400,
                           *, max_image_dim: int = 4096) -> Image.Image:
        """Load one selected page's detailed canvas only when recovery needs it."""
        if _is_image_path(path):
            with Image.open(path) as src:
                src.seek(page_index)
                image = src.convert("RGB")
        else:
            with fitz.open(path) as doc:
                pix = doc[page_index].get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image.thumbnail((max_image_dim, max_image_dim))
        return image

    @staticmethod
    def _images_from_image_file(
        path, max_image_dim: int, *, pages: str | None = None,
    ) -> dict[int, str]:
        """Load a JPEG/PNG/TIFF/BMP; multi-frame TIFFs become multiple pages."""
        images: dict[int, str] = {}
        with Image.open(path) as src:
            for page_num in select_pages(pages, getattr(src, "n_frames", 1)):
                src.seek(page_num)
                img = src.convert("RGB").copy()
                img.thumbnail((max_image_dim, max_image_dim))
                buffer = io.BytesIO()
                img.save(buffer, format="PNG")
                images[page_num] = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return images

    def embed_structured_text(
        self,
        input_pdf_path: str,
        output_pdf_path: str,
        pages_data: dict[int, list[tuple[list[float], str]]],
        dpi: int = 200,
    ) -> None:
        """
        Build a searchable PDF: copy each source page unchanged and overlay
        invisible text positioned to match the source layout.

        PDF pages keep their original content streams, so images are not
        re-encoded and vector text and line art stay sharp. Any invisible
        text already on a page (an earlier OCR layer) is removed first, and
        OCR boxes that mostly cover visible text are skipped, so a page's own
        text is never duplicated in the text layer.

        Accepts either a PDF or a raw image (JPEG/PNG/TIFF/BMP/WebP/AVIF)
        as input. Image inputs are converted to a 1-page-per-frame PDF.

        Args:
            input_pdf_path: Path to the source PDF or image file.
            output_pdf_path: Where to write the searchable PDF.
            pages_data: {page_num: [([nx0, ny0, nx1, ny1], text), ...]} with
                normalized (0..1) box coordinates of the displayed page.
            dpi: Unused; kept for the shared output-writer signature.
        """
        if _is_image_path(input_pdf_path):
            self._embed_from_image_input(input_pdf_path, output_pdf_path, pages_data)
            return

        doc = fitz.open(input_pdf_path)
        new_doc = fitz.open()

        try:
            for page_num in range(len(doc)):
                new_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)
                page = new_doc[-1]
                # Bake rotation into the content so drawing coordinates match the displayed page.
                if page.rotation:
                    page.remove_rotation()
                width, height = page.rect.width, page.rect.height
                visible = self._replace_invisible_text(page)

                for rect_coords, text in pages_data.get(page_num, []):
                    if _covered_fraction(rect_coords, visible, width, height) < 0.5:
                        self._draw_invisible_text(page, rect_coords, text, width, height)

            _save_searchable(new_doc, output_pdf_path)
        finally:
            new_doc.close()
            doc.close()

    @staticmethod
    def _replace_invisible_text(page) -> list:
        """Remove the page's invisible text spans; return the visible spans' rects."""
        visible, hidden = [], []
        for span in page.get_texttrace():
            rect = fitz.Rect(span["bbox"])
            if rect.is_empty:
                continue
            (hidden if span["type"] == 3 else visible).append(rect)
        if hidden:
            for rect in hidden:
                page.add_redact_annot(rect)
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
                graphics=fitz.PDF_REDACT_LINE_ART_NONE,
                text=fitz.PDF_REDACT_TEXT_REMOVE,
            )
        return visible

    def _embed_from_image_input(
        self,
        image_path: str,
        output_pdf_path: str,
        pages_data: dict,
    ) -> None:
        """Build a sandwich PDF directly from an image (single- or multi-frame)."""
        new_doc = fitz.open()
        try:
            with Image.open(image_path) as src:
                for page_num, frame in enumerate(ImageSequence.Iterator(src)):
                    img = frame.convert("RGB")
                    # One PDF point = 1/72 inch. Assume image is 72 DPI so
                    # pixel count equals page size in points. Concrete value
                    # doesn't matter — all coords are normalized.
                    width, height = float(img.width), float(img.height)

                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=85)
                    img_data = buf.getvalue()

                    new_page = new_doc.new_page(width=width, height=height)
                    new_page.insert_image(new_page.rect, stream=img_data)

                    for rect_coords, text in pages_data.get(page_num, []):
                        self._draw_invisible_text(
                            new_page, rect_coords, text, width, height
                        )
            _save_searchable(new_doc, output_pdf_path)
        finally:
            new_doc.close()

    @staticmethod
    def _draw_invisible_text(page, rect_coords, text, page_width, page_height):
        """
        Embed invisible `text` so its glyph bboxes span the *full width* of
        the source bbox — selecting anywhere inside the bbox in a PDF viewer
        returns the text.

        Strategy: size the font by box height (glyphs never exceed the box
        vertically → no bleeding into neighbouring rows), then apply a
        horizontal-scale matrix via the `morph` parameter so rendered glyph
        bboxes span the box width. `render_mode=3` keeps the layer invisible;
        the geometric distortion only affects selection/search extents, not
        Unicode codepoints (copy, Ctrl+F, accessibility tools still return
        the original text verbatim).

        Why not `min(width_based, height_based)` fontsize like before?
        Whichever constraint is tighter wins, and when height is tighter
        (short wide boxes: headings, form labels, fields) the text ends
        partway across the box — selection on the right side returns
        nothing. Sizing to fill width instead causes vertical overflow
        that bleeds into neighbouring rows. Horizontal scaling decouples
        the two axes: height fits, width fills, neither constraint is
        violated.
        """
        cells = table_cell_segments(rect_coords, text or "")
        if cells:
            for cell_box, cell_text in cells:
                PDFHandler._draw_invisible_text(page, cell_box, cell_text, page_width, page_height)
            return
        text = searchable_text(text or "").strip()
        if not text:
            return  # empty box — nothing to embed

        nx0, ny0, nx1, ny1 = rect_coords

        # Aligner's full-page fallback ([0,0,1,1] + embedded newlines):
        # render in a small inset rect rather than spanning the page, so
        # we don't clobber other bboxes' search positions. (See
        # core/_layout.py for the rationale.)
        if is_full_page_fallback(rect_coords, text):
            fallback_rect = fitz.Rect(10, 10, page_width - 10, page_height - 10)
            if text.isascii():
                page.insert_textbox(
                    fallback_rect, text,
                    fontsize=6, fontname="helv",
                    render_mode=3, color=(0, 0, 0), align=0,
                )
            else:
                writer = fitz.TextWriter(page.rect)
                writer.fill_textbox(fallback_rect, text, font=fitz.Font("helv"),
                                    fontsize=6, align=0, warn=False)
                writer.write_text(page, render_mode=3, color=(0, 0, 0))
            return

        # A real bbox with multi-line content (grounded-VLM joined visual
        # lines via '\n'): split by line and recurse so each line lands
        # at its own y-slice. Single-line case falls through with the
        # stripped text.
        if "\n" in text:
            sub_lines = split_multi_line_bbox(rect_coords, text)
            if len(sub_lines) > 1:
                for sub_rect, line in sub_lines:
                    PDFHandler._draw_invisible_text(
                        page, sub_rect, line, page_width, page_height,
                    )
                return
            if sub_lines:
                text = sub_lines[0][1]

        pdf_rect = fitz.Rect(
            nx0 * page_width,
            ny0 * page_height,
            nx1 * page_width,
            ny1 * page_height,
        )

        box_width = pdf_rect.width
        box_height = pdf_rect.height
        if box_width <= 0 or box_height <= 0:
            return

        font = fitz.Font("helv")

        # Size so the full glyph extent (ascender - descender in em-units)
        # fits exactly inside the box height — for Helvetica that is
        # ~box_height/1.374 ≈ box_height * 0.728. A larger constant would
        # let ascenders overshoot the box top.
        ascender = getattr(font, "ascender", 1.075)  # Helvetica fallback
        descender = getattr(font, "descender", -0.299)
        extent_em = max(0.01, ascender - descender)  # descender is negative

        # Rotated line (detector supplied a tilted quad): place the text
        # along the quad's own baseline instead of the axis-aligned
        # envelope. Geometry comes from the quad's pixel-space edges —
        # the envelope is inflated for tilted lines and its width/height
        # no longer mean "text run" and "line height".
        angle = getattr(rect_coords, "angle", 0.0)
        quad = getattr(rect_coords, "quad", None)
        if quad is not None and abs(angle) >= ANGLE_FLATTEN_DEG:
            pts = [
                fitz.Point(quad[k] * page_width, quad[k + 1] * page_height)
                for k in range(0, 8, 2)
            ]
            run_len = abs(pts[1] - pts[0])   # top edge: text run direction
            line_h = abs(pts[3] - pts[0])    # left edge: line height
            if run_len <= 0 or line_h <= 0:
                return
            fontsize = max(3.0, min(72.0, line_h / extent_em))
            natural_width = font.text_length(text, fontsize=fontsize)
            if natural_width <= 0:
                return
            scale_x = max(1.0, run_len * 0.98) / natural_width
            # Baseline origin: bottom-left corner raised by the descender
            # along the quad's own up direction (toward the top-left).
            up = (pts[0] - pts[3]) / line_h
            origin = pts[3] + up * (-descender * fontsize)
            # OrientedBox angle is screen-positive-down (CSS rotate());
            # a positive PyMuPDF Matrix angle rotates the opposite way in
            # page space (Matrix(10) extracts as dir=(cos, -sin)), hence
            # the negation. Scale composes before rotation so the
            # horizontal stretch happens along the text run.
            morph = (origin, fitz.Matrix(scale_x, 1.0) * fitz.Matrix(-angle))
            _insert_searchable_line(page, origin, text, fontsize, morph)
            return

        fontsize = max(3.0, min(72.0, box_height / extent_em))

        # Multi-line bbox detection: Surya occasionally groups visually
        # adjacent handwritten lines into one detection (e.g. "schwache
        # Grenzen / im Kopf"). The DP then matches the LLM's joined
        # string to that one tall bbox, and the embed would render the
        # whole phrase at one y (the bottom of the bbox), leaving the
        # upper visual line empty in the searchable text layer.
        #
        # Heuristic: distinguish a multi-line region from a single tall-
        # but-still-one-line bbox. Aspect alone confuses handwritten
        # "Typen 23" (one line, aspect ≈ 0.28 due to padding around the
        # glyphs) with a real two-line region (aspect ≈ 0.27-0.35).
        # Combine signals — the bbox must be tall in the absolute sense
        # (norm height > 7% of page) AND have multi-line aspect ratio.
        # Single visual lines on Letter-size pages take ~4-6% of page
        # height even with generous padding, so the combined gate
        # catches the 2-line case without over-splitting padded single
        # lines.
        words = text.split()
        norm_height = ny1 - ny0
        aspect = box_height / max(0.01, box_width)
        if norm_height > 0.07 and aspect > 0.20 and len(words) >= 2:
            n_lines = 3 if norm_height > 0.13 else 2
            n_lines = min(n_lines, len(words))
            slice_h = (ny1 - ny0) / n_lines
            for i in range(n_lines):
                start = round(i * len(words) / n_lines)
                end = round((i + 1) * len(words) / n_lines)
                line_text = " ".join(words[start:end])
                if not line_text:
                    continue
                PDFHandler._draw_invisible_text(
                    page,
                    [nx0, ny0 + i * slice_h, nx1, ny0 + (i + 1) * slice_h],
                    line_text, page_width, page_height,
                )
            return

        natural_width = font.text_length(text, fontsize=fontsize)
        if natural_width <= 0:
            return  # nothing measurable to draw (e.g. all-whitespace)

        # Horizontal scale so extracted word bbox spans the full box width
        # (minus a hairline margin so we don't butt up against neighbours).
        # scale_x > 1 stretches; scale_x < 1 compresses — both correctly
        # size the word's bounding box, which is what selection uses.
        target_width = max(1.0, box_width * 0.98)
        scale_x = target_width / natural_width

        # Place baseline at box bottom, shifted up by the descender so tails
        # of "g"/"p"/"y" sit inside the box and the glyph tops land on the
        # box top (since ascender*fontsize + |descender|*fontsize = box_height
        # by construction).
        baseline = fitz.Point(pdf_rect.x0, pdf_rect.y1 + descender * fontsize)

        # Morph pivot = baseline. Matrix scales x around that pivot so
        # the text's starting x stays at pdf_rect.x0 and the end x lands
        # at pdf_rect.x0 + target_width.
        morph = (baseline, fitz.Matrix(scale_x, 1.0))
        _insert_searchable_line(page, baseline, text, fontsize, morph)
