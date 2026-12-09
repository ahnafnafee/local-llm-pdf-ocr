"""
PDFHandler tests using the on-disk example PDFs.

These validate the conversion → embed round trip without hitting Surya or
the LLM. No model loads, so they run in well under a second.
"""

from __future__ import annotations

import base64
from pathlib import Path

import fitz
import pytest

from pdf_ocr.core.pdf import PDFHandler


@pytest.fixture
def pdf_handler() -> PDFHandler:
    return PDFHandler()


@pytest.mark.parametrize("name", ["digital.pdf", "hybrid.pdf", "handwritten.pdf"])
def test_convert_to_images_produces_base64_per_page(
    pdf_handler: PDFHandler, example_pdfs: dict[str, Path], name: str
):
    images = pdf_handler.convert_to_images(str(example_pdfs[name]))

    # At least one page, indexed from 0, contiguous.
    assert images, f"{name}: no images returned"
    assert min(images) == 0
    assert list(images.keys()) == sorted(images.keys())

    # Each value should be decodable base64 of a non-empty image.
    for page_num, b64 in images.items():
        raw = base64.b64decode(b64)
        assert len(raw) > 256, f"{name} page {page_num}: suspiciously small ({len(raw)} bytes)"


def test_native_crop_rendering_keeps_detail_and_renders_only_its_source_page(tmp_path, monkeypatch):
    import io
    from PIL import Image

    source = tmp_path / "pages.pdf"
    with fitz.open() as doc:
        for color in [(1, 0, 0), (0, 0, 1), (0, 1, 0)]:
            page = doc.new_page(width=300, height=900)
            page.draw_rect(page.rect, color=color, fill=color)
        doc.save(source)
    rendered = []
    original = fitz.Page.get_pixmap

    def trace(page, *args, **kwargs):
        rendered.append(page.number)
        return original(page, *args, **kwargs)

    monkeypatch.setattr(fitz.Page, "get_pixmap", trace)
    image = Image.open(io.BytesIO(base64.b64decode(
        PDFHandler().render_page_for_crops(source, 1),
    )))
    assert rendered == [1]
    assert max(image.size) == 2048
    red, green, blue = image.getpixel((image.width // 2, image.height // 2))
    assert blue > 240 and red < 10 and green < 10


def test_source_crops_preserve_pixels_before_resizing(tmp_path):
    """Region OCR must use source strokes rather than a lossy thumbnail."""
    import io
    from PIL import Image, ImageChops, ImageDraw

    image = Image.new("RGB", (90, 120), "white")
    draw = ImageDraw.Draw(image)
    for x in range(3, 85, 4):
        draw.line((x, 7, x, 113), fill=(35, 48, 70), width=1)
    source_image = tmp_path / "thin-strokes.png"
    image.save(source_image)
    source_pdf = tmp_path / "thin-strokes.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=90, height=120)
        page.insert_image(page.rect, filename=str(source_image))
        doc.save(source_pdf)
    handler = PDFHandler()
    for source in [source_image, source_pdf]:
        encoded = handler.render_page_for_crops(source, 0, dpi=72)
        decoded = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
        assert ImageChops.difference(image, decoded).getbbox() is None


def test_embed_structured_text_produces_searchable_pdf(
    pdf_handler: PDFHandler, example_pdfs: dict[str, Path], tmp_path: Path
):
    """Embed a known text marker and verify it's recoverable via get_text."""
    input_pdf = str(example_pdfs["digital.pdf"])
    output_pdf = str(tmp_path / "out.pdf")

    marker = "ZZUNIQUEMARKERZZ"
    pages_data = {0: [([0.1, 0.1, 0.6, 0.15], marker)]}

    pdf_handler.embed_structured_text(input_pdf, output_pdf, pages_data, dpi=150)

    doc = fitz.open(output_pdf)
    try:
        text = doc[0].get_text("text")
    finally:
        doc.close()
    assert marker in text, f"expected marker {marker!r} in embedded text; got {text[:200]!r}"


def test_embed_handles_empty_text_gracefully(
    pdf_handler: PDFHandler, example_pdfs: dict[str, Path], tmp_path: Path
):
    input_pdf = str(example_pdfs["digital.pdf"])
    output_pdf = str(tmp_path / "out_empty.pdf")
    # A real pipeline output: one box with text, one empty (DP-skipped).
    pages_data = {
        0: [
            ([0.1, 0.1, 0.6, 0.15], "hello world"),
            ([0.1, 0.2, 0.6, 0.25], ""),
        ]
    }
    pdf_handler.embed_structured_text(input_pdf, output_pdf, pages_data, dpi=150)

    doc = fitz.open(output_pdf)
    try:
        text = doc[0].get_text("text")
    finally:
        doc.close()
    assert "hello world" in text


@pytest.mark.parametrize("name", ["digital.pdf", "hybrid.pdf", "handwritten.pdf"])
def test_output_preserves_page_count(
    pdf_handler: PDFHandler, example_pdfs: dict[str, Path], tmp_path: Path, name: str
):
    input_pdf = str(example_pdfs[name])
    output_pdf = str(tmp_path / f"out_{name}")

    with fitz.open(input_pdf) as src:
        src_pages = len(src)

    # No text to embed — still a valid sandwich PDF of the same length.
    pdf_handler.embed_structured_text(input_pdf, output_pdf, {}, dpi=100)

    with fitz.open(output_pdf) as out:
        assert len(out) == src_pages


# --- raw image inputs (JPEG / PNG / multi-page TIFF) -----------------------


def _make_image_file(path: Path, size=(800, 1000), mode="RGB") -> Path:
    """Write a simple JPEG/PNG/TIFF with some content to `path`."""
    from PIL import Image, ImageDraw
    img = Image.new(mode, size, "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 200, 700, 300], fill="lightgray")
    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG",
           "tif": "TIFF", "tiff": "TIFF"}[path.suffix.lower().lstrip(".")]
    img.save(path, format=fmt)
    return path


def _make_multiframe_tiff(path: Path, n_frames: int = 3, size=(600, 800)) -> Path:
    from PIL import Image, ImageDraw
    frames = []
    for i in range(n_frames):
        img = Image.new("RGB", size, "white")
        ImageDraw.Draw(img).text((50, 50), f"Page {i+1}", fill="black")
        frames.append(img)
    frames[0].save(path, format="TIFF", save_all=True, append_images=frames[1:])
    return path


@pytest.mark.parametrize("ext", ["jpg", "png", "tif"])
def test_convert_image_file_to_single_page(
    pdf_handler: PDFHandler, tmp_path: Path, ext: str
):
    src = _make_image_file(tmp_path / f"scan.{ext}")
    images = pdf_handler.convert_to_images(str(src))
    assert list(images.keys()) == [0]

    import base64
    from PIL import Image as PILImage
    import io
    raw = base64.b64decode(images[0])
    img = PILImage.open(io.BytesIO(raw))
    assert img.size[0] > 0 and img.size[1] > 0


def test_convert_multiframe_tiff(pdf_handler: PDFHandler, tmp_path: Path):
    src = _make_multiframe_tiff(tmp_path / "pages.tif", n_frames=4)
    images = pdf_handler.convert_to_images(str(src))
    assert sorted(images.keys()) == [0, 1, 2, 3]


def test_embed_into_image_input_produces_searchable_pdf(
    pdf_handler: PDFHandler, tmp_path: Path
):
    """Image → sandwich PDF round-trip: marker must be extractable."""
    src = _make_image_file(tmp_path / "scan.png")
    output_pdf = str(tmp_path / "out.pdf")

    marker = "IMAGEMARKERXYZ"
    pages_data = {0: [([0.15, 0.35, 0.55, 0.40], marker)]}
    pdf_handler.embed_structured_text(str(src), output_pdf, pages_data)

    with fitz.open(output_pdf) as doc:
        assert len(doc) == 1
        assert marker in doc[0].get_text("text")


def test_embed_multiframe_tiff_produces_multipage_pdf(
    pdf_handler: PDFHandler, tmp_path: Path
):
    src = _make_multiframe_tiff(tmp_path / "multi.tiff", n_frames=3)
    output_pdf = str(tmp_path / "multi_out.pdf")

    pages_data = {
        0: [([0.1, 0.1, 0.4, 0.15], "MARKERPAGEONE")],
        2: [([0.1, 0.1, 0.4, 0.15], "MARKERPAGETHREE")],
    }
    pdf_handler.embed_structured_text(str(src), output_pdf, pages_data)

    with fitz.open(output_pdf) as doc:
        assert len(doc) == 3
        assert "MARKERPAGEONE" in doc[0].get_text("text")
        assert doc[1].get_text("text").strip() == ""  # no text embedded on page 2
        assert "MARKERPAGETHREE" in doc[2].get_text("text")


def test_image_extension_detection():
    from pdf_ocr.core.pdf import _is_image_path
    assert _is_image_path("scan.jpg")
    assert _is_image_path("SCAN.JPEG")
    assert _is_image_path("pages.tiff")
    assert _is_image_path("page.png")
    assert _is_image_path("photo.webp")
    assert _is_image_path("photo.avif")
    assert _is_image_path("PHOTO.AVIF")
    assert not _is_image_path("doc.pdf")
    assert not _is_image_path("doc.PDF")
    assert not _is_image_path("notes.txt")


def test_is_blank_crop_distinguishes_blank_from_text(tmp_path: Path):
    """Stddev-based blank detector: blank crops short-circuit refine
    before paying for an LLM call (OlmOCR hallucinates canned text on
    blank input)."""
    from PIL import Image, ImageDraw
    import base64
    import io
    from pdf_ocr.utils.image import is_blank_crop

    # Build a page-like image: top half blank-white, bottom half has text.
    img = Image.new("RGB", (800, 1000), "white")
    draw = ImageDraw.Draw(img)
    # Sprinkle a few light dots like a notebook grid (low variance).
    for x in range(0, 800, 40):
        for y in range(0, 500, 40):
            draw.point((x, y), fill="lightgray")
    # Bold text in bottom half (high variance vs white background).
    draw.rectangle([100, 700, 700, 800], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()

    blank_bbox = [0.05, 0.05, 0.95, 0.45]   # top half — dots only
    text_bbox = [0.10, 0.70, 0.90, 0.85]    # bottom half — solid text
    assert is_blank_crop(b64, blank_bbox), "dotted background must be blank"
    assert not is_blank_crop(b64, text_bbox), "solid text region must not be blank"


def test_avif_input_round_trip(pdf_handler: PDFHandler, tmp_path: Path):
    """AVIF input must decode and embed end-to-end (pillow-avif-plugin)."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (800, 1000), "white")
    ImageDraw.Draw(img).rectangle([100, 200, 700, 300], fill="lightgray")
    src = tmp_path / "scan.avif"
    img.save(src, format="AVIF", quality=80)

    images = pdf_handler.convert_to_images(str(src))
    assert list(images.keys()) == [0]

    output_pdf = str(tmp_path / "out.pdf")
    marker = "AVIFMARKERZZ"
    pdf_handler.embed_structured_text(
        str(src), output_pdf, {0: [([0.15, 0.35, 0.55, 0.40], marker)]}
    )
    with fitz.open(output_pdf) as doc:
        assert len(doc) == 1
        assert marker in doc[0].get_text("text")

def test_native_html_table_embeds_visible_cells_at_row_positions():
    import fitz
    from pdf_ocr.core.pdf import PDFHandler

    with fitz.open() as doc:
        page = doc.new_page(width=600, height=800)
        PDFHandler._draw_invisible_text(page, [.1,.2,.9,.4],
            "<table>\n<tr><td>Alpha</td><td>Beta</td></tr>\n<tr><td>Gamma</td><td>Delta</td></tr>\n</table>", 600, 800)
        text = page.get_text()
        assert "Alpha Beta" in text and "Gamma Delta" in text
        assert "<table>" not in text and "<td>" not in text
        assert page.search_for("Alpha")[0].y0 < page.search_for("Gamma")[0].y0


def _words(page) -> dict[str, fitz.Rect]:
    return {w[4]: fitz.Rect(w[:4]) for w in page.get_text("words")}


def test_embed_reuses_source_image_streams_without_reencoding(pdf_handler: PDFHandler, tmp_path: Path):
    src_path, out_path = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 1200, 800), False)
    pix.set_rect(pix.irect, (240, 240, 240))
    pix.set_rect(fitz.IRect(100, 100, 700, 160), (10, 10, 10))
    with fitz.open() as src:
        page = src.new_page(width=600, height=400)
        page.insert_image(page.rect, stream=pix.tobytes("png"))
        src.save(src_path)

    pdf_handler.embed_structured_text(str(src_path), str(out_path), {0: [([0.08, 0.12, 0.6, 0.2], "HEADLINE")]})

    with fitz.open(src_path) as src, fitz.open(out_path) as out:
        (src_xref, *_), = src[0].get_images()
        (out_xref, *_), = out[0].get_images()
        before, after = src.extract_image(src_xref), out.extract_image(out_xref)
        assert (after["width"], after["height"], after["ext"]) == (1200, 800, before["ext"])
        assert after["image"] == before["image"]
        assert "HEADLINE" in out[0].get_text()


def test_embed_keeps_visible_text_and_skips_ocr_boxes_over_it(pdf_handler: PDFHandler, tmp_path: Path):
    src_path, out_path = tmp_path / "digital.pdf", tmp_path / "out.pdf"
    with fitz.open() as src:
        page = src.new_page(width=600, height=400)
        page.insert_text((60, 80), "INVOICE", fontsize=24)
        src.save(src_path)

    pdf_handler.embed_structured_text(str(src_path), str(out_path), {0: [
        ([0.1, 0.14, 0.28, 0.22], "INV0ICE"),   # a misread of the page's own visible text
        ([0.1, 0.6, 0.5, 0.7], "STAMPED"),     # content only in the page image
    ]})

    with fitz.open(out_path) as out:
        text = out[0].get_text()
        assert text.count("INVOICE") == 1 and "INV0ICE" not in text
        assert "STAMPED" in text
        visible = [s for s in out[0].get_texttrace() if s["type"] != 3]
        assert visible, "the page's own visible text was removed"


def test_embed_replaces_an_earlier_invisible_ocr_layer(pdf_handler: PDFHandler, tmp_path: Path):
    src_path, out_path = tmp_path / "ocrd.pdf", tmp_path / "out.pdf"
    with fitz.open() as src:
        page = src.new_page(width=600, height=400)
        page.draw_rect(fitz.Rect(50, 50, 550, 350), fill=(0.9, 0.9, 0.9), color=None)
        page.insert_text((60, 80), "OLDLAYER", fontsize=24, render_mode=3)
        src.save(src_path)

    pdf_handler.embed_structured_text(str(src_path), str(out_path), {0: [([0.1, 0.14, 0.4, 0.22], "NEWLAYER")]})

    with fitz.open(out_path) as out:
        text = out[0].get_text()
        assert "NEWLAYER" in text and "OLDLAYER" not in text
        assert out[0].get_drawings(), "line art was removed with the old text"


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_embed_places_text_on_the_displayed_rotated_page(pdf_handler: PDFHandler, tmp_path: Path, rotation: int):
    src_path, out_path = tmp_path / "rotated.pdf", tmp_path / "out.pdf"
    with fitz.open() as src:
        page = src.new_page(width=600, height=400)
        page.draw_rect(page.rect, fill=(0.95, 0.95, 0.95), color=None)
        page.set_rotation(rotation)
        displayed = (page.rect.width, page.rect.height)
        src.save(src_path)
        before = page.get_pixmap(dpi=36).samples

    box = [0.05, 0.05, 0.6, 0.12]  # top-left of the page as displayed
    pdf_handler.embed_structured_text(str(src_path), str(out_path), {0: [(box, "TOPLEFT")]})

    with fitz.open(out_path) as out:
        page = out[0]
        assert (page.rect.width, page.rect.height) == displayed
        assert page.get_pixmap(dpi=36).samples == before
        word = _words(page)["TOPLEFT"]
        target = fitz.Rect(box[0] * displayed[0], box[1] * displayed[1], box[2] * displayed[0], box[3] * displayed[1])
        assert abs(word & target) / abs(word) > 0.9


def test_embed_subsets_fallback_fonts(pdf_handler: PDFHandler, tmp_path: Path):
    src_path, out_path = tmp_path / "scan.pdf", tmp_path / "out.pdf"
    with fitz.open() as src:
        src.new_page(width=600, height=400)
        src.save(src_path)

    # ⟷ needs the math fallback font, which is about 200 KB when embedded whole.
    pdf_handler.embed_structured_text(str(src_path), str(out_path), {0: [([0.1, 0.1, 0.5, 0.2], "a ⟷ b")]})

    assert out_path.stat().st_size < 60_000
    with fitz.open(out_path) as out:
        assert "⟷" in out[0].get_text()
