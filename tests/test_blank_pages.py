"""Text-free pages: page evidence, and each reader's handling (issue #39)."""

import base64
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdf_ocr.core.grounded import PromptedGroundedOCR
from pdf_ocr.core.ocr import OCRProcessor
from pdf_ocr.pipeline import OCRPipeline
from pdf_ocr.utils.blank import PageMarks, drop_non_text, is_no_text_remark, page_is_blank

SIZE = (724, 1024)
LINE = [.1, .1, .6, .14]


def _white():
    return Image.new("RGB", SIZE, "white")


def _noise(sigma):
    values = np.random.default_rng(0).normal(245, sigma, SIZE[::-1])
    return Image.fromarray(values.clip(0, 255).astype("uint8")).convert("RGB")


def _specks():
    image = _noise(4)
    draw = ImageDraw.Draw(image)
    for i in range(48):
        x, y = 40 + (i % 6) * 110, 40 + (i // 6) * 120
        draw.ellipse((x, y, x + 2, y + 2), fill=(90,) * 3)
    return image


def _shading():
    row = np.linspace(200, 250, SIZE[0]).astype("uint8")
    return Image.fromarray(np.tile(row, (SIZE[1], 1))).convert("RGB")


def _picture():
    image = _white()
    ImageDraw.Draw(image).polygon([(100, 700), (350, 300), (620, 700)], fill=(90, 120, 90))
    return image


def _text(value="Printed words", fill=0, base=None):
    image = base or _white()
    ImageDraw.Draw(image).text((90, 108), value, fill=(fill,) * 3, font=ImageFont.load_default(18))
    return image


def _b64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


BLANKS = [_white, lambda: Image.new("RGB", SIZE), lambda: _noise(4), lambda: _noise(8), _specks, _shading]


@pytest.mark.parametrize("make", BLANKS)
def test_blank_scans_have_no_marks(make):
    assert not PageMarks(make())


@pytest.mark.parametrize("image", [
    _text("7"), _text("7", 220), _text("Page 7", 230), _text(base=_noise(8)),
    _text(fill=255, base=Image.new("RGB", SIZE)), _picture(),
])
def test_characters_and_pictures_are_marks(image):
    assert PageMarks(image)


def test_only_specks_overrule_a_detected_line():
    assert page_is_blank(_b64(_specks()), [[.03, .02, .6, .06]])
    assert page_is_blank(_b64(_noise(4)), [LINE])
    assert not page_is_blank(_b64(_text(fill=245)), [LINE])
    assert not page_is_blank(_b64(_text()), [])
    assert not page_is_blank("bm90IGFuIGltYWdl")


@pytest.mark.parametrize("reply", [
    "There is no text in the provided image. The image is completely blank.",
    "There is no text in this image.",
    "The provided image contains no text. It is a blank white image.\n</think>\n\nNo text.",
    "The provided image appears to be blank or contains no visible text. Nothing to transcribe.",
    "The image provided does not contain any visible text. It has some small specks.",
    "The image provided is too blurry and low-resolution to accurately recognize any text or content.",
    "No text found in the image.",
])
def test_no_text_remarks_are_recognized(reply):
    assert is_no_text_remark(reply.split("\n"))


@pytest.mark.parametrize("reply", [
    "This page intentionally left blank", "The image shows no texture.", "No text messages while driving.",
    "The contract contains no text on refunds.", "Figure 2. There is no text in this image.",
])
def test_document_text_is_not_a_remark(reply):
    assert drop_non_text([reply]) == [reply]


def test_figure_descriptions_and_rules_are_not_text():
    assert drop_non_text(["---", "![Two mountains](page_1_2_3_4.png)"]) == []
    assert drop_non_text(["![Logo](a.png)", "ACME"]) == ["ACME"]


# --- grounded readers ---------------------------------------------------------


async def _grounded(model, image, reply, lines=(), **kwargs):
    complete = AsyncMock(**({"side_effect": reply} if isinstance(reply, list) else {"return_value": reply}))
    detect = Mock(side_effect=lambda images: [list(lines) for _ in images])
    backend = PromptedGroundedOCR(model=model, client=SimpleNamespace(complete=complete),
                                  layout_detector=detect, **kwargs)
    return await backend.ocr_image(_b64(image)), detect


@pytest.mark.parametrize("model,reply", [
    ("PaddleOCR-VL-1.8", ""), ("PaddleOCR-VL-1.8", "</s>"), ("qwen3-vl", '{"blocks":[]}'),
    ("qwen3.5-9b", '{"blocks":[{"bbox_2d":[165,171,834,625],"content":""}]}'),
])
@pytest.mark.parametrize("make", [_white, _specks, _picture])
async def test_empty_answer_without_text_lines_is_skipped(model, reply, make):
    response, detect = await _grounded(model, make(), reply)
    assert response.blank_pages == [0] and not response.page_errors
    assert detect.called == (make is _picture)  # loaded only when marks need explaining


@pytest.mark.parametrize("model,reply", [("PaddleOCR-VL-1.8", ""), ("qwen3-vl", "[]")])
async def test_empty_answer_with_a_text_line_still_fails(model, reply):
    response, _ = await _grounded(model, _text(), reply, [LINE])
    assert "no usable grounded text" in response.page_errors[0] and not response.blank_pages


async def test_unavailable_detector_keeps_the_page_error():
    backend = PromptedGroundedOCR(model="qwen3-vl", layout_detector=Mock(side_effect=OSError("no weights")),
                                  client=SimpleNamespace(complete=AsyncMock(return_value="[]")))
    response = await backend.ocr_image(_b64(_picture()))
    assert "no usable grounded text" in response.page_errors[0] and not response.blank_pages


async def test_paddle_text_without_locations_still_reports_the_server():
    response, _ = await _grounded("PaddleOCR-VL-1.8", _text(), "Printed words")
    assert "preserve special tokens" in response.page_errors[0]


async def test_paddle_accepts_a_preserved_end_token():
    polygon = "".join(f"<|LOC_{n}|>" for n in [100, 100, 600, 100, 600, 140, 100, 140])
    response, _ = await _grounded("PaddleOCR-VL-1.8", _text(), f"Printed words{polygon}</s>")
    assert [b.text for b in response.blocks] == ["Printed words"]
    processor = OCRProcessor(model="PaddleOCR-VL-1.8",
                             client=SimpleNamespace(complete=AsyncMock(return_value="Printed words</s>")))
    assert await processor.perform_ocr("") == ["Printed words"]


LIGHTON = "lightonai/LightOnOCR-3-4B"


async def test_native_reader_ignores_lines_detected_on_specks():
    response, _ = await _grounded(LIGHTON, _specks(), "", [[.03, .02, .6, .06], [.03, .15, .6, .18]])
    assert response.blank_pages == [0] and not response.page_errors


EDGE = [.3, .5, .5, .53]  # a line falsely detected on the picture's edge


@pytest.mark.parametrize("marker,lines,blank", [
    ("![image](100,250,900,720) A mountain", [EDGE], True),
    ("![image](100,250,900,400) A mountain", [EDGE], False),  # line outside the picture
    ("![image](100,250,900,720) A mountain", [EDGE, [.3, .55, .6, .58], [.3, .6, .6, .63]], False),
])
async def test_native_picture_with_a_falsely_detected_edge(marker, lines, blank):
    response, _ = await _grounded(LIGHTON, _picture(), [marker] + [""] * 20, lines)
    assert (response.blank_pages == [0]) is blank
    assert bool(response.page_errors) is not blank


# --- hybrid and text-only pipelines ---------------------------------------------


async def _run(image, reply, lines=(), **options):
    ocr = SimpleNamespace(perform_ocr=AsyncMock(return_value=reply),
                          perform_ocr_on_crop=AsyncMock(return_value="invented"))
    aligner = SimpleNamespace(
        get_detected_boxes_batch=Mock(return_value=[list(lines)]),
        align_text=Mock(side_effect=lambda boxes, text: [([0, 0, 1, 1], "\n".join(text))]),
    )
    writer = Mock()
    pipe = OCRPipeline(aligner=aligner, ocr_processor=ocr, output_writer=writer,
                       pdf_handler=SimpleNamespace(convert_to_images=Mock(return_value={0: _b64(image)})))
    result = await pipe.run("in.pdf", "out.pdf", preprocess="never", **options)
    writer.assert_called_once()
    return result[0], ocr


@pytest.mark.parametrize("make", BLANKS)
@pytest.mark.parametrize("options", [{}, {"dense_mode": "always"}, {"text_only": True}])
async def test_blank_page_never_reaches_the_model(make, options):
    text, ocr = await _run(make(), ["1. Invented list"], **options)
    assert text == []
    ocr.perform_ocr.assert_not_awaited()
    ocr.perform_ocr_on_crop.assert_not_awaited()


async def test_lines_detected_on_specks_never_reach_the_model():
    text, ocr = await _run(_specks(), ["Invented"], [[.03, .02, .6, .06]])
    assert text == []
    ocr.perform_ocr.assert_not_awaited()
    ocr.perform_ocr_on_crop.assert_not_awaited()


@pytest.mark.parametrize("options", [{}, {"text_only": True}])
async def test_picture_page_drops_the_no_text_remark(options):
    text, _ = await _run(_picture(), ["There is no text in the image."], **options)
    assert text == []


async def test_text_the_detector_missed_is_kept():
    text, _ = await _run(_text(), ["Printed words"])
    assert text == ["Printed words"]


@pytest.mark.parametrize("text_only", [False, True])
async def test_pdf_jpeg_artifacts_do_not_turn_dust_into_text(tmp_path, text_only):
    import fitz
    from pdf_ocr.core.pdf import PDFHandler

    width, height = 1240, 1754
    rng = np.random.default_rng(0)
    noise = rng.normal(245, 4, (height, width)).clip(0, 255).astype("uint8")
    image = Image.fromarray(noise).convert("RGB")
    draw = ImageDraw.Draw(image)
    for x, y in zip(rng.integers(0, width, 60), rng.integers(0, height, 60)):
        draw.ellipse((x, y, x + 3, y + 3), fill=(90,) * 3)
    path = tmp_path / "dust.pdf"
    with fitz.open() as document:
        for page_image in (image, _text("7", 220)):
            page = document.new_page(width=595, height=842)
            page.insert_image(page.rect, stream=base64.b64decode(_b64(page_image)))
        document.save(path)

    handler = PDFHandler()
    thumbnails = handler.convert_to_images(path, 200, 1024)
    assert not page_is_blank(thumbnails[0])
    processor = SimpleNamespace(perform_ocr=AsyncMock(return_value=["7"]))
    aligner = SimpleNamespace(
        get_detected_boxes_batch=Mock(return_value=[[[.44, .119, .47, .13]], []]),
        align_text=Mock(return_value=[([0, 0, 1, 1], "7")]),
    )
    pipeline = OCRPipeline(aligner=aligner, ocr_processor=processor, pdf_handler=handler,
                           output_writer=Mock())
    result = await pipeline.run(path, tmp_path / "out.pdf", dpi=200, max_image_dim=1024,
                                preprocess="never", text_only=text_only)
    assert result == {0: [], 1: ["7"]}
    processor.perform_ocr.assert_awaited_once()
