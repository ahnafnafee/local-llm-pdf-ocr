"""Native model conventions must not leak into the transport contract."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fitz
import pytest

from pdf_ocr.core.grounded import (
    PromptedGroundedOCR, _parse_lighton_grounding, _parse_paddle_spotting,
)
from pdf_ocr.inference import LLMCallError
from pdf_ocr.core.ocr import OCRProcessor
from pdf_ocr.core.profiles import resolve_profile


def test_profile_alias_override_keeps_model_identity():
    ocr = OCRProcessor(model="served-alias", profile="lightonocr-3")
    assert ocr.model == "served-alias"
    assert ocr.page_prompt == ocr.crop_prompt == ""
    assert ocr.client.image_first
    assert ocr.client.generation_options == {"top_p": 0.9}
    assert resolve_profile("unrecognized-model").name == "generic"
    assert resolve_profile("lightonai/LightOnOCR-3-4B", "generic").name == "generic"
    with pytest.raises(ValueError, match="Unknown model profile"):
        resolve_profile("model", "misspelled-profile")


def test_profile_output_budget_preserves_explicit_limits():
    assert OCRProcessor(model="allenai/olmocr-2-7b").temperature == 0.1
    assert PromptedGroundedOCR(model="Qwen/Qwen3.5-9B").max_tokens == 8192
    assert PromptedGroundedOCR(model="Qwen/Qwen3.5-9B", max_tokens=2000).max_tokens == 2000
    assert PromptedGroundedOCR(model="other").max_tokens == 4096


def test_custom_prompt_preserves_explicit_transcription_strategy():
    ocr = OCRProcessor(model="lightonai/LightOnOCR-3-4B", page_prompt="My transcription prompt")
    assert not ocr.native_layout
    assert ocr.page_prompt == "My transcription prompt"
    grounded = PromptedGroundedOCR(model="lightonai/LightOnOCR-3-4B", prompt="Custom grounding")
    assert not grounded._verify_inline_identifiers


def test_native_grounding_preserves_text_order_and_excludes_descriptions():
    raw = ("![title](100,20,800,90)\n# A title\n"
           "![image](100,100,800,300)\nA generated picture description\n"
           "![text+](100,310,800,400)\nLiteral words\nSecond line\n"
           "![chart](100,450,800,900)\nGenerated chart table")
    blocks = _parse_lighton_grounding(raw, 7)
    assert [b.text for b in blocks] == ["# A title", "Literal words\nSecond line"]
    assert [b.label for b in blocks] == ["title", "text"]
    assert [b.page_index for b in blocks] == [7, 7]
    assert blocks[1].bbox == [0.1, 0.31, 0.8, 0.4]


@pytest.mark.parametrize("raw", [
    "Just text without boxes",
    "Unexpected preface\n![text](0,0,100,100)\ntext",
    "![text](100,0,0,100)\ntext",
    "![text](0,0,1001,100)\ntext",
    "![text](0,0,100,100)\ntext\n![text](0,200,",
])
def test_invalid_native_grounding_is_recoverable_error(raw):
    with pytest.raises(ValueError):
        _parse_lighton_grounding(raw, 0)


async def test_native_grounding_uses_native_completion_and_source_page_index(tmp_path):
    source = tmp_path / "two-pages.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(source)
    client = SimpleNamespace(
        complete=AsyncMock(return_value="![text](100,200,800,300)\nSource words"),
        complete_json=AsyncMock(side_effect=AssertionError("Native output is not JSON")),
    )
    backend = PromptedGroundedOCR(model="lightonai/LightOnOCR-3-4B", client=client)
    result = await backend.ocr_document(str(source), pages="2")
    assert result.page_indices == [1]
    assert result.page_errors == {}
    assert result.blocks[0].page_index == 1
    assert result.blocks[0].text == "Source words"
    client.complete_json.assert_not_called()
    assert client.complete.call_args.args[0] == "grounding"
    assert client.complete.call_args.kwargs["temperature"] == 0.0


async def test_hybrid_native_layout_reuses_transport_and_validated_parser():
    import base64
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buffer, format="PNG")
    client = SimpleNamespace(complete=AsyncMock(return_value=(
        "![text](100,200,800,300)\nOriginal speling\n"
        "![image](0,400,900,900)\nA generated description"
    )), aclose=AsyncMock())
    ocr = OCRProcessor(model="lightonai/LightOnOCR-3-4B", client=client)
    lines = await ocr.perform_ocr_with_layout(base64.b64encode(buffer.getvalue()).decode())
    assert lines == ["Original speling"]
    assert lines.grounded_blocks == [([.1,.2,.8,.3], "Original speling")]
    assert client.complete.call_args.args[0] == "grounding"
    await ocr.aclose()
    client.aclose.assert_not_awaited()


async def test_native_decoding_recovers_invalid_geometry_before_cropping():
    import base64
    import io
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buffer, format="PNG")
    client = SimpleNamespace(complete=AsyncMock(side_effect=[
        "![text](10,10,140,1200)\nMalformed geometry",
        "![text](100,200,800,300)\nSource words",
    ]))
    backend = PromptedGroundedOCR(model="lightonai/LightOnOCR-3-4B", client=client)
    response = await backend.ocr_image(base64.b64encode(buffer.getvalue()).decode())
    assert not response.page_errors
    assert [b.text for b in response.blocks] == ["Source words"]
    calls = client.complete.call_args_list
    assert len(calls) == 2
    assert calls[0].args[1] == calls[1].args[1]
    assert [c.kwargs["temperature"] for c in calls] == [0.0, 0.2]


def test_paddle_spotting_preserves_polygon_text_and_source_page():
    first = "".join(f"<|LOC_{n}|>" for n in [100, 20, 800, 30, 790, 90, 110, 80])
    second = "".join(f"<|LOC_{n}|>" for n in [50, 110, 500, 110, 500, 180, 50, 180])
    blocks = _parse_paddle_spotting(
        f"<|TEXT_START|>Source spelling<|TEXT_END|><|LOC_BEGIN|>{first}<|LOC_END|>\n"
        f"Another line{second}", 3,
    )
    assert [b.text for b in blocks] == ["Source spelling", "Another line"]
    assert [b.page_index for b in blocks] == [3, 3]
    assert blocks[0].bbox == [0.1, 0.02, 0.8, 0.09]
    assert resolve_profile("PaddlePaddle/PaddleOCR-VL-1.6").grounding_prompt == "Spotting:"


@pytest.mark.parametrize("coordinates", [
    [0, 0, 100, 0, 100, 100, 0],
    [0, 0, 1001, 0, 1001, 100, 0, 100],
    [100, 0, 100, 0, 100, 100, 100, 100],
])
def test_paddle_rejects_partial_or_invalid_polygons(coordinates):
    with pytest.raises(ValueError):
        _parse_paddle_spotting("Text" + "".join(f"<|LOC_{n}|>" for n in coordinates), 0)


def test_paddle_requires_preserved_special_tokens():
    with pytest.raises(LLMCallError, match="preserve special tokens"):
        _parse_paddle_spotting("Text without the server's stripped location tokens", 0)


def test_paddle_rejects_unlocated_trailing_text():
    polygon = "".join(f"<|LOC_{n}|>" for n in [0, 0, 100, 0, 100, 100, 0, 100])
    with pytest.raises(ValueError, match="trailing text"):
        _parse_paddle_spotting(f"First{polygon}Unlocated second line", 0)


@pytest.mark.parametrize("model,profile", [
    ("oxr", "oxr"), ("SoMarkAI/OXR-1.0", "oxr"), ("cstr/OXR-1.0-GGUF", "oxr"),
    ("warlockee/oxrl-nips-2026-ckpt-qwen2.5-3b", "generic"), ("boxr-ocr", "generic"),
])
def test_oxr_profile_matches_only_oxr_checkpoints(model, profile):
    assert resolve_profile(model).name == profile


def test_oxr_profile_sends_the_native_requests():
    ocr = OCRProcessor(model="SoMarkAI/OXR-1.0")
    assert ocr.crop_prompt == "Recognize the content of the image."
    assert ocr.page_prompt == "Recognize the whole page content of the image."
    assert ocr.client.image_first and ocr.temperature == 0.0
    assert ocr.client.generation_options == {"top_p": 1.0}


def test_user_profile_file_adds_and_overrides_models(tmp_path, monkeypatch):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({
        "my-ocr": {"match": "^acme/", "image_first": True, "crop_prompt": "Read it.",
                   "sampling": {"top_p": 0.5}},
        "olmocr": {"match": "olmocr", "temperature": 0.3},
    }), encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL_PROFILES_FILE", str(path))

    mine = resolve_profile("ACME/reader-2")
    assert (mine.name, mine.crop_prompt, mine.sampling) == ("my-ocr", "Read it.", (("top_p", 0.5),))
    assert resolve_profile("allenai/olmocr-2-7b").temperature == 0.3
    assert resolve_profile("SoMarkAI/OXR-1.0").name == "oxr"


def test_user_profile_file_rejects_unknown_fields(tmp_path, monkeypatch):
    path = tmp_path / "profiles.json"
    path.write_text('{"bad": {"temprature": 0.2}}', encoding="utf-8")
    monkeypatch.setenv("LLM_MODEL_PROFILES_FILE", str(path))
    with pytest.raises(ValueError, match="temprature"):
        resolve_profile("anything")


def test_glm_ocr_profile_sends_native_prompt_and_vllm_sampling():
    ocr = OCRProcessor(model="zai-org/GLM-OCR")
    assert ocr.profile.name == "glm-ocr"
    assert ocr.page_prompt == ocr.crop_prompt == "Text Recognition:"
    assert ocr.client.image_first
    assert ocr.client.generation_options == {"top_k": 1, "repetition_penalty": 1.1}


async def test_extension_sampling_travels_in_extra_body():
    from pdf_ocr.inference import LLMConfig, OpenAICompatibleClient
    create = AsyncMock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="text"))]))
    sdk = SimpleNamespace(with_options=lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    client = OpenAICompatibleClient(
        LLMConfig(api_base="http://x/v1", model="m"), sdk_client=sdk,
        generation_options={"top_p": 0.5, "repetition_penalty": 1.1, "top_k": 1})
    png = base64.b64encode(bytes([0x89]) + b"PNG" + bytes([13, 10, 26, 10]) + bytes(24)).decode()
    await client.complete("p", png, model="m", timeout=5, max_tokens=8, temperature=0)
    kwargs = create.await_args.kwargs
    assert kwargs["top_p"] == 0.5
    assert kwargs["extra_body"] == {"repetition_penalty": 1.1, "top_k": 1}
    with pytest.raises(ValueError, match="best_of"):
        OpenAICompatibleClient(LLMConfig(api_base="http://x/v1", model="m"),
                               generation_options={"best_of": 2})


def test_profile_limits_sit_between_explicit_values_and_defaults():
    assert OCRProcessor(model="lightonai/LightOnOCR-3-4B").PAGE_TIMEOUT_S == 900
    assert OCRProcessor(model="lightonai/LightOnOCR-3-4B", page_timeout_s=30).PAGE_TIMEOUT_S == 30
    assert OCRProcessor(model="other").PAGE_TIMEOUT_S == OCRProcessor.PAGE_TIMEOUT_S
    assert PromptedGroundedOCR(model="lightonai/LightOnOCR-3-4B").timeout_s == 900
    assert PromptedGroundedOCR(model="other").timeout_s == 240
