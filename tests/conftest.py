"""
Shared fixtures.

- `examples_dir` / `example_pdfs` — on-disk sample documents under examples/.
- `surya_aligner` — a real HybridAligner instance shared across the session
  (Surya model load is ~5s, so we only want to pay it once).
- `stub_ocr` — an OCRProcessor replacement that returns canned text without
  hitting an inference server, so tests can run offline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import fitz
import pytest

# Silence Surya's internal tqdm before any module loads it.
os.environ.setdefault("TQDM_DISABLE", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def inference_environment(monkeypatch):
    """Unit tests must not inherit a developer's live endpoint or credentials."""
    monkeypatch.setenv("LLM_API_BASE", "http://inference.test/v1")
    monkeypatch.setenv("LLM_MODEL", "test-vision")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL_PROFILE", raising=False)


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    d = ROOT / "examples"
    assert d.is_dir(), f"examples directory missing: {d}"
    return d


@pytest.fixture(scope="session")
def example_pdfs(examples_dir: Path) -> dict[str, Path]:
    names = ["digital.pdf", "hybrid.pdf", "handwritten.pdf"]
    paths = {n: examples_dir / n for n in names}
    missing = [n for n, p in paths.items() if not p.exists()]
    if missing:
        pytest.skip(f"example PDFs not found: {missing}")
    return paths


@pytest.fixture(scope="session")
def surya_aligner():
    """Load HybridAligner once per session — Surya init is expensive."""
    from pdf_ocr.core.aligner import HybridAligner
    return HybridAligner()


class _StubOCR:
    """
    Drop-in replacement for OCRProcessor.

    Returns a fixed list of lines for full-page OCR and a fixed string for
    crops. Also records every call so tests can assert on behaviour.
    """

    def __init__(self, page_lines: list[str] | None = None, crop_text: str = "recovered"):
        self.page_lines = page_lines or [
            "Section heading",
            "First paragraph of body text with several words.",
            "Second paragraph with more content to align.",
            "Closing line.",
        ]
        self.crop_text = crop_text
        self.page_calls = 0
        self.crop_calls = 0

    async def perform_ocr(self, image_base64: str) -> list[str]:
        self.page_calls += 1
        return list(self.page_lines)

    async def perform_ocr_on_crop(self, image_base64: str) -> str:
        self.crop_calls += 1
        return self.crop_text


@pytest.fixture
def stub_ocr():
    return _StubOCR()


@pytest.fixture
def make_stub_ocr():
    """Factory fixture for tests that need a customised stub."""
    return _StubOCR


@pytest.fixture
def scan_pdf(example_pdfs: dict[str, Path], tmp_path: Path) -> Path:
    """digital.pdf's first page as an image-only page: a scan with no text of its own."""
    path = tmp_path / "scan.pdf"
    with fitz.open(example_pdfs["digital.pdf"]) as src, fitz.open() as out:
        page = src[0]
        new = out.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, pixmap=page.get_pixmap(dpi=72))
        out.save(path)
    return path
