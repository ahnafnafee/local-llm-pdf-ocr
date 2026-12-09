"""Math markup in OCR output becomes the plain text a reader would search for."""

import pytest

from pdf_ocr.utils.latex_text import latex_to_text


@pytest.mark.parametrize("raw,text", [
    (r"$ \textcircled{1} $ F.K approach", "① F.K approach"),
    (r"R $ a_{1} $", "R a₁"),
    (r"S $ \mid \underline{P K ( S )} \mid \dots $", "S | PK(S) | ..."),
    (r"$ x^{2} + y_n $", "x² + yₙ"),
    (r"(since it $ \therefore 1 ) $", "(since it ∴ 1)"),
    (r"R $ \bowtie $ S", "R ⋈ S"),
    (r"$ \frac{a}{b} $", "a/b"),
    (r"input $ \xleftarrow{mapped} $ output", "input ← mapped output"),
    (r"$ A \longleftrightarrow B \swarrow $", "A ↔ B ↙"),
    ("plain text, no markup", "plain text, no markup"),
    ("costs $5 and $6 today", "costs $5 and $6 today"),
])
def test_math_spans_become_unicode(raw, text):
    assert latex_to_text(raw) == text


def test_unknown_commands_outside_math_are_kept():
    assert latex_to_text(r"see \cite{x}") == r"see \cite{x}"


def test_scripts_without_unicode_forms_keep_their_letters():
    assert latex_to_text(r"$ x_{QZ} $") == "xQZ"
