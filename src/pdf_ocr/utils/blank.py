"""Model-independent evidence for pages that carry no text."""

import base64
import io
import re

import cv2
import numpy as np
from PIL import Image


class PageMarks:
    """Marks large enough to be a character, apart from noise and specks.

    Contrast is measured against the local background with a noise-adaptive
    threshold, so shading and grain are not ink. A stroke must span about 0.6%
    of the page's longer edge: below a printed digit, above scanner dust.
    """

    def __init__(self, image):
        gray = np.asarray(image.convert("L"))
        height, width = gray.shape
        longest = max(height, width)
        if min(height, width) < 64:  # too small to judge: assume content
            self._marks = self._faint = np.ones_like(gray, dtype=bool)
            return
        scale = min(1.0, 256 / longest)
        small = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        background = cv2.resize(cv2.medianBlur(small, 31), (width, height),
                                interpolation=cv2.INTER_LINEAR)
        residual = gray.astype(np.int16) - background
        noise = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        # Bridge the pixel gaps inside faint or broken strokes.
        kernel = np.ones((max(2, round(longest * 0.003)),) * 2, np.uint8)
        contrast = np.abs(residual)
        minimum = max(5, longest * 0.006)
        self._marks = self._character_marks(contrast > min(48.0, max(16.0, 5 * noise)), kernel, minimum)
        self._faint = (contrast > max(5.0, 3.5 * noise)).astype(np.uint8)
        self._minimum = minimum

    @staticmethod
    def _character_marks(mask, kernel, minimum):
        closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        keep = extent >= minimum
        keep[0] = False
        return keep[labels]

    def __bool__(self) -> bool:
        return bool(self._marks.any())

    def supports(self, box) -> bool:
        """Check a detected line for character-sized marks, including faint strokes."""
        height, width = self._faint.shape
        window = np.s_[max(0, int(box[1] * height)):int(box[3] * height) + 1,
                       max(0, int(box[0] * width)):int(box[2] * width) + 1]
        if self._marks[window].any():
            return True
        faint = self._faint[window]
        return bool(faint.any() and self._character_marks(faint, np.ones((1, 1), np.uint8),
                                                          self._minimum).any())


def page_is_blank(image_base64: str, boxes=(), *, load_source=None) -> bool:
    """Check sparse rendered pages against source pixels when available."""
    try:
        with Image.open(io.BytesIO(base64.b64decode(image_base64))) as image:
            marks = PageMarks(image)
            if load_source is not None and image.format in ("JPEG", "PNG"):
                if np.count_nonzero(marks._marks) > marks._marks.size * 0.001:
                    return False
                with load_source() as source:
                    marks = PageMarks(source)
    except (OSError, RuntimeError, ValueError):
        return False
    return not marks and not any(marks.supports(box) for box in boxes)


_IMAGE = r"(?:the|this)\s+(?:\w+\s+)?(?:image|picture|photo|photograph)\b"
_NO_TEXT_REMARK = re.compile(
    rf"(?:there(?:\s+is|'s)\s+no\s+(?:\w+\s+){{0,3}}text\s+(?:\w+\s+){{0,3}}in\s+{_IMAGE}"
    rf"|no\s+(?:\w+\s+)?text\s+(?:(?:is|was)\s+)?(?:found|detected|visible|present)\s+in\s+{_IMAGE}"
    rf"|{_IMAGE}[^.\n]*?\b(?:(?:contains|has)\s+no\s+(?:\w+\s+){{0,3}}text"
    r"|does(?:\s+not|n't)\s+contain\s+any\s+(?:\w+\s+){0,3}text"
    r"|too\s+blurry\b[^.\n]*\btext)\b)",
    re.IGNORECASE,
)
_FIGURE_LINE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def is_no_text_remark(lines) -> bool:
    """True when the whole reply is the model saying that it saw no text."""
    text = " ".join(lines).strip()
    return len(text) <= 600 and _NO_TEXT_REMARK.match(text) is not None


def drop_non_text(lines):
    """Clean a reply for a page on which the detector found no text line.

    Removes no-text remarks, figure descriptions and bare rules. Any other
    text stays, because the detector can miss unusual lettering.
    """
    if is_no_text_remark(lines):
        return []
    kept = [line for line in lines
            if re.search(r"\w", line) and not _FIGURE_LINE.fullmatch(line.strip())]
    return lines if len(kept) == len(lines) else kept
