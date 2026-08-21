"""Shared click-acc helpers: same definition as eval_text_click_acc.py."""

from __future__ import annotations

import re

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_COORD_RE = re.compile(
    r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)


def parse_click_xy(text: str):
    """Parse a predicted click. Returns (x, y) or None."""
    text = text or ""
    block = _ANSWER_RE.findall(text)
    haystack = block[-1] if block else text
    matches = list(_COORD_RE.finditer(haystack))
    if not matches:
        return None
    return float(matches[-1].group(1)), float(matches[-1].group(2))


def point_in_bbox(xy, box) -> bool:
    if xy is None or not isinstance(box, (list, tuple)) or len(box) < 4:
        return False
    x, y = xy
    xmin, ymin, xmax, ymax = (float(v) for v in box[:4])
    return xmin <= x <= xmax and ymin <= y <= ymax
