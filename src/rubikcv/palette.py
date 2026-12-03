"""Default sticker colours (BGR) per face letter: the classifier's starting centres, the debug
overlay's outline colours and the synthetic renderer's paint (the binding palette)."""
from __future__ import annotations

COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "U": (245, 245, 245), "R": (40, 30, 200), "F": (60, 170, 20),
    "D": (30, 220, 240), "L": (20, 120, 250), "B": (170, 70, 10),
}
