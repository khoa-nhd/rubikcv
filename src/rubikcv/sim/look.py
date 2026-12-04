"""Appearance constants of the user's real cube, hands and room, measured from webcam clips.

How they were measured (round 1, 2026-12-04; script kept out of the repo, method reproduced here):
- Source: the 24 known-state clips in data/clips_archive/old_1204/reset2 (640x480 webcam, the cube held
  at chest height), 12 frames per clip evenly spread over the clip.
- Cube region per frame: in the chest-height ROI (rows 180..480, cols 140..500), pixels with HSV
  S > 150 and V > 90 (only sticker plastic is that saturated there; skin and the shirt are not), opened
  3x3, dilated 9x9; the largest component's convex hull, eroded 5x5, is the cube region. It also holds
  the fingers lying on the cube, which is what gives the skin tones below.
- 3000 random hull pixels per frame (~430k in all), k-means (k=16, Lab, k-means++) on all of them.
  Each cluster centre is named by a fixed rule: chroma < 15 and L > 200 -> white (U); chroma < 40 and
  Lab hue in 45..75 deg -> skin; otherwise the nearest of the hue angles red 39, orange 50, yellow 103,
  green 132, blue -66 deg (the hues of the saturated clusters). The URFDLB letters follow the cube's
  standard scheme (U white, R red, F green, D yellow, L orange, B blue), as in `rubikcv.palette`.
- Each colour's value is the median RGB of the brighter half (by L) of its pixels: the face-lit
  appearance, since the renderer darkens faces turned away from the light by itself. White's brighter
  half is clipped by the camera (249, 249, 228), so white uses the median of all its pixels.
  The darker halves (the shadow side) were: U (239,224,200), R (108,30,24), F (78,163,48),
  D (194,191,28), L (215,82,11), B (34,52,112).
- Findings: green is a yellowish lime, white is cream, orange is very bright, blue is deep, red is dark.
  No cluster is near black: the darkest 3% of the cube region has a median of RGB (82,39,37) (red
  shadow), so the seams are thin dark lines between pillowed pieces, not a wide black body.
"""
from __future__ import annotations

# RGB, face letter -> measured sticker plastic colour (see above)
REAL_PALETTE_RGB: dict[str, tuple[int, int, int]] = {
    "U": (246, 235, 212), "R": (166, 38, 21), "F": (126, 222, 86),
    "D": (244, 241, 54), "L": (244, 133, 11), "B": (65, 107, 170),
}

# skin of the fingers on the cube: brighter-half median (lit) and darker-half median (shadow), RGB
SKIN_RGB: tuple[int, int, int] = (205, 174, 152)
SKIN_SHADOW_RGB: tuple[int, int, int] = (149, 105, 75)

# body plastic seen in the seams: a dark grey, not pure black (see the darkest-3% finding above)
BODY_RGB_RANGE: tuple[int, int] = (45, 110)

# the user's shirt behind the cube (median of a 50x30 shirt patch, clip02 frame 100), RGB
SHIRT_RGB: tuple[int, int, int] = (171, 163, 157)
