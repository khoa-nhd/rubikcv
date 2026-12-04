"""Gripping hands for the synthetic renderer: palms on two opposite side faces, four fingers of three
capsules each wrapping over one edge onto a neighbouring face, a thumb of three capsules on the face
opposite the fingers, and a forearm leaving towards the person. All capsules are in cube coordinates
and render as seg class 0 (KIND_HAND)."""
from __future__ import annotations

import numpy as np

from .look import SKIN_RGB

FINGER_SEGMENTS = 3
HALF = 1.5                                  # cube half size
_FINGER_SCALE = (0.95, 1.0, 0.95, 0.8)      # index, middle, ring, little: length
_FINGER_RADIUS = (1.0, 1.03, 0.97, 0.86)
_P_HANDS = (0.15, 0.20, 0.65)               # no hand, one hand, two hands
_P_WRAP = (0.45, 0.45, 0.10)                # fingers on the camera face / the back face / the top face
_P_FINGER_OFF = 0.2                         # a finger that stays on the edge instead of wrapping over
# The measured skin is what the camera saw after shading; the renderer shades the albedo again
# (ambient 0.5..0.85 + diffuse), so the albedo is the measured lit tone brightened by 1/0.9 with its
# chroma (distance from grey) raised by 25%.
_SKIN_ALBEDO = np.clip((lambda c: c.mean() + 1.25 * (c - c.mean()))(np.array(SKIN_RGB, float) / 0.9), 0, 255)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _skin(rng: np.random.Generator):
    """Per-hand skin tone around the measured one; returns a per-segment colour sampler."""
    tone = rng.uniform(0.85, 1.12)
    red = rng.uniform(-4.0, 12.0)
    base = _SKIN_ALBEDO * tone + np.array([red, 0.0, -0.5 * red])

    def seg(tip: bool = False):
        c = base * rng.uniform(0.94, 1.04) + rng.uniform(-3, 3, 3)
        if tip:
            c = c + np.array([6.0, -2.0, -2.0])
        c = np.clip(c, 0, 255)
        c[1] = min(c[1], c[0])
        c[2] = min(c[2], c[1])
        return tuple(int(round(v)) for v in c)
    return seg


def _cube_axes(pose):
    """(front, right, up_img, to_cam, down) in cube coordinates: the face normal most towards the camera,
    the cube axis closest to image-right, the one closest to image-up, and two camera directions."""
    to_cam = _unit(pose.R.T @ (-np.asarray(pose.t, float)))
    right_c = pose.R.T @ np.array([1.0, 0, 0])
    down_c = pose.R.T @ np.array([0, 1.0, 0])
    normals = np.vstack([np.eye(3), -np.eye(3)])
    front = normals[np.argmax(normals @ to_cam)]
    perp = normals[np.abs(normals @ front) < 0.5]
    right = perp[np.argmax(perp @ right_c)]
    perp2 = perp[np.abs(perp @ right) < 0.5]
    up = perp2[np.argmax(perp2 @ -down_c)]
    return front, right, up, to_cam, down_c


def _hand(rng, side: np.ndarray, wrap: np.ndarray, to_cam: np.ndarray, down: np.ndarray):
    from .gl import Capsule
    third = np.cross(side, wrap)
    def P(x, y, z):
        return x * side + y * third + z * wrap

    skin = _skin(rng)
    r = rng.uniform(0.34, 0.46)
    reach = rng.uniform(0.2, 0.8)
    tilt = rng.uniform(-0.25, 0.25)
    L1 = rng.uniform(1.6, 2.3)
    spacing = 2 * r * rng.uniform(1.0, 1.15)
    y0 = rng.uniform(-1.0, 1.0)
    order = rng.choice([-1.0, 1.0])
    out = []
    knuckles = []
    for j in range(4):
        rj = r * _FINGER_RADIUS[j] * rng.uniform(0.95, 1.05)
        sj = _FINGER_SCALE[j] * rng.uniform(0.95, 1.05)
        off = rj * 0.9
        y = y0 + order * (j - 1.5) * spacing
        j1 = np.array([HALF + off, y, HALF + off])                    # over the side/wrap edge
        d1 = _unit([-rng.uniform(0.1, 0.35), rng.uniform(-0.1, 0.1), 1.0])   # knuckle off the side
        kn = j1 - L1 * sj * d1
        rj_reach = 0.05 if rng.random() < _P_FINGER_OFF else reach * rng.uniform(0.8, 1.2)
        t = tilt + rng.uniform(-0.1, 0.1)
        j2 = j1 + 1.35 * sj * rj_reach * _unit([-1.0, t, 0.0])
        j3 = j2 + 1.1 * sj * rj_reach * _unit([-1.0, t, rng.uniform(0.0, 0.2)]) + np.array([0, 0, 1e-3])
        for a, b, tip in ((kn, j1, False), (j1, j2, False), (j2, j3, True)):
            out.append(Capsule(a=P(*a), b=P(*b), radius=float(rj * (0.92 if tip else 1.0)), rgb=skin(tip)))
        knuckles.append(kn)
    kn = np.array(knuckles)
    rp = rng.uniform(0.5, 0.7)
    zk = kn[:, 2].mean() - 0.2
    ylo, yhi = kn[:, 1].min(), kn[:, 1].max()
    palm = [(np.array([HALF + rp, yhi, zk]), np.array([HALF + rp, ylo, zk])),
            (np.array([HALF + rp, yhi - 0.3 * (yhi - ylo), zk - 1.3]),
             np.array([HALF + rp, ylo + 0.1 * (yhi - ylo), zk - 1.3]))]
    for a, b in palm:
        out.append(Capsule(a=P(*a), b=P(*b), radius=float(rp), rgb=skin()))
    # thumb: from the heel of the palm over the other edge onto the face opposite the fingers
    rt = r * rng.uniform(1.1, 1.3)
    offt = rt * 0.9
    yt = 0.5 * (ylo + yhi) + rng.uniform(-0.8, 0.8)
    b0 = np.array([HALF + rp, yt - 0.3 * order, zk - 0.9])
    tj1 = np.array([HALF + offt, yt, -(HALF + offt)])
    treach = rng.uniform(0.2, 0.9)
    dt = _unit([-1.0, rng.uniform(-0.5, 0.5), 0.0])
    tj2 = tj1 + 1.3 * treach * dt
    tj3 = tj2 + 1.0 * treach * _unit(dt + [0, 0, -rng.uniform(0.0, 0.2)]) - np.array([0, 0, 1e-3])
    for a, b, tip in ((b0, tj1, False), (tj1, tj2, False), (tj2, tj3, True)):
        out.append(Capsule(a=P(*a), b=P(*b), radius=float(rt * (0.92 if tip else 1.0)), rgb=skin(tip)))
    # forearm: from the heel of the palm, outwards, down the image and back towards the person
    heel = P(HALF + rp + 0.2, 0.5 * (ylo + yhi), zk - 1.8)
    down_perp = down - (down @ to_cam) * to_cam
    d = _unit(0.55 * side + 0.75 * _unit(down_perp) - 0.45 * to_cam)
    out.append(Capsule(a=heel, b=heel + rng.uniform(4.0, 7.0) * d, radius=float(rng.uniform(0.8, 1.0)),
                       rgb=skin()))
    return out


def sample_hands(rng: np.random.Generator, pose) -> list:
    """Capsules of 0, 1 or 2 hands gripping the cube as a person holds it towards a webcam."""
    n = int(rng.choice(3, p=_P_HANDS))
    if n == 0:
        return []
    front, right, up, to_cam, down = _cube_axes(pose)
    k = int(rng.choice(3, p=_P_WRAP))
    wrap = (front, -front, up)[k]
    sides = [right, -right] if n == 2 else [right if rng.random() < 0.5 else -right]
    out = []
    for s in sides:
        out += _hand(rng, s, wrap, to_cam, down)
    return out
