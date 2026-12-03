"""Static geometry for the GL renderer: rounded cubies, dark cores, centre caps, hand capsules.

Every vertex carries (pos3, normal3, facelet_id, cubie, kind):
- facelet_id: the facelet (Kociemba index) whose coloured surface it belongs to, -1 otherwise;
- cubie: index into `cubie_centers()` (-1 = not part of the cube, e.g. a hand);
- kind: KIND_BODY (dark plastic), KIND_FACE (coloured plastic), KIND_RING (logo ring),
  KIND_HAND.
"""
from __future__ import annotations

import numpy as np

from ...cube.geometry import FACES, NORMALS, sticker_centers

KIND_BODY, KIND_FACE, KIND_RING, KIND_HAND = 0, 1, 2, 3
CAP_RADIUS = 0.32
CAP_LIFT = 0.012
RING_WIDTH = 0.03
RING_OUTER = 0.29          # ring spans [RING_OUTER - RING_WIDTH, RING_OUTER] of the cap radius
CORE_SINK = 0.1            # how far below the piece surface the dark core starts
_BEVEL_STEPS = 3
_CAP_SEGMENTS = 48

_FACE_AXES = {f: (np.roll(NORMALS[f], 1), np.roll(NORMALS[f], 2)) for f in FACES}


def cubie_centers() -> np.ndarray:
    """(26,3) cubie centres in cube coordinates, the core cubie excluded."""
    return np.array([p for p in np.ndindex(3, 3, 3) if p != (1, 1, 1)], float) - 1


def _facelet_lookup() -> dict[tuple[int, int, int, int, int, int], int]:
    out = {}
    for i, c in enumerate(sticker_centers()):
        n = NORMALS[FACES[i // 9]]
        cub = np.rint(c - 0.5 * n).astype(int)
        out[(*cub, *n.astype(int))] = i
    return out


def _grid_tris(n: int) -> np.ndarray:
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    b, c, d = a + 1, a + n, a + n + 1
    return np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])


def rounded_box(h: float, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Box of half-size h with edge radius r. Returns pos (V,3), normal (V,3), face (V,), tris (T,3)."""
    r = float(np.clip(r, 1e-4, h - 1e-4))
    core = h - r
    phi = np.radians(np.linspace(45, 0, _BEVEL_STEPS + 1))
    low = -core - r * np.tan(phi)
    ts = np.concatenate([low, -low[::-1]])
    n = len(ts)
    t1, t2 = np.meshgrid(ts, ts, indexing="ij")
    tri = _grid_tris(n)
    pos, nrm, face, tris = [], [], [], []
    for k, f in enumerate(FACES):
        nf = NORMALS[f]
        a, b = _FACE_AXES[f]
        p = t1.reshape(-1, 1) * a + t2.reshape(-1, 1) * b + h * nf
        q = np.clip(p, -core, core)
        d = p - q
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        tris.append(tri + len(pos) * n * n)
        pos.append(q + r * d)
        nrm.append(d)
        face.append(np.full(len(p), k))
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(face), np.concatenate(tris)


def _plain_box(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Axis-aligned box lo..hi: pos (24,3), normal (24,3), tris (12,3)."""
    pos, nrm, tris = [], [], []
    for f in FACES:
        nf = NORMALS[f]
        k = int(np.argmax(np.abs(nf)))
        ia, ib = [x for x in range(3) if x != k]
        for s1, s2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
            p = np.empty(3)
            p[k] = hi[k] if nf[k] > 0 else lo[k]
            p[ia] = (lo, hi)[s1][ia]
            p[ib] = (lo, hi)[s2][ib]
            pos.append(p)
            nrm.append(nf)
        base = len(pos) - 4
        tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
    return np.array(pos), np.array(nrm), np.array(tris)


def _disc(r0: float, r1: float, segs: int) -> tuple[np.ndarray, np.ndarray]:
    """Annulus r0..r1 in the plane (2D points (V,2), tris)."""
    ang = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], 1)
    pts = np.concatenate([ring * r0, ring * r1])
    i = np.arange(segs)
    j = (i + 1) % segs
    tris = np.concatenate([np.stack([i, j, j + segs], 1), np.stack([i, j + segs, i + segs], 1)])
    return pts, tris


class _Builder:
    def __init__(self):
        self.verts: list[np.ndarray] = []
        self.tris: list[np.ndarray] = []
        self.n = 0

    def add(self, pos, nrm, fid, cubie, kind, tris):
        m = len(pos)
        attr = np.column_stack([
            pos, nrm,
            np.broadcast_to(np.asarray(fid, float), (m,)),
            np.full(m, float(cubie)),
            np.broadcast_to(np.asarray(kind, float), (m,)),
        ])
        self.verts.append(attr)
        self.tris.append(np.asarray(tris) + self.n)
        self.n += m

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.concatenate(self.verts).astype("f4"),
                np.concatenate(self.tris).astype("i4"))


def cube_mesh(seam_gap: float, bevel: float) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved vertices (V,9) f4 [pos3, nrm3, fid, cubie, kind] and triangles (T,3) i4."""
    h = (1.0 - seam_gap) / 2
    lookup = _facelet_lookup()
    bpos, bnrm, bface, btris = rounded_box(h, bevel)
    face_n = np.array([NORMALS[f] for f in FACES]).astype(int)
    out = _Builder()
    for ci, c in enumerate(cubie_centers()):
        ic = c.astype(int)
        fid_face = np.array([lookup.get((*ic, *face_n[k]), -1) for k in range(6)])
        fid = fid_face[bface]
        kind = np.where(fid >= 0, KIND_FACE, KIND_BODY)
        out.add(bpos + c, bnrm, fid, ci, kind, btris)
        # dark core: touches the neighbours inside the cube, sunk under the outer surface
        lo = np.where(ic < 0, -(h - CORE_SINK), -0.5)
        hi = np.where(ic > 0, h - CORE_SINK, 0.5)
        cpos, cnrm, ctris = _plain_box(lo, hi)
        out.add(cpos + c, cnrm, -1, ci, KIND_BODY, ctris)
        if np.abs(ic).sum() == 1:  # centre piece: raised round cap with an (optional) logo ring
            k = int(np.flatnonzero((face_n == ic).all(1))[0])
            f = FACES[k]
            nf = NORMALS[f]
            a, b = _FACE_AXES[f]
            i = lookup[(*ic, *face_n[k])]
            top = c + (h + CAP_LIFT) * nf
            r_in = RING_OUTER - RING_WIDTH
            for r0, r1, kd in ((0.0, r_in, KIND_FACE), (r_in, RING_OUTER, KIND_RING),
                               (RING_OUTER, CAP_RADIUS, KIND_FACE)):
                p2, t = _disc(r0, r1, _CAP_SEGMENTS)
                p3 = top + p2[:, :1] * a + p2[:, 1:] * b
                out.add(p3, np.repeat(nf[None], len(p3), 0), i, ci, kd, t)
            # side wall, from just below the face to the cap top
            ang = np.linspace(0, 2 * np.pi, _CAP_SEGMENTS, endpoint=False)
            radial = np.cos(ang)[:, None] * a + np.sin(ang)[:, None] * b
            ring = CAP_RADIUS * radial
            bot = c + (h - 0.01) * nf + ring
            p3 = np.concatenate([bot, top + ring])
            s = _CAP_SEGMENTS
            j = np.arange(s)
            jn = (j + 1) % s
            t = np.concatenate([np.stack([j, jn, jn + s], 1), np.stack([j, jn + s, j + s], 1)])
            out.add(p3, np.concatenate([radial, radial]), i, ci, KIND_FACE, t)
    return out.build()


def capsule_mesh(a: np.ndarray, b: np.ndarray, radius: float,
                 segs: int = 24, rings: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Capsule (cylinder + hemispheres) from a to b; same vertex layout as `cube_mesh`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = b - a
    L = np.linalg.norm(ax)
    ax = ax / L if L > 1e-9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    # latitudes from the a-pole to the b-pole; the equator appears twice (a side, then b side)
    lat = np.concatenate([np.linspace(-np.pi / 2, 0, rings + 1), np.linspace(0, np.pi / 2, rings + 1)])
    end = np.concatenate([np.zeros(rings + 1), np.ones(rings + 1)])
    lon = np.linspace(0, 2 * np.pi, segs + 1)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    nrm = (np.cos(la)[..., None] * (np.cos(lo)[..., None] * u + np.sin(lo)[..., None] * v)
           + np.sin(la)[..., None] * ax)
    base = a + end[:, None, None] * (b - a)
    pos = base + radius * nrm
    tris = []
    n = segs + 1
    for i in range(len(lat) - 1):
        for j in range(segs):
            p = i * n + j
            tris += [[p, p + 1, p + n + 1], [p, p + n + 1, p + n]]
    out = _Builder()
    out.add(pos.reshape(-1, 3), nrm.reshape(-1, 3), -1, -1, KIND_HAND, np.array(tris))
    return out.build()
