// Pure cube logic (no WebGL): facelet layout ported from
// src/rubikcv/cube/geometry.py. Cube frame: +x=R, +y=U, +z=F, cubie units.
// Facelets: Kociemba URFDLB, 9 per face, row-major seen from outside.

export const FACES = 'URFDLB';
export const SOLVED = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

// Spec "Hiển thị 3D" sticker palette (sRGB hex).
export const STICKER_COLORS = {
  W: '#F5F5F5', Y: '#FFD500', G: '#009B48', B: '#0046AD', R: '#B71234', O: '#FF5800',
};

// Face letter -> sticker colour (U white, D yellow, F green, B blue, R red, L orange).
export const FACE_COLORS = {
  U: STICKER_COLORS.W, D: STICKER_COLORS.Y, F: STICKER_COLORS.G,
  B: STICKER_COLORS.B, R: STICKER_COLORS.R, L: STICKER_COLORS.O,
};

export const NORMALS = {
  U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
};

// (right, up) unit vectors of each face's sticker grid seen from outside — same as geometry.py _AXES.
const AXES = {
  U: [[1, 0, 0], [0, 0, -1]],
  R: [[0, 0, -1], [0, 1, 0]],
  F: [[1, 0, 0], [0, 1, 0]],
  D: [[1, 0, 0], [0, 0, 1]],
  L: [[0, 0, 1], [0, 1, 0]],
  B: [[-1, 0, 0], [0, 1, 0]],
};

// Fixed slot layout: index -> {cubie, normal}. Sticker center = cubie + 0.5*normal.
const SLOTS = [];
for (const f of FACES) {
  const n = NORMALS[f];
  const [right, up] = AXES[f];
  for (let i = 0; i < 9; i++) {
    const r = Math.floor(i / 3);
    const c = i % 3;
    const cubie = [0, 1, 2].map((k) => n[k] + (c - 1) * right[k] + (1 - r) * up[k]);
    SLOTS.push({ cubie, normal: [...n] });
  }
}

const key = (pos, normal) => `${pos.map(Math.round)}|${normal.map(Math.round)}`;
const INDEX = new Map(SLOTS.map((s, i) => [key(s.cubie, s.normal), i]));

/** Facelet index of the sticker on cubie `pos` facing `normal` (cube frame), or -1. */
export function stickerFaceletIndex(pos, normal) {
  const i = INDEX.get(key(pos, normal));
  return i === undefined ? -1 : i;
}

export function faceletsToStickers(facelets) {
  if (typeof facelets !== 'string' || facelets.length !== 54) {
    throw new Error(`facelets must be a 54-char string, got ${facelets}`);
  }
  return SLOTS.map((s, i) => ({ cubie: [...s.cubie], normal: [...s.normal], face: facelets[i] }));
}

// --- moves (spec "Quy ước"): X clockwise seen from X = -90 deg about X's outward normal ---
const MOVE_RE = /^([URFDLB])(['2]?)$/;
const SUFFIX_ANGLE = { '': 90, "'": -90, 2: 180 };

/** "R'" -> {face: 'R', angle: -90}; angle in the `turn` event convention (positive = clockwise). */
export function parseMove(move) {
  const m = MOVE_RE.exec(move);
  if (!m) throw new Error(`bad move '${move}'`);
  return { face: m[1], angle: SUFFIX_ANGLE[m[2]] };
}

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** One clockwise quarter turn about unit axis n (-90 deg): v' = (n·v)n - n×v. */
function quarterCw(n, v) {
  const d = dot(n, v);
  const c = cross(n, v);
  return [0, 1, 2].map((k) => d * n[k] - c[k] + 0); // +0 turns -0 into 0
}

/** Facelet string after one move (port of rubikcv.cube.model.apply_moves for a single move). */
export function applyMove(facelets, move) {
  const { face, angle } = parseMove(move);
  const n = NORMALS[face];
  const quarters = ((angle / 90) % 4 + 4) % 4;
  const out = facelets.split('');
  SLOTS.forEach((s, i) => {
    if (dot(s.cubie, n) !== 1) return; // not in the turning layer
    let { cubie, normal } = s;
    for (let q = 0; q < quarters; q++) {
      cubie = quarterCw(n, cubie);
      normal = quarterCw(n, normal);
    }
    out[INDEX.get(key(cubie, normal))] = facelets[i];
  });
  return out.join('');
}
