import { describe, it, expect } from 'vitest';
import { SOLVED, FACES, faceletsToStickers, stickerFaceletIndex, FACE_COLORS, STICKER_COLORS } from '../src/cubeModel.js';

describe('faceletsToStickers', () => {
  const st = faceletsToStickers(SOLVED);

  it('first sticker is U1 on cubie [-1,1,-1] facing +y', () => {
    expect(st[0]).toEqual({ cubie: [-1, 1, -1], normal: [0, 1, 0], face: 'U' });
  });

  it('has 54 entries, 9 per face colour', () => {
    expect(st).toHaveLength(54);
    for (const f of FACES) expect(st.filter((s) => s.face === f)).toHaveLength(9);
  });

  // Literals from src/rubikcv/cube/geometry.py sticker_centers(); cubie = center - 0.5*normal.
  const fromPython = {
    0: [-1.0, 1.5, -1.0], // U1
    8: [1.0, 1.5, 1.0], // U9
    9: [1.5, 1.0, 1.0], // R1
    18: [-1.0, 1.0, 1.5], // F1
    27: [-1.0, -1.5, 1.0], // D1
    36: [-1.5, 1.0, -1.0], // L1
    45: [1.0, 1.0, -1.5], // B1
    53: [-1.0, -1.0, -1.5], // B9
  };
  it.each(Object.entries(fromPython))('index %s matches geometry.py sticker center', (i, center) => {
    const s = st[Number(i)];
    const got = s.cubie.map((c, k) => c + 0.5 * s.normal[k]);
    expect(got).toEqual(center);
  });

  it('every (cubie, normal) pair is distinct and on the cube surface', () => {
    const keys = new Set(st.map((s) => `${s.cubie}|${s.normal}`));
    expect(keys.size).toBe(54);
    for (const s of st) {
      const k = s.normal.findIndex((v) => v !== 0);
      expect(s.cubie[k]).toBe(s.normal[k]);
    }
  });

  it('reads face letters from the facelet string', () => {
    const f = 'B' + SOLVED.slice(1);
    expect(faceletsToStickers(f)[0].face).toBe('B');
  });

  it('rejects malformed strings', () => {
    expect(() => faceletsToStickers('UUU')).toThrow();
  });
});

describe('stickerFaceletIndex', () => {
  it('is the inverse of faceletsToStickers', () => {
    faceletsToStickers(SOLVED).forEach((s, i) => {
      expect(stickerFaceletIndex(s.cubie, s.normal)).toBe(i);
    });
  });

  it('tolerates float noise from baked rotations', () => {
    expect(stickerFaceletIndex([-0.9999999, 1.0000001, -1], [1e-9, 0.99999999, -1e-12])).toBe(0);
  });

  it('returns -1 for an interior/invalid sticker', () => {
    expect(stickerFaceletIndex([0, 0, 0], [0, 1, 0])).toBe(-1);
  });
});

describe('FACE_COLORS', () => {
  it('uses the spec palette', () => {
    expect(FACE_COLORS).toEqual({
      U: '#F5F5F5', D: '#FFD500', F: '#009B48', B: '#0046AD', R: '#B71234', L: '#FF5800',
    });
  });
});

describe('STICKER_COLORS', () => {
  it('holds the 6 spec hexes', () => {
    expect(STICKER_COLORS).toEqual({
      W: '#F5F5F5', Y: '#FFD500', G: '#009B48', B: '#0046AD', R: '#B71234', O: '#FF5800',
    });
  });
});
