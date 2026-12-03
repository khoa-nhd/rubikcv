import { describe, it, expect } from 'vitest';
import { Quaternion, Scene, Vector3 } from 'three';
import { buildCube } from '../src/cubeMesh.js';
import { SOLVED } from '../src/cubeModel.js';

describe('buildCube', () => {
  it('adds a group with 26 cubies (integer pos) and 54 stickers to the scene', () => {
    const scene = new Scene();
    const view = buildCube(scene);
    expect(scene.children).toContain(view.group);
    expect(view.cubies).toHaveLength(26);
    for (const c of view.cubies) {
      expect(c.userData.pos.every((v) => [-1, 0, 1].includes(v))).toBe(true);
    }
    expect(view.stickers).toHaveLength(54);
    expect(new Set(view.stickers.map((s) => s.userData.facelet)).size).toBe(54);
  });

  it('shares geometry and one material per colour', () => {
    const view = buildCube(new Scene());
    expect(new Set(view.stickers.map((s) => s.geometry)).size).toBe(1);
    expect(new Set(view.stickers.map((s) => s.material)).size).toBe(6);
  });

  it('setState colours each sticker by its facelet index', () => {
    const view = buildCube(new Scene());
    const f = 'B' + SOLVED.slice(1);
    view.setState(f);
    const u1 = view.stickers.find((s) => s.userData.facelet === 0);
    expect(u1.material).toBe(view.assets.stickers.B);
    expect(u1.parent.userData.pos).toEqual([-1, 1, -1]);
  });

  it('setState follows baked rotations (clockwise U moves F1 sticker to L1 slot)', () => {
    const view = buildCube(new Scene());
    const f1 = view.stickers.find((s) => s.userData.facelet === 18);
    expect(f1.parent.userData.pos).toEqual([-1, 1, 1]);
    // Bake U: -90 deg about +y for the top layer (the way Task 12 will).
    const q = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), -Math.PI / 2);
    for (const c of view.cubies.filter((c) => c.userData.pos[1] === 1)) {
      c.position.applyQuaternion(q).round();
      c.quaternion.premultiply(q);
      c.userData.pos = c.position.toArray();
    }
    const facelets = SOLVED.slice(0, 36) + 'F' + SOLVED.slice(37); // L1 now shows F colour
    view.setState(facelets);
    expect(f1.parent.userData.pos).toEqual([-1, 1, -1]);
    expect(f1.userData.facelet).toBe(36);
    expect(f1.material).toBe(view.assets.stickers.F);
    expect(new Set(view.stickers.map((s) => s.userData.facelet)).size).toBe(54);
  });
});
