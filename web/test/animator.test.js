import { describe, it, expect } from 'vitest';
import { Quaternion, Scene, Vector3 } from 'three';
import { buildCube } from '../src/cubeMesh.js';
import { SOLVED, applyMove, parseMove } from '../src/cubeModel.js';
import { KeyboardDemo, LayerAnimator, PoseSmoother, DEMO_TURN_MS } from '../src/animator.js';

// Expected strings computed once with the Python model (rubikcv.cube.model.apply_moves).
const PY_R = 'UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB';
const PY_SEQ1 = 'UDRUUFLDDLRBLRLDFUDFFDFFDLRRDFBDULUFFBBRLBULBURLUBBRRB'; // R U R' U' F2 D L' B2
const PY_SEQ2 = 'RRBBUDLRBURDDRDRBDUBLUFFRBBBUURDDRFFDLFULFUUDLFFLBLLLF'; // U R2 F' D' L B

const applyAll = (f, seq) => seq.split(' ').reduce(applyMove, f);

function setup() {
  const view = buildCube(new Scene());
  const anim = new LayerAnimator(view);
  const byHome = new Map(view.cubies.map((c) => [String(c.userData.pos), c]));
  return { view, anim, cubie: (x, y, z) => byHome.get(String([x, y, z])) };
}

const materials = (view) => view.stickers.map((s) => s.material);
const angleDeg = (q) => (2 * Math.acos(Math.min(1, Math.abs(q.w))) * 180) / Math.PI;

describe('applyMove / parseMove (port of the Python model)', () => {
  it('matches Python apply_moves', () => {
    expect(applyMove(SOLVED, 'R')).toBe(PY_R);
    expect(applyAll(SOLVED, "R U R' U' F2 D L' B2")).toBe(PY_SEQ1);
    expect(applyAll(SOLVED, "U R2 F' D' L B")).toBe(PY_SEQ2);
  });

  it('parses moves with the event-angle convention (positive = clockwise)', () => {
    expect(parseMove('R')).toEqual({ face: 'R', angle: 90 });
    expect(parseMove("U'")).toEqual({ face: 'U', angle: -90 });
    expect(parseMove('F2')).toEqual({ face: 'F', angle: 180 });
    expect(() => parseMove('X')).toThrow();
  });
});

describe('LayerAnimator', () => {
  it('setTarget(R, 45) rotates the x=1 layer by 45 deg clockwise (−45 deg about +x)', () => {
    const { view, anim, cubie } = setup();
    anim.setTarget('R', 45);
    anim.tick(1000);
    expect(anim.displayedAngle).toBeCloseTo(45, 6);
    const expected = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), (-45 * Math.PI) / 180);
    for (const c of view.cubies) {
      if (c.userData.pos[0] === 1) {
        expect(Math.abs(c.quaternion.dot(expected))).toBeCloseTo(1, 9);
      } else {
        expect(c.quaternion.equals(new Quaternion())).toBe(true);
        expect(c.position.toArray()).toEqual(c.userData.pos);
      }
    }
    // clockwise R carries the UFR corner from front-top towards back-top: y stays > 0, z shrinks
    const p = cubie(1, 1, 1).position;
    expect(p.x).toBeCloseTo(1, 9);
    expect(p.y).toBeCloseTo(Math.SQRT2, 9);
    expect(p.z).toBeCloseTo(0, 9);
    // userData.pos is only updated by a bake
    expect(cubie(1, 1, 1).userData.pos).toEqual([1, 1, 1]);
  });

  it('smooths with tau = 40 ms', () => {
    const { anim } = setup();
    anim.setTarget('R', 60);
    anim.tick(40);
    expect(anim.displayedAngle).toBeCloseTo(60 * (1 - Math.exp(-1)), 6);
  });

  it('commit(R) completes within 90 ms and bakes UFR (1,1,1) into UBR (1,1,-1)', () => {
    const { view, anim, cubie } = setup();
    anim.commit('R');
    anim.tick(45);
    expect(anim.displayedAngle).toBeGreaterThan(45); // ease-out: past halfway at half time
    expect(anim.displayedAngle).toBeLessThan(90);
    anim.tick(55);
    expect(anim.displayedAngle).toBe(0);
    expect(anim.busy).toBe(false);
    expect(cubie(1, 1, 1).userData.pos).toEqual([1, 1, -1]);
    expect(cubie(1, 1, 1).position.toArray()).toEqual([1, 1, -1]);
    for (const c of view.cubies) {
      for (const v of [...c.userData.pos, ...c.position.toArray()]) {
        expect(Number.isInteger(v)).toBe(true);
        expect(Object.is(v, -0)).toBe(false);
      }
    }
    expect(view.facelets).toBe(PY_R);
    const before = materials(view);
    view.setState(PY_R); // the backend's state after R recolours nothing
    expect(materials(view)).toEqual(before);
  });

  it('a turn with face null after a commit does not undo the bake', () => {
    const { anim, cubie } = setup();
    anim.setTarget('R', 80);
    anim.tick(200);
    anim.commit('R');
    anim.tick(100);
    anim.setTarget(null, 0);
    anim.tick(500);
    expect(cubie(1, 1, 1).userData.pos).toEqual([1, 1, -1]);
    expect(cubie(1, 1, 1).position.toArray()).toEqual([1, 1, -1]);
    expect(anim.displayedAngle).toBe(0);
  });

  it("R U R' U' x6 via commit returns every cubie home with identity orientation", () => {
    const { view, anim } = setup();
    const home = view.cubies.map((c) => [...c.userData.pos]);
    for (let i = 0; i < 6; i++) for (const m of ['R', 'U', "R'", "U'"]) anim.commit(m);
    expect(anim.busy).toBe(true);
    for (let i = 0; i < 24; i++) anim.tick(100);
    expect(anim.busy).toBe(false);
    view.cubies.forEach((c, i) => {
      expect(c.userData.pos).toEqual(home[i]);
      expect(c.position.toArray()).toEqual(home[i]);
      expect(angleDeg(c.quaternion)).toBeCloseTo(0, 9);
    });
    expect(view.facelets).toBe(SOLVED);
  });

  it('queues commits: each one takes its own 90 ms', () => {
    const { view, anim } = setup();
    anim.commit('R');
    anim.commit('U');
    anim.tick(90);
    expect(anim.busy).toBe(true); // U still animating
    expect(anim.displayedAngle).toBe(0); // U just started from 0
    anim.tick(90);
    expect(anim.busy).toBe(false);
    expect(view.facelets).toBe(applyAll(SOLVED, 'R U'));
    // one long tick drains the whole queue too
    anim.commit("U'");
    anim.commit("R'");
    anim.tick(1000);
    expect(view.facelets).toBe(SOLVED);
  });

  it('picks 180 or -180 for a half turn, whichever is nearer the displayed angle', () => {
    const { anim } = setup();
    anim.setTarget('F', -60);
    anim.tick(1000);
    anim.commit('F2');
    anim.tick(30);
    expect(anim.displayedAngle).toBeLessThan(-60); // heading to -180, not +180
    anim.tick(60);

    const b = setup();
    b.anim.setTarget('F', 60);
    b.anim.tick(1000);
    b.anim.commit('F2');
    b.anim.tick(30);
    expect(b.anim.displayedAngle).toBeGreaterThan(60);
    b.anim.tick(60);

    // both end in the same baked state
    expect(anim.view.facelets).toBe(applyMove(SOLVED, 'F2'));
    expect(b.view.cubies.map((c) => c.userData.pos)).toEqual(anim.view.cubies.map((c) => c.userData.pos));
  });

  // The recognizer tracks unwrapped angles and commits k mod 4: 270 cw -> R', -270 -> R, ±360 -> cancel.
  function commitTrace(anim) {
    const trace = [];
    while (anim.busy) {
      anim.tick(10);
      if (anim.busy) trace.push(anim.displayedAngle);
    }
    return trace;
  }
  const monotonic = (xs) => xs.every((v, i) => i === 0 || (v - xs[i - 1]) * (xs[xs.length - 1] - xs[0]) >= -1e-9);

  it("an unwrapped 270 deg turn commits as R' without a reverse spin", () => {
    const { view, anim } = setup();
    anim.setTarget('R', 255);
    anim.tick(1000);
    anim.commit("R'");
    const trace = commitTrace(anim);
    expect(Math.min(...trace)).toBeGreaterThan(250);
    expect(monotonic(trace)).toBe(true);
    expect(trace.at(-1)).toBeCloseTo(270, 0);
    expect(view.facelets).toBe(applyMove(SOLVED, "R'"));
  });

  it('an unwrapped -270 deg turn commits as R without a reverse spin', () => {
    const { view, anim } = setup();
    anim.setTarget('R', -262);
    anim.tick(1000);
    anim.commit('R');
    const trace = commitTrace(anim);
    expect(Math.max(...trace)).toBeLessThan(-260);
    expect(monotonic(trace)).toBe(true);
    expect(view.facelets).toBe(applyMove(SOLVED, 'R'));
  });

  it('a turn cancelled at 360 deg settles at 360 instead of unwinding', () => {
    const { view, anim } = setup();
    anim.setTarget('U', 352);
    anim.tick(1000);
    anim.setTarget(null, 0);
    const seen = [];
    for (let i = 0; i < 100; i++) {
      anim.tick(10);
      if (anim.face) seen.push(anim.displayedAngle);
    }
    expect(Math.min(...seen)).toBeGreaterThan(350);
    expect(anim.face).toBe(null);
    expect(view.facelets).toBe(SOLVED);
    for (const c of view.cubies) {
      expect(c.position.toArray()).toEqual(c.userData.pos);
      expect(angleDeg(c.quaternion)).toBeCloseTo(0, 6);
    }
  });

  it('bakes all but the last two queued commits at once so the cube catches up', () => {
    const { view, anim } = setup();
    for (const m of ['R', 'U', 'F', 'D']) anim.commit(m);
    anim.tick(1);
    expect(view.facelets).toBe(applyAll(SOLVED, 'R U'));
    anim.flush();
    expect(anim.busy).toBe(false);
    expect(view.facelets).toBe(applyAll(SOLVED, 'R U F D'));
  });

  it('switching face while turned first returns the old layer to 0', () => {
    const { view, anim } = setup();
    anim.setTarget('R', 40);
    anim.tick(1000);
    anim.setTarget('U', 30);
    anim.tick(16);
    expect(anim.face).toBe('R');
    expect(Math.abs(anim.displayedAngle)).toBeLessThan(40);
    anim.tick(1000);
    expect(anim.face).toBe('U');
    expect(anim.displayedAngle).toBeCloseTo(30, 3);
    for (const c of view.cubies.filter((c) => c.userData.pos[1] !== 1)) {
      expect(c.quaternion.equals(new Quaternion())).toBe(true);
    }
  });

  it('setState mid-turn recolours from the un-turned layout and keeps the angle', () => {
    const { view, anim } = setup();
    anim.setTarget('R', 45);
    anim.tick(1000);
    anim.setState(PY_SEQ1, 'resync');
    expect(view.facelets).toBe(PY_SEQ1);
    expect(anim.displayedAngle).toBeCloseTo(45, 6);
  });

  it('setState with reason reset puts every cubie back home', () => {
    const { view, anim } = setup();
    anim.commit('R');
    anim.commit('U');
    anim.setTarget('F', 30);
    anim.setState(SOLVED, 'reset');
    expect(anim.busy).toBe(false);
    expect(anim.displayedAngle).toBe(0);
    for (const c of view.cubies) {
      expect(c.position.toArray()).toEqual(c.userData.pos);
      expect(c.quaternion.equals(new Quaternion())).toBe(true);
    }
    anim.tick(1000); // the stale F target was dropped
    expect(anim.displayedAngle).toBe(0);
  });
});

describe('PoseSmoother', () => {
  it('slerps toward the target with tau = 50 ms', () => {
    const obj = { quaternion: new Quaternion() };
    const ps = new PoseSmoother(obj);
    const target = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2);
    ps.setTarget(target);
    ps.tick(50);
    expect(angleDeg(obj.quaternion)).toBeCloseTo(90 * (1 - Math.exp(-1)), 6);
    ps.tick(2000);
    expect(Math.abs(obj.quaternion.dot(target))).toBeCloseTo(1, 9);
  });
});

describe('KeyboardDemo', () => {
  it('ramps the layer towards the move angle, then commits it', () => {
    const { view, anim } = setup();
    const seen = [];
    const demo = new KeyboardDemo(anim, (m) => seen.push(m));
    demo.press("R'");
    demo.press('U');
    let minAngle = 0;
    for (let t = 0; t < DEMO_TURN_MS; t += 16) {
      demo.tick(16);
      anim.tick(16);
      minAngle = Math.min(minAngle, anim.displayedAngle);
    }
    expect(minAngle).toBeLessThan(-30); // R' turns the other way
    for (let i = 0; i < 60; i++) {
      demo.tick(16);
      anim.tick(16);
    }
    expect(seen).toEqual(["R'", 'U']);
    expect(view.facelets).toBe(applyAll(SOLVED, "R' U"));
    expect(demo.busy).toBe(false);
  });
});
