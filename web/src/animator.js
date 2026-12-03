// Live animation of the 3D cube (spec "Hiển thị 3D" → "Độ mượt"); pure logic, no WebGL.
//
// LayerAnimator drives one layer at a time in the cube group's local (cube) frame:
// - setTarget(face|null, angleDeg): the displayed angle follows the latest `turn` event with
//   exponential smoothing (τ = 40 ms). Angles use the event convention: positive = clockwise
//   seen from the face = rotation of −angle about the face's outward normal.
//   Angles are unwrapped (the recognizer may report 270 or 360), so "rest" means the multiple
//   of 360° nearest the displayed angle: a null target settles there (τ = 40 ms), and switching
//   to another face first brings the old layer there quickly (τ = 15 ms, snapped within 0.5°)
//   before grabbing the new layer. Either way the layer never unwinds a full turn.
// - commit(move): animates from the displayed angle to the move angle plus the multiple of 360°
//   nearest the displayed angle (so 270 -> R' ends at 270, F2 from -60 ends at -180) in 90 ms
//   (ease-out), then bakes it into the cubies (integer positions, exact quarter-turn
//   orientations). Commits are queued; one tick may finish several, and when more than two are
//   waiting the older ones are baked at once so the cube catches up. flush() bakes them all.
//   Starting a commit drops a pending target of the same face so a late `turn` value cannot
//   re-turn the baked layer.
// - setState(facelets, reason): finishes pending commits, recolours from the un-turned layout
//   (the partial angle is kept). reason "reset"/"scan" also returns every cubie to its home
//   transform (colours alone would look the same; this just clears accumulated transforms).
import { Matrix4, Quaternion, Vector3 } from 'three';
import { NORMALS, applyMove, parseMove } from './cubeModel.js';

export const TURN_TAU_MS = 40;
export const RETURN_TAU_MS = 15;
export const COMMIT_MS = 90;
export const POSE_TAU_MS = 50;
export const DEMO_TURN_MS = 200;
const SETTLE_DEG = 0.5; // old layer snapped to 0 below this when switching face
const REST_DEG = 0.01; // layer released below this once the target is null

const alpha = (dt, tau) => 1 - Math.exp(-dt / tau);
const easeOut = (u) => 1 - (1 - u) ** 3;
const axisIndex = (face) => NORMALS[face].findIndex((v) => v !== 0);
const nearestTurn = (deg) => 360 * Math.round(deg / 360) + 0; // rest angle nearest `deg`
export const MAX_QUEUED = 2;

/** Rotation of a layer of `face` displayed at `angleDeg` (event convention). */
export function layerRotation(face, angleDeg) {
  return new Quaternion().setFromAxisAngle(new Vector3(...NORMALS[face]), (-angleDeg * Math.PI) / 180);
}

/** Snap a quaternion that is (numerically) one of the 24 cube rotations to it exactly. */
function snapRotation(q) {
  const m = new Matrix4().makeRotationFromQuaternion(q);
  m.elements.forEach((v, i) => { m.elements[i] = Math.round(v) + 0; });
  return q.setFromRotationMatrix(m);
}

export class LayerAnimator {
  constructor(view) {
    this.view = view;
    this.home = new Map(view.cubies.map((c) => [c, [...c.userData.pos]]));
    this.face = null; // layer currently grabbed (displayed), or null
    this.displayedAngle = 0;
    this.target = { face: null, angle: 0 };
    this.layer = []; // [{cubie, position, quaternion}] transforms at displayed angle 0
    this.queue = [];
    this.anim = null; // running commit {move, from, to, t}
  }

  get busy() {
    return this.anim !== null || this.queue.length > 0;
  }

  setTarget(face, angleDeg) {
    if (face !== null && !(face in NORMALS)) throw new Error(`bad face '${face}'`);
    this.target = face === null ? { face: null, angle: 0 } : { face, angle: angleDeg };
  }

  commit(move) {
    parseMove(move); // validate now, not mid-animation
    this.queue.push(move);
  }

  /** Bake every pending commit immediately (e.g. after a long pause). */
  flush() {
    while (this.busy) this._bakeNext();
  }

  tick(dtMs) {
    let dt = Math.max(0, dtMs);
    while (this.queue.length > MAX_QUEUED) this._bakeNext();
    for (;;) {
      if (!this.anim && this.queue.length) this._startCommit(this.queue.shift());
      if (!this.anim) break;
      const a = this.anim;
      const used = Math.min(dt, COMMIT_MS - a.t);
      a.t += used;
      dt -= used;
      if (a.t < COMMIT_MS) {
        this._show(a.from + (a.to - a.from) * easeOut(a.t / COMMIT_MS));
        return;
      }
      this._bake();
    }
    this._smooth(dt);
  }

  setState(facelets, reason) {
    this.flush();
    if (reason === 'reset' || reason === 'scan') {
      this._release();
      this.target = { face: null, angle: 0 };
      for (const [c, home] of this.home) {
        c.position.set(...home);
        c.quaternion.identity();
        c.userData.pos = [...home];
      }
      this.view.setState(facelets);
      return;
    }
    const angle = this.displayedAngle;
    if (this.face) this._show(0); // stickers' normals must be axis-aligned for setState
    this.view.setState(facelets);
    if (this.face) this._show(angle);
  }

  _startCommit(move) {
    const { face, angle } = parseMove(move);
    if (this.face !== face) {
      this._release();
      this._grab(face);
    }
    const from = this.displayedAngle;
    const to = angle + nearestTurn(from - angle);
    this.anim = { move, from, to, t: 0 };
    if (this.target.face === face) this.target = { face: null, angle: 0 };
  }

  _bakeNext() {
    if (!this.anim) this._startCommit(this.queue.shift());
    this._bake();
  }

  _bake() {
    const { move, to } = this.anim;
    this._show(to);
    for (const { cubie } of this.layer) {
      cubie.position.set(...cubie.position.toArray().map((v) => Math.round(v) + 0));
      snapRotation(cubie.quaternion);
      cubie.userData.pos = cubie.position.toArray();
    }
    this.view.facelets = applyMove(this.view.facelets, move);
    this.layer = [];
    this.face = null;
    this.displayedAngle = 0;
    this.anim = null;
  }

  _smooth(dt) {
    const { face, angle } = this.target;
    if (this.face === null) {
      if (face === null) return;
      this._grab(face);
    }
    const switching = face !== null && face !== this.face;
    const goal = face === this.face ? angle : nearestTurn(this.displayedAngle);
    const a = this.displayedAngle + (goal - this.displayedAngle) * alpha(dt, switching ? RETURN_TAU_MS : TURN_TAU_MS);
    if (face !== this.face && Math.abs(a - goal) < (switching ? SETTLE_DEG : REST_DEG)) {
      // time the decay took to reach the threshold; the rest of dt turns the new layer
      const gap = Math.abs(this.displayedAngle - goal);
      const spent = switching ? RETURN_TAU_MS * Math.log(Math.max(1, gap / SETTLE_DEG)) : dt;
      this._release(); // a whole number of turns looks the same as 0
      if (switching && dt > spent) this._smooth(dt - spent);
      return;
    }
    this._show(a);
  }

  _grab(face) {
    const k = axisIndex(face);
    const side = NORMALS[face][k];
    this.layer = this.view.cubies
      .filter((c) => c.userData.pos[k] === side)
      .map((c) => ({ cubie: c, position: c.position.clone(), quaternion: c.quaternion.clone() }));
    this.face = face;
    this.displayedAngle = 0;
  }

  _release() {
    if (this.face) this._show(0);
    this.layer = [];
    this.face = null;
    this.displayedAngle = 0;
  }

  _show(angleDeg) {
    const q = layerRotation(this.face, angleDeg);
    for (const { cubie, position, quaternion } of this.layer) {
      cubie.position.copy(position).applyQuaternion(q);
      cubie.quaternion.copy(quaternion).premultiply(q);
    }
    this.displayedAngle = angleDeg;
  }
}

/** Slerps an object's quaternion toward the latest pose (τ = 50 ms). */
export class PoseSmoother {
  constructor(object) {
    this.object = object;
    this.target = null;
  }

  setTarget(quaternion) {
    this.target = quaternion.clone();
  }

  tick(dtMs) {
    if (this.target) this.object.quaternion.slerp(this.target, alpha(Math.max(0, dtMs), POSE_TAU_MS));
  }
}

/** Keyboard demo (no backend): each pressed move ramps 0 → ±90° over 200 ms, then commits. */
export class KeyboardDemo {
  constructor(animator, onMove = () => {}) {
    this.animator = animator;
    this.onMove = onMove;
    this.queue = [];
    this.current = null; // {move, face, angle, t}
  }

  get busy() {
    return this.current !== null || this.queue.length > 0;
  }

  press(move) {
    parseMove(move);
    this.queue.push(move);
  }

  clear() {
    this.queue = [];
    if (this.current) this.animator.setTarget(null, 0);
    this.current = null;
  }

  tick(dtMs) {
    if (!this.current) {
      if (!this.queue.length || this.animator.busy) return;
      const move = this.queue.shift();
      this.current = { move, ...parseMove(move), t: 0 };
    }
    const c = this.current;
    c.t += Math.max(0, dtMs);
    if (c.t >= DEMO_TURN_MS) {
      this.animator.commit(c.move);
      this.onMove(c.move);
      this.current = null;
    } else {
      this.animator.setTarget(c.face, (c.angle * c.t) / DEMO_TURN_MS);
    }
  }
}
