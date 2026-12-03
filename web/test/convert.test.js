import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { cvPoseToThree } from '../src/convert.js';

const close = (a, b) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 9));
const C = new THREE.Matrix4().makeScale(1, -1, -1);

// Ruling R4: group rotation = C·R, position = C·t (p_three = C·(R·X + t)).
describe('cvPoseToThree', () => {
  it('identity rotation, t=(0,0,10) -> position (0,0,-10)', () => {
    const { position } = cvPoseToThree([1, 0, 0, 0], [0, 0, 10]);
    close(position.toArray(), [0, 0, -10]);
  });

  it('R=I gives a 180 deg rotation about x', () => {
    const { quaternion } = cvPoseToThree([1, 0, 0, 0], [0, 0, 0]);
    const expected = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
    expect(Math.abs(quaternion.dot(expected))).toBeCloseTo(1, 9);
  });

  it('generic rotation (Euler xyz 20,-35,10 deg) gives matrix C·R', () => {
    const d = Math.PI / 180;
    const qR = new THREE.Quaternion().setFromEuler(new THREE.Euler(20 * d, -35 * d, 10 * d, 'XYZ'));
    const { quaternion } = cvPoseToThree([qR.w, qR.x, qR.y, qR.z], [0, 0, 0]);
    const expected = C.clone().multiply(new THREE.Matrix4().makeRotationFromQuaternion(qR));
    close(new THREE.Matrix4().makeRotationFromQuaternion(quaternion).elements, expected.elements);
  });

  it('flips y and z of translation, keeps x', () => {
    const { position } = cvPoseToThree([1, 0, 0, 0], [1, 2, 3]);
    close(position.toArray(), [1, -2, -3]);
  });

  it('maps cube points like C·(R·X + t)', () => {
    const qn = [0.8, 0.2, -0.4, 0.4].map((v, _, a) => v / Math.hypot(...a));
    const t = [0.3, -0.7, 9];
    const { quaternion, position } = cvPoseToThree(qn, t);
    const X = new THREE.Vector3(0.5, -1.2, 1.5);
    const cv = X.clone().applyQuaternion(new THREE.Quaternion(qn[1], qn[2], qn[3], qn[0])).add(new THREE.Vector3(...t));
    close(X.clone().applyQuaternion(quaternion).add(position).toArray(), [cv.x, -cv.y, -cv.z]);
  });
});
