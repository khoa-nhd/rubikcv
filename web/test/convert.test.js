import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { cvPoseToThree } from '../src/convert.js';

const close = (a, b) => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 9));

describe('cvPoseToThree', () => {
  it('identity rotation, t=(0,0,10) -> position (0,0,-10)', () => {
    const { quaternion, position } = cvPoseToThree([1, 0, 0, 0], [0, 0, 10]);
    close(position.toArray(), [0, 0, -10]);
    close(quaternion.toArray(), [0, 0, 0, 1]);
  });

  it('+90 deg about CV y becomes -90 deg about Three y', () => {
    const s = Math.SQRT1_2;
    const { quaternion } = cvPoseToThree([s, 0, s, 0], [0, 0, 0]);
    const expected = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -Math.PI / 2);
    expect(Math.abs(quaternion.dot(expected))).toBeCloseTo(1, 9);
  });

  it('flips y and z of translation, keeps x', () => {
    const { position } = cvPoseToThree([1, 0, 0, 0], [1, 2, 3]);
    close(position.toArray(), [1, -2, -3]);
  });

  it('rotation matrix equals C*R*C for a general rotation', () => {
    const q = [0.8, 0.2, -0.4, 0.4];
    const n = Math.hypot(...q);
    const qn = q.map((v) => v / n);
    const { quaternion } = cvPoseToThree(qn, [0, 0, 0]);
    const R = new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion(qn[1], qn[2], qn[3], qn[0]));
    const C = new THREE.Matrix4().makeScale(1, -1, -1);
    const expected = C.clone().multiply(R).multiply(C);
    const got = new THREE.Matrix4().makeRotationFromQuaternion(quaternion);
    close(got.elements, expected.elements);
  });
});
