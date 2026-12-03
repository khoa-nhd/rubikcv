// Cube construction: 26 rounded black cubies with raised glossy stickers.
// Values from spec "Hiển thị 3D". No renderer import here (testable in node).
import {
  Color, ExtrudeGeometry, Group, Mesh, MeshPhysicalMaterial, Object3D, Quaternion, Shape, Vector3,
} from 'three';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import { FACES, FACE_COLORS, SOLVED, stickerFaceletIndex } from './cubeModel.js';

export const CUBIE_SIZE = 0.98;
export const CUBIE_RADIUS = 0.1;
export const BODY_COLOR = '#111111';
export const STICKER_SIZE = 0.86;
export const STICKER_RADIUS = 0.12;
export const STICKER_DEPTH = 0.01;
const STICKER_BEVEL = 0.004;

function roundedRectShape(size, radius) {
  const h = size / 2;
  const r = Math.min(radius, h);
  const s = new Shape();
  s.moveTo(-h + r, -h);
  s.lineTo(h - r, -h);
  s.quadraticCurveTo(h, -h, h, -h + r);
  s.lineTo(h, h - r);
  s.quadraticCurveTo(h, h, h - r, h);
  s.lineTo(-h + r, h);
  s.quadraticCurveTo(-h, h, -h, h - r);
  s.lineTo(-h, -h + r);
  s.quadraticCurveTo(-h, -h, -h + r, -h);
  return s;
}

function stickerGeometry() {
  // Bevel grows the outline by STICKER_BEVEL, so shrink the base shape to keep the 0.86 footprint.
  const inner = STICKER_SIZE - 2 * STICKER_BEVEL;
  const geo = new ExtrudeGeometry(roundedRectShape(inner, STICKER_RADIUS - STICKER_BEVEL), {
    depth: STICKER_DEPTH,
    bevelEnabled: true,
    bevelThickness: STICKER_BEVEL,
    bevelSize: STICKER_BEVEL,
    bevelSegments: 3,
    curveSegments: 8,
  });
  // Extrusion spans z in [-bevel, depth+bevel]; put its back face at z=0.
  geo.translate(0, 0, STICKER_BEVEL);
  return geo;
}

function createAssets() {
  const body = new MeshPhysicalMaterial({
    color: new Color(BODY_COLOR), roughness: 0.4, clearcoat: 0.3, clearcoatRoughness: 0.35,
  });
  const stickers = {};
  for (const f of FACES) {
    stickers[f] = new MeshPhysicalMaterial({
      // Color(hex) is parsed as sRGB and converted to linear (ColorManagement on by default).
      // Low envMapIntensity keeps the base colour saturated; the clearcoat still catches highlights.
      color: new Color(FACE_COLORS[f]), roughness: 0.25, clearcoat: 0.6, clearcoatRoughness: 0.1,
      envMapIntensity: 0.35,
    });
  }
  return {
    cubieGeometry: new RoundedBoxGeometry(CUBIE_SIZE, CUBIE_SIZE, CUBIE_SIZE, 5, CUBIE_RADIUS),
    stickerGeometry: stickerGeometry(),
    body,
    stickers,
  };
}

const Z = new Vector3(0, 0, 1);
const UNIT_NORMALS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

/** Current cube-frame normal of a sticker: its cubie-local normal rotated by the cubie's quaternion. */
export function currentNormal(sticker) {
  const n = new Vector3(...sticker.userData.normal).applyQuaternion(sticker.parent.quaternion);
  return [Math.round(n.x), Math.round(n.y), Math.round(n.z)];
}

export class CubeView {
  constructor() {
    this.assets = createAssets();
    this.group = new Group();
    this.group.name = 'cube';
    this.cubies = [];
    this.stickers = [];
    const { cubieGeometry, stickerGeometry: sg, body, stickers } = this.assets;
    const half = CUBIE_SIZE / 2 + 0.0005;

    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          if (x === 0 && y === 0 && z === 0) continue;
          const cubie = new Object3D();
          cubie.userData.pos = [x, y, z];
          cubie.position.set(x, y, z);
          const shell = new Mesh(cubieGeometry, body);
          shell.castShadow = true;
          shell.receiveShadow = true;
          cubie.add(shell);
          for (const n of UNIT_NORMALS) {
            const pos = [x, y, z];
            const k = n.findIndex((v) => v !== 0);
            if (pos[k] !== n[k]) continue; // only outward faces carry stickers
            const sticker = new Mesh(sg, stickers.U);
            const nv = new Vector3(...n);
            sticker.quaternion.copy(new Quaternion().setFromUnitVectors(Z, nv));
            sticker.position.copy(nv.multiplyScalar(half));
            sticker.castShadow = true;
            sticker.receiveShadow = true;
            sticker.userData.normal = [...n]; // in cubie-local frame
            cubie.add(sticker);
            this.stickers.push(sticker);
          }
          this.group.add(cubie);
          this.cubies.push(cubie);
        }
      }
    }
    this.setState(SOLVED);
  }

  /**
   * Recolour every sticker from a 54-char facelet string. Uses each cubie's current
   * userData.pos and each sticker's current (rotated) normal, so it stays valid
   * after layer turns have been baked into cubie transforms.
   */
  setState(facelets) {
    if (typeof facelets !== 'string' || facelets.length !== 54) {
      throw new Error(`facelets must be a 54-char string, got ${facelets}`);
    }
    for (const s of this.stickers) {
      const idx = stickerFaceletIndex(s.parent.userData.pos, currentNormal(s));
      if (idx < 0) throw new Error(`sticker not on surface: ${s.parent.userData.pos}`);
      s.userData.facelet = idx;
      const mat = this.assets.stickers[facelets[idx]];
      if (!mat) throw new Error(`unknown face letter '${facelets[idx]}' at ${idx}`);
      s.material = mat;
    }
    this.facelets = facelets;
  }
}

export function buildCube(scene) {
  const view = new CubeView();
  scene.add(view.group);
  return view;
}

