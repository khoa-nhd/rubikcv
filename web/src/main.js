// Scene setup (renderer, lights, environment, ground, controls) and the live loop:
// backend events -> LayerAnimator / PoseSmoother / Overlay, keyboard demo while offline.
import {
  DirectionalLight, Euler, HemisphereLight, MathUtils, Mesh, NeutralToneMapping, PCFSoftShadowMap, PerspectiveCamera,
  PlaneGeometry, PMREMGenerator, Quaternion, Scene, ShadowMaterial, SRGBColorSpace, Vector3, WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { buildCube } from './cubeMesh.js';
import { KeyboardDemo, LayerAnimator, PoseSmoother } from './animator.js';
import { EventClient, Overlay, routeEvent } from './client.js';
import { SOLVED } from './cubeModel.js';

const container = document.getElementById('app');

const renderer = new WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0); // transparent: CSS gradient shows through
renderer.outputColorSpace = SRGBColorSpace;
// Neutral (Khronos PBR Neutral) keeps sticker hues close to their sRGB hexes; ACES desaturated them.
renderer.toneMapping = NeutralToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = PCFSoftShadowMap;
container.appendChild(renderer.domElement);

const scene = new Scene();
const pmrem = new PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.7;
pmrem.dispose();

const camera = new PerspectiveCamera(30, 1, 0.1, 100);
// Default view = the webcam's: C maps the CV optical axis to Three's -z, so a camera on +z
// looking at the origin sees what the webcam sees (the pose translation is dropped for display).
const VIEW_DIR = new Vector3(0, 0, 1);
const FRAME_CENTER = new Vector3(0, 0, 0);
const FRAME_RADIUS = 2.85; // bounding sphere of the cube in any orientation (r = 1.5·√3 ≈ 2.6)
const FRAME_MARGIN = 1.15;

// Key light (casts the ground shadow) + soft fill.
// High and from back-left, so the soft shadow spills out to the front-right where the camera sees it.
const key = new DirectionalLight(0xffffff, 1.2);
key.position.set(-1.6, 10, -1.2);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024); // PCFSoft ignores shadow.radius; a lower res softens the edge
key.shadow.camera.left = -3;
key.shadow.camera.right = 3;
key.shadow.camera.top = 3;
key.shadow.camera.bottom = -3;
key.shadow.camera.near = 6;
key.shadow.camera.far = 16;
key.shadow.bias = -0.0005;
key.shadow.normalBias = 0.02;
scene.add(key);
scene.add(new HemisphereLight(0xffffff, 0x8a8f98, 0.25));

const ground = new Mesh(new PlaneGeometry(40, 40), new ShadowMaterial({ opacity: 0.33 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -2.65; // below the cube in any pose (it tilts with the real cube)
ground.receiveShadow = true;
scene.add(ground);

const cube = buildCube(scene);
// Until a pose arrives (and in demo mode) show the cube three-quarter on: U, F and R visible.
const DEFAULT_TILT = new Quaternion().setFromEuler(new Euler(MathUtils.degToRad(25), MathUtils.degToRad(-35), 0));
cube.group.quaternion.copy(DEFAULT_TILT);
camera.position.copy(FRAME_CENTER).addScaledVector(VIEW_DIR, 10);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.enablePan = false;
controls.minDistance = 5;
controls.maxDistance = 20;
controls.target.copy(FRAME_CENTER);

// Distance at which the framing sphere fits the narrower of the two view angles, with margin.
function fitDistance(aspect) {
  const vHalf = MathUtils.degToRad(camera.fov) / 2;
  const hHalf = Math.atan(Math.tan(vHalf) * aspect);
  return (FRAME_RADIUS * FRAME_MARGIN) / Math.sin(Math.min(vHalf, hHalf));
}

function resize() {
  const w = container.clientWidth;
  const h = container.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  // Re-fit along the current orbit direction so user rotation is kept.
  const dir = camera.position.clone().sub(controls.target);
  if (dir.lengthSq() < 1e-6) dir.copy(VIEW_DIR);
  camera.position.copy(controls.target).addScaledVector(dir.normalize(), fitDistance(camera.aspect));
  controls.maxDistance = Math.max(20, fitDistance(camera.aspect) * 2);
}
window.addEventListener('resize', resize);
resize();

function resetView() {
  controls.target.copy(FRAME_CENTER);
  camera.position.copy(FRAME_CENTER).addScaledVector(VIEW_DIR, fitDistance(camera.aspect));
  controls.update();
}

// --- live state ---------------------------------------------------------------------------
const animator = new LayerAnimator(cube);
const pose = new PoseSmoother(cube.group);
let client = null;
let demo = null;
const overlay = new Overlay(document.getElementById('overlay'), {
  onScan: () => client.send('start_scan'),
  onReset: () => {
    if (client.connected) {
      client.send('reset');
    } else {
      demo.clear();
      animator.setState(SOLVED, 'reset');
      overlay.clearMoves();
    }
  },
  onResetView: resetView,
});
demo = new KeyboardDemo(animator, (m) => overlay.addMove(m));
client = new EventClient(`ws://${location.hostname}:8765`, {
  onEvent: (ev) => routeEvent(ev, { animator, pose, overlay }),
  onConnection: (on) => {
    demo.clear();
    overlay.setConnected(on);
    if (!on) pose.setTarget(DEFAULT_TILT); // demo mode: back to the three-quarter view
  },
});
client.connect();

// Keyboard demo, only while no backend is connected: U R F D L B, Shift = prime.
window.addEventListener('keydown', (e) => {
  if (client.connected || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const face = e.key.toUpperCase();
  if (face.length !== 1 || !'URFDLB'.includes(face)) return;
  demo.press(e.shiftKey ? `${face}'` : face);
});

let last = performance.now();
renderer.setAnimationLoop((now) => {
  const raw = Math.max(now - last, 0);
  last = now;
  if (raw > 100) animator.flush(); // after a backgrounded tab, catch up instead of replaying
  const dt = Math.min(raw, 100);
  demo.tick(dt);
  animator.tick(dt);
  pose.tick(dt);
  controls.update();
  renderer.render(scene, camera);
});

// Handy for debugging in the browser console.
window.rubikcv = { scene, camera, renderer, controls, cube, animator, pose, client, demo };
