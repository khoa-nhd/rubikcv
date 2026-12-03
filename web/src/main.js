// Scene setup: renderer, lights, environment, ground, controls. Renders SOLVED for now.
import {
  DirectionalLight, HemisphereLight, MathUtils, Mesh, NeutralToneMapping, PCFSoftShadowMap, PerspectiveCamera,
  PlaneGeometry, PMREMGenerator, Scene, ShadowMaterial, SRGBColorSpace, Vector3, WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { buildCube } from './cubeMesh.js';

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
const VIEW_DIR = new Vector3(4, 3.5, 5).normalize(); // +z side, slightly above/right
const FRAME_CENTER = new Vector3(0, -0.35, 0); // cube plus its contact shadow below
const FRAME_RADIUS = 2.85; // bounding sphere of the cube (r = 1.5·√3 ≈ 2.6) plus shadow
const FRAME_MARGIN = 1.15;

// Key light (casts the ground shadow) + soft fill.
// High and from back-left, so the soft contact shadow spills out to the front-right where the camera sees it.
const key = new DirectionalLight(0xffffff, 1.2);
key.position.set(-1.6, 10, -1.2);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024); // PCFSoft ignores shadow.radius; a lower res softens the edge
key.shadow.camera.left = -2.6;
key.shadow.camera.right = 2.6;
key.shadow.camera.top = 2.6;
key.shadow.camera.bottom = -2.6;
key.shadow.camera.near = 6;
key.shadow.camera.far = 16;
key.shadow.bias = -0.0005;
key.shadow.normalBias = 0.02;
scene.add(key);
scene.add(new HemisphereLight(0xffffff, 0x8a8f98, 0.25));

const ground = new Mesh(new PlaneGeometry(40, 40), new ShadowMaterial({ opacity: 0.33 }));
ground.rotation.x = -Math.PI / 2;
ground.position.y = -1.52; // just below the cube's bottom face (-1.49) for a contact shadow
ground.receiveShadow = true;
scene.add(ground);

const cube = buildCube(scene);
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

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// Handy for debugging in the browser console and for Task 12.
window.rubikcv = { scene, camera, renderer, controls, cube };
