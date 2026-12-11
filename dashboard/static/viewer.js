// 3D view of one arm episode. Draws what the server sends: the MuJoCo scene's geoms placed under their bodies,
// and per-step body poses. Nothing here simulates anything.
import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';

const FLOOR = 0xdfe3e6;
const BACKGROUND = 0xeceef0;
const _geometryCache = new WeakMap();   // scene JSON -> [BufferGeometry per mesh], shared by both views

function meshGeometries(scene) {
  if (!_geometryCache.has(scene)) {
    _geometryCache.set(scene, scene.meshes.map((m) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(m.vertices, 3));
      g.setIndex(m.faces);
      g.computeVertexNormals();
      return g;
    }));
  }
  return _geometryCache.get(scene);
}

// MuJoCo quaternions are (w, x, y, z); three.js takes (x, y, z, w).
const quat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);

function material(rgba) {
  const [r, g, b, a] = rgba;
  return new THREE.MeshStandardMaterial({
    color: new THREE.Color(r, g, b), roughness: 0.62, metalness: 0.0,
    transparent: a < 1, opacity: a, depthWrite: a >= 1,
  });
}

function geomObject(geom, geoms) {
  const s = geom.size;
  let g;
  switch (geom.type) {
    case 'mesh': g = geoms[geom.mesh]; break;
    case 'box': g = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]); break;
    case 'sphere': g = new THREE.SphereGeometry(s[0], 24, 16); break;
    case 'cylinder': g = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2); break;
    case 'capsule': g = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2); break;
    default: return null;   // planes are replaced by the neutral floor
  }
  const o = new THREE.Mesh(g, material(geom.rgba));
  o.position.set(...geom.pos);
  o.quaternion.copy(quat(geom.quat));
  o.castShadow = true;
  o.receiveShadow = geom.type !== 'mesh';
  return o;
}

// MuJoCo free-camera convention (degrees; elevation < 0 looks down) -> camera position in the z-up world.
export function mujocoCameraPosition(cam) {
  const az = THREE.MathUtils.degToRad(cam.azimuth), el = THREE.MathUtils.degToRad(cam.elevation);
  const fwd = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
  return new THREE.Vector3(...cam.lookat).addScaledVector(fwd, -cam.distance);
}

export class ArmView {
  // canvas: <canvas>; scene: /api/scene JSON; camera: its `camera` block (MuJoCo convention)
  constructor(canvas, scene, camera) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 20);
    this.camera.up.set(0, 0, 1);
    this.camera.position.copy(mujocoCameraPosition(camera));
    this.target = new THREE.Vector3(...camera.lookat);
    this.camera.lookAt(this.target);

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c0c6, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.5, 0.9, 1.6);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.1, far: 4 });
    sun.shadow.bias = -0.0005;
    this.scene.add(sun);

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(3, 3),
      new THREE.MeshStandardMaterial({ color: FLOOR, roughness: 0.95 }));
    floor.receiveShadow = true;
    this.scene.add(floor);
    const grid = new THREE.GridHelper(1.6, 32, 0xc9cfd4, 0xd4d9dd);
    grid.rotation.x = Math.PI / 2;   // GridHelper lies in xz; the world floor is xy
    grid.position.z = 0.0005;
    this.scene.add(grid);

    const geoms = meshGeometries(scene);
    this.bodies = scene.bodies.map(() => { const b = new THREE.Group(); this.scene.add(b); return b; });
    this._owned = [];
    this._geoms = scene.geoms;
    this._objects = [];          // per scene geom index: its THREE.Mesh, or undefined for the floor plane
    for (const [i, geom] of scene.geoms.entries()) {
      const o = geomObject(geom, geoms);
      if (!o) continue;
      this._objects[i] = o;
      if (geom.type !== 'mesh') this._owned.push(o.geometry);
      this._owned.push(o.material);
      (geom.body >= 0 ? this.bodies[geom.body] : this.scene).add(o);
    }

    this._resize = new ResizeObserver(() => this.resize());
    this._resize.observe(canvas.parentElement);
    this.resize();
  }

  resize() {
    const p = this.canvas.parentElement;
    const w = p.clientWidth, h = p.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  // stepPoses: [[x, y, z, qw, qx, qy, qz] per body]
  setPose(stepPoses) {
    stepPoses.forEach((p, i) => {
      const b = this.bodies[i];
      if (!b) return;
      b.position.set(p[0], p[1], p[2]);
      b.quaternion.set(p[4], p[5], p[6], p[3]);
    });
    this.render();
  }

  // Per-episode colours ({scene geom index: rgba}, e.g. sorting's red or blue block); others keep the scene's.
  setColors(overrides = {}) {
    this._objects.forEach((o, i) => {
      if (!o) return;
      const [r, g, b, a] = overrides[i] || this._geoms[i].rgba;
      o.material.color.setRGB(r, g, b);
      o.material.opacity = a;
    });
    this.render();
  }

  render() { this.renderer.render(this.scene, this.camera); }

  dispose() {
    this._resize.disconnect();
    if (this.controls) this.controls.dispose();
    this._owned.forEach((x) => x.dispose());
    this.renderer.forceContextLoss();   // free the WebGL context now; browsers cap live contexts per page
    this.renderer.dispose();
  }
}

// One shared camera state: both views use view A's camera and orbit target; dragging either canvas moves both.
// Returns a cleanup that removes the window resize listener (call it before disposing the views).
export function linkCameras(viewA, viewB) {
  const views = viewB ? [viewA, viewB] : [viewA];
  if (viewB) viewB.camera = viewA.camera;
  const renderAll = () => views.forEach((v) => v.render());
  for (const v of views) {
    const c = new OrbitControls(viewA.camera, v.canvas);
    c.target = viewA.target;     // the same Vector3 object for every control
    c.enableDamping = false;
    c.minDistance = 0.2;
    c.maxDistance = 3;
    c.maxPolarAngle = Math.PI * 0.495;   // stay above the floor
    c.update();
    c.addEventListener('change', renderAll);
    v.controls = c;
  }
  window.addEventListener('resize', renderAll);
  return () => window.removeEventListener('resize', renderAll);
}

// Pose between two steps: positions lerped, orientations slerped (smooth playback below the 50 Hz control rate).
export function interpolatePoses(a, b, t) {
  if (!b || t <= 0) return a;
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  return a.map((p, i) => {
    const q = b[i];
    qa.set(p[4], p[5], p[6], p[3]);
    qb.set(q[4], q[5], q[6], q[3]);
    qa.slerp(qb, t);
    return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t, qa.w, qa.x, qa.y, qa.z];
  });
}
