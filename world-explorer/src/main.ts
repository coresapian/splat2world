import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createMovement } from './movement.js';

const $ = (id: string) => document.getElementById(id)!;
const params = new URLSearchParams(location.search);

type SceneCfg = { splat: string | null; splatFallbacks: string[]; mesh: string | null; collision: string | null; metadataUrl: string | null; label: string; sampleNote?: string };

// A URL taken from the query string may be relative or http(s).
// Anything with another scheme (javascript:, data:, file:, ...) is
// rejected: these parameters name scene files to fetch and render,
// and a script-bearing scheme in a shared link must never reach a
// loader. Returns null for a rejected value.
function safeSceneUrl(value: string | null): string | null {
  if (value === null || value === '') return value;
  const trimmed = value.trim();
  if (trimmed.startsWith('//') || trimmed.startsWith('\\')) {
    console.warn('Ignoring protocol-relative URL:', value);
    return null;
  }
  const scheme = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(trimmed);
  if (scheme && scheme[1].toLowerCase() !== 'http' && scheme[1].toLowerCase() !== 'https') {
    console.warn('Ignoring URL with disallowed scheme:', value);
    return null;
  }
  return value;
}

async function resolveScene(): Promise<SceneCfg> {
  const scene = safeSceneUrl(params.get('scene'));
  const out: SceneCfg = { splat: safeSceneUrl(params.get('splat')), splatFallbacks: [], mesh: safeSceneUrl(params.get('mesh')), collision: safeSceneUrl(params.get('collision')), metadataUrl: null, label: '' };
  if (scene) {
    if (/\.(ply|ksplat|splat|spz|sog|rad)$/i.test(scene.split(/[?#]/)[0])) { out.splat = scene; out.label = scene; }
    else {
      const base = scene.replace(/\/?$/, '/');
      // Web delivery order (measured, hybrid): .spz first - Spark
      // reads it natively and it is ~10x smaller than the raw .ply
      // (~250 MB per million splats), which stays as the fallback
      // for run folders that have no .spz copy.
      out.splat = out.splat || base + 'visuals/scene.spz';
      out.splatFallbacks = [base + 'visuals/scene.ply', base + 'visuals/scene.splat', base + 'visuals/scene.ksplat'];
      out.mesh = out.mesh === '' ? null : (out.mesh || base + 'geometry/high_quality_mesh.glb');
      out.collision = out.collision === '' ? null : (out.collision || base + 'geometry/collision_mesh.glb');
      out.metadataUrl = base + 'metadata.json'; out.label = scene;
    }
  } else {
    try {
      const response = await fetch('sample/manifest.json');
      if (!response.ok) throw new Error(`sample manifest: HTTP ${response.status}`);
      const m = await response.json();
      if (typeof m?.splat !== 'string' || !m.splat) throw new Error('sample manifest has no splat name');
      out.splat = 'sample/' + m.splat; out.label = m.label || m.splat; out.sampleNote = m.source;
    } catch { out.label = 'no scene'; }
  }
  return out;
}

const cfg = await resolveScene();
$('h-scene').textContent = cfg.label + (cfg.sampleNote ? ` (${cfg.sampleNote})` : '');

interface SceneMetadata { gaussian_count?: number; seed_pos?: string | number[]; seed_position?: string | number[] }
let metadata: SceneMetadata | null = null;
if (cfg.metadataUrl) { try { metadata = await (await fetch(cfg.metadataUrl)).json(); } catch {} }

function parseSeedPos(value: string | number[] | undefined): { x: number; y: number; z: number } | null {
  // The pipeline writes seed_pos as an "x,y,z" string (the
  // orchestrator's --seed-pos value); an array form is accepted too.
  if (Array.isArray(value) && value.length >= 3) {
    const [x, y, z] = value.map(Number);
    return [x, y, z].every(Number.isFinite) ? { x, y, z } : null;
  }
  if (typeof value === 'string') {
    const parts = value.split(',').map((p) => Number(p.trim()));
    if (parts.length >= 3 && parts.slice(0, 3).every(Number.isFinite)) {
      return { x: parts[0], y: parts[1], z: parts[2] };
    }
  }
  return null;
}

function isMesh(obj: THREE.Object3D): obj is THREE.Mesh {
  return (obj as THREE.Mesh).isMesh === true;
}

function disposeObject(root: THREE.Object3D) {
  root.traverse((o) => {
    if (isMesh(o)) {
      o.geometry?.dispose();
      const material = o.material as THREE.Material | THREE.Material[];
      if (Array.isArray(material)) material.forEach((m) => m.dispose());
      else material?.dispose();
    }
  });
}

function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

// --- three setup (glue only; rendering is three + Spark)
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setSize(innerWidth, innerHeight); renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
$('app').appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x87a5c4);
const camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(0, 1.6, 5); camera.up.set(0, 1, 0);
scene.add(new THREE.AmbientLight(0xffffff, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(20, 40, 10); scene.add(sun);
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); });

// --- Spark splat rendering: SparkRenderer + SplatMesh are real three.js objects in the same scene as the GLB meshes
const spark = new SparkRenderer({ renderer });
scene.add(spark);

const setProgress = (pct: number, msg?: string) => { $('bar').style.width = pct + '%'; if (msg) $('loadmsg').textContent = msg; };

let highQualityMesh: THREE.Object3D | null = null, collisionMesh: THREE.Object3D | null = null;
let splatMesh: SplatMesh | null = null;
interface WorldExplorerApi {
  THREE: typeof THREE;
  scene: THREE.Scene;
  camera: THREE.Camera;
  renderer: THREE.WebGLRenderer;
  sparkRenderer: SparkRenderer;
  splatMesh: SplatMesh | null;
  readonly highQualityMesh: THREE.Object3D | null;
  readonly collisionMesh: THREE.Object3D | null;
  setCollisionMesh(obj: THREE.Object3D | null): void;
  setHighQualityMesh(obj: THREE.Object3D | null): void;
}
const api: WorldExplorerApi = { THREE, scene, camera, renderer, sparkRenderer: spark, splatMesh: null, get highQualityMesh() { return highQualityMesh; }, get collisionMesh() { return collisionMesh; },
  setCollisionMesh(obj: THREE.Object3D | null) { if (collisionMesh && collisionMesh !== obj) { scene.remove(collisionMesh); disposeObject(collisionMesh); } collisionMesh = obj; if (obj) { obj.visible = false; if (!obj.parent) scene.add(obj); } },
  setHighQualityMesh(obj: THREE.Object3D | null) { if (highQualityMesh && highQualityMesh !== obj) { scene.remove(highQualityMesh); disposeObject(highQualityMesh); } highQualityMesh = obj; if (obj && !obj.parent) scene.add(obj); } };
(window as unknown as { __worldExplorer: WorldExplorerApi }).__worldExplorer = api;

const gltf = new GLTFLoader();
async function loadGlb(url: string | null, isCollision: boolean): Promise<THREE.Object3D | null> {
  if (!url) return null;
  try {
    const g = await gltf.loadAsync(url);
    const obj = g.scene as THREE.Object3D;
    if (isCollision) { obj.visible = false; collisionMesh = obj; }
    else {
      obj.traverse((o) => { if (isMesh(o)) o.material = new THREE.MeshStandardMaterial({ color: 0xcccccc, transparent: true, opacity: 0.35, wireframe: false }); });
      highQualityMesh = obj;
    }
    scene.add(obj); return obj;
  } catch (e) { console.warn('GLB not loaded (optional):', url, errorMessage(e)); return null; }
}

async function loadSplat(urls: string[]): Promise<SplatMesh> {
  let lastErr: any = null;
  for (const url of urls) {
    try {
      setProgress(5, 'Loading splat: ' + url);
      const mesh = new SplatMesh({ url, ...(params.get('paged') === '1' ? { paged: true } : {}), onProgress: (e: ProgressEvent) => { if (e.lengthComputable) setProgress(Math.round(100 * e.loaded / e.total), `Loading splat… ${Math.round(100 * e.loaded / e.total)}%`); } });
      // .splat files (antimatter15 format) keep the INRIA Y-down axis; Spark converts .ply
      // automatically but not .splat, so flip those 180 degrees around X to stand upright.
      if (/\.splat($|\?)/i.test(url)) mesh.rotation.x = Math.PI;
      scene.add(mesh);
      try {
        await mesh.initialized;
      } catch (e) {
        // A failed attempt must not stay in the scene: the fallback
        // below adds a second mesh, and the failed one would keep
        // rendering (or half-rendering) alongside it.
        scene.remove(mesh);
        (mesh as { dispose?: () => void }).dispose?.();
        throw e;
      }
      return mesh;
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error('no splat URL worked');
}

import type { MovementController } from './movement.js';

let movement: MovementController;
const meshButton = $('b-mesh') as HTMLButtonElement;
const splatButton = $('b-splat') as HTMLButtonElement;
function refreshMeshButtons() {
  // Runs once the mesh loads have settled (and once on the failure
  // path): before that, highQualityMesh/splatMesh do not yet say
  // what loaded, and the buttons kept whatever state the page
  // shipped with.
  if (highQualityMesh) {
    meshButton.textContent = 'Mesh (M)';
    meshButton.disabled = false;
    meshButton.classList.toggle('on', highQualityMesh.visible);
  } else {
    meshButton.textContent = 'Mesh (none loaded)';
    meshButton.disabled = true;
    ($('b-wire') as HTMLButtonElement).disabled = true;
  }
  splatButton.disabled = !splatMesh;
  splatButton.classList.toggle('on', !!splatMesh?.visible);
}

try {
  const meshP = Promise.all([loadGlb(cfg.mesh, false), loadGlb(cfg.collision, true)]);
  void meshP.then(refreshMeshButtons, refreshMeshButtons);
  splatMesh = await loadSplat([cfg.splat!, ...cfg.splatFallbacks].filter(Boolean));
  api.splatMesh = splatMesh;
  await meshP;
  const packed = splatMesh.packedSplats as { getNumSplats?: () => number } | undefined;
  const unpacked = (splatMesh as { splats?: { getNumSplats?: () => number } }).splats;
  const count = packed?.getNumSplats?.() || unpacked?.getNumSplats?.() || metadata?.gaussian_count;
  $('h-splats').textContent = count ? Number(count).toLocaleString() : 'unknown';

  let spawn = parseSeedPos(metadata?.seed_pos ?? metadata?.seed_position);
  if (!spawn) {
    try {
      const box = splatMesh.getBoundingBox(true);
      if (box && !box.isEmpty()) { const c = box.getCenter(new THREE.Vector3()); const size = box.getSize(new THREE.Vector3()); spawn = { x: c.x, y: box.max.y + Math.max(2, size.y * 0.25), z: c.z + Math.max(3, size.z * 0.25) }; camera.lookAt(c); }
    } catch {}
  }
  movement = createMovement({ camera, domElement: renderer.domElement, getCollisionMesh: () => collisionMesh, getHighQualityMesh: () => highQualityMesh, spawn, eyeHeight: 1.6 });
  if (params.get('mode') === 'walk') movement.setMode('walk');
  $('loading').style.display = 'none';
} catch (e) {
  $('loadmsg').textContent = 'Failed to load splat: ' + errorMessage(e); $('clickToPlay').textContent = 'Check the ?scene= URL and browser console.'; console.error(e);
  movement = createMovement({ camera, domElement: renderer.domElement, getCollisionMesh: () => collisionMesh, getHighQualityMesh: () => highQualityMesh, spawn: null, eyeHeight: 1.6 });
  refreshMeshButtons();
}

renderer.domElement.addEventListener('click', () => movement?.controls?.lock());

function setWire(on: boolean) { highQualityMesh?.traverse((o) => { if (isMesh(o)) (o.material as THREE.MeshStandardMaterial).wireframe = on; }); $('b-wire').classList.toggle('on', on); }
let wire = false;
function toggleMode() { const m = movement.getMode() === 'fly' ? 'walk' : 'fly'; movement.setMode(m); $('h-mode').textContent = m; }
($('b-mode') as HTMLButtonElement).onclick = toggleMode;
($('b-mesh') as HTMLButtonElement).onclick = () => { if (highQualityMesh) { highQualityMesh.visible = !highQualityMesh.visible; $('b-mesh').classList.toggle('on', highQualityMesh.visible); } };
($('b-wire') as HTMLButtonElement).onclick = () => { wire = !wire; setWire(wire); };
($('b-splat') as HTMLButtonElement).onclick = () => { if (splatMesh) { splatMesh.visible = !splatMesh.visible; $('b-splat').classList.toggle('on', splatMesh.visible); } };
addEventListener('keydown', (e) => {
  if (e.code === 'KeyF') toggleMode();
  if (e.code === 'KeyM') ($('b-mesh') as HTMLButtonElement).click();
  if (e.code === 'KeyN') ($('b-wire') as HTMLButtonElement).click();
  if (e.code === 'KeyB') ($('b-splat') as HTMLButtonElement).click();
});

// Demo fly-through (?demo=1): camera flies a slow circle around the scene centre without
// pointer lock — for recordings and kiosk-style display. Normal control is unaffected.
const demoMode = params.get('demo') === '1';
let demoCentre: THREE.Vector3 | null = null, demoRadius = 6, demoHeight = 3;
if (demoMode && splatMesh) { try { const box = splatMesh.getBoundingBox(true); if (!box.isEmpty()) { demoCentre = box.getCenter(new THREE.Vector3()); const s = box.getSize(new THREE.Vector3()); demoRadius = Math.max(3, Math.max(s.x, s.z) * 0.45); demoHeight = demoCentre.y + Math.max(1.5, s.y * 0.3); } } catch {} }
if (params.get('wire') === '1' && highQualityMesh) { wire = true; setWire(true); }

// In-page recording (?record=1&recordSeconds=18): captures the WebGL canvas itself
// (captureStream + MediaRecorder) and downloads the clip. It records whatever the
// page is doing; add ?demo=1 to record the demo fly-through.
// No operating-system screen permission needed. Canvas only — the HUD panel is DOM and
// is not in the clip. Sets window.__recordState for automation to poll.
if (params.get('record') === '1') {
  const parsedSeconds = Number(params.get('recordSeconds') ?? 18);
  const seconds = Number.isFinite(parsedSeconds) ? Math.min(60, Math.max(3, parsedSeconds)) : 18;
  (window as any).__recordState = 'arming';
  setTimeout(() => {
    try {
      const stream = (renderer.domElement as any).captureStream(60);
      const mime = ['video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((m) => (window as any).MediaRecorder?.isTypeSupported?.(m)) || '';
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime, videoBitsPerSecond: 12_000_000 } : { videoBitsPerSecond: 12_000_000 });
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
      rec.onstop = () => {
        const type = rec.mimeType || mime || 'video/webm';
        const blob = new Blob(chunks, { type });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'world-explorer-clip.' + (type.includes('mp4') ? 'mp4' : 'webm');
        document.body.appendChild(a); a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 10_000);
        (window as any).__recordState = 'downloaded:' + blob.size;
      };
      rec.start(500);
      (window as any).__recordState = 'recording:' + (rec.mimeType || mime);
      setTimeout(() => { try { rec.stop(); } catch {} }, seconds * 1000);
    } catch (e: any) { (window as any).__recordState = 'error:' + e.message; }
  }, 1500);
}

const clock = new THREE.Clock(); let frames = 0, fpsT = 0;
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (demoMode && demoCentre) { const t = clock.elapsedTime * 0.12; camera.position.set(demoCentre.x + Math.cos(t) * demoRadius, demoHeight, demoCentre.z + Math.sin(t) * demoRadius); camera.lookAt(demoCentre); }
  else movement?.update(dt);
  renderer.render(scene, camera);
  frames++; fpsT += dt;
  if (fpsT >= 0.5) { $('h-fps').textContent = String(Math.round(frames / fpsT)); frames = 0; fpsT = 0;
    const p = camera.position; $('h-cam').textContent = `${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)}`;
    if (movement) { $('h-mode').textContent = movement.getMode(); $('h-speed').textContent = movement.getSpeed().toFixed(1) + ' /s'; } }
}
animate();
