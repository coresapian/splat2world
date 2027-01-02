import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createMovement } from './movement.js';
import { percentileBounds, frameView, orbitOffset, orbitAngles, clampPolar } from './framing.js';
import type { SubjectBounds, FrameView } from './framing.js';

const $ = (id: string) => document.getElementById(id)!;
const params = new URLSearchParams(location.search);

type SceneCfg = { splat: string | null; splatFallbacks: string[]; mesh: string | null; collision: string | null; metadataUrl: string | null; label: string; sampleNote?: string; sourceUrl: string | null };

// A URL taken from the query string may be relative or http(s).
// Anything with another scheme (javascript:, data:, file:, ...) is
// rejected: these parameters name scene files to fetch and render,
// and a script-bearing scheme in a shared link must never reach a
// loader. Returns null for a rejected value.
function safeSceneUrl(value: string | null): string | null {
  if (value === null || value === '') return value;
  // Reject ASCII C0/DEL control characters anywhere in the value:
  // browsers strip tabs and newlines before parsing schemes, which
  // could smuggle a "java<TAB>script:" scheme past a plain check.
  // Spaces are allowed: a relative path may legitimately contain
  // them ("my scene/visuals/scene.spz"), and the URL parser below
  // resolves the value against the page URL and exposes the real
  // protocol, which is what the scheme decision is made on.
  if (/[\u0000-\u001f\u007f]/.test(value)) {
    console.warn('Ignoring URL with control characters:', value);
    return null;
  }
  try {
    const parsed = new URL(value, location.href);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      console.warn('Ignoring URL with disallowed scheme:', value);
      return null;
    }
  } catch {
    console.warn('Ignoring malformed scene URL:', value);
    return null;
  }
  return value;
}

async function resolveScene(): Promise<SceneCfg> {
  const scene = safeSceneUrl(params.get('scene'));
  const out: SceneCfg = { splat: safeSceneUrl(params.get('splat')), splatFallbacks: [], mesh: safeSceneUrl(params.get('mesh')), collision: safeSceneUrl(params.get('collision')), metadataUrl: null, label: '', sourceUrl: null };
  if (scene) {
    if (/\.(ply|ksplat|splat|spz|sog|rad)$/i.test(scene)) { out.splat = scene; out.label = scene; }
    else {
      const base = scene.replace(/\/?$/, '/');
      // Lossless delivery order: the PLY master is the judged
      // default. SPZ is a lossy distribution copy and is only a
      // fallback when no PLY exists; when it is shown, the label
      // says so on screen (see distributionNote below).
      out.splat = out.splat || base + 'visuals/scene.ply';
      out.splatFallbacks = [base + 'web/scene.distribution.spz', base + 'visuals/scene.spz', base + 'visuals/scene.splat', base + 'visuals/scene.ksplat'];
      out.mesh = out.mesh === '' ? null : (out.mesh || base + 'geometry/high_quality_mesh.glb');
      out.collision = out.collision === '' ? null : (out.collision || base + 'geometry/collision_mesh.glb');
      out.metadataUrl = base + 'metadata.json'; out.label = scene;
    }
  } else {
    try {
      const m = await (await fetch('sample/manifest.json')).json();
      out.splat = 'sample/' + m.splat; out.label = m.label || m.splat; out.sampleNote = m.source; out.sourceUrl = safeSceneUrl(m.sourceUrl || null);
    } catch { out.label = 'no scene'; }
  }
  return out;
}

const cfg = await resolveScene();
$('h-scene').textContent = cfg.label + (/\.spz(\?|$)/i.test(cfg.splat || '')
  ? ' [lossy SPZ distribution copy, not the lossless PLY master]' : '');
if (cfg.sourceUrl) {
  const link = $('h-source') as HTMLAnchorElement;
  link.href = cfg.sourceUrl;
  // Break opportunities after each slash, so the link wraps at
  // path boundaries instead of mid-word.
  link.innerHTML = cfg.sourceUrl
    .replace(/^https?:\/\//, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/\//g, '/<wbr>');
  $('h-source-row').hidden = false;
}

let metadata: any = null;
if (cfg.metadataUrl) { try { metadata = await (await fetch(cfg.metadataUrl)).json(); } catch {} }

// --- brand faces: Paper (light) and Screen (dark), bible v1.1.
// The HUD tokens live in index.html; the scene background follows
// the same face so the splat sits on paper or on screen.
const THEME_BG = { dark: 0x090704, light: 0xefe4cd } as const;
type ThemeName = keyof typeof THEME_BG;
let theme: ThemeName = 'dark';
try {
  const saved = localStorage.getItem('splat2world-theme');
  if (saved === 'light' || saved === 'dark') theme = saved;
} catch { /* storage unavailable: Screen default */ }
let sceneRef: THREE.Scene | null = null;
function applyTheme(next: ThemeName) {
  theme = next;
  document.documentElement.dataset.theme = next;
  $('t-paper').classList.toggle('on', next === 'light');
  $('t-paper').setAttribute('aria-pressed', String(next === 'light'));
  $('t-screen').classList.toggle('on', next === 'dark');
  $('t-screen').setAttribute('aria-pressed', String(next === 'dark'));
  try { localStorage.setItem('splat2world-theme', next); } catch { /* storage unavailable */ }
  if (sceneRef) sceneRef.background = new THREE.Color(THEME_BG[next]);
}
($('t-hide') as HTMLButtonElement).onclick = () => {
  const hud = $('hud');
  const collapsed = hud.classList.toggle('collapsed');
  $('t-hide').textContent = collapsed ? '[ Show ]' : '[ Hide ]';
  $('t-hide').setAttribute('aria-expanded', String(!collapsed));
};
($('t-paper') as HTMLButtonElement).onclick = () => applyTheme('light');
($('t-screen') as HTMLButtonElement).onclick = () => applyTheme('dark');

// --- three setup (glue only; rendering is three + Spark)
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight);
$('app').appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(THEME_BG[theme]); sceneRef = scene; applyTheme(theme);
const camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, 0.1, 2000);
camera.position.set(0, 1.6, 5); camera.up.set(0, 1, 0);
scene.add(new THREE.AmbientLight(0xffffff, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 2); sun.position.set(20, 40, 10); scene.add(sun);
addEventListener('resize', () => { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight); });

// --- Spark splat rendering: SparkRenderer + SplatMesh are real three.js objects in the same scene as the GLB meshes
const spark = new SparkRenderer({ renderer });
scene.add(spark);

const setProgress = (pct: number, msg?: string) => { $('bar').style.width = pct + '%'; if (msg) $('loadmsg').textContent = msg; };

let highQualityMesh: THREE.Object3D | null = null, collisionMesh: THREE.Object3D | null = null;
let splatMesh: SplatMesh | null = null;
const api: any = { THREE, scene, camera, renderer, sparkRenderer: spark, splatMesh: null, get highQualityMesh() { return highQualityMesh; }, get collisionMesh() { return collisionMesh; },
  setCollisionMesh(obj: THREE.Object3D | null) { if (collisionMesh && collisionMesh !== obj) scene.remove(collisionMesh); collisionMesh = obj; if (obj) { obj.visible = false; if (!obj.parent) scene.add(obj); } },
  setHighQualityMesh(obj: THREE.Object3D | null) { if (highQualityMesh && highQualityMesh !== obj) scene.remove(highQualityMesh); highQualityMesh = obj; if (obj && !obj.parent) scene.add(obj); } };
(window as any).__worldExplorer = api;

const gltf = new GLTFLoader();
async function loadGlb(url: string | null, isCollision: boolean): Promise<THREE.Object3D | null> {
  if (!url) return null;
  try {
    const g = await gltf.loadAsync(url);
    const obj = g.scene as THREE.Object3D;
    if (isCollision) { obj.visible = false; collisionMesh = obj; }
    else {
      obj.traverse((o: any) => { if (o.isMesh) o.material = new THREE.MeshStandardMaterial({ color: 0xcccccc, transparent: true, opacity: 0.35, wireframe: false }); });
      highQualityMesh = obj;
    }
    scene.add(obj); return obj;
  } catch (e: any) { console.warn('GLB not loaded (optional):', url, e.message); return null; }
}

async function loadSplat(urls: string[]): Promise<SplatMesh> {
  let lastErr: any = null;
  for (const url of urls) {
    let mesh: SplatMesh | null = null;
    try {
      setProgress(5, 'Loading splat: ' + url);
      mesh = new SplatMesh({ url, ...(params.get('paged') === '1' ? { paged: true } : {}), onProgress: (e: ProgressEvent) => { if (e.lengthComputable) setProgress(Math.round(100 * e.loaded / e.total), `Loading splat… ${Math.round(100 * e.loaded / e.total)}%`); } });
      // .splat files (antimatter15 format) keep the INRIA Y-down axis; Spark converts .ply
      // automatically but not .splat, so flip those 180 degrees around X to stand upright.
      if (/\.splat($|\?)/i.test(url)) mesh.rotation.x = Math.PI;
      scene.add(mesh);
      await mesh.initialized;
      return mesh;
    } catch (e) {
      lastErr = e;
      // A failed attempt stays in the scene graph (and keeps its
      // buffers) unless removed here; retries piled the dead
      // meshes up in the scene.
      if (mesh) {
        scene.remove(mesh);
        (mesh as any).dispose?.();
      }
    }
  }
  throw lastErr || new Error('no splat URL worked');
}

let movement: any;
let subject: SubjectBounds | null = null;
let frame: FrameView | null = null;
try {
  const meshP = Promise.all([loadGlb(cfg.mesh, false), loadGlb(cfg.collision, true)]);
  splatMesh = await loadSplat([cfg.splat!, ...cfg.splatFallbacks].filter(Boolean));
  api.splatMesh = splatMesh;
  await meshP;
  const count = (splatMesh.packedSplats as any)?.getNumSplats?.() || (splatMesh.splats as any)?.getNumSplats?.() || metadata?.gaussian_count;
  $('h-splats').textContent = count ? Number(count).toLocaleString() : 'unknown';

  let spawn: any = null;
  const seed = metadata?.seed_pos || metadata?.seed_position;
  if (Array.isArray(seed) && seed.length === 3 && seed.every((n) => typeof n === 'number' && Number.isFinite(n))) {
    spawn = { x: seed[0], y: seed[1], z: seed[2] };
  }
  else if (typeof seed === 'string') {
    // The orchestrator writes seed_pos as a comma-joined string
    // ("0,1.6,0"), not an array; parse that form too or the seed
    // is silently ignored and the bounding-box spawn takes over.
    const parts = seed.split(',').map((p) => Number(p.trim()));
    if (parts.length === 3 && parts.every((n) => Number.isFinite(n))) {
      spawn = { x: parts[0], y: parts[1], z: parts[2] };
    }
  }
  // Subject bounds from sampled splat centres (percentiles, so
  // stray splats do not shrink the subject), falling back to the
  // full bounding box. The framing viewpoint fits those bounds in
  // the real field of view and aspect, portrait phones included.
  try {
    splatMesh.updateWorldMatrix(true, false);
    const ps: any = (splatMesh as any).packedSplats;
    if (ps?.forEachSplat) {
      const total = ps.getNumSplats?.() || 0;
      const stride = Math.max(1, Math.floor(total / 30000));
      const pts: [number, number, number][] = [];
      const v = new THREE.Vector3();
      let i = 0;
      ps.forEachSplat((_index: number, center: THREE.Vector3) => {
        if (i++ % stride === 0) {
          v.copy(center).applyMatrix4(splatMesh!.matrixWorld);
          pts.push([v.x, v.y, v.z]);
        }
      });
      const b = percentileBounds(pts);
      if (b && b.radius > 0) subject = b;
    }
  } catch { /* fall through to the bounding box */ }
  if (!subject) {
    try {
      const box = splatMesh.getBoundingBox(true);
      if (box && !box.isEmpty()) {
        const c = box.getCenter(new THREE.Vector3());
        const s = box.getSize(new THREE.Vector3());
        subject = {
          min: box.min.toArray() as [number, number, number],
          max: box.max.toArray() as [number, number, number],
          centre: c.toArray() as [number, number, number],
          size: s.toArray() as [number, number, number],
          radius: 0.5 * s.length(),
        };
      }
    } catch { /* no bounds: default spawn below */ }
  }
  if (!spawn && subject) {
    frame = frameView(subject, camera.fov, camera.aspect);
    spawn = { x: frame.position[0], y: frame.position[1], z: frame.position[2] };
  }
  movement = createMovement({ scene, camera, renderer, domElement: renderer.domElement, getCollisionMesh: () => collisionMesh, getHighQualityMesh: () => highQualityMesh, spawn, eyeHeight: 1.6 } as any);
  // Aim AFTER the camera is placed. Aiming before the movement
  // controller teleported it to the spawn left the subject below
  // the frame (the demo rendered tiny and off-centre).
  if (frame) {
    camera.position.set(frame.position[0], frame.position[1], frame.position[2]);
    camera.lookAt(frame.target[0], frame.target[1], frame.target[2]);
    movement.setSpawn(spawn);
  } else if (subject) {
    camera.lookAt(subject.centre[0], subject.centre[1], subject.centre[2]);
  }
  if (params.get('mode') === 'walk') movement.setMode('walk');
  $('loading').style.display = 'none';
} catch (e: any) {
  $('loadmsg').textContent = 'Failed to load splat: ' + e.message; $('clickToPlay').textContent = 'Check the ?scene= URL and browser console.'; console.error(e);
  movement = createMovement({ scene, camera, renderer, domElement: renderer.domElement, getCollisionMesh: () => collisionMesh, getHighQualityMesh: () => highQualityMesh, spawn: null, eyeHeight: 1.6 } as any);
}

// --- orbit inspection: drag to orbit, wheel/pinch to zoom,
// right-drag (or shift-drag) to pan, whenever the pointer is not
// locked for flight. Touch drags orbit the same way, so the demo
// is inspectable on a phone, where pointer lock does not exist.
const orbitTarget = new THREE.Vector3(
  ...(frame?.target ?? subject?.centre ?? [0, 1, 0]),
);
let orbit = orbitAngles(
  camera.position.clone().sub(orbitTarget).toArray() as [number, number, number],
);
function applyOrbit() {
  const off = orbitOffset(orbit.azimuth, orbit.polar, orbit.distance);
  camera.position.set(
    orbitTarget.x + off[0],
    orbitTarget.y + off[1],
    orbitTarget.z + off[2],
  );
  camera.lookAt(orbitTarget);
}
function syncOrbitFromCamera() {
  orbit = orbitAngles(
    camera.position.clone().sub(orbitTarget).toArray() as [number, number, number],
  );
  orbit.distance = Math.min(1000, Math.max(0.1, orbit.distance));
}
let userMoved = false;
movement?.controls?.addEventListener?.('unlock', syncOrbitFromCamera);
movement?.controls?.addEventListener?.('lock', () => { userMoved = true; });
// Until the visitor moves the camera themselves, keep the subject
// framed across resizes and phone rotation: the fit distance
// depends on aspect, so a portrait phone needs a farther camera
// than a landscape desktop for the same subject.
addEventListener('resize', () => {
  if (userMoved || demoMode || !subject || movement?.isLocked()) return;
  frame = frameView(subject, camera.fov, camera.aspect);
  orbitTarget.set(frame.target[0], frame.target[1], frame.target[2]);
  camera.position.set(frame.position[0], frame.position[1], frame.position[2]);
  camera.lookAt(orbitTarget);
  syncOrbitFromCamera();
});
{
  const el = renderer.domElement;
  const pointers = new Map<number, { x: number; y: number }>();
  let dragMoved = 0;
  let pinchDist = 0;
  el.addEventListener('contextmenu', (e) => e.preventDefault());
  el.addEventListener('pointerdown', (e) => {
    if (movement?.isLocked()) return;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    dragMoved = 0;
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinchDist = Math.hypot(a.x - b.x, a.y - b.y);
    }
    el.setPointerCapture?.(e.pointerId);
  });
  el.addEventListener('pointermove', (e) => {
    if (movement?.isLocked() || !pointers.has(e.pointerId)) return;
    const prev = pointers.get(e.pointerId)!;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    userMoved = true;
    dragMoved += Math.abs(dx) + Math.abs(dy);
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinchDist > 0 && d > 0) {
        orbit.distance = Math.min(1000, Math.max(0.1, orbit.distance * (pinchDist / d)));
        applyOrbit();
      }
      pinchDist = d;
      return;
    }
    if (e.buttons & 2 || e.shiftKey) {
      const scale =
        (orbit.distance / Math.max(innerHeight, 1)) *
        2 *
        Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      orbitTarget.addScaledVector(right, -dx * scale).addScaledVector(up, dy * scale);
      applyOrbit();
    } else if (e.buttons & 1) {
      orbit.azimuth -= dx * 0.005;
      orbit.polar = clampPolar(orbit.polar - dy * 0.005);
      applyOrbit();
    }
  });
  const endPointer = (e: PointerEvent) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinchDist = 0;
  };
  el.addEventListener('pointerup', endPointer);
  el.addEventListener('pointercancel', endPointer);
  el.addEventListener(
    'wheel',
    (e) => {
      if (movement?.isLocked()) return; // locked: wheel is flight speed
      userMoved = true;
      e.preventDefault();
      orbit.distance = Math.min(
        1000,
        Math.max(0.1, orbit.distance * Math.exp(e.deltaY * 0.001)),
      );
      applyOrbit();
    },
    { passive: false },
  );
  // An orbit drag must not end in a click that locks the pointer.
  addEventListener(
    'click',
    (e) => {
      if (dragMoved > 6) {
        e.stopPropagation();
        e.preventDefault();
        dragMoved = 0;
      }
    },
    true,
  );
}

function setWire(on: boolean) { highQualityMesh?.traverse((o: any) => { if (o.isMesh) o.material.wireframe = on; }); $('b-wire').classList.toggle('on', on); }
let wire = false;
function toggleMode() { const m = movement.getMode() === 'fly' ? 'walk' : 'fly'; movement.setMode(m); $('h-mode').textContent = m; }
($('b-mode') as HTMLButtonElement).onclick = toggleMode;
($('b-mesh') as HTMLButtonElement).onclick = () => { if (highQualityMesh) { highQualityMesh.visible = !highQualityMesh.visible; $('b-mesh').classList.toggle('on', highQualityMesh.visible); } };
($('b-wire') as HTMLButtonElement).onclick = () => { wire = !wire; setWire(wire); };
($('b-splat') as HTMLButtonElement).onclick = () => { if (splatMesh) { splatMesh.visible = !splatMesh.visible; $('b-splat').classList.toggle('on', splatMesh.visible); } };
addEventListener('keydown', (e) => {
  if (e.repeat) return;
  if (e.code === 'KeyF') toggleMode();
  if (e.code === 'KeyM') ($('b-mesh') as HTMLButtonElement).click();
  if (e.code === 'KeyN') ($('b-wire') as HTMLButtonElement).click();
  if (e.code === 'KeyB') ($('b-splat') as HTMLButtonElement).click();
});
if (!highQualityMesh) { $('b-mesh').textContent = 'Mesh (none loaded)'; ($('b-wire') as HTMLButtonElement).disabled = true; }

// Demo fly-through (?demo=1): camera flies a slow circle around the scene centre without
// pointer lock — for recordings and kiosk-style display. Normal control is unaffected.
const demoMode = params.get('demo') === '1';
let demoCentre: THREE.Vector3 | null = null, demoRadius = 6, demoHeight = 3;
if (demoMode && frame) {
  demoCentre = new THREE.Vector3(frame.target[0], frame.target[1], frame.target[2]);
  demoRadius = frame.distance * 0.92;
  demoHeight = frame.target[1] + frame.distance * 0.28;
} else if (demoMode && splatMesh) { try { const box = splatMesh.getBoundingBox(true); if (!box.isEmpty()) { demoCentre = box.getCenter(new THREE.Vector3()); const s = box.getSize(new THREE.Vector3()); demoRadius = Math.max(3, Math.max(s.x, s.z) * 0.45); demoHeight = demoCentre.y + Math.max(1.5, s.y * 0.3); } } catch {} }
if (params.get('wire') === '1' && highQualityMesh) { wire = true; setWire(true); }

// In-page recording (?record=1&recordSeconds=18): captures the WebGL canvas itself
// (captureStream + MediaRecorder) during the demo fly-through and downloads the clip.
// No operating-system screen permission needed. Canvas only — the HUD panel is DOM and
// is not in the clip. Sets window.__recordState for automation to poll.
if (params.get('record') === '1') {
  const rawSeconds = Number(params.get('recordSeconds') || 18);
  const seconds = Math.min(60, Math.max(3, Number.isFinite(rawSeconds) ? rawSeconds : 18));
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
        const objUrl = URL.createObjectURL(blob);
        a.href = objUrl;
        a.download = 'world-explorer-clip.' + (type.includes('mp4') ? 'mp4' : 'webm');
        document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(objUrl), 60_000);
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
