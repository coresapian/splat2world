// splat2world movement + collision controller — small module, libraries do the heavy work.
// Libraries: three PointerLockControls (mouse look), three-mesh-bvh (fast raycast + capsule shapecast).
// Usage:
//   import { createMovementController } from './movement.js';
//   const movement = createMovementController({ camera, domElement, collisionMesh, mode: 'fly' });
//   // after GLB loads: movement.setCollisionMesh(collisionObject3D)
//   // per frame: movement.update(deltaSeconds)
import * as THREE from 'three';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { MeshBVH, acceleratedRaycast } from 'three-mesh-bvh';

const UP = new THREE.Vector3(0, 1, 0);

export function prepareCollisionObject(root) {
  // Attach a MeshBVH to every mesh under root and use its accelerated raycast.
  const meshes = [];
  if (!root) return meshes;
  root.updateWorldMatrix?.(true, true);
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry?.attributes?.position) return;
    if (!o.geometry.boundsTree) o.geometry.boundsTree = new MeshBVH(o.geometry);
    o.raycast = acceleratedRaycast;
    meshes.push(o);
  });
  return meshes;
}

export function createMovementController(options = {}) {
  const {
    camera,
    domElement = null,
    collisionMesh = null,
    groundMesh = null,
    getCollisionMesh = null,
    getHighQualityMesh = null,
    spawn = null,
    eyeHeight = 1.6,
    mode: startMode = 'fly',
    baseSpeed: startSpeed = 6,
    radius = 0.35,       // player capsule radius (walk wall collision)
    maxStep = 0.55,      // largest step up walk mode will climb in one move
    minGroundNormalY = 0.55, // steeper than ~57 degrees is a wall, not ground
  } = options;
  if (!camera) throw new Error('createMovementController: camera is required');

  let mode = startMode === 'walk' ? 'walk' : 'fly';
  let baseSpeed = THREE.MathUtils.clamp(startSpeed, 0.5, 100);
  let eye = eyeHeight;
  let spawnPos = toVec3(spawn) || new THREE.Vector3(0, eye, 0);
  let collisionMeshes = [];
  let groundMeshes = [];
  let collisionRoot = null;
  let groundRoot = null;
  let disposed = false;
  let testMode = false;

  const controls = domElement ? new PointerLockControls(camera, domElement) : null;
  const velocity = new THREE.Vector3();
  const lastForward = new THREE.Vector3(0, 0, -1);
  const keys = new Set();
  const raycaster = new THREE.Raycaster();
  // NOT firstHitOnly: the ground probe must see past the first
  // triangle. With firstHitOnly = true a steep face above a floor
  // (a railing, an overhang, a stair underside) stops the ray and
  // the walkable floor underneath it is never found, so the player
  // is left ungrounded. Ground probes take every hit and pick the
  // highest one whose normal is walkable (see groundHitAt).
  raycaster.firstHitOnly = false;

  function toVec3(v) {
    if (!v) return null;
    if (v.isVector3) return v.clone();
    if (Array.isArray(v)) return new THREE.Vector3(v[0] || 0, v[1] || 0, v[2] || 0);
    return new THREE.Vector3(v.x || 0, v.y || 0, v.z || 0);
  }

  function setCollisionMesh(root) {
    collisionRoot = root || null;
    collisionMeshes = prepareCollisionObject(root);
  }
  function setGroundMesh(root) { groundRoot = root || null; groundMeshes = prepareCollisionObject(root); }
  if (collisionMesh) setCollisionMesh(collisionMesh);
  if (groundMesh) setGroundMesh(groundMesh);
  // App chat passes lazy getters (meshes finish loading in parallel with the splat).
  function refreshMeshesFromGetters() {
    if (getCollisionMesh) { const r = getCollisionMesh(); if (r !== collisionRoot) setCollisionMesh(r); }
    if (getHighQualityMesh) { const r = getHighQualityMesh(); if (r !== groundRoot) setGroundMesh(r); }
  }
  refreshMeshesFromGetters();
  const activeMeshes = () => (collisionMeshes.length ? collisionMeshes : groundMeshes);

  function groundHitAt(x, z, fromY) {
    const meshes = activeMeshes();
    if (!meshes.length) return null;
    const box = new THREE.Box3();
    meshes.forEach((m) => box.expandByObject(m));
    const top = fromY !== undefined ? fromY : box.max.y + 1;
    raycaster.set(new THREE.Vector3(x, top, z), new THREE.Vector3(0, -1, 0));
    raycaster.far = Math.max(0.01, top - box.min.y + 2);
    const hits = raycaster.intersectObjects(meshes, false);
    if (!hits.length) return null;
    // Hits arrive nearest first; the ray points down, so nearest is
    // highest. Return the highest hit whose face normal is walkable
    // ground, skipping steep faces above it. When no hit qualifies,
    // return null: falling back to the topmost hit here let respawn
    // and setMode (which do not check the normal) snap the player
    // onto steep walls that merely overhang walkable ground.
    const describe = (hit) => {
      // Face normal to world space (hit.face is geometry-local in three r150+ intersect data).
      let normalY = 1;
      if (hit.face?.normal && hit.object) {
        const normalMatrix = new THREE.Matrix3().getNormalMatrix(hit.object.matrixWorld);
        const n = hit.face.normal.clone().applyNormalMatrix(normalMatrix);
        normalY = n.y;
      }
      return { point: hit.point, normalY, distance: hit.distance };
    };
    for (const hit of hits) {
      const described = describe(hit);
      if (described.normalY >= minGroundNormalY) return described;
    }
    return null;
  }

  function respawn() {
    refreshMeshesFromGetters();
    const meshes = activeMeshes();
    camera.position.copy(spawnPos);
    if (!meshes.length) return camera.position;
    const box = new THREE.Box3();
    meshes.forEach((m) => box.expandByObject(m));
    const insideXZ = spawnPos.x >= box.min.x && spawnPos.x <= box.max.x && spawnPos.z >= box.min.z && spawnPos.z <= box.max.z;
    const hit = insideXZ ? groundHitAt(spawnPos.x, spawnPos.z) : null;
    if (!hit) {
      // Safe fallback: centre of the scene, above its ground.
      const c = box.getCenter(new THREE.Vector3());
      const centreHit = groundHitAt(c.x, c.z);
      const size = box.getSize(new THREE.Vector3());
      camera.position.set(c.x, centreHit ? centreHit.point.y + Math.max(eye, size.y * 0.1, 5) : box.max.y + 5, c.z);
    } else if (mode === 'walk') {
      camera.position.y = hit.point.y + eye;
    }
    velocity.set(0, 0, 0);
    return camera.position;
  }

  // --- capsule vs collision mesh (walk walls), adapted from the three-mesh-bvh
  // characterMovement example pattern: shapecast, closest point on triangle to the
  // capsule segment, push the segment out along that direction, repeat a few times.
  const _seg = new THREE.Line3();
  const _tri = new THREE.Triangle();
  const _box = new THREE.Box3();
  const _segPoint = new THREE.Vector3();
  const _triPoint = new THREE.Vector3();
  const _delta = new THREE.Vector3();
  const _offset = new THREE.Vector3();
  function resolveCapsule() {
    const meshes = activeMeshes();
    if (!meshes.length) return;
    // Capsule axis: from just above the feet to just below the head (camera is the head).
    const feetY = camera.position.y - eye;
    _seg.start.set(camera.position.x, feetY + radius, camera.position.z);
    _seg.end.set(camera.position.x, Math.max(feetY + radius + 0.01, camera.position.y - radius), camera.position.z);
    for (const mesh of meshes) {
      const bvh = mesh.geometry.boundsTree;
      if (!bvh) continue;
      // Work in the mesh's local space.
      const inv = mesh.matrixWorld.clone().invert();
      const localSeg = new THREE.Line3(_seg.start.clone().applyMatrix4(inv), _seg.end.clone().applyMatrix4(inv));
      let depth = 0;
      _box.makeEmpty();
      _box.expandByPoint(localSeg.start); _box.expandByPoint(localSeg.end);
      _box.min.addScalar(-radius); _box.max.addScalar(radius);
      bvh.shapecast({
        intersectsBounds: (b) => b.intersectsBox(_box),
        intersectsTriangle: (tri) => {
          const dist = tri.closestPointToSegment(localSeg, _triPoint, _segPoint);
          if (dist < radius) {
            const d = radius - dist;
            if (dist > 1e-9) {
              _delta.copy(_segPoint).sub(_triPoint).normalize();
            } else {
              // The segment point lies on the triangle itself, so
              // the point difference has no direction: push along
              // the face normal, oriented toward the capsule.
              tri.getNormal(_delta);
              _offset.copy(localSeg.start).sub(tri.a);
              if (_delta.dot(_offset) < 0) _delta.negate();
            }
            // Push out for EVERY penetrating triangle, immediately:
            // keeping only the single deepest push left the capsule
            // still inside the second wall of a corner, and the
            // next frame pushed it back into the first.
            depth = Math.max(depth, d);
            localSeg.start.addScaledVector(_delta, d);
            localSeg.end.addScaledVector(_delta, d);
          }
        },
      });
      if (depth > 0) {
        // Convert the corrected local segment start back to world and move the camera by the same offset.
        const corrected = localSeg.start.clone().applyMatrix4(mesh.matrixWorld);
        const original = _seg.start.clone();
        camera.position.add(corrected.sub(original));
        _seg.start.copy(localSeg.start.clone().applyMatrix4(mesh.matrixWorld));
        _seg.end.copy(localSeg.end.clone().applyMatrix4(mesh.matrixWorld));
      }
    }
  }

  // --- input ---
  const onKeyDown = (e) => {
    if (e.repeat && (e.code === 'KeyR' || e.code === 'KeyF')) return;
    keys.add(e.code);
    // Speed keys: Equal/Minus and R — NOT KeyF: the app uses F for the fly/walk toggle
    // (coordinated app chat + movement chat, 2026-11-30). Wheel also changes speed.
    if (e.code === 'KeyR' || e.code === 'Equal') baseSpeed = THREE.MathUtils.clamp(baseSpeed * 1.25, 0.5, 100);
    if (e.code === 'Minus') baseSpeed = THREE.MathUtils.clamp(baseSpeed / 1.25, 0.5, 100);
    if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault?.();
  };
  const onKeyUp = (e) => keys.delete(e.code);
  const onClearKeys = () => keys.clear();
  const onWheel = (e) => {
    if (!controls?.isLocked) return;
    baseSpeed = THREE.MathUtils.clamp(baseSpeed * (e.deltaY < 0 ? 1.15 : 1 / 1.15), 0.5, 100);
  };
  const onClick = () => { if (controls && !controls.isLocked) controls.lock(); };
  const win = typeof window !== 'undefined' ? window : null;
  if (win) {
    win.addEventListener('keydown', onKeyDown);
    win.addEventListener('keyup', onKeyUp);
    win.addEventListener('blur', onClearKeys);
  }
  controls?.addEventListener?.('unlock', onClearKeys);
  if (domElement?.addEventListener) { domElement.addEventListener('wheel', onWheel, { passive: true }); domElement.addEventListener('click', onClick); }

  respawn();

  function update(dt) {
    if (disposed || !dt || dt <= 0) return camera.position;
    refreshMeshesFromGetters();
    if (controls && !controls.isLocked && !testMode) { velocity.multiplyScalar(Math.max(0, 1 - 8 * dt)); return camera.position; }
    const step = Math.min(dt, 0.05); // clamp tab-switch spikes
    const fwdInput = (keys.has('KeyW') || keys.has('ArrowUp') ? 1 : 0) - (keys.has('KeyS') || keys.has('ArrowDown') ? 1 : 0);
    const rightInput = (keys.has('KeyD') || keys.has('ArrowRight') ? 1 : 0) - (keys.has('KeyA') || keys.has('ArrowLeft') ? 1 : 0);
    const upInput = (keys.has('Space') || keys.has('KeyE') || keys.has('PageUp') ? 1 : 0) - (keys.has('KeyC') || keys.has('ControlLeft') || keys.has('ControlRight') || keys.has('KeyQ') || keys.has('PageDown') ? 1 : 0);
    const fast = keys.has('ShiftLeft') || keys.has('ShiftRight');
    const speed = baseSpeed * (fast ? 4 : 1);

    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    if (mode === 'walk') {
      forward.y = 0;
      if (forward.lengthSq() > 1e-6) {
        forward.normalize();
        lastForward.copy(forward);
      } else {
        // Looking straight up or down: the projected forward is
        // zero and normalizing it froze all movement. Keep the
        // last real heading instead.
        forward.copy(lastForward);
      }
      right.y = 0;
      if (right.lengthSq() > 1e-6) right.normalize();
    }

    const desired = new THREE.Vector3()
      .addScaledVector(forward, fwdInput)
      .addScaledVector(right, rightInput);
    if (mode === 'fly') desired.y += upInput; else if (mode === 'walk') desired.y = 0;
    if (desired.lengthSq() > 0) desired.normalize().multiplyScalar(speed);

    // Smooth acceleration / damping: exponential approach to desired velocity.
    const blend = 1 - Math.exp(-10 * step);
    velocity.lerp(desired, blend);
    if (desired.lengthSq() === 0 && velocity.lengthSq() < 0.0001) velocity.set(0, 0, 0);

    const prev = camera.position.clone();
    camera.position.addScaledVector(velocity, step);

    if (mode === 'walk') {
      resolveCapsule(); // walls first
      const hit = groundHitAt(camera.position.x, camera.position.z, prev.y + Math.max(2, eye));
      if (hit && hit.normalY >= minGroundNormalY) {
        const targetY = hit.point.y + eye;
        const rise = targetY - prev.y;
        if (rise > maxStep && Math.abs(prev.y - (hit.point.y + eye)) > 0.01 && velocity.y === 0) {
          // Too tall a step and we were grounded before: cancel the horizontal move.
          // (Only when previously near ground level; otherwise fall/snap down freely.)
          const prevHit = groundHitAt(prev.x, prev.z, prev.y + Math.max(2, eye));
          const wasGrounded = prevHit && Math.abs(prev.y - (prevHit.point.y + eye)) < maxStep;
          if (wasGrounded) { camera.position.x = prev.x; camera.position.z = prev.z; camera.position.y = prev.y; return camera.position; }
        }
        camera.position.y = targetY;
      }
      // No hit: leave y unchanged (edge of the world) rather than falling forever in v1.
    }
    return camera.position;
  }

  return {
    update,
    controls,
    setMode(m) { mode = m === 'walk' ? 'walk' : 'fly'; if (mode === 'walk') { refreshMeshesFromGetters(); velocity.y = 0; const h = groundHitAt(camera.position.x, camera.position.z); if (h) camera.position.y = h.point.y + eye; } },
    getMode: () => mode,
    setCollisionMesh, setGroundMesh,
    setSpawn(pos, newEye) { spawnPos = toVec3(pos) || spawnPos; if (newEye) eye = newEye; },
    respawn,
    lock: () => controls?.lock(), unlock: () => controls?.unlock(), isLocked: () => !!controls?.isLocked,
    setBaseSpeed(v) { baseSpeed = THREE.MathUtils.clamp(v, 0.5, 100); },
    getBaseSpeed: () => baseSpeed,
    // Names the app chat's main.js uses:
    setSpeed(v) { baseSpeed = THREE.MathUtils.clamp(v, 0.5, 100); },
    getSpeed: () => baseSpeed,
    getVelocity: () => velocity.clone(),
    // Test/debug hooks (also used by the headless test): simulate keys without a DOM.
    _setKeys(codes) { testMode = true; keys.clear(); codes.forEach((c) => keys.add(c)); },
    _groundHitAt: groundHitAt,
    dispose() {
      disposed = true;
      if (win) {
        win.removeEventListener('keydown', onKeyDown);
        win.removeEventListener('keyup', onKeyUp);
        win.removeEventListener('blur', onClearKeys);
      }
      controls?.removeEventListener?.('unlock', onClearKeys);
      if (domElement?.removeEventListener) { domElement.removeEventListener('wheel', onWheel); domElement.removeEventListener('click', onClick); }
      controls?.dispose?.();
    },
  };
}

// Primary name agreed with the app chat (their main.js imports { createMovement }).
export function createMovement(options = {}) {
  return createMovementController(options);
}
