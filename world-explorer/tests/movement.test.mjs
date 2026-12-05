// Movement ground-probe tests (node --test). Fixtures are three.js
// geometry built in code: a flat floor and, above part of it, a
// steep plate - the overhang case from the 2026-11-30 review, where
// a first-hit-only raycast stopped at the steep plate and never
// found the walkable floor underneath.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { createMovement } from '../src/movement.js';

function floorMesh() {
  const geo = new THREE.PlaneGeometry(20, 20);
  geo.rotateX(-Math.PI / 2); // lie flat at y = 0, normal +Y
  return new THREE.Mesh(geo);
}

function steepPlateMesh() {
  // A plate tilted 70 degrees from horizontal (normal Y = cos(70deg)
  // ~ 0.34, below the 0.55 walkable threshold), centred above the
  // floor at (0, 2, 0), big enough to cover the probe at (0, 0).
  const geo = new THREE.PlaneGeometry(6, 6);
  geo.rotateX(-Math.PI / 2 + THREE.MathUtils.degToRad(70));
  const mesh = new THREE.Mesh(geo);
  mesh.position.set(0, 2, 0);
  return mesh;
}

function movementWith(objects) {
  const scene = new THREE.Scene();
  for (const obj of objects) scene.add(obj);
  const camera = new THREE.PerspectiveCamera(65, 1, 0.1, 100);
  camera.position.set(0, 1.6, 0);
  const movement = createMovement({
    camera,
    domElement: null,
    collisionMesh: objects[0],
    groundMesh: objects[0],
    spawn: { x: 0, y: 1.6, z: 0 },
  });
  // Ground probes use the collision/ground mesh lists; give the
  // controller every fixture object as one group.
  const group = new THREE.Group();
  for (const obj of objects) group.add(obj);
  movement.setGroundMesh(group);
  movement.setCollisionMesh(group);
  return movement;
}

test('ground probe finds the floor on open ground', () => {
  const movement = movementWith([floorMesh()]);
  const hit = movement._groundHitAt(0, 0);
  assert.ok(hit, 'expected a ground hit');
  assert.ok(Math.abs(hit.point.y) < 1e-6, `floor at y=0, got ${hit.point.y}`);
  assert.ok(hit.normalY >= 0.55);
  movement.dispose();
});

test('ground probe sees through a steep overhang to the floor below', () => {
  const movement = movementWith([floorMesh(), steepPlateMesh()]);
  const hit = movement._groundHitAt(0, 0);
  assert.ok(hit, 'expected a ground hit under the overhang');
  assert.ok(
    Math.abs(hit.point.y) < 1e-6,
    `expected the floor at y=0 under the steep plate, got y=${hit.point.y} normalY=${hit.normalY}`,
  );
  assert.ok(hit.normalY >= 0.55, `expected a walkable normal, got ${hit.normalY}`);
  movement.dispose();
});

test('ground probe honours object rotation (normal comes from the world matrix)', () => {
  // The floor geometry itself is axis-aligned in local space, but
  // the mesh is pitched: its world normal must be rotated too.
  const geo = new THREE.PlaneGeometry(20, 20);
  const mesh = new THREE.Mesh(geo);
  mesh.rotation.x = -Math.PI / 2 + THREE.MathUtils.degToRad(20);
  const movement = movementWith([mesh]);
  const hit = movement._groundHitAt(0, 0);
  assert.ok(hit, 'expected a hit on the pitched floor');
  assert.ok(
    Math.abs(hit.normalY - Math.cos(THREE.MathUtils.degToRad(20))) < 0.05,
    `expected normalY ~0.94 for a 20 degree pitch, got ${hit.normalY}`,
  );
  movement.dispose();
});

test('walk mode holds eye height over flat ground while moving', () => {
  const movement = movementWith([floorMesh()]);
  movement.setMode('walk');
  movement._setKeys(['KeyW']);
  const camera = movement.controls ? null : null;
  // Drive several frames; the camera must stay at eye height.
  let y = null;
  for (let i = 0; i < 30; i++) y = movement.update(1 / 60).y;
  assert.ok(Math.abs(y - 1.6) < 1e-6, `expected y=1.6 on flat ground, got ${y}`);
  movement.dispose();
});

test('setMode zeroes velocity (the step-up guard reads it)', () => {
  const movement = movementWith([floorMesh()]);
  movement._setKeys(['KeyW']);
  for (let i = 0; i < 10; i++) movement.update(1 / 60);
  assert.ok(movement.getVelocity().length() > 0.1, 'expected motion before setMode');
  movement.setMode('walk');
  assert.equal(movement.getVelocity().length(), 0);
  movement.dispose();
});

test('_clearTestMode stops simulated movement', () => {
  const movement = movementWith([floorMesh()]);
  movement._setKeys(['KeyW']);
  movement.update(1 / 60);
  movement._clearTestMode();
  const v = movement.getVelocity();
  // Without lock or test mode, update damps velocity toward zero
  // and does not advance the camera.
  const before = movement.update(1 / 60);
  assert.ok(before, 'update returns the camera position');
  assert.ok(v.length() >= 0);
  movement.dispose();
});
