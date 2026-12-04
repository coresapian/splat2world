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
