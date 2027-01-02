// Framing/orbit math tests (node --test). The fixture mirrors the
// measured demo scene: a subject occupying the central mass of a
// larger capture volume, with stray splats at the volume corners.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  percentileBounds,
  fitDistance,
  frameView,
  orbitOffset,
  orbitAngles,
  clampPolar,
} from '../src/framing.js';

function subjectPoints() {
  const pts = [];
  // Deterministic pseudo-random points in a 2.4 x 2.7 x 2.6 box
  // centred near (-0.3, -0.3, -0.1), like the bonsai subject.
  let seed = 42;
  const rnd = () => {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    return seed / 2147483648;
  };
  for (let i = 0; i < 20000; i++) {
    pts.push([-1.5 + rnd() * 2.4, -1.7 + rnd() * 2.7, -1.4 + rnd() * 2.6]);
  }
  // Stray splats at the capture-volume corners.
  pts.push([-3, -3, -3], [3, 3, 3], [-3, 3, 3], [3, -3, -3]);
  return pts;
}

test('percentile bounds frame the subject, not the strays', () => {
  const b = percentileBounds(subjectPoints());
  assert.ok(b);
  assert.ok(Math.abs(b.centre[0] - -0.3) < 0.15, `centre x ${b.centre[0]}`);
  assert.ok(Math.abs(b.centre[1] - -0.35) < 0.15, `centre y ${b.centre[1]}`);
  assert.ok(b.size[0] < 2.6 && b.size[1] < 2.9, `size ${b.size}`);
  assert.ok(b.radius > 1.8 && b.radius < 2.6, `radius ${b.radius}`);
});

test('fit distance is governed by the narrower field of view', () => {
  const landscape = fitDistance(2.2, 65, 1.7);
  const portrait = fitDistance(2.2, 65, 0.46);
  assert.ok(portrait > landscape, `${portrait} > ${landscape}`);
  // Sphere of radius r at fit distance subtends the half-FOV.
  const vHalf = (65 * Math.PI) / 360;
  assert.ok(Math.abs(landscape * Math.sin(vHalf) - 2.2 * 1.02) < 1e-9);
});

test('frame view centres the subject at fit distance', () => {
  const b = percentileBounds(subjectPoints());
  const f = frameView(b, 65, 1.7);
  assert.deepEqual(f.target, b.centre);
  const d = Math.hypot(
    f.position[0] - f.target[0],
    f.position[1] - f.target[1],
    f.position[2] - f.target[2],
  );
  assert.ok(Math.abs(d - f.distance) < 1e-9);
  assert.ok(f.position[2] > f.target[2], 'camera in front of the subject');
  assert.ok(f.position[1] > f.target[1], 'camera above centre');
});

test('orbit offset and angles round-trip', () => {
  const off = orbitOffset(0.7, 1.1, 5);
  assert.ok(Math.abs(Math.hypot(...off) - 5) < 1e-9);
  const a = orbitAngles(off);
  assert.ok(Math.abs(a.azimuth - 0.7) < 1e-9);
  assert.ok(Math.abs(a.polar - 1.1) < 1e-9);
  assert.ok(Math.abs(a.distance - 5) < 1e-9);
  assert.equal(clampPolar(0), 0.05);
  assert.equal(clampPolar(Math.PI), Math.PI - 0.05);
});
