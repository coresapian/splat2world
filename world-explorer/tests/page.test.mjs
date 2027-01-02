// Page surface pins for the Spark visual entry 70 fixes: brand
// bible v1.1 faces, square corners, controls help, full source
// link. Reads the shipped index.html as text.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const page = readFileSync(new URL('../index.html', import.meta.url), 'utf8');

test('both bible faces are present with their tokens', () => {
  // Screen (dark) is the default face.
  assert.match(page, /--bg:#090704/);
  assert.match(page, /--text:#ffb45f/);
  assert.match(page, /--accent:#ff7a18/);
  // Paper (light) under the light theme.
  assert.match(page, /data-theme="light"/);
  assert.match(page, /--bg:#efe4cd/);
  assert.match(page, /--surface:#f7eedc/);
  assert.match(page, /--text:#39220f/);
  assert.match(page, /--accent:#bd4b0b/);
  assert.match(page, /IBM Plex Mono/);
  assert.match(page, /id="t-hide"/);
  assert.match(page, /id="t-paper"/);
  assert.match(page, /id="t-screen"/);
});

test('corners are square everywhere', () => {
  const radii = [...page.matchAll(/border-radius\s*:\s*([^;}]+)/g)].map((m) => m[1].trim());
  for (const r of radii) assert.equal(r, '0', `border-radius ${r}`);
  assert.match(page, /\*\{box-sizing:border-box;border-radius:0\}/);
});

test('controls help names orbit, zoom and pan', () => {
  assert.match(page, /Orbit<\/span> drag/);
  assert.match(page, /Zoom<\/span> wheel \/ pinch/);
  assert.match(page, /Pan<\/span> right-drag/);
  assert.match(page, /click world to lock pointer/);
});

test('source link is a real link that wraps in full', () => {
  assert.match(page, /<a id="h-source"/);
  // No forced mid-word breaking: main.ts puts break
  // opportunities after each slash in the link text.
  assert.doesNotMatch(page, /word-break\s*:\s*break-all/);
  assert.doesNotMatch(page, /overflow-wrap\s*:\s*anywhere/);
  assert.doesNotMatch(page, /text-overflow\s*:\s*ellipsis/);
});

test('lockup and tagline are present', () => {
  assert.match(page, /coresapian inc/);
  assert.match(page, /\/\/ splat2world/);
  assert.match(page, /Walk a room with a phone/);
  // The tagline stays on mobile; the panel compacts around it.
  assert.doesNotMatch(page, /\.tagline\{display:none\}/);
});
