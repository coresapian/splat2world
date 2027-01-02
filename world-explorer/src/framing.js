// splat2world camera framing helpers — pure math, no three.js.
//
// The demo scene used to render tiny and off-centre: the spawn
// point was derived from the full bounding box (outlier splats
// included) and the camera was aimed before being teleported to
// that spawn, so the subject sat below the frame. These helpers
// frame the subject itself: percentile bounds over sampled splat
// centres, a fit distance from the real field of view and aspect,
// and an orbit offset the drag controls share.

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const i = Math.min(sorted.length - 1, Math.max(0, Math.floor(p * sorted.length)));
  return sorted[i];
}

// Bounds covering the central mass of the points, so a few stray
// splats far from the subject do not shrink it in frame.
// points: array of [x, y, z] in world space.
export function percentileBounds(points, lo = 0.02, hi = 0.98) {
  if (!points.length) return null;
  const axes = [[], [], []];
  for (const p of points) {
    axes[0].push(p[0]);
    axes[1].push(p[1]);
    axes[2].push(p[2]);
  }
  const min = [0, 0, 0];
  const max = [0, 0, 0];
  for (let a = 0; a < 3; a++) {
    axes[a].sort((u, v) => u - v);
    min[a] = percentile(axes[a], lo);
    max[a] = percentile(axes[a], hi);
    if (max[a] < min[a]) max[a] = min[a];
  }
  const centre = [0, 1, 2].map((a) => (min[a] + max[a]) / 2);
  const size = [0, 1, 2].map((a) => max[a] - min[a]);
  const radius = 0.5 * Math.hypot(size[0], size[1], size[2]);
  return { min, max, centre, size, radius };
}

// Distance at which a sphere of the given radius fits the frame,
// governed by whichever of the vertical/horizontal fields of view
// is narrower (portrait phones are horizontal-limited).
export function fitDistance(radius, fovDeg, aspect, margin = 1.02) {
  const vHalf = (fovDeg * Math.PI) / 360;
  const hHalf = Math.atan(Math.tan(vHalf) * Math.max(aspect, 0.05));
  const half = Math.min(vHalf, hHalf);
  return (radius / Math.sin(half)) * margin;
}

// A framing viewpoint for the bounds: slightly to the side and
// above the centre, far enough that the subject fills the frame
// without cropping, looking straight at the centre.
export function frameView(bounds, fovDeg, aspect) {
  const distance = fitDistance(bounds.radius, fovDeg, aspect);
  const dir = [0.3, 0.22, 1];
  const len = Math.hypot(dir[0], dir[1], dir[2]);
  const position = bounds.centre.map((c, i) => c + (dir[i] / len) * distance);
  return { target: [...bounds.centre], position, distance };
}

// Orbit offset from spherical angles: azimuth around Y, polar
// down from +Y, both radians.
export function orbitOffset(azimuth, polar, distance) {
  const sp = Math.sin(polar);
  return [
    distance * sp * Math.sin(azimuth),
    distance * Math.cos(polar),
    distance * sp * Math.cos(azimuth),
  ];
}

// Keep the orbit camera off the exact poles, where azimuth flips.
export function clampPolar(polar) {
  return Math.min(Math.PI - 0.05, Math.max(0.05, polar));
}

// Spherical angles for a camera offset from its target, so orbit
// drags continue smoothly from wherever the camera currently is
// (for example after pointer-lock flight).
export function orbitAngles(offset) {
  const distance = Math.hypot(offset[0], offset[1], offset[2]);
  if (distance < 1e-9) return { azimuth: 0, polar: Math.PI / 2, distance: 0 };
  return {
    azimuth: Math.atan2(offset[0], offset[2]),
    polar: clampPolar(Math.acos(Math.min(1, Math.max(-1, offset[1] / distance)))),
    distance,
  };
}
