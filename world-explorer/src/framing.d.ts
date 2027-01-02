// Type declarations for src/framing.js (plain JavaScript module).
export type Vec3Tuple = [number, number, number];

export interface SubjectBounds {
  min: Vec3Tuple;
  max: Vec3Tuple;
  centre: Vec3Tuple;
  size: Vec3Tuple;
  radius: number;
}

export interface FrameView {
  target: Vec3Tuple;
  position: Vec3Tuple;
  distance: number;
}

export interface OrbitAngles {
  azimuth: number;
  polar: number;
  distance: number;
}

export declare function percentileBounds(
  points: readonly (readonly [number, number, number])[],
  lo?: number,
  hi?: number,
): SubjectBounds | null;
export declare function fitDistance(
  radius: number,
  fovDeg: number,
  aspect: number,
  margin?: number,
): number;
export declare function frameView(
  bounds: SubjectBounds,
  fovDeg: number,
  aspect: number,
): FrameView;
export declare function orbitOffset(
  azimuth: number,
  polar: number,
  distance: number,
): Vec3Tuple;
export declare function clampPolar(polar: number): number;
export declare function orbitAngles(offset: readonly [number, number, number]): OrbitAngles;
