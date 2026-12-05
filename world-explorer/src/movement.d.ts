// Type declarations for the movement chat's src/movement.js
// (plain JavaScript module). These describe the module's real
// options and controller surface, as implemented in movement.js
// and used by main.ts - not `any` placeholders.
import type * as THREE from 'three';
import type { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';

export type MovementMode = 'fly' | 'walk';

export type SpawnLike =
  | THREE.Vector3
  | readonly [number, number, number]
  | { x?: number; y?: number; z?: number }
  | null;

export interface GroundHit {
  point: THREE.Vector3;
  normalY: number;
  distance: number;
}

export interface MovementOptions {
  camera: THREE.Camera;
  domElement?: HTMLElement | null;
  collisionMesh?: THREE.Object3D | null;
  groundMesh?: THREE.Object3D | null;
  getCollisionMesh?: (() => THREE.Object3D | null) | null;
  getHighQualityMesh?: (() => THREE.Object3D | null) | null;
  spawn?: SpawnLike;
  eyeHeight?: number;
  mode?: MovementMode;
  baseSpeed?: number;
  radius?: number;
  maxStep?: number;
  minGroundNormalY?: number;
}

export interface MovementController {
  update(dt: number): THREE.Vector3;
  controls: PointerLockControls | null;
  setMode(mode: MovementMode): void;
  getMode(): MovementMode;
  setCollisionMesh(root: THREE.Object3D | null): void;
  setGroundMesh(root: THREE.Object3D | null): void;
  setSpawn(pos: SpawnLike, newEye?: number): void;
  respawn(): THREE.Vector3;
  lock(): void;
  unlock(): void;
  isLocked(): boolean;
  setBaseSpeed(value: number): void;
  getBaseSpeed(): number;
  setSpeed(value: number): void;
  getSpeed(): number;
  getVelocity(): THREE.Vector3;
  dispose(): void;
  /** Test/debug hooks: simulate keys without a DOM, and probe ground. */
  _setKeys(codes: string[]): void;
  _clearTestMode(): void;
  _groundHitAt(x: number, z: number, fromY?: number): GroundHit | null;
}

export declare function createMovement(options: MovementOptions): MovementController;
export declare function createMovementController(options: MovementOptions): MovementController;
export declare function prepareCollisionObject(root: THREE.Object3D | null): THREE.Mesh[];
