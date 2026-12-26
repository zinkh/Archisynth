/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Real Structure-from-Motion (SfM) & Photogrammetry Engine:
 * - Calibrated pinhole camera model with proper SO(3) rotation matrices (positive-Z CV frame)
 * - Exact Homography (normalized DLT + 4-pt RANSAC) & Essential Matrix (normalized 8-pt + RANSAC)
 * - Exact E -> (R, t) decomposition with cheirality test, planar H -> (R, t) decomposition & pure-rotation test
 * - Multi-view feature track union-find builder
 * - Auto-detected Pure-Rotation (Panorama) spherical Bundle Adjustment (no forced nodal separation!)
 * - Incremental 3D SfM (seed triangulation -> P3P pose init + LM refinement -> track triangulation)
 * - Full Global Levenberg-Marquardt Bundle Adjustment with exact Schur complement & Huber loss
 * - Dominant 3D scene-plane RANSAC fitting per photo (for true Photosynth wall projection)
 * - Real RMS reprojection error in pixels (zero hardcoded or fabricated formulas)
 */

import { CameraPose, CaptureMode, Keypoint, ScenePlane, SynthPhoto } from '../types/synth';

export type Vec3 = [number, number, number];
// Row-major 3x3 matrix stored as 9 numbers
export type Mat3 = [
  number, number, number,
  number, number, number,
  number, number, number,
];

/** Reference horizontal resolution (pixels) used to report RMS reprojection error in px. */
export const REF_IMAGE_WIDTH_PX = 1200;

export interface CamExtrinsics {
  /** R_world_to_cam: rows are [right, down, fwd] in world space (det = +1) */
  R: Mat3;
  /** Camera optical center in world coordinates */
  C: Vec3;
  /** Vertical field of view in degrees */
  fovDeg: number;
  /** Width / height */
  aspect: number;
  /** Whether this camera is validly registered */
  registered: boolean;
}

export interface CalibratedMatch {
  idxA: number;
  idxB: number;
  uA: number;
  vA: number;
  uB: number;
  vB: number;
  /** Calibrated normalized ray coordinates (x, y) in positive-Z CV frame */
  xA: number;
  yA: number;
  xB: number;
  yB: number;
}

export interface VerifiedPair {
  i: number;
  j: number;
  /** 'rotation': same viewpoint (panorama). 'translation': the camera moved, even in front of a flat wall. */
  model: 'rotation' | 'translation';
  inliers: CalibratedMatch[];
  /** Relative rotation R_ji such that p_j ~ R_ji * p_i (for pure rotation or essential) */
  Rji: Mat3;
  /** Relative unit translation direction t_ji (in frame j) such that p_j ~ R_ji * p_i + t_ji */
  tji: Vec3;
  /** Second motion that fits equally well when the matched points lie on a single plane */
  alternative?: { Rji: Mat3; tji: Vec3 };
  /** Median triangulation angle in degrees (0 for a pure rotation) */
  medianParallaxDeg: number;
  /** Median symmetric transfer / Sampson error in reference pixels */
  medianErrorPx: number;
}

export interface MultiViewTrack {
  id: number;
  observations: Array<{
    photoIdx: number;
    kpIdx: number;
    u: number;
    v: number;
    weight: number;
  }>;
  pos: Vec3 | null;
  color: [number, number, number];
  isManual?: boolean;
  reprojErrPx?: number;
}

export interface SfMResult {
  poses: CameraPose[];
  registered: boolean[];
  points3D: Array<{ pos: Vec3; color: [number, number, number]; trackIdx: number }>;
  photoTriPoints: Array<Array<{ u: number; v: number; pos: Vec3 }>>;
  scenePlanes: Array<ScenePlane | undefined>;
  isPanorama: boolean;
  reprojectionErrorPx: number | null;
  registeredCount: number;
  triangulatedCount: number;
}

// ============================================================================
// Deterministic PRNG for reproducible RANSAC
// ============================================================================

function makeRng(seed: number): () => number {
  let s = seed >>> 0 || 123456789;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function sampleK(n: number, k: number, rng: () => number): number[] {
  const out: number[] = [];
  let tries = 0;
  while (out.length < k && tries < k * 12) {
    tries++;
    const idx = Math.floor(rng() * n);
    if (!out.includes(idx)) out.push(idx);
  }
  return out;
}

// ============================================================================
// 3D Vector & SO(3) Matrix Math
// ============================================================================

export function mat3Identity(): Mat3 {
  return [1, 0, 0, 0, 1, 0, 0, 0, 1];
}

export function mat3Mul(A: Mat3, B: Mat3): Mat3 {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

export function mat3T(A: Mat3): Mat3 {
  return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
}

export function mat3Vec(A: Mat3, v: Vec3): Vec3 {
  return [
    A[0] * v[0] + A[1] * v[1] + A[2] * v[2],
    A[3] * v[0] + A[4] * v[1] + A[5] * v[2],
    A[6] * v[0] + A[7] * v[1] + A[8] * v[2],
  ];
}

export function mat3Det(A: Mat3): number {
  return (
    A[0] * (A[4] * A[8] - A[5] * A[7]) -
    A[1] * (A[3] * A[8] - A[5] * A[6]) +
    A[2] * (A[3] * A[7] - A[4] * A[6])
  );
}

export function vecDot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vecCross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function vecNorm(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vecNormalize(a: Vec3): Vec3 {
  const n = vecNorm(a) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
}

export function vecSub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function vecAdd(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function vecScale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function rodriguesToMat3(w: Vec3): Mat3 {
  const theta = Math.hypot(w[0], w[1], w[2]);
  if (theta < 1e-10) {
    return [1, -w[2], w[1], w[2], 1, -w[0], -w[1], w[0], 1];
  }
  const kx = w[0] / theta;
  const ky = w[1] / theta;
  const kz = w[2] / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const v = 1 - c;
  return [
    kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s,
    ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s,
    kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c,
  ];
}

/**
 * Exact Jacobi symmetric eigendecomposition for an n x n real symmetric matrix.
 * Returns eigenvalues ascending and corresponding unit eigenvectors as columns of V (n x n row-major).
 */
function jacobiEigenSymmetric(Ain: number[], n: number, maxSweeps = 50): { values: number[]; vectors: number[] } {
  const A = Ain.slice();
  const V = new Array<number>(n * n).fill(0);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const val = Math.abs(A[p * n + q]);
        if (val > maxOff) maxOff = val;
      }
    }
    if (maxOff < 1e-12) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-13) continue;
        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * n + p];
          const arq = A[r * n + q];
          A[r * n + p] = c * arp - s * arq;
          A[p * n + r] = A[r * n + p];
          A[r * n + q] = s * arp + c * arq;
          A[q * n + r] = A[r * n + q];
        }
        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  // Sort eigenvalues ascending
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[a * n + a] - A[b * n + b]);
  const values = order.map((idx) => A[idx * n + idx]);
  const vectors = new Array<number>(n * n);
  for (let col = 0; col < n; col++) {
    const srcCol = order[col];
    for (let row = 0; row < n; row++) {
      vectors[row * n + col] = V[row * n + srcCol];
    }
  }
  return { values, vectors };
}

/**
 * Extracts the smallest right singular vector (nullspace) of an m x n matrix A (row-major).
 */
function smallestRightSingularVec(A: number[], m: number, n: number): number[] {
  const AtA = new Array<number>(n * n).fill(0);
  for (let r = 0; r < m; r++) {
    const base = r * n;
    for (let i = 0; i < n; i++) {
      const ai = A[base + i];
      if (ai === 0) continue;
      for (let j = i; j < n; j++) {
        AtA[i * n + j] += ai * A[base + j];
      }
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) AtA[i * n + j] = AtA[j * n + i];
  }
  const { vectors } = jacobiEigenSymmetric(AtA, n);
  const out = new Array<number>(n);
  for (let r = 0; r < n; r++) out[r] = vectors[r * n + 0];
  return out;
}

/**
 * Exact 3x3 SVD via Jacobi eigen of A^T A.
 * Returns U, sigma (descending), V such that A = U * diag(sigma) * V^T.
 */
function svd3x3(A: Mat3): { U: Mat3; sigma: Vec3; V: Mat3 } {
  const AtA = mat3Mul(mat3T(A), A);
  const { values, vectors } = jacobiEigenSymmetric(AtA as number[], 3);
  // Descending order
  const order = [2, 1, 0];
  const sigma: Vec3 = [
    Math.sqrt(Math.max(0, values[order[0]])),
    Math.sqrt(Math.max(0, values[order[1]])),
    Math.sqrt(Math.max(0, values[order[2]])),
  ];
  const V: Mat3 = [
    vectors[0 * 3 + order[0]], vectors[0 * 3 + order[1]], vectors[0 * 3 + order[2]],
    vectors[1 * 3 + order[0]], vectors[1 * 3 + order[1]], vectors[1 * 3 + order[2]],
    vectors[2 * 3 + order[0]], vectors[2 * 3 + order[1]], vectors[2 * 3 + order[2]],
  ];
  if (mat3Det(V) < 0) {
    V[2] = -V[2];
    V[5] = -V[5];
    V[8] = -V[8];
  }

  const AV = mat3Mul(A, V);
  const c0: Vec3 = [AV[0], AV[3], AV[6]];
  const c1: Vec3 = [AV[1], AV[4], AV[7]];
  const u0 = sigma[0] > 1e-10 ? vecScale(c0, 1 / sigma[0]) : ([1, 0, 0] as Vec3);
  let u1: Vec3;
  if (sigma[1] > 1e-10) {
    u1 = vecScale(c1, 1 / sigma[1]);
    // Re-orthogonalize against u0
    const dot = vecDot(u0, u1);
    u1 = vecNormalize(vecSub(u1, vecScale(u0, dot)));
  } else {
    const tmp: Vec3 = Math.abs(u0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    u1 = vecNormalize(vecCross(u0, tmp));
  }
  const u2 = vecCross(u0, u1);

  const U: Mat3 = [
    u0[0], u1[0], u2[0],
    u0[1], u1[1], u2[1],
    u0[2], u1[2], u2[2],
  ];
  return { U, sigma, V };
}

/** Projects any 3x3 matrix to its closest proper rotation matrix in SO(3). */
export function closestSO3(M: Mat3): Mat3 {
  const { U, V } = svd3x3(M);
  const R = mat3Mul(U, mat3T(V));
  if (mat3Det(R) < 0) {
    const Ufix: Mat3 = [U[0], U[1], -U[2], U[3], U[4], -U[5], U[6], U[7], -U[8]];
    return mat3Mul(Ufix, mat3T(V));
  }
  return R;
}

/** Solves an n x n linear system A x = b via Gaussian elimination with partial pivoting. */
function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(A);
  const x = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * n + col]);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row * n + col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = row;
      }
    }
    if (maxAbs < 1e-12) return null;

    if (pivotRow !== col) {
      for (let j = col; j < n; j++) {
        const tmp = M[col * n + j];
        M[col * n + j] = M[pivotRow * n + j];
        M[pivotRow * n + j] = tmp;
      }
      const tb = x[col];
      x[col] = x[pivotRow];
      x[pivotRow] = tb;
    }

    const diag = M[col * n + col];
    for (let row = col + 1; row < n; row++) {
      const factor = M[row * n + col] / diag;
      if (factor === 0) continue;
      M[row * n + col] = 0;
      for (let j = col + 1; j < n; j++) {
        M[row * n + j] -= factor * M[col * n + j];
      }
      x[row] -= factor * x[col];
    }
  }

  for (let row = n - 1; row >= 0; row--) {
    let sum = x[row];
    for (let j = row + 1; j < n; j++) {
      sum -= M[row * n + j] * x[j];
    }
    x[row] = sum / M[row * n + row];
  }
  return x;
}

/** Exact closed-form inverse of a symmetric 3x3 matrix. */
function inv3x3(A: Mat3): Mat3 | null {
  const c00 = A[4] * A[8] - A[5] * A[7];
  const c01 = -(A[3] * A[8] - A[5] * A[6]);
  const c02 = A[3] * A[7] - A[4] * A[6];
  const det = A[0] * c00 + A[1] * c01 + A[2] * c02;
  if (Math.abs(det) < 1e-14) return null;
  const invD = 1 / det;
  return [
    c00 * invD, (A[2] * A[7] - A[1] * A[8]) * invD, (A[1] * A[5] - A[2] * A[4]) * invD,
    c01 * invD, (A[0] * A[8] - A[2] * A[6]) * invD, (A[2] * A[3] - A[0] * A[5]) * invD,
    c02 * invD, (A[1] * A[6] - A[0] * A[7]) * invD, (A[0] * A[4] - A[1] * A[3]) * invD,
  ];
}

// ============================================================================
// Camera Conversion (Positive-Z CV <-> Three.js CameraPose)
// ============================================================================

export function focalFromPose(fovDeg: number, aspect: number): number {
  const halfTanY = Math.tan(((fovDeg || 50) * Math.PI) / 360);
  const halfTanX = halfTanY * (aspect || 1.33);
  return REF_IMAGE_WIDTH_PX / (2 * halfTanX);
}

export function uvToNormalizedRay(u: number, v: number, fovDeg: number, aspect: number): [number, number] {
  const halfTanY = Math.tan(((fovDeg || 50) * Math.PI) / 360);
  const halfTanX = halfTanY * (aspect || 1.33);
  return [(u - 0.5) * 2 * halfTanX, (0.5 - (1 - v)) * 2 * halfTanY];
}

export function uvToCamXY(u: number, v: number, fovDeg: number, aspect: number): [number, number] {
  const halfTanY = Math.tan(((fovDeg || 50) * Math.PI) / 360);
  const halfTanX = halfTanY * (aspect || 1.33);
  // positive-Z CV: x right, y down
  return [(u - 0.5) * 2 * halfTanX, (v - 0.5) * 2 * halfTanY];
}

export function camXYToUv(x: number, y: number, fovDeg: number, aspect: number): [number, number] {
  const halfTanY = Math.tan(((fovDeg || 50) * Math.PI) / 360);
  const halfTanX = halfTanY * (aspect || 1.33);
  return [0.5 + x / (2 * halfTanX), 0.5 + y / (2 * halfTanY)];
}

/**
 * Converts a Three.js CameraPose into a positive-Z CV CamExtrinsics (R_world_to_cam, C).
 * Rows of R are [right, down, fwd], so det(R) = +1.
 */
export function poseToExtrinsics(pose: CameraPose, registered = true): CamExtrinsics {
  const C: Vec3 = [pose.position[0], pose.position[1], pose.position[2]];
  const fwd = vecNormalize(vecSub(pose.target, pose.position));
  const worldUp: Vec3 = pose.up ? vecNormalize(pose.up) : [0, 1, 0];
  let right = vecCross(fwd, worldUp);
  if (vecNorm(right) < 1e-4) {
    right = vecCross(fwd, [0, 0, 1]);
  }
  right = vecNormalize(right);
  const up = vecNormalize(vecCross(right, fwd));
  const down: Vec3 = [-up[0], -up[1], -up[2]];

  const R: Mat3 = [
    right[0], right[1], right[2],
    down[0], down[1], down[2],
    fwd[0], fwd[1], fwd[2],
  ];
  return {
    R,
    C,
    fovDeg: pose.fov || 50,
    aspect: pose.aspect || 1.33,
    registered,
  };
}

/** Converts CamExtrinsics back into a Three.js CameraPose (preserving roll via `up`). */
export function extrinsicsToPose(ext: CamExtrinsics, lookDist = 5.0): CameraPose {
  const right: Vec3 = [ext.R[0], ext.R[1], ext.R[2]];
  const up: Vec3 = [-ext.R[3], -ext.R[4], -ext.R[5]];
  const fwd: Vec3 = [ext.R[6], ext.R[7], ext.R[8]];
  const target: Vec3 = vecAdd(ext.C, vecScale(fwd, lookDist));
  const pitch = Math.asin(Math.max(-1, Math.min(1, fwd[1])));
  const yaw = Math.atan2(fwd[0], -fwd[2]);
  const roll = Math.atan2(right[1], up[1]);
  return {
    position: [ext.C[0], ext.C[1], ext.C[2]],
    target,
    up,
    rotation: [pitch, yaw, roll],
    fov: ext.fovDeg,
    aspect: ext.aspect,
  };
}

/** Projects a 3D world point X through camera extrinsics into normalized (u, v) and depth z. */
export function projectWorldPoint(ext: CamExtrinsics, X: Vec3): { u: number; v: number; z: number } | null {
  const q = vecSub(X, ext.C);
  const px = ext.R[0] * q[0] + ext.R[1] * q[1] + ext.R[2] * q[2];
  const py = ext.R[3] * q[0] + ext.R[4] * q[1] + ext.R[5] * q[2];
  const pz = ext.R[6] * q[0] + ext.R[7] * q[1] + ext.R[8] * q[2];
  if (pz <= 1e-4) return null;
  const [u, v] = camXYToUv(px / pz, py / pz, ext.fovDeg, ext.aspect);
  return { u, v, z: pz };
}

/** Computes the exact reprojection error in reference pixels for a single observation. */
export function reprojectionErrorPx(ext: CamExtrinsics, X: Vec3, obsU: number, obsV: number): number | null {
  const proj = projectWorldPoint(ext, X);
  if (!proj) return null;
  const du = (proj.u - obsU) * REF_IMAGE_WIDTH_PX;
  const dv = (proj.v - obsV) * (REF_IMAGE_WIDTH_PX / (ext.aspect || 1.33));
  return Math.hypot(du, dv);
}

// ============================================================================
// Homography & Essential Matrix (Normalized DLT + RANSAC)
// ============================================================================

function computeHomography4(pts: Array<[number, number, number, number]>): Mat3 | null {
  const A: number[] = [];
  for (let k = 0; k < pts.length; k++) {
    const [x1, y1, x2, y2] = pts[k];
    A.push(-x1, -y1, -1, 0, 0, 0, x2 * x1, x2 * y1, x2);
    A.push(0, 0, 0, -x1, -y1, -1, y2 * x1, y2 * y1, y2);
  }
  const h = smallestRightSingularVec(A, pts.length * 2, 9);
  if (Math.abs(h[8]) < 1e-10) {
    // Still keep normalized
    return h as Mat3;
  }
  const s = 1 / h[8];
  return h.map((v) => v * s) as Mat3;
}

function normalizePoints2D(xs: number[], ys: number[]): {
  nx: number[]; ny: number[]; cx: number; cy: number; scale: number;
} {
  const n = xs.length;
  let cx = 0, cy = 0;
  for (let i = 0; i < n; i++) {
    cx += xs[i];
    cy += ys[i];
  }
  cx /= n;
  cy /= n;
  let meanD = 0;
  for (let i = 0; i < n; i++) {
    meanD += Math.hypot(xs[i] - cx, ys[i] - cy);
  }
  meanD /= n;
  const scale = meanD > 1e-8 ? Math.SQRT2 / meanD : 1;
  return {
    nx: xs.map((x) => (x - cx) * scale),
    ny: ys.map((y) => (y - cy) * scale),
    cx,
    cy,
    scale,
  };
}

function applyNormHomography(pts: CalibratedMatch[]): Mat3 | null {
  const nA = normalizePoints2D(pts.map((p) => p.xA), pts.map((p) => p.yA));
  const nB = normalizePoints2D(pts.map((p) => p.xB), pts.map((p) => p.yB));
  const normPts: Array<[number, number, number, number]> = pts.map((_, k) => [
    nA.nx[k], nA.ny[k], nB.nx[k], nB.ny[k],
  ]);
  const Hn = computeHomography4(normPts);
  if (!Hn) return null;
  // Unnormalize: H = inv(TB) * Hn * TA
  const TA: Mat3 = [nA.scale, 0, -nA.scale * nA.cx, 0, nA.scale, -nA.scale * nA.cy, 0, 0, 1];
  const TBinv: Mat3 = [1 / nB.scale, 0, nB.cx, 0, 1 / nB.scale, nB.cy, 0, 0, 1];
  const H = mat3Mul(TBinv, mat3Mul(Hn, TA));
  const det = mat3Det(H);
  if (Math.abs(det) < 1e-12) return null;
  const sign = det < 0 ? -1 : 1;
  const norm = Math.hypot(...H) || 1;
  return H.map((v) => (v / norm) * sign) as Mat3;
}

function homographySymmetricError(H: Mat3, Hinv: Mat3, m: CalibratedMatch, focal: number): number {
  // Forward A -> B
  const pB = mat3Vec(H, [m.xA, m.yA, 1]);
  if (Math.abs(pB[2]) < 1e-8) return 1e6;
  const e1 = Math.hypot(pB[0] / pB[2] - m.xB, pB[1] / pB[2] - m.yB) * focal;
  // Backward B -> A
  const pA = mat3Vec(Hinv, [m.xB, m.yB, 1]);
  if (Math.abs(pA[2]) < 1e-8) return 1e6;
  const e2 = Math.hypot(pA[0] / pA[2] - m.xA, pA[1] / pA[2] - m.yA) * focal;
  return (e1 + e2) * 0.5;
}

function computeEssential8(pts: CalibratedMatch[]): Mat3 | null {
  const nA = normalizePoints2D(pts.map((p) => p.xA), pts.map((p) => p.yA));
  const nB = normalizePoints2D(pts.map((p) => p.xB), pts.map((p) => p.yB));

  const A: number[] = [];
  for (let k = 0; k < pts.length; k++) {
    const x1 = nA.nx[k], y1 = nA.ny[k];
    const x2 = nB.nx[k], y2 = nB.ny[k];
    A.push(x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1);
  }
  const e = smallestRightSingularVec(A, pts.length, 9) as Mat3;
  const TA: Mat3 = [nA.scale, 0, -nA.scale * nA.cx, 0, nA.scale, -nA.scale * nA.cy, 0, 0, 1];
  const TBt: Mat3 = [nB.scale, 0, 0, 0, nB.scale, 0, -nB.scale * nB.cx, -nB.scale * nB.cy, 1];
  const Eraw = mat3Mul(TBt, mat3Mul(e, TA));

  // Enforce essential constraint: singular values = (s, s, 0)
  const { U, sigma, V } = svd3x3(Eraw);
  const s = (sigma[0] + sigma[1]) * 0.5;
  if (s < 1e-10) return null;
  const diag: Mat3 = [s, 0, 0, 0, s, 0, 0, 0, 0];
  return mat3Mul(U, mat3Mul(diag, mat3T(V)));
}

function sampsonErrorPx(E: Mat3, m: CalibratedMatch, focal: number): number {
  const x1: Vec3 = [m.xA, m.yA, 1];
  const x2: Vec3 = [m.xB, m.yB, 1];
  const Ex1 = mat3Vec(E, x1);
  const Etx2 = mat3Vec(mat3T(E), x2);
  const x2tEx1 = vecDot(x2, Ex1);
  const denom = Ex1[0] * Ex1[0] + Ex1[1] * Ex1[1] + Etx2[0] * Etx2[0] + Etx2[1] * Etx2[1];
  if (denom < 1e-12) return 1e6;
  return (Math.abs(x2tEx1) / Math.sqrt(denom)) * focal;
}

/** Exact linear DLT triangulation of a single 3D point from >= 2 calibrated camera observations. */
export function triangulateDLT(
  observations: Array<{ R: Mat3; C: Vec3; x: number; y: number; weight?: number }>
): Vec3 | null {
  if (observations.length < 2) return null;
  const A: number[] = [];
  for (const obs of observations) {
    const { R, C, x, y } = obs;
    const w = obs.weight ?? 1.0;
    const t0 = -(R[0] * C[0] + R[1] * C[1] + R[2] * C[2]);
    const t1 = -(R[3] * C[0] + R[4] * C[1] + R[5] * C[2]);
    const t2 = -(R[6] * C[0] + R[7] * C[1] + R[8] * C[2]);
    A.push(
      w * (x * R[6] - R[0]),
      w * (x * R[7] - R[1]),
      w * (x * R[8] - R[2]),
      w * (x * t2 - t0),
    );
    A.push(
      w * (y * R[6] - R[3]),
      w * (y * R[7] - R[4]),
      w * (y * R[8] - R[5]),
      w * (y * t2 - t1),
    );
  }
  const v = smallestRightSingularVec(A, observations.length * 2, 4);
  if (Math.abs(v[3]) < 1e-9) return null;
  return [v[0] / v[3], v[1] / v[3], v[2] / v[3]];
}

/** Quick nonlinear Gauss-Newton refinement of a single 3D point holding cameras fixed. */
export function refinePoint3D(
  X0: Vec3,
  observations: Array<{ ext: CamExtrinsics; u: number; v: number; weight?: number }>,
  iters = 6
): Vec3 {
  let X: Vec3 = [X0[0], X0[1], X0[2]];
  for (let it = 0; it < iters; it++) {
    const H: Mat3 = [1e-6, 0, 0, 0, 1e-6, 0, 0, 0, 1e-6];
    const g: Vec3 = [0, 0, 0];
    for (const obs of observations) {
      const { ext, u, v } = obs;
      const w = obs.weight ?? 1.0;
      const f = focalFromPose(ext.fovDeg, ext.aspect);
      const q = vecSub(X, ext.C);
      const px = ext.R[0] * q[0] + ext.R[1] * q[1] + ext.R[2] * q[2];
      const py = ext.R[3] * q[0] + ext.R[4] * q[1] + ext.R[5] * q[2];
      const pz = ext.R[6] * q[0] + ext.R[7] * q[1] + ext.R[8] * q[2];
      if (pz <= 1e-4) continue;
      const xn = px / pz;
      const yn = py / pz;
      const [ox, oy] = uvToCamXY(u, v, ext.fovDeg, ext.aspect);
      const rx = f * (xn - ox);
      const ry = f * (yn - oy);
      const invZ = f / pz;

      // J = invZ * [[1,0,-xn],[0,1,-yn]] * R
      const jx0 = invZ * (ext.R[0] - xn * ext.R[6]);
      const jx1 = invZ * (ext.R[1] - xn * ext.R[7]);
      const jx2 = invZ * (ext.R[2] - xn * ext.R[8]);
      const jy0 = invZ * (ext.R[3] - yn * ext.R[6]);
      const jy1 = invZ * (ext.R[4] - yn * ext.R[7]);
      const jy2 = invZ * (ext.R[5] - yn * ext.R[8]);

      const ww = w * w;
      H[0] += ww * (jx0 * jx0 + jy0 * jy0);
      H[1] += ww * (jx0 * jx1 + jy0 * jy1);
      H[2] += ww * (jx0 * jx2 + jy0 * jy2);
      H[4] += ww * (jx1 * jx1 + jy1 * jy1);
      H[5] += ww * (jx1 * jx2 + jy1 * jy2);
      H[8] += ww * (jx2 * jx2 + jy2 * jy2);

      g[0] -= ww * (jx0 * rx + jy0 * ry);
      g[1] -= ww * (jx1 * rx + jy1 * ry);
      g[2] -= ww * (jx2 * rx + jy2 * ry);
    }
    H[3] = H[1];
    H[6] = H[2];
    H[7] = H[5];
    const Hinv = inv3x3(H);
    if (!Hinv) break;
    const dX = mat3Vec(Hinv, g);
    const step = vecNorm(dX);
    if (step > 5.0 || !Number.isFinite(step)) break;
    X = vecAdd(X, dX);
    if (step < 1e-5) break;
  }
  return X;
}

/** Triangulation angle (degrees) between two rays observing 3D point X. */
function triangulationAngleDeg(C1: Vec3, C2: Vec3, X: Vec3): number {
  const v1 = vecNormalize(vecSub(X, C1));
  const v2 = vecNormalize(vecSub(X, C2));
  return (Math.acos(Math.max(-1, Math.min(1, vecDot(v1, v2)))) * 180) / Math.PI;
}

/** Decomposes Essential Matrix E into the unique cheirality-valid (Rji, tji). */
function decomposeEssential(
  E: Mat3,
  matches: CalibratedMatch[]
): { Rji: Mat3; tji: Vec3; goodCount: number; medianParallaxDeg: number } | null {
  const { U, V } = svd3x3(E);
  const W: Mat3 = [0, -1, 0, 1, 0, 0, 0, 0, 1];
  const Wt = mat3T(W);
  const R1raw = mat3Mul(U, mat3Mul(W, mat3T(V)));
  const R2raw = mat3Mul(U, mat3Mul(Wt, mat3T(V)));
  const R1 = mat3Det(R1raw) < 0 ? (R1raw.map((v) => -v) as Mat3) : R1raw;
  const R2 = mat3Det(R2raw) < 0 ? (R2raw.map((v) => -v) as Mat3) : R2raw;
  const tPos: Vec3 = vecNormalize([U[2], U[5], U[8]]);
  const tNeg: Vec3 = [-tPos[0], -tPos[1], -tPos[2]];

  const candidates: Array<{ R: Mat3; t: Vec3 }> = [
    { R: R1, t: tPos },
    { R: R1, t: tNeg },
    { R: R2, t: tPos },
    { R: R2, t: tNeg },
  ];

  const I = mat3Identity();
  const C0: Vec3 = [0, 0, 0];

  let best: { Rji: Mat3; tji: Vec3; goodCount: number; medianParallaxDeg: number } | null = null;
  for (const cand of candidates) {
    const C1 = vecScale(mat3Vec(mat3T(cand.R), cand.t), -1);
    let good = 0;
    const angles: number[] = [];
    for (let k = 0; k < Math.min(matches.length, 40); k++) {
      const m = matches[k];
      const X = triangulateDLT([
        { R: I, C: C0, x: m.xA, y: m.yA },
        { R: cand.R, C: C1, x: m.xB, y: m.yB },
      ]);
      if (!X) continue;
      const z0 = X[2];
      const p1 = mat3Vec(cand.R, vecSub(X, C1));
      if (z0 > 0.05 && p1[2] > 0.05 && z0 < 200 && p1[2] < 200) {
        good++;
        angles.push(triangulationAngleDeg(C0, C1, X));
      }
    }
    if (!best || good > best.goodCount) {
      angles.sort((a, b) => a - b);
      best = {
        Rji: cand.R,
        tji: cand.t,
        goodCount: good,
        medianParallaxDeg: angles.length > 0 ? angles[Math.floor(angles.length / 2)] : 0,
      };
    }
  }
  return best;
}

/**
 * Checks that matched points have non-degenerate 2D spatial spread (rejects tiny/clustered false hits).
 */
function hasGoodSpatialSpread(matches: CalibratedMatch[]): boolean {
  if (matches.length < 4) return false;
  let mxA = 0, myA = 0, mxB = 0, myB = 0;
  for (const m of matches) {
    mxA += m.uA; myA += m.vA; mxB += m.uB; myB += m.vB;
  }
  const n = matches.length;
  mxA /= n; myA /= n; mxB /= n; myB /= n;
  let varA = 0, varB = 0;
  for (const m of matches) {
    varA += (m.uA - mxA) ** 2 + (m.vA - myA) ** 2;
    varB += (m.uB - mxB) ** 2 + (m.vB - myB) ** 2;
  }
  const stdA = Math.sqrt(varA / n);
  const stdB = Math.sqrt(varB / n);
  return stdA > 0.045 && stdB > 0.045;
}

interface RelativePose {
  R: Mat3;
  /** Unit translation: p_B ~ R * p_A + t */
  t: Vec3;
}

/** Mean focal length of two photos, in reference pixels. */
export function pairFocalPx(a: CameraPose, b: CameraPose): number {
  return (focalFromPose(a.fov, a.aspect) + focalFromPose(b.fov, b.aspect)) * 0.5;
}

/** Number of RANSAC draws needed to pick one clean sample with 99.9 % probability. */
function ransacIterations(inlierRatio: number, sampleSize: number, max: number): number {
  const clean = Math.pow(inlierRatio, sampleSize);
  if (clean >= 0.999) return 1;
  return clean < 1e-9 ? max : Math.min(max, Math.ceil(Math.log(0.001) / Math.log(1 - clean)));
}

function rotationErrorPx(R: Mat3, m: CalibratedMatch, focal: number): number {
  const p = mat3Vec(R, [m.xA, m.yA, 1]);
  if (p[2] <= 1e-6) return 1e6;
  return Math.hypot(p[0] / p[2] - m.xB, p[1] / p[2] - m.yB) * focal;
}

/** Best rotation aligning the viewing rays of two photos (Kabsch), re-fitted on its own inliers. */
function fitPureRotation(
  matches: CalibratedMatch[],
  seed: CalibratedMatch[],
  focal: number,
  threshPx: number
): { R: Mat3; inliers: CalibratedMatch[] } {
  let R = mat3Identity();
  let inliers = seed;
  for (let round = 0; round < 5 && inliers.length >= 3; round++) {
    const M: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const m of inliers) {
      const a = vecNormalize([m.xA, m.yA, 1]);
      const b = vecNormalize([m.xB, m.yB, 1]);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) M[r * 3 + c] += b[r] * a[c];
    }
    R = closestSO3(M);
    inliers = matches.filter((m) => rotationErrorPx(R, m, focal) < threshPx);
  }
  return { R, inliers };
}

/**
 * Camera motions that explain a homography induced by a plane: H ~ R + t * n^T (Zhang & Hanson).
 * A single planar facade seen from two viewpoints admits up to two valid motions.
 */
function decomposePlanarHomography(H: Mat3, inliers: CalibratedMatch[]): RelativePose[] {
  const { sigma } = svd3x3(H);
  if (sigma[1] < 1e-9) return [];
  let Hn = H.map((v) => v / sigma[1]) as Mat3;
  const m0 = inliers[0];
  if (vecDot(mat3Vec(Hn, [m0.xA, m0.yA, 1]), [m0.xB, m0.yB, 1]) < 0) Hn = Hn.map((v) => -v) as Mat3;

  const { vectors, values } = jacobiEigenSymmetric(mat3Mul(mat3T(Hn), Hn) as number[], 3);
  const [s3, , s1] = values;
  if (s1 - s3 < 1e-7) return [];
  const column = (c: number): Vec3 => [vectors[c], vectors[3 + c], vectors[6 + c]];
  const v1 = column(2);
  const v2 = column(1);
  const v3 = column(0);
  const a = Math.sqrt(Math.max(0, 1 - s3));
  const b = Math.sqrt(Math.max(0, s1 - 1));
  const c = 1 / Math.sqrt(s1 - s3);

  const motions: RelativePose[] = [];
  for (const sign of [1, -1]) {
    // u spans, with v2, the plane directions whose length H preserves
    const u = vecScale(vecAdd(vecScale(v1, a), vecScale(v3, sign * b)), c);
    let n = vecCross(v2, u);
    const Hv2 = mat3Vec(Hn, v2);
    const Hu = mat3Vec(Hn, u);
    const Hc = vecCross(Hv2, Hu);
    const U: Mat3 = [v2[0], v2[1], v2[2], u[0], u[1], u[2], n[0], n[1], n[2]];
    const W: Mat3 = [Hv2[0], Hu[0], Hc[0], Hv2[1], Hu[1], Hc[1], Hv2[2], Hu[2], Hc[2]];
    const R = closestSO3(mat3Mul(W, U));
    let t = vecSub(mat3Vec(Hn, n), mat3Vec(R, n));
    if (vecNorm(t) < 1e-6) continue;

    // The plane must be in front of the first camera for the matched points
    let front = 0;
    for (const m of inliers) front += vecDot(n, [m.xA, m.yA, 1]) > 0 ? 1 : -1;
    if (front < 0) {
      n = vecScale(n, -1);
      t = vecScale(t, -1);
    }
    if (Math.abs(front) < inliers.length * 0.9) continue;
    motions.push({ R, t: vecNormalize(t) });
  }
  return motions;
}

function essentialFromMotion({ R, t }: RelativePose): Mat3 {
  return mat3Mul([0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0], R);
}

/** Refines a relative motion (5 degrees of freedom) on the epipolar error, with a Huber loss. */
function refineRelativePose(init: RelativePose, matches: CalibratedMatch[], focal: number, iters = 12): RelativePose {
  // Enough points for a stable estimate, few enough to stay fast on dense pairs
  const stride = Math.max(1, Math.floor(matches.length / 300));
  const pts = matches.filter((_, k) => k % stride === 0);
  const delta = 2.0;

  const apply = (pose: RelativePose, d: number[]): RelativePose => {
    const helper: Vec3 = Math.abs(pose.t[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
    const e1 = vecNormalize(vecCross(pose.t, helper));
    const e2 = vecCross(pose.t, e1);
    return {
      R: closestSO3(mat3Mul(rodriguesToMat3([d[0], d[1], d[2]]), pose.R)),
      t: vecNormalize(vecAdd(pose.t, vecAdd(vecScale(e1, d[3]), vecScale(e2, d[4])))),
    };
  };
  const residuals = (pose: RelativePose): number[] => {
    const E = essentialFromMotion(pose);
    const Et = mat3T(E);
    return pts.map((m) => {
      const l2 = mat3Vec(E, [m.xA, m.yA, 1]);
      const l1 = mat3Vec(Et, [m.xB, m.yB, 1]);
      const denom = l2[0] ** 2 + l2[1] ** 2 + l1[0] ** 2 + l1[1] ** 2;
      return ((m.xB * l2[0] + m.yB * l2[1] + l2[2]) / Math.sqrt(denom + 1e-18)) * focal;
    });
  };
  const costOf = (res: number[]) =>
    res.reduce((sum, r) => sum + (Math.abs(r) <= delta ? 0.5 * r * r : delta * (Math.abs(r) - 0.5 * delta)), 0);

  let pose = init;
  let res = residuals(pose);
  let cost = costOf(res);
  let lambda = 1e-3;
  for (let it = 0; it < iters; it++) {
    const step = 1e-6;
    const columns = [0, 1, 2, 3, 4].map((k) => {
      const d = [0, 0, 0, 0, 0];
      d[k] = step;
      const moved = residuals(apply(pose, d));
      return moved.map((v, idx) => (v - res[idx]) / step);
    });
    const A = new Float64Array(25);
    const g = new Float64Array(5);
    for (let r = 0; r < pts.length; r++) {
      const w = Math.abs(res[r]) <= delta ? 1 : delta / Math.abs(res[r]);
      for (let i = 0; i < 5; i++) {
        g[i] -= w * columns[i][r] * res[r];
        for (let j = 0; j < 5; j++) A[i * 5 + j] += w * columns[i][r] * columns[j][r];
      }
    }
    for (let i = 0; i < 5; i++) A[i * 6] += lambda * A[i * 6] + 1e-9;
    const d = solveLinearSystem(A, g, 5);
    if (!d) break;
    const candidate = apply(pose, Array.from(d));
    const candRes = residuals(candidate);
    const candCost = costOf(candRes);
    if (candCost < cost) {
      const gain = cost - candCost;
      pose = candidate;
      res = candRes;
      cost = candCost;
      lambda = Math.max(1e-7, lambda * 0.2);
      if (gain < 1e-6 * cost) break;
    } else {
      lambda *= 8;
      if (lambda > 1e6) break;
    }
  }
  return pose;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return Infinity;
  return [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
}

/**
 * Finds the camera motion between two photos and rejects unrelated pairs.
 *
 * Three explanations are compared: a pure rotation (panorama), a translation in front of a plane
 * (facade, where the 8-point algorithm is degenerate) and a general translation. A homography alone
 * never proves a panorama, because a flat wall seen from two places also produces one.
 */
export function verifyPairGeometry(
  i: number,
  j: number,
  rawMatches: CalibratedMatch[],
  focal: number,
  minInliers = 8,
  forceRotation = false
): VerifiedPair | null {
  if (rawMatches.length < minInliers) return null;

  const hThreshPx = 6.0;
  const eThreshPx = 4.0;
  const rng = makeRng(i * 73856093 + j * 19349663 + rawMatches.length);
  const total = rawMatches.length;

  // 1. Homography RANSAC (4-point normalized DLT)
  let bestH: Mat3 | null = null;
  let hInliers: CalibratedMatch[] = [];
  let hIters = 800;
  for (let it = 0; it < hIters; it++) {
    const idxs = sampleK(total, 4, rng);
    if (idxs.length < 4) break;
    const H = applyNormHomography(idxs.map((k) => rawMatches[k]));
    const Hinv = H ? inv3x3(H) : null;
    if (!H || !Hinv) continue;
    const inliers = rawMatches.filter((m) => homographySymmetricError(H, Hinv, m, focal) < hThreshPx);
    if (inliers.length > hInliers.length) {
      bestH = H;
      hInliers = inliers;
      hIters = Math.max(20, ransacIterations(inliers.length / total, 4, 800));
    }
  }
  if (bestH && hInliers.length >= 4) {
    const refined = applyNormHomography(hInliers);
    const inverse = refined ? inv3x3(refined) : null;
    if (refined && inverse) {
      const inliers = rawMatches.filter((m) => homographySymmetricError(refined, inverse, m, focal) < hThreshPx);
      if (inliers.length >= hInliers.length) {
        bestH = refined;
        hInliers = inliers;
      }
    }
  }

  // 2. Pure rotation, seeded by the homography
  const rotation = fitPureRotation(rawMatches, hInliers, focal, hThreshPx);
  const rotationErr = medianOf(rotation.inliers.map((m) => rotationErrorPx(rotation.R, m, focal)));

  // 3. Candidate translations: 8-point RANSAC, planar decomposition, and generic starts for small sets
  const candidates: RelativePose[] = [];
  if (total >= 8) {
    let bestE: Mat3 | null = null;
    let eInliers: CalibratedMatch[] = [];
    let eIters = 1200;
    for (let it = 0; it < eIters; it++) {
      const idxs = sampleK(total, 8, rng);
      if (idxs.length < 8) break;
      const E = computeEssential8(idxs.map((k) => rawMatches[k]));
      if (!E) continue;
      const inliers = rawMatches.filter((m) => sampsonErrorPx(E, m, focal) < eThreshPx);
      if (inliers.length > eInliers.length) {
        bestE = E;
        eInliers = inliers;
        eIters = Math.max(30, ransacIterations(inliers.length / total, 8, 1200));
      }
    }
    if (bestE && eInliers.length >= 8) {
      const refined = computeEssential8(eInliers) ?? bestE;
      for (const E of [bestE, refined]) {
        const motion = decomposeEssential(E, eInliers);
        if (motion) candidates.push({ R: motion.Rji, t: motion.tji });
      }
    }
  }
  if (bestH && hInliers.length >= 4) candidates.push(...decomposePlanarHomography(bestH, hInliers));
  if (total >= 6 && total <= 30 && hInliers.length >= 4) {
    for (const axis of [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as Vec3[]) candidates.push({ R: rotation.R, t: axis });
  }

  interface ScoredMotion {
    pose: RelativePose;
    inliers: CalibratedMatch[];
    error: number;
    parallax: number;
  }
  const scored: ScoredMotion[] = [];
  for (const candidate of candidates) {
    let pose = candidate;
    let inliers = rawMatches.filter((m) => sampsonErrorPx(essentialFromMotion(pose), m, focal) < eThreshPx * 2);
    if (inliers.length < 5) continue;
    for (let round = 0; round < 2; round++) {
      pose = refineRelativePose(pose, inliers, focal);
      const E = essentialFromMotion(pose);
      inliers = rawMatches.filter((m) => sampsonErrorPx(E, m, focal) < eThreshPx);
      if (inliers.length < 5) break;
    }
    if (inliers.length < Math.max(6, minInliers) || !hasGoodSpatialSpread(inliers)) continue;

    // Pick the translation sign, and drop motions that put the points behind the cameras
    const E = essentialFromMotion(pose);
    const signed = decomposeEssential(E, inliers);
    const checked = Math.min(inliers.length, 40);
    if (!signed || signed.goodCount < checked * 0.75) continue;
    scored.push({
      pose: { R: signed.Rji, t: signed.tji },
      inliers,
      error: medianOf(inliers.map((m) => sampsonErrorPx(E, m, focal))),
      parallax: signed.medianParallaxDeg,
    });
  }
  scored.sort((a, b) => b.inliers.length - a.inliers.length || a.error - b.error);
  const best = scored[0];

  const rotationOk =
    rotation.inliers.length >= minInliers && hasGoodSpatialSpread(rotation.inliers) && rotationErr < hThreshPx * 0.6;
  // An epipolar line constrains less than a point: demand clearly more evidence from a translation
  const rotationExplainsAll = !best || rotation.inliers.length >= best.inliers.length * 0.85;

  if (rotationOk && (forceRotation || rotationExplainsAll)) {
    return {
      i,
      j,
      model: 'rotation',
      inliers: rotation.inliers,
      Rji: rotation.R,
      tji: [0, 0, 0],
      medianParallaxDeg: 0,
      medianErrorPx: rotationErr,
    };
  }
  if (!best) return null;

  // Two different motions can fit a single plane equally well: keep both, a third photo decides
  const twin = scored.find(
    (s) =>
      s !== best &&
      s.inliers.length >= best.inliers.length * 0.95 &&
      (vecDot(s.pose.t, best.pose.t) < 0.985 || rotationAngleDeg(s.pose.R, best.pose.R) > 2)
  );
  return {
    i,
    j,
    model: 'translation',
    inliers: best.inliers,
    Rji: best.pose.R,
    tji: best.pose.t,
    alternative: twin ? { Rji: twin.pose.R, tji: twin.pose.t } : undefined,
    medianParallaxDeg: best.parallax,
    medianErrorPx: best.error,
  };
}

/** Angle (degrees) between two rotations. */
export function rotationAngleDeg(A: Mat3, B: Mat3): number {
  const D = mat3Mul(A, mat3T(B));
  return (Math.acos(Math.max(-1, Math.min(1, (D[0] + D[4] + D[8] - 1) / 2))) * 180) / Math.PI;
}

// ============================================================================
// Camera Pose Estimation (P3P RANSAC + LM Refinement)
// ============================================================================

export interface PointObservation3D {
  X: Vec3;
  u: number;
  v: number;
  weight?: number;
}

/** Real roots of a x^4 + b x^3 + c x^2 + d x + e (Durand-Kerner). */
function realQuarticRoots(a: number, b: number, c: number, d: number, e: number): number[] {
  if (Math.abs(a) < 1e-12) return [];
  const p = [b / a, c / a, d / a, e / a];
  const re = [1, 0.4, -0.65, -0.72];
  const im = [0, 0.9, 0.72, -0.41];
  for (let it = 0; it < 60; it++) {
    let change = 0;
    for (let k = 0; k < 4; k++) {
      let nr = 1, ni = 0;
      for (const coef of p) {
        const r = nr * re[k] - ni * im[k] + coef;
        ni = nr * im[k] + ni * re[k];
        nr = r;
      }
      let dr = 1, di = 0;
      for (let m = 0; m < 4; m++) {
        if (m === k) continue;
        const xr = re[k] - re[m], xi = im[k] - im[m];
        const r = dr * xr - di * xi;
        di = dr * xi + di * xr;
        dr = r;
      }
      const den = dr * dr + di * di || 1e-30;
      const qr = (nr * dr + ni * di) / den;
      const qi = (ni * dr - nr * di) / den;
      re[k] -= qr;
      im[k] -= qi;
      change = Math.max(change, Math.abs(qr) + Math.abs(qi));
    }
    if (change < 1e-12) break;
  }
  return re.filter((_, k) => Math.abs(im[k]) < 1e-4 * Math.max(1, Math.abs(re[k])));
}

/**
 * Camera poses seeing three known 3D points along three rays (Grunert's P3P).
 * Works on coplanar points, unlike the linear DLT, so it can be used on facades.
 */
export function solveP3P(X: [Vec3, Vec3, Vec3], rays: [Vec3, Vec3, Vec3]): Array<{ R: Mat3; C: Vec3 }> {
  const a2 = vecNorm(vecSub(X[1], X[2])) ** 2;
  const b2 = vecNorm(vecSub(X[0], X[2])) ** 2;
  const c2 = vecNorm(vecSub(X[0], X[1])) ** 2;
  if (Math.min(a2, b2, c2) < 1e-10) return [];
  const cosA = vecDot(rays[1], rays[2]);
  const cosB = vecDot(rays[0], rays[2]);
  const cosG = vecDot(rays[0], rays[1]);
  const q = (a2 - c2) / b2;
  const r = (a2 + c2) / b2;

  const roots = realQuarticRoots(
    (q - 1) ** 2 - ((4 * c2) / b2) * cosA ** 2,
    4 * (q * (1 - q) * cosB - (1 - r) * cosA * cosG + ((2 * c2) / b2) * cosA ** 2 * cosB),
    2 * (q * q - 1 + 2 * q * q * cosB ** 2 + 2 * ((b2 - c2) / b2) * cosA ** 2 -
      4 * r * cosA * cosB * cosG + 2 * ((b2 - a2) / b2) * cosG ** 2),
    4 * (-q * (1 + q) * cosB + ((2 * a2) / b2) * cosG ** 2 * cosB - (1 - r) * cosA * cosG),
    (1 + q) ** 2 - ((4 * a2) / b2) * cosG ** 2
  );

  const frame = (p: [Vec3, Vec3, Vec3]): Mat3 | null => {
    const e1 = vecSub(p[1], p[0]);
    const n = vecCross(e1, vecSub(p[2], p[0]));
    if (vecNorm(n) < 1e-9) return null;
    const x = vecNormalize(e1);
    const z = vecNormalize(n);
    const y = vecCross(z, x);
    return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
  };
  const world = frame(X);
  if (!world) return [];

  const poses: Array<{ R: Mat3; C: Vec3 }> = [];
  for (const v of roots) {
    const den = 2 * (cosG - v * cosA);
    const s1sq = b2 / (1 + v * v - 2 * v * cosB);
    if (v <= 0 || Math.abs(den) < 1e-9 || !(s1sq > 0)) continue;
    const u = ((q - 1) * v * v - 2 * q * cosB * v + 1 + q) / den;
    if (u <= 0) continue;
    const s1 = Math.sqrt(s1sq);
    const cam: [Vec3, Vec3, Vec3] = [
      vecScale(rays[0], s1),
      vecScale(rays[1], u * s1),
      vecScale(rays[2], v * s1),
    ];
    const local = frame(cam);
    if (!local) continue;
    const R = mat3Mul(local, mat3T(world));
    poses.push({ R, C: vecSub(X[0], mat3Vec(mat3T(R), cam[0])) });
  }
  return poses;
}

/** Robust camera pose from 2D-3D correspondences: P3P + RANSAC, then Levenberg-Marquardt. */
export function solvePnPRansac(
  corrs: PointObservation3D[],
  fovDeg: number,
  aspect: number,
  options: { seed?: number; threshPx?: number; maxIters?: number } = {}
): { ext: CamExtrinsics; inliers: PointObservation3D[] } | null {
  if (corrs.length < 4) return null;
  const { seed = 42, threshPx = 10, maxIters = 2000 } = options;
  const rng = makeRng(seed);
  const rays = corrs.map((c): Vec3 => {
    const [x, y] = uvToCamXY(c.u, c.v, fovDeg, aspect);
    return vecNormalize([x, y, 1]);
  });
  const inliersOf = (ext: CamExtrinsics, limit: number) =>
    corrs.filter((c) => {
      const e = reprojectionErrorPx(ext, c.X, c.u, c.v);
      return e !== null && e < limit;
    });

  let best: CamExtrinsics | null = null;
  let bestCount = 3;
  let iters = maxIters;
  for (let it = 0; it < iters; it++) {
    const s = sampleK(corrs.length, 3, rng);
    if (s.length < 3) break;
    const poses = solveP3P([corrs[s[0]].X, corrs[s[1]].X, corrs[s[2]].X], [rays[s[0]], rays[s[1]], rays[s[2]]]);
    for (const { R, C } of poses) {
      const ext: CamExtrinsics = { R, C, fovDeg, aspect, registered: true };
      const count = inliersOf(ext, threshPx).length;
      if (count > bestCount) {
        best = ext;
        bestCount = count;
        iters = Math.max(30, ransacIterations(count / corrs.length, 3, maxIters));
      }
    }
  }
  if (!best) return null;

  // Alternate refinement and inlier selection until the consensus set is stable
  let inliers = inliersOf(best, threshPx);
  for (let round = 0; round < 4; round++) {
    const refined = refineCameraPoseLM(best, inliers, 20);
    const next = inliersOf(refined, threshPx);
    if (next.length < inliers.length) break;
    best = refined;
    if (next.length === inliers.length) break;
    inliers = next;
  }
  return { ext: best, inliers };
}

/** 6-DOF Levenberg-Marquardt camera pose refinement holding 3D points fixed. */
export function refineCameraPoseLM(
  init: CamExtrinsics,
  corrs: Array<{ X: Vec3; u: number; v: number; weight?: number }>,
  iters = 20,
  _focalOverride?: number
): CamExtrinsics {
  let R: Mat3 = [...init.R] as Mat3;
  let C: Vec3 = [...init.C] as Vec3;
  const f = _focalOverride ?? focalFromPose(init.fovDeg, init.aspect);
  const deltaHuber = 4.0;
  let lambda = 1e-3;

  const evalCost = (Rt: Mat3, Ct: Vec3) => {
    let cost = 0;
    for (const c of corrs) {
      const q = vecSub(c.X, Ct);
      const px = Rt[0] * q[0] + Rt[1] * q[1] + Rt[2] * q[2];
      const py = Rt[3] * q[0] + Rt[4] * q[1] + Rt[5] * q[2];
      const pz = Rt[6] * q[0] + Rt[7] * q[1] + Rt[8] * q[2];
      if (pz <= 1e-3) {
        cost += 1e4;
        continue;
      }
      const [ox, oy] = uvToCamXY(c.u, c.v, init.fovDeg, init.aspect);
      const rx = f * (px / pz - ox);
      const ry = f * (py / pz - oy);
      const r = Math.hypot(rx, ry);
      const w = c.weight ?? 1.0;
      const h = r <= deltaHuber ? 0.5 * r * r : deltaHuber * (r - 0.5 * deltaHuber);
      cost += w * w * h;
    }
    return cost;
  };

  let curCost = evalCost(R, C);
  for (let it = 0; it < iters; it++) {
    const H = new Float64Array(36);
    const g = new Float64Array(6);

    for (const c of corrs) {
      const q = vecSub(c.X, C);
      const px = R[0] * q[0] + R[1] * q[1] + R[2] * q[2];
      const py = R[3] * q[0] + R[4] * q[1] + R[5] * q[2];
      const pz = R[6] * q[0] + R[7] * q[1] + R[8] * q[2];
      if (pz <= 1e-3) continue;
      const xn = px / pz;
      const yn = py / pz;
      const [ox, oy] = uvToCamXY(c.u, c.v, init.fovDeg, init.aspect);
      const rx = f * (xn - ox);
      const ry = f * (yn - oy);
      const r = Math.hypot(rx, ry);
      const huberW = r <= deltaHuber ? 1.0 : deltaHuber / r;
      const w = (c.weight ?? 1.0);
      const ww = w * w * huberW;

      // J_rot (left-mult perturbation: p' = exp([w]_x) p)
      const jr0 = [f * (-xn * yn), f * (1 + xn * xn), f * (-yn)];
      const jr1 = [f * (-(1 + yn * yn)), f * (xn * yn), f * xn];
      // J_C = -(f / pz) * [[1,0,-xn],[0,1,-yn]] * R
      const invZ = -f / pz;
      const jc0 = [invZ * (R[0] - xn * R[6]), invZ * (R[1] - xn * R[7]), invZ * (R[2] - xn * R[8])];
      const jc1 = [invZ * (R[3] - yn * R[6]), invZ * (R[4] - yn * R[7]), invZ * (R[5] - yn * R[8])];

      const j0 = [jr0[0], jr0[1], jr0[2], jc0[0], jc0[1], jc0[2]];
      const j1 = [jr1[0], jr1[1], jr1[2], jc1[0], jc1[1], jc1[2]];
      for (let a = 0; a < 6; a++) {
        g[a] -= ww * (j0[a] * rx + j1[a] * ry);
        for (let b = a; b < 6; b++) {
          H[a * 6 + b] += ww * (j0[a] * j0[b] + j1[a] * j1[b]);
        }
      }
    }
    for (let a = 0; a < 6; a++) {
      for (let b = 0; b < a; b++) H[a * 6 + b] = H[b * 6 + a];
      H[a * 6 + a] += lambda * Math.max(1, H[a * 6 + a]);
    }

    const step = solveLinearSystem(H, g, 6);
    if (!step) break;
    const dR = rodriguesToMat3([step[0], step[1], step[2]]);
    const Rnew = closestSO3(mat3Mul(dR, R));
    const Cnew: Vec3 = [C[0] + step[3], C[1] + step[4], C[2] + step[5]];
    const newCost = evalCost(Rnew, Cnew);
    if (newCost < curCost) {
      const mag = Math.hypot(...step);
      R = Rnew;
      C = Cnew;
      curCost = newCost;
      lambda = Math.max(1e-6, lambda * 0.3);
      if (mag < 1e-6) break;
    } else {
      lambda = Math.min(1e6, lambda * 5.0);
    }
  }

  return { R, C, fovDeg: init.fovDeg, aspect: init.aspect, registered: true };
}

// ============================================================================
// Pure-Rotation (Panorama) Spherical Bundle Adjustment
// ============================================================================

/**
 * Pure-rotation Levenberg-Marquardt Bundle Adjustment (fixed nodal center C_i = [0,0,0]).
 * Alternates exact unit-ray track averaging with joint SO(3) camera rotation optimization.
 */
function runRotationBundleAdjustment(
  cams: CamExtrinsics[],
  tracks: MultiViewTrack[],
  iters = 24
): { reprojectionErrorPx: number | null } {
  const regIdx = cams.map((c, i) => (c.registered ? i : -1)).filter((i) => i >= 0);
  if (regIdx.length < 2) return { reprojectionErrorPx: null };

  const localSlot = new Map<number, number>();
  regIdx.forEach((ci, slot) => localSlot.set(ci, slot));
  const N = regIdx.length;
  const fixedCam = regIdx[0];
  const deltaHuber = 4.0;

  // Store unit world direction d_k for each active track
  const activeTracks = tracks.filter((t) => {
    const c = t.observations.filter((o) => localSlot.has(o.photoIdx)).length;
    return c >= 2;
  });
  if (activeTracks.length === 0) return { reprojectionErrorPx: null };

  const dirs: Vec3[] = new Array(activeTracks.length);
  const updateDirs = () => {
    for (let k = 0; k < activeTracks.length; k++) {
      let sx = 0, sy = 0, sz = 0;
      for (const obs of activeTracks[k].observations) {
        const cam = cams[obs.photoIdx];
        if (!cam.registered) continue;
        const [x, y] = uvToCamXY(obs.u, obs.v, cam.fovDeg, cam.aspect);
        const rayCam = vecNormalize([x, y, 1]);
        const rayW = mat3Vec(mat3T(cam.R), rayCam);
        const w = obs.weight;
        sx += rayW[0] * w;
        sy += rayW[1] * w;
        sz += rayW[2] * w;
      }
      dirs[k] = vecNormalize([sx, sy, sz]);
    }
  };

  let lambda = 1e-3;
  for (let it = 0; it < iters; it++) {
    updateDirs();

    // Optimize 3 DOF rotation per registered camera (gauge-fixing fixedCam)
    const dim = N * 3;
    const H = new Float64Array(dim * dim);
    const g = new Float64Array(dim);

    const evalCost = (Rlist: Mat3[]) => {
      let cost = 0;
      for (let k = 0; k < activeTracks.length; k++) {
        const dk = dirs[k];
        for (const obs of activeTracks[k].observations) {
          const slot = localSlot.get(obs.photoIdx);
          if (slot === undefined) continue;
          const cam = cams[obs.photoIdx];
          const p = mat3Vec(Rlist[slot], dk);
          if (p[2] <= 1e-3) {
            cost += 1e4;
            continue;
          }
          const f = focalFromPose(cam.fovDeg, cam.aspect);
          const [ox, oy] = uvToCamXY(obs.u, obs.v, cam.fovDeg, cam.aspect);
          const r = Math.hypot(f * (p[0] / p[2] - ox), f * (p[1] / p[2] - oy));
          const h = r <= deltaHuber ? 0.5 * r * r : deltaHuber * (r - 0.5 * deltaHuber);
          cost += obs.weight * obs.weight * h;
        }
      }
      return cost;
    };

    const curRs = regIdx.map((ci) => cams[ci].R);
    const curCost = evalCost(curRs);

    for (let k = 0; k < activeTracks.length; k++) {
      const dk = dirs[k];
      for (const obs of activeTracks[k].observations) {
        const slot = localSlot.get(obs.photoIdx);
        if (slot === undefined || obs.photoIdx === fixedCam) continue;
        const cam = cams[obs.photoIdx];
        const p = mat3Vec(cam.R, dk);
        if (p[2] <= 1e-3) continue;
        const f = focalFromPose(cam.fovDeg, cam.aspect);
        const xn = p[0] / p[2];
        const yn = p[1] / p[2];
        const [ox, oy] = uvToCamXY(obs.u, obs.v, cam.fovDeg, cam.aspect);
        const rx = f * (xn - ox);
        const ry = f * (yn - oy);
        const r = Math.hypot(rx, ry);
        const huberW = r <= deltaHuber ? 1.0 : deltaHuber / r;
        const ww = obs.weight * obs.weight * huberW;

        const j0 = [f * (-xn * yn), f * (1 + xn * xn), f * (-yn)];
        const j1 = [f * (-(1 + yn * yn)), f * (xn * yn), f * xn];
        const base = slot * 3;
        for (let a = 0; a < 3; a++) {
          g[base + a] -= ww * (j0[a] * rx + j1[a] * ry);
          for (let b = a; b < 3; b++) {
            H[(base + a) * dim + (base + b)] += ww * (j0[a] * j0[b] + j1[a] * j1[b]);
          }
        }
      }
    }

    for (let a = 0; a < dim; a++) {
      for (let b = 0; b < a; b++) H[a * dim + b] = H[b * dim + a];
      const isFixed = a < 3; // slot 0 is fixedCam
      if (isFixed) {
        H[a * dim + a] = 1;
        g[a] = 0;
      } else {
        H[a * dim + a] += lambda * Math.max(1, H[a * dim + a]);
      }
    }

    const step = solveLinearSystem(H, g, dim);
    if (!step) break;

    const candRs = regIdx.map((ci, slot) => {
      if (ci === fixedCam) return cams[ci].R;
      const dR = rodriguesToMat3([step[slot * 3], step[slot * 3 + 1], step[slot * 3 + 2]]);
      return closestSO3(mat3Mul(dR, cams[ci].R));
    });

    const newCost = evalCost(candRs);
    if (newCost < curCost) {
      regIdx.forEach((ci, slot) => {
        cams[ci].R = candRs[slot];
      });
      lambda = Math.max(1e-6, lambda * 0.35);
      const maxStep = Math.max(...Array.from(step, Math.abs));
      if (maxStep < 1e-5) break;
    } else {
      lambda = Math.min(1e6, lambda * 4.0);
    }
  }

  // Final unit directions placed on a 6.5m celestial panorama sphere
  updateDirs();
  let sumSq = 0;
  let count = 0;
  for (let k = 0; k < activeTracks.length; k++) {
    const t = activeTracks[k];
    t.pos = vecScale(dirs[k], 6.5);
    let tErr = 0, tCnt = 0;
    for (const obs of t.observations) {
      const cam = cams[obs.photoIdx];
      if (!cam.registered) continue;
      const e = reprojectionErrorPx(cam, t.pos, obs.u, obs.v);
      if (e !== null) {
        sumSq += e * e;
        count++;
        tErr += e;
        tCnt++;
      }
    }
    t.reprojErrPx = tCnt > 0 ? tErr / tCnt : undefined;
  }

  return {
    reprojectionErrorPx: count > 0 ? Math.sqrt(sumSq / count) : null,
  };
}

// ============================================================================
// Global 6-DOF Sparse Schur-Complement Levenberg-Marquardt Bundle Adjustment
// ============================================================================

export function runGlobalBundleAdjustment(
  cams: CamExtrinsics[],
  tracks: MultiViewTrack[],
  fixedCamIdx: number,
  secondScaleCamIdx: number | null,
  iters = 25,
  huberDeltaPx = 3.5
): { reprojectionErrorPx: number | null; inlierObsCount: number } {
  const regIdx = cams.map((c, i) => (c.registered ? i : -1)).filter((i) => i >= 0);
  if (regIdx.length < 2) return { reprojectionErrorPx: null, inlierObsCount: 0 };

  const slotOfCam = new Map<number, number>();
  regIdx.forEach((ci, s) => slotOfCam.set(ci, s));
  const fixedSlot = slotOfCam.get(fixedCamIdx) ?? 0;

  // Record initial gauge baseline direction & length if fixing scale
  const scaleSlot =
    secondScaleCamIdx !== null && slotOfCam.has(secondScaleCamIdx) && secondScaleCamIdx !== fixedCamIdx
      ? slotOfCam.get(secondScaleCamIdx)!
      : null;
  const fixedBaseline =
    scaleSlot !== null ? vecNorm(vecSub(cams[regIdx[scaleSlot]].C, cams[regIdx[fixedSlot]].C)) : null;

  const activeTracks = tracks.filter((t) => {
    if (!t.pos) return false;
    let cnt = 0;
    for (const obs of t.observations) {
      if (slotOfCam.has(obs.photoIdx)) cnt++;
    }
    return cnt >= 2;
  });
  if (activeTracks.length === 0) return { reprojectionErrorPx: null, inlierObsCount: 0 };

  const N = regIdx.length;
  const M = activeTracks.length;
  const camDim = N * 6;

  const evalTotalCost = (camRs: Mat3[], camCs: Vec3[], pts: Vec3[]): number => {
    let cost = 0;
    for (let k = 0; k < M; k++) {
      const X = pts[k];
      for (const obs of activeTracks[k].observations) {
        const s = slotOfCam.get(obs.photoIdx);
        if (s === undefined) continue;
        const cam = cams[obs.photoIdx];
        const R = camRs[s];
        const C = camCs[s];
        const qx = X[0] - C[0], qy = X[1] - C[1], qz = X[2] - C[2];
        const px = R[0] * qx + R[1] * qy + R[2] * qz;
        const py = R[3] * qx + R[4] * qy + R[5] * qz;
        const pz = R[6] * qx + R[7] * qy + R[8] * qz;
        if (pz <= 1e-3) {
          cost += 1e4;
          continue;
        }
        const f = focalFromPose(cam.fovDeg, cam.aspect);
        const [ox, oy] = uvToCamXY(obs.u, obs.v, cam.fovDeg, cam.aspect);
        const r = Math.hypot(f * (px / pz - ox), f * (py / pz - oy));
        const h = r <= huberDeltaPx ? 0.5 * r * r : huberDeltaPx * (r - 0.5 * huberDeltaPx);
        cost += obs.weight * obs.weight * h;
      }
    }
    return cost;
  };

  let curRs = regIdx.map((ci) => [...cams[ci].R] as Mat3);
  let curCs = regIdx.map((ci) => [...cams[ci].C] as Vec3);
  let curPts = activeTracks.map((t) => [...t.pos!] as Vec3);
  let curCost = evalTotalCost(curRs, curCs, curPts);
  let lambda = 1e-3;

  for (let it = 0; it < iters; it++) {
    // Allocate reduced camera normal system S = U - W V^-1 W^T
    const U = new Float64Array(camDim * camDim);
    const gC = new Float64Array(camDim);
    const bS = new Float64Array(camDim);

    // Per-point cached blocks for back-substitution
    const VinvList: Array<Mat3 | null> = new Array(M).fill(null);
    const gXList: Vec3[] = new Array(M);
    const obsBlocks: Array<Array<{ slot: number; W: Float64Array }>> = new Array(M);

    for (let k = 0; k < M; k++) {
      const X = curPts[k];
      const Vk: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      const gXk: Vec3 = [0, 0, 0];
      const kBlocks: Array<{ slot: number; W: Float64Array }> = [];

      for (const obs of activeTracks[k].observations) {
        const s = slotOfCam.get(obs.photoIdx);
        if (s === undefined) continue;
        const cam = cams[obs.photoIdx];
        const R = curRs[s];
        const C = curCs[s];
        const qx = X[0] - C[0], qy = X[1] - C[1], qz = X[2] - C[2];
        const px = R[0] * qx + R[1] * qy + R[2] * qz;
        const py = R[3] * qx + R[4] * qy + R[5] * qz;
        const pz = R[6] * qx + R[7] * qy + R[8] * qz;
        if (pz <= 1e-3) continue;

        const f = focalFromPose(cam.fovDeg, cam.aspect);
        const xn = px / pz;
        const yn = py / pz;
        const [ox, oy] = uvToCamXY(obs.u, obs.v, cam.fovDeg, cam.aspect);
        const rx = f * (xn - ox);
        const ry = f * (yn - oy);
        const r = Math.hypot(rx, ry);
        const huberW = r <= huberDeltaPx ? 1.0 : huberDeltaPx / r;
        const ww = obs.weight * obs.weight * huberW;

        const invZ = f / pz;
        // J_X (2x3)
        const jx0 = [invZ * (R[0] - xn * R[6]), invZ * (R[1] - xn * R[7]), invZ * (R[2] - xn * R[8])];
        const jx1 = [invZ * (R[3] - yn * R[6]), invZ * (R[4] - yn * R[7]), invZ * (R[5] - yn * R[8])];
        // J_cam (2x6) = [J_rot, -J_X]
        const jc0 = [f * (-xn * yn), f * (1 + xn * xn), f * (-yn), -jx0[0], -jx0[1], -jx0[2]];
        const jc1 = [f * (-(1 + yn * yn)), f * (xn * yn), f * xn, -jx1[0], -jx1[1], -jx1[2]];

        // Accumulate U_ss (6x6) & gC_s (6)
        const base = s * 6;
        for (let a = 0; a < 6; a++) {
          gC[base + a] -= ww * (jc0[a] * rx + jc1[a] * ry);
          for (let b = a; b < 6; b++) {
            U[(base + a) * camDim + (base + b)] += ww * (jc0[a] * jc0[b] + jc1[a] * jc1[b]);
          }
        }

        // Accumulate V_k (3x3) & gX_k (3)
        for (let a = 0; a < 3; a++) {
          gXk[a] -= ww * (jx0[a] * rx + jx1[a] * ry);
          for (let b = a; b < 3; b++) {
            Vk[a * 3 + b] += ww * (jx0[a] * jx0[b] + jx1[a] * jx1[b]);
          }
        }

        // Cross block W_{sk} (6x3) = J_cam^T * ww * J_X
        const W = new Float64Array(18);
        for (let a = 0; a < 6; a++) {
          for (let b = 0; b < 3; b++) {
            W[a * 3 + b] = ww * (jc0[a] * jx0[b] + jc1[a] * jx1[b]);
          }
        }
        kBlocks.push({ slot: s, W });
      }

      // Damp V_k & invert
      Vk[3] = Vk[1]; Vk[6] = Vk[2]; Vk[7] = Vk[5];
      Vk[0] += lambda * Math.max(1, Vk[0]) + 1e-6;
      Vk[4] += lambda * Math.max(1, Vk[4]) + 1e-6;
      Vk[8] += lambda * Math.max(1, Vk[8]) + 1e-6;
      const Vinv = inv3x3(Vk);
      VinvList[k] = Vinv;
      gXList[k] = gXk;
      obsBlocks[k] = kBlocks;
      if (!Vinv) continue;

      // Schur complement contribution: bS -= W * Vinv * gX,  U -= W * Vinv * W^T
      const Vinv_gX = mat3Vec(Vinv, gXk);
      for (let i1 = 0; i1 < kBlocks.length; i1++) {
        const b1 = kBlocks[i1];
        const base1 = b1.slot * 6;
        // W1 * Vinv
        const WV = new Float64Array(18);
        for (let a = 0; a < 6; a++) {
          const wa0 = b1.W[a * 3], wa1 = b1.W[a * 3 + 1], wa2 = b1.W[a * 3 + 2];
          bS[base1 + a] -= wa0 * Vinv_gX[0] + wa1 * Vinv_gX[1] + wa2 * Vinv_gX[2];
          for (let c = 0; c < 3; c++) {
            WV[a * 3 + c] = wa0 * Vinv[c] + wa1 * Vinv[3 + c] + wa2 * Vinv[6 + c];
          }
        }
        for (let i2 = i1; i2 < kBlocks.length; i2++) {
          const b2 = kBlocks[i2];
          const base2 = b2.slot * 6;
          for (let a = 0; a < 6; a++) {
            const w0 = WV[a * 3], w1 = WV[a * 3 + 1], w2 = WV[a * 3 + 2];
            for (let b = 0; b < 6; b++) {
              const val = w0 * b2.W[b * 3] + w1 * b2.W[b * 3 + 1] + w2 * b2.W[b * 3 + 2];
              U[(base1 + a) * camDim + (base2 + b)] -= val;
              if (i1 !== i2) U[(base2 + b) * camDim + (base1 + a)] -= val;
            }
          }
        }
      }
    }

    // Symmetrize upper triangle of U & finish RHS = gC + bS
    for (let a = 0; a < camDim; a++) {
      bS[a] += gC[a];
      for (let b = 0; b < a; b++) {
        if (Math.abs(U[a * camDim + b]) < 1e-30 && Math.abs(U[b * camDim + a]) > 0) {
          U[a * camDim + b] = U[b * camDim + a];
        } else {
          const avg = 0.5 * (U[a * camDim + b] + U[b * camDim + a]);
          U[a * camDim + b] = avg;
          U[b * camDim + a] = avg;
        }
      }
    }

    // Apply LM damping + gauge fixing (lock fixedSlot 6 DOF)
    for (let a = 0; a < camDim; a++) {
      const slot = Math.floor(a / 6);
      if (slot === fixedSlot) {
        for (let b = 0; b < camDim; b++) {
          U[a * camDim + b] = 0;
          U[b * camDim + a] = 0;
        }
        U[a * camDim + a] = 1;
        bS[a] = 0;
      } else {
        U[a * camDim + a] += lambda * Math.max(1, Math.abs(U[a * camDim + a])) + 1e-5;
      }
    }

    // Softly constrain baseline length for scale gauge freedom (avoids scale drift)
    if (scaleSlot !== null && fixedBaseline && fixedBaseline > 1e-4) {
      const diff = vecSub(curCs[scaleSlot], curCs[fixedSlot]);
      const curLen = vecNorm(diff) || 1;
      const dir = vecScale(diff, 1 / curLen);
      const scaleWeight = 1e4;
      const errLen = curLen - fixedBaseline;
      const base = scaleSlot * 6 + 3;
      for (let a = 0; a < 3; a++) {
        bS[base + a] -= scaleWeight * dir[a] * errLen;
        for (let b = 0; b < 3; b++) {
          U[(base + a) * camDim + (base + b)] += scaleWeight * dir[a] * dir[b];
        }
      }
    }

    const dC = solveLinearSystem(U, bS, camDim);
    if (!dC) break;

    // Back-substitute 3D point deltas
    const newPts: Vec3[] = new Array(M);
    for (let k = 0; k < M; k++) {
      const Vinv = VinvList[k];
      if (!Vinv) {
        newPts[k] = curPts[k];
        continue;
      }
      const rhs: Vec3 = [gXList[k][0], gXList[k][1], gXList[k][2]];
      for (const blk of obsBlocks[k]) {
        const base = blk.slot * 6;
        for (let b = 0; b < 3; b++) {
          let dot = 0;
          for (let a = 0; a < 6; a++) dot += blk.W[a * 3 + b] * dC[base + a];
          rhs[b] -= dot;
        }
      }
      const dX = mat3Vec(Vinv, rhs);
      newPts[k] = vecAdd(curPts[k], dX);
    }

    const newRs = curRs.map((R, s) => {
      if (s === fixedSlot) return R;
      const base = s * 6;
      return closestSO3(mat3Mul(rodriguesToMat3([dC[base], dC[base + 1], dC[base + 2]]), R));
    });
    const newCs: Vec3[] = curCs.map((C, s) => {
      if (s === fixedSlot) return C;
      const base = s * 6;
      return [C[0] + dC[base + 3], C[1] + dC[base + 4], C[2] + dC[base + 5]];
    });

    const newCost = evalTotalCost(newRs, newCs, newPts);
    if (Number.isFinite(newCost) && newCost < curCost) {
      curRs = newRs;
      curCs = newCs;
      curPts = newPts;
      curCost = newCost;
      lambda = Math.max(1e-6, lambda * 0.35);
      const maxStep = Math.max(...Array.from(dC, Math.abs));
      if (maxStep < 1e-6) break;
    } else {
      lambda = Math.min(1e6, lambda * 5.0);
    }
  }

  // Write back converged parameters & compute TRUE RMS pixel reprojection error
  regIdx.forEach((ci, s) => {
    cams[ci].R = curRs[s];
    cams[ci].C = curCs[s];
  });

  let sumSq = 0;
  let obsCount = 0;
  for (let k = 0; k < M; k++) {
    const t = activeTracks[k];
    t.pos = curPts[k];
    let tErr = 0, tCnt = 0;
    for (const obs of t.observations) {
      const cam = cams[obs.photoIdx];
      if (!cam.registered) continue;
      const e = reprojectionErrorPx(cam, t.pos, obs.u, obs.v);
      if (e !== null) {
        sumSq += e * e;
        obsCount++;
        tErr += e;
        tCnt++;
      }
    }
    t.reprojErrPx = tCnt > 0 ? tErr / tCnt : undefined;
  }

  return {
    reprojectionErrorPx: obsCount > 0 ? Math.sqrt(sumSq / obsCount) : null,
    inlierObsCount: obsCount,
  };
}

// ============================================================================
// Dominant 3D Scene-Plane Fitting (RANSAC + SVD refinement)
// ============================================================================

/**
 * Fits the dominant 3D wall/scene plane (n . X = d, oriented with n . fwd < 0)
 * from a photo's observed triangulated 3D points.
 */
export function fitDominantScenePlane(
  ext: CamExtrinsics,
  pts3D: Array<{ u: number; v: number; pos: Vec3 }>
): ScenePlane | undefined {
  const fwd: Vec3 = [ext.R[6], ext.R[7], ext.R[8]];
  // Collect valid depths in front of camera
  const valid = pts3D
    .map((p) => {
      const q = vecSub(p.pos, ext.C);
      const z = vecDot(q, fwd);
      return { pos: p.pos, z };
    })
    .filter((v) => v.z > 0.4 && v.z < 50);

  if (valid.length === 0) return undefined;

  const depths = valid.map((v) => v.z).sort((a, b) => a - b);
  const medianDepth = depths[Math.floor(depths.length / 2)];

  // With fewer than 4 3D points, use a clean fronto-parallel plane at median triangulated depth
  if (valid.length < 4) {
    const n: Vec3 = [-fwd[0], -fwd[1], -fwd[2]];
    const centerOnPlane = vecAdd(ext.C, vecScale(fwd, medianDepth));
    return {
      normal: n,
      d: vecDot(n, centerOnPlane),
      medianDepth,
      inlierCount: valid.length,
    };
  }

  const distThresh = Math.max(0.18, medianDepth * 0.08);
  const rng = makeRng(valid.length * 911 + Math.round(medianDepth * 100));
  let bestNormal: Vec3 = [-fwd[0], -fwd[1], -fwd[2]];
  let bestD = vecDot(bestNormal, vecAdd(ext.C, vecScale(fwd, medianDepth)));
  let bestInliers: Vec3[] = [];

  const iters = Math.min(120, Math.max(25, valid.length * 3));
  for (let it = 0; it < iters; it++) {
    const idxs = sampleK(valid.length, 3, rng);
    if (idxs.length < 3) break;
    const p0 = valid[idxs[0]].pos;
    const p1 = valid[idxs[1]].pos;
    const p2 = valid[idxs[2]].pos;
    const rawN = vecCross(vecSub(p1, p0), vecSub(p2, p0));
    const nLen = vecNorm(rawN);
    if (nLen < 1e-5) continue;
    let n = vecScale(rawN, 1 / nLen);
    if (vecDot(n, fwd) > 0) n = vecScale(n, -1);

    // Reject extreme grazing planes (more than ~72 deg tilted away from camera view)
    if (Math.abs(vecDot(n, fwd)) < 0.3) continue;

    const d = vecDot(n, p0);
    const inliers: Vec3[] = [];
    for (const v of valid) {
      if (Math.abs(vecDot(n, v.pos) - d) < distThresh) inliers.push(v.pos);
    }
    if (inliers.length > bestInliers.length) {
      bestInliers = inliers;
      bestNormal = n;
      bestD = d;
    }
  }

  // Refine plane normal via covariance smallest eigenvector
  if (bestInliers.length >= 3) {
    let cx = 0, cy = 0, cz = 0;
    for (const p of bestInliers) {
      cx += p[0]; cy += p[1]; cz += p[2];
    }
    cx /= bestInliers.length; cy /= bestInliers.length; cz /= bestInliers.length;
    let sxx = 0, sxy = 0, sxz = 0, syy = 0, syz = 0, szz = 0;
    for (const p of bestInliers) {
      const dx = p[0] - cx, dy = p[1] - cy, dz = p[2] - cz;
      sxx += dx * dx; sxy += dx * dy; sxz += dx * dz;
      syy += dy * dy; syz += dy * dz; szz += dz * dz;
    }
    const { vectors } = jacobiEigenSymmetric([sxx, sxy, sxz, sxy, syy, syz, sxz, syz, szz], 3);
    let n = vecNormalize([vectors[0], vectors[3], vectors[6]]);
    if (vecDot(n, fwd) > 0) n = vecScale(n, -1);
    if (Math.abs(vecDot(n, fwd)) >= 0.32) {
      bestNormal = n;
      bestD = vecDot(n, [cx, cy, cz]);
    }
  } else {
    // Fallback: fronto-parallel at exact median triangulated depth
    bestNormal = [-fwd[0], -fwd[1], -fwd[2]];
    bestD = vecDot(bestNormal, vecAdd(ext.C, vecScale(fwd, medianDepth)));
  }

  return {
    normal: bestNormal,
    d: bestD,
    medianDepth,
    inlierCount: bestInliers.length || valid.length,
  };
}

// ============================================================================
// Scene Normalization (upright Y-up, comfortable viewing scale)
// ============================================================================

function normalizeReconstruction(
  cams: CamExtrinsics[],
  tracks: MultiViewTrack[],
  isPanorama: boolean
): void {
  const regCams = cams.filter((c) => c.registered);
  if (regCams.length === 0) return;

  // Compute average camera up vector (in world coords, up = -R row 1) & rotate scene upright
  let ux = 0, uy = 0, uz = 0;
  for (const c of regCams) {
    ux += -c.R[3]; uy += -c.R[4]; uz += -c.R[5];
  }
  const avgUp = vecNormalize([ux, uy, uz]);
  const targetUp: Vec3 = [0, 1, 0];
  let Ralign = mat3Identity();
  const axis = vecCross(avgUp, targetUp);
  const sinA = vecNorm(axis);
  const cosA = vecDot(avgUp, targetUp);
  if (sinA > 1e-4) {
    const k = vecScale(axis, 1 / sinA);
    const angle = Math.atan2(sinA, cosA);
    Ralign = rodriguesToMat3(vecScale(k, angle));
  } else if (cosA < -0.99) {
    Ralign = rodriguesToMat3([Math.PI, 0, 0]);
  }

  // Rotate cameras & 3D points upright
  const RalignT = mat3T(Ralign);
  for (const c of regCams) {
    c.C = mat3Vec(Ralign, c.C);
    // R_new * X_new = R_old * X_old => R_new = R_old * Ralign^T
    c.R = closestSO3(mat3Mul(c.R, RalignT));
  }
  for (const t of tracks) {
    if (t.pos) t.pos = mat3Vec(Ralign, t.pos);
  }

  if (isPanorama) {
    // Keep pure-rotation panoramas strictly at the exact shared nodal point [0, 1.6, 0]
    for (const c of regCams) c.C = [0, 1.6, 0];
    for (const t of tracks) {
      if (t.pos) t.pos = [t.pos[0], t.pos[1] + 1.6, t.pos[2]];
    }
    return;
  }

  // Center scene using median camera/point position & scale median depth to ~5.5m
  const validPts = tracks.map((t) => t.pos).filter((p): p is Vec3 => p !== null);
  const refPts = validPts.length > 0 ? validPts : regCams.map((c) => c.C);
  const xs = refPts.map((p) => p[0]).sort((a, b) => a - b);
  const ys = refPts.map((p) => p[1]).sort((a, b) => a - b);
  const zs = refPts.map((p) => p[2]).sort((a, b) => a - b);
  const center: Vec3 = [
    xs[Math.floor(xs.length / 2)],
    ys[Math.floor(ys.length / 2)],
    zs[Math.floor(zs.length / 2)],
  ];

  // Compute median camera-to-scene distance
  const dists: number[] = [];
  for (const c of regCams) {
    dists.push(vecNorm(vecSub(c.C, center)));
  }
  if (validPts.length > 0) {
    for (const p of validPts.slice(0, 60)) {
      const d = vecNorm(vecSub(p, regCams[0].C));
      if (d > 1e-3) dists.push(d);
    }
  }
  dists.sort((a, b) => a - b);
  const medDist = dists.length > 0 ? dists[Math.floor(dists.length / 2)] : 1;
  const scale = medDist > 1e-3 ? Math.max(0.05, Math.min(20, 5.5 / medDist)) : 1;

  const camMeanY =
    regCams.reduce((s, c) => s + (c.C[1] - center[1]) * scale, 0) / regCams.length;
  const yOffset = 1.6 - camMeanY;

  for (const c of regCams) {
    c.C = [
      (c.C[0] - center[0]) * scale,
      (c.C[1] - center[1]) * scale + yOffset,
      (c.C[2] - center[2]) * scale,
    ];
  }
  for (const t of tracks) {
    if (t.pos) {
      t.pos = [
        (t.pos[0] - center[0]) * scale,
        (t.pos[1] - center[1]) * scale + yOffset,
        (t.pos[2] - center[2]) * scale,
      ];
    }
  }
}

/** Keeps the tracks seen by the most photos, then an even sample of the others. */
function selectTracksForAdjustment(tracks: MultiViewTrack[], max: number): MultiViewTrack[] {
  if (tracks.length <= max) return tracks;
  const long = tracks.filter((t) => t.isManual || t.observations.length >= 3);
  const short = tracks.filter((t) => !t.isManual && t.observations.length < 3);
  const sample = (list: MultiViewTrack[], count: number) =>
    list.length <= count ? list : list.filter((_, k) => Math.floor((k * count) / list.length) !== Math.floor(((k - 1) * count) / list.length));
  const kept = sample(long, Math.floor(max * 0.7));
  return kept.concat(sample(short, max - kept.length));
}

// ============================================================================
// Main End-to-End Real SfM Reconstruction Entry Point
// ============================================================================

export function reconstructSfMScene(
  photos: SynthPhoto[],
  verifiedPairs: VerifiedPair[],
  tracks: MultiViewTrack[],
  mode: CaptureMode,
  options?: {
    preserveInitialPoses?: boolean;
    allowPanoramaAutoDetect?: boolean;
    baIterations?: number;
    maxReprojErrorPx?: number;
  }
): SfMResult {
  const n = photos.length;
  const maxReprojPx = options?.maxReprojErrorPx ?? 10.0;
  const baIters = options?.baIterations ?? 26;

  const cams: CamExtrinsics[] = photos.map((p) => poseToExtrinsics(p.pose, false));

  // Detect pure-rotation panorama physics honestly:
  // user selected 'panorama', OR no verified pair shows any camera displacement
  const autoPano =
    options?.allowPanoramaAutoDetect !== false &&
    verifiedPairs.length > 0 &&
    verifiedPairs.every((p) => p.model === 'rotation');
  const isPanorama = mode === 'panorama' || autoPano;

  // No verified geometric pairs at all -> honest zero reconstruction!
  if (verifiedPairs.length === 0 && !options?.preserveInitialPoses) {
    return {
      poses: photos.map((p) => ({ ...p.pose })),
      registered: new Array(n).fill(false),
      points3D: [],
      photoTriPoints: photos.map(() => []),
      scenePlanes: photos.map(() => undefined),
      isPanorama,
      reprojectionErrorPx: null,
      registeredCount: 0,
      triangulatedCount: 0,
    };
  }

  let reprojErr: number | null = null;

  // ------------------------------------------------------------------
  // PATH A: Pure-Rotation Panorama Spherical SfM (exact shared nodal center!)
  // ------------------------------------------------------------------
  if (isPanorama && verifiedPairs.length > 0) {
    // Pick highest-connectivity root camera
    const degree = new Array<number>(n).fill(0);
    verifiedPairs.forEach((p) => {
      degree[p.i] += p.inliers.length;
      degree[p.j] += p.inliers.length;
    });
    const rootIdx = degree.indexOf(Math.max(...degree));
    cams[rootIdx].R = mat3Identity();
    cams[rootIdx].C = [0, 0, 0];
    cams[rootIdx].registered = true;

    const sortedEdges = [...verifiedPairs].sort((a, b) => b.inliers.length - a.inliers.length);
    let progressed = true;
    while (progressed) {
      progressed = false;
      for (const e of sortedEdges) {
        const regI = cams[e.i].registered;
        const regJ = cams[e.j].registered;
        if (regI === regJ) continue;
        if (regI) {
          cams[e.j].R = closestSO3(mat3Mul(e.Rji, cams[e.i].R));
          cams[e.j].C = [0, 0, 0];
          cams[e.j].registered = true;
        } else {
          cams[e.i].R = closestSO3(mat3Mul(mat3T(e.Rji), cams[e.j].R));
          cams[e.i].C = [0, 0, 0];
          cams[e.i].registered = true;
        }
        progressed = true;
        break;
      }
    }

    const res = runRotationBundleAdjustment(cams, tracks, baIters);
    reprojErr = res.reprojectionErrorPx;
    normalizeReconstruction(cams, tracks, true);
  }
  // ------------------------------------------------------------------
  // PATH B: Full 3D Incremental SfM + Global Schur-Complement BA
  // ------------------------------------------------------------------
  else if (verifiedPairs.length > 0) {
    // Bundle adjustment only needs a well-spread subset of long tracks; the others are added at the end
    const baTracks = selectTracksForAdjustment(tracks, 1800);

    // Triangulates every track that is visible from enough registered cameras
    const triangulateTracks = (subset: MultiViewTrack[], errThresh: number, minAngleDeg: number) => {
      for (const t of subset) {
        if (t.pos && !t.isManual) continue;
        const regObs = t.observations.filter((o) => cams[o.photoIdx].registered);
        if (regObs.length < 2) continue;

        let X = triangulateDLT(
          regObs.map((o) => {
            const cam = cams[o.photoIdx];
            const [x, y] = uvToCamXY(o.u, o.v, cam.fovDeg, cam.aspect);
            return { R: cam.R, C: cam.C, x, y, weight: o.weight };
          })
        );
        if (!X) continue;
        X = refinePoint3D(
          X,
          regObs.map((o) => ({ ext: cams[o.photoIdx], u: o.u, v: o.v, weight: o.weight })),
          5
        );

        // Positive cheirality & reprojection error filter
        let maxErr = 0;
        for (const o of regObs) {
          const proj = projectWorldPoint(cams[o.photoIdx], X);
          const e = reprojectionErrorPx(cams[o.photoIdx], X, o.u, o.v);
          maxErr = Math.max(maxErr, !proj || proj.z < 0.05 || proj.z > 250 || e === null ? Infinity : e);
        }
        if (maxErr > errThresh) continue;

        // Require a non-zero triangulation angle between at least one pair of cameras
        let maxAngle = 0;
        for (let m = 0; m < regObs.length; m++) {
          for (let k = m + 1; k < regObs.length; k++) {
            const ang = triangulationAngleDeg(cams[regObs[m].photoIdx].C, cams[regObs[k].photoIdx].C, X);
            if (ang > maxAngle) maxAngle = ang;
          }
        }
        if (maxAngle < minAngleDeg && !t.isManual) continue;

        t.pos = X;
        t.reprojErrPx = maxErr;
      }
    };

    /** 3D points already reconstructed that a given photo observes */
    const visiblePoints = (photoIdx: number): PointObservation3D[] => {
      const corrs: PointObservation3D[] = [];
      for (const t of baTracks) {
        if (!t.pos) continue;
        const obs = t.observations.find((o) => o.photoIdx === photoIdx);
        if (obs) corrs.push({ X: t.pos, u: obs.u, v: obs.v, weight: obs.weight });
      }
      return corrs;
    };

    /** Rebuilds the whole scene from one starting pair and one motion hypothesis for that pair */
    const reconstructFrom = (seed: VerifiedPair, motion: { Rji: Mat3; tji: Vec3 }): number | null => {
      cams.forEach((c, idx) => {
        cams[idx] = { ...poseToExtrinsics(photos[idx].pose, false), fovDeg: c.fovDeg, aspect: c.aspect };
      });
      tracks.forEach((t) => {
        t.pos = null;
        t.reprojErrPx = undefined;
      });

      if (options?.preserveInitialPoses && seed.model === 'rotation') {
        // No displacement measured between any pair: start from the supplied priors
        cams.forEach((c) => {
          c.registered = true;
        });
      } else {
        const tUse: Vec3 = vecNorm(motion.tji) > 1e-4 ? vecNormalize(motion.tji) : [1, 0, 0];
        Object.assign(cams[seed.i], { R: mat3Identity(), C: [0, 0, 0], registered: true });
        Object.assign(cams[seed.j], {
          R: motion.Rji,
          C: vecScale(mat3Vec(mat3T(motion.Rji), tUse), -1),
          registered: true,
        });
      }

      triangulateTracks(baTracks, 16.0, 0.5);
      runGlobalBundleAdjustment(cams, baTracks, seed.i, seed.j, 14, 4.0);

      const rejected = new Set<number>();
      for (let step = 0; step < 2 * n; step++) {
        // Next photo: the one that sees the most reconstructed points
        let nextIdx = -1;
        let nextCorrs: PointObservation3D[] = [];
        for (let ci = 0; ci < n; ci++) {
          if (cams[ci].registered || rejected.has(ci)) continue;
          const corrs = visiblePoints(ci);
          if (corrs.length > nextCorrs.length) {
            nextCorrs = corrs;
            nextIdx = ci;
          }
        }
        if (nextIdx < 0 || nextCorrs.length < 6) break;

        const cam = cams[nextIdx];
        const solved = solvePnPRansac(nextCorrs, cam.fovDeg, cam.aspect, { seed: nextIdx * 313 + step });
        // A pose supported by a handful of points would be a guess: leave that photo unplaced
        if (!solved || solved.inliers.length < Math.max(6, nextCorrs.length * 0.25)) {
          rejected.add(nextIdx);
          continue;
        }
        cams[nextIdx] = solved.ext;
        triangulateTracks(baTracks, 14.0, 0.6);
        runGlobalBundleAdjustment(cams, baTracks, seed.i, seed.j, 10, 4.0);
        rejected.clear();
      }

      // A photo taken from the same spot as a placed one adds no parallax, but its rotation is known
      for (const e of [...verifiedPairs].sort((p, q) => q.inliers.length - p.inliers.length)) {
        if (e.model !== 'rotation' || cams[e.i].registered === cams[e.j].registered) continue;
        const [child, parent, R] = cams[e.i].registered ? [e.j, e.i, e.Rji] : [e.i, e.j, mat3T(e.Rji)];
        Object.assign(cams[child], {
          R: closestSO3(mat3Mul(R, cams[parent].R)),
          C: [...cams[parent].C],
          registered: true,
        });
      }

      triangulateTracks(baTracks, maxReprojPx * 1.4, 0.6);
      runGlobalBundleAdjustment(cams, baTracks, seed.i, seed.j, baIters, 3.0);

      // Drop outliers, then adjust once more without them
      for (const t of baTracks) {
        if (t.pos && (t.reprojErrPx ?? 0) > maxReprojPx * 0.6 && !t.isManual) t.pos = null;
      }
      return runGlobalBundleAdjustment(cams, baTracks, seed.i, seed.j, 10, 3.0).reprojectionErrorPx;
    };

    const seeds = [...verifiedPairs]
      .map((pair) => ({
        pair,
        score: pair.inliers.length * Math.min(2.5, Math.max(0.1, pair.medianParallaxDeg / 6.0)),
      }))
      .sort((p, q) => q.score - p.score)
      .slice(0, 3)
      .map((s) => s.pair);

    interface Attempt {
      cams: CamExtrinsics[];
      points: Array<{ pos: Vec3 | null; err?: number }>;
      error: number | null;
      registered: number;
      pointCount: number;
    }
    let best: Attempt | null = null;
    for (const seed of seeds) {
      const motions = seed.alternative ? [seed, seed.alternative] : [seed];
      for (const motion of motions) {
        const error = reconstructFrom(seed, motion);
        const attempt: Attempt = {
          cams: cams.map((c) => ({ ...c })),
          points: tracks.map((t) => ({ pos: t.pos, err: t.reprojErrPx })),
          error,
          registered: cams.filter((c) => c.registered).length,
          pointCount: baTracks.filter((t) => t.pos).length,
        };
        // More photos first, then more points per pixel of error
        const quality = (a: Attempt) => a.pointCount / (1 + (a.error ?? 1e6));
        const better: boolean =
          !best ||
          attempt.registered > best.registered ||
          (attempt.registered === best.registered && quality(attempt) > quality(best));
        if (better) best = attempt;
      }
      if (best && best.registered === n) break;
    }

    if (best) {
      const chosen: Attempt = best;
      chosen.cams.forEach((c, idx) => {
        cams[idx] = c;
      });
      tracks.forEach((t, idx) => {
        t.pos = chosen.points[idx].pos;
        t.reprojErrPx = chosen.points[idx].err;
      });
      reprojErr = chosen.error;
      triangulateTracks(tracks, maxReprojPx * 0.6, 0.6);
    }

    normalizeReconstruction(cams, tracks, false);
  }

  // ------------------------------------------------------------------
  // Build final poses, real triangulated point list, and per-photo 3D scene planes
  // ------------------------------------------------------------------
  const finalPoses: CameraPose[] = photos.map((p, idx) =>
    cams[idx].registered ? extrinsicsToPose(cams[idx], 5.5) : { ...p.pose }
  );

  const photoTriPoints: Array<Array<{ u: number; v: number; pos: Vec3 }>> = photos.map(() => []);
  const points3D: Array<{ pos: Vec3; color: [number, number, number]; trackIdx: number }> = [];

  tracks.forEach((t, trackIdx) => {
    if (!t.pos) return;
    points3D.push({ pos: t.pos, color: t.color, trackIdx });
    for (const obs of t.observations) {
      if (cams[obs.photoIdx].registered) {
        photoTriPoints[obs.photoIdx].push({ u: obs.u, v: obs.v, pos: t.pos });
      }
    }
  });

  const scenePlanes: Array<ScenePlane | undefined> = photos.map((_, idx) => {
    if (!cams[idx].registered) return undefined;
    if (isPanorama) {
      // Exact nodal tangent plane on the panorama sphere (radius 6.5m)
      const fwd: Vec3 = [cams[idx].R[6], cams[idx].R[7], cams[idx].R[8]];
      const n: Vec3 = [-fwd[0], -fwd[1], -fwd[2]];
      const pt = vecAdd(cams[idx].C, vecScale(fwd, 6.5));
      return { normal: n, d: vecDot(n, pt), medianDepth: 6.5, inlierCount: photoTriPoints[idx].length };
    }
    return fitDominantScenePlane(cams[idx], photoTriPoints[idx]);
  });

  const registeredFlags = cams.map((c) => c.registered);
  const registeredCount = registeredFlags.filter(Boolean).length;

  return {
    poses: finalPoses,
    registered: registeredFlags,
    points3D,
    photoTriPoints,
    scenePlanes,
    isPanorama,
    reprojectionErrorPx: reprojErr !== null && Number.isFinite(reprojErr) ? reprojErr : null,
    registeredCount,
    triangulatedCount: points3D.length,
  };
}

/** Helper to compute a real multi-view track graph from pairwise correspondences via Union-Find. */
export function buildTracksFromVerifiedPairs(
  photos: SynthPhoto[],
  pairs: VerifiedPair[]
): MultiViewTrack[] {
  const parent = new Map<string, string>();
  const meta = new Map<string, { photoIdx: number; kpIdx: number; u: number; v: number; color: [number, number, number] }>();

  const key = (photoIdx: number, kpIdx: number) => `${photoIdx}:${kpIdx}`;
  const find = (k: string): string => {
    let cur = k;
    while (parent.get(cur) !== cur) {
      const p = parent.get(cur)!;
      parent.set(cur, parent.get(p)!);
      cur = p;
    }
    return cur;
  };
  const union = (a: string, b: string) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent.set(rb, ra);
  };

  const ensureNode = (photoIdx: number, kpIdx: number, u: number, v: number) => {
    const k = key(photoIdx, kpIdx);
    if (!parent.has(k)) {
      parent.set(k, k);
      const kp: Keypoint | undefined = photos[photoIdx]?.keypoints[kpIdx];
      meta.set(k, {
        photoIdx,
        kpIdx,
        u,
        v,
        color: kp ? kp.color : [0.85, 0.9, 0.95],
      });
    }
    return k;
  };

  for (const pair of pairs) {
    for (const m of pair.inliers) {
      const kA = ensureNode(pair.i, m.idxA, m.uA, m.vA);
      const kB = ensureNode(pair.j, m.idxB, m.uB, m.vB);
      union(kA, kB);
    }
  }

  const groups = new Map<string, Array<{ photoIdx: number; kpIdx: number; u: number; v: number; color: [number, number, number] }>>();
  for (const [k, info] of meta.entries()) {
    const root = find(k);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root)!.push(info);
  }

  const tracks: MultiViewTrack[] = [];
  let nextId = 0;
  for (const group of groups.values()) {
    // Deduplicate: at most one observation per photo inside a single track
    const seenPhotos = new Set<number>();
    const obs: MultiViewTrack['observations'] = [];
    let r = 0, g = 0, b = 0;
    for (const item of group) {
      if (seenPhotos.has(item.photoIdx)) continue;
      seenPhotos.add(item.photoIdx);
      obs.push({
        photoIdx: item.photoIdx,
        kpIdx: item.kpIdx,
        u: item.u,
        v: item.v,
        weight: 1.0,
      });
      r += item.color[0];
      g += item.color[1];
      b += item.color[2];
    }
    if (obs.length >= 2) {
      tracks.push({
        id: nextId++,
        observations: obs,
        pos: null,
        color: [r / obs.length, g / obs.length, b / obs.length],
      });
    }
  }

  return tracks;
}
