/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Real Structure-from-Motion (SfM) & Photogrammetry Engine:
 * - Calibrated pinhole camera model with proper SO(3) rotation matrices (positive-Z CV frame)
 * - Exact Homography (normalized DLT + 4-pt RANSAC) & Essential Matrix (normalized 8-pt + RANSAC)
 * - Exact E -> (R, t) decomposition with cheirality test & H -> R polar decomposition
 * - Multi-view feature track union-find builder
 * - Auto-detected Pure-Rotation (Panorama) spherical Bundle Adjustment (no forced nodal separation!)
 * - Incremental 3D SfM (seed triangulation -> PnP/DLT pose init + LM refinement -> track triangulation)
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
  model: 'homography' | 'essential';
  inliers: CalibratedMatch[];
  /** Relative rotation R_ji such that p_j ~ R_ji * p_i (for pure rotation or essential) */
  Rji: Mat3;
  /** Relative unit translation direction t_ji (in frame j) such that p_j ~ R_ji * p_i + t_ji */
  tji: Vec3;
  /** Median triangulation angle in degrees when decomposed with E */
  medianParallaxDeg: number;
  /** Fraction of essential inliers also explained by homography */
  homographyRatio: number;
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

/**
 * Verifies a candidate pair of calibrated matches using BOTH Homography RANSAC and Essential Matrix RANSAC.
 * Strictly rejects unrelated pairs with too few geometrically consistent inliers.
 */
export function verifyPairGeometry(
  i: number,
  j: number,
  rawMatches: CalibratedMatch[],
  fovDeg: number,
  aspect: number,
  minInliers = 8,
  preferHomography = false
): VerifiedPair | null {
  if (rawMatches.length < minInliers) return null;

  const focal = focalFromPose(fovDeg, aspect);
  const hThreshPx = 6.0;
  const eThreshPx = 5.5;
  const rng = makeRng(i * 73856093 + j * 19349663 + rawMatches.length);

  // 1. Homography RANSAC (4-point normalized DLT)
  let bestH: Mat3 | null = null;
  let bestHInliers: CalibratedMatch[] = [];
  const hIters = Math.min(260, Math.max(80, rawMatches.length * 4));

  for (let it = 0; it < hIters; it++) {
    const idxs = sampleK(rawMatches.length, 4, rng);
    if (idxs.length < 4) break;
    const sample = idxs.map((k) => rawMatches[k]);
    const H = applyNormHomography(sample);
    if (!H) continue;
    const Hinv = inv3x3(H);
    if (!Hinv) continue;

    const inliers: CalibratedMatch[] = [];
    for (let k = 0; k < rawMatches.length; k++) {
      if (homographySymmetricError(H, Hinv, rawMatches[k], focal) < hThreshPx) {
        inliers.push(rawMatches[k]);
      }
    }
    if (inliers.length > bestHInliers.length) {
      bestH = H;
      bestHInliers = inliers;
      if (inliers.length > rawMatches.length * 0.9 && it > 35) break;
    }
  }

  // Refine H on all inliers
  let hMedianErr = Infinity;
  if (bestH && bestHInliers.length >= 4) {
    const Href = applyNormHomography(bestHInliers);
    const HrefInv = Href ? inv3x3(Href) : null;
    if (Href && HrefInv) {
      const errs = bestHInliers.map((m) => homographySymmetricError(Href, HrefInv, m, focal));
      errs.sort((a, b) => a - b);
      hMedianErr = errs[Math.floor(errs.length / 2)];
      bestH = Href;
    }
  }

  // 2. Essential Matrix RANSAC (8-point normalized algorithm)
  let bestE: Mat3 | null = null;
  let bestEInliers: CalibratedMatch[] = [];
  if (rawMatches.length >= 8) {
    const eIters = Math.min(280, Math.max(90, rawMatches.length * 4));
    for (let it = 0; it < eIters; it++) {
      const idxs = sampleK(rawMatches.length, 8, rng);
      if (idxs.length < 8) break;
      const sample = idxs.map((k) => rawMatches[k]);
      const E = computeEssential8(sample);
      if (!E) continue;

      const inliers: CalibratedMatch[] = [];
      for (let k = 0; k < rawMatches.length; k++) {
        if (sampsonErrorPx(E, rawMatches[k], focal) < eThreshPx) {
          inliers.push(rawMatches[k]);
        }
      }
      if (inliers.length > bestEInliers.length) {
        bestE = E;
        bestEInliers = inliers;
        if (inliers.length > rawMatches.length * 0.9 && it > 40) break;
      }
    }
  }

  // Refine E on all inliers
  let eMedianErr = Infinity;
  let eDecomp: ReturnType<typeof decomposeEssential> = null;
  if (bestE && bestEInliers.length >= 8) {
    const Eref = computeEssential8(bestEInliers);
    if (Eref) {
      bestE = Eref;
      const errs = bestEInliers.map((m) => sampsonErrorPx(Eref, m, focal));
      errs.sort((a, b) => a - b);
      eMedianErr = errs[Math.floor(errs.length / 2)];
      eDecomp = decomposeEssential(Eref, bestEInliers);
    }
  }

  // Reject if neither model reached minInliers with real spatial spread
  const hOk = bestH && bestHInliers.length >= minInliers && hasGoodSpatialSpread(bestHInliers) && hMedianErr < hThreshPx;
  const eOk = bestE && eDecomp && bestEInliers.length >= Math.max(8, minInliers) && hasGoodSpatialSpread(bestEInliers) && eMedianErr < eThreshPx;

  if (!hOk && !eOk) return null;

  const homographyRatio = eOk && bestHInliers.length > 0 ? bestHInliers.length / Math.max(1, bestEInliers.length) : 1.0;

  // Choose model: prefer H for pure rotation / planar walls or when H explains almost as many inliers as E
  const useH =
    (hOk && !eOk) ||
    (hOk && eOk && (preferHomography || homographyRatio >= 0.88 || (eDecomp?.medianParallaxDeg ?? 0) < 1.6));

  if (useH && bestH) {
    // Polar projection H -> closest pure rotation Rji
    const Rji = closestSO3(bestH);
    return {
      i,
      j,
      model: 'homography',
      inliers: bestHInliers,
      Rji,
      tji: [0, 0, 0],
      medianParallaxDeg: eDecomp?.medianParallaxDeg ?? 0,
      homographyRatio,
      medianErrorPx: hMedianErr,
    };
  }

  if (eOk && eDecomp) {
    return {
      i,
      j,
      model: 'essential',
      inliers: bestEInliers,
      Rji: eDecomp.Rji,
      tji: eDecomp.tji,
      medianParallaxDeg: eDecomp.medianParallaxDeg,
      homographyRatio,
      medianErrorPx: eMedianErr,
    };
  }

  return null;
}

// ============================================================================
// Camera Pose Estimation (PnP DLT + LM Refinement)
// ============================================================================

/**
 * Estimates a camera's pose (R, C) from >= 6 2D-3D correspondences using
 * linear DLT (P = K^-1 [R | t]) + RANSAC + Levenberg-Marquardt pose refinement.
 */
function solvePnPRansac(
  corrs: Array<{ X: Vec3; u: number; v: number; weight?: number }>,
  fovDeg: number,
  aspect: number,
  seed = 42
): CamExtrinsics | null {
  if (corrs.length < 4) return null;
  const focal = focalFromPose(fovDeg, aspect);
  const rng = makeRng(seed);

  const fitDLT = (subset: typeof corrs): CamExtrinsics | null => {
    if (subset.length < 6) return null;
    // Normalize 3D points for numerical conditioning
    let cx = 0, cy = 0, cz = 0;
    for (const c of subset) {
      cx += c.X[0]; cy += c.X[1]; cz += c.X[2];
    }
    cx /= subset.length; cy /= subset.length; cz /= subset.length;
    let md = 0;
    for (const c of subset) md += Math.hypot(c.X[0] - cx, c.X[1] - cy, c.X[2] - cz);
    md /= subset.length;
    const s = md > 1e-6 ? Math.sqrt(3) / md : 1;

    const A: number[] = [];
    for (const c of subset) {
      const Xn = (c.X[0] - cx) * s;
      const Yn = (c.X[1] - cy) * s;
      const Zn = (c.X[2] - cz) * s;
      const [x, y] = uvToCamXY(c.u, c.v, fovDeg, aspect);
      A.push(Xn, Yn, Zn, 1, 0, 0, 0, 0, -x * Xn, -x * Yn, -x * Zn, -x);
      A.push(0, 0, 0, 0, Xn, Yn, Zn, 1, -y * Xn, -y * Yn, -y * Zn, -y);
    }
    const p = smallestRightSingularVec(A, subset.length * 2, 12);
    const Mraw: Mat3 = [p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10]];
    const tr: Vec3 = [p[3], p[7], p[11]];

    // Ensure positive depth sign
    const first = subset[0];
    const zCheck =
      Mraw[6] * (first.X[0] - cx) * s +
      Mraw[7] * (first.X[1] - cy) * s +
      Mraw[8] * (first.X[2] - cz) * s +
      tr[2];
    const sign = zCheck < 0 ? -1 : 1;
    const M: Mat3 = Mraw.map((v) => v * sign) as Mat3;
    const { sigma } = svd3x3(M);
    const scaleEst = (sigma[0] + sigma[1] + sigma[2]) / 3;
    if (scaleEst < 1e-8) return null;

    const R = closestSO3(M.map((v) => v / scaleEst) as Mat3);
    // p_cam = s*R*(X - c) + t/scaleEst  =>  t_w = t/scaleEst - s*R*c,  C = -R^T * t_w
    const tNorm: Vec3 = [(tr[0] * sign) / scaleEst, (tr[1] * sign) / scaleEst, (tr[2] * sign) / scaleEst];
    const tw: Vec3 = [
      (tNorm[0] / s) - (R[0] * cx + R[1] * cy + R[2] * cz),
      (tNorm[1] / s) - (R[3] * cx + R[4] * cy + R[5] * cz),
      (tNorm[2] / s) - (R[6] * cx + R[7] * cy + R[8] * cz),
    ];
    const C = vecScale(mat3Vec(mat3T(R), tw), -1);
    if (!Number.isFinite(C[0]) || !Number.isFinite(C[1]) || !Number.isFinite(C[2])) return null;
    return { R, C, fovDeg, aspect, registered: true };
  };

  if (corrs.length < 6) return null;

  let bestExt: CamExtrinsics | null = null;
  let bestInliers = 0;
  const iters = Math.min(180, Math.max(40, corrs.length * 3));
  for (let it = 0; it < iters; it++) {
    const idxs = sampleK(corrs.length, 6, rng);
    if (idxs.length < 6) break;
    const ext = fitDLT(idxs.map((k) => corrs[k]));
    if (!ext) continue;
    let count = 0;
    for (const c of corrs) {
      const err = reprojectionErrorPx(ext, c.X, c.u, c.v);
      if (err !== null && err < 12.0) count++;
    }
    if (count > bestInliers) {
      bestInliers = count;
      bestExt = ext;
      if (count >= corrs.length * 0.9 && it > 20) break;
    }
  }

  if (!bestExt || bestInliers < 4) return null;

  // Refine with LM on all inliers
  const inlierCorrs = corrs.filter((c) => {
    const e = reprojectionErrorPx(bestExt!, c.X, c.u, c.v);
    return e !== null && e < 18.0;
  });
  return refineCameraPoseLM(bestExt, inlierCorrs.length >= 4 ? inlierCorrs : corrs, 20, focal);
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
  // If user selected 'panorama', OR if all verified pairs are homography-dominant with tiny parallax
  const essentialPairs = verifiedPairs.filter((p) => p.model === 'essential' && p.medianParallaxDeg >= 1.8);
  const autoPano =
    options?.allowPanoramaAutoDetect !== false &&
    verifiedPairs.length > 0 &&
    essentialPairs.length === 0 &&
    verifiedPairs.every((p) => p.model === 'homography' || p.medianParallaxDeg < 1.8);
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
    // Select best seed pair: strong inlier count + strong triangulation parallax
    const scoredSeeds = verifiedPairs
      .filter((p) => p.model === 'essential')
      .map((p) => ({
        pair: p,
        score: p.inliers.length * Math.min(2.5, Math.max(0.2, p.medianParallaxDeg / 6.0)),
      }))
      .sort((a, b) => b.score - a.score);

    const seedPair = scoredSeeds.length > 0 ? scoredSeeds[0].pair : [...verifiedPairs].sort((a, b) => b.inliers.length - a.inliers.length)[0];

    // If preserveInitialPoses is true (e.g., neural priors), start from them and triangulate directly
    if (options?.preserveInitialPoses && seedPair.model !== 'essential') {
      cams.forEach((c) => {
        c.registered = true;
      });
    } else {
      // Seed camera i at origin, camera j from Essential (Rji, tji)
      cams[seedPair.i].R = mat3Identity();
      cams[seedPair.i].C = [0, 0, 0];
      cams[seedPair.i].registered = true;

      cams[seedPair.j].R = seedPair.Rji;
      const tNorm = vecNorm(seedPair.tji);
      const tUse: Vec3 = tNorm > 1e-4 ? vecScale(seedPair.tji, 1 / tNorm) : [1, 0, 0];
      cams[seedPair.j].C = vecScale(mat3Vec(mat3T(seedPair.Rji), tUse), -1);
      cams[seedPair.j].registered = true;
    }

    const fixedSeedIdx = seedPair.i;
    const secondScaleIdx = seedPair.j;

    // Helper: triangulate all currently triangulatable tracks
    const triangulateTracks = (errThresh: number, minAngleDeg = 0.7) => {
      let added = 0;
      for (const t of tracks) {
        if (t.pos && !t.isManual) continue;
        const regObs = t.observations.filter((o) => cams[o.photoIdx].registered);
        if (regObs.length < 2) continue;

        const dltObs = regObs.map((o) => {
          const cam = cams[o.photoIdx];
          const [x, y] = uvToCamXY(o.u, o.v, cam.fovDeg, cam.aspect);
          return { R: cam.R, C: cam.C, x, y, weight: o.weight };
        });

        let X = triangulateDLT(dltObs);
        if (!X) continue;
        X = refinePoint3D(
          X,
          regObs.map((o) => ({ ext: cams[o.photoIdx], u: o.u, v: o.v, weight: o.weight })),
          5
        );

        // Positive cheirality & reprojection error filter
        let validAll = true;
        let maxErr = 0;
        for (const o of regObs) {
          const proj = projectWorldPoint(cams[o.photoIdx], X);
          if (!proj || proj.z < 0.05 || proj.z > 250) {
            validAll = false;
            break;
          }
          const e = reprojectionErrorPx(cams[o.photoIdx], X, o.u, o.v);
          if (e === null || e > errThresh) {
            validAll = false;
            break;
          }
          if (e > maxErr) maxErr = e;
        }
        if (!validAll) continue;

        // Require non-zero max triangulation angle between at least one pair
        let maxAngle = 0;
        for (let a = 0; a < regObs.length; a++) {
          for (let b = a + 1; b < regObs.length; b++) {
            const ang = triangulationAngleDeg(cams[regObs[a].photoIdx].C, cams[regObs[b].photoIdx].C, X);
            if (ang > maxAngle) maxAngle = ang;
          }
        }
        if (maxAngle < minAngleDeg && !t.isManual) continue;

        t.pos = X;
        t.reprojErrPx = maxErr;
        added++;
      }
      return added;
    };

    triangulateTracks(16.0, 0.5);
    runGlobalBundleAdjustment(cams, tracks, fixedSeedIdx, secondScaleIdx, 14, 4.0);

    // Incrementally register remaining cameras with >= 6 observed 3D track points (or fallback via pairwise E/H)
    for (let step = 0; step < n; step++) {
      let bestCam = -1;
      let bestCorrs: Array<{ X: Vec3; u: number; v: number; weight: number }> = [];

      for (let ci = 0; ci < n; ci++) {
        if (cams[ci].registered) continue;
        const corrs: Array<{ X: Vec3; u: number; v: number; weight: number }> = [];
        for (const t of tracks) {
          if (!t.pos) continue;
          const obs = t.observations.find((o) => o.photoIdx === ci);
          if (obs) corrs.push({ X: t.pos, u: obs.u, v: obs.v, weight: obs.weight });
        }
        if (corrs.length > bestCorrs.length) {
          bestCorrs = corrs;
          bestCam = ci;
        }
      }

      if (bestCam >= 0 && bestCorrs.length >= 6) {
        const solved = solvePnPRansac(bestCorrs, cams[bestCam].fovDeg, cams[bestCam].aspect, bestCam * 313 + step);
        if (solved) {
          cams[bestCam] = solved;
          triangulateTracks(14.0, 0.6);
          if (step % 2 === 0 || step === n - 1) {
            runGlobalBundleAdjustment(cams, tracks, fixedSeedIdx, secondScaleIdx, 10, 4.0);
          }
          continue;
        }
      }

      // Fallback registration from strongest verified edge connecting an unregistered camera
      let addedByEdge = false;
      const sortedEdges = [...verifiedPairs].sort((a, b) => b.inliers.length - a.inliers.length);
      for (const e of sortedEdges) {
        const rI = cams[e.i].registered;
        const rJ = cams[e.j].registered;
        if (rI === rJ) continue;
        const child = rI ? e.j : e.i;
        const parent = rI ? e.i : e.j;
        const Rcp = rI ? e.Rji : mat3T(e.Rji);
        const tcp = rI ? e.tji : vecScale(mat3Vec(mat3T(e.Rji), e.tji), -1);
        cams[child].R = closestSO3(mat3Mul(Rcp, cams[parent].R));
        const Crel = vecScale(mat3Vec(mat3T(cams[child].R), tcp), -1);
        cams[child].C = vecAdd(cams[parent].C, vecNorm(tcp) > 1e-4 ? Crel : [0, 0, 0]);
        cams[child].registered = true;

        // Immediately refine pose against any 3D points visible from child
        const corrs: Array<{ X: Vec3; u: number; v: number; weight: number }> = [];
        for (const t of tracks) {
          if (!t.pos) continue;
          const obs = t.observations.find((o) => o.photoIdx === child);
          if (obs) corrs.push({ X: t.pos, u: obs.u, v: obs.v, weight: obs.weight });
        }
        if (corrs.length >= 4) {
          cams[child] = refineCameraPoseLM(cams[child], corrs, 18);
        }
        triangulateTracks(14.0, 0.5);
        addedByEdge = true;
        break;
      }
      if (!addedByEdge) break;
    }

    // Final global triangulation & bundle adjustment pass
    triangulateTracks(maxReprojPx * 1.4, 0.6);
    const ba = runGlobalBundleAdjustment(cams, tracks, fixedSeedIdx, secondScaleIdx, baIters, 3.0);
    reprojErr = ba.reprojectionErrorPx;

    // Filter out severe outlier 3D points after final BA
    for (const t of tracks) {
      if (!t.pos) continue;
      if ((t.reprojErrPx ?? 0) > maxReprojPx && !t.isManual) {
        t.pos = null;
      }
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
