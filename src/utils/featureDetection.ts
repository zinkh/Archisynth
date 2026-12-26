/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * SIFT feature extraction and matching, geometric verification,
 * and end-to-end Structure-from-Motion orchestration.
 */

import {
  CameraPose,
  CaptureMode,
  Keypoint,
  MatcherEngine,
  OverlapLink,
  PointCorrespondence,
  SynthDataset,
  SynthPhoto,
} from '../types/synth';
import {
  buildTracksFromVerifiedPairs,
  CalibratedMatch,
  extrinsicsToPose,
  fitDominantScenePlane,
  MultiViewTrack,
  pairFocalPx,
  poseToExtrinsics,
  reconstructSfMScene,
  refinePoint3D,
  reprojectionErrorPx,
  triangulateDLT,
  uvToCamXY,
  Vec3,
  VerifiedPair,
  verifyPairGeometry,
} from './sfmEngine';
import { DEFAULT_FOCAL_35MM, isUncropped, readExifCameraInfo, verticalFovFromFocal35 } from './exif';
import {
  AlignedPhoto,
  alignPhotosToScan,
  cameraToScene,
  LidarScan,
  parsePly,
  pointToScene,
  sceneTransformFor,
} from './lidarScan';
import { extractSift, matchSift } from './sift';

function srgbToLinear(c: number): number {
  const clamped = Math.max(0, Math.min(1, c));
  return clamped <= 0.04045
    ? clamped / 12.92
    : Math.pow((clamped + 0.055) / 1.055, 2.4);
}

export interface ExtractedFeatures {
  keypoints: Keypoint[];
  /** 128 values per keypoint */
  descriptors: Float32Array;
  /** Scale of each keypoint, in detection pixels */
  sigma: Float32Array;
  aspect: number;
}

interface NeuralPose {
  index: number;
  x: number;
  y: number;
  z: number;
  yawDeg: number;
  pitchDeg: number;
  fovDeg: number;
  confidence: number;
  zone: string;
}

interface NeuralPair {
  i: number;
  j: number;
  confidence: number;
  shiftX: number;
  shiftY: number;
  yawDeltaDeg: number;
  pitchDeltaDeg: number;
  scaleRatio: number;
  sharedLandmarks: string[];
  correspondences: Array<{ ax: number; ay: number; bx: number; by: number; label: string }>;
}

interface NeuralMatchResponse {
  sceneSummary: string;
  poses: NeuralPose[];
  pairs: NeuralPair[];
}

/** Longest image side used for feature detection, and number of keypoints kept per photo. */
const DETECTION_MAX_DIM = 1600;
const MAX_KEYPOINTS = 2200;

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('This image could not be decoded.'));
    img.src = url;
  });
}

/**
 * Extracts SIFT keypoints from a photo. Browsers apply the EXIF orientation when decoding, so the
 * coordinates refer to the photo as it is displayed.
 */
export async function extractImageFeatures(url: string, maxKeypoints = MAX_KEYPOINTS): Promise<ExtractedFeatures> {
  try {
    const img = await loadImage(url);
    const aspect = img.naturalWidth / img.naturalHeight;
    const scale = Math.min(1, DETECTION_MAX_DIM / Math.max(img.naturalWidth, img.naturalHeight));
    const width = Math.max(64, Math.round(img.naturalWidth * scale));
    const height = Math.max(64, Math.round(img.naturalHeight * scale));

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas is unavailable.');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, width, height);
    const { data } = ctx.getImageData(0, 0, width, height);
    return featuresFromRgba(data, width, height, aspect, maxKeypoints);
  } catch {
    return { keypoints: [], descriptors: new Float32Array(0), sigma: new Float32Array(0), aspect: 1.33 };
  }
}

/** DOM-free part of the extraction. */
export function featuresFromRgba(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  aspect: number,
  maxKeypoints = MAX_KEYPOINTS
): ExtractedFeatures {
  const gray = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = (0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2]) / 255;
  }
  const sift = extractSift(gray, width, height, maxKeypoints);
  const keypoints: Keypoint[] = [];
  for (let i = 0; i < sift.count; i++) {
    const at = (Math.round(sift.y[i]) * width + Math.round(sift.x[i])) * 4;
    keypoints.push({
      x: (sift.x[i] + 0.5) / width,
      y: (sift.y[i] + 0.5) / height,
      color: [data[at] / 255, data[at + 1] / 255, data[at + 2] / 255],
    });
  }
  return { keypoints, descriptors: sift.descriptors, sigma: sift.sigma, aspect };
}

/**
 * Downscales an image URL into a JPEG base64 payload for optional server-side neural vision matching.
 */
async function encodePhotoForNeuralApi(
  url: string,
  maxDim: number = 640,
  quality: number = 0.78
): Promise<{ base64: string; mimeType: string; aspect: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      try {
        const natW = img.naturalWidth || 640;
        const natH = img.naturalHeight || 480;
        const aspect = natW / natH;
        const scale = Math.min(1, maxDim / Math.max(natW, natH));
        const w = Math.max(64, Math.round(natW * scale));
        const h = Math.max(64, Math.round(natH * scale));

        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          reject(new Error('Could not initialize canvas encoder'));
          return;
        }
        ctx.drawImage(img, 0, 0, w, h);
        const dataUrl = canvas.toDataURL('image/jpeg', quality);
        const base64 = dataUrl.split(',')[1] || '';
        resolve({ base64, mimeType: 'image/jpeg', aspect });
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = () => reject(new Error('Failed to decode photo for neural matching'));
    img.src = url;
  });
}

async function runNeuralMatching(
  photos: SynthPhoto[],
  captureMode: CaptureMode
): Promise<NeuralMatchResponse> {
  const encoded = await Promise.all(
    photos.map(async (p, idx) => {
      const { base64, mimeType, aspect } = await encodePhotoForNeuralApi(p.url, 640, 0.78);
      return { index: idx, title: p.title, mimeType, base64, aspect };
    })
  );

  let response: Response;
  try {
    response = await fetch('/api/neural-match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ captureMode, photos: encoded }),
    });
  } catch {
    throw new Error(
      'Could not reach the neural matching server. Please check your connection and try again, or use Local Photogrammetry.'
    );
  }

  let payload: Record<string, unknown> = {};
  try {
    payload = (await response.json()) as Record<string, unknown>;
  } catch {
    // ignore empty body
  }

  if (!response.ok) {
    throw new Error(
      typeof payload.error === 'string'
        ? payload.error
        : `Neural matching failed (HTTP ${response.status}).`
    );
  }

  return {
    sceneSummary: typeof payload.sceneSummary === 'string' ? payload.sceneSummary : '',
    poses: Array.isArray(payload.poses) ? (payload.poses as NeuralPose[]) : [],
    pairs: Array.isArray(payload.pairs) ? (payload.pairs as NeuralPair[]) : [],
  };
}

/** Matches two photos and returns their calibrated viewing rays, ready for geometric verification. */
function matchPhotos(photoA: SynthPhoto, featA: ExtractedFeatures, photoB: SynthPhoto, featB: ExtractedFeatures): CalibratedMatch[] {
  return matchSift(featA.descriptors, featB.descriptors).map(({ a, b }) => {
    const pA = photoA.keypoints[a];
    const pB = photoB.keypoints[b];
    const [xA, yA] = uvToCamXY(pA.x, pA.y, photoA.pose.fov, photoA.pose.aspect);
    const [xB, yB] = uvToCamXY(pB.x, pB.y, photoB.pose.fov, photoB.pose.aspect);
    return { idxA: a, idxB: b, uA: pA.x, vA: pA.y, uB: pB.x, vB: pB.y, xA, yA, xB, yB };
  });
}

/** Descriptors of the largest keypoints only: a cheap test of whether two photos overlap at all. */
function coarseDescriptors(feat: ExtractedFeatures, count: number): Float32Array {
  const order = Array.from(feat.sigma.keys())
    .sort((a, b) => feat.sigma[b] - feat.sigma[a])
    .slice(0, count);
  const out = new Float32Array(order.length * 128);
  order.forEach((k, i) => out.set(feat.descriptors.subarray(k * 128, (k + 1) * 128), i * 128));
  return out;
}

/**
 * Computes initial camera poses (used ONLY as defaults before SfM registration
 * or for completely unregistered fallback displays).
 * Note: Panorama now sweeps strictly LEFT -> RIGHT as photo index increases.
 */
export function computeCameraPoses(
  photoCount: number,
  mode: CaptureMode
): CameraPose[] {
  const poses: CameraPose[] = [];
  const defaultFov = 50;
  const defaultAspect = 1.33;

  switch (mode) {
    case 'panorama': {
      // Pure rotation nodal point at [0, 1.6, 0].
      // fwd = (sin(theta), 0, -cos(theta)) sweeps strictly LEFT -> RIGHT as theta increases!
      const totalArc = Math.min(Math.PI * 1.8, Math.max(0.4, (photoCount - 1) * 0.42));
      const startAngle = -totalArc / 2;
      for (let i = 0; i < photoCount; i++) {
        const t = photoCount <= 1 ? 0.5 : i / (photoCount - 1);
        const theta = startAngle + t * totalArc;
        const lookX = Math.sin(theta) * 10;
        const lookZ = -Math.cos(theta) * 10;
        poses.push({
          position: [0, 1.6, 0],
          rotation: [0, theta, 0],
          target: [lookX, 1.6, lookZ],
          up: [0, 1, 0],
          fov: defaultFov,
          aspect: defaultAspect,
        });
      }
      break;
    }

    case 'spin': {
      const radius = 6.0;
      for (let i = 0; i < photoCount; i++) {
        const theta = (i / Math.max(1, photoCount)) * Math.PI * 2;
        poses.push({
          position: [Math.sin(theta) * radius, 1.6, Math.cos(theta) * radius],
          rotation: [0, theta + Math.PI, 0],
          target: [0, 1.6, 0],
          up: [0, 1, 0],
          fov: 48,
          aspect: defaultAspect,
        });
      }
      break;
    }

    case 'walk': {
      const stepDistance = 2.0;
      const startZ = ((photoCount - 1) * stepDistance) * 0.5;
      for (let i = 0; i < photoCount; i++) {
        const z = startZ - i * stepDistance;
        poses.push({
          position: [0, 1.6, z],
          rotation: [0, 0, 0],
          target: [0, 1.6, z - 8],
          up: [0, 1, 0],
          fov: defaultFov,
          aspect: defaultAspect,
        });
      }
      break;
    }

    case 'freeform': {
      const radius = Math.max(4.8, Math.min(7.5, photoCount * 0.52));
      for (let i = 0; i < photoCount; i++) {
        const angle = (i / Math.max(1, photoCount)) * Math.PI * 1.4 - Math.PI * 0.7;
        poses.push({
          position: [Math.sin(angle) * radius, 1.6, Math.cos(angle) * radius],
          rotation: [0, angle + Math.PI, 0],
          target: [0, 1.6, 0],
          up: [0, 1, 0],
          fov: defaultFov,
          aspect: defaultAspect,
        });
      }
      break;
    }

    case 'wall':
    default: {
      const spacingX = 2.5;
      const startX = -((photoCount - 1) * spacingX) * 0.5;
      for (let i = 0; i < photoCount; i++) {
        const x = startX + i * spacingX;
        poses.push({
          position: [x, 1.6, 6.5],
          rotation: [0, 0, 0],
          target: [x, 1.6, 0],
          up: [0, 1, 0],
          fov: defaultFov,
          aspect: defaultAspect,
        });
      }
      break;
    }
  }

  return poses;
}

/**
 * Exact right-handed Three.js camera basis (respecting optional pose.up for true roll).
 */
export function computeCameraBasis(
  position: [number, number, number],
  target: [number, number, number],
  upHint?: [number, number, number]
) {
  const dx = target[0] - position[0];
  const dy = target[1] - position[1];
  const dz = target[2] - position[2];
  const fLen = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
  const fwdX = dx / fLen;
  const fwdY = dy / fLen;
  const fwdZ = dz / fLen;

  const uHintX = upHint ? upHint[0] : 0;
  const uHintY = upHint ? upHint[1] : 1;
  const uHintZ = upHint ? upHint[2] : 0;

  // right = normalize(forward x upHint)
  let rx = fwdY * uHintZ - fwdZ * uHintY;
  let ry = fwdZ * uHintX - fwdX * uHintZ;
  let rz = fwdX * uHintY - fwdY * uHintX;
  let rLen = Math.sqrt(rx * rx + ry * ry + rz * rz);
  if (rLen < 0.001) {
    rx = -fwdZ;
    ry = 0;
    rz = fwdX;
    rLen = Math.sqrt(rx * rx + rz * rz) || 1;
  }
  const rightX = rx / rLen;
  const rightY = ry / rLen;
  const rightZ = rz / rLen;

  // up = right x forward
  const upX = rightY * fwdZ - rightZ * fwdY;
  const upY = rightZ * fwdX - rightX * fwdZ;
  const upZ = rightX * fwdY - rightY * fwdX;

  return { fwdX, fwdY, fwdZ, rightX, rightY, rightZ, upX, upY, upZ, dist: fLen };
}

function anglesToTarget(
  pos: [number, number, number],
  yawDeg: number,
  pitchDeg: number,
  dist: number = 5.5
): [number, number, number] {
  const yaw = (yawDeg * Math.PI) / 180;
  const pitch = (pitchDeg * Math.PI) / 180;
  const cosP = Math.cos(pitch);
  const fx = -Math.sin(yaw) * cosP;
  const fy = Math.sin(pitch);
  const fz = -Math.cos(yaw) * cosP;
  return [pos[0] + fx * dist, pos[1] + fy * dist, pos[2] + fz * dist];
}

function buildPointCloudArrays(
  points3D: Array<{ pos: Vec3; color: [number, number, number] }>
): {
  points: Float32Array;
  pointColors: Float32Array;
  bounds: { min: [number, number, number]; max: [number, number, number] };
} {
  const posArr: number[] = [];
  const colArr: number[] = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const pt of points3D) {
    const [x, y, z] = pt.pos;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    posArr.push(x, y, z);
    colArr.push(srgbToLinear(pt.color[0]), srgbToLinear(pt.color[1]), srgbToLinear(pt.color[2]));
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  return {
    points: new Float32Array(posArr),
    pointColors: new Float32Array(colArr),
    bounds: {
      min: [minX === Infinity ? -6 : minX, minY === Infinity ? -2 : minY, minZ === Infinity ? -6 : minZ],
      max: [maxX === -Infinity ? 6 : maxX, maxY === -Infinity ? 5 : maxY, maxZ === -Infinity ? 6 : maxZ],
    },
  };
}

/**
 * Reconstructs ONLY genuinely triangulated multi-view 3D points from a dataset's
 * current poses and verified correspondences (ZERO fake flat-plane padding!).
 * Also computes per-photo dominant scene planes for accurate wall projection.
 */
export function reconstructPointCloud(
  photos: SynthPhoto[],
  mode: CaptureMode
): {
  points: Float32Array;
  pointColors: Float32Array;
  bounds: { min: [number, number, number]; max: [number, number, number] };
  reprojectionErrorPx: number | null;
  triangulatedCount: number;
} {
  const photoById = new Map<string, SynthPhoto>();
  photos.forEach((p) => photoById.set(p.id, p));

  const exts = photos.map((p) => poseToExtrinsics(p.pose, true));
  const points3D: Array<{ pos: Vec3; color: [number, number, number] }> = [];
  const photoTriPts: Array<Array<{ u: number; v: number; pos: Vec3 }>> = photos.map(() => []);

  let sumSq = 0;
  let obsCount = 0;
  const seenPairs = new Set<string>();

  for (const photoA of photos) {
    for (const ov of photoA.overlaps || []) {
      const photoB = photoById.get(ov.neighborId);
      if (!photoB) continue;
      const key = photoA.index < photoB.index ? `${photoA.index}-${photoB.index}` : `${photoB.index}-${photoA.index}`;
      if (seenPairs.has(key)) continue;
      seenPairs.add(key);

      const extA = exts[photoA.index];
      const extB = exts[photoB.index];

      for (const corr of ov.correspondences || []) {
        const [xA, yA] = uvToCamXY(corr.ax, corr.ay, extA.fovDeg, extA.aspect);
        const [xB, yB] = uvToCamXY(corr.bx, corr.by, extB.fovDeg, extB.aspect);

        let X = triangulateDLT([
          { R: extA.R, C: extA.C, x: xA, y: yA },
          { R: extB.R, C: extB.C, x: xB, y: yB },
        ]);
        if (!X) continue;
        X = refinePoint3D(X, [
          { ext: extA, u: corr.ax, v: corr.ay },
          { ext: extB, u: corr.bx, v: corr.by },
        ]);

        const eA = reprojectionErrorPx(extA, X, corr.ax, corr.ay);
        const eB = reprojectionErrorPx(extB, X, corr.bx, corr.by);
        if (eA === null || eB === null) continue;
        if (eA > 18 && mode !== 'panorama') continue;
        if (eB > 18 && mode !== 'panorama') continue;

        sumSq += eA * eA + eB * eB;
        obsCount += 2;

        // Sample nearest keypoint color
        let bestColor: [number, number, number] = [0.85, 0.92, 0.95];
        let bestD2 = Infinity;
        for (const kp of photoA.keypoints) {
          const d2 = (kp.x - corr.ax) ** 2 + (kp.y - corr.ay) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            bestColor = kp.color;
          }
        }

        points3D.push({ pos: X, color: bestColor });
        photoTriPts[photoA.index].push({ u: corr.ax, v: corr.ay, pos: X });
        photoTriPts[photoB.index].push({ u: corr.bx, v: corr.by, pos: X });
      }
    }
  }

  // Fit dominant 3D scene plane for each photo from its genuinely triangulated points
  photos.forEach((p, idx) => {
    p.triangulatedPts = photoTriPts[idx];
    p.scenePlane = fitDominantScenePlane(exts[idx], photoTriPts[idx]);
  });

  const { points, pointColors, bounds } = buildPointCloudArrays(points3D);
  return {
    points,
    pointColors,
    bounds,
    reprojectionErrorPx: obsCount > 0 ? Math.sqrt(sumSq / obsCount) : null,
    triangulatedCount: points3D.length,
  };
}

/**
 * Applies verified pair matches & real SfM Bundle Adjustment results onto the SynthPhoto array.
 */
function applyVerifiedGraphAndSfM(
  photos: SynthPhoto[],
  verifiedPairs: VerifiedPair[],
  tracks: MultiViewTrack[],
  mode: CaptureMode,
  preserveInitialPoses: boolean
) {
  const n = photos.length;
  const sfm = reconstructSfMScene(photos, verifiedPairs, tracks, mode, {
    preserveInitialPoses,
    allowPanoramaAutoDetect: true,
    baIterations: 28,
    maxReprojErrorPx: 10.0,
  });

  // Update poses, registration status, triangulatedPts, and fitted 3D scenePlanes
  for (let i = 0; i < n; i++) {
    photos[i].pose = sfm.poses[i];
    photos[i].registered = sfm.registered[i];
    photos[i].triangulatedPts = sfm.photoTriPoints[i];
    photos[i].scenePlane = sfm.scenePlanes[i];
  }

  // Rebuild overlap links strictly from geometrically verified pairs
  const links: OverlapLink[][] = Array.from({ length: n }, () => []);
  let totalMatches = 0;

  for (const vp of verifiedPairs) {
    totalMatches += vp.inliers.length;
    const avgShiftX = vp.inliers.reduce((s, m) => s + (m.uB - m.uA), 0) / vp.inliers.length;
    const avgShiftY = vp.inliers.reduce((s, m) => s + (m.vB - m.vA), 0) / vp.inliers.length;
    const anchorAX = vp.inliers.reduce((s, m) => s + m.uA, 0) / vp.inliers.length;
    const anchorAY = vp.inliers.reduce((s, m) => s + m.vA, 0) / vp.inliers.length;
    const anchorBX = vp.inliers.reduce((s, m) => s + m.uB, 0) / vp.inliers.length;
    const anchorBY = vp.inliers.reduce((s, m) => s + m.vB, 0) / vp.inliers.length;
    const conf = Math.min(1, vp.inliers.length / 24);

    const corrsIJ: PointCorrespondence[] = vp.inliers.slice(0, 18).map((m) => ({
      ax: m.uA,
      ay: m.vA,
      bx: m.uB,
      by: m.vB,
    }));
    const corrsJI: PointCorrespondence[] = vp.inliers.slice(0, 18).map((m) => ({
      ax: m.uB,
      ay: m.vB,
      bx: m.uA,
      by: m.vA,
    }));

    links[vp.i].push({
      neighborId: photos[vp.j].id,
      matchCount: vp.inliers.length,
      shiftX: avgShiftX,
      shiftY: avgShiftY,
      anchorX: anchorAX,
      anchorY: anchorAY,
      confidence: conf,
      correspondences: corrsIJ,
    });
    links[vp.j].push({
      neighborId: photos[vp.i].id,
      matchCount: vp.inliers.length,
      shiftX: -avgShiftX,
      shiftY: -avgShiftY,
      anchorX: anchorBX,
      anchorY: anchorBY,
      confidence: conf,
      correspondences: corrsJI,
    });
  }

  for (let i = 0; i < n; i++) {
    links[i].sort((a, b) => b.matchCount - a.matchCount);
    const top = links[i].slice(0, 8);
    photos[i].overlaps = top;
    photos[i].neighbors = top.map((o) => o.neighborId);
  }

  const { points, pointColors, bounds } = buildPointCloudArrays(sfm.points3D);
  return {
    sfm,
    points,
    pointColors,
    bounds,
    totalMatches,
    pairCount: verifiedPairs.length,
  };
}

/**
 * Formats a real RMS reprojection error honestly: "0.42 px" or "—" if no valid reconstruction exists.
 */
export function formatReprojError(px: number | null | undefined): string {
  if (px === null || px === undefined || !Number.isFinite(px)) return '—';
  return `${px.toFixed(2)} px`;
}

/** Above this number of photos, pairs are screened with a coarse match before the full one. */
const EXHAUSTIVE_MATCH_LIMIT = 8;
const COARSE_KEYPOINTS = 500;
const COARSE_MIN_MATCHES = 5;

/** Matches all photo pairs with SIFT and keeps those with a consistent geometry. */
async function matchAllPairsLocally(
  photos: SynthPhoto[],
  features: ExtractedFeatures[],
  mode: CaptureMode,
  onPair?: (done: number, total: number) => void
): Promise<{ verifiedPairs: VerifiedPair[]; tracks: MultiViewTrack[] }> {
  const n = photos.length;
  const total = (n * (n - 1)) / 2;
  const verifiedPairs: VerifiedPair[] = [];
  const coarse = n > EXHAUSTIVE_MATCH_LIMIT ? features.map((f) => coarseDescriptors(f, COARSE_KEYPOINTS)) : null;

  let done = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      done++;
      if (coarse && matchSift(coarse[i], coarse[j]).length < COARSE_MIN_MATCHES) continue;
      const raw = matchPhotos(photos[i], features[i], photos[j], features[j]);
      const verified = verifyPairGeometry(i, j, raw, pairFocalPx(photos[i].pose, photos[j].pose), 12, mode === 'panorama');
      if (verified) verifiedPairs.push(verified);
      onPair?.(done, total);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return { verifiedPairs, tracks: buildTracksFromVerifiedPairs(photos, verifiedPairs) };
}

/**
 * Builds a VerifiedPair graph from Gemini Neural AI correspondences, strictly checking
 * geometry with Homography/Essential RANSAC and preserving neural pose priors.
 */
function integrateNeuralSolutionWithSfM(
  photos: SynthPhoto[],
  neural: NeuralMatchResponse,
  localPairs: VerifiedPair[],
  mode: CaptureMode
): { verifiedPairs: VerifiedPair[]; tracks: MultiViewTrack[]; hasNeuralPriors: boolean } {
  const n = photos.length;
  let hasNeuralPriors = false;

  // Apply neural pose estimates strictly as INITIAL priors (BA will optimize them!)
  for (const np of neural.poses) {
    const photo = photos[np.index];
    if (!photo) continue;
    const pos: [number, number, number] = [np.x, np.y, np.z];
    const target = anglesToTarget(pos, np.yawDeg, np.pitchDeg, 5.5);
    photo.pose = {
      position: pos,
      rotation: [(np.pitchDeg * Math.PI) / 180, (np.yawDeg * Math.PI) / 180, 0],
      target,
      up: [0, 1, 0],
      // A measured focal length always beats a visual estimate
      fov: photo.focal35mm ? photo.pose.fov : np.fovDeg || photo.pose.fov || 50,
      aspect: photo.pose.aspect || 1.33,
    };
    if (np.zone) photo.description = np.zone;
    hasNeuralPriors = true;
  }

  // Merge verified local pairs with neural pairs (converting neural correspondences into CalibratedMatch)
  const pairMap = new Map<string, VerifiedPair>();
  localPairs.forEach((p) => pairMap.set(`${p.i}-${p.j}`, p));

  const extraTracks: MultiViewTrack[] = [];
  let extraId = 100000;

  for (const pair of neural.pairs) {
    if (pair.i < 0 || pair.j < 0 || pair.i >= n || pair.j >= n || pair.i === pair.j) continue;
    const i = Math.min(pair.i, pair.j);
    const j = Math.max(pair.i, pair.j);
    const flip = pair.i > pair.j;
    const corr = pair.correspondences || [];
    if (corr.length === 0) continue;

    const pI = photos[i];
    const pJ = photos[j];
    const calMatches: CalibratedMatch[] = corr.map((c, idx) => {
      const uA = flip ? c.bx : c.ax;
      const vA = flip ? c.by : c.ay;
      const uB = flip ? c.ax : c.bx;
      const vB = flip ? c.ay : c.by;
      const [xA, yA] = uvToCamXY(uA, vA, pI.pose.fov, pI.pose.aspect);
      const [xB, yB] = uvToCamXY(uB, vB, pJ.pose.fov, pJ.pose.aspect);
      return { idxA: 10000 + idx, idxB: 10000 + idx, uA, vA, uB, vB, xA, yA, xB, yB };
    });

    const key = `${i}-${j}`;
    const existing = pairMap.get(key);
    if (!existing && calMatches.length >= 4) {
      // Geometrically verify neural pair via Homography/Essential RANSAC
      const verified = verifyPairGeometry(
        i,
        j,
        calMatches,
        pairFocalPx(pI.pose, pJ.pose),
        Math.min(4, calMatches.length),
        mode === 'panorama'
      );
      if (verified) {
        pairMap.set(key, verified);
      }
    }

    // Add neural landmark correspondences as lower-weight soft tracks if verified
    if (pairMap.has(key)) {
      for (const c of calMatches) {
        extraTracks.push({
          id: extraId++,
          observations: [
            { photoIdx: i, kpIdx: c.idxA, u: c.uA, v: c.vA, weight: 0.85 },
            { photoIdx: j, kpIdx: c.idxB, u: c.uB, v: c.vB, weight: 0.85 },
          ],
          pos: null,
          color: [0.8, 0.95, 1.0],
        });
      }
    }
  }

  const mergedPairs = Array.from(pairMap.values());
  const localTracks = buildTracksFromVerifiedPairs(photos, localPairs);
  return {
    verifiedPairs: mergedPairs,
    tracks: [...localTracks, ...extraTracks],
    hasNeuralPriors,
  };
}

/** Lens field of view of a photo: from its EXIF data, or from a typical phone camera when missing. */
async function readFieldOfView(file: File, aspect: number): Promise<{ fov: number; focal35mm?: number }> {
  // Metadata sits at the start of the file, before the image itself
  const info = readExifCameraInfo(await file.slice(0, 512 * 1024).arrayBuffer());
  if (info && isUncropped(info, aspect)) {
    return { fov: verticalFovFromFocal35(info.focal35mm, aspect), focal35mm: info.focal35mm };
  }
  return { fov: verticalFovFromFocal35(DEFAULT_FOCAL_35MM, aspect) };
}

/** Rebuilds the scan of a project from its stored point cloud, when photos are added to it. */
export function scanFromDataset(dataset: SynthDataset): LidarScan | null {
  if (!dataset.lidar) return null;
  const colors = new Uint8Array(dataset.pointColors.length);
  for (let i = 0; i < colors.length; i++) {
    const c = dataset.pointColors[i];
    colors[i] = Math.round(255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));
  }
  return { positions: dataset.points, colors, count: dataset.points.length / 3 };
}

/**
 * Moves the scene into the metric frame of a LiDAR scan: photos are placed on the scan, which
 * replaces the sparse point cloud. Photos that match neither the scan nor a placed photo are left
 * unregistered.
 */
async function applyLidarScan(
  photos: SynthPhoto[],
  features: ExtractedFeatures[],
  pairs: VerifiedPair[],
  scan: LidarScan,
  onProgress?: (message: string) => void
) {
  const aligned = await alignPhotosToScan(
    scan,
    photos.map((p, i) => ({
      fovDeg: p.pose.fov,
      aspect: p.pose.aspect,
      keypoints: p.keypoints,
      descriptors: features[i].descriptors,
    })),
    pairs,
    onProgress
  );
  const placed = aligned.filter((a): a is AlignedPhoto => a !== null);
  if (placed.length === 0) {
    throw new Error(
      'None of the photos could be located on the LiDAR scan. Check that they show the scanned surface, or remove the scan to use the photos alone.'
    );
  }

  const transform = sceneTransformFor(scan, placed.map((a) => a.ext));
  photos.forEach((photo, i) => {
    const a = aligned[i];
    photo.registered = a !== null;
    photo.triangulatedPts = undefined;
    photo.scenePlane = undefined;
    if (!a) return;
    const ext = cameraToScene(transform, a.ext);
    const surface = a.surface.map((s) => ({ ...s, pos: pointToScene(transform, s.pos) }));
    photo.pose = extrinsicsToPose(ext, 5.5);
    photo.triangulatedPts = surface;
    photo.scenePlane = fitDominantScenePlane(ext, surface);
  });

  // An unplaced photo has no known position: view it from the first placed one
  const fallback = photos.find((p) => p.registered)!.pose;
  for (const photo of photos) {
    if (!photo.registered) photo.pose = { ...fallback, fov: photo.pose.fov, aspect: photo.pose.aspect };
  }

  const points = new Float32Array(scan.count * 3);
  const pointColors = new Float32Array(scan.count * 3);
  const linear = Float32Array.from({ length: 256 }, (_, v) => srgbToLinear(v / 255));
  const min: Vec3 = [Infinity, Infinity, Infinity];
  const max: Vec3 = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < scan.count * 3; i += 3) {
    const p = pointToScene(transform, [scan.positions[i], scan.positions[i + 1], scan.positions[i + 2]]);
    for (let k = 0; k < 3; k++) {
      points[i + k] = p[k];
      pointColors[i + k] = linear[scan.colors[i + k]];
      if (p[k] < min[k]) min[k] = p[k];
      if (p[k] > max[k]) max[k] = p[k];
    }
  }

  const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
  return {
    points,
    pointColors,
    bounds: { min, max },
    registeredCount: placed.length,
    errorPx: mean(placed.map((a) => a.controlErrorPx)),
    errorM: mean(placed.map((a) => a.controlErrorM)),
  };
}

/**
 * Builds a complete SynthDataset from uploaded files using REAL Structure-from-Motion:
 * - Real lens field of view from EXIF data
 * - SIFT feature extraction & mutual Lowe-ratio matching
 * - Homography & Essential Matrix RANSAC verification (rejects unrelated images!)
 * - Pure-rotation spherical BA for panoramas (zero forced camera separation!)
 * - Incremental 3D SfM + sparse Schur-complement Levenberg-Marquardt Bundle Adjustment
 * - Per-photo dominant 3D scene-plane fitting for exact wall projection
 * - Optional registration on a coloured LiDAR scan, which gives the scene its real dimensions
 */
export async function createSynthFromUploads(
  files: File[],
  title: string,
  mode: CaptureMode,
  onProgress?: (step: 'detecting' | 'matching' | 'triangulating', percent: number, message: string) => void,
  engine: MatcherEngine = 'local',
  scanSource?: File | SynthDataset | null
): Promise<SynthDataset> {
  const photos: SynthPhoto[] = [];
  const features: ExtractedFeatures[] = [];
  const poses = computeCameraPoses(files.length, mode);

  // Read the scan first, so that an unusable file is reported straight away
  let scan: LidarScan | null = null;
  let scanName = '';
  if (scanSource instanceof File) {
    onProgress?.('detecting', 4, `Reading ${scanSource.name}...`);
    scan = parsePly(await scanSource.arrayBuffer());
    scanName = scanSource.name;
  } else if (scanSource) {
    scan = scanFromDataset(scanSource);
    scanName = scanSource.lidar?.fileName ?? '';
  }

  onProgress?.('detecting', 8, 'Extracting SIFT features and EXIF focal lengths...');

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const url = URL.createObjectURL(file);
    const feat = await extractImageFeatures(url);
    const { keypoints, aspect } = feat;
    const { fov, focal35mm } = await readFieldOfView(file, aspect);

    const percent = 8 + Math.floor(((i + 1) / files.length) * 28);
    onProgress?.(
      'detecting',
      percent,
      `Extracted ${keypoints.length} features from ${i + 1}/${files.length} images`
    );

    const pose = { ...poses[i], fov, aspect };
    photos.push({
      id: `photo-${Date.now()}-${i}`,
      index: i,
      url,
      thumbnailUrl: url,
      title: file.name.replace(/\.[^/.]+$/, ''),
      captureTime: new Date(file.lastModified).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      pose,
      focal35mm,
      keypoints,
      neighbors: [],
      overlaps: [],
    });
    features.push(feat);
  }

  onProgress?.('matching', 42, 'Matching features & verifying geometry...');
  await new Promise((r) => setTimeout(r, 15));

  const localRes = await matchAllPairsLocally(photos, features, mode, (done, total) =>
    onProgress?.('matching', 42 + Math.floor((done / total) * 16), `Compared ${done}/${total} photo pairs`)
  );
  let verifiedPairs = localRes.verifiedPairs;
  let tracks = localRes.tracks;
  let sceneSummary = '';
  let preserveInitialPoses = false;

  if (engine === 'neural') {
    onProgress?.('matching', 58, 'Querying Neural AI Vision for cross-lighting correspondences...');
    const neural = await runNeuralMatching(photos, mode);
    sceneSummary = neural.sceneSummary;
    const merged = integrateNeuralSolutionWithSfM(photos, neural, localRes.verifiedPairs, mode);
    verifiedPairs = merged.verifiedPairs;
    tracks = merged.tracks;
    preserveInitialPoses = merged.hasNeuralPriors;
  }

  onProgress?.(
    'triangulating',
    76,
    verifiedPairs.length > 0
      ? `Running Bundle Adjustment on ${verifiedPairs.length} verified pairs & ${tracks.length} tracks...`
      : 'No geometrically verified overlaps found between photos.'
  );
  await new Promise((r) => setTimeout(r, 20));

  const applied = applyVerifiedGraphAndSfM(photos, verifiedPairs, tracks, mode, preserveInitialPoses);
  const { sfm, points, pointColors, bounds, totalMatches } = applied;

  const exifCount = photos.filter((p) => p.focal35mm).length;
  const focalNote = `Focal length read from EXIF data for ${exifCount}/${photos.length} photos.`;

  if (scan) {
    const lidar = await applyLidarScan(photos, features, verifiedPairs, scan, (message) =>
      onProgress?.('triangulating', 85, message)
    );
    const accuracy = `${(lidar.errorM * 100).toFixed(1)} cm`;
    onProgress?.(
      'triangulating',
      100,
      `Placed ${lidar.registeredCount}/${photos.length} photos on the scan (median control error ${accuracy})`
    );
    return {
      id: `synth-${Date.now()}`,
      title: title || 'Custom Photogrammetry Synth',
      location: sceneSummary || 'Photos registered on a LiDAR scan (metres)',
      author: 'LiDAR + Structure-from-Motion Engine',
      captureMode: mode,
      matcherEngine: engine,
      date: new Date().toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }),
      description: `Placed ${lidar.registeredCount}/${photos.length} photos on ${scanName} (median control error ${accuracy}). ${focalNote}`,
      photos,
      points: lidar.points,
      pointColors: lidar.pointColors,
      bounds: lidar.bounds,
      lidar: { fileName: scanName, controlErrorM: lidar.errorM },
      stats: {
        pointCount: scan.count,
        photoCount: photos.length,
        reprojectionError: formatReprojError(lidar.errorPx),
        featuresMatched: totalMatches,
        reprojectionErrorPx: lidar.errorPx,
        triangulatedPoints: 0,
        registeredCount: lidar.registeredCount,
        isPanorama: false,
      },
    };
  }

  const statusMsg =
    sfm.triangulatedCount > 0
      ? `Registered ${sfm.registeredCount}/${photos.length} cameras · ${sfm.triangulatedCount} 3D points · RMS ${formatReprojError(sfm.reprojectionErrorPx)}`
      : `0 verified matches — try photos with stronger overlap or use Match Pts.`;

  onProgress?.('triangulating', 100, statusMsg);

  return {
    id: `synth-${Date.now()}`,
    title: title || 'Custom Photogrammetry Synth',
    location: sceneSummary || (sfm.isPanorama ? 'Spherical Panorama (Nodal Point)' : 'Real SfM Reconstruction'),
    author: engine === 'neural' ? 'Neural-Assisted SfM Engine' : 'Structure-from-Motion Engine',
    captureMode: mode,
    matcherEngine: engine,
    date: new Date().toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' }),
    description:
      sfm.triangulatedCount > 0
        ? `Reconstructed ${sfm.registeredCount}/${photos.length} cameras with ${sfm.triangulatedCount} triangulated 3D points (RMS ${formatReprojError(sfm.reprojectionErrorPx)}). ${focalNote}`
        : 'No geometrically consistent photo overlaps were detected. Add overlapping images or place manual tie-points in Match Pts.',
    photos,
    points,
    pointColors,
    bounds,
    stats: {
      pointCount: sfm.triangulatedCount,
      photoCount: photos.length,
      reprojectionError: formatReprojError(sfm.reprojectionErrorPx),
      featuresMatched: totalMatches,
      reprojectionErrorPx: sfm.reprojectionErrorPx,
      triangulatedPoints: sfm.triangulatedCount,
      registeredCount: sfm.registeredCount,
      isPanorama: sfm.isPanorama,
    },
  };
}

/**
 * Re-runs Neural AI Matching + geometric RANSAC verification + real Bundle Adjustment
 * directly on an existing dataset.
 */
export async function rematchDatasetWithNeural(
  dataset: SynthDataset,
  onStatus?: (message: string) => void
): Promise<SynthDataset> {
  const clonedPhotos: SynthPhoto[] = dataset.photos.map((p) => ({
    ...p,
    pose: {
      position: [...p.pose.position] as [number, number, number],
      rotation: [...p.pose.rotation] as [number, number, number],
      target: [...p.pose.target] as [number, number, number],
      up: p.pose.up ? ([...p.pose.up] as [number, number, number]) : undefined,
      fov: p.pose.fov,
      aspect: p.pose.aspect,
    },
    neighbors: [],
    overlaps: [],
  }));

  onStatus?.(`Extracting local descriptors for ${clonedPhotos.length} photos...`);
  const features: ExtractedFeatures[] = [];
  for (const p of clonedPhotos) {
    const feat = await extractImageFeatures(p.url);
    if (feat.keypoints.length > 0) p.keypoints = feat.keypoints;
    p.pose.aspect = feat.aspect;
    features.push(feat);
  }

  const localRes = await matchAllPairsLocally(clonedPhotos, features, dataset.captureMode);

  onStatus?.(`Sending ${clonedPhotos.length} photos to Neural AI Matcher...`);
  const neural = await runNeuralMatching(clonedPhotos, dataset.captureMode);

  onStatus?.('Verifying geometry & running Bundle Adjustment...');
  const merged = integrateNeuralSolutionWithSfM(clonedPhotos, neural, localRes.verifiedPairs, dataset.captureMode);
  const applied = applyVerifiedGraphAndSfM(
    clonedPhotos,
    merged.verifiedPairs,
    merged.tracks,
    dataset.captureMode,
    merged.hasNeuralPriors
  );

  return {
    ...dataset,
    location: neural.sceneSummary || dataset.location,
    author: 'Neural-Assisted SfM Engine',
    matcherEngine: 'neural',
    description:
      neural.sceneSummary ||
      `Reconstructed ${applied.sfm.registeredCount}/${clonedPhotos.length} cameras with ${applied.sfm.triangulatedCount} 3D points (RMS ${formatReprojError(applied.sfm.reprojectionErrorPx)}).`,
    photos: clonedPhotos,
    points: applied.points,
    pointColors: applied.pointColors,
    bounds: applied.bounds,
    stats: {
      pointCount: applied.sfm.triangulatedCount,
      photoCount: clonedPhotos.length,
      reprojectionError: formatReprojError(applied.sfm.reprojectionErrorPx),
      featuresMatched: applied.totalMatches,
      reprojectionErrorPx: applied.sfm.reprojectionErrorPx,
      triangulatedPoints: applied.sfm.triangulatedCount,
      registeredCount: applied.sfm.registeredCount,
      isPanorama: applied.sfm.isPanorama,
    },
  };
}
