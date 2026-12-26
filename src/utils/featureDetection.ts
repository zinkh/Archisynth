/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Feature extraction, rotation-invariant SIFT-like descriptors, geometric verification,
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
  fitDominantScenePlane,
  MultiViewTrack,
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

function srgbToLinear(c: number): number {
  const clamped = Math.max(0, Math.min(1, c));
  return clamped <= 0.04045
    ? clamped / 12.92
    : Math.pow((clamped + 0.055) / 1.055, 2.4);
}

export interface ExtractedFeatures {
  keypoints: Keypoint[];
  /** 64-dim rotation-aligned SIFT-style spatial gradient histogram descriptors */
  descriptors: Float32Array[];
  width: number;
  height: number;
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

/**
 * Local contrast normalization (block mean/std equalization) so shadows
 * and backlit windows produce comparable gradient magnitudes.
 */
function normalizeLuminanceLocally(gray: Float32Array, width: number, height: number): Float32Array {
  const out = new Float32Array(width * height);
  const blockSize = 32;
  const cols = Math.ceil(width / blockSize);
  const rows = Math.ceil(height / blockSize);
  const means = new Float32Array(cols * rows);
  const stds = new Float32Array(cols * rows);

  for (let by = 0; by < rows; by++) {
    for (let bx = 0; bx < cols; bx++) {
      let sum = 0;
      let count = 0;
      const y0 = by * blockSize;
      const x0 = bx * blockSize;
      const y1 = Math.min(height, y0 + blockSize);
      const x1 = Math.min(width, x0 + blockSize);
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          sum += gray[y * width + x];
          count++;
        }
      }
      const mean = count > 0 ? sum / count : 128;
      let varSum = 0;
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          const d = gray[y * width + x] - mean;
          varSum += d * d;
        }
      }
      const std = Math.max(16, Math.sqrt(varSum / Math.max(1, count)));
      means[by * cols + bx] = mean;
      stds[by * cols + bx] = std;
    }
  }

  for (let y = 0; y < height; y++) {
    const by = Math.min(rows - 1, Math.floor(y / blockSize));
    for (let x = 0; x < width; x++) {
      const bx = Math.min(cols - 1, Math.floor(x / blockSize));
      const idx = by * cols + bx;
      out[y * width + x] = (gray[y * width + x] - means[idx]) / stds[idx];
    }
  }

  return out;
}

/**
 * Extracts Harris/Shi-Tomasi corners with dominant gradient orientation and
 * rotation-aligned 64-dim SIFT-like descriptors (4x4 spatial grid x 4 signed orientation bins,
 * Lowe 0.2 clipping + L2 normalization).
 */
export async function extractImageFeatures(
  imageSource: string | HTMLImageElement,
  maxKeypoints: number = 320
): Promise<ExtractedFeatures> {
  return new Promise((resolve) => {
    const img = typeof imageSource === 'string' ? new Image() : imageSource;
    if (typeof imageSource === 'string') {
      img.crossOrigin = 'anonymous';
      img.src = imageSource;
    }

    const process = () => {
      try {
        const natW = img.naturalWidth || img.width || 640;
        const natH = img.naturalHeight || img.height || 480;
        const aspect = natW / natH;
        const maxDim = 640;
        const scale = Math.min(1, maxDim / Math.max(natW, natH));
        const width = Math.max(64, Math.round(natW * scale));
        const height = Math.max(64, Math.round(natH * scale));

        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          resolve({ keypoints: [], descriptors: [], width, height, aspect });
          return;
        }

        ctx.drawImage(img, 0, 0, width, height);
        const imgData = ctx.getImageData(0, 0, width, height);
        const data = imgData.data;

        const gray = new Float32Array(width * height);
        for (let i = 0; i < width * height; i++) {
          const p = i * 4;
          gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
        }

        const normGray = normalizeLuminanceLocally(gray, width, height);

        // Compute horizontal/vertical gradients on locally normalized luminance
        const gx = new Float32Array(width * height);
        const gy = new Float32Array(width * height);
        const gMag = new Float32Array(width * height);
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const idx = y * width + x;
            const dx = (normGray[idx + 1] - normGray[idx - 1]) * 0.5;
            const dy = (normGray[idx + width] - normGray[idx - width]) * 0.5;
            gx[idx] = dx;
            gy[idx] = dy;
            gMag[idx] = Math.hypot(dx, dy);
          }
        }

        // Shi-Tomasi / Harris structure tensor response over 3x3 window
        interface ScoredPoint {
          px: number;
          py: number;
          x: number;
          y: number;
          score: number;
          r: number;
          g: number;
          b: number;
        }
        const candidates: ScoredPoint[] = [];
        const step = 4;
        const margin = 18;

        for (let y = margin; y < height - margin; y += step) {
          for (let x = margin; x < width - margin; x += step) {
            let sxx = 0, syy = 0, sxy = 0;
            for (let wy = -1; wy <= 1; wy++) {
              for (let wx = -1; wx <= 1; wx++) {
                const idx = (y + wy) * width + (x + wx);
                const dx = gx[idx];
                const dy = gy[idx];
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
              }
            }
            // Minimum eigenvalue of 2x2 structure tensor (Shi-Tomasi "Good Features to Track")
            const trace = sxx + syy;
            const disc = Math.sqrt(Math.max(0, (sxx - syy) * (sxx - syy) + 4 * sxy * sxy));
            const minEig = 0.5 * (trace - disc);

            if (minEig > 0.22) {
              const pIdx = (y * width + x) * 4;
              candidates.push({
                px: x,
                py: y,
                x: x / width,
                y: y / height,
                score: minEig,
                r: data[pIdx] / 255,
                g: data[pIdx + 1] / 255,
                b: data[pIdx + 2] / 255,
              });
            }
          }
        }

        candidates.sort((a, b) => b.score - a.score);

        // Dominant orientation estimation (36-bin Gaussian-weighted histogram)
        const computeDominantAngle = (cx: number, cy: number): number => {
          const hist = new Float32Array(36);
          const radius = 8;
          const sigma2 = 2 * 4.5 * 4.5;
          for (let dy = -radius; dy <= radius; dy++) {
            const sy = cy + dy;
            if (sy < 1 || sy >= height - 1) continue;
            for (let dx = -radius; dx <= radius; dx++) {
              const sx = cx + dx;
              if (sx < 1 || sx >= width - 1) continue;
              const r2 = dx * dx + dy * dy;
              if (r2 > radius * radius) continue;
              const idx = sy * width + sx;
              const m = gMag[idx];
              if (m < 0.05) continue;
              const w = Math.exp(-r2 / sigma2);
              let ang = Math.atan2(gy[idx], gx[idx]);
              if (ang < 0) ang += Math.PI * 2;
              const bin = Math.floor((ang / (Math.PI * 2)) * 36) % 36;
              hist[bin] += m * w;
            }
          }
          // Smooth histogram slightly & pick peak
          let bestBin = 0;
          let bestVal = -1;
          for (let b = 0; b < 36; b++) {
            const val = 0.25 * hist[(b + 35) % 36] + 0.5 * hist[b] + 0.25 * hist[(b + 1) % 36];
            if (val > bestVal) {
              bestVal = val;
              bestBin = b;
            }
          }
          return ((bestBin + 0.5) / 36) * Math.PI * 2;
        };

        // Extract rotation-aligned 64-dim SIFT-like descriptor (4x4 spatial cells x 4 signed bins = 64 floats)
        const extractSiftDescriptor = (cx: number, cy: number, theta: number): Float32Array => {
          const desc = new Float32Array(64);
          const cosT = Math.cos(theta);
          const sinT = Math.sin(theta);
          const cellSize = 4.0;
          const halfSpan = 2 * cellSize; // 8px radius -> 16x16 rotated patch
          const sigma2 = 2 * halfSpan * halfSpan * 0.5;

          for (let oy = -halfSpan + 0.5; oy <= halfSpan - 0.5; oy += 1.0) {
            for (let ox = -halfSpan + 0.5; ox <= halfSpan - 0.5; ox += 1.0) {
              const sx = Math.round(cx + ox * cosT - oy * sinT);
              const sy = Math.round(cy + ox * sinT + oy * cosT);
              if (sx < 1 || sx >= width - 1 || sy < 1 || sy >= height - 1) continue;

              const idx = sy * width + sx;
              const m = gMag[idx];
              if (m < 0.02) continue;

              const w = m * Math.exp(-(ox * ox + oy * oy) / sigma2);
              let relAng = Math.atan2(gy[idx], gx[idx]) - theta;
              while (relAng < 0) relAng += Math.PI * 2;
              while (relAng >= Math.PI * 2) relAng -= Math.PI * 2;

              // Continuous cell coordinates in [0, 3]
              const fx = (ox + halfSpan) / cellSize - 0.5;
              const fy = (oy + halfSpan) / cellSize - 0.5;
              const fb = (relAng / (Math.PI * 2)) * 4.0;

              const ix = Math.floor(fx);
              const iy = Math.floor(fy);
              const ib = Math.floor(fb) % 4;
              const tx = fx - ix;
              const ty = fy - iy;
              const tb = fb - Math.floor(fb);

              // Trilinear vote into 4x4x4 descriptor bins
              for (let dy = 0; dy <= 1; dy++) {
                const cyCell = iy + dy;
                if (cyCell < 0 || cyCell >= 4) continue;
                const wy = dy === 0 ? 1 - ty : ty;
                for (let dx = 0; dx <= 1; dx++) {
                  const cxCell = ix + dx;
                  if (cxCell < 0 || cxCell >= 4) continue;
                  const wx = dx === 0 ? 1 - tx : tx;
                  const base = (cyCell * 4 + cxCell) * 4;
                  const b0 = ib;
                  const b1 = (ib + 1) % 4;
                  desc[base + b0] += w * wy * wx * (1 - tb);
                  desc[base + b1] += w * wy * wx * tb;
                }
              }
            }
          }

          // Lowe L2-normalize -> clip at 0.2 -> re-normalize (standard SIFT illumination invariance)
          let norm = 0;
          for (let i = 0; i < 64; i++) norm += desc[i] * desc[i];
          norm = Math.sqrt(norm) || 1;
          let norm2 = 0;
          for (let i = 0; i < 64; i++) {
            const v = Math.min(0.2, desc[i] / norm);
            desc[i] = v;
            norm2 += v * v;
          }
          norm2 = Math.sqrt(norm2) || 1;
          for (let i = 0; i < 64; i++) desc[i] /= norm2;
          return desc;
        };

        // Non-maximum suppression ensuring good spatial distribution across image
        const keypoints: Keypoint[] = [];
        const descriptors: Float32Array[] = [];
        const minDistSq = 0.02 * 0.02;

        // Bucket candidates into a 4x4 grid so corners span the entire frame (crucial for Homography/Essential conditioning!)
        const gridCols = 4;
        const gridRows = 4;
        const perCellCap = Math.ceil(maxKeypoints / (gridCols * gridRows)) + 4;
        const cellCount = new Int32Array(gridCols * gridRows);

        for (const pt of candidates) {
          const cellX = Math.min(gridCols - 1, Math.floor(pt.x * gridCols));
          const cellY = Math.min(gridRows - 1, Math.floor(pt.y * gridRows));
          const cellIdx = cellY * gridCols + cellX;
          if (cellCount[cellIdx] >= perCellCap && keypoints.length < maxKeypoints * 0.85) continue;

          let tooClose = false;
          for (let i = 0; i < keypoints.length; i++) {
            const existing = keypoints[i];
            const dX = pt.x - existing.x;
            const dY = pt.y - existing.y;
            if (dX * dX + dY * dY < minDistSq) {
              tooClose = true;
              break;
            }
          }
          if (!tooClose) {
            const angle = computeDominantAngle(pt.px, pt.py);
            keypoints.push({
              x: pt.x,
              y: pt.y,
              color: [pt.r, pt.g, pt.b],
            });
            descriptors.push(extractSiftDescriptor(pt.px, pt.py, angle));
            cellCount[cellIdx]++;
            if (keypoints.length >= maxKeypoints) break;
          }
        }

        resolve({ keypoints, descriptors, width, height, aspect });
      } catch {
        resolve({ keypoints: [], descriptors: [], width: 640, height: 480, aspect: 1.33 });
      }
    };

    if (img.complete && img.naturalWidth > 0) {
      process();
    } else {
      img.onload = process;
      img.onerror = () => resolve({ keypoints: [], descriptors: [], width: 640, height: 480, aspect: 1.33 });
    }
  });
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

/**
 * Matches descriptors between two photos using Lowe's ratio test + mutual consistency,
 * returning calibrated normalized ray coordinates ready for Homography / Essential RANSAC.
 */
function matchDescriptorsMutual(
  kpA: Keypoint[],
  descA: Float32Array[],
  aspectA: number,
  fovA: number,
  kpB: Keypoint[],
  descB: Float32Array[],
  aspectB: number,
  fovB: number
): CalibratedMatch[] {
  const dim = 64;
  const limitA = Math.min(kpA.length, descA.length);
  const limitB = Math.min(kpB.length, descB.length);
  if (limitA < 6 || limitB < 6) return [];

  const bestIn = (da: Float32Array, targets: Float32Array[], limit: number) => {
    let bestDist = Infinity;
    let secondDist = Infinity;
    let bestIdx = -1;
    for (let b = 0; b < limit; b++) {
      const db = targets[b];
      if (!db || db.length !== dim) continue;
      let dist = 0;
      for (let k = 0; k < dim; k++) {
        const d = da[k] - db[k];
        dist += d * d;
      }
      if (dist < bestDist) {
        secondDist = bestDist;
        bestDist = dist;
        bestIdx = b;
      } else if (dist < secondDist) {
        secondDist = dist;
      }
    }
    return { bestIdx, bestDist, secondDist };
  };

  // Mutual consistency check
  const reverseBest = new Int32Array(limitB).fill(-1);
  for (let b = 0; b < limitB; b++) {
    const db = descB[b];
    if (!db || db.length !== dim) continue;
    const res = bestIn(db, descA, limitA);
    if (res.bestDist < 0.72) reverseBest[b] = res.bestIdx;
  }

  const ratioSq = 0.78 * 0.78;
  const matches: CalibratedMatch[] = [];
  for (let a = 0; a < limitA; a++) {
    const da = descA[a];
    if (!da || da.length !== dim) continue;
    const { bestIdx, bestDist, secondDist } = bestIn(da, descB, limitB);

    if (
      bestIdx >= 0 &&
      bestDist < 0.68 &&
      bestDist < secondDist * ratioSq &&
      reverseBest[bestIdx] === a
    ) {
      const pA = kpA[a];
      const pB = kpB[bestIdx];
      const [xA, yA] = uvToCamXY(pA.x, pA.y, fovA, aspectA);
      const [xB, yB] = uvToCamXY(pB.x, pB.y, fovB, aspectB);
      matches.push({
        idxA: a,
        idxB: bestIdx,
        uA: pA.x,
        vA: pA.y,
        uB: pB.x,
        vB: pB.y,
        xA,
        yA,
        xB,
        yB,
      });
    }
  }

  return matches;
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

/**
 * Matches all pairs locally using rotation-invariant SIFT-like descriptors + Homography/Essential RANSAC.
 */
function matchAllPairsLocally(
  photos: SynthPhoto[],
  descriptorsList: Float32Array[][],
  mode: CaptureMode
): { verifiedPairs: VerifiedPair[]; tracks: MultiViewTrack[] } {
  const n = photos.length;
  const verifiedPairs: VerifiedPair[] = [];
  const preferHomography = mode === 'panorama' || mode === 'wall';

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const raw = matchDescriptorsMutual(
        photos[i].keypoints,
        descriptorsList[i],
        photos[i].pose.aspect || 1.33,
        photos[i].pose.fov || 50,
        photos[j].keypoints,
        descriptorsList[j],
        photos[j].pose.aspect || 1.33,
        photos[j].pose.fov || 50
      );
      if (raw.length < 8) continue;

      const avgFov = ((photos[i].pose.fov || 50) + (photos[j].pose.fov || 50)) * 0.5;
      const avgAsp = ((photos[i].pose.aspect || 1.33) + (photos[j].pose.aspect || 1.33)) * 0.5;
      const verified = verifyPairGeometry(i, j, raw, avgFov, avgAsp, 8, preferHomography);
      if (verified) {
        verifiedPairs.push(verified);
      }
    }
  }

  const tracks = buildTracksFromVerifiedPairs(photos, verifiedPairs);
  return { verifiedPairs, tracks };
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
      fov: np.fovDeg || photo.pose.fov || 50,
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
      const avgFov = (pI.pose.fov + pJ.pose.fov) * 0.5;
      const avgAsp = (pI.pose.aspect + pJ.pose.aspect) * 0.5;
      const verified = verifyPairGeometry(
        i,
        j,
        calMatches,
        avgFov,
        avgAsp,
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

/**
 * Builds a complete SynthDataset from uploaded files using REAL Structure-from-Motion:
 * - Rotation-aligned SIFT-like feature extraction & mutual Lowe-ratio matching
 * - Homography & Essential Matrix RANSAC verification (rejects unrelated images!)
 * - Pure-rotation spherical BA for panoramas (zero forced camera separation!)
 * - Incremental 3D SfM + sparse Schur-complement Levenberg-Marquardt Bundle Adjustment
 * - Per-photo dominant 3D scene-plane fitting for exact wall projection
 */
export async function createSynthFromUploads(
  files: File[],
  title: string,
  mode: CaptureMode,
  onProgress?: (step: 'detecting' | 'matching' | 'triangulating', percent: number, message: string) => void,
  engine: MatcherEngine = 'local'
): Promise<SynthDataset> {
  const photos: SynthPhoto[] = [];
  const descriptorsList: Float32Array[][] = [];
  const poses = computeCameraPoses(files.length, mode);

  onProgress?.('detecting', 8, 'Extracting rotation-invariant SIFT-like features...');

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const url = URL.createObjectURL(file);
    const { keypoints, descriptors, aspect } = await extractImageFeatures(url, 320);

    const percent = 8 + Math.floor(((i + 1) / files.length) * 28);
    onProgress?.(
      'detecting',
      percent,
      `Extracted ${keypoints.length} features from ${i + 1}/${files.length} images`
    );

    const pose = { ...poses[i], aspect };
    photos.push({
      id: `photo-${Date.now()}-${i}`,
      index: i,
      url,
      thumbnailUrl: url,
      title: file.name.replace(/\.[^/.]+$/, ''),
      captureTime: new Date(file.lastModified).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      pose,
      keypoints,
      neighbors: [],
      overlaps: [],
    });
    descriptorsList.push(descriptors);
  }

  onProgress?.('matching', 42, 'Matching features & verifying geometry (Homography / Essential RANSAC)...');
  await new Promise((r) => setTimeout(r, 15));

  const localRes = matchAllPairsLocally(photos, descriptorsList, mode);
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
        ? `Reconstructed ${sfm.registeredCount}/${photos.length} cameras with ${sfm.triangulatedCount} triangulated 3D points (RMS ${formatReprojError(sfm.reprojectionErrorPx)}).`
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
  const descriptorsList: Float32Array[][] = [];
  for (const p of clonedPhotos) {
    const feat = await extractImageFeatures(p.url, 320);
    if (feat.keypoints.length > 0) p.keypoints = feat.keypoints;
    p.pose.aspect = feat.aspect;
    descriptorsList.push(feat.descriptors);
  }

  const localRes = matchAllPairsLocally(clonedPhotos, descriptorsList, dataset.captureMode);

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
