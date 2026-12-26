/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * LiDAR scan import (coloured PLY, such as Scaniverse exports) and photo-to-scan registration.
 *
 * 1. The main flat surfaces of the scan are drawn as orthophotos, whose SIFT keypoints have a known
 *    3D position.
 * 2. Each photo is matched against them, and its pose is solved in the metric frame of the scan.
 * 3. The scan is drawn again from that pose, and the photo is matched against this view. This both
 *    refines the pose and rejects false alignments.
 * 4. Photos that show too little of the scan are placed through the photos that overlap them.
 */

import { Keypoint } from '../types/synth';
import {
  CamExtrinsics,
  Mat3,
  mat3T,
  mat3Vec,
  PointObservation3D,
  projectWorldPoint,
  rodriguesToMat3,
  closestSO3,
  mat3Mul,
  solvePnPRansac,
  uvToCamXY,
  Vec3,
  vecAdd,
  vecCross,
  vecDot,
  vecNorm,
  vecNormalize,
  vecScale,
  vecSub,
  VerifiedPair,
} from './sfmEngine';
import { extractSift, matchSift } from './sift';

/** Denser scans are thinned out evenly, to stay fluid on a tablet. */
export const MAX_SCAN_POINTS = 1_000_000;

export interface LidarScan {
  /** x, y, z in metres, in the frame of the file */
  positions: Float32Array;
  /** r, g, b, 0..255 sRGB */
  colors: Uint8Array;
  count: number;
}

// ============================================================================
// PLY parsing
// ============================================================================

const PLY_TYPES: Record<string, { size: number; read: (v: DataView, o: number, le: boolean) => number }> = {
  char: { size: 1, read: (v, o) => v.getInt8(o) },
  uchar: { size: 1, read: (v, o) => v.getUint8(o) },
  short: { size: 2, read: (v, o, le) => v.getInt16(o, le) },
  ushort: { size: 2, read: (v, o, le) => v.getUint16(o, le) },
  int: { size: 4, read: (v, o, le) => v.getInt32(o, le) },
  uint: { size: 4, read: (v, o, le) => v.getUint32(o, le) },
  float: { size: 4, read: (v, o, le) => v.getFloat32(o, le) },
  double: { size: 8, read: (v, o, le) => v.getFloat64(o, le) },
};
const PLY_ALIASES: Record<string, string> = {
  int8: 'char', uint8: 'uchar', int16: 'short', uint16: 'ushort',
  int32: 'int', uint32: 'uint', float32: 'float', float64: 'double',
};

/** Parses a coloured point cloud (or the vertices of a coloured mesh) from a PLY file. */
export function parsePly(buffer: ArrayBuffer): LidarScan {
  const head = new TextDecoder('latin1').decode(new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 65536)));
  const headerMatch = /^ply\r?\n[\s\S]*?end_header\r?\n/.exec(head);
  if (!headerMatch) throw new Error('This file is not a valid PLY scan.');

  let format = '';
  let vertexCount = 0;
  let element = '';
  const properties: Array<{ name: string; type: string; offset: number }> = [];
  let stride = 0;
  for (const line of headerMatch[0].split(/\r?\n/)) {
    const words = line.trim().split(/\s+/);
    if (words[0] === 'format') format = words[1];
    if (words[0] === 'element') {
      if (words[1] !== 'vertex' && properties.length === 0) throw new Error('Unsupported PLY layout: vertices must come first.');
      element = words[1];
      if (element === 'vertex') vertexCount = Number(words[2]);
    }
    if (words[0] === 'property' && element === 'vertex') {
      const type = PLY_ALIASES[words[1]] ?? words[1];
      if (!PLY_TYPES[type]) throw new Error(`Unsupported PLY property type: ${words[1]}.`);
      properties.push({ name: words[2], type, offset: stride });
      stride += PLY_TYPES[type].size;
    }
  }

  const find = (...names: string[]) => properties.findIndex((p) => names.includes(p.name));
  const xyz = [find('x'), find('y'), find('z')];
  const rgb = [find('red', 'r', 'diffuse_red'), find('green', 'g', 'diffuse_green'), find('blue', 'b', 'diffuse_blue')];
  if (xyz.includes(-1)) throw new Error('This PLY file contains no point coordinates.');
  if (rgb.includes(-1)) {
    throw new Error('This PLY scan has no colours. Export it as a coloured point cloud, so that photos can be matched to it.');
  }
  const colorType = properties[rgb[0]].type;
  const colorScale = colorType === 'float' || colorType === 'double' ? 255 : colorType === 'ushort' ? 1 / 257 : 1;

  const count = Math.min(vertexCount, MAX_SCAN_POINTS);
  const positions = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 3);
  let kept = 0;
  const store = (value: (property: number) => number) => {
    const x = value(xyz[0]);
    const y = value(xyz[1]);
    const z = value(xyz[2]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;
    positions.set([x, y, z], kept * 3);
    for (let c = 0; c < 3; c++) colors[kept * 3 + c] = Math.max(0, Math.min(255, Math.round(value(rgb[c]) * colorScale)));
    kept++;
  };

  const start = headerMatch[0].length;
  if (format === 'ascii') {
    const lines = new TextDecoder().decode(new Uint8Array(buffer, start)).split('\n');
    for (let k = 0; k < count; k++) {
      const values = (lines[Math.floor((k * vertexCount) / count)] ?? '').trim().split(/\s+/);
      if (values.length >= properties.length) store((p) => Number(values[p]));
    }
  } else if (format === 'binary_little_endian' || format === 'binary_big_endian') {
    const little = format === 'binary_little_endian';
    const view = new DataView(buffer);
    if (start + vertexCount * stride > buffer.byteLength) throw new Error('This PLY file is truncated.');
    for (let k = 0; k < count; k++) {
      const row = start + Math.floor((k * vertexCount) / count) * stride;
      store((p) => PLY_TYPES[properties[p].type].read(view, row + properties[p].offset, little));
    }
  } else {
    throw new Error('Unsupported PLY format.');
  }
  if (kept < 1000) throw new Error('This PLY scan contains too few points.');
  return { positions: positions.subarray(0, kept * 3), colors: colors.subarray(0, kept * 3), count: kept };
}

// ============================================================================
// Drawing the scan
// ============================================================================

function makeRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Typical distance between neighbouring points, from the occupancy of 5 cm voxels. */
function estimateSpacing(scan: LidarScan): number {
  const cell = 0.05;
  const occupied = new Set<number>();
  for (let i = 0; i < scan.count; i++) {
    const x = Math.floor(scan.positions[i * 3] / cell) + 50000;
    const y = Math.floor(scan.positions[i * 3 + 1] / cell) + 50000;
    const z = Math.floor(scan.positions[i * 3 + 2] / cell) + 50000;
    occupied.add((x * 100003 + y) * 100003 + z);
  }
  return Math.max(0.004, Math.min(0.05, cell / Math.sqrt(scan.count / occupied.size)));
}

interface ScanRaster {
  width: number;
  height: number;
  gray: Float32Array;
  /** Distance along the viewing direction, Infinity where the scan has no point */
  depth: Float32Array;
}

/**
 * Draws the points nearest to the viewer. `project` writes x, y, depth and dot radius of a point into
 * `out`, or returns false when it is out of view.
 */
function rasterizeScan(
  scan: LidarScan,
  width: number,
  height: number,
  project: (x: number, y: number, z: number, out: Float64Array) => boolean
): ScanRaster {
  const gray = new Float32Array(width * height);
  const depth = new Float32Array(width * height).fill(Infinity);
  const out = new Float64Array(4);
  const { positions, colors } = scan;
  for (let i = 0; i < scan.count; i++) {
    const at = i * 3;
    if (!project(positions[at], positions[at + 1], positions[at + 2], out)) continue;
    const d = out[2];
    const r = out[3];
    const x0 = Math.max(0, Math.round(out[0] - r));
    const x1 = Math.min(width - 1, Math.round(out[0] + r));
    const y0 = Math.max(0, Math.round(out[1] - r));
    const y1 = Math.min(height - 1, Math.round(out[1] + r));
    if (x0 > x1 || y0 > y1) continue;
    const value = (0.299 * colors[at] + 0.587 * colors[at + 1] + 0.114 * colors[at + 2]) / 255;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const k = y * width + x;
        if (d < depth[k]) {
          depth[k] = d;
          gray[k] = value;
        }
      }
    }
  }
  closeSmallHoles(gray, depth, width, height);
  return { width, height, gray, depth };
}

/** Fills gaps of a few pixels from their neighbours, and gives larger gaps a neutral value. */
function closeSmallHoles(gray: Float32Array, depth: Float32Array, width: number, height: number) {
  for (let pass = 0; pass < 3; pass++) {
    const fills: Array<[number, number, number]> = [];
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const k = y * width + x;
        if (depth[k] !== Infinity) continue;
        let n = 0;
        let g = 0;
        let d = 0;
        for (let dy = -width; dy <= width; dy += width) {
          for (let dx = -1; dx <= 1; dx++) {
            const m = k + dy + dx;
            if (depth[m] === Infinity) continue;
            n++;
            g += gray[m];
            d += depth[m];
          }
        }
        if (n >= 4) fills.push([k, g / n, d / n]);
      }
    }
    for (const [k, g, d] of fills) {
      gray[k] = g;
      depth[k] = d;
    }
  }
  let sum = 0;
  let n = 0;
  for (let k = 0; k < gray.length; k++) {
    if (depth[k] === Infinity) continue;
    sum += gray[k];
    n++;
  }
  const mean = n > 0 ? sum / n : 0.5;
  for (let k = 0; k < gray.length; k++) if (depth[k] === Infinity) gray[k] = mean;
}

/** Rejects keypoints created by the outline of the holes rather than by the building. */
function awayFromHoles(raster: ScanRaster): (x: number, y: number, sigma: number) => boolean {
  const { width, height, depth } = raster;
  return (x, y, sigma) => {
    const r = Math.max(2, Math.round(sigma * 2));
    for (let a = 0; a < 8; a++) {
      const px = Math.round(x + r * Math.cos((a * Math.PI) / 4));
      const py = Math.round(y + r * Math.sin((a * Math.PI) / 4));
      if (px < 0 || py < 0 || px >= width || py >= height || depth[py * width + px] === Infinity) return false;
    }
    return depth[Math.round(y) * width + Math.round(x)] !== Infinity;
  };
}

// ============================================================================
// Reference keypoints from orthophotos of the main surfaces
// ============================================================================

interface ScanPlane {
  origin: Vec3;
  normal: Vec3;
  /** Axes of the surface, and its extent along them */
  axisU: Vec3;
  axisV: Vec3;
  min: [number, number];
  max: [number, number];
  support: number;
}

function findMainPlanes(scan: LidarScan, maxPlanes = 5): ScanPlane[] {
  const random = makeRandom(7);
  const sampleSize = Math.min(24000, scan.count);
  let sample: Vec3[] = Array.from({ length: sampleSize }, () => {
    const i = Math.floor(random() * scan.count) * 3;
    return [scan.positions[i], scan.positions[i + 1], scan.positions[i + 2]];
  });

  const planes: ScanPlane[] = [];
  while (planes.length < maxPlanes && sample.length > sampleSize * 0.05) {
    let normal: Vec3 | null = null;
    let origin: Vec3 = [0, 0, 0];
    let bestCount = 0;
    const testStride = Math.max(1, Math.floor(sample.length / 3000));
    for (let it = 0; it < 900; it++) {
      const [a, b, c] = [0, 1, 2].map(() => sample[Math.floor(random() * sample.length)]);
      const n = vecCross(vecSub(b, a), vecSub(c, a));
      if (vecNorm(n) < 0.05) continue;
      const unit = vecNormalize(n);
      const offset = vecDot(unit, a);
      let count = 0;
      for (let k = 0; k < sample.length; k += testStride) if (Math.abs(vecDot(unit, sample[k]) - offset) < 0.05) count++;
      if (count > bestCount) {
        bestCount = count;
        normal = unit;
        origin = a;
      }
    }
    if (!normal) break;
    const n: Vec3 = normal;
    const near = sample.filter((p) => Math.abs(vecDot(n, vecSub(p, origin))) < 0.1);
    if (near.length < sampleSize * 0.04) break;
    sample = sample.filter((p) => Math.abs(vecDot(n, vecSub(p, origin))) >= 0.1);

    // First axis along the longest direction of the surface, so that the orthophoto wastes no area
    const helper: Vec3 = Math.abs(n[2]) < 0.8 ? [0, 0, 1] : [1, 0, 0];
    const e1 = vecNormalize(vecCross(helper, n));
    const e2 = vecCross(n, e1);
    let mu = 0, mv = 0;
    const uv = near.map((p) => {
      const q = vecSub(p, origin);
      const c = [vecDot(q, e1), vecDot(q, e2)];
      mu += c[0] / near.length;
      mv += c[1] / near.length;
      return c;
    });
    let suu = 0, svv = 0, suv = 0;
    for (const [u, v] of uv) {
      suu += (u - mu) ** 2;
      svv += (v - mv) ** 2;
      suv += (u - mu) * (v - mv);
    }
    const angle = 0.5 * Math.atan2(2 * suv, suu - svv);
    const axisU = vecAdd(vecScale(e1, Math.cos(angle)), vecScale(e2, Math.sin(angle)));
    const axisV = vecCross(n, axisU);
    const range = (axis: Vec3): [number, number] => {
      const s = near.map((p) => vecDot(vecSub(p, origin), axis)).sort((x, y) => x - y);
      return [s[Math.floor(s.length * 0.005)] - 0.3, s[Math.floor(s.length * 0.995)] + 0.3];
    };
    const [u0, u1] = range(axisU);
    const [v0, v1] = range(axisV);
    planes.push({ origin, normal: n, axisU, axisV, min: [u0, v0], max: [u1, v1], support: near.length / sampleSize });
  }
  return planes;
}

interface ScanReference {
  descriptors: Float32Array;
  points: Vec3[];
}

/** Surfaces standing out of, or set back from, a main plane are drawn on it up to this distance. */
const ORTHO_RELIEF_M = 1.0;
const ORTHO_MAX_PIXELS = 3_000_000;

async function buildScanReference(scan: LidarScan, spacing: number, pause: () => Promise<void>): Promise<ScanReference> {
  const planes = findMainPlanes(scan);
  const totalSupport = planes.reduce((s, p) => s + p.support, 0);
  const parts: Float32Array[] = [];
  const points: Vec3[] = [];

  for (const plane of planes) {
    const sizeU = plane.max[0] - plane.min[0];
    const sizeV = plane.max[1] - plane.min[1];
    const density = Math.min(80, 1.2 / spacing, Math.sqrt(ORTHO_MAX_PIXELS / (sizeU * sizeV)));
    const width = Math.ceil(sizeU * density);
    const height = Math.ceil(sizeV * density);
    if (width < 48 || height < 48) continue;
    const radius = 0.5 * spacing * density;
    const budget = Math.round(400 + (3200 * plane.support) / totalSupport);

    // The file does not tell which side was scanned: draw the surface from both
    for (const side of [1, -1]) {
      const { origin: o, axisU: a, axisV: b, normal: n, min } = plane;
      const raster = rasterizeScan(scan, width, height, (x, y, z, out) => {
        const qx = x - o[0], qy = y - o[1], qz = z - o[2];
        const w = (qx * n[0] + qy * n[1] + qz * n[2]) * side;
        if (w > ORTHO_RELIEF_M || w < -ORTHO_RELIEF_M) return false;
        const u = (qx * a[0] + qy * a[1] + qz * a[2] - min[0]) * density;
        out[0] = side > 0 ? u : width - 1 - u;
        out[1] = (qx * b[0] + qy * b[1] + qz * b[2] - min[1]) * density;
        out[2] = -w;
        out[3] = radius;
        return out[0] > -radius && out[0] < width + radius && out[1] > -radius && out[1] < height + radius;
      });
      const sift = extractSift(raster.gray, width, height, budget, awayFromHoles(raster));
      for (let k = 0; k < sift.count; k++) {
        const d = raster.depth[Math.round(sift.y[k]) * width + Math.round(sift.x[k])];
        const u = (side > 0 ? sift.x[k] : width - 1 - sift.x[k]) / density + min[0];
        const v = sift.y[k] / density + min[1];
        points.push(vecAdd(vecAdd(o, vecScale(a, u)), vecAdd(vecScale(b, v), vecScale(n, -d * side))));
      }
      parts.push(sift.descriptors);
      await pause();
    }
  }

  const descriptors = new Float32Array(points.length * 128);
  let offset = 0;
  for (const part of parts) {
    descriptors.set(part, offset);
    offset += part.length;
  }
  return { descriptors, points };
}

// ============================================================================
// Photo registration
// ============================================================================

export interface PhotoToAlign {
  fovDeg: number;
  aspect: number;
  keypoints: Keypoint[];
  descriptors: Float32Array;
}

export interface AlignedPhoto {
  /** Pose in the frame of the scan */
  ext: CamExtrinsics;
  /** Matched points supporting the pose */
  support: number;
  /** Median error on matched points left out of the pose computation */
  controlErrorPx: number;
  controlErrorM: number;
  /** Points of the scan seen by the photo */
  surface: Array<{ u: number; v: number; pos: Vec3 }>;
}

interface PosedView {
  ext: CamExtrinsics;
  raster: ScanRaster;
}

const VIEW_LONG_SIDE = 1100;
const MIN_FIRST_INLIERS = 10;
const MIN_CONFIRMED_INLIERS = 25;

function renderFromPose(scan: LidarScan, ext: CamExtrinsics, spacing: number): PosedView {
  const width = Math.round(ext.aspect >= 1 ? VIEW_LONG_SIDE : VIEW_LONG_SIDE * ext.aspect);
  const height = Math.round(width / ext.aspect);
  const focal = height / (2 * Math.tan((ext.fovDeg * Math.PI) / 360));
  const { R, C } = ext;
  const raster = rasterizeScan(scan, width, height, (x, y, z, out) => {
    const qx = x - C[0], qy = y - C[1], qz = z - C[2];
    const depth = R[6] * qx + R[7] * qy + R[8] * qz;
    if (depth < 0.2) return false;
    const s = focal / depth;
    out[0] = (R[0] * qx + R[1] * qy + R[2] * qz) * s + (width - 1) / 2;
    out[1] = (R[3] * qx + R[4] * qy + R[5] * qz) * s + (height - 1) / 2;
    out[2] = depth;
    out[3] = Math.min(12, 0.55 * spacing * s);
    return out[0] > -12 && out[0] < width + 12 && out[1] > -12 && out[1] < height + 12;
  });
  return { ext, raster };
}

/** 3D point of the scan behind an image position, unless it falls in a hole or on a depth edge. */
function liftFromView(view: PosedView, u: number, v: number): Vec3 | null {
  const { ext, raster } = view;
  const px = Math.round(u * raster.width - 0.5);
  const py = Math.round(v * raster.height - 0.5);
  if (px < 2 || py < 2 || px >= raster.width - 2 || py >= raster.height - 2) return null;
  const depth = raster.depth[py * raster.width + px];
  for (const [dx, dy] of [[-2, 0], [2, 0], [0, -2], [0, 2]]) {
    // Also false when the neighbour is a hole
    if (!(Math.abs(raster.depth[(py + dy) * raster.width + px + dx] - depth) < 0.03 * depth)) return null;
  }
  const [x, y] = uvToCamXY(u, v, ext.fovDeg, ext.aspect);
  return vecAdd(ext.C, mat3Vec(mat3T(ext.R), [x * depth, y * depth, depth]));
}

/** Matches a photo with the scan drawn from its estimated pose. Returns null if they do not agree. */
function confirmOnScan(
  scan: LidarScan,
  photo: PhotoToAlign,
  initial: CamExtrinsics,
  spacing: number
): { ext: CamExtrinsics; inliers: PointObservation3D[] } | null {
  let ext = initial;
  let inliers: PointObservation3D[] = [];
  for (let round = 0; round < 2; round++) {
    const view = renderFromPose(scan, ext, spacing);
    const { width, height, gray } = view.raster;
    const sift = extractSift(gray, width, height, 2200, awayFromHoles(view.raster));
    const corrs: PointObservation3D[] = [];
    for (const { a, b } of matchSift(photo.descriptors, sift.descriptors)) {
      const X = liftFromView(view, (sift.x[b] + 0.5) / width, (sift.y[b] + 0.5) / height);
      if (X) corrs.push({ X, u: photo.keypoints[a].x, v: photo.keypoints[a].y });
    }
    const solved = solvePnPRansac(corrs, photo.fovDeg, photo.aspect, { threshPx: 6, seed: 11 + round });
    if (!solved || solved.inliers.length < MIN_CONFIRMED_INLIERS) return null;
    ext = solved.ext;
    inliers = solved.inliers;
  }
  return { ext, inliers };
}

const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)];

/** Pose error measured honestly: solve on two thirds of the points, measure on the others. */
function measureControlError(inliers: PointObservation3D[], ext: CamExtrinsics): { px: number; m: number } {
  const control = inliers.filter((_, k) => k % 3 === 0);
  const solved = solvePnPRansac(inliers.filter((_, k) => k % 3 !== 0), ext.fovDeg, ext.aspect, { threshPx: 6 });
  const pose = solved?.ext ?? ext;
  const focal = 1200 / (2 * Math.tan((ext.fovDeg * Math.PI) / 360) * ext.aspect);
  const px: number[] = [];
  const metres: number[] = [];
  for (const c of control) {
    const p = projectWorldPoint(pose, c.X);
    if (!p) continue;
    const e = Math.hypot((p.u - c.u) * 1200, ((p.v - c.v) * 1200) / ext.aspect);
    px.push(e);
    metres.push((e * p.z) / focal);
  }
  return { px: median(px), m: median(metres) };
}

/** Places photos in the frame of a scan. Entries are null for photos that could not be placed. */
export async function alignPhotosToScan(
  scan: LidarScan,
  photos: PhotoToAlign[],
  pairs: VerifiedPair[],
  onProgress?: (message: string) => void
): Promise<Array<AlignedPhoto | null>> {
  const pause = () => new Promise<void>((resolve) => setTimeout(resolve, 0));
  onProgress?.('Drawing the main surfaces of the scan...');
  await pause();
  const spacing = estimateSpacing(scan);
  const reference = await buildScanReference(scan, spacing, pause);

  const solved: Array<{ ext: CamExtrinsics; inliers: PointObservation3D[] } | null> = photos.map(() => null);
  const samePoint = (a: number, b: number) => vecNorm(vecSub(reference.points[a], reference.points[b])) < 0.15;

  for (let i = 0; i < photos.length; i++) {
    onProgress?.(`Looking for photo ${i + 1}/${photos.length} on the scan...`);
    await pause();
    const photo = photos[i];
    const corrs = matchSift(photo.descriptors, reference.descriptors, 0.85, samePoint).map(({ a, b }) => ({
      X: reference.points[b],
      u: photo.keypoints[a].x,
      v: photo.keypoints[a].y,
    }));
    const first = solvePnPRansac(corrs, photo.fovDeg, photo.aspect, { threshPx: 12, maxIters: 6000, seed: 5 });
    if (!first || first.inliers.length < MIN_FIRST_INLIERS) continue;
    solved[i] = confirmOnScan(scan, photo, first.ext, spacing);
  }

  // Extend to the remaining photos through the ones they overlap
  const failedLinks = new Set<VerifiedPair>();
  for (;;) {
    const link = pairs
      .filter((p) => (solved[p.i] === null) !== (solved[p.j] === null) && !failedLinks.has(p))
      .sort((a, b) => b.inliers.length - a.inliers.length)[0];
    if (!link) break;
    const forward = solved[link.i] !== null;
    const known = forward ? link.i : link.j;
    const target = forward ? link.j : link.i;
    onProgress?.(`Placing photo ${target + 1}/${photos.length} through photo ${known + 1}...`);
    await pause();
    const view = renderFromPose(scan, solved[known]!.ext, spacing);
    const corrs: PointObservation3D[] = [];
    for (const m of link.inliers) {
      const X = forward ? liftFromView(view, m.uA, m.vA) : liftFromView(view, m.uB, m.vB);
      if (X) corrs.push(forward ? { X, u: m.uB, v: m.vB } : { X, u: m.uA, v: m.vA });
    }
    const photo = photos[target];
    const first = solvePnPRansac(corrs, photo.fovDeg, photo.aspect, { threshPx: 10 });
    if (first && first.inliers.length >= MIN_FIRST_INLIERS) {
      solved[target] = confirmOnScan(scan, photo, first.ext, spacing);
    }
    if (!solved[target]) failedLinks.add(link);
  }

  return solved.map((s) => {
    if (!s) return null;
    const view = renderFromPose(scan, s.ext, spacing);
    const surface: AlignedPhoto['surface'] = [];
    for (let row = 0; row < 12; row++) {
      for (let col = 0; col < 12; col++) {
        const u = (col + 0.5) / 12;
        const v = (row + 0.5) / 12;
        const pos = liftFromView(view, u, v);
        if (pos) surface.push({ u, v, pos });
      }
    }
    const error = measureControlError(s.inliers, s.ext);
    return { ext: s.ext, support: s.inliers.length, controlErrorPx: error.px, controlErrorM: error.m, surface };
  });
}

// ============================================================================
// Scan frame -> viewer frame (Y up)
// ============================================================================

export interface SceneTransform {
  rotation: Mat3;
  offset: Vec3;
}

/** Turns the scan upright. PLY files do not state their vertical axis: the placed photos reveal it. */
export function sceneTransformFor(scan: LidarScan, cameras: CamExtrinsics[]): SceneTransform {
  const up = cameras.reduce((s, c): Vec3 => vecSub(s, [c.R[3], c.R[4], c.R[5]]), [0, 0, 0] as Vec3);
  const strongest = [0, 1, 2].reduce((a, b) => (Math.abs(up[b]) > Math.abs(up[a]) ? b : a));
  const axis: Vec3 = [0, 0, 0];
  axis[strongest] = Math.sign(up[strongest]) || 1;

  const turn = vecCross(axis, [0, 1, 0]);
  const rotation: Mat3 =
    vecNorm(turn) > 0.5
      ? rodriguesToMat3(vecScale(turn, Math.PI / 2))
      : axis[1] > 0
        ? [1, 0, 0, 0, 1, 0, 0, 0, 1]
        : [1, 0, 0, 0, -1, 0, 0, 0, -1];

  // Ground at height 0, scene centred on the scan
  const stride = Math.max(1, Math.floor(scan.count / 20000));
  const coords: number[][] = [[], [], []];
  for (let i = 0; i < scan.count; i += stride) {
    const p = mat3Vec(rotation, [scan.positions[i * 3], scan.positions[i * 3 + 1], scan.positions[i * 3 + 2]]);
    p.forEach((value, k) => coords[k].push(value));
  }
  coords.forEach((c) => c.sort((a, b) => a - b));
  const at = (k: number, q: number) => coords[k][Math.floor(coords[k].length * q)];
  return { rotation, offset: [-at(0, 0.5), -at(1, 0.01), -at(2, 0.5)] };
}

export function pointToScene({ rotation, offset }: SceneTransform, p: Vec3): Vec3 {
  return vecAdd(mat3Vec(rotation, p), offset);
}

export function cameraToScene(transform: SceneTransform, ext: CamExtrinsics): CamExtrinsics {
  return {
    ...ext,
    R: closestSO3(mat3Mul(ext.R, mat3T(transform.rotation))),
    C: pointToScene(transform, ext.C),
  };
}
