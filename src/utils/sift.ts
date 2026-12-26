/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * SIFT keypoints and descriptors (Lowe 2004) with RootSIFT normalisation, without any DOM dependency.
 * Unlike fixed-scale corners, these match across the zoom, rotation and perspective changes that
 * separate two photos of a building, or a photo and a LiDAR scan.
 */

const DESCRIPTOR_SIZE = 128;
const SCALES_PER_OCTAVE = 3;
const BASE_SIGMA = 1.6;
const CAMERA_BLUR = 0.5;
const CONTRAST_THRESHOLD = 0.015 / SCALES_PER_OCTAVE;
const EDGE_RATIO = 10;
const BORDER = 5;
const ORIENTATION_BINS = 36;

export interface SiftFeatures {
  count: number;
  /** Pixel coordinates in the input image (pixel centres at integer positions) */
  x: Float32Array;
  y: Float32Array;
  /** Blur scale of each keypoint, in input pixels */
  sigma: Float32Array;
  /** count x 128 unit-length descriptors */
  descriptors: Float32Array;
}

interface Layer {
  data: Float32Array;
  w: number;
  h: number;
}

function blur(src: Layer, sigma: number): Layer {
  const { data, w, h } = src;
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float32Array(radius + 1);
  let sum = 0;
  for (let i = 0; i <= radius; i++) {
    kernel[i] = Math.exp(-(i * i) / (2 * sigma * sigma));
    sum += i === 0 ? kernel[i] : 2 * kernel[i];
  }
  for (let i = 0; i <= radius; i++) kernel[i] /= sum;

  const tmp = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = data[row + x] * kernel[0];
      if (x >= radius && x < w - radius) {
        for (let k = 1; k <= radius; k++) acc += (data[row + x - k] + data[row + x + k]) * kernel[k];
      } else {
        for (let k = 1; k <= radius; k++) {
          acc += (data[row + Math.max(0, x - k)] + data[row + Math.min(w - 1, x + k)]) * kernel[k];
        }
      }
      tmp[row + x] = acc;
    }
  }

  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) out[row + x] = tmp[row + x] * kernel[0];
    for (let k = 1; k <= radius; k++) {
      const above = Math.max(0, y - k) * w;
      const below = Math.min(h - 1, y + k) * w;
      const weight = kernel[k];
      for (let x = 0; x < w; x++) out[row + x] += (tmp[above + x] + tmp[below + x]) * weight;
    }
  }
  return { data: out, w, h };
}

function halve(src: Layer): Layer {
  const w = src.w >> 1;
  const h = src.h >> 1;
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) data[y * w + x] = src.data[y * 2 * src.w + x * 2];
  }
  return { data, w, h };
}

interface Extremum {
  octave: number;
  layer: number;
  /** Position in octave pixels */
  x: number;
  y: number;
  /** Scale in octave pixels */
  sigma: number;
  response: number;
}

/** Refines a scale-space extremum to sub-pixel accuracy, and rejects weak or edge-like ones. */
function refineExtremum(dog: Layer[], octave: number, layer: number, px: number, py: number): Extremum | null {
  const { w, h } = dog[0];
  let x = px;
  let y = py;
  let s = layer;

  for (let iter = 0; iter < 5; iter++) {
    const prev = dog[s - 1].data;
    const cur = dog[s].data;
    const next = dog[s + 1].data;
    const i = y * w + x;
    const v2 = 2 * cur[i];
    const dx = (cur[i + 1] - cur[i - 1]) / 2;
    const dy = (cur[i + w] - cur[i - w]) / 2;
    const ds = (next[i] - prev[i]) / 2;
    const dxx = cur[i + 1] + cur[i - 1] - v2;
    const dyy = cur[i + w] + cur[i - w] - v2;
    const dss = next[i] + prev[i] - v2;
    const dxy = (cur[i + w + 1] - cur[i + w - 1] - cur[i - w + 1] + cur[i - w - 1]) / 4;
    const dxs = (next[i + 1] - next[i - 1] - prev[i + 1] + prev[i - 1]) / 4;
    const dys = (next[i + w] - next[i - w] - prev[i + w] + prev[i - w]) / 4;

    // Solve the 3x3 system H * offset = -gradient
    const c00 = dyy * dss - dys * dys;
    const c01 = dxs * dys - dxy * dss;
    const c02 = dxy * dys - dxs * dyy;
    const det = dxx * c00 + dxy * c01 + dxs * c02;
    if (Math.abs(det) < 1e-20) return null;
    const c11 = dxx * dss - dxs * dxs;
    const c12 = dxy * dxs - dxx * dys;
    const c22 = dxx * dyy - dxy * dxy;
    const ox = -(c00 * dx + c01 * dy + c02 * ds) / det;
    const oy = -(c01 * dx + c11 * dy + c12 * ds) / det;
    const os = -(c02 * dx + c12 * dy + c22 * ds) / det;

    if (Math.abs(ox) < 0.5 && Math.abs(oy) < 0.5 && Math.abs(os) < 0.5) {
      const response = Math.abs(cur[i] + (dx * ox + dy * oy + ds * os) / 2);
      if (response < CONTRAST_THRESHOLD) return null;
      const trace = dxx + dyy;
      const det2 = dxx * dyy - dxy * dxy;
      if (det2 <= 0 || (trace * trace) / det2 >= ((EDGE_RATIO + 1) * (EDGE_RATIO + 1)) / EDGE_RATIO) return null;
      return {
        octave,
        layer: s,
        x: x + ox,
        y: y + oy,
        sigma: BASE_SIGMA * Math.pow(2, (s + os) / SCALES_PER_OCTAVE),
        response,
      };
    }
    if (!(Math.abs(ox) < 100 && Math.abs(oy) < 100 && Math.abs(os) < 100)) return null;
    x += Math.round(ox);
    y += Math.round(oy);
    s += Math.round(os);
    if (s < 1 || s > SCALES_PER_OCTAVE || x < BORDER || y < BORDER || x >= w - BORDER || y >= h - BORDER) return null;
  }
  return null;
}

function findExtrema(dog: Layer[], octave: number, out: Extremum[]) {
  const { w, h } = dog[0];
  const threshold = CONTRAST_THRESHOLD * 0.5;
  for (let s = 1; s <= SCALES_PER_OCTAVE; s++) {
    const cur = dog[s].data;
    const stack = [cur, dog[s - 1].data, dog[s + 1].data];
    for (let y = BORDER; y < h - BORDER; y++) {
      for (let x = BORDER; x < w - BORDER; x++) {
        const i = y * w + x;
        const v = cur[i];
        if (Math.abs(v) < threshold) continue;
        const sign = v > 0 ? 1 : -1;
        const a = v * sign;
        let isExtremum = true;
        for (let l = 0; l < 3 && isExtremum; l++) {
          const d = stack[l];
          for (let dy = -w; dy <= w && isExtremum; dy += w) {
            for (let dx = -1; dx <= 1; dx++) {
              if (l === 0 && dy === 0 && dx === 0) continue;
              if (d[i + dy + dx] * sign > a) {
                isExtremum = false;
                break;
              }
            }
          }
        }
        if (!isExtremum) continue;
        const refined = refineExtremum(dog, octave, s, x, y);
        if (refined) out.push(refined);
      }
    }
  }
}

/** Dominant gradient directions around a keypoint (several when they are equally strong). */
function findOrientations(img: Layer, kp: Extremum): number[] {
  const { data, w, h } = img;
  const sigma = 1.5 * kp.sigma;
  const radius = Math.round(3 * sigma);
  const cx = Math.round(kp.x);
  const cy = Math.round(kp.y);
  const raw = new Float32Array(ORIENTATION_BINS);
  for (let dy = -radius; dy <= radius; dy++) {
    const y = cy + dy;
    if (y < 1 || y >= h - 1) continue;
    for (let dx = -radius; dx <= radius; dx++) {
      const x = cx + dx;
      if (x < 1 || x >= w - 1) continue;
      const i = y * w + x;
      const gx = data[i + 1] - data[i - 1];
      const gy = data[i + w] - data[i - w];
      const weight = Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
      const bin = Math.round((Math.atan2(gy, gx) / (2 * Math.PI)) * ORIENTATION_BINS + ORIENTATION_BINS);
      raw[bin % ORIENTATION_BINS] += weight * Math.sqrt(gx * gx + gy * gy);
    }
  }

  const n = ORIENTATION_BINS;
  const hist = new Float32Array(n);
  let max = 0;
  for (let b = 0; b < n; b++) {
    hist[b] =
      (raw[(b + n - 2) % n] + raw[(b + 2) % n]) / 16 +
      (raw[(b + n - 1) % n] + raw[(b + 1) % n]) / 4 +
      (raw[b] * 3) / 8;
    if (hist[b] > max) max = hist[b];
  }

  const angles: number[] = [];
  for (let b = 0; b < n; b++) {
    const left = hist[(b + n - 1) % n];
    const right = hist[(b + 1) % n];
    if (hist[b] > left && hist[b] > right && hist[b] >= 0.8 * max) {
      const peak = b + (0.5 * (left - right)) / (left - 2 * hist[b] + right);
      angles.push((peak / n) * 2 * Math.PI);
    }
  }
  return angles;
}

function describe(img: Layer, kp: Extremum, angle: number, out: Float32Array, base: number) {
  const { data, w, h } = img;
  const cell = 3 * kp.sigma;
  const radius = Math.min(Math.round(cell * Math.SQRT2 * 2.5), Math.max(w, h));
  const cos = Math.cos(angle) / cell;
  const sin = Math.sin(angle) / cell;
  const cx = Math.round(kp.x);
  const cy = Math.round(kp.y);
  // 4 x 4 cells x 8 directions, padded so that interpolation never leaves the array
  const hist = new Float32Array(6 * 6 * 8);

  for (let dy = -radius; dy <= radius; dy++) {
    const y = cy + dy;
    if (y < 1 || y >= h - 1) continue;
    for (let dx = -radius; dx <= radius; dx++) {
      const x = cx + dx;
      if (x < 1 || x >= w - 1) continue;
      const rx = dx * cos + dy * sin;
      const ry = -dx * sin + dy * cos;
      const col = rx + 1.5;
      const row = ry + 1.5;
      if (col <= -1 || col >= 4 || row <= -1 || row >= 4) continue;
      const i = y * w + x;
      const gx = data[i + 1] - data[i - 1];
      const gy = data[i + w] - data[i - w];
      const magnitude = Math.sqrt(gx * gx + gy * gy) * Math.exp(-(rx * rx + ry * ry) / 8);
      let dir = ((Math.atan2(gy, gx) - angle) / (2 * Math.PI)) * 8;
      dir -= Math.floor(dir / 8) * 8;

      const c0 = Math.floor(col);
      const r0 = Math.floor(row);
      const d0 = Math.floor(dir);
      const fc = col - c0;
      const fr = row - r0;
      const fd = dir - d0;
      for (let r = 0; r <= 1; r++) {
        const wr = magnitude * (r ? fr : 1 - fr);
        for (let c = 0; c <= 1; c++) {
          const wc = wr * (c ? fc : 1 - fc);
          const at = ((r0 + 1 + r) * 6 + c0 + 1 + c) * 8;
          hist[at + (d0 & 7)] += wc * (1 - fd);
          hist[at + ((d0 + 1) & 7)] += wc * fd;
        }
      }
    }
  }

  let norm = 0;
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      for (let d = 0; d < 8; d++) {
        const v = hist[((r + 1) * 6 + c + 1) * 8 + d];
        out[base + (r * 4 + c) * 8 + d] = v;
        norm += v * v;
      }
    }
  }
  // Clip dominant gradients, then take the square root (RootSIFT): more robust to lighting changes
  const clip = 0.2 * Math.sqrt(norm);
  let sum = 0;
  for (let k = base; k < base + DESCRIPTOR_SIZE; k++) {
    if (out[k] > clip) out[k] = clip;
    sum += out[k];
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let k = base; k < base + DESCRIPTOR_SIZE; k++) out[k] = Math.sqrt(out[k] * inv);
}

/** Keeps the strongest keypoints while spreading them over the whole image. */
function selectSpread(extrema: Extremum[], width: number, height: number, max: number): Extremum[] {
  extrema.sort((a, b) => b.response - a.response);
  if (extrema.length <= max) return extrema;
  const grid = 8;
  const perCell = Math.ceil(max / (grid * grid));
  const counts = new Int32Array(grid * grid);
  const kept: Extremum[] = [];
  const spare: Extremum[] = [];
  for (const e of extrema) {
    const scale = 1 << e.octave;
    const gx = Math.min(grid - 1, Math.floor(((e.x * scale) / width) * grid));
    const gy = Math.min(grid - 1, Math.floor(((e.y * scale) / height) * grid));
    if (counts[gy * grid + gx]++ < perCell) kept.push(e);
    else spare.push(e);
  }
  return kept.concat(spare.slice(0, Math.max(0, max - kept.length)));
}

/**
 * Detects and describes keypoints in a greyscale image with values in 0..1.
 * `accept` can reject positions, for example the holes of a rendered scan.
 */
export function extractSift(
  gray: Float32Array,
  width: number,
  height: number,
  maxKeypoints: number,
  accept?: (x: number, y: number, sigma: number) => boolean
): SiftFeatures {
  const extrema: Extremum[] = [];
  const pyramid: Layer[][] = [];
  const step = Math.pow(2, 1 / SCALES_PER_OCTAVE);

  let base = blur({ data: gray, w: width, h: height }, Math.sqrt(BASE_SIGMA ** 2 - CAMERA_BLUR ** 2));
  for (let octave = 0; Math.min(base.w, base.h) >= 24; octave++) {
    const gauss: Layer[] = [base];
    for (let s = 1; s < SCALES_PER_OCTAVE + 3; s++) {
      gauss.push(blur(gauss[s - 1], BASE_SIGMA * Math.pow(step, s - 1) * Math.sqrt(step * step - 1)));
    }
    const dog = gauss.slice(1).map((layer, s): Layer => {
      const data = new Float32Array(layer.data.length);
      const lower = gauss[s].data;
      for (let i = 0; i < data.length; i++) data[i] = layer.data[i] - lower[i];
      return { data, w: layer.w, h: layer.h };
    });
    findExtrema(dog, octave, extrema);
    pyramid.push(gauss);
    base = halve(gauss[SCALES_PER_OCTAVE]);
  }

  const accepted = accept
    ? extrema.filter((e) => accept(e.x * (1 << e.octave), e.y * (1 << e.octave), e.sigma * (1 << e.octave)))
    : extrema;
  const oriented: Array<{ kp: Extremum; angle: number }> = [];
  for (const kp of selectSpread(accepted, width, height, maxKeypoints)) {
    for (const angle of findOrientations(pyramid[kp.octave][kp.layer], kp)) oriented.push({ kp, angle });
  }

  const count = oriented.length;
  const features: SiftFeatures = {
    count,
    x: new Float32Array(count),
    y: new Float32Array(count),
    sigma: new Float32Array(count),
    descriptors: new Float32Array(count * DESCRIPTOR_SIZE),
  };
  oriented.forEach(({ kp, angle }, i) => {
    const scale = 1 << kp.octave;
    features.x[i] = kp.x * scale;
    features.y[i] = kp.y * scale;
    features.sigma[i] = kp.sigma * scale;
    describe(pyramid[kp.octave][kp.layer], kp, angle, features.descriptors, i * DESCRIPTOR_SIZE);
  });
  return features;
}

export interface DescriptorMatch {
  a: number;
  b: number;
}

/**
 * Mutual nearest neighbours passing Lowe's ratio test. `sameTarget` tells when two candidates of B
 * are the same physical point, which must not count as an ambiguity.
 */
export function matchSift(
  descA: Float32Array,
  descB: Float32Array,
  ratio = 0.8,
  sameTarget?: (b1: number, b2: number) => boolean
): DescriptorMatch[] {
  const nA = descA.length / DESCRIPTOR_SIZE;
  const nB = descB.length / DESCRIPTOR_SIZE;
  const bestForB = new Int32Array(nB).fill(-1);
  const bestDotForB = new Float32Array(nB).fill(-1);
  const bestForA = new Int32Array(nA).fill(-1);
  const ratioSq = ratio * ratio;

  for (let a = 0; a < nA; a++) {
    const oa = a * DESCRIPTOR_SIZE;
    let best = -1;
    let second = -1;
    let bestIdx = -1;
    for (let b = 0; b < nB; b++) {
      const ob = b * DESCRIPTOR_SIZE;
      let dot = 0;
      for (let k = 0; k < DESCRIPTOR_SIZE; k += 4) {
        dot +=
          descA[oa + k] * descB[ob + k] +
          descA[oa + k + 1] * descB[ob + k + 1] +
          descA[oa + k + 2] * descB[ob + k + 2] +
          descA[oa + k + 3] * descB[ob + k + 3];
      }
      if (dot > best) {
        if (bestIdx < 0 || !sameTarget || !sameTarget(bestIdx, b)) second = best;
        best = dot;
        bestIdx = b;
      } else if (dot > second && !(sameTarget && sameTarget(bestIdx, b))) {
        second = dot;
      }
      if (dot > bestDotForB[b]) {
        bestDotForB[b] = dot;
        bestForB[b] = a;
      }
    }
    // For unit vectors, squared distance = 2 - 2 * dot
    if (bestIdx >= 0 && 1 - best < ratioSq * (1 - second)) bestForA[a] = bestIdx;
  }

  const matches: DescriptorMatch[] = [];
  for (let a = 0; a < nA; a++) {
    if (bestForA[a] >= 0 && bestForB[bestForA[a]] === a) matches.push({ a, b: bestForA[a] });
  }
  return matches;
}
