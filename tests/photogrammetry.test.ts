import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isUncropped, readExifCameraInfo, verticalFovFromFocal35 } from '../src/utils/exif';
import { alignPhotosToScan, cameraToScene, parsePly, pointToScene, sceneTransformFor } from '../src/utils/lidarScan';
import {
  buildTracksFromVerifiedPairs,
  CalibratedMatch,
  CamExtrinsics,
  extrinsicsToPose,
  mat3Mul,
  mat3T,
  mat3Vec,
  pairFocalPx,
  projectWorldPoint,
  reconstructSfMScene,
  rodriguesToMat3,
  rotationAngleDeg,
  solvePnPRansac,
  uvToCamXY,
  Vec3,
  vecDot,
  vecNorm,
  vecNormalize,
  vecSub,
  verifyPairGeometry,
} from '../src/utils/sfmEngine';
import { extractSift, matchSift } from '../src/utils/sift';
import { CaptureMode, SynthPhoto } from '../src/types/synth';

function random(seed: number) {
  let s = seed;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function camera(C: Vec3, turn: Vec3 = [0, 0, 0]): CamExtrinsics {
  return { R: rodriguesToMat3(turn), C, fovDeg: 60, aspect: 4 / 3, registered: true };
}

/** Observes 3D points with half a pixel of noise, and matches every pair of cameras. */
function simulate(points: Vec3[], cams: CamExtrinsics[], mode: CaptureMode = 'freeform') {
  const rnd = random(3);
  const noise = () => (rnd() - 0.5) / 1200;
  const photos = cams.map((c, index) => {
    const pose = { ...extrinsicsToPose(camera([0, 0, 0])), fov: c.fovDeg, aspect: c.aspect };
    return { id: `p${index}`, index, pose, keypoints: [], neighbors: [] } as unknown as SynthPhoto;
  });
  const seen = cams.map((c) =>
    points.map((X) => {
      const p = projectWorldPoint(c, X);
      return p && p.u > 0 && p.u < 1 && p.v > 0 && p.v < 1 ? { u: p.u + noise(), v: p.v + noise() } : null;
    })
  );
  const pairs = [];
  for (let i = 0; i < cams.length; i++) {
    for (let j = i + 1; j < cams.length; j++) {
      const matches: CalibratedMatch[] = [];
      points.forEach((_, k) => {
        const a = seen[i][k];
        const b = seen[j][k];
        if (!a || !b) return;
        const [xA, yA] = uvToCamXY(a.u, a.v, cams[i].fovDeg, cams[i].aspect);
        const [xB, yB] = uvToCamXY(b.u, b.v, cams[j].fovDeg, cams[j].aspect);
        matches.push({ idxA: k, idxB: k, uA: a.u, vA: a.v, uB: b.u, vB: b.v, xA, yA, xB, yB });
      });
      const pair = verifyPairGeometry(i, j, matches, pairFocalPx(photos[i].pose, photos[j].pose), 6);
      if (pair) pairs.push(pair);
    }
  }
  const tracks = buildTracksFromVerifiedPairs(photos, pairs);
  return { pairs, result: reconstructSfMScene(photos, pairs, tracks, mode) };
}

function assertRelativeRotations(cams: CamExtrinsics[], poses: SynthPhoto['pose'][], maxDeg: number) {
  const rows = (pose: SynthPhoto['pose']): CamExtrinsics['R'] => {
    const f = vecNormalize(vecSub(pose.target, pose.position));
    const u = pose.up!;
    const r: Vec3 = [f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]];
    return [...r, -u[0], -u[1], -u[2], ...f] as CamExtrinsics['R'];
  };
  for (let i = 1; i < cams.length; i++) {
    const truth = mat3Mul(cams[i].R, mat3T(cams[0].R));
    const found = mat3Mul(rows(poses[i]), mat3T(rows(poses[0])));
    assert.ok(rotationAngleDeg(truth, found) < maxDeg, `photo ${i}: ${rotationAngleDeg(truth, found)} degrees off`);
  }
}

const wall = (depth: (x: number, y: number) => number, count = 500): Vec3[] => {
  const rnd = random(9);
  return Array.from({ length: count }, () => {
    const x = rnd() * 12 - 6;
    const y = rnd() * 6 - 3;
    return [x, y, depth(x, y)];
  });
};
const alongWall = [-2, -1, 0, 1, 2].map((x, k) => camera([x, 0.1 * (k % 2), -5], [0.03 * (k % 2), 0.09 * x, 0]));

test('a flat facade photographed from several places is not a panorama', () => {
  const { pairs, result } = simulate(wall(() => 0), alongWall);
  assert.ok(pairs.every((p) => p.model === 'translation'));
  assert.equal(result.isPanorama, false);
  assert.equal(result.registeredCount, 5);
  assert.ok(result.reprojectionErrorPx! < 1);
  assertRelativeRotations(alongWall, result.poses, 0.5);
});

test('a facade with relief is reconstructed', () => {
  const { result } = simulate(wall((x, y) => (Math.sin(x * 2) + Math.cos(y * 3)) * 0.4), alongWall);
  assert.equal(result.registeredCount, 5);
  assert.ok(result.reprojectionErrorPx! < 1);
  assertRelativeRotations(alongWall, result.poses, 0.5);
});

test('photos taken by turning on the spot are recognised as a panorama', () => {
  const cams = [-0.5, -0.25, 0, 0.25, 0.5].map((a) => camera([0, 0, -5], [0, a, 0]));
  const { result } = simulate(wall((x) => Math.sin(x)), cams);
  assert.equal(result.isPanorama, true);
  assert.equal(result.registeredCount, 5);
  assertRelativeRotations(cams, result.poses, 0.3);
});

test('random matches are rejected', () => {
  const rnd = random(5);
  const matches = Array.from({ length: 60 }, (_, k) => {
    const [uA, vA, uB, vB] = [rnd(), rnd(), rnd(), rnd()];
    const [xA, yA] = uvToCamXY(uA, vA, 60, 4 / 3);
    const [xB, yB] = uvToCamXY(uB, vB, 60, 4 / 3);
    return { idxA: k, idxB: k, uA, vA, uB, vB, xA, yA, xB, yB };
  });
  assert.equal(verifyPairGeometry(0, 1, matches, 1000, 12), null);
});

test('camera pose is found from coplanar points with 50% outliers', () => {
  const truth = camera([1, 0.5, -4], [0.1, -0.2, 0.05]);
  const rnd = random(8);
  const corrs = wall(() => 0, 400).flatMap((X, k) => {
    const p = projectWorldPoint(truth, X);
    if (!p || p.u < 0 || p.u > 1 || p.v < 0 || p.v > 1) return [];
    return [k % 2 ? { X, u: rnd(), v: rnd() } : { X, u: p.u, v: p.v }];
  });
  const solved = solvePnPRansac(corrs, 60, 4 / 3)!;
  assert.ok(vecNorm(vecSub(solved.ext.C, truth.C)) < 0.01);
  assert.ok(rotationAngleDeg(solved.ext.R, truth.R) < 0.1);
});

/** Irregular painted pattern, sampled anywhere on a wall in metres. */
function paint(seed: number) {
  const rnd = random(seed);
  const spots = Array.from({ length: 1500 }, () => ({
    x: rnd() * 8, y: rnd() * 5, rx: 0.04 + rnd() * 0.16, ry: 0.04 + rnd() * 0.16, value: 0.1 + rnd() * 0.8,
  }));
  const cell = 0.5;
  const grid = new Map<number, typeof spots>();
  for (const s of spots) {
    for (let gx = Math.floor((s.x - s.rx) / cell); gx <= Math.floor((s.x + s.rx) / cell); gx++) {
      for (let gy = Math.floor((s.y - s.ry) / cell); gy <= Math.floor((s.y + s.ry) / cell); gy++) {
        const key = gx * 1000 + gy;
        if (!grid.has(key)) grid.set(key, []);
        grid.get(key)!.push(s);
      }
    }
  }
  return (x: number, y: number) => {
    let value = 0.5;
    for (const s of grid.get(Math.floor(x / cell) * 1000 + Math.floor(y / cell)) ?? []) {
      if (((x - s.x) / s.rx) ** 2 + ((y - s.y) / s.ry) ** 2 < 1) value = s.value;
    }
    return value;
  };
}

/** Photo of the painted wall, which stands in the plane y = 0 with z up. */
function photograph(ext: CamExtrinsics, color: (x: number, y: number) => number, width: number) {
  const height = Math.round(width / ext.aspect);
  const gray = new Float32Array(width * height);
  const Rt = mat3T(ext.R);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [cx, cy] = uvToCamXY((x + 0.5) / width, (y + 0.5) / height, ext.fovDeg, ext.aspect);
      const ray = mat3Vec(Rt, [cx, cy, 1]);
      const t = -ext.C[1] / ray[1];
      const X = ext.C[0] + ray[0] * t;
      const Z = ext.C[2] + ray[2] * t;
      gray[y * width + x] = X >= 0 && X < 8 && Z >= 0 && Z < 5 ? color(X, Z) : 0.5;
    }
  }
  const sift = extractSift(gray, width, height, 1500);
  const keypoints = Array.from({ length: sift.count }, (_, k) => ({
    x: (sift.x[k] + 0.5) / width,
    y: (sift.y[k] + 0.5) / height,
    color: [0, 0, 0] as [number, number, number],
  }));
  return { fovDeg: ext.fovDeg, aspect: ext.aspect, keypoints, descriptors: sift.descriptors };
}

/** Camera facing the wall (looking along +y, z up), then turned. */
function facingWall(C: Vec3, turn: Vec3): CamExtrinsics {
  return { ...camera(C), R: mat3Mul(rodriguesToMat3(turn), [1, 0, 0, 0, 0, -1, 0, 1, 0]) };
}

function paintedWallPly(color: (x: number, y: number) => number): ArrayBuffer {
  const step = 0.0125;
  const nx = Math.round(8 / step);
  const nz = Math.round(5 / step);
  const header = new TextEncoder().encode(
    `ply\nformat binary_little_endian 1.0\nelement vertex ${nx * nz}\nproperty float x\nproperty float y\nproperty float z\n` +
      'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
  );
  const buffer = new ArrayBuffer(header.length + nx * nz * 15);
  new Uint8Array(buffer).set(header);
  const view = new DataView(buffer);
  const rnd = random(2);
  let at = header.length;
  for (let i = 0; i < nx; i++) {
    for (let k = 0; k < nz; k++, at += 15) {
      view.setFloat32(at, i * step, true);
      view.setFloat32(at + 4, (rnd() - 0.5) * 0.01, true);
      view.setFloat32(at + 8, k * step, true);
      for (let c = 0; c < 3; c++) view.setUint8(at + 12 + c, Math.round(color(i * step, k * step) * 255));
    }
  }
  return buffer;
}

test('SIFT matches survive rotation and a change of distance', () => {
  const color = paint(1);
  const a = facingWall([4, -4, 2.5], [0, 0, 0]);
  const b = facingWall([4.5, -2.6, 2.4], [0.05, 0.1, 0.6]);
  const pa = photograph(a, color, 700);
  const pb = photograph(b, color, 700);
  const matches = matchSift(pa.descriptors, pb.descriptors);
  const good = matches.filter((m) => {
    const [x, y] = uvToCamXY(pa.keypoints[m.a].x, pa.keypoints[m.a].y, a.fovDeg, a.aspect);
    const ray = mat3Vec(mat3T(a.R), [x, y, 1]);
    const t = -a.C[1] / ray[1];
    const p = projectWorldPoint(b, [a.C[0] + ray[0] * t, 0, a.C[2] + ray[2] * t])!;
    return Math.hypot(p.u - pb.keypoints[m.b].x, p.v - pb.keypoints[m.b].y) < 0.005;
  });
  assert.ok(good.length > 100, `${good.length} good matches`);
  assert.ok(good.length > matches.length * 0.9);
});

test('photos are placed on a LiDAR scan in metres, and foreign photos are refused', async () => {
  const color = paint(1);
  const scan = parsePly(paintedWallPly(color));
  const truth = [facingWall([3, -3.2, 1.6], [0.1, 0.05, 0]), facingWall([5, -3.5, 1.5], [0, -0.2, 0.03])];
  const photos = [...truth.map((c) => photograph(c, color, 800)), photograph(truth[0], paint(77), 800)];
  const placed = await alignPhotosToScan(scan, photos, []);

  truth.forEach((c, i) => {
    assert.ok(placed[i], `photo ${i} is placed`);
    assert.ok(vecNorm(vecSub(placed[i]!.ext.C, c.C)) < 0.03, `position error ${vecNorm(vecSub(placed[i]!.ext.C, c.C))} m`);
    assert.ok(rotationAngleDeg(placed[i]!.ext.R, c.R) < 0.4);
    assert.ok(placed[i]!.controlErrorM < 0.01);
  });
  assert.equal(placed[2], null);

  // The Z-up scan ends up upright in the Y-up viewer, and projections are unchanged
  const transform = sceneTransformFor(scan, [placed[0]!.ext]);
  const top = pointToScene(transform, [4, 0, 5]);
  const bottom = pointToScene(transform, [4, 0, 0]);
  assert.ok(Math.abs(top[1] - bottom[1] - 5) < 1e-6);
  const moved = projectWorldPoint(cameraToScene(transform, truth[0]), top)!;
  assert.ok(Math.abs(moved.u - projectWorldPoint(truth[0], [4, 0, 5])!.u) < 1e-6);
  assert.ok(vecDot(transform.rotation.slice(3, 6) as Vec3, [0, 0, 1]) > 0.999);
});

test('PLY files without colours, or damaged, are refused with a clear message', () => {
  const bytes = (text: string) => new TextEncoder().encode(text).buffer as ArrayBuffer;
  assert.throws(() => parsePly(bytes('hello')), /not a valid PLY/);
  const noColor = 'ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n';
  assert.throws(() => parsePly(bytes(noColor)), /no colours/);
  assert.throws(() => parsePly(paintedWallPly(() => 0.5).slice(0, 5000)), /truncated/);
});

test('field of view comes from the EXIF focal length', () => {
  // Minimal JPEG: SOI, APP1 with one IFD0 pointer and an EXIF IFD holding the 35 mm focal length
  const v = new DataView(new ArrayBuffer(80));
  v.setUint16(0, 0xffd8);
  v.setUint16(2, 0xffe1);
  v.setUint16(4, 70);
  v.setUint32(6, 0x45786966);
  const tiff = 12;
  v.setUint16(tiff, 0x4d4d);
  v.setUint16(tiff + 2, 42);
  v.setUint32(tiff + 4, 8);
  v.setUint16(tiff + 8, 1);
  v.setUint16(tiff + 10, 0x8769);
  v.setUint16(tiff + 12, 4);
  v.setUint32(tiff + 14, 1);
  v.setUint32(tiff + 18, 26);
  v.setUint16(tiff + 26, 1);
  v.setUint16(tiff + 28, 0xa405);
  v.setUint16(tiff + 30, 3);
  v.setUint32(tiff + 32, 1);
  v.setUint16(tiff + 36, 14);
  assert.equal(readExifCameraInfo(v.buffer)?.focal35mm, 14);
  assert.equal(readExifCameraInfo(new ArrayBuffer(0)), null);

  // iPad Pro ultra-wide camera
  assert.ok(Math.abs(verticalFovFromFocal35(14, 4 / 3) - 85.7) < 0.1);
  assert.ok(Math.abs(verticalFovFromFocal35(14, 3 / 4) - 102.1) < 0.1);
  const info = { focal35mm: 14, pixelWidth: 4032, pixelHeight: 3024 };
  assert.ok(isUncropped(info, 3 / 4));
  assert.ok(!isUncropped(info, 1));
});
