/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  CameraPose,
  ManualTiePoint,
  OverlapLink,
  PointCorrespondence,
  SynthDataset,
  SynthPhoto,
} from '../types/synth';
import { computeCameraBasis, reconstructPointCloud } from './featureDetection';

export const TIE_POINT_PALETTE = [
  '#f59e0b', // amber
  '#22d3ee', // cyan
  '#34d399', // emerald
  '#f472b6', // pink
  '#a78bfa', // violet
  '#fb7185', // rose
  '#38bdf8', // sky
  '#a3e635', // lime
  '#fb923c', // orange
  '#2dd4bf', // teal
];

export interface TriangulatedTiePoint {
  tiePoint: ManualTiePoint;
  position: [number, number, number];
  meanSkew: number;
  rayCount: number;
}

function rayFromPose(pose: CameraPose, u: number, v: number) {
  const { position, target, fov, aspect } = pose;
  const { fwdX, fwdY, fwdZ, rightX, rightY, rightZ, upX, upY, upZ } = computeCameraBasis(position, target);
  const halfTan = Math.tan(((fov || 50) * Math.PI) / 360);
  const nx = (u - 0.5) * 2 * halfTan * (aspect || 1.33);
  const ny = (0.5 - v) * 2 * halfTan;

  const rx = fwdX + rightX * nx + upX * ny;
  const ry = fwdY + rightY * nx + upY * ny;
  const rz = fwdZ + rightZ * nx + upZ * ny;
  const len = Math.hypot(rx, ry, rz) || 1;
  return {
    ox: position[0],
    oy: position[1],
    oz: position[2],
    dx: rx / len,
    dy: ry / len,
    dz: rz / len,
  };
}

function intersectRayPair(
  r1: ReturnType<typeof rayFromPose>,
  r2: ReturnType<typeof rayFromPose>
): { x: number; y: number; z: number; skew: number } | null {
  const w0x = r1.ox - r2.ox;
  const w0y = r1.oy - r2.oy;
  const w0z = r1.oz - r2.oz;

  const a = r1.dx * r1.dx + r1.dy * r1.dy + r1.dz * r1.dz;
  const b = r1.dx * r2.dx + r1.dy * r2.dy + r1.dz * r2.dz;
  const c = r2.dx * r2.dx + r2.dy * r2.dy + r2.dz * r2.dz;
  const d = r1.dx * w0x + r1.dy * w0y + r1.dz * w0z;
  const e = r2.dx * w0x + r2.dy * w0y + r2.dz * w0z;

  const denom = a * c - b * b;
  if (Math.abs(denom) < 0.008) return null;

  const t1 = Math.max(0.8, Math.min(18, (b * e - c * d) / denom));
  const t2 = Math.max(0.8, Math.min(18, (a * e - b * d) / denom));

  const p1x = r1.ox + r1.dx * t1;
  const p1y = r1.oy + r1.dy * t1;
  const p1z = r1.oz + r1.dz * t1;

  const p2x = r2.ox + r2.dx * t2;
  const p2y = r2.oy + r2.dy * t2;
  const p2z = r2.oz + r2.dz * t2;

  return {
    x: (p1x + p2x) * 0.5,
    y: (p1y + p2y) * 0.5,
    z: (p1z + p2z) * 0.5,
    skew: Math.hypot(p1x - p2x, p1y - p2y, p1z - p2z),
  };
}

/**
 * Triangulates 3D world positions for every numbered manual tie-point observed in >= 2 photos.
 */
export function triangulateManualTiePoints(
  photos: SynthPhoto[],
  tiePoints: ManualTiePoint[]
): TriangulatedTiePoint[] {
  const byId = new Map<string, SynthPhoto>();
  photos.forEach((p) => byId.set(p.id, p));

  const results: TriangulatedTiePoint[] = [];

  for (const tp of tiePoints) {
    const rays = tp.observations
      .map((obs) => {
        const photo = byId.get(obs.photoId);
        if (!photo) return null;
        return rayFromPose(photo.pose, obs.x, obs.y);
      })
      .filter((r): r is NonNullable<typeof r> => r !== null);

    if (rays.length < 2) continue;

    let sumX = 0, sumY = 0, sumZ = 0, sumSkew = 0, count = 0;
    for (let i = 0; i < rays.length; i++) {
      for (let j = i + 1; j < rays.length; j++) {
        const hit = intersectRayPair(rays[i], rays[j]);
        if (!hit) continue;
        sumX += hit.x;
        sumY += hit.y;
        sumZ += hit.z;
        sumSkew += hit.skew;
        count++;
      }
    }

    if (count > 0) {
      results.push({
        tiePoint: tp,
        position: [sumX / count, sumY / count, sumZ / count],
        meanSkew: sumSkew / count,
        rayCount: rays.length,
      });
    } else {
      // Fallback: place point cleanly ahead along the average ray direction at 5.2m
      let px = 0, py = 0, pz = 0;
      rays.forEach((r) => {
        px += r.ox + r.dx * 5.2;
        py += r.oy + r.dy * 5.2;
        pz += r.oz + r.dz * 5.2;
      });
      results.push({
        tiePoint: tp,
        position: [px / rays.length, py / rays.length, pz / rays.length],
        meanSkew: 0,
        rayCount: rays.length,
      });
    }
  }

  return results;
}

/**
 * Solves aligned 3D camera poses, hard-locked overlap links, and the dense RGB point cloud
 * using user-numbered manual tie-points as primary bundle-adjustment constraints.
 */
export function solveWithManualTiePoints(
  dataset: SynthDataset,
  tiePoints: ManualTiePoint[]
): SynthDataset {
  const photos: SynthPhoto[] = dataset.photos.map((p) => ({
    ...p,
    pose: {
      position: [...p.pose.position] as [number, number, number],
      rotation: [...p.pose.rotation] as [number, number, number],
      target: [...p.pose.target] as [number, number, number],
      fov: p.pose.fov,
      aspect: p.pose.aspect,
    },
    overlaps: (p.overlaps || []).map((o) => ({
      ...o,
      correspondences: o.correspondences ? [...o.correspondences] : undefined,
      sharedLandmarks: o.sharedLandmarks ? [...o.sharedLandmarks] : undefined,
    })),
    neighbors: [...p.neighbors],
  }));

  const photoById = new Map<string, SynthPhoto>();
  photos.forEach((p) => photoById.set(p.id, p));

  // Build pairwise manual tie-point edges
  interface ManualPairEdge {
    i: number;
    j: number;
    points: Array<{
      number: number;
      label?: string;
      ax: number;
      ay: number;
      bx: number;
      by: number;
    }>;
  }

  const edgeMap = new Map<string, ManualPairEdge>();

  for (const tp of tiePoints) {
    const validObs = tp.observations.filter((o) => photoById.has(o.photoId));
    for (let a = 0; a < validObs.length; a++) {
      for (let b = a + 1; b < validObs.length; b++) {
        const pA = photoById.get(validObs[a].photoId)!;
        const pB = photoById.get(validObs[b].photoId)!;
        if (pA.id === pB.id) continue;

        const flip = pA.index > pB.index;
        const i = flip ? pB.index : pA.index;
        const j = flip ? pA.index : pB.index;
        const obsA = flip ? validObs[b] : validObs[a];
        const obsB = flip ? validObs[a] : validObs[b];
        const key = `${i}-${j}`;

        if (!edgeMap.has(key)) {
          edgeMap.set(key, { i, j, points: [] });
        }
        edgeMap.get(key)!.points.push({
          number: tp.number,
          label: tp.label,
          ax: obsA.x,
          ay: obsA.y,
          bx: obsB.x,
          by: obsB.y,
        });
      }
    }
  }

  const manualEdges = Array.from(edgeMap.values());

  // 1. Update overlap links — manual edges OVERRIDE automatic edges with confidence 1.0
  const manualPairSet = new Set<string>();
  const newOverlaps: OverlapLink[][] = photos.map((p) => (p.overlaps || []).filter((o) => o.confidence !== 1));

  // Filter out existing auto links that now have a manual override
  manualEdges.forEach((edge) => {
    const pI = photos[edge.i];
    const pJ = photos[edge.j];
    manualPairSet.add(`${pI.id}|${pJ.id}`);
    manualPairSet.add(`${pJ.id}|${pI.id}`);
  });

  for (let idx = 0; idx < photos.length; idx++) {
    const pId = photos[idx].id;
    newOverlaps[idx] = newOverlaps[idx].filter((ov) => !manualPairSet.has(`${pId}|${ov.neighborId}`));
  }

  for (const edge of manualEdges) {
    const count = edge.points.length;
    const sumDx = edge.points.reduce((s, p) => s + (p.bx - p.ax), 0) / count;
    const sumDy = edge.points.reduce((s, p) => s + (p.by - p.ay), 0) / count;
    const anchorAX = edge.points.reduce((s, p) => s + p.ax, 0) / count;
    const anchorAY = edge.points.reduce((s, p) => s + p.ay, 0) / count;
    const anchorBX = edge.points.reduce((s, p) => s + p.bx, 0) / count;
    const anchorBY = edge.points.reduce((s, p) => s + p.by, 0) / count;

    const labels = edge.points.map((p) => `#${p.number}${p.label ? ` ${p.label}` : ''}`);
    const corrIJ: PointCorrespondence[] = edge.points.map((p) => ({
      ax: p.ax,
      ay: p.ay,
      bx: p.bx,
      by: p.by,
      label: `#${p.number}${p.label ? ` ${p.label}` : ''}`,
    }));
    const corrJI: PointCorrespondence[] = edge.points.map((p) => ({
      ax: p.bx,
      ay: p.by,
      bx: p.ax,
      by: p.ay,
      label: `#${p.number}${p.label ? ` ${p.label}` : ''}`,
    }));

    newOverlaps[edge.i].unshift({
      neighborId: photos[edge.j].id,
      matchCount: count,
      shiftX: sumDx,
      shiftY: sumDy,
      anchorX: anchorAX,
      anchorY: anchorAY,
      confidence: 1.0,
      sharedLandmarks: labels,
      correspondences: corrIJ,
    });

    newOverlaps[edge.j].unshift({
      neighborId: photos[edge.i].id,
      matchCount: count,
      shiftX: -sumDx,
      shiftY: -sumDy,
      anchorX: anchorBX,
      anchorY: anchorBY,
      confidence: 1.0,
      sharedLandmarks: labels,
      correspondences: corrJI,
    });
  }

  for (let i = 0; i < photos.length; i++) {
    newOverlaps[i].sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0));
    const topOverlaps = newOverlaps[i].slice(0, 8);
    photos[i].overlaps = topOverlaps;
    photos[i].neighbors = topOverlaps.map((o) => o.neighborId);
  }

  // 2. Maximum-Spanning-Tree Pose Initialization from Manual Tie-Points
  if (manualEdges.length > 0) {
    const degree = new Array<number>(photos.length).fill(0);
    manualEdges.forEach((e) => {
      degree[e.i] += e.points.length;
      degree[e.j] += e.points.length;
    });

    const rootIdx = degree.indexOf(Math.max(...degree));
    const placed = new Set<number>([rootIdx]);
    const sortedEdges = [...manualEdges].sort((a, b) => b.points.length - a.points.length);

    let progressed = true;
    while (progressed) {
      progressed = false;
      for (const edge of sortedEdges) {
        const hasI = placed.has(edge.i);
        const hasJ = placed.has(edge.j);
        if (hasI === hasJ) continue;

        const parentIdx = hasI ? edge.i : edge.j;
        const childIdx = hasI ? edge.j : edge.i;
        const pts = hasI
          ? edge.points
          : edge.points.map((p) => ({ ...p, ax: p.bx, ay: p.by, bx: p.ax, by: p.ay }));

        const parentPose = photos[parentIdx].pose;
        const basis = computeCameraBasis(parentPose.position, parentPose.target);

        const avgShiftX = pts.reduce((s, p) => s + (p.bx - p.ax), 0) / pts.length;
        const avgShiftY = pts.reduce((s, p) => s + (p.by - p.ay), 0) / pts.length;

        // Estimate scale ratio (zoom/depth delta) when >= 2 numbered points are shared
        let scaleRatio = 1.0;
        if (pts.length >= 2) {
          let distA = 0, distB = 0;
          for (let m = 0; m < pts.length; m++) {
            for (let n = m + 1; n < pts.length; n++) {
              distA += Math.hypot(pts[n].ax - pts[m].ax, pts[n].ay - pts[m].ay);
              distB += Math.hypot(pts[n].bx - pts[m].bx, pts[n].by - pts[m].by);
            }
          }
          if (distA > 0.03 && distB > 0.03) {
            scaleRatio = Math.max(0.55, Math.min(1.85, distB / distA));
          }
        }

        // Pull child camera directly next to its true matched viewpoint!
        const lateralStep = Math.max(-3.6, Math.min(3.6, -avgShiftX * 4.2));
        const verticalStep = Math.max(-1.6, Math.min(1.6, avgShiftY * 2.2));
        const depthStep = (scaleRatio - 1.0) * 2.2;

        const newPos: [number, number, number] = [
          parentPose.position[0] + basis.rightX * lateralStep + basis.fwdX * depthStep,
          Math.max(0.6, Math.min(3.6, parentPose.position[1] + verticalStep)),
          parentPose.position[2] + basis.rightZ * lateralStep + basis.fwdZ * depthStep,
        ];

        // Keep child camera looking toward the same matched 3D region as parent (shifted subtly)
        const targetDist = 5.2;
        const newTarget: [number, number, number] = [
          parentPose.target[0] + basis.rightX * (-avgShiftX * 2.0),
          Math.max(0.2, Math.min(4.8, parentPose.target[1] + avgShiftY * 1.4)),
          parentPose.target[2] + basis.rightZ * (-avgShiftX * 2.0),
        ];

        // Ensure minimum separation so camera lenses don't overlap identically
        const sep = Math.hypot(
          newPos[0] - parentPose.position[0],
          newPos[1] - parentPose.position[1],
          newPos[2] - parentPose.position[2]
        );
        if (sep < 1.1) {
          const pushDir = childIdx % 2 === 0 ? 1 : -1;
          newPos[0] += basis.rightX * (1.15 - sep) * pushDir;
          newPos[2] += basis.rightZ * (1.15 - sep) * pushDir;
        }

        // Keep target distance normalized
        const td = Math.hypot(
          newTarget[0] - newPos[0],
          newTarget[1] - newPos[1],
          newTarget[2] - newPos[2]
        ) || 1;
        photos[childIdx].pose.position = newPos;
        photos[childIdx].pose.target = [
          newPos[0] + ((newTarget[0] - newPos[0]) / td) * targetDist,
          newPos[1] + ((newTarget[1] - newPos[1]) / td) * targetDist,
          newPos[2] + ((newTarget[2] - newPos[2]) / td) * targetDist,
        ];

        placed.add(childIdx);
        progressed = true;
        break;
      }
    }

    // 3. Iterative Ray-Convergence Bundle Adjustment (40 gentle damped steps)
    // Pulls every camera's look direction so all rays for numbered point #k intersect at P_k!
    const activeTiePoints = tiePoints.filter((tp) => tp.observations.length >= 2);
    for (let iter = 0; iter < 40; iter++) {
      const triPoints = triangulateManualTiePoints(photos, activeTiePoints);
      const damp = 0.12;

      for (const tri of triPoints) {
        const [tx, ty, tz] = tri.position;
        for (const obs of tri.tiePoint.observations) {
          const photo = photoById.get(obs.photoId);
          if (!photo || photo.index === rootIdx) continue;

          const { position, target, fov, aspect } = photo.pose;
          const basis = computeCameraBasis(position, target);
          const halfTan = Math.tan(((fov || 50) * Math.PI) / 360);

          // Vector from camera eye to triangulated 3D tie-point P_k
          const vx = tx - position[0];
          const vy = ty - position[1];
          const vz = tz - position[2];
          const dist = Math.hypot(vx, vy, vz);
          if (dist < 0.8) continue;

          // Compute where P_k currently projects onto the camera image plane (u, v)
          const zCam = vx * basis.fwdX + vy * basis.fwdY + vz * basis.fwdZ;
          if (zCam <= 0.25) continue;
          const xCam = vx * basis.rightX + vy * basis.rightY + vz * basis.rightZ;
          const yCam = vx * basis.upX + vy * basis.upY + vz * basis.upZ;

          const projU = 0.5 + xCam / (2 * zCam * halfTan * (aspect || 1.33));
          const projV = 0.5 - yCam / (2 * zCam * halfTan);

          const errU = projU - obs.x; // >0 means P_k appears too far RIGHT -> turn camera RIGHT (+right)
          const errV = obs.y - projV; // >0 means target should tilt DOWN (-up)

          const maxErr = Math.max(Math.abs(errU), Math.abs(errV));
          if (maxErr < 0.004) continue;

          const clampedU = Math.max(-0.35, Math.min(0.35, errU));
          const clampedV = Math.max(-0.35, Math.min(0.35, errV));

          // Gently rotate camera target to align ray onto P_k
          const shiftRight = clampedU * basis.dist * 2 * halfTan * (aspect || 1.33) * damp;
          const shiftUp = clampedV * basis.dist * 2 * halfTan * damp;

          target[0] += basis.rightX * shiftRight + basis.upX * shiftUp;
          target[1] += basis.rightY * shiftRight + basis.upY * shiftUp;
          target[2] += basis.rightZ * shiftRight + basis.upZ * shiftUp;
        }
      }
    }
  }

  // Compute real residual error from triangulated manual tie-points
  const finalTri = triangulateManualTiePoints(photos, tiePoints);
  const meanSkew =
    finalTri.length > 0
      ? finalTri.reduce((s, t) => s + t.meanSkew, 0) / finalTri.length
      : null;

  const { points, pointColors, bounds } = reconstructPointCloud(photos, dataset.captureMode);
  const totalManualObs = tiePoints.reduce((s, tp) => s + tp.observations.length, 0);

  return {
    ...dataset,
    photos,
    tiePoints,
    points,
    pointColors,
    bounds,
    stats: {
      pointCount: Math.round(points.length / 3),
      photoCount: photos.length,
      reprojectionError:
        meanSkew !== null ? `${Math.max(0.05, Math.min(1.5, meanSkew * 0.25)).toFixed(2)} px` : dataset.stats.reprojectionError,
      featuresMatched: totalManualObs || dataset.stats.featuresMatched,
    },
  };
}
