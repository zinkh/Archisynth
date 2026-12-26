/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Manual Tie-Point Triangulation & Full 6-DOF Levenberg-Marquardt Bundle Adjustment Solver.
 * Optimizes camera positions, full SO(3) rotations (including roll), AND 3D landmark positions
 * jointly with exact pixel RMS reprojection error reporting.
 */

import {
  ManualTiePoint,
  OverlapLink,
  PointCorrespondence,
  SynthDataset,
  SynthPhoto,
} from '../types/synth';
import { formatReprojError } from './featureDetection';
import {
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
  reprojErrorPx: number | null;
  rayCount: number;
}

/**
 * Triangulates exact 3D world positions for every numbered manual tie-point observed in >= 2 photos
 * using calibrated DLT triangulation + nonlinear Gauss-Newton refinement.
 */
export function triangulateManualTiePoints(
  photos: SynthPhoto[],
  tiePoints: ManualTiePoint[]
): TriangulatedTiePoint[] {
  const byId = new Map<string, SynthPhoto>();
  photos.forEach((p) => byId.set(p.id, p));

  const results: TriangulatedTiePoint[] = [];

  for (const tp of tiePoints) {
    const validObs = tp.observations
      .map((obs) => {
        const photo = byId.get(obs.photoId);
        if (!photo) return null;
        return { obs, ext: poseToExtrinsics(photo.pose, true) };
      })
      .filter((v): v is NonNullable<typeof v> => v !== null);

    if (validObs.length < 2) continue;

    const dltObs = validObs.map(({ obs, ext }) => {
      const [x, y] = uvToCamXY(obs.x, obs.y, ext.fovDeg, ext.aspect);
      return { R: ext.R, C: ext.C, x, y, weight: 1.0 };
    });

    let X = triangulateDLT(dltObs);
    if (!X) continue;
    X = refinePoint3D(
      X,
      validObs.map(({ obs, ext }) => ({ ext, u: obs.x, v: obs.y, weight: 1.0 })),
      8
    );

    // Check positive depth for at least two observations
    let inFront = 0;
    let sumErr = 0;
    let errCnt = 0;
    for (const { obs, ext } of validObs) {
      const qx = X[0] - ext.C[0], qy = X[1] - ext.C[1], qz = X[2] - ext.C[2];
      const pz = ext.R[6] * qx + ext.R[7] * qy + ext.R[8] * qz;
      if (pz > 0.05) inFront++;
      const err = reprojectionErrorPx(ext, X, obs.x, obs.y);
      if (err !== null) {
        sumErr += err;
        errCnt++;
      }
    }
    if (inFront < 2) continue;

    // Convert pixel RMS into a world-space residual indicator (kept for API compatibility)
    const meanErrPx = errCnt > 0 ? sumErr / errCnt : null;
    results.push({
      tiePoint: tp,
      position: [X[0], X[1], X[2]],
      meanSkew: meanErrPx ?? 0,
      reprojErrorPx: meanErrPx,
      rayCount: validObs.length,
    });
  }

  return results;
}

/**
 * Solves exact 3D camera poses, SO(3) rotations (including roll), 3D landmark positions,
 * and dominant per-photo 3D scene planes using genuine Essential/Homography verification
 * + Global Sparse Schur-Complement Levenberg-Marquardt Bundle Adjustment.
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
      up: p.pose.up ? ([...p.pose.up] as [number, number, number]) : undefined,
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

  // Build exact pairwise matches from manual tie-points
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

  const tracks: MultiViewTrack[] = [];
  let nextTrackId = 0;

  for (const tp of tiePoints) {
    const validObs = tp.observations.filter((o) => photoById.has(o.photoId));
    if (validObs.length < 2) continue;

    // Add manual tie-point as a high-weight multi-view BA track
    const seen = new Set<number>();
    const trackObs: MultiViewTrack['observations'] = [];
    for (const o of validObs) {
      const photo = photoById.get(o.photoId)!;
      if (seen.has(photo.index)) continue;
      seen.add(photo.index);
      trackObs.push({
        photoIdx: photo.index,
        kpIdx: 50000 + tp.number,
        u: o.x,
        v: o.y,
        weight: 4.0, // high priority for user-verified tie-points
      });
    }
    if (trackObs.length >= 2) {
      tracks.push({
        id: nextTrackId++,
        observations: trackObs,
        pos: null,
        color: [0.98, 0.82, 0.25],
        isManual: true,
      });
    }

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
        if (!edgeMap.has(key)) edgeMap.set(key, { i, j, points: [] });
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

  // Build VerifiedPairs from manual edges (computing exact Essential/Homography decomposition!)
  const verifiedPairs: VerifiedPair[] = [];
  const manualPairSet = new Set<string>();

  for (const edge of manualEdges) {
    const pI = photos[edge.i];
    const pJ = photos[edge.j];
    manualPairSet.add(`${pI.id}|${pJ.id}`);
    manualPairSet.add(`${pJ.id}|${pI.id}`);

    const calMatches: CalibratedMatch[] = edge.points.map((pt, k) => {
      const [xA, yA] = uvToCamXY(pt.ax, pt.ay, pI.pose.fov, pI.pose.aspect);
      const [xB, yB] = uvToCamXY(pt.bx, pt.by, pJ.pose.fov, pJ.pose.aspect);
      return {
        idxA: 50000 + pt.number,
        idxB: 50000 + pt.number + k * 0,
        uA: pt.ax,
        vA: pt.ay,
        uB: pt.bx,
        vB: pt.by,
        xA,
        yA,
        xB,
        yB,
      };
    });

    const avgFov = (pI.pose.fov + pJ.pose.fov) * 0.5;
    const avgAsp = (pI.pose.aspect + pJ.pose.aspect) * 0.5;
    const minIn = Math.min(4, calMatches.length);
    const verified = verifyPairGeometry(
      edge.i,
      edge.j,
      calMatches,
      avgFov,
      avgAsp,
      minIn,
      dataset.captureMode === 'panorama'
    );
    if (verified) {
      verifiedPairs.push(verified);
    } else if (calMatches.length >= 2) {
      // Still include edge as a fallback constraint so BA aligns cameras using the multi-view tracks
      verifiedPairs.push({
        i: edge.i,
        j: edge.j,
        model: 'homography',
        inliers: calMatches,
        Rji: [1, 0, 0, 0, 1, 0, 0, 0, 1],
        tji: [0, 0, 0],
        medianParallaxDeg: 0,
        homographyRatio: 1,
        medianErrorPx: 0,
      });
    }
  }

  // Also include existing automatic correspondences as lower-weight supporting tracks (for pairs NOT overridden manually)
  const seenAuto = new Set<string>();
  for (const photoA of photos) {
    for (const ov of photoA.overlaps || []) {
      if (manualPairSet.has(`${photoA.id}|${ov.neighborId}`)) continue;
      const photoB = photoById.get(ov.neighborId);
      if (!photoB) continue;
      const pairKey = photoA.index < photoB.index ? `${photoA.index}-${photoB.index}` : `${photoB.index}-${photoA.index}`;
      if (seenAuto.has(pairKey)) continue;
      seenAuto.add(pairKey);

      const corrs = ov.correspondences || [];
      if (corrs.length < 4) continue;
      const flip = photoA.index > photoB.index;
      const i = flip ? photoB.index : photoA.index;
      const j = flip ? photoA.index : photoB.index;
      const pI = photos[i];
      const pJ = photos[j];

      const calMatches: CalibratedMatch[] = corrs.map((c, idx) => {
        const uA = flip ? c.bx : c.ax;
        const vA = flip ? c.by : c.ay;
        const uB = flip ? c.ax : c.bx;
        const vB = flip ? c.ay : c.by;
        const [xA, yA] = uvToCamXY(uA, vA, pI.pose.fov, pI.pose.aspect);
        const [xB, yB] = uvToCamXY(uB, vB, pJ.pose.fov, pJ.pose.aspect);
        return { idxA: 20000 + idx, idxB: 20000 + idx, uA, vA, uB, vB, xA, yA, xB, yB };
      });

      const avgFov = (pI.pose.fov + pJ.pose.fov) * 0.5;
      const avgAsp = (pI.pose.aspect + pJ.pose.aspect) * 0.5;
      const verified = verifyPairGeometry(i, j, calMatches, avgFov, avgAsp, 6, dataset.captureMode === 'panorama');
      if (verified) {
        verifiedPairs.push(verified);
        for (const m of verified.inliers) {
          tracks.push({
            id: nextTrackId++,
            observations: [
              { photoIdx: i, kpIdx: m.idxA, u: m.uA, v: m.vA, weight: 0.5 },
              { photoIdx: j, kpIdx: m.idxB, u: m.uB, v: m.vB, weight: 0.5 },
            ],
            pos: null,
            color: [0.75, 0.88, 0.94],
          });
        }
      }
    }
  }

  // Update overlap metadata so manual edges take priority with confidence 1.0
  const newOverlaps: OverlapLink[][] = photos.map((p) =>
    (p.overlaps || []).filter((o) => o.confidence !== 1 && !manualPairSet.has(`${p.id}|${o.neighborId}`))
  );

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

  // Run REAL SfM + Global Schur-Complement Levenberg-Marquardt Bundle Adjustment!
  const sfm = reconstructSfMScene(photos, verifiedPairs, tracks, dataset.captureMode, {
    preserveInitialPoses: false,
    allowPanoramaAutoDetect: dataset.captureMode === 'panorama',
    baIterations: 45,
    maxReprojErrorPx: 14.0,
  });

  // Assign solved camera poses, registration status, triangulatedPts, and fitted 3D scene planes
  for (let i = 0; i < photos.length; i++) {
    photos[i].pose = sfm.poses[i];
    photos[i].registered = sfm.registered[i];
    photos[i].triangulatedPts = sfm.photoTriPoints[i];
    photos[i].scenePlane =
      sfm.scenePlanes[i] ??
      fitDominantScenePlane(poseToExtrinsics(photos[i].pose, true), sfm.photoTriPoints[i]);
  }

  // Rebuild point cloud arrays strictly from real triangulated points
  const posArr: number[] = [];
  const colArr: number[] = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (const pt of sfm.points3D) {
    const [x, y, z] = pt.pos;
    posArr.push(x, y, z);
    colArr.push(pt.color[0], pt.color[1], pt.color[2]);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  // Compute REAL manual tie-point pixel RMS error after Bundle Adjustment
  const finalTri = triangulateManualTiePoints(photos, tiePoints);
  const manualErrors = finalTri
    .map((t) => t.reprojErrorPx)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const trueRmsPx =
    manualErrors.length > 0
      ? Math.sqrt(manualErrors.reduce((s, e) => s + e * e, 0) / manualErrors.length)
      : sfm.reprojectionErrorPx;

  const totalManualObs = tiePoints.reduce((s, tp) => s + tp.observations.length, 0);

  return {
    ...dataset,
    photos,
    tiePoints,
    points: new Float32Array(posArr),
    pointColors: new Float32Array(colArr),
    bounds: {
      min: [minX === Infinity ? -6 : minX, minY === Infinity ? -2 : minY, minZ === Infinity ? -6 : minZ],
      max: [maxX === -Infinity ? 6 : maxX, maxY === -Infinity ? 5 : maxY, maxZ === -Infinity ? 6 : maxZ],
    },
    stats: {
      pointCount: sfm.triangulatedCount,
      photoCount: photos.length,
      reprojectionError: formatReprojError(trueRmsPx),
      featuresMatched: totalManualObs || dataset.stats.featuresMatched,
      reprojectionErrorPx: trueRmsPx,
      triangulatedPoints: sfm.triangulatedCount,
      registeredCount: sfm.registeredCount,
      isPanorama: sfm.isPanorama,
    },
  };
}
