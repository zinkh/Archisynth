/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

export type ViewMode = '3d' | 'pointcloud' | 'deepzoom' | 'wall';
export type CaptureMode = 'panorama' | 'spin' | 'walk' | 'wall' | 'freeform';
export type NavigationTool = 'orbit' | 'pan';
export type MatcherEngine = 'neural' | 'local';

export interface Keypoint {
  x: number; // 0..1 normalized
  y: number; // 0..1 normalized
  color: [number, number, number]; // [r, g, b] 0..1 sRGB
}

export interface PointCorrespondence {
  ax: number; // 0..1 in source photo
  ay: number;
  bx: number; // 0..1 in neighbor photo
  by: number;
  label?: string;
}

export interface OverlapLink {
  neighborId: string;
  matchCount: number;
  shiftX: number; // normalized shift (neighbor - photo)
  shiftY: number;
  anchorX: number; // 0..1 centroid of matched features in this photo
  anchorY: number;
  confidence?: number; // 0..1 neural/geometric overlap confidence
  sharedLandmarks?: string[];
  correspondences?: PointCorrespondence[];
}

export interface ScenePlane {
  normal: [number, number, number];
  d: number; // plane equation: normal . X = d (facing camera: normal . fwd < 0)
  medianDepth: number;
  inlierCount: number;
}

export interface CameraPose {
  position: [number, number, number];
  rotation: [number, number, number]; // Euler [x, y, z] in radians
  target: [number, number, number];   // lookAt target
  up?: [number, number, number];      // true SO(3) camera up vector (preserves roll)
  fov: number;                        // Field of view in degrees
  aspect: number;                     // Aspect ratio
}

export interface SynthPhoto {
  id: string;
  index: number;
  url: string;
  thumbnailUrl: string;
  title: string;
  captureTime?: string;
  pose: CameraPose;
  keypoints: Keypoint[];
  neighbors: string[]; // IDs of spatially adjacent photos
  overlaps?: OverlapLink[]; // Real matched overlap metadata
  description?: string;
  registered?: boolean;
  focal35mm?: number; // 35 mm equivalent focal length read from EXIF
  scenePlane?: ScenePlane;
  triangulatedPts?: Array<{ u: number; v: number; pos: [number, number, number] }>;
}

export interface TiePointObservation {
  photoId: string;
  x: number; // 0..1 normalized image X
  y: number; // 0..1 normalized image Y
}

export interface ManualTiePoint {
  id: string;
  number: number; // 1, 2, 3...
  label?: string;
  color: string;
  observations: TiePointObservation[];
}

export interface SynthDataset {
  id: string;
  title: string;
  location: string;
  author: string;
  captureMode: CaptureMode;
  matcherEngine?: MatcherEngine;
  date: string;
  description: string;
  photos: SynthPhoto[];
  tiePoints?: ManualTiePoint[];
  /** Set when the photos were registered on a LiDAR scan: `points` is then the scan, in metres */
  lidar?: { fileName: string; controlErrorM: number };
  points: Float32Array;      // Interleaved [x, y, z, ...]
  pointColors: Float32Array; // Interleaved [r, g, b, ...]
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
  };
  stats: {
    pointCount: number;
    photoCount: number;
    reprojectionError: string;
    featuresMatched: number;
    reprojectionErrorPx?: number | null;
    triangulatedPoints?: number;
    registeredCount?: number;
    isPanorama?: boolean;
  };
}

export interface BundleAdjustmentProgress {
  step: 'idle' | 'detecting' | 'matching' | 'triangulating' | 'complete';
  percent: number;
  currentPhotoIndex: number;
  totalPhotos: number;
  matchedPairs: number;
  triangulatedPoints: number;
  message: string;
}
