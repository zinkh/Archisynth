/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  CameraPose,
  CaptureMode,
  Keypoint,
  ManualTiePoint,
  MatcherEngine,
  OverlapLink,
  ScenePlane,
  SynthDataset,
  SynthPhoto,
} from '../types/synth';

const DB_NAME = 'photosynth-projects-db';
const DB_VERSION = 1;
const STORE_NAME = 'projects';

interface StoredPhoto {
  id: string;
  index: number;
  title: string;
  captureTime?: string;
  pose: CameraPose;
  keypoints: Keypoint[];
  neighbors: string[];
  overlaps?: OverlapLink[];
  description?: string;
  registered?: boolean;
  focal35mm?: number;
  scenePlane?: ScenePlane;
  triangulatedPts?: Array<{ u: number; v: number; pos: [number, number, number] }>;
  blob: Blob;
}

interface StoredProject {
  id: string;
  title: string;
  location: string;
  author: string;
  captureMode: CaptureMode;
  matcherEngine?: MatcherEngine;
  date: string;
  description: string;
  savedAt: number;
  photos: StoredPhoto[];
  tiePoints?: ManualTiePoint[];
  lidar?: SynthDataset['lidar'];
  points: Float32Array;
  pointColors: Float32Array;
  bounds: {
    min: [number, number, number];
    max: [number, number, number];
  };
  stats: SynthDataset['stats'];
}

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function urlToBlob(url: string): Promise<Blob> {
  const res = await fetch(url);
  return await res.blob();
}

/**
 * Persists a SynthDataset (including original photo Blobs, poses, overlaps, and RGB point cloud)
 * into browser IndexedDB so projects survive refreshes with full image resolution.
 */
export async function saveProjectToDB(dataset: SynthDataset): Promise<void> {
  const storedPhotos: StoredPhoto[] = await Promise.all(
    dataset.photos.map(async (photo) => {
      const blob = await urlToBlob(photo.url);
      return {
        id: photo.id,
        index: photo.index,
        title: photo.title,
        captureTime: photo.captureTime,
        pose: photo.pose,
        keypoints: photo.keypoints,
        neighbors: photo.neighbors,
        overlaps: photo.overlaps,
        description: photo.description,
        registered: photo.registered,
        focal35mm: photo.focal35mm,
        scenePlane: photo.scenePlane,
        triangulatedPts: photo.triangulatedPts,
        blob,
      };
    })
  );

  const record: StoredProject = {
    id: dataset.id,
    title: dataset.title,
    location: dataset.location,
    author: dataset.author,
    captureMode: dataset.captureMode,
    matcherEngine: dataset.matcherEngine,
    date: dataset.date,
    description: dataset.description,
    savedAt: Date.now(),
    photos: storedPhotos,
    tiePoints: dataset.tiePoints,
    lidar: dataset.lidar,
    points: new Float32Array(dataset.points),
    pointColors: new Float32Array(dataset.pointColors),
    bounds: dataset.bounds,
    stats: dataset.stats,
  };

  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(record);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error);
    };
  });
}

/**
 * Loads all saved projects from IndexedDB, sorted most-recently-saved first,
 * hydrating stored image Blobs into live object URLs.
 */
export async function loadProjectsFromDB(): Promise<SynthDataset[]> {
  try {
    const db = await openDB();
    const records = await new Promise<StoredProject[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result || []) as StoredProject[]);
      req.onerror = () => reject(req.error);
      tx.oncomplete = () => db.close();
    });

    records.sort((a, b) => (b.savedAt || 0) - (a.savedAt || 0));

    return records.map((rec) => {
      const photos: SynthPhoto[] = rec.photos.map((p) => {
        const objectUrl = URL.createObjectURL(p.blob);
        return {
          id: p.id,
          index: p.index,
          url: objectUrl,
          thumbnailUrl: objectUrl,
          title: p.title,
          captureTime: p.captureTime,
          pose: p.pose,
          keypoints: p.keypoints,
          neighbors: p.neighbors,
          overlaps: p.overlaps,
          description: p.description,
          registered: p.registered,
          focal35mm: p.focal35mm,
          scenePlane: p.scenePlane,
          triangulatedPts: p.triangulatedPts,
        };
      });

      return {
        id: rec.id,
        title: rec.title,
        location: rec.location,
        author: rec.author,
        captureMode: rec.captureMode,
        matcherEngine: rec.matcherEngine,
        date: rec.date,
        description: rec.description,
        photos,
        tiePoints: rec.tiePoints || [],
        lidar: rec.lidar,
        points: rec.points instanceof Float32Array ? rec.points : new Float32Array(rec.points),
        pointColors: rec.pointColors instanceof Float32Array ? rec.pointColors : new Float32Array(rec.pointColors),
        bounds: rec.bounds,
        stats: rec.stats,
      };
    });
  } catch {
    return [];
  }
}

/**
 * Deletes a saved project by ID from IndexedDB.
 */
export async function deleteProjectFromDB(id: string): Promise<void> {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error);
    };
  });
}

/**
 * Converts existing photos inside a SynthDataset into File objects so new photos
 * can be merged and re-matched together in a combined photogrammetry pass.
 */
export async function datasetPhotosToFiles(dataset: SynthDataset): Promise<File[]> {
  return Promise.all(
    dataset.photos.map(async (photo, idx) => {
      const blob = await urlToBlob(photo.url);
      const ext = blob.type === 'image/png' ? 'png' : 'jpg';
      const safeName = (photo.title || `photo_${idx + 1}`).replace(/[^\w\- ]+/g, '_');
      return new File([blob], `${safeName}.${ext}`, { type: blob.type || 'image/jpeg' });
    })
  );
}
