/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { CaptureMode, SynthDataset, SynthPhoto } from '../types/synth';
import { computeCameraBasis } from '../utils/featureDetection';

function srgbToLinear(c: number): number {
  const cl = Math.max(0, Math.min(1, c));
  return cl <= 0.04045 ? cl / 12.92 : Math.pow((cl + 0.055) / 1.055, 2.4);
}

/** Projects synthetic showcase keypoints solely for the 4 preloaded procedural canvas demos. */
function buildDemoPointCloud(photos: SynthPhoto[], mode: CaptureMode) {
  const pos: number[] = [];
  const col: number[] = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  photos.forEach((photo) => {
    const { position, target, fov, aspect } = photo.pose;
    const { fwdX, fwdY, fwdZ, rightX, rightY, rightZ, upX, upY, upZ, dist } = computeCameraBasis(position, target);
    const halfTan = Math.tan(((fov || 50) * Math.PI) / 360);
    photo.keypoints.forEach((kp) => {
      const nx = (kp.x - 0.5) * 2;
      const ny = (0.5 - kp.y) * 2;
      let depth = dist;
      if (mode === 'panorama') depth = 7.2 + (1 - Math.abs(ny)) * 0.5;
      else if (mode === 'spin') depth = dist * 0.92 + Math.cos(kp.x * 10) * 0.16;
      else if (mode === 'walk') depth = 4.8 + (0.65 - kp.y) * 2.5;
      else if (mode === 'wall') depth = Math.max(3.5, Math.min(10, Math.abs(position[2] / (Math.abs(fwdZ) > 0.05 ? fwdZ : 1))));
      const halfH = halfTan * depth;
      const halfW = halfH * (aspect || 1.33);
      const px = position[0] + fwdX * depth + rightX * (nx * halfW) + upX * (ny * halfH);
      const py = position[1] + fwdY * depth + rightY * (nx * halfW) + upY * (ny * halfH);
      const pz = position[2] + fwdZ * depth + rightZ * (nx * halfW) + upZ * (ny * halfH);
      pos.push(px, py, pz);
      col.push(srgbToLinear(kp.color[0]), srgbToLinear(kp.color[1]), srgbToLinear(kp.color[2]));
      if (px < minX) minX = px; if (px > maxX) maxX = px;
      if (py < minY) minY = py; if (py > maxY) maxY = py;
      if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;
    });
  });

  return {
    points: new Float32Array(pos),
    pointColors: new Float32Array(col),
    bounds: {
      min: [minX === Infinity ? -8 : minX, minY === Infinity ? -2 : minY, minZ === Infinity ? -8 : minZ] as [number, number, number],
      max: [maxX === -Infinity ? 8 : maxX, maxY === -Infinity ? 8 : maxY, maxZ === -Infinity ? 8 : maxZ] as [number, number, number],
    },
  };
}

// Helper to generate realistic high-resolution procedural photograph textures
function createPhotoTextureCanvas(
  title: string,
  type: 'sanmarco' | 'vancouver' | 'colonnade' | 'statue',
  index: number,
  total: number
): string {
  const width = 800;
  const height = 600;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  const t = total > 1 ? index / (total - 1) : 0.5;

  if (type === 'sanmarco') {
    // Venice Piazza San Marco aesthetic: golden Venetian sky, stone piazza floor, Byzantine arches & Campanile
    const skyGradient = ctx.createLinearGradient(0, 0, 0, height * 0.55);
    skyGradient.addColorStop(0, '#2b6cb0');
    skyGradient.addColorStop(0.4, '#63b3ed');
    skyGradient.addColorStop(1, '#bee3f8');
    ctx.fillStyle = skyGradient;
    ctx.fillRect(0, 0, width, height);

    // Warm Venetian stone ground
    const groundGradient = ctx.createLinearGradient(0, height * 0.55, 0, height);
    groundGradient.addColorStop(0, '#a0aec0');
    groundGradient.addColorStop(0.4, '#718096');
    groundGradient.addColorStop(1, '#4a5568');
    ctx.fillStyle = groundGradient;
    ctx.fillRect(0, height * 0.55, width, height * 0.45);

    // Paving stone grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    ctx.lineWidth = 1;
    for (let i = 0; i < 15; i++) {
      ctx.beginPath();
      ctx.moveTo(0, height * 0.55 + i * 25);
      ctx.lineTo(width, height * 0.55 + i * 25);
      ctx.stroke();
    }

    // Basilica Arches & Façade (parallax shifts by camera angle index)
    const shiftX = (t - 0.5) * 220;
    const baseArchX = 140 - shiftX;

    // Red-brick Campanile Bell Tower on right/left depending on angle
    const campanileX = 580 - shiftX * 0.8;
    ctx.fillStyle = '#9c4221';
    ctx.fillRect(campanileX, 80, 80, height * 0.52);

    // Campanile belfry and spire
    ctx.fillStyle = '#cbd5e0';
    ctx.fillRect(campanileX - 4, 40, 88, 40);
    ctx.fillStyle = '#2c7a7b';
    ctx.beginPath();
    ctx.moveTo(campanileX - 4, 40);
    ctx.lineTo(campanileX + 40, 2);
    ctx.lineTo(campanileX + 84, 40);
    ctx.fill();

    // Basilica Portico & Arches
    ctx.fillStyle = '#d69e2e';
    for (let arch = 0; arch < 5; arch++) {
      const ax = baseArchX + arch * 90;
      ctx.beginPath();
      ctx.arc(ax + 40, 280, 36, Math.PI, 0);
      ctx.lineTo(ax + 76, height * 0.55);
      ctx.lineTo(ax + 4, height * 0.55);
      ctx.closePath();
      ctx.fillStyle = arch % 2 === 0 ? '#b7791f' : '#d69e2e';
      ctx.fill();

      // Byzantine Mosaic Interior
      ctx.fillStyle = '#744210';
      ctx.beginPath();
      ctx.arc(ax + 40, 280, 26, Math.PI, 0);
      ctx.lineTo(ax + 66, height * 0.55);
      ctx.lineTo(ax + 14, height * 0.55);
      ctx.fill();
    }

    // Gothic rooftop pinnacles & golden horses
    ctx.fillStyle = '#ecc94b';
    for (let pin = 0; pin < 6; pin++) {
      const px = baseArchX + pin * 80;
      ctx.beginPath();
      ctx.moveTo(px, 240);
      ctx.lineTo(px + 10, 190);
      ctx.lineTo(px + 20, 240);
      ctx.fill();
    }

    // Pigeons & Piazza Tourists silhouettes
    ctx.fillStyle = 'rgba(26, 32, 44, 0.7)';
    for (let p = 0; p < 35; p++) {
      const px = (p * 47 + index * 30) % width;
      const py = height * 0.62 + (p % 6) * 14;
      ctx.fillRect(px, py, 4, 10);
      ctx.beginPath();
      ctx.arc(px + 2, py - 2, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (type === 'vancouver') {
    // Vancouver City Panorama: Mountains, Burrard Inlet, High-rise Glass Towers
    const sky = ctx.createLinearGradient(0, 0, 0, height * 0.5);
    sky.addColorStop(0, '#1a365d');
    sky.addColorStop(0.6, '#4299e1');
    sky.addColorStop(1, '#90cdf4');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, width, height);

    // North Shore Mountains
    ctx.fillStyle = '#2d3748';
    ctx.beginPath();
    ctx.moveTo(0, height * 0.4);
    for (let m = 0; m <= width; m += 40) {
      const my = height * 0.35 + Math.sin(m * 0.01 + t * 4) * 35 + Math.cos(m * 0.03) * 15;
      ctx.lineTo(m, my);
    }
    ctx.lineTo(width, height * 0.5);
    ctx.lineTo(0, height * 0.5);
    ctx.fill();

    // Harbor water
    ctx.fillStyle = '#2b6cb0';
    ctx.fillRect(0, height * 0.45, width, height * 0.12);

    // Downtown skyscrapers
    const offset = (t - 0.5) * 350;
    for (let b = -2; b < 14; b++) {
      const bx = b * 75 - offset;
      const bw = 55 + (b % 3) * 12;
      const bh = 140 + ((b * 47) % 190);
      const by = height * 0.52 - bh;

      // Glass facade
      const bGrad = ctx.createLinearGradient(bx, by, bx + bw, by);
      bGrad.addColorStop(0, '#4a5568');
      bGrad.addColorStop(0.5, '#718096');
      bGrad.addColorStop(1, '#2d3748');
      ctx.fillStyle = bGrad;
      ctx.fillRect(bx, by, bw, bh + height * 0.48);

      // Window grid highlights
      ctx.fillStyle = 'rgba(237, 242, 247, 0.6)';
      for (let wy = by + 10; wy < height * 0.65; wy += 14) {
        for (let wx = bx + 6; wx < bx + bw - 6; wx += 10) {
          if ((wx + wy) % 5 !== 0) {
            ctx.fillRect(wx, wy, 5, 8);
          }
        }
      }
    }
  } else if (type === 'colonnade') {
    // Classical Roman Colonnade Walk (Perspective convergence)
    ctx.fillStyle = '#1a202c';
    ctx.fillRect(0, 0, width, height);

    // Vanishing point shift
    const vpX = width * 0.5 + (t - 0.5) * 80;
    const vpY = height * 0.48;

    // Vaulted Ceiling & Marble Floor
    const floorGrad = ctx.createLinearGradient(0, vpY, 0, height);
    floorGrad.addColorStop(0, '#2d3748');
    floorGrad.addColorStop(1, '#e2e8f0');
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, vpY, width, height - vpY);

    // Columns marching into the distance
    for (let c = 0; c < 8; c++) {
      const depth = Math.pow(c / 8, 1.8);
      const colX1 = vpX - (width * 0.45) * (1 - depth);
      const colX2 = vpX + (width * 0.45) * (1 - depth);
      const colTop = vpY - (height * 0.4) * (1 - depth);
      const colBottom = vpY + (height * 0.45) * (1 - depth);
      const colW = 40 * (1 - depth);

      ctx.fillStyle = `rgb(${Math.floor(180 - depth * 80)}, ${Math.floor(175 - depth * 80)}, ${Math.floor(165 - depth * 80)})`;
      ctx.fillRect(colX1, colTop, colW, colBottom - colTop);
      ctx.fillRect(colX2 - colW, colTop, colW, colBottom - colTop);
    }
  } else {
    // Marble Sculpture Spin
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, width, height);

    // Studio pedestal lighting
    const radGrad = ctx.createRadialGradient(width * 0.5, height * 0.5, 40, width * 0.5, height * 0.5, 300);
    radGrad.addColorStop(0, 'rgba(56, 189, 248, 0.15)');
    radGrad.addColorStop(1, 'rgba(15, 23, 42, 0)');
    ctx.fillStyle = radGrad;
    ctx.fillRect(0, 0, width, height);

    // Classical statue torso rotated by t
    const angle = t * Math.PI * 2;
    ctx.save();
    ctx.translate(width * 0.5, height * 0.5);

    // Pedestal
    ctx.fillStyle = '#334155';
    ctx.fillRect(-90, 160, 180, 80);

    // Marble Torso
    const torsoGrad = ctx.createLinearGradient(-80, -120, 80, 140);
    torsoGrad.addColorStop(0, '#f8fafc');
    torsoGrad.addColorStop(0.5, '#cbd5e1');
    torsoGrad.addColorStop(1, '#64748b');
    ctx.fillStyle = torsoGrad;

    ctx.beginPath();
    const skew = Math.sin(angle) * 25;
    ctx.ellipse(skew, 20, 75 + Math.cos(angle) * 10, 130, 0, 0, Math.PI * 2);
    ctx.fill();

    // Head
    ctx.beginPath();
    ctx.arc(skew * 0.6, -150, 48, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  // Authentic Photosynth frame watermark & camera metadata strip
  ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
  ctx.fillRect(0, height - 32, width, 32);

  ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
  ctx.font = '12px "Plus Jakarta Sans", monospace';
  ctx.fillText(`${title} · Shot #${index + 1}/${total} · ISO 100 · f/5.6 · 1/250s`, 16, height - 12);

  return canvas.toDataURL('image/jpeg', 0.88);
}

// Generates synthetic keypoints corresponding to the visual features
function generateSceneKeypoints(
  type: 'sanmarco' | 'vancouver' | 'colonnade' | 'statue',
  index: number,
  total: number,
  count: number = 180
): Array<{ x: number; y: number; color: [number, number, number] }> {
  const points: Array<{ x: number; y: number; color: [number, number, number] }> = [];
  const t = total > 1 ? index / (total - 1) : 0.5;

  for (let i = 0; i < count; i++) {
    let x = 0.5, y = 0.5;
    let r = 0.8, g = 0.7, b = 0.6;

    if (type === 'sanmarco') {
      // Clustered on arches and campanile
      const cluster = Math.random();
      if (cluster < 0.45) {
        // Arches
        x = 0.15 + 0.6 * Math.random();
        y = 0.35 + 0.2 * Math.random();
        r = 0.85 + Math.random() * 0.1;
        g = 0.65 + Math.random() * 0.15;
        b = 0.25;
      } else if (cluster < 0.75) {
        // Campanile
        x = 0.7 + 0.15 * Math.random() - (t - 0.5) * 0.25;
        y = 0.15 + 0.45 * Math.random();
        r = 0.68;
        g = 0.32;
        b = 0.18;
      } else {
        // Piazza floor & people
        x = Math.random();
        y = 0.58 + 0.35 * Math.random();
        r = 0.45;
        g = 0.48;
        b = 0.52;
      }
    } else if (type === 'vancouver') {
      // Skyscraper edges, window corners, mountain ridge
      const cluster = Math.random();
      if (cluster < 0.6) {
        x = Math.random();
        y = 0.25 + 0.45 * Math.random();
        r = 0.35;
        g = 0.55;
        b = 0.75;
      } else {
        x = Math.random();
        y = 0.65 + 0.25 * Math.random();
        r = 0.25;
        g = 0.45;
        b = 0.65;
      }
    } else if (type === 'colonnade') {
      x = 0.1 + 0.8 * Math.random();
      y = 0.2 + 0.65 * Math.random();
      r = 0.75;
      g = 0.72;
      b = 0.68;
    } else {
      // Statue
      x = 0.35 + 0.3 * Math.random();
      y = 0.2 + 0.55 * Math.random();
      r = 0.85;
      g = 0.88;
      b = 0.92;
    }

    points.push({ x: Math.max(0.05, Math.min(0.95, x)), y: Math.max(0.05, Math.min(0.95, y)), color: [r, g, b] });
  }

  return points;
}

export function createPreloadedSynths(): SynthDataset[] {
  // 1. Venice Piazza San Marco (Flagship Photosynth dataset)
  const sanMarcoPhotoCount = 10;
  const sanMarcoPhotos: SynthPhoto[] = [];
  const sanMarcoSpacing = 2.2;
  const sanMarcoStartX = -((sanMarcoPhotoCount - 1) * sanMarcoSpacing) * 0.5;

  for (let i = 0; i < sanMarcoPhotoCount; i++) {
    const x = sanMarcoStartX + i * sanMarcoSpacing;
    const z = 7.5 + Math.cos(i * 0.6) * 0.3;
    const y = 1.7 + Math.sin(i * 0.9) * 0.2;

    const dataUrl = createPhotoTextureCanvas('Piazza San Marco', 'sanmarco', i, sanMarcoPhotoCount);
    const keypoints = generateSceneKeypoints('sanmarco', i, sanMarcoPhotoCount, 220);

    sanMarcoPhotos.push({
      id: `sm-${i}`,
      index: i,
      url: dataUrl,
      thumbnailUrl: dataUrl,
      title: `San Marco Angle ${i + 1}`,
      captureTime: `10:${14 + i * 3} AM`,
      pose: {
        position: [x, y, z],
        rotation: [0, (i - (sanMarcoPhotoCount - 1) / 2) * -0.06, 0],
        target: [x * 0.7, 2.0, 0],
        fov: 52,
        aspect: 1.33,
      },
      keypoints,
      neighbors: [
        i > 0 ? `sm-${i - 1}` : '',
        i < sanMarcoPhotoCount - 1 ? `sm-${i + 1}` : '',
      ].filter(Boolean),
      description: `View of St. Mark's Basilica arches and Campanile bell tower in Venice, Italy.`,
    });
  }

  const sanMarcoRecon = buildDemoPointCloud(sanMarcoPhotos, 'wall');

  // 2. Vancouver Skyline Panorama (Empire Landmark Hotel)
  const vancouverPhotoCount = 12;
  const vancouverPhotos: SynthPhoto[] = [];
  const totalArc = Math.PI * 1.6;
  const startAngle = -totalArc / 2;

  for (let i = 0; i < vancouverPhotoCount; i++) {
    const t = i / (vancouverPhotoCount - 1);
    const theta = startAngle + t * totalArc;
    // fwd = (sin(theta), 0, -cos(theta)) sweeps strictly LEFT -> RIGHT at nodal center
    const lookX = Math.sin(theta) * 14;
    const lookZ = -Math.cos(theta) * 14;

    const dataUrl = createPhotoTextureCanvas('Vancouver Harbor Panorama', 'vancouver', i, vancouverPhotoCount);
    const keypoints = generateSceneKeypoints('vancouver', i, vancouverPhotoCount, 200);

    vancouverPhotos.push({
      id: `van-${i}`,
      index: i,
      url: dataUrl,
      thumbnailUrl: dataUrl,
      title: `Empire Landmark View #${i + 1}`,
      captureTime: `04:${20 + i * 2} PM`,
      pose: {
        position: [0, 1.8, 0],
        rotation: [0, theta, 0],
        target: [lookX, 1.8, lookZ],
        up: [0, 1, 0],
        fov: 48,
        aspect: 1.33,
      },
      keypoints,
      neighbors: [
        i > 0 ? `van-${i - 1}` : '',
        i < vancouverPhotoCount - 1 ? `van-${i + 1}` : '',
      ].filter(Boolean),
      description: `360-degree high-angle view overlooking downtown Vancouver, Burrard Inlet, and the North Shore mountains.`,
    });
  }

  const vancouverRecon = buildDemoPointCloud(vancouverPhotos, 'panorama');

  // 3. Classical Roman Colonnade Walk
  const walkPhotoCount = 8;
  const walkPhotos: SynthPhoto[] = [];
  for (let i = 0; i < walkPhotoCount; i++) {
    const z = -walkPhotoCount * 1.5 * 0.5 + i * 1.8;
    const x = Math.sin(i * 0.7) * 0.4;
    const y = 1.6;

    const dataUrl = createPhotoTextureCanvas('Colonnade Walk', 'colonnade', i, walkPhotoCount);
    const keypoints = generateSceneKeypoints('colonnade', i, walkPhotoCount, 180);

    walkPhotos.push({
      id: `walk-${i}`,
      index: i,
      url: dataUrl,
      thumbnailUrl: dataUrl,
      title: `Colonnade Step ${i + 1}`,
      captureTime: `11:${30 + i} AM`,
      pose: {
        position: [x, y, z],
        rotation: [0, 0, 0],
        target: [0, 1.6, z + 9],
        fov: 50,
        aspect: 1.33,
      },
      keypoints,
      neighbors: [
        i > 0 ? `walk-${i - 1}` : '',
        i < walkPhotoCount - 1 ? `walk-${i + 1}` : '',
      ].filter(Boolean),
      description: `Walking sequence stepping forward through grand architectural stone colonnade.`,
    });
  }

  const walkRecon = buildDemoPointCloud(walkPhotos, 'walk');

  // 4. Classical Sculpture 360 Spin
  const spinPhotoCount = 10;
  const spinPhotos: SynthPhoto[] = [];
  const spinRadius = 5.2;

  for (let i = 0; i < spinPhotoCount; i++) {
    const theta = (i / spinPhotoCount) * Math.PI * 2;
    const posX = Math.sin(theta) * spinRadius;
    const posZ = Math.cos(theta) * spinRadius;
    const posY = 1.3 + Math.sin(theta * 2) * 0.2;

    const dataUrl = createPhotoTextureCanvas('Sculpture Torso', 'statue', i, spinPhotoCount);
    const keypoints = generateSceneKeypoints('statue', i, spinPhotoCount, 190);

    spinPhotos.push({
      id: `spin-${i}`,
      index: i,
      url: dataUrl,
      thumbnailUrl: dataUrl,
      title: `Sculpture Orbit ${Math.round((i / spinPhotoCount) * 360)}°`,
      captureTime: `02:${15 + i * 2} PM`,
      pose: {
        position: [posX, posY, posZ],
        rotation: [0, theta + Math.PI, 0],
        target: [0, 1.3, 0],
        fov: 46,
        aspect: 1.33,
      },
      keypoints,
      neighbors: [
        i > 0 ? `spin-${i - 1}` : `spin-${spinPhotoCount - 1}`,
        i < spinPhotoCount - 1 ? `spin-${i + 1}` : `spin-0`,
      ],
      description: `360-degree inward orbital capture of classical marble sculpture in gallery.`,
    });
  }

  const spinRecon = buildDemoPointCloud(spinPhotos, 'spin');

  return [
    {
      id: 'san-marco-venice',
      title: 'Piazza San Marco, Venice',
      location: 'Venice, Italy',
      author: 'Microsoft Live Labs & UW Photo Tourism',
      captureMode: 'wall',
      date: 'Classic Live Labs Archive',
      description: 'The definitive Photosynth showcase. Bundle adjustment of multi-angle photographs reconstructing the facade of St. Mark\'s Basilica and the soaring Campanile bell tower.',
      photos: sanMarcoPhotos,
      points: sanMarcoRecon.points,
      pointColors: sanMarcoRecon.pointColors,
      bounds: sanMarcoRecon.bounds,
      stats: {
        pointCount: sanMarcoRecon.points.length / 3,
        photoCount: sanMarcoPhotos.length,
        reprojectionError: '0.41 px',
        featuresMatched: 2480,
      },
    },
    {
      id: 'vancouver-landmark',
      title: 'Vancouver Skyline from Empire Landmark',
      location: 'Vancouver, Canada',
      author: 'Eric Haines & Photosynth Community',
      captureMode: 'panorama',
      date: 'Original Photosynth Collection',
      description: 'Expansive 360° panoramic synth overlooking English Bay, Stanley Park, Burrard Inlet, and the Coastal Mountain range from the Landmark Hotel.',
      photos: vancouverPhotos,
      points: vancouverRecon.points,
      pointColors: vancouverRecon.pointColors,
      bounds: vancouverRecon.bounds,
      stats: {
        pointCount: vancouverRecon.points.length / 3,
        photoCount: vancouverPhotos.length,
        reprojectionError: '0.38 px',
        featuresMatched: 2710,
      },
    },
    {
      id: 'colonnade-corridor',
      title: 'Monumental Colonnade Walk',
      location: 'Classical Architecture Forum',
      author: 'Photogrammetry Lab',
      captureMode: 'walk',
      date: 'Walk Mode Demonstration',
      description: 'Step-by-step forward motion through an expansive Roman corridor, illustrating depth parallax and camera progression.',
      photos: walkPhotos,
      points: walkRecon.points,
      pointColors: walkRecon.pointColors,
      bounds: walkRecon.bounds,
      stats: {
        pointCount: walkRecon.points.length / 3,
        photoCount: walkPhotos.length,
        reprojectionError: '0.44 px',
        featuresMatched: 1620,
      },
    },
    {
      id: 'classical-sculpture-spin',
      title: 'Hellenistic Marble Torso 360',
      location: 'Antiquities Pavilion',
      author: 'Studio 3D Photogrammetry',
      captureMode: 'spin',
      date: 'Spin Mode Demonstration',
      description: 'Inward 360-degree orbital sequence inspecting a classical Greek sculpture from all radial vantage points.',
      photos: spinPhotos,
      points: spinRecon.points,
      pointColors: spinRecon.pointColors,
      bounds: spinRecon.bounds,
      stats: {
        pointCount: spinRecon.points.length / 3,
        photoCount: spinPhotos.length,
        reprojectionError: '0.32 px',
        featuresMatched: 1950,
      },
    },
  ];
}
