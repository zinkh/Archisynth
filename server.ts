/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import 'dotenv/config';
import express from 'express';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_MODES = new Set(['panorama', 'spin', 'walk', 'wall', 'freeform']);
const ALLOWED_MIMES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_PHOTOS = 24;
const MAX_IMAGE_BASE64_LEN = 2_000_000; // ~1.5 MB binary per downscaled image

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

function clamp(v: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(v)) return fallback;
  return Math.max(min, Math.min(max, v));
}

function extractErrorMessage(err: unknown): { status: number; message: string } {
  const raw = err as { status?: number; code?: number; message?: string } | undefined;
  const msg = String(raw?.message || err || 'Unknown neural matching error');
  const status = typeof raw?.status === 'number' && raw.status >= 400 && raw.status < 600 ? raw.status : 502;

  if (/API_KEY_INVALID|API key not valid|PERMISSION_DENIED/i.test(msg)) {
    return {
      status: 403,
      message: 'Neural matching API key is missing or invalid. Please check Settings > Secrets, or switch to Local Photogrammetry.',
    };
  }
  if (/RESOURCE_EXHAUSTED|quota|429/i.test(msg)) {
    return {
      status: 429,
      message: 'Neural matching quota limit reached. Please wait a moment and retry, or use Local Photogrammetry.',
    };
  }
  return { status, message: msg.slice(0, 300) };
}

interface IncomingPhoto {
  index: number;
  title: string;
  mimeType: string;
  base64: string;
  aspect: number;
}

const NEURAL_MATCH_SCHEMA = {
  type: 'object',
  properties: {
    sceneSummary: {
      type: 'string',
      description: 'Short 1-sentence description of the photographed place or object.',
    },
    poses: {
      type: 'array',
      description: 'Estimated 3D camera pose for every submitted photo index in a shared right-handed coordinate system (Y up, scene centered near 0,1.6,0, units approx meters).',
      items: {
        type: 'object',
        properties: {
          index: { type: 'integer' },
          x: { type: 'number', description: 'Camera X position in meters, roughly -8 to 8.' },
          y: { type: 'number', description: 'Camera Y position in meters, roughly 0.4 to 3.5 (1.6 is eye level).' },
          z: { type: 'number', description: 'Camera Z position in meters, roughly -8 to 8.' },
          yawDeg: { type: 'number', description: 'Horizontal look angle in degrees (-180 to 180). 0 looks toward -Z, +90 looks toward -X, -90 looks toward +X.' },
          pitchDeg: { type: 'number', description: 'Vertical look angle in degrees (-55 to 55). + looks up (ceiling/skylight), - looks down (floor).' },
          fovDeg: { type: 'number', description: 'Estimated vertical field of view in degrees (35 to 78).' },
          confidence: { type: 'number', description: '0.0 to 1.0 confidence in pose placement.' },
          zone: { type: 'string', description: 'Short label for which part of the scene the camera sees.' },
        },
        required: ['index', 'x', 'y', 'z', 'yawDeg', 'pitchDeg', 'fovDeg', 'confidence', 'zone'],
      },
    },
    pairs: {
      type: 'array',
      description: 'TRUE overlapping photo pairs that show the SAME physical wall, window, doorway, roof rafter, column, or landmark, even under different lighting, time of day, exposure, or portrait/landscape crop.',
      items: {
        type: 'object',
        properties: {
          i: { type: 'integer' },
          j: { type: 'integer' },
          confidence: { type: 'number', description: '0.2 to 1.0 overlap confidence. Only include genuine visual overlaps.' },
          shiftX: { type: 'number', description: 'Average normalized X displacement of matched landmarks (bx - ax), range -1 to 1.' },
          shiftY: { type: 'number', description: 'Average normalized Y displacement of matched landmarks (by - ay), range -1 to 1.' },
          yawDeltaDeg: { type: 'number', description: 'Estimated horizontal camera rotation from photo i to photo j in degrees.' },
          pitchDeltaDeg: { type: 'number', description: 'Estimated vertical camera tilt change from photo i to photo j in degrees.' },
          scaleRatio: { type: 'number', description: 'Estimated zoom/proximity ratio (j/i), roughly 0.4 to 2.5.' },
          sharedLandmarks: {
            type: 'array',
            items: { type: 'string' },
            description: '2-4 short names of physical features visible in both photos (e.g. skylight frame, green doorway).',
          },
          correspondences: {
            type: 'array',
            description: '3 to 6 accurate normalized pixel correspondences [0..1] pointing at the exact same physical corner or landmark in photo i (ax,ay) and photo j (bx,by).',
            items: {
              type: 'object',
              properties: {
                ax: { type: 'number' },
                ay: { type: 'number' },
                bx: { type: 'number' },
                by: { type: 'number' },
                label: { type: 'string' },
              },
              required: ['ax', 'ay', 'bx', 'by', 'label'],
            },
          },
        },
        required: [
          'i',
          'j',
          'confidence',
          'shiftX',
          'shiftY',
          'yawDeltaDeg',
          'pitchDeltaDeg',
          'scaleRatio',
          'sharedLandmarks',
          'correspondences',
        ],
      },
    },
  },
  required: ['sceneSummary', 'poses', 'pairs'],
};

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use(express.json({ limit: '30mb' }));

  app.post('/api/neural-match', async (req, res) => {
    try {
      const { photos, captureMode } = req.body ?? {};

      if (!Array.isArray(photos) || photos.length < 2 || photos.length > MAX_PHOTOS) {
        res.status(400).json({
          error: `Please provide between 2 and ${MAX_PHOTOS} photos for neural matching.`,
        });
        return;
      }

      const mode = typeof captureMode === 'string' && ALLOWED_MODES.has(captureMode) ? captureMode : 'freeform';
      const sanitizedPhotos: IncomingPhoto[] = [];

      for (let idx = 0; idx < photos.length; idx++) {
        const p = photos[idx];
        if (!p || typeof p !== 'object') {
          res.status(400).json({ error: `Invalid photo payload at index ${idx}.` });
          return;
        }
        const mimeType = typeof p.mimeType === 'string' ? p.mimeType.toLowerCase() : '';
        if (!ALLOWED_MIMES.has(mimeType)) {
          res.status(400).json({ error: `Unsupported image type for photo #${idx + 1}.` });
          return;
        }
        const base64 = typeof p.base64 === 'string' ? p.base64.trim() : '';
        if (base64.length < 100 || base64.length > MAX_IMAGE_BASE64_LEN || !/^[A-Za-z0-9+/=]+$/.test(base64)) {
          res.status(400).json({ error: `Invalid or oversized image data for photo #${idx + 1}.` });
          return;
        }
        sanitizedPhotos.push({
          index: idx,
          title: typeof p.title === 'string' ? p.title.slice(0, 80) : `Photo ${idx + 1}`,
          mimeType,
          base64,
          aspect: clamp(Number(p.aspect), 0.3, 3.5, 1.33),
        });
      }

      const contentBlocks: Array<
        | { type: 'text'; text: string }
        | { type: 'image'; mime_type: string; data: string }
      > = [
        {
          type: 'text',
          text:
            `You are a Structure-from-Motion (SfM) and dense neural correspondence solver (like LoFTR + SuperPoint + COLMAP bundle adjustment). ` +
            `Analyze all ${sanitizedPhotos.length} photos below (indices 0 to ${sanitizedPhotos.length - 1}). ` +
            `Capture pattern hint: "${mode}". ` +
            `Photos may be taken from wildly different angles, distances, portrait/landscape orientations, exposures, lighting, or times of day. ` +
            `Do NOT match two photos simply because they share the same style or building material — only pair photos that clearly show the SAME physical structure, window, skylight, doorway, arch, beam, wall corner, or object! ` +
            `Place all cameras accurately in 3D space (meters, Y up, eye level ~1.6m) so overlapping cameras point toward the SAME shared 3D landmark regions, rotating yawDeg and pitchDeg as needed (never force all cameras to look straight ahead if the photographer turned around or looked up at the roof). ` +
            `For every true overlapping pair (i < j), return 3 to 6 exact normalized pixel correspondences (ax, ay in [0..1] for photo i; bx, by in [0..1] for photo j, where (0,0) is top-left and (1,1) is bottom-right) locked onto the EXACT same physical corners or landmarks. Aim to form a well-connected graph covering as many photos as genuinely overlap.`,
        },
      ];

      for (const p of sanitizedPhotos) {
        contentBlocks.push({
          type: 'text',
          text: `Photo index ${p.index} ("${p.title}", aspect ratio ${p.aspect.toFixed(2)}):`,
        });
        contentBlocks.push({
          type: 'image',
          mime_type: p.mimeType,
          data: p.base64,
        });
      }

      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction:
          'You are an expert computer vision photogrammetry and neural feature-matching engine. Return accurate, geometrically consistent 3D camera poses and pixel-normalized landmark correspondences strictly as JSON matching the schema.',
        input: contentBlocks,
        generation_config: {
          thinking_level: 'medium',
        },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: NEURAL_MATCH_SCHEMA,
        },
        store: false,
      });

      const rawText = interaction.output_text?.trim();
      if (!rawText) {
        res.status(502).json({ error: 'Neural matcher returned an empty response.' });
        return;
      }

      const parsed = JSON.parse(rawText) as {
        sceneSummary?: string;
        poses?: Array<Record<string, unknown>>;
        pairs?: Array<Record<string, unknown>>;
      };

      const n = sanitizedPhotos.length;
      const poses = Array.isArray(parsed.poses)
        ? parsed.poses
            .map((pose) => {
              const index = Number(pose.index);
              if (!Number.isInteger(index) || index < 0 || index >= n) return null;
              return {
                index,
                x: clamp(Number(pose.x), -10, 10, 0),
                y: clamp(Number(pose.y), 0.2, 5.0, 1.6),
                z: clamp(Number(pose.z), -10, 10, 0),
                yawDeg: clamp(Number(pose.yawDeg), -180, 180, 0),
                pitchDeg: clamp(Number(pose.pitchDeg), -65, 65, 0),
                fovDeg: clamp(Number(pose.fovDeg), 35, 82, 52),
                confidence: clamp(Number(pose.confidence), 0, 1, 0.7),
                zone: typeof pose.zone === 'string' ? pose.zone.slice(0, 60) : '',
              };
            })
            .filter((v): v is NonNullable<typeof v> => v !== null)
        : [];

      const pairs = Array.isArray(parsed.pairs)
        ? parsed.pairs
            .map((pair) => {
              let i = Number(pair.i);
              let j = Number(pair.j);
              if (!Number.isInteger(i) || !Number.isInteger(j) || i < 0 || j < 0 || i >= n || j >= n || i === j) {
                return null;
              }
              const confidence = clamp(Number(pair.confidence), 0, 1, 0.5);
              if (confidence < 0.25) return null;

              const rawCorr = Array.isArray(pair.correspondences) ? pair.correspondences : [];
              let correspondences = rawCorr
                .map((c) => {
                  const rec = c as Record<string, unknown>;
                  return {
                    ax: clamp(Number(rec.ax), 0.02, 0.98, 0.5),
                    ay: clamp(Number(rec.ay), 0.02, 0.98, 0.5),
                    bx: clamp(Number(rec.bx), 0.02, 0.98, 0.5),
                    by: clamp(Number(rec.by), 0.02, 0.98, 0.5),
                    label: typeof rec.label === 'string' ? rec.label.slice(0, 48) : 'landmark',
                  };
                })
                .slice(0, 8);

              let shiftX = clamp(Number(pair.shiftX), -1, 1, 0);
              let shiftY = clamp(Number(pair.shiftY), -1, 1, 0);
              let yawDeltaDeg = clamp(Number(pair.yawDeltaDeg), -180, 180, 0);
              let pitchDeltaDeg = clamp(Number(pair.pitchDeltaDeg), -90, 90, 0);
              let scaleRatio = clamp(Number(pair.scaleRatio), 0.35, 3.0, 1);

              // Ensure canonical ordering i < j
              if (i > j) {
                const tmp = i;
                i = j;
                j = tmp;
                shiftX = -shiftX;
                shiftY = -shiftY;
                yawDeltaDeg = -yawDeltaDeg;
                pitchDeltaDeg = -pitchDeltaDeg;
                scaleRatio = scaleRatio > 0 ? 1 / scaleRatio : 1;
                correspondences = correspondences.map((c) => ({
                  ax: c.bx,
                  ay: c.by,
                  bx: c.ax,
                  by: c.ay,
                  label: c.label,
                }));
              }

              const sharedLandmarks = Array.isArray(pair.sharedLandmarks)
                ? pair.sharedLandmarks
                    .filter((s): s is string => typeof s === 'string')
                    .map((s) => s.slice(0, 48))
                    .slice(0, 5)
                : [];

              return {
                i,
                j,
                confidence,
                shiftX,
                shiftY,
                yawDeltaDeg,
                pitchDeltaDeg,
                scaleRatio,
                sharedLandmarks,
                correspondences,
              };
            })
            .filter((v): v is NonNullable<typeof v> => v !== null)
        : [];

      res.json({
        sceneSummary: typeof parsed.sceneSummary === 'string' ? parsed.sceneSummary.slice(0, 200) : '',
        poses,
        pairs,
      });
    } catch (err) {
      const { status, message } = extractErrorMessage(err);
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
        watch: null,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Photosynth server listening on http://localhost:${PORT}`);
  });
}

startServer();
