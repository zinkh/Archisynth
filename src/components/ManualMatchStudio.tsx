/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ManualTiePoint, SynthDataset, SynthPhoto } from '../types/synth';
import { TIE_POINT_PALETTE } from '../utils/manualTiePointSolver';
import { audio } from '../utils/audio';
import {
  X,
  Plus,
  Trash2,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  CheckCircle2,
  Wand2,
  RotateCcw,
} from 'lucide-react';

interface ManualMatchStudioProps {
  isOpen: boolean;
  dataset: SynthDataset;
  initialLeftIndex?: number;
  initialRightIndex?: number;
  onClose: () => void;
  onApplySolve: (tiePoints: ManualTiePoint[]) => void;
}

interface PaneViewport {
  scale: number;
  panX: number;
  panY: number;
}

const DEFAULT_VP: PaneViewport = { scale: 1, panX: 0, panY: 0 };

interface PhotoMatchPaneProps {
  side: 'left' | 'right';
  photo: SynthPhoto;
  allPhotos: SynthPhoto[];
  onChangeIndex: (idx: number) => void;
  tiePoints: ManualTiePoint[];
  activeTiePointId: string | null;
  onPlaceObservation: (photoId: string, x: number, y: number) => void;
  onSelectTiePoint: (id: string) => void;
}

const PhotoMatchPane: React.FC<PhotoMatchPaneProps> = ({
  side,
  photo,
  allPhotos,
  onChangeIndex,
  tiePoints,
  activeTiePointId,
  onPlaceObservation,
  onSelectTiePoint,
}) => {
  const [vp, setVp] = useState<PaneViewport>(DEFAULT_VP);
  const imgRef = useRef<HTMLImageElement>(null);
  const draggingPinRef = useRef<string | null>(null);
  const panningRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);
  const movedDuringDragRef = useRef<boolean>(false);

  useEffect(() => {
    setVp(DEFAULT_VP);
  }, [photo.id]);

  const pinCountOnPhoto = useMemo(
    () => tiePoints.filter((tp) => tp.observations.some((o) => o.photoId === photo.id)).length,
    [tiePoints, photo.id]
  );

  const clientToNormalized = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const img = imgRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const x = Math.max(0.01, Math.min(0.99, (clientX - rect.left) / rect.width));
    const y = Math.max(0.01, Math.min(0.99, (clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    setVp((prev) => ({
      ...prev,
      scale: Math.max(1, Math.min(4.5, prev.scale * factor)),
    }));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    movedDuringDragRef.current = false;
    if (e.button === 1 || e.button === 2 || e.shiftKey) {
      e.preventDefault();
      panningRef.current = {
        startX: e.clientX,
        startY: e.clientY,
        origX: vp.panX,
        origY: vp.panY,
      };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const pan = panningRef.current;
    if (pan) {
      const dx = e.clientX - pan.startX;
      const dy = e.clientY - pan.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) movedDuringDragRef.current = true;
      const nextPanX = pan.origX + dx;
      const nextPanY = pan.origY + dy;
      setVp((prev) => ({
        ...prev,
        panX: nextPanX,
        panY: nextPanY,
      }));
      return;
    }

    const activeDragPin = draggingPinRef.current;
    if (activeDragPin) {
      movedDuringDragRef.current = true;
      const norm = clientToNormalized(e.clientX, e.clientY);
      if (norm) {
        onSelectTiePoint(activeDragPin);
        onPlaceObservation(photo.id, norm.x, norm.y);
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (panningRef.current) {
      panningRef.current = null;
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    }
    if (draggingPinRef.current) {
      draggingPinRef.current = null;
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    }
  };

  const handleImageClick = (e: React.MouseEvent<HTMLImageElement>) => {
    if (movedDuringDragRef.current || e.button !== 0 || !activeTiePointId) return;
    const norm = clientToNormalized(e.clientX, e.clientY);
    if (norm) {
      audio.playKeypointChirp();
      onPlaceObservation(photo.id, norm.x, norm.y);
    }
  };

  return (
    <div className="flex flex-col flex-1 min-w-0 bg-[#070b14] rounded-2xl border border-white/10 overflow-hidden">
      {/* Pane Header */}
      <div className="flex items-center justify-between gap-2 px-3 py-2 bg-slate-900/90 border-b border-white/10">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="text-[10px] font-bold uppercase tracking-wider px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 shrink-0">
            {side === 'left' ? 'A' : 'B'}
          </span>
          <button
            type="button"
            onClick={() => onChangeIndex((photo.index - 1 + allPhotos.length) % allPhotos.length)}
            className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white transition-colors shrink-0"
            title="Previous photo"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <select
            value={photo.index}
            onChange={(e) => onChangeIndex(Number(e.target.value))}
            className="bg-slate-950 border border-white/10 rounded-lg px-2 py-1 text-xs text-white max-w-[180px] truncate focus:outline-none focus:border-emerald-500/50"
          >
            {allPhotos.map((p) => {
              const count = tiePoints.filter((tp) =>
                tp.observations.some((o) => o.photoId === p.id)
              ).length;
              return (
                <option key={p.id} value={p.index}>
                  #{p.index + 1} {p.title} {count > 0 ? `(${count} pts)` : ''}
                </option>
              );
            })}
          </select>
          <button
            type="button"
            onClick={() => onChangeIndex((photo.index + 1) % allPhotos.length)}
            className="p-1 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white transition-colors shrink-0"
            title="Next photo"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-[10px] font-mono text-emerald-300 bg-emerald-500/10 border border-emerald-500/25 px-2 py-0.5 rounded">
            {pinCountOnPhoto} pins
          </span>
          {vp.scale > 1 && (
            <button
              type="button"
              onClick={() => setVp(DEFAULT_VP)}
              className="p-1 rounded text-slate-400 hover:text-white hover:bg-slate-800"
              title="Reset zoom"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Interactive Image Surface */}
      <div
        className="relative flex-1 min-h-0 flex items-center justify-center overflow-hidden bg-[#04070d] p-2 cursor-crosshair select-none"
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onContextMenu={(e) => e.preventDefault()}
      >
        <div
          className="relative inline-block max-w-full max-h-full"
          style={{
            transform: `translate(${vp.panX}px, ${vp.panY}px) scale(${vp.scale})`,
            transformOrigin: 'center center',
          }}
        >
          <img
            ref={imgRef}
            src={photo.url}
            alt={photo.title}
            draggable={false}
            onClick={handleImageClick}
            className="block max-h-[54vh] max-w-full w-auto h-auto object-contain rounded border border-white/10"
          />

          {/* Numbered Tie-Point Pins */}
          {tiePoints.map((tp) => {
            const obs = tp.observations.find((o) => o.photoId === photo.id);
            if (!obs) return null;
            const isSelected = tp.id === activeTiePointId;
            return (
              <div
                key={tp.id}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  movedDuringDragRef.current = false;
                  draggingPinRef.current = tp.id;
                  onSelectTiePoint(tp.id);
                  (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectTiePoint(tp.id);
                }}
                style={{
                  left: `${obs.x * 100}%`,
                  top: `${obs.y * 100}%`,
                  borderColor: tp.color,
                  backgroundColor: isSelected ? tp.color : 'rgba(7, 11, 20, 0.88)',
                  color: isSelected ? '#050811' : tp.color,
                }}
                className={`absolute -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full border-2 flex items-center justify-center text-[10px] font-black shadow-lg cursor-grab active:cursor-grabbing transition-transform ${
                  isSelected ? 'scale-125 z-20 ring-2 ring-white/80' : 'hover:scale-110 z-10'
                }`}
                title={`#${tp.number}${tp.label ? ` — ${tp.label}` : ''} (drag to fine-tune)`}
              >
                {tp.number}
              </div>
            );
          })}
        </div>

        <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded bg-slate-950/85 border border-white/10 text-[10px] text-slate-400 pointer-events-none">
          {Math.round(vp.scale * 100)}% · Click to place · Drag pin to adjust · Wheel to zoom
        </div>
      </div>
    </div>
  );
};

export const ManualMatchStudio: React.FC<ManualMatchStudioProps> = ({
  isOpen,
  dataset,
  initialLeftIndex = 0,
  initialRightIndex = 1,
  onClose,
  onApplySolve,
}) => {
  const [tiePoints, setTiePoints] = useState<ManualTiePoint[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [leftIdx, setLeftIdx] = useState<number>(initialLeftIndex);
  const [rightIdx, setRightIdx] = useState<number>(
    dataset.photos.length > 1 ? Math.min(initialRightIndex, dataset.photos.length - 1) : 0
  );

  // Sync tie-points when studio opens
  useEffect(() => {
    if (!isOpen) return;
    const existing = (dataset.tiePoints || []).map((tp) => ({
      ...tp,
      observations: tp.observations.map((o) => ({ ...o })),
    }));

    if (existing.length > 0) {
      setTiePoints(existing);
      setActiveId(existing[0].id);
    } else {
      const first: ManualTiePoint = {
        id: `tp-${Date.now()}-1`,
        number: 1,
        label: '',
        color: TIE_POINT_PALETTE[0],
        observations: [],
      };
      setTiePoints([first]);
      setActiveId(first.id);
    }

    const safeLeft = Math.max(0, Math.min(dataset.photos.length - 1, initialLeftIndex));
    const safeRight =
      dataset.photos.length > 1
        ? safeLeft === 0
          ? 1
          : 0
        : 0;
    setLeftIdx(safeLeft);
    setRightIdx(safeRight);
  }, [isOpen, dataset, initialLeftIndex, initialRightIndex]);

  const activePoint = useMemo(
    () => tiePoints.find((tp) => tp.id === activeId) || null,
    [tiePoints, activeId]
  );

  const matchedPairCount = useMemo(() => {
    const pairs = new Set<string>();
    tiePoints.forEach((tp) => {
      for (let i = 0; i < tp.observations.length; i++) {
        for (let j = i + 1; j < tp.observations.length; j++) {
          const a = tp.observations[i].photoId;
          const b = tp.observations[j].photoId;
          if (a !== b) pairs.add(a < b ? `${a}|${b}` : `${b}|${a}`);
        }
      }
    });
    return pairs.size;
  }, [tiePoints]);

  if (!isOpen) return null;

  const leftPhoto = dataset.photos[leftIdx] || dataset.photos[0];
  const rightPhoto = dataset.photos[rightIdx] || dataset.photos[0];

  const handleAddPoint = () => {
    const nextNum = tiePoints.reduce((max, tp) => Math.max(max, tp.number), 0) + 1;
    const nextTp: ManualTiePoint = {
      id: `tp-${Date.now()}-${nextNum}`,
      number: nextNum,
      label: '',
      color: TIE_POINT_PALETTE[(nextNum - 1) % TIE_POINT_PALETTE.length],
      observations: [],
    };
    setTiePoints((prev) => [...prev, nextTp]);
    setActiveId(nextTp.id);
    audio.playKeypointChirp();
  };

  const handleDeletePoint = (id: string) => {
    setTiePoints((prev) => {
      const remaining = prev.filter((tp) => tp.id !== id);
      if (activeId === id) {
        setActiveId(remaining[0]?.id || null);
      }
      return remaining;
    });
  };

  const handlePlaceObservation = (photoId: string, x: number, y: number) => {
    if (!activeId) return;
    setTiePoints((prev) =>
      prev.map((tp) => {
        if (tp.id !== activeId) return tp;
        const others = tp.observations.filter((o) => o.photoId !== photoId);
        return {
          ...tp,
          observations: [...others, { photoId, x, y }],
        };
      })
    );
  };

  const handleUpdateLabel = (id: string, label: string) => {
    setTiePoints((prev) =>
      prev.map((tp) => (tp.id === id ? { ...tp, label: label.slice(0, 40) } : tp))
    );
  };

  // Seed numbered points from any existing auto-detected correspondences between Left and Right photo
  const handleAutoSeedPair = () => {
    const ov = leftPhoto.overlaps?.find((o) => o.neighborId === rightPhoto.id);
    if (!ov || !ov.correspondences || ov.correspondences.length === 0) {
      audio.playKeypointChirp();
      return;
    }

    let nextNum = tiePoints.reduce((max, tp) => Math.max(max, tp.number), 0) + 1;
    const seeded: ManualTiePoint[] = ov.correspondences.slice(0, 5).map((c) => {
      const num = nextNum++;
      return {
        id: `tp-${Date.now()}-${num}`,
        number: num,
        label: c.label || '',
        color: TIE_POINT_PALETTE[(num - 1) % TIE_POINT_PALETTE.length],
        observations: [
          { photoId: leftPhoto.id, x: c.ax, y: c.ay },
          { photoId: rightPhoto.id, x: c.bx, y: c.by },
        ],
      };
    });

    // Drop any completely empty initial placeholder before appending seeded points
    const nonEmpty = tiePoints.filter((tp) => tp.observations.length > 0);
    const merged = [...nonEmpty, ...seeded];
    setTiePoints(merged);
    if (seeded.length > 0) setActiveId(seeded[0].id);
    audio.playModeChime();
  };

  const handleClearAll = () => {
    const first: ManualTiePoint = {
      id: `tp-${Date.now()}-1`,
      number: 1,
      label: '',
      color: TIE_POINT_PALETTE[0],
      observations: [],
    };
    setTiePoints([first]);
    setActiveId(first.id);
  };

  const validSolveCount = tiePoints.filter((tp) => tp.observations.length >= 2).length;
  const hasAutoCorrOnPair = Boolean(
    leftPhoto.overlaps?.find((o) => o.neighborId === rightPhoto.id)?.correspondences?.length
  );

  return (
    <div className="fixed inset-0 z-50 flex flex-col bg-[#050811]/98 p-4 gap-3 select-none">
      {/* Studio Header */}
      <div className="flex items-center justify-between gap-4 px-4 py-2.5 rounded-2xl bg-slate-900/90 border border-white/10">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-8 h-8 rounded-xl bg-amber-500/15 border border-amber-400/40 flex items-center justify-center shrink-0">
            <Crosshair className="w-4 h-4 text-amber-400" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm font-bold text-white truncate">
              Manual Tie-Point &amp; Numbering Studio
            </h2>
            <p className="text-[11px] text-slate-400 truncate">
              Pick a numbered point, then click the exact same corner in both photos to lock alignment
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {hasAutoCorrOnPair && (
            <button
              type="button"
              onClick={handleAutoSeedPair}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-cyan-500/30 text-cyan-300 text-xs font-semibold transition-colors whitespace-nowrap"
              title="Import existing automatic matches between Photo A and Photo B so you can correct them"
            >
              <Wand2 className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Import Auto Pins</span>
            </button>
          )}
          <button
            type="button"
            onClick={handleClearAll}
            className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 border border-white/10 text-slate-300 text-xs font-medium transition-colors whitespace-nowrap"
          >
            Clear All
          </button>
          <button
            type="button"
            onClick={() => {
              audio.playModeChime();
              onApplySolve(tiePoints.filter((tp) => tp.observations.length > 0));
            }}
            disabled={validSolveCount === 0}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 text-xs font-bold shadow-lg shadow-emerald-500/20 disabled:opacity-40 disabled:cursor-not-allowed transition-all whitespace-nowrap"
          >
            <CheckCircle2 className="w-4 h-4" />
            <span>Solve &amp; Align 3D ({validSolveCount})</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-xl text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            title="Close studio"
          >
            <X className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Point Numbering Palette */}
      <div className="flex items-center justify-between gap-3 px-4 py-2 rounded-2xl bg-slate-900/75 border border-white/10 overflow-x-auto">
        <div className="flex items-center gap-2 min-w-0">
          <span className="text-[11px] font-semibold text-slate-400 shrink-0">Points:</span>
          {tiePoints.map((tp) => {
            const isSelected = tp.id === activeId;
            return (
              <div
                key={tp.id}
                className={`flex items-center gap-1.5 pl-1 pr-1.5 py-1 rounded-xl border text-xs transition-all shrink-0 cursor-pointer ${
                  isSelected
                    ? 'bg-slate-800 border-white/40 text-white shadow-md'
                    : 'bg-slate-950/80 border-white/10 text-slate-300 hover:border-white/25'
                }`}
                onClick={() => {
                  setActiveId(tp.id);
                  audio.playKeypointChirp();
                }}
              >
                <span
                  className="w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-black text-slate-950"
                  style={{ backgroundColor: tp.color }}
                >
                  {tp.number}
                </span>
                <span className="text-[10px] font-mono text-slate-400">
                  {tp.observations.length}v
                </span>
                {tiePoints.length > 1 && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeletePoint(tp.id);
                    }}
                    className="p-0.5 rounded hover:bg-rose-500/20 text-slate-500 hover:text-rose-400"
                    title="Delete tie-point"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                )}
              </div>
            );
          })}

          <button
            type="button"
            onClick={handleAddPoint}
            className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-300 text-xs font-semibold shrink-0 transition-colors"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>New Point</span>
          </button>
        </div>

        {activePoint && (
          <div className="flex items-center gap-2 shrink-0">
            <span
              className="text-[10px] font-black px-1.5 py-0.5 rounded text-slate-950"
              style={{ backgroundColor: activePoint.color }}
            >
              #{activePoint.number}
            </span>
            <input
              type="text"
              value={activePoint.label || ''}
              onChange={(e) => handleUpdateLabel(activePoint.id, e.target.value)}
              placeholder="Label (e.g. Door top-left)"
              className="w-44 px-2.5 py-1 rounded-lg bg-slate-950 border border-white/10 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500/50"
            />
          </div>
        )}
      </div>

      {/* Dual Side-by-Side Photo Matching Panes */}
      <div className="flex flex-col md:flex-row gap-3 flex-1 min-h-0">
        <PhotoMatchPane
          side="left"
          photo={leftPhoto}
          allPhotos={dataset.photos}
          onChangeIndex={setLeftIdx}
          tiePoints={tiePoints}
          activeTiePointId={activeId}
          onPlaceObservation={handlePlaceObservation}
          onSelectTiePoint={setActiveId}
        />
        <PhotoMatchPane
          side="right"
          photo={rightPhoto}
          allPhotos={dataset.photos}
          onChangeIndex={setRightIdx}
          tiePoints={tiePoints}
          activeTiePointId={activeId}
          onPlaceObservation={handlePlaceObservation}
          onSelectTiePoint={setActiveId}
        />
      </div>

      {/* Bottom Summary Strip */}
      <div className="flex items-center justify-between px-4 py-2 rounded-xl bg-slate-900/70 border border-white/10 text-[11px] text-slate-400">
        <div>
          <span className="text-white font-semibold">{validSolveCount}</span> multi-view tie-points ·{' '}
          <span className="text-emerald-300 font-semibold">{matchedPairCount}</span> locked photo pairs
        </div>
        <div>
          Tip: Add at least <span className="text-amber-300 font-semibold">2–3 numbered points</span> on distinct corners (doorframe, window, beam) to lock scale and angle accurately.
        </div>
      </div>
    </div>
  );
};
