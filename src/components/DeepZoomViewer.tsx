/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import { ManualTiePoint, SynthPhoto } from '../types/synth';
import { audio } from '../utils/audio';
import { ZoomIn, ZoomOut, RotateCcw, Crosshair, ArrowLeft, Layers } from 'lucide-react';

interface DeepZoomViewerProps {
  photo: SynthPhoto;
  allPhotos: SynthPhoto[];
  tiePoints?: ManualTiePoint[];
  onSelectPhoto: (index: number) => void;
  onOpenManualMatch?: () => void;
  onExit: () => void;
}

export const DeepZoomViewer: React.FC<DeepZoomViewerProps> = ({
  photo,
  allPhotos,
  tiePoints = [],
  onSelectPhoto,
  onOpenManualMatch,
  onExit,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState<number>(1.0);
  const [offset, setOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const dragStart = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const [showKeypoints, setShowKeypoints] = useState<boolean>(true);
  const [showOverlaps, setShowOverlaps] = useState<boolean>(true);

  // Reset transform when photo changes
  useEffect(() => {
    setScale(1.0);
    setOffset({ x: 0, y: 0 });
  }, [photo]);

  const handleZoom = (factor: number, centerX?: number, centerY?: number) => {
    setScale((prev) => {
      const next = Math.max(0.8, Math.min(6.0, prev * factor));
      audio.playKeypointChirp();
      return next;
    });
  };

  const handleReset = () => {
    setScale(1.0);
    setOffset({ x: 0, y: 0 });
    audio.playKeypointChirp();
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.85;
    handleZoom(factor);
  };

  const handleMouseDown = (e: React.MouseEvent) => {
    setIsDragging(true);
    dragStart.current = { x: e.clientX - offset.x, y: e.clientY - offset.y };
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isDragging) return;
    setOffset({
      x: e.clientX - dragStart.current.x,
      y: e.clientY - dragStart.current.y,
    });
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  const handleDoubleClick = (e: React.MouseEvent) => {
    if (scale > 2.0) {
      handleReset();
    } else {
      handleZoom(2.2);
    }
  };

  // Find neighbor photos
  const neighborPhotos = photo.neighbors
    .map((id) => allPhotos.find((p) => p.id === id))
    .filter((p): p is SynthPhoto => !!p);

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full bg-[#050811] overflow-hidden select-none flex items-center justify-center cursor-grab active:cursor-grabbing"
      onWheel={handleWheel}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
      onDoubleClick={handleDoubleClick}
    >
      {/* Top Banner Navigation & Status */}
      <div className="absolute top-4 left-6 z-30 flex items-center gap-3">
        <button
          onClick={() => {
            audio.playSwoosh();
            onExit();
          }}
          className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900/80 hover:bg-slate-800 text-slate-200 border border-white/10 backdrop-blur-md transition-all text-xs font-semibold shadow-lg group"
        >
          <ArrowLeft className="w-4 h-4 text-emerald-400 group-hover:-translate-x-0.5 transition-transform" />
          <span>Return to 3D Space</span>
        </button>

        <div className="px-3.5 py-2 rounded-xl bg-slate-900/70 border border-white/10 backdrop-blur-md text-xs text-slate-300 flex items-center gap-2">
          <span className="font-semibold text-white">{photo.title}</span>
          <span className="text-slate-500">·</span>
          <span className="text-emerald-400 font-mono tabular-nums">{Math.round(scale * 100)}% Seadragon Zoom</span>
        </div>
      </div>

      {/* Floating Toolbar Controls */}
      <div className="absolute top-4 right-6 z-30 flex items-center gap-2">
        <button
          onClick={() => setShowKeypoints(!showKeypoints)}
          className={`flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium backdrop-blur-md transition-all ${
            showKeypoints
              ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40 shadow-sm'
              : 'bg-slate-900/80 text-slate-400 border-white/10 hover:text-white'
          }`}
          title="Toggle Interest Point Features"
        >
          <Crosshair className="w-3.5 h-3.5" />
          <span>Feature Points ({photo.keypoints.length})</span>
        </button>

        <button
          onClick={() => setShowOverlaps(!showOverlaps)}
          className={`flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium backdrop-blur-md transition-all ${
            showOverlaps
              ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40 shadow-sm'
              : 'bg-slate-900/80 text-slate-400 border-white/10 hover:text-white'
          }`}
          title="Toggle Overlapping Photos Overlay"
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Neighbor Overlaps ({neighborPhotos.length})</span>
        </button>

        {onOpenManualMatch && (
          <button
            onClick={onOpenManualMatch}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl border border-amber-400/40 bg-amber-950/60 hover:bg-amber-900/60 text-amber-200 text-xs font-semibold backdrop-blur-md transition-all"
            title="Open side-by-side manual numbered point matching studio"
          >
            <Crosshair className="w-3.5 h-3.5 text-amber-400" />
            <span>Match Points</span>
          </button>
        )}

        <div className="flex items-center bg-slate-900/80 rounded-xl border border-white/10 p-1 backdrop-blur-md">
          <button
            onClick={() => handleZoom(1.3)}
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Zoom In"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={() => handleZoom(0.77)}
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Zoom Out"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <button
            onClick={handleReset}
            className="p-1.5 rounded-lg text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Reset Zoom & Pan"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Main High-Resolution Photo Surface */}
      <div
        className="relative transition-transform duration-75 ease-out shadow-2xl rounded-sm max-w-[85vw] max-h-[80vh]"
        style={{
          transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
          transformOrigin: 'center center',
        }}
      >
        <img
          src={photo.url}
          alt={photo.title}
          className="rounded-sm block object-contain pointer-events-none select-none max-h-[75vh]"
          draggable={false}
        />

        {/* Overlapping Feature Points (Simulated SIFT/Harris Interest Points) */}
        {showKeypoints && (
          <div className="absolute inset-0 pointer-events-none">
            {photo.keypoints.slice(0, 400).map((kp, idx) => (
              <div
                key={idx}
                className="absolute w-2 h-2 -ml-1 -mt-1 rounded-full border border-emerald-400/80 bg-emerald-400/30"
                style={{
                  left: `${kp.x * 100}%`,
                  top: `${kp.y * 100}%`,
                }}
              >
                <div className="absolute inset-0 m-auto w-0.5 h-0.5 bg-white rounded-full" />
              </div>
            ))}
          </div>
        )}

        {/* Numbered Manual Tie-Point Badges */}
        {tiePoints.length > 0 && (
          <div className="absolute inset-0 pointer-events-none">
            {tiePoints.map((tp) => {
              const obs = tp.observations.find((o) => o.photoId === photo.id);
              if (!obs) return null;
              return (
                <div
                  key={tp.id}
                  style={{
                    left: `${obs.x * 100}%`,
                    top: `${obs.y * 100}%`,
                    backgroundColor: tp.color,
                  }}
                  className="absolute -translate-x-1/2 -translate-y-1/2 w-5 h-5 rounded-full border-2 border-slate-950 text-slate-950 text-[10px] font-black flex items-center justify-center shadow-lg z-30"
                  title={`#${tp.number}${tp.label ? ` — ${tp.label}` : ''}`}
                >
                  {tp.number}
                </div>
              );
            })}
          </div>
        )}

        {/* Overlapping Neighbor Photo Pins & Matched Correspondence Markers */}
        {showOverlaps && neighborPhotos.length > 0 && (
          <div className="absolute inset-0 pointer-events-auto">
            {/* Exact matched correspondence anchors across overlapping neighbors */}
            {photo.overlaps?.flatMap((ov, ovIdx) =>
              (ov.correspondences || []).slice(0, 6).map((c, ci) => (
                <div
                  key={`corr-${ovIdx}-${ci}`}
                  className="absolute w-3 h-3 -ml-1.5 -mt-1.5 rounded-sm rotate-45 border border-cyan-300 bg-cyan-400/35 pointer-events-none"
                  style={{
                    left: `${c.ax * 100}%`,
                    top: `${c.ay * 100}%`,
                  }}
                  title={c.label || 'Matched landmark'}
                />
              ))
            )}

            {neighborPhotos.map((nbr, i) => {
              const overlap = photo.overlaps?.find((o) => o.neighborId === nbr.id);
              const rawX = overlap ? overlap.anchorX * 100 : 18 + ((i + 1) * 64) / (neighborPhotos.length + 1);
              const rawY = overlap ? overlap.anchorY * 100 : 80;
              const pinX = Math.max(12, Math.min(88, rawX));
              const pinY = Math.max(14, Math.min(86, rawY));
              const confPct = overlap?.confidence ? Math.round(overlap.confidence * 100) : null;
              const landmarkHint = overlap?.sharedLandmarks?.[0];
              return (
                <div
                  key={nbr.id}
                  onClick={(e) => {
                    e.stopPropagation();
                    audio.playSwoosh();
                    onSelectPhoto(nbr.index);
                  }}
                  className="absolute cursor-pointer transform -translate-x-1/2 -translate-y-1/2 group z-20"
                  style={{ left: `${pinX}%`, top: `${pinY}%` }}
                >
                  <div className="p-1 rounded-lg bg-slate-900/95 border border-cyan-400/70 shadow-xl group-hover:scale-110 transition-transform max-w-[104px]">
                    <img
                      src={nbr.thumbnailUrl}
                      alt={nbr.title}
                      className="w-20 h-12 object-cover rounded border border-white/20 mx-auto"
                    />
                    <div className="mt-1 text-[9px] text-cyan-300 font-medium text-center truncate">
                      {nbr.title}
                    </div>
                    <div className="text-[8px] font-mono text-emerald-300 text-center">
                      {confPct !== null ? `${confPct}% overlap` : overlap ? `${overlap.matchCount} matches` : 'linked'}
                    </div>
                    {landmarkHint && (
                      <div className="text-[8px] text-slate-300 text-center truncate" title={overlap?.sharedLandmarks?.join(', ')}>
                        {landmarkHint}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Bottom Zoom & DeepZoom Tips Bar */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 z-30 px-4 py-2 rounded-xl bg-slate-900/80 border border-white/10 backdrop-blur-md text-[11px] text-slate-400 flex items-center gap-4">
        <span>Scroll mouse wheel or pinch to zoom</span>
        <span className="text-slate-600">·</span>
        <span>Drag to pan high-res surface</span>
        <span className="text-slate-600">·</span>
        <span>Double-click to toggle 2x zoom</span>
      </div>
    </div>
  );
};
