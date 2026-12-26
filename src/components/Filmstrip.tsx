/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import { CaptureMode, SynthPhoto } from '../types/synth';
import { audio } from '../utils/audio';
import {
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  Sliders,
  Maximize2,
  RotateCw,
  MoveRight,
  Search,
} from 'lucide-react';

interface FilmstripProps {
  photos: SynthPhoto[];
  activePhotoIndex: number;
  captureMode: CaptureMode;
  onSelectPhoto: (index: number) => void;
  onOpenDeepZoom: () => void;
  pointSize: number;
  onChangePointSize: (val: number) => void;
  transitionSpeed: number;
  onChangeTransitionSpeed: (val: number) => void;
  warpStrength: number;
  onChangeWarpStrength: (val: number) => void;
}

export const Filmstrip: React.FC<FilmstripProps> = ({
  photos,
  activePhotoIndex,
  captureMode,
  onSelectPhoto,
  onOpenDeepZoom,
  pointSize,
  onChangePointSize,
  transitionSpeed,
  onChangeTransitionSpeed,
  warpStrength,
  onChangeWarpStrength,
}) => {
  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const [isPlayingAutoTour, setIsPlayingAutoTour] = useState<boolean>(false);
  const [showSettings, setShowSettings] = useState<boolean>(false);

  // Auto-scroll active thumbnail into view
  useEffect(() => {
    if (scrollContainerRef.current) {
      const activeEl = scrollContainerRef.current.children[activePhotoIndex] as HTMLElement;
      if (activeEl) {
        activeEl.scrollIntoView({
          behavior: 'smooth',
          inline: 'center',
          block: 'nearest',
        });
      }
    }
  }, [activePhotoIndex]);

  // Auto-Tour timer
  useEffect(() => {
    if (!isPlayingAutoTour) return;
    const interval = setInterval(() => {
      onSelectPhoto((activePhotoIndex + 1) % photos.length);
      audio.playSwoosh();
    }, 3200);
    return () => clearInterval(interval);
  }, [isPlayingAutoTour, activePhotoIndex, photos.length, onSelectPhoto]);

  const handlePrev = () => {
    const nextIdx = (activePhotoIndex - 1 + photos.length) % photos.length;
    audio.playSwoosh();
    onSelectPhoto(nextIdx);
  };

  const handleNext = () => {
    const nextIdx = (activePhotoIndex + 1) % photos.length;
    audio.playSwoosh();
    onSelectPhoto(nextIdx);
  };

  const toggleAutoTour = () => {
    setIsPlayingAutoTour(!isPlayingAutoTour);
    audio.playKeypointChirp();
  };

  const activePhoto = photos[activePhotoIndex];

  return (
    <div className="relative flex flex-col items-center pointer-events-auto max-w-full">
      {/* Settings popover if opened */}
      {showSettings && (
        <div className="mb-2 p-3.5 rounded-2xl bg-slate-900/95 border border-white/10 shadow-2xl text-xs text-slate-300 flex items-center gap-5">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-white">Point Cloud Size:</span>
            <input
              type="range"
              min="1"
              max="8"
              step="0.5"
              value={pointSize}
              onChange={(e) => onChangePointSize(parseFloat(e.target.value))}
              className="w-24 accent-emerald-400 cursor-pointer"
            />
            <span className="font-mono text-emerald-400 tabular-nums">{pointSize}px</span>
          </div>

          <div className="w-[1px] h-4 bg-white/10" />

          <div className="flex items-center gap-2">
            <span className="font-semibold text-white">Flight Glide Speed:</span>
            <input
              type="range"
              min="2"
              max="8"
              step="0.5"
              value={transitionSpeed}
              onChange={(e) => onChangeTransitionSpeed(parseFloat(e.target.value))}
              className="w-20 accent-emerald-400 cursor-pointer"
            />
            <span className="font-mono text-emerald-400 tabular-nums">{transitionSpeed}x</span>
          </div>

          <div className="w-[1px] h-4 bg-white/10" />

          <div className="flex items-center gap-2" title="Photosynth-style elastic image warping toward matched tie-points and during transitions">
            <span className="font-semibold text-white">Dynamic Warp:</span>
            <input
              type="range"
              min="0"
              max="1.6"
              step="0.1"
              value={warpStrength}
              onChange={(e) => onChangeWarpStrength(parseFloat(e.target.value))}
              className="w-20 accent-cyan-400 cursor-pointer"
            />
            <span className="font-mono text-cyan-300 tabular-nums">{Math.round(warpStrength * 100)}%</span>
          </div>
        </div>
      )}

      {/* Main Glassmorphic Control Dock */}
      <div className="flex items-center gap-2 p-2 rounded-2xl bg-slate-900/92 border border-white/10 shadow-2xl max-w-[95vw]">
        {/* Playback & Step Controls */}
        <div className="flex items-center gap-1 shrink-0">
          <button
            onClick={handlePrev}
            className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Previous Vantage Point (Left Arrow)"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>

          <button
            onClick={toggleAutoTour}
            className={`p-2 rounded-xl transition-all ${
              isPlayingAutoTour
                ? 'bg-emerald-500 text-slate-950 shadow-md font-bold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800'
            }`}
            title={isPlayingAutoTour ? 'Pause Spatial Auto-Tour' : 'Start Spatial Auto-Tour'}
          >
            {isPlayingAutoTour ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
          </button>

          <button
            onClick={handleNext}
            className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Next Vantage Point (Right Arrow)"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>

        <div className="w-[1px] h-6 bg-white/10 shrink-0" />

        {/* Thumbnail Carousel */}
        <div
          ref={scrollContainerRef}
          className="flex items-center gap-2 overflow-x-auto py-1 px-1 max-w-[55vw] scrollbar-thin scrollbar-thumb-slate-700"
        >
          {photos.map((photo, idx) => {
            const isActive = idx === activePhotoIndex;
            return (
              <div
                key={photo.id}
                onClick={() => {
                  if (!isActive) {
                    audio.playSwoosh();
                    onSelectPhoto(idx);
                  }
                }}
                className={`relative shrink-0 rounded-lg overflow-hidden cursor-pointer transition-all duration-200 border ${
                  isActive
                    ? 'border-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.4)] scale-105 z-10'
                    : 'border-white/10 opacity-70 hover:opacity-100 hover:border-emerald-400/50'
                }`}
              >
                <img
                  src={photo.thumbnailUrl}
                  alt={photo.title}
                  className="w-16 h-12 object-cover block"
                />
                <div className="absolute bottom-0 inset-x-0 bg-black/60 text-[9px] text-white text-center py-0.5 truncate px-1">
                  #{idx + 1}
                </div>
              </div>
            );
          })}
        </div>

        <div className="w-[1px] h-6 bg-white/10 shrink-0" />

        {/* Active Photo Info & DeepZoom launcher */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => {
              audio.playKeypointChirp();
              onOpenDeepZoom();
            }}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/40 text-emerald-300 text-xs font-semibold transition-all shadow-sm"
            title="DeepZoom High-Resolution Inspection"
          >
            <Search className="w-3.5 h-3.5" />
            <span>DeepZoom</span>
          </button>

          <button
            onClick={() => setShowSettings(!showSettings)}
            className={`p-2 rounded-xl transition-all ${
              showSettings ? 'bg-slate-800 text-emerald-400' : 'text-slate-400 hover:text-white hover:bg-slate-800'
            }`}
            title="Rendering & Camera Settings"
          >
            <Sliders className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
};
