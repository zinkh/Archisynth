/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import { SynthDataset } from '../types/synth';
import { audio } from '../utils/audio';
import { ArrowLeft, Grid, Search, SlidersHorizontal, Sparkles } from 'lucide-react';

interface GridWallViewProps {
  dataset: SynthDataset;
  activePhotoIndex: number;
  onSelectPhoto: (index: number) => void;
  onExit: () => void;
}

export const GridWallView: React.FC<GridWallViewProps> = ({
  dataset,
  activePhotoIndex,
  onSelectPhoto,
  onExit,
}) => {
  const [search, setSearch] = useState<string>('');
  const [gridSize, setGridSize] = useState<'compact' | 'standard' | 'large'>('standard');

  const filteredPhotos = dataset.photos.filter((p) =>
    p.title.toLowerCase().includes(search.toLowerCase()) ||
    `#${p.index + 1}`.includes(search)
  );

  const gridClass =
    gridSize === 'compact'
      ? 'grid-cols-4 sm:grid-cols-6 md:grid-cols-8 lg:grid-cols-10 gap-2'
      : gridSize === 'large'
      ? 'grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4'
      : 'grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3';

  return (
    <div className="relative w-full h-full bg-[#060912] overflow-y-auto p-6 text-slate-100">
      {/* Header Bar */}
      <div className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-4 pb-4 mb-6 border-b border-white/10 bg-[#060912]/90 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <button
            onClick={() => {
              audio.playSwoosh();
              onExit();
            }}
            className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900/90 hover:bg-slate-800 text-slate-200 border border-white/10 transition-all text-xs font-semibold shadow-md group"
          >
            <ArrowLeft className="w-4 h-4 text-emerald-400 group-hover:-translate-x-0.5 transition-transform" />
            <span>Return to 3D View</span>
          </button>

          <div>
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Grid className="w-4 h-4 text-emerald-400" />
              <span>Photo Wall Matrix</span>
            </h2>
            <div className="text-xs text-slate-400">
              {dataset.photos.length} photographs mapped in spatial bundle
            </div>
          </div>
        </div>

        {/* Search & Grid Density Controls */}
        <div className="flex items-center gap-3">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              placeholder="Filter photos..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-900 border border-white/10 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500/50 w-44"
            />
          </div>

          <div className="flex items-center p-1 rounded-lg bg-slate-900 border border-white/10 text-xs text-slate-400">
            {(['compact', 'standard', 'large'] as const).map((size) => (
              <button
                key={size}
                onClick={() => {
                  setGridSize(size);
                  audio.playKeypointChirp();
                }}
                className={`px-2.5 py-1 rounded capitalize font-medium transition-all ${
                  gridSize === size
                    ? 'bg-emerald-500/20 text-emerald-400 shadow-sm'
                    : 'hover:text-white'
                }`}
              >
                {size}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Photo Matrix Grid */}
      <div className={`grid ${gridClass} pb-20`}>
        {filteredPhotos.map((photo) => {
          const isActive = photo.index === activePhotoIndex;
          return (
            <div
              key={photo.id}
              onClick={() => {
                audio.playSwoosh();
                onSelectPhoto(photo.index);
                onExit();
              }}
              className={`group relative rounded-lg overflow-hidden cursor-pointer transition-all duration-200 border ${
                isActive
                  ? 'border-emerald-400 shadow-[0_0_15px_rgba(52,211,153,0.3)] scale-[1.02]'
                  : 'border-white/10 hover:border-emerald-400/60 hover:scale-[1.01]'
              } bg-slate-900/60`}
            >
              <div className="aspect-[4/3] w-full overflow-hidden bg-slate-950 relative">
                <img
                  src={photo.thumbnailUrl}
                  alt={photo.title}
                  className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                  loading="lazy"
                />

                {/* Overlaid index badge */}
                <div className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] font-mono text-white backdrop-blur-sm">
                  #{photo.index + 1}
                </div>

                {isActive && (
                  <div className="absolute bottom-1.5 right-1.5 px-2 py-0.5 rounded bg-emerald-500 text-[10px] font-semibold text-slate-950 flex items-center gap-1 shadow-md">
                    <Sparkles className="w-2.5 h-2.5" />
                    <span>Active</span>
                  </div>
                )}
              </div>

              {/* Title and metadata */}
              <div className="p-2 text-left">
                <div className="text-xs font-semibold text-slate-200 truncate group-hover:text-emerald-400 transition-colors">
                  {photo.title}
                </div>
                <div className="text-[10px] text-slate-400 flex items-center justify-between mt-0.5">
                  <span>{photo.keypoints.length} features</span>
                  <span className="font-mono text-slate-500">{photo.captureTime || '1/250s'}</span>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
