/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import { CaptureMode, SynthDataset, ViewMode } from '../types/synth';
import { audio } from '../utils/audio';
import {
  Sparkles,
  Plus,
  Compass,
  Layers,
  Info,
  Maximize2,
  RotateCw,
  MoveRight,
  ChevronDown,
  Keyboard,
  X,
  Network,
  Save,
  Check,
  ImagePlus,
  Trash2,
  Brain,
  Loader2,
  Crosshair,
} from 'lucide-react';

interface SynthHUDProps {
  currentDataset: SynthDataset;
  allDatasets: SynthDataset[];
  savedProjectIds: Set<string>;
  onSelectDataset: (id: string) => void;
  onOpenUploadModal: () => void;
  onOpenAddPhotos: () => void;
  onOpenManualMatch: () => void;
  onSaveProject: (dataset: SynthDataset) => void;
  onDeleteProject: (id: string) => void;
  onNeuralRematch: () => void;
  isRematching?: boolean;
  viewMode: ViewMode;
  onSetViewMode: (mode: ViewMode) => void;
  isHelpOpen: boolean;
  onCloseHelp: () => void;
}

export const SynthHUD: React.FC<SynthHUDProps> = ({
  currentDataset,
  allDatasets,
  savedProjectIds,
  onSelectDataset,
  onOpenUploadModal,
  onOpenAddPhotos,
  onOpenManualMatch,
  onSaveProject,
  onDeleteProject,
  onNeuralRematch,
  isRematching = false,
  viewMode,
  onSetViewMode,
  isHelpOpen,
  onCloseHelp,
}) => {
  const [isDatasetDropdownOpen, setIsDatasetDropdownOpen] = useState<boolean>(false);
  const isCurrentSaved = savedProjectIds.has(currentDataset.id);
  const savedProjects = allDatasets.filter((d) => savedProjectIds.has(d.id));
  const builtinProjects = allDatasets.filter((d) => !savedProjectIds.has(d.id));

  const getModeIcon = (mode: CaptureMode) => {
    switch (mode) {
      case 'panorama':
        return <RotateCw className="w-3.5 h-3.5 text-cyan-400" />;
      case 'spin':
        return <RotateCw className="w-3.5 h-3.5 text-amber-400" />;
      case 'walk':
        return <MoveRight className="w-3.5 h-3.5 text-indigo-400" />;
      case 'freeform':
        return <Network className="w-3.5 h-3.5 text-teal-400" />;
      case 'wall':
      default:
        return <Maximize2 className="w-3.5 h-3.5 text-emerald-400" />;
    }
  };

  return (
    <>
      {/* Top Bar Header */}
      <header className="absolute top-0 inset-x-0 z-30 flex items-center justify-between gap-3 px-4 lg:px-5 py-3 border-b border-white/10 bg-slate-950/95 pointer-events-auto">
        {/* Zone 1: Brand Wordmark with Photosynth Leaf Homage */}
        <div className="flex items-center gap-2.5 shrink-0">
          <div className="relative w-8 h-8 rounded-xl bg-gradient-to-br from-emerald-400 to-teal-600 flex items-center justify-center shadow-lg shadow-emerald-500/20">
            <svg viewBox="0 0 24 24" className="w-5 h-5 text-slate-950 fill-current">
              <path d="M17 8C8 10 5.9 16.17 3.82 21.34l1.89.66.95-2.3c.48.17.98.3 1.34.3C19 20 22 3 22 3c-1 2-8 2.25-13 3.25S2 11.5 2 13.5c0 3.5 3 6.5 6 6.5.6 0 1.2-.1 1.8-.3C15 17 17 8 17 8z" />
            </svg>
          </div>
          <div className="hidden sm:block">
            <div className="text-sm font-extrabold tracking-tight text-white flex items-center gap-1.5 whitespace-nowrap">
              <span>Photosynth</span>
              <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                3D WebGL
              </span>
            </div>
            <div className="text-[10px] text-slate-400 whitespace-nowrap">Microsoft Live Labs Recreation</div>
          </div>
        </div>

        {/* Zone 2: Dataset Selector & Responsive Stats */}
        <div className="flex items-center gap-2.5 text-xs font-medium text-slate-300 min-w-0 flex-1 justify-center">
          {/* Dataset Dropdown */}
          <div className="relative min-w-0 shrink">
            <button
              onClick={() => setIsDatasetDropdownOpen(!isDatasetDropdownOpen)}
              className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900 border border-white/10 text-white hover:border-emerald-500/40 transition-colors shadow-sm whitespace-nowrap max-w-full"
            >
              <span className="font-semibold max-w-[140px] lg:max-w-[180px] 2xl:max-w-[220px] truncate">{currentDataset.title}</span>
              <ChevronDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
            </button>

            {isDatasetDropdownOpen && (
              <div className="absolute top-full left-0 mt-2 w-80 max-h-[70vh] overflow-y-auto rounded-2xl bg-slate-900/98 border border-white/10 shadow-2xl p-2 z-40">
                {savedProjects.length > 0 && (
                  <div className="mb-2 pb-2 border-b border-white/10">
                    <div className="px-2 py-1 text-[10px] font-semibold text-emerald-400">
                      Saved Projects ({savedProjects.length})
                    </div>
                    {savedProjects.map((ds) => (
                      <div
                        key={ds.id}
                        className={`group flex items-center justify-between gap-1 px-2 py-1.5 rounded-xl transition-all text-xs ${
                          ds.id === currentDataset.id
                            ? 'bg-emerald-500/20 text-emerald-300 font-semibold border border-emerald-500/30'
                            : 'text-slate-300 hover:bg-slate-800 border border-transparent'
                        }`}
                      >
                        <button
                          onClick={() => {
                            onSelectDataset(ds.id);
                            setIsDatasetDropdownOpen(false);
                            audio.playModeChime();
                          }}
                          className="flex-1 text-left truncate"
                        >
                          <div className="truncate">{ds.title}</div>
                          <div className="text-[10px] text-slate-400 font-normal">
                            {ds.photos.length} photos · <span className="capitalize">{ds.captureMode}</span>
                          </div>
                        </button>
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteProject(ds.id);
                          }}
                          title="Delete saved project"
                          className="p-1.5 rounded-lg text-slate-500 hover:text-rose-400 hover:bg-rose-500/10 transition-colors shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                <div className="px-2 py-1 text-[10px] font-semibold text-slate-400">
                  Classic Preloaded Synths
                </div>
                {builtinProjects.map((ds) => (
                  <button
                    key={ds.id}
                    onClick={() => {
                      onSelectDataset(ds.id);
                      setIsDatasetDropdownOpen(false);
                      audio.playModeChime();
                    }}
                    className={`w-full text-left px-3 py-2 rounded-xl transition-all flex items-center justify-between text-xs ${
                      ds.id === currentDataset.id
                        ? 'bg-emerald-500/20 text-emerald-300 font-semibold border border-emerald-500/30'
                        : 'text-slate-300 hover:bg-slate-800 border border-transparent'
                    }`}
                  >
                    <div className="truncate mr-2">
                      <div className="truncate">{ds.title}</div>
                      <div className="text-[10px] text-slate-400 font-normal">{ds.location}</div>
                    </div>
                    <span className="text-[10px] font-mono text-slate-400 shrink-0 capitalize">
                      {ds.captureMode}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Responsive single-line stats strip — honest real SfM metrics */}
          <div className="hidden xl:flex items-center gap-1.5 text-[11px] text-slate-400 bg-slate-900/60 px-2.5 py-1.5 rounded-xl border border-white/5 whitespace-nowrap shrink-0">
            <span className="text-white font-mono tabular-nums">{currentDataset.stats.pointCount.toLocaleString()} pts</span>
            <span>·</span>
            <span className="text-white font-mono tabular-nums">
              {currentDataset.stats.registeredCount !== undefined &&
              currentDataset.stats.registeredCount < currentDataset.photos.length
                ? `${currentDataset.stats.registeredCount}/${currentDataset.photos.length} reg`
                : `${currentDataset.photos.length}p`}
            </span>
            <span className="hidden 2xl:inline">·</span>
            <span
              className={`hidden 2xl:inline font-mono tabular-nums ${
                currentDataset.stats.reprojectionError === '—'
                  ? 'text-slate-500'
                  : (currentDataset.stats.reprojectionErrorPx ?? 99) <= 2.0
                    ? 'text-emerald-400'
                    : (currentDataset.stats.reprojectionErrorPx ?? 99) <= 6.0
                      ? 'text-amber-300'
                      : 'text-rose-400'
              }`}
              title={
                currentDataset.lidar
                  ? 'Median distance between photo details and the LiDAR scan, on points left out of the computation'
                  : 'True RMS pixel reprojection error (at 1200px width)'
              }
            >
              {currentDataset.lidar
                ? `LiDAR ±${(currentDataset.lidar.controlErrorM * 100).toFixed(1)} cm`
                : `RMS ${currentDataset.stats.reprojectionError}`}
            </span>
            <span className="hidden 2xl:inline">·</span>
            <div className="hidden 2xl:flex items-center gap-1 capitalize text-slate-300">
              {getModeIcon(currentDataset.captureMode)}
              <span>{currentDataset.stats.isPanorama ? 'Nodal Pano' : currentDataset.captureMode}</span>
            </div>
            {(currentDataset.tiePoints?.length || 0) > 0 && (
              <>
                <span>·</span>
                <span className="text-amber-300 font-mono tabular-nums">{currentDataset.tiePoints!.length} tie</span>
              </>
            )}
          </div>
        </div>

        {/* Zone 3: Match Points, AI Re-Match, Save, Add Photos, New Synth */}
        <div className="flex items-center gap-1.5 shrink-0">
          <button
            onClick={() => {
              audio.playKeypointChirp();
              onOpenManualMatch();
            }}
            className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold text-amber-200 bg-amber-950/55 hover:bg-amber-900/55 border border-amber-500/40 rounded-xl transition-all whitespace-nowrap shrink-0"
            title="Manually number and match exact corners across photos"
          >
            <Crosshair className="w-3.5 h-3.5 text-amber-400" />
            <span className="hidden md:inline">Match Pts</span>
          </button>

          <button
            onClick={() => {
              audio.playKeypointChirp();
              onNeuralRematch();
            }}
            disabled={isRematching}
            className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold text-cyan-200 bg-cyan-950/60 hover:bg-cyan-900/60 border border-cyan-500/40 rounded-xl transition-all whitespace-nowrap shrink-0 disabled:opacity-60"
            title="Re-match this project using Neural AI Vision"
          >
            {isRematching ? (
              <Loader2 className="w-3.5 h-3.5 text-cyan-300 animate-spin" />
            ) : (
              <Brain className="w-3.5 h-3.5 text-cyan-300" />
            )}
            <span className="hidden 2xl:inline">{isRematching ? 'Matching...' : 'AI Match'}</span>
          </button>

          <button
            onClick={() => {
              audio.playKeypointChirp();
              onSaveProject(currentDataset);
            }}
            className={`flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold rounded-xl border transition-all whitespace-nowrap shrink-0 ${
              isCurrentSaved
                ? 'bg-slate-900 text-emerald-300 border-emerald-500/35 hover:bg-slate-800'
                : 'bg-slate-900 text-slate-200 border-white/15 hover:border-emerald-400/50 hover:text-white'
            }`}
            title={isCurrentSaved ? 'Project is saved — click to update snapshot' : 'Save project to browser storage'}
          >
            {isCurrentSaved ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Save className="w-3.5 h-3.5 text-slate-300" />}
            <span className="hidden lg:inline">{isCurrentSaved ? 'Saved' : 'Save'}</span>
          </button>

          <button
            onClick={() => {
              audio.playKeypointChirp();
              onOpenAddPhotos();
            }}
            className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold text-slate-200 bg-slate-900 hover:bg-slate-800 border border-white/15 hover:border-cyan-500/40 rounded-xl transition-all whitespace-nowrap shrink-0"
            title="Add more photos to this project and rebuild overlaps"
          >
            <ImagePlus className="w-3.5 h-3.5 text-cyan-400" />
            <span className="hidden lg:inline">Add Photos</span>
          </button>

          <button
            onClick={() => {
              audio.playKeypointChirp();
              onOpenUploadModal();
            }}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-bold text-slate-950 bg-gradient-to-r from-emerald-400 to-teal-400 hover:from-emerald-300 hover:to-teal-300 rounded-xl transition-all shadow-md shadow-emerald-500/20 whitespace-nowrap shrink-0"
          >
            <Plus className="w-4 h-4 text-slate-950 stroke-[3]" />
            <span>New Synth</span>
          </button>
        </div>
      </header>

      {/* Navigation Tips & Keyboard Shortcuts Modal */}
      {isHelpOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm pointer-events-auto">
          <div className="relative w-full max-w-lg bg-[#0c101c] border border-white/10 rounded-2xl shadow-2xl p-6 text-slate-200">
            <div className="flex items-center justify-between pb-3 border-b border-white/10 mb-4">
              <div className="flex items-center gap-2">
                <Keyboard className="w-5 h-5 text-emerald-400" />
                <h3 className="text-base font-bold text-white">Photosynth Controls & Navigation</h3>
              </div>
              <button
                onClick={onCloseHelp}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5 flex items-start gap-3">
                <div className="w-6 h-6 rounded bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[11px] shrink-0">
                  1
                </div>
                <div>
                  <div className="font-semibold text-white">Spatial Camera Walk & Fly-through</div>
                  <div className="text-slate-400 mt-0.5">
                    Click any floating photo plane, camera frustum, or golden floor arrow in 3D space to smoothly glide directly into that viewpoint.
                  </div>
                </div>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5 flex items-start gap-3">
                <div className="w-6 h-6 rounded bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[11px] shrink-0">
                  2
                </div>
                <div>
                  <div className="font-semibold text-white">360° Free Orbit & Pitch</div>
                  <div className="text-slate-400 mt-0.5">
                    Click and drag with mouse or touch anywhere on the background to freely orbit around the 3D point cloud and camera cluster.
                  </div>
                </div>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5 flex items-start gap-3">
                <div className="w-6 h-6 rounded bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[11px] shrink-0">
                  3
                </div>
                <div>
                  <div className="font-semibold text-white">DeepZoom Gigapixel Inspection</div>
                  <div className="text-slate-400 mt-0.5">
                    Double-click any photo or click the &quot;DeepZoom&quot; button to examine high-resolution surface details with SIFT feature points and overlapping photo radars.
                  </div>
                </div>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5 flex items-start gap-3">
                <div className="w-6 h-6 rounded bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[11px] shrink-0">
                  4
                </div>
                <div>
                  <div className="font-semibold text-white">Keyboard Navigation</div>
                  <div className="grid grid-cols-2 gap-2 mt-1.5 font-mono text-[11px]">
                    <div className="bg-slate-950 px-2 py-1 rounded text-slate-300">Left / Right Arrow: Prev / Next Photo</div>
                    <div className="bg-slate-950 px-2 py-1 rounded text-slate-300">Spacebar: Auto-Tour Play/Pause</div>
                    <div className="bg-slate-950 px-2 py-1 rounded text-slate-300">1 / 2 / 3 Keys: 3D / Points / Wall</div>
                    <div className="bg-slate-950 px-2 py-1 rounded text-slate-300">Mouse Wheel: Zoom in / out</div>
                  </div>
                </div>
              </div>
            </div>

            <div className="mt-5 text-right">
              <button
                onClick={onCloseHelp}
                className="px-4 py-2 rounded-xl bg-emerald-500 text-slate-950 font-bold text-xs hover:bg-emerald-400 transition-colors"
              >
                Got It
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
