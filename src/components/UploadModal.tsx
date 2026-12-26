/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import { CaptureMode, MatcherEngine, SynthDataset } from '../types/synth';
import { createSynthFromUploads } from '../utils/featureDetection';
import { datasetPhotosToFiles } from '../utils/projectStorage';
import { audio } from '../utils/audio';
import {
  Upload,
  X,
  Sparkles,
  Camera,
  Cpu,
  HelpCircle,
  RotateCw,
  MoveRight,
  Maximize2,
  Network,
  ScanLine,
  Brain,
  AlertCircle,
} from 'lucide-react';

interface UploadModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSynthCreated: (newSynth: SynthDataset, options: { shouldSave: boolean; isUpdate: boolean }) => void;
  targetProject?: SynthDataset | null;
}

export const UploadModal: React.FC<UploadModalProps> = ({
  isOpen,
  onClose,
  onSynthCreated,
  targetProject = null,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [scanFile, setScanFile] = useState<File | null>(null);
  const [synthTitle, setSynthTitle] = useState<string>('My Custom Photogrammetry Synth');
  const [captureMode, setCaptureMode] = useState<CaptureMode>('wall');
  const [matcherEngine, setMatcherEngine] = useState<MatcherEngine>('local');
  const [autoSave, setAutoSave] = useState<boolean>(true);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [progressState, setProgressState] = useState<{
    step: 'detecting' | 'matching' | 'triangulating' | 'done';
    percent: number;
    message: string;
  }>({
    step: 'detecting',
    percent: 0,
    message: '',
  });
  const [showDiagram, setShowDiagram] = useState<boolean>(false);

  const isAppendMode = Boolean(targetProject);

  // Sync modal state whenever it opens or targetProject changes
  useEffect(() => {
    if (!isOpen) return;
    setSelectedFiles([]);
    setScanFile(null);
    setIsProcessing(false);
    setErrorMessage(null);
    setProgressState({ step: 'detecting', percent: 0, message: '' });
    if (targetProject) {
      setSynthTitle(targetProject.title);
      setCaptureMode(targetProject.captureMode);
      setMatcherEngine(targetProject.matcherEngine || 'local');
      setAutoSave(true);
    } else {
      setSynthTitle('My Custom Photogrammetry Synth');
      setCaptureMode('freeform');
      setMatcherEngine('local');
      setAutoSave(true);
    }
  }, [isOpen, targetProject]);

  if (!isOpen) return null;

  /** Sorts dropped or browsed files into photos and a LiDAR scan. */
  const addFiles = (files: File[]) => {
    const scan = files.find((f) => /\.ply$/i.test(f.name));
    const images = files.filter((f) => f.type.startsWith('image/'));
    if (scan) setScanFile(scan);
    if (images.length > 0) setSelectedFiles(images);
    if (scan || images.length > 0) {
      setErrorMessage(null);
      audio.playKeypointChirp();
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    addFiles(Array.from(e.target.files ?? []));
    // Lets the same file be picked again after it was removed
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    addFiles(Array.from(e.dataTransfer.files ?? []));
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
  };

  // Preset demo generator for immediate testing if user doesn't have local photos on hand
  const handleLoadDemoBundle = async (mode: CaptureMode) => {
    setCaptureMode(mode);
    // Create demo sample files
    const demoFiles: File[] = [];
    const count = mode === 'panorama' || mode === 'spin' || mode === 'freeform' ? 8 : 6;
    for (let i = 0; i < count; i++) {
      const c = document.createElement('canvas');
      c.width = 640;
      c.height = 480;
      const ctx = c.getContext('2d');
      if (ctx) {
        // Draw colorful geometric facade to extract real features
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, 640, 480);
        // Architectural blocks
        for (let b = 0; b < 12; b++) {
          ctx.fillStyle = `hsl(${(b * 45 + i * 20) % 360}, 65%, 55%)`;
          ctx.fillRect(60 + b * 40, 100 + (b % 4) * 60, 36, 45);
        }
      }
      const blob = await new Promise<Blob | null>((res) => c.toBlob(res, 'image/jpeg'));
      if (blob) {
        demoFiles.push(new File([blob], `capture_station_${i + 1}.jpg`, { type: 'image/jpeg' }));
      }
    }
    setSelectedFiles(demoFiles);
    setSynthTitle(`Custom ${mode.toUpperCase()} Photogrammetry`);
    audio.playShutter();
  };

  const handleStartReconstruction = async (overrideEngine?: MatcherEngine) => {
    if (selectedFiles.length === 0) return;
    const activeEngine = overrideEngine ?? matcherEngine;
    if (overrideEngine) setMatcherEngine(overrideEngine);
    setErrorMessage(null);
    setIsProcessing(true);
    audio.playShutter();

    try {
      let filesToProcess = selectedFiles;
      if (targetProject) {
        setProgressState({
          step: 'detecting',
          percent: 5,
          message: `Loading ${targetProject.photos.length} existing project photos...`,
        });
        const existingFiles = await datasetPhotosToFiles(targetProject);
        filesToProcess = [...existingFiles, ...selectedFiles];
      }

      const synth = await createSynthFromUploads(
        filesToProcess,
        synthTitle,
        captureMode,
        (step, percent, message) => {
          setProgressState({ step, percent, message });
          if (percent % 25 === 0) {
            audio.playKeypointChirp();
          }
        },
        activeEngine,
        scanFile ?? (targetProject?.lidar ? targetProject : null)
      );

      const finalSynth: SynthDataset = targetProject
        ? {
            ...synth,
            id: targetProject.id,
            title: synthTitle.trim() || targetProject.title,
            location: synth.location !== 'User Capture Session' ? synth.location : targetProject.location,
            description:
              activeEngine === 'neural' || synth.lidar
                ? synth.description
                : `Updated project (${filesToProcess.length} total photos) using SIFT matching.`,
          }
        : synth;

      audio.playModeChime();
      setIsProcessing(false);
      onSynthCreated(finalSynth, { shouldSave: autoSave || isAppendMode, isUpdate: isAppendMode });
      onClose();
    } catch (err) {
      setIsProcessing(false);
      setErrorMessage(err instanceof Error ? err.message : 'Reconstruction failed. Please try again.');
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md">
      <div className="relative w-full max-w-3xl bg-[#0b0f19] border border-white/10 rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10 bg-slate-900/60">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-base font-bold text-white">
                {isAppendMode ? `Add Photos to "${targetProject?.title}"` : 'Photosynth Photogrammetry Engine'}
              </h3>
              <p className="text-xs text-slate-400">
                {isAppendMode
                  ? `Merging new photos with ${targetProject?.photos.length} existing photos and re-matching overlaps`
                  : 'Upload multiple photos to generate a 3D model and point cloud'}
              </p>
            </div>
          </div>

          <button
            onClick={onClose}
            disabled={isProcessing}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors disabled:opacity-50"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content Body */}
        <div className="p-6 overflow-y-auto space-y-5 flex-1">
          {/* Title Input */}
          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-1.5">Synth Title</label>
            <input
              type="text"
              value={synthTitle}
              onChange={(e) => setSynthTitle(e.target.value)}
              disabled={isProcessing}
              className="w-full px-3.5 py-2 rounded-xl bg-slate-900 border border-white/10 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-emerald-500/50"
              placeholder="e.g. Cathedral Facade or Living Room Panorama"
            />
          </div>

          {/* Capture Mode Selector (Diagram based on Photosynth documentation) */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <label className="text-xs font-semibold text-slate-300">
                Shooting Pattern / Capture Geometry
              </label>
              <button
                type="button"
                onClick={() => setShowDiagram(!showDiagram)}
                className="text-[11px] text-emerald-400 hover:text-emerald-300 flex items-center gap-1 font-medium"
              >
                <HelpCircle className="w-3.5 h-3.5" />
                <span>{showDiagram ? 'Hide Guide' : 'View Camera Guide'}</span>
              </button>
            </div>

            {/* Reference diagram preview */}
            {showDiagram && (
              <div className="mb-3 p-3 rounded-xl bg-slate-950 border border-white/10 overflow-hidden">
                <img
                  src="/assets/aistudio/image_61c064ff.png"
                  alt="Photosynth 4 Capture Modes"
                  className="w-full rounded object-contain max-h-44"
                />
                <div className="mt-2 text-[11px] text-slate-400 text-center">
                  Original Microsoft Photosynth camera geometry shooting configurations
                </div>
              </div>
            )}

            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
              {[
                {
                  id: 'freeform',
                  label: 'Freeform',
                  desc: 'No order or hierarchy',
                  icon: Network,
                },
                {
                  id: 'wall',
                  label: 'Wall',
                  desc: 'Planar facade translation',
                  icon: Maximize2,
                },
                {
                  id: 'panorama',
                  label: 'Panorama',
                  desc: '360° outward rotation',
                  icon: RotateCw,
                },
                {
                  id: 'spin',
                  label: 'Spin',
                  desc: 'Inward orbital ring',
                  icon: RotateCw,
                },
                {
                  id: 'walk',
                  label: 'Walk',
                  desc: 'Forward corridor stepping',
                  icon: MoveRight,
                },
              ].map((m) => {
                const isSelected = captureMode === m.id;
                const Icon = m.icon;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      setCaptureMode(m.id as CaptureMode);
                      audio.playKeypointChirp();
                    }}
                    disabled={isProcessing}
                    className={`p-3 rounded-xl text-left border transition-all ${
                      isSelected
                        ? 'bg-emerald-500/15 border-emerald-400 text-white shadow-md'
                        : 'bg-slate-900/60 border-white/10 text-slate-400 hover:text-slate-200 hover:border-white/20'
                    }`}
                  >
                    <Icon className={`w-4 h-4 mb-1.5 ${isSelected ? 'text-emerald-400' : 'text-slate-400'}`} />
                    <div className="text-xs font-bold capitalize">{m.label}</div>
                    <div className="text-[10px] text-slate-400 mt-0.5 line-clamp-1">{m.desc}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Feature Matching Engine Selector */}
          <div>
            <label className="block text-xs font-semibold text-slate-300 mb-2">
              Feature Matching Engine
            </label>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <button
                type="button"
                onClick={() => {
                  setMatcherEngine('neural');
                  setErrorMessage(null);
                  audio.playKeypointChirp();
                }}
                disabled={isProcessing}
                className={`p-3 rounded-xl text-left border transition-all flex items-start gap-2.5 ${
                  matcherEngine === 'neural'
                    ? 'bg-cyan-500/15 border-cyan-400 text-white shadow-md'
                    : 'bg-slate-900/60 border-white/10 text-slate-400 hover:text-slate-200 hover:border-white/20'
                }`}
              >
                <Brain className={`w-4 h-4 mt-0.5 shrink-0 ${matcherEngine === 'neural' ? 'text-cyan-400' : 'text-slate-400'}`} />
                <div>
                  <div className="text-xs font-bold flex items-center gap-1.5">
                    <span>Neural-Assisted SfM</span>
                  </div>
                  <div className="text-[10px] text-slate-400 mt-0.5">
                    Combines AI cross-lighting hints with geometric RANSAC verification &amp; Bundle Adjustment
                  </div>
                </div>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMatcherEngine('local');
                  setErrorMessage(null);
                  audio.playKeypointChirp();
                }}
                disabled={isProcessing}
                className={`p-3 rounded-xl text-left border transition-all flex items-start gap-2.5 ${
                  matcherEngine === 'local'
                    ? 'bg-emerald-500/15 border-emerald-400 text-white shadow-md'
                    : 'bg-slate-900/60 border-white/10 text-slate-400 hover:text-slate-200 hover:border-white/20'
                }`}
              >
                <Cpu className={`w-4 h-4 mt-0.5 shrink-0 ${matcherEngine === 'local' ? 'text-emerald-400' : 'text-slate-400'}`} />
                <div>
                  <div className="text-xs font-bold flex items-center gap-1.5">
                    <span>Real SfM (Local)</span>
                    <span className="text-[9px] font-mono px-1.5 py-0.2 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
                      Recommended
                    </span>
                  </div>
                  <div className="text-[10px] text-slate-400 mt-0.5">
                    SIFT matching, EXIF focal length, triangulation &amp; Bundle Adjustment
                  </div>
                </div>
              </button>
            </div>
          </div>

          {/* Inline Error Alert */}
          {errorMessage && (
            <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-500/40 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-start gap-2 text-xs text-rose-200">
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <span>{errorMessage}</span>
              </div>
              {matcherEngine === 'neural' && (
                <button
                  type="button"
                  onClick={() => handleStartReconstruction('local')}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-emerald-300 border border-emerald-500/30 text-[11px] font-semibold whitespace-nowrap shrink-0"
                >
                  Run with Local Engine
                </button>
              )}
            </div>
          )}

          {/* Drag & Drop File Zone */}
          {!isProcessing ? (
            <div>
              <label className="block text-xs font-semibold text-slate-300 mb-1.5">
                Source Photographs ({selectedFiles.length} loaded{scanFile ? ', 1 LiDAR scan' : ''})
              </label>

              <div
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onClick={() => fileInputRef.current?.click()}
                className="border-2 border-dashed border-white/15 hover:border-emerald-500/50 rounded-2xl p-6 text-center cursor-pointer transition-all bg-slate-900/40 hover:bg-slate-900/80 group"
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  multiple
                  accept="image/*,.ply"
                  onChange={handleFileChange}
                  className="hidden"
                />

                <div className="w-12 h-12 mx-auto mb-3 rounded-2xl bg-emerald-500/10 text-emerald-400 flex items-center justify-center border border-emerald-500/20 group-hover:scale-110 transition-transform">
                  <Upload className="w-6 h-6" />
                </div>

                <div className="text-sm font-semibold text-white">
                  Drop photographs here or click to browse
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  Supports JPG, PNG photos taken from multiple angles (minimum 3 photos recommended)
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  Add a coloured LiDAR scan (PLY, in metres) to place the photos on it at real scale
                </p>

                {/* Instant preset loader if user wants sample photos */}
                <div className="mt-4 pt-3 border-t border-white/10 flex items-center justify-center gap-2">
                  <span className="text-[11px] text-slate-400">No photos ready?</span>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleLoadDemoBundle(captureMode);
                    }}
                    className="text-[11px] font-semibold text-emerald-400 hover:text-emerald-300 underline"
                  >
                    Generate sample bundle for {captureMode}
                  </button>
                </div>
              </div>

              {scanFile && (
                <div className="mt-3 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-900 border border-cyan-500/30 text-[11px] text-cyan-200">
                  <ScanLine className="w-3 h-3" />
                  <span className="max-w-[240px] truncate">{scanFile.name}</span>
                  <button
                    type="button"
                    onClick={() => setScanFile(null)}
                    aria-label="Remove LiDAR scan"
                    className="p-0.5 rounded hover:bg-slate-800"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              )}

              {/* Selected Files Preview Strip */}
              {selectedFiles.length > 0 && (
                <div className="mt-3 flex items-center gap-2 overflow-x-auto pb-1">
                  {selectedFiles.slice(0, 8).map((f, i) => (
                    <div
                      key={i}
                      className="px-2.5 py-1 rounded-lg bg-slate-900 border border-white/10 text-[11px] text-slate-300 flex items-center gap-1.5 whitespace-nowrap shrink-0"
                    >
                      <Camera className="w-3 h-3 text-emerald-400" />
                      <span className="max-w-[120px] truncate">{f.name}</span>
                    </div>
                  ))}
                  {selectedFiles.length > 8 && (
                    <span className="text-xs text-slate-400 whitespace-nowrap shrink-0">
                      +{selectedFiles.length - 8} more
                    </span>
                  )}
                </div>
              )}
            </div>
          ) : (
            /* Reconstruction Progress Animation */
            <div className="py-6 px-4 rounded-2xl bg-slate-950 border border-white/10 space-y-4 text-center">
              <div className="flex items-center justify-center gap-3">
                <Cpu className="w-6 h-6 text-emerald-400 animate-spin" />
                <span className="text-sm font-bold text-white">Bundle Adjustment in Progress</span>
              </div>

              {/* Progress bar */}
              <div className="w-full bg-slate-900 rounded-full h-2.5 overflow-hidden border border-white/10">
                <div
                  className="bg-gradient-to-r from-emerald-500 to-cyan-400 h-2.5 rounded-full transition-all duration-300"
                  style={{ width: `${progressState.percent}%` }}
                />
              </div>

              {/* Status text */}
              <div className="text-xs text-emerald-300 font-mono">
                {progressState.message}
              </div>

              {/* Step indicator */}
              <div className="grid grid-cols-3 gap-2 pt-2 text-[11px] text-left">
                <div className={`p-2 rounded-lg border ${progressState.step === 'detecting' ? 'border-emerald-400 bg-emerald-500/10 text-white' : 'border-white/5 text-slate-500'}`}>
                  1. Feature Points
                </div>
                <div className={`p-2 rounded-lg border ${progressState.step === 'matching' ? 'border-cyan-400 bg-cyan-500/10 text-white' : 'border-white/5 text-slate-500'}`}>
                  {matcherEngine === 'neural' ? '2. Neural AI Matching' : '2. SIFT Matching'}
                </div>
                <div className={`p-2 rounded-lg border ${progressState.step === 'triangulating' ? 'border-emerald-400 bg-emerald-500/10 text-white' : 'border-white/5 text-slate-500'}`}>
                  3. 3D Triangulation
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer Actions */}
        <div className="px-6 py-4 border-t border-white/10 bg-slate-900/60 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={onClose}
              disabled={isProcessing}
              className="px-3 py-2 text-xs font-semibold text-slate-300 hover:text-white transition-colors disabled:opacity-50"
            >
              Cancel
            </button>

            {!isAppendMode && (
              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={autoSave}
                  onChange={(e) => setAutoSave(e.target.checked)}
                  disabled={isProcessing}
                  className="rounded border-white/20 bg-slate-900 accent-emerald-500"
                />
                <span>Save project for later</span>
              </label>
            )}
          </div>

          <button
            type="button"
            onClick={() => handleStartReconstruction()}
            disabled={selectedFiles.length === 0 || isProcessing}
            className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold text-xs shadow-lg shadow-emerald-500/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all"
          >
            <Sparkles className="w-4 h-4" />
            <span>
              {isProcessing
                ? 'Synthesizing...'
                : isAppendMode
                ? `Add ${selectedFiles.length} & Rebuild (${(targetProject?.photos.length || 0) + selectedFiles.length} total)`
                : `Reconstruct Synth (${selectedFiles.length} Photos)`}
            </span>
          </button>
        </div>
      </div>
    </div>
  );
};
