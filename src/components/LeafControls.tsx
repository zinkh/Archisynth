/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState } from 'react';
import { NavigationTool, ViewMode } from '../types/synth';
import { audio } from '../utils/audio';
import {
  Box,
  Sparkles,
  Grid,
  ZoomIn,
  ZoomOut,
  Home,
  Volume2,
  VolumeX,
  Maximize,
  HelpCircle,
  Orbit,
  Hand,
} from 'lucide-react';

interface LeafControlsProps {
  viewMode: ViewMode;
  onSetViewMode: (mode: ViewMode) => void;
  toolMode: NavigationTool;
  onSetToolMode: (tool: NavigationTool) => void;
  onResetCamera: () => void;
  onToggleHelp: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
}

export const LeafControls: React.FC<LeafControlsProps> = ({
  viewMode,
  onSetViewMode,
  toolMode,
  onSetToolMode,
  onResetCamera,
  onToggleHelp,
  onZoomIn,
  onZoomOut,
}) => {
  const [isMuted, setIsMuted] = useState<boolean>(false);

  const toggleSound = () => {
    const muted = audio.toggleMute();
    setIsMuted(muted);
    if (!muted) audio.playKeypointChirp();
  };

  const handleFullscreen = () => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen().catch(() => {});
    }
    audio.playKeypointChirp();
  };

  return (
    <div className="flex flex-col items-center gap-1.5 p-1.5 rounded-2xl bg-slate-900/92 border border-white/10 shadow-2xl">
      {/* 3D Spatial Frustums Mode */}
      <button
        onClick={() => {
          onSetViewMode('3d');
          audio.playModeChime();
        }}
        className={`p-2 rounded-xl transition-all ${
          viewMode === '3d'
            ? 'bg-emerald-500 text-slate-950 shadow-md font-bold'
            : 'text-slate-300 hover:text-white hover:bg-slate-800'
        }`}
        title="3D Spatial Camera Frustums View"
      >
        <Box className="w-4 h-4" />
      </button>

      {/* Point Cloud Mode */}
      <button
        onClick={() => {
          onSetViewMode('pointcloud');
          audio.playModeChime();
        }}
        className={`p-2 rounded-xl transition-all ${
          viewMode === 'pointcloud'
            ? 'bg-emerald-500 text-slate-950 shadow-md font-bold'
            : 'text-slate-300 hover:text-white hover:bg-slate-800'
        }`}
        title="Point Cloud Mode (RGB Point Matrix)"
      >
        <Sparkles className="w-4 h-4" />
      </button>

      {/* 2D Photo Wall Matrix */}
      <button
        onClick={() => {
          onSetViewMode('wall');
          audio.playModeChime();
        }}
        className={`p-2 rounded-xl transition-all ${
          viewMode === 'wall'
            ? 'bg-emerald-500 text-slate-950 shadow-md font-bold'
            : 'text-slate-300 hover:text-white hover:bg-slate-800'
        }`}
        title="2D Photo Wall Matrix"
      >
        <Grid className="w-4 h-4" />
      </button>

      <div className="w-4 h-[1px] bg-white/10 my-0.5" />

      {/* Orbit Mode */}
      <button
        onClick={() => {
          onSetToolMode('orbit');
          audio.playKeypointChirp();
        }}
        className={`p-2 rounded-xl transition-all ${
          toolMode === 'orbit'
            ? 'bg-cyan-500/25 text-cyan-300 border border-cyan-400/40'
            : 'text-slate-300 hover:text-white hover:bg-slate-800 border border-transparent'
        }`}
        title="Orbit Tool (Left-drag to rotate)"
      >
        <Orbit className="w-4 h-4" />
      </button>

      {/* Pan Mode */}
      <button
        onClick={() => {
          onSetToolMode('pan');
          audio.playKeypointChirp();
        }}
        className={`p-2 rounded-xl transition-all ${
          toolMode === 'pan'
            ? 'bg-cyan-500/25 text-cyan-300 border border-cyan-400/40'
            : 'text-slate-300 hover:text-white hover:bg-slate-800 border border-transparent'
        }`}
        title="Pan Tool (Drag to pan, or right-drag / Shift-drag anytime)"
      >
        <Hand className="w-4 h-4" />
      </button>

      <div className="w-4 h-[1px] bg-white/10 my-0.5" />

      {/* Reset to Home Position */}
      <button
        onClick={() => {
          onResetCamera();
          audio.playSwoosh();
        }}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title="Reset Camera Vantage Point"
      >
        <Home className="w-4 h-4" />
      </button>

      {/* Zoom In */}
      <button
        onClick={() => {
          onZoomIn();
          audio.playKeypointChirp();
        }}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title="Zoom In"
      >
        <ZoomIn className="w-4 h-4" />
      </button>

      {/* Zoom Out */}
      <button
        onClick={() => {
          onZoomOut();
          audio.playKeypointChirp();
        }}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title="Zoom Out"
      >
        <ZoomOut className="w-4 h-4" />
      </button>

      <div className="w-4 h-[1px] bg-white/10 my-0.5" />

      {/* Sound Toggle */}
      <button
        onClick={toggleSound}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title={isMuted ? 'Unmute Audio Cues' : 'Mute Audio Cues'}
      >
        {isMuted ? <VolumeX className="w-4 h-4 text-rose-400" /> : <Volume2 className="w-4 h-4" />}
      </button>

      {/* Fullscreen */}
      <button
        onClick={handleFullscreen}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title="Toggle Fullscreen"
      >
        <Maximize className="w-4 h-4" />
      </button>

      {/* Help Tips */}
      <button
        onClick={onToggleHelp}
        className="p-2 rounded-xl text-slate-300 hover:text-white hover:bg-slate-800 transition-all"
        title="Navigation Shortcuts & Tips"
      >
        <HelpCircle className="w-4 h-4 text-emerald-400" />
      </button>
    </div>
  );
};
