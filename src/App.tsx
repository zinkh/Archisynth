/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { ManualTiePoint, NavigationTool, SynthDataset, ViewMode } from './types/synth';
import { createPreloadedSynths } from './data/preloadedSynths';
import { SynthCanvas } from './components/SynthCanvas';
import { DeepZoomViewer } from './components/DeepZoomViewer';
import { GridWallView } from './components/GridWallView';
import { SynthHUD } from './components/SynthHUD';
import { LeafControls } from './components/LeafControls';
import { Filmstrip } from './components/Filmstrip';
import { UploadModal } from './components/UploadModal';
import { ManualMatchStudio } from './components/ManualMatchStudio';
import { audio } from './utils/audio';
import { deleteProjectFromDB, loadProjectsFromDB, saveProjectToDB } from './utils/projectStorage';
import { rematchDatasetWithNeural } from './utils/featureDetection';
import { solveWithManualTiePoints } from './utils/manualTiePointSolver';

export default function App() {
  const [datasets, setDatasets] = useState<SynthDataset[]>(() => createPreloadedSynths());
  const [currentDatasetId, setCurrentDatasetId] = useState<string>('san-marco-venice');
  const [activePhotoIndex, setActivePhotoIndex] = useState<number>(0);
  const [viewMode, setViewMode] = useState<ViewMode>('3d');
  const [toolMode, setToolMode] = useState<NavigationTool>('orbit');

  // Modals & HUD state
  const [isUploadModalOpen, setIsUploadModalOpen] = useState<boolean>(false);
  const [appendTargetProject, setAppendTargetProject] = useState<SynthDataset | null>(null);
  const [savedProjectIds, setSavedProjectIds] = useState<Set<string>>(() => new Set());
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const [isRematching, setIsRematching] = useState<boolean>(false);
  const [isManualMatchOpen, setIsManualMatchOpen] = useState<boolean>(false);
  const [isHelpOpen, setIsHelpOpen] = useState<boolean>(false);

  // Settings
  const [pointSize, setPointSize] = useState<number>(2.5);
  const [transitionSpeed, setTransitionSpeed] = useState<number>(4.0);
  const [warpStrength, setWarpStrength] = useState<number>(1.0);

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    window.setTimeout(() => {
      setToastMessage((prev) => (prev === msg ? null : prev));
    }, 2800);
  }, []);

  // Load saved projects from IndexedDB on initial mount
  useEffect(() => {
    let active = true;
    loadProjectsFromDB().then((saved) => {
      if (!active || saved.length === 0) return;
      const ids = new Set(saved.map((p) => p.id));
      setSavedProjectIds(ids);
      setDatasets((prev) => {
        const builtins = prev.filter((d) => !ids.has(d.id));
        return [...saved, ...builtins];
      });
    });
    return () => {
      active = false;
    };
  }, []);

  const currentDataset = useMemo(() => {
    return datasets.find((d) => d.id === currentDatasetId) || datasets[0];
  }, [datasets, currentDatasetId]);

  const activePhoto = useMemo(() => {
    return currentDataset.photos[activePhotoIndex] || currentDataset.photos[0];
  }, [currentDataset, activePhotoIndex]);

  // When switching datasets, reset active photo to 0
  const handleSelectDataset = (id: string) => {
    setCurrentDatasetId(id);
    setActivePhotoIndex(0);
    setViewMode('3d');
  };

  // Save a project (including photo blobs + point cloud) into IndexedDB
  const handleSaveProject = useCallback(
    async (dataset: SynthDataset) => {
      try {
        await saveProjectToDB(dataset);
        setSavedProjectIds((prev) => {
          const next = new Set(prev);
          next.add(dataset.id);
          return next;
        });
        showToast(`Saved "${dataset.title}" (${dataset.photos.length} photos)`);
      } catch {
        showToast('Could not save project — browser storage may be full');
      }
    },
    [showToast]
  );

  // Delete a saved project from IndexedDB
  const handleDeleteProject = useCallback(
    async (id: string) => {
      try {
        await deleteProjectFromDB(id);
        setSavedProjectIds((prev) => {
          const next = new Set(prev);
          next.delete(id);
          return next;
        });
        setDatasets((prev) => {
          const remaining = prev.filter((d) => d.id !== id);
          if (currentDatasetId === id && remaining.length > 0) {
            setCurrentDatasetId(remaining[0].id);
            setActivePhotoIndex(0);
          }
          return remaining;
        });
        showToast('Saved project deleted');
      } catch {
        showToast('Failed to delete saved project');
      }
    },
    [currentDatasetId, showToast]
  );

  // Open modal for a brand-new synth
  const handleOpenNewUpload = () => {
    setAppendTargetProject(null);
    setIsUploadModalOpen(true);
  };

  // Open modal to append photos to the currently open project
  const handleOpenAddPhotos = () => {
    setAppendTargetProject(currentDataset);
    setIsUploadModalOpen(true);
  };

  // When custom synth is created or updated with added photos
  const handleSynthCreated = async (
    newSynth: SynthDataset,
    options: { shouldSave: boolean; isUpdate: boolean }
  ) => {
    setDatasets((prev) => {
      const exists = prev.some((d) => d.id === newSynth.id);
      if (exists) {
        return prev.map((d) => (d.id === newSynth.id ? newSynth : d));
      }
      return [newSynth, ...prev];
    });
    setCurrentDatasetId(newSynth.id);
    setActivePhotoIndex(0);
    setViewMode('3d');

    if (options.shouldSave) {
      await handleSaveProject(newSynth);
      if (options.isUpdate) {
        showToast(`Added photos & updated "${newSynth.title}" (${newSynth.photos.length} total)`);
      }
    }
    const placed = newSynth.stats.registeredCount ?? newSynth.photos.length;
    if (placed < newSynth.photos.length) {
      showToast(
        placed === 0
          ? 'No overlap found between these photos. Take them closer together, with about 70% in common.'
          : `${placed}/${newSynth.photos.length} photos placed. The others overlap too little and stay hidden in 3D.`
      );
    }
  };

  // Re-run Neural AI Matching directly on the active project without re-uploading photos
  const handleNeuralRematch = useCallback(async () => {
    if (isRematching || !currentDataset || currentDataset.photos.length < 2) return;
    if (currentDataset.lidar) {
      showToast('Photos are already placed on the LiDAR scan. Add overlapping photos to place more.');
      return;
    }
    setIsRematching(true);
    setToastMessage(`Analyzing ${currentDataset.photos.length} photos with Neural AI Matcher...`);

    try {
      const updated = await rematchDatasetWithNeural(currentDataset, (status) => {
        setToastMessage(status);
      });

      setDatasets((prev) => prev.map((d) => (d.id === updated.id ? updated : d)));
      setActivePhotoIndex(0);
      setViewMode('3d');
      audio.playModeChime();

      if (savedProjectIds.has(updated.id)) {
        await saveProjectToDB(updated);
      }
      showToast(
        `Neural AI matched ${updated.stats.featuresMatched} landmarks across "${updated.title}"`
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Neural AI re-matching failed');
    } finally {
      setIsRematching(false);
    }
  }, [currentDataset, isRematching, savedProjectIds, showToast]);

  // Apply user-numbered manual tie-points, solve camera poses, and auto-save
  const handleApplyManualTiePoints = useCallback(
    async (tiePoints: ManualTiePoint[]) => {
      const updated = solveWithManualTiePoints(currentDataset, tiePoints);
      setDatasets((prev) => prev.map((d) => (d.id === updated.id ? updated : d)));
      setIsManualMatchOpen(false);
      setViewMode('3d');
      audio.playModeChime();

      if (savedProjectIds.has(updated.id)) {
        await saveProjectToDB(updated);
      }
      showToast(
        `Aligned "${updated.title}" with ${tiePoints.length} numbered tie-points (Err ${updated.stats.reprojectionError})`
      );
    },
    [currentDataset, savedProjectIds, showToast]
  );

  const handleOpenManualMatch = useCallback(() => {
    if (currentDataset.lidar) {
      // Solving from tie-points alone would discard the scan and its real dimensions
      showToast('Manual tie-points are not available on a project placed on a LiDAR scan.');
      return;
    }
    setIsManualMatchOpen(true);
  }, [currentDataset, showToast]);

  const handleSelectPhoto = useCallback((index: number) => {
    setActivePhotoIndex(index);
  }, []);

  const handleResetCamera = useCallback(() => {
    setActivePhotoIndex(0);
  }, []);

  const handleZoomIn = () => {
    if (viewMode === '3d' || viewMode === 'pointcloud') {
      setViewMode('deepzoom');
    }
  };

  const handleZoomOut = () => {
    if (viewMode === 'deepzoom') {
      setViewMode('3d');
    }
  };

  // Keyboard navigation shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      // Don't intercept if user typing in an input
      if (['INPUT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return;

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setActivePhotoIndex((prev) => {
          const next = (prev - 1 + currentDataset.photos.length) % currentDataset.photos.length;
          audio.playSwoosh();
          return next;
        });
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setActivePhotoIndex((prev) => {
          const next = (prev + 1) % currentDataset.photos.length;
          audio.playSwoosh();
          return next;
        });
      } else if (e.key === '1') {
        setViewMode('3d');
        audio.playModeChime();
      } else if (e.key === '2') {
        setViewMode('pointcloud');
        audio.playModeChime();
      } else if (e.key === '3') {
        setViewMode('wall');
        audio.playModeChime();
      } else if (e.key === 'Escape') {
        if (viewMode === 'deepzoom' || viewMode === 'wall') {
          setViewMode('3d');
          audio.playSwoosh();
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [currentDataset.photos.length, viewMode]);

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[#060911] text-slate-100 select-none">
      {/* Top Bar HUD */}
      <SynthHUD
        currentDataset={currentDataset}
        allDatasets={datasets}
        savedProjectIds={savedProjectIds}
        onSelectDataset={handleSelectDataset}
        onOpenUploadModal={handleOpenNewUpload}
        onOpenAddPhotos={handleOpenAddPhotos}
        onOpenManualMatch={handleOpenManualMatch}
        onSaveProject={handleSaveProject}
        onDeleteProject={handleDeleteProject}
        onNeuralRematch={handleNeuralRematch}
        isRematching={isRematching}
        viewMode={viewMode}
        onSetViewMode={setViewMode}
        isHelpOpen={isHelpOpen}
        onCloseHelp={() => setIsHelpOpen(false)}
      />

      {/* Non-blocking status toast */}
      {toastMessage && (
        <div className="fixed top-[68px] left-1/2 -translate-x-1/2 z-40 pointer-events-none px-4 py-2 rounded-xl bg-slate-900/95 border border-emerald-500/40 text-emerald-300 text-xs font-semibold shadow-2xl">
          {toastMessage}
        </div>
      )}

      {/* Main View Area */}
      <main className="w-full h-full pt-[57px]">
        {viewMode === 'deepzoom' ? (
          <DeepZoomViewer
            photo={activePhoto}
            allPhotos={currentDataset.photos}
            tiePoints={currentDataset.tiePoints}
            onSelectPhoto={handleSelectPhoto}
            onOpenManualMatch={handleOpenManualMatch}
            onExit={() => setViewMode('3d')}
          />
        ) : viewMode === 'wall' ? (
          <GridWallView
            dataset={currentDataset}
            activePhotoIndex={activePhotoIndex}
            onSelectPhoto={handleSelectPhoto}
            onExit={() => setViewMode('3d')}
          />
        ) : (
          <div className="relative w-full h-full">
            <SynthCanvas
              dataset={currentDataset}
              activePhotoIndex={activePhotoIndex}
              viewMode={viewMode}
              toolMode={toolMode}
              onSelectPhoto={handleSelectPhoto}
              onDoublePhotoClick={(idx) => {
                handleSelectPhoto(idx);
                setViewMode('deepzoom');
              }}
              pointSize={pointSize}
              transitionSpeed={transitionSpeed}
              warpStrength={warpStrength}
            />

            {/* Upper Right: Iconic Leaf Controls */}
            <div className="absolute top-5 right-6 z-20 pointer-events-auto">
              <LeafControls
                viewMode={viewMode}
                onSetViewMode={setViewMode}
                toolMode={toolMode}
                onSetToolMode={setToolMode}
                onResetCamera={handleResetCamera}
                onToggleHelp={() => setIsHelpOpen(true)}
                onZoomIn={handleZoomIn}
                onZoomOut={handleZoomOut}
              />
            </div>

            {/* Bottom Dock: Filmstrip, Neighbor Indicators & Playback */}
            <div className="absolute bottom-5 inset-x-0 z-20 flex justify-center px-4 pointer-events-none">
              <Filmstrip
                photos={currentDataset.photos}
                activePhotoIndex={activePhotoIndex}
                captureMode={currentDataset.captureMode}
                onSelectPhoto={handleSelectPhoto}
                onOpenDeepZoom={() => setViewMode('deepzoom')}
                pointSize={pointSize}
                onChangePointSize={setPointSize}
                transitionSpeed={transitionSpeed}
                onChangeTransitionSpeed={setTransitionSpeed}
                warpStrength={warpStrength}
                onChangeWarpStrength={setWarpStrength}
              />
            </div>
          </div>
        )}
      </main>

      {/* Upload & Photogrammetry Modal (supports New Synth and Add Photos to Project) */}
      <UploadModal
        isOpen={isUploadModalOpen}
        onClose={() => {
          setIsUploadModalOpen(false);
          setAppendTargetProject(null);
        }}
        onSynthCreated={handleSynthCreated}
        targetProject={appendTargetProject}
      />

      {/* Side-by-Side Numbered Manual Tie-Point Matching Studio */}
      <ManualMatchStudio
        isOpen={isManualMatchOpen}
        dataset={currentDataset}
        initialLeftIndex={activePhotoIndex}
        onClose={() => setIsManualMatchOpen(false)}
        onApplySolve={handleApplyManualTiePoints}
      />
    </div>
  );
}
