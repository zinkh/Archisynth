/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { NavigationTool, SynthDataset, ViewMode } from '../types/synth';
import { audio } from '../utils/audio';
import { triangulateManualTiePoints } from '../utils/manualTiePointSolver';

interface SynthCanvasProps {
  dataset: SynthDataset;
  activePhotoIndex: number;
  viewMode: ViewMode;
  toolMode?: NavigationTool;
  onSelectPhoto: (index: number) => void;
  onDoublePhotoClick?: (index: number) => void;
  pointSize?: number;
  showFrustums?: boolean;
  showPhotoPlanes?: boolean;
  showPointCloud?: boolean;
  transitionSpeed?: number;
  warpStrength?: number;
}

// Reusable module-scope math helpers to avoid GC spikes during pointer/frame updates
const _offset = new THREE.Vector3();
const _spherical = new THREE.Spherical();
const _fwd = new THREE.Vector3();
const _right = new THREE.Vector3();
const _up = new THREE.Vector3();
const _panDelta = new THREE.Vector3();
const _worldUp = new THREE.Vector3(0, 1, 0);

export const SynthCanvas: React.FC<SynthCanvasProps> = ({
  dataset,
  activePhotoIndex,
  viewMode,
  toolMode = 'orbit',
  onSelectPhoto,
  onDoublePhotoClick,
  pointSize = 2.8,
  showFrustums = true,
  showPhotoPlanes = true,
  showPointCloud = true,
  transitionSpeed = 4.0,
  warpStrength = 1.0,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const canvasMountRef = useRef<HTMLDivElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const [hoveredPhotoIndex, setHoveredPhotoIndex] = useState<number | null>(null);
  const hoveredPhotoIndexRef = useRef<number | null>(null);
  const toolModeRef = useRef<NavigationTool>(toolMode);

  useEffect(() => {
    toolModeRef.current = toolMode;
  }, [toolMode]);

  // References to keep mutable Three.js state across renders without resetting
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const pointsRef = useRef<THREE.Points | null>(null);
  const pointsMatRef = useRef<THREE.PointsMaterial | null>(null);
  const photoGroupRef = useRef<THREE.Group | null>(null);
  const arrowsGroupRef = useRef<THREE.Group | null>(null);
  const isSoftwareGlRef = useRef<boolean>(false);
  const requestRenderRef = useRef<() => void>(() => {});

  // Refs for live props read inside the render loop without tearing down WebGL
  const showPointCloudRef = useRef<boolean>(showPointCloud);
  const viewModeRef = useRef<ViewMode>(viewMode);
  const transitionSpeedRef = useRef<number>(transitionSpeed);
  const warpStrengthRef = useRef<number>(warpStrength);
  const activePhotoIndexRef = useRef<number>(activePhotoIndex);
  const lastMorphIndexRef = useRef<number>(activePhotoIndex);
  const lastDatasetIdRef = useRef<string>(dataset.id);
  const prevPhotoIndexRef = useRef<number>(activePhotoIndex);
  const morphProgressRef = useRef<number>(1.0);
  const pointSizeRef = useRef<number>(pointSize);
  const applyWarpRef = useRef<() => void>(() => {});
  const photoVisualsRef = useRef<
    Array<{
      quadMesh: THREE.Mesh;
      quadGeo: THREE.PlaneGeometry;
      baseLocalPos: Float32Array;
      borderLine: THREE.Line;
      quadMat: THREE.MeshBasicMaterial;
      borderMat: THREE.LineBasicMaterial;
      frustumMat: THREE.LineBasicMaterial;
      camMarkerMat: THREE.MeshBasicMaterial;
      camMarkerMesh: THREE.Mesh;
      planeCenter: THREE.Vector3;
      right: THREE.Vector3;
      up: THREE.Vector3;
      fwd: THREE.Vector3;
      camPos: THREE.Vector3;
      planeWidth: number;
      planeHeight: number;
    }>
  >([]);

  useEffect(() => {
    showPointCloudRef.current = showPointCloud;
    requestRenderRef.current();
  }, [showPointCloud]);

  useEffect(() => {
    viewModeRef.current = viewMode;
    if (sceneRef.current) {
      sceneRef.current.background = new THREE.Color(viewMode === 'pointcloud' ? 0x030712 : 0x070b14);
    }
    if (photoGroupRef.current) {
      photoGroupRef.current.visible = viewMode !== 'pointcloud' && (showPhotoPlanes || showFrustums);
    }
    if (arrowsGroupRef.current) {
      arrowsGroupRef.current.visible = viewMode !== 'pointcloud';
    }
    requestRenderRef.current();
  }, [viewMode, showPhotoPlanes, showFrustums]);

  useEffect(() => {
    transitionSpeedRef.current = transitionSpeed;
  }, [transitionSpeed]);

  useEffect(() => {
    activePhotoIndexRef.current = activePhotoIndex;
  }, [activePhotoIndex]);

  useEffect(() => {
    pointSizeRef.current = pointSize;
    if (pointsMatRef.current) {
      pointsMatRef.current.size = pointSize;
    }
    requestRenderRef.current();
  }, [pointSize]);

  useEffect(() => {
    warpStrengthRef.current = warpStrength;
    applyWarpRef.current();
    requestRenderRef.current();
  }, [warpStrength]);

  // Navigation & animation state
  const targetCamPos = useRef<THREE.Vector3>(new THREE.Vector3());
  const targetLookAt = useRef<THREE.Vector3>(new THREE.Vector3());
  const currentLookAt = useRef<THREE.Vector3>(new THREE.Vector3());
  const isNavigating = useRef<boolean>(false);
  const isUserDragging = useRef<boolean>(false);
  const dragModeRef = useRef<NavigationTool>('orbit');
  const pointerDownPos = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const lastPointerPos = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const lastRaycastTime = useRef<number>(0);

  // Raycasting
  const raycaster = useRef<THREE.Raycaster>(new THREE.Raycaster());
  const mouse = useRef<THREE.Vector2>(new THREE.Vector2(-999, -999));
  const interactiveMeshes = useRef<Map<THREE.Object3D, number>>(new Map());
  const interactiveListRef = useRef<THREE.Object3D[]>([]);

  // Texture cache
  const textureCache = useRef<Map<string, THREE.Texture>>(new Map());

  // Update camera target, active/neighbor highlights, overlap link lines, and trigger dynamic Photosynth morph
  useEffect(() => {
    if (dataset.id !== lastDatasetIdRef.current) {
      lastDatasetIdRef.current = dataset.id;
      lastMorphIndexRef.current = activePhotoIndex;
      prevPhotoIndexRef.current = activePhotoIndex;
      morphProgressRef.current = 1.0;
    } else if (activePhotoIndex !== lastMorphIndexRef.current) {
      prevPhotoIndexRef.current = lastMorphIndexRef.current;
      lastMorphIndexRef.current = activePhotoIndex;
      morphProgressRef.current = 0.0;
    }
    const photo = dataset.photos[activePhotoIndex];
    if (photo) {
      targetCamPos.current.set(photo.pose.position[0], photo.pose.position[1], photo.pose.position[2]);
      targetLookAt.current.set(photo.pose.target[0], photo.pose.target[1], photo.pose.target[2]);
      isNavigating.current = true;
    }

    const neighborSet = new Set(photo?.neighbors || []);
    applyWarpRef.current();

    // Highlight active photo strongly, overlapping neighbors clearly, and distant photos subtly
    photoVisualsRef.current.forEach((v, idx) => {
      const p = dataset.photos[idx];
      const isActive = idx === activePhotoIndex;
      const isNeighbor = p ? neighborSet.has(p.id) : false;

      v.quadMat.opacity = isActive ? 0.94 : isNeighbor ? 0.68 : 0.18;
      v.borderMat.color.setHex(isActive ? 0x22c55e : isNeighbor ? 0x38bdf8 : 0x64748b);
      v.borderMat.opacity = isActive ? 0.95 : isNeighbor ? 0.8 : 0.2;
      v.frustumMat.color.setHex(isActive ? 0xf59e0b : isNeighbor ? 0x38bdf8 : 0x475569);
      v.frustumMat.opacity = isActive ? 0.8 : isNeighbor ? 0.42 : 0.12;
      v.camMarkerMat.color.setHex(isActive ? 0xf59e0b : isNeighbor ? 0x22d3ee : 0x64748b);
      v.camMarkerMat.opacity = isNeighbor ? 0.85 : 0.35;
      // Hide the active camera's own marker sphere so it never sits directly inside the viewer lens
      v.camMarkerMesh.visible = !isActive;
    });

    // Rebuild overlap connection lines, matched correspondence tie-lines, and compact navigation arrows
    const arrowsGroup = arrowsGroupRef.current;
    if (arrowsGroup && photo) {
      arrowsGroup.children.forEach((child) => {
        interactiveMeshes.current.delete(child);
        if ((child as THREE.Mesh).geometry) (child as THREE.Mesh).geometry.dispose();
        const mat = (child as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      arrowsGroup.clear();

      const activeVis = photoVisualsRef.current[activePhotoIndex];
      const camPos = new THREE.Vector3(...photo.pose.position);

      photo.neighbors.forEach((nbrId) => {
        const nbr = dataset.photos.find((p) => p.id === nbrId);
        if (!nbr) return;

        const nbrPos = new THREE.Vector3(...nbr.pose.position);
        const dir = new THREE.Vector3().subVectors(nbrPos, camPos);
        const segLen = dir.length();
        if (segLen > 0.01) dir.divideScalar(segLen);

        // Cyan camera-graph overlap edge
        const lineGeo = new THREE.BufferGeometry().setFromPoints([camPos, nbrPos]);
        const lineMat = new THREE.LineBasicMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.55,
        });
        arrowsGroup.add(new THREE.Line(lineGeo, lineMat));

        // Draw matched feature correspondence rays directly between the two photo quads
        const nbrVis = photoVisualsRef.current[nbr.index];
        const ov = photo.overlaps?.find((o) => o.neighborId === nbr.id);
        if (activeVis && nbrVis && ov?.correspondences && ov.correspondences.length > 0) {
          const tiePoints: THREE.Vector3[] = [];
          ov.correspondences.slice(0, 6).forEach((c) => {
            const pA = new THREE.Vector3()
              .copy(activeVis.planeCenter)
              .addScaledVector(activeVis.right, (c.ax - 0.5) * activeVis.planeWidth)
              .addScaledVector(activeVis.up, (0.5 - c.ay) * activeVis.planeHeight);
            const pB = new THREE.Vector3()
              .copy(nbrVis.planeCenter)
              .addScaledVector(nbrVis.right, (c.bx - 0.5) * nbrVis.planeWidth)
              .addScaledVector(nbrVis.up, (0.5 - c.by) * nbrVis.planeHeight);
            tiePoints.push(pA, pB);
          });
          const tieGeo = new THREE.BufferGeometry().setFromPoints(tiePoints);
          const tieMat = new THREE.LineBasicMaterial({
            color: 0x34d399,
            transparent: true,
            opacity: 0.48,
          });
          arrowsGroup.add(new THREE.LineSegments(tieGeo, tieMat));
        }

        // Compact golden navigation cone offset slightly below eye level so it never blocks the photo
        const arrowDist = Math.min(1.4, Math.max(0.85, segLen * 0.45));
        const arrowPos = new THREE.Vector3().copy(camPos).addScaledVector(dir, arrowDist);
        arrowPos.y -= 0.18;

        const arrowGeo = new THREE.ConeGeometry(0.075, 0.2, 8);
        arrowGeo.rotateX(Math.PI / 2);
        const arrowMat = new THREE.MeshBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.88,
        });
        const arrowMesh = new THREE.Mesh(arrowGeo, arrowMat);
        arrowMesh.position.copy(arrowPos);
        arrowMesh.lookAt(new THREE.Vector3().copy(arrowPos).add(dir));
        arrowMesh.userData = { photoIndex: nbr.index, type: 'arrow' };
        arrowsGroup.add(arrowMesh);
        interactiveMeshes.current.set(arrowMesh, nbr.index);
      });
      interactiveListRef.current = Array.from(interactiveMeshes.current.keys());
    }
    requestRenderRef.current();
  }, [dataset, activePhotoIndex]);

  // Main Three.js Lifecycle
  useEffect(() => {
    const container = canvasMountRef.current;
    if (!container) return;

    // Detect software WebGL
    const isSoftwareGl = (() => {
      try {
        const gl = document.createElement('canvas').getContext('webgl2');
        if (!gl) return true;
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
        const gpu = String(gl.getParameter(param));
        gl.getExtension('WEBGL_lose_context')?.loseContext();
        return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
      } catch {
        return true;
      }
    })();
    isSoftwareGlRef.current = isSoftwareGl;

    // 1. Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(viewModeRef.current === 'pointcloud' ? 0x030712 : 0x070b14);
    scene.fog = new THREE.FogExp2(0x070b14, 0.025);
    sceneRef.current = scene;

    // 2. Camera
    const aspect = container.clientWidth / container.clientHeight || 1;
    const camera = new THREE.PerspectiveCamera(52, aspect, 0.1, 1000);
    const initialPhoto = dataset.photos[activePhotoIndexRef.current] || dataset.photos[0];
    if (initialPhoto) {
      camera.position.set(initialPhoto.pose.position[0], initialPhoto.pose.position[1], initialPhoto.pose.position[2]);
      currentLookAt.current.set(initialPhoto.pose.target[0], initialPhoto.pose.target[1], initialPhoto.pose.target[2]);
      camera.lookAt(currentLookAt.current);
      targetCamPos.current.copy(camera.position);
      targetLookAt.current.copy(currentLookAt.current);
    }
    cameraRef.current = camera;

    // 3. Renderer
    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
      alpha: false,
    });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    rendererRef.current = renderer;

    container.appendChild(renderer.domElement);

    // 4. Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0xfff7ed, 1.2);
    dirLight.position.set(10, 20, 15);
    scene.add(dirLight);

    const blueFill = new THREE.DirectionalLight(0x38bdf8, 0.4);
    blueFill.position.set(-10, -5, -10);
    scene.add(blueFill);

    // 5. Point Cloud Geometry
    const pointsGeo = new THREE.BufferGeometry();
    pointsGeo.setAttribute('position', new THREE.BufferAttribute(dataset.points, 3));
    pointsGeo.setAttribute('color', new THREE.BufferAttribute(dataset.pointColors, 3));

    // Custom crisp circular particle texture for point cloud
    const createCircleTexture = () => {
      const c = document.createElement('canvas');
      c.width = 32;
      c.height = 32;
      const ctx = c.getContext('2d');
      if (ctx) {
        const grad = ctx.createRadialGradient(16, 16, 0, 16, 16, 14);
        grad.addColorStop(0, 'rgba(255,255,255,1)');
        grad.addColorStop(0.7, 'rgba(255,255,255,0.92)');
        grad.addColorStop(1, 'rgba(255,255,255,0)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, 32, 32);
      }
      return new THREE.CanvasTexture(c);
    };
    const circleTexture = createCircleTexture();

    const pointsMat = new THREE.PointsMaterial({
      size: pointSizeRef.current,
      sizeAttenuation: false,
      vertexColors: true,
      map: circleTexture,
      transparent: true,
      opacity: 0.94,
      blending: THREE.NormalBlending,
      depthWrite: true,
      alphaTest: 0.18,
    });
    pointsMatRef.current = pointsMat;

    const pointsMesh = new THREE.Points(pointsGeo, pointsMat);
    scene.add(pointsMesh);
    pointsRef.current = pointsMesh;

    // 6. Photo Planes & Frustums
    const photoGroup = new THREE.Group();
    scene.add(photoGroup);
    photoGroupRef.current = photoGroup;

    const arrowsGroup = new THREE.Group();
    scene.add(arrowsGroup);
    arrowsGroupRef.current = arrowsGroup;

    interactiveMeshes.current.clear();
    photoVisualsRef.current = [];

    const loader = new THREE.TextureLoader();

    const activeNeighbors = new Set(dataset.photos[activePhotoIndexRef.current]?.neighbors || []);

    dataset.photos.forEach((photo, idx) => {
      const { position, target, fov, aspect: photoAspect } = photo.pose;
      const camPos = new THREE.Vector3(...position);
      const lookTarget = new THREE.Vector3(...target);

      // Compact viewing plate distance so overlapping cameras sit cleanly without slicing through the core scene
      const planeDistance = 1.25;
      const fovRad = (fov * Math.PI) / 180;
      const planeHeight = 2 * Math.tan(fovRad / 2) * planeDistance;
      const planeWidth = planeHeight * (photoAspect || 1.33);

      // Right-handed camera basis matching Three.js projection and reconstructPointCloud
      const fwd = new THREE.Vector3().subVectors(lookTarget, camPos).normalize();
      const right = new THREE.Vector3().crossVectors(fwd, _worldUp).normalize();
      const up = new THREE.Vector3().crossVectors(right, fwd).normalize();

      const planeCenter = new THREE.Vector3().copy(camPos).addScaledVector(fwd, planeDistance);

      // 4 corners of the photo plane in world space
      const halfW = planeWidth / 2;
      const halfH = planeHeight / 2;
      const cTL = new THREE.Vector3().copy(planeCenter).addScaledVector(right, -halfW).addScaledVector(up, halfH);
      const cTR = new THREE.Vector3().copy(planeCenter).addScaledVector(right, halfW).addScaledVector(up, halfH);
      const cBR = new THREE.Vector3().copy(planeCenter).addScaledVector(right, halfW).addScaledVector(up, -halfH);
      const cBL = new THREE.Vector3().copy(planeCenter).addScaledVector(right, -halfW).addScaledVector(up, -halfH);

      // Create Subdivided 12x12 Photo Quad Mesh for steep dynamic Photosynth perspective warping
      const quadGeo = new THREE.PlaneGeometry(planeWidth, planeHeight, 12, 12);
      const baseLocalPos = new Float32Array(
        (quadGeo.attributes.position as THREE.BufferAttribute).array as Float32Array
      );
      let texture = textureCache.current.get(photo.url);
      if (!texture) {
        texture = loader.load(photo.url, () => {
          requestRenderRef.current();
        });
        texture.colorSpace = THREE.SRGBColorSpace;
        textureCache.current.set(photo.url, texture);
      }

      const isActive = idx === activePhotoIndexRef.current;
      const isNeighbor = activeNeighbors.has(photo.id);
      const quadMat = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        opacity: isActive ? 0.94 : isNeighbor ? 0.62 : 0.22,
        side: THREE.DoubleSide,
        depthWrite: false,
      });

      const quadMesh = new THREE.Mesh(quadGeo, quadMat);
      quadMesh.position.copy(planeCenter);
      quadMesh.lookAt(camPos);
      quadMesh.userData = { photoIndex: idx, type: 'photo' };
      photoGroup.add(quadMesh);
      interactiveMeshes.current.set(quadMesh, idx);

      // Crisp border line tracing full 12-segment perimeter of the photo plane (bends dynamically when mesh warps!)
      const segsPerEdge = 12;
      const borderPts: THREE.Vector3[] = [];
      for (let i = 0; i < segsPerEdge; i++) borderPts.push(new THREE.Vector3().lerpVectors(cTL, cTR, i / segsPerEdge));
      for (let i = 0; i < segsPerEdge; i++) borderPts.push(new THREE.Vector3().lerpVectors(cTR, cBR, i / segsPerEdge));
      for (let i = 0; i < segsPerEdge; i++) borderPts.push(new THREE.Vector3().lerpVectors(cBR, cBL, i / segsPerEdge));
      for (let i = 0; i < segsPerEdge; i++) borderPts.push(new THREE.Vector3().lerpVectors(cBL, cTL, i / segsPerEdge));
      borderPts.push(cTL.clone());
      const borderGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
      const borderMat = new THREE.LineBasicMaterial({
        color: isActive ? 0x22c55e : isNeighbor ? 0x38bdf8 : 0x64748b,
        transparent: true,
        opacity: isActive ? 0.95 : isNeighbor ? 0.75 : 0.25,
      });
      const borderLine = new THREE.Line(borderGeo, borderMat);
      photoGroup.add(borderLine);

      // Wireframe Frustum Pyramid lines (from eye position to 4 corners)
      const frustumGeo = new THREE.BufferGeometry().setFromPoints([
        camPos, cTL,
        camPos, cTR,
        camPos, cBR,
        camPos, cBL,
      ]);
      const frustumMat = new THREE.LineBasicMaterial({
        color: isActive ? 0xf59e0b : isNeighbor ? 0x38bdf8 : 0x475569,
        transparent: true,
        opacity: isActive ? 0.85 : isNeighbor ? 0.45 : 0.16,
      });
      photoGroup.add(new THREE.LineSegments(frustumGeo, frustumMat));

      // Compact sleek Camera station marker sphere (hidden on active camera)
      const camMarkerGeo = new THREE.SphereGeometry(0.042, 10, 10);
      const camMarkerMat = new THREE.MeshBasicMaterial({
        color: isActive ? 0xf59e0b : isNeighbor ? 0x22d3ee : 0x64748b,
        transparent: true,
        opacity: isNeighbor ? 0.85 : 0.35,
      });
      const camMarker = new THREE.Mesh(camMarkerGeo, camMarkerMat);
      camMarker.position.copy(camPos);
      camMarker.visible = !isActive;
      camMarker.userData = { photoIndex: idx, type: 'camera' };
      photoGroup.add(camMarker);
      interactiveMeshes.current.set(camMarker, idx);

      photoVisualsRef.current.push({
        quadMesh,
        quadGeo,
        baseLocalPos,
        borderLine,
        quadMat,
        borderMat,
        frustumMat,
        camMarkerMat,
        camMarkerMesh: camMarker,
        planeCenter: planeCenter.clone(),
        right: right.clone(),
        up: up.clone(),
        fwd: fwd.clone(),
        camPos: camPos.clone(),
        planeWidth,
        planeHeight,
      });
    });

    // Populate initial overlap lines, tie-lines, and compact navigation arrows for active photo
    const initialActive = dataset.photos[activePhotoIndexRef.current];
    const initialActiveVis = photoVisualsRef.current[activePhotoIndexRef.current];
    if (initialActive) {
      const camPos = new THREE.Vector3(...initialActive.pose.position);
      initialActive.neighbors.forEach((nbrId) => {
        const nbr = dataset.photos.find((p) => p.id === nbrId);
        if (!nbr) return;

        const nbrPos = new THREE.Vector3(...nbr.pose.position);
        const dir = new THREE.Vector3().subVectors(nbrPos, camPos);
        const segLen = dir.length();
        if (segLen > 0.01) dir.divideScalar(segLen);

        const lineGeo = new THREE.BufferGeometry().setFromPoints([camPos, nbrPos]);
        const lineMat = new THREE.LineBasicMaterial({
          color: 0x22d3ee,
          transparent: true,
          opacity: 0.55,
        });
        arrowsGroup.add(new THREE.Line(lineGeo, lineMat));

        const nbrVis = photoVisualsRef.current[nbr.index];
        const ov = initialActive.overlaps?.find((o) => o.neighborId === nbr.id);
        if (initialActiveVis && nbrVis && ov?.correspondences && ov.correspondences.length > 0) {
          const tiePoints: THREE.Vector3[] = [];
          ov.correspondences.slice(0, 6).forEach((c) => {
            const pA = new THREE.Vector3()
              .copy(initialActiveVis.planeCenter)
              .addScaledVector(initialActiveVis.right, (c.ax - 0.5) * initialActiveVis.planeWidth)
              .addScaledVector(initialActiveVis.up, (0.5 - c.ay) * initialActiveVis.planeHeight);
            const pB = new THREE.Vector3()
              .copy(nbrVis.planeCenter)
              .addScaledVector(nbrVis.right, (c.bx - 0.5) * nbrVis.planeWidth)
              .addScaledVector(nbrVis.up, (0.5 - c.by) * nbrVis.planeHeight);
            tiePoints.push(pA, pB);
          });
          const tieGeo = new THREE.BufferGeometry().setFromPoints(tiePoints);
          const tieMat = new THREE.LineBasicMaterial({
            color: 0x34d399,
            transparent: true,
            opacity: 0.48,
          });
          arrowsGroup.add(new THREE.LineSegments(tieGeo, tieMat));
        }

        const arrowDist = Math.min(1.4, Math.max(0.85, segLen * 0.45));
        const arrowPos = new THREE.Vector3().copy(camPos).addScaledVector(dir, arrowDist);
        arrowPos.y -= 0.18;
        const arrowGeo = new THREE.ConeGeometry(0.075, 0.2, 8);
        arrowGeo.rotateX(Math.PI / 2);
        const arrowMat = new THREE.MeshBasicMaterial({
          color: 0xf59e0b,
          transparent: true,
          opacity: 0.88,
        });
        const arrowMesh = new THREE.Mesh(arrowGeo, arrowMat);
        arrowMesh.position.copy(arrowPos);
        arrowMesh.lookAt(new THREE.Vector3().copy(arrowPos).add(dir));
        arrowMesh.userData = { photoIndex: nbr.index, type: 'arrow' };
        arrowsGroup.add(arrowMesh);
        interactiveMeshes.current.set(arrowMesh, nbr.index);
      });
    }

    // 6b. Numbered Manual Tie-Points (3D landmarks + floating #N sprite badges + converging rays)
    const tieGroup = new THREE.Group();
    scene.add(tieGroup);
    const tieTextures: THREE.Texture[] = [];

    const createNumberBadgeTexture = (num: number, colorHex: string): THREE.CanvasTexture => {
      const c = document.createElement('canvas');
      c.width = 64;
      c.height = 64;
      const ctx = c.getContext('2d');
      if (ctx) {
        ctx.fillStyle = colorHex;
        ctx.beginPath();
        ctx.arc(32, 32, 26, 0, Math.PI * 2);
        ctx.fill();
        ctx.lineWidth = 4;
        ctx.strokeStyle = '#050811';
        ctx.stroke();
        ctx.fillStyle = '#050811';
        ctx.font = 'bold 30px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(num), 32, 33);
      }
      const tex = new THREE.CanvasTexture(c);
      tieTextures.push(tex);
      return tex;
    };

    if (dataset.tiePoints && dataset.tiePoints.length > 0) {
      const triList = triangulateManualTiePoints(dataset.photos, dataset.tiePoints);
      const photoIdxById = new Map<string, number>();
      dataset.photos.forEach((p) => photoIdxById.set(p.id, p.index));

      triList.forEach(({ tiePoint, position }) => {
        const ptVec = new THREE.Vector3(...position);
        const col = new THREE.Color(tiePoint.color);

        // Crisp glowing 3D diamond anchor
        const markerGeo = new THREE.OctahedronGeometry(0.11, 0);
        const markerMat = new THREE.MeshBasicMaterial({ color: col });
        const markerMesh = new THREE.Mesh(markerGeo, markerMat);
        markerMesh.position.copy(ptVec);
        tieGroup.add(markerMesh);

        // Floating numbered sprite badge (#1, #2, ...)
        const badgeTex = createNumberBadgeTexture(tiePoint.number, tiePoint.color);
        const badgeMat = new THREE.SpriteMaterial({
          map: badgeTex,
          transparent: true,
          depthTest: false,
        });
        const badge = new THREE.Sprite(badgeMat);
        badge.position.set(position[0], position[1] + 0.28, position[2]);
        badge.scale.set(0.36, 0.36, 1);
        tieGroup.add(badge);

        // Matching-color rays from each photo plane pin straight to the triangulated 3D point
        const rayPoints: THREE.Vector3[] = [];
        tiePoint.observations.forEach((obs) => {
          const pIdx = photoIdxById.get(obs.photoId);
          if (pIdx === undefined) return;
          const vis = photoVisualsRef.current[pIdx];
          if (!vis) return;
          const pinPos = new THREE.Vector3()
            .copy(vis.planeCenter)
            .addScaledVector(vis.right, (obs.x - 0.5) * vis.planeWidth)
            .addScaledVector(vis.up, (0.5 - obs.y) * vis.planeHeight);
          rayPoints.push(pinPos, ptVec);
        });
        if (rayPoints.length > 0) {
          const rayGeo = new THREE.BufferGeometry().setFromPoints(rayPoints);
          const rayMat = new THREE.LineBasicMaterial({
            color: col,
            transparent: true,
            opacity: 0.72,
          });
          tieGroup.add(new THREE.LineSegments(rayGeo, rayMat));
        }
      });
    }

    interactiveListRef.current = Array.from(interactiveMeshes.current.keys());

    // 7. Ground reference grid
    const grid = new THREE.GridHelper(30, 30, 0x1e293b, 0x0f172a);
    grid.position.y = -0.01;
    scene.add(grid);

    // 6c. Dynamic Photosynth Deformation Engine:
    // Applies steep elastic IDW/RBF perspective warping toward triangulated manual tie-points
    // and projective corner morphing during transitions between viewpoints.
    const triListForWarp =
      dataset.tiePoints && dataset.tiePoints.length > 0
        ? triangulateManualTiePoints(dataset.photos, dataset.tiePoints)
        : [];
    const _invQuat = new THREE.Quaternion();
    const _disp = new THREE.Vector3();
    const _worldCorner = new THREE.Vector3();

    // Build per-photo local warp anchors from manual tie-points (priority) and automatic matched overlaps
    interface WarpAnchor {
      u: number;
      v: number;
      dx: number;
      dy: number;
      dz: number;
      weight: number;
    }
    const perPhotoAnchors: WarpAnchor[][] = dataset.photos.map(() => []);

    const photoIdxByIdWarp = new Map<string, number>();
    dataset.photos.forEach((p) => photoIdxByIdWarp.set(p.id, p.index));

    const _rayDirA = new THREE.Vector3();
    const _rayDirB = new THREE.Vector3();
    const _rayW0 = new THREE.Vector3();
    const _ptA = new THREE.Vector3();
    const _ptB = new THREE.Vector3();
    const _midPt = new THREE.Vector3();
    const _restW = new THREE.Vector3();
    const _toLm = new THREE.Vector3();
    const _ideal = new THREE.Vector3();
    const _deltaW = new THREE.Vector3();

    const addWarpAnchor = (
      pIdx: number,
      u: number,
      v: number,
      target3D: THREE.Vector3,
      maxPull: number,
      weight: number,
    ) => {
      const vis = photoVisualsRef.current[pIdx];
      if (!vis) return;

      _restW
        .copy(vis.planeCenter)
        .addScaledVector(vis.right, (u - 0.5) * vis.planeWidth)
        .addScaledVector(vis.up, (0.5 - v) * vis.planeHeight);

      _toLm.subVectors(target3D, vis.camPos);
      const depthProj = _toLm.dot(vis.fwd);
      if (depthProj <= 0.35) return;

      const planeDist = 1.25;
      _ideal.copy(vis.camPos).addScaledVector(_toLm, planeDist / depthProj);

      _deltaW.subVectors(_ideal, _restW);
      if (_deltaW.length() > maxPull) _deltaW.setLength(maxPull);

      _invQuat.copy(vis.quadMesh.quaternion).invert();
      _deltaW.applyQuaternion(_invQuat);

      const relief = Math.max(-0.22, Math.min(0.22, (depthProj - 5.2) * -0.04));

      perPhotoAnchors[pIdx].push({
        u,
        v,
        dx: _deltaW.x,
        dy: _deltaW.y,
        dz: _deltaW.z + relief,
        weight,
      });
    };

    // 1. Priority anchors from numbered manual tie-points
    triListForWarp.forEach(({ tiePoint, position }) => {
      const target3D = new THREE.Vector3(...position);
      tiePoint.observations.forEach((obs) => {
        const pIdx = photoIdxByIdWarp.get(obs.photoId);
        if (pIdx === undefined) return;
        addWarpAnchor(pIdx, obs.x, obs.y, target3D, 0.72, 1.0);
      });
    });

    // 2. Complementary anchors from automatic overlap correspondences (so photos warp steeply out of the box)
    dataset.photos.forEach((photo) => {
      const visA = photoVisualsRef.current[photo.index];
      if (!visA || !photo.overlaps) return;
      const hasManual = perPhotoAnchors[photo.index].length >= 3;
      const corrWeight = hasManual ? 0.32 : 0.75;
      const maxPull = hasManual ? 0.35 : 0.52;

      photo.overlaps.slice(0, 3).forEach((ov) => {
        const nbrIdx = photoIdxByIdWarp.get(ov.neighborId);
        if (nbrIdx === undefined || nbrIdx <= photo.index) return;
        const visB = photoVisualsRef.current[nbrIdx];
        if (!visB || !ov.correspondences || ov.correspondences.length === 0) return;

        ov.correspondences.slice(0, 5).forEach((c) => {
          // Ray through photo A correspondence pixel (ax, ay)
          _ptA
            .copy(visA.planeCenter)
            .addScaledVector(visA.right, (c.ax - 0.5) * visA.planeWidth)
            .addScaledVector(visA.up, (0.5 - c.ay) * visA.planeHeight);
          _rayDirA.subVectors(_ptA, visA.camPos).normalize();

          // Ray through photo B correspondence pixel (bx, by)
          _ptB
            .copy(visB.planeCenter)
            .addScaledVector(visB.right, (c.bx - 0.5) * visB.planeWidth)
            .addScaledVector(visB.up, (0.5 - c.by) * visB.planeHeight);
          _rayDirB.subVectors(_ptB, visB.camPos).normalize();

          // Closest approach between the two 3D rays
          _rayW0.subVectors(visA.camPos, visB.camPos);
          const b = _rayDirA.dot(_rayDirB);
          const denom = 1 - b * b;
          if (denom < 0.04) return;
          const d = _rayDirA.dot(_rayW0);
          const e = _rayDirB.dot(_rayW0);
          const tA = (b * e - d) / denom;
          const tB = (e - b * d) / denom;
          if (tA < 0.6 || tA > 24 || tB < 0.6 || tB > 24) return;

          _ptA.copy(visA.camPos).addScaledVector(_rayDirA, tA);
          _ptB.copy(visB.camPos).addScaledVector(_rayDirB, tB);
          if (_ptA.distanceTo(_ptB) > 4.5) return;

          _midPt.addVectors(_ptA, _ptB).multiplyScalar(0.5);
          addWarpAnchor(photo.index, c.ax, c.ay, _midPt, maxPull, corrWeight);
          addWarpAnchor(nbrIdx, c.bx, c.by, _midPt, maxPull, corrWeight);
        });
      });
    });

    const applyWarp = () => {
      const strength = warpStrengthRef.current;
      const morphT = morphProgressRef.current;
      const activeIdx = activePhotoIndexRef.current;
      const prevIdx = prevPhotoIndexRef.current;
      const activeVis = photoVisualsRef.current[activeIdx];
      const prevVis = photoVisualsRef.current[prevIdx];
      const activePhoto = dataset.photos[activeIdx];

      // Check matched shift between prevPhoto and activePhoto for classic Photosynth flight morphing
      const transitionShift =
        activePhoto && prevIdx !== activeIdx
          ? activePhoto.overlaps?.find((o) => o.neighborId === dataset.photos[prevIdx]?.id)
          : undefined;

      // Smooth bell curve (peaks mid-flight, 0 at start/end for active landing)
      const morphBell = morphT < 1 ? Math.sin(morphT * Math.PI) : 0;

      photoVisualsRef.current.forEach((vis, idx) => {
        const posAttr = vis.quadGeo.attributes.position as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;
        const base = vis.baseLocalPos;
        const anchors = perPhotoAnchors[idx];
        const segX = 12;
        const segY = 12;
        const cols = segX + 1;

        const isTransitionPair = morphT < 1 && (idx === activeIdx || idx === prevIdx);
        const dirSign = idx === prevIdx ? 1 : -1;

        // Subtle projective skew from neighbor shift during flight morph
        const skewX = isTransitionPair && transitionShift ? transitionShift.shiftX * 0.55 * dirSign * morphBell * strength : 0;
        const skewY = isTransitionPair && transitionShift ? -transitionShift.shiftY * 0.45 * dirSign * morphBell * strength : 0;
        const tiltZ = isTransitionPair ? 0.34 * morphBell * strength * (idx === prevIdx ? 1 : -0.6) : 0;

        // Keep active resting photo slightly flatter after landing unless user dials Warp > 1.0
        const restScale = idx === activeIdx ? Math.min(1, morphT * 0.85 + 0.15) : 1.0;
        const effectiveStrength = strength * (idx === activeIdx ? Math.max(0.35, 1.0 - (1 - restScale) * 0.4) : 1.0);

        for (let r = 0; r <= segY; r++) {
          const v = r / segY; // 0 top .. 1 bottom
          const ny = (0.5 - v) * 2; // +1 top .. -1 bottom
          for (let c = 0; c <= segX; c++) {
            const u = c / segX; // 0 left .. 1 right
            const nx = (u - 0.5) * 2; // -1 left .. +1 right
            const vIdx = (r * cols + c) * 3;

            let px = base[vIdx];
            let py = base[vIdx + 1];
            let pz = base[vIdx + 2];

            // 1. Elastic IDW tie-point deformation
            if (anchors.length > 0 && effectiveStrength > 0.001) {
              let sumW = 0;
              let sumX = 0, sumY = 0, sumZ = 0;
              for (let k = 0; k < anchors.length; k++) {
                const a = anchors[k];
                const du = u - a.u;
                const dv = v - a.v;
                const w = a.weight / (du * du + dv * dv + 0.045);
                sumW += w;
                sumX += a.dx * w;
                sumY += a.dy * w;
                sumZ += a.dz * w;
              }
              if (sumW > 0) {
                px += (sumX / sumW) * effectiveStrength;
                py += (sumY / sumW) * effectiveStrength;
                pz += (sumZ / sumW) * effectiveStrength;
              }
            }

            // 2. Dynamic projective Photosynth flight morphing
            if (isTransitionPair && strength > 0.001) {
              const perspectiveTaper = 1 + nx * skewX * 0.35;
              px += ny * skewX * 0.25 + nx * morphBell * 0.14 * strength * dirSign;
              py = py * perspectiveTaper + nx * skewY * 0.22;
              pz += (nx * skewX * 0.55 + ny * skewY * 0.45) - (nx * nx + ny * ny) * 0.08 * tiltZ;
            }

            // Extra subtle projective pull when viewing neighbors relative to the active camera plane
            if (activeVis && prevVis && idx === prevIdx && morphT < 1 && strength > 0.001) {
              _disp.copy(activeVis.planeCenter).sub(prevVis.planeCenter).multiplyScalar(morphBell * 0.12 * strength);
              _invQuat.copy(vis.quadMesh.quaternion).invert();
              _disp.applyQuaternion(_invQuat);
              px += _disp.x * (0.5 + Math.abs(nx) * 0.5);
              py += _disp.y * (0.5 + Math.abs(ny) * 0.5);
            }

            arr[vIdx] = px;
            arr[vIdx + 1] = py;
            arr[vIdx + 2] = pz;
          }
        }

        posAttr.needsUpdate = true;

        // Keep glowing border frame locked to all 49 warped perimeter vertices of the 12x12 photo mesh
        const borderAttr = vis.borderLine.geometry.attributes.position as THREE.BufferAttribute;
        vis.quadMesh.updateMatrixWorld();
        let bi = 0;
        const setBorderPt = (vertexIndex: number) => {
          const i3 = vertexIndex * 3;
          _worldCorner.set(arr[i3], arr[i3 + 1], arr[i3 + 2]).applyMatrix4(vis.quadMesh.matrixWorld);
          borderAttr.setXYZ(bi++, _worldCorner.x, _worldCorner.y, _worldCorner.z);
        };
        for (let c = 0; c < segX; c++) setBorderPt(c);                           // top edge (TL -> TR)
        for (let r = 0; r < segY; r++) setBorderPt(r * cols + segX);             // right edge (TR -> BR)
        for (let c = segX; c > 0; c--) setBorderPt(segY * cols + c);             // bottom edge (BR -> BL)
        for (let r = segY; r > 0; r--) setBorderPt(r * cols);                    // left edge (BL -> TL)
        setBorderPt(0);                                                          // close loop at TL
        borderAttr.needsUpdate = true;

        // Also update subtle perspective cross-fade opacity during flight morph
        if (idx === prevIdx && activeIdx !== prevIdx) {
          if (morphT < 1) {
            vis.quadMat.opacity = THREE.MathUtils.lerp(0.92, 0.52, morphT);
          } else {
            const prevPhoto = dataset.photos[prevIdx];
            const isPrevNeighbor = prevPhoto ? (activePhoto?.neighbors || []).includes(prevPhoto.id) : false;
            vis.quadMat.opacity = isPrevNeighbor ? 0.68 : 0.18;
          }
        }
      });
    };
    applyWarpRef.current = applyWarp;
    applyWarp();

    // 8. Coalesced On-Demand Rendering (with software-WebGL fence pacing)
    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let disposed = false;
    let lastTimestamp = performance.now();

    const afterDraw = (cb: () => void) => {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      if (!gl || !gl.fenceSync) {
        frameId = window.setTimeout(cb, 32);
        return;
      }
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync) gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 16);
        }
      };
      frameId = window.setTimeout(poll, 5);
    };

    const requestRender = () => {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame((now) => {
        if (disposed) return;
        renderDirty = false;
        const delta = Math.min((now - lastTimestamp) / 1000, 0.08);
        lastTimestamp = now;
        const speed = transitionSpeedRef.current;

        // Advance Photosynth dynamic projective morph transition
        if (morphProgressRef.current < 1.0) {
          morphProgressRef.current = Math.min(1.0, morphProgressRef.current + delta * Math.max(1.2, speed * 0.42));
          applyWarp();
          if (morphProgressRef.current < 1.0) renderDirty = true;
        }

        // Smooth camera glide until arrival
        if (isNavigating.current) {
          camera.position.x = THREE.MathUtils.damp(camera.position.x, targetCamPos.current.x, speed, delta);
          camera.position.y = THREE.MathUtils.damp(camera.position.y, targetCamPos.current.y, speed, delta);
          camera.position.z = THREE.MathUtils.damp(camera.position.z, targetCamPos.current.z, speed, delta);

          currentLookAt.current.x = THREE.MathUtils.damp(currentLookAt.current.x, targetLookAt.current.x, speed, delta);
          currentLookAt.current.y = THREE.MathUtils.damp(currentLookAt.current.y, targetLookAt.current.y, speed, delta);
          currentLookAt.current.z = THREE.MathUtils.damp(currentLookAt.current.z, targetLookAt.current.z, speed, delta);

          camera.lookAt(currentLookAt.current);

          const dist = camera.position.distanceTo(targetCamPos.current);
          const lookDist = currentLookAt.current.distanceTo(targetLookAt.current);
          if (dist < 0.03 && lookDist < 0.03) {
            camera.position.copy(targetCamPos.current);
            currentLookAt.current.copy(targetLookAt.current);
            camera.lookAt(currentLookAt.current);
            isNavigating.current = false;
          } else {
            renderDirty = true;
          }
        }

        // Sync visibility flags
        if (pointsRef.current) {
          pointsRef.current.visible = showPointCloudRef.current;
        }
        if (photoGroupRef.current) {
          photoGroupRef.current.visible = viewModeRef.current !== 'pointcloud';
        }
        if (arrowsGroupRef.current) {
          arrowsGroupRef.current.visible = viewModeRef.current !== 'pointcloud';
        }

        renderer.render(scene, camera);

        const done = () => {
          renderBusy = false;
          if (renderDirty && !disposed) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    };
    requestRenderRef.current = requestRender;

    // Resize Handler
    const handleResize = () => {
      if (!container || !camera || !renderer) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      requestRender();
    };
    window.addEventListener('resize', handleResize);

    // Trigger initial paint
    requestRender();

    // Keyboard WASD walk/strafe inside 3D viewport
    const handleWalkKey = (e: KeyboardEvent) => {
      if (['INPUT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return;
      const key = e.key.toLowerCase();
      if (!['w', 'a', 's', 'd', 'q', 'e'].includes(key)) return;

      const step = 0.55;
      _fwd.subVectors(currentLookAt.current, camera.position).normalize();
      _right.crossVectors(_fwd, _worldUp).normalize();
      _panDelta.set(0, 0, 0);

      if (key === 'w') _panDelta.addScaledVector(_fwd, step);
      else if (key === 's') _panDelta.addScaledVector(_fwd, -step);
      else if (key === 'd') _panDelta.addScaledVector(_right, step);
      else if (key === 'a') _panDelta.addScaledVector(_right, -step);
      else if (key === 'e') _panDelta.y += step * 0.8;
      else if (key === 'q') _panDelta.y -= step * 0.8;

      camera.position.add(_panDelta);
      currentLookAt.current.add(_panDelta);
      isNavigating.current = false;
      requestRender();
    };
    window.addEventListener('keydown', handleWalkKey);

    // Clean up
    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      window.clearTimeout(frameId);
      requestRenderRef.current = () => {};
      window.removeEventListener('resize', handleResize);
      window.removeEventListener('keydown', handleWalkKey);
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      photoGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      arrowsGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      tieGroup.traverse((obj) => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        const mat = (obj as THREE.Mesh).material;
        if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
        else if (mat) mat.dispose();
      });
      tieTextures.forEach((t) => t.dispose());
      grid.geometry.dispose();
      if (Array.isArray(grid.material)) grid.material.forEach((m) => m.dispose());
      else grid.material.dispose();
      circleTexture.dispose();
      pointsGeo.dispose();
      pointsMat.dispose();
      pointsMatRef.current = null;
      pointsRef.current = null;
      photoGroupRef.current = null;
      arrowsGroupRef.current = null;
      photoVisualsRef.current = [];
      rendererRef.current = null;
      cameraRef.current = null;
      sceneRef.current = null;
      interactiveMeshes.current.clear();
      interactiveListRef.current = [];
      scene.clear();
      renderer.dispose();
    };
  }, [dataset]);

  // Handle Mouse Orbit, Pan, Hover & Click Raycasting
  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const container = mountRef.current;
    if (!container || !cameraRef.current) return;

    const rect = container.getBoundingClientRect();
    const pctX = ((e.clientX - rect.left) / rect.width) * 100;
    const pctY = ((e.clientY - rect.top) / rect.height) * 100;
    mouse.current.x = (pctX / 100) * 2 - 1;
    mouse.current.y = -(pctY / 100) * 2 + 1;

    // Orbit or Pan Dragging (immediately cancels camera glide)
    if (isUserDragging.current) {
      const dx = e.clientX - lastPointerPos.current.x;
      const dy = e.clientY - lastPointerPos.current.y;
      lastPointerPos.current = { x: e.clientX, y: e.clientY };

      const movedEnough =
        Math.abs(e.clientX - pointerDownPos.current.x) > 4 ||
        Math.abs(e.clientY - pointerDownPos.current.y) > 4;
      if (movedEnough) {
        isNavigating.current = false;
      }

      const camera = cameraRef.current;

      if (dragModeRef.current === 'pan' || e.shiftKey) {
        // Screen-plane pan proportional to distance to lookAt target
        const dist = Math.max(1.5, camera.position.distanceTo(currentLookAt.current));
        const panScale = dist * 0.0016;
        _fwd.subVectors(currentLookAt.current, camera.position).normalize();
        _right.crossVectors(_fwd, _worldUp).normalize();
        _up.crossVectors(_right, _fwd).normalize();

        _panDelta.set(0, 0, 0)
          .addScaledVector(_right, -dx * panScale)
          .addScaledVector(_up, dy * panScale);

        camera.position.add(_panDelta);
        currentLookAt.current.add(_panDelta);
      } else {
        const rotSpeed = 0.0045;
        _offset.subVectors(camera.position, currentLookAt.current);
        _spherical.setFromVector3(_offset);
        _spherical.theta -= dx * rotSpeed;
        _spherical.phi = Math.max(0.1, Math.min(Math.PI - 0.1, _spherical.phi - dy * rotSpeed));

        _offset.setFromSpherical(_spherical);
        camera.position.copy(currentLookAt.current).add(_offset);
        camera.lookAt(currentLookAt.current);
      }
      requestRenderRef.current();
      return;
    }

    // Update tooltip position directly without React re-render
    if (tooltipRef.current && hoveredPhotoIndexRef.current !== null) {
      tooltipRef.current.style.left = `${pctX}%`;
      tooltipRef.current.style.top = `${pctY}%`;
    }

    // Throttle hover raycasts (~45ms) so cursor movement never stalls the main thread
    const now = performance.now();
    if (now - lastRaycastTime.current < 45) return;
    lastRaycastTime.current = now;

    if (viewModeRef.current === 'pointcloud') {
      if (hoveredPhotoIndexRef.current !== null) {
        hoveredPhotoIndexRef.current = null;
        setHoveredPhotoIndex(null);
      }
      return;
    }

    raycaster.current.setFromCamera(mouse.current, cameraRef.current);
    const intersects = raycaster.current.intersectObjects(interactiveListRef.current, false);

    if (intersects.length > 0) {
      const idx = interactiveMeshes.current.get(intersects[0].object);
      if (idx !== undefined) {
        if (tooltipRef.current) {
          tooltipRef.current.style.left = `${pctX}%`;
          tooltipRef.current.style.top = `${pctY}%`;
        }
        if (idx !== hoveredPhotoIndexRef.current) {
          hoveredPhotoIndexRef.current = idx;
          setHoveredPhotoIndex(idx);
          audio.playKeypointChirp();
        }
      }
    } else if (hoveredPhotoIndexRef.current !== null) {
      hoveredPhotoIndexRef.current = null;
      setHoveredPhotoIndex(null);
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    isUserDragging.current = true;
    // Right-click (2), middle-click (1), Shift+Left-click, or Pan tool mode activates Pan
    if (e.button === 1 || e.button === 2 || e.shiftKey || toolModeRef.current === 'pan') {
      dragModeRef.current = 'pan';
    } else {
      dragModeRef.current = 'orbit';
    }
    pointerDownPos.current = { x: e.clientX, y: e.clientY };
    lastPointerPos.current = { x: e.clientX, y: e.clientY };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const wasDragging =
      Math.abs(e.clientX - pointerDownPos.current.x) > 5 ||
      Math.abs(e.clientY - pointerDownPos.current.y) > 5;
    const wasLeftClick = e.button === 0;
    isUserDragging.current = false;
    e.currentTarget.releasePointerCapture?.(e.pointerId);

    if (wasLeftClick && !wasDragging && cameraRef.current && viewModeRef.current !== 'pointcloud') {
      raycaster.current.setFromCamera(mouse.current, cameraRef.current);
      const intersects = raycaster.current.intersectObjects(interactiveListRef.current, false);

      if (intersects.length > 0) {
        const idx = interactiveMeshes.current.get(intersects[0].object);
        if (idx !== undefined) {
          audio.playSwoosh();
          onSelectPhoto(idx);
        }
      }
    }
  };

  const handleDoubleClick = () => {
    if (cameraRef.current && onDoublePhotoClick) {
      raycaster.current.setFromCamera(mouse.current, cameraRef.current);
      const intersects = raycaster.current.intersectObjects(interactiveListRef.current, false);
      if (intersects.length > 0) {
        const idx = interactiveMeshes.current.get(intersects[0].object);
        if (idx !== undefined) {
          onDoublePhotoClick(idx);
          return;
        }
      }
      onDoublePhotoClick(activePhotoIndex);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!cameraRef.current) return;
    const camera = cameraRef.current;
    const zoomDelta = e.deltaY * 0.008;

    _fwd.subVectors(currentLookAt.current, camera.position).normalize();
    camera.position.addScaledVector(_fwd, -zoomDelta);
    currentLookAt.current.addScaledVector(_fwd, -zoomDelta * 0.25);
    isNavigating.current = false;
    requestRenderRef.current();
  };

  return (
    <div
      ref={mountRef}
      className={`relative w-full h-full select-none overflow-hidden ${
        toolMode === 'pan' ? 'cursor-move' : 'cursor-grab active:cursor-grabbing'
      }`}
      onPointerMove={handlePointerMove}
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
      onPointerCancel={() => {
        isUserDragging.current = false;
      }}
      onContextMenu={(e) => e.preventDefault()}
      onDoubleClick={handleDoubleClick}
      onWheel={handleWheel}
    >
      {/* Dedicated empty container exclusively managed by Three.js */}
      <div ref={canvasMountRef} className="w-full h-full" />

      {/* Hover Tooltip managed exclusively by React; coordinates updated via ref */}
      <div
        ref={tooltipRef}
        className={`absolute z-20 pointer-events-none px-3 py-1.5 rounded-lg bg-slate-900/95 text-white text-xs border border-emerald-500/30 shadow-xl transition-opacity duration-100 ${
          hoveredPhotoIndex !== null ? 'opacity-100' : 'opacity-0'
        }`}
        style={{
          left: '50%',
          top: '50%',
          transform: 'translate(-50%, -130%)',
        }}
      >
        <div className="font-semibold text-emerald-400">
          {hoveredPhotoIndex !== null
            ? dataset.photos[hoveredPhotoIndex]?.title || `Photo #${hoveredPhotoIndex + 1}`
            : ''}
        </div>
        <div className="text-[10px] text-slate-300">Click to fly in · Right-drag or Pan tool to pan · WASD to walk</div>
      </div>
    </div>
  );
};
