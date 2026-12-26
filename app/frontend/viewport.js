import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';

function createViewportEntry(slotEl, index) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0f141b);

  const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
  camera.position.set(0, 1.35, 3.1);

  const controls = new OrbitControls(camera, slotEl);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.set(0, 0.9, 0);
  controls.update();

  // Studio 3-point lighting
  const hemi = new THREE.HemisphereLight(0xdbe8ff, 0x262f3b, 1.15);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
  keyLight.position.set(2.5, 4.5, 3.5);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x8bb8ff, 0.85);
  rimLight.position.set(-2.5, 2.8, -3.0);
  scene.add(rimLight);

  const grid = new THREE.GridHelper(8, 16, 0x3b485b, 0x212936);
  scene.add(grid);

  // Fallback stick skeleton group (used only if model has no rig yet)
  const fallbackSkelGroup = new THREE.Group();
  fallbackSkelGroup.visible = false;
  scene.add(fallbackSkelGroup);

  return {
    index,
    slotEl,
    scene,
    camera,
    controls,
    grid,
    modelRoot: null,
    skeletonHelper: null,
    mixer: null,
    action: null,
    fallbackSkelGroup,
    fallbackMotion: null,
    charHeight: 1.75,
    charCenterY: 0.9,
  };
}

export class StudioViewportManager {
  constructor(canvasEl, gridSlotEls, mainSlotEl, onTimeUpdate) {
    this.canvas = canvasEl;
    this.onTimeUpdate = onTimeUpdate;

    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.gltfLoader = new GLTFLoader();
    this.fbxLoader = new FBXLoader();
    this.gltfExporter = new GLTFExporter();

    // 4 grid viewports (0..3) + 1 focused main viewport (4)
    this.gridViews = gridSlotEls.map((el, i) => createViewportEntry(el, i));
    this.mainView = createViewportEntry(mainSlotEl, 4);
    this.allViews = [...this.gridViews, this.mainView];

    this.viewMode = 'grid'; // 'grid' | 'single'
    this.selectedTake = 0;
    this.baseGltfScene = null;
    this.variations = [];
    this.isPlaying = true;
    this.speed = 1.0;
    this.currentTime = 0.0;
    this.duration = 0.0;
    this.showSkeleton = false;
    this.showGrid = true;

    this.lastFrameMs = performance.now();
    this._animate = this._animate.bind(this);
    requestAnimationFrame(this._animate);
  }

  setViewMode(mode) {
    this.viewMode = mode === 'single' ? 'single' : 'grid';
    this.syncMainTakeClip();
  }

  setSelectedTake(idx) {
    this.selectedTake = Math.max(0, Math.min(3, idx));
    this.syncMainTakeClip();
  }

  setPlaying(playing) {
    this.isPlaying = Boolean(playing);
  }

  setSpeed(speed) {
    this.speed = Math.max(0.25, Math.min(3.0, Number(speed) || 1.0));
  }

  setShowSkeleton(show) {
    this.showSkeleton = Boolean(show);
    for (const v of this.allViews) {
      if (v.skeletonHelper) {
        v.skeletonHelper.visible = this.showSkeleton;
      }
    }
  }

  setShowGrid(show) {
    this.showGrid = Boolean(show);
    for (const v of this.allViews) {
      v.grid.visible = this.showGrid;
    }
  }

  seek(timeSec) {
    this.currentTime = Math.max(0, Math.min(this.duration || 0, Number(timeSec) || 0));
    for (const v of this.allViews) {
      if (v.mixer && v.action) {
        v.mixer.setTime(this.currentTime);
      }
      if (v.fallbackMotion && v.fallbackSkelGroup.visible) {
        this._updateFallbackSkeleton(v, this.currentTime);
      }
    }
    this.onTimeUpdate(this.currentTime, this.duration);
  }

  setCameraPreset(preset) {
    for (const v of this.allViews) {
      const h = v.charHeight || 1.75;
      const cy = v.charCenterY || 0.9;
      const dist = Math.max(2.2, h * 1.95);
      v.controls.target.set(0, cy, 0);
      if (preset === 'front') {
        v.camera.position.set(0, cy + 0.1 * h, dist);
      } else if (preset === 'side') {
        v.camera.position.set(dist, cy + 0.1 * h, 0);
      } else if (preset === 'top') {
        v.camera.position.set(0, cy + dist * 1.15, 0.05);
      } else {
        v.camera.position.set(dist * 0.45, cy + 0.22 * h, dist * 0.95);
      }
      v.controls.update();
    }
  }

  async convertFbxFileToGlbBlob(file) {
    const buffer = await file.arrayBuffer();
    const group = this.fbxLoader.parse(buffer, '');

    // Normalize cm-scale FBX models down to meters if very tall (> 10 units)
    const box = new THREE.Box3().setFromObject(group);
    const size = new THREE.Vector3();
    box.getSize(size);
    if (size.y > 10.0) {
      const scaleFactor = 1.75 / size.y;
      group.scale.multiplyScalar(scaleFactor);
      group.updateMatrixWorld(true);
    }

    // Strip any embedded animations before sending to backend
    group.animations = [];

    const glbBuffer = await this.gltfExporter.parseAsync(group, { binary: true });
    return new Blob([glbBuffer], { type: 'model/gltf-binary' });
  }

  async loadCharacterFromUrl(glbUrl) {
    const gltf = await new Promise((resolve, reject) => {
      this.gltfLoader.load(glbUrl, resolve, undefined, reject);
    });
    this.baseGltfScene = gltf.scene;

    // Compute world bounds of base character
    this.baseGltfScene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(this.baseGltfScene);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const charHeight = Math.max(0.5, size.y || 1.75);
    const charCenterY = box.min.y + charHeight * 0.52;

    for (const v of this.allViews) {
      if (v.modelRoot) {
        v.scene.remove(v.modelRoot);
        v.modelRoot = null;
      }
      if (v.skeletonHelper) {
        v.scene.remove(v.skeletonHelper);
        v.skeletonHelper = null;
      }
      if (v.mixer) {
        v.mixer.stopAllAction();
        v.mixer = null;
        v.action = null;
      }

      const clone = SkeletonUtils.clone(this.baseGltfScene);
      clone.traverse((obj) => {
        if (obj.isMesh) {
          obj.frustumCulled = false;
        }
      });
      v.scene.add(clone);
      v.modelRoot = clone;
      v.charHeight = charHeight;
      v.charCenterY = charCenterY;

      // Build skeleton helper if character has bones
      let hasBones = false;
      clone.traverse((obj) => {
        if (obj.isBone) hasBones = true;
      });
      if (hasBones) {
        const helper = new THREE.SkeletonHelper(clone);
        helper.material.linewidth = 2;
        helper.visible = this.showSkeleton;
        v.scene.add(helper);
        v.skeletonHelper = helper;
      }
    }

    this.setCameraPreset('reset');
    if (this.variations.length > 0) {
      this.applyVariations(this.variations);
    }
  }

  _buildClipFromRetargeted(retargeted, takeName, rootObj) {
    if (!retargeted || !retargeted.times || !retargeted.times.length) {
      return null;
    }

    // Build lookup of sanitized node names in cloned root so mixamorig:Hips matches cleanly
    const nodeNames = new Set();
    rootObj.traverse((obj) => {
      if (obj.name) {
        nodeNames.add(obj.name);
        nodeNames.add(THREE.PropertyBinding.sanitizeNodeName(obj.name));
      }
    });

    const resolveName = (rawName) => {
      if (nodeNames.has(rawName)) return rawName;
      const san = THREE.PropertyBinding.sanitizeNodeName(rawName);
      if (nodeNames.has(san)) return san;
      return san;
    };

    const times = new Float32Array(retargeted.times);
    const tracks = [];

    if (retargeted.hips_bone_name && retargeted.hips_translations) {
      const hipsName = resolveName(retargeted.hips_bone_name);
      const flatPos = new Float32Array(retargeted.hips_translations.flat());
      tracks.push(new THREE.VectorKeyframeTrack(`${hipsName}.position`, times, flatPos));
    }

    for (const tr of retargeted.rotation_tracks || []) {
      const bName = resolveName(tr.bone_name);
      const flatQuat = new Float32Array(tr.quaternions_xyzw.flat());
      tracks.push(new THREE.QuaternionKeyframeTrack(`${bName}.quaternion`, times, flatQuat));
    }

    const duration = times.length > 1 ? times[times.length - 1] : retargeted.duration || 1.0;
    return new THREE.AnimationClip(takeName, duration, tracks);
  }

  _applyClipToView(view, variation, takeIndex) {
    if (view.mixer) {
      view.mixer.stopAllAction();
      view.mixer = null;
      view.action = null;
    }

    if (!variation) {
      view.fallbackMotion = null;
      view.fallbackSkelGroup.visible = false;
      return;
    }

    if (variation.retargeted && view.modelRoot) {
      view.fallbackSkelGroup.visible = false;
      view.fallbackMotion = null;
      const clip = this._buildClipFromRetargeted(
        variation.retargeted,
        `take_${takeIndex + 1}`,
        view.modelRoot
      );
      if (clip) {
        view.mixer = new THREE.AnimationMixer(view.modelRoot);
        view.action = view.mixer.clipAction(clip);
        view.action.setLoop(THREE.LoopRepeat, Infinity);
        view.action.play();
        view.mixer.setTime(this.currentTime);
        return;
      }
    }

    // Fallback stick-skeleton preview (when model is unrigged)
    if (variation.skeleton_preview) {
      view.fallbackMotion = variation.skeleton_preview;
      view.fallbackSkelGroup.visible = true;
      this._ensureFallbackLines(view, variation.skeleton_preview);
      this._updateFallbackSkeleton(view, this.currentTime);
    }
  }

  _ensureFallbackLines(view, skelPrev) {
    if (view.fallbackSkelGroup.children.length > 0) return;
    const parents = skelPrev.parents;
    const edges = [];
    for (let j = 1; j < parents.length; j++) {
      if (parents[j] >= 0) edges.push([parents[j], j]);
    }
    const positions = new Float32Array(edges.length * 6);
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.LineBasicMaterial({ color: 0x4791fa });
    const lines = new THREE.LineSegments(geom, mat);
    lines.userData.edges = edges;
    view.fallbackSkelGroup.add(lines);
  }

  _updateFallbackSkeleton(view, timeSec) {
    const skel = view.fallbackMotion;
    if (!skel || !skel.joints || skel.joints.length === 0) return;
    const lines = view.fallbackSkelGroup.children[0];
    if (!lines) return;
    const nFrames = skel.joints.length;
    const fps = 20.0;
    const frameIdx = Math.min(nFrames - 1, Math.max(0, Math.floor(timeSec * fps)));
    const pts = skel.joints[frameIdx];
    const edges = lines.userData.edges;
    const posAttr = lines.geometry.getAttribute('position');
    for (let e = 0; e < edges.length; e++) {
      const [a, b] = edges[e];
      posAttr.setXYZ(e * 2, pts[a][0], pts[a][1], pts[a][2]);
      posAttr.setXYZ(e * 2 + 1, pts[b][0], pts[b][1], pts[b][2]);
    }
    posAttr.needsUpdate = true;
  }

  applyVariations(variations) {
    this.variations = variations || [];
    if (this.variations.length === 0) return;

    const first = this.variations[0];
    this.duration = Math.max(0.1, Number(first.duration || 1.0));
    if (this.currentTime > this.duration) {
      this.currentTime = 0.0;
    }

    for (let i = 0; i < 4; i++) {
      const v = this.variations[i] || first;
      this._applyClipToView(this.gridViews[i], v, i);
    }
    this.syncMainTakeClip();
    this.onTimeUpdate(this.currentTime, this.duration);
  }

  syncMainTakeClip() {
    if (!this.variations.length) return;
    const v = this.variations[this.selectedTake] || this.variations[0];
    this._applyClipToView(this.mainView, v, this.selectedTake);
  }

  _resizeRendererToDisplaySize() {
    const width = window.innerWidth;
    const height = window.innerHeight;
    if (this.canvas.width !== Math.floor(width * this.renderer.getPixelRatio()) ||
        this.canvas.height !== Math.floor(height * this.renderer.getPixelRatio())) {
      this.renderer.setSize(width, height, false);
    }
  }

  _renderViewport(view) {
    const rect = view.slotEl.getBoundingClientRect();
    if (rect.width < 4 || rect.height < 4) return;
    if (rect.bottom < 0 || rect.top > window.innerHeight || rect.right < 0 || rect.left > window.innerWidth) {
      return;
    }

    const width = rect.width;
    const height = rect.height;
    const left = rect.left;
    const bottom = window.innerHeight - rect.bottom;

    view.camera.aspect = width / height;
    view.camera.updateProjectionMatrix();
    view.controls.update();

    this.renderer.setViewport(left, bottom, width, height);
    this.renderer.setScissor(left, bottom, width, height);
    this.renderer.render(view.scene, view.camera);
  }

  _animate(nowMs) {
    requestAnimationFrame(this._animate);

    const dt = Math.min(0.08, Math.max(0.0, (nowMs - this.lastFrameMs) / 1000.0));
    this.lastFrameMs = nowMs;

    if (this.isPlaying && this.duration > 0 && this.variations.length > 0) {
      this.currentTime = (this.currentTime + dt * this.speed) % this.duration;
      for (const v of this.allViews) {
        if (v.mixer && v.action) {
          v.mixer.setTime(this.currentTime);
        }
        if (v.fallbackMotion && v.fallbackSkelGroup.visible) {
          this._updateFallbackSkeleton(v, this.currentTime);
        }
      }
      this.onTimeUpdate(this.currentTime, this.duration);
    }

    this._resizeRendererToDisplaySize();
    this.renderer.setScissorTest(false);
    this.renderer.setClearColor(0x0d1117, 1);
    this.renderer.clear();

    this.renderer.setScissorTest(true);
    if (this.viewMode === 'single') {
      this._renderViewport(this.mainView);
    } else {
      for (const gv of this.gridViews) {
        this._renderViewport(gv);
      }
    }
  }
}
