import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { DropInViewer, SceneRevealMode, SplatBuffer } from "@mkkellogg/gaussian-splats-3d";
import type { DecodedSplatFrame } from "../net/StreamClient.ts";
import type { CameraPreset, RenderMode } from "../ui/TelemetryHUD.ts";

const BYTES_PER_SPLAT = SplatBuffer.CompressionLevels[0].SphericalHarmonicsDegrees[0].BytesPerSplat; // 44
const FLOATS_PER_SPLAT = BYTES_PER_SPLAT / 4; // 11
const SPLAT_SCALE_MULTIPLIER = 0.72;

export class SplatScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  readonly dropInViewer: DropInViewer;
  private readonly grid: THREE.GridHelper;

  private splatBuffer: SplatBuffer | null = null;
  private allocatedSplats = 0;
  private workerCenters = new Int32Array(0);
  private workerSceneIndexes = new Uint32Array(0);
  private lastSortPushTime = 0;
  private buildingInitial = false;
  private initialized = false;
  private cameraFramed = false;
  private animFrameId = 0;
  private readonly resizeObserver: ResizeObserver;
  private renderMode: RenderMode = "echo";
  private previousMeans = new Float32Array(0);
  private rawAlphas = new Uint8Array(0);
  private lastNumSplats = 0;
  private orbiting = false;
  private orbitAngle = 0;
  private orbitCenter = new THREE.Vector3();
  private orbitRadius = 3;
  private directorOverride = false;
  private onTickCallback: ((nowMs: number) => void) | null = null;

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({
      antialias: false,
      powerPreference: "high-performance"
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setClearColor(new THREE.Color(0x000000), 1.0);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x000000);
    this.scene.fog = new THREE.FogExp2(0x000000, 0.055);

    // Optional calibrated floor grid (hidden by default for pure #000000 void; toggled via [G] GRID)
    const grid = new THREE.GridHelper(6, 24, 0x263d50, 0x17232c);
    grid.position.y = -0.8;
    grid.visible = false;
    const gridMaterials = Array.isArray(grid.material) ? grid.material : [grid.material];
    for (const material of gridMaterials) {
      const shaderMaterial = material as THREE.Material & { opacity?: number; transparent?: boolean };
      shaderMaterial.transparent = true;
      shaderMaterial.opacity = 0.44;
    }
    this.grid = grid;
    this.scene.add(grid);

    const aspect = Math.max(1, container.clientWidth) / Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(55, aspect, 0.05, 100.0);
    this.camera.position.set(0.0, 0.85, 3.3);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.target.set(0, 0.0, 0);
    this.controls.update();

    this.dropInViewer = new DropInViewer({
      dynamicScene: true,
      sharedMemoryForWorkers: false,
      gpuAcceleratedSort: false,
      integerBasedSort: true,
      halfPrecisionCovariancesOnGPU: false,
      antialiased: false,
      logLevel: 0,
      sphericalHarmonicsDegree: 0,
      freeIntermediateSplatData: false,
      optimizeSplatData: false,
      sceneRevealMode: SceneRevealMode.Instant
    });
    this.scene.add(this.dropInViewer);

    // Ensure DropInViewer's internal Viewer binds renderer & camera before first WebSocket frame
    this.dropInViewer.viewer.update(this.renderer, this.camera);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.startLoop();
  }

  async applyFrame(frame: DecodedSplatFrame, filterMask?: Uint8Array | null): Promise<void> {
    const n = frame.telemetry.numSplats;
    if (n === 0 || this.buildingInitial) {
      return;
    }
    this.lastNumSplats = n;
    if (this.previousMeans.length !== n * 3) this.previousMeans = frame.means.slice(0, n * 3);

    if (!this.initialized || !this.splatBuffer || n > this.allocatedSplats) {
      this.buildingInitial = true;
      try {
        const allocCount = Math.max(n, 150_000);
        const { splatBuffer, splatBufferDataOffsetBytes } = SplatBuffer.preallocateUncompressed(allocCount, 0);
        this.writeSplatsToBuffer(splatBuffer.bufferData, splatBufferDataOffsetBytes, allocCount, frame, filterMask);

        const centroid = this.computeCloudCenter(frame.means, n);
        splatBuffer.sceneCenter.copy(centroid);
        if (!this.cameraFramed) {
          this.frameCameraOnCloud(frame.means, n, centroid);
          this.cameraFramed = true;
        }

        this.dropInViewer.viewer.update(this.renderer, this.camera);
        await this.dropInViewer.viewer.addSplatBuffers(
          [splatBuffer],
          [{ splatAlphaRemovalThreshold: 1 }],
          false,
          false,
          false,
          this.initialized,
          true
        );

        this.splatBuffer = splatBuffer;
        this.allocatedSplats = allocCount;
        this.rawAlphas = new Uint8Array(allocCount);
        for (let i = 0; i < n; i++) {
          this.rawAlphas[i] = frame.rgba[i * 4 + 3];
        }
        this.workerCenters = new Int32Array(allocCount * 4);
        this.workerSceneIndexes = new Uint32Array(allocCount);
        this.initialized = true;
        this.previousMeans.set(frame.means.subarray(0, n * 3));
        this.dropInViewer.viewer.forceRenderNextFrame();
      } finally {
        this.buildingInitial = false;
      }
      return;
    }

    // Zero-allocation hot path: update SplatMesh baseData + WebGL DataTextures directly
    const mesh = this.dropInViewer.splatMesh;
    const baseData = mesh?.splatDataTextures?.baseData;
    if (!mesh || !baseData || !baseData.centers || !baseData.colors || !baseData.covariances) {
      return;
    }

    this.updateBaseDataInPlace(
      baseData.centers,
      baseData.covariances,
      baseData.colors,
      this.allocatedSplats,
      frame
    );
    this.applyRenderMode(baseData.colors, frame);
    if (this.rawAlphas.length < this.allocatedSplats) {
      this.rawAlphas = new Uint8Array(this.allocatedSplats);
    }
    for (let i = 0; i < n; i++) {
      const a = baseData.colors[i * 4 + 3];
      this.rawAlphas[i] = a;
      if (filterMask && filterMask[i] === 0) {
        baseData.colors[i * 4 + 3] = 0;
      }
    }
    if (!this.cameraFramed) {
      const centroid = this.computeCloudCenter(frame.means, n);
      this.frameCameraOnCloud(frame.means, n, centroid);
      this.cameraFramed = true;
    }

    const updateEnd = this.allocatedSplats - 1;
    mesh.updateDataTexturesFromBaseData(0, updateEnd);

    // Ensure Three.js flags WebGL texture upload if GL handle hasn't been bound yet
    const centerTex = mesh.splatDataTextures.centerColors?.texture;
    if (centerTex) {
      const props = this.renderer.properties.get(centerTex) as { __webglTexture?: unknown } | undefined;
      if (!props?.__webglTexture) {
        centerTex.needsUpdate = true;
      }
    }
    const covTex = mesh.splatDataTextures.covariances?.texture;
    if (covTex) {
      const props = this.renderer.properties.get(covTex) as { __webglTexture?: unknown } | undefined;
      if (!props?.__webglTexture) {
        covTex.needsUpdate = true;
      }
    }

    // Periodically refresh WASM sort worker centers when worker is idle so moving 4D bodies stay sorted
    const viewer = this.dropInViewer.viewer;
    const now = performance.now();
    if (viewer.sortWorker && !viewer.sortRunning && now - this.lastSortPushTime > 120) {
      this.lastSortPushTime = now;
      const intCenters = this.workerCenters;
      const means = frame.means;
      for (let i = 0; i < n; i++) {
        const m3 = i * 3;
        const c4 = i * 4;
        intCenters[c4] = Math.round(means[m3] * 1000.0);
        intCenters[c4 + 1] = Math.round(means[m3 + 1] * 1000.0);
        intCenters[c4 + 2] = Math.round(means[m3 + 2] * 1000.0);
        intCenters[c4 + 3] = 1000;
      }
      const centersCopy = intCenters.slice().buffer;
      const sceneIdxCopy = this.workerSceneIndexes.slice().buffer;
      viewer.sortWorker.postMessage(
        {
          centers: centersCopy,
          sceneIndexes: sceneIdxCopy,
          range: { from: 0, to: n - 1, count: n }
        },
        [centersCopy, sceneIdxCopy]
      );
    }
    viewer.forceRenderNextFrame();
    this.previousMeans.set(frame.means.subarray(0, n * 3));
  }

  applyFilterMask(filterMask: Uint8Array, numSplats = this.lastNumSplats): void {
    const mesh = this.dropInViewer.splatMesh;
    const baseData = mesh?.splatDataTextures?.baseData;
    if (!mesh || !baseData?.colors || numSplats <= 0) return;
    const count = Math.min(numSplats, this.allocatedSplats, filterMask.length);
    for (let i = 0; i < count; i++) {
      baseData.colors[i * 4 + 3] = filterMask[i] !== 0 ? this.rawAlphas[i] : 0;
    }
    mesh.updateDataTexturesFromBaseData(0, Math.max(0, count - 1));
    this.dropInViewer.viewer.forceRenderNextFrame();
  }

  setRenderMode(mode: RenderMode): void { this.renderMode = mode; }

  setGridVisible(visible: boolean): void { this.grid.visible = visible; }

  setOnTick(cb: ((nowMs: number) => void) | null): void { this.onTickCallback = cb; }

  setDirectorOverride(active: boolean): void {
    this.directorOverride = active;
    if (active) {
      this.orbiting = false;
      this.controls.enabled = false;
    } else {
      this.controls.enabled = true;
      this.controls.update();
    }
  }

  jumpToCamera(pos: THREE.Vector3, target: THREE.Vector3): void {
    this.orbiting = false;
    this.camera.up.set(0, 1, 0);
    this.controls.enabled = true;
    this.camera.position.copy(pos);
    this.controls.target.copy(target);
    this.camera.lookAt(target);
    this.controls.update();
  }

  resetCameraFraming(): void { this.cameraFramed = false; }

  setCameraPreset(preset: CameraPreset): void {
    this.orbiting = preset === "orbit";
    this.camera.up.set(0, 1, 0);
    if (preset === "ego") {
      this.controls.enabled = true;
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3(0, 0.24, 0.9));
    } else if (preset === "chase") {
      this.controls.enabled = true;
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3(0.15, 0.65, 2.1));
    } else if (preset === "top") {
      this.controls.enabled = true;
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3(0, 4.5, 0.01));
      this.camera.up.set(0, 0, -1);
    } else {
      this.controls.enabled = false;
      this.orbitCenter.copy(this.controls.target);
      this.orbitRadius = Math.max(1.2, this.camera.position.distanceTo(this.orbitCenter));
    }
    this.camera.lookAt(this.controls.target);
    this.controls.update();
  }

  private applyRenderMode(colors: Uint8Array, frame: DecodedSplatFrame): void {
    const n = frame.telemetry.numSplats;
    if (this.renderMode === "rgb" || this.renderMode === "echo") return;
    for (let i = 0; i < n; i++) {
      const p = i * 3, c = i * 4;
      if (this.renderMode === "lidar") {
        const depth = Math.min(1, Math.max(0, (frame.means[p + 2] + 3) / 6));
        const intensity = 0.18 + depth * 0.82;
        colors[c] = Math.round(255 * intensity);
        colors[c + 1] = Math.round((24 + depth * 42) * intensity);
        colors[c + 2] = Math.round((45 + depth * 36) * intensity);
      } else {
        const dx = frame.means[p] - this.previousMeans[p];
        const dy = frame.means[p + 1] - this.previousMeans[p + 1];
        const dz = frame.means[p + 2] - this.previousMeans[p + 2];
        const moving = Math.min(1, Math.hypot(dx, dy, dz) * 24);
        colors[c + 3] = Math.round(colors[c + 3] * (0.15 + moving * 0.85));
      }
    }
  }

  private updateBaseDataInPlace(
    centersOut: Float32Array,
    covariancesOut: Float32Array,
    colorsOut: Uint8Array,
    allocatedCount: number,
    frame: DecodedSplatFrame
  ): void {
    const n = frame.telemetry.numSplats;
    const { means, scales, quats, rgba } = frame;

    centersOut.set(means.subarray(0, n * 3));
    colorsOut.set(rgba.subarray(0, n * 4));

    for (let i = 0; i < n; i++) {
      const m3 = i * 3;
      const q4 = i * 4;
      const c6 = i * 6;

      const sx = scales[m3] * SPLAT_SCALE_MULTIPLIER;
      const sy = scales[m3 + 1] * SPLAT_SCALE_MULTIPLIER;
      const sz = scales[m3 + 2] * SPLAT_SCALE_MULTIPLIER;

      // Normalized quaternion (w, x, y, z) -> column-scaled rotation A = R * diag(sx, sy, sz)
      let qw = quats[q4];
      let qx = quats[q4 + 1];
      let qy = quats[q4 + 2];
      let qz = quats[q4 + 3];
      const qNorm = Math.hypot(qw, qx, qy, qz) || 1.0;
      const invN = 1.0 / qNorm;
      qw *= invN;
      qx *= invN;
      qy *= invN;
      qz *= invN;

      const xx = qx * qx;
      const yy = qy * qy;
      const zz = qz * qz;
      const xy = qx * qy;
      const xz = qx * qz;
      const yz = qy * qz;
      const wx = qw * qx;
      const wy = qw * qy;
      const wz = qw * qz;

      const a00 = (1.0 - 2.0 * (yy + zz)) * sx;
      const a01 = 2.0 * (xy - wz) * sy;
      const a02 = 2.0 * (xz + wy) * sz;

      const a10 = 2.0 * (xy + wz) * sx;
      const a11 = (1.0 - 2.0 * (xx + zz)) * sy;
      const a12 = 2.0 * (yz - wx) * sz;

      const a20 = 2.0 * (xz - wy) * sx;
      const a21 = 2.0 * (yz + wx) * sy;
      const a22 = (1.0 - 2.0 * (xx + yy)) * sz;

      // Upper triangle of symmetric covariance Sigma = A * A^T: [m00, m01, m02, m11, m12, m22]
      covariancesOut[c6] = a00 * a00 + a01 * a01 + a02 * a02;
      covariancesOut[c6 + 1] = a00 * a10 + a01 * a11 + a02 * a12;
      covariancesOut[c6 + 2] = a00 * a20 + a01 * a21 + a02 * a22;
      covariancesOut[c6 + 3] = a10 * a10 + a11 * a11 + a12 * a12;
      covariancesOut[c6 + 4] = a10 * a20 + a11 * a21 + a12 * a22;
      covariancesOut[c6 + 5] = a20 * a20 + a21 * a21 + a22 * a22;
    }

    for (let i = n; i < allocatedCount; i++) {
      colorsOut[i * 4 + 3] = 0;
    }
  }

  private writeSplatsToBuffer(
    buffer: ArrayBuffer,
    offsetBytes: number,
    allocatedCount: number,
    frame: DecodedSplatFrame,
    filterMask?: Uint8Array | null
  ): void {
    const n = frame.telemetry.numSplats;
    const { means, scales, quats, rgba } = frame;
    const f32View = new Float32Array(buffer, offsetBytes, allocatedCount * FLOATS_PER_SPLAT);
    const u8View = new Uint8Array(buffer, offsetBytes, allocatedCount * BYTES_PER_SPLAT);

    for (let i = 0; i < n; i++) {
      const fBase = i * FLOATS_PER_SPLAT;
      const uBase = i * BYTES_PER_SPLAT + 40;
      const mIdx = i * 3;
      const qIdx = i * 4;

      f32View[fBase] = means[mIdx];
      f32View[fBase + 1] = means[mIdx + 1];
      f32View[fBase + 2] = means[mIdx + 2];

      f32View[fBase + 3] = scales[mIdx] * SPLAT_SCALE_MULTIPLIER;
      f32View[fBase + 4] = scales[mIdx + 1] * SPLAT_SCALE_MULTIPLIER;
      f32View[fBase + 5] = scales[mIdx + 2] * SPLAT_SCALE_MULTIPLIER;

      f32View[fBase + 6] = quats[qIdx];
      f32View[fBase + 7] = quats[qIdx + 1];
      f32View[fBase + 8] = quats[qIdx + 2];
      f32View[fBase + 9] = quats[qIdx + 3];

      u8View[uBase] = rgba[qIdx];
      u8View[uBase + 1] = rgba[qIdx + 1];
      u8View[uBase + 2] = rgba[qIdx + 2];
      u8View[uBase + 3] = filterMask && filterMask[i] === 0 ? 0 : rgba[qIdx + 3];
    }

    for (let i = n; i < allocatedCount; i++) {
      u8View[i * BYTES_PER_SPLAT + 43] = 0;
    }
  }

  private computeCloudCenter(means: Float32Array, n: number): THREE.Vector3 {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    const step = Math.max(1, Math.floor(n / 4096));
    let count = 0;
    for (let i = 0; i < n; i += step) {
      const idx = i * 3;
      sx += means[idx];
      sy += means[idx + 1];
      sz += means[idx + 2];
      count++;
    }
    const inv = count > 0 ? 1.0 / count : 1.0;
    return new THREE.Vector3(sx * inv, sy * inv, sz * inv);
  }

  private frameCameraOnCloud(means: Float32Array, n: number, center: THREE.Vector3): void {
    let maxR2 = 0.25;
    const step = Math.max(1, Math.floor(n / 4096));
    for (let i = 0; i < n; i += step) {
      const idx = i * 3;
      const dx = means[idx] - center.x;
      const dy = means[idx + 1] - center.y;
      const dz = means[idx + 2] - center.z;
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > maxR2) {
        maxR2 = r2;
      }
    }
    const radius = Math.min(8.0, Math.max(1.2, Math.sqrt(maxR2)));
    const heightScale = 0.45;
    const distScale = 1.65;
    this.controls.target.copy(center);
    this.camera.position.set(center.x, center.y + radius * heightScale, center.z + radius * distScale);
    this.controls.update();
  }

  private handleResize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  private startLoop(): void {
    const tick = () => {
      this.animFrameId = window.requestAnimationFrame(tick);
      if (this.onTickCallback) {
        this.onTickCallback(performance.now());
      }
      if (!this.directorOverride && this.orbiting) {
        this.orbitAngle += 0.003;
        this.camera.position.set(this.orbitCenter.x + Math.sin(this.orbitAngle) * this.orbitRadius, this.orbitCenter.y + this.orbitRadius * 0.24, this.orbitCenter.z + Math.cos(this.orbitAngle) * this.orbitRadius);
        this.camera.lookAt(this.orbitCenter);
      }
      if (!this.directorOverride) {
        this.controls.update();
      }
      this.renderer.render(this.scene, this.camera);
    };
    tick();
  }

  dispose(): void {
    window.cancelAnimationFrame(this.animFrameId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    void this.dropInViewer.dispose();
    this.renderer.dispose();
  }
}
