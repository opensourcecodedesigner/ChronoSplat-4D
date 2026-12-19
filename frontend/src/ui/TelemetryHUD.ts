import type { CameraKeyframe } from "../editor/CameraDirector.ts";
import type { SplatCleanStats, SplatFilterParams } from "../editor/SplatEditor.ts";
import { isSplatImportFile } from "../io/SplatImporter.ts";
import type { FrameTelemetry, IngestStatusMessage, TrackedObjectMemory } from "../net/StreamClient.ts";

export type RenderMode = "rgb" | "lidar" | "xray" | "echo";
export type CameraPreset = "ego" | "chase" | "top" | "orbit";

export interface HudCallbacks {
  onMode: (mode: RenderMode) => void;
  onCamera: (camera: CameraPreset) => void;
  onToggleGrid: (visible: boolean) => void;
  onReplayDefault: () => void;
  onOpenSplatFiles: (files: FileList) => void;
  onUploadVideo: (file: File) => void;
  onFilterChange: (params: Partial<SplatFilterParams>) => void;
  onResetFilters: () => void;
  onExportC4D: () => void;
  onExportSplat: () => void;
  onExportPly: () => void;
  onToggleRecord: () => void;
  onAddKeyframe: () => void;
  onJumpKeyframe: (id: number) => void;
  onDeleteKeyframe: (id: number) => void;
  onClearKeyframes: () => void;
  onTogglePreviewPath: () => void;
  onRenderPath: () => void;
}

export class TelemetryHUD {
  private readonly statusDot: HTMLSpanElement;
  private readonly statusText: HTMLSpanElement;
  private readonly fpsEl: HTMLElement;
  private readonly splatsEl: HTMLElement;
  private readonly latencyEl: HTMLElement;
  private readonly vramTextEl: HTMLElement;
  private readonly vramFillEl: HTMLElement;
  private readonly modeButtons: NodeListOf<HTMLButtonElement>;
  private readonly replayBtn: HTMLButtonElement;
  private readonly cameraSelect: HTMLSelectElement;
  private readonly gridToggleBtn: HTMLButtonElement;
  private readonly splatFileInput: HTMLInputElement;
  private readonly videoFileInput: HTMLInputElement;
  private readonly ingestWrap: HTMLDivElement;
  private readonly ingestCard: HTMLDivElement;
  private readonly oceanPre: HTMLPreElement;
  private readonly ingestMsgEl: HTMLSpanElement;
  private readonly ingestPctEl: HTMLSpanElement;
  private readonly ingestBarFill: HTMLDivElement;
  private readonly dropOverlay: HTMLDivElement;
  private readonly memoryCard: HTMLDivElement;
  private readonly memoryObjIdEl: HTMLSpanElement;
  private readonly memoryStatePill: HTMLSpanElement;
  private readonly memoryPoseEl: HTMLSpanElement;
  private readonly memoryVelEl: HTMLSpanElement;
  private readonly memoryVisEl: HTMLSpanElement;
  private readonly cleanerToggleBtn: HTMLButtonElement;
  private readonly cleanerBody: HTMLDivElement;
  private readonly cleanerBadgeEl: HTMLSpanElement;
  private readonly opaSlider: HTMLInputElement;
  private readonly opaValEl: HTMLSpanElement;
  private readonly scaleSlider: HTMLInputElement;
  private readonly scaleValEl: HTMLSpanElement;
  private readonly cropBoxBtn: HTMLButtonElement;
  private readonly cropSliders: Record<string, HTMLInputElement>;
  private readonly cleanerStatsEl: HTMLDivElement;
  private readonly recClipBtn: HTMLButtonElement;
  private readonly directorToggleBtn: HTMLButtonElement;
  private readonly directorBody: HTMLDivElement;
  private readonly directorCountEl: HTMLSpanElement;
  private readonly kfListEl: HTMLDivElement;
  private readonly previewPathBtn: HTMLButtonElement;
  private readonly renderPathBtn: HTMLButtonElement;

  private gridVisible = false;
  private cleanerExpanded = true;
  private directorExpanded = true;
  private cropBoxVisible = false;
  private hidePillTimer: number | null = null;
  private dragDepth = 0;
  private oceanAnimId = 0;
  private oceanLastDrawMs = 0;
  private oceanStartMs = 0;
  private ingestProgress = 0;

  constructor(root: HTMLElement, private readonly callbacks: HudCallbacks) {
    root.innerHTML = `
      <section class="hud-panel micro-panel" aria-label="Stream telemetry">
        <div class="hud-header">
          <span class="brand">CHRONOSPLAT <i>/ 4D</i></span>
          <span class="conn-pill"><span id="hud-dot" class="dot"></span><span id="hud-status">INITIALIZING</span></span>
        </div>
        <div class="hud-grid">
          <div class="metric"><span class="k">FPS</span><span id="hud-fps" class="v">--</span></div>
          <div class="metric"><span class="k">SPLATS</span><span id="hud-splats" class="v">--</span></div>
          <div class="metric"><span class="k">LATENCY</span><span id="hud-lat" class="v">-- ms</span></div>
          <div class="metric"><span class="k">VRAM</span><span id="hud-vram" class="v">-- / -- GB</span></div>
        </div>
        <div class="vram-track"><div id="hud-vram-fill" class="vram-fill"></div></div>
        <div class="source-switcher" role="group" aria-label="Input source">
          <button id="btn-replay" class="source-btn active" type="button">REPLAY</button>
          <button id="btn-open-files" class="source-btn" type="button">OPEN FILE(S)</button>
          <button id="btn-upload-mp4" class="source-btn" type="button">UPLOAD MP4</button>
          <input id="splat-open-input" type="file" accept=".c4d,.splat,.ply" multiple hidden />
          <input id="video-upload-input" type="file" accept=".mp4,.mov,.webm,video/*" hidden />
        </div>
      </section>
      <div class="right-dock-stack">
        <section class="showcase-dock micro-panel" aria-label="View controls">
          <div class="dock-heading">RENDER PIPELINE <span>01—04</span></div>
          <div class="mode-pills" role="group" aria-label="Render mode">
            <button class="mode-btn" data-mode="rgb" type="button"><kbd>1</kbd> RGB REALITY</button>
            <button class="mode-btn" data-mode="lidar" type="button"><kbd>2</kbd> LIDAR SCAN</button>
            <button class="mode-btn" data-mode="xray" type="button"><kbd>3</kbd> MOTION X-RAY</button>
            <button class="mode-btn active" data-mode="echo" type="button"><kbd>4</kbd> CHRONO ECHO</button>
          </div>
          <div class="dock-controls-row">
            <label class="camera-row"><span>CAMERA</span><select id="camera-preset"><option value="ego">EGO LENS</option><option value="chase">3RD-PERSON CHASE</option><option value="top">TOP-DOWN</option><option value="orbit">BULLET-TIME ORBIT</option></select></label>
            <button id="grid-toggle" class="grid-toggle-btn" type="button" aria-pressed="false" title="Toggle floor grid (G)"><kbd>G</kbd> GRID</button>
          </div>
          <div id="spatial-memory-card" class="memory-card" style="display:none">
            <div class="memory-head">
              <span class="memory-title">SPATIAL MEMORY · <b id="mem-obj-id">OBJ-01</b></span>
              <span id="mem-state-pill" class="memory-state-pill visible">VISIBLE</span>
            </div>
            <div class="memory-metrics">
              <div class="memory-m"><span>POSE (M)</span><span id="mem-pose">--</span></div>
              <div class="memory-m"><span>VEL</span><span id="mem-vel">-- m/s</span></div>
              <div class="memory-m"><span>VIS</span><span id="mem-vis">--%</span></div>
            </div>
          </div>
        </section>
        <section class="studio-cleaner-dock micro-panel" aria-label="Studio Cleaner and Cropper">
          <button id="btn-cleaner-toggle" class="cleaner-head" type="button" aria-expanded="true">
            <span class="cleaner-title">STUDIO CLEANER</span>
            <span id="cleaner-badge" class="cleaner-badge">100%</span>
          </button>
          <div id="cleaner-body" class="cleaner-body">
            <div class="cleaner-slider-row">
              <div class="ctrl-label"><span>MIN OPACITY</span><span id="opa-val">0.00</span></div>
              <input id="sl-min-opa" type="range" min="0" max="0.50" step="0.01" value="0" />
            </div>
            <div class="cleaner-slider-row">
              <div class="ctrl-label"><span>MAX SCALE</span><span id="scale-val">100%</span></div>
              <input id="sl-max-scale" type="range" min="50" max="100" step="1" value="100" />
            </div>
            <div class="crop-header">
              <span>3D CROP BOX</span>
              <button id="btn-crop-box" class="crop-toggle-btn" type="button" aria-pressed="false">SHOW BOX</button>
            </div>
            <div class="crop-axes">
              <div class="crop-axis-row">
                <span class="axis-tag">X</span>
                <input id="crop-xmin" type="range" min="0" max="1" step="0.01" value="0" aria-label="X Min" />
                <input id="crop-xmax" type="range" min="0" max="1" step="0.01" value="1" aria-label="X Max" />
              </div>
              <div class="crop-axis-row">
                <span class="axis-tag">Y</span>
                <input id="crop-ymin" type="range" min="0" max="1" step="0.01" value="0" aria-label="Y Min" />
                <input id="crop-ymax" type="range" min="0" max="1" step="0.01" value="1" aria-label="Y Max" />
              </div>
              <div class="crop-axis-row">
                <span class="axis-tag">Z</span>
                <input id="crop-zmin" type="range" min="0" max="1" step="0.01" value="0" aria-label="Z Min" />
                <input id="crop-zmax" type="range" min="0" max="1" step="0.01" value="1" aria-label="Z Max" />
              </div>
            </div>
            <div id="cleaner-stats" class="cleaner-stats">Kept: -- / -- (0% removed)</div>
            <div class="cleaner-actions-exports">
              <button id="btn-export-c4d" class="studio-btn primary" type="button">EXPORT .C4D</button>
              <button id="btn-export-splat" class="studio-btn primary" type="button">EXPORT .SPLAT</button>
              <button id="btn-export-ply" class="studio-btn primary" type="button">EXPORT .PLY</button>
            </div>
            <div class="cleaner-actions-secondary">
              <button id="btn-cleaner-reset" class="studio-btn" type="button">RESET FILTERS</button>
              <button id="btn-rec-clip" class="studio-btn rec" type="button">REC CLIP</button>
            </div>
          </div>
        </section>
        <section class="director-dock micro-panel" aria-label="Camera Keyframe Director">
          <button id="btn-director-toggle" class="cleaner-head" type="button" aria-expanded="true">
            <span class="cleaner-title">CAMERA DIRECTOR</span>
            <span id="director-count" class="cleaner-badge">0 KF</span>
          </button>
          <div id="director-body" class="cleaner-body">
            <div class="director-top-row">
              <button id="btn-add-kf" class="studio-btn primary" type="button">+ KEYFRAME</button>
              <button id="btn-clear-kf" class="studio-btn" type="button">CLEAR</button>
            </div>
            <div id="kf-list" class="kf-list">
              <div class="kf-empty">Capture 2+ keyframes for spline orbit or 4D dolly</div>
            </div>
            <div class="director-play-row">
              <button id="btn-preview-path" class="studio-btn" type="button">PREVIEW PATH</button>
              <button id="btn-render-path" class="studio-btn rec" type="button">RENDER PATH (.WEBM)</button>
            </div>
          </div>
        </section>
      </div>`;

    this.ingestWrap = document.createElement("div");
    this.ingestWrap.className = "ingest-pill-wrap";
    this.ingestWrap.innerHTML = `
      <div id="ingest-card" class="ingest-pill" role="status" aria-live="polite">
        <pre id="ocean-ascii" class="ocean-ascii" aria-hidden="true"></pre>
        <div class="ingest-pill-head">
          <span id="ingest-msg">Processing...</span>
          <span id="ingest-pct">0%</span>
        </div>
        <div class="ingest-bar-track"><div id="ingest-bar-fill" class="ingest-bar-fill"></div></div>
      </div>`;
    document.body.appendChild(this.ingestWrap);

    this.dropOverlay = document.createElement("div");
    this.dropOverlay.className = "dropzone-overlay";
    this.dropOverlay.innerHTML = `
      <div class="dropzone-card">
        <div class="dropzone-title">DROP 4D SPLATS OR VIDEO</div>
        <div class="dropzone-sub">.C4D / .SPLAT / .PLY (CLIENT STUDIO) · .MP4 / .MOV (LOCAL BACKEND)</div>
      </div>`;
    document.body.appendChild(this.dropOverlay);

    this.statusDot = root.querySelector("#hud-dot") as HTMLSpanElement;
    this.statusText = root.querySelector("#hud-status") as HTMLSpanElement;
    this.fpsEl = root.querySelector("#hud-fps") as HTMLElement;
    this.splatsEl = root.querySelector("#hud-splats") as HTMLElement;
    this.latencyEl = root.querySelector("#hud-lat") as HTMLElement;
    this.vramTextEl = root.querySelector("#hud-vram") as HTMLElement;
    this.vramFillEl = root.querySelector("#hud-vram-fill") as HTMLElement;
    this.modeButtons = root.querySelectorAll(".mode-btn");
    this.replayBtn = root.querySelector("#btn-replay") as HTMLButtonElement;
    this.cameraSelect = root.querySelector("#camera-preset") as HTMLSelectElement;
    this.gridToggleBtn = root.querySelector("#grid-toggle") as HTMLButtonElement;
    this.splatFileInput = root.querySelector("#splat-open-input") as HTMLInputElement;
    this.videoFileInput = root.querySelector("#video-upload-input") as HTMLInputElement;

    this.ingestCard = this.ingestWrap.querySelector("#ingest-card") as HTMLDivElement;
    this.oceanPre = this.ingestWrap.querySelector("#ocean-ascii") as HTMLPreElement;
    this.ingestMsgEl = this.ingestWrap.querySelector("#ingest-msg") as HTMLSpanElement;
    this.ingestPctEl = this.ingestWrap.querySelector("#ingest-pct") as HTMLSpanElement;
    this.ingestBarFill = this.ingestWrap.querySelector("#ingest-bar-fill") as HTMLDivElement;

    this.memoryCard = root.querySelector("#spatial-memory-card") as HTMLDivElement;
    this.memoryObjIdEl = root.querySelector("#mem-obj-id") as HTMLSpanElement;
    this.memoryStatePill = root.querySelector("#mem-state-pill") as HTMLSpanElement;
    this.memoryPoseEl = root.querySelector("#mem-pose") as HTMLSpanElement;
    this.memoryVelEl = root.querySelector("#mem-vel") as HTMLSpanElement;
    this.memoryVisEl = root.querySelector("#mem-vis") as HTMLSpanElement;

    this.cleanerToggleBtn = root.querySelector("#btn-cleaner-toggle") as HTMLButtonElement;
    this.cleanerBody = root.querySelector("#cleaner-body") as HTMLDivElement;
    this.cleanerBadgeEl = root.querySelector("#cleaner-badge") as HTMLSpanElement;
    this.opaSlider = root.querySelector("#sl-min-opa") as HTMLInputElement;
    this.opaValEl = root.querySelector("#opa-val") as HTMLSpanElement;
    this.scaleSlider = root.querySelector("#sl-max-scale") as HTMLInputElement;
    this.scaleValEl = root.querySelector("#scale-val") as HTMLSpanElement;
    this.cropBoxBtn = root.querySelector("#btn-crop-box") as HTMLButtonElement;
    this.cropSliders = {
      xmin: root.querySelector("#crop-xmin") as HTMLInputElement,
      xmax: root.querySelector("#crop-xmax") as HTMLInputElement,
      ymin: root.querySelector("#crop-ymin") as HTMLInputElement,
      ymax: root.querySelector("#crop-ymax") as HTMLInputElement,
      zmin: root.querySelector("#crop-zmin") as HTMLInputElement,
      zmax: root.querySelector("#crop-zmax") as HTMLInputElement
    };
    this.cleanerStatsEl = root.querySelector("#cleaner-stats") as HTMLDivElement;
    this.recClipBtn = root.querySelector("#btn-rec-clip") as HTMLButtonElement;
    this.directorToggleBtn = root.querySelector("#btn-director-toggle") as HTMLButtonElement;
    this.directorBody = root.querySelector("#director-body") as HTMLDivElement;
    this.directorCountEl = root.querySelector("#director-count") as HTMLSpanElement;
    this.kfListEl = root.querySelector("#kf-list") as HTMLDivElement;
    this.previewPathBtn = root.querySelector("#btn-preview-path") as HTMLButtonElement;
    this.renderPathBtn = root.querySelector("#btn-render-path") as HTMLButtonElement;

    this.bindEvents(
      root.querySelector("#btn-open-files") as HTMLButtonElement,
      root.querySelector("#btn-upload-mp4") as HTMLButtonElement,
      root.querySelector("#btn-cleaner-reset") as HTMLButtonElement,
      root.querySelector("#btn-export-c4d") as HTMLButtonElement,
      root.querySelector("#btn-export-splat") as HTMLButtonElement,
      root.querySelector("#btn-export-ply") as HTMLButtonElement,
      root.querySelector("#btn-add-kf") as HTMLButtonElement,
      root.querySelector("#btn-clear-kf") as HTMLButtonElement
    );
  }

  private bindEvents(
    openFilesBtn: HTMLButtonElement,
    uploadBtn: HTMLButtonElement,
    resetFiltersBtn: HTMLButtonElement,
    exportC4DBtn: HTMLButtonElement,
    exportSplatBtn: HTMLButtonElement,
    exportPlyBtn: HTMLButtonElement,
    addKfBtn: HTMLButtonElement,
    clearKfBtn: HTMLButtonElement
  ): void {
    this.modeButtons.forEach((button) =>
      button.addEventListener("click", () => {
        const mode = button.dataset.mode as RenderMode;
        this.activateRenderMode(mode);
      })
    );

    this.replayBtn.addEventListener("click", () => {
      this.replayBtn.classList.add("active");
      this.callbacks.onReplayDefault();
    });

    openFilesBtn.addEventListener("click", () => {
      this.splatFileInput.value = "";
      this.splatFileInput.click();
    });

    this.splatFileInput.addEventListener("change", () => {
      if (this.splatFileInput.files && this.splatFileInput.files.length > 0) {
        this.callbacks.onOpenSplatFiles(this.splatFileInput.files);
      }
    });

    uploadBtn.addEventListener("click", () => {
      this.videoFileInput.value = "";
      this.videoFileInput.click();
    });

    this.videoFileInput.addEventListener("change", () => {
      const file = this.videoFileInput.files?.[0];
      if (file) {
        this.callbacks.onUploadVideo(file);
      }
    });

    // Studio Cleaner & 3D Crop Box events
    this.cleanerToggleBtn.addEventListener("click", () => {
      this.cleanerExpanded = !this.cleanerExpanded;
      this.cleanerBody.classList.toggle("collapsed", !this.cleanerExpanded);
      this.cleanerToggleBtn.setAttribute("aria-expanded", String(this.cleanerExpanded));
    });

    this.opaSlider.addEventListener("input", () => {
      const val = Number(this.opaSlider.value);
      this.opaValEl.textContent = val.toFixed(2);
      this.callbacks.onFilterChange({ minOpacity: val });
    });

    this.scaleSlider.addEventListener("input", () => {
      const val = Math.round(Number(this.scaleSlider.value));
      this.scaleValEl.textContent = `${val}%`;
      this.callbacks.onFilterChange({ maxScalePct: val });
    });

    this.cropBoxBtn.addEventListener("click", () => {
      this.cropBoxVisible = !this.cropBoxVisible;
      this.cropBoxBtn.classList.toggle("active", this.cropBoxVisible);
      this.cropBoxBtn.setAttribute("aria-pressed", String(this.cropBoxVisible));
      this.cropBoxBtn.textContent = this.cropBoxVisible ? "HIDE BOX" : "SHOW BOX";
      this.callbacks.onFilterChange({ showCropBox: this.cropBoxVisible });
    });

    const emitCrop = (changedAxis: "x" | "y" | "z", side: "min" | "max") => {
      const minKey = `${changedAxis}min`;
      const maxKey = `${changedAxis}max`;
      let lo = Number(this.cropSliders[minKey].value);
      let hi = Number(this.cropSliders[maxKey].value);
      if (lo > hi - 0.02) {
        if (side === "min") {
          lo = Math.max(0, hi - 0.02);
          this.cropSliders[minKey].value = lo.toFixed(2);
        } else {
          hi = Math.min(1, lo + 0.02);
          this.cropSliders[maxKey].value = hi.toFixed(2);
        }
      }
      if (!this.cropBoxVisible) {
        this.cropBoxVisible = true;
        this.cropBoxBtn.classList.add("active");
        this.cropBoxBtn.setAttribute("aria-pressed", "true");
        this.cropBoxBtn.textContent = "HIDE BOX";
      }
      this.callbacks.onFilterChange({
        showCropBox: this.cropBoxVisible,
        cropMin: [
          Number(this.cropSliders.xmin.value),
          Number(this.cropSliders.ymin.value),
          Number(this.cropSliders.zmin.value)
        ],
        cropMax: [
          Number(this.cropSliders.xmax.value),
          Number(this.cropSliders.ymax.value),
          Number(this.cropSliders.zmax.value)
        ]
      });
    };

    (["x", "y", "z"] as const).forEach((ax) => {
      this.cropSliders[`${ax}min`].addEventListener("input", () => emitCrop(ax, "min"));
      this.cropSliders[`${ax}max`].addEventListener("input", () => emitCrop(ax, "max"));
    });

    resetFiltersBtn.addEventListener("click", () => this.callbacks.onResetFilters());
    exportC4DBtn.addEventListener("click", () => this.callbacks.onExportC4D());
    exportSplatBtn.addEventListener("click", () => this.callbacks.onExportSplat());
    exportPlyBtn.addEventListener("click", () => this.callbacks.onExportPly());
    this.recClipBtn.addEventListener("click", () => this.callbacks.onToggleRecord());

    this.directorToggleBtn.addEventListener("click", () => {
      this.directorExpanded = !this.directorExpanded;
      this.directorBody.classList.toggle("collapsed", !this.directorExpanded);
      this.directorToggleBtn.setAttribute("aria-expanded", String(this.directorExpanded));
    });
    addKfBtn.addEventListener("click", () => this.callbacks.onAddKeyframe());
    clearKfBtn.addEventListener("click", () => this.callbacks.onClearKeyframes());
    this.previewPathBtn.addEventListener("click", () => this.callbacks.onTogglePreviewPath());
    this.renderPathBtn.addEventListener("click", () => this.callbacks.onRenderPath());

    this.cameraSelect.addEventListener("change", () =>
      this.callbacks.onCamera(this.cameraSelect.value as CameraPreset)
    );

    const toggleGrid = () => {
      this.gridVisible = !this.gridVisible;
      this.gridToggleBtn.classList.toggle("active", this.gridVisible);
      this.gridToggleBtn.setAttribute("aria-pressed", String(this.gridVisible));
      this.callbacks.onToggleGrid(this.gridVisible);
    };
    this.gridToggleBtn.addEventListener("click", toggleGrid);

    window.addEventListener("keydown", (event) => {
      if (
        event.altKey ||
        event.ctrlKey ||
        event.metaKey ||
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (event.key.toLowerCase() === "g") {
        event.preventDefault();
        toggleGrid();
        return;
      }
      const modes: Record<string, RenderMode> = { "1": "rgb", "2": "lidar", "3": "xray", "4": "echo" };
      const mode = modes[event.key];
      if (!mode) return;
      event.preventDefault();
      this.activateRenderMode(mode);
    });

    // Global drag-and-drop video upload overlay
    window.addEventListener("dragenter", (event) => {
      if (!event.dataTransfer?.types?.includes("Files")) return;
      event.preventDefault();
      this.dragDepth++;
      this.dropOverlay.classList.add("active");
    });

    window.addEventListener("dragover", (event) => {
      if (!event.dataTransfer?.types?.includes("Files")) return;
      event.preventDefault();
    });

    window.addEventListener("dragleave", (event) => {
      if (!event.dataTransfer?.types?.includes("Files")) return;
      event.preventDefault();
      this.dragDepth = Math.max(0, this.dragDepth - 1);
      if (this.dragDepth === 0) {
        this.dropOverlay.classList.remove("active");
      }
    });

    window.addEventListener("drop", (event) => {
      event.preventDefault();
      this.dragDepth = 0;
      this.dropOverlay.classList.remove("active");
      const files = event.dataTransfer?.files;
      if (!files || files.length === 0) return;
      if (Array.from(files).some(isSplatImportFile)) {
        this.callbacks.onOpenSplatFiles(files);
      } else {
        this.callbacks.onUploadVideo(files[0]);
      }
    });
  }

  activateRenderMode(mode: RenderMode): void {
    this.modeButtons.forEach((item) => item.classList.toggle("active", item.dataset.mode === mode));
    this.callbacks.onMode(mode);
  }

  syncFilterUI(params: SplatFilterParams): void {
    this.opaSlider.value = params.minOpacity.toFixed(2);
    this.opaValEl.textContent = params.minOpacity.toFixed(2);
    this.scaleSlider.value = String(Math.round(params.maxScalePct));
    this.scaleValEl.textContent = `${Math.round(params.maxScalePct)}%`;
    this.cropSliders.xmin.value = params.cropMin[0].toFixed(2);
    this.cropSliders.ymin.value = params.cropMin[1].toFixed(2);
    this.cropSliders.zmin.value = params.cropMin[2].toFixed(2);
    this.cropSliders.xmax.value = params.cropMax[0].toFixed(2);
    this.cropSliders.ymax.value = params.cropMax[1].toFixed(2);
    this.cropSliders.zmax.value = params.cropMax[2].toFixed(2);
    this.cropBoxVisible = params.showCropBox;
    this.cropBoxBtn.classList.toggle("active", params.showCropBox);
    this.cropBoxBtn.setAttribute("aria-pressed", String(params.showCropBox));
    this.cropBoxBtn.textContent = params.showCropBox ? "HIDE BOX" : "SHOW BOX";
  }

  setCleanStats(stats: SplatCleanStats): void {
    const keptPct = stats.total > 0 ? Math.round((stats.kept / stats.total) * 100) : 100;
    this.cleanerBadgeEl.textContent = `${keptPct}%`;
    this.cleanerStatsEl.textContent = `Kept: ${stats.kept.toLocaleString()} / ${stats.total.toLocaleString()} (${stats.removedPct.toFixed(1)}% removed) · ${stats.estimatedMb.toFixed(1)} MB`;
  }

  setRecordingState(recording: boolean, elapsedSec = 0): void {
    this.recClipBtn.classList.toggle("recording", recording);
    if (recording) {
      const s = Math.floor(elapsedSec);
      const mm = String(Math.floor(s / 60)).padStart(2, "0");
      const ss = String(s % 60).padStart(2, "0");
      this.recClipBtn.textContent = `STOP ${mm}:${ss}`;
    } else {
      this.recClipBtn.textContent = "REC CLIP";
    }
  }

  setDirectorKeyframes(keyframes: readonly CameraKeyframe[]): void {
    this.directorCountEl.textContent = `${keyframes.length} KF`;
    if (keyframes.length === 0) {
      this.kfListEl.innerHTML = `<div class="kf-empty">Capture 2+ keyframes for spline orbit or 4D dolly</div>`;
      return;
    }
    this.kfListEl.innerHTML = "";
    keyframes.forEach((kf, idx) => {
      const row = document.createElement("div");
      row.className = "kf-row";

      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "kf-jump-btn";
      jumpBtn.textContent = `KF ${idx + 1} · t=${kf.sceneTime.toFixed(2)}`;
      jumpBtn.title = "Jump camera & timeline to this keyframe";
      jumpBtn.addEventListener("click", () => this.callbacks.onJumpKeyframe(kf.id));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "kf-del-btn";
      delBtn.textContent = "×";
      delBtn.title = "Delete keyframe";
      delBtn.addEventListener("click", () => this.callbacks.onDeleteKeyframe(kf.id));

      row.append(jumpBtn, delBtn);
      this.kfListEl.appendChild(row);
    });
  }

  setDirectorState(mode: "idle" | "preview" | "render", progressPct = 0): void {
    this.previewPathBtn.classList.toggle("active", mode === "preview");
    this.renderPathBtn.classList.toggle("recording", mode === "render");
    if (mode === "preview") {
      this.previewPathBtn.textContent = `STOP (${Math.round(progressPct)}%)`;
      this.renderPathBtn.textContent = "RENDER PATH (.WEBM)";
    } else if (mode === "render") {
      this.previewPathBtn.textContent = "PREVIEW PATH";
      this.renderPathBtn.textContent = `REC ${Math.round(progressPct)}%`;
    } else {
      this.previewPathBtn.textContent = "PREVIEW PATH";
      this.renderPathBtn.textContent = "RENDER PATH (.WEBM)";
    }
  }

  setCameraPreset(preset: CameraPreset): void {
    this.cameraSelect.value = preset;
  }

  setIngestStatus(msg: IngestStatusMessage): void {
    if (this.hidePillTimer !== null) {
      window.clearTimeout(this.hidePillTimer);
      this.hidePillTimer = null;
    }
    if (msg.status === "idle") {
      this.stopOceanLoader();
      this.ingestWrap.classList.remove("visible", "compact");
      return;
    }

    const pct = Math.min(100, Math.max(0, Math.round(msg.progress)));
    this.ingestProgress = pct;
    this.ingestWrap.classList.add("visible");
    this.ingestWrap.classList.toggle("compact", msg.status === "error");
    this.ingestCard.classList.toggle("error", msg.status === "error");
    this.ingestMsgEl.textContent = msg.message;
    this.ingestPctEl.textContent = msg.status === "error" ? "ERR" : `${pct}%`;
    this.ingestBarFill.style.width = `${msg.status === "error" ? 100 : pct}%`;

    if (msg.status === "processing" || msg.status === "ready") {
      this.startOceanLoader();
    } else {
      this.stopOceanLoader();
    }

    if (msg.status === "ready" || msg.status === "error") {
      this.hidePillTimer = window.setTimeout(() => {
        this.stopOceanLoader();
        this.ingestWrap.classList.remove("visible", "compact");
        this.hidePillTimer = null;
      }, msg.status === "ready" ? 2200 : 4200);
    }
  }

  private startOceanLoader(): void {
    if (this.oceanAnimId !== 0) return;
    this.oceanStartMs = performance.now();
    this.oceanLastDrawMs = 0;
    const tick = (now: number) => {
      this.oceanAnimId = window.requestAnimationFrame(tick);
      if (now - this.oceanLastDrawMs < 33) return;
      this.oceanLastDrawMs = now;
      this.renderOceanFrame((now - this.oceanStartMs) / 1000, this.ingestProgress);
    };
    this.oceanAnimId = window.requestAnimationFrame(tick);
  }

  private stopOceanLoader(): void {
    if (this.oceanAnimId !== 0) {
      window.cancelAnimationFrame(this.oceanAnimId);
      this.oceanAnimId = 0;
    }
  }

  private renderOceanFrame(tSec: number, progressPct: number): void {
    const cols = 52;
    const rows = 10;
    const seaChars = ["~", "≈", "∼", "-", "."];
    const crestChars = ["^", "*", "°", "·", "░"];
    const foamChars = ["·", "°", "░", "."];
    const landChars = [":", ";", "=", "▒", "▓", "█"];

    // Tide rises progressively closer to high shoreline as ingest progresses (0% -> 100%)
    const tideShift = (progressPct / 100) * 5.2;
    const lines: string[] = [];

    for (let r = 0; r < rows; r++) {
      const shoreBase = 41 + Math.round(1.6 * Math.sin(r * 0.72 + 0.5));
      const surge = Math.sin(tSec * 2.2 - r * 0.44) * 2.6 + Math.sin(tSec * 3.7 + r * 0.9) * 0.85;
      const waveFront = shoreBase - 5.2 + tideShift + surge;
      const peakSwash = shoreBase - 2.2 + tideShift;

      let rowHtml = "";
      let activeZone = "";
      let chunk = "";

      const flush = () => {
        if (!chunk) return;
        rowHtml += `<span class="${activeZone}">${chunk}</span>`;
        chunk = "";
      };

      for (let c = 0; c < cols; c++) {
        let zone: string;
        let ch: string;

        if (c >= shoreBase + 2 || (c > peakSwash && c >= shoreBase)) {
          zone = "land";
          const depth = Math.max(0, c - shoreBase);
          const idx = Math.min(
            landChars.length - 1,
            Math.floor(depth * 0.6 + ((r * 7 + c * 13) % 3) * 0.45)
          );
          ch = landChars[idx];
        } else if (Math.abs(c - waveFront) <= 1.55) {
          zone = "crest";
          const idx = Math.abs(Math.floor(c * 0.8 + r * 1.7 + tSec * 7.5)) % crestChars.length;
          ch = crestChars[idx];
        } else if (c > waveFront + 1.55 && c <= Math.max(waveFront + 3.0, peakSwash)) {
          zone = "foam";
          const idx = Math.abs(Math.floor(c * 1.1 + r * 2.3 - tSec * 5.0)) % foamChars.length;
          ch = foamChars[idx];
        } else if (c > peakSwash) {
          zone = "land";
          ch = (r + c) % 2 === 0 ? ":" : ";";
        } else {
          zone = "sea";
          const phase = c * 0.42 - tSec * 3.6 + Math.sin(r * 0.95) * 1.4;
          const norm = 0.5 + 0.5 * Math.sin(phase);
          const idx = Math.min(seaChars.length - 1, Math.floor(norm * seaChars.length));
          ch = seaChars[idx];
        }

        if (zone !== activeZone) {
          flush();
          activeZone = zone;
        }
        chunk += ch;
      }
      flush();
      lines.push(rowHtml);
    }

    this.oceanPre.innerHTML = lines.join("\n");
  }

  setConnection(connected: boolean, message: string): void {
    this.statusDot.classList.toggle("online", connected);
    const upper = message.toUpperCase();
    this.statusText.textContent = connected
      ? upper.includes("STATIC") || upper.includes("LOCAL")
        ? upper
        : "LIVE"
      : upper;
  }

  setSpatialMemory(objects: TrackedObjectMemory[]): void {
    if (!objects || objects.length === 0) {
      this.memoryCard.style.display = "none";
      return;
    }
    const obj = objects[0];
    this.memoryCard.style.display = "flex";
    this.memoryObjIdEl.textContent = obj.id;

    const pill = this.memoryStatePill;
    pill.classList.remove("visible", "occluded", "reacquired");
    if (obj.state === "OCCLUDED") {
      pill.classList.add("occluded");
      pill.textContent = "OCCLUDED [MEMORY]";
    } else if (obj.state === "RE-ACQUIRED") {
      pill.classList.add("reacquired");
      pill.textContent = "RE-ACQUIRED";
    } else {
      pill.classList.add("visible");
      pill.textContent = "VISIBLE";
    }

    const [px, py, pz] = obj.position;
    this.memoryPoseEl.textContent = `${px >= 0 ? "+" : ""}${px.toFixed(2)}, ${py >= 0 ? "+" : ""}${py.toFixed(2)}, ${pz >= 0 ? "+" : ""}${pz.toFixed(2)}`;
    const speed = Math.hypot(obj.velocity[0], obj.velocity[1], obj.velocity[2]);
    this.memoryVelEl.textContent = `${speed.toFixed(2)} m/s`;
    this.memoryVisEl.textContent = `${Math.round(obj.visibility * 100)}%`;
  }

  update(t: FrameTelemetry, clientDecodeMs: number): void {
    this.fpsEl.textContent = t.fps.toFixed(1);
    this.splatsEl.textContent = t.numSplats.toLocaleString();
    this.latencyEl.textContent = `${(t.latencyMs + clientDecodeMs).toFixed(1)} ms`;
    this.vramTextEl.textContent = `${t.vramUsedGb.toFixed(2)} / ${t.vramCeilingGb.toFixed(2)} GB`;
    const pct = Math.min(100, Math.max(0, (t.vramUsedGb / Math.max(0.1, t.vramCeilingGb)) * 100));
    this.vramFillEl.style.width = `${pct.toFixed(1)}%`;
    this.vramFillEl.classList.toggle("warn", pct >= 75 && pct < 90);
    this.vramFillEl.classList.toggle("crit", pct >= 90);
  }
}
