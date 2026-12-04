import type { FrameTelemetry, IngestStatusMessage, TrackedObjectMemory } from "../net/StreamClient.ts";

export type RenderMode = "rgb" | "lidar" | "xray" | "echo";
export type CameraPreset = "ego" | "chase" | "top" | "orbit";
export type StreamSource = "replay" | "webcam";

export interface HudCallbacks {
  onMode: (mode: RenderMode) => void;
  onCamera: (camera: CameraPreset) => void;
  onToggleGrid: (visible: boolean) => void;
  onSelectSource: (source: StreamSource) => void;
  onUploadFile: (file: File) => void;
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
  private readonly sourceButtons: NodeListOf<HTMLButtonElement>;
  private readonly cameraSelect: HTMLSelectElement;
  private readonly gridToggleBtn: HTMLButtonElement;
  private readonly fileInput: HTMLInputElement;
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

  private gridVisible = false;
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
          <button class="source-btn active" data-source="replay" type="button">REPLAY</button>
          <button class="source-btn" data-source="webcam" type="button"><span class="live-pulse"></span>LIVE CAM</button>
          <button id="btn-upload-mp4" class="source-btn" type="button">UPLOAD MP4</button>
          <input id="video-upload-input" type="file" accept=".mp4,.mov,.webm,video/*" hidden />
        </div>
      </section>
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
      </section>`;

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
        <div class="dropzone-title">DROP VIDEO TO RECONSTRUCT 4D</div>
        <div class="dropzone-sub">.MP4 / .MOV / .WEBM -> FG DEPTH + 4D GAUSSIANS</div>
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
    this.sourceButtons = root.querySelectorAll(".source-btn[data-source]");
    this.cameraSelect = root.querySelector("#camera-preset") as HTMLSelectElement;
    this.gridToggleBtn = root.querySelector("#grid-toggle") as HTMLButtonElement;
    this.fileInput = root.querySelector("#video-upload-input") as HTMLInputElement;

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

    this.bindEvents(root.querySelector("#btn-upload-mp4") as HTMLButtonElement);
  }

  private bindEvents(uploadBtn: HTMLButtonElement): void {
    this.modeButtons.forEach((button) =>
      button.addEventListener("click", () => {
        const mode = button.dataset.mode as RenderMode;
        this.activateRenderMode(mode);
      })
    );

    this.sourceButtons.forEach((button) =>
      button.addEventListener("click", () => {
        const source = button.dataset.source as StreamSource;
        this.callbacks.onSelectSource(source);
      })
    );

    uploadBtn.addEventListener("click", () => {
      this.fileInput.value = "";
      this.fileInput.click();
    });

    this.fileInput.addEventListener("change", () => {
      const file = this.fileInput.files?.[0];
      if (file) {
        this.callbacks.onUploadFile(file);
      }
    });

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
      const file = event.dataTransfer?.files?.[0];
      if (file) {
        this.callbacks.onUploadFile(file);
      }
    });
  }

  activateRenderMode(mode: RenderMode): void {
    this.modeButtons.forEach((item) => item.classList.toggle("active", item.dataset.mode === mode));
    this.callbacks.onMode(mode);
  }

  setSource(source: StreamSource): void {
    this.sourceButtons.forEach((item) => item.classList.toggle("active", item.dataset.source === source));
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
    this.statusText.textContent = connected ? (upper.includes("STATIC") ? "STATIC 4D REPLAY" : "LIVE") : upper;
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
