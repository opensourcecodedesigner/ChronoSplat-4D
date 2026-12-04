import "./style.css";
import { StreamClient, type IngestStatusMessage } from "./net/StreamClient.ts";
import { TelemetryHUD, type StreamSource } from "./ui/TelemetryHUD.ts";
import { TimelineScrubber } from "./ui/TimelineScrubber.ts";
import { SplatScene } from "./viewer/SplatScene.ts";
import { TrajectoryOverlay } from "./viewer/TrajectoryOverlay.ts";

const viewportEl = document.getElementById("viewport");
const hudEl = document.getElementById("hud-root");
const scrubberEl = document.getElementById("scrubber-root");

if (!viewportEl || !hudEl || !scrubberEl) {
  throw new Error("Missing required mount elements in index.html");
}

const searchParams = new URLSearchParams(window.location.search);
const forceStatic = searchParams.get("mode") === "static";
const wsUrl = "ws://127.0.0.1:8765/ws/stream";

const splatScene = new SplatScene(viewportEl);
const trajectoryOverlay = new TrajectoryOverlay(splatScene.scene);
trajectoryOverlay.setRenderMode("echo");
splatScene.setOnTick((nowMs) => trajectoryOverlay.tickPulse(nowMs));
let scrubberRef: TimelineScrubber | null = null;
let clientRef: StreamClient | null = null;
let pollTimer: number | null = null;
let lastHandledReadyMsg = "";

const stopIngestPoll = () => {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
};

const handleIngestStatus = (msg: IngestStatusMessage) => {
  hud.setIngestStatus(msg);
  if (msg.status === "ready") {
    stopIngestPoll();
    if (msg.message !== lastHandledReadyMsg) {
      lastHandledReadyMsg = msg.message;
      hud.setSource("replay");
      splatScene.setSourceMode("replay");
      scrubberRef?.setPlaying(true, false);
      hud.activateRenderMode("echo");
    }
  } else if (msg.status === "error") {
    stopIngestPoll();
  }
};

const startIngestPoll = () => {
  if (pollTimer !== null) return;
  pollTimer = window.setInterval(async () => {
    try {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const state = (await res.json()) as { ingest_status?: IngestStatusMessage };
      if (state.ingest_status) {
        handleIngestStatus(state.ingest_status);
      }
    } catch {
      // Transient poll errors ignored while streaming reconnects
    }
  }, 1000);
};

async function switchSource(source: StreamSource): Promise<void> {
  if (clientRef?.isStaticMode()) {
    hud.setSource("replay");
    if (source === "webcam") {
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: "Static replay mode — run local ws_server.py for Live Cam"
      });
    }
    return;
  }

  try {
    const res = await fetch("/api/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "set_source", source })
    });
    const data = (await res.json()) as { ok?: boolean; source?: StreamSource; error?: string };
    const resolved = data.source ?? "replay";
    hud.setSource(resolved);
    if (data.ok === false || data.error) {
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: data.error ?? `Failed to switch to ${source}`
      });
      return;
    }
    splatScene.setSourceMode(resolved);
    if (resolved === "webcam") {
      hud.setCameraPreset("ego");
    }
    hud.activateRenderMode("echo");
  } catch (err) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: `Control error: ${String(err)}`
    });
  }
}

async function uploadVideoFile(file: File): Promise<void> {
  if (clientRef?.isStaticMode()) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: "Static replay mode — run local ws_server.py to ingest uploads"
    });
    return;
  }

  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".mp4") && !lower.endsWith(".mov") && !lower.endsWith(".webm")) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: "Unsupported file format. Drop an .mp4, .mov, or .webm clip."
    });
    return;
  }

  lastHandledReadyMsg = "";
  hud.setIngestStatus({
    type: "ingest_status",
    status: "processing",
    progress: 3,
    message: `Uploading ${file.name}...`
  });

  const formData = new FormData();
  formData.append("file", file);

  try {
    const res = await fetch("/api/upload", { method: "POST", body: formData });
    const data = (await res.json()) as IngestStatusMessage & { detail?: string };
    if (!res.ok) {
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: data.detail ?? `Upload failed (${res.status})`
      });
      return;
    }
    handleIngestStatus({
      type: "ingest_status",
      status: data.status ?? "processing",
      progress: data.progress ?? 5,
      message: data.message ?? `Extracting frames from ${file.name}...`
    });
    startIngestPoll();
  } catch (err) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: `Upload error: ${String(err)}`
    });
  }
}

const hud = new TelemetryHUD(hudEl, {
  onMode: (mode) => {
    splatScene.setRenderMode(mode);
    trajectoryOverlay.setRenderMode(mode);
    if (mode === "echo") {
      scrubberRef?.setTrailsVisible(false);
    }
  },
  onCamera: (camera) => {
    if (camera === "orbit") scrubberRef?.pauseForOrbit();
    splatScene.setCameraPreset(camera);
  },
  onToggleGrid: (gridVisible) => splatScene.setGridVisible(gridVisible),
  onSelectSource: (source) => void switchSource(source),
  onUploadFile: (file) => void uploadVideoFile(file)
});

const scrubber = new TimelineScrubber(scrubberEl, {
  onControl: (payload) => clientRef?.sendControl(payload),
  onToggleTrajectories: (visible) => trajectoryOverlay.setVisible(visible),
  onForecastChange: (forecastSec) => trajectoryOverlay.setForecastSec(forecastSec)
});
scrubberRef = scrubber;
trajectoryOverlay.setForecastSec(scrubber.getForecastSec());
// Start with wireframe TRAILS auto-disabled in 4 CHRONO ECHO mode (user can toggle back on with [T])
scrubber.setTrailsVisible(false);

let frameBusy = false;

clientRef = new StreamClient({
  wsUrl,
  staticDemoUrl: "/demo.c4d",
  forceStatic,
  connectTimeoutMs: 1500,
  onFrame: (frame) => {
    if (frameBusy) {
      return;
    }
    frameBusy = true;
    const t0 = performance.now();
    void splatScene
      .applyFrame(frame)
      .then(() => {
        trajectoryOverlay.update(frame);
        const clientMs = performance.now() - t0;
        hud.update(frame.telemetry, clientMs);
        scrubber.syncTimestamp(frame.telemetry.timestampNorm);
      })
      .catch((err) => {
        console.error("SplatScene frame error:", err);
      })
      .finally(() => {
        frameBusy = false;
      });
  },
  onStatus: (connected, message) => hud.setConnection(connected, message),
  onJsonMessage: (jsonMsg) => handleIngestStatus(jsonMsg),
  onSpatialMemory: (memMsg) => {
    trajectoryOverlay.updateSpatialMemory(memMsg.objects);
    hud.setSpatialMemory(memMsg.objects);
  },
  onModeChanged: (isStatic) => {
    if (!isStatic) {
      void fetch("/api/state")
        .then((r) => (r.ok && r.headers.get("content-type")?.includes("application/json") ? r.json() : null))
        .then((st: { source?: StreamSource; playing?: boolean; ingest_status?: IngestStatusMessage } | null) => {
          if (!st) return;
          if (typeof st.playing === "boolean") {
            scrubber.setPlaying(st.playing, false);
          }
          if (st.source) {
            hud.setSource(st.source);
            splatScene.setSourceMode(st.source);
            if (st.source === "webcam") hud.setCameraPreset("ego");
          }
          if (st.ingest_status && st.ingest_status.status === "processing") {
            handleIngestStatus(st.ingest_status);
            startIngestPoll();
          }
        })
        .catch(() => {});
    }
  }
});

clientRef.connect();

window.addEventListener("beforeunload", () => {
  stopIngestPoll();
  clientRef?.dispose();
  splatScene.dispose();
});
