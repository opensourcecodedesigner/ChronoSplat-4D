import "./style.css";
import { CameraDirector } from "./editor/CameraDirector.ts";
import { SplatEditor } from "./editor/SplatEditor.ts";
import {
  CanvasClipRecorder,
  exportCleanC4D,
  exportCleanPly,
  exportCleanSplat
} from "./io/SplatExporter.ts";
import { createArchiveFromFrame, importSplatFiles } from "./io/SplatImporter.ts";
import { StreamClient, type DecodedSplatFrame, type IngestStatusMessage } from "./net/StreamClient.ts";
import { TelemetryHUD } from "./ui/TelemetryHUD.ts";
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
const splatEditor = new SplatEditor(splatScene.scene);
const cameraDirector = new CameraDirector();
const clipRecorder = new CanvasClipRecorder();
const trajectoryOverlay = new TrajectoryOverlay(splatScene.scene);
trajectoryOverlay.setRenderMode("echo");

let scrubberRef: TimelineScrubber | null = null;
let clientRef: StreamClient | null = null;
let pollTimer: number | null = null;
let lastHandledReadyMsg = "";
let lastDecodedFrame: DecodedSplatFrame | null = null;
let lastSceneT = 0.0;
let lastDirectorSentT = -1.0;
let frameBusy = false;

splatScene.setOnTick((nowMs) => {
  trajectoryOverlay.tickPulse(nowMs);
  cameraDirector.tick(nowMs, splatScene.camera, splatScene.controls);
});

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
      splatScene.resetCameraFraming();
      splatEditor.resetSceneReference();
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

async function openClientSplatFiles(files: FileList): Promise<void> {
  try {
    const imported = await importSplatFiles(files);
    if (cameraDirector.isPlaying()) cameraDirector.stop();
    splatEditor.resetSceneReference();
    splatEditor.resetFilters();
    hud.syncFilterUI(splatEditor.getParams());
    splatScene.resetCameraFraming();
    clientRef?.loadArchive(imported.archive, imported.label);
    scrubberRef?.setPlaying(true, false);
    hud.setIngestStatus({
      type: "ingest_status",
      status: "ready",
      progress: 100,
      message: `Loaded ${imported.archive.numSplats.toLocaleString()} splats (${imported.archive.numFrames}f)`
    });
  } catch (err) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: `Import error: ${String(err)}`
    });
  }
}

async function uploadVideoFile(file: File): Promise<void> {
  if (clientRef?.isStaticMode()) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: "Static replay mode — drop .c4d/.splat/.ply or run local ws_server.py for MP4"
    });
    return;
  }

  const lower = file.name.toLowerCase();
  if (!lower.endsWith(".mp4") && !lower.endsWith(".mov") && !lower.endsWith(".webm")) {
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: "Unsupported file. Drop .c4d / .splat / .ply or an .mp4 / .mov / .webm clip."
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

function reapplyCleanerToCurrentFrame(): void {
  if (!lastDecodedFrame) return;
  const { mask, stats } = splatEditor.evaluateFrame(lastDecodedFrame, clientRef?.getActiveArchive());
  splatScene.applyFilterMask(mask, lastDecodedFrame.telemetry.numSplats);
  hud.setCleanStats(stats);
}

function runDirectorPlayback(recordVideo: boolean): void {
  if (cameraDirector.isPlaying()) {
    cameraDirector.stop();
    return;
  }

  const cropWasVisible = splatEditor.getParams().showCropBox;
  if (recordVideo) {
    if (clipRecorder.isRecording()) {
      void clipRecorder.stop("chronosplat_clip.webm");
    }
    // Hide 3D wireframe crop box so the exported director clip is clean
    splatEditor.setParams({ showCropBox: false });
    hud.syncFilterUI(splatEditor.getParams());
    try {
      clipRecorder.start(splatScene.renderer.domElement, () => {});
    } catch (err) {
      splatEditor.setParams({ showCropBox: cropWasVisible });
      hud.syncFilterUI(splatEditor.getParams());
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: String(err)
      });
      return;
    }
  }

  scrubberRef?.pauseForOrbit();
  splatScene.setDirectorOverride(true);
  lastDirectorSentT = -1.0;

  try {
    cameraDirector.startPlayback(recordVideo, {
      onSceneTime: (tNorm) => {
        scrubberRef?.syncTimestamp(tNorm);
        if (!frameBusy && Math.abs(tNorm - lastDirectorSentT) > 0.002) {
          lastDirectorSentT = tNorm;
          clientRef?.sendControl({ cmd: "set_time", t: tNorm });
        }
      },
      onProgress: (u) => {
        hud.setDirectorState(recordVideo ? "render" : "preview", u * 100);
      },
      onComplete: (wasRecorded, aborted) => {
        splatScene.setDirectorOverride(false);
        hud.setDirectorState("idle");
        if (wasRecorded) {
          splatEditor.setParams({ showCropBox: cropWasVisible });
          hud.syncFilterUI(splatEditor.getParams());
          void clipRecorder.stop("chronosplat_director.webm").then(() => {
            if (!aborted) {
              hud.setIngestStatus({
                type: "ingest_status",
                status: "ready",
                progress: 100,
                message: "Saved chronosplat_director.webm"
              });
            }
          });
        }
      }
    });
  } catch (err) {
    splatScene.setDirectorOverride(false);
    hud.setDirectorState("idle");
    if (recordVideo) {
      splatEditor.setParams({ showCropBox: cropWasVisible });
      hud.syncFilterUI(splatEditor.getParams());
      void clipRecorder.stop();
    }
    hud.setIngestStatus({
      type: "ingest_status",
      status: "error",
      progress: 0,
      message: String(err)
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
    if (cameraDirector.isPlaying()) cameraDirector.stop();
    if (camera === "orbit") scrubberRef?.pauseForOrbit();
    splatScene.setCameraPreset(camera);
  },
  onToggleGrid: (gridVisible) => splatScene.setGridVisible(gridVisible),
  onReplayDefault: () => {
    if (cameraDirector.isPlaying()) cameraDirector.stop();
    splatEditor.resetSceneReference();
    splatScene.resetCameraFraming();
    void clientRef?.reloadDefaultDemo();
  },
  onOpenSplatFiles: (files) => void openClientSplatFiles(files),
  onUploadVideo: (file) => void uploadVideoFile(file),
  onFilterChange: (params) => {
    splatEditor.setParams(params);
    reapplyCleanerToCurrentFrame();
  },
  onResetFilters: () => {
    splatEditor.resetFilters();
    hud.syncFilterUI(splatEditor.getParams());
    reapplyCleanerToCurrentFrame();
  },
  onExportC4D: () => {
    const archive = clientRef?.getActiveArchive() ?? (lastDecodedFrame ? createArchiveFromFrame(lastDecodedFrame) : null);
    if (!archive) {
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: "No scene loaded yet to export."
      });
      return;
    }
    try {
      const snap0 = archive.getFrameSnapshot(0);
      const { mask, stats } = splatEditor.evaluateMask(
        snap0.means,
        snap0.scales,
        snap0.rgba,
        archive.numSplats,
        archive,
        snap0.anchorIndices.length,
        archive.numFutureSteps,
        archive.numGhostOffsets,
        archive.numGhostSplats
      );
      const kept = exportCleanC4D(archive, mask, "scene_clean.c4d");
      hud.setCleanStats(stats);
      hud.setIngestStatus({
        type: "ingest_status",
        status: "ready",
        progress: 100,
        message: `Exported scene_clean.c4d (${kept.toLocaleString()} splats)`
      });
    } catch (err) {
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: String(err)
      });
    }
  },
  onExportSplat: () => {
    if (!lastDecodedFrame) {
      hud.setIngestStatus({ type: "ingest_status", status: "error", progress: 0, message: "No frame loaded yet." });
      return;
    }
    try {
      const { mask, stats } = splatEditor.evaluateFrame(lastDecodedFrame, clientRef?.getActiveArchive());
      const kept = exportCleanSplat(lastDecodedFrame, mask, "scene_clean.splat");
      hud.setCleanStats(stats);
      hud.setIngestStatus({
        type: "ingest_status",
        status: "ready",
        progress: 100,
        message: `Exported scene_clean.splat (${kept.toLocaleString()} splats)`
      });
    } catch (err) {
      hud.setIngestStatus({ type: "ingest_status", status: "error", progress: 0, message: String(err) });
    }
  },
  onExportPly: () => {
    if (!lastDecodedFrame) {
      hud.setIngestStatus({ type: "ingest_status", status: "error", progress: 0, message: "No frame loaded yet." });
      return;
    }
    try {
      const { mask, stats } = splatEditor.evaluateFrame(lastDecodedFrame, clientRef?.getActiveArchive());
      const kept = exportCleanPly(lastDecodedFrame, mask, "scene_clean.ply");
      hud.setCleanStats(stats);
      hud.setIngestStatus({
        type: "ingest_status",
        status: "ready",
        progress: 100,
        message: `Exported scene_clean.ply (${kept.toLocaleString()} splats)`
      });
    } catch (err) {
      hud.setIngestStatus({ type: "ingest_status", status: "error", progress: 0, message: String(err) });
    }
  },
  onToggleRecord: () => {
    if (clipRecorder.isRecording()) {
      void clipRecorder.stop("chronosplat_clip.webm").then(() => {
        hud.setRecordingState(false);
        hud.setIngestStatus({
          type: "ingest_status",
          status: "ready",
          progress: 100,
          message: "Saved chronosplat_clip.webm"
        });
      });
      return;
    }
    try {
      clipRecorder.start(splatScene.renderer.domElement, (sec) => hud.setRecordingState(true, sec));
    } catch (err) {
      hud.setRecordingState(false);
      hud.setIngestStatus({
        type: "ingest_status",
        status: "error",
        progress: 0,
        message: String(err)
      });
    }
  },
  onAddKeyframe: () => {
    cameraDirector.addKeyframe(splatScene.camera.position, splatScene.controls.target, lastSceneT);
    hud.setDirectorKeyframes(cameraDirector.getKeyframes());
  },
  onJumpKeyframe: (id) => {
    const kf = cameraDirector.getKeyframe(id);
    if (!kf) return;
    if (cameraDirector.isPlaying()) cameraDirector.stop();
    splatScene.jumpToCamera(kf.cameraPos, kf.cameraTarget);
    scrubberRef?.pauseForOrbit();
    lastSceneT = kf.sceneTime;
    scrubberRef?.syncTimestamp(kf.sceneTime);
    clientRef?.sendControl({ cmd: "set_time", t: kf.sceneTime });
  },
  onDeleteKeyframe: (id) => {
    cameraDirector.deleteKeyframe(id);
    hud.setDirectorKeyframes(cameraDirector.getKeyframes());
  },
  onClearKeyframes: () => {
    cameraDirector.clear();
    hud.setDirectorKeyframes(cameraDirector.getKeyframes());
    hud.setDirectorState("idle");
  },
  onTogglePreviewPath: () => runDirectorPlayback(false),
  onRenderPath: () => runDirectorPlayback(true)
});

const scrubber = new TimelineScrubber(scrubberEl, {
  onControl: (payload) => {
    if ("cmd" in payload && payload.cmd === "set_time") {
      lastSceneT = payload.t;
    }
    clientRef?.sendControl(payload);
  },
  onToggleTrajectories: (visible) => trajectoryOverlay.setVisible(visible),
  onForecastChange: (forecastSec) => trajectoryOverlay.setForecastSec(forecastSec)
});
scrubberRef = scrubber;
trajectoryOverlay.setForecastSec(scrubber.getForecastSec());
scrubber.setTrailsVisible(false);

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
    lastDecodedFrame = frame;
    lastSceneT = frame.telemetry.timestampNorm;
    const { mask, stats } = splatEditor.evaluateFrame(frame, clientRef?.getActiveArchive());
    const t0 = performance.now();
    void splatScene
      .applyFrame(frame, mask)
      .then(() => {
        trajectoryOverlay.update(frame);
        const clientMs = performance.now() - t0;
        hud.update(frame.telemetry, clientMs);
        hud.setCleanStats(stats);
        if (!cameraDirector.isPlaying()) {
          scrubber.syncTimestamp(frame.telemetry.timestampNorm);
        }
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
        .then((st: { playing?: boolean; ingest_status?: IngestStatusMessage } | null) => {
          if (!st) return;
          if (typeof st.playing === "boolean") {
            scrubber.setPlaying(st.playing, false);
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
  if (cameraDirector.isPlaying()) {
    cameraDirector.stop();
  }
  if (clipRecorder.isRecording()) {
    void clipRecorder.stop();
  }
  clientRef?.dispose();
  splatEditor.dispose();
  splatScene.dispose();
});
