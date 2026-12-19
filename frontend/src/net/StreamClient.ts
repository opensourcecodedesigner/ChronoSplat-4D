/**
 * Binary WebSocket decoder (CS4D v1/v2) + zero-backend C4D1 static archive player.
 * Uses preallocated scratch typed arrays for zero-allocation steady-state 30 FPS streaming.
 */

export interface FrameTelemetry {
  frameId: number;
  timestampNorm: number;
  horizonSec: number;
  fps: number;
  latencyMs: number;
  vramUsedGb: number;
  vramCeilingGb: number;
  numSplats: number;
  numAnchors: number;
  numFutureSteps: number;
  numGhostOffsets: number;
  numGhostSplats: number;
}

export interface DecodedSplatFrame {
  telemetry: FrameTelemetry;
  means: Float32Array; // [N * 3]
  scales: Float32Array; // [N * 3]
  quats: Float32Array; // [N * 4] (w, x, y, z)
  rgba: Uint8Array; // [N * 4]
  anchorPositions: Float32Array; // [M * 3]
  futurePositions: Float32Array; // [M * S * 3]
  confidences: Uint8Array; // [M]
  ghostOffsetsSec: Float32Array; // [G]
  ghostIndices: Uint32Array; // [K]
  ghostPositions: Float32Array; // [G * K * 3]
}

export type ControlPayload =
  | { cmd: "play" }
  | { cmd: "pause" }
  | { cmd: "set_time"; t: number }
  | { cmd: "set_speed"; speed: number }
  | { cmd: "set_horizon"; horizon_sec: number; forecast_sec?: number };

export interface ArchiveFrameSnapshot {
  timestampNorm: number;
  means: Float32Array;
  scales: Float32Array;
  quats: Float32Array;
  rgba: Uint8Array;
  anchorIndices: Uint32Array;
  futurePositions: Float32Array;
  ghostPositions: Float32Array;
}

export interface ArchiveStaticMeta {
  opacitiesU8: Uint8Array;
  rgbU8: Uint8Array;
  ghostOffsetsSec: Float32Array;
  ghostIndices: Uint32Array;
}

export interface Playable4DArchive {
  readonly version: number;
  readonly numSplats: number;
  readonly numFrames: number;
  readonly numFutureSteps: number;
  readonly horizonSec: number;
  readonly numGhostOffsets: number;
  readonly numGhostSplats: number;
  decodeKeyframe(tNorm: number, frameId: number, horizonSec: number, fps: number): DecodedSplatFrame;
  getStaticMeta(): ArchiveStaticMeta;
  getFrameSnapshot(frameIdx: number): ArchiveFrameSnapshot;
}

export interface IngestStatusMessage {
  type: "ingest_status";
  status: "idle" | "processing" | "ready" | "error";
  progress: number;
  message: string;
}

export type TrackedObjectState = "VISIBLE" | "OCCLUDED" | "RE-ACQUIRED";

export interface TrackedObjectMemory {
  id: string;
  state: TrackedObjectState;
  position: [number, number, number];
  velocity: [number, number, number];
  bbox_extents: [number, number, number];
  visibility: number;
  uncertainty_radius: number;
  predicted_path?: [number, number, number][];
}

export interface SpatialMemoryMessage {
  type: "spatial_memory";
  t: number;
  objects: TrackedObjectMemory[];
}

const CS4D_HEADER_BYTES = 48;
const GHOST_META_BYTES = 8;
const CS4D_MAGIC = "CS4D";

const C4D_HEADER_BYTES = 24;
const C4D_MAGIC = "C4D1";
const STATIC_TARGET_FPS = 30;
const STATIC_PLAYBACK_DURATION_SEC = 4.0;
const WS_CONNECT_TIMEOUT_MS = 1500;

// Precomputed IEEE-754 float16 -> float32 lookup table (65536 entries = 256 KB)
const F16_TO_F32_LUT = new Float32Array(65536);
(() => {
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h & 0x7c00) >> 10;
    const frac = h & 0x03ff;
    if (exp === 0) {
      if (frac === 0) {
        u32[0] = sign;
        F16_TO_F32_LUT[h] = f32[0];
      } else {
        let e = -1;
        let m = frac;
        do {
          e++;
          m <<= 1;
        } while ((m & 0x0400) === 0);
        u32[0] = sign | ((127 - 15 - e) << 23) | ((m & 0x03ff) << 13);
        F16_TO_F32_LUT[h] = f32[0];
      }
    } else if (exp === 31) {
      u32[0] = sign | 0x7f800000 | (frac << 13);
      F16_TO_F32_LUT[h] = f32[0];
    } else {
      u32[0] = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
      F16_TO_F32_LUT[h] = f32[0];
    }
  }
})();

function readMagic(view: DataView, offset = 0): string {
  return (
    String.fromCharCode(view.getUint8(offset)) +
    String.fromCharCode(view.getUint8(offset + 1)) +
    String.fromCharCode(view.getUint8(offset + 2)) +
    String.fromCharCode(view.getUint8(offset + 3))
  );
}

export function decodeF16ToFloat32Array(
  buffer: ArrayBuffer,
  view: DataView,
  byteOffset: number,
  count: number,
  out: Float32Array
): void {
  const lut = F16_TO_F32_LUT;
  if ((byteOffset & 1) === 0) {
    const src = new Uint16Array(buffer, byteOffset, count);
    for (let i = 0; i < count; i++) {
      out[i] = lut[src[i]];
    }
  } else {
    for (let i = 0; i < count; i++) {
      out[i] = lut[view.getUint16(byteOffset + i * 2, true)];
    }
  }
}

function decodeF16Range(
  buffer: ArrayBuffer,
  view: DataView,
  byteOffset: number,
  count: number,
  out: Float32Array
): void {
  decodeF16ToFloat32Array(buffer, view, byteOffset, count, out);
}

class FrameScratchPool {
  private splatCap = 0;
  private anchorCap = 0;
  private futureCap = 0;
  private ghostOffsetCap = 0;
  private ghostSplatCap = 0;
  private ghostPosCap = 0;

  means = new Float32Array(0);
  scales = new Float32Array(0);
  quats = new Float32Array(0);
  rgba = new Uint8Array(0);
  anchorPositions = new Float32Array(0);
  futurePositions = new Float32Array(0);
  confidences = new Uint8Array(0);
  ghostOffsetsSec = new Float32Array(0);
  ghostIndices = new Uint32Array(0);
  ghostPositions = new Float32Array(0);

  ensureCapacity(n: number, m: number, s: number, g: number, k: number): void {
    if (n > this.splatCap) {
      this.splatCap = n;
      this.means = new Float32Array(n * 3);
      this.scales = new Float32Array(n * 3);
      this.quats = new Float32Array(n * 4);
      this.rgba = new Uint8Array(n * 4);
    }
    if (m > this.anchorCap) {
      this.anchorCap = m;
      this.anchorPositions = new Float32Array(m * 3);
      this.confidences = new Uint8Array(m);
    }
    const futLen = m * s * 3;
    if (futLen > this.futureCap) {
      this.futureCap = futLen;
      this.futurePositions = new Float32Array(futLen);
    }
    if (g > this.ghostOffsetCap) {
      this.ghostOffsetCap = g;
      this.ghostOffsetsSec = new Float32Array(g);
    }
    if (k > this.ghostSplatCap) {
      this.ghostSplatCap = k;
      this.ghostIndices = new Uint32Array(k);
    }
    const ghostPosLen = g * k * 3;
    if (ghostPosLen > this.ghostPosCap) {
      this.ghostPosCap = ghostPosLen;
      this.ghostPositions = new Float32Array(ghostPosLen);
    }
  }
}

export class CS4DScratchDecoder {
  private readonly pool = new FrameScratchPool();

  decode(buffer: ArrayBuffer): DecodedSplatFrame {
    if (buffer.byteLength < CS4D_HEADER_BYTES) {
      throw new Error(`Invalid CS4D packet: ${buffer.byteLength} bytes < ${CS4D_HEADER_BYTES}`);
    }

    const view = new DataView(buffer);
    const magic = readMagic(view, 0);
    if (magic !== CS4D_MAGIC) {
      throw new Error(`Unexpected packet magic: ${magic}`);
    }

    const version = view.getUint32(4, true);
    if (version !== 1 && version !== 2) {
      throw new Error(`Unsupported CS4D version: ${version}`);
    }

    const frameId = view.getUint32(8, true);
    const n = view.getUint32(12, true);
    const m = view.getUint32(16, true);
    const s = view.getUint32(20, true);
    const timestampNorm = view.getFloat32(24, true);
    const horizonSec = view.getFloat32(28, true);
    const fps = view.getFloat32(32, true);
    const latencyMs = view.getFloat32(36, true);
    const vramUsedGb = view.getFloat32(40, true);
    const vramCeilingGb = view.getFloat32(44, true);

    let off = CS4D_HEADER_BYTES;
    let g = 0;
    let k = 0;
    let ghostOffsetsOffset = 0;
    if (version >= 2) {
      g = view.getUint32(off, true);
      k = view.getUint32(off + 4, true);
      off += GHOST_META_BYTES;
      ghostOffsetsOffset = off;
      off += g * 4;
    }

    this.pool.ensureCapacity(n, m, s, g, k);
    const { pool } = this;

    if (version >= 2 && g > 0) {
      for (let i = 0; i < g; i++) {
        pool.ghostOffsetsSec[i] = view.getFloat32(ghostOffsetsOffset + i * 4, true);
      }
    }

    decodeF16Range(buffer, view, off, n * 3, pool.means);
    off += n * 3 * 2;
    decodeF16Range(buffer, view, off, n * 3, pool.scales);
    off += n * 3 * 2;
    decodeF16Range(buffer, view, off, n * 4, pool.quats);
    off += n * 4 * 2;

    pool.rgba.set(new Uint8Array(buffer, off, n * 4));
    off += n * 4;

    decodeF16Range(buffer, view, off, m * 3, pool.anchorPositions);
    off += m * 3 * 2;
    const futLen = m * s * 3;
    decodeF16Range(buffer, view, off, futLen, pool.futurePositions);
    off += futLen * 2;

    pool.confidences.set(new Uint8Array(buffer, off, m));
    off += m;

    if (version >= 2 && g > 0 && k > 0) {
      for (let i = 0; i < k; i++) {
        pool.ghostIndices[i] = view.getUint32(off + i * 4, true);
      }
      off += k * 4;
      decodeF16Range(buffer, view, off, g * k * 3, pool.ghostPositions);
    }

    return {
      telemetry: {
        frameId,
        timestampNorm,
        horizonSec,
        fps,
        latencyMs,
        vramUsedGb,
        vramCeilingGb,
        numSplats: n,
        numAnchors: m,
        numFutureSteps: s,
        numGhostOffsets: g,
        numGhostSplats: k
      },
      means: pool.means,
      scales: pool.scales,
      quats: pool.quats,
      rgba: pool.rgba,
      anchorPositions: pool.anchorPositions,
      futurePositions: pool.futurePositions,
      confidences: pool.confidences,
      ghostOffsetsSec: pool.ghostOffsetsSec,
      ghostIndices: pool.ghostIndices,
      ghostPositions: pool.ghostPositions
    };
  }
}

interface C4DFrameDescriptor {
  timestampNorm: number;
  numAnchors: number;
  meansOff: number;
  scalesOff: number;
  quatsOff: number;
  ancIdxOff: number;
  futOff: number;
  ghostOff: number;
}

/**
 * Zero-copy C4D1 (v1 & v2) archive parser and 30 FPS playback engine for static deployments.
 */
export class C4DStaticArchive implements Playable4DArchive {
  readonly version: number;
  readonly numSplats: number;
  readonly numFrames: number;
  readonly numFutureSteps: number;
  readonly horizonSec: number;
  readonly numGhostOffsets: number;
  readonly numGhostSplats: number;

  private readonly buffer: ArrayBuffer;
  private readonly view: DataView;
  private readonly opacitiesU8: Uint8Array;
  private readonly rgbU8: Uint8Array;
  private readonly staticRgba: Uint8Array;
  private readonly ghostOffsetsSec: Float32Array;
  private readonly ghostIndices: Uint32Array;
  private readonly frames: C4DFrameDescriptor[];
  private readonly pool = new FrameScratchPool();

  constructor(buffer: ArrayBuffer) {
    if (buffer.byteLength < C4D_HEADER_BYTES) {
      throw new Error(`Invalid .c4d archive (${buffer.byteLength} bytes)`);
    }
    this.buffer = buffer;
    this.view = new DataView(buffer);

    const magic = readMagic(this.view, 0);
    const version = this.view.getUint32(4, true);
    if (magic !== C4D_MAGIC || (version !== 1 && version !== 2)) {
      throw new Error(`Invalid C4D1 header: magic=${magic}, version=${version}`);
    }

    this.version = version;
    this.numSplats = this.view.getUint32(8, true);
    this.numFrames = this.view.getUint32(12, true);
    this.numFutureSteps = this.view.getUint32(16, true);
    this.horizonSec = this.view.getFloat32(20, true);

    let off = C4D_HEADER_BYTES;
    let g = 0;
    let k = 0;
    if (version >= 2) {
      g = this.view.getUint32(off, true);
      k = this.view.getUint32(off + 4, true);
      off += 8;
    }
    this.numGhostOffsets = g;
    this.numGhostSplats = k;

    this.ghostOffsetsSec = new Float32Array(g);
    for (let i = 0; i < g; i++) {
      this.ghostOffsetsSec[i] = this.view.getFloat32(off + i * 4, true);
    }
    off += g * 4;

    this.ghostIndices = new Uint32Array(k);
    for (let i = 0; i < k; i++) {
      this.ghostIndices[i] = this.view.getUint32(off + i * 4, true);
    }
    off += k * 4;

    const n = this.numSplats;
    const opaView = new Uint8Array(buffer, off, n);
    off += n;
    const rgbView = new Uint8Array(buffer, off, n * 3);
    off += n * 3;
    this.opacitiesU8 = opaView.slice();
    this.rgbU8 = rgbView.slice();

    // Interleave RGB + opacity once on load so frame decoding stays zero-allocation
    this.staticRgba = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      this.staticRgba[i4] = rgbView[i3];
      this.staticRgba[i4 + 1] = rgbView[i3 + 1];
      this.staticRgba[i4 + 2] = rgbView[i3 + 2];
      this.staticRgba[i4 + 3] = opaView[i];
    }

    this.frames = new Array<C4DFrameDescriptor>(this.numFrames);
    let maxM = 0;
    for (let fi = 0; fi < this.numFrames; fi++) {
      const tNorm = this.view.getFloat32(off, true);
      const mCount = this.view.getUint32(off + 4, true);
      off += 8;
      if (mCount > maxM) maxM = mCount;

      const meansOff = off;
      off += n * 3 * 2;
      const scalesOff = off;
      off += n * 3 * 2;
      const quatsOff = off;
      off += n * 4 * 2;
      const ancIdxOff = off;
      off += mCount * 4;
      const futOff = off;
      off += mCount * this.numFutureSteps * 3 * 2;

      let ghostOff = 0;
      if (version >= 2 && g > 0 && k > 0) {
        ghostOff = off;
        off += g * k * 3 * 2;
      }

      this.frames[fi] = {
        timestampNorm: tNorm,
        numAnchors: mCount,
        meansOff,
        scalesOff,
        quatsOff,
        ancIdxOff,
        futOff,
        ghostOff
      };
    }

    this.pool.ensureCapacity(n, maxM, this.numFutureSteps, g, k);
    this.pool.ghostOffsetsSec.set(this.ghostOffsetsSec);
    this.pool.ghostIndices.set(this.ghostIndices);
  }

  decodeKeyframe(
    tNorm: number,
    frameId: number,
    horizonSec: number,
    fps: number
  ): DecodedSplatFrame {
    const idx = Math.min(
      this.numFrames - 1,
      Math.max(0, Math.round(tNorm * Math.max(0, this.numFrames - 1)))
    );
    const desc = this.frames[idx];
    const n = this.numSplats;
    const m = desc.numAnchors;
    const s = this.numFutureSteps;
    const g = this.numGhostOffsets;
    const k = this.numGhostSplats;
    const t0 = performance.now();

    const { pool } = this;
    decodeF16Range(this.buffer, this.view, desc.meansOff, n * 3, pool.means);
    decodeF16Range(this.buffer, this.view, desc.scalesOff, n * 3, pool.scales);
    decodeF16Range(this.buffer, this.view, desc.quatsOff, n * 4, pool.quats);
    pool.rgba.set(this.staticRgba);

    for (let a = 0; a < m; a++) {
      const ancIdx = this.view.getUint32(desc.ancIdxOff + a * 4, true);
      const src3 = ancIdx * 3;
      const dst3 = a * 3;
      pool.anchorPositions[dst3] = pool.means[src3];
      pool.anchorPositions[dst3 + 1] = pool.means[src3 + 1];
      pool.anchorPositions[dst3 + 2] = pool.means[src3 + 2];
      pool.confidences[a] = 255;
    }

    if (m > 0 && s > 0) {
      decodeF16Range(this.buffer, this.view, desc.futOff, m * s * 3, pool.futurePositions);
    }
    if (desc.ghostOff > 0 && g > 0 && k > 0) {
      decodeF16Range(this.buffer, this.view, desc.ghostOff, g * k * 3, pool.ghostPositions);
    }

    const decodeMs = performance.now() - t0;

    return {
      telemetry: {
        frameId,
        timestampNorm: tNorm,
        horizonSec,
        fps,
        latencyMs: decodeMs,
        vramUsedGb: 0.0,
        vramCeilingGb: 4.2,
        numSplats: n,
        numAnchors: m,
        numFutureSteps: s,
        numGhostOffsets: g,
        numGhostSplats: k
      },
      means: pool.means,
      scales: pool.scales,
      quats: pool.quats,
      rgba: pool.rgba,
      anchorPositions: pool.anchorPositions,
      futurePositions: pool.futurePositions,
      confidences: pool.confidences,
      ghostOffsetsSec: pool.ghostOffsetsSec,
      ghostIndices: pool.ghostIndices,
      ghostPositions: pool.ghostPositions
    };
  }

  getStaticMeta(): ArchiveStaticMeta {
    return {
      opacitiesU8: this.opacitiesU8,
      rgbU8: this.rgbU8,
      ghostOffsetsSec: this.ghostOffsetsSec,
      ghostIndices: this.ghostIndices
    };
  }

  getFrameSnapshot(frameIdx: number): ArchiveFrameSnapshot {
    const idx = Math.min(this.numFrames - 1, Math.max(0, frameIdx));
    const desc = this.frames[idx];
    const n = this.numSplats;
    const m = desc.numAnchors;
    const s = this.numFutureSteps;
    const g = this.numGhostOffsets;
    const k = this.numGhostSplats;

    const means = new Float32Array(n * 3);
    const scales = new Float32Array(n * 3);
    const quats = new Float32Array(n * 4);
    decodeF16Range(this.buffer, this.view, desc.meansOff, n * 3, means);
    decodeF16Range(this.buffer, this.view, desc.scalesOff, n * 3, scales);
    decodeF16Range(this.buffer, this.view, desc.quatsOff, n * 4, quats);

    const anchorIndices = new Uint32Array(m);
    for (let a = 0; a < m; a++) {
      anchorIndices[a] = this.view.getUint32(desc.ancIdxOff + a * 4, true);
    }
    const futurePositions = new Float32Array(m * s * 3);
    if (m > 0 && s > 0) {
      decodeF16Range(this.buffer, this.view, desc.futOff, m * s * 3, futurePositions);
    }
    const ghostPositions = new Float32Array(g * k * 3);
    if (desc.ghostOff > 0 && g > 0 && k > 0) {
      decodeF16Range(this.buffer, this.view, desc.ghostOff, g * k * 3, ghostPositions);
    }

    return {
      timestampNorm: desc.timestampNorm,
      means,
      scales,
      quats,
      rgba: this.staticRgba,
      anchorIndices,
      futurePositions,
      ghostPositions
    };
  }
}

export interface StreamClientOptions {
  wsUrl: string;
  staticDemoUrl?: string;
  forceStatic?: boolean;
  connectTimeoutMs?: number;
  onFrame: (frame: DecodedSplatFrame) => void;
  onStatus: (connected: boolean, message: string) => void;
  onJsonMessage?: (msg: IngestStatusMessage) => void;
  onSpatialMemory?: (msg: SpatialMemoryMessage) => void;
  onModeChanged?: (isStatic: boolean) => void;
}

export class StreamClient {
  private ws: WebSocket | null = null;
  private connectTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private staticTimer: number | null = null;
  private staticArchive: Playable4DArchive | null = null;
  private staticLabel = "STATIC 4D REPLAY";
  private staticActive = false;
  private staticLoading = false;
  private hasEverConnectedWs = false;
  private disposed = false;

  // Static playback state mirroring backend PlaybackState
  private staticPlaying = true;
  private staticTNorm = 0.0;
  private staticSpeed = 1.0;
  private staticHorizonSec = 1.5;
  private staticFrameId = 0;
  private staticLastTickMs = 0;

  // Desired authoritative control state to keep WS synced across connect/reconnect
  private desiredPlaying = true;
  private desiredSpeed = 1.0;
  private desiredHorizonSec = 0.6;

  private readonly decoder = new CS4DScratchDecoder();
  private readonly wsUrl: string;
  private readonly staticDemoUrl: string;
  private readonly forceStatic: boolean;
  private readonly connectTimeoutMs: number;
  private readonly onFrame: (frame: DecodedSplatFrame) => void;
  private readonly onStatus: (connected: boolean, message: string) => void;
  private readonly onJsonMessage?: (msg: IngestStatusMessage) => void;
  private readonly onSpatialMemory?: (msg: SpatialMemoryMessage) => void;
  private readonly onModeChanged?: (isStatic: boolean) => void;

  constructor(options: StreamClientOptions) {
    this.wsUrl = options.wsUrl;
    this.staticDemoUrl = options.staticDemoUrl ?? "/demo.c4d";
    this.forceStatic = Boolean(options.forceStatic);
    this.connectTimeoutMs = options.connectTimeoutMs ?? WS_CONNECT_TIMEOUT_MS;
    this.onFrame = options.onFrame;
    this.onStatus = options.onStatus;
    this.onJsonMessage = options.onJsonMessage;
    this.onSpatialMemory = options.onSpatialMemory;
    this.onModeChanged = options.onModeChanged;
  }

  isStaticMode(): boolean {
    return this.staticActive;
  }

  getActiveArchive(): Playable4DArchive | null {
    return this.staticActive ? this.staticArchive : null;
  }

  loadArchive(archive: Playable4DArchive, label = "LOCAL 4D STUDIO"): void {
    if (this.disposed) return;
    this.clearConnectTimer();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.hasEverConnectedWs = false;
      this.teardownSocket(this.ws);
    }
    this.staticArchive = archive;
    this.staticLabel = label;
    this.staticHorizonSec = archive.horizonSec;
    this.staticActive = true;
    this.staticPlaying = true;
    this.staticTNorm = 0.0;
    this.staticFrameId = 0;
    this.staticLastTickMs = performance.now();
    this.onModeChanged?.(true);
    this.onSpatialMemory?.({ type: "spatial_memory", t: 0, objects: [] });
    this.onStatus(true, label);
    this.emitStaticFrame(STATIC_TARGET_FPS);
    this.startStaticLoop();
  }

  async reloadDefaultDemo(): Promise<void> {
    this.staticArchive = null;
    this.staticActive = false;
    this.staticLabel = "STATIC 4D REPLAY";
    this.stopStaticLoop();
    if (!this.forceStatic) {
      this.hasEverConnectedWs = false;
      this.connect();
    } else {
      await this.activateStaticReplay();
    }
  }

  connect(): void {
    if (this.disposed) return;

    if (this.forceStatic) {
      void this.activateStaticReplay();
      return;
    }

    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.onStatus(false, "Connecting to 4D stream...");

    let ws: WebSocket;
    try {
      ws = new WebSocket(this.wsUrl);
      ws.binaryType = "arraybuffer";
    } catch {
      void this.activateStaticReplay();
      return;
    }

    this.ws = ws;
    this.clearConnectTimer();
    this.connectTimer = window.setTimeout(() => {
      this.connectTimer = null;
      if (this.disposed || this.hasEverConnectedWs) return;
      if (this.ws === ws && ws.readyState !== WebSocket.OPEN) {
        this.teardownSocket(ws);
        void this.activateStaticReplay();
      }
    }, this.connectTimeoutMs);

    ws.onopen = () => {
      this.clearConnectTimer();
      this.hasEverConnectedWs = true;
      this.staticActive = false;
      this.stopStaticLoop();
      this.onModeChanged?.(false);
      this.onStatus(true, "LIVE");
      // Sync authoritative client playback/forecast controls immediately upon connect
      ws.send(JSON.stringify({ cmd: this.desiredPlaying ? "play" : "pause" }));
      ws.send(JSON.stringify({ cmd: "set_speed", speed: this.desiredSpeed }));
      ws.send(JSON.stringify({ cmd: "set_horizon", horizon_sec: this.desiredHorizonSec, forecast_sec: this.desiredHorizonSec }));
    };

    ws.onmessage = (ev: MessageEvent) => {
      if (ev.data instanceof ArrayBuffer) {
        try {
          const decoded = this.decoder.decode(ev.data);
          this.onFrame(decoded);
        } catch (err) {
          console.error("CS4D decode failure:", err);
        }
      } else if (typeof ev.data === "string") {
        try {
          const parsed = JSON.parse(ev.data) as IngestStatusMessage | SpatialMemoryMessage;
          if (parsed && parsed.type === "ingest_status") {
            this.onJsonMessage?.(parsed);
          } else if (parsed && parsed.type === "spatial_memory") {
            this.onSpatialMemory?.(parsed);
          }
        } catch (err) {
          console.error("CS4D JSON message parse error:", err);
        }
      }
    };

    ws.onclose = () => {
      this.clearConnectTimer();
      if (this.ws === ws) this.ws = null;
      if (!this.hasEverConnectedWs) {
        void this.activateStaticReplay();
        return;
      }
      this.onStatus(false, "Disconnected — retrying...");
      this.scheduleReconnect();
    };

    ws.onerror = () => {
      if (!this.hasEverConnectedWs && !this.staticActive && !this.staticLoading) {
        this.clearConnectTimer();
        this.teardownSocket(ws);
        void this.activateStaticReplay();
      }
    };
  }

  private teardownSocket(ws: WebSocket): void {
    ws.onopen = null;
    ws.onmessage = null;
    ws.onclose = null;
    ws.onerror = null;
    try {
      ws.close();
    } catch {
      // ignore close errors during fallback
    }
    if (this.ws === ws) {
      this.ws = null;
    }
  }

  private clearConnectTimer(): void {
    if (this.connectTimer !== null) {
      window.clearTimeout(this.connectTimer);
      this.connectTimer = null;
    }
  }

  private async activateStaticReplay(): Promise<void> {
    if (this.disposed || this.staticActive || this.staticLoading) return;
    this.staticLoading = true;
    this.onStatus(false, "Loading static 4D replay...");

    try {
      if (!this.staticArchive) {
        const res = await fetch(this.staticDemoUrl);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} fetching ${this.staticDemoUrl}`);
        }
        const buf = await res.arrayBuffer();
        if (this.disposed) return;
        this.staticArchive = new C4DStaticArchive(buf);
        this.staticHorizonSec = this.staticArchive.horizonSec;
      }

      this.staticActive = true;
      this.staticLabel = "STATIC 4D REPLAY";
      this.staticPlaying = true;
      this.staticTNorm = 0.0;
      this.staticFrameId = 0;
      this.staticLastTickMs = performance.now();
      this.onModeChanged?.(true);
      this.onSpatialMemory?.({ type: "spatial_memory", t: 0, objects: [] });
      this.onStatus(true, this.staticLabel);
      this.emitStaticFrame(STATIC_TARGET_FPS);
      this.startStaticLoop();
    } catch (err) {
      console.error("Static C4D fallback failed:", err);
      this.onStatus(false, "No 4D stream or /demo.c4d found");
    } finally {
      this.staticLoading = false;
    }
  }

  private startStaticLoop(): void {
    this.stopStaticLoop();
    const intervalMs = Math.round(1000 / STATIC_TARGET_FPS);
    this.staticLastTickMs = performance.now();
    this.staticTimer = window.setInterval(() => {
      if (!this.staticActive || !this.staticArchive || this.disposed) return;
      const now = performance.now();
      const dtSec = Math.min(0.1, Math.max(0.001, (now - this.staticLastTickMs) / 1000.0));
      this.staticLastTickMs = now;

      if (this.staticPlaying) {
        const dtNorm = (dtSec * this.staticSpeed) / STATIC_PLAYBACK_DURATION_SEC;
        this.staticTNorm = (this.staticTNorm + dtNorm) % 1.0;
      }
      const actualFps = Math.min(STATIC_TARGET_FPS, 1.0 / Math.max(0.001, dtSec));
      this.emitStaticFrame(actualFps);
    }, intervalMs);
  }

  private stopStaticLoop(): void {
    if (this.staticTimer !== null) {
      window.clearInterval(this.staticTimer);
      this.staticTimer = null;
    }
  }

  private emitStaticFrame(fps: number): void {
    if (!this.staticArchive) return;
    this.staticFrameId += 1;
    const frame = this.staticArchive.decodeKeyframe(
      this.staticTNorm,
      this.staticFrameId,
      this.staticHorizonSec,
      fps
    );
    this.onFrame(frame);
  }

  sendControl(payload: ControlPayload): void {
    if ("cmd" in payload) {
      if (payload.cmd === "play") this.desiredPlaying = true;
      else if (payload.cmd === "pause") this.desiredPlaying = false;
      else if (payload.cmd === "set_speed") this.desiredSpeed = payload.speed;
      else if (payload.cmd === "set_horizon") this.desiredHorizonSec = payload.horizon_sec;
    }

    if (this.staticActive) {
      if ("cmd" in payload) {
        if (payload.cmd === "play") {
          this.staticPlaying = true;
        } else if (payload.cmd === "pause") {
          this.staticPlaying = false;
        } else if (payload.cmd === "set_time") {
          this.staticTNorm = Math.min(1.0, Math.max(0.0, payload.t));
          this.emitStaticFrame(STATIC_TARGET_FPS);
        } else if (payload.cmd === "set_speed") {
          this.staticSpeed = Math.min(4.0, Math.max(0.05, payload.speed));
        } else if (payload.cmd === "set_horizon") {
          // Keep staticHorizonSec at the archive's baked horizon so TrajectoryOverlay scales smoothly 0..archiveHorizon
          this.emitStaticFrame(STATIC_TARGET_FPS);
        }
      }
      return;
    }

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
    if ("cmd" in payload && (payload.cmd === "play" || payload.cmd === "pause")) {
      void fetch("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      }).catch(() => {});
    }
  }

  dispose(): void {
    this.disposed = true;
    this.clearConnectTimer();
    this.stopStaticLoop();
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.teardownSocket(this.ws);
    }
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.disposed) {
      return;
    }
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 1500);
  }
}
