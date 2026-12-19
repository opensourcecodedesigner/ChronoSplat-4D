import type { DecodedSplatFrame, Playable4DArchive } from "../net/StreamClient.ts";

const SH_C0 = 0.28209479177387814;
const SPLAT_RECORD_BYTES = 32;

const F32_BUF = new ArrayBuffer(4);
const F32_VIEW = new Float32Array(F32_BUF);
const U32_VIEW = new Uint32Array(F32_BUF);

function float32ToFloat16(value: number): number {
  F32_VIEW[0] = value;
  const bits = U32_VIEW[0];
  const sign = (bits >>> 16) & 0x8000;
  let exp = ((bits >>> 23) & 0xff) - 127 + 15;
  let frac = bits & 0x7fffff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    frac = (frac | 0x800000) >>> (1 - exp);
    return sign | ((frac + 0x1000) >>> 13);
  }
  if (exp >= 31) {
    if (((bits >>> 23) & 0xff) === 0xff && frac !== 0) {
      return sign | 0x7e00 | (frac >>> 13);
    }
    return sign | 0x7c00;
  }
  const rounded = frac + 0x1000;
  if (rounded & 0x800000) {
    exp += 1;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Re-pack surviving splats passing the live cleaner/crop mask into a valid C4D1 v2 Blob
 * and trigger a client-side download without server involvement.
 */
export function buildCleanC4DBlob(archive: Playable4DArchive, keepMask: Uint8Array): { blob: Blob; kept: number } {
  const nOrig = archive.numSplats;
  const numFrames = archive.numFrames;
  const numSteps = archive.numFutureSteps;
  const horizon = archive.horizonSec;

  const keptList: number[] = [];
  const oldToNew = new Int32Array(nOrig);
  oldToNew.fill(-1);
  for (let i = 0; i < nOrig; i++) {
    if (keepMask[i] !== 0) {
      oldToNew[i] = keptList.length;
      keptList.push(i);
    }
  }

  const nKept = keptList.length;
  if (nKept === 0) {
    throw new Error("0 splats remain after filtering — relax cleaner sliders before exporting.");
  }
  const keptIndices = Uint32Array.from(keptList);

  const meta = archive.getStaticMeta();
  const gCount = meta.ghostOffsetsSec.length;
  const ghostValidOrigIdx: number[] = [];
  const ghostRemapped: number[] = [];
  for (let gi = 0; gi < meta.ghostIndices.length; gi++) {
    const orig = meta.ghostIndices[gi];
    if (orig < nOrig && oldToNew[orig] >= 0) {
      ghostValidOrigIdx.push(gi);
      ghostRemapped.push(oldToNew[orig]);
    }
  }
  const kCountNew = ghostRemapped.length;

  const parts: BlobPart[] = [];

  // C4D1 v2 header (24B) + ghost header (8B + gCount*4 + kCountNew*4)
  const headerBytes = 24 + 8 + gCount * 4 + kCountNew * 4;
  const headerBuf = new ArrayBuffer(headerBytes);
  const hView = new DataView(headerBuf);
  hView.setUint8(0, 67); // 'C'
  hView.setUint8(1, 52); // '4'
  hView.setUint8(2, 68); // 'D'
  hView.setUint8(3, 49); // '1'
  hView.setUint32(4, 2, true); // version 2
  hView.setUint32(8, nKept, true);
  hView.setUint32(12, numFrames, true);
  hView.setUint32(16, numSteps, true);
  hView.setFloat32(20, horizon, true);
  hView.setUint32(24, gCount, true);
  hView.setUint32(28, kCountNew, true);

  let off = 32;
  for (let i = 0; i < gCount; i++) {
    hView.setFloat32(off, meta.ghostOffsetsSec[i], true);
    off += 4;
  }
  for (let i = 0; i < kCountNew; i++) {
    hView.setUint32(off, ghostRemapped[i], true);
    off += 4;
  }
  parts.push(headerBuf);

  // Base static appearance: opacities_u8[nKept], rgb_u8[nKept * 3]
  const opaOut = new Uint8Array(nKept);
  const rgbOut = new Uint8Array(nKept * 3);
  for (let j = 0; j < nKept; j++) {
    const src = keptIndices[j];
    opaOut[j] = meta.opacitiesU8[src];
    const s3 = src * 3;
    const d3 = j * 3;
    rgbOut[d3] = meta.rgbU8[s3];
    rgbOut[d3 + 1] = meta.rgbU8[s3 + 1];
    rgbOut[d3 + 2] = meta.rgbU8[s3 + 2];
  }
  parts.push(opaOut, rgbOut);

  // Per-frame geometry + remapped trajectory anchors + ghost echoes
  for (let fi = 0; fi < numFrames; fi++) {
    const snap = archive.getFrameSnapshot(fi);

    const validAncIdx: number[] = [];
    const remappedAnc: number[] = [];
    for (let ai = 0; ai < snap.anchorIndices.length; ai++) {
      const origA = snap.anchorIndices[ai];
      if (origA < nOrig && oldToNew[origA] >= 0) {
        validAncIdx.push(ai);
        remappedAnc.push(oldToNew[origA]);
      }
    }
    const mNew = remappedAnc.length;
    const hasGhosts = gCount > 0 && kCountNew > 0 && snap.ghostPositions.length > 0;

    const frameHead = new ArrayBuffer(8);
    const fhView = new DataView(frameHead);
    fhView.setFloat32(0, snap.timestampNorm, true);
    fhView.setUint32(4, mNew, true);
    parts.push(frameHead);

    const meansF16 = new Uint16Array(nKept * 3);
    const scalesF16 = new Uint16Array(nKept * 3);
    const quatsF16 = new Uint16Array(nKept * 4);
    for (let j = 0; j < nKept; j++) {
      const src = keptIndices[j];
      const s3 = src * 3;
      const d3 = j * 3;
      meansF16[d3] = float32ToFloat16(snap.means[s3]);
      meansF16[d3 + 1] = float32ToFloat16(snap.means[s3 + 1]);
      meansF16[d3 + 2] = float32ToFloat16(snap.means[s3 + 2]);

      scalesF16[d3] = float32ToFloat16(snap.scales[s3]);
      scalesF16[d3 + 1] = float32ToFloat16(snap.scales[s3 + 1]);
      scalesF16[d3 + 2] = float32ToFloat16(snap.scales[s3 + 2]);

      const s4 = src * 4;
      const d4 = j * 4;
      quatsF16[d4] = float32ToFloat16(snap.quats[s4]);
      quatsF16[d4 + 1] = float32ToFloat16(snap.quats[s4 + 1]);
      quatsF16[d4 + 2] = float32ToFloat16(snap.quats[s4 + 2]);
      quatsF16[d4 + 3] = float32ToFloat16(snap.quats[s4 + 3]);
    }
    parts.push(meansF16, scalesF16, quatsF16);

    if (mNew > 0) {
      const ancBuf = new Uint32Array(remappedAnc);
      const futF16 = new Uint16Array(mNew * numSteps * 3);
      for (let aj = 0; aj < mNew; aj++) {
        const srcA = validAncIdx[aj];
        const srcBase = srcA * numSteps * 3;
        const dstBase = aj * numSteps * 3;
        for (let k = 0; k < numSteps * 3; k++) {
          futF16[dstBase + k] = float32ToFloat16(snap.futurePositions[srcBase + k]);
        }
      }
      parts.push(ancBuf, futF16);
    }

    if (hasGhosts) {
      const kOrig = meta.ghostIndices.length;
      const ghostF16 = new Uint16Array(gCount * kCountNew * 3);
      for (let g = 0; g < gCount; g++) {
        const srcGBase = g * kOrig * 3;
        const dstGBase = g * kCountNew * 3;
        for (let kj = 0; kj < kCountNew; kj++) {
          const srcK = ghostValidOrigIdx[kj];
          const s3 = srcGBase + srcK * 3;
          const d3 = dstGBase + kj * 3;
          ghostF16[d3] = float32ToFloat16(snap.ghostPositions[s3]);
          ghostF16[d3 + 1] = float32ToFloat16(snap.ghostPositions[s3 + 1]);
          ghostF16[d3 + 2] = float32ToFloat16(snap.ghostPositions[s3 + 2]);
        }
      }
      parts.push(ghostF16);
    }
  }

  return {
    blob: new Blob(parts, { type: "application/octet-stream" }),
    kept: nKept
  };
}

export function exportCleanC4D(
  archive: Playable4DArchive,
  keepMask: Uint8Array,
  filename = "scene_clean.c4d"
): number {
  const { blob, kept } = buildCleanC4DBlob(archive, keepMask);
  triggerDownload(blob, filename);
  return kept;
}

function collectKeptIndicesSorted(
  frame: DecodedSplatFrame,
  keepMask: Uint8Array
): Uint32Array {
  const n = frame.telemetry.numSplats;
  const kept: number[] = [];
  for (let i = 0; i < n; i++) {
    if (keepMask[i] !== 0) kept.push(i);
  }
  if (kept.length === 0) {
    throw new Error("0 splats remain after filtering — relax cleaner sliders before exporting.");
  }
  const importance = new Float32Array(n);
  const { scales, rgba } = frame;
  for (let j = 0; j < kept.length; j++) {
    const i = kept[j];
    const m3 = i * 3;
    const vol = Math.max(1e-12, scales[m3] * scales[m3 + 1] * scales[m3 + 2]);
    importance[i] = (rgba[i * 4 + 3] / 255.0) * vol;
  }
  kept.sort((a, b) => importance[b] - importance[a]);
  return Uint32Array.from(kept);
}

/**
 * Export surviving splats in active frame to standard 32-byte antimatter15 .splat format.
 */
export function buildCleanSplatBlob(
  frame: DecodedSplatFrame,
  keepMask: Uint8Array
): { blob: Blob; kept: number } {
  const order = collectKeptIndicesSorted(frame, keepMask);
  const nKept = order.length;
  const outBuf = new ArrayBuffer(nKept * SPLAT_RECORD_BYTES);
  const view = new DataView(outBuf);
  const u8 = new Uint8Array(outBuf);
  const { means, scales, quats, rgba } = frame;

  for (let j = 0; j < nKept; j++) {
    const src = order[j];
    const base = j * SPLAT_RECORD_BYTES;
    const m3 = src * 3;
    const q4 = src * 4;

    view.setFloat32(base, means[m3], true);
    view.setFloat32(base + 4, means[m3 + 1], true);
    view.setFloat32(base + 8, means[m3 + 2], true);

    view.setFloat32(base + 12, scales[m3], true);
    view.setFloat32(base + 16, scales[m3 + 1], true);
    view.setFloat32(base + 20, scales[m3 + 2], true);

    u8[base + 24] = rgba[q4];
    u8[base + 25] = rgba[q4 + 1];
    u8[base + 26] = rgba[q4 + 2];
    u8[base + 27] = rgba[q4 + 3];

    let qw = quats[q4];
    let qx = quats[q4 + 1];
    let qy = quats[q4 + 2];
    let qz = quats[q4 + 3];
    const qNorm = Math.hypot(qw, qx, qy, qz) || 1.0;
    const inv = 1.0 / qNorm;
    qw *= inv;
    qx *= inv;
    qy *= inv;
    qz *= inv;

    u8[base + 28] = Math.min(255, Math.max(0, Math.round(qw * 128.0 + 128.0)));
    u8[base + 29] = Math.min(255, Math.max(0, Math.round(qx * 128.0 + 128.0)));
    u8[base + 30] = Math.min(255, Math.max(0, Math.round(qy * 128.0 + 128.0)));
    u8[base + 31] = Math.min(255, Math.max(0, Math.round(qz * 128.0 + 128.0)));
  }

  return {
    blob: new Blob([outBuf], { type: "application/octet-stream" }),
    kept: nKept
  };
}

export function exportCleanSplat(
  frame: DecodedSplatFrame,
  keepMask: Uint8Array,
  filename = "scene_clean.splat"
): number {
  const { blob, kept } = buildCleanSplatBlob(frame, keepMask);
  triggerDownload(blob, filename);
  return kept;
}

/**
 * Export surviving splats in active frame to standard binary little-endian 3DGS .ply
 * with logit(opacity), log(scale), and SH degree-0 f_dc_0..2 inverse transforms.
 */
export function buildCleanPlyBlob(
  frame: DecodedSplatFrame,
  keepMask: Uint8Array
): { blob: Blob; kept: number } {
  const order = collectKeptIndicesSorted(frame, keepMask);
  const nKept = order.length;

  const headerText = [
    "ply",
    "format binary_little_endian 1.0",
    `element vertex ${nKept}`,
    "property float x",
    "property float y",
    "property float z",
    "property float f_dc_0",
    "property float f_dc_1",
    "property float f_dc_2",
    "property float opacity",
    "property float scale_0",
    "property float scale_1",
    "property float scale_2",
    "property float rot_0",
    "property float rot_1",
    "property float rot_2",
    "property float rot_3",
    "end_header\n"
  ].join("\n");
  const headerBytes = new TextEncoder().encode(headerText);

  const floatsPerVertex = 14;
  const payloadBuf = new ArrayBuffer(nKept * floatsPerVertex * 4);
  const view = new DataView(payloadBuf);
  const { means, scales, quats, rgba } = frame;

  for (let j = 0; j < nKept; j++) {
    const src = order[j];
    const byteBase = j * floatsPerVertex * 4;
    const m3 = src * 3;
    const q4 = src * 4;

    view.setFloat32(byteBase, means[m3], true);
    view.setFloat32(byteBase + 4, means[m3 + 1], true);
    view.setFloat32(byteBase + 8, means[m3 + 2], true);

    const dc0 = (rgba[q4] / 255.0 - 0.5) / SH_C0;
    const dc1 = (rgba[q4 + 1] / 255.0 - 0.5) / SH_C0;
    const dc2 = (rgba[q4 + 2] / 255.0 - 0.5) / SH_C0;
    view.setFloat32(byteBase + 12, dc0, true);
    view.setFloat32(byteBase + 16, dc1, true);
    view.setFloat32(byteBase + 20, dc2, true);

    const alpha = Math.min(1.0 - 1e-4, Math.max(1e-4, rgba[q4 + 3] / 255.0));
    const logitOpa = Math.log(alpha / (1.0 - alpha));
    view.setFloat32(byteBase + 24, logitOpa, true);

    view.setFloat32(byteBase + 28, Math.log(Math.max(1e-6, scales[m3])), true);
    view.setFloat32(byteBase + 32, Math.log(Math.max(1e-6, scales[m3 + 1])), true);
    view.setFloat32(byteBase + 36, Math.log(Math.max(1e-6, scales[m3 + 2])), true);

    let qw = quats[q4];
    let qx = quats[q4 + 1];
    let qy = quats[q4 + 2];
    let qz = quats[q4 + 3];
    const qNorm = Math.hypot(qw, qx, qy, qz) || 1.0;
    const inv = 1.0 / qNorm;
    qw *= inv;
    qx *= inv;
    qy *= inv;
    qz *= inv;

    view.setFloat32(byteBase + 40, qw, true);
    view.setFloat32(byteBase + 44, qx, true);
    view.setFloat32(byteBase + 48, qy, true);
    view.setFloat32(byteBase + 52, qz, true);
  }

  return {
    blob: new Blob([headerBytes, payloadBuf], { type: "application/octet-stream" }),
    kept: nKept
  };
}

export function exportCleanPly(
  frame: DecodedSplatFrame,
  keepMask: Uint8Array,
  filename = "scene_clean.ply"
): number {
  const { blob, kept } = buildCleanPlyBlob(frame, keepMask);
  triggerDownload(blob, filename);
  return kept;
}

/**
 * Records solely the WebGL2 <canvas> (HUD excluded) at 30 FPS into chronosplat_clip.webm.
 */
export class CanvasClipRecorder {
  private recorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private chunks: BlobPart[] = [];
  private timerId: number | null = null;
  private startMs = 0;
  private active = false;

  isRecording(): boolean {
    return this.active;
  }

  start(canvas: HTMLCanvasElement, onElapsed: (sec: number) => void): void {
    if (this.active) return;
    if (typeof canvas.captureStream !== "function" || typeof MediaRecorder === "undefined") {
      throw new Error("Canvas recording (MediaRecorder / captureStream) is unsupported in this browser.");
    }

    const candidates = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"];
    const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? "video/webm";

    this.stream = canvas.captureStream(30);
    this.chunks = [];
    const rec = new MediaRecorder(this.stream, {
      mimeType,
      videoBitsPerSecond: 6_000_000
    });
    rec.ondataavailable = (ev: BlobEvent) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };
    this.recorder = rec;
    this.active = true;
    this.startMs = performance.now();
    rec.start(250);
    onElapsed(0);
    this.timerId = window.setInterval(() => {
      onElapsed((performance.now() - this.startMs) / 1000);
    }, 250);
  }

  stop(filename = "chronosplat_clip.webm"): Promise<void> {
    if (!this.active || !this.recorder) {
      return Promise.resolve();
    }
    const rec = this.recorder;
    const mimeType = rec.mimeType || "video/webm";
    this.active = false;
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }

    return new Promise((resolve) => {
      rec.onstop = () => {
        const blob = new Blob(this.chunks, { type: mimeType });
        this.chunks = [];
        if (this.stream) {
          for (const track of this.stream.getTracks()) {
            track.stop();
          }
          this.stream = null;
        }
        this.recorder = null;
        if (blob.size > 0) {
          triggerDownload(blob, filename);
        }
        resolve();
      };
      rec.stop();
    });
  }
}
