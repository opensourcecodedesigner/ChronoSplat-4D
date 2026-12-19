import {
  C4DStaticArchive,
  type ArchiveFrameSnapshot,
  type ArchiveStaticMeta,
  type DecodedSplatFrame,
  type Playable4DArchive
} from "../net/StreamClient.ts";

const SPLAT_RECORD_BYTES = 32;
const SH_C0 = 0.28209479177387814;

export interface ParsedGaussianFrame {
  timestampNorm: number;
  means: Float32Array; // [N * 3]
  scales: Float32Array; // [N * 3]
  quats: Float32Array; // [N * 4] (w, x, y, z)
  rgba: Uint8Array; // [N * 4]
}

export interface ImportedSceneResult {
  archive: Playable4DArchive;
  label: string;
  format: "c4d" | "splat" | "ply";
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

/**
 * In-memory multi-frame 4D Gaussian archive implementing Playable4DArchive for .splat & .ply sequences.
 */
export class InMemory4DArchive implements Playable4DArchive {
  readonly version = 2;
  readonly numSplats: number;
  readonly numFrames: number;
  readonly numFutureSteps = 0;
  readonly horizonSec = 1.5;
  readonly numGhostOffsets = 0;
  readonly numGhostSplats = 0;

  private readonly frames: ParsedGaussianFrame[];
  private readonly opacitiesU8: Uint8Array;
  private readonly rgbU8: Uint8Array;
  private readonly emptyAnchorPos = new Float32Array(0);
  private readonly emptyFuturePos = new Float32Array(0);
  private readonly emptyConf = new Uint8Array(0);
  private readonly emptyGhostOffsets = new Float32Array(0);
  private readonly emptyGhostIdx = new Uint32Array(0);
  private readonly emptyGhostPos = new Float32Array(0);
  private readonly emptyAncIdx = new Uint32Array(0);

  constructor(frames: ParsedGaussianFrame[]) {
    if (frames.length === 0) {
      throw new Error("Cannot construct 4D archive from 0 frames.");
    }
    // Clamp uniform splat count across multi-file sequences so C4D export & GPU buffers stay consistent
    let minSplats = frames[0].means.length / 3;
    for (let i = 1; i < frames.length; i++) {
      const count = frames[i].means.length / 3;
      if (count < minSplats) minSplats = count;
    }
    if (minSplats <= 0) {
      throw new Error("Imported splat file contains 0 valid Gaussians.");
    }

    this.numSplats = minSplats;
    this.numFrames = frames.length;
    this.frames = frames.map((fr, idx) => ({
      timestampNorm: frames.length > 1 ? idx / (frames.length - 1) : 0.0,
      means: fr.means.length === minSplats * 3 ? fr.means : fr.means.subarray(0, minSplats * 3),
      scales: fr.scales.length === minSplats * 3 ? fr.scales : fr.scales.subarray(0, minSplats * 3),
      quats: fr.quats.length === minSplats * 4 ? fr.quats : fr.quats.subarray(0, minSplats * 4),
      rgba: fr.rgba.length === minSplats * 4 ? fr.rgba : fr.rgba.subarray(0, minSplats * 4)
    }));

    const rgba0 = this.frames[0].rgba;
    this.opacitiesU8 = new Uint8Array(minSplats);
    this.rgbU8 = new Uint8Array(minSplats * 3);
    for (let i = 0; i < minSplats; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      this.rgbU8[i3] = rgba0[i4];
      this.rgbU8[i3 + 1] = rgba0[i4 + 1];
      this.rgbU8[i3 + 2] = rgba0[i4 + 2];
      this.opacitiesU8[i] = rgba0[i4 + 3];
    }
  }

  decodeKeyframe(tNorm: number, frameId: number, horizonSec: number, fps: number): DecodedSplatFrame {
    const idx = Math.min(
      this.numFrames - 1,
      Math.max(0, Math.round(tNorm * Math.max(0, this.numFrames - 1)))
    );
    const fr = this.frames[idx];
    return {
      telemetry: {
        frameId,
        timestampNorm: tNorm,
        horizonSec,
        fps,
        latencyMs: 0.2,
        vramUsedGb: 0.0,
        vramCeilingGb: 4.2,
        numSplats: this.numSplats,
        numAnchors: 0,
        numFutureSteps: 0,
        numGhostOffsets: 0,
        numGhostSplats: 0
      },
      means: fr.means,
      scales: fr.scales,
      quats: fr.quats,
      rgba: fr.rgba,
      anchorPositions: this.emptyAnchorPos,
      futurePositions: this.emptyFuturePos,
      confidences: this.emptyConf,
      ghostOffsetsSec: this.emptyGhostOffsets,
      ghostIndices: this.emptyGhostIdx,
      ghostPositions: this.emptyGhostPos
    };
  }

  getStaticMeta(): ArchiveStaticMeta {
    return {
      opacitiesU8: this.opacitiesU8,
      rgbU8: this.rgbU8,
      ghostOffsetsSec: this.emptyGhostOffsets,
      ghostIndices: this.emptyGhostIdx
    };
  }

  getFrameSnapshot(frameIdx: number): ArchiveFrameSnapshot {
    const idx = Math.min(this.numFrames - 1, Math.max(0, frameIdx));
    const fr = this.frames[idx];
    return {
      timestampNorm: fr.timestampNorm,
      means: fr.means,
      scales: fr.scales,
      quats: fr.quats,
      rgba: fr.rgba,
      anchorIndices: this.emptyAncIdx,
      futurePositions: this.emptyFuturePos,
      ghostPositions: this.emptyGhostPos
    };
  }
}

export function createArchiveFromFrame(frame: DecodedSplatFrame): Playable4DArchive {
  const n = frame.telemetry.numSplats;
  return new InMemory4DArchive([
    {
      timestampNorm: frame.telemetry.timestampNorm,
      means: frame.means.slice(0, n * 3),
      scales: frame.scales.slice(0, n * 3),
      quats: frame.quats.slice(0, n * 4),
      rgba: frame.rgba.slice(0, n * 4)
    }
  ]);
}

/**
 * Parse standard antimatter15 32-byte .splat buffer:
 * [x, y, z (f32x3), sx, sy, sz (f32x3), r, g, b, a (u8x4), qw, qx, qy, qz (u8x4)].
 */
export function parseSplatBuffer(buffer: ArrayBuffer): ParsedGaussianFrame {
  const n = Math.floor(buffer.byteLength / SPLAT_RECORD_BYTES);
  if (n <= 0) {
    throw new Error(`Invalid .splat file (${buffer.byteLength} bytes).`);
  }
  const view = new DataView(buffer);
  const u8 = new Uint8Array(buffer);

  const means = new Float32Array(n * 3);
  const scales = new Float32Array(n * 3);
  const quats = new Float32Array(n * 4);
  const rgba = new Uint8Array(n * 4);

  for (let i = 0; i < n; i++) {
    const base = i * SPLAT_RECORD_BYTES;
    const m3 = i * 3;
    const q4 = i * 4;

    means[m3] = view.getFloat32(base, true);
    means[m3 + 1] = view.getFloat32(base + 4, true);
    means[m3 + 2] = view.getFloat32(base + 8, true);

    scales[m3] = clamp(view.getFloat32(base + 12, true), 1e-5, 25.0);
    scales[m3 + 1] = clamp(view.getFloat32(base + 16, true), 1e-5, 25.0);
    scales[m3 + 2] = clamp(view.getFloat32(base + 20, true), 1e-5, 25.0);

    rgba[q4] = u8[base + 24];
    rgba[q4 + 1] = u8[base + 25];
    rgba[q4 + 2] = u8[base + 26];
    rgba[q4 + 3] = u8[base + 27];

    const qw = (u8[base + 28] - 128) / 128.0;
    const qx = (u8[base + 29] - 128) / 128.0;
    const qy = (u8[base + 30] - 128) / 128.0;
    const qz = (u8[base + 31] - 128) / 128.0;
    const qNorm = Math.hypot(qw, qx, qy, qz) || 1.0;
    const invN = 1.0 / qNorm;
    quats[q4] = qw * invN;
    quats[q4 + 1] = qx * invN;
    quats[q4 + 2] = qy * invN;
    quats[q4 + 3] = qz * invN;
  }

  return { timestampNorm: 0.0, means, scales, quats, rgba };
}

interface PlyProperty {
  name: string;
  type: string;
  byteOffset: number;
  byteSize: number;
}

const PLY_TYPE_SIZE: Record<string, number> = {
  char: 1,
  int8: 1,
  uchar: 1,
  uint8: 1,
  short: 2,
  int16: 2,
  ushort: 2,
  uint16: 2,
  int: 4,
  int32: 4,
  uint: 4,
  uint32: 4,
  float: 4,
  float32: 4,
  double: 8,
  float64: 8
};

function readPlyScalar(view: DataView, offset: number, type: string, littleEndian: boolean): number {
  switch (type) {
    case "float":
    case "float32":
      return view.getFloat32(offset, littleEndian);
    case "double":
    case "float64":
      return view.getFloat64(offset, littleEndian);
    case "uchar":
    case "uint8":
      return view.getUint8(offset);
    case "char":
    case "int8":
      return view.getInt8(offset);
    case "ushort":
    case "uint16":
      return view.getUint16(offset, littleEndian);
    case "short":
    case "int16":
      return view.getInt16(offset, littleEndian);
    case "uint":
    case "uint32":
      return view.getUint32(offset, littleEndian);
    case "int":
    case "int32":
      return view.getInt32(offset, littleEndian);
    default:
      return 0;
  }
}

function findPlyHeaderEnd(bytes: Uint8Array): number {
  const maxScan = Math.min(bytes.length, 65536);
  const decoder = new TextDecoder("ascii");
  const probe = decoder.decode(bytes.subarray(0, maxScan));
  const match = /end_header\r?\n/.exec(probe);
  if (!match || match.index === undefined) {
    throw new Error("Invalid .ply file: missing 'end_header'.");
  }
  return match.index + match[0].length;
}

/**
 * Parse standard 3DGS binary .ply (positions, log-scales, quaternions, logit opacity, SH f_dc_0..2).
 */
export function parsePlyBuffer(buffer: ArrayBuffer): ParsedGaussianFrame {
  const bytes = new Uint8Array(buffer);
  const headerEndByte = findPlyHeaderEnd(bytes);
  const headerText = new TextDecoder("ascii").decode(bytes.subarray(0, headerEndByte));
  const lines = headerText.split(/\r?\n/);

  let littleEndian = true;
  let isAscii = false;
  let vertexCount = 0;
  let inVertexElement = false;
  let stride = 0;
  const propMap = new Map<string, PlyProperty>();

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("comment") || line.startsWith("obj_info")) continue;
    const parts = line.split(/\s+/);
    if (parts[0] === "format") {
      if (parts[1] === "binary_big_endian") littleEndian = false;
      else if (parts[1] === "binary_little_endian") littleEndian = true;
      else if (parts[1] === "ascii") isAscii = true;
    } else if (parts[0] === "element") {
      inVertexElement = parts[1] === "vertex";
      if (inVertexElement) {
        vertexCount = parseInt(parts[2] ?? "0", 10);
      }
    } else if (parts[0] === "property" && inVertexElement) {
      if (parts[1] === "list") {
        throw new Error("Unsupported list property in vertex element of .ply file.");
      }
      const type = parts[1];
      const name = parts[2];
      const size = PLY_TYPE_SIZE[type];
      if (!size || !name) {
        throw new Error(`Unsupported PLY property type '${type}' for '${name}'.`);
      }
      propMap.set(name, { name, type, byteOffset: stride, byteSize: size });
      stride += size;
    }
  }

  if (isAscii) {
    throw new Error("ASCII .ply files are not supported; please export binary 3DGS .ply.");
  }
  if (vertexCount <= 0 || stride <= 0) {
    throw new Error("Invalid .ply file: 0 vertices parsed.");
  }

  const px = propMap.get("x");
  const py = propMap.get("y");
  const pz = propMap.get("z");
  if (!px || !py || !pz) {
    throw new Error("Missing x/y/z vertex attributes in .ply file.");
  }

  const ps0 = propMap.get("scale_0");
  const ps1 = propMap.get("scale_1");
  const ps2 = propMap.get("scale_2");
  const pr0 = propMap.get("rot_0");
  const pr1 = propMap.get("rot_1");
  const pr2 = propMap.get("rot_2");
  const pr3 = propMap.get("rot_3");
  const pOpa = propMap.get("opacity");
  const pdc0 = propMap.get("f_dc_0");
  const pdc1 = propMap.get("f_dc_1");
  const pdc2 = propMap.get("f_dc_2");
  const pred = propMap.get("red");
  const pgreen = propMap.get("green");
  const pblue = propMap.get("blue");

  const available = Math.min(vertexCount, Math.floor((buffer.byteLength - headerEndByte) / stride));
  const view = new DataView(buffer);

  const means = new Float32Array(available * 3);
  const scales = new Float32Array(available * 3);
  const quats = new Float32Array(available * 4);
  const rgba = new Uint8Array(available * 4);

  for (let i = 0; i < available; i++) {
    const base = headerEndByte + i * stride;
    const m3 = i * 3;
    const q4 = i * 4;

    means[m3] = readPlyScalar(view, base + px.byteOffset, px.type, littleEndian);
    means[m3 + 1] = readPlyScalar(view, base + py.byteOffset, py.type, littleEndian);
    means[m3 + 2] = readPlyScalar(view, base + pz.byteOffset, pz.type, littleEndian);

    if (ps0 && ps1 && ps2) {
      scales[m3] = clamp(Math.exp(readPlyScalar(view, base + ps0.byteOffset, ps0.type, littleEndian)), 1e-5, 25.0);
      scales[m3 + 1] = clamp(Math.exp(readPlyScalar(view, base + ps1.byteOffset, ps1.type, littleEndian)), 1e-5, 25.0);
      scales[m3 + 2] = clamp(Math.exp(readPlyScalar(view, base + ps2.byteOffset, ps2.type, littleEndian)), 1e-5, 25.0);
    } else {
      scales[m3] = 0.015;
      scales[m3 + 1] = 0.015;
      scales[m3 + 2] = 0.015;
    }

    if (pr0 && pr1 && pr2 && pr3) {
      const qw = readPlyScalar(view, base + pr0.byteOffset, pr0.type, littleEndian);
      const qx = readPlyScalar(view, base + pr1.byteOffset, pr1.type, littleEndian);
      const qy = readPlyScalar(view, base + pr2.byteOffset, pr2.type, littleEndian);
      const qz = readPlyScalar(view, base + pr3.byteOffset, pr3.type, littleEndian);
      const norm = Math.hypot(qw, qx, qy, qz) || 1.0;
      const inv = 1.0 / norm;
      quats[q4] = qw * inv;
      quats[q4 + 1] = qx * inv;
      quats[q4 + 2] = qy * inv;
      quats[q4 + 3] = qz * inv;
    } else {
      quats[q4] = 1.0;
      quats[q4 + 1] = 0.0;
      quats[q4 + 2] = 0.0;
      quats[q4 + 3] = 0.0;
    }

    if (pdc0 && pdc1 && pdc2) {
      const r = clamp(0.5 + SH_C0 * readPlyScalar(view, base + pdc0.byteOffset, pdc0.type, littleEndian), 0, 1);
      const g = clamp(0.5 + SH_C0 * readPlyScalar(view, base + pdc1.byteOffset, pdc1.type, littleEndian), 0, 1);
      const b = clamp(0.5 + SH_C0 * readPlyScalar(view, base + pdc2.byteOffset, pdc2.type, littleEndian), 0, 1);
      rgba[q4] = Math.round(r * 255);
      rgba[q4 + 1] = Math.round(g * 255);
      rgba[q4 + 2] = Math.round(b * 255);
    } else if (pred && pgreen && pblue) {
      const isU8 = pred.type === "uchar" || pred.type === "uint8";
      const mul = isU8 ? 1.0 : 255.0;
      rgba[q4] = Math.round(clamp(readPlyScalar(view, base + pred.byteOffset, pred.type, littleEndian) * mul, 0, 255));
      rgba[q4 + 1] = Math.round(
        clamp(readPlyScalar(view, base + pgreen.byteOffset, pgreen.type, littleEndian) * mul, 0, 255)
      );
      rgba[q4 + 2] = Math.round(
        clamp(readPlyScalar(view, base + pblue.byteOffset, pblue.type, littleEndian) * mul, 0, 255)
      );
    } else {
      rgba[q4] = 200;
      rgba[q4 + 1] = 208;
      rgba[q4 + 2] = 220;
    }

    if (pOpa) {
      const alpha = clamp(sigmoid(readPlyScalar(view, base + pOpa.byteOffset, pOpa.type, littleEndian)), 0, 1);
      rgba[q4 + 3] = Math.round(alpha * 255);
    } else {
      rgba[q4 + 3] = 220;
    }
  }

  return { timestampNorm: 0.0, means, scales, quats, rgba };
}

export function isSplatImportFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return lower.endsWith(".c4d") || lower.endsWith(".splat") || lower.endsWith(".ply");
}

export async function importSplatFiles(files: FileList | File[]): Promise<ImportedSceneResult> {
  const list = Array.from(files).filter(isSplatImportFile);
  if (list.length === 0) {
    throw new Error("Unsupported file(s). Choose .c4d, .splat, or .ply files.");
  }

  const c4dFiles = list.filter((f) => f.name.toLowerCase().endsWith(".c4d"));
  if (c4dFiles.length > 0) {
    const file = c4dFiles[0];
    const buf = await file.arrayBuffer();
    const archive = new C4DStaticArchive(buf);
    return {
      archive,
      label: `STATIC · ${file.name}`,
      format: "c4d"
    };
  }

  const splatFiles = list
    .filter((f) => f.name.toLowerCase().endsWith(".splat"))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
  if (splatFiles.length > 0) {
    const frames: ParsedGaussianFrame[] = [];
    for (const file of splatFiles) {
      frames.push(parseSplatBuffer(await file.arrayBuffer()));
    }
    const label =
      splatFiles.length === 1 ? `STATIC · ${splatFiles[0].name}` : `STATIC · ${splatFiles.length} SPLAT FRAMES`;
    return { archive: new InMemory4DArchive(frames), label, format: "splat" };
  }

  const plyFiles = list
    .filter((f) => f.name.toLowerCase().endsWith(".ply"))
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
  const frames: ParsedGaussianFrame[] = [];
  for (const file of plyFiles) {
    frames.push(parsePlyBuffer(await file.arrayBuffer()));
  }
  const label = plyFiles.length === 1 ? `STATIC · ${plyFiles[0].name}` : `STATIC · ${plyFiles.length} PLY FRAMES`;
  return { archive: new InMemory4DArchive(frames), label, format: "ply" };
}
