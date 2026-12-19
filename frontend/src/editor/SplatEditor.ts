import * as THREE from "three";
import type { DecodedSplatFrame, Playable4DArchive } from "../net/StreamClient.ts";

export interface SplatFilterParams {
  minOpacity: number; // 0.00 .. 0.50
  maxScalePct: number; // 50 .. 100
  cropMin: [number, number, number]; // [0..1, 0..1, 0..1]
  cropMax: [number, number, number]; // [0..1, 0..1, 0..1]
  showCropBox: boolean;
}

export interface SplatCleanStats {
  kept: number;
  total: number;
  removedPct: number;
  estimatedMb: number;
}

export class SplatEditor {
  private params: SplatFilterParams = {
    minOpacity: 0.0,
    maxScalePct: 100,
    cropMin: [0, 0, 0],
    cropMax: [1, 1, 1],
    showCropBox: false
  };

  private readonly boundsMin = new THREE.Vector3(-1.5, -1.5, -1.5);
  private readonly boundsMax = new THREE.Vector3(1.5, 1.5, 1.5);
  private hasBounds = false;
  private refNumSplats = 0;
  private scalePercentiles = new Float32Array(101);
  private keepMask = new Uint8Array(0);
  private lastKept = 0;
  private lastTotal = 0;

  private readonly cropBox: THREE.LineSegments;
  private readonly cropMat: THREE.LineBasicMaterial;

  constructor(scene: THREE.Scene) {
    const geom = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
    this.cropMat = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.78,
      depthWrite: false
    });
    this.cropBox = new THREE.LineSegments(geom, this.cropMat);
    this.cropBox.visible = false;
    this.cropBox.frustumCulled = false;
    scene.add(this.cropBox);
  }

  getParams(): SplatFilterParams {
    return {
      minOpacity: this.params.minOpacity,
      maxScalePct: this.params.maxScalePct,
      cropMin: [...this.params.cropMin] as [number, number, number],
      cropMax: [...this.params.cropMax] as [number, number, number],
      showCropBox: this.params.showCropBox
    };
  }

  setParams(next: Partial<SplatFilterParams>): void {
    if (typeof next.minOpacity === "number") {
      this.params.minOpacity = Math.min(0.5, Math.max(0.0, next.minOpacity));
    }
    if (typeof next.maxScalePct === "number") {
      this.params.maxScalePct = Math.min(100, Math.max(50, next.maxScalePct));
    }
    if (next.cropMin) {
      this.params.cropMin = [
        Math.min(0.98, Math.max(0.0, next.cropMin[0])),
        Math.min(0.98, Math.max(0.0, next.cropMin[1])),
        Math.min(0.98, Math.max(0.0, next.cropMin[2]))
      ];
    }
    if (next.cropMax) {
      this.params.cropMax = [
        Math.min(1.0, Math.max(this.params.cropMin[0] + 0.02, next.cropMax[0])),
        Math.min(1.0, Math.max(this.params.cropMin[1] + 0.02, next.cropMax[1])),
        Math.min(1.0, Math.max(this.params.cropMin[2] + 0.02, next.cropMax[2]))
      ];
    }
    if (typeof next.showCropBox === "boolean") {
      this.params.showCropBox = next.showCropBox;
    }
    this.updateCropBoxGeometry();
  }

  resetFilters(): void {
    this.params.minOpacity = 0.0;
    this.params.maxScalePct = 100;
    this.params.cropMin = [0, 0, 0];
    this.params.cropMax = [1, 1, 1];
    this.updateCropBoxGeometry();
  }

  resetSceneReference(): void {
    this.hasBounds = false;
    this.refNumSplats = 0;
  }

  hasActiveFilters(): boolean {
    return (
      this.params.minOpacity > 0.001 ||
      this.params.maxScalePct < 99.9 ||
      this.params.cropMin[0] > 0.001 ||
      this.params.cropMin[1] > 0.001 ||
      this.params.cropMin[2] > 0.001 ||
      this.params.cropMax[0] < 0.999 ||
      this.params.cropMax[1] < 0.999 ||
      this.params.cropMax[2] < 0.999
    );
  }

  ensureReferenceStats(means: Float32Array, scales: Float32Array, numSplats: number): void {
    if (numSplats <= 0) return;
    if (this.hasBounds && this.refNumSplats === numSplats) return;

    let minX = Infinity;
    let minY = Infinity;
    let minZ = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxZ = -Infinity;

    const maxAxes = new Float32Array(numSplats);
    for (let i = 0; i < numSplats; i++) {
      const m3 = i * 3;
      const x = means[m3];
      const y = means[m3 + 1];
      const z = means[m3 + 2];
      if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (z < minZ) minZ = z;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
        if (z > maxZ) maxZ = z;
      }
      const sx = scales[m3];
      const sy = scales[m3 + 1];
      const sz = scales[m3 + 2];
      const m = sx > sy ? (sx > sz ? sx : sz) : sy > sz ? sy : sz;
      maxAxes[i] = Number.isFinite(m) ? m : 0;
    }

    if (!Number.isFinite(minX)) {
      minX = -1;
      minY = -1;
      minZ = -1;
      maxX = 1;
      maxY = 1;
      maxZ = 1;
    }

    // Small padding prevents zero-span bounds on planar scenes
    const padX = Math.max(0.01, (maxX - minX) * 0.01);
    const padY = Math.max(0.01, (maxY - minY) * 0.01);
    const padZ = Math.max(0.01, (maxZ - minZ) * 0.01);
    this.boundsMin.set(minX - padX, minY - padY, minZ - padZ);
    this.boundsMax.set(maxX + padX, maxY + padY, maxZ + padZ);

    maxAxes.sort();
    for (let p = 0; p <= 100; p++) {
      const idx = Math.min(numSplats - 1, Math.floor((p / 100) * (numSplats - 1)));
      this.scalePercentiles[p] = maxAxes[idx];
    }

    this.hasBounds = true;
    this.refNumSplats = numSplats;
    this.updateCropBoxGeometry();
  }

  evaluateMask(
    means: Float32Array,
    scales: Float32Array,
    rgba: Uint8Array,
    numSplats: number,
    archive?: Playable4DArchive | null,
    numAnchorsHint = 0,
    numFutureStepsHint = 0,
    numGhostOffsetsHint = 0,
    numGhostSplatsHint = 0
  ): { mask: Uint8Array; stats: SplatCleanStats } {
    this.ensureReferenceStats(means, scales, numSplats);

    if (this.keepMask.length < numSplats) {
      this.keepMask = new Uint8Array(numSplats);
    }
    const mask = this.keepMask;
    let kept = 0;

    if (!this.hasActiveFilters()) {
      mask.fill(1, 0, numSplats);
      kept = numSplats;
    } else {
      const minOpaU8 = Math.round(this.params.minOpacity * 255);
      const pIdx = Math.min(100, Math.max(0, Math.round(this.params.maxScalePct)));
      const scaleLimit = this.params.maxScalePct >= 99.9 ? Number.POSITIVE_INFINITY : this.scalePercentiles[pIdx];

      const spanX = this.boundsMax.x - this.boundsMin.x;
      const spanY = this.boundsMax.y - this.boundsMin.y;
      const spanZ = this.boundsMax.z - this.boundsMin.z;

      const xLo = this.boundsMin.x + this.params.cropMin[0] * spanX;
      const xHi = this.boundsMin.x + this.params.cropMax[0] * spanX;
      const yLo = this.boundsMin.y + this.params.cropMin[1] * spanY;
      const yHi = this.boundsMin.y + this.params.cropMax[1] * spanY;
      const zLo = this.boundsMin.z + this.params.cropMin[2] * spanZ;
      const zHi = this.boundsMin.z + this.params.cropMax[2] * spanZ;

      for (let i = 0; i < numSplats; i++) {
        const m3 = i * 3;
        const a = rgba[i * 4 + 3];
        if (a < minOpaU8) {
          mask[i] = 0;
          continue;
        }
        const sx = scales[m3];
        const sy = scales[m3 + 1];
        const sz = scales[m3 + 2];
        const maxS = sx > sy ? (sx > sz ? sx : sz) : sy > sz ? sy : sz;
        if (maxS > scaleLimit) {
          mask[i] = 0;
          continue;
        }
        const x = means[m3];
        const y = means[m3 + 1];
        const z = means[m3 + 2];
        if (x < xLo || x > xHi || y < yLo || y > yHi || z < zLo || z > zHi) {
          mask[i] = 0;
          continue;
        }
        mask[i] = 1;
        kept++;
      }
    }

    this.lastKept = kept;
    this.lastTotal = numSplats;

    const numFrames = archive ? archive.numFrames : 1;
    const numSteps = archive ? archive.numFutureSteps : numFutureStepsHint;
    const gCount = archive ? archive.numGhostOffsets : numGhostOffsetsHint;
    const kCount = archive ? archive.numGhostSplats : numGhostSplatsHint;
    const keepRatio = numSplats > 0 ? kept / numSplats : 1;
    const estAnchors = Math.round(numAnchorsHint * keepRatio);
    const estGhosts = Math.round(kCount * keepRatio);
    const estBytes =
      24 +
      8 +
      gCount * 4 +
      estGhosts * 4 +
      kept * 4 +
      numFrames * (8 + kept * 20 + estAnchors * (4 + numSteps * 6) + gCount * estGhosts * 6);

    return {
      mask,
      stats: {
        kept,
        total: numSplats,
        removedPct: numSplats > 0 ? ((numSplats - kept) / numSplats) * 100.0 : 0.0,
        estimatedMb: estBytes / (1024.0 * 1024.0)
      }
    };
  }

  evaluateFrame(frame: DecodedSplatFrame, archive?: Playable4DArchive | null): { mask: Uint8Array; stats: SplatCleanStats } {
    return this.evaluateMask(
      frame.means,
      frame.scales,
      frame.rgba,
      frame.telemetry.numSplats,
      archive,
      frame.telemetry.numAnchors,
      frame.telemetry.numFutureSteps,
      frame.telemetry.numGhostOffsets,
      frame.telemetry.numGhostSplats
    );
  }

  getLastStats(): SplatCleanStats {
    return {
      kept: this.lastKept,
      total: this.lastTotal,
      removedPct: this.lastTotal > 0 ? ((this.lastTotal - this.lastKept) / this.lastTotal) * 100.0 : 0.0,
      estimatedMb: 0
    };
  }

  private updateCropBoxGeometry(): void {
    this.cropBox.visible = this.params.showCropBox && this.hasBounds;
    if (!this.hasBounds) return;

    const spanX = this.boundsMax.x - this.boundsMin.x;
    const spanY = this.boundsMax.y - this.boundsMin.y;
    const spanZ = this.boundsMax.z - this.boundsMin.z;

    const xLo = this.boundsMin.x + this.params.cropMin[0] * spanX;
    const xHi = this.boundsMin.x + this.params.cropMax[0] * spanX;
    const yLo = this.boundsMin.y + this.params.cropMin[1] * spanY;
    const yHi = this.boundsMin.y + this.params.cropMax[1] * spanY;
    const zLo = this.boundsMin.z + this.params.cropMin[2] * spanZ;
    const zHi = this.boundsMin.z + this.params.cropMax[2] * spanZ;

    this.cropBox.position.set(0.5 * (xLo + xHi), 0.5 * (yLo + yHi), 0.5 * (zLo + zHi));
    this.cropBox.scale.set(
      Math.max(1e-3, xHi - xLo),
      Math.max(1e-3, yHi - yLo),
      Math.max(1e-3, zHi - zLo)
    );
  }

  dispose(): void {
    this.cropBox.geometry.dispose();
    this.cropMat.dispose();
  }
}
