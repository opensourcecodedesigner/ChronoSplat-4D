import * as THREE from "three";
import type { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface CameraKeyframe {
  id: number;
  cameraPos: THREE.Vector3;
  cameraTarget: THREE.Vector3;
  sceneTime: number;
  durationSec: number;
}

export interface DirectorPlaybackCallbacks {
  onSceneTime: (tNorm: number) => void;
  onProgress?: (u: number, elapsedSec: number, totalSec: number) => void;
  onComplete: (recorded: boolean, aborted: boolean) => void;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Manages camera + 4D timestamp keyframes, centripetal Catmull-Rom spline interpolation,
 * and smoothstep preview / single-pass WebM path rendering.
 */
export class CameraDirector {
  private keyframes: CameraKeyframe[] = [];
  private nextId = 1;

  private active = false;
  private recording = false;
  private startMs = 0;
  private totalDurationSec = 2.0;
  private posCurve: THREE.CatmullRomCurve3 | null = null;
  private targetCurve: THREE.CatmullRomCurve3 | null = null;
  private callbacks: DirectorPlaybackCallbacks | null = null;

  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpTarget = new THREE.Vector3();

  getKeyframes(): readonly CameraKeyframe[] {
    return this.keyframes;
  }

  getKeyframe(id: number): CameraKeyframe | undefined {
    return this.keyframes.find((k) => k.id === id);
  }

  addKeyframe(
    cameraPos: THREE.Vector3,
    cameraTarget: THREE.Vector3,
    sceneTime: number,
    durationSec = 2.0
  ): CameraKeyframe {
    const kf: CameraKeyframe = {
      id: this.nextId++,
      cameraPos: cameraPos.clone(),
      cameraTarget: cameraTarget.clone(),
      sceneTime: clamp(sceneTime, 0.0, 1.0),
      durationSec: Math.max(0.4, durationSec)
    };
    this.keyframes.push(kf);
    return kf;
  }

  deleteKeyframe(id: number): void {
    this.keyframes = this.keyframes.filter((k) => k.id !== id);
  }

  clear(): void {
    if (this.active) {
      this.stop();
    }
    this.keyframes = [];
  }

  isPlaying(): boolean {
    return this.active;
  }

  isRecordingPath(): boolean {
    return this.active && this.recording;
  }

  startPlayback(recording: boolean, callbacks: DirectorPlaybackCallbacks): number {
    if (this.keyframes.length < 2) {
      throw new Error("Capture at least 2 keyframes before playing or rendering a path.");
    }
    if (this.active) {
      this.stop();
    }

    // Deduplicate adjacent identical control points slightly so centripetal Catmull-Rom never divides by zero
    const posPts: THREE.Vector3[] = [];
    const targetPts: THREE.Vector3[] = [];
    for (let i = 0; i < this.keyframes.length; i++) {
      const p = this.keyframes[i].cameraPos.clone();
      if (posPts.length > 0 && p.distanceToSquared(posPts[posPts.length - 1]) < 1e-8) {
        p.x += 1e-4;
      }
      posPts.push(p);

      const tg = this.keyframes[i].cameraTarget.clone();
      if (targetPts.length > 0 && tg.distanceToSquared(targetPts[targetPts.length - 1]) < 1e-8) {
        tg.y += 1e-4;
      }
      targetPts.push(tg);
    }

    this.posCurve = new THREE.CatmullRomCurve3(posPts, false, "centripetal");
    this.targetCurve = new THREE.CatmullRomCurve3(targetPts, false, "centripetal");

    let total = 0;
    for (let i = 0; i < this.keyframes.length - 1; i++) {
      total += this.keyframes[i].durationSec;
    }
    this.totalDurationSec = Math.max(0.8, total);
    this.callbacks = callbacks;
    this.recording = recording;
    this.startMs = performance.now();
    this.active = true;

    // Immediately sync sceneTime to KF0 on start
    callbacks.onSceneTime(this.keyframes[0].sceneTime);
    return this.totalDurationSec;
  }

  stop(): void {
    if (!this.active) return;
    const wasRecording = this.recording;
    const cb = this.callbacks;
    this.active = false;
    this.recording = false;
    this.posCurve = null;
    this.targetCurve = null;
    this.callbacks = null;
    cb?.onComplete(wasRecording, true);
  }

  tick(nowMs: number, camera: THREE.PerspectiveCamera, controls: OrbitControls): void {
    if (!this.active || !this.posCurve || !this.targetCurve || this.keyframes.length < 2) {
      return;
    }

    const elapsedSec = Math.max(0, (nowMs - this.startMs) / 1000.0);
    const u = clamp(elapsedSec / this.totalDurationSec, 0.0, 1.0);
    // Smoothstep ease-in / ease-out across the full camera trajectory
    const e = u * u * (3.0 - 2.0 * u);

    this.posCurve.getPoint(e, this.tmpPos);
    this.targetCurve.getPoint(e, this.tmpTarget);

    camera.up.set(0, 1, 0);
    camera.position.copy(this.tmpPos);
    controls.target.copy(this.tmpTarget);
    camera.lookAt(this.tmpTarget);

    const segCount = this.keyframes.length - 1;
    const segFloat = e * segCount;
    const segIdx = Math.min(segCount - 1, Math.floor(segFloat));
    const segAlpha = segFloat - segIdx;
    const t0 = this.keyframes[segIdx].sceneTime;
    const t1 = this.keyframes[segIdx + 1].sceneTime;
    const sceneT = t0 + (t1 - t0) * segAlpha;

    this.callbacks?.onSceneTime(sceneT);
    this.callbacks?.onProgress?.(u, elapsedSec, this.totalDurationSec);

    if (u >= 1.0) {
      const wasRecording = this.recording;
      const cb = this.callbacks;
      this.active = false;
      this.recording = false;
      this.posCurve = null;
      this.targetCurve = null;
      this.callbacks = null;
      cb?.onComplete(wasRecording, false);
    }
  }
}
