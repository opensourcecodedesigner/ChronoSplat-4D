import * as THREE from "three";
import type { DecodedSplatFrame, TrackedObjectMemory } from "../net/StreamClient.ts";
import type { RenderMode } from "../ui/TelemetryHUD.ts";

const MAX_TRAJECTORY_ANCHORS = 2048;
const MAX_TRAJECTORY_STEPS = 32;
const SAMPLES_PER_TRAIL = 24;
const MAX_LINE_VERTICES = MAX_TRAJECTORY_ANCHORS * SAMPLES_PER_TRAIL * 2;
const MIN_DISPLACEMENT = 0.035;

const MAX_GHOST_LAYERS = 6;
const MAX_GHOST_SPLATS = 8192;
const MAX_GHOST_VERTICES = MAX_GHOST_LAYERS * MAX_GHOST_SPLATS;

const MAX_MEMORY_OBJECTS = 4;
const MAX_MEMORY_PATH_PTS = 32;

interface SpatialMemorySlot {
  root: THREE.Group;
  bbox: THREE.LineSegments;
  bboxMat: THREE.LineBasicMaterial;
  sphere: THREE.LineSegments;
  sphereMat: THREE.LineBasicMaterial;
  pathArr: Float32Array;
  pathGeo: THREE.BufferGeometry;
  pathLine: THREE.Line;
  pathLineMat: THREE.LineBasicMaterial;
  pathXray: THREE.Line;
  pathXrayMat: THREE.LineBasicMaterial;
  reacquireActive: boolean;
  baseExtents: [number, number, number];
}

export class TrajectoryOverlay {
  readonly group = new THREE.Group();
  private readonly trailGroup = new THREE.Group();
  private readonly ghostGroup = new THREE.Group();
  private renderMode: RenderMode = "echo";
  private forecastSec = 0.6;
  private lastFrame: DecodedSplatFrame | null = null;

  // Preallocated spline trajectory ribbon buffers
  private readonly linePos = new Float32Array(MAX_LINE_VERTICES * 3);
  private readonly lineCol = new Float32Array(MAX_LINE_VERTICES * 3);
  private readonly lineAlpha = new Float32Array(MAX_LINE_VERTICES);
  private readonly lineGeo = new THREE.BufferGeometry();
  private readonly lines: THREE.LineSegments;
  private readonly tipPos = new Float32Array(MAX_TRAJECTORY_ANCHORS * 3);
  private readonly tipGeo = new THREE.BufferGeometry();
  private readonly tips: THREE.Points;
  private readonly points: THREE.Vector3[] = [];
  private readonly curve = new THREE.CatmullRomCurve3(this.points, false, "centripetal");

  // Preallocated volumetric Gaussian ghost-echo buffers (up to 6 temporal slices)
  private readonly ghostPos = new Float32Array(MAX_GHOST_VERTICES * 3);
  private readonly ghostCol = new Float32Array(MAX_GHOST_VERTICES * 3);
  private readonly ghostEdgeCol = new Float32Array(MAX_GHOST_VERTICES * 3);
  private readonly ghostAlpha = new Float32Array(MAX_GHOST_VERTICES);
  private readonly ghostSize = new Float32Array(MAX_GHOST_VERTICES);
  private readonly ghostEdgeMix = new Float32Array(MAX_GHOST_VERTICES);
  private readonly ghostGeo = new THREE.BufferGeometry();
  private readonly ghostPoints: THREE.Points;
  private readonly memoryGroup = new THREE.Group();
  private readonly memorySlots: SpatialMemorySlot[] = [];

  constructor(scene: THREE.Scene) {
    // 1. Curve trajectory ribbons
    this.lineGeo.setAttribute("position", new THREE.BufferAttribute(this.linePos, 3).setUsage(THREE.DynamicDrawUsage));
    this.lineGeo.setAttribute("color", new THREE.BufferAttribute(this.lineCol, 3).setUsage(THREE.DynamicDrawUsage));
    this.lineGeo.setAttribute("trailAlpha", new THREE.BufferAttribute(this.lineAlpha, 1).setUsage(THREE.DynamicDrawUsage));
    this.lineGeo.setDrawRange(0, 0);
    this.lines = new THREE.LineSegments(
      this.lineGeo,
      new THREE.ShaderMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        vertexShader:
          "attribute float trailAlpha; varying vec3 vColor; varying float vAlpha; " +
          "void main(){ vColor=color; vAlpha=trailAlpha; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }",
        fragmentShader:
          "varying vec3 vColor; varying float vAlpha; " +
          "void main(){ gl_FragColor=vec4(vColor,vAlpha*0.78); }"
      })
    );
    this.lines.frustumCulled = false;

    this.tipGeo.setAttribute("position", new THREE.BufferAttribute(this.tipPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.tipGeo.setDrawRange(0, 0);
    this.tips = new THREE.Points(
      this.tipGeo,
      new THREE.PointsMaterial({
        color: 0x38bdf8,
        size: 0.018,
        transparent: true,
        opacity: 0.42,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );
    this.tips.frustumCulled = false;
    this.trailGroup.add(this.lines, this.tips);

    // 2. Volumetric translucent ghost echoes (active in 4 CHRONO ECHO mode)
    this.ghostGeo.setAttribute("position", new THREE.BufferAttribute(this.ghostPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setAttribute("color", new THREE.BufferAttribute(this.ghostCol, 3).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setAttribute("edgeColor", new THREE.BufferAttribute(this.ghostEdgeCol, 3).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setAttribute("echoAlpha", new THREE.BufferAttribute(this.ghostAlpha, 1).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setAttribute("echoSize", new THREE.BufferAttribute(this.ghostSize, 1).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setAttribute("edgeMix", new THREE.BufferAttribute(this.ghostEdgeMix, 1).setUsage(THREE.DynamicDrawUsage));
    this.ghostGeo.setDrawRange(0, 0);

    this.ghostPoints = new THREE.Points(
      this.ghostGeo,
      new THREE.ShaderMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.NormalBlending,
        depthTest: true,
        depthWrite: false,
        vertexShader: [
          "attribute vec3 edgeColor;",
          "attribute float echoAlpha;",
          "attribute float echoSize;",
          "attribute float edgeMix;",
          "varying vec3 vColor;",
          "varying vec3 vEdgeColor;",
          "varying float vAlpha;",
          "varying float vEdgeMix;",
          "void main() {",
          "  vColor = color;",
          "  vEdgeColor = edgeColor;",
          "  vAlpha = echoAlpha;",
          "  vEdgeMix = edgeMix;",
          "  vec4 mvPos = modelViewMatrix * vec4(position, 1.0);",
          "  float dist = max(0.35, -mvPos.z);",
          "  gl_PointSize = clamp(echoSize * 760.0 / dist, 1.5, 20.0);",
          "  gl_Position = projectionMatrix * mvPos;",
          "}"
        ].join("\n"),
        fragmentShader: [
          "varying vec3 vColor;",
          "varying vec3 vEdgeColor;",
          "varying float vAlpha;",
          "varying float vEdgeMix;",
          "void main() {",
          "  vec2 uv = gl_PointCoord * 2.0 - 1.0;",
          "  float r2 = dot(uv, uv);",
          "  if (r2 > 1.0) discard;",
          "  float gauss = exp(-2.7 * r2);",
          "  float rim = smoothstep(0.16, 0.88, r2);",
          "  vec3 shaded = mix(vColor, vEdgeColor, rim * vEdgeMix);",
          "  float a = vAlpha * gauss;",
          "  if (a < 0.004) discard;",
          "  gl_FragColor = vec4(shaded, a);",
          "}"
        ].join("\n")
      })
    );
    this.ghostPoints.frustumCulled = false;
    this.ghostPoints.renderOrder = 1;
    this.ghostGroup.add(this.ghostPoints);
    this.ghostGroup.visible = true;

    // 3. Persistent 4D Spatial Memory overlay slots (3D wireframe bbox, uncertainty sphere, predicted path)
    const unitBoxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1));
    const unitSphereWire = new THREE.WireframeGeometry(new THREE.SphereGeometry(1, 16, 12));
    for (let i = 0; i < MAX_MEMORY_OBJECTS; i++) {
      const root = new THREE.Group();
      root.visible = false;

      const bboxMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.94, depthTest: false });
      const bbox = new THREE.LineSegments(unitBoxEdges, bboxMat);
      bbox.renderOrder = 4;

      const sphereMat = new THREE.LineBasicMaterial({ color: 0xff2a4b, transparent: true, opacity: 0.36, depthWrite: false, depthTest: false });
      const sphere = new THREE.LineSegments(unitSphereWire, sphereMat);
      sphere.visible = false;
      sphere.renderOrder = 3;

      const pathArr = new Float32Array(MAX_MEMORY_PATH_PTS * 3);
      const pathGeo = new THREE.BufferGeometry();
      pathGeo.setAttribute("position", new THREE.BufferAttribute(pathArr, 3).setUsage(THREE.DynamicDrawUsage));
      pathGeo.setDrawRange(0, 0);

      const pathLineMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92, depthTest: true });
      const pathLine = new THREE.Line(pathGeo, pathLineMat);
      pathLine.frustumCulled = false;
      pathLine.renderOrder = 3;

      const pathXrayMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.42, depthTest: false, depthWrite: false });
      const pathXray = new THREE.Line(pathGeo, pathXrayMat);
      pathXray.frustumCulled = false;
      pathXray.renderOrder = 2;

      root.add(bbox, sphere, pathLine, pathXray);
      this.memoryGroup.add(root);
      this.memorySlots.push({
        root,
        bbox,
        bboxMat,
        sphere,
        sphereMat,
        pathArr,
        pathGeo,
        pathLine,
        pathLineMat,
        pathXray,
        pathXrayMat,
        reacquireActive: false,
        baseExtents: [0.25, 0.25, 0.25]
      });
    }

    this.group.add(this.trailGroup, this.ghostGroup, this.memoryGroup);
    scene.add(this.group);
  }

  setVisible(visible: boolean): void {
    this.trailGroup.visible = visible;
  }

  setRenderMode(mode: RenderMode): void {
    this.renderMode = mode;
    this.ghostGroup.visible = mode === "echo";
  }

  setForecastSec(forecastSec: number): void {
    this.forecastSec = Math.min(1.5, Math.max(0.0, forecastSec));
    if (this.lastFrame) {
      this.updateTrails(this.lastFrame);
    }
  }

  updateSpatialMemory(objects: TrackedObjectMemory[]): void {
    const activeCount = Math.min(objects.length, this.memorySlots.length);
    for (let i = 0; i < this.memorySlots.length; i++) {
      const slot = this.memorySlots[i];
      if (i >= activeCount) {
        slot.root.visible = false;
        slot.reacquireActive = false;
        continue;
      }

      const obj = objects[i];
      slot.root.visible = true;
      const [px, py, pz] = obj.position;
      const [ex, ey, ez] = obj.bbox_extents;
      slot.baseExtents = [ex, ey, ez];
      slot.bbox.position.set(px, py, pz);
      slot.bbox.scale.set(ex, ey, ez);

      const stateColor =
        obj.state === "OCCLUDED" ? 0xff2a4b : obj.state === "RE-ACQUIRED" ? 0x22c55e : 0x38bdf8;
      slot.bboxMat.color.setHex(stateColor);
      slot.pathLineMat.color.setHex(stateColor);
      slot.pathXrayMat.color.setHex(stateColor);
      slot.reacquireActive = obj.state === "RE-ACQUIRED";

      if (obj.state === "OCCLUDED") {
        slot.sphere.visible = true;
        slot.sphere.position.set(px, py, pz);
        slot.sphere.scale.setScalar(Math.max(0.06, obj.uncertainty_radius));
        slot.sphereMat.color.setHex(0xff2a4b);
      } else {
        slot.sphere.visible = false;
      }

      const pred = obj.predicted_path ?? [];
      const ptCount = Math.min(MAX_MEMORY_PATH_PTS, 1 + pred.length);
      slot.pathArr[0] = px;
      slot.pathArr[1] = py;
      slot.pathArr[2] = pz;
      for (let p = 0; p < ptCount - 1; p++) {
        const dst = (p + 1) * 3;
        slot.pathArr[dst] = pred[p][0];
        slot.pathArr[dst + 1] = pred[p][1];
        slot.pathArr[dst + 2] = pred[p][2];
      }
      (slot.pathGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
      slot.pathGeo.setDrawRange(0, ptCount >= 2 ? ptCount : 0);
    }
  }

  tickPulse(nowMs: number): void {
    const pulse = 0.5 + 0.5 * Math.sin(nowMs * 0.015);
    for (const slot of this.memorySlots) {
      if (!slot.root.visible) continue;
      if (slot.reacquireActive) {
        const s = 1.0 + 0.09 * pulse;
        slot.bbox.scale.set(slot.baseExtents[0] * s, slot.baseExtents[1] * s, slot.baseExtents[2] * s);
        slot.bboxMat.opacity = 0.72 + 0.28 * pulse;
      } else {
        slot.bboxMat.opacity = 0.94;
      }
    }
  }

  update(frame: DecodedSplatFrame): void {
    this.lastFrame = frame;
    this.updateTrails(frame);
    if (this.renderMode === "echo") {
      this.updateGhostEchoes(frame);
    } else {
      this.ghostGeo.setDrawRange(0, 0);
    }
  }

  private updateTrails(frame: DecodedSplatFrame): void {
    const m = Math.min(frame.telemetry.numAnchors, MAX_TRAJECTORY_ANCHORS);
    const s = Math.min(frame.telemetry.numFutureSteps, MAX_TRAJECTORY_STEPS);
    const steps = frame.telemetry.numFutureSteps;
    const maxHorizonSec = Math.max(0.1, frame.telemetry.horizonSec || 1.5);
    const frac = Math.min(1.0, Math.max(0.0, this.forecastSec / maxHorizonSec));
    if (m === 0 || s < 1 || frac <= 0.001) {
      this.lineGeo.setDrawRange(0, 0);
      this.tipGeo.setDrawRange(0, 0);
      return;
    }

    const exactSteps = Math.max(0.05, frac * s);
    const fullSteps = Math.floor(exactSteps);
    const rem = exactSteps - fullSteps;
    const { anchorPositions, futurePositions, confidences } = frame;
    let vWrite = 0;
    let tWrite = 0;
    let segmentCount = 0;
    for (let a = 0; a < m; a++) {
      if (confidences[a] < 24) continue;
      const base = a * 3;
      this.points.length = 0;
      const origin = new THREE.Vector3(anchorPositions[base], anchorPositions[base + 1], anchorPositions[base + 2]);
      const fullEndIdx = (a * steps + (s - 1)) * 3;
      const fullDx = futurePositions[fullEndIdx] - origin.x;
      const fullDy = futurePositions[fullEndIdx + 1] - origin.y;
      const fullDz = futurePositions[fullEndIdx + 2] - origin.z;
      if (fullDx * fullDx + fullDy * fullDy + fullDz * fullDz < MIN_DISPLACEMENT * MIN_DISPLACEMENT) continue;

      this.points.push(origin);
      const clampFull = Math.min(s, fullSteps);
      for (let step = 0; step < clampFull; step++) {
        const idx = (a * steps + step) * 3;
        this.points.push(new THREE.Vector3(futurePositions[idx], futurePositions[idx + 1], futurePositions[idx + 2]));
      }
      if (rem > 1e-3 && clampFull < s) {
        const prevPt = this.points[this.points.length - 1];
        const nextIdx = (a * steps + clampFull) * 3;
        this.points.push(
          new THREE.Vector3(
            prevPt.x + (futurePositions[nextIdx] - prevPt.x) * rem,
            prevPt.y + (futurePositions[nextIdx + 1] - prevPt.y) * rem,
            prevPt.z + (futurePositions[nextIdx + 2] - prevPt.z) * rem
          )
        );
      }
      if (this.points.length < 2) continue;
      const end = this.points[this.points.length - 1];
      this.curve.points = this.points;
      const confidence = confidences[a] / 255;
      const hue = a % 2 === 0 ? new THREE.Color(0xff2a4b) : new THREE.Color(0x38bdf8);
      let previous = origin;
      for (let sample = 1; sample <= SAMPLES_PER_TRAIL; sample++) {
        const t = sample / SAMPLES_PER_TRAIL;
        const current = this.curve.getPoint(t);
        const fade = (1 - t) * confidence;
        for (const point of [previous, current]) {
          this.linePos[vWrite] = point.x;
          this.linePos[vWrite + 1] = point.y;
          this.linePos[vWrite + 2] = point.z;
          this.lineCol[vWrite] = hue.r;
          this.lineCol[vWrite + 1] = hue.g;
          this.lineCol[vWrite + 2] = hue.b;
          this.lineAlpha[vWrite / 3] = fade;
          vWrite += 3;
        }
        previous = current;
      }
      this.tipPos[tWrite] = end.x;
      this.tipPos[tWrite + 1] = end.y;
      this.tipPos[tWrite + 2] = end.z;
      tWrite += 3;
      segmentCount += SAMPLES_PER_TRAIL;
    }
    (this.lineGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.lineGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    (this.lineGeo.attributes.trailAlpha as THREE.BufferAttribute).needsUpdate = true;
    this.lineGeo.setDrawRange(0, segmentCount * 2);
    (this.tipGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    this.tipGeo.setDrawRange(0, tWrite / 3);
  }

  private updateGhostEchoes(frame: DecodedSplatFrame): void {
    const gCount = Math.min(frame.telemetry.numGhostOffsets, MAX_GHOST_LAYERS);
    const kCount = Math.min(frame.telemetry.numGhostSplats, MAX_GHOST_SPLATS);

    if (gCount > 0 && kCount > 0) {
      const { ghostOffsetsSec, ghostIndices, ghostPositions, means, scales, rgba } = frame;
      const totalK = frame.telemetry.numGhostSplats;

      let minAbsDt = Infinity;
      let maxAbsDt = 0.0;
      for (let g = 0; g < gCount; g++) {
        const adt = Math.abs(ghostOffsetsSec[g]);
        if (adt < 0.01) continue;
        if (adt < minAbsDt) minAbsDt = adt;
        if (adt > maxAbsDt) maxAbsDt = adt;
      }
      if (!Number.isFinite(minAbsDt)) {
        this.ghostGeo.setDrawRange(0, 0);
        return;
      }
      const dtSpan = Math.max(0.05, maxAbsDt - minAbsDt);

      let outIdx = 0;
      for (let g = 0; g < gCount; g++) {
        const dtSec = ghostOffsetsSec[g];
        const adt = Math.abs(dtSec);
        if (adt < 0.01) continue; // Current frame t is rendered at 100% crisp RGB opacity

        const normDist = Math.min(1.0, Math.max(0.0, (adt - minAbsDt) / dtSpan));
        const layerAlpha = 0.04 + (0.38 - 0.04) * Math.pow(1.0 - normDist, 1.35);
        const isFuture = dtSec > 0.0;

        // Subtle cyan (#38bdf8) on past pose; cyan->crimson (#ff2a4b) holographic edge tint on future pose
        const edgeR = isFuture ? 0.22 + (1.0 - 0.22) * (0.45 + 0.55 * normDist) : 0.22;
        const edgeG = isFuture ? 0.74 - (0.74 - 0.165) * (0.45 + 0.55 * normDist) : 0.74;
        const edgeB = isFuture ? 0.97 - (0.97 - 0.294) * (0.45 + 0.55 * normDist) : 0.97;
        const edgeWeight = isFuture ? 0.55 + 0.25 * normDist : 0.35;

        const gBase = g * totalK;
        for (let k = 0; k < kCount; k++) {
          const src = ghostIndices[k];
          const src3 = src * 3;
          const src4 = src * 4;
          const baseOpa = rgba[src4 + 3] / 255.0;
          if (baseOpa < 0.04) continue;

          const pIdx = (gBase + k) * 3;
          const gx = ghostPositions[pIdx];
          const gy = ghostPositions[pIdx + 1];
          const gz = ghostPositions[pIdx + 2];

          const dx = gx - means[src3];
          const dy = gy - means[src3 + 1];
          const dz = gz - means[src3 + 2];
          const disp = Math.hypot(dx, dy, dz);
          const motionFactor = 0.38 + 0.62 * Math.min(1.0, disp * 8.0);
          const alpha = Math.min(0.38, Math.max(0.04, layerAlpha * motionFactor)) * baseOpa;
          if (alpha < 0.015) continue;

          const out3 = outIdx * 3;
          this.ghostPos[out3] = gx;
          this.ghostPos[out3 + 1] = gy;
          this.ghostPos[out3 + 2] = gz;

          // Keep body color natural RGB tinted softly toward cyan/crimson echo palette
          const r = rgba[src4] / 255.0;
          const gr = rgba[src4 + 1] / 255.0;
          const b = rgba[src4 + 2] / 255.0;
          this.ghostCol[out3] = r * 0.86 + edgeR * 0.14;
          this.ghostCol[out3 + 1] = gr * 0.86 + edgeG * 0.14;
          this.ghostCol[out3 + 2] = b * 0.86 + edgeB * 0.14;

          this.ghostEdgeCol[out3] = edgeR;
          this.ghostEdgeCol[out3 + 1] = edgeG;
          this.ghostEdgeCol[out3 + 2] = edgeB;
          this.ghostAlpha[outIdx] = alpha;
          const avgScale = (scales[src3] + scales[src3 + 1] + scales[src3 + 2]) * 0.3333;
          this.ghostSize[outIdx] = Math.min(0.028, Math.max(0.008, avgScale * 1.45));
          this.ghostEdgeMix[outIdx] = edgeWeight;
          outIdx++;
        }
      }

      this.flushGhostBuffers(outIdx);
      return;
    }

    // Graceful fallback for v1 .c4d files without baked multi-step ghost buffers
    const m = Math.min(frame.telemetry.numAnchors, MAX_GHOST_SPLATS);
    const steps = frame.telemetry.numFutureSteps;
    if (m === 0 || steps < 2) {
      this.ghostGeo.setDrawRange(0, 0);
      return;
    }
    const { futurePositions, confidences } = frame;
    const sampleSteps = 5;
    let outIdx = 0;
    for (let li = 0; li < sampleSteps; li++) {
      const sIdx = Math.min(steps - 1, Math.round(((li + 1) / sampleSteps) * (steps - 1)));
      const normDist = li / Math.max(1, sampleSteps - 1);
      const layerAlpha = 0.04 + (0.38 - 0.04) * Math.pow(1.0 - normDist, 1.35);
      const edgeR = 0.22 + (1.0 - 0.22) * normDist;
      const edgeG = 0.74 - (0.74 - 0.165) * normDist;
      const edgeB = 0.97 - (0.97 - 0.294) * normDist;

      for (let a = 0; a < m && outIdx < MAX_GHOST_VERTICES; a++) {
        if (confidences[a] < 24) continue;
        const pIdx = (a * steps + sIdx) * 3;
        const out3 = outIdx * 3;
        this.ghostPos[out3] = futurePositions[pIdx];
        this.ghostPos[out3 + 1] = futurePositions[pIdx + 1];
        this.ghostPos[out3 + 2] = futurePositions[pIdx + 2];
        this.ghostCol[out3] = edgeR;
        this.ghostCol[out3 + 1] = edgeG;
        this.ghostCol[out3 + 2] = edgeB;
        this.ghostEdgeCol[out3] = edgeR;
        this.ghostEdgeCol[out3 + 1] = edgeG;
        this.ghostEdgeCol[out3 + 2] = edgeB;
        this.ghostAlpha[outIdx] = layerAlpha * (confidences[a] / 255);
        this.ghostSize[outIdx] = 0.018;
        this.ghostEdgeMix[outIdx] = 0.7;
        outIdx++;
      }
    }
    this.flushGhostBuffers(outIdx);
  }

  private flushGhostBuffers(outIdx: number): void {
    (this.ghostGeo.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.ghostGeo.attributes.color as THREE.BufferAttribute).needsUpdate = true;
    (this.ghostGeo.attributes.edgeColor as THREE.BufferAttribute).needsUpdate = true;
    (this.ghostGeo.attributes.echoAlpha as THREE.BufferAttribute).needsUpdate = true;
    (this.ghostGeo.attributes.echoSize as THREE.BufferAttribute).needsUpdate = true;
    (this.ghostGeo.attributes.edgeMix as THREE.BufferAttribute).needsUpdate = true;
    this.ghostGeo.setDrawRange(0, outIdx);
  }
}
