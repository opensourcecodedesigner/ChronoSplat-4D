declare module "@mkkellogg/gaussian-splats-3d" {
  import * as THREE from "three";

  export const SceneRevealMode: {
    readonly Default: 0;
    readonly Gradual: 1;
    readonly Instant: 2;
  };

  export class SplatBuffer {
    bufferData: ArrayBuffer;
    sceneCenter: THREE.Vector3;
    constructor(bufferData: ArrayBuffer, secLoadedCountsToMax?: boolean);
    getSplatCount(): number;
    static CompressionLevels: {
      0: {
        BytesPerCenter: number;
        BytesPerScale: number;
        BytesPerRotation: number;
        BytesPerColor: number;
        ScaleOffsetBytes: number;
        RotationffsetBytes: number;
        ColorOffsetBytes: number;
        SphericalHarmonicsDegrees: {
          0: { BytesPerSplat: number };
        };
      };
    };
    static preallocateUncompressed(
      splatCount: number,
      sphericalHarmonicsDegrees: number
    ): {
      splatBuffer: SplatBuffer;
      splatBufferDataOffsetBytes: number;
    };
  }

  export interface SplatTextureDescriptor {
    texture: THREE.DataTexture;
    data: ArrayBufferView;
    size: THREE.Vector2;
  }

  export interface SplatMesh {
    scenes: Array<{ splatBuffer: SplatBuffer; minimumAlpha: number }>;
    splatDataTextures: {
      centerColors?: SplatTextureDescriptor;
      covariances?: SplatTextureDescriptor;
      baseData: {
        centers: Float32Array;
        scales?: Float32Array;
        rotations?: Float32Array;
        covariances?: Float32Array;
        colors: Uint8Array;
      };
    };
    getSplatCount(includeSinceLastBuild?: boolean): number;
    updateBaseDataFromSplatBuffers(fromSplat: number, toSplat: number): void;
    updateDataTexturesFromBaseData(fromSplat: number, toSplat: number): void;
    updateGPUCentersBufferForDistancesComputation(
      isUpdate: boolean,
      centers: Int32Array | Float32Array,
      offsetSplats: number
    ): void;
    refreshGPUBuffersForDistancesComputation(
      centers: Int32Array | Float32Array,
      sceneIndexes: Uint32Array,
      sinceLastBuildOnly?: boolean
    ): void;
  }

  export interface DropInViewerOptions {
    dynamicScene?: boolean;
    sharedMemoryForWorkers?: boolean;
    gpuAcceleratedSort?: boolean;
    integerBasedSort?: boolean;
    halfPrecisionCovariancesOnGPU?: boolean;
    antialiased?: boolean;
    focalAdjustment?: number;
    logLevel?: number;
    sphericalHarmonicsDegree?: number;
    freeIntermediateSplatData?: boolean;
    optimizeSplatData?: boolean;
    sceneRevealMode?: number;
  }

  export class DropInViewer extends THREE.Group {
    splatMesh: SplatMesh | null;
    viewer: {
      initialized: boolean;
      sortRunning: boolean;
      sortWorker: Worker | null;
      splatMesh: SplatMesh | null;
      addSplatBuffers(
        splatBuffers: SplatBuffer[],
        splatBufferOptions?: Array<{ splatAlphaRemovalThreshold?: number }>,
        finalBuild?: boolean,
        showLoadingUI?: boolean,
        showLoadingUIForSplatTreeBuild?: boolean,
        replaceExisting?: boolean,
        enableRenderBeforeFirstSort?: boolean
      ): Promise<void>;
      forceRenderNextFrame(): void;
      update(renderer: THREE.WebGLRenderer, camera: THREE.Camera): void;
      dispose(): Promise<void>;
    };
    constructor(options?: DropInViewerOptions);
    dispose(): Promise<void>;
  }
}
