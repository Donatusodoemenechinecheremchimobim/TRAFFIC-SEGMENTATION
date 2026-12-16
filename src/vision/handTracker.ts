import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import {
  HandGesture,
  HandLandmarkPoint,
  TrackedHand,
} from '../types/vision';
import { VideoDrawRect } from './onnxClient';

export const HAND_BONE_CONNECTIONS: Array<[number, number]> = [
  // Palm & Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky & Palm base
  [13, 17],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

let stderrFilterInstalled = false;

function installBenignTfliteInfoFilter(): void {
  if (stderrFilterInstalled) return;
  stderrFilterInstalled = true;

  const originalError = console.error.bind(console);
  console.error = (...args: unknown[]) => {
    const first = typeof args[0] === 'string' ? args[0] : '';
    if (
      first.includes('INFO: Created TensorFlow Lite XNNPACK delegate') ||
      first.startsWith('INFO: Created TensorFlow Lite') ||
      first.includes('GL version:')
    ) {
      return;
    }
    originalError(...args);
  };
}

function dist2D(a: HandLandmarkPoint, b: HandLandmarkPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Scale- and orientation-resilient hand pose & gesture classifier using the
 * 21 articulated MediaPipe landmarks.
 */
function classifyHandPose(pts: HandLandmarkPoint[]): {
  gesture: HandGesture;
  fingersUp: number;
  pinchDistancePx: number;
  isPinching: boolean;
} {
  const wrist = pts[0];
  const palmScale = Math.max(20, dist2D(pts[0], pts[9]));

  const isFingerExtended = (tipIdx: number, pipIdx: number, mcpIdx: number) => {
    const dTip = dist2D(pts[tipIdx], wrist);
    const dPip = dist2D(pts[pipIdx], wrist);
    const dMcp = dist2D(pts[mcpIdx], wrist);
    return dTip > dPip * 1.07 && dTip > dMcp * 1.15;
  };

  const indexUp = isFingerExtended(8, 6, 5);
  const middleUp = isFingerExtended(12, 10, 9);
  const ringUp = isFingerExtended(16, 14, 13);
  const pinkyUp = isFingerExtended(20, 18, 17);

  // Thumb extension: tip noticeably farther from pinky MCP (17) than thumb IP (3)
  const thumbUp = dist2D(pts[4], pts[17]) > dist2D(pts[3], pts[17]) * 1.14;

  const pinchDistancePx = dist2D(pts[4], pts[8]);
  const isPinching = pinchDistancePx < palmScale * 0.34;

  const fingersUp =
    (thumbUp ? 1 : 0) +
    (indexUp ? 1 : 0) +
    (middleUp ? 1 : 0) +
    (ringUp ? 1 : 0) +
    (pinkyUp ? 1 : 0);

  let gesture: HandGesture = 'Hand';
  if (isPinching && !middleUp && !ringUp) {
    gesture = 'Pinch';
  } else if (isPinching && middleUp && ringUp && pinkyUp) {
    gesture = 'Pinch';
  } else if (fingersUp === 0) {
    gesture = 'Closed Fist';
  } else if (thumbUp && !indexUp && !middleUp && !ringUp && !pinkyUp) {
    gesture = 'Thumbs Up';
  } else if (indexUp && !middleUp && !ringUp && !pinkyUp) {
    gesture = 'Pointing';
  } else if (indexUp && middleUp && !ringUp && !pinkyUp) {
    gesture = 'Peace';
  } else if (indexUp && !middleUp && !ringUp && pinkyUp) {
    gesture = 'Rock';
  } else if (fingersUp === 3 && indexUp && middleUp && ringUp) {
    gesture = 'Three';
  } else if (fingersUp === 4 && !thumbUp) {
    gesture = 'Four';
  } else if (fingersUp === 5) {
    gesture = 'Open Palm';
  }

  return { gesture, fingersUp, pinchDistancePx, isPinching };
}

interface RawWorkerResult {
  landmarks: number[][][];
  handedness: Array<{ name: string; score: number }>;
  inferenceMs: number;
}

/**
 * Non-blocking Hand Tracker Client:
 * - Primary mode: dedicated background Classic Web Worker (`/mediapipe/handWorker.js`)
 *   running MediaPipe XNNPACK SIMD CPU on tiny 256px off-thread resized ImageBitmaps.
 *   Never blocks the main UI thread (locked 60 FPS webcam video) and never crashes with
 *   Linux Chrome WebGL2 `delegate_graph_context` errors!
 * - Fallback mode: main-thread CPU landmarker on a 256px offscreen canvas if Workers
 *   or OffscreenCanvas are unavailable.
 */
export class HandTrackerClient {
  private worker: Worker | null = null;
  private fallbackLandmarker: HandLandmarker | null = null;
  private fallbackCanvas: HTMLCanvasElement | null = null;
  private fallbackCtx: CanvasRenderingContext2D | null = null;
  private fallbackLastTs = 0;

  private initialized = false;
  private initPromise: Promise<void> | null = null;
  private busy = false;
  private reqCounter = 0;
  private pendingResolve: ((res: RawWorkerResult) => void) | null = null;
  private pendingReqId = -1;

  private trails: Map<string, [number, number][]> = new Map();
  private prevLandmarks: Map<string, HandLandmarkPoint[]> = new Map();
  private readonly maxTrailPoints = 28;

  public isBusy(): boolean {
    return this.busy || !this.initialized;
  }

  public isReady(): boolean {
    return this.initialized;
  }

  public reset(): void {
    this.trails.clear();
    this.prevLandmarks.clear();
  }

  public async init(maxHands = 2): Promise<void> {
    installBenignTfliteInfoFilter();

    if (this.initialized) {
      await this.setMaxHands(maxHands);
      return;
    }
    if (this.initPromise) {
      await this.initPromise;
      await this.setMaxHands(maxHands);
      return;
    }

    this.initPromise = (async () => {
      // Try dedicated background Classic Web Worker first (0ms main-thread lag!)
      if (typeof Worker !== 'undefined' && typeof OffscreenCanvas !== 'undefined') {
        try {
          await this.initWorker(maxHands);
          this.initialized = true;
          return;
        } catch {
          this.terminateWorker();
        }
      }

      // Clean fallback: main-thread XNNPACK CPU with 256px downscaling
      const fileset = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      this.fallbackLandmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: '/mediapipe/models/hand_landmarker.task',
          delegate: 'CPU',
        },
        runningMode: 'VIDEO',
        numHands: maxHands,
        minHandDetectionConfidence: 0.48,
        minHandPresenceConfidence: 0.48,
        minTrackingConfidence: 0.48,
      });
      this.initialized = true;
    })();

    try {
      await this.initPromise;
    } catch (err) {
      this.initPromise = null;
      throw err;
    }
  }

  private initWorker(maxHands: number): Promise<void> {
    return new Promise((resolve, reject) => {
      const worker = new Worker('/mediapipe/handWorker.js');
      let settled = false;

      const timeoutId = window.setTimeout(() => {
        if (!settled) {
          settled = true;
          reject(new Error('Hand worker initialization timed out'));
        }
      }, 15000);

      worker.onmessage = (e: MessageEvent) => {
        const msg = e.data;
        if (!msg || !msg.type) return;

        if (msg.type === 'ready' && !settled) {
          settled = true;
          window.clearTimeout(timeoutId);
          this.worker = worker;
          resolve();
          return;
        }

        if (msg.type === 'error' && !settled) {
          settled = true;
          window.clearTimeout(timeoutId);
          reject(new Error(msg.message || 'Hand worker failed to initialize'));
          return;
        }

        if (msg.type === 'result' && msg.id === this.pendingReqId) {
          const cb = this.pendingResolve;
          this.pendingResolve = null;
          this.pendingReqId = -1;
          this.busy = false;
          if (cb) {
            cb({
              landmarks: msg.landmarks || [],
              handedness: msg.handedness || [],
              inferenceMs: msg.inferenceMs || 0,
            });
          }
        }
      };

      worker.onerror = (err) => {
        if (!settled) {
          settled = true;
          window.clearTimeout(timeoutId);
          reject(new Error(err.message || 'Hand worker crashed'));
        } else {
          this.busy = false;
          if (this.pendingResolve) {
            const cb = this.pendingResolve;
            this.pendingResolve = null;
            cb({ landmarks: [], handedness: [], inferenceMs: 0 });
          }
        }
      };

      worker.postMessage({ type: 'init', maxHands });
    });
  }

  public async setMaxHands(maxHands: number): Promise<void> {
    if (this.worker) {
      this.worker.postMessage({ type: 'setMaxHands', maxHands });
    } else if (this.fallbackLandmarker) {
      await this.fallbackLandmarker.setOptions({ numHands: maxHands });
    }
  }

  public async inferFrame(
    video: HTMLVideoElement,
    drawRect: VideoDrawRect,
    mirror: boolean
  ): Promise<{ hands: TrackedHand[]; inferenceMs: number }> {
    if (!this.initialized || this.busy) {
      return { hands: [], inferenceMs: 0 };
    }

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw <= 0 || vh <= 0) {
      return { hands: [], inferenceMs: 0 };
    }

    // Downscale input to 256px max dimension — MediaPipe's internal palm detector is 192x192
    // and hand landmark CNN is 224x224, so 256px preserves full accuracy while cutting CPU work ~15x!
    const scale = Math.min(1, 256 / Math.max(vw, vh));
    const tw = Math.max(64, Math.round(vw * scale));
    const th = Math.max(64, Math.round(vh * scale));

    this.busy = true;

    try {
      let raw: RawWorkerResult;

      if (this.worker) {
        const bitmap = await createImageBitmap(video, {
          resizeWidth: tw,
          resizeHeight: th,
          resizeQuality: 'low',
        });

        raw = await new Promise<RawWorkerResult>((resolve) => {
          const id = ++this.reqCounter;
          this.pendingReqId = id;
          this.pendingResolve = resolve;
          this.worker!.postMessage({ type: 'infer', id, bitmap }, [bitmap]);
        });
      } else if (this.fallbackLandmarker) {
        raw = this.runFallbackCpu(video, tw, th);
        this.busy = false;
      } else {
        this.busy = false;
        return { hands: [], inferenceMs: 0 };
      }

      const hands = this.postProcess(raw, drawRect, mirror);
      return { hands, inferenceMs: raw.inferenceMs };
    } catch {
      this.busy = false;
      return { hands: [], inferenceMs: 0 };
    }
  }

  private runFallbackCpu(
    video: HTMLVideoElement,
    tw: number,
    th: number
  ): RawWorkerResult {
    if (!this.fallbackCanvas) {
      this.fallbackCanvas = document.createElement('canvas');
      this.fallbackCtx = this.fallbackCanvas.getContext('2d', {
        alpha: false,
        willReadFrequently: true,
      });
    }
    if (this.fallbackCanvas.width !== tw || this.fallbackCanvas.height !== th) {
      this.fallbackCanvas.width = tw;
      this.fallbackCanvas.height = th;
    }
    this.fallbackCtx!.imageSmoothingEnabled = false;
    this.fallbackCtx!.drawImage(video, 0, 0, tw, th);

    const t0 = performance.now();
    const ts = Math.max(this.fallbackLastTs + 1, Math.round(t0));
    this.fallbackLastTs = ts;

    const res = this.fallbackLandmarker!.detectForVideo(this.fallbackCanvas, ts);
    const inferenceMs = performance.now() - t0;

    return {
      landmarks: (res.landmarks || []).map((hand) =>
        hand.map((p) => [p.x, p.y, p.z])
      ),
      handedness: (res.handedness || []).map((cats) => {
        const top = cats?.[0];
        return {
          name: top?.categoryName || 'Right',
          score: top?.score ?? 0.9,
        };
      }),
      inferenceMs,
    };
  }

  private postProcess(
    raw: RawWorkerResult,
    drawRect: VideoDrawRect,
    mirror: boolean
  ): TrackedHand[] {
    const activeKeys = new Set<string>();
    const hands: TrackedHand[] = [];

    for (let i = 0; i < raw.landmarks.length; i++) {
      const rawLms = raw.landmarks[i];
      if (!rawLms || rawLms.length < 21) continue;

      const rawHanded = raw.handedness[i];
      const rawName = (rawHanded?.name || 'Right') as 'Left' | 'Right';
      const handedness: 'Left' | 'Right' = mirror
        ? rawName === 'Left'
          ? 'Right'
          : 'Left'
        : rawName;
      const score = rawHanded?.score ?? 0.9;

      const handKey = `${handedness}-${i}`;
      activeKeys.add(handKey);

      const rawMapped: HandLandmarkPoint[] = rawLms.map((lm) => {
        const nx = mirror ? 1 - lm[0] : lm[0];
        return {
          x: drawRect.dx + nx * drawRect.dw,
          y: drawRect.dy + lm[1] * drawRect.dh,
          z: lm[2],
        };
      });

      // Velocity-adaptive EMA smoothing: jitter-free when still, instant snap when waving
      const prev = this.prevLandmarks.get(handKey);
      let landmarks: HandLandmarkPoint[];
      if (prev && prev.length === rawMapped.length) {
        let totalMove = 0;
        for (let j = 0; j < rawMapped.length; j++) {
          totalMove += Math.hypot(
            rawMapped[j].x - prev[j].x,
            rawMapped[j].y - prev[j].y
          );
        }
        const avgMove = totalMove / rawMapped.length;
        const alpha = Math.min(0.9, Math.max(0.45, 0.45 + (avgMove - 3) * 0.035));
        landmarks = rawMapped.map((pt, j) => ({
          x: prev[j].x + (pt.x - prev[j].x) * alpha,
          y: prev[j].y + (pt.y - prev[j].y) * alpha,
          z: prev[j].z + (pt.z - prev[j].z) * alpha,
        }));
      } else {
        landmarks = rawMapped;
      }
      this.prevLandmarks.set(handKey, landmarks);

      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (let j = 0; j < landmarks.length; j++) {
        const pt = landmarks[j];
        if (pt.x < minX) minX = pt.x;
        if (pt.y < minY) minY = pt.y;
        if (pt.x > maxX) maxX = pt.x;
        if (pt.y > maxY) maxY = pt.y;
      }

      const pad = 14;
      const bx = Math.max(drawRect.dx, minX - pad);
      const by = Math.max(drawRect.dy, minY - pad);
      const bw = Math.min(drawRect.dx + drawRect.dw - bx, maxX - minX + pad * 2);
      const bh = Math.min(drawRect.dy + drawRect.dh - by, maxY - minY + pad * 2);

      const pose = classifyHandPose(landmarks);

      let trail = this.trails.get(handKey);
      if (!trail) {
        trail = [];
        this.trails.set(handKey, trail);
      }
      const indexTip = landmarks[8];
      trail.push([indexTip.x, indexTip.y]);
      if (trail.length > this.maxTrailPoints) {
        trail.shift();
      }

      hands.push({
        handIndex: i + 1,
        handedness,
        score,
        landmarks,
        bbox: [bx, by, Math.max(10, bw), Math.max(10, bh)],
        gesture: pose.gesture,
        fingersUp: pose.fingersUp,
        pinchDistancePx: pose.pinchDistancePx,
        isPinching: pose.isPinching,
        indexTipTrail: [...trail],
      });
    }

    for (const key of Array.from(this.trails.keys())) {
      if (!activeKeys.has(key)) {
        this.trails.delete(key);
        this.prevLandmarks.delete(key);
      }
    }

    return hands;
  }

  private terminateWorker(): void {
    if (this.worker) {
      try {
        this.worker.postMessage({ type: 'dispose' });
        this.worker.terminate();
      } catch {
        // Ignore cleanup errors
      }
      this.worker = null;
    }
  }

  public dispose(): void {
    this.terminateWorker();
    if (this.fallbackLandmarker) {
      try {
        this.fallbackLandmarker.close();
      } catch {
        // Ignore cleanup errors
      }
      this.fallbackLandmarker = null;
    }
    this.initialized = false;
    this.initPromise = null;
    this.busy = false;
    this.pendingResolve = null;
    this.trails.clear();
    this.prevLandmarks.clear();
  }
}
