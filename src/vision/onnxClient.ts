import { Detection, InstanceMask, PlateCandidate, VehicleClass } from '../types/vision';

export interface VideoDrawRect {
  dx: number;
  dy: number;
  dw: number;
  dh: number;
}

export function computeContainedRect(
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): VideoDrawRect {
  if (srcW <= 0 || srcH <= 0) {
    return { dx: 0, dy: 0, dw: dstW, dh: dstH };
  }
  const srcRatio = srcW / srcH;
  const dstRatio = dstW / dstH;
  if (srcRatio > dstRatio) {
    const dw = dstW;
    const dh = dstW / srcRatio;
    return { dx: 0, dy: (dstH - dh) / 2, dw, dh };
  }
  const dh = dstH;
  const dw = dstH * srcRatio;
  return { dx: (dstW - dw) / 2, dy: 0, dw, dh };
}

export interface WorkerFrameResult {
  frameId: number;
  bitmap: ImageBitmap;
  detections: Detection[];
  standalonePlates: PlateCandidate[];
  inferenceMs: number;
}

interface RawWorkerDetection {
  className: VehicleClass;
  confidence: number;
  nativeBbox: [number, number, number, number];
  mask?: InstanceMask;
}

interface RawWorkerPlate {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  ocrText: string | null;
  ocrConfidence: number;
}

/**
 * Clean async client for the dedicated YOLO11-seg + YOLOv9-Plate + Fast-Plate-OCR Web Worker.
 * Runs 100% off the main thread so Chrome NEVER freezes, and transfers exact ImageBitmaps
 * back so rendered masks are pixel-locked to their exact video frame.
 */
export type SegModelVariant = 'yolo11n-seg' | 'yolo11s-seg';

export class OnnxVisionClient {
  private worker: Worker;
  private readyPromise: Promise<void> | null = null;
  private isReady = false;
  private activeVariant: SegModelVariant | null = null;
  private onProgress?: (msg: string) => void;
  private pendingFrameResolve: ((res: WorkerFrameResult) => void) | null = null;
  private pendingFrameReject: ((err: Error) => void) | null = null;
  private pendingDrawRect: VideoDrawRect = { dx: 0, dy: 0, dw: 960, dh: 540 };
  private nextFrameId = 1;

  constructor(onProgress?: (msg: string) => void) {
    this.onProgress = onProgress;
    this.worker = new Worker(new URL('./onnxWorker.ts', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (event: MessageEvent) => {
      const msg = event.data;

      if (msg.type === 'progress') {
        this.onProgress?.(msg.message);
      } else if (msg.type === 'result') {
        const resolve = this.pendingFrameResolve;
        this.pendingFrameResolve = null;
        this.pendingFrameReject = null;

        const bitmap: ImageBitmap = msg.bitmap;
        if (!resolve) {
          bitmap.close();
          return;
        }

        const drawRect = this.pendingDrawRect;
        const scaleX = drawRect.dw / Math.max(1, bitmap.width);
        const scaleY = drawRect.dh / Math.max(1, bitmap.height);

        const rawPlates: RawWorkerPlate[] = msg.plates || [];
        const mappedPlates: PlateCandidate[] = rawPlates.map((p) => {
          const px = drawRect.dx + p.x1 * scaleX;
          const py = drawRect.dy + p.y1 * scaleY;
          const pw = Math.max(4, (p.x2 - p.x1) * scaleX);
          const ph = Math.max(4, (p.y2 - p.y1) * scaleY);
          return {
            bbox: [px, py, pw, ph],
            score: p.score,
            sharpness: pw * ph * p.score,
            ocrText: p.ocrText,
            ocrConfidence: p.ocrConfidence,
          };
        });

        const assignedPlateIndices = new Set<number>();

        const rawDets: RawWorkerDetection[] = msg.detections || [];
        const detections: Detection[] = rawDets.map((d) => {
          const bx = drawRect.dx + d.nativeBbox[0] * scaleX;
          const by = drawRect.dy + d.nativeBbox[1] * scaleY;
          const bw = d.nativeBbox[2] * scaleX;
          const bh = d.nativeBbox[3] * scaleY;

          // Attach the highest-confidence YOLOv9 license plate whose center lies inside this vehicle
          let matchedPlate: PlateCandidate | undefined;
          if (d.className !== 'person') {
            let bestIdx = -1;
            let bestScore = -1;
            for (let i = 0; i < mappedPlates.length; i++) {
              if (assignedPlateIndices.has(i)) continue;
              const p = mappedPlates[i];
              const pcx = p.bbox[0] + p.bbox[2] * 0.5;
              const pcy = p.bbox[1] + p.bbox[3] * 0.5;
              const inside =
                pcx >= bx - bw * 0.06 &&
                pcx <= bx + bw * 1.06 &&
                pcy >= by - bh * 0.06 &&
                pcy <= by + bh * 1.06;
              if (inside && p.score > bestScore) {
                bestScore = p.score;
                bestIdx = i;
              }
            }
            if (bestIdx !== -1) {
              assignedPlateIndices.add(bestIdx);
              matchedPlate = mappedPlates[bestIdx];
            }
          }

          return {
            className: d.className,
            confidence: d.confidence,
            bbox: [bx, by, bw, bh],
            polygon: [
              [bx, by],
              [bx + bw, by],
              [bx + bw, by + bh],
              [bx, by + bh],
            ],
            mask: d.mask,
            plate: matchedPlate,
          };
        });

        const standalonePlates = mappedPlates.filter(
          (_, i) => !assignedPlateIndices.has(i)
        );

        resolve({
          frameId: msg.frameId,
          bitmap,
          detections,
          standalonePlates,
          inferenceMs: msg.inferenceMs,
        });
      } else if (msg.type === 'frameError') {
        const reject = this.pendingFrameReject;
        this.pendingFrameResolve = null;
        this.pendingFrameReject = null;
        reject?.(new Error(msg.error || 'ONNX inference failed'));
      }
    };
  }

  public init(segVariant: SegModelVariant = 'yolo11s-seg'): Promise<void> {
    if (this.isReady && this.activeVariant === segVariant) {
      return Promise.resolve();
    }
    if (this.readyPromise && this.activeVariant === segVariant) {
      return this.readyPromise;
    }

    this.isReady = false;
    this.activeVariant = segVariant;
    this.readyPromise = new Promise<void>((resolve, reject) => {
      const handleInit = (event: MessageEvent) => {
        const msg = event.data;
        if (msg.type === 'ready') {
          this.isReady = true;
          this.worker.removeEventListener('message', handleInit);
          resolve();
        } else if (msg.type === 'error') {
          this.worker.removeEventListener('message', handleInit);
          this.readyPromise = null;
          this.activeVariant = null;
          reject(new Error(msg.error || 'Failed to load ONNX models'));
        }
      };
      this.worker.addEventListener('message', handleInit);
      this.worker.postMessage({ type: 'init', segVariant });
    });

    return this.readyPromise;
  }

  public isBusy(): boolean {
    return this.pendingFrameResolve !== null;
  }

  public async inferFrame(
    video: HTMLVideoElement,
    drawRect: VideoDrawRect,
    enabledClasses: VehicleClass[],
    minConfidence: number,
    needMasks: boolean,
    enablePlates: boolean
  ): Promise<WorkerFrameResult> {
    const bitmap = await createImageBitmap(video);
    const frameId = this.nextFrameId++;
    this.pendingDrawRect = { ...drawRect };

    return new Promise<WorkerFrameResult>((resolve, reject) => {
      this.pendingFrameResolve = resolve;
      this.pendingFrameReject = reject;
      this.worker.postMessage(
        {
          type: 'infer',
          frameId,
          bitmap,
          enabledClasses,
          minConfidence,
          needMasks,
          enablePlates,
        },
        [bitmap]
      );
    });
  }

  public dispose(): void {
    this.pendingFrameResolve = null;
    this.pendingFrameReject = null;
    this.worker.terminate();
  }
}
