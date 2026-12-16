/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm';
import { COCO_CLASS_IDS, VehicleClass } from '../types/vision';

// Exact verified tensor shapes from our locally bundled open-source ONNX models:
// 1. yolo11n-seg.onnx:
//      input  "images"  [1, 3, 480, 640] float32 RGB (0..1, letterboxed with 114 gray)
//      output "output0" [1, 116, 6300]   float32 (4 box + 80 classes + 32 mask coeffs)
//      output "output1" [1, 32, 120, 160] float32 (32 prototype masks at 1/4 scale)
// 2. lp_yolov9t_384.onnx (ankandrew/open-image-models):
//      input  "images"  [1, 3, 384, 384] float32 RGB (0..1, letterboxed with 114 gray)
//      output "output0" [N, 7]           float32 [batch, x1, y1, x2, y2, class_id, score]
// 3. plate_ocr_global.onnx (ankandrew/fast-plate-ocr cct_s_relu_v1_global):
//      input  "input"      [1, 64, 128, 3] uint8 RGB (0..255)
//      output "Identity:0" [1, 9, 37]      float32 (9 slots x 37 alphabet logits/probs)

const SEG_W = 640;
const SEG_H = 480;
const PROTO_W = 160;
const PROTO_H = 120;
const NUM_PROTOS = 32;
const LP_SIZE = 512;
const OCR_W = 128;
const OCR_H = 64;
const OCR_ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_';

type SegModelVariant = 'yolo11n-seg' | 'yolo11s-seg';

const COCO_ID_TO_VEHICLE: Record<number, VehicleClass> = {
  [COCO_CLASS_IDS.person]: 'person',
  [COCO_CLASS_IDS.car]: 'car',
  [COCO_CLASS_IDS.motorcycle]: 'motorcycle',
  [COCO_CLASS_IDS.bus]: 'bus',
  [COCO_CLASS_IDS.truck]: 'truck',
};

let segSession: ort.InferenceSession | null = null;
let loadedSegVariant: SegModelVariant | null = null;
let lpSession: ort.InferenceSession | null = null;
let ocrSession: ort.InferenceSession | null = null;

// Reusable OffscreenCanvases & typed arrays inside Worker (zero GC churn!)
const segCanvas = new OffscreenCanvas(SEG_W, SEG_H);
const segCtx = segCanvas.getContext('2d', { willReadFrequently: true })!;
const segInputBuf = new Float32Array(3 * SEG_W * SEG_H);

const lpCanvas = new OffscreenCanvas(LP_SIZE, LP_SIZE);
const lpCtx = lpCanvas.getContext('2d', { willReadFrequently: true })!;
const lpInputBuf = new Float32Array(3 * LP_SIZE * LP_SIZE);

const ocrCanvas = new OffscreenCanvas(OCR_W, OCR_H);
const ocrCtx = ocrCanvas.getContext('2d', { willReadFrequently: true })!;
const ocrInputBuf = new Uint8Array(OCR_W * OCR_H * 3);

interface LetterboxInfo {
  ratio: number;
  padX: number;
  padY: number;
}

function fillLetterboxFloat32CHW(
  bitmap: ImageBitmap,
  ctx: OffscreenCanvasRenderingContext2D,
  dstW: number,
  dstH: number,
  outBuf: Float32Array,
  srcCrop?: { x: number; y: number; w: number; h: number }
): LetterboxInfo {
  const sw = srcCrop ? srcCrop.w : bitmap.width;
  const sh = srcCrop ? srcCrop.h : bitmap.height;
  const sx = srcCrop ? srcCrop.x : 0;
  const sy = srcCrop ? srcCrop.y : 0;

  const ratio = Math.min(dstW / Math.max(1, sw), dstH / Math.max(1, sh));
  const newW = Math.round(sw * ratio);
  const newH = Math.round(sh * ratio);
  const padX = Math.floor((dstW - newW) / 2);
  const padY = Math.floor((dstH - newH) / 2);

  // YOLO standard gray (114, 114, 114) padding
  ctx.fillStyle = 'rgb(114, 114, 114)';
  ctx.fillRect(0, 0, dstW, dstH);
  ctx.drawImage(bitmap, sx, sy, sw, sh, padX, padY, newW, newH);

  const rgba = ctx.getImageData(0, 0, dstW, dstH).data;
  const planeSize = dstW * dstH;
  const inv255 = 1 / 255;

  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    outBuf[i] = rgba[p] * inv255;
    outBuf[planeSize + i] = rgba[p + 1] * inv255;
    outBuf[planeSize * 2 + i] = rgba[p + 2] * inv255;
  }

  return { ratio, padX, padY };
}

interface RawYoloCand {
  className: VehicleClass;
  score: number;
  // In 640x480 letterbox pixel space
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  coeffs: Float32Array;
}

function iouXYXY(a: RawYoloCand, b: RawYoloCand): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function nms(cands: RawYoloCand[], iouThresh = 0.45, maxKeep = 28): RawYoloCand[] {
  cands.sort((a, b) => b.score - a.score);
  const kept: RawYoloCand[] = [];
  for (const c of cands) {
    let suppressed = false;
    for (const k of kept) {
      if (iouXYXY(c, k) > iouThresh) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(c);
      if (kept.length >= maxKeep) break;
    }
  }
  return kept;
}

/**
 * Exact Ultralytics YOLO11 prototype mask decoding:
 *   prob(x, y) = sigmoid( sum_{k=0..31}( coeff[k] * proto[k, y, x] ) )
 * Computed strictly inside each car's prototype-grid bounding box so every
 * vehicle gets a crisp, pixel-exact silhouette with zero background scatter!
 */
function decodeInstanceMask(
  cand: RawYoloCand,
  protos: Float32Array
): { width: number; height: number; data: Uint8Array } {
  const scaleX = PROTO_W / SEG_W; // 0.25
  const scaleY = PROTO_H / SEG_H; // 0.25

  const px1 = Math.max(0, Math.floor(cand.x1 * scaleX));
  const py1 = Math.max(0, Math.floor(cand.y1 * scaleY));
  const px2 = Math.min(PROTO_W - 1, Math.ceil(cand.x2 * scaleX));
  const py2 = Math.min(PROTO_H - 1, Math.ceil(cand.y2 * scaleY));

  const mw = Math.max(1, px2 - px1 + 1);
  const mh = Math.max(1, py2 - py1 + 1);
  const mask = new Uint8Array(mw * mh);
  const protoPlane = PROTO_W * PROTO_H;
  const coeffs = cand.coeffs;

  for (let y = 0; y < mh; y++) {
    const py = py1 + y;
    const protoRow = py * PROTO_W;
    const outRow = y * mw;
    for (let x = 0; x < mw; x++) {
      const px = px1 + x;
      const pIdx = protoRow + px;
      let sum = 0;
      for (let k = 0; k < NUM_PROTOS; k++) {
        sum += coeffs[k] * protos[k * protoPlane + pIdx];
      }
      // sigmoid(sum) > 0.5  <=>  sum > 0
      mask[outRow + x] = sum > 0 ? 255 : 0;
    }
  }

  return { width: mw, height: mh, data: mask };
}

interface RawPlateBox {
  // In native source bitmap pixels
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  score: number;
  ocrText: string | null;
  ocrConfidence: number;
}

async function runPlateOcrOnCrop(
  bitmap: ImageBitmap,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): Promise<{ text: string | null; confidence: number }> {
  if (!ocrSession) return { text: null, confidence: 0 };

  const pw = x2 - x1;
  const ph = y2 - y1;
  if (pw < 12 || ph < 5) return { text: null, confidence: 0 };

  const padX = pw * 0.08;
  const padY = ph * 0.12;
  const sx = Math.max(0, Math.floor(x1 - padX));
  const sy = Math.max(0, Math.floor(y1 - padY));
  const sw = Math.min(bitmap.width - sx, Math.ceil(pw + padX * 2));
  const sh = Math.min(bitmap.height - sy, Math.ceil(ph + padY * 2));
  if (sw < 10 || sh < 5) return { text: null, confidence: 0 };

  ocrCtx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, OCR_W, OCR_H);
  const rgba = ocrCtx.getImageData(0, 0, OCR_W, OCR_H).data;
  for (let i = 0, j = 0; i < OCR_W * OCR_H; i++, j += 3) {
    const p = i * 4;
    ocrInputBuf[j] = rgba[p];
    ocrInputBuf[j + 1] = rgba[p + 1];
    ocrInputBuf[j + 2] = rgba[p + 2];
  }

  const inputTensor = new ort.Tensor('uint8', ocrInputBuf, [1, OCR_H, OCR_W, 3]);
  const results = await ocrSession.run({ [ocrSession.inputNames[0]]: inputTensor });
  const out = results[ocrSession.outputNames[0]].data as Float32Array;

  const numSlots = 9;
  const vocabSize = OCR_ALPHABET.length; // 37
  let chars = '';
  let confSum = 0;
  let charCount = 0;

  for (let slot = 0; slot < numSlots; slot++) {
    const offset = slot * vocabSize;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let c = 0; c < vocabSize; c++) {
      const v = out[offset + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    const ch = OCR_ALPHABET[bestIdx];
    if (ch && ch !== '_') {
      chars += ch;
      // Convert probability or softmax-normalized value
      confSum += Math.min(1, Math.max(0, bestVal));
      charCount += 1;
    }
  }

  const avgConf = charCount > 0 ? confSum / charCount : 0;
  if (chars.length >= 3 && avgConf >= 0.4) {
    return { text: chars, confidence: avgConf };
  }
  return { text: null, confidence: avgConf };
}

async function detectPlatesOnRegion(
  bitmap: ImageBitmap,
  minScore: number,
  srcCrop?: { x: number; y: number; w: number; h: number }
): Promise<Array<{ x1: number; y1: number; x2: number; y2: number; score: number }>> {
  if (!lpSession) return [];

  const lb = fillLetterboxFloat32CHW(bitmap, lpCtx, LP_SIZE, LP_SIZE, lpInputBuf, srcCrop);
  const inputTensor = new ort.Tensor('float32', lpInputBuf, [1, 3, LP_SIZE, LP_SIZE]);
  const outputs = await lpSession.run({ [lpSession.inputNames[0]]: inputTensor });
  const outTensor = outputs[lpSession.outputNames[0]];
  const data = outTensor.data as Float32Array;
  const dims = outTensor.dims;

  const numRows = dims.length === 2 ? dims[0] : Math.floor(data.length / 7);
  const offsetX = srcCrop ? srcCrop.x : 0;
  const offsetY = srcCrop ? srcCrop.y : 0;
  const plates: Array<{ x1: number; y1: number; x2: number; y2: number; score: number }> = [];

  for (let r = 0; r < numRows; r++) {
    const base = r * 7;
    const score = data[base + 6];
    if (score < minScore) continue;

    const x1 = Math.max(0, offsetX + (data[base + 1] - lb.padX) / lb.ratio);
    const y1 = Math.max(0, offsetY + (data[base + 2] - lb.padY) / lb.ratio);
    const x2 = Math.min(bitmap.width, offsetX + (data[base + 3] - lb.padX) / lb.ratio);
    const y2 = Math.min(bitmap.height, offsetY + (data[base + 4] - lb.padY) / lb.ratio);

    if (x2 - x1 >= 10 && y2 - y1 >= 5) {
      plates.push({ x1, y1, x2, y2, score });
    }
  }

  return plates;
}

async function fetchModelBytes(urls: string[]): Promise<Uint8Array> {
  const buffers = await Promise.all(
    urls.map(async (url) => {
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} while loading ${url}`);
      }
      return new Uint8Array(await res.arrayBuffer());
    })
  );

  if (buffers.length === 1) {
    return buffers[0];
  }

  let totalLength = 0;
  for (const b of buffers) {
    totalLength += b.byteLength;
  }
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const b of buffers) {
    merged.set(b, offset);
    offset += b.byteLength;
  }
  return merged;
}

async function initModels(segVariant: SegModelVariant = 'yolo11s-seg'): Promise<void> {
  // Use the bundled Emscripten JS loader inside onnxruntime-web/wasm and only
  // point wasmPaths.wasm to the binary in /public/ort/ (avoids Vite /public .mjs import error).
  ort.env.wasm.wasmPaths = {
    wasm: '/ort/ort-wasm-simd-threaded.wasm',
  };
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;

  const opts: ort.InferenceSession.SessionOptions = {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  };

  if (!segSession || loadedSegVariant !== segVariant) {
    if (segSession) {
      try {
        await segSession.release();
      } catch {
        // Ignore release errors
      }
      segSession = null;
    }
    const label =
      segVariant === 'yolo11s-seg'
        ? 'Loading YOLO11s-seg (high-accuracy vehicle masks)...'
        : 'Loading YOLO11n-seg (fast vehicle masks)...';
    self.postMessage({ type: 'progress', message: label });

    const segUrls =
      segVariant === 'yolo11s-seg'
        ? ['/models/yolo11s-seg.onnx.part0', '/models/yolo11s-seg.onnx.part1']
        : ['/models/yolo11n-seg.onnx'];
    const segBytes = await fetchModelBytes(segUrls);
    segSession = await ort.InferenceSession.create(segBytes, opts);
    loadedSegVariant = segVariant;
  }

  if (!lpSession) {
    self.postMessage({
      type: 'progress',
      message: 'Loading YOLOv9-T 512px (high-res license plate detector)...',
    });
    const lpBytes = await fetchModelBytes(['/models/lp_yolov9t_512.onnx']);
    lpSession = await ort.InferenceSession.create(lpBytes, opts);
  }

  if (!ocrSession) {
    self.postMessage({
      type: 'progress',
      message: 'Loading Fast-Plate-OCR (plate text reader)...',
    });
    const ocrBytes = await fetchModelBytes(['/models/plate_ocr_global.onnx']);
    ocrSession = await ort.InferenceSession.create(ocrBytes, opts);
  }
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;

  if (msg.type === 'init') {
    try {
      const segVariant: SegModelVariant =
        msg.segVariant === 'yolo11n-seg' ? 'yolo11n-seg' : 'yolo11s-seg';
      await initModels(segVariant);
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({
        type: 'error',
        error: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'infer') {
    const bitmap: ImageBitmap = msg.bitmap;
    const enabledClasses: VehicleClass[] = msg.enabledClasses;
    const minConfidence: number = msg.minConfidence;
    const needMasks: boolean = msg.needMasks;
    const enablePlates: boolean = msg.enablePlates;
    const frameId: number = msg.frameId;

    const t0 = performance.now();

    try {
      if (!segSession) {
        await initModels('yolo11s-seg');
      }

      // 1. Run YOLO11n-seg on full frame (letterboxed to 640x480)
      const lb = fillLetterboxFloat32CHW(bitmap, segCtx, SEG_W, SEG_H, segInputBuf);
      const segTensor = new ort.Tensor('float32', segInputBuf, [1, 3, SEG_H, SEG_W]);
      const segOut = await segSession!.run({ [segSession!.inputNames[0]]: segTensor });

      const detData = segOut[segSession!.outputNames[0]].data as Float32Array;
      const detDims = segOut[segSession!.outputNames[0]].dims; // [1, 116, 6300]
      const protoData = segOut[segSession!.outputNames[1]].data as Float32Array;

      const numAnchors = detDims[2]; // 6300
      const enabledIds = enabledClasses.map((c) => COCO_CLASS_IDS[c]);
      const rawCands: RawYoloCand[] = [];

      for (let a = 0; a < numAnchors; a++) {
        let bestScore = 0;
        let bestClsId = -1;
        for (let idx = 0; idx < enabledIds.length; idx++) {
          const cid = enabledIds[idx];
          const score = detData[(4 + cid) * numAnchors + a];
          if (score > bestScore) {
            bestScore = score;
            bestClsId = cid;
          }
        }
        if (bestScore < minConfidence || bestClsId === -1) continue;

        const cx = detData[0 * numAnchors + a];
        const cy = detData[1 * numAnchors + a];
        const bw = detData[2 * numAnchors + a];
        const bh = detData[3 * numAnchors + a];

        const x1 = Math.max(0, cx - bw * 0.5);
        const y1 = Math.max(0, cy - bh * 0.5);
        const x2 = Math.min(SEG_W, cx + bw * 0.5);
        const y2 = Math.min(SEG_H, cy + bh * 0.5);
        if (x2 - x1 < 8 || y2 - y1 < 8) continue;

        const coeffs = new Float32Array(NUM_PROTOS);
        for (let k = 0; k < NUM_PROTOS; k++) {
          coeffs[k] = detData[(84 + k) * numAnchors + a];
        }

        rawCands.push({
          className: COCO_ID_TO_VEHICLE[bestClsId],
          score: bestScore,
          x1,
          y1,
          x2,
          y2,
          coeffs,
        });
      }

      const kept = nms(rawCands, 0.45, 24);

      // Map YOLO detections back to native bitmap coordinates + decode pixel-exact masks
      const detections = kept.map((cand) => {
        const bx1 = Math.max(0, (cand.x1 - lb.padX) / lb.ratio);
        const by1 = Math.max(0, (cand.y1 - lb.padY) / lb.ratio);
        const bx2 = Math.min(bitmap.width, (cand.x2 - lb.padX) / lb.ratio);
        const by2 = Math.min(bitmap.height, (cand.y2 - lb.padY) / lb.ratio);

        return {
          className: cand.className,
          confidence: cand.score,
          nativeBbox: [bx1, by1, Math.max(1, bx2 - bx1), Math.max(1, by2 - by1)] as [
            number,
            number,
            number,
            number,
          ],
          mask: needMasks ? decodeInstanceMask(cand, protoData) : undefined,
        };
      });

      // 2. Run YOLOv9-T License Plate Detector + Fast-Plate-OCR
      const detectedPlates: RawPlateBox[] = [];
      if (enablePlates && lpSession) {
        // Full-frame plate scan catches all prominent plates in one pass
        const rawPlates = await detectPlatesOnRegion(bitmap, 0.25);

        // If full-frame missed plates on large close-up vehicles, do targeted crop pass on top 2 largest vehicles
        const largeVehicles = detections
          .filter((d) => d.className !== 'person' && d.nativeBbox[2] > bitmap.width * 0.14)
          .sort((a, b) => b.nativeBbox[2] * b.nativeBbox[3] - a.nativeBbox[2] * a.nativeBbox[3])
          .slice(0, 2);

        for (const veh of largeVehicles) {
          const [vx, vy, vw, vh] = veh.nativeBbox;
          const alreadyHasPlate = rawPlates.some((p) => {
            const pcx = (p.x1 + p.x2) * 0.5;
            const pcy = (p.y1 + p.y2) * 0.5;
            return pcx >= vx && pcx <= vx + vw && pcy >= vy && pcy <= vy + vh;
          });
          if (!alreadyHasPlate) {
            const cropPlates = await detectPlatesOnRegion(bitmap, 0.28, {
              x: Math.floor(vx),
              y: Math.floor(vy),
              w: Math.ceil(vw),
              h: Math.ceil(vh),
            });
            rawPlates.push(...cropPlates);
          }
        }

        // Run Fast-Plate-OCR (~5ms each) on up to 6 detected plates per frame
        for (const p of rawPlates.slice(0, 6)) {
          const ocr = await runPlateOcrOnCrop(bitmap, p.x1, p.y1, p.x2, p.y2);
          detectedPlates.push({
            ...p,
            ocrText: ocr.text,
            ocrConfidence: ocr.confidence,
          });
        }
      }

      const inferenceMs = performance.now() - t0;

      const transferables: Transferable[] = [bitmap];
      for (const d of detections) {
        if (d.mask) {
          transferables.push(d.mask.data.buffer);
        }
      }

      self.postMessage(
        {
          type: 'result',
          frameId,
          bitmap,
          detections,
          plates: detectedPlates,
          inferenceMs,
        },
        transferables
      );
    } catch (err) {
      bitmap.close();
      self.postMessage({
        type: 'frameError',
        frameId,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
