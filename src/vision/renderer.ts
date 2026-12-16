import {
  InstanceMask,
  PipelineConfig,
  PlateCandidate,
  TrackedHand,
  TrackedObject,
} from '../types/vision';
import { HAND_BONE_CONNECTIONS } from './handTracker';
import { CLASS_COLORS, getInstanceColor, rgbaString, RgbColor } from './palette';

let maskScratchCanvas: HTMLCanvasElement | null = null;

function getMaskScratch(w: number, h: number): HTMLCanvasElement {
  if (!maskScratchCanvas) {
    maskScratchCanvas = document.createElement('canvas');
  }
  if (maskScratchCanvas.width !== w || maskScratchCanvas.height !== h) {
    maskScratchCanvas.width = w;
    maskScratchCanvas.height = h;
  }
  return maskScratchCanvas;
}

function drawPolygonPath(
  ctx: CanvasRenderingContext2D,
  poly: [number, number][]
): void {
  if (poly.length < 3) return;
  ctx.beginPath();
  ctx.moveTo(poly[0][0], poly[0][1]);
  for (let i = 1; i < poly.length; i++) {
    ctx.lineTo(poly[i][0], poly[i][1]);
  }
  ctx.closePath();
}

function drawLabelTag(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  bgHex: string
): void {
  ctx.font = '600 11px "JetBrains Mono", monospace';
  const metrics = ctx.measureText(text);
  const padX = 6;
  const tagW = metrics.width + padX * 2;
  const tagH = 20;
  const safeY = Math.max(4, y - tagH - 4);
  const safeX = Math.max(4, Math.min(ctx.canvas.width - tagW - 4, x));

  ctx.fillStyle = bgHex;
  ctx.beginPath();
  ctx.roundRect(safeX, safeY, tagW, tagH, 4);
  ctx.fill();

  ctx.fillStyle = '#090D16';
  ctx.fillText(text, safeX + padX, safeY + 14);
}

function drawPlateReticle(
  ctx: CanvasRenderingContext2D,
  plate: PlateCandidate,
  consensusText?: string | null
): void {
  const [x, y, w, h] = plate.bbox;
  ctx.save();
  ctx.strokeStyle = '#FBBF24';
  ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);

  ctx.fillStyle = 'rgba(251, 191, 36, 0.16)';
  ctx.fillRect(x, y, w, h);

  const plateTxt = consensusText || plate.ocrText || plate.simulatedText;
  const label = plateTxt
    ? `PLATE · ${plateTxt}`
    : `PLATE ${Math.round(plate.score * 100)}%`;

  ctx.font = '600 10px "JetBrains Mono", monospace';
  const tw = ctx.measureText(label).width + 8;
  const tagX = Math.max(4, Math.min(ctx.canvas.width - tw - 4, x));
  const tagY = Math.min(ctx.canvas.height - 17, y + h + 2);

  ctx.fillStyle = '#FBBF24';
  ctx.beginPath();
  ctx.roundRect(tagX, tagY, tw, 15, 3);
  ctx.fill();

  ctx.fillStyle = '#090D16';
  ctx.fillText(label, tagX + 4, tagY + 11);
  ctx.restore();
}

/**
 * Renders a single YOLO11 decoded instance mask cleanly onto its exact bounding box,
 * computing crisp silhouette contour edges right on the mask grid.
 */
function blitYoloInstanceMask(
  ctx: CanvasRenderingContext2D,
  mask: InstanceMask,
  bbox: [number, number, number, number],
  color: RgbColor,
  fillAlphaFloat: number,
  drawContours: boolean,
  binaryWhiteOnly: boolean
): void {
  const { width: mw, height: mh, data } = mask;
  const scratch = getMaskScratch(mw, mh);
  const sctx = scratch.getContext('2d');
  if (!sctx) return;

  const imgData = sctx.createImageData(mw, mh);
  const out = imgData.data;
  const fillAlpha = binaryWhiteOnly ? 255 : Math.round(fillAlphaFloat * 255);
  const r = binaryWhiteOnly ? 255 : color.r;
  const g = binaryWhiteOnly ? 255 : color.g;
  const b = binaryWhiteOnly ? 255 : color.b;

  for (let y = 0; y < mh; y++) {
    const row = y * mw;
    for (let x = 0; x < mw; x++) {
      if (data[row + x] === 0) continue;

      const isBorder =
        !binaryWhiteOnly &&
        drawContours &&
        (x === 0 ||
          y === 0 ||
          x === mw - 1 ||
          y === mh - 1 ||
          data[row + x - 1] === 0 ||
          data[row + x + 1] === 0 ||
          data[row - mw + x] === 0 ||
          data[row + mw + x] === 0);

      const p = (row + x) * 4;
      out[p] = r;
      out[p + 1] = g;
      out[p + 2] = b;
      out[p + 3] = isBorder ? 250 : fillAlpha;
    }
  }

  sctx.putImageData(imgData, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(scratch, bbox[0], bbox[1], bbox[2], bbox[3]);
  ctx.restore();
}

/**
 * Unified 5-stage computer vision overlay renderer supporting:
 *  - Exact YOLO11n-seg 32-prototype per-instance masks (Upload Video / Webcam)
 *  - Exact vector polygons (Street Simulation)
 *  - YOLOv9-T neural license plate target reticles & Fast-Plate-OCR labels
 */
export function renderVisionOverlay(
  ctx: CanvasRenderingContext2D,
  objects: TrackedObject[],
  config: PipelineConfig,
  plateTextByTrackId?: Map<number, string | null>,
  standalonePlates?: PlateCandidate[]
): void {
  const { width, height } = ctx.canvas;

  if (config.stage === 1) {
    return;
  }

  // Sort back-to-front by bottom y2 so closer foreground vehicles layer cleanly on top
  const depthSorted = [...objects].sort(
    (a, b) => a.bbox[1] + a.bbox[3] - (b.bbox[1] + b.bbox[3])
  );

  // Stage 02: Object Detection — bounding boxes + class labels + YOLOv9 plate locks
  if (config.stage === 2) {
    for (const obj of depthSorted) {
      const [x, y, w, h] = obj.bbox;
      const color = CLASS_COLORS[obj.className];

      ctx.fillStyle = rgbaString(color, 0.08);
      ctx.fillRect(x, y, w, h);

      ctx.strokeStyle = color.hex;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      const tick = Math.min(12, w * 0.2, h * 0.2);
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, y + tick);
      ctx.lineTo(x, y);
      ctx.lineTo(x + tick, y);
      ctx.moveTo(x + w - tick, y);
      ctx.lineTo(x + w, y);
      ctx.lineTo(x + w, y + tick);
      ctx.stroke();

      if (config.enablePlateCapture && obj.plate) {
        drawPlateReticle(ctx, obj.plate, plateTextByTrackId?.get(obj.id));
      }

      if (config.showLabels) {
        const label = `${obj.className.toUpperCase()} ${(obj.confidence * 100).toFixed(0)}%`;
        drawLabelTag(ctx, x, y, label, color.hex);
      }
    }

    if (config.enablePlateCapture && standalonePlates) {
      for (const p of standalonePlates) {
        drawPlateReticle(ctx, p);
      }
    }
    return;
  }

  // Stage 03: Binary Segmentation Mask — pure black canvas, crisp white vehicle masks
  if (config.stage === 3) {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);

    for (const obj of depthSorted) {
      if (obj.mask) {
        blitYoloInstanceMask(
          ctx,
          obj.mask,
          obj.bbox,
          CLASS_COLORS[obj.className],
          1,
          false,
          true
        );
      } else {
        ctx.fillStyle = '#FFFFFF';
        drawPolygonPath(ctx, obj.polygon);
        ctx.fill();
      }
    }
    return;
  }

  // Stage 04 & Stage 05: Instance Segmentation / Multi-Object Tracking + Plate Capture
  const isTracked = config.stage === 5;

  for (const obj of depthSorted) {
    const identity = isTracked ? obj.id : obj.frameIndex;
    const color = getInstanceColor(identity);

    // Motion trails in Stage 05
    if (isTracked && config.showTrails && obj.trail.length > 1) {
      ctx.save();
      ctx.strokeStyle = rgbaString(color, 0.85);
      ctx.lineWidth = 2.2;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      obj.trail.forEach(([tx, ty], i) => {
        if (i === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      });
      ctx.stroke();

      const [cx, cy] = obj.centroid;
      ctx.fillStyle = color.hex;
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Pixel-exact YOLO11 instance mask OR simulated vector polygon
    if (obj.mask) {
      blitYoloInstanceMask(
        ctx,
        obj.mask,
        obj.bbox,
        color,
        config.maskOpacity,
        config.showContours,
        false
      );
    } else {
      drawPolygonPath(ctx, obj.polygon);
      ctx.fillStyle = rgbaString(color, config.maskOpacity);
      ctx.fill();

      if (config.showContours) {
        ctx.strokeStyle = color.hex;
        ctx.lineWidth = 2;
        ctx.lineJoin = 'round';
        ctx.stroke();
      }
    }

    // YOLOv9-T License plate target lock box
    if (config.enablePlateCapture && obj.plate) {
      drawPlateReticle(ctx, obj.plate, plateTextByTrackId?.get(obj.id));
    }

    if (config.showLabels) {
      const [x, y] = obj.bbox;
      const plateTag =
        config.enablePlateCapture && plateTextByTrackId?.get(obj.id)
          ? ` · ${plateTextByTrackId.get(obj.id)}`
          : '';
      const label = isTracked
        ? `ID #${obj.id} · ${obj.className.toUpperCase()} ${(obj.confidence * 100).toFixed(0)}%${plateTag}`
        : `${obj.className.toUpperCase()} ${(obj.confidence * 100).toFixed(0)}%`;
      drawLabelTag(ctx, x, y, label, color.hex);
    }
  }

  // Also draw any standalone high-confidence plates (e.g., partial/close-up bumper cars)
  if (config.enablePlateCapture && standalonePlates) {
    for (const p of standalonePlates) {
      drawPlateReticle(ctx, p);
    }
  }
}

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

/**
 * Renders 21-landmark hand tracking across all 5 visual stages:
 *   01 Original Webcam Feed
 *   02 Hand Bounding Boxes & Handedness
 *   03 Isolated White-on-Black 21-Point Skeleton Mask
 *   04 Color-Coded 21-Landmark Skeleton Overlay + Pinch Meter
 *   05 Live Gesture Classification + Index Fingertip Trails
 */
export function renderHandOverlay(
  ctx: CanvasRenderingContext2D,
  hands: TrackedHand[],
  config: PipelineConfig
): void {
  const { width, height } = ctx.canvas;

  if (config.stage === 1) {
    return;
  }

  // Stage 03: Isolated pure white skeleton on pure black canvas
  if (config.stage === 3) {
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, width, height);

    for (const hand of hands) {
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (const [a, b] of HAND_BONE_CONNECTIONS) {
        const pa = hand.landmarks[a];
        const pb = hand.landmarks[b];
        if (!pa || !pb) continue;
        ctx.moveTo(pa.x, pa.y);
        ctx.lineTo(pb.x, pb.y);
      }
      ctx.stroke();

      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      for (let i = 0; i < hand.landmarks.length; i++) {
        const pt = hand.landmarks[i];
        const r = FINGERTIP_INDICES.has(i) ? 5.5 : 3.5;
        ctx.moveTo(pt.x + r, pt.y);
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      }
      ctx.fill();
    }
    return;
  }

  for (const hand of hands) {
    const color =
      hand.handedness === 'Right'
        ? getInstanceColor(2) // Sky
        : getInstanceColor(1); // Teal
    const [bx, by, bw, bh] = hand.bbox;

    // Stage 02: Bounding box + handedness
    if (config.stage === 2) {
      ctx.fillStyle = rgbaString(color, 0.08);
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = color.hex;
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);

      const tick = Math.min(14, bw * 0.2, bh * 0.2);
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, by + tick);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + tick, by);
      ctx.moveTo(bx + bw - tick, by);
      ctx.lineTo(bx + bw, by);
      ctx.lineTo(bx + bw, by + tick);
      ctx.stroke();

      if (config.showLabels) {
        drawLabelTag(
          ctx,
          bx,
          by,
          `${hand.handedness.toUpperCase()} HAND ${(hand.score * 100).toFixed(0)}%`,
          color.hex
        );
      }
      continue;
    }

    // Stage 05: Index fingertip motion trail
    if (config.stage === 5 && config.showTrails && hand.indexTipTrail.length > 1) {
      ctx.save();
      for (let i = 1; i < hand.indexTipTrail.length; i++) {
        const prev = hand.indexTipTrail[i - 1];
        const curr = hand.indexTipTrail[i];
        const frac = i / hand.indexTipTrail.length;
        ctx.strokeStyle = rgbaString(color, frac * 0.9);
        ctx.lineWidth = 1.5 + frac * 3.5;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(prev[0], prev[1]);
        ctx.lineTo(curr[0], curr[1]);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Subtle palm polygon fill when contours/mask opacity > 0
    const palmIndices = [0, 1, 5, 9, 13, 17];
    ctx.beginPath();
    palmIndices.forEach((idx, i) => {
      const p = hand.landmarks[idx];
      if (!p) return;
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    ctx.fillStyle = rgbaString(color, Math.min(0.28, config.maskOpacity * 0.6));
    ctx.fill();

    // Articulated bone skeleton (batched into a single path flush)
    ctx.save();
    ctx.strokeStyle = color.hex;
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of HAND_BONE_CONNECTIONS) {
      const pa = hand.landmarks[a];
      const pb = hand.landmarks[b];
      if (!pa || !pb) continue;
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();
    ctx.restore();

    // Live thumb-to-index pinch line & midpoint indicator
    const thumbTip = hand.landmarks[4];
    const indexTip = hand.landmarks[8];
    if (thumbTip && indexTip) {
      ctx.save();
      ctx.strokeStyle = hand.isPinching ? '#FBBF24' : 'rgba(248, 250, 252, 0.45)';
      ctx.lineWidth = hand.isPinching ? 3 : 1.5;
      ctx.setLineDash(hand.isPinching ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(thumbTip.x, thumbTip.y);
      ctx.lineTo(indexTip.x, indexTip.y);
      ctx.stroke();
      ctx.setLineDash([]);
      if (hand.isPinching) {
        const mx = (thumbTip.x + indexTip.x) * 0.5;
        const my = (thumbTip.y + indexTip.y) * 0.5;
        ctx.fillStyle = '#FBBF24';
        ctx.beginPath();
        ctx.arc(mx, my, 6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // 21 Joint landmark circles
    for (let i = 0; i < hand.landmarks.length; i++) {
      const pt = hand.landmarks[i];
      const isTip = FINGERTIP_INDICES.has(i);
      const r = isTip ? 5.5 : i === 0 ? 6 : 3.5;

      ctx.fillStyle = isTip ? '#F8FAFC' : color.hex;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = '#090D16';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      if (config.showLandmarkIndices) {
        ctx.font = '600 9px "JetBrains Mono", monospace';
        ctx.fillStyle = '#F8FAFC';
        ctx.fillText(String(i), pt.x + 7, pt.y + 3);
      }
    }

    if (config.showLabels) {
      const label =
        config.stage === 5
          ? `${hand.handedness.toUpperCase()} · ${hand.gesture.toUpperCase()} (${hand.fingersUp})`
          : `${hand.handedness.toUpperCase()} HAND · 21 PTS`;
      drawLabelTag(ctx, bx, by, label, hand.isPinching ? '#FBBF24' : color.hex);
    }
  }
}
