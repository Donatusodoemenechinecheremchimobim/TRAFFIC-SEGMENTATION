import { PlateCaptureRecord } from '../types/vision';
import { VideoDrawRect } from './onnxClient';

let plateCropCanvas: HTMLCanvasElement | null = null;

function getPlateCropCanvas(): HTMLCanvasElement {
  if (!plateCropCanvas) {
    plateCropCanvas = document.createElement('canvas');
    plateCropCanvas.width = 264;
    plateCropCanvas.height = 88;
  }
  return plateCropCanvas;
}

/**
 * Crops a crisp high-resolution zoomed license plate JPEG directly from the
 * exact full-resolution ImageBitmap or canvas frame that YOLOv9-T detected it on,
 * guaranteeing the plate is centered and never lags behind moving cars.
 */
export function capturePlateCropDataUrl(
  sourceMedia: ImageBitmap | HTMLCanvasElement,
  drawRect: VideoDrawRect,
  plateBbox: [number, number, number, number]
): string | null {
  const srcW = sourceMedia.width;
  const srcH = sourceMedia.height;
  if (srcW <= 0 || srcH <= 0) return null;

  const [px, py, pw, ph] = plateBbox;
  if (pw < 4 || ph < 3) return null;

  const padX = pw * 0.14;
  const padY = ph * 0.22;

  const toSrcX = srcW / Math.max(1, drawRect.dw);
  const toSrcY = srcH / Math.max(1, drawRect.dh);

  const sx = Math.max(0, Math.floor((px - padX - drawRect.dx) * toSrcX));
  const sy = Math.max(0, Math.floor((py - padY - drawRect.dy) * toSrcY));
  const sw = Math.min(srcW - sx, Math.max(12, Math.ceil((pw + padX * 2) * toSrcX)));
  const sh = Math.min(srcH - sy, Math.max(8, Math.ceil((ph + padY * 2) * toSrcY)));
  if (sw < 8 || sh < 5) return null;

  const crop = getPlateCropCanvas();
  const cctx = crop.getContext('2d');
  if (!cctx) return null;

  cctx.fillStyle = '#090D16';
  cctx.fillRect(0, 0, crop.width, crop.height);
  cctx.imageSmoothingEnabled = true;
  cctx.imageSmoothingQuality = 'high';

  // Preserve plate aspect ratio inside 264x88 thumbnail without distortion
  const ratio = Math.min(crop.width / sw, crop.height / sh);
  const dw = Math.round(sw * ratio);
  const dh = Math.round(sh * ratio);
  const dx = Math.floor((crop.width - dw) / 2);
  const dy = Math.floor((crop.height - dh) / 2);

  cctx.filter = 'contrast(1.12) brightness(1.03)';
  cctx.drawImage(sourceMedia, sx, sy, sw, sh, dx, dy, dw, dh);
  cctx.filter = 'none';

  return crop.toDataURL('image/jpeg', 0.93);
}

export function exportPlateCapturesCsv(records: PlateCaptureRecord[]): string {
  const header =
    'track_id,class,vehicle_confidence,plate_text,plate_confidence,timestamp';
  const rows = records.map((r) =>
    [
      r.trackId,
      r.className,
      r.vehicleConfidence.toFixed(2),
      r.plateText ?? '',
      r.plateConfidence.toFixed(2),
      r.capturedLabel,
    ].join(',')
  );
  return [header, ...rows].join('\n');
}
