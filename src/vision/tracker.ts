import { Detection, TrackedObject } from '../types/vision';

interface InternalTrack {
  id: number;
  detection: Detection;
  centroid: [number, number];
  velocity: [number, number];
  trail: [number, number][];
  missedFrames: number;
  ageFrames: number;
  speedPxPerSec: number;
}

function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const interX1 = Math.max(a[0], b[0]);
  const interY1 = Math.max(a[1], b[1]);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;

  const unionArea = a[2] * a[3] + b[2] * b[3] - interArea;
  if (unionArea <= 0) return 0;
  return interArea / unionArea;
}

function bboxCentroid(b: [number, number, number, number]): [number, number] {
  return [b[0] + b[2] * 0.5, b[1] + b[3] * 0.5];
}

/**
 * Lightweight IoU + predicted-centroid Multi-Object Tracker (SORT-style).
 * Matches detections across frames so each vehicle keeps a persistent Track ID
 * and locked segmentation color as it traverses the camera viewport.
 */
export class MultiObjectTracker {
  private tracks: Map<number, InternalTrack> = new Map();
  private nextId = 1;
  private maxMissedFrames = 14;
  private maxTrailLength = 28;

  public reset(): void {
    this.tracks.clear();
    this.nextId = 1;
  }

  public getTotalUniqueIds(): number {
    return this.nextId - 1;
  }

  public update(detections: Detection[], dtSeconds: number): TrackedObject[] {
    const safeDt = Math.max(dtSeconds, 1 / 120);
    const activeTrackIds = Array.from(this.tracks.keys());
    const matchedTrackIds = new Set<number>();
    const matchedDetIndices = new Set<number>();

    // Build candidate match pairs combining IoU and motion-predicted centroid proximity
    const candidates: Array<{ trackId: number; detIdx: number; score: number }> = [];

    for (const trackId of activeTrackIds) {
      const track = this.tracks.get(trackId)!;
      const predictedBbox: [number, number, number, number] = [
        track.detection.bbox[0] + track.velocity[0] * safeDt,
        track.detection.bbox[1] + track.velocity[1] * safeDt,
        track.detection.bbox[2],
        track.detection.bbox[3],
      ];
      const predCentroid = bboxCentroid(predictedBbox);
      const diag = Math.hypot(track.detection.bbox[2], track.detection.bbox[3]) || 60;

      for (let detIdx = 0; detIdx < detections.length; detIdx++) {
        const det = detections[detIdx];
        const iou = computeIoU(predictedBbox, det.bbox);
        const detCentroid = bboxCentroid(det.bbox);
        const dist = Math.hypot(
          detCentroid[0] - predCentroid[0],
          detCentroid[1] - predCentroid[1]
        );
        const normDist = Math.max(0, 1 - dist / (diag * 1.45));
        const sameClassBonus = det.className === track.detection.className ? 0.18 : 0;
        const score = iou * 0.65 + normDist * 0.35 + sameClassBonus;

        if (iou > 0.12 || dist < diag * 0.85) {
          candidates.push({ trackId, detIdx, score });
        }
      }
    }

    // Greedy optimal assignment by descending match score
    candidates.sort((a, b) => b.score - a.score);
    for (const cand of candidates) {
      if (matchedTrackIds.has(cand.trackId) || matchedDetIndices.has(cand.detIdx)) {
        continue;
      }
      matchedTrackIds.add(cand.trackId);
      matchedDetIndices.add(cand.detIdx);

      const track = this.tracks.get(cand.trackId)!;
      const det = detections[cand.detIdx];
      const newCentroid = bboxCentroid(det.bbox);
      const vx = (newCentroid[0] - track.centroid[0]) / safeDt;
      const vy = (newCentroid[1] - track.centroid[1]) / safeDt;

      // Exponential smoothing for stable velocity
      track.velocity = [
        track.velocity[0] * 0.65 + vx * 0.35,
        track.velocity[1] * 0.65 + vy * 0.35,
      ];
      track.speedPxPerSec = Math.hypot(track.velocity[0], track.velocity[1]);
      track.centroid = newCentroid;
      track.detection = det;
      track.missedFrames = 0;
      track.ageFrames += 1;
      track.trail.push(newCentroid);
      if (track.trail.length > this.maxTrailLength) {
        track.trail.shift();
      }
    }

    // Age unmatched tracks and prune stale ones
    for (const trackId of activeTrackIds) {
      if (!matchedTrackIds.has(trackId)) {
        const track = this.tracks.get(trackId)!;
        track.missedFrames += 1;
        if (track.missedFrames > this.maxMissedFrames) {
          this.tracks.delete(trackId);
        }
      }
    }

    // Spawn new tracks for unmatched detections
    for (let i = 0; i < detections.length; i++) {
      if (matchedDetIndices.has(i)) continue;
      const det = detections[i];
      const centroid = bboxCentroid(det.bbox);
      const id = this.nextId++;
      this.tracks.set(id, {
        id,
        detection: det,
        centroid,
        velocity: [0, 0],
        trail: [centroid],
        missedFrames: 0,
        ageFrames: 1,
        speedPxPerSec: 0,
      });
    }

    // Collect currently visible objects sorted left-to-right so Stage 04's
    // per-frame index naturally demonstrates color-swapping when cars enter/exit
    const visible: InternalTrack[] = [];
    for (const track of this.tracks.values()) {
      if (track.missedFrames === 0) {
        visible.push(track);
      }
    }
    visible.sort((a, b) => a.detection.bbox[0] - b.detection.bbox[0]);

    return visible.map((track, idx) => ({
      ...track.detection,
      id: track.id,
      frameIndex: idx + 1,
      centroid: track.centroid,
      trail: track.trail,
      speedPxPerSec: track.speedPxPerSec,
      ageFrames: track.ageFrames,
    }));
  }
}
