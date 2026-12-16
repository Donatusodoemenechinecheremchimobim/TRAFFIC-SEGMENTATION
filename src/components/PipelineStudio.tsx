import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Car,
  Download,
  Hand,
  Pause,
  Play,
  RotateCcw,
  Trash2,
  Upload,
  Video,
} from 'lucide-react';
import {
  CLASS_LABELS,
  COCO_CLASS_IDS,
  FrameTelemetry,
  HAND_STAGES,
  InputSource,
  PIPELINE_STAGES,
  PipelineConfig,
  PipelineStage,
  PlateCandidate,
  PlateCaptureRecord,
  TrackedHand,
  TrackedObject,
  TrackingMode,
  VehicleClass,
} from '../types/vision';
import { TrafficSimulator } from '../vision/simulatedScene';
import { MultiObjectTracker } from '../vision/tracker';
import { renderHandOverlay, renderVisionOverlay } from '../vision/renderer';
import {
  computeContainedRect,
  OnnxVisionClient,
  SegModelVariant,
  VideoDrawRect,
} from '../vision/onnxClient';
import { HandTrackerClient } from '../vision/handTracker';
import {
  capturePlateCropDataUrl,
  exportPlateCapturesCsv,
} from '../vision/plateCapture';
import { CLASS_COLORS, getInstanceColor } from '../vision/palette';

interface PipelineStudioProps {
  config: PipelineConfig;
  onUpdateConfig: (patch: Partial<PipelineConfig>) => void;
}

function downloadTextFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

const ALL_CLASSES: VehicleClass[] = [
  'car',
  'bus',
  'truck',
  'motorcycle',
  'person',
];

const CANVAS_W = 960;
const CANVAS_H = 540;

export function PipelineStudio({
  config,
  onUpdateConfig,
}: PipelineStudioProps) {
  const [source, setSource] = useState<InputSource>('simulation');
  const [isPlaying, setIsPlaying] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1);
  const [modelStatus, setModelStatus] = useState<
    'idle' | 'loading' | 'ready' | 'error'
  >('idle');
  const [handModelStatus, setHandModelStatus] = useState<
    'idle' | 'loading' | 'ready' | 'error'
  >('idle');
  const [loadingStepText, setLoadingStepText] = useState(
    'Loading YOLO11n-seg + YOLOv9-T plate detector...'
  );
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [plateCaptures, setPlateCaptures] = useState<PlateCaptureRecord[]>([]);
  const [telemetry, setTelemetry] = useState<FrameTelemetry>({
    fps: 60,
    frameCount: 0,
    activeObjects: [],
    activeHands: [],
    totalUniqueIds: 0,
    inferenceMs: 0,
    resolution: [CANVAS_W, CANVAS_H],
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const simRef = useRef<TrafficSimulator>(new TrafficSimulator());
  const trackerRef = useRef<MultiObjectTracker>(new MultiObjectTracker());
  const onnxClientRef = useRef<OnnxVisionClient | null>(null);

  // Background Web Worker MediaPipe 21-landmark Hand Tracking state
  const handClientRef = useRef<HandTrackerClient | null>(null);
  const latestHandsRef = useRef<TrackedHand[]>([]);
  const lastHandInferMsRef = useRef<number>(0);
  const lastHandVideoTimeRef = useRef<number>(-1);
  const videoFrameSeqRef = useRef<number>(0);
  const lastHandFrameSeqRef = useRef<number>(-1);
  const hasRvfcRef = useRef<boolean>(false);

  // Frame-locked state: keeps the exact ImageBitmap that YOLO11-seg & YOLOv9-T analyzed
  // so masks and license plate boxes stay 100% pixel-glued onto moving vehicles!
  const syncedBitmapRef = useRef<ImageBitmap | null>(null);
  const syncedDrawRectRef = useRef<VideoDrawRect>({
    dx: 0,
    dy: 0,
    dw: CANVAS_W,
    dh: CANVAS_H,
  });
  const latestTrackedRef = useRef<TrackedObject[]>([]);
  const latestStandalonePlatesRef = useRef<PlateCandidate[]>([]);
  const lastDetectTimestampRef = useRef<number>(performance.now());
  const lastInferenceMsRef = useRef<number>(0);
  const uploadedUrlRef = useRef<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const standaloneIdCounterRef = useRef<number>(900);

  // License plate capture & multi-frame OCR voting
  const plateMapRef = useRef<Map<number, PlateCaptureRecord>>(new Map());
  const plateTextMapRef = useRef<Map<number, string | null>>(new Map());
  const plateVotesRef = useRef<Map<number, Map<string, number>>>(new Map());

  const configRef = useRef(config);
  configRef.current = config;

  const isPlayingRef = useRef(isPlaying);
  isPlayingRef.current = isPlaying;

  const playbackSpeedRef = useRef(playbackSpeed);
  playbackSpeedRef.current = playbackSpeed;

  const sourceRef = useRef(source);
  sourceRef.current = source;

  // Keyboard shortcuts 1..5 to switch pipeline stages
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key >= '1' && e.key <= '5') {
        onUpdateConfig({ stage: Number(e.key) as PipelineStage });
      } else if (e.key === ' ') {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onUpdateConfig]);

  const stopMediaStreams = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopMediaStreams();
      if (uploadedUrlRef.current) {
        URL.revokeObjectURL(uploadedUrlRef.current);
      }
      if (syncedBitmapRef.current) {
        syncedBitmapRef.current.close();
        syncedBitmapRef.current = null;
      }
      if (onnxClientRef.current) {
        onnxClientRef.current.dispose();
        onnxClientRef.current = null;
      }
      if (handClientRef.current) {
        handClientRef.current.dispose();
        handClientRef.current = null;
      }
    };
  }, [stopMediaStreams]);

  const ensureOnnxWorker = useCallback(async (overrideVariant?: SegModelVariant) => {
    if (!onnxClientRef.current) {
      onnxClientRef.current = new OnnxVisionClient((progressMsg) => {
        setLoadingStepText(progressMsg);
      });
    }
    const variant: SegModelVariant =
      overrideVariant ??
      (configRef.current.model === 'yolo11n-seg.pt'
        ? 'yolo11n-seg'
        : 'yolo11s-seg');
    setModelStatus('loading');
    setSourceError(null);
    try {
      await onnxClientRef.current.init(variant);
      setModelStatus('ready');
      return onnxClientRef.current;
    } catch (err) {
      setModelStatus('error');
      setSourceError(
        err instanceof Error
          ? `ONNX Worker error: ${err.message}`
          : 'Could not initialize the local YOLO11 ONNX worker.'
      );
      return null;
    }
  }, []);

  const ensureHandLandmarker = useCallback(async (maxHands: number) => {
    if (!handClientRef.current) {
      handClientRef.current = new HandTrackerClient();
    }
    setHandModelStatus('loading');
    setLoadingStepText('Loading MediaPipe 21-landmark Hand Tracker Worker...');
    setSourceError(null);
    try {
      await handClientRef.current.init(maxHands);
      setHandModelStatus('ready');
      return handClientRef.current;
    } catch (err) {
      setHandModelStatus('error');
      setSourceError(
        err instanceof Error
          ? `Hand Tracker error: ${err.message}`
          : 'Could not initialize MediaPipe HandLandmarker.'
      );
      return null;
    }
  }, []);

  // Dynamically sync maxHands count when user adjusts the 1-4 hand selector
  useEffect(() => {
    if (config.trackingMode === 'hands' && handClientRef.current?.isReady()) {
      handClientRef.current.setMaxHands(config.maxHands).catch(() => undefined);
    }
  }, [config.maxHands, config.trackingMode]);

  const syncPlateCapturesUi = useCallback(() => {
    const list = Array.from(plateMapRef.current.values()).sort(
      (a, b) => b.capturedAtSec - a.capturedAtSec
    );
    setPlateCaptures(list.slice(0, 18));
  }, []);

  const recordVoteAndBestText = useCallback(
    (trackId: number, candidateText: string | null | undefined, weight: number): string | null => {
      if (candidateText && candidateText.length >= 3) {
        let votes = plateVotesRef.current.get(trackId);
        if (!votes) {
          votes = new Map();
          plateVotesRef.current.set(trackId, votes);
        }
        votes.set(candidateText, (votes.get(candidateText) ?? 0) + Math.max(0.4, weight));
      }
      const votes = plateVotesRef.current.get(trackId);
      if (!votes || votes.size === 0) return null;
      let bestText: string | null = null;
      let bestScore = -1;
      for (const [txt, sc] of votes.entries()) {
        if (sc > bestScore) {
          bestScore = sc;
          bestText = txt;
        }
      }
      if (bestText) {
        plateTextMapRef.current.set(trackId, bestText);
      }
      return bestText;
    },
    []
  );

  const captureBestPlatesFromFrame = useCallback(
    (
      objects: TrackedObject[],
      standalonePlates: PlateCandidate[],
      media: ImageBitmap | HTMLCanvasElement,
      drawRect: VideoDrawRect
    ) => {
      if (!configRef.current.enablePlateCapture) return;

      const nowSec = performance.now() / 1000;
      const vid = videoRef.current;
      const videoTimeSec =
        sourceRef.current === 'upload' && vid ? vid.currentTime : nowSec;
      const mins = Math.floor(videoTimeSec / 60) % 60;
      const secs = Math.floor(videoTimeSec % 60);
      const capturedLabel = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;

      let changed = false;

      // 1. Capture plates attached to tracked vehicles
      for (const obj of objects) {
        if (obj.className === 'person' || !obj.plate) continue;
        const plate = obj.plate;
        const rawText = plate.simulatedText ?? plate.ocrText ?? null;
        const consensusText = recordVoteAndBestText(
          obj.id,
          rawText,
          plate.ocrConfidence ?? plate.score
        );

        const plateArea = plate.bbox[2] * plate.bbox[3];
        const existing = plateMapRef.current.get(obj.id);
        const shouldUpdateCrop =
          !existing ||
          (plateArea > existing.plateAreaPx * 1.18 && plate.score >= 0.3);

        if (shouldUpdateCrop) {
          const cropDataUrl = capturePlateCropDataUrl(media, drawRect, plate.bbox);
          if (!cropDataUrl) continue;

          plateMapRef.current.set(obj.id, {
            trackId: obj.id,
            className: obj.className,
            vehicleConfidence: obj.confidence,
            plateText: consensusText ?? existing?.plateText ?? null,
            plateConfidence: plate.ocrConfidence ?? plate.score,
            cropDataUrl,
            sharpness: plate.sharpness,
            capturedAtSec: nowSec,
            capturedLabel,
            plateAreaPx: plateArea,
          });
          changed = true;
        } else if (existing && consensusText && existing.plateText !== consensusText) {
          existing.plateText = consensusText;
          existing.plateConfidence = Math.max(
            existing.plateConfidence,
            plate.ocrConfidence ?? plate.score
          );
          changed = true;
        }
      }

      // 2. Also capture high-confidence standalone plates (e.g. close-up bumpers where vehicle is partially cropped)
      for (const sp of standalonePlates) {
        if (sp.score < 0.4) continue;
        const plateArea = sp.bbox[2] * sp.bbox[3];
        // Deduplicate by matching OCR text if already captured recently
        if (sp.ocrText) {
          const dup = Array.from(plateMapRef.current.values()).find(
            (r) => r.plateText === sp.ocrText
          );
          if (dup) continue;
        }
        const syntheticId = standaloneIdCounterRef.current++;
        const cropDataUrl = capturePlateCropDataUrl(media, drawRect, sp.bbox);
        if (!cropDataUrl) continue;
        plateMapRef.current.set(syntheticId, {
          trackId: syntheticId,
          className: 'car',
          vehicleConfidence: sp.score,
          plateText: sp.ocrText ?? null,
          plateConfidence: sp.ocrConfidence ?? sp.score,
          cropDataUrl,
          sharpness: sp.sharpness,
          capturedAtSec: nowSec,
          capturedLabel,
          plateAreaPx: plateArea,
        });
        changed = true;
      }

      if (changed) {
        syncPlateCapturesUi();
      }
    },
    [recordVoteAndBestText, syncPlateCapturesUi]
  );

  const resetTrackingAndPlates = useCallback(() => {
    trackerRef.current.reset();
    handClientRef.current?.reset();
    latestTrackedRef.current = [];
    latestHandsRef.current = [];
    lastHandVideoTimeRef.current = -1;
    lastHandFrameSeqRef.current = -1;
    latestStandalonePlatesRef.current = [];
    if (syncedBitmapRef.current) {
      syncedBitmapRef.current.close();
      syncedBitmapRef.current = null;
    }
    plateMapRef.current.clear();
    plateTextMapRef.current.clear();
    plateVotesRef.current.clear();
    standaloneIdCounterRef.current = 900;
    setPlateCaptures([]);
  }, []);

  const switchToSimulation = () => {
    stopMediaStreams();
    setSourceError(null);
    setSource('simulation');
    if (configRef.current.trackingMode === 'hands') {
      onUpdateConfig({ trackingMode: 'vehicles' });
    }
    resetTrackingAndPlates();
    setIsPlaying(true);
  };

  const handleVideoFileSelected = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];
    if (!file) return;

    stopMediaStreams();
    setSourceError(null);
    setUploadedFileName(file.name);
    onUpdateConfig({ videoInputPath: file.name });

    if (uploadedUrlRef.current) {
      URL.revokeObjectURL(uploadedUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    uploadedUrlRef.current = url;

    setSource('upload');
    resetTrackingAndPlates();
    setIsPlaying(true);

    const video = videoRef.current;
    if (video) {
      video.srcObject = null;
      video.src = url;
      video.loop = true;
      video.muted = true;
      video.playbackRate = playbackSpeedRef.current;
      try {
        await video.play();
      } catch {
        setSourceError(
          'Unable to play this video format in the browser. Try an H.264 MP4 or WebM clip.'
        );
      }
    }

    if (configRef.current.trackingMode === 'hands') {
      await ensureHandLandmarker(configRef.current.maxHands);
    } else {
      await ensureOnnxWorker();
    }
    event.target.value = '';
  };

  const switchToWebcam = async (targetMode?: TrackingMode) => {
    const activeMode = targetMode ?? configRef.current.trackingMode;
    stopMediaStreams();
    setSourceError(null);

    if (!navigator.mediaDevices?.getUserMedia) {
      setSourceError(
        'Camera capture is unavailable in this browser context. Upload a video file instead.'
      );
      return;
    }

    try {
      // Request 640x480 @ 30fps for hand tracking so Linux V4L2 webcams never drop to 10fps YUYV
      const videoConstraints: MediaTrackConstraints =
        activeMode === 'hands'
          ? {
              width: { ideal: 640, max: 960 },
              height: { ideal: 480, max: 540 },
              frameRate: { ideal: 30, min: 20 },
              facingMode: 'user',
            }
          : {
              width: { ideal: 1280 },
              height: { ideal: 720 },
              facingMode: 'user',
            };

      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      streamRef.current = stream;
      setSource('webcam');
      resetTrackingAndPlates();
      setIsPlaying(true);

      const video = videoRef.current;
      if (video) {
        video.src = '';
        video.srcObject = stream;
        video.muted = true;
        await video.play();
      }

      if (activeMode === 'hands') {
        await ensureHandLandmarker(configRef.current.maxHands);
      } else {
        await ensureOnnxWorker();
      }
    } catch {
      setSourceError(
        'Webcam permission was denied or no camera device was detected. Allow camera access or upload a video clip.'
      );
    }
  };

  const switchTrackingMode = async (mode: TrackingMode) => {
    if (mode === configRef.current.trackingMode) return;
    setSourceError(null);
    onUpdateConfig({ trackingMode: mode });
    handClientRef.current?.reset();
    latestHandsRef.current = [];
    lastHandVideoTimeRef.current = -1;
    lastHandFrameSeqRef.current = -1;

    if (mode === 'hands') {
      if (sourceRef.current === 'simulation') {
        await switchToWebcam('hands');
      } else {
        await ensureHandLandmarker(configRef.current.maxHands);
      }
    } else if (sourceRef.current !== 'simulation') {
      await ensureOnnxWorker();
    }
  };

  useEffect(() => {
    const video = videoRef.current;
    if (!video || source === 'simulation') return;
    video.playbackRate = playbackSpeed;
    if (isPlaying) {
      video.play().catch(() => undefined);
    } else {
      video.pause();
    }
  }, [isPlaying, playbackSpeed, source]);

  // Listen for actual decoded webcam/video frames via requestVideoFrameCallback
  // so MediaPipe never wastes CPU/GPU re-running on duplicate frames at 60-144Hz.
  useEffect(() => {
    const video = videoRef.current as
      | (HTMLVideoElement & {
          requestVideoFrameCallback?: (cb: () => void) => number;
          cancelVideoFrameCallback?: (id: number) => void;
        })
      | null;
    if (!video || source === 'simulation' || !video.requestVideoFrameCallback) {
      hasRvfcRef.current = false;
      return;
    }

    hasRvfcRef.current = true;
    let active = true;
    let handle = 0;

    const onVideoFrame = () => {
      if (!active) return;
      videoFrameSeqRef.current += 1;
      handle = video.requestVideoFrameCallback!(onVideoFrame);
    };
    handle = video.requestVideoFrameCallback(onVideoFrame);

    return () => {
      active = false;
      if (video.cancelVideoFrameCallback) {
        video.cancelVideoFrameCallback(handle);
      }
    };
  }, [source]);

  // Main 60fps canvas loop — completely decoupled from the background ONNX Web Worker!
  useEffect(() => {
    let rafId = 0;
    let cancelled = false;
    let lastTime = performance.now();
    let fpsFrames = 0;
    let fpsTimer = lastTime;
    let currentFps = 60;
    let frameCount = 0;
    let lastTelemetryPush = 0;

    const tick = (now: number) => {
      if (cancelled) return;
      const dtRaw = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;

      fpsFrames += 1;
      if (now - fpsTimer >= 500) {
        currentFps = Math.round((fpsFrames * 1000) / (now - fpsTimer));
        fpsFrames = 0;
        fpsTimer = now;
      }

      const canvas = canvasRef.current;
      const ctx = canvas?.getContext('2d');
      const cfg = configRef.current;

      if (canvas && ctx) {
        if (cfg.trackingMode === 'hands') {
          const video = videoRef.current;
          ctx.fillStyle = '#070A10';
          ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

          if (
            sourceRef.current !== 'simulation' &&
            video &&
            video.readyState >= 2 &&
            video.videoWidth > 0 &&
            video.videoHeight > 0
          ) {
            const liveDrawRect = computeContainedRect(
              video.videoWidth,
              video.videoHeight,
              CANVAS_W,
              CANVAS_H
            );
            const mirror = cfg.mirrorWebcam && sourceRef.current === 'webcam';

            if (mirror) {
              ctx.save();
              ctx.translate(liveDrawRect.dx * 2 + liveDrawRect.dw, 0);
              ctx.scale(-1, 1);
              ctx.drawImage(
                video,
                liveDrawRect.dx,
                liveDrawRect.dy,
                liveDrawRect.dw,
                liveDrawRect.dh
              );
              ctx.restore();
            } else {
              ctx.drawImage(
                video,
                liveDrawRect.dx,
                liveDrawRect.dy,
                liveDrawRect.dw,
                liveDrawRect.dh
              );
            }

            const handClient = handClientRef.current;
            if (cfg.stage > 1 && handClient && handClient.isReady()) {
              const isFreshVideoFrame = hasRvfcRef.current
                ? videoFrameSeqRef.current !== lastHandFrameSeqRef.current
                : video.currentTime !== lastHandVideoTimeRef.current;

              // Dispatch fresh frame asynchronously to background Hand Web Worker whenever idle
              // so main UI & webcam preview stay locked at 60 FPS with zero jank!
              if (isPlayingRef.current && isFreshVideoFrame && !handClient.isBusy()) {
                lastHandFrameSeqRef.current = videoFrameSeqRef.current;
                lastHandVideoTimeRef.current = video.currentTime;
                handClient
                  .inferFrame(video, liveDrawRect, mirror)
                  .then((res) => {
                    if (cancelled || configRef.current.trackingMode !== 'hands') {
                      return;
                    }
                    latestHandsRef.current = res.hands;
                    lastHandInferMsRef.current = res.inferenceMs;
                    frameCount += 1;
                  })
                  .catch(() => undefined);
              }
              renderHandOverlay(ctx, latestHandsRef.current, cfg);
            } else if (cfg.stage === 1) {
              latestHandsRef.current = [];
            }
          }
        } else if (sourceRef.current === 'simulation') {
          if (isPlayingRef.current) {
            simRef.current.step(dtRaw * playbackSpeedRef.current);
            frameCount += 1;
          }

          simRef.current.renderScene(ctx);

          const startInf = performance.now();
          const detections = simRef.current.getDetections(
            cfg.enabledClasses,
            cfg.confidenceThreshold
          );
          const tracked = trackerRef.current.update(
            detections,
            dtRaw * playbackSpeedRef.current
          );
          lastInferenceMsRef.current = Math.max(0.4, performance.now() - startInf);
          latestTrackedRef.current = tracked;

          if (cfg.stage >= 2 && cfg.enablePlateCapture) {
            captureBestPlatesFromFrame(tracked, [], canvas, {
              dx: 0,
              dy: 0,
              dw: CANVAS_W,
              dh: CANVAS_H,
            });
          }

          renderVisionOverlay(ctx, tracked, cfg, plateTextMapRef.current);
        } else {
          const video = videoRef.current;
          const client = onnxClientRef.current;

          if (video && video.readyState >= 2) {
            const liveDrawRect = computeContainedRect(
              video.videoWidth,
              video.videoHeight,
              CANVAS_W,
              CANVAS_H
            );

            // Dispatch next video frame to the background ONNX Web Worker whenever idle
            if (cfg.stage > 1 && client && !client.isBusy()) {
              client
                .inferFrame(
                  video,
                  liveDrawRect,
                  [...cfg.enabledClasses],
                  cfg.confidenceThreshold,
                  cfg.stage >= 3,
                  cfg.enablePlateCapture
                )
                .then((res) => {
                  if (
                    cancelled ||
                    sourceRef.current === 'simulation' ||
                    configRef.current.trackingMode !== 'vehicles'
                  ) {
                    res.bitmap.close();
                    return;
                  }

                  const finishedAt = performance.now();
                  const detectDt = Math.min(
                    0.6,
                    Math.max(
                      0.02,
                      (finishedAt - lastDetectTimestampRef.current) / 1000
                    )
                  );
                  lastDetectTimestampRef.current = finishedAt;
                  lastInferenceMsRef.current = res.inferenceMs;
                  frameCount += 1;

                  const tracked = trackerRef.current.update(res.detections, detectDt);
                  latestTrackedRef.current = tracked;
                  latestStandalonePlatesRef.current = res.standalonePlates;

                  // Crop crisp HD license plate thumbnails directly from the exact analyzed bitmap!
                  if (configRef.current.enablePlateCapture) {
                    captureBestPlatesFromFrame(
                      tracked,
                      res.standalonePlates,
                      res.bitmap,
                      liveDrawRect
                    );
                  }

                  if (syncedBitmapRef.current) {
                    syncedBitmapRef.current.close();
                  }
                  syncedBitmapRef.current = res.bitmap;
                  syncedDrawRectRef.current = liveDrawRect;
                })
                .catch(() => undefined);
            }

            ctx.fillStyle = '#070A10';
            ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

            // Frame-Locked Sync: render the EXACT ImageBitmap that YOLO11-seg analyzed
            // so colored car masks & amber plate boxes NEVER lag behind moving vehicles!
            if (cfg.stage > 1 && cfg.frameLockedSync && syncedBitmapRef.current) {
              const rect = syncedDrawRectRef.current;
              ctx.drawImage(
                syncedBitmapRef.current,
                rect.dx,
                rect.dy,
                rect.dw,
                rect.dh
              );
              renderVisionOverlay(
                ctx,
                latestTrackedRef.current,
                cfg,
                plateTextMapRef.current,
                latestStandalonePlatesRef.current
              );
            } else {
              ctx.drawImage(
                video,
                liveDrawRect.dx,
                liveDrawRect.dy,
                liveDrawRect.dw,
                liveDrawRect.dh
              );
              if (cfg.stage > 1) {
                renderVisionOverlay(
                  ctx,
                  latestTrackedRef.current,
                  cfg,
                  plateTextMapRef.current,
                  latestStandalonePlatesRef.current
                );
              }
            }
          } else {
            ctx.fillStyle = '#0B0F17';
            ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
          }
        }
      }

      if (now - lastTelemetryPush >= 120) {
        lastTelemetryPush = now;
        const vid = videoRef.current;
        const res: [number, number] =
          sourceRef.current !== 'simulation' && vid && vid.videoWidth > 0
            ? [vid.videoWidth, vid.videoHeight]
            : [CANVAS_W, CANVAS_H];

        const isHandsMode = configRef.current.trackingMode === 'hands';
        setTelemetry({
          fps: currentFps,
          frameCount,
          activeObjects:
            isHandsMode || configRef.current.stage === 1
              ? []
              : latestTrackedRef.current,
          activeHands:
            !isHandsMode || configRef.current.stage === 1
              ? []
              : latestHandsRef.current,
          totalUniqueIds: trackerRef.current.getTotalUniqueIds(),
          inferenceMs: isHandsMode
            ? lastHandInferMsRef.current
            : lastInferenceMsRef.current,
          resolution: res,
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [captureBestPlatesFromFrame]);

  const handleResetTracker = () => {
    resetTrackingAndPlates();
    if (source === 'simulation') {
      simRef.current.reset();
    }
  };

  const handleSnapshot = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const url = canvas.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    a.download = `cherem-final-stage-0${config.stage}.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleDownloadPlateImage = (rec: PlateCaptureRecord) => {
    const a = document.createElement('a');
    a.href = rec.cropDataUrl;
    a.download = `plate-id-${rec.trackId}${rec.plateText ? `-${rec.plateText}` : ''}.jpg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  const handleExportPlatesCsv = () => {
    if (plateCaptures.length === 0) return;
    downloadTextFile('captured_plates.csv', exportPlateCapturesCsv(plateCaptures));
  };

  const toggleClass = (cls: VehicleClass) => {
    const exists = config.enabledClasses.includes(cls);
    const next = exists
      ? config.enabledClasses.filter((c) => c !== cls)
      : [...config.enabledClasses, cls];
    onUpdateConfig({ enabledClasses: next });
  };

  const isHandMode = config.trackingMode === 'hands';
  const activeStages = isHandMode ? HAND_STAGES : PIPELINE_STAGES;
  const activeStageMeta = activeStages[config.stage - 1];
  const activeModelLoading = isHandMode
    ? handModelStatus === 'loading'
    : source !== 'simulation' && modelStatus === 'loading';

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <video ref={videoRef} className="hidden" playsInline muted />
      <input
        ref={fileInputRef}
        type="file"
        accept="video/*"
        onChange={handleVideoFileSelected}
        className="hidden"
      />

      {/* Top Pipeline Stage Selector Ribbon */}
      <section aria-label="Pipeline stages" className="space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">
              {isHandMode
                ? 'Webcam 21-Landmark Hand Tracking & Gesture Recognition'
                : 'YOLO11 Instance Segmentation, Tracking & Neural Plate Capture'}
            </h1>
            <p className="text-xs text-slate-400 mt-0.5">
              {isHandMode
                ? 'Tracks 21 articulated hand joints per hand in a background Web Worker with gesture detection, pinch measurement, and fingertip trails.'
                : 'Runs YOLO11s-seg / YOLO11n-seg masks, YOLOv9-T 512px plate detection, and Fast-Plate-OCR inside a dedicated Web Worker. Press keys 1–5 to switch stages.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 self-start">
            {/* Tracking Mode Switcher */}
            <div className="inline-flex items-center gap-1 p-1 bg-[#111827] border border-slate-800 rounded-lg">
              <button
                type="button"
                onClick={() => switchTrackingMode('vehicles')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  !isHandMode
                    ? 'bg-sky-500/20 text-sky-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Car className="w-3.5 h-3.5" />
                Vehicles & Plates
              </button>
              <button
                type="button"
                onClick={() => switchTrackingMode('hands')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  isHandMode
                    ? 'bg-sky-500/20 text-sky-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Hand className="w-3.5 h-3.5" />
                Hand Tracking
              </button>
            </div>

            {/* Input Source Switcher */}
            <div className="inline-flex items-center gap-1 p-1 bg-[#111827] border border-slate-800 rounded-lg">
              {!isHandMode && (
                <button
                  type="button"
                  onClick={switchToSimulation}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    source === 'simulation'
                      ? 'bg-slate-800 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Video className="w-3.5 h-3.5" />
                  Street Simulation
                </button>
              )}
              <button
                type="button"
                onClick={() => switchToWebcam()}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  source === 'webcam'
                    ? 'bg-slate-800 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Camera className="w-3.5 h-3.5" />
                Webcam
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  source === 'upload'
                    ? 'bg-slate-800 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Video
              </button>
            </div>
          </div>
        </div>

        {/* 5-Stage Step Selector */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {activeStages.map((st) => {
            const active = config.stage === st.id;
            return (
              <button
                key={st.id}
                type="button"
                onClick={() => onUpdateConfig({ stage: st.id })}
                className={`text-left px-3.5 py-2.5 rounded-lg border transition-colors ${
                  active
                    ? 'bg-sky-500/12 border-sky-400/60 text-white'
                    : 'bg-[#111827] border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`font-mono text-xs tabular-nums ${
                      active ? 'text-sky-300 font-semibold' : 'text-slate-500'
                    }`}
                  >
                    {st.code}
                  </span>
                  <span className="font-mono text-[11px] text-slate-500">
                    Key {st.id}
                  </span>
                </div>
                <div className="text-sm font-medium mt-1 whitespace-nowrap truncate">
                  {st.shortTitle}
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Main 2-Column Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Dominant Column: Canvas + Captured Plates Strip + Synced Code */}
        <div className="xl:col-span-8 space-y-5">
          {/* Canvas Viewport */}
          <div className="rounded-lg border border-slate-800 bg-[#0D1320] overflow-hidden">
            <div className="relative aspect-video bg-black w-full">
              <canvas
                ref={canvasRef}
                width={CANVAS_W}
                height={CANVAS_H}
                className="w-full h-full block object-contain"
              />

              <div className="pointer-events-none absolute top-3 left-3 px-2.5 py-1 rounded bg-black/75 border border-white/10 text-xs font-medium text-white backdrop-blur-sm">
                {activeStageMeta.code} / {activeStageMeta.title}
              </div>

              {/* Prompt overlay when in Hand Tracking mode without active camera/video */}
              {isHandMode && source === 'simulation' && !activeModelLoading && (
                <div className="absolute inset-0 bg-[#070A10]/90 flex flex-col items-center justify-center gap-3 p-6 text-center">
                  <div className="w-11 h-11 rounded-lg bg-sky-500/15 border border-sky-400/30 flex items-center justify-center text-sky-300">
                    <Hand className="w-5 h-5" />
                  </div>
                  <div className="space-y-1 max-w-sm">
                    <p className="text-sm font-semibold text-white">
                      Start Your Webcam for Live Hand Tracking
                    </p>
                    <p className="text-xs text-slate-400">
                      Detects 21 articulated landmarks per hand, pinch distance, finger counts, and gestures locally in your browser.
                    </p>
                  </div>
                  <div className="flex items-center gap-2.5 mt-1">
                    <button
                      type="button"
                      onClick={() => switchToWebcam('hands')}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-slate-950 bg-sky-400 hover:bg-sky-300 rounded-lg transition-colors whitespace-nowrap"
                    >
                      <Camera className="w-3.5 h-3.5" />
                      Enable Webcam
                    </button>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded-lg transition-colors whitespace-nowrap"
                    >
                      <Upload className="w-3.5 h-3.5" />
                      Upload Video
                    </button>
                  </div>
                </div>
              )}

              {activeModelLoading && (
                <div className="absolute inset-0 bg-slate-950/80 flex flex-col items-center justify-center gap-2.5 p-6 text-center">
                  <div className="w-6 h-6 border-2 border-sky-400 border-t-transparent rounded-full animate-spin" />
                  <p className="text-sm font-medium text-white">
                    {loadingStepText}
                  </p>
                  <p className="text-xs text-slate-400">
                    {isHandMode
                      ? 'Initializing local MediaPipe WASM hand landmarker — runs completely offline in your browser.'
                      : 'Running inside a dedicated ONNX Web Worker — UI remains responsive.'}
                  </p>
                </div>
              )}

              {sourceError && (
                <div className="absolute inset-x-4 bottom-4 p-3 rounded-lg bg-red-950/90 border border-red-800 text-xs text-red-100 flex items-center justify-between gap-4">
                  <span>{sourceError}</span>
                  <button
                    type="button"
                    onClick={
                      isHandMode
                        ? () => switchToWebcam('hands')
                        : switchToSimulation
                    }
                    className="px-2.5 py-1 bg-red-900 hover:bg-red-800 rounded text-xs font-medium text-white whitespace-nowrap shrink-0"
                  >
                    {isHandMode ? 'Retry Webcam' : 'Back to Simulation'}
                  </button>
                </div>
              )}
            </div>

            {/* Playback & Frame Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 border-t border-slate-800 bg-[#111827]">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-800 hover:bg-slate-700 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  {isPlaying ? (
                    <>
                      <Pause className="w-3.5 h-3.5" />
                      Pause
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      Play
                    </>
                  )}
                </button>

                {source !== 'webcam' && (
                  <div className="inline-flex items-center gap-0.5 p-0.5 bg-[#0B0F17] border border-slate-800 rounded-md">
                    {[0.5, 1, 1.5].map((spd) => (
                      <button
                        key={spd}
                        type="button"
                        onClick={() => setPlaybackSpeed(spd)}
                        className={`px-2 py-1 text-xs font-mono rounded transition-colors tabular-nums ${
                          playbackSpeed === spd
                            ? 'bg-slate-800 text-sky-300'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {spd}x
                      </button>
                    ))}
                  </div>
                )}

                <button
                  type="button"
                  onClick={handleResetTracker}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white bg-slate-800/60 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Reset
                </button>
              </div>

              <div className="flex items-center gap-2.5 text-xs font-mono text-slate-400 tabular-nums">
                <span>
                  {telemetry.resolution[0]}×{telemetry.resolution[1]}
                </span>
                <span aria-hidden="true" className="text-slate-700">
                  ·
                </span>
                <span>{Math.round(telemetry.inferenceMs)}ms</span>
                <span aria-hidden="true" className="text-slate-700">
                  ·
                </span>
                {isHandMode ? (
                  <>
                    <span>{telemetry.activeHands.length} hands</span>
                    {telemetry.activeHands[0] && (
                      <>
                        <span aria-hidden="true" className="text-slate-700">
                          ·
                        </span>
                        <span className="text-sky-300">
                          {telemetry.activeHands[0].gesture}
                        </span>
                      </>
                    )}
                  </>
                ) : (
                  <>
                    <span>{telemetry.activeObjects.length} vehicles</span>
                    <span aria-hidden="true" className="text-slate-700">
                      ·
                    </span>
                    <span>{plateCaptures.length} plates</span>
                  </>
                )}
              </div>

              <button
                type="button"
                onClick={handleSnapshot}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:text-white bg-slate-800/60 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Save Frame
              </button>
            </div>
          </div>

          {/* Live License Plate Capture Gallery (Vehicles mode only) */}
          {!isHandMode && config.enablePlateCapture && (
            <section className="rounded-lg border border-slate-800 bg-[#111827] overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800">
                <div className="flex items-center gap-2.5">
                  <h2 className="text-sm font-semibold text-white">
                    Captured License Plates (YOLOv9-T + Fast-Plate-OCR)
                  </h2>
                  <span className="text-xs font-mono text-slate-400 tabular-nums">
                    {plateCaptures.length} captured
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  {plateCaptures.length > 0 && (
                    <>
                      <button
                        type="button"
                        onClick={handleExportPlatesCsv}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 rounded transition-colors whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Export CSV
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          plateMapRef.current.clear();
                          plateTextMapRef.current.clear();
                          plateVotesRef.current.clear();
                          setPlateCaptures([]);
                        }}
                        className="inline-flex items-center gap-1 px-2 py-1 text-xs font-medium text-slate-400 hover:text-slate-200 rounded transition-colors whitespace-nowrap"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Clear
                      </button>
                    </>
                  )}
                </div>
              </div>

              {plateCaptures.length === 0 ? (
                <div className="px-4 py-5 text-xs text-slate-400">
                  When YOLOv9-T detects a license plate on any approaching car, its zoomed HD crop and neural Fast-Plate-OCR reading appear here automatically.
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 p-4">
                  {plateCaptures.slice(0, 9).map((rec) => {
                    const colorHex = getInstanceColor(rec.trackId).hex;
                    return (
                      <div
                        key={rec.trackId}
                        className="rounded-md border border-slate-800 bg-[#0B0F17] p-2.5 space-y-2"
                      >
                        <div className="aspect-[3/1] w-full rounded bg-black overflow-hidden border border-slate-800/80">
                          <img
                            src={rec.cropDataUrl}
                            alt={`Captured license plate crop for vehicle ID ${rec.trackId}`}
                            className="w-full h-full object-contain"
                          />
                        </div>
                        <div className="flex items-center justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5 text-xs font-mono">
                              <span
                                className="w-2 h-2 rounded-sm shrink-0"
                                style={{ backgroundColor: colorHex }}
                              />
                              <span className="font-semibold text-amber-300 truncate">
                                {rec.plateText ?? 'Plate Cropped'}
                              </span>
                            </div>
                            <div className="text-[11px] font-mono text-slate-500 tabular-nums">
                              ID #{rec.trackId} · {rec.className} ·{' '}
                              {Math.round(rec.plateConfidence * 100)}% ·{' '}
                              {rec.capturedLabel}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleDownloadPlateImage(rec)}
                            title="Download plate crop JPG"
                            className="p-1.5 text-slate-300 hover:text-white bg-slate-800 hover:bg-slate-700 rounded transition-colors shrink-0"
                          >
                            <Download className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>
          )}

          {/* Active Stage Summary */}
          <div className="rounded-lg border border-slate-800 bg-[#111827] px-4 py-3.5 space-y-1">
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span className="font-mono text-sky-400">
                Stage {activeStageMeta.code}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono">{activeStageMeta.cvOperation}</span>
              {source === 'upload' && uploadedFileName && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="truncate max-w-[240px]">
                    File: {uploadedFileName}
                  </span>
                </>
              )}
            </div>
            <p className="text-sm text-slate-300 leading-relaxed">
              {activeStageMeta.summary}
            </p>
          </div>
        </div>

        {/* Right Inspector Sidebar */}
        <aside className="xl:col-span-4 space-y-5">
          {isHandMode ? (
            <>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-5">
                <h2 className="text-sm font-semibold text-white">
                  Hand Tracking Controls
                </h2>

                {/* Max Hands Selector */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-300">
                      Max Hands to Track
                    </span>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {config.maxHands} {config.maxHands === 1 ? 'hand' : 'hands'}
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-1.5 p-1 bg-[#0B0F17] border border-slate-800 rounded-md">
                    {[1, 2, 3, 4].map((count) => {
                      const active = config.maxHands === count;
                      return (
                        <button
                          key={count}
                          type="button"
                          onClick={() => onUpdateConfig({ maxHands: count })}
                          className={`py-1.5 text-xs font-mono rounded transition-colors tabular-nums ${
                            active
                              ? 'bg-sky-500/20 text-sky-300 font-semibold'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {count}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Palm Fill Opacity Slider */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <label
                      htmlFor="palm-alpha-slider"
                      className="font-medium text-slate-300"
                    >
                      Palm Tint Opacity (Stage 04–05)
                    </label>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {Math.round(config.maskOpacity * 100)}%
                    </span>
                  </div>
                  <input
                    id="palm-alpha-slider"
                    type="range"
                    min={0.1}
                    max={0.75}
                    step={0.02}
                    value={config.maskOpacity}
                    onChange={(e) =>
                      onUpdateConfig({ maskOpacity: Number(e.target.value) })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>

                {/* Webcam & Skeleton Overlay Options */}
                <div className="space-y-2.5 pt-2 border-t border-slate-800/80">
                  <span className="block text-xs font-medium text-slate-300">
                    Webcam & Skeleton Options
                  </span>
                  <div className="space-y-2 text-xs text-slate-300">
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.mirrorWebcam}
                        onChange={(e) =>
                          onUpdateConfig({ mirrorWebcam: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Mirror webcam feed (selfie view)
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showLandmarkIndices}
                        onChange={(e) =>
                          onUpdateConfig({
                            showLandmarkIndices: e.target.checked,
                          })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Show 21 landmark indices (0–20)
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showLabels}
                        onChange={(e) =>
                          onUpdateConfig({ showLabels: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Show gesture & handedness tags
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showTrails}
                        onChange={(e) =>
                          onUpdateConfig({ showTrails: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Show index fingertip trail in Stage 05
                    </label>
                  </div>
                </div>
              </div>

              {/* Live Tracked Hands Table */}
              <div className="rounded-lg border border-slate-800 bg-[#111827] overflow-hidden">
                <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
                  <h2 className="text-sm font-semibold text-white">
                    Tracked Hands
                  </h2>
                  <span className="text-xs font-mono text-slate-400 tabular-nums">
                    {telemetry.activeHands.length} in frame
                  </span>
                </div>

                {config.stage === 1 ? (
                  <div className="p-5 text-center space-y-2">
                    <p className="text-xs text-slate-400">
                      Stage 01 displays raw webcam video without landmark inference.
                    </p>
                    <button
                      type="button"
                      onClick={() => onUpdateConfig({ stage: 5 })}
                      className="px-3 py-1.5 text-xs font-medium text-sky-300 bg-sky-500/10 hover:bg-sky-500/20 border border-sky-500/30 rounded-md transition-colors"
                    >
                      Jump to Stage 05 Gestures
                    </button>
                  </div>
                ) : telemetry.activeHands.length === 0 ? (
                  <div className="p-5 text-center text-xs text-slate-400">
                    Hold your hand in front of the webcam to detect 21 landmarks, finger count, pinch distance, and gestures.
                  </div>
                ) : (
                  <div className="max-h-[280px] overflow-y-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="border-b border-slate-800/80 text-slate-500">
                          <th className="py-2 px-4 font-medium">Hand</th>
                          <th className="py-2 px-2 font-medium">Gesture</th>
                          <th className="py-2 px-2 font-medium text-right">Fingers</th>
                          <th className="py-2 px-4 font-medium text-right">Pinch</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {telemetry.activeHands.map((hand) => {
                          const swatch =
                            hand.handedness === 'Right'
                              ? getInstanceColor(2).hex
                              : getInstanceColor(1).hex;
                          return (
                            <tr
                              key={`${hand.handedness}-${hand.handIndex}`}
                              className="hover:bg-slate-800/30 transition-colors"
                            >
                              <td className="py-2 px-4 font-mono text-slate-200 whitespace-nowrap">
                                <span className="inline-flex items-center gap-2">
                                  <span
                                    className="w-2.5 h-2.5 rounded-sm shrink-0 border border-white/20"
                                    style={{ backgroundColor: swatch }}
                                  />
                                  {hand.handedness}
                                </span>
                              </td>
                              <td className="py-2 px-2 text-sky-300 font-medium">
                                {hand.gesture}
                              </td>
                              <td className="py-2 px-2 font-mono text-right tabular-nums text-slate-300">
                                {hand.fingersUp}/5
                              </td>
                              <td
                                className={`py-2 px-4 font-mono text-right tabular-nums ${
                                  hand.isPinching
                                    ? 'text-amber-300 font-semibold'
                                    : 'text-slate-400'
                                }`}
                              >
                                {Math.round(hand.pinchDistancePx)}px
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          ) : (
            <>
              <div className="rounded-lg border border-slate-800 bg-[#111827] p-5 space-y-5">
                <h2 className="text-sm font-semibold text-white">
                  YOLO11 & Plate Controls
                </h2>

                {/* Segmentation Model Quality Selector */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-300">
                      Vehicle Segmentation Model
                    </span>
                    <span className="font-mono text-sky-300">
                      {config.model === 'yolo11n-seg.pt' ? 'Fast' : 'High Accuracy'}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 p-1 bg-[#0B0F17] border border-slate-800 rounded-md">
                    {(
                      [
                        { id: 'yolo11s-seg.pt', variant: 'yolo11s-seg', label: 'YOLO11s-seg' },
                        { id: 'yolo11n-seg.pt', variant: 'yolo11n-seg', label: 'YOLO11n-seg' },
                      ] as const
                    ).map((opt) => {
                      const active =
                        opt.id === 'yolo11n-seg.pt'
                          ? config.model === 'yolo11n-seg.pt'
                          : config.model !== 'yolo11n-seg.pt';
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => {
                            onUpdateConfig({ model: opt.id });
                            if (
                              source !== 'simulation' &&
                              config.trackingMode === 'vehicles'
                            ) {
                              ensureOnnxWorker(opt.variant);
                            }
                          }}
                          className={`py-1.5 px-2 text-xs font-mono rounded transition-colors whitespace-nowrap ${
                            active
                              ? 'bg-sky-500/20 text-sky-300 font-semibold'
                              : 'text-slate-400 hover:text-slate-200'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[11px] text-slate-500">
                    YOLO11s-seg (+9.5 mAP) catches distant & angled cars much better; YOLO11n-seg runs faster on lower-end CPUs.
                  </p>
                </div>

                {/* Confidence Slider */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <label
                      htmlFor="conf-slider"
                      className="font-medium text-slate-300"
                    >
                      Vehicle Confidence Threshold
                    </label>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {config.confidenceThreshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="conf-slider"
                    type="range"
                    min={0.15}
                    max={0.8}
                    step={0.05}
                    value={config.confidenceThreshold}
                    onChange={(e) =>
                      onUpdateConfig({
                        confidenceThreshold: Number(e.target.value),
                      })
                    }
                    className="w-full accent-sky-400"
                  />
                  <p className="text-[11px] text-slate-500">
                    0.20–0.30 catches smaller distant cars while keeping masks clean.
                  </p>
                </div>

                {/* Mask Opacity Slider */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <label
                      htmlFor="alpha-slider"
                      className="font-medium text-slate-300"
                    >
                      Mask Blend Opacity (Stage 04–05)
                    </label>
                    <span className="font-mono text-sky-300 tabular-nums">
                      {Math.round(config.maskOpacity * 100)}%
                    </span>
                  </div>
                  <input
                    id="alpha-slider"
                    type="range"
                    min={0.2}
                    max={0.75}
                    step={0.02}
                    value={config.maskOpacity}
                    onChange={(e) =>
                      onUpdateConfig({ maskOpacity: Number(e.target.value) })
                    }
                    className="w-full accent-sky-400"
                  />
                </div>

                {/* Target COCO Classes */}
                <div className="space-y-2.5 pt-2 border-t border-slate-800/80">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-300">
                      Target Classes
                    </span>
                    <span className="font-mono text-slate-500">
                      {config.enabledClasses.length}/{ALL_CLASSES.length}
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    {ALL_CLASSES.map((cls) => {
                      const checked = config.enabledClasses.includes(cls);
                      return (
                        <label
                          key={cls}
                          className={`flex items-center justify-between px-3 py-2 rounded-md border text-xs cursor-pointer transition-colors ${
                            checked
                              ? 'bg-slate-800/80 border-slate-700 text-slate-100'
                              : 'bg-[#0B0F17] border-slate-800/70 text-slate-500'
                          }`}
                        >
                          <span className="inline-flex items-center gap-2">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleClass(cls)}
                              className="w-3.5 h-3.5 accent-sky-400"
                            />
                            {CLASS_LABELS[cls]}
                          </span>
                          <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                            #{COCO_CLASS_IDS[cls]}
                          </span>
                        </label>
                      );
                    })}
                  </div>
                </div>

                {/* Sync, License Plate & Overlay Toggles */}
                <div className="space-y-2.5 pt-2 border-t border-slate-800/80">
                  <span className="block text-xs font-medium text-slate-300">
                    Alignment, Plate & Overlay Options
                  </span>
                  <div className="space-y-2 text-xs text-slate-300">
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.frameLockedSync}
                        onChange={(e) =>
                          onUpdateConfig({ frameLockedSync: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Frame-locked masks (zero drift on moving cars)
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.enablePlateCapture}
                        onChange={(e) =>
                          onUpdateConfig({ enablePlateCapture: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-amber-400"
                      />
                      Run YOLOv9-T license plate capture + Fast-Plate-OCR
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showContours}
                        onChange={(e) =>
                          onUpdateConfig({ showContours: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Draw crisp silhouette outlines
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showLabels}
                        onChange={(e) =>
                          onUpdateConfig({ showLabels: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Show class, ID & plate tags
                    </label>
                    <label className="flex items-center gap-2.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={config.showTrails}
                        onChange={(e) =>
                          onUpdateConfig({ showTrails: e.target.checked })
                        }
                        className="w-3.5 h-3.5 accent-sky-400"
                      />
                      Show motion trails in Stage 05
                    </label>
                  </div>
                </div>
              </div>

              {/* Live Tracked Objects Table */}
              <div className="rounded-lg border border-slate-800 bg-[#111827] overflow-hidden">
                <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800">
                  <h2 className="text-sm font-semibold text-white">
                    {config.stage === 5 ? 'Tracked Vehicles' : 'Active Detections'}
                  </h2>
                  <span className="text-xs font-mono text-slate-400 tabular-nums">
                    {telemetry.activeObjects.length} in frame
                  </span>
                </div>

                {config.stage === 1 ? (
                  <div className="p-5 text-center space-y-2">
                    <p className="text-xs text-slate-400">
                      Stage 01 displays raw video frames without model inference.
                    </p>
                    <button
                      type="button"
                      onClick={() => onUpdateConfig({ stage: 5 })}
                      className="px-3 py-1.5 text-xs font-medium text-sky-300 bg-sky-500/10 hover:bg-sky-500/20 border border-sky-500/30 rounded-md transition-colors"
                    >
                      Jump to Stage 05 Tracking
                    </button>
                  </div>
                ) : telemetry.activeObjects.length === 0 ? (
                  <div className="p-5 text-center text-xs text-slate-400">
                    No vehicles match the active class filters and confidence threshold.
                  </div>
                ) : (
                  <div className="max-h-[280px] overflow-y-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="border-b border-slate-800/80 text-slate-500">
                          <th className="py-2 px-4 font-medium">
                            {config.stage === 5 ? 'ID' : 'Idx'}
                          </th>
                          <th className="py-2 px-2 font-medium">Class</th>
                          <th className="py-2 px-2 font-medium">Plate</th>
                          <th className="py-2 px-4 font-medium text-right">Conf</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/50">
                        {telemetry.activeObjects.map((obj) => {
                          const swatch =
                            config.stage === 2
                              ? CLASS_COLORS[obj.className].hex
                              : config.stage === 3
                                ? '#FFFFFF'
                                : getInstanceColor(
                                    config.stage === 5 ? obj.id : obj.frameIndex
                                  ).hex;
                          const plateText =
                            plateTextMapRef.current.get(obj.id) || obj.plate?.ocrText;

                          return (
                            <tr
                              key={obj.id}
                              className="hover:bg-slate-800/30 transition-colors"
                            >
                              <td className="py-2 px-4 font-mono tabular-nums text-slate-200 whitespace-nowrap">
                                <span className="inline-flex items-center gap-2">
                                  <span
                                    className="w-2.5 h-2.5 rounded-sm shrink-0 border border-white/20"
                                    style={{ backgroundColor: swatch }}
                                  />
                                  {config.stage === 5
                                    ? `#${obj.id}`
                                    : `${obj.frameIndex}`}
                                </span>
                              </td>
                              <td className="py-2 px-2 text-slate-300 capitalize">
                                {obj.className}
                              </td>
                              <td className="py-2 px-2 font-mono text-amber-300">
                                {plateText
                                  ? plateText
                                  : obj.plate
                                    ? 'Locked'
                                    : '—'}
                              </td>
                              <td className="py-2 px-4 font-mono text-right tabular-nums text-slate-300">
                                {(obj.confidence * 100).toFixed(0)}%
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
