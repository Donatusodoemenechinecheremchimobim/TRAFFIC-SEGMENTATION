export type PipelineStage = 1 | 2 | 3 | 4 | 5;

export type VehicleClass = 'car' | 'bus' | 'truck' | 'motorcycle' | 'person';

export type InputSource = 'simulation' | 'upload' | 'webcam';

export type LinuxDistro = 'ubuntu' | 'arch' | 'fedora';

export type ComputeBackend = 'cuda' | 'rocm' | 'cpu';

export type YoloModel =
  | 'yolo11n-seg.pt'
  | 'yolo11s-seg.pt'
  | 'yolo11m-seg.pt'
  | 'yolov8n-seg.pt';

export type TrackerType = 'bytetrack.yaml' | 'botsort.yaml';

export interface StageMeta {
  id: PipelineStage;
  code: string;
  shortTitle: string;
  title: string;
  summary: string;
  cvOperation: string;
}

export const PIPELINE_STAGES: StageMeta[] = [
  {
    id: 1,
    code: '01',
    shortTitle: 'Original',
    title: 'Original Video',
    summary:
      'Decode raw frames from a street video file or /dev/video0 webcam stream using OpenCV VideoCapture.',
    cvOperation: 'cv2.VideoCapture(source)',
  },
  {
    id: 2,
    code: '02',
    shortTitle: 'Detection',
    title: 'Vehicle & Plate Detection',
    summary:
      'Run YOLO11n-seg for vehicles + YOLOv9-T end-to-end neural license plate detection on every frame.',
    cvOperation: 'yolo11n-seg + yolo-v9-t-license-plates',
  },
  {
    id: 3,
    code: '03',
    shortTitle: 'Binary Mask',
    title: 'Binary Segmentation Mask',
    summary:
      'Decode YOLO11 32-prototype masks into crisp white vehicle silhouettes on a pure black background.',
    cvOperation: 'sigmoid(coeffs @ protos) > 0.5',
  },
  {
    id: 4,
    code: '04',
    shortTitle: 'Instance Seg',
    title: 'Instance Segmentation',
    summary:
      'Blend pixel-exact colored instance masks with crisp silhouette contours directly over each vehicle.',
    cvOperation: 'out[sel] = out[sel]*0.58 + color*0.42',
  },
  {
    id: 5,
    code: '05',
    shortTitle: 'Tracking & Plates',
    title: 'Tracking & Plate Capture',
    summary:
      'Lock persistent vehicle IDs across frames, auto-crop crisp HD license plates, and read them via neural Fast-Plate-OCR.',
    cvOperation: 'model.track(persist=True) + fast-alpr',
  },
];

export const COCO_CLASS_IDS: Record<VehicleClass, number> = {
  person: 0,
  car: 2,
  motorcycle: 3,
  bus: 5,
  truck: 7,
};

export const CLASS_LABELS: Record<VehicleClass, string> = {
  car: 'Car',
  bus: 'Bus',
  truck: 'Truck',
  motorcycle: 'Motorcycle',
  person: 'Person',
};

export interface InstanceMask {
  width: number;
  height: number;
  /** 1 byte per pixel (0 = background, 255 = vehicle foreground) aligned strictly to bbox */
  data: Uint8Array;
}

export interface PlateCandidate {
  bbox: [number, number, number, number]; // [x, y, w, h] in canvas coordinates
  score: number;
  sharpness: number;
  ocrText?: string | null;
  ocrConfidence?: number;
  simulatedText?: string;
}

export interface PlateCaptureRecord {
  trackId: number;
  className: VehicleClass;
  vehicleConfidence: number;
  plateText: string | null;
  plateConfidence: number;
  cropDataUrl: string;
  sharpness: number;
  capturedAtSec: number;
  capturedLabel: string;
  plateAreaPx: number;
}

export interface Detection {
  className: VehicleClass;
  confidence: number;
  bbox: [number, number, number, number]; // [x, y, width, height] in canvas coordinates
  polygon: [number, number][];
  mask?: InstanceMask;
  plate?: PlateCandidate;
}

export interface TrackedObject extends Detection {
  id: number;
  frameIndex: number;
  centroid: [number, number];
  trail: [number, number][];
  speedPxPerSec: number;
  ageFrames: number;
}

export type TrackingMode = 'vehicles' | 'hands';

export type HandGesture =
  | 'Open Palm'
  | 'Closed Fist'
  | 'Pinch'
  | 'Pointing'
  | 'Peace'
  | 'Thumbs Up'
  | 'Three'
  | 'Four'
  | 'Rock'
  | 'Hand';

export interface HandLandmarkPoint {
  x: number; // canvas x in px
  y: number; // canvas y in px
  z: number; // relative depth from MediaPipe
}

export interface TrackedHand {
  handIndex: number;
  handedness: 'Left' | 'Right';
  score: number;
  landmarks: HandLandmarkPoint[]; // 21 landmarks in canvas coordinates
  bbox: [number, number, number, number]; // [x, y, w, h] in canvas coordinates
  gesture: HandGesture;
  fingersUp: number;
  pinchDistancePx: number;
  isPinching: boolean;
  indexTipTrail: [number, number][];
}

export const HAND_STAGES: StageMeta[] = [
  {
    id: 1,
    code: '01',
    shortTitle: 'Original',
    title: 'Original Webcam Feed',
    summary:
      'Raw webcam frames captured via OpenCV VideoCapture(0) or browser getUserMedia.',
    cvOperation: 'cv2.VideoCapture(0)',
  },
  {
    id: 2,
    code: '02',
    shortTitle: 'Hand Box',
    title: 'Palm & Hand Detection',
    summary:
      'Locate each hand with bounding boxes, Left/Right handedness, and detection confidence.',
    cvOperation: 'HandLandmarker.detect_for_video()',
  },
  {
    id: 3,
    code: '03',
    shortTitle: 'Skeleton Mask',
    title: 'Isolated 21-Point Skeleton',
    summary:
      'Render pure high-contrast bone connections and 21 articulated hand joints on a black canvas.',
    cvOperation: 'HAND_CONNECTIONS on np.zeros_like(frame)',
  },
  {
    id: 4,
    code: '04',
    shortTitle: 'Landmarks',
    title: '21-Landmark Skeleton Overlay',
    summary:
      'Overlay color-coded finger bones, 21 3D joint nodes, and live thumb-to-index pinch geometry.',
    cvOperation: 'draw_landmarks(frame, hand_landmarks)',
  },
  {
    id: 5,
    code: '05',
    shortTitle: 'Gestures & Trails',
    title: 'Live Gestures & Fingertip Trails',
    summary:
      'Classify hand poses (Pinch, Open Palm, Peace, Fist, Point, Thumbs Up) with smooth fingertip trails.',
    cvOperation: 'classify_gesture(landmarks) + deque(trail)',
  },
];

export interface PipelineConfig {
  trackingMode: TrackingMode;
  stage: PipelineStage;
  confidenceThreshold: number;
  maskOpacity: number;
  showContours: boolean;
  showLabels: boolean;
  showTrails: boolean;
  enablePlateCapture: boolean;
  frameLockedSync: boolean;
  maxHands: number;
  mirrorWebcam: boolean;
  showLandmarkIndices: boolean;
  enabledClasses: VehicleClass[];
  model: YoloModel;
  tracker: TrackerType;
  distro: LinuxDistro;
  backend: ComputeBackend;
  saveOutputVideo: boolean;
  videoInputPath: string;
}

export interface FrameTelemetry {
  fps: number;
  frameCount: number;
  activeObjects: TrackedObject[];
  activeHands: TrackedHand[];
  totalUniqueIds: number;
  inferenceMs: number;
  resolution: [number, number];
}
