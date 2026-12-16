/* Classic Web Worker for MediaPipe 21-Landmark Hand Tracking (XNNPACK SIMD CPU)
 * Runs completely off the main UI thread so webcam video and controls stay at 60 FPS
 * and avoids Linux Chrome WebGL2 delegate_graph_context crashes completely.
 */

// Suppress benign Emscripten TFLite INFO logs routed to console.error
const _origConsoleError = console.error.bind(console);
console.error = (...args) => {
  const first = typeof args[0] === 'string' ? args[0] : '';
  if (
    first.includes('INFO: Created TensorFlow Lite XNNPACK delegate') ||
    first.startsWith('INFO: Created TensorFlow Lite') ||
    first.includes('GL version:')
  ) {
    return;
  }
  _origConsoleError(...args);
};

importScripts('/mediapipe/vision_bundle.js');

let landmarker = null;
let currentMaxHands = 2;
let lastTimestampMs = 0;

async function initLandmarker(maxHands) {
  if (landmarker) {
    if (currentMaxHands !== maxHands) {
      await landmarker.setOptions({ numHands: maxHands });
      currentMaxHands = maxHands;
    }
    return;
  }

  const fileset = await Vision.FilesetResolver.forVisionTasks('/mediapipe/wasm');
  landmarker = await Vision.HandLandmarker.createFromOptions(fileset, {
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
  currentMaxHands = maxHands;
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === 'init') {
    try {
      await initLandmarker(msg.maxHands || 2);
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err && err.message ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'setMaxHands') {
    try {
      const next = msg.maxHands || 2;
      if (landmarker && currentMaxHands !== next) {
        await landmarker.setOptions({ numHands: next });
        currentMaxHands = next;
      }
    } catch {
      // Ignore option update error
    }
    return;
  }

  if (msg.type === 'infer') {
    const bitmap = msg.bitmap;
    const id = msg.id;
    try {
      if (!landmarker || !bitmap) {
        self.postMessage({
          type: 'result',
          id,
          landmarks: [],
          handedness: [],
          inferenceMs: 0,
        });
        return;
      }

      const t0 = performance.now();
      const ts = Math.max(lastTimestampMs + 1, Math.round(t0));
      lastTimestampMs = ts;

      const res = landmarker.detectForVideo(bitmap, ts);
      const inferenceMs = performance.now() - t0;

      const landmarks = (res.landmarks || []).map((hand) =>
        hand.map((p) => [p.x, p.y, p.z])
      );
      const handedness = (res.handedness || []).map((cats) => {
        const top = cats && cats[0];
        return {
          name: top && top.categoryName ? top.categoryName : 'Right',
          score: top && typeof top.score === 'number' ? top.score : 0.9,
        };
      });

      self.postMessage({
        type: 'result',
        id,
        landmarks,
        handedness,
        inferenceMs,
      });
    } catch (err) {
      self.postMessage({
        type: 'result',
        id,
        landmarks: [],
        handedness: [],
        inferenceMs: 0,
        error: err && err.message ? err.message : String(err),
      });
    } finally {
      if (bitmap && typeof bitmap.close === 'function') {
        bitmap.close();
      }
    }
    return;
  }

  if (msg.type === 'dispose') {
    if (landmarker) {
      try {
        landmarker.close();
      } catch {
        // Ignore cleanup errors
      }
      landmarker = null;
    }
  }
};
