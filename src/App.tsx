import { useCallback, useState } from 'react';
import { PipelineConfig } from './types/vision';
import { PipelineStudio } from './components/PipelineStudio';

const INITIAL_CONFIG: PipelineConfig = {
  trackingMode: 'vehicles',
  stage: 5,
  confidenceThreshold: 0.25,
  maskOpacity: 0.42,
  showContours: true,
  showLabels: true,
  showTrails: true,
  enablePlateCapture: true,
  frameLockedSync: true,
  enabledClasses: ['car', 'bus', 'truck', 'motorcycle'],
  maxHands: 2,
  mirrorWebcam: true,
  showLandmarkIndices: false,
  model: 'yolo11s-seg.pt',
  tracker: 'bytetrack.yaml',
  distro: 'ubuntu',
  backend: 'cuda',
  saveOutputVideo: false,
  videoInputPath: 'traffic.mp4',
};

export default function App() {
  const [config, setConfig] = useState<PipelineConfig>(INITIAL_CONFIG);

  const handleUpdateConfig = useCallback((patch: Partial<PipelineConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-[#0B0F17] text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-[#0B0F17]/95 backdrop-blur-sm">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          <span className="text-base font-bold tracking-tight text-white whitespace-nowrap shrink-0">
            Cherem Final
          </span>
        </div>
      </header>

      <main className="flex-1">
        <PipelineStudio config={config} onUpdateConfig={handleUpdateConfig} />
      </main>
    </div>
  );
}
