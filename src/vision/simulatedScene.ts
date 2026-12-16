import { Detection, VehicleClass } from '../types/vision';

type BodyStyle = 'sedan' | 'suv' | 'bus' | 'truck' | 'motorcycle' | 'person';

interface SimAgent {
  uid: number;
  style: BodyStyle;
  className: VehicleClass;
  lane: number; // 0 = far sidewalk, 1 = far westbound, 2 = mid westbound, 3 = near eastbound, 4 = foreground eastbound
  x: number;
  y: number;
  speed: number;
  direction: 1 | -1;
  scale: number;
  bodyColor: string;
  trimColor: string;
  confidence: number;
  phase: number;
  plateText?: string;
}

const SAMPLE_PLATES = [
  '8XTR421',
  '7KLP902',
  '9MNV318',
  '6BHD540',
  '8WZQ119',
  '5JRC804',
  '9PLM267',
  '7VFG635',
  '8DKS492',
];

const CAR_PAINTS = [
  { body: '#CBD5E1', trim: '#64748B' }, // Silver metallic
  { body: '#1E293B', trim: '#0F172A' }, // Obsidian black
  { body: '#334155', trim: '#1E293B' }, // Slate grey
  { body: '#991B1B', trim: '#450A0A' }, // Deep crimson
  { body: '#1D4ED8', trim: '#1E3A8A' }, // Sapphire
  { body: '#E2E8F0', trim: '#94A3B8' }, // Pearl white
  { body: '#3F6212', trim: '#1A2E05' }, // Forest olive
];

const BUS_PAINTS = [
  { body: '#D97706', trim: '#78350F' }, // Transit amber/gold
  { body: '#0F766E', trim: '#134E4A' }, // Metro teal
  { body: '#B91C1C', trim: '#7F1D1D' }, // Muni crimson
];

const TRUCK_PAINTS = [
  { body: '#E2E8F0', trim: '#475569' }, // Cargo white
  { body: '#475569', trim: '#1E293B' }, // Freight slate
];

interface LaneSpec {
  y: number;
  direction: 1 | -1;
  scale: number;
  baseSpeed: number;
  allowed: BodyStyle[];
}

const LANES: LaneSpec[] = [
  { y: 278, direction: 1, scale: 0.52, baseSpeed: 32, allowed: ['person'] },
  { y: 316, direction: -1, scale: 0.72, baseSpeed: 108, allowed: ['sedan', 'suv', 'bus', 'truck'] },
  { y: 368, direction: -1, scale: 0.88, baseSpeed: 132, allowed: ['sedan', 'suv', 'motorcycle'] },
  { y: 428, direction: 1, scale: 1.05, baseSpeed: 148, allowed: ['sedan', 'suv', 'truck', 'bus'] },
  { y: 492, direction: 1, scale: 1.24, baseSpeed: 178, allowed: ['sedan', 'suv', 'motorcycle'] },
];

// Normalized 2D silhouette polygons (facing right, centered horizontally around 0,
// bottom at y=0, height going negative). Transformed cleanly per agent!
const SILHOUETTES: Record<BodyStyle, [number, number][]> = {
  sedan: [
    [-76, -8],
    [-78, -22],
    [-72, -31],
    [-46, -35],
    [-26, -53],
    [18, -54],
    [42, -36],
    [72, -31],
    [78, -19],
    [76, -8],
    [56, -4],
    [46, 0],
    [32, 0],
    [22, -6],
    [-24, -6],
    [-34, 0],
    [-48, 0],
    [-58, -5],
  ],
  suv: [
    [-82, -8],
    [-84, -30],
    [-78, -56],
    [-64, -66],
    [24, -66],
    [44, -44],
    [78, -38],
    [84, -22],
    [82, -8],
    [60, -4],
    [50, 0],
    [34, 0],
    [24, -7],
    [-26, -7],
    [-36, 0],
    [-52, 0],
    [-62, -5],
  ],
  bus: [
    [-128, -9],
    [-130, -76],
    [-124, -84],
    [118, -84],
    [128, -74],
    [130, -14],
    [124, -8],
    [86, -4],
    [76, 0],
    [58, 0],
    [48, -8],
    [-52, -8],
    [-62, 0],
    [-80, 0],
    [-90, -6],
  ],
  truck: [
    [-112, -10],
    [-112, -82],
    [36, -82],
    [38, -68],
    [78, -68],
    [94, -44],
    [108, -36],
    [110, -12],
    [92, -6],
    [82, 0],
    [66, 0],
    [56, -9],
    [-46, -9],
    [-56, 0],
    [-74, 0],
    [-84, -8],
  ],
  motorcycle: [
    [-36, -6],
    [-34, -22],
    [-14, -30],
    [2, -46],
    [18, -44],
    [26, -28],
    [36, -12],
    [28, 0],
    [14, 0],
    [6, -9],
    [-10, -9],
    [-18, 0],
    [-30, 0],
  ],
  person: [
    [-10, 0],
    [-12, -28],
    [-15, -52],
    [-9, -62],
    [-7, -76],
    [0, -82],
    [8, -76],
    [9, -62],
    [14, -50],
    [11, -26],
    [10, 0],
    [2, 0],
    [0, -24],
    [-3, 0],
  ],
};

function styleToClass(style: BodyStyle): VehicleClass {
  if (style === 'sedan' || style === 'suv') return 'car';
  return style;
}

function getAgentDimensions(style: BodyStyle): { w: number; h: number } {
  switch (style) {
    case 'bus':
      return { w: 260, h: 84 };
    case 'truck':
      return { w: 222, h: 82 };
    case 'suv':
      return { w: 168, h: 66 };
    case 'sedan':
      return { w: 156, h: 54 };
    case 'motorcycle':
      return { w: 72, h: 46 };
    case 'person':
      return { w: 30, h: 82 };
  }
}

/**
 * Deterministic-yet-organic 60fps urban street traffic simulator modeled after
 * the downtown intersection footage in the user's tutorial video.
 * Supplies crisp visual frames AND exact ground-truth vehicle polygons so
 * Stages 01-05 work immediately at 60fps with zero setup friction.
 */
export class TrafficSimulator {
  public readonly width = 960;
  public readonly height = 540;
  private agents: SimAgent[] = [];
  private nextUid = 1;
  private elapsed = 0;
  private spawnCooldowns = [0.2, 0.1, 0.3, 0.1, 0.2];

  constructor() {
    this.seedInitialTraffic();
  }

  public reset(): void {
    this.agents = [];
    this.nextUid = 1;
    this.elapsed = 0;
    this.seedInitialTraffic();
  }

  private seedInitialTraffic(): void {
    // Populate an active, realistic downtown scene immediately on frame 1
    this.spawnAgent(0, 220, 'person');
    this.spawnAgent(0, 690, 'person');
    this.spawnAgent(1, 760, 'bus');
    this.spawnAgent(1, 310, 'sedan');
    this.spawnAgent(2, 540, 'suv');
    this.spawnAgent(2, 140, 'sedan');
    this.spawnAgent(3, 210, 'suv');
    this.spawnAgent(3, 660, 'truck');
    this.spawnAgent(4, 390, 'sedan');
  }

  private spawnAgent(laneIndex: number, overrideX?: number, overrideStyle?: BodyStyle): void {
    const lane = LANES[laneIndex];
    const style =
      overrideStyle ?? lane.allowed[Math.floor(Math.random() * lane.allowed.length)];
    const dims = getAgentDimensions(style);
    const halfW = (dims.w * lane.scale) / 2;
    const startX =
      overrideX !== undefined
        ? overrideX
        : lane.direction === 1
          ? -halfW - 30
          : this.width + halfW + 30;

    // Avoid spawning on top of another vehicle in the same lane
    const minSpacing = dims.w * lane.scale * 1.45 + 70;
    const crowded = this.agents.some(
      (a) => a.lane === laneIndex && Math.abs(a.x - startX) < minSpacing
    );
    if (crowded && overrideX === undefined) return;

    const palette =
      style === 'bus'
        ? BUS_PAINTS
        : style === 'truck'
          ? TRUCK_PAINTS
          : CAR_PAINTS;
    const paint = palette[this.nextUid % palette.length];

    this.agents.push({
      uid: this.nextUid++,
      style,
      className: styleToClass(style),
      lane: laneIndex,
      x: startX,
      y: lane.y + (Math.random() * 4 - 2),
      speed: lane.baseSpeed * (0.9 + Math.random() * 0.22),
      direction: lane.direction,
      scale: lane.scale,
      bodyColor: paint.body,
      trimColor: paint.trim,
      confidence: Number((0.83 + Math.random() * 0.14).toFixed(2)),
      phase: Math.random() * Math.PI * 2,
      plateText:
        style !== 'person'
          ? SAMPLE_PLATES[this.nextUid % SAMPLE_PLATES.length]
          : undefined,
    });
  }

  public step(dtSeconds: number): void {
    this.elapsed += dtSeconds;

    // Update positions with gentle car-following spacing per lane
    for (const agent of this.agents) {
      let desiredSpeed = agent.speed;
      const myHalf = (getAgentDimensions(agent.style).w * agent.scale) / 2;

      for (const other of this.agents) {
        if (other.uid === agent.uid || other.lane !== agent.lane) continue;
        const dx = (other.x - agent.x) * agent.direction;
        const otherHalf = (getAgentDimensions(other.style).w * other.scale) / 2;
        const gap = dx - myHalf - otherHalf;
        if (gap > 0 && gap < 90) {
          desiredSpeed = Math.min(desiredSpeed, other.speed * (gap / 90));
        }
      }

      agent.x += desiredSpeed * agent.direction * dtSeconds;
    }

    // Remove exited agents
    this.agents = this.agents.filter((a) => a.x > -300 && a.x < this.width + 300);

    // Spawn replacements smoothly
    for (let i = 0; i < LANES.length; i++) {
      this.spawnCooldowns[i] -= dtSeconds;
      if (this.spawnCooldowns[i] <= 0) {
        this.spawnAgent(i);
        this.spawnCooldowns[i] = i === 0 ? 4.5 + Math.random() * 3.5 : 1.7 + Math.random() * 2.1;
      }
    }
  }

  public renderScene(ctx: CanvasRenderingContext2D): void {
    const W = this.width;
    const H = this.height;

    // 1. Overcast coastal downtown sky
    const skyGrad = ctx.createLinearGradient(0, 0, 0, 250);
    skyGrad.addColorStop(0, '#94A3B8');
    skyGrad.addColorStop(0.55, '#CBD5E1');
    skyGrad.addColorStop(1, '#DCE4EE');
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, W, 250);

    // 2. Downtown office towers & classic urban facades
    const buildings = [
      { x: 0, w: 120, h: 245, color: '#64748B', win: '#94A3B8' },
      { x: 112, w: 150, h: 255, color: '#475569', win: '#7D8FA3' },
      { x: 255, w: 135, h: 230, color: '#78716C', win: '#A8A29E' },
      { x: 382, w: 180, h: 260, color: '#525F72', win: '#8B9BB0' },
      { x: 554, w: 145, h: 225, color: '#6B7280', win: '#9CA3AF' },
      { x: 692, w: 165, h: 250, color: '#3F4B5D', win: '#72829A' },
      { x: 848, w: 120, h: 240, color: '#57534E', win: '#8D867E' },
    ];

    for (const b of buildings) {
      const top = 262 - b.h;
      ctx.fillStyle = b.color;
      ctx.fillRect(b.x, top, b.w, b.h);

      // Architectural window grid
      ctx.fillStyle = b.win;
      for (let wy = top + 14; wy < 238; wy += 18) {
        for (let wx = b.x + 10; wx < b.x + b.w - 14; wx += 16) {
          ctx.fillRect(wx, wy, 9, 10);
        }
      }

      // Ground-level storefront awning & glass
      ctx.fillStyle = '#1E293B';
      ctx.fillRect(b.x + 4, 232, b.w - 8, 30);
    }

    // 3. Street trees along the sidewalk curb
    const treeXs = [70, 215, 360, 510, 675, 830];
    for (const tx of treeXs) {
      ctx.fillStyle = '#44403C';
      ctx.fillRect(tx - 3, 218, 6, 46);
      ctx.fillStyle = '#2F4F3E';
      ctx.beginPath();
      ctx.arc(tx, 206, 26, 0, Math.PI * 2);
      ctx.arc(tx - 16, 214, 18, 0, Math.PI * 2);
      ctx.arc(tx + 17, 213, 19, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#3B634D';
      ctx.beginPath();
      ctx.arc(tx - 4, 200, 16, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Concrete sidewalk & curb
    ctx.fillStyle = '#94A3B8';
    ctx.fillRect(0, 260, W, 28);
    ctx.fillStyle = '#64748B';
    ctx.fillRect(0, 286, W, 5);

    // 5. Asphalt street surface
    const roadGrad = ctx.createLinearGradient(0, 290, 0, H);
    roadGrad.addColorStop(0, '#374151');
    roadGrad.addColorStop(0.5, '#2E3644');
    roadGrad.addColorStop(1, '#232A35');
    ctx.fillStyle = roadGrad;
    ctx.fillRect(0, 290, W, H - 290);

    // Subtle zebra crosswalk stripes on left side
    ctx.fillStyle = 'rgba(226, 232, 240, 0.28)';
    for (let cy = 304; cy < H - 14; cy += 26) {
      ctx.fillRect(92, cy, 48, 12);
    }

    // Dashed white lane dividers
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([28, 24]);
    for (const ly of [340, 456]) {
      ctx.beginPath();
      ctx.moveTo(0, ly);
      ctx.lineTo(W, ly);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Double yellow center divider between westbound & eastbound traffic
    ctx.fillStyle = 'rgba(234, 179, 8, 0.65)';
    ctx.fillRect(0, 391, W, 3);
    ctx.fillRect(0, 398, W, 3);

    // 6. Draw agents back-to-front by lane depth
    const sorted = [...this.agents].sort((a, b) => a.y - b.y);
    for (const agent of sorted) {
      this.drawAgent(ctx, agent);
    }
  }

  private drawAgent(ctx: CanvasRenderingContext2D, agent: SimAgent): void {
    const poly = this.getAgentPolygon(agent);

    ctx.save();
    ctx.translate(agent.x, agent.y);
    ctx.scale(agent.direction * agent.scale, agent.scale);

    // Soft ground contact shadow
    const dims = getAgentDimensions(agent.style);
    ctx.fillStyle = 'rgba(10, 14, 22, 0.45)';
    ctx.beginPath();
    ctx.ellipse(0, 1, dims.w * 0.46, 7, 0, 0, Math.PI * 2);
    ctx.fill();

    if (agent.style === 'person') {
      // Pedestrian silhouette with subtle walk swing
      const swing = Math.sin(this.elapsed * 6 + agent.phase) * 4;
      ctx.fillStyle = '#1E293B';
      ctx.fillRect(-7 + swing * 0.4, -30, 5, 30);
      ctx.fillRect(2 - swing * 0.4, -30, 5, 30);
      ctx.fillStyle = agent.bodyColor;
      ctx.beginPath();
      ctx.roundRect(-11, -60, 22, 34, 6);
      ctx.fill();
      ctx.fillStyle = '#E2C6B0';
      ctx.beginPath();
      ctx.arc(0, -72, 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }

    // Body silhouette fill
    const rawPoly = SILHOUETTES[agent.style];
    ctx.beginPath();
    rawPoly.forEach(([px, py], i) => {
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.closePath();
    ctx.fillStyle = agent.bodyColor;
    ctx.fill();
    ctx.strokeStyle = agent.trimColor;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Vehicle-specific windows, headlights, and wheels
    if (agent.style === 'sedan') {
      ctx.fillStyle = '#1E293B';
      ctx.beginPath();
      ctx.moveTo(-40, -34);
      ctx.lineTo(-22, -50);
      ctx.lineTo(14, -50);
      ctx.lineTo(36, -34);
      ctx.closePath();
      ctx.fill();

      // Pillar & highlights
      ctx.strokeStyle = agent.bodyColor;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(-4, -51);
      ctx.lineTo(-4, -33);
      ctx.stroke();

      // Headlight & taillight
      ctx.fillStyle = '#FEF08A';
      ctx.fillRect(70, -28, 7, 6);
      ctx.fillStyle = '#EF4444';
      ctx.fillRect(-77, -27, 6, 6);

      this.drawWheel(ctx, -41, -7, 13);
      this.drawWheel(ctx, 39, -7, 13);
    } else if (agent.style === 'suv') {
      ctx.fillStyle = '#1E293B';
      ctx.fillRect(-70, -59, 88, 22);
      ctx.beginPath();
      ctx.moveTo(18, -59);
      ctx.lineTo(39, -37);
      ctx.lineTo(18, -37);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = agent.bodyColor;
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(-36, -61);
      ctx.lineTo(-36, -36);
      ctx.moveTo(-4, -61);
      ctx.lineTo(-4, -36);
      ctx.stroke();

      ctx.fillStyle = '#FEF08A';
      ctx.fillRect(75, -34, 7, 8);
      ctx.fillStyle = '#EF4444';
      ctx.fillRect(-83, -34, 6, 9);

      this.drawWheel(ctx, -44, -8, 15);
      this.drawWheel(ctx, 42, -8, 15);
    } else if (agent.style === 'bus') {
      // Panoramic transit windows
      ctx.fillStyle = '#1E293B';
      for (let wx = -118; wx <= 92; wx += 36) {
        ctx.fillRect(wx, -73, 30, 26);
      }
      // Route stripe
      ctx.fillStyle = 'rgba(255,255,255,0.75)';
      ctx.fillRect(-128, -36, 256, 5);
      // Headlight & brake light
      ctx.fillStyle = '#FEF08A';
      ctx.fillRect(121, -24, 7, 8);
      ctx.fillStyle = '#EF4444';
      ctx.fillRect(-129, -28, 5, 10);

      this.drawWheel(ctx, -71, -9, 16);
      this.drawWheel(ctx, 67, -9, 16);
    } else if (agent.style === 'truck') {
      // Cargo box ribs
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.25)';
      ctx.lineWidth = 1.5;
      for (let rx = -92; rx < 30; rx += 22) {
        ctx.beginPath();
        ctx.moveTo(rx, -80);
        ctx.lineTo(rx, -14);
        ctx.stroke();
      }
      // Cab window
      ctx.fillStyle = '#1E293B';
      ctx.beginPath();
      ctx.moveTo(46, -63);
      ctx.lineTo(75, -63);
      ctx.lineTo(88, -42);
      ctx.lineTo(46, -42);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = '#FEF08A';
      ctx.fillRect(102, -26, 7, 7);
      this.drawWheel(ctx, -65, -9, 15);
      this.drawWheel(ctx, 74, -9, 15);
    } else if (agent.style === 'motorcycle') {
      ctx.fillStyle = '#0F172A';
      ctx.beginPath();
      ctx.arc(8, -44, 7, 0, Math.PI * 2);
      ctx.fill();
      this.drawWheel(ctx, -23, -8, 10);
      this.drawWheel(ctx, 21, -8, 10);
    }

    // Draw crisp miniature bumper license plate on simulated vehicles
    if (agent.plateText && agent.style !== 'motorcycle') {
      ctx.save();
      ctx.scale(agent.direction, 1); // keep text un-mirrored
      const plateX = agent.direction === 1 ? 30 : -62;
      const plateY = -20;
      ctx.fillStyle = '#F8FAFC';
      ctx.fillRect(plateX, plateY, 34, 11);
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 0.8;
      ctx.strokeRect(plateX, plateY, 34, 11);
      ctx.fillStyle = '#1D4ED8';
      ctx.fillRect(plateX, plateY, 34, 2.2);
      ctx.fillStyle = '#0F172A';
      ctx.font = '700 6.5px "JetBrains Mono", monospace';
      ctx.fillText(agent.plateText, plateX + 2.5, plateY + 9);
      ctx.restore();
    }

    ctx.restore();
    void poly;
  }

  private drawWheel(ctx: CanvasRenderingContext2D, x: number, y: number, r: number): void {
    ctx.fillStyle = '#0F172A';
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#94A3B8';
    ctx.beginPath();
    ctx.arc(x, y, r * 0.48, 0, Math.PI * 2);
    ctx.fill();
  }

  private getAgentPolygon(agent: SimAgent): [number, number][] {
    const raw = SILHOUETTES[agent.style];
    return raw.map(([px, py]) => [
      agent.x + px * agent.direction * agent.scale,
      agent.y + py * agent.scale,
    ]);
  }

  public getDetections(
    enabledClasses: VehicleClass[],
    minConfidence: number
  ): Detection[] {
    const detections: Detection[] = [];

    for (const agent of this.agents) {
      if (!enabledClasses.includes(agent.className)) continue;
      // Add tiny realistic confidence jitter (±0.01)
      const jitter = Math.sin(this.elapsed * 2 + agent.uid) * 0.01;
      const conf = Math.min(0.99, Math.max(0.15, agent.confidence + jitter));
      if (conf < minConfidence) continue;

      const poly = this.getAgentPolygon(agent);
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (const [px, py] of poly) {
        if (px < minX) minX = px;
        if (py < minY) minY = py;
        if (px > maxX) maxX = px;
        if (py > maxY) maxY = py;
      }

      // Skip mostly off-screen vehicles
      if (maxX < 8 || minX > this.width - 8) continue;

      const clampedX = Math.max(0, minX);
      const clampedY = Math.max(0, minY);
      const clampedW = Math.min(this.width, maxX) - clampedX;
      const clampedH = Math.min(this.height, maxY) - clampedY;
      if (clampedW < 10 || clampedH < 10) continue;

      const plateW = Math.max(28, 34 * agent.scale);
      const plateH = Math.max(10, 11 * agent.scale);
      const plateX =
        agent.direction === 1
          ? agent.x + 30 * agent.scale
          : agent.x - 62 * agent.scale;
      const plateY = agent.y - 20 * agent.scale;

      detections.push({
        className: agent.className,
        confidence: conf,
        bbox: [clampedX, clampedY, clampedW, clampedH],
        polygon: poly,
        plate:
          agent.plateText && agent.style !== 'motorcycle'
            ? {
                bbox: [plateX, plateY, plateW, plateH],
                score: 0.94,
                sharpness: 38 * agent.scale,
                simulatedText: agent.plateText,
              }
            : undefined,
      });
    }

    return detections;
  }
}
