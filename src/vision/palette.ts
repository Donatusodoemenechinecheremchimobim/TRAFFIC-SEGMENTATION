import { VehicleClass } from '../types/vision';

export interface RgbColor {
  r: number;
  g: number;
  b: number;
  hex: string;
  name: string;
}

// High-contrast, color-distinct instance palette inspired by the video's
// teal, sky blue, violet, amber, coral, and emerald vehicle masks.
export const INSTANCE_PALETTE: RgbColor[] = [
  { r: 45, g: 196, b: 190, hex: '#2DC4BE', name: 'Teal' },
  { r: 56, g: 161, b: 243, hex: '#38A1F3', name: 'Sky' },
  { r: 168, g: 112, b: 247, hex: '#A870F7', name: 'Violet' },
  { r: 245, g: 178, b: 52, hex: '#F5B234', name: 'Amber' },
  { r: 236, g: 88, b: 146, hex: '#EC5892', name: 'Rose' },
  { r: 52, g: 211, b: 124, hex: '#34D37C', name: 'Emerald' },
  { r: 249, g: 115, b: 82, hex: '#F97352', name: 'Coral' },
  { r: 99, g: 132, b: 255, hex: '#6384FF', name: 'Cobalt' },
];

export const CLASS_COLORS: Record<VehicleClass, RgbColor> = {
  car: { r: 56, g: 161, b: 243, hex: '#38A1F3', name: 'Sky' },
  bus: { r: 245, g: 178, b: 52, hex: '#F5B234', name: 'Amber' },
  truck: { r: 45, g: 196, b: 190, hex: '#2DC4BE', name: 'Teal' },
  motorcycle: { r: 236, g: 88, b: 146, hex: '#EC5892', name: 'Rose' },
  person: { r: 168, g: 112, b: 247, hex: '#A870F7', name: 'Violet' },
};

export function getInstanceColor(identity: number): RgbColor {
  const safeIdx = Math.abs(Math.floor(identity - 1)) % INSTANCE_PALETTE.length;
  return INSTANCE_PALETTE[safeIdx];
}

export function rgbaString(color: RgbColor, alpha: number): string {
  return `rgba(${color.r}, ${color.g}, ${color.b}, ${alpha.toFixed(3)})`;
}
