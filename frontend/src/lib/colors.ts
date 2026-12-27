// Brand mint. Reserved for the selected box, single-color mode, and the first zone vertex.
export const BRAND_MINT = '#a5e6be';

// Class colors for boxes on photos. Each reaches at least 8:1 against the dark label
// ink (#0c0f11). Greens are left out so that a class never looks like the selected box.
export const CLASS_PALETTE = [
  '#f8bd40', // amber
  '#ff9d85', // coral
  '#69c6fa', // sky
  '#f393ae', // rose
  '#f0e060', // lemon
  '#62d5e1', // cyan
  '#c2a8f1', // lilac
  '#8fabf7', // periwinkle
  '#f5b483', // apricot
  '#b8c4d0', // pewter
  '#dacb93', // sand
  '#e58fd3', // orchid
];

export const TRACK_PALETTE = [
  '#ff9d85', // coral
  '#69c6fa', // sky
  '#f0e060', // lemon
  '#c2a8f1', // lilac
  '#f8bd40', // amber
  '#62d5e1', // cyan
  '#f393ae', // rose
  '#b8c4d0', // pewter
  '#f5b483', // apricot
  '#8fabf7', // periwinkle
];

export function getClassColor(classId: number, mode: 'class' | 'single'): string {
  if (mode === 'single') {
    return BRAND_MINT;
  }
  const idx = Math.abs(Math.floor(classId)) % CLASS_PALETTE.length;
  return CLASS_PALETTE[idx];
}

export function getTrackColor(trackId: number): string {
  const idx = Math.abs(Math.floor(trackId)) % TRACK_PALETTE.length;
  return TRACK_PALETTE[idx];
}

export function getContrastInk(hex: string): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  const toLin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const L = 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
  return L > 0.22 ? '#0c0f11' : '#ebedef';
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
