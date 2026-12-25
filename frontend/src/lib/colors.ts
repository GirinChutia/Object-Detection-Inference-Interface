export const SIGNAL_ORANGE = '#ff6b2b';

// Perceptually uniform OKLCH class palette calibrated for dark graphite ink (#0c0f11) tags
// and high contrast on optical photography. Signal Orange (#ff6b2b) is reserved for vermilion
// signature mode, active selection focus, and candidate-only diff overlays.
export const CLASS_PALETTE = [
  '#f8bd40', // optical amber      (oklch 0.830 0.150 82)  - 11.36:1 vs #0c0f11
  '#67dba7', // optical mint       (oklch 0.810 0.130 162) - 11.29:1 vs #0c0f11
  '#69c6fa', // optical sky        (oklch 0.790 0.115 235) - 10.18:1 vs #0c0f11
  '#f393ae', // rose quartz        (oklch 0.770 0.120 2)   -  8.83:1 vs #0c0f11
  '#b1e070', // chartreuse lime    (oklch 0.850 0.150 128) - 12.67:1 vs #0c0f11
  '#62d5e1', // laser cyan         (oklch 0.810 0.105 205) - 11.16:1 vs #0c0f11
  '#c2a8f1', // soft lilac         (oklch 0.780 0.105 300) -  9.36:1 vs #0c0f11
  '#8fabf7', // periwinkle         (oklch 0.750 0.115 268) -  8.59:1 vs #0c0f11
  '#f5b483', // warm apricot       (oklch 0.820 0.100 58)  - 10.80:1 vs #0c0f11
  '#6bcbbc', // seafoam teal       (oklch 0.780 0.095 182) - 10.03:1 vs #0c0f11
  '#dacb93', // brass sand         (oklch 0.840 0.075 95)  - 11.91:1 vs #0c0f11
  '#e58fd3', // orchid             (oklch 0.760 0.135 335) -  8.47:1 vs #0c0f11
];

export const TRACK_PALETTE = [
  '#ff6b2b', // signal orange
  '#69c6fa', // optical sky
  '#67dba7', // optical mint
  '#f8bd40', // optical amber
  '#f393ae', // rose quartz
  '#c2a8f1', // soft lilac
  '#b1e070', // chartreuse lime
  '#62d5e1', // laser cyan
  '#f5b483', // warm apricot
  '#8fabf7', // periwinkle
];

export function getClassColor(classId: number, mode: 'class' | 'vermilion'): string {
  if (mode === 'vermilion') {
    return SIGNAL_ORANGE;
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
