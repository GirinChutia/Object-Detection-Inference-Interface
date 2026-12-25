// Harmonious optical class palette tuned for dark charcoal stage contrast.
// Vermilion (#e4572e) is reserved for ODII signature mode, active selection, and candidate-only diff.
export const CLASS_PALETTE = [
  '#e4572e', // vermilion
  '#5aa09a', // optical teal
  '#e9a83b', // amber ochre
  '#7ba77c', // sage green
  '#d97b66', // terracotta coral
  '#6c97c2', // slate steel
  '#c99768', // warm brass
  '#8c9e6c', // olive moss
  '#b58399', // muted plum
  '#78a9b8', // sea glass
  '#d48d4d', // burnt sienna
  '#949eb0', // cool pewter
];

export const TRACK_PALETTE = [
  '#e4572e',
  '#5aa09a',
  '#e9a83b',
  '#73b088',
  '#ff8a65',
  '#6c97c2',
  '#d99b66',
  '#8fb8a8',
  '#c77f70',
  '#a5b574',
];

export function getClassColor(classId: number, mode: 'class' | 'vermilion'): string {
  if (mode === 'vermilion') {
    return '#e4572e';
  }
  const idx = Math.abs(Math.floor(classId)) % CLASS_PALETTE.length;
  return CLASS_PALETTE[idx];
}

export function getTrackColor(trackId: number): string {
  const idx = Math.abs(Math.floor(trackId)) % TRACK_PALETTE.length;
  return TRACK_PALETTE[idx];
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
