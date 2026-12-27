export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const exp = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const val = bytes / Math.pow(1024, exp);
  return `${val >= 100 || exp === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[exp]}`;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return 'n/a';
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 100) return `${ms.toFixed(1)} ms`;
  return `${Math.round(ms)} ms`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return 'n/a';
  const s = Math.max(0, seconds);
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return mins > 0 ? `${mins}:${rem.toFixed(0).padStart(2, '0')}` : `${rem.toFixed(1)}s`;
}

export function formatPct(val: number | null | undefined, digits = 1): string {
  if (val == null || !Number.isFinite(val)) return 'n/a';
  return `${(val * 100).toFixed(digits)}%`;
}

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function parseClassGroupsInput(raw: string): string[][] | 'all' | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.toLowerCase() === 'all') return 'all';
  const groups = trimmed
    .split('\n')
    .map((line) =>
      line
        .split(',')
        .map((c) => c.trim())
        .filter(Boolean),
    )
    .filter((g) => g.length > 0);
  return groups.length > 0 ? groups : null;
}

export function parseScalesPreset(preset: string): number[] {
  const vals = preset
    .split(',')
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isFinite(n) && n > 0);
  return vals.length > 0 ? vals : [1.0];
}
