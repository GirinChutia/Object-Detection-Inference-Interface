import { useMemo, useState } from 'react';
import { HardDrive, Loader2, Search } from 'lucide-react';
import { ApiError } from '../../api';
import type { CatalogModel, LoadedModel, LocalFile } from '../../types';
import { formatBytes } from '../../lib/format';
import { InfoTip } from '../InfoTip';

type SortMetric = 'voc_ap' | 'voc_ap50' | 'voc_aps' | 'voc_apm' | 'voc_apl' | 'voc_export_ap';

const METRIC_LABELS: Record<SortMetric, string> = {
  voc_ap: 'AP',
  voc_ap50: 'AP50',
  voc_aps: 'APs (small)',
  voc_apm: 'APm (medium)',
  voc_apl: 'APl (large)',
  voc_export_ap: 'Export AP',
};

const FAMILIES = ['All', 'RF-DETR', 'D-FINE', 'YOLOX', 'YOLOv9', 'YOLOv7', 'YOLOv4', 'YOLOv3'];

interface CatalogWorkspaceProps {
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  onLoadModel: (payload: { model: string; weights?: string; device?: string }) => Promise<LoadedModel>;
  onSelectActiveAndInspect: (id: string) => void;
  onOpenModelManager: () => void;
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

export function CatalogWorkspace({
  catalogModels,
  localFiles,
  onLoadModel,
  onSelectActiveAndInspect,
  onOpenModelManager,
  onToast,
}: CatalogWorkspaceProps) {
  const [family, setFamily] = useState('All');
  const [search, setSearch] = useState('');
  const [metric, setMetric] = useState<SortMetric>('voc_ap');
  const [busyKey, setBusyKey] = useState<string | null>(null);

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    const famNorm = family.toLowerCase().replace(/-/g, '');
    return catalogModels
      .filter((m) => {
        if (family !== 'All' && !m.family.toLowerCase().replace(/-/g, '').includes(famNorm)) {
          return false;
        }
        if (q && !`${m.name} ${m.family} ${m.nms}`.toLowerCase().includes(q)) {
          return false;
        }
        return true;
      })
      .sort((a, b) => (b[metric] ?? -1) - (a[metric] ?? -1));
  }, [catalogModels, family, search, metric]);

  const chartModels = useMemo(
    () => filteredModels.filter((m) => typeof m[metric] === 'number'),
    [filteredModels, metric],
  );

  const maxMetric = useMemo(
    () => Math.max(10, ...chartModels.map((m) => m[metric] ?? 0)),
    [chartModels, metric],
  );

  async function handleLoad(key: string, payload: { model: string; weights?: string }) {
    setBusyKey(key);
    try {
      const loaded = await onLoadModel(payload);
      onSelectActiveAndInspect(loaded.id);
      onToast('success', `Loaded ${loaded.label}`);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'TRUST_REQUIRED') {
        onOpenModelManager();
        onToast('info', 'Confirm checkpoint trust in Model Manager to load this file.');
      } else {
        onToast('error', err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setBusyKey(null);
    }
  }

  const standaloneOnnx = useMemo(
    () => localFiles.filter((f) => f.kind === 'onnx' || f.kind === 'bundle'),
    [localFiles],
  );

  return (
    <div className="h-full overflow-y-auto bg-[var(--bg-canvas)] p-5">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Filter Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1">
            {FAMILIES.map((fam) => {
              const active = fam === family;
              return (
                <button
                  key={fam}
                  type="button"
                  onClick={() => setFamily(fam)}
                  className={`px-2.5 py-1 rounded-[4px] text-[12px] font-medium border transition-colors ${
                    active
                      ? 'bg-[var(--accent)] border-[var(--accent)] text-[var(--accent-ink)]'
                      : 'bg-[var(--bg-panel)] border-[var(--border)] text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                  }`}
                >
                  {fam}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <div className="relative">
              <Search size={13} strokeWidth={1.7} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter models..."
                className="odii-input pl-8 pr-2.5 py-1.5 text-[12px] w-44"
              />
            </div>

            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value as SortMetric)}
              className="odii-input px-2.5 py-1.5 text-[12px]"
              aria-label="Sort benchmark metric"
            >
              {(Object.entries(METRIC_LABELS) as Array<[SortMetric, string]>).map(([k, label]) => (
                <option key={k} value={k}>Sort: {label}</option>
              ))}
            </select>
          </div>
        </div>

        {/* VOC2007 Accuracy Chart (faithful to assets/accuracy.svg) */}
        {chartModels.length > 0 && (
          <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-5">
            <div className="mb-4">
              <h2 className="inline-flex items-center gap-1.5 text-[17px] font-bold tracking-[-0.01em]">
                <span>Accuracy on Pascal VOC ({METRIC_LABELS[metric]})</span>
                <InfoTip
                  label="About Pascal VOC accuracy chart"
                  text="Reference benchmark measured with odii eval on all 4,952 VOC2007 test images. Use the sort dropdown to compare small, medium, large, or exported ONNX AP."
                />
              </h2>
              <p className="text-[12.5px] text-[var(--ink-muted)] mt-0.5">
                Measured on all 4,952 VOC2007 test images with odii eval (M5 CoreML/MPS). Higher is better.
              </p>
            </div>

            <div className="space-y-2">
              {chartModels.map((m, idx) => {
                const value = m[metric] ?? 0;
                const pct = Math.max(4, (value / maxMetric) * 100);
                const isTop = idx === 0;
                return (
                  <div
                    key={m.name}
                    className="grid grid-cols-[120px_90px_1fr_44px] sm:grid-cols-[150px_100px_1fr_48px] items-center gap-3 text-[12.5px]"
                  >
                    <span className="text-[var(--ink)] font-medium truncate">{m.family}</span>
                    <span className="font-mono text-[12px] text-[var(--ink-muted)] text-right truncate">
                      {m.name}
                    </span>
                    <div className="h-[18px] w-full flex items-center">
                      <div
                        className="h-full rounded-r-[4px] transition-[width] duration-200"
                        style={{
                          width: `${pct}%`,
                          background: isTop ? 'var(--accent)' : 'var(--peer)',
                        }}
                      />
                    </div>
                    <span
                      className={`font-mono tabular-nums text-[12.5px] ${
                        isTop ? 'font-bold text-[var(--ink)]' : 'text-[var(--ink-secondary)]'
                      }`}
                    >
                      {value.toFixed(1)}
                    </span>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {/* Standalone local ONNX & bundles */}
        {standaloneOnnx.length > 0 && (
          <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-4 space-y-3">
            <h2 className="text-[14px] font-semibold flex items-center gap-2">
              <HardDrive size={15} strokeWidth={1.7} className="text-[var(--accent)]" />
              <span>Discovered ONNX models &amp; bundles ({standaloneOnnx.length})</span>
              <InfoTip
                label="About discovered local models"
                text="Standalone .onnx files and exported ODII bundle folders found in your workspace output and weights directories. Ready to load torch-free."
              />
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
              {standaloneOnnx.map((f) => {
                const key = `local:${f.path}`;
                return (
                  <div
                    key={f.path}
                    className="flex items-center justify-between gap-2.5 px-3 py-2.5 rounded-[4px] bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                  >
                    <div className="min-w-0">
                      <div className="font-mono text-[12px] font-semibold truncate">{f.name}</div>
                      <div className="text-[11px] font-mono text-[var(--ink-muted)] tabular-nums truncate">
                        {f.kind} {formatBytes(f.size_bytes)}
                      </div>
                    </div>
                    <button
                      type="button"
                      disabled={busyKey !== null}
                      onClick={() => void handleLoad(key, { model: f.path })}
                      className="odii-btn-secondary px-2.5 py-1 text-[11.5px] shrink-0 flex items-center gap-1"
                    >
                      {busyKey === key ? <Loader2 size={12} className="animate-spin" /> : 'Load'}
                    </button>
                  </div>
                );
              })}
            </div>
          </section>
        )}

        {/* Built-in catalog table */}
        <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] overflow-hidden">
          <div className="px-4 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between">
            <h2 className="inline-flex items-center gap-1.5 text-[14px] font-semibold">
              <span>Built-in catalog ({filteredModels.length})</span>
              <InfoTip
                label="About built-in model catalog"
                text="Pre-registered ODII architectures with input resolution, NMS behavior, VOC2007 metrics, and whether weights are cached locally."
              />
            </h2>
            <span className="text-[11.5px] text-[var(--ink-muted)]">
              cpu/mps verified, cuda untested
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-[12px] border-collapse">
              <thead className="bg-[var(--bg-chrome)] border-b border-[var(--border)] text-[var(--ink-muted)]">
                <tr>
                  <th className="text-left font-medium px-4 py-2">Model</th>
                  <th className="text-left font-medium px-3 py-2">Family</th>
                  <th className="text-right font-medium px-3 py-2">Input</th>
                  <th className="text-left font-medium px-3 py-2">NMS</th>
                  <th className="text-right font-medium px-3 py-2">AP</th>
                  <th className="text-right font-medium px-3 py-2">AP50</th>
                  <th className="text-left font-medium px-3 py-2">Availability</th>
                  <th className="text-right font-medium px-4 py-2">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {filteredModels.map((m) => {
                  const key = `cat:${m.name}`;
                  const readyLabel = m.local_ready
                    ? 'Ready locally'
                    : m.auto_download
                      ? 'Auto-download HF'
                      : 'Provide weights';
                  const badgeStyle = m.local_ready
                    ? 'bg-[var(--success-soft)] text-[var(--success)] border-[var(--success)]/40'
                    : m.auto_download
                      ? 'bg-[var(--peer-soft)] text-[var(--ink-secondary)] border-[var(--peer)]/40'
                      : 'bg-[var(--bg-well)] text-[var(--ink-muted)] border-[var(--border)]';
                  return (
                    <tr key={m.name} className="hover:bg-[var(--bg-hover)]/60 transition-colors">
                      <td className="px-4 py-2 font-mono font-semibold text-[var(--ink)]">
                        {m.name}
                      </td>
                      <td className="px-3 py-2 text-[var(--ink-secondary)]">{m.family}</td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                        {m.input_size ?? 'dyn'}
                      </td>
                      <td className="px-3 py-2 font-mono text-[11.5px] text-[var(--ink-secondary)]">
                        {m.nms}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums font-semibold">
                        {m.voc_ap !== null ? m.voc_ap.toFixed(1) : 'n/a'}
                      </td>
                      <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                        {m.voc_ap50 !== null ? m.voc_ap50.toFixed(1) : 'n/a'}
                      </td>
                      <td className="px-3 py-2">
                        <span className={`inline-block text-[11px] font-medium px-2 py-0.5 rounded-full border ${badgeStyle}`}>
                          {readyLabel}
                        </span>
                      </td>
                      <td className="px-4 py-2 text-right">
                        <button
                          type="button"
                          disabled={busyKey !== null}
                          onClick={() => {
                            if (!m.local_ready && !m.auto_download) {
                              onOpenModelManager();
                              return;
                            }
                            void handleLoad(key, {
                              model: m.name,
                              weights: m.auto_download ? undefined : m.local_paths[0],
                            });
                          }}
                          className="odii-btn-secondary px-2.5 py-1 text-[11.5px] inline-flex items-center gap-1"
                        >
                          {busyKey === key ? <Loader2 size={12} className="animate-spin" /> : 'Load'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
