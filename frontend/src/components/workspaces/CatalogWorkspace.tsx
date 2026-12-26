import { useMemo, useState } from 'react';
import { HardDrive, Loader2, Search } from 'lucide-react';
import { ApiError } from '../../api';
import type { CatalogModel, LoadedModel, LocalFile } from '../../types';
import { describeLocalFile } from '../../lib/modelFiles';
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

const FAMILIES = ['All', 'RF-DETR', 'D-FINE', 'Faster R-CNN', 'YOLOX', 'YOLOv9', 'YOLOv7', 'YOLOv4', 'YOLOv3'];

function getBarColor(family: string, isTop: boolean): { background: string; opacity?: number } {
  if (isTop) {
    return { background: 'var(--accent)' };
  }
  const fam = family.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (fam.includes('rfdetr')) {
    return { background: 'var(--optic)' };
  }
  if (fam.includes('dfine')) {
    return { background: 'var(--optic)', opacity: 0.62 };
  }
  if (fam.includes('fasterrcnn')) {
    return { background: 'var(--warning)' };
  }
  return { background: 'var(--peer)' };
}

interface CatalogWorkspaceProps {
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  onLoadModel: (payload: { model: string; weights?: string; device?: string }) => Promise<LoadedModel>;
  onSelectActiveAndInspect: (id: string) => void;
  onOpenModelManager: () => void;
  onCompleteModel: (path: string) => void;
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

export function CatalogWorkspace({
  catalogModels,
  localFiles,
  onLoadModel,
  onSelectActiveAndInspect,
  onOpenModelManager,
  onCompleteModel,
  onToast,
}: CatalogWorkspaceProps) {
  const [family, setFamily] = useState('All');
  const [search, setSearch] = useState('');
  const [metric, setMetric] = useState<SortMetric>('voc_ap');
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [hoveredModel, setHoveredModel] = useState<string | null>(null);

  const filteredModels = useMemo(() => {
    const q = search.trim().toLowerCase();
    const famNorm = family.toLowerCase().replace(/[^a-z0-9]/g, '');
    return catalogModels
      .filter((m) => {
        if (family !== 'All' && !m.family.toLowerCase().replace(/[^a-z0-9]/g, '').includes(famNorm)) {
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
        onCompleteModel(payload.weights || payload.model);
      } else {
        onToast('error', err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setBusyKey(null);
    }
  }

  const ownFiles = useMemo(() => localFiles.filter((f) => !f.standard), [localFiles]);

  return (
    <div className="h-full flex flex-col overflow-hidden bg-[var(--bg-canvas)]">
      {/* Fixed Top Filter Strip */}
      <div className="shrink-0 px-5 py-3 bg-[var(--bg-chrome)] border-b border-[var(--border)] flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1">
          {FAMILIES.map((fam) => {
            const active = fam === family;
            return (
              <button
                key={fam}
                type="button"
                onClick={() => setFamily(fam)}
                className={`h-7 px-2.5 rounded-[5px] text-[12px] font-medium border transition-colors ${
                  active
                    ? 'bg-[var(--accent)] border-[var(--accent)] text-[var(--accent-ink)] font-semibold'
                    : 'bg-[var(--bg-well)] border-[var(--border)] text-[var(--ink-secondary)] hover:text-[var(--ink)] hover:border-[var(--border-strong)]'
                }`}
              >
                {fam}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative">
            <Search
              size={13}
              strokeWidth={1.7}
              className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--ink-muted)]"
            />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter models..."
              className="odii-input h-8 rounded-[6px] pl-8 pr-2.5 text-[12px] w-52"
            />
          </div>

          <select
            value={metric}
            onChange={(e) => setMetric(e.target.value as SortMetric)}
            className="odii-select h-8 rounded-[6px] px-2.5 text-[12px]"
            aria-label="Sort benchmark metric"
          >
            {(Object.entries(METRIC_LABELS) as Array<[SortMetric, string]>).map(([k, label]) => (
              <option key={k} value={k}>Sort: {label}</option>
            ))}
          </select>

          <span className="hidden 2xl:inline text-[11px] font-mono text-[var(--ink-muted)] pl-1">
            CPU / MPS verified · CUDA untested
          </span>
        </div>
      </div>

      {/* Main Scrollable 2-Column Workbench */}
      <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4">
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_440px] gap-5 items-start max-w-[1600px] mx-auto">
          {/* Left Primary Column: Local ONNX + Built-in Catalog Table */}
          <div className="min-w-0 space-y-4">
            <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-3.5 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-[13px] font-semibold flex items-center gap-2 text-[var(--ink)]">
                  <HardDrive size={14} strokeWidth={1.7} className="text-[var(--optic)]" />
                  <span>Your models</span>
                  <span className="font-mono text-[11px] font-normal text-[var(--ink-muted)] tabular-nums">
                    ({ownFiles.length})
                  </span>
                </h2>
                <button
                  type="button"
                  onClick={onOpenModelManager}
                  className="odii-btn-primary h-7 px-2.5 rounded-[6px] text-[11.5px] shrink-0"
                >
                  Load your model
                </button>
              </div>
              {ownFiles.length === 0 ? (
                <p className="text-[12px] text-[var(--ink-secondary)] leading-snug">
                  Models you put in the weights or output folder appear here.
                </p>
              ) : (
                <ul className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                  {ownFiles.map((f) => {
                    const key = `local:${f.path}`;
                    return (
                      <li
                        key={f.path}
                        title={f.path}
                        className="flex items-center justify-between gap-2.5 px-3 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)]"
                      >
                        <div className="min-w-0">
                          <div className="font-mono text-[11.5px] font-semibold truncate text-[var(--ink)]">
                            {f.name}
                          </div>
                          <div className="text-[11px] text-[var(--ink-muted)] tabular-nums truncate">
                            {f.problem ? "Can't be opened directly" : describeLocalFile(f)}
                          </div>
                        </div>
                        {f.problem ? (
                          <InfoTip label={`Why ${f.name} can't be opened`} text={f.problem} />
                        ) : (
                          <button
                            type="button"
                            disabled={busyKey !== null}
                            aria-label={`Load ${f.name}`}
                            onClick={() =>
                              f.needs.length > 0
                                ? onCompleteModel(f.path)
                                : void handleLoad(key, { model: f.path })
                            }
                            className="odii-btn-secondary h-7 px-2.5 rounded-[6px] text-[11.5px] shrink-0 flex items-center gap-1"
                          >
                            {busyKey === key ? <Loader2 size={12} className="animate-spin" /> : 'Load'}
                          </button>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}
            </section>

            {/* Built-in Catalog Table */}
            <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] overflow-hidden">
              <div className="px-4 py-2.5 border-b border-[var(--border-subtle)] flex items-center justify-between gap-3 bg-[var(--bg-panel)]">
                <h2 className="text-[14px] font-semibold text-[var(--ink)] flex items-center gap-2">
                  <span>Built-in catalog</span>
                  <span className="font-mono text-[11.5px] font-normal text-[var(--ink-muted)] tabular-nums">
                    ({filteredModels.length})
                  </span>
                </h2>
                <span className="2xl:hidden text-[11px] font-mono text-[var(--ink-muted)]">
                  CPU / MPS verified · CUDA untested
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-[12px] border-collapse">
                  <thead className="bg-[var(--bg-chrome)] border-b border-[var(--border)] text-[var(--ink-muted)]">
                    <tr>
                      <th className="text-left font-medium px-4 py-2">Model</th>
                      <th className="text-right font-medium px-3 py-2">Input</th>
                      <th className="text-left font-medium px-3 py-2">NMS</th>
                      <th className="text-right font-medium px-3 py-2">AP</th>
                      <th className="text-right font-medium px-3 py-2">AP50</th>
                      <th className="text-left font-medium px-3 py-2">Status</th>
                      <th className="text-right font-medium px-4 py-2">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {filteredModels.map((m) => {
                      const key = `cat:${m.name}`;
                      const isHovered = hoveredModel === m.name;
                      const dotColor = m.local_ready
                        ? 'var(--success)'
                        : m.auto_download
                          ? 'var(--optic)'
                          : 'var(--border-control)';
                      const statusLabel = m.local_ready
                        ? 'Cached'
                        : m.auto_download
                          ? 'HF download'
                          : 'Local path';

                      return (
                        <tr
                          key={m.name}
                          onMouseEnter={() => setHoveredModel(m.name)}
                          onMouseLeave={() => setHoveredModel(null)}
                          className={`transition-colors ${
                            isHovered ? 'bg-[var(--bg-hover)]' : 'hover:bg-[var(--bg-hover)]/60'
                          }`}
                        >
                          <td className="px-4 py-2">
                            <div className="flex items-center gap-2 min-w-0">
                              <span className="font-mono text-[12px] font-semibold text-[var(--ink)]">
                                {m.name}
                              </span>
                              <span
                                className={`text-[10.5px] px-1.5 py-0.5 rounded-[4px] whitespace-nowrap font-medium ${
                                  m.family.toLowerCase().replace(/[^a-z0-9]/g, '').includes('rfdetr') ||
                                  m.family.toLowerCase().replace(/[^a-z0-9]/g, '').includes('dfine')
                                    ? 'bg-[var(--optic-soft)] text-[var(--optic)]'
                                    : 'bg-[var(--bg-well)] text-[var(--ink-secondary)]'
                                }`}
                              >
                                {m.family}
                              </span>
                            </div>
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                            {m.input_size ?? 'dyn'}
                          </td>
                          <td className="px-3 py-2 font-mono text-[11.5px] text-[var(--ink-secondary)]">
                            {m.nms}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums font-semibold text-[var(--ink)]">
                            {m.voc_ap !== null ? m.voc_ap.toFixed(1) : 'n/a'}
                          </td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                            {m.voc_ap50 !== null ? m.voc_ap50.toFixed(1) : 'n/a'}
                          </td>
                          <td className="px-3 py-2">
                            <span className="inline-flex items-center gap-1.5 text-[11.5px] text-[var(--ink-secondary)] whitespace-nowrap">
                              <span
                                className="w-1.5 h-1.5 rounded-full shrink-0"
                                style={{ background: dotColor }}
                              />
                              {statusLabel}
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
                                  weights: m.default_weights || m.local_paths[0] || undefined,
                                });
                              }}
                              className="odii-btn-secondary h-7 px-2.5 rounded-[6px] text-[11.5px] inline-flex items-center gap-1"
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

          {/* Right Sticky Benchmark Column */}
          {chartModels.length > 0 && (
            <aside className="xl:sticky xl:top-0 rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-4 space-y-3">
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="inline-flex items-center gap-1.5 text-[14px] font-semibold text-[var(--ink)]">
                    <span>Accuracy on Pascal VOC</span>
                    <InfoTip
                      label="About Pascal VOC accuracy chart"
                      text="Reference benchmark measured with odii eval on all 4,952 VOC2007 test images. Use the sort dropdown to compare small, medium, large, or exported ONNX AP."
                    />
                  </h2>
                  <span className="font-mono text-[10.5px] px-2 py-0.5 rounded-[4px] bg-[var(--bg-well)] text-[var(--ink-secondary)] font-medium">
                    {METRIC_LABELS[metric]}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] text-[var(--ink-muted)]">
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-[7px] h-[7px] rounded-[1px] bg-[var(--accent)]" />
                    Leader
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-[7px] h-[7px] rounded-[1px] bg-[var(--optic)]" />
                    RF-DETR / D-FINE
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-[7px] h-[7px] rounded-[1px] bg-[var(--peer)]" />
                    YOLO
                  </span>
                  {chartModels.some((m) => m.family === 'fasterrcnn') && (
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-[7px] h-[7px] rounded-[1px] bg-[var(--warning)]" />
                      Faster R-CNN
                    </span>
                  )}
                </div>
              </div>

              <div className="space-y-1.5 pt-1">
                {chartModels.map((m, idx) => {
                  const value = m[metric] ?? 0;
                  const pct = Math.max(4, (value / maxMetric) * 100);
                  const isTop = idx === 0;
                  const isHovered = hoveredModel === m.name;
                  const barStyle = getBarColor(m.family, isTop);

                  return (
                    <div
                      key={m.name}
                      onMouseEnter={() => setHoveredModel(m.name)}
                      onMouseLeave={() => setHoveredModel(null)}
                      className={`grid grid-cols-[170px_1fr_38px] items-center gap-2.5 px-1.5 py-0.5 -mx-1.5 rounded-[4px] transition-colors cursor-default ${
                        isHovered ? 'bg-[var(--bg-hover)]' : ''
                      }`}
                    >
                      <span
                        title={m.name}
                        className={`font-mono text-[11.5px] truncate ${
                          isTop || isHovered ? 'text-[var(--ink)] font-semibold' : 'text-[var(--ink-secondary)]'
                        }`}
                      >
                        {m.name}
                      </span>
                      <div className="h-[10px] w-full rounded-[2px] bg-[var(--bg-well)] overflow-hidden">
                        <div
                          className="h-full rounded-[2px] transition-[width] duration-200"
                          style={{
                            width: `${pct}%`,
                            background: barStyle.background,
                            opacity: barStyle.opacity,
                          }}
                        />
                      </div>
                      <span
                        className={`font-mono tabular-nums text-[11.5px] text-right ${
                          isTop ? 'font-bold text-[var(--ink)]' : 'font-medium text-[var(--ink-secondary)]'
                        }`}
                      >
                        {value.toFixed(1)}
                      </span>
                    </div>
                  );
                })}
              </div>

              <p className="pt-2 border-t border-[var(--border-subtle)] text-[11px] text-[var(--ink-muted)] leading-snug">
                4,952 VOC2007 test images measured with odii eval (M5 CoreML/MPS). Higher is better.
              </p>
            </aside>
          )}
        </div>
      </div>
    </div>
  );
}
