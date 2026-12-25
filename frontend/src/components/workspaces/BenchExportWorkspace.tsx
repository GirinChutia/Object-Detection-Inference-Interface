import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Check, CheckCircle2, Copy, FileCode2, FileJson, Gauge, Loader2, Package, Play, ShieldAlert } from 'lucide-react';
import { exportModel, runBench } from '../../api';
import type {
  BenchResponse,
  BenchResultRow,
  ExportModelResponse,
  LoadedModel,
  MediaItem,
} from '../../types';
import { formatBytes, formatMs } from '../../lib/format';

interface BenchExportWorkspaceProps {
  loadedModels: LoadedModel[];
  activeModel: LoadedModel | null;
  onOpenModelManager: () => void;
  onQuickLoadModel: (payload: { model: string; device?: string }) => Promise<LoadedModel>;
  onSelectActiveModel: (id: string) => void;
  samples: MediaItem[];
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

function getBenchRows(report: BenchResponse['report']): BenchResultRow[] {
  if (Array.isArray(report.results)) return report.results;
  return [];
}

function asNum(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function BenchExportWorkspace({
  loadedModels,
  activeModel,
  onOpenModelManager,
  onQuickLoadModel,
  onSelectActiveModel,
  samples,
  onToast,
}: BenchExportWorkspaceProps) {
  const imageSamples = useMemo(() => samples.filter((s) => s.kind === 'image'), [samples]);
  const torchModels = useMemo(() => loadedModels.filter((m) => m.is_torch), [loadedModels]);

  // Bench state
  const [benchModelId, setBenchModelId] = useState('');
  const [enhancer, setEnhancer] = useState<'none' | 'tiled' | 'tta'>('none');
  const [benchSampleId, setBenchSampleId] = useState('');
  const [batchRaw, setBatchRaw] = useState('1');
  const [warmup, setWarmup] = useState(3);
  const [runs, setRuns] = useState(20);
  const [benching, setBenching] = useState(false);
  const [benchResult, setBenchResult] = useState<BenchResponse['report'] | null>(null);

  // Export state
  const [exportModelId, setExportModelId] = useState('');
  const [outDir, setOutDir] = useState('');
  const [opset, setOpset] = useState(17);
  const [half, setHalf] = useState(false);
  const [verify, setVerify] = useState(true);
  const [forceFixed, setForceFixed] = useState(false);
  const [verifySampleId, setVerifySampleId] = useState('');
  const [exporting, setExporting] = useState(false);
  const [exportResult, setExportResult] = useState<ExportModelResponse | null>(null);
  const [loadingExported, setLoadingExported] = useState(false);
  const [copiedServe, setCopiedServe] = useState(false);

  useEffect(() => {
    const valid = loadedModels.some((m) => m.id === benchModelId);
    if (!valid) {
      setBenchModelId((activeModel || loadedModels[0])?.id ?? '');
    }
  }, [activeModel, loadedModels, benchModelId]);

  useEffect(() => {
    const valid = torchModels.some((m) => m.id === exportModelId);
    if (!valid) {
      setExportModelId(torchModels[0]?.id ?? '');
    }
  }, [torchModels, exportModelId]);

  const selectedExportModel = torchModels.find((m) => m.id === exportModelId) || null;

  useEffect(() => {
    if (!selectedExportModel) return;
    const slug = selectedExportModel.label.replace(/[^a-zA-Z0-9._-]+/g, '-').toLowerCase();
    setOutDir(`output/ui_exports/${slug}-bundle`);
    if (!selectedExportModel.supports_half) {
      setHalf(false);
    }
  }, [selectedExportModel?.id]);

  async function handleRunBench(e: React.FormEvent) {
    e.preventDefault();
    if (!benchModelId) {
      onToast('error', 'Load a model to run profiling.');
      return;
    }
    const batchSizes = batchRaw
      .split(',')
      .map((s) => parseInt(s.trim(), 10))
      .filter((n) => Number.isFinite(n) && n > 0);
    setBenching(true);
    try {
      const res = await runBench({
        model_id: benchModelId,
        source_kind: benchSampleId ? 'sample' : undefined,
        source_id: benchSampleId || undefined,
        enhancer: enhancer === 'none' ? null : enhancer,
        batch_sizes: batchSizes.length > 0 ? batchSizes : [1],
        runs,
        warmup,
      });
      setBenchResult(res.report);
      onToast('success', 'Benchmark finished');
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setBenching(false);
    }
  }

  async function handleExportModel(e: React.FormEvent) {
    e.preventDefault();
    if (!exportModelId || !outDir.trim()) {
      onToast('error', 'Select a PyTorch model and output directory.');
      return;
    }
    setExporting(true);
    setExportResult(null);
    try {
      const res = await exportModel({
        model_id: exportModelId,
        out_dir: outDir.trim(),
        opset,
        half,
        verify,
        force_fixed_size: forceFixed,
        verify_source_kind: verify && verifySampleId ? 'sample' : undefined,
        verify_source_id: verify && verifySampleId ? verifySampleId : undefined,
      });
      setExportResult(res);
      onToast('success', `Exported bundle to ${res.out_dir}`);
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Export failed');
    } finally {
      setExporting(false);
    }
  }

  async function handleLoadExported() {
    if (!exportResult) return;
    setLoadingExported(true);
    try {
      const loaded = await onQuickLoadModel({ model: exportResult.out_dir });
      onSelectActiveModel(loaded.id);
      onToast('success', `Loaded exported bundle ${loaded.label}`);
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Failed to load exported bundle');
    } finally {
      setLoadingExported(false);
    }
  }

  const benchRows = benchResult ? getBenchRows(benchResult) : [];
  const envInfo = (benchResult?.env || {}) as Record<string, unknown>;
  const hasAnyStages = benchRows.some(
    (r) => asNum(r.pre_ms) !== null || asNum(r.model_ms) !== null || asNum(r.post_ms) !== null,
  );
  const maxTotalMs = Math.max(
    1,
    ...benchRows.map((r) => {
      const pre = asNum(r.pre_ms) ?? 0;
      const mod = asNum(r.model_ms) ?? 0;
      const post = asNum(r.post_ms) ?? 0;
      return asNum(r.mean_ms) ?? pre + mod + post;
    }),
  );

  const primaryBenchRow = benchRows[0] ?? null;
  const primaryTotal = primaryBenchRow
    ? (asNum(primaryBenchRow.mean_ms) ??
      ((asNum(primaryBenchRow.pre_ms) ?? 0) +
        (asNum(primaryBenchRow.model_ms) ?? 0) +
        (asNum(primaryBenchRow.post_ms) ?? 0)))
    : null;
  const primaryP50 = primaryBenchRow ? asNum(primaryBenchRow.p50_ms) : null;
  const primaryP95 = primaryBenchRow ? asNum(primaryBenchRow.p95_ms) : null;
  const primaryFps = primaryBenchRow
    ? (asNum(primaryBenchRow.fps) ?? (primaryTotal && primaryTotal > 0 ? 1000 / primaryTotal : null))
    : null;
  const primaryRss = primaryBenchRow ? asNum(primaryBenchRow.peak_rss_mib) : null;

  const serveCommand = exportResult ? `odii serve ${exportResult.out_dir} --port 8080` : '';
  const shaVal =
    exportResult?.manifest && typeof exportResult.manifest.sha256 === 'string'
      ? exportResult.manifest.sha256.slice(0, 12)
      : exportResult?.manifest && typeof exportResult.manifest.onnx_sha256 === 'string'
        ? exportResult.manifest.onnx_sha256.slice(0, 12)
        : null;

  return (
    <div className="h-full grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-[var(--border)] bg-[var(--bg-canvas)] overflow-hidden">
      {/* LEFT COLUMN: LATENCY & MEMORY PROFILER */}
      <section className="flex flex-col min-h-0 overflow-hidden">
        {/* Top Config Panel */}
        <div className="shrink-0 p-5 bg-[var(--bg-panel)] border-b border-[var(--border)] space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-[15px] font-semibold flex items-center gap-2 text-[var(--ink)]">
                <Gauge size={16} strokeWidth={1.7} className="text-[var(--accent)]" />
                <span>Latency &amp; memory profiler</span>
              </h2>
              <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
                Profiles preprocess, model forward, postprocess, and peak RSS with odii.bench.
              </p>
            </div>
            {loadedModels.length === 0 && (
              <button
                type="button"
                onClick={onOpenModelManager}
                className="odii-btn-secondary h-7 px-2.5 text-[11.5px] shrink-0"
              >
                Load model
              </button>
            )}
          </div>

          <form onSubmit={handleRunBench} className="space-y-3">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Model</label>
                <select
                  value={benchModelId}
                  onChange={(e) => setBenchModelId(e.target.value)}
                  className="odii-select h-8 w-full px-2.5 text-[12px] font-mono"
                >
                  {loadedModels.length === 0 && <option value="">No model loaded</option>}
                  {loadedModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.label} ({m.device})</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Enhancer</label>
                <select
                  value={enhancer}
                  onChange={(e) => setEnhancer(e.target.value as 'none' | 'tiled' | 'tta')}
                  className="odii-select h-8 w-full px-2.5 text-[12px]"
                >
                  <option value="none">None (single pass)</option>
                  <option value="tiled">Tiled</option>
                  <option value="tta">TTA</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Batch sizes</label>
                <input
                  type="text"
                  value={batchRaw}
                  onChange={(e) => setBatchRaw(e.target.value)}
                  placeholder="1,4"
                  className="odii-input h-8 w-full px-2.5 text-[12px] font-mono tabular-nums"
                />
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Warmup</label>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={warmup}
                  onChange={(e) => setWarmup(Number(e.target.value))}
                  className="odii-input h-8 w-full px-2.5 text-[12px] font-mono tabular-nums"
                />
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Runs</label>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={runs}
                  onChange={(e) => setRuns(Number(e.target.value))}
                  className="odii-input h-8 w-full px-2.5 text-[12px] font-mono tabular-nums"
                />
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Sample</label>
                <select
                  value={benchSampleId}
                  onChange={(e) => setBenchSampleId(e.target.value)}
                  className="odii-select h-8 w-full px-2 text-[12px]"
                >
                  <option value="">Default</option>
                  {imageSamples.map((s) => (
                    <option key={s.id} value={s.id}>{s.name}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="pt-0.5">
              <button
                type="submit"
                disabled={benching || loadedModels.length === 0}
                className="odii-btn-primary h-8 px-3.5 rounded-[6px] text-[12.5px] inline-flex items-center gap-1.5"
              >
                {benching ? <Loader2 size={14} className="animate-spin" /> : <Play size={13} strokeWidth={1.8} />}
                {benching ? 'Profiling...' : 'Run benchmark'}
              </button>
            </div>
          </form>
        </div>

        {/* Bottom Live Results Stage */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 bg-[var(--bg-canvas)]">
          {benchResult ? (
            <div className="space-y-5">
              {/* Primary Telemetry Strip */}
              <div className="grid grid-cols-4 divide-x divide-[var(--border-subtle)] rounded-[6px] bg-[var(--bg-well)] border border-[var(--border)] overflow-hidden">
                <div className="px-3 py-2.5">
                  <div className="text-[10.5px] text-[var(--ink-muted)]">p50</div>
                  <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                    {primaryP50 !== null ? formatMs(primaryP50) : formatMs(primaryTotal)}
                  </div>
                </div>
                <div className="px-3 py-2.5">
                  <div className="text-[10.5px] text-[var(--ink-muted)]">p95</div>
                  <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                    {primaryP95 !== null ? formatMs(primaryP95) : '--'}
                  </div>
                </div>
                <div className="px-3 py-2.5">
                  <div className="text-[10.5px] text-[var(--ink-muted)]">Throughput</div>
                  <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--accent-text)] mt-0.5">
                    {primaryFps !== null ? `${primaryFps.toFixed(1)} fps` : '--'}
                  </div>
                </div>
                <div className="px-3 py-2.5">
                  <div className="text-[10.5px] text-[var(--ink-muted)]">Peak RSS</div>
                  <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                    {primaryRss !== null ? `${primaryRss.toFixed(0)} MiB` : '--'}
                  </div>
                </div>
              </div>

              {/* Stage Legend */}
              <div className="flex flex-wrap items-center gap-4 text-[11.5px] text-[var(--ink-secondary)]">
                {hasAnyStages ? (
                  <>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#f3b94c]" />
                      Preprocess
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#fa6d38]" />
                      Model forward
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#5bbeed]" />
                      Postprocess
                    </span>
                  </>
                ) : (
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-[1px] bg-[#fa6d38]" />
                    End-to-end latency per image
                  </span>
                )}
              </div>

              {/* Stage Breakdown Bars */}
              <div className="space-y-4">
                {benchRows.map((row, idx) => {
                  const batch = asNum(row.batch_size) ?? idx + 1;
                  const pre = asNum(row.pre_ms);
                  const mod = asNum(row.model_ms);
                  const post = asNum(row.post_ms);
                  const hasStages = pre !== null || mod !== null || post !== null;
                  const stageSum = (pre ?? 0) + (mod ?? 0) + (post ?? 0);
                  const total = asNum(row.mean_ms) ?? stageSum;
                  const p50 = asNum(row.p50_ms);
                  const p95 = asNum(row.p95_ms);
                  const fps = asNum(row.fps) ?? (total > 0 ? 1000 / total : null);
                  const rss = asNum(row.peak_rss_mib);
                  const vram = asNum(row.vram_mib);

                  const denom = Math.max(maxTotalMs, total, stageSum, 0.001);
                  const prePct = ((pre ?? 0) / denom) * 100;
                  const modPct = ((mod ?? 0) / denom) * 100;
                  const postPct = ((post ?? 0) / denom) * 100;
                  const totalPct = (total / denom) * 100;

                  return (
                    <div
                      key={idx}
                      className="space-y-2 pb-4 border-b border-[var(--border-subtle)] last:border-b-0 last:pb-0"
                    >
                      <div className="flex items-baseline justify-between gap-2 text-[12px] font-mono tabular-nums">
                        <span className="font-semibold text-[var(--ink)]">Batch {batch}</span>
                        <span className="flex items-center gap-3 text-[11.5px] text-[var(--ink-secondary)]">
                          <span>{formatMs(total)}</span>
                          {fps !== null && <span className="text-[var(--accent-text)]">{fps.toFixed(1)} fps</span>}
                          {rss !== null && <span className="text-[var(--ink-muted)]">{rss.toFixed(0)} MiB</span>}
                          {vram !== null && <span className="text-[var(--ink-muted)]">VRAM {vram.toFixed(0)} MiB</span>}
                        </span>
                      </div>

                      <div className="h-5 w-full rounded-[3px] bg-[var(--bg-well)] overflow-hidden flex border border-[var(--border-subtle)]">
                        {hasStages ? (
                          <>
                            {pre !== null && pre > 0 && (
                              <div
                                className="h-full bg-[#f3b94c]"
                                style={{ width: `${prePct}%` }}
                                title={`Preprocess: ${formatMs(pre)}`}
                              />
                            )}
                            {mod !== null && mod > 0 && (
                              <div
                                className="h-full bg-[#fa6d38]"
                                style={{ width: `${modPct}%` }}
                                title={`Model forward: ${formatMs(mod)}`}
                              />
                            )}
                            {post !== null && post > 0 && (
                              <div
                                className="h-full bg-[#5bbeed]"
                                style={{ width: `${postPct}%` }}
                                title={`Postprocess: ${formatMs(post)}`}
                              />
                            )}
                          </>
                        ) : (
                          <div
                            className="h-full bg-[#fa6d38]"
                            style={{ width: `${totalPct}%` }}
                            title={`Mean latency: ${formatMs(total)}`}
                          />
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-x-4 gap-y-0.5 text-[11px] font-mono tabular-nums text-[var(--ink-muted)]">
                        {hasStages && (
                          <>
                            <span>pre {formatMs(pre)}</span>
                            <span>model {formatMs(mod)}</span>
                            <span>post {formatMs(post)}</span>
                          </>
                        )}
                        {p50 !== null && <span>p50 {formatMs(p50)}</span>}
                        {p95 !== null && <span>p95 {formatMs(p95)}</span>}
                      </div>
                    </div>
                  );
                })}
              </div>

              {Object.keys(envInfo).length > 0 && (
                <div className="pt-3 border-t border-[var(--border-subtle)] flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-[var(--ink-muted)]">
                  {Object.entries(envInfo)
                    .slice(0, 6)
                    .map(([k, v]) => (
                      <span key={k}>
                        {k}: <span className="text-[var(--ink-secondary)]">{String(v)}</span>
                      </span>
                    ))}
                </div>
              )}
            </div>
          ) : (
            /* Flat, non-nested empty state */
            <div className="space-y-5 pt-2">
              <div className="flex flex-wrap items-center gap-2 text-[12px]">
                <div className="flex items-center gap-2 px-3 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                  <span className="w-2 h-2 rounded-[1px] bg-[#f3b94c]" />
                  <span className="font-medium text-[var(--ink-secondary)]">Preprocess</span>
                </div>
                <ArrowRight size={13} className="text-[var(--ink-muted)]" />
                <div className="flex items-center gap-2 px-3 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                  <span className="w-2 h-2 rounded-[1px] bg-[#fa6d38]" />
                  <span className="font-medium text-[var(--ink-secondary)]">Model forward</span>
                </div>
                <ArrowRight size={13} className="text-[var(--ink-muted)]" />
                <div className="flex items-center gap-2 px-3 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                  <span className="w-2 h-2 rounded-[1px] bg-[#5bbeed]" />
                  <span className="font-medium text-[var(--ink-secondary)]">Postprocess</span>
                </div>
              </div>

              <div className="grid grid-cols-3 divide-x divide-[var(--border-subtle)] border-y border-[var(--border-subtle)] py-3 font-mono tabular-nums">
                <div className="pr-3">
                  <div className="text-[11px] text-[var(--ink-muted)] font-sans">Median latency</div>
                  <div className="text-[14px] text-[var(--ink-secondary)] mt-0.5">p50 -- ms</div>
                </div>
                <div className="px-3">
                  <div className="text-[11px] text-[var(--ink-muted)] font-sans">Tail latency</div>
                  <div className="text-[14px] text-[var(--ink-secondary)] mt-0.5">p95 -- ms</div>
                </div>
                <div className="pl-3">
                  <div className="text-[11px] text-[var(--ink-muted)] font-sans">Memory footprint</div>
                  <div className="text-[14px] text-[var(--ink-secondary)] mt-0.5">RSS -- MiB</div>
                </div>
              </div>

              <p className="text-[12.5px] text-[var(--ink-muted)] leading-relaxed">
                Select a loaded model above and run a benchmark to inspect stage timing.
              </p>
            </div>
          )}
        </div>
      </section>

      {/* RIGHT COLUMN: ONNX BUNDLE EXPORTER */}
      <section className="flex flex-col min-h-0 overflow-hidden">
        {/* Top Config Panel */}
        <div className="shrink-0 p-5 bg-[var(--bg-panel)] border-b border-[var(--border)] space-y-4">
          <div>
            <h2 className="text-[15px] font-semibold flex items-center gap-2 text-[var(--ink)]">
              <Package size={16} strokeWidth={1.7} className="text-[var(--accent)]" />
              <span>ONNX bundle exporter</span>
            </h2>
            <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
              Exports a PyTorch detector into a torch-free bundle (model.onnx + odii.json) and verifies parity.
            </p>
          </div>

          {torchModels.length === 0 && (
            <div className="bg-[var(--warning-soft)] border border-[var(--warning)]/30 rounded-[6px] px-3 py-2 flex items-center justify-between gap-3">
              <span className="flex items-center gap-2 text-[12px] text-[var(--ink)] min-w-0">
                <ShieldAlert size={14} strokeWidth={1.7} className="text-[var(--warning)] shrink-0" />
                <span>Requires a loaded PyTorch model (for example rfdetr-s or dfine-n).</span>
              </span>
              <button
                type="button"
                onClick={onOpenModelManager}
                className="odii-btn-secondary h-7 px-2.5 rounded-[6px] text-[11.5px] shrink-0"
              >
                Load PyTorch model
              </button>
            </div>
          )}

          <form onSubmit={handleExportModel} className="space-y-3">
            <div className="grid grid-cols-[1fr_92px] gap-2.5">
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">
                  Source PyTorch model
                </label>
                <select
                  value={exportModelId}
                  disabled={torchModels.length === 0}
                  onChange={(e) => setExportModelId(e.target.value)}
                  className="odii-select h-8 w-full px-2.5 text-[12px] font-mono disabled:opacity-50"
                >
                  {torchModels.length === 0 && <option value="">No PyTorch model loaded</option>}
                  {torchModels.map((m) => (
                    <option key={m.id} value={m.id}>{m.label} ({m.device})</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Opset</label>
                <input
                  type="number"
                  min={11}
                  max={21}
                  disabled={torchModels.length === 0}
                  value={opset}
                  onChange={(e) => setOpset(Number(e.target.value))}
                  className="odii-input h-8 w-full px-2.5 text-[12px] font-mono tabular-nums disabled:opacity-50"
                />
              </div>
            </div>

            <div>
              <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">
                Output bundle directory
              </label>
              <input
                type="text"
                disabled={torchModels.length === 0}
                value={outDir}
                onChange={(e) => setOutDir(e.target.value)}
                placeholder="output/ui_exports/model-bundle"
                className="odii-input h-8 w-full px-2.5 text-[12px] font-mono disabled:opacity-50"
              />
            </div>

            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                <label className="flex items-center gap-2 text-[12px] cursor-pointer text-[var(--ink-secondary)]">
                  <input
                    type="checkbox"
                    className="odii-check"
                    checked={half}
                    disabled={
                      torchModels.length === 0 ||
                      (selectedExportModel ? !selectedExportModel.supports_half : false)
                    }
                    onChange={(e) => setHalf(e.target.checked)}
                  />
                  <span>Export FP16 weights</span>
                </label>

                <label className="flex items-center gap-2 text-[12px] cursor-pointer text-[var(--ink-secondary)]">
                  <input
                    type="checkbox"
                    className="odii-check"
                    disabled={torchModels.length === 0}
                    checked={forceFixed}
                    onChange={(e) => setForceFixed(e.target.checked)}
                  />
                  <span>Force fixed dimensions</span>
                </label>
              </div>

              {selectedExportModel && !selectedExportModel.supports_half && (
                <p className="text-[11px] text-[var(--ink-muted)] pl-5">
                  FP16 is unsupported or fails parity verification on {selectedExportModel.target}.
                </p>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <label className="flex items-center gap-2 text-[12px] cursor-pointer text-[var(--ink-secondary)]">
                  <input
                    type="checkbox"
                    className="odii-check"
                    disabled={torchModels.length === 0}
                    checked={verify}
                    onChange={(e) => setVerify(e.target.checked)}
                  />
                  <span>Verify parity against PyTorch</span>
                </label>
                {verify && imageSamples.length > 0 && (
                  <select
                    value={verifySampleId}
                    disabled={torchModels.length === 0}
                    onChange={(e) => setVerifySampleId(e.target.value)}
                    className="odii-select h-7 px-2 text-[11.5px] max-w-[170px] disabled:opacity-50"
                    aria-label="Parity check image"
                  >
                    <option value="">Default sample</option>
                    {imageSamples.map((s) => (
                      <option key={s.id} value={s.id}>{s.name}</option>
                    ))}
                  </select>
                )}
              </div>
            </div>

            <div className="pt-0.5">
              <button
                type="submit"
                disabled={torchModels.length === 0 || exporting || !outDir.trim()}
                className="odii-btn-primary h-8 px-3.5 rounded-[6px] text-[12.5px] inline-flex items-center gap-1.5"
              >
                {exporting ? <Loader2 size={14} className="animate-spin" /> : <Package size={14} strokeWidth={1.7} />}
                {exporting ? 'Exporting bundle...' : 'Export & verify'}
              </button>
            </div>
          </form>
        </div>

        {/* Bottom Bundle Output Stage */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 bg-[var(--bg-canvas)]">
          {exportResult ? (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[13px] font-semibold text-[var(--success)]">
                  <CheckCircle2 size={15} strokeWidth={1.8} />
                  <span>{exportResult.verified ? 'Parity verified' : 'Bundle exported'}</span>
                </div>
                <span className="font-mono text-[11px] px-2 py-0.5 rounded-[4px] border border-[var(--border)] bg-[var(--bg-well)] text-[var(--ink-secondary)] tabular-nums">
                  {formatBytes(exportResult.onnx_bytes)}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-[11.5px] font-mono tabular-nums p-3 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                <div className="text-[var(--ink-muted)]">Output</div>
                <div className="text-right truncate text-[var(--ink)]">{exportResult.out_dir}</div>
                {shaVal && (
                  <>
                    <div className="text-[var(--ink-muted)]">SHA-256</div>
                    <div className="text-right text-[var(--ink)]">{shaVal}...</div>
                  </>
                )}
                <div className="text-[var(--ink-muted)]">ONNX size</div>
                <div className="text-right text-[var(--ink)]">{formatBytes(exportResult.onnx_bytes)}</div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] text-[var(--ink-muted)]">Serve torch-free</div>
                <div className="flex items-center gap-2">
                  <code className="flex-1 min-w-0 truncate px-2.5 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border)] text-[11.5px] font-mono text-[var(--ink)]">
                    {serveCommand}
                  </code>
                  <button
                    type="button"
                    onClick={async () => {
                      try {
                        await navigator.clipboard.writeText(serveCommand);
                        setCopiedServe(true);
                        window.setTimeout(() => setCopiedServe(false), 1500);
                      } catch {
                        // Ignore clipboard errors
                      }
                    }}
                    className="odii-btn-secondary h-8 px-2.5 text-[11.5px] flex items-center gap-1 shrink-0"
                  >
                    {copiedServe ? <Check size={12} /> : <Copy size={12} />}
                    Copy
                  </button>
                </div>
              </div>

              <button
                type="button"
                disabled={loadingExported}
                onClick={() => void handleLoadExported()}
                className="odii-btn-primary h-8 w-full rounded-[6px] flex items-center justify-center gap-1.5 px-3 text-[12px]"
              >
                {loadingExported && <Loader2 size={13} className="animate-spin" />}
                Load exported bundle &amp; inspect
              </button>
            </div>
          ) : (
            /* Flat, non-nested empty state schematic */
            <div className="space-y-4 pt-2">
              <div className="text-[12px] font-medium text-[var(--ink-secondary)]">
                Bundle output layout
              </div>

              <div className="divide-y divide-[var(--border-subtle)] border-y border-[var(--border-subtle)]">
                <div className="py-3 flex items-start gap-3">
                  <FileCode2 size={15} strokeWidth={1.7} className="text-[var(--accent)] mt-0.5 shrink-0" />
                  <div className="min-w-0">
                    <div className="font-mono text-[12px] font-semibold text-[var(--ink)]">model.onnx</div>
                    <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
                      Static or dynamic ONNX graph ready for CPU, CoreML, or TensorRT runtimes.
                    </p>
                  </div>
                </div>
                <div className="py-3 flex items-start gap-3">
                  <FileJson size={15} strokeWidth={1.7} className="text-[var(--optic)] mt-0.5 shrink-0" />
                  <div className="min-w-0">
                    <div className="font-mono text-[12px] font-semibold text-[var(--ink)]">odii.json</div>
                    <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
                      Serialized preprocess, postprocess, input dimensions, and class names.
                    </p>
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] text-[var(--ink-muted)]">Deploy without PyTorch</div>
                <code className="block px-3 py-2.5 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)] font-mono text-[11.5px] text-[var(--ink-secondary)]">
                  odii serve {'<out_dir>'} --port 8080
                </code>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
