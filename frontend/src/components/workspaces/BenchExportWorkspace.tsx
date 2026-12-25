import { useEffect, useMemo, useState } from 'react';
import { Check, CheckCircle2, Copy, Gauge, Loader2, Package, Play, ShieldAlert } from 'lucide-react';
import { exportModel, runBench } from '../../api';
import type {
  BenchResponse,
  BenchResultRow,
  ExportModelResponse,
  LoadedModel,
  MediaItem,
} from '../../types';
import { formatBytes, formatMs } from '../../lib/format';
import { InfoTip } from '../InfoTip';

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

  const serveCommand = exportResult ? `odii serve ${exportResult.out_dir} --port 8080` : '';
  const shaVal =
    exportResult?.manifest && typeof exportResult.manifest.sha256 === 'string'
      ? exportResult.manifest.sha256.slice(0, 12)
      : exportResult?.manifest && typeof exportResult.manifest.onnx_sha256 === 'string'
        ? exportResult.manifest.onnx_sha256.slice(0, 12)
        : null;

  return (
    <div className="h-full overflow-y-auto bg-[var(--bg-canvas)] p-5">
      <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
        {/* LATENCY & MEMORY PROFILER */}
        <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-4 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="text-[15px] font-semibold flex items-center gap-2">
                <Gauge size={16} strokeWidth={1.7} className="text-[var(--accent)]" />
                <span>Latency &amp; memory profiler</span>
                <InfoTip
                  label="About latency and memory profiler"
                  text="Runs warmup and timed iterations via odii.bench to measure preprocess, forward, and postprocess timings, FPS, and peak memory."
                />
              </h2>
              <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
                Measures preprocess, model forward, postprocess, and peak RSS via odii.bench.
              </p>
            </div>
            {loadedModels.length === 0 && (
              <button type="button" onClick={onOpenModelManager} className="odii-btn-secondary px-2.5 py-1 text-[11.5px] shrink-0">
                Load model
              </button>
            )}
          </div>

          <form onSubmit={handleRunBench} className="space-y-3">
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Model</label>
                <select
                  value={benchModelId}
                  onChange={(e) => setBenchModelId(e.target.value)}
                  className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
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
                  className="odii-input w-full px-2.5 py-1.5 text-[12px]"
                >
                  <option value="none">None (single pass)</option>
                  <option value="tiled">Tiled</option>
                  <option value="tta">TTA</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div className="col-span-2 sm:col-span-1">
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Batch sizes</label>
                <input
                  type="text"
                  value={batchRaw}
                  onChange={(e) => setBatchRaw(e.target.value)}
                  placeholder="1,4"
                  className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono tabular-nums"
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
                  className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono tabular-nums"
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
                  className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono tabular-nums"
                />
              </div>
              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Sample</label>
                <select
                  value={benchSampleId}
                  onChange={(e) => setBenchSampleId(e.target.value)}
                  className="odii-input w-full px-2 py-1.5 text-[12px]"
                >
                  <option value="">Default</option>
                  {imageSamples.map((s) => (
                    <option key={s.id} value={s.id}>{s.name}</option>
                  ))}
                </select>
              </div>
            </div>

            <button
              type="submit"
              disabled={benching || loadedModels.length === 0}
              className="odii-btn-primary px-3.5 py-1.5 text-[12.5px] flex items-center gap-1.5"
            >
              {benching ? <Loader2 size={14} className="animate-spin" /> : <Play size={13} strokeWidth={1.8} />}
              {benching ? 'Profiling...' : 'Run benchmark'}
            </button>
          </form>

          {/* Results */}
          {benchResult && (
            <div className="pt-3 border-t border-[var(--border-subtle)] space-y-3">
              {/* Legend */}
              <div className="flex items-center gap-4 text-[11.5px] text-[var(--ink-secondary)]">
                {hasAnyStages ? (
                  <>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#5b7f7a]" />
                      Preprocess
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#e4572e]" />
                      Model
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="w-2.5 h-2.5 rounded-[1px] bg-[#e9a83b]" />
                      Postprocess
                    </span>
                  </>
                ) : (
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-[1px] bg-[#e4572e]" />
                    End-to-end latency (per image; stage breakdown unavailable for wrapped enhancers)
                  </span>
                )}
              </div>

              <div className="space-y-3">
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
                    <div key={idx} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-2 text-[12px] font-mono tabular-nums">
                        <span className="font-semibold text-[var(--ink)]">Batch {batch}</span>
                        <span className="flex items-center gap-3 text-[11.5px] text-[var(--ink-secondary)]">
                          <span>{formatMs(total)}</span>
                          {fps !== null && <span className="text-[var(--coral)]">{fps.toFixed(1)} fps</span>}
                          {rss !== null && <span className="text-[var(--ink-muted)]">{rss.toFixed(0)} MiB</span>}
                          {vram !== null && <span className="text-[var(--ink-muted)]">VRAM {vram.toFixed(0)} MiB</span>}
                        </span>
                      </div>

                      <div className="h-5 w-full rounded-[3px] bg-[var(--bg-well)] overflow-hidden flex border border-[var(--border-subtle)]">
                        {hasStages ? (
                          <>
                            {pre !== null && pre > 0 && (
                              <div
                                className="h-full bg-[#5b7f7a]"
                                style={{ width: `${prePct}%` }}
                                title={`Preprocess: ${formatMs(pre)}`}
                              />
                            )}
                            {mod !== null && mod > 0 && (
                              <div
                                className="h-full bg-[#e4572e]"
                                style={{ width: `${modPct}%` }}
                                title={`Model: ${formatMs(mod)}`}
                              />
                            )}
                            {post !== null && post > 0 && (
                              <div
                                className="h-full bg-[#e9a83b]"
                                style={{ width: `${postPct}%` }}
                                title={`Postprocess: ${formatMs(post)}`}
                              />
                            )}
                          </>
                        ) : (
                          <div
                            className="h-full bg-[#e4572e]"
                            style={{ width: `${totalPct}%` }}
                            title={`Mean latency: ${formatMs(total)}`}
                          />
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-x-4 gap-y-0.5 text-[11px] font-mono tabular-nums text-[var(--ink-muted)]">
                        {hasStages ? (
                          <>
                            <span>pre {formatMs(pre)}</span>
                            <span>model {formatMs(mod)}</span>
                            <span>post {formatMs(post)}</span>
                          </>
                        ) : null}
                        {p50 !== null && <span>p50 {formatMs(p50)}</span>}
                        {p95 !== null && <span>p95 {formatMs(p95)}</span>}
                      </div>
                    </div>
                  );
                })}
              </div>

              {Object.keys(envInfo).length > 0 && (
                <div className="pt-2 border-t border-[var(--border-subtle)] flex flex-wrap gap-x-4 gap-y-1 text-[11px] font-mono text-[var(--ink-muted)]">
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
          )}
        </section>

        {/* ONNX BUNDLE EXPORTER */}
        <section className="rounded-[6px] border border-[var(--border)] bg-[var(--bg-panel)] p-4 space-y-4">
          <div>
            <h2 className="text-[15px] font-semibold flex items-center gap-2">
              <Package size={16} strokeWidth={1.7} className="text-[var(--accent)]" />
              <span>ONNX bundle exporter</span>
              <InfoTip
                label="About ONNX bundle exporter"
                text="Converts a loaded PyTorch model into a self-contained model.onnx and odii.json folder that runs torch-free with optional parity checks."
              />
            </h2>
            <p className="text-[12px] text-[var(--ink-muted)] mt-0.5">
              Exports a PyTorch model into a self-contained torch-free bundle (model.onnx + odii.json).
            </p>
          </div>

          {torchModels.length === 0 ? (
            <div className="p-3.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[12.5px] text-[var(--ink-secondary)] space-y-2">
              <div className="flex items-center gap-2 font-medium text-[var(--ink)]">
                <ShieldAlert size={14} strokeWidth={1.7} className="text-[var(--warning)]" />
                No PyTorch model loaded
              </div>
              <p className="text-[12px] text-[var(--ink-muted)]">
                Exporting requires a loaded PyTorch detector (for example rfdetr-s, dfine-n, or yolox-s). Already-loaded ONNX files do not need export.
              </p>
              <button type="button" onClick={onOpenModelManager} className="odii-btn-secondary px-2.5 py-1 text-[12px]">
                Load PyTorch model
              </button>
            </div>
          ) : (
            <form onSubmit={handleExportModel} className="space-y-3">
              <div className="grid grid-cols-[1fr_92px] gap-2.5">
                <div>
                  <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Source PyTorch model</label>
                  <select
                    value={exportModelId}
                    onChange={(e) => setExportModelId(e.target.value)}
                    className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
                  >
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
                    value={opset}
                    onChange={(e) => setOpset(Number(e.target.value))}
                    className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono tabular-nums"
                  />
                </div>
              </div>

              <div>
                <label className="block text-[11.5px] text-[var(--ink-secondary)] mb-1">Output bundle directory</label>
                <input
                  type="text"
                  value={outDir}
                  onChange={(e) => setOutDir(e.target.value)}
                  className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
                />
              </div>

              <div className="space-y-2">
                <label className="flex items-start gap-2 text-[12px] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check mt-0.5"
                    checked={half}
                    disabled={selectedExportModel ? !selectedExportModel.supports_half : false}
                    onChange={(e) => setHalf(e.target.checked)}
                  />
                  <span>
                    <span>Export FP16 weights</span>
                    {selectedExportModel && !selectedExportModel.supports_half && (
                      <span className="block text-[11px] text-[var(--ink-muted)]">
                        Disabled: FP16 is unsupported or fails parity verification on {selectedExportModel.target}.
                      </span>
                    )}
                  </span>
                </label>

                <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    checked={forceFixed}
                    onChange={(e) => setForceFixed(e.target.checked)}
                  />
                  <span>Force fixed input dimensions</span>
                </label>

                <div className="flex items-center justify-between gap-3">
                  <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                    <input
                      type="checkbox"
                      className="odii-check"
                      checked={verify}
                      onChange={(e) => setVerify(e.target.checked)}
                    />
                    <span>Verify parity against PyTorch</span>
                  </label>
                  {verify && imageSamples.length > 0 && (
                    <select
                      value={verifySampleId}
                      onChange={(e) => setVerifySampleId(e.target.value)}
                      className="odii-input px-2 py-1 text-[11.5px] max-w-[170px]"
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

              <button
                type="submit"
                disabled={exporting || !outDir.trim()}
                className="odii-btn-primary px-3.5 py-1.5 text-[12.5px] flex items-center gap-1.5"
              >
                {exporting ? <Loader2 size={14} className="animate-spin" /> : <Package size={14} strokeWidth={1.7} />}
                {exporting ? 'Exporting bundle...' : 'Export ONNX bundle'}
              </button>
            </form>
          )}

          {exportResult && (
            <div className="pt-3 border-t border-[var(--border-subtle)] space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-[12.5px] font-semibold text-[var(--success)]">
                  <CheckCircle2 size={15} strokeWidth={1.8} />
                  Bundle ready ({formatBytes(exportResult.onnx_bytes)})
                </div>
                <span className="font-mono text-[11px] px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--bg-elevated)]">
                  {exportResult.verified ? 'Parity verified' : 'Unverified'}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-[11.5px] font-mono tabular-nums p-2.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                <div className="text-[var(--ink-muted)]">Output</div>
                <div className="text-right truncate">{exportResult.out_dir}</div>
                {shaVal && (
                  <>
                    <div className="text-[var(--ink-muted)]">SHA-256</div>
                    <div className="text-right">{shaVal}...</div>
                  </>
                )}
                <div className="text-[var(--ink-muted)]">ONNX size</div>
                <div className="text-right">{formatBytes(exportResult.onnx_bytes)}</div>
              </div>

              <div className="flex items-center gap-2">
                <code className="flex-1 min-w-0 truncate px-2.5 py-1.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border)] text-[11.5px] font-mono">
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
                      // Ignore
                    }
                  }}
                  className="odii-btn-secondary px-2.5 py-1.5 text-[11.5px] flex items-center gap-1 shrink-0"
                >
                  {copiedServe ? <Check size={12} /> : <Copy size={12} />}
                  Copy
                </button>
              </div>

              <button
                type="button"
                disabled={loadingExported}
                onClick={() => void handleLoadExported()}
                className="odii-btn-primary w-full flex items-center justify-center gap-1.5 px-3 py-1.5 text-[12px]"
              >
                {loadingExported && <Loader2 size={13} className="animate-spin" />}
                Load exported bundle
              </button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
