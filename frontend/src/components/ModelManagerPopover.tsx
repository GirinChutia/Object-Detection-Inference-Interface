import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import { ApiError } from '../api';
import type { Capabilities, CatalogModel, LoadedModel, LocalFile } from '../types';
import { formatBytes } from '../lib/format';

interface ModelManagerPopoverProps {
  open: boolean;
  onClose: () => void;
  loadedModels: LoadedModel[];
  activeModelId: string | null;
  onSelectActive: (id: string) => void;
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  capabilities: Capabilities | null;
  onLoadModel: (payload: {
    model: string;
    weights?: string;
    device?: string;
    trust?: boolean;
  }) => Promise<LoadedModel>;
  onUnloadModel: (id: string) => Promise<void>;
}

export function ModelManagerPopover({
  open,
  onClose,
  loadedModels,
  activeModelId,
  onSelectActive,
  catalogModels,
  localFiles,
  capabilities,
  onLoadModel,
  onUnloadModel,
}: ModelManagerPopoverProps) {
  const [target, setTarget] = useState('');
  const [weights, setWeights] = useState('');
  const [device, setDevice] = useState('auto');
  const [trust, setTrust] = useState(false);
  const [trustPrompt, setTrustPrompt] = useState<string | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setTrustPrompt(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const readyCatalog = useMemo(
    () => catalogModels.filter((m) => m.local_ready),
    [catalogModels],
  );

  const quickLocalFiles = useMemo(
    () => localFiles.filter((f) => f.kind === 'onnx' || f.kind === 'bundle').slice(0, 8),
    [localFiles],
  );

  if (!open) return null;

  async function executeLoad(
    key: string,
    payload: { model: string; weights?: string; device?: string; trust?: boolean },
  ) {
    setBusyKey(key);
    setError(null);
    try {
      const loaded = await onLoadModel(payload);
      onSelectActive(loaded.id);
      setTrustPrompt(null);
      setTrust(false);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'TRUST_REQUIRED') {
        setTarget(payload.model);
        setWeights(payload.weights || '');
        setDevice(payload.device || 'auto');
        setTrustPrompt(err.message);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setBusyKey(null);
    }
  }

  function handleManualSubmit(e: React.FormEvent) {
    e.preventDefault();
    const cleaned = target.trim();
    if (!cleaned) return;
    void executeLoad('manual', {
      model: cleaned,
      weights: weights.trim() || undefined,
      device,
      trust,
    });
  }

  return (
    <div
      className="fixed inset-0 z-50 bg-[var(--backdrop)] backdrop-blur-[2px] flex items-start justify-end pt-12 pr-3 pl-3"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      role="dialog"
      aria-modal="true"
      aria-label="Model manager"
    >
      <div
        className="odii-fade-up w-full max-w-[460px] max-h-[calc(100dvh-64px)] flex flex-col rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-popover)] text-[var(--ink)] overflow-hidden"
        style={{ boxShadow: 'var(--shadow-modal)' }}
      >
        <div className="flex items-start justify-between gap-3 px-4 py-3 border-b border-[var(--border-subtle)] shrink-0">
          <div className="min-w-0">
            <h2 className="text-[14px] font-semibold leading-tight">Model manager</h2>
            <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
              <span className="font-mono text-[10.5px] px-1.5 py-0.5 rounded-[3px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[var(--ink-secondary)] tabular-nums">
                {loadedModels.length} loaded
              </span>
              {capabilities && (
                <>
                  <span className="inline-flex items-center gap-1 font-mono text-[10.5px] px-1.5 py-0.5 rounded-[3px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]">
                    <span
                      className={`w-[5px] h-[5px] rounded-full ${
                        capabilities.torch ? 'bg-[var(--success)]' : 'bg-[var(--border-control)]'
                      }`}
                    />
                    {capabilities.torch ? 'Torch ready' : 'No Torch'}
                  </span>
                  <span className="inline-flex items-center gap-1 font-mono text-[10.5px] px-1.5 py-0.5 rounded-[3px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]">
                    <span
                      className={`w-[5px] h-[5px] rounded-full ${
                        capabilities.onnx ? 'bg-[var(--success)]' : 'bg-[var(--border-control)]'
                      }`}
                    />
                    {capabilities.onnx ? 'ONNX ready' : 'No ONNX'}
                  </span>
                </>
              )}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="odii-btn-ghost p-1"
            aria-label="Close model manager"
          >
            <X size={15} strokeWidth={1.7} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-4 py-3 space-y-4">
          {/* Loaded models */}
          <section>
            <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2">
              Loaded in memory
            </h3>
            {loadedModels.length === 0 ? (
              <div className="px-3 py-3 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[12px] text-[var(--ink-muted)]">
                No models loaded yet. Pick a local model below or enter a path or catalog ID.
              </div>
            ) : (
              <div className="space-y-1.5">
                {loadedModels.map((m) => {
                  const isActive = m.id === activeModelId;
                  return (
                    <div
                      key={m.id}
                      className={`flex items-center gap-2 px-2.5 py-2 rounded-[5px] border transition-colors ${
                        isActive
                          ? 'bg-[var(--accent-soft)] border-[var(--accent)]/60'
                          : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] hover:border-[var(--border)]'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          onSelectActive(m.id);
                          onClose();
                        }}
                        className="flex-1 min-w-0 text-left"
                      >
                        <div className="flex items-center gap-2">
                          <span
                            className={`w-[6px] h-[6px] rounded-full shrink-0 ${
                              isActive ? 'bg-[var(--success)]' : 'bg-[var(--border-control)]'
                            }`}
                          />
                          <span className="font-mono text-[12px] font-semibold truncate">
                            {m.label}
                          </span>
                          <span
                            className={`ml-auto text-[10.5px] font-medium px-1.5 py-0.5 rounded-[3px] shrink-0 ${
                              isActive
                                ? 'bg-[var(--accent)] text-[var(--accent-ink)]'
                                : 'bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[var(--ink-secondary)]'
                            }`}
                          >
                            {isActive ? 'Active' : 'Use'}
                          </span>
                        </div>
                        <div className="mt-1 pl-3.5 text-[11px] font-mono text-[var(--ink-muted)] tabular-nums truncate">
                          {[
                            m.runtime,
                            m.device,
                            `${m.class_names.length} cls`,
                            ...(m.nms === 'none' ? ['NMS-free'] : []),
                          ].join(' · ')}
                        </div>
                      </button>
                      <button
                        type="button"
                        disabled={busyKey === `unload:${m.id}`}
                        onClick={async () => {
                          setBusyKey(`unload:${m.id}`);
                          try {
                            await onUnloadModel(m.id);
                          } catch (err) {
                            setError(err instanceof Error ? err.message : 'Failed to unload');
                          } finally {
                            setBusyKey(null);
                          }
                        }}
                        className="odii-btn-ghost p-1.5 text-[var(--ink-muted)] hover:text-[var(--danger)]"
                        title="Unload model"
                        aria-label={`Unload ${m.label}`}
                      >
                        {busyKey === `unload:${m.id}` ? (
                          <Loader2 size={13} className="animate-spin" />
                        ) : (
                          <Trash2 size={13} strokeWidth={1.7} />
                        )}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Load form */}
          <section className="pt-3 border-t border-[var(--border-subtle)]">
            <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2">
              Load model or bundle
            </h3>
            <form onSubmit={handleManualSubmit} className="space-y-2.5">
              <div className="grid grid-cols-[1fr_92px] gap-2">
                <input
                  ref={inputRef}
                  type="text"
                  value={target}
                  onChange={(e) => setTarget(e.target.value)}
                  placeholder="rfdetr-s, output/domains/dental.onnx, ..."
                  className="odii-input h-8 px-2.5 text-[12px] font-mono"
                />
                <select
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                  className="odii-select h-8 px-2 text-[12px] font-mono"
                  aria-label="Compute device"
                >
                  <option value="auto">auto</option>
                  <option value="cpu">cpu</option>
                  <option value="mps">mps</option>
                  <option value="cuda">cuda</option>
                </select>
              </div>
              <input
                type="text"
                value={weights}
                onChange={(e) => setWeights(e.target.value)}
                placeholder="Optional weights path override (e.g. weights/yolox_s.pth)"
                className="odii-input w-full h-8 px-2.5 text-[12px] font-mono"
              />

              {trustPrompt && (
                <div className="p-2.5 rounded-[4px] border border-[var(--warning)] bg-[var(--warning-soft)] space-y-2">
                  <div className="flex items-start gap-2 text-[11.5px] text-[var(--ink)]">
                    <AlertTriangle size={14} strokeWidth={1.7} className="text-[var(--warning)] shrink-0 mt-0.5" />
                    <div>
                      <div className="font-medium">Untrusted pickle checkpoint</div>
                      <p className="text-[var(--ink-secondary)] mt-0.5 leading-snug">
                        {trustPrompt}
                      </p>
                    </div>
                  </div>
                  <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                    <input
                      type="checkbox"
                      className="odii-check"
                      checked={trust}
                      onChange={(e) => setTrust(e.target.checked)}
                    />
                    <span>I trust this checkpoint file (allow pickle deserialization)</span>
                  </label>
                </div>
              )}

              {error && (
                <div className="px-2.5 py-2 rounded-[4px] border border-[var(--danger)] bg-[var(--danger-soft)] text-[11.5px] text-[var(--ink)]">
                  {error}
                </div>
              )}

              <button
                type="submit"
                disabled={!target.trim() || busyKey === 'manual' || (Boolean(trustPrompt) && !trust)}
                className="odii-btn-primary w-full h-8 flex items-center justify-center gap-1.5 px-3 text-[12.5px]"
              >
                {busyKey === 'manual' ? (
                  <>
                    <Loader2 size={14} className="animate-spin" />
                    Loading model...
                  </>
                ) : (
                  <>
                    <Plus size={14} strokeWidth={1.8} />
                    {trustPrompt ? 'Retry with trusted load' : 'Load model'}
                  </>
                )}
              </button>
            </form>
          </section>

          {/* Local ONNX & Bundles */}
          {quickLocalFiles.length > 0 && (
            <section className="pt-3 border-t border-[var(--border-subtle)]">
              <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2 flex items-center gap-1.5">
                <HardDrive size={13} strokeWidth={1.7} />
                Discovered ONNX &amp; bundles
              </h3>
              <div className="space-y-1">
                {quickLocalFiles.map((f) => {
                  const key = `file:${f.path}`;
                  return (
                    <div
                      key={f.path}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                    >
                      <div className="min-w-0">
                        <div className="font-mono text-[12px] truncate">{f.name}</div>
                        <div className="text-[11px] font-mono text-[var(--ink-muted)] tabular-nums truncate">
                          {f.kind} {formatBytes(f.size_bytes)}
                        </div>
                      </div>
                      <button
                        type="button"
                        disabled={busyKey !== null}
                        onClick={() => executeLoad(key, { model: f.path, device })}
                        className="odii-btn-secondary h-7 px-2.5 text-[11.5px] shrink-0 flex items-center gap-1"
                      >
                        {busyKey === key ? (
                          <Loader2 size={12} className="animate-spin" />
                        ) : (
                          'Load'
                        )}
                      </button>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* Locally ready catalog models */}
          {readyCatalog.length > 0 && (
            <section className="pt-3 border-t border-[var(--border-subtle)]">
              <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2 flex items-center gap-1.5">
                <Box size={13} strokeWidth={1.7} />
                Ready locally ({readyCatalog.length})
              </h3>
              <div className="grid grid-cols-2 gap-1.5">
                {readyCatalog.slice(0, 12).map((m) => {
                  const key = `cat:${m.name}`;
                  const preferredWeight = m.local_paths?.[0];
                  return (
                    <button
                      key={m.name}
                      type="button"
                      disabled={busyKey !== null}
                      onClick={() =>
                        executeLoad(key, {
                          model: m.name,
                          weights: m.default_weights || preferredWeight || undefined,
                          device,
                        })
                      }
                      className="flex items-center justify-between gap-1.5 px-2.5 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border-subtle)] text-left transition-colors"
                    >
                      <div className="min-w-0">
                        <div className="font-mono text-[11.5px] font-semibold truncate">
                          {m.name}
                        </div>
                        <div className="text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                          {m.voc_ap !== null ? `AP ${m.voc_ap.toFixed(1)}` : m.family}
                        </div>
                      </div>
                      {busyKey === key ? (
                        <Loader2 size={12} className="animate-spin shrink-0 text-[var(--accent)]" />
                      ) : m.auto_download ? (
                        <Download size={12} strokeWidth={1.7} className="shrink-0 text-[var(--ink-muted)]" />
                      ) : (
                        <Cpu size={12} strokeWidth={1.7} className="shrink-0 text-[var(--success)]" />
                      )}
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
