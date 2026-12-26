import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  Trash2,
  X,
} from 'lucide-react';
import { ApiError, inspectModel, type LoadModelPayload } from '../api';
import type { Capabilities, CatalogModel, LoadedModel, LocalFile } from '../types';
import { describeLocalFile } from '../lib/modelFiles';
import { LoadModelForm } from './LoadModelForm';

interface ModelManagerPopoverProps {
  open: boolean;
  onClose: () => void;
  loadedModels: LoadedModel[];
  activeModelId: string | null;
  onSelectActive: (id: string) => void;
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  capabilities: Capabilities | null;
  onLoadModel: (payload: LoadModelPayload) => Promise<LoadedModel>;
  /** A file picked elsewhere that needs more details before it can load */
  initialPath: string | null;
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
  initialPath,
}: ModelManagerPopoverProps) {
  const [formFile, setFormFile] = useState<{ path: string } | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setError(null);
    setFormFile(initialPath ? { path: initialPath } : null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose, initialPath]);

  const readyCatalog = useMemo(
    () => catalogModels.filter((m) => m.local_ready),
    [catalogModels],
  );

  const ownFiles = useMemo(() => localFiles.filter((f) => !f.standard), [localFiles]);

  if (!open) return null;

  async function executeLoad(key: string, payload: LoadModelPayload) {
    setBusyKey(key);
    setError(null);
    try {
      const loaded = await onLoadModel(payload);
      onSelectActive(loaded.id);
      scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      if (err instanceof ApiError && err.code === 'TRUST_REQUIRED') {
        completeInForm(payload.weights || payload.model);
      } else {
        setError(err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setBusyKey(null);
    }
  }

  function completeInForm(path: string) {
    setFormFile({ path });
    scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
  }

  /** Load in one click when the file says everything, or ask for the rest in the form. */
  async function loadFile(key: string, file: LocalFile) {
    let needs = file.needs;
    if (file.kind === 'onnx') {
      setBusyKey(key);
      setError(null);
      try {
        const info = await inspectModel({ model: file.path });
        needs = info.problem ? ['problem'] : info.needs;
      } catch (err) {
        setError(err instanceof Error ? err.message : `Could not read ${file.name}`);
        return;
      } finally {
        setBusyKey(null);
      }
    }
    if (needs.length > 0) completeInForm(file.path);
    else await executeLoad(key, { model: file.path });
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
        className="odii-fade-up w-full max-w-[480px] max-h-[calc(100dvh-64px)] flex flex-col rounded-[8px] border border-[var(--border-strong)] bg-[var(--bg-popover)] text-[var(--ink)] overflow-hidden"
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

        <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-3 space-y-4">
          {/* Loaded models */}
          <section>
            <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2">
              Loaded in memory
            </h3>
            {loadedModels.length === 0 ? (
              <div className="px-3 py-3 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[12px] text-[var(--ink-muted)]">
                No models loaded yet. Choose a file, or pick one of the models below.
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
                {loadedModels.length === 1 && (
                  <p className="mt-1.5 text-[11px] text-[var(--ink-muted)]">
                    Load another model below to switch models or compare them side by side.
                  </p>
                )}
              </div>
            )}
          </section>

          {/* Load form */}
          <section className="pt-3 border-t border-[var(--border-subtle)]">
            <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2">
              Load a model
            </h3>
            <LoadModelForm
              initialFile={formFile}
              onLoadModel={onLoadModel}
              onLoaded={(loaded) => {
                setFormFile(null);
                onSelectActive(loaded.id);
                scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
              }}
            />
          </section>

          {error && (
            <div
              role="alert"
              className="px-2.5 py-2 rounded-[4px] border border-[var(--danger)] bg-[var(--danger-soft)] text-[12px] leading-snug"
            >
              {error}
            </div>
          )}

          {/* The user's own models */}
          {ownFiles.length > 0 && (
            <section className="pt-3 border-t border-[var(--border-subtle)]">
              <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2 flex items-center gap-1.5">
                <HardDrive size={13} strokeWidth={1.7} />
                Your models ({ownFiles.length})
              </h3>
              <ul className="space-y-1">
                {ownFiles.map((f) => {
                  const key = `file:${f.path}`;
                  return (
                    <li
                      key={f.path}
                      className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                    >
                      <div className="min-w-0" title={f.path}>
                        <div className="font-mono text-[12px] truncate">{f.name}</div>
                        <div
                          className={`text-[11px] text-[var(--ink-muted)] tabular-nums ${f.problem ? 'leading-snug' : 'truncate'}`}
                        >
                          {f.problem ?? describeLocalFile(f)}
                        </div>
                      </div>
                      {!f.problem && (
                        <button
                          type="button"
                          disabled={busyKey !== null}
                          aria-label={`Load ${f.name}`}
                          onClick={() => void loadFile(key, f)}
                          className="odii-btn-secondary h-7 px-2.5 text-[11.5px] shrink-0 flex items-center gap-1"
                        >
                          {busyKey === key ? <Loader2 size={12} className="animate-spin" /> : 'Load'}
                        </button>
                      )}
                    </li>
                  );
                })}
              </ul>
            </section>
          )}

          {/* Locally ready catalog models */}
          {readyCatalog.length > 0 && (
            <section className="pt-3 border-t border-[var(--border-subtle)]">
              <h3 className="text-[12px] font-semibold text-[var(--ink-secondary)] mb-2 flex items-center gap-1.5">
                <Box size={13} strokeWidth={1.7} />
                Built-in models on this computer ({readyCatalog.length})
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
