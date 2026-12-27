import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeftRight,
  Columns2,
  Eye,
  EyeOff,
  Layers,
  Loader2,
  Maximize2,
  Play,
  Plus,
  SplitSquareHorizontal,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { runDiff } from '../../api';
import type { DiffResponse, LoadedModel, MediaItem } from '../../types';
import { OpticalCanvas, type OpticalCanvasHandle } from '../OpticalCanvas';
import { InfoTip } from '../InfoTip';
import type { CanvasBox, Viewport } from '../../lib/canvasUtils';
import { formatMs } from '../../lib/format';

type ViewMode = 'curtain' | 'split' | 'overlay';
type EnhancerPreset = 'none' | 'tiled' | 'tta';

const COLOR_MATCHED = '#5bbeed';
const COLOR_BASE_ONLY = '#f3b94c';
const COLOR_CAND_ONLY = '#5fd19a';

interface CompareWorkspaceProps {
  loadedModels: LoadedModel[];
  activeModel: LoadedModel | null;
  onOpenModelManager: () => void;
  samples: MediaItem[];
  uploads: MediaItem[];
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

function buildEnhancers(preset: EnhancerPreset) {
  if (preset === 'tiled') {
    return {
      tiled: {
        enabled: true,
        tile_size: 640,
        overlap: 0.2,
        full_image: true,
        drop_cut_boxes: true,
        merge: 'wbf' as const,
      },
    };
  }
  if (preset === 'tta') {
    return {
      tta: {
        enabled: true,
        flips: ['h'],
        scales: [1.0],
        merge: 'wbf' as const,
      },
    };
  }
  return {};
}

export function CompareWorkspace({
  loadedModels,
  activeModel,
  onOpenModelManager,
  samples,
  uploads,
  onToast,
}: CompareWorkspaceProps) {
  const allImages = useMemo(
    () => [...uploads.filter((u) => u.kind === 'image'), ...samples.filter((s) => s.kind === 'image')],
    [uploads, samples],
  );

  const [mediaKey, setMediaKey] = useState<string>('');
  const activeMedia = useMemo(() => {
    if (mediaKey) {
      const f = allImages.find((m) => `${m.source_kind}:${m.id}` === mediaKey);
      if (f) return f;
    }
    return allImages.find((s) => s.name.includes('crossing_shibuya')) || allImages[0] || null;
  }, [mediaKey, allImages]);

  const [modelAId, setModelAId] = useState<string>('');
  const [modelBId, setModelBId] = useState<string>('');
  const [confA, setConfA] = useState(0.4);
  const [confB, setConfB] = useState(0.4);
  const [iouA, setIouA] = useState(0.45);
  const [iouB, setIouB] = useState(0.45);
  const [presetA, setPresetA] = useState<EnhancerPreset>('none');
  const [presetB, setPresetB] = useState<EnhancerPreset>('tiled');
  const [iouMatch, setIouMatch] = useState(0.5);

  const [viewMode, setViewMode] = useState<ViewMode>('curtain');
  const [curtainRatio, setCurtainRatio] = useState(0.5);
  const [showMatched, setShowMatched] = useState(true);
  const [showBaseOnly, setShowBaseOnly] = useState(true);
  const [showCandOnly, setShowCandOnly] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [zoomScale, setZoomScale] = useState(1);

  const [loadedImg, setLoadedImg] = useState<HTMLImageElement | null>(null);
  const [diffResult, setDiffResult] = useState<DiffResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [syncedVp, setSyncedVp] = useState<Viewport | null>(null);
  const syncingRef = useRef(false);

  const leftCanvasRef = useRef<OpticalCanvasHandle | null>(null);
  const rightCanvasRef = useRef<OpticalCanvasHandle | null>(null);
  const diffAbortRef = useRef<AbortController | null>(null);
  const prevModelCountRef = useRef(0);

  useEffect(() => {
    const hasA = loadedModels.some((m) => m.id === modelAId);
    const hasB = loadedModels.some((m) => m.id === modelBId);
    const aId = hasA ? modelAId : (activeModel || loadedModels[0])?.id ?? '';
    if (!hasA) {
      setModelAId(aId);
    }
    if (loadedModels.length >= 2 && prevModelCountRef.current < 2) {
      const second = loadedModels.find((m) => m.id !== aId) || loadedModels[1];
      if (!hasB || modelBId === aId) {
        setModelBId(second.id);
        if (presetA === 'none' && presetB === 'tiled') {
          setPresetB('none');
        }
      }
    } else if (!hasB) {
      setModelBId(
        loadedModels.length > 1 ? loadedModels[1].id : loadedModels[0]?.id ?? '',
      );
    }
    prevModelCountRef.current = loadedModels.length;
  }, [loadedModels, activeModel, modelAId, modelBId, presetA, presetB]);

  useEffect(() => {
    diffAbortRef.current?.abort();
    diffAbortRef.current = null;
    setDiffResult(null);
    setRunning(false);
  }, [
    activeMedia?.source_kind,
    activeMedia?.id,
    modelAId,
    modelBId,
    confA,
    confB,
    iouA,
    iouB,
    presetA,
    presetB,
    iouMatch,
  ]);

  useEffect(() => {
    return () => {
      diffAbortRef.current?.abort();
      diffAbortRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!activeMedia) {
      setLoadedImg(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (!cancelled) setLoadedImg(img);
    };
    img.src = activeMedia.url;
    return () => {
      cancelled = true;
    };
  }, [activeMedia?.url]);

  function swapModels() {
    setModelAId(modelBId);
    setModelBId(modelAId);
    setConfA(confB);
    setConfB(confA);
    setIouA(iouB);
    setIouB(iouA);
    setPresetA(presetB);
    setPresetB(presetA);
  }

  async function handleRunDiff() {
    if (!activeMedia || !modelAId || !modelBId) {
      onToast('error', 'Load at least one model and select an image first.');
      return;
    }
    diffAbortRef.current?.abort();
    const controller = new AbortController();
    diffAbortRef.current = controller;
    setRunning(true);
    try {
      const res = await runDiff({
        source_kind: activeMedia.source_kind,
        source_id: activeMedia.id,
        baseline: {
          model_id: modelAId,
          conf: confA,
          iou: iouA,
          enhancers: buildEnhancers(presetA),
        },
        candidate: {
          model_id: modelBId,
          conf: confB,
          iou: iouB,
          enhancers: buildEnhancers(presetB),
        },
        iou_match: iouMatch,
      });
      if (controller.signal.aborted) return;
      setDiffResult(res);
    } catch (err) {
      if (controller.signal.aborted) return;
      onToast('error', err instanceof Error ? err.message : 'Diff failed');
    } finally {
      if (diffAbortRef.current === controller) {
        diffAbortRef.current = null;
        setRunning(false);
      }
    }
  }

  const baseBoxes: CanvasBox[] = useMemo(() => {
    if (!diffResult) return [];
    const baseOnlySet = new Set(diffResult.baseline_only);
    return diffResult.baseline.boxes.map((box, i) => {
      const cls = diffResult.baseline.class_names[i] ?? `class_${diffResult.baseline.class_ids[i]}`;
      const score = diffResult.baseline.scores[i] ?? 0;
      return {
        id: i,
        box,
        label: `${cls} ${score.toFixed(2)}`,
        color: baseOnlySet.has(i) ? COLOR_BASE_ONLY : COLOR_MATCHED,
      };
    });
  }, [diffResult]);

  const candBoxes: CanvasBox[] = useMemo(() => {
    if (!diffResult) return [];
    const candOnlySet = new Set(diffResult.candidate_only);
    return diffResult.candidate.boxes.map((box, i) => {
      const cls = diffResult.candidate.class_names[i] ?? `class_${diffResult.candidate.class_ids[i]}`;
      const score = diffResult.candidate.scores[i] ?? 0;
      return {
        id: i,
        box,
        label: `${cls} ${score.toFixed(2)}`,
        color: candOnlySet.has(i) ? COLOR_CAND_ONLY : COLOR_MATCHED,
      };
    });
  }, [diffResult]);

  const overlayBoxes: CanvasBox[] = useMemo(() => {
    if (!diffResult) return [];
    const items: CanvasBox[] = [];
    if (showMatched) {
      diffResult.matches.forEach((m, idx) => {
        const i = m.candidate_idx;
        const box = diffResult.candidate.boxes[i];
        if (!box) return;
        const cls = diffResult.candidate.class_names[i] ?? `class_${diffResult.candidate.class_ids[i]}`;
        const score = diffResult.candidate.scores[i] ?? 0;
        items.push({
          id: idx,
          box,
          label: `${cls} ${score.toFixed(2)} (IoU ${m.iou.toFixed(2)})`,
          sublabel: `delta ${m.score_delta >= 0 ? '+' : ''}${m.score_delta.toFixed(2)}`,
          color: COLOR_MATCHED,
        });
      });
    }
    if (showBaseOnly) {
      diffResult.baseline_only.forEach((i) => {
        const box = diffResult.baseline.boxes[i];
        if (!box) return;
        const cls = diffResult.baseline.class_names[i] ?? `class_${diffResult.baseline.class_ids[i]}`;
        const score = diffResult.baseline.scores[i] ?? 0;
        items.push({
          id: 10000 + i,
          box,
          label: `A only: ${cls} ${score.toFixed(2)}`,
          color: COLOR_BASE_ONLY,
          dashed: true,
        });
      });
    }
    if (showCandOnly) {
      diffResult.candidate_only.forEach((i) => {
        const box = diffResult.candidate.boxes[i];
        if (!box) return;
        const cls = diffResult.candidate.class_names[i] ?? `class_${diffResult.candidate.class_ids[i]}`;
        const score = diffResult.candidate.scores[i] ?? 0;
        items.push({
          id: 20000 + i,
          box,
          label: `B only: ${cls} ${score.toFixed(2)}`,
          color: COLOR_CAND_ONLY,
        });
      });
    }
    return items;
  }, [diffResult, showMatched, showBaseOnly, showCandOnly]);

  const modelA = loadedModels.find((m) => m.id === modelAId);
  const modelB = loadedModels.find((m) => m.id === modelBId);

  const summary = diffResult?.summary;
  const matchedCount = summary?.total_matched ?? diffResult?.matches.length ?? 0;
  const baseOnlyCount = summary?.total_only_baseline ?? diffResult?.baseline_only.length ?? 0;
  const candOnlyCount = summary?.total_only_candidate ?? diffResult?.candidate_only.length ?? 0;
  const baseCount = diffResult?.baseline.boxes.length ?? matchedCount + baseOnlyCount;
  const candCount = diffResult?.candidate.boxes.length ?? matchedCount + candOnlyCount;
  const matchRate =
    Math.max(baseCount, candCount) > 0
      ? matchedCount / Math.max(baseCount, candCount)
      : 0;
  const meanIou =
    typeof summary?.mean_iou === 'number'
      ? summary.mean_iou
      : diffResult && diffResult.matches.length > 0
        ? diffResult.matches.reduce((s, m) => s + m.iou, 0) / diffResult.matches.length
        : null;
  const meanScoreDelta =
    typeof summary?.mean_score_delta === 'number'
      ? summary.mean_score_delta
      : diffResult && diffResult.matches.length > 0
        ? diffResult.matches.reduce((s, m) => s + m.score_delta, 0) / diffResult.matches.length
        : null;

  const imgWidth = diffResult?.width || activeMedia?.width || loadedImg?.naturalWidth || 0;
  const imgHeight = diffResult?.height || activeMedia?.height || loadedImg?.naturalHeight || 0;

  return (
    <div className="flex flex-col h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* Grouped Top Control Deck */}
      <div className="shrink-0 flex flex-nowrap items-center gap-2 px-3 py-2 bg-[var(--bg-panel)] border-b border-[var(--border)] overflow-x-auto no-scrollbar">
        {/* Baseline A Deck */}
        <div className="flex items-center gap-1.5 px-1.5 py-1 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)] shrink-0">
          <span className="inline-flex items-center gap-1 pl-0.5 pr-0.5 text-[11px] font-mono font-semibold text-[var(--warning)] shrink-0">
            <span className="w-1.5 h-1.5 rounded-full bg-[#f3b94c]" />
            A
          </span>
          <select
            value={modelAId}
            onChange={(e) => setModelAId(e.target.value)}
            className="odii-select h-8 rounded-[6px] px-2 text-[11.5px] font-mono max-w-[132px]"
            aria-label="Baseline model"
          >
            {loadedModels.length === 0 && <option value="">No model</option>}
            {loadedModels.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
          <select
            value={presetA}
            onChange={(e) => setPresetA(e.target.value as EnhancerPreset)}
            className="odii-select h-8 rounded-[6px] px-2 text-[11.5px]"
            aria-label="Baseline enhancer"
          >
            <option value="none">Single</option>
            <option value="tiled">Tiled</option>
            <option value="tta">TTA</option>
          </select>
          <input
            type="number"
            min={0.05}
            max={0.95}
            step={0.05}
            value={confA}
            onChange={(e) => setConfA(Number(e.target.value))}
            className="odii-input h-8 rounded-[6px] w-[54px] px-1.5 text-[11.5px] font-mono tabular-nums"
            title="Baseline confidence"
            aria-label="Baseline confidence"
          />
        </div>

        <button
          type="button"
          onClick={swapModels}
          className="odii-btn-ghost w-7 h-7 rounded-[6px] flex items-center justify-center shrink-0 text-[var(--ink-muted)] hover:text-[var(--ink)]"
          title="Swap A and B"
          aria-label="Swap baseline and candidate models"
        >
          <ArrowLeftRight size={13} strokeWidth={1.7} />
        </button>

        {/* Candidate B Deck */}
        <div className="flex items-center gap-1.5 px-1.5 py-1 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)] shrink-0">
          <span className="inline-flex items-center gap-1 pl-0.5 pr-0.5 text-[11px] font-mono font-semibold text-[var(--accent-text)] shrink-0">
            <span className="w-1.5 h-1.5 rounded-full bg-[#5fd19a]" />
            B
          </span>
          <select
            value={modelBId}
            onChange={(e) => setModelBId(e.target.value)}
            className="odii-select h-8 rounded-[6px] px-2 text-[11.5px] font-mono max-w-[132px]"
            aria-label="Candidate model"
          >
            {loadedModels.length === 0 && <option value="">No model</option>}
            {loadedModels.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
          {loadedModels.length === 1 && (
            <button
              type="button"
              onClick={onOpenModelManager}
              className="odii-btn-ghost h-8 px-2 rounded-[6px] text-[11px] font-medium inline-flex items-center gap-1 text-[var(--accent-text)] shrink-0"
              title="Load a second model to compare side by side"
            >
              <Plus size={12} strokeWidth={2} />
              <span>Model</span>
            </button>
          )}
          <select
            value={presetB}
            onChange={(e) => setPresetB(e.target.value as EnhancerPreset)}
            className="odii-select h-8 rounded-[6px] px-2 text-[11.5px]"
            aria-label="Candidate enhancer"
          >
            <option value="none">Single</option>
            <option value="tiled">Tiled</option>
            <option value="tta">TTA</option>
          </select>
          <input
            type="number"
            min={0.05}
            max={0.95}
            step={0.05}
            value={confB}
            onChange={(e) => setConfB(Number(e.target.value))}
            className="odii-input h-8 rounded-[6px] w-[54px] px-1.5 text-[11.5px] font-mono tabular-nums"
            title="Candidate confidence"
            aria-label="Candidate confidence"
          />
        </div>

        {/* Scene & Match IoU */}
        <div className="flex items-center gap-1.5 px-1.5 py-1 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)] shrink-0">
          <select
            value={activeMedia ? `${activeMedia.source_kind}:${activeMedia.id}` : ''}
            onChange={(e) => setMediaKey(e.target.value)}
            className="odii-select h-8 rounded-[6px] px-2 text-[11.5px] max-w-[144px]"
            aria-label="Comparison image"
          >
            {allImages.map((m) => (
              <option key={`${m.source_kind}:${m.id}`} value={`${m.source_kind}:${m.id}`}>
                {m.name}
              </option>
            ))}
          </select>
          <span className="inline-flex items-center gap-1 pl-0.5 text-[11px] font-mono text-[var(--ink-muted)]">
            <span>IoU</span>
            <InfoTip
              label="About image and match IoU"
              text="Shared input image and minimum box overlap (IoU) required to pair a Baseline detection with a Candidate detection."
            />
          </span>
          <input
            type="number"
            min={0.1}
            max={0.95}
            step={0.05}
            value={iouMatch}
            onChange={(e) => setIouMatch(Number(e.target.value))}
            className="odii-input h-8 rounded-[6px] w-[52px] px-1.5 text-[11.5px] font-mono tabular-nums"
            title="Match IoU threshold"
            aria-label="Match IoU threshold"
          />
        </div>

        {/* Right Cluster: View Mode + Run diff */}
        <div className="ml-auto flex items-center gap-2 shrink-0">
          <div className="flex items-center gap-0.5 p-0.5 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
            {(
              [
                { id: 'curtain', label: 'Curtain', icon: SplitSquareHorizontal },
                { id: 'split', label: 'Split', icon: Columns2 },
                { id: 'overlay', label: 'Overlay', icon: Layers },
              ] as const
            ).map((item) => {
              const Icon = item.icon;
              const active = viewMode === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setViewMode(item.id)}
                  className={`flex items-center gap-1.5 h-7 px-2.5 rounded-[5px] text-[12px] transition-all ${
                    active
                      ? 'bg-[var(--bg-panel)] text-[var(--ink)] font-medium shadow-[0_1px_2px_rgba(15,23,42,0.08)]'
                      : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                  }`}
                >
                  <Icon size={12.5} strokeWidth={1.7} />
                  {item.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            disabled={running || !activeMedia || loadedModels.length === 0}
            onClick={() => void handleRunDiff()}
            className="odii-btn-primary h-8 px-3.5 rounded-[6px] text-[12px] font-medium inline-flex items-center gap-1.5 shrink-0"
          >
            {running ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} strokeWidth={1.8} />}
            Run diff
          </button>
        </div>
      </div>

      {/* Main Live Stage + Right Breakdown */}
      <div className="odii-columns flex-1 min-h-0 flex overflow-hidden">
        <div className="odii-stage flex-1 min-w-0 flex flex-col bg-[var(--bg-stage)] relative">
          <div className="flex-1 min-h-0 relative flex">
            {viewMode === 'split' ? (
              <div className="flex-1 grid grid-cols-2 divide-x divide-[var(--border)] min-w-0 min-h-0">
                <div className="relative min-w-0 min-h-0">
                  <OpticalCanvas
                    ref={leftCanvasRef}
                    image={loadedImg}
                    imageWidth={imgWidth}
                    imageHeight={imgHeight}
                    boxes={baseBoxes}
                    showLabels={showLabels}
                    externalViewport={syncedVp}
                    onZoomChange={setZoomScale}
                    onViewportChange={(vp) => {
                      if (syncingRef.current) return;
                      syncingRef.current = true;
                      setSyncedVp(vp);
                      rightCanvasRef.current?.setViewport(vp);
                      syncingRef.current = false;
                    }}
                  />
                  <div className="pointer-events-none absolute top-2.5 left-2.5 stage-chrome px-2 py-0.5 rounded-[6px] text-[11px] font-mono text-[var(--ink)] inline-flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#f3b94c]" />
                    <span>A: {modelA?.label || 'Baseline'} ({presetA})</span>
                  </div>
                </div>
                <div className="relative min-w-0 min-h-0">
                  <OpticalCanvas
                    ref={rightCanvasRef}
                    image={loadedImg}
                    imageWidth={imgWidth}
                    imageHeight={imgHeight}
                    boxes={candBoxes}
                    showLabels={showLabels}
                    externalViewport={syncedVp}
                    onViewportChange={(vp) => {
                      if (syncingRef.current) return;
                      syncingRef.current = true;
                      setSyncedVp(vp);
                      leftCanvasRef.current?.setViewport(vp);
                      syncingRef.current = false;
                    }}
                  />
                  <div className="pointer-events-none absolute top-2.5 left-2.5 stage-chrome px-2 py-0.5 rounded-[6px] text-[11px] font-mono text-[var(--ink)] inline-flex items-center gap-1.5">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#5fd19a]" />
                    <span>B: {modelB?.label || 'Candidate'} ({presetB})</span>
                  </div>
                </div>
              </div>
            ) : viewMode === 'curtain' ? (
              <OpticalCanvas
                ref={leftCanvasRef}
                image={loadedImg}
                imageWidth={imgWidth}
                imageHeight={imgHeight}
                boxes={baseBoxes}
                secondaryBoxes={candBoxes}
                showLabels={showLabels}
                onZoomChange={setZoomScale}
                curtainRatio={diffResult ? curtainRatio : null}
                onCurtainChange={setCurtainRatio}
                curtainLeftLabel={`A: ${modelA?.label || 'Baseline'} (${presetA})`}
                curtainRightLabel={`B: ${modelB?.label || 'Candidate'} (${presetB})`}
              />
            ) : (
              <OpticalCanvas
                ref={leftCanvasRef}
                image={loadedImg}
                imageWidth={imgWidth}
                imageHeight={imgHeight}
                boxes={overlayBoxes}
                showLabels={showLabels}
                onZoomChange={setZoomScale}
              />
            )}

            {/* Compact Floating Prompt Dock when no model is loaded */}
            {loadedModels.length === 0 && (
              <div className="odii-fade-up absolute bottom-4 left-1/2 -translate-x-1/2 z-20 stage-chrome rounded-[10px] px-4 py-3 flex items-center justify-between gap-4 w-[min(520px,calc(100%-32px))] shadow-[var(--shadow-modal)]">
                <div className="min-w-0">
                  <div className="text-[12.5px] font-semibold text-[var(--ink)] truncate">
                    Load a detector to compare configurations
                  </div>
                  <div className="text-[11px] text-[var(--ink-muted)] truncate mt-0.5">
                    Compare two models, or single pass versus tiling and TTA.
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onOpenModelManager}
                  className="odii-btn-primary h-8 px-3 rounded-[6px] text-[12px] shrink-0"
                >
                  Open Model Manager
                </button>
              </div>
            )}

            {/* Subtle top-center ready chip when models are loaded but no diff has run */}
            {loadedModels.length > 0 && !diffResult && !running && (
              <div className="odii-fade-up pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20 stage-chrome rounded-[6px] px-3 py-1.5 text-[11.5px] text-[var(--ink-secondary)]">
                Ready. Click Run diff to compare Baseline A and Candidate B.
              </div>
            )}

            {running && (
              <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-20 stage-chrome rounded-[6px] px-3 py-1.5 text-[11.5px] text-[var(--ink)] inline-flex items-center gap-1.5">
                <Loader2 size={12} className="animate-spin text-[var(--accent)]" />
                Running comparison...
              </div>
            )}
          </div>

          {/* Unified Bottom Canvas Bar */}
          <footer className="shrink-0 h-10 flex flex-nowrap items-center justify-between gap-2 px-3 bg-[var(--bg-chrome)] border-t border-[var(--border)] text-[var(--ink)] text-[12px] overflow-x-auto no-scrollbar">
            <div className="flex items-center gap-2.5 min-w-0 font-mono tabular-nums">
              <span className="text-[12px] font-medium text-[var(--ink)] truncate min-w-0 max-w-[220px]">
                {activeMedia?.name || 'No media'}
              </span>
              <span className="text-[11.5px] text-[var(--ink-muted)] shrink-0">
                {imgWidth > 0 && imgHeight > 0 ? `${imgWidth} × ${imgHeight}` : '0 × 0'}
              </span>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <div className="bg-[var(--bg-well)] border border-[var(--border-subtle)] rounded-[6px] p-0.5 flex items-center">
                <button
                  type="button"
                  onClick={() => leftCanvasRef.current?.zoomOut()}
                  className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                  title="Zoom out"
                  aria-label="Zoom out"
                >
                  <ZoomOut size={12.5} strokeWidth={1.7} />
                </button>
                <button
                  type="button"
                  onClick={() => leftCanvasRef.current?.zoom100()}
                  className="odii-btn-ghost h-6 px-1.5 rounded-[4px] font-mono tabular-nums text-[11px] min-w-[44px] flex items-center justify-center shrink-0"
                  title="Zoom to 100%"
                >
                  {Math.round(zoomScale * 100)}%
                </button>
                <button
                  type="button"
                  onClick={() => leftCanvasRef.current?.zoomIn()}
                  className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                  title="Zoom in"
                  aria-label="Zoom in"
                >
                  <ZoomIn size={12.5} strokeWidth={1.7} />
                </button>
                <button
                  type="button"
                  onClick={() => leftCanvasRef.current?.fit()}
                  className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                  title="Fit to viewport"
                  aria-label="Fit to viewport"
                >
                  <Maximize2 size={12.5} strokeWidth={1.7} />
                </button>
              </div>

              <button
                type="button"
                onClick={() => setShowLabels((v) => !v)}
                className={`h-7 px-2.5 rounded-[6px] flex items-center gap-1.5 text-[12px] shrink-0 border transition-colors ${
                  showLabels
                    ? 'bg-[var(--bg-elevated)] border-[var(--border-strong)] text-[var(--ink)] font-medium'
                    : 'border-[var(--border-subtle)] bg-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]'
                }`}
                title="Toggle box labels"
              >
                {showLabels ? <Eye size={12.5} strokeWidth={1.7} /> : <EyeOff size={12.5} strokeWidth={1.7} />}
                <span className="hidden sm:inline">Labels</span>
              </button>
            </div>
          </footer>
        </div>

        {/* Right Diff Breakdown Rail */}
        <aside className="w-[280px] shrink-0 h-full overflow-y-auto bg-[var(--bg-panel)] border-l border-[var(--border)] p-3.5 space-y-4">
          <div>
            <h2 className="text-[13px] font-semibold text-[var(--ink)]">Diff summary</h2>
            <p className="text-[11.5px] text-[var(--ink-muted)] mt-0.5 font-mono tabular-nums">
              {diffResult
                ? `Matched at IoU >= ${diffResult.iou_match.toFixed(2)}`
                : 'Awaiting diff run'}
            </p>
          </div>

          {/* Unified 2-Column A vs B Telemetry Bar */}
          <div className="grid grid-cols-2 divide-x divide-[var(--border-subtle)] rounded-[6px] bg-[var(--bg-well)] border border-[var(--border)] overflow-hidden">
            <div className="px-3 py-2">
              <div className="flex items-center gap-1.5 text-[10.5px] text-[var(--ink-muted)]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#f3b94c]" />
                Baseline A
              </div>
              <div className="font-mono text-[16px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                {diffResult ? baseCount : '--'}
              </div>
              <div className="font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                {diffResult ? formatMs(diffResult.baseline.latency_ms) : '-- ms'}
              </div>
            </div>
            <div className="px-3 py-2">
              <div className="flex items-center gap-1.5 text-[10.5px] text-[var(--ink-muted)]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#5fd19a]" />
                Candidate B
              </div>
              <div className="font-mono text-[16px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                {diffResult ? candCount : '--'}
              </div>
              <div className="font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                {diffResult ? formatMs(diffResult.candidate.latency_ms) : '-- ms'}
              </div>
            </div>
          </div>

          {/* Monochrome Filter Toggle Rows */}
          <div className="space-y-1.5 pt-1">
            <label className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-well)]/60 hover:bg-[var(--bg-hover)] text-[12px] cursor-pointer transition-colors">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showMatched}
                  onChange={(e) => setShowMatched(e.target.checked)}
                />
                <span className="w-2 h-2 rounded-[1px] bg-[#5bbeed]" />
                <span className="text-[var(--ink)]">Matched</span>
              </span>
              <span className="font-mono tabular-nums font-semibold text-[var(--ink)]">
                {matchedCount}
              </span>
            </label>

            <label className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-well)]/60 hover:bg-[var(--bg-hover)] text-[12px] cursor-pointer transition-colors">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showBaseOnly}
                  onChange={(e) => setShowBaseOnly(e.target.checked)}
                />
                <span className="w-2 h-2 rounded-[1px] bg-[#f3b94c]" />
                <span className="text-[var(--ink)]">Baseline only</span>
              </span>
              <span className="font-mono tabular-nums font-semibold text-[var(--warning)]">
                {baseOnlyCount}
              </span>
            </label>

            <label className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-well)]/60 hover:bg-[var(--bg-hover)] text-[12px] cursor-pointer transition-colors">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showCandOnly}
                  onChange={(e) => setShowCandOnly(e.target.checked)}
                />
                <span className="w-2 h-2 rounded-[1px] bg-[#5fd19a]" />
                <span className="text-[var(--ink)]">Candidate only</span>
              </span>
              <span className="font-mono tabular-nums font-semibold text-[var(--accent-text)]">
                {candOnlyCount}
              </span>
            </label>
          </div>

          {diffResult && (
            <div className="divide-y divide-[var(--border-subtle)] border-t border-[var(--border-subtle)] text-[12px]">
              <div className="flex items-center justify-between py-2">
                <span className="text-[var(--ink-muted)]">Match rate</span>
                <span className="font-mono tabular-nums font-medium text-[var(--ink)]">
                  {(matchRate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex items-center justify-between py-2">
                <span className="text-[var(--ink-muted)]">Mean IoU</span>
                <span className="font-mono tabular-nums font-medium text-[var(--ink)]">
                  {meanIou !== null ? meanIou.toFixed(3) : 'n/a'}
                </span>
              </div>
              <div className="flex items-center justify-between py-2">
                <span className="text-[var(--ink-muted)]">Mean score delta</span>
                <span className="font-mono tabular-nums font-medium text-[var(--ink)]">
                  {meanScoreDelta !== null
                    ? `${meanScoreDelta >= 0 ? '+' : ''}${meanScoreDelta.toFixed(3)}`
                    : 'n/a'}
                </span>
              </div>
              <div className="flex items-center justify-between py-2">
                <span className="text-[var(--ink-muted)]">Net count delta</span>
                <span className="font-mono tabular-nums font-medium text-[var(--ink)]">
                  {candCount - baseCount >= 0 ? '+' : ''}
                  {candCount - baseCount}
                </span>
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
