import { useEffect, useMemo, useRef, useState } from 'react';
import { Columns2, Layers, Loader2, Play, SplitSquareHorizontal } from 'lucide-react';
import { runDiff } from '../../api';
import type { DiffResponse, LoadedModel, MediaItem } from '../../types';
import { OpticalCanvas, type OpticalCanvasHandle } from '../OpticalCanvas';
import { InfoTip } from '../InfoTip';
import type { CanvasBox, Viewport } from '../../lib/canvasUtils';
import { formatMs } from '../../lib/format';

type ViewMode = 'curtain' | 'split' | 'overlay';
type EnhancerPreset = 'none' | 'tiled' | 'tta';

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

  const [loadedImg, setLoadedImg] = useState<HTMLImageElement | null>(null);
  const [diffResult, setDiffResult] = useState<DiffResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [syncedVp, setSyncedVp] = useState<Viewport | null>(null);
  const syncingRef = useRef(false);

  const leftCanvasRef = useRef<OpticalCanvasHandle | null>(null);
  const rightCanvasRef = useRef<OpticalCanvasHandle | null>(null);

  useEffect(() => {
    const hasA = loadedModels.some((m) => m.id === modelAId);
    const hasB = loadedModels.some((m) => m.id === modelBId);
    if (!hasA) {
      setModelAId((activeModel || loadedModels[0])?.id ?? '');
    }
    if (!hasB) {
      setModelBId(
        loadedModels.length > 1 ? loadedModels[1].id : loadedModels[0]?.id ?? '',
      );
    }
  }, [loadedModels, activeModel, modelAId, modelBId]);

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

  async function handleRunDiff() {
    if (!activeMedia || !modelAId || !modelBId) {
      onToast('error', 'Load at least one model and select an image first.');
      return;
    }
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
      setDiffResult(res);
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Diff failed');
    } finally {
      setRunning(false);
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
        color: baseOnlySet.has(i) ? '#e9a83b' : '#5b7f7a',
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
        color: candOnlySet.has(i) ? '#e4572e' : '#5b7f7a',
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
          color: '#5b7f7a',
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
          color: '#e9a83b',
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
          color: '#e4572e',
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

  return (
    <div className="flex flex-col h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* Configuration Bar */}
      <div className="shrink-0 flex flex-wrap items-end gap-3 px-4 py-2.5 bg-[var(--bg-panel)] border-b border-[var(--border)]">
        {/* Baseline A */}
        <div className="flex flex-col gap-1 min-w-[210px]">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[var(--warning)]">
            <span>Baseline (A)</span>
            <InfoTip
              label="About baseline A"
              text="Reference detector, enhancer preset, and confidence threshold. Boxes found only on this side appear in amber."
            />
          </span>
          <div className="flex items-center gap-1.5">
            <select
              value={modelAId}
              onChange={(e) => setModelAId(e.target.value)}
              className="odii-input px-2 py-1 text-[11.5px] font-mono flex-1 min-w-0"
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
              className="odii-input px-1.5 py-1 text-[11.5px]"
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
              className="odii-input w-[68px] min-w-[68px] px-2 py-1 text-[11.5px] font-mono tabular-nums"
              title="Baseline confidence"
            />
          </div>
        </div>

        {/* Candidate B */}
        <div className="flex flex-col gap-1 min-w-[210px]">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[var(--coral)]">
            <span>Candidate (B)</span>
            <InfoTip
              label="About candidate B"
              text="New model or enhancer configuration to compare against Baseline (A). New detections found only here appear in vermilion."
            />
          </span>
          <div className="flex items-center gap-1.5">
            <select
              value={modelBId}
              onChange={(e) => setModelBId(e.target.value)}
              className="odii-input px-2 py-1 text-[11.5px] font-mono flex-1 min-w-0"
              aria-label="Candidate model"
            >
              {loadedModels.length === 0 && <option value="">No model</option>}
              {loadedModels.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
            <select
              value={presetB}
              onChange={(e) => setPresetB(e.target.value as EnhancerPreset)}
              className="odii-input px-1.5 py-1 text-[11.5px]"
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
              className="odii-input w-[68px] min-w-[68px] px-2 py-1 text-[11.5px] font-mono tabular-nums"
              title="Candidate confidence"
            />
          </div>
        </div>

        {/* Image + IoU match */}
        <div className="flex flex-col gap-1">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>Image &amp; match IoU</span>
            <InfoTip
              label="About image and match IoU"
              text="Shared input image and minimum box overlap (IoU) required to pair a Baseline detection with a Candidate detection."
            />
          </span>
          <div className="flex items-center gap-1.5">
            <select
              value={activeMedia ? `${activeMedia.source_kind}:${activeMedia.id}` : ''}
              onChange={(e) => setMediaKey(e.target.value)}
              className="odii-input px-2 py-1 text-[11.5px] max-w-[190px]"
              aria-label="Comparison image"
            >
              {allImages.map((m) => (
                <option key={`${m.source_kind}:${m.id}`} value={`${m.source_kind}:${m.id}`}>
                  {m.name}
                </option>
              ))}
            </select>
            <input
              type="number"
              min={0.1}
              max={0.95}
              step={0.05}
              value={iouMatch}
              onChange={(e) => setIouMatch(Number(e.target.value))}
              className="odii-input w-[68px] min-w-[68px] px-2 py-1 text-[11.5px] font-mono tabular-nums"
              title="Match IoU threshold"
            />
          </div>
        </div>

        {/* IoU hidden advanced pair kept minimal */}
        <div className="hidden xl:flex flex-col gap-1">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[var(--ink-muted)]">
            <span>NMS IoU (A / B)</span>
            <InfoTip
              label="About NMS IoU for A and B"
              text="Per-side overlap threshold for non-maximum suppression. Ignored on NMS-free architectures like RF-DETR and D-FINE."
            />
          </span>
          <div className="flex items-center gap-1">
            <input
              type="number"
              min={0.1}
              max={0.95}
              step={0.05}
              value={iouA}
              onChange={(e) => setIouA(Number(e.target.value))}
              className="odii-input w-[68px] min-w-[68px] px-2 py-1 text-[11.5px] font-mono tabular-nums"
              aria-label="Baseline NMS IoU"
            />
            <input
              type="number"
              min={0.1}
              max={0.95}
              step={0.05}
              value={iouB}
              onChange={(e) => setIouB(Number(e.target.value))}
              className="odii-input w-[68px] min-w-[68px] px-2 py-1 text-[11.5px] font-mono tabular-nums"
              aria-label="Candidate NMS IoU"
            />
          </div>
        </div>

        <button
          type="button"
          disabled={running || !activeMedia || loadedModels.length === 0}
          onClick={() => void handleRunDiff()}
          className="odii-btn-primary px-3.5 py-1.5 text-[12px] flex items-center gap-1.5 ml-auto"
        >
          {running ? <Loader2 size={13} className="animate-spin" /> : <Play size={13} strokeWidth={1.8} />}
          Run diff
        </button>

        {/* View Mode Switcher */}
        <div className="flex items-center gap-0.5 p-0.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
          {(
            [
              { id: 'curtain', label: 'Curtain', icon: SplitSquareHorizontal },
              { id: 'split', label: 'Split', icon: Columns2 },
              { id: 'overlay', label: 'Diff overlay', icon: Layers },
            ] as const
          ).map((item) => {
            const Icon = item.icon;
            const active = viewMode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setViewMode(item.id)}
                className={`flex items-center gap-1.5 px-2.5 py-1 rounded-[3px] text-[11.5px] font-medium transition-colors ${
                  active
                    ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
                }`}
              >
                <Icon size={12.5} strokeWidth={1.7} />
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Split Stage + Breakdown */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 min-w-0 relative bg-[#0f1614] flex">
          {loadedModels.length === 0 ? (
            <div className="m-auto text-center space-y-3 p-6 text-[#c9c3b4]">
              <p className="text-[14px] font-medium text-[#f1e7d6]">
                Load at least one model to run a side-by-side comparison.
              </p>
              <p className="text-[12.5px] max-w-md">
                Compare two different models or compare the same model with single pass versus tiling or TTA.
              </p>
              <button type="button" onClick={onOpenModelManager} className="odii-btn-primary px-3.5 py-1.5 text-[12.5px]">
                Open Model Manager
              </button>
            </div>
          ) : viewMode === 'split' ? (
            <div className="flex-1 grid grid-cols-2 divide-x divide-[#34423e] min-w-0 min-h-0">
              <div className="relative min-w-0 min-h-0">
                <OpticalCanvas
                  ref={leftCanvasRef}
                  image={loadedImg}
                  imageWidth={diffResult?.width || activeMedia?.width || loadedImg?.naturalWidth || 0}
                  imageHeight={diffResult?.height || activeMedia?.height || loadedImg?.naturalHeight || 0}
                  boxes={baseBoxes}
                  externalViewport={syncedVp}
                  onViewportChange={(vp) => {
                    if (syncingRef.current) return;
                    syncingRef.current = true;
                    setSyncedVp(vp);
                    rightCanvasRef.current?.setViewport(vp);
                    syncingRef.current = false;
                  }}
                />
                <div className="pointer-events-none absolute top-2.5 left-2.5 stage-chrome px-2 py-0.5 rounded-[4px] text-[11px] font-mono text-[#e9a83b]">
                  A: {modelA?.label || 'Baseline'} ({presetA})
                </div>
              </div>
              <div className="relative min-w-0 min-h-0">
                <OpticalCanvas
                  ref={rightCanvasRef}
                  image={loadedImg}
                  imageWidth={diffResult?.width || activeMedia?.width || loadedImg?.naturalWidth || 0}
                  imageHeight={diffResult?.height || activeMedia?.height || loadedImg?.naturalHeight || 0}
                  boxes={candBoxes}
                  externalViewport={syncedVp}
                  onViewportChange={(vp) => {
                    if (syncingRef.current) return;
                    syncingRef.current = true;
                    setSyncedVp(vp);
                    leftCanvasRef.current?.setViewport(vp);
                    syncingRef.current = false;
                  }}
                />
                <div className="pointer-events-none absolute top-2.5 left-2.5 stage-chrome px-2 py-0.5 rounded-[4px] text-[11px] font-mono text-[#ff8a65]">
                  B: {modelB?.label || 'Candidate'} ({presetB})
                </div>
              </div>
            </div>
          ) : viewMode === 'curtain' ? (
            <OpticalCanvas
              image={loadedImg}
              imageWidth={diffResult?.width || activeMedia?.width || loadedImg?.naturalWidth || 0}
              imageHeight={diffResult?.height || activeMedia?.height || loadedImg?.naturalHeight || 0}
              boxes={baseBoxes}
              secondaryBoxes={candBoxes}
              curtainRatio={curtainRatio}
              onCurtainChange={setCurtainRatio}
              curtainLeftLabel={`A: ${modelA?.label || 'Baseline'} (${presetA})`}
              curtainRightLabel={`B: ${modelB?.label || 'Candidate'} (${presetB})`}
            />
          ) : (
            <OpticalCanvas
              image={loadedImg}
              imageWidth={diffResult?.width || activeMedia?.width || loadedImg?.naturalWidth || 0}
              imageHeight={diffResult?.height || activeMedia?.height || loadedImg?.naturalHeight || 0}
              boxes={overlayBoxes}
            />
          )}
        </div>

        {/* Right Breakdown Inspector */}
        <aside className="w-[272px] shrink-0 h-full overflow-y-auto bg-[var(--bg-panel)] border-l border-[var(--border)] p-3 space-y-4">
          <div>
            <h2 className="inline-flex items-center gap-1.5 text-[13px] font-semibold">
              <span>Diff summary</span>
              <InfoTip
                label="About diff summary"
                text="Pairwise comparison metrics computed by odii.diff, showing matched boxes, missed baseline detections, and new candidate detections."
              />
            </h2>
            <p className="text-[11.5px] text-[var(--ink-muted)] mt-0.5">
              {diffResult
                ? `Matched at IoU >= ${diffResult.iou_match.toFixed(2)}`
                : 'Click Run diff to compare detections.'}
            </p>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="p-2 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
              <div className="text-[10.5px] text-[var(--ink-muted)]">Baseline (A)</div>
              <div className="font-mono text-[15px] font-semibold tabular-nums mt-0.5">
                {diffResult ? baseCount : '-'}
              </div>
              <div className="font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                {diffResult ? formatMs(diffResult.baseline.latency_ms) : ''}
              </div>
            </div>
            <div className="p-2 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
              <div className="text-[10.5px] text-[var(--ink-muted)]">Candidate (B)</div>
              <div className="font-mono text-[15px] font-semibold tabular-nums mt-0.5">
                {diffResult ? candCount : '-'}
              </div>
              <div className="font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                {diffResult ? formatMs(diffResult.candidate.latency_ms) : ''}
              </div>
            </div>
          </div>

          <div className="space-y-1.5 border-t border-[var(--border-subtle)] pt-3">
            <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] text-[12px] cursor-pointer">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showMatched}
                  onChange={(e) => setShowMatched(e.target.checked)}
                />
                <span className="w-2.5 h-2.5 rounded-[1px] bg-[#5b7f7a]" />
                <span>Matched</span>
              </span>
              <span className="font-mono tabular-nums font-semibold">{matchedCount}</span>
            </label>

            <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] text-[12px] cursor-pointer">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showBaseOnly}
                  onChange={(e) => setShowBaseOnly(e.target.checked)}
                />
                <span className="w-2.5 h-2.5 rounded-[1px] bg-[#e9a83b]" />
                <span>Baseline only</span>
              </span>
              <span className="font-mono tabular-nums font-semibold text-[var(--warning)]">
                {baseOnlyCount}
              </span>
            </label>

            <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] text-[12px] cursor-pointer">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={showCandOnly}
                  onChange={(e) => setShowCandOnly(e.target.checked)}
                />
                <span className="w-2.5 h-2.5 rounded-[1px] bg-[#e4572e]" />
                <span>Candidate only</span>
              </span>
              <span className="font-mono tabular-nums font-semibold text-[var(--coral)]">
                {candOnlyCount}
              </span>
            </label>
          </div>

          {diffResult && (
            <div className="space-y-2 border-t border-[var(--border-subtle)] pt-3 text-[12px]">
              <div className="flex items-center justify-between">
                <span className="text-[var(--ink-muted)]">Match rate</span>
                <span className="font-mono tabular-nums font-medium">
                  {(matchRate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--ink-muted)]">Mean IoU</span>
                <span className="font-mono tabular-nums font-medium">
                  {meanIou !== null ? meanIou.toFixed(3) : 'n/a'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--ink-muted)]">Mean score delta</span>
                <span className="font-mono tabular-nums font-medium">
                  {meanScoreDelta !== null
                    ? `${meanScoreDelta >= 0 ? '+' : ''}${meanScoreDelta.toFixed(3)}`
                    : 'n/a'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[var(--ink-muted)]">Net count delta</span>
                <span className="font-mono tabular-nums font-medium">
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
