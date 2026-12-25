import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Code2,
  Download,
  Eye,
  EyeOff,
  Grid,
  Hand,
  Loader2,
  Maximize2,
  Minus,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Pentagon,
  Play,
  Plus,
  Scan,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { ApiError, exportAnnotations, predict } from '../../api';
import type {
  BoxColorMode,
  CanvasTool,
  CatalogModel,
  DetectionItem,
  LoadedModel,
  LocalFile,
  MediaItem,
  MergeMethod,
  PredictResponse,
  TTAConfig,
  TiledConfig,
  ZoneMode,
} from '../../types';
import { OpticalCanvas, type OpticalCanvasHandle } from '../OpticalCanvas';
import { ConfHistogram } from '../ConfHistogram';
import { CodePopover } from '../CodePopover';
import { InfoTip } from '../InfoTip';
import { buildCliSnippet, buildPythonSnippet } from '../../lib/codeGen';
import { getClassColor, hexToRgba } from '../../lib/colors';
import { downloadBlob, formatBytes, formatMs, parseScalesPreset } from '../../lib/format';
import type { CanvasBox } from '../../lib/canvasUtils';

interface InspectWorkspaceProps {
  loadedModels: LoadedModel[];
  activeModel: LoadedModel | null;
  onSelectModel: (id: string) => void;
  onOpenModelManager: () => void;
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  onQuickLoadModel: (payload: {
    model: string;
    weights?: string;
    device?: string;
    trust?: boolean;
  }) => Promise<LoadedModel>;
  samples: MediaItem[];
  uploads: MediaItem[];
  onUploadFiles: (files: File[]) => Promise<MediaItem[]>;
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
  isActiveTab: boolean;
}

type SortKey = 'index' | 'className' | 'score' | 'area' | 'disagreement';

export function InspectWorkspace({
  loadedModels,
  activeModel,
  onSelectModel,
  onOpenModelManager,
  catalogModels,
  localFiles,
  onQuickLoadModel,
  samples,
  uploads,
  onUploadFiles,
  onToast,
  isActiveTab,
}: InspectWorkspaceProps) {
  const imageSamples = useMemo(() => samples.filter((s) => s.kind === 'image'), [samples]);
  const imageUploads = useMemo(() => uploads.filter((u) => u.kind === 'image'), [uploads]);
  const allImages = useMemo(() => [...imageUploads, ...imageSamples], [imageUploads, imageSamples]);

  const [selectedMediaKey, setSelectedMediaKey] = useState<string | null>(null);
  const activeMedia = useMemo(() => {
    if (selectedMediaKey) {
      const found = allImages.find((m) => `${m.source_kind}:${m.id}` === selectedMediaKey);
      if (found) return found;
    }
    // Prefer crossing_shibuya.jpg if present, otherwise first image
    return (
      imageSamples.find((s) => s.name.includes('crossing_shibuya')) ||
      allImages[0] ||
      null
    );
  }, [selectedMediaKey, allImages, imageSamples]);

  // Panel collapse states
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);

  // Inference controls
  const [conf, setConf] = useState(0.4);
  const [iou, setIou] = useState(0.45);
  const [appliedIou, setAppliedIou] = useState(0.45);
  const [tiledOpen, setTiledOpen] = useState(false);
  const [tiled, setTiled] = useState<TiledConfig>({
    enabled: false,
    tile_size: 640,
    overlap: 0.2,
    full_image: true,
    drop_cut_boxes: true,
    merge: 'wbf',
  });
  const [ttaOpen, setTtaOpen] = useState(false);
  const [tta, setTta] = useState<TTAConfig>({
    enabled: false,
    flips: ['h'],
    scales: [1.0],
    merge: 'wbf',
  });
  const [ttaScalesPreset, setTtaScalesPreset] = useState('1.0');
  const [showTileGrid, setShowTileGrid] = useState(true);

  // Pre / Post controls
  const [prePostOpen, setPrePostOpen] = useState(false);
  const [tool, setTool] = useState<CanvasTool>('pan');
  const [roi, setRoi] = useState<[number, number, number, number] | null>(null);
  const [zone, setZone] = useState<Array<[number, number]> | null>(null);
  const [zoneMode, setZoneMode] = useState<ZoneMode>('center');
  const [qualityEnabled, setQualityEnabled] = useState(false);
  const [minBlur, setMinBlur] = useState(20);
  const [minArea, setMinArea] = useState(0);

  // Canvas & view states
  const [boxColorMode, setBoxColorMode] = useState<BoxColorMode>('class');
  const [showLabels, setShowLabels] = useState(true);
  const [hideBoxesKey, setHideBoxesKey] = useState(false);
  const [zoomScale, setZoomScale] = useState(1);
  const [dragOver, setDragOver] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [codeOpen, setCodeOpen] = useState(false);

  // Inference data
  const [autoRun, setAutoRun] = useState(false);
  const [lastRunKey, setLastRunKey] = useState<string | null>(null);
  const [loadedImg, setLoadedImg] = useState<HTMLImageElement | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [quickLoadingKey, setQuickLoadingKey] = useState<string | null>(null);

  // Right inspector states
  const [enabledClasses, setEnabledClasses] = useState<Set<string> | null>(null);
  const [showUncertainOnly, setShowUncertainOnly] = useState(false);
  const [sortKey, setSortKey] = useState<SortKey>('score');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const canvasRef = useRef<OpticalCanvasHandle | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const tableRowRefs = useRef<Map<number, HTMLTableRowElement>>(new Map());
  const predictAbortRef = useRef<AbortController | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);

  // Update defaults when switching model
  useEffect(() => {
    if (!activeModel) return;
    setConf(Math.min(0.95, Math.max(0.05, Number(activeModel.default_conf || 0.4))));
    const nextIou = Math.min(0.95, Math.max(0.1, Number(activeModel.default_iou || 0.45)));
    setIou(nextIou);
    setAppliedIou(nextIou);
  }, [activeModel?.id]);

  // Reset ROI/zone and clear stale detections when media changes
  useEffect(() => {
    predictAbortRef.current?.abort();
    setRoi(null);
    setZone(null);
    setSelectedId(null);
    setHoveredId(null);
    setEnabledClasses(null);
    setError(null);
    setResult(null);
    setLastRunKey(null);
    setLoading(false);
  }, [activeMedia?.source_kind, activeMedia?.id]);

  // Clear stale detections when switching models in manual mode
  useEffect(() => {
    if (autoRun) return;
    predictAbortRef.current?.abort();
    setResult(null);
    setLastRunKey(null);
    setSelectedId(null);
    setHoveredId(null);
    setError(null);
    setLoading(false);
  }, [activeModel?.id]);

  // Load HTMLImageElement for canvas rendering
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
    img.onerror = () => {
      if (!cancelled) {
        setLoadedImg(null);
        setError('Could not load image media.');
      }
    };
    img.src = activeMedia.url;
    return () => {
      cancelled = true;
    };
  }, [activeMedia?.url]);

  const inferenceConfigKey = useMemo(
    () =>
      JSON.stringify({
        modelId: activeModel?.id ?? null,
        nms: activeModel?.nms ?? null,
        sourceKind: activeMedia?.source_kind ?? null,
        sourceId: activeMedia?.id ?? null,
        iou: activeModel?.nms === 'none' ? null : iou,
        tiled,
        tta,
        roi,
        zone,
        zoneMode,
        qualityEnabled,
        minBlur,
        minArea,
      }),
    [
      activeModel?.id,
      activeModel?.nms,
      activeMedia?.source_kind,
      activeMedia?.id,
      iou,
      tiled,
      tta,
      roi,
      zone,
      zoneMode,
      qualityEnabled,
      minBlur,
      minArea,
    ],
  );

  const hasPendingChanges = Boolean(
    activeModel && activeMedia && lastRunKey !== null && lastRunKey !== inferenceConfigKey,
  );

  const runInference = useCallback(
    (overrideIou?: number) => {
      if (!activeModel || !activeMedia) {
        setResult(null);
        return;
      }
      predictAbortRef.current?.abort();
      const ctrl = new AbortController();
      predictAbortRef.current = ctrl;

      const iouVal = overrideIou ?? iou;
      setAppliedIou(iouVal);
      setLoading(true);
      setError(null);

      const payload = {
        model_id: activeModel.id,
        source_kind: activeMedia.source_kind,
        source_id: activeMedia.id,
        conf_floor: 0.05,
        iou: activeModel.nms === 'none' ? undefined : iouVal,
        enhancers: {
          tiled: tiled.enabled ? tiled : undefined,
          tta: tta.enabled ? tta : undefined,
        },
        pre: {
          roi: roi || undefined,
          quality_gate: qualityEnabled ? { enabled: true, min_blur: minBlur } : undefined,
        },
        post: {
          zone: zone && zone.length >= 3 ? { polygons: [zone], mode: zoneMode } : undefined,
          size: minArea > 0 ? { min_area: minArea } : undefined,
        },
      };

      const runKeySnapshot = inferenceConfigKey;
      predict(payload, ctrl.signal)
        .then((res) => {
          if (ctrl.signal.aborted) return;
          setResult(res);
          setSelectedId(null);
          setLastRunKey(runKeySnapshot);
        })
        .catch((err) => {
          if (ctrl.signal.aborted || err?.name === 'AbortError') return;
          setError(err instanceof Error ? err.message : 'Inference failed');
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setLoading(false);
        });
    },
    [
      activeModel,
      activeMedia,
      iou,
      tiled,
      tta,
      roi,
      zone,
      zoneMode,
      qualityEnabled,
      minBlur,
      minArea,
      inferenceConfigKey,
    ],
  );

  // Auto-run prediction when enabled and server-side params change
  useEffect(() => {
    if (!activeModel || !activeMedia) {
      setResult(null);
      setLastRunKey(null);
      return;
    }
    if (!autoRun) return;
    runInference(appliedIou);
    return () => {
      predictAbortRef.current?.abort();
    };
  }, [
    autoRun,
    activeModel?.id,
    activeModel?.nms,
    activeMedia?.source_kind,
    activeMedia?.id,
    appliedIou,
    tiled,
    tta,
    roi,
    zone,
    zoneMode,
    qualityEnabled,
    minBlur,
    minArea,
  ]);

  // Close export popover on outside click
  useEffect(() => {
    if (!exportOpen) return;
    const onDown = (e: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    window.addEventListener('mousedown', onDown);
    return () => window.removeEventListener('mousedown', onDown);
  }, [exportOpen]);

  // Keyboard shortcuts specific to Inspect stage
  useEffect(() => {
    if (!isActiveTab) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        e.preventDefault();
        if (activeModel && activeMedia) {
          runInference();
        }
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      if (e.key === 'h' || e.key === 'H') {
        setHideBoxesKey(true);
      } else if (e.key === '0') {
        canvasRef.current?.fit();
      } else if (e.key === '=' || e.key === '+') {
        canvasRef.current?.zoom100();
      } else if (e.key === 'ArrowLeft' && imageUploads.length > 1 && activeMedia) {
        const idx = imageUploads.findIndex((m) => m.id === activeMedia.id);
        if (idx > 0) {
          setSelectedMediaKey(`upload:${imageUploads[idx - 1].id}`);
        }
      } else if (e.key === 'ArrowRight' && imageUploads.length > 1 && activeMedia) {
        const idx = imageUploads.findIndex((m) => m.id === activeMedia.id);
        if (idx >= 0 && idx < imageUploads.length - 1) {
          setSelectedMediaKey(`upload:${imageUploads[idx + 1].id}`);
        }
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'h' || e.key === 'H') setHideBoxesKey(false);
    };
    const onPaste = (e: ClipboardEvent) => {
      const items = Array.from(e.clipboardData?.items || []);
      const files: File[] = [];
      for (const item of items) {
        if (item.kind === 'file' && item.type.startsWith('image/')) {
          const f = item.getAsFile();
          if (f) files.push(f);
        }
      }
      if (files.length > 0) {
        e.preventDefault();
        void handleFiles(files);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('paste', onPaste);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('paste', onPaste);
    };
  }, [isActiveTab, imageUploads, activeMedia, activeModel, runInference]);

  // Scroll selected detection row into view
  useEffect(() => {
    if (selectedId === null) return;
    const row = tableRowRefs.current.get(selectedId);
    row?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }, [selectedId]);

  const handleFiles = useCallback(
    async (files: File[]) => {
      const valid = files.filter((f) => f.type.startsWith('image/'));
      if (valid.length === 0) {
        onToast('error', 'Drop or paste image files (JPG, PNG, WebP).');
        return;
      }
      try {
        const uploaded = await onUploadFiles(valid);
        if (uploaded.length > 0) {
          setSelectedMediaKey(`upload:${uploaded[0].id}`);
          onToast('success', `Uploaded ${uploaded.length} image${uploaded.length > 1 ? 's' : ''}`);
        }
      } catch (err) {
        onToast('error', err instanceof Error ? err.message : 'Upload failed');
      }
    },
    [onUploadFiles, onToast],
  );

  // Build normalized detections from raw cached predictions (60fps zero-round-trip filtering!)
  const rawDetections: DetectionItem[] = useMemo(() => {
    if (!result) return [];
    return result.boxes.map((box, index) => {
      const classId = result.class_ids[index] ?? 0;
      const className = result.class_names[index] ?? result.class_names[classId] ?? `class_${classId}`;
      const width = Math.max(0, box[2] - box[0]);
      const height = Math.max(0, box[3] - box[1]);
      return {
        index,
        box,
        score: result.scores[index] ?? 0,
        classId,
        className,
        disagreement: result.disagreement ? result.disagreement[index] ?? null : null,
        width,
        height,
        area: width * height,
      };
    });
  }, [result]);

  const hasDisagreement = useMemo(
    () => rawDetections.some((d) => d.disagreement !== null && d.disagreement > 0),
    [rawDetections],
  );

  // Detections passing confidence threshold OR uncertain near-miss mode
  const thresholdDetections = useMemo(() => {
    if (showUncertainOnly) {
      return rawDetections.filter(
        (d) =>
          (d.score >= 0.25 && d.score < conf) ||
          (d.disagreement !== null && d.disagreement > 0.3 && d.score >= 0.25),
      );
    }
    return rawDetections.filter((d) => d.score >= conf);
  }, [rawDetections, conf, showUncertainOnly]);

  const classCounts = useMemo(() => {
    const map = new Map<string, { count: number; classId: number }>();
    for (const d of thresholdDetections) {
      const cur = map.get(d.className);
      if (cur) cur.count += 1;
      else map.set(d.className, { count: 1, classId: d.classId });
    }
    return Array.from(map.entries()).sort((a, b) => b[1].count - a[1].count);
  }, [thresholdDetections]);

  const visibleDetections = useMemo(() => {
    const filtered = enabledClasses
      ? thresholdDetections.filter((d) => enabledClasses.has(d.className))
      : thresholdDetections;
    return [...filtered].sort((a, b) => {
      const mult = sortDir === 'asc' ? 1 : -1;
      if (sortKey === 'className') return a.className.localeCompare(b.className) * mult;
      if (sortKey === 'disagreement') {
        return ((a.disagreement ?? -1) - (b.disagreement ?? -1)) * mult;
      }
      return (a[sortKey] - b[sortKey]) * mult;
    });
  }, [thresholdDetections, enabledClasses, sortKey, sortDir]);

  const canvasBoxes: CanvasBox[] = useMemo(
    () =>
      visibleDetections.map((d) => {
        const isSelected = selectedId === d.index;
        const isHovered = hoveredId === d.index;
        const color = isSelected
          ? '#e4572e'
          : showUncertainOnly
            ? '#e9a83b'
            : getClassColor(d.classId, boxColorMode);
        const disStr =
          d.disagreement !== null && d.disagreement > 0.01
            ? ` d:${d.disagreement.toFixed(2)}`
            : '';
        return {
          id: d.index,
          box: d.box,
          label: `${d.className} ${d.score.toFixed(2)}`,
          sublabel: `${Math.round(d.width)}x${Math.round(d.height)} px${disStr}`,
          color,
          dashed: showUncertainOnly && d.score < conf,
          disagreement: d.disagreement,
          highlighted: isHovered,
          selected: isSelected,
        };
      }),
    [visibleDetections, selectedId, hoveredId, boxColorMode, showUncertainOnly, conf],
  );

  const toggleClass = (name: string) => {
    setEnabledClasses((prev) => {
      if (!prev) {
        return new Set([name]);
      }
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next.size === 0 ? null : next;
    });
  };

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortKey(key);
      setSortDir(key === 'className' ? 'asc' : 'desc');
    }
  };

  async function handleExport(format: 'annotated_png' | 'json' | 'yolo' | 'coco' | 'csv') {
    if (!activeMedia || !result) return;
    setExportOpen(false);
    try {
      const { blob, filename } = await exportAnnotations({
        source_kind: activeMedia.source_kind,
        source_id: activeMedia.id,
        format,
        boxes: visibleDetections.map((d) => d.box),
        scores: visibleDetections.map((d) => d.score),
        class_ids: visibleDetections.map((d) => d.classId),
        class_names: visibleDetections.map((d) => d.className),
      });
      downloadBlob(blob, filename);
      onToast('success', `Exported ${filename}`);
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Export failed');
    }
  }

  async function handleQuickLoad(key: string, payload: { model: string; weights?: string }) {
    setQuickLoadingKey(key);
    try {
      const loaded = await onQuickLoadModel(payload);
      onSelectModel(loaded.id);
      onToast('success', `Loaded ${loaded.label}`);
    } catch (err) {
      if (err instanceof ApiError && err.code === 'TRUST_REQUIRED') {
        onOpenModelManager();
        onToast('info', 'This checkpoint requires explicit trust confirmation in Model Manager.');
      } else {
        onToast('error', err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setQuickLoadingKey(null);
    }
  }

  const readyCatalogModels = useMemo(
    () => catalogModels.filter((m) => m.local_ready).slice(0, 8),
    [catalogModels],
  );
  const readyLocalOnnx = useMemo(
    () => localFiles.filter((f) => f.kind === 'onnx' || f.kind === 'bundle').slice(0, 4),
    [localFiles],
  );

  const quality = result?.quality;
  const qualityOk =
    quality == null ? null : typeof quality.ok === 'boolean' ? quality.ok : quality.passed ?? true;
  const qualityBlur =
    quality == null ? null : (quality.blur ?? quality.blur_score ?? null);
  const qualityStd =
    quality == null ? null : (quality.std_dev ?? quality.std ?? quality.contrast ?? null);
  const qualityDark =
    quality == null ? null : (quality.dark_ratio ?? null);

  const codeState = {
    model: activeModel,
    imageName: activeMedia?.name || 'image.jpg',
    conf,
    iou: appliedIou,
    tiled,
    tta,
    roi,
    zone,
    zoneMode,
    qualityEnabled,
    minBlur,
    minArea,
  };

  const renderSortArrow = (key: SortKey) => {
    if (sortKey !== key) return null;
    return sortDir === 'asc' ? <ArrowUp size={10} /> : <ArrowDown size={10} />;
  };

  return (
    <div className="flex h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* LEFT RAIL */}
      {leftOpen && (
        <aside className="w-[272px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-r border-[var(--border)] flex flex-col">
          <div className="flex-1 min-h-0 overflow-y-auto flex flex-col">
          {/* Model selector */}
          <div className="p-3 border-b border-[var(--border-subtle)] space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[var(--ink-secondary)]">
                <span>Model</span>
                <InfoTip
                  label="About model selector"
                  text="Active detector kept in memory. Open Model Manager to load built-in models, local ONNX files, or exported bundles."
                />
              </span>
              <button
                type="button"
                onClick={onOpenModelManager}
                className="text-[11.5px] font-medium text-[var(--coral)] hover:underline flex items-center gap-1"
              >
                <Plus size={12} strokeWidth={2} />
                Load model
              </button>
            </div>
            <select
              value={activeModel?.id || ''}
              onChange={(e) => {
                if (e.target.value) onSelectModel(e.target.value);
              }}
              className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
              aria-label="Active detection model"
            >
              {loadedModels.length === 0 && <option value="">No model loaded</option>}
              {loadedModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label} ({m.device})
                </option>
              ))}
            </select>
          </div>

          {/* Media Picker */}
          <div className="p-3 border-b border-[var(--border-subtle)] space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[var(--ink-secondary)]">
                <span>Media</span>
                <InfoTip
                  label="About media picker"
                  text="Pick a bundled sample, drop multiple images for a batch filmstrip, or paste an image directly from the clipboard."
                />
              </span>
              <span className="text-[11px] font-mono text-[var(--ink-muted)] tabular-nums">
                {allImages.length}
              </span>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                void handleFiles(Array.from(e.dataTransfer.files));
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`cursor-pointer px-2.5 py-2.5 rounded-[4px] border border-dashed text-center transition-colors ${
                dragOver
                  ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                  : 'border-[var(--border-strong)] bg-[var(--bg-well)] hover:border-[var(--ink-muted)]'
              }`}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => {
                  const files = Array.from(e.target.files || []);
                  if (files.length > 0) void handleFiles(files);
                  e.target.value = '';
                }}
              />
              <div className="flex items-center justify-center gap-1.5 text-[11.5px] text-[var(--ink-secondary)]">
                <Upload size={13} strokeWidth={1.7} />
                <span>Drop images, browse, or paste</span>
              </div>
            </div>

            {allImages.length > 0 && (
              <div className="grid grid-cols-3 gap-1.5 max-h-[152px] overflow-y-auto pr-0.5">
                {allImages.map((m) => {
                  const key = `${m.source_kind}:${m.id}`;
                  const selected =
                    activeMedia?.source_kind === m.source_kind && activeMedia?.id === m.id;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedMediaKey(key)}
                      className={`group relative aspect-[4/3] rounded-[3px] overflow-hidden border transition-colors ${
                        selected
                          ? 'border-[var(--accent)]'
                          : 'border-[var(--border-subtle)] hover:border-[var(--border-strong)]'
                      }`}
                      title={m.hint ? `${m.name}: ${m.hint}` : m.name}
                    >
                      <img
                        src={m.url}
                        alt={m.name}
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                      <span
                        className="absolute inset-x-0 bottom-0 px-1 py-0.5 bg-[#0f1614]/82 text-[9.5px] font-mono text-[#f1e7d6] truncate text-left"
                        style={{ color: '#f1e7d6' }}
                      >
                        {m.name}
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Thresholds */}
          <div className="p-3 border-b border-[var(--border-subtle)] space-y-3">
            <div>
              <div className="flex items-center justify-between mb-0.5">
                <span className="inline-flex items-center gap-1.5">
                  <label htmlFor="inspect-conf" className="text-[12px] font-medium text-[var(--ink-secondary)]">
                    Confidence
                  </label>
                  <InfoTip
                    label="About confidence threshold"
                    text="Minimum score required to display a box. Filters cached raw predictions locally with no server request."
                  />
                </span>
                <span className="font-mono text-[12px] tabular-nums text-[var(--ink)]">
                  {conf.toFixed(2)}
                  <span className="text-[var(--ink-muted)] ml-1.5 text-[11px]">
                    ({thresholdDetections.length})
                  </span>
                </span>
              </div>
              <input
                id="inspect-conf"
                type="range"
                min={0.05}
                max={0.95}
                step={0.01}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
                className="odii-slider"
              />
            </div>

            <div>
              <div className="flex items-center justify-between mb-0.5">
                <span className="inline-flex items-center gap-1.5">
                  <label htmlFor="inspect-iou" className="text-[12px] font-medium text-[var(--ink-secondary)]">
                    IoU threshold
                  </label>
                  <InfoTip
                    label="About IoU threshold"
                    text="Overlap limit used by non-maximum suppression to merge duplicate boxes. Unused on NMS-free architectures like RF-DETR and D-FINE."
                  />
                </span>
                <span className="font-mono text-[12px] tabular-nums text-[var(--ink)]">
                  {activeModel?.nms === 'none' ? 'n/a' : iou.toFixed(2)}
                </span>
              </div>
              <input
                id="inspect-iou"
                type="range"
                min={0.1}
                max={0.95}
                step={0.01}
                value={iou}
                disabled={activeModel?.nms === 'none'}
                onChange={(e) => setIou(Number(e.target.value))}
                onPointerUp={() => setAppliedIou(iou)}
                onKeyUp={() => setAppliedIou(iou)}
                className="odii-slider"
              />
              {activeModel?.nms === 'none' && (
                <p className="text-[11px] text-[var(--ink-muted)] mt-0.5">
                  NMS-free architecture
                </p>
              )}
            </div>
          </div>

          {/* Tiling Accordion */}
          <div className="border-b border-[var(--border-subtle)]">
            <div className="flex items-center hover:bg-[var(--bg-hover)] transition-colors pr-3">
              <button
                type="button"
                onClick={() => setTiledOpen((v) => !v)}
                className="flex-1 min-w-0 flex items-center gap-1.5 pl-3 pr-1.5 py-2.5 text-[12px] font-semibold text-[var(--ink-secondary)] text-left"
                aria-expanded={tiledOpen}
              >
                <span>Tiling</span>
                {tiled.enabled && (
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--accent-soft)] text-[var(--coral)]">
                    {tiled.tile_size}px
                  </span>
                )}
              </button>
              <InfoTip
                label="About tiling"
                text="Splits high-resolution images into overlapping tiles to catch small objects, then merges boxes with WBF or NMS."
              />
              <button
                type="button"
                onClick={() => setTiledOpen((v) => !v)}
                className="ml-1.5 text-[var(--ink-secondary)]"
                aria-label={tiledOpen ? 'Collapse tiling options' : 'Expand tiling options'}
              >
                <ChevronDown
                  size={14}
                  strokeWidth={1.7}
                  className={`transition-transform ${tiledOpen ? 'rotate-180' : ''}`}
                />
              </button>
            </div>
            {tiledOpen && (
              <div className="px-3 pb-3 space-y-2.5">
                <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    checked={tiled.enabled}
                    onChange={(e) => setTiled((t) => ({ ...t, enabled: e.target.checked }))}
                  />
                  <span>Enable tiled inference (odii.tiled)</span>
                </label>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-[var(--ink-muted)] mb-1">
                      Tile size
                    </label>
                    <select
                      value={tiled.tile_size}
                      disabled={!tiled.enabled}
                      onChange={(e) => setTiled((t) => ({ ...t, tile_size: Number(e.target.value) }))}
                      className="odii-input w-full px-2 py-1 text-[11.5px] font-mono"
                    >
                      <option value={320}>320 px</option>
                      <option value={416}>416 px</option>
                      <option value={512}>512 px</option>
                      <option value={640}>640 px</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-[var(--ink-muted)] mb-1">
                      Merge
                    </label>
                    <select
                      value={tiled.merge}
                      disabled={!tiled.enabled}
                      onChange={(e) => setTiled((t) => ({ ...t, merge: e.target.value as MergeMethod }))}
                      className="odii-input w-full px-2 py-1 text-[11.5px] font-mono"
                    >
                      <option value="wbf">wbf</option>
                      <option value="nms">nms</option>
                      <option value="soft_nms">soft_nms</option>
                      <option value="diou_nms">diou_nms</option>
                    </select>
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-0.5">
                    <span>Overlap</span>
                    <span className="font-mono tabular-nums">{tiled.overlap.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.4}
                    step={0.05}
                    disabled={!tiled.enabled}
                    value={tiled.overlap}
                    onChange={(e) => setTiled((t) => ({ ...t, overlap: Number(e.target.value) }))}
                    className="odii-slider"
                  />
                </div>

                <label className="flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    disabled={!tiled.enabled}
                    checked={tiled.full_image}
                    onChange={(e) => setTiled((t) => ({ ...t, full_image: e.target.checked }))}
                  />
                  <span>Include full image pass</span>
                </label>
                <label className="flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    disabled={!tiled.enabled}
                    checked={tiled.drop_cut_boxes}
                    onChange={(e) => setTiled((t) => ({ ...t, drop_cut_boxes: e.target.checked }))}
                  />
                  <span>Drop cut edge boxes</span>
                </label>
                <label className="flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    disabled={!tiled.enabled}
                    checked={showTileGrid}
                    onChange={(e) => setShowTileGrid(e.target.checked)}
                  />
                  <span>Show tile grid overlay</span>
                </label>
              </div>
            )}
          </div>

          {/* TTA Accordion */}
          <div className="border-b border-[var(--border-subtle)]">
            <div className="flex items-center hover:bg-[var(--bg-hover)] transition-colors pr-3">
              <button
                type="button"
                onClick={() => setTtaOpen((v) => !v)}
                className="flex-1 min-w-0 flex items-center gap-1.5 pl-3 pr-1.5 py-2.5 text-[12px] font-semibold text-[var(--ink-secondary)] text-left"
                aria-expanded={ttaOpen}
              >
                <span>Test-time augmentation</span>
                {tta.enabled && (
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--accent-soft)] text-[var(--coral)]">
                    TTA
                  </span>
                )}
              </button>
              <InfoTip
                label="About test-time augmentation"
                text="Runs the detector on flipped or rescaled copies of the image and fuses predictions. Higher recall and disagreement scores, slower runtime."
              />
              <button
                type="button"
                onClick={() => setTtaOpen((v) => !v)}
                className="ml-1.5 text-[var(--ink-secondary)]"
                aria-label={ttaOpen ? 'Collapse TTA options' : 'Expand TTA options'}
              >
                <ChevronDown
                  size={14}
                  strokeWidth={1.7}
                  className={`transition-transform ${ttaOpen ? 'rotate-180' : ''}`}
                />
              </button>
            </div>
            {ttaOpen && (
              <div className="px-3 pb-3 space-y-2.5">
                <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    checked={tta.enabled}
                    onChange={(e) => setTta((t) => ({ ...t, enabled: e.target.checked }))}
                  />
                  <span>Enable TTA (odii.tta)</span>
                </label>

                <div className="flex items-center gap-3">
                  <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                    <input
                      type="checkbox"
                      className="odii-check"
                      disabled={!tta.enabled}
                      checked={tta.flips.includes('h')}
                      onChange={(e) =>
                        setTta((t) => ({
                          ...t,
                          flips: e.target.checked
                            ? Array.from(new Set([...t.flips, 'h']))
                            : t.flips.filter((f) => f !== 'h'),
                        }))
                      }
                    />
                    <span>H flip</span>
                  </label>
                  <label className="flex items-center gap-1.5 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                    <input
                      type="checkbox"
                      className="odii-check"
                      disabled={!tta.enabled}
                      checked={tta.flips.includes('v')}
                      onChange={(e) =>
                        setTta((t) => ({
                          ...t,
                          flips: e.target.checked
                            ? Array.from(new Set([...t.flips, 'v']))
                            : t.flips.filter((f) => f !== 'v'),
                        }))
                      }
                    />
                    <span>V flip</span>
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-[var(--ink-muted)] mb-1">
                      Scales
                    </label>
                    <select
                      value={ttaScalesPreset}
                      disabled={!tta.enabled}
                      onChange={(e) => {
                        setTtaScalesPreset(e.target.value);
                        setTta((t) => ({ ...t, scales: parseScalesPreset(e.target.value) }));
                      }}
                      className="odii-input w-full px-2 py-1 text-[11.5px] font-mono"
                    >
                      <option value="1.0">1.0</option>
                      <option value="0.83, 1.0, 1.2">0.83, 1.0, 1.2</option>
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-[var(--ink-muted)] mb-1">
                      Merge
                    </label>
                    <select
                      value={tta.merge}
                      disabled={!tta.enabled}
                      onChange={(e) => setTta((t) => ({ ...t, merge: e.target.value as MergeMethod }))}
                      className="odii-input w-full px-2 py-1 text-[11.5px] font-mono"
                    >
                      <option value="wbf">wbf</option>
                      <option value="nms">nms</option>
                      <option value="soft_nms">soft_nms</option>
                      <option value="diou_nms">diou_nms</option>
                    </select>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Pre / Post Tools */}
          <div className="border-b border-[var(--border-subtle)]">
            <div className="flex items-center hover:bg-[var(--bg-hover)] transition-colors pr-3">
              <button
                type="button"
                onClick={() => setPrePostOpen((v) => !v)}
                className="flex-1 min-w-0 flex items-center gap-1.5 pl-3 pr-1.5 py-2.5 text-[12px] font-semibold text-[var(--ink-secondary)] text-left"
                aria-expanded={prePostOpen}
              >
                <span>ROI, zone &amp; filters</span>
                {(roi || zone || qualityEnabled || minArea > 0) && (
                  <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)]" />
                )}
              </button>
              <InfoTip
                label="About ROI, zone, and filters"
                text="Draw a crop region (ROI) before inference, filter detections by a polygon zone, flag blurry inputs, or drop tiny boxes by pixel area."
              />
              <button
                type="button"
                onClick={() => setPrePostOpen((v) => !v)}
                className="ml-1.5 text-[var(--ink-secondary)]"
                aria-label={prePostOpen ? 'Collapse filter options' : 'Expand filter options'}
              >
                <ChevronDown
                  size={14}
                  strokeWidth={1.7}
                  className={`transition-transform ${prePostOpen ? 'rotate-180' : ''}`}
                />
              </button>
            </div>
            {prePostOpen && (
              <div className="px-3 pb-3 space-y-2.5">
                <div className="grid grid-cols-3 gap-1 p-0.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                  {(
                    [
                      { id: 'pan', label: 'Pan', icon: Hand },
                      { id: 'roi', label: 'ROI', icon: Scan },
                      { id: 'zone', label: 'Zone', icon: Pentagon },
                    ] as const
                  ).map((item) => {
                    const Icon = item.icon;
                    const active = tool === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setTool(item.id)}
                        className={`flex items-center justify-center gap-1 py-1 rounded-[3px] text-[11.5px] font-medium transition-colors ${
                          active
                            ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
                            : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
                        }`}
                      >
                        <Icon size={12} strokeWidth={1.7} />
                        {item.label}
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center justify-between gap-2">
                  <select
                    value={zoneMode}
                    onChange={(e) => setZoneMode(e.target.value as ZoneMode)}
                    className="odii-input flex-1 px-2 py-1 text-[11.5px]"
                    aria-label="Zone inclusion mode"
                  >
                    <option value="center">Zone mode: center</option>
                    <option value="any">Zone mode: any</option>
                    <option value="all">Zone mode: all</option>
                  </select>
                  {(roi || zone) && (
                    <button
                      type="button"
                      onClick={() => {
                        setRoi(null);
                        setZone(null);
                      }}
                      className="odii-btn-secondary px-2 py-1 text-[11px] flex items-center gap-1"
                    >
                      <Trash2 size={11} strokeWidth={1.7} />
                      Clear
                    </button>
                  )}
                </div>

                <label className="flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                  <input
                    type="checkbox"
                    className="odii-check"
                    checked={qualityEnabled}
                    onChange={(e) => setQualityEnabled(e.target.checked)}
                  />
                  <span>Input quality gate (min blur)</span>
                </label>

                {qualityEnabled && (
                  <div>
                    <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-0.5">
                      <span>Min blur score</span>
                      <span className="font-mono tabular-nums">{minBlur}</span>
                    </div>
                    <input
                      type="range"
                      min={5}
                      max={150}
                      step={5}
                      value={minBlur}
                      onChange={(e) => setMinBlur(Number(e.target.value))}
                      className="odii-slider"
                    />
                  </div>
                )}

                <div>
                  <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-0.5">
                    <span>Min box area (px²)</span>
                    <span className="font-mono tabular-nums">{minArea}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={25000}
                    step={250}
                    value={minArea}
                    onChange={(e) => setMinArea(Number(e.target.value))}
                    className="odii-slider"
                  />
                </div>
              </div>
            )}
          </div>
          </div>

          {/* Sticky Run Inference Footer */}
          <div className="shrink-0 p-3 border-t border-[var(--border)] bg-[var(--bg-chrome)] space-y-2">
            <div className="flex items-center justify-between gap-2 text-[11.5px]">
              <label className="flex items-center gap-1.5 cursor-pointer text-[var(--ink-secondary)]">
                <input
                  type="checkbox"
                  className="odii-check"
                  checked={autoRun}
                  onChange={(e) => setAutoRun(e.target.checked)}
                />
                <span>Auto-run</span>
              </label>
              <span
                className={`font-mono text-[11px] tabular-nums truncate ${
                  !autoRun && hasPendingChanges
                    ? 'text-[var(--accent)] font-medium'
                    : 'text-[var(--ink-muted)]'
                }`}
              >
                {!autoRun && result && hasPendingChanges
                  ? 'Changes pending'
                  : result
                    ? `Last run: ${formatMs(result.latency_ms)}`
                    : 'Ready to run'}
              </span>
            </div>
            <button
              type="button"
              disabled={!activeModel || !activeMedia}
              onClick={() => runInference()}
              className="odii-btn-primary w-full flex items-center justify-center gap-1.5 px-3 py-2 text-[12.5px]"
              title="Run inference (Cmd/Ctrl+Enter)"
            >
              {loading ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Play size={13} strokeWidth={1.8} />
                  Run inference
                </>
              )}
            </button>
          </div>
        </aside>
      )}

      {/* CENTER OPTICAL STAGE */}
      <div className="flex-1 min-w-0 h-full flex flex-col bg-[#0f1614] relative" role="region" aria-label="Optical inspection stage">
        <div className="flex-1 min-h-0 relative">
          <OpticalCanvas
            ref={canvasRef}
            image={loadedImg}
            imageWidth={result?.width || activeMedia?.width || loadedImg?.naturalWidth || 0}
            imageHeight={result?.height || activeMedia?.height || loadedImg?.naturalHeight || 0}
            boxes={canvasBoxes}
            tileGrid={result?.tile_grid}
            showTileGrid={showTileGrid && tiled.enabled}
            showBoxes={!hideBoxesKey}
            showLabels={showLabels}
            tool={tool}
            roi={roi}
            onRoiChange={(next) => {
              setRoi(next);
              setTool('pan');
            }}
            zone={zone}
            onZoneChange={(next) => {
              setZone(next);
              setTool('pan');
            }}
            hoveredId={hoveredId}
            selectedId={selectedId}
            onHoverBox={setHoveredId}
            onSelectBox={(id) => {
              setSelectedId(id);
              if (id !== null && !rightOpen) setRightOpen(true);
            }}
            onZoomChange={setZoomScale}
            emptySlot={
              !activeModel ? (
                <div className="absolute inset-0 z-20 flex items-center justify-center p-6 bg-[#0f1614]/82">
                  <div className="w-full max-w-xl rounded-[6px] border border-[#34423e] bg-[#17211f] text-[#f1e7d6] p-5 space-y-4">
                    <div>
                      <h1 className="text-[18px] font-semibold tracking-[-0.01em]">
                        Load a detector to inspect {activeMedia?.name || 'media'}
                      </h1>
                      <p className="text-[13px] text-[#c9c3b4] mt-1">
                        Choose a locally ready model or ONNX file for one-click inference.
                      </p>
                    </div>

                    {readyLocalOnnx.length > 0 && (
                      <div className="space-y-1.5">
                        <div className="text-[11.5px] font-medium text-[#9aa39a]">
                          Torch-free ONNX &amp; bundles
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                          {readyLocalOnnx.map((f) => {
                            const key = `qs-file:${f.path}`;
                            return (
                              <button
                                key={f.path}
                                type="button"
                                disabled={quickLoadingKey !== null}
                                onClick={() => handleQuickLoad(key, { model: f.path })}
                                className="flex items-center justify-between gap-2 px-3 py-2.5 rounded-[4px] bg-[#273632] hover:bg-[#2d3e3a] border border-[#34423e] text-left transition-colors"
                              >
                                <div className="min-w-0">
                                  <div className="font-mono text-[12px] font-semibold truncate text-[#f1e7d6]">
                                    {f.name}
                                  </div>
                                  <div className="text-[11px] font-mono text-[#9aa39a] tabular-nums">
                                    {f.kind} {formatBytes(f.size_bytes)}
                                  </div>
                                </div>
                                <span className="shrink-0 text-[11.5px] font-medium text-[#ff8a65] flex items-center gap-1">
                                  {quickLoadingKey === key ? (
                                    <Loader2 size={13} className="animate-spin" />
                                  ) : (
                                    'Load & inspect'
                                  )}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {readyCatalogModels.length > 0 && (
                      <div className="space-y-1.5">
                        <div className="text-[11.5px] font-medium text-[#9aa39a]">
                          Cached built-in models
                        </div>
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                          {readyCatalogModels.map((m) => {
                            const key = `qs-cat:${m.name}`;
                            return (
                              <button
                                key={m.name}
                                type="button"
                                disabled={quickLoadingKey !== null}
                                onClick={() =>
                                  handleQuickLoad(key, {
                                    model: m.name,
                                    weights: m.auto_download ? undefined : m.local_paths[0],
                                  })
                                }
                                className="px-2.5 py-2 rounded-[4px] bg-[#1f2c29] hover:bg-[#273632] border border-[#34423e] text-left transition-colors"
                              >
                                <div className="font-mono text-[12px] font-semibold text-[#f1e7d6] flex items-center justify-between gap-1">
                                  <span className="truncate">{m.name}</span>
                                  {quickLoadingKey === key && (
                                    <Loader2 size={11} className="animate-spin shrink-0 text-[#e4572e]" />
                                  )}
                                </div>
                                <div className="text-[10.5px] text-[#9aa39a] tabular-nums mt-0.5">
                                  {m.voc_ap !== null ? `VOC AP ${m.voc_ap.toFixed(1)}` : m.family}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    <div className="flex items-center justify-between pt-2 border-t border-[#2a3834]">
                      <span className="text-[11.5px] text-[#9aa39a]">
                        Need a custom path or Hugging Face model?
                      </span>
                      <button
                        type="button"
                        onClick={onOpenModelManager}
                        className="odii-btn-primary px-3 py-1.5 text-[12px]"
                      >
                        Open Model Manager
                      </button>
                    </div>
                  </div>
                </div>
              ) : null
            }
          />

          {/* Compact floating toggle pills for side rails */}
          <button
            type="button"
            onClick={() => setLeftOpen((v) => !v)}
            className="absolute top-2.5 left-2.5 z-10 p-1.5 rounded-[4px] bg-[#1f2c29]/90 text-[#f1e7d6] border border-[#34423e] hover:bg-[#273632] transition-colors"
            style={{ color: '#f1e7d6', backgroundColor: 'rgba(31, 44, 41, 0.92)' }}
            title={leftOpen ? 'Collapse left controls' : 'Expand left controls'}
            aria-label={leftOpen ? 'Collapse left controls' : 'Expand left controls'}
          >
            {leftOpen ? <PanelLeftClose size={14} strokeWidth={1.7} /> : <PanelLeftOpen size={14} strokeWidth={1.7} />}
          </button>

          <button
            type="button"
            onClick={() => setRightOpen((v) => !v)}
            className="absolute top-2.5 right-2.5 z-10 p-1.5 rounded-[4px] bg-[#1f2c29]/90 text-[#f1e7d6] border border-[#34423e] hover:bg-[#273632] transition-colors"
            style={{ color: '#f1e7d6', backgroundColor: 'rgba(31, 44, 41, 0.92)' }}
            title={rightOpen ? 'Collapse right inspector' : 'Expand right inspector'}
            aria-label={rightOpen ? 'Collapse right inspector' : 'Expand right inspector'}
          >
            {rightOpen ? <PanelRightClose size={14} strokeWidth={1.7} /> : <PanelRightOpen size={14} strokeWidth={1.7} />}
          </button>

          {/* Subtle top-center status chip during inference or error */}
          {loading && (
            <div className="pointer-events-none absolute top-2.5 left-1/2 -translate-x-1/2 z-10 stage-chrome px-2.5 py-1 rounded-[4px] flex items-center gap-1.5 text-[11.5px]">
              <Loader2 size={12} className="animate-spin text-[#e4572e]" />
              Running inference...
            </div>
          )}

          {error && !loading && (
            <div className="absolute top-2.5 left-1/2 -translate-x-1/2 z-10 px-3 py-1.5 rounded-[4px] bg-[#2a1917] border border-[#e05a47] text-[#f1e7d6] text-[12px] max-w-[70%] truncate">
              {error}
            </div>
          )}

          {hideBoxesKey && (
            <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 z-10 stage-chrome px-2.5 py-1 rounded-[4px] text-[11.5px] font-mono">
              Boxes hidden (release H to restore)
            </div>
          )}
        </div>

        {/* Batch filmstrip when multiple uploaded images exist */}
        {imageUploads.length > 1 && (
          <div className="shrink-0 h-14 flex items-center gap-2 px-3 bg-[#141d1b] border-t border-[#2a3834] overflow-x-auto">
            <button
              type="button"
              onClick={() => {
                const idx = imageUploads.findIndex((m) => m.id === activeMedia?.id);
                if (idx > 0) setSelectedMediaKey(`upload:${imageUploads[idx - 1].id}`);
              }}
              className="stage-btn p-1 shrink-0"
              aria-label="Previous uploaded image"
            >
              <ChevronLeft size={14} strokeWidth={1.7} />
            </button>
            {imageUploads.map((m) => {
              const selected = activeMedia?.source_kind === 'upload' && activeMedia?.id === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedMediaKey(`upload:${m.id}`)}
                  className={`relative h-10 w-14 rounded-[3px] overflow-hidden border shrink-0 transition-colors ${
                    selected ? 'border-[#e4572e]' : 'border-[#34423e] opacity-75 hover:opacity-100'
                  }`}
                  title={m.name}
                >
                  <img src={m.url} alt={m.name} className="w-full h-full object-cover" />
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => {
                const idx = imageUploads.findIndex((m) => m.id === activeMedia?.id);
                if (idx >= 0 && idx < imageUploads.length - 1) {
                  setSelectedMediaKey(`upload:${imageUploads[idx + 1].id}`);
                }
              }}
              className="stage-btn p-1 shrink-0"
              aria-label="Next uploaded image"
            >
              <ChevronRight size={14} strokeWidth={1.7} />
            </button>
          </div>
        )}

        {/* Bottom Telemetry & Action Strip */}
        <footer className="shrink-0 h-10 flex flex-nowrap items-center justify-between gap-2 px-3 bg-[var(--bg-chrome)] border-t border-[var(--border)] text-[var(--ink)] text-[11.5px] overflow-x-auto no-scrollbar">
          <div className="flex items-center gap-3 min-w-0 font-mono tabular-nums">
            <span className="text-[var(--ink)] truncate min-w-0 max-w-[180px]">
              {activeMedia?.name || 'No media'}
            </span>
            <span className="text-[var(--ink-muted)] shrink-0">
              {result ? `${result.width} x ${result.height}` : activeMedia ? `${activeMedia.width} x ${activeMedia.height}` : '0 x 0'}
            </span>
            {result && (
              <span className="text-[var(--coral)] shrink-0">
                {formatMs(result.latency_ms)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1 shrink-0">
            {/* Zoom controls */}
            <button
              type="button"
              onClick={() => canvasRef.current?.zoomOut()}
              className="odii-btn-ghost p-1.5 shrink-0"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <ZoomOut size={13} strokeWidth={1.7} />
            </button>
            <button
              type="button"
              onClick={() => canvasRef.current?.zoom100()}
              className="odii-btn-ghost px-1.5 py-1 font-mono tabular-nums text-[11px] min-w-[46px] shrink-0"
              title="Zoom to 100% (=)"
            >
              {Math.round(zoomScale * 100)}%
            </button>
            <button
              type="button"
              onClick={() => canvasRef.current?.zoomIn()}
              className="odii-btn-ghost p-1.5 shrink-0"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <ZoomIn size={13} strokeWidth={1.7} />
            </button>
            <button
              type="button"
              onClick={() => canvasRef.current?.fit()}
              className="odii-btn-ghost p-1.5 shrink-0"
              title="Fit to viewport (0)"
              aria-label="Fit to viewport"
            >
              <Maximize2 size={13} strokeWidth={1.7} />
            </button>

            <span className="w-px h-4 bg-[var(--border)] mx-1 shrink-0" />

            <button
              type="button"
              onClick={() => setShowLabels((v) => !v)}
              className={`px-2 py-1 rounded-[4px] flex items-center gap-1 text-[11px] shrink-0 transition-colors ${
                showLabels
                  ? 'bg-[var(--accent-soft)] text-[var(--coral)] font-medium'
                  : 'odii-btn-ghost'
              }`}
              title="Toggle box labels"
            >
              {showLabels ? <Eye size={12} strokeWidth={1.7} /> : <EyeOff size={12} strokeWidth={1.7} />}
              <span className="hidden sm:inline">Labels</span>
            </button>

            {tiled.enabled && (
              <button
                type="button"
                onClick={() => setShowTileGrid((v) => !v)}
                className={`px-2 py-1 rounded-[4px] flex items-center gap-1 text-[11px] shrink-0 transition-colors ${
                  showTileGrid
                    ? 'bg-[var(--accent-soft)] text-[var(--coral)] font-medium'
                    : 'odii-btn-ghost'
                }`}
                title="Toggle tile grid overlay"
              >
                <Grid size={12} strokeWidth={1.7} />
                <span className="hidden sm:inline">Grid</span>
              </button>
            )}

            <button
              type="button"
              onClick={() => setBoxColorMode((m) => (m === 'class' ? 'vermilion' : 'class'))}
              className="odii-btn-ghost px-2 py-1 flex items-center gap-1 text-[11px] shrink-0"
              title="Switch box color palette"
            >
              <span
                className="w-2.5 h-2.5 rounded-[1px] inline-block shrink-0"
                style={{ background: boxColorMode === 'vermilion' ? '#e4572e' : '#5aa09a' }}
              />
              <span className="hidden md:inline">
                {boxColorMode === 'vermilion' ? 'Vermilion' : 'By class'}
              </span>
            </button>

            <span className="w-px h-4 bg-[var(--border)] mx-1 shrink-0" />

            {/* Export dropdown */}
            <div ref={exportMenuRef} className="relative shrink-0">
              <button
                type="button"
                disabled={!result}
                onClick={() => setExportOpen((v) => !v)}
                className="odii-btn-ghost px-2 py-1 flex items-center gap-1 text-[11.5px] disabled:opacity-40 shrink-0"
              >
                <Download size={12.5} strokeWidth={1.7} />
                Export
              </button>
              {exportOpen && (
                <div
                  className="absolute bottom-full right-0 mb-1.5 w-44 rounded-[5px] border border-[var(--border)] bg-[var(--bg-popover)] py-1 z-30"
                  style={{ boxShadow: 'var(--shadow-popover)' }}
                >
                  {(
                    [
                      ['annotated_png', 'Annotated PNG'],
                      ['json', 'Detections JSON'],
                      ['yolo', 'YOLO .txt'],
                      ['coco', 'COCO JSON'],
                      ['csv', 'CSV table'],
                    ] as const
                  ).map(([fmt, label]) => (
                    <button
                      key={fmt}
                      type="button"
                      onClick={() => void handleExport(fmt)}
                      className="w-full text-left px-3 py-1.5 text-[12px] text-[var(--ink)] hover:bg-[var(--bg-hover)] transition-colors"
                    >
                      {label}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setCodeOpen(true)}
              className="odii-btn-ghost px-2 py-1 flex items-center gap-1 text-[11.5px] shrink-0"
              title="Copy reproducible Python and CLI snippet"
            >
              <Code2 size={12.5} strokeWidth={1.7} />
              <span className="hidden md:inline">Code</span>
            </button>
          </div>
        </footer>
      </div>

      {/* RIGHT INSPECTOR */}
      {rightOpen && (
        <aside className="w-[300px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-l border-[var(--border)] flex flex-col">
          {/* Summary strip */}
          <div className="p-3 border-b border-[var(--border-subtle)] space-y-2.5 shrink-0">
            <div className="grid grid-cols-3 gap-2">
              <div className="px-2 py-1.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Shown</div>
                <div className="font-mono text-[14px] font-semibold tabular-nums">
                  {visibleDetections.length}
                  <span className="text-[11px] font-normal text-[var(--ink-muted)]">
                    /{rawDetections.length}
                  </span>
                </div>
              </div>
              <div className="px-2 py-1.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Classes</div>
                <div className="font-mono text-[14px] font-semibold tabular-nums">
                  {classCounts.length}
                </div>
              </div>
              <div className="px-2 py-1.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Latency</div>
                <div className="font-mono text-[13px] font-semibold tabular-nums">
                  {result ? `${Math.round(result.latency_ms)}ms` : 'n/a'}
                </div>
              </div>
            </div>

            {/* Quality metrics row */}
            {quality && (
              <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[4px] bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[11px] font-mono tabular-nums">
                <span className="flex items-center gap-1.5">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      qualityOk ? 'bg-[var(--success)]' : 'bg-[var(--warning)]'
                    }`}
                  />
                  <span className="text-[var(--ink-secondary)] font-sans font-medium">
                    {qualityOk ? 'Quality pass' : 'Quality flag'}
                  </span>
                </span>
                <span className="flex items-center gap-2 text-[var(--ink-muted)]">
                  {qualityBlur !== null && <span>blur {Number(qualityBlur).toFixed(0)}</span>}
                  {qualityStd !== null && <span>std {Number(qualityStd).toFixed(0)}</span>}
                  {qualityDark !== null && <span>dark {(Number(qualityDark) * 100).toFixed(0)}%</span>}
                </span>
              </div>
            )}

            {/* Interactive SVG histogram */}
            <ConfHistogram
              scores={rawDetections.map((d) => d.score)}
              conf={conf}
              onChangeConf={setConf}
            />

            {/* Uncertain toggle */}
            <label className="flex items-center justify-between gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer pt-0.5">
              <span>Show uncertain / near-miss</span>
              <input
                type="checkbox"
                className="odii-check"
                checked={showUncertainOnly}
                onChange={(e) => setShowUncertainOnly(e.target.checked)}
              />
            </label>
          </div>

          {/* Class filter chips */}
          {classCounts.length > 0 && (
            <div className="px-3 py-2 border-b border-[var(--border-subtle)] shrink-0">
              <div className="flex flex-wrap gap-1.5 max-h-[82px] overflow-y-auto">
                <button
                  type="button"
                  onClick={() => setEnabledClasses(null)}
                  className={`px-2 py-0.5 rounded-full text-[11px] font-medium border transition-colors ${
                    enabledClasses === null
                      ? 'bg-[var(--accent)] border-[var(--accent)] text-[var(--accent-ink)]'
                      : 'bg-[var(--bg-elevated)] border-[var(--border)] text-[var(--ink-secondary)] hover:text-[var(--ink)]'
                  }`}
                >
                  All
                </button>
                {classCounts.map(([name, info]) => {
                  const active = enabledClasses === null || enabledClasses.has(name);
                  const swatch = getClassColor(info.classId, boxColorMode);
                  return (
                    <button
                      key={name}
                      type="button"
                      onClick={() => toggleClass(name)}
                      className={`flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] border transition-colors ${
                        active
                          ? 'bg-[var(--bg-elevated)] border-[var(--border-strong)] text-[var(--ink)]'
                          : 'bg-transparent border-[var(--border-subtle)] text-[var(--ink-muted)] opacity-60'
                      }`}
                    >
                      <span
                        className="w-2 h-2 rounded-full shrink-0"
                        style={{ background: swatch }}
                      />
                      <span>{name}</span>
                      <span className="font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                        {info.count}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Detections table header */}
          <div className="px-3 py-2 border-b border-[var(--border-subtle)] flex items-center justify-between shrink-0">
            <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[var(--ink-secondary)]">
              <span>Detections</span>
              <InfoTip
                label="About detections table"
                text="Sortable list of boxes matching the active confidence and class filters. Hover to highlight on canvas, or click to zoom and lock selection."
              />
            </span>
            <span className="font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
              {visibleDetections.length} shown
            </span>
          </div>

          {/* Sortable Detections Table */}
          <div className="flex-1 min-h-0 overflow-y-auto">
            {visibleDetections.length === 0 ? (
              <div className="p-4 text-[12px] text-[var(--ink-muted)] text-center leading-relaxed">
                {activeModel
                  ? result === null
                    ? activeMedia
                      ? loading
                        ? 'Running inference...'
                        : 'Click Run inference (⌘/Ctrl+Enter) to run detection on this image.'
                      : 'Select an image to run detection.'
                    : showUncertainOnly
                      ? 'No uncertain detections below threshold.'
                      : rawDetections.length > 0
                        ? `No detections above ${conf.toFixed(2)} (${rawDetections.length} below threshold). Lower Confidence or enable Tiling for small objects.`
                        : 'No detections found on this image.'
                  : 'Load a model to inspect detections.'}
              </div>
            ) : (
              <table className="w-full text-[11.5px] border-collapse">
                <thead className="sticky top-0 z-10 bg-[var(--bg-chrome)] border-b border-[var(--border)] text-[var(--ink-muted)]">
                  <tr>
                    <th className="text-left font-medium px-2 py-1.5 w-8">
                      <button type="button" onClick={() => toggleSort('index')} className="flex items-center gap-0.5">
                        # {renderSortArrow('index')}
                      </button>
                    </th>
                    <th className="text-left font-medium px-1.5 py-1.5">
                      <button type="button" onClick={() => toggleSort('className')} className="flex items-center gap-0.5">
                        Class {renderSortArrow('className')}
                      </button>
                    </th>
                    <th className="text-right font-medium px-1.5 py-1.5">
                      <button type="button" onClick={() => toggleSort('score')} className="ml-auto flex items-center gap-0.5">
                        Conf {renderSortArrow('score')}
                      </button>
                    </th>
                    <th className="text-right font-medium px-2 py-1.5">
                      <button type="button" onClick={() => toggleSort('area')} className="ml-auto flex items-center gap-0.5">
                        Size {renderSortArrow('area')}
                      </button>
                    </th>
                    {hasDisagreement && (
                      <th className="text-right font-medium px-2 py-1.5">
                        <button type="button" onClick={() => toggleSort('disagreement')} className="ml-auto flex items-center gap-0.5">
                          Dis {renderSortArrow('disagreement')}
                        </button>
                      </th>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {visibleDetections.map((d) => {
                    const isSelected = selectedId === d.index;
                    const isHovered = hoveredId === d.index;
                    const color = getClassColor(d.classId, boxColorMode);
                    return (
                      <tr
                        key={d.index}
                        ref={(el) => {
                          if (el) tableRowRefs.current.set(d.index, el);
                          else tableRowRefs.current.delete(d.index);
                        }}
                        onMouseEnter={() => setHoveredId(d.index)}
                        onMouseLeave={() => setHoveredId(null)}
                        onClick={() => {
                          setSelectedId(isSelected ? null : d.index);
                          if (!isSelected) canvasRef.current?.focusBox(d.box);
                        }}
                        className={`cursor-pointer transition-colors ${
                          isSelected
                            ? 'bg-[var(--accent-soft)]'
                            : isHovered
                              ? 'bg-[var(--bg-hover)]'
                              : ''
                        }`}
                      >
                        <td className="px-2 py-1.5 font-mono tabular-nums text-[var(--ink-muted)]">
                          {d.index + 1}
                        </td>
                        <td className="px-1.5 py-1.5 max-w-[110px]">
                          <span className="flex items-center gap-1.5 min-w-0">
                            <span
                              className="w-2 h-2 shrink-0"
                              style={{ background: color }}
                            />
                            <span className="truncate font-medium text-[var(--ink)]">
                              {d.className}
                            </span>
                          </span>
                        </td>
                        <td className="px-1.5 py-1.5 text-right font-mono tabular-nums">
                          <span
                            className="px-1.5 py-0.5 rounded-[3px]"
                            style={{
                              background: hexToRgba(
                                d.score >= 0.7 ? '#5ca377' : d.score >= 0.4 ? '#e9a83b' : '#e4572e',
                                0.16,
                              ),
                            }}
                          >
                            {d.score.toFixed(2)}
                          </span>
                        </td>
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                          {Math.round(d.width)}x{Math.round(d.height)}
                        </td>
                        {hasDisagreement && (
                          <td className="px-2 py-1.5 text-right font-mono tabular-nums text-[var(--ink-secondary)]">
                            {d.disagreement !== null ? d.disagreement.toFixed(2) : <Minus size={10} className="inline" />}
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
        </aside>
      )}

      {codeOpen && (
        <CodePopover
          pythonCode={buildPythonSnippet(codeState)}
          cliCode={buildCliSnippet(codeState)}
          onClose={() => setCodeOpen(false)}
        />
      )}
    </div>
  );
}
