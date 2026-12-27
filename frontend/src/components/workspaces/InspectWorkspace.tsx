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
  Film,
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
  EnsembleConfig,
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
import { OdiiMark } from '../OdiiMark';
import { describeLocalFile } from '../../lib/modelFiles';
import { buildCliSnippet, buildPythonSnippet } from '../../lib/codeGen';
import { BRAND_MINT, getClassColor } from '../../lib/colors';
import { downloadBlob, formatDuration, formatMs, parseScalesPreset } from '../../lib/format';
import { isSupportedMediaFile, MEDIA_ACCEPT } from '../../lib/media';
import type { CanvasBox } from '../../lib/canvasUtils';

interface InspectWorkspaceProps {
  loadedModels: LoadedModel[];
  activeModel: LoadedModel | null;
  onSelectModel: (id: string) => void;
  onOpenModelManager: () => void;
  catalogModels: CatalogModel[];
  localFiles: LocalFile[];
  onCompleteModel: (path: string) => void;
  onQuickLoadModel: (payload: {
    model: string;
    weights?: string;
    device?: string;
    trust?: boolean;
  }) => Promise<LoadedModel>;
  samples: MediaItem[];
  uploads: MediaItem[];
  onUploadFiles: (files: File[]) => Promise<MediaItem[]>;
  onTrackVideo: (key: string) => void;
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
  isActiveTab: boolean;
}

type SortKey = 'index' | 'className' | 'score' | 'area' | 'disagreement';

function MatchOverlap({
  id,
  value,
  merge,
  disabled,
  tip,
  onChange,
}: {
  id: string;
  value: number;
  merge: MergeMethod;
  disabled: boolean;
  tip: string;
  onChange: (value: number) => void;
}) {
  return (
    <div>
      <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-0.5">
        <span className="inline-flex items-center gap-1.5">
          <label htmlFor={id}>Match overlap</label>
          <InfoTip label="About match overlap" text={tip} />
        </span>
        <span className="font-mono tabular-nums">{value.toFixed(2)}</span>
      </div>
      <input
        id={id}
        type="range"
        min={0.1}
        max={0.95}
        step={0.01}
        // soft-NMS lowers scores by how much boxes overlap, with no threshold
        disabled={disabled || merge === 'soft_nms'}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="odii-slider"
      />
      {merge === 'soft_nms' && (
        <p className="text-[11px] text-[var(--ink-muted)]">soft_nms doesn't use it.</p>
      )}
    </div>
  );
}

export function InspectWorkspace({
  loadedModels,
  activeModel,
  onSelectModel,
  onOpenModelManager,
  catalogModels,
  localFiles,
  onQuickLoadModel,
  onCompleteModel,
  samples,
  uploads,
  onUploadFiles,
  onTrackVideo,
  onToast,
  isActiveTab,
}: InspectWorkspaceProps) {
  const imageSamples = useMemo(() => samples.filter((s) => s.kind === 'image'), [samples]);
  const imageUploads = useMemo(() => uploads.filter((u) => u.kind === 'image'), [uploads]);
  const allImages = useMemo(() => [...imageUploads, ...imageSamples], [imageUploads, imageSamples]);
  const videoUploads = useMemo(() => uploads.filter((u) => u.kind === 'video'), [uploads]);
  const videoSamples = useMemo(() => samples.filter((s) => s.kind === 'video'), [samples]);
  const allVideos = useMemo(() => [...videoUploads, ...videoSamples], [videoUploads, videoSamples]);
  const [mediaFilter, setMediaFilter] = useState<'all' | 'image' | 'video'>('all');
  const allMedia = useMemo(() => [...uploads, ...samples], [uploads, samples]);
  const visibleMedia = useMemo(
    () =>
      mediaFilter === 'all'
        ? allMedia
        : allMedia.filter((m) => (mediaFilter === 'image' ? m.kind === 'image' : m.kind === 'video')),
    [allMedia, mediaFilter],
  );

  const [selectedMediaKey, setSelectedMediaKey] = useState<string | null>(null);
  const activeMedia = useMemo(() => {
    if (selectedMediaKey) {
      const found = allImages.find((m) => `${m.source_kind}:${m.id}` === selectedMediaKey);
      if (found) return found;
    }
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
  const [ensembleOpen, setEnsembleOpen] = useState(false);
  const [ensemble, setEnsemble] = useState<EnsembleConfig>({
    enabled: false,
    model_ids: [],
    merge: 'wbf',
    merge_iou: 0.55,
  });
  // by model id, as typed; empty or missing means 1
  const [weightText, setWeightText] = useState<Record<string, string>>({});
  const weightOf = (id: string) => (weightText[id] ? Number(weightText[id]) : 1);

  // The selection can name a model that has since been unloaded or become the active one,
  // so what is sent and shown is worked out from the models that are loaded now.
  const otherModels = loadedModels.filter((m) => m.id !== activeModel?.id);
  const members = ensemble.enabled
    ? otherModels.filter((m) => ensemble.model_ids.includes(m.id))
    : [];
  const combined = members.length > 0 && activeModel ? [activeModel, ...members] : [];
  const weighted = ensemble.merge === 'wbf' && combined.some((m) => weightOf(m.id) !== 1);
  const ensembleKey =
    members.length > 0
      ? JSON.stringify({
          enabled: true,
          model_ids: members.map((m) => m.id),
          merge: ensemble.merge,
          merge_iou: ensemble.merge_iou,
          weights: weighted
            ? Object.fromEntries(combined.map((m) => [m.id, weightOf(m.id)]))
            : undefined,
        })
      : '';
  const ensembleRequest = useMemo<EnsembleConfig | undefined>(
    () => (ensembleKey ? JSON.parse(ensembleKey) : undefined),
    [ensembleKey],
  );

  // The IoU slider matters when any model that runs has NMS, not only the active one.
  const nmsFree = (combined.length > 0 ? combined : [activeModel]).every((m) => m?.nms === 'none');

  // An untouched Match overlap on tiling or TTA merges as Studio did before it had one:
  // at the model's own IoU, which is sent when a model has NMS. When all are NMS-free,
  // nothing is sent, and a wrapper around another wrapper falls back to 0.45.
  const ownIou = Math.min(0.95, Math.max(0.1, Number(activeModel?.default_iou || 0.45)));
  const tiledIouDefault = nmsFree && members.length > 0 ? 0.45 : ownIou;
  const ttaIouDefault = nmsFree && (members.length > 0 || tiled.enabled) ? 0.45 : ownIou;
  const sentIou = (chosen: number | undefined) => chosen ?? (nmsFree ? undefined : ownIou);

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
        iou: nmsFree ? null : iou,
        ensemble: ensembleKey,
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
      nmsFree,
      ensembleKey,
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
        iou: nmsFree ? undefined : iouVal,
        enhancers: {
          ensemble: ensembleRequest,
          tiled: tiled.enabled ? { ...tiled, merge_iou: sentIou(tiled.merge_iou) } : undefined,
          tta: tta.enabled ? { ...tta, merge_iou: sentIou(tta.merge_iou) } : undefined,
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
      nmsFree,
      ensembleRequest,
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
    ensembleKey,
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
        if (item.kind === 'file' && (item.type.startsWith('image/') || item.type.startsWith('video/'))) {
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
      const valid = files.filter(isSupportedMediaFile);
      if (valid.length === 0) {
        onToast('error', 'Drop or paste images (JPG, PNG, WebP) or a video (MP4, MOV, MKV, WebM, AVI, M4V, OGV).');
        return;
      }
      try {
        const uploaded = await onUploadFiles(valid);
        if (uploaded.length > 0) {
          const firstImage = uploaded.find((m) => m.kind === 'image');
          const videoCount = uploaded.filter((m) => m.kind === 'video').length;
          const imageCount = uploaded.length - videoCount;
          if (firstImage) {
            setSelectedMediaKey(`upload:${firstImage.id}`);
          }
          if (videoCount > 0 && imageCount === 0) {
            setMediaFilter('video');
          }
          const parts = [
            imageCount > 0 ? `${imageCount} image${imageCount > 1 ? 's' : ''}` : '',
            videoCount > 0 ? `${videoCount} video${videoCount > 1 ? 's' : ''}` : '',
          ].filter(Boolean);
          onToast(
            'success',
            `Uploaded ${parts.join(' and ')}${videoCount > 0 ? ' — click a video to track it' : ''}`,
          );
        }
      } catch (err) {
        onToast('error', err instanceof Error ? err.message : 'Upload failed');
      }
    },
    [onUploadFiles, onToast],
  );

  // Build normalized detections from raw cached predictions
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
          ? BRAND_MINT
          : showUncertainOnly
            ? '#f3b94c'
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
        onCompleteModel(payload.weights || payload.model);
      } else {
        onToast('error', err instanceof Error ? err.message : 'Failed to load model');
      }
    } finally {
      setQuickLoadingKey(null);
    }
  }

  // Up to 4 quick-load chips: the user's own models first, then built-in ones on this computer
  const quickLoadChips = useMemo(() => {
    const chips: Array<{
      key: string;
      name: string;
      meta: string;
      payload: { model: string; weights?: string };
      incomplete?: boolean;
    }> = [];

    const ownFiles = localFiles.filter((f) => !f.standard && !f.problem).slice(0, 3);
    for (const f of ownFiles) {
      chips.push({
        key: `qs-file:${f.path}`,
        name: f.name,
        meta: describeLocalFile(f),
        payload: { model: f.path },
        incomplete: f.needs.length > 0,
      });
    }

    const preferredOrder = ['rfdetr-s', 'rfdetr-l', 'dfine-s', 'rfdetr-m', 'rfdetr-n', 'yolox-s'];
    const readyCatalog = catalogModels
      .filter((m) => m.local_ready)
      .sort((a, b) => {
        const ia = preferredOrder.indexOf(a.name);
        const ib = preferredOrder.indexOf(b.name);
        if (ia !== -1 && ib !== -1) return ia - ib;
        if (ia !== -1) return -1;
        if (ib !== -1) return 1;
        return (b.voc_ap ?? -1) - (a.voc_ap ?? -1);
      });

    for (const m of readyCatalog) {
      if (chips.length >= 4) break;
      chips.push({
        key: `qs-cat:${m.name}`,
        name: m.name,
        meta: m.voc_ap !== null ? `VOC AP ${m.voc_ap.toFixed(1)}` : m.family,
        payload: {
          model: m.name,
          weights: m.default_weights || m.local_paths[0] || undefined,
        },
      });
    }
    return chips;
  }, [localFiles, catalogModels]);

  const quality = result?.quality;
  const qualityOk =
    quality == null ? null : typeof quality.ok === 'boolean' ? quality.ok : quality.passed ?? true;
  const qualityBlur =
    quality == null ? null : (quality.blur ?? quality.blur_score ?? null);
  const qualityStd =
    quality == null ? null : (quality.std_dev ?? quality.std ?? quality.contrast ?? null);
  const qualityDark =
    quality == null ? null : (quality.dark_ratio ?? null);

  // Copy code passes merge_iou only where it differs from what the call would merge at
  const codeIou = (merge: MergeMethod, value: number, nmsFreeDefault: number) =>
    merge === 'soft_nms' || value === (nmsFree ? nmsFreeDefault : appliedIou) ? undefined : value;

  const codeState = {
    model: activeModel,
    imageName: activeMedia?.name || 'image.jpg',
    conf,
    iou: appliedIou,
    ensemble:
      members.length > 0
        ? {
            members,
            merge: ensemble.merge,
            mergeIou: codeIou(
              ensemble.merge,
              ensemble.merge_iou,
              tiled.enabled || tta.enabled ? 0.45 : ownIou,
            ),
            weights: weighted ? combined.map((m) => weightOf(m.id)) : undefined,
          }
        : null,
    tiled: {
      ...tiled,
      merge_iou: codeIou(tiled.merge, tiled.merge_iou ?? tiledIouDefault, tiledIouDefault),
    },
    tta: { ...tta, merge_iou: codeIou(tta.merge, tta.merge_iou ?? ttaIouDefault, ttaIouDefault) },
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
    <div className="odii-columns flex h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* LEFT RAIL */}
      {leftOpen && (
        <aside className="w-[296px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-r border-[var(--border)] flex flex-col">
          <div className="flex-1 min-h-0 overflow-y-auto flex flex-col">
            {/* Model selector */}
            <div className="p-3 border-b border-[var(--border-subtle)] space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[12px] font-semibold text-[var(--ink-secondary)]">
                  Model
                </span>
                <button
                  type="button"
                  onClick={onOpenModelManager}
                  className="text-[11.5px] font-medium text-[var(--accent-text)] hover:underline flex items-center gap-1"
                >
                  <Plus size={12} strokeWidth={2} />
                  Manage
                </button>
              </div>
              <select
                value={activeModel?.id || ''}
                onChange={(e) => {
                  if (e.target.value) onSelectModel(e.target.value);
                }}
                className="odii-select h-8 w-full px-2.5 text-[12px] font-mono"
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
                <span className="text-[12px] font-semibold text-[var(--ink-secondary)]">
                  Media
                </span>
                <span className="text-[10.5px] font-mono text-[var(--ink-muted)] tabular-nums">
                  {allImages.length} img · {allVideos.length} vid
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
                className={`cursor-pointer h-8 px-2.5 rounded-[6px] border border-dashed flex items-center justify-center transition-colors ${
                  dragOver
                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-strong)] bg-[var(--bg-well)]/70 hover:border-[var(--accent)] hover:bg-[var(--accent-soft)]/40'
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
                  accept={MEDIA_ACCEPT}
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    const files = Array.from(e.target.files || []);
                    if (files.length > 0) void handleFiles(files);
                    e.target.value = '';
                  }}
                />
                <div className="flex items-center justify-center gap-1.5 text-[11.5px] text-[var(--ink-secondary)]">
                  <Upload size={12} strokeWidth={1.7} />
                  <span>Drop, browse, or paste media</span>
                </div>
              </div>

              {allMedia.length > 0 && (
                <>
                  <div className="grid grid-cols-3 p-0.5 rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
                    {(
                      [
                        ['all', 'All', allMedia.length],
                        ['image', 'Images', allImages.length],
                        ['video', 'Videos', allVideos.length],
                      ] as const
                    ).map(([id, label, count]) => (
                      <button
                        key={id}
                        type="button"
                        onClick={() => setMediaFilter(id)}
                        className={`h-[26px] px-1.5 rounded-[5px] text-[11px] flex items-center justify-center gap-1 transition-all ${
                          mediaFilter === id
                            ? 'bg-[var(--bg-panel)] text-[var(--ink)] font-medium shadow-[0_1px_2px_rgba(15,23,42,0.08)]'
                            : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                        }`}
                      >
                        <span>{label}</span>
                        <span className="font-mono text-[10px] tabular-nums opacity-75">{count}</span>
                      </button>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-2 max-h-[244px] overflow-y-auto p-0.5 pr-1.5 odii-thin-scroll">
                    {visibleMedia.map((m) => {
                      const key = `${m.source_kind}:${m.id}`;
                      const isVideo = m.kind === 'video';
                      const selected =
                        !isVideo &&
                        activeMedia?.source_kind === m.source_kind &&
                        activeMedia?.id === m.id;
                      return (
                        <button
                          key={key}
                          type="button"
                          onClick={() => (isVideo ? onTrackVideo(key) : setSelectedMediaKey(key))}
                          className={`group flex flex-col min-w-0 rounded-[6px] overflow-hidden text-left transition-all ${
                            selected
                              ? 'ring-2 ring-[var(--accent)] bg-[var(--bg-panel)]'
                              : 'border border-[var(--border-subtle)] bg-[var(--bg-well)] hover:border-[var(--border-strong)]'
                          }`}
                          title={
                            isVideo
                              ? `${m.name} — open in Track workspace`
                              : m.hint
                                ? `${m.name}: ${m.hint}`
                                : m.name
                          }
                        >
                          <div className="relative w-full aspect-[16/10] overflow-hidden bg-[var(--bg-stage)]">
                            {isVideo ? (
                              <video
                                src={`${m.url}#t=0.1`}
                                preload="metadata"
                                muted
                                playsInline
                                className="absolute inset-0 w-full h-full object-cover"
                              />
                            ) : (
                              <img
                                src={m.url}
                                alt={m.name}
                                loading="lazy"
                                className="absolute inset-0 w-full h-full object-cover"
                              />
                            )}
                            {isVideo && (
                              <span className="absolute top-1 left-1 inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded-[4px] bg-black/70 text-[9px] font-mono tracking-tight text-white">
                                <Film size={9} strokeWidth={2} />
                                VIDEO
                              </span>
                            )}
                            {isVideo && m.duration_s != null && (
                              <span className="absolute bottom-1 right-1 px-1.5 py-0.5 rounded-[4px] bg-black/70 text-[9px] font-mono text-white tabular-nums">
                                {formatDuration(m.duration_s)}
                              </span>
                            )}
                          </div>
                          <div
                            className="flex items-center gap-1 px-1.5 py-1 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)]"
                            title={m.name}
                          >
                            {isVideo && <Play size={9} strokeWidth={2} className="shrink-0 text-[var(--accent-text)]" />}
                            <span className="flex-1 min-w-0 truncate text-[11px] font-mono text-[var(--ink-secondary)]">
                              {m.name}
                            </span>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                  {visibleMedia.length === 0 && (
                    <div className="py-2 text-center text-[10.5px] text-[var(--ink-muted)]">
                      {mediaFilter === 'video' ? 'No videos yet — upload one above.' : 'No images yet.'}
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Thresholds */}
            <div className="p-3 border-b border-[var(--border-subtle)] space-y-3">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label htmlFor="inspect-conf" className="text-[12px] font-medium text-[var(--ink-secondary)]">
                    Confidence
                  </label>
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
                <div className="flex items-center justify-between mb-1">
                  <span className="inline-flex items-center gap-1.5">
                    <label htmlFor="inspect-iou" className="text-[12px] font-medium text-[var(--ink-secondary)]">
                      IoU threshold
                    </label>
                    <InfoTip
                      label="About IoU threshold"
                      text="Overlap limit for a model's own non-maximum suppression, which removes duplicate boxes. NMS-free architectures like RF-DETR and D-FINE don't use it. Tiling, TTA and combined models have their own Match overlap."
                    />
                    {nmsFree && (
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--bg-well)] text-[var(--ink-muted)] border border-[var(--border-subtle)]">
                        NMS-free
                      </span>
                    )}
                  </span>
                  <span className="font-mono text-[12px] tabular-nums text-[var(--ink)]">
                    {nmsFree ? 'n/a' : iou.toFixed(2)}
                  </span>
                </div>
                <input
                  id="inspect-iou"
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.01}
                  value={iou}
                  disabled={nmsFree}
                  onChange={(e) => setIou(Number(e.target.value))}
                  onPointerUp={() => setAppliedIou(iou)}
                  onKeyUp={() => setAppliedIou(iou)}
                  className="odii-slider"
                />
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
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--optic-soft)] text-[var(--optic)]">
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
                        className="odii-select h-8 w-full px-2 text-[11.5px] font-mono"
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
                        className="odii-select h-8 w-full px-2 text-[11.5px] font-mono"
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

                  <MatchOverlap
                    id="inspect-tiled-match"
                    merge={tiled.merge}
                    value={tiled.merge_iou ?? tiledIouDefault}
                    disabled={!tiled.enabled}
                    tip="Match overlap is how much boxes from two tiles must overlap to count as the same object."
                    onChange={(merge_iou) => setTiled((t) => ({ ...t, merge_iou }))}
                  />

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
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--optic-soft)] text-[var(--optic)]">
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
                        className="odii-select h-8 w-full px-2 text-[11.5px] font-mono"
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
                        className="odii-select h-8 w-full px-2 text-[11.5px] font-mono"
                      >
                        <option value="wbf">wbf</option>
                        <option value="nms">nms</option>
                        <option value="soft_nms">soft_nms</option>
                        <option value="diou_nms">diou_nms</option>
                      </select>
                    </div>
                  </div>

                  <MatchOverlap
                    id="inspect-tta-match"
                    merge={tta.merge}
                    value={tta.merge_iou ?? ttaIouDefault}
                    disabled={!tta.enabled}
                    tip="Match overlap is how much boxes from two passes must overlap to count as the same object."
                    onChange={(merge_iou) => setTta((t) => ({ ...t, merge_iou }))}
                  />
                </div>
              )}
            </div>

            {/* Ensemble Accordion */}
            <div className="border-b border-[var(--border-subtle)]">
              <div className="flex items-center hover:bg-[var(--bg-hover)] transition-colors pr-3">
                <button
                  type="button"
                  onClick={() => setEnsembleOpen((v) => !v)}
                  className="flex-1 min-w-0 flex items-center gap-1.5 pl-3 pr-1.5 py-2.5 text-[12px] font-semibold text-[var(--ink-secondary)] text-left"
                  aria-expanded={ensembleOpen}
                >
                  <span>Combine models</span>
                  {members.length > 0 && (
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--optic-soft)] text-[var(--optic)]">
                      {members.length + 1} models
                    </span>
                  )}
                </button>
                <InfoTip
                  label="About combining models"
                  text="Runs several loaded models on the image and merges their boxes, matching classes by name. Each added model adds its own run time."
                />
                <button
                  type="button"
                  onClick={() => setEnsembleOpen((v) => !v)}
                  className="ml-1.5 text-[var(--ink-secondary)]"
                  aria-label={ensembleOpen ? 'Collapse model options' : 'Expand model options'}
                >
                  <ChevronDown
                    size={14}
                    strokeWidth={1.7}
                    className={`transition-transform ${ensembleOpen ? 'rotate-180' : ''}`}
                  />
                </button>
              </div>
              {ensembleOpen && (
                <div className="px-3 pb-3 space-y-2.5">
                  <label className="flex items-center gap-2 text-[12px] cursor-pointer">
                    <input
                      type="checkbox"
                      className="odii-check"
                      disabled={otherModels.length === 0}
                      checked={ensemble.enabled && otherModels.length > 0}
                      onChange={(e) => setEnsemble((c) => ({ ...c, enabled: e.target.checked }))}
                    />
                    <span>Enable ensemble (odii.ensemble)</span>
                  </label>

                  {otherModels.length === 0 ? (
                    <p className="text-[11px] text-[var(--ink-muted)]">
                      Load another model to combine.
                    </p>
                  ) : (
                    <>
                      <div className="space-y-1.5">
                        <div className="flex justify-end text-[11px] text-[var(--ink-muted)]">
                          <span className="w-[54px]">Weight</span>
                        </div>
                        {(activeModel ? [activeModel, ...otherModels] : otherModels).map((m) => {
                          const isActive = m.id === activeModel?.id;
                          const included = isActive || ensemble.model_ids.includes(m.id);
                          return (
                            <div key={m.id} className="flex items-center gap-2 min-h-8">
                              <label className="flex-1 min-w-0 flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer">
                                <input
                                  type="checkbox"
                                  className="odii-check"
                                  disabled={isActive || !ensemble.enabled}
                                  checked={included}
                                  onChange={(e) =>
                                    setEnsemble((c) => ({
                                      ...c,
                                      model_ids: e.target.checked
                                        ? [...c.model_ids, m.id]
                                        : c.model_ids.filter((id) => id !== m.id),
                                    }))
                                  }
                                />
                                <span className="min-w-0 truncate font-mono">
                                  {m.label} ({m.device})
                                </span>
                                {isActive && (
                                  <span className="shrink-0 text-[var(--ink-muted)]">active</span>
                                )}
                              </label>
                              {included && (
                                <input
                                  type="number"
                                  min={0}
                                  step={0.5}
                                  disabled={!ensemble.enabled || ensemble.merge !== 'wbf'}
                                  value={weightText[m.id] ?? '1'}
                                  onChange={(e) =>
                                    setWeightText((w) => ({ ...w, [m.id]: e.target.value }))
                                  }
                                  className="odii-input h-8 rounded-[6px] w-[54px] px-1.5 text-[11.5px] font-mono tabular-nums"
                                  aria-label={`Weight for ${m.label} (${m.device})`}
                                />
                              )}
                            </div>
                          );
                        })}
                      </div>
                      {ensemble.merge !== 'wbf' && (
                        <p className="text-[11px] text-[var(--ink-muted)]">Only wbf uses weights.</p>
                      )}
                      {ensemble.enabled && members.length === 0 && (
                        <p className="text-[11px] text-[var(--ink-muted)]">
                          Select at least one more model.
                        </p>
                      )}

                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-[11px] text-[var(--ink-muted)] mb-1">
                            Merge
                          </label>
                          <select
                            value={ensemble.merge}
                            disabled={!ensemble.enabled}
                            onChange={(e) =>
                              setEnsemble((c) => ({ ...c, merge: e.target.value as MergeMethod }))
                            }
                            className="odii-select h-8 w-full px-2 text-[11.5px] font-mono"
                          >
                            <option value="wbf">wbf</option>
                            <option value="nms">nms</option>
                            <option value="soft_nms">soft_nms</option>
                            <option value="diou_nms">diou_nms</option>
                          </select>
                        </div>
                      </div>

                      <MatchOverlap
                        id="inspect-ensemble-match"
                        merge={ensemble.merge}
                        value={ensemble.merge_iou}
                        disabled={!ensemble.enabled}
                        tip="Match overlap is how much two models' boxes must overlap to count as the same object."
                        onChange={(merge_iou) => setEnsemble((c) => ({ ...c, merge_iou }))}
                      />
                    </>
                  )}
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
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-[3px] bg-[var(--optic-soft)] text-[var(--optic)]">
                      Active
                    </span>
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
                  <div className="grid grid-cols-3 gap-0.5 p-0.5 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border)]">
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
                          className={`flex items-center justify-center gap-1 py-1 rounded-[4px] text-[11.5px] font-medium transition-colors ${
                            active
                              ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border-strong)]'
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
                      className="odii-select h-8 flex-1 px-2 text-[11.5px]"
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
                        className="odii-btn-secondary h-8 px-2 text-[11px] flex items-center gap-1"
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
                    ? 'text-[var(--accent-text)] font-medium'
                    : 'text-[var(--ink-muted)]'
                }`}
              >
                {loading
                  ? 'Running...'
                  : !autoRun && result && hasPendingChanges
                    ? 'Params changed'
                    : result
                      ? formatMs(result.latency_ms)
                      : 'Ready'}
              </span>
            </div>
            <button
              type="button"
              disabled={!activeModel || !activeMedia}
              onClick={() => runInference()}
              className="odii-btn-primary w-full h-[34px] rounded-[6px] flex items-center justify-center gap-1.5 px-3 text-[12.5px] font-medium"
              title="Run inference (Cmd/Ctrl+Enter)"
            >
              {loading ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  <span>Running...</span>
                </>
              ) : (
                <>
                  <Play size={13} strokeWidth={1.8} />
                  <span>Run inference</span>
                </>
              )}
            </button>
          </div>
        </aside>
      )}

      {/* CENTER OPTICAL STAGE */}
      <div className="odii-stage flex-1 min-w-0 h-full flex flex-col bg-[var(--bg-stage)] relative" role="region" aria-label="Optical inspection stage">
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
          />

          {/* Compact Bottom-Center Quick-Load Dock (unobstructed full-brightness image!) */}
          {!activeModel && (
            <div className="odii-fade-up absolute bottom-4 left-1/2 -translate-x-1/2 z-20 w-[min(640px,calc(100%-32px))] stage-chrome rounded-[10px] shadow-[var(--shadow-modal)] p-3.5 space-y-2.5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 min-w-0">
                  <OdiiMark className="w-[15px] h-[15px] shrink-0 text-[var(--ink)]" />
                  <h1 className="text-[13px] font-semibold text-[var(--ink)] truncate">
                    Load a detector to inspect {activeMedia?.name || 'media'}
                  </h1>
                </div>
                <button
                  type="button"
                  onClick={onOpenModelManager}
                  className="odii-btn-primary h-7 px-2.5 rounded-[6px] text-[11.5px] shrink-0"
                >
                  Load your model
                </button>
              </div>

              {quickLoadChips.length > 0 && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                  {quickLoadChips.map((chip) => {
                    const isBusy = quickLoadingKey === chip.key;
                    return (
                      <button
                        key={chip.key}
                        type="button"
                        disabled={quickLoadingKey !== null}
                        onClick={() =>
                          chip.incomplete
                            ? onCompleteModel(chip.payload.model)
                            : void handleQuickLoad(chip.key, chip.payload)
                        }
                        className="px-2.5 py-2 rounded-[6px] bg-[var(--bg-elevated)] hover:bg-[var(--bg-hover)] border border-[var(--border)] hover:border-[var(--accent)] text-left transition-colors disabled:opacity-60"
                      >
                        <div className="font-mono text-[11.5px] font-semibold text-[var(--ink)] flex items-center justify-between gap-1">
                          <span className="truncate">{chip.name}</span>
                          {isBusy && (
                            <Loader2 size={11} className="animate-spin shrink-0 text-[var(--accent)]" />
                          )}
                        </div>
                        <div className="text-[10.5px] font-mono text-[var(--ink-muted)] tabular-nums truncate mt-0.5">
                          {chip.meta}
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          )}

          {/* Theme-aware floating rail collapse toggles */}
          <button
            type="button"
            onClick={() => setLeftOpen((v) => !v)}
            className="absolute top-3 left-3 z-10 w-8 h-8 rounded-[6px] stage-chrome stage-btn flex items-center justify-center transition-colors"
            title={leftOpen ? 'Collapse left controls' : 'Expand left controls'}
            aria-label={leftOpen ? 'Collapse left controls' : 'Expand left controls'}
          >
            {leftOpen ? <PanelLeftClose size={14} strokeWidth={1.7} /> : <PanelLeftOpen size={14} strokeWidth={1.7} />}
          </button>

          <button
            type="button"
            onClick={() => setRightOpen((v) => !v)}
            className="absolute top-3 right-3 z-10 w-8 h-8 rounded-[6px] stage-chrome stage-btn flex items-center justify-center transition-colors"
            title={rightOpen ? 'Collapse right inspector' : 'Expand right inspector'}
            aria-label={rightOpen ? 'Collapse right inspector' : 'Expand right inspector'}
          >
            {rightOpen ? <PanelRightClose size={14} strokeWidth={1.7} /> : <PanelRightOpen size={14} strokeWidth={1.7} />}
          </button>

          {/* Subtle top-center status chip during inference or error */}
          {loading && (
            <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-10 stage-chrome px-2.5 py-1 rounded-[6px] flex items-center gap-1.5 text-[11.5px] text-[var(--ink)]">
              <Loader2 size={12} className="animate-spin text-[var(--accent)]" />
              Running inference...
            </div>
          )}

          {error && !loading && (
            <div className="absolute top-3 left-1/2 -translate-x-1/2 z-10 px-3 py-1.5 rounded-[6px] bg-[var(--bg-popover)] border border-[var(--danger)]/50 text-[var(--ink)] shadow-[var(--shadow-popover)] text-[12px] max-w-[70%] truncate">
              {error}
            </div>
          )}

          {hideBoxesKey && (
            <div className="pointer-events-none absolute bottom-4 left-1/2 -translate-x-1/2 z-10 stage-chrome px-2.5 py-1 rounded-[6px] text-[11.5px] font-mono text-[var(--ink)]">
              Boxes hidden (release H to restore)
            </div>
          )}
        </div>

        {/* Batch filmstrip when multiple uploaded images exist */}
        {imageUploads.length > 1 && (
          <div className="shrink-0 h-14 flex items-center gap-2 px-3 bg-[var(--bg-chrome)] border-t border-[var(--border)] overflow-x-auto">
            <button
              type="button"
              onClick={() => {
                const idx = imageUploads.findIndex((m) => m.id === activeMedia?.id);
                if (idx > 0) setSelectedMediaKey(`upload:${imageUploads[idx - 1].id}`);
              }}
              className="odii-btn-ghost w-7 h-7 rounded-[6px] flex items-center justify-center shrink-0"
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
                  className={`relative h-10 w-14 rounded-[5px] overflow-hidden shrink-0 transition-all ${
                    selected
                      ? 'ring-2 ring-[var(--accent)]'
                      : 'border border-[var(--border)] opacity-75 hover:opacity-100'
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
              className="odii-btn-ghost w-7 h-7 rounded-[6px] flex items-center justify-center shrink-0"
              aria-label="Next uploaded image"
            >
              <ChevronRight size={14} strokeWidth={1.7} />
            </button>
          </div>
        )}

        {/* Bottom Telemetry & Action Strip */}
        <footer className="shrink-0 h-10 flex flex-nowrap items-center justify-between gap-2 px-3 bg-[var(--bg-chrome)] border-t border-[var(--border)] text-[var(--ink)] text-[12px] overflow-x-auto no-scrollbar">
          <div className="flex items-center gap-2.5 min-w-0 font-mono tabular-nums">
            <span className="text-[12px] font-medium text-[var(--ink)] truncate min-w-0 max-w-[200px]">
              {activeMedia?.name || 'No media'}
            </span>
            <span className="text-[11.5px] text-[var(--ink-muted)] shrink-0">
              {result
                ? `${result.width} × ${result.height}`
                : activeMedia
                  ? `${activeMedia.width} × ${activeMedia.height}`
                  : '0 × 0'}
            </span>
            {result && (
              <span className="px-1.5 py-0.5 rounded-[4px] bg-[var(--optic-soft)] text-[var(--optic)] shrink-0 text-[11px]">
                {formatMs(result.latency_ms)}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {/* Grouped Zoom Controls */}
            <div className="bg-[var(--bg-well)] border border-[var(--border-subtle)] rounded-[6px] p-0.5 flex items-center">
              <button
                type="button"
                onClick={() => canvasRef.current?.zoomOut()}
                className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                title="Zoom out"
                aria-label="Zoom out"
              >
                <ZoomOut size={12.5} strokeWidth={1.7} />
              </button>
              <button
                type="button"
                onClick={() => canvasRef.current?.zoom100()}
                className="odii-btn-ghost h-6 px-1.5 rounded-[4px] font-mono tabular-nums text-[11px] min-w-[44px] flex items-center justify-center shrink-0"
                title="Zoom to 100% (=)"
              >
                {Math.round(zoomScale * 100)}%
              </button>
              <button
                type="button"
                onClick={() => canvasRef.current?.zoomIn()}
                className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                title="Zoom in"
                aria-label="Zoom in"
              >
                <ZoomIn size={12.5} strokeWidth={1.7} />
              </button>
              <button
                type="button"
                onClick={() => canvasRef.current?.fit()}
                className="odii-btn-ghost w-6 h-6 rounded-[4px] flex items-center justify-center shrink-0"
                title="Fit to viewport (0)"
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

            <button
              type="button"
              onClick={() => setBoxColorMode((m) => (m === 'class' ? 'single' : 'class'))}
              className="h-7 px-2.5 rounded-[6px] flex items-center gap-1.5 text-[12px] shrink-0 border border-[var(--border-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] transition-colors"
              title="Switch box color palette"
            >
              <span
                className="w-2.5 h-2.5 rounded-[2px] inline-block shrink-0"
                style={{ background: boxColorMode === 'single' ? BRAND_MINT : '#69c6fa' }}
              />
              <span className="hidden md:inline">
                {boxColorMode === 'single' ? 'One color' : 'By class'}
              </span>
            </button>

            {tiled.enabled && (
              <button
                type="button"
                onClick={() => setShowTileGrid((v) => !v)}
                className={`h-7 px-2.5 rounded-[6px] flex items-center gap-1.5 text-[12px] shrink-0 border transition-colors ${
                  showTileGrid
                    ? 'bg-[var(--bg-elevated)] border-[var(--border-strong)] text-[var(--ink)] font-medium'
                    : 'border-[var(--border-subtle)] bg-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)]'
                }`}
                title="Toggle tile grid overlay"
              >
                <Grid size={12.5} strokeWidth={1.7} />
                <span className="hidden sm:inline">Grid</span>
              </button>
            )}

            <span className="w-px h-4 bg-[var(--border-subtle)] mx-0.5 shrink-0" />

            {/* Export dropdown */}
            <div ref={exportMenuRef} className="relative shrink-0">
              <button
                type="button"
                disabled={!result}
                onClick={() => setExportOpen((v) => !v)}
                className="h-7 px-2.5 rounded-[6px] flex items-center gap-1.5 text-[12px] border border-[var(--border-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] disabled:opacity-40 shrink-0 transition-colors"
              >
                <Download size={12.5} strokeWidth={1.7} />
                Export
              </button>
              {exportOpen && (
                <div
                  className="odii-fade-up absolute bottom-full right-0 mb-1.5 w-44 rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-popover)] py-1 z-30"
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
              className="h-7 px-2.5 rounded-[6px] flex items-center gap-1.5 text-[12px] border border-[var(--border-subtle)] text-[var(--ink-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--ink)] shrink-0 transition-colors"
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
        <aside className="w-[308px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-l border-[var(--border)] flex flex-col">
          {/* Summary strip */}
          <div className="p-3 border-b border-[var(--border-subtle)] space-y-2.5 shrink-0">
            {/* Unified 3-Column KPI Bar */}
            <div className="grid grid-cols-3 divide-x divide-[var(--border-subtle)] rounded-[6px] bg-[var(--bg-well)] border border-[var(--border-subtle)] overflow-hidden">
              <div className="px-2.5 py-2">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Shown</div>
                <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                  {visibleDetections.length}
                  <span className="text-[11px] font-normal text-[var(--ink-muted)]">
                    /{rawDetections.length}
                  </span>
                </div>
              </div>
              <div className="px-2.5 py-2">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Classes</div>
                <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                  {classCounts.length}
                </div>
              </div>
              <div className="px-2.5 py-2">
                <div className="text-[10.5px] text-[var(--ink-muted)]">Latency</div>
                <div className="font-mono text-[15px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                  {result ? `${Math.round(result.latency_ms)}ms` : '--'}
                </div>
              </div>
            </div>

            {/* Quality metrics row */}
            {quality && (
              <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[11px] font-mono tabular-nums">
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
            <label className="flex items-center gap-2 text-[11.5px] text-[var(--ink-secondary)] cursor-pointer pt-0.5">
              <input
                type="checkbox"
                className="odii-check"
                checked={showUncertainOnly}
                onChange={(e) => setShowUncertainOnly(e.target.checked)}
              />
              <span>Show uncertain / near-miss</span>
            </label>
          </div>

          {/* Class filter chips (crisp rectangular instrument chips) */}
          {classCounts.length > 0 && (
            <div className="px-3 py-2 border-b border-[var(--border-subtle)] shrink-0">
              <div className="flex flex-wrap gap-1.5 max-h-[82px] overflow-y-auto">
                <button
                  type="button"
                  onClick={() => setEnabledClasses(null)}
                  className={`px-2 py-0.5 rounded-[4px] text-[11px] font-medium border transition-colors ${
                    enabledClasses === null
                      ? 'bg-[var(--accent)] border-[var(--accent)] text-[var(--accent-ink)]'
                      : 'bg-[var(--bg-well)] border-[var(--border)] text-[var(--ink-secondary)] hover:text-[var(--ink)]'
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
                      className={`flex items-center gap-1.5 px-2 py-0.5 rounded-[4px] text-[11px] border transition-colors ${
                        active
                          ? 'bg-[var(--bg-elevated)] border-[var(--border-strong)] text-[var(--ink)]'
                          : 'bg-transparent border-[var(--border-subtle)] text-[var(--ink-muted)] opacity-60'
                      }`}
                    >
                      <span
                        className="w-[7px] h-[7px] rounded-[1px] shrink-0"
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
            <span className="text-[12px] font-semibold text-[var(--ink-secondary)]">
              Detections
            </span>
            <span className="font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
              {visibleDetections.length} shown
            </span>
          </div>

          {/* Sortable Detections Table */}
          <div className="flex-1 min-h-0 overflow-y-auto">
            {visibleDetections.length === 0 ? (
              <div className="p-6 flex flex-col items-center justify-center gap-2 text-center">
                <Scan className="w-5 h-5 text-[var(--ink-muted)]/60" strokeWidth={1.6} />
                <div className="text-[12px] font-medium text-[var(--ink-secondary)]">
                  {activeModel
                    ? result === null
                      ? activeMedia
                        ? loading
                          ? 'Running inference...'
                          : 'No detections yet'
                        : 'No image selected'
                      : showUncertainOnly
                        ? 'No uncertain detections'
                        : rawDetections.length > 0
                          ? `Nothing above ${conf.toFixed(2)}`
                          : 'No detections found'
                    : 'No model loaded'}
                </div>
                <p className="text-[11px] text-[var(--ink-muted)] leading-relaxed max-w-[210px]">
                  {activeModel
                    ? result === null
                      ? activeMedia
                        ? loading
                          ? 'Analyzing image regions...'
                          : 'Run inference (⌘↵) to inspect objects.'
                        : 'Choose an image from the Media library.'
                      : showUncertainOnly
                        ? 'No near-miss boxes below the threshold.'
                        : rawDetections.length > 0
                          ? `${rawDetections.length} below threshold. Lower Confidence or enable Tiling.`
                          : 'Try lowering Confidence or enabling Tiling.'
                    : 'Load a model to inspect detections.'}
                </p>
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
                    const scoreTintClass =
                      d.score >= 0.7
                        ? 'bg-[var(--success-soft)] text-[var(--success)]'
                        : d.score >= 0.4
                          ? 'bg-[var(--warning-soft)] text-[var(--warning)]'
                          : 'bg-[var(--danger-soft)] text-[var(--danger)]';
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
                            ? 'bg-[var(--accent-soft)] shadow-[inset_2px_0_0_var(--accent)]'
                            : isHovered
                              ? 'bg-[var(--bg-hover)]'
                              : ''
                        }`}
                      >
                        <td className="px-2 py-1.5 font-mono tabular-nums text-[var(--ink-muted)]">
                          {d.index + 1}
                        </td>
                        <td className="px-1.5 py-1.5 max-w-[132px]">
                          <span className="flex items-center gap-1.5 min-w-0">
                            <span
                              className="w-2 h-2 rounded-[1px] shrink-0"
                              style={{ background: color }}
                            />
                            <span className="truncate font-medium text-[var(--ink)]">
                              {d.className}
                            </span>
                          </span>
                        </td>
                        <td className="px-1.5 py-1.5 text-right font-mono tabular-nums">
                          <span className={`px-1.5 py-0.5 rounded-[3px] font-medium ${scoreTintClass}`}>
                            {d.score.toFixed(2)}
                          </span>
                        </td>
                        <td className="px-2 py-1.5 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                          {Math.round(d.width)}×{Math.round(d.height)}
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
