export type Theme = 'darkroom' | 'paper';

export type WorkspaceId = 'inspect' | 'compare' | 'track' | 'bench' | 'catalog';

export type MergeMethod = 'wbf' | 'nms' | 'soft_nms' | 'diou_nms';

export type ZoneMode = 'center' | 'any' | 'all';

export type TrackerMode = 'bytetrack' | 'cbiou' | 'botsort';

export type BoxColorMode = 'class' | 'single';

export type CanvasTool = 'pan' | 'roi' | 'zone';

export interface Capabilities {
  torch: boolean;
  onnx: boolean;
  export: boolean;
  detr: boolean;
  eval: boolean;
  ort_providers: string[];
}

export interface HealthResponse {
  status: string;
  version: string;
  capabilities: Capabilities;
  loaded_models: number;
}

export interface CatalogModel {
  name: string;
  family: string;
  input_size: number | null;
  weights_ext: string | null;
  default_weights: string | null;
  auto_download: boolean;
  nms: 'none' | 'class-agnostic' | 'per-class' | string;
  devices: Record<string, string>;
  license: string | null;
  weights_url: string | null;
  voc_ap: number | null;
  voc_ap50: number | null;
  voc_aps: number | null;
  voc_apm: number | null;
  voc_apl: number | null;
  voc_export_ap: number | null;
  supports_half: boolean;
  local_ready: boolean;
  local_paths: string[];
}

export interface LocalFile {
  path: string;
  name: string;
  kind: 'onnx' | 'bundle' | 'weights' | 'folder';
  size_bytes: number;
  suggested_model: string | null;
  title: string | null;
  num_classes: number | null;
  /** What the user has to supply: 'names', 'config' or 'exp' */
  needs: string[];
  /** Why ODII can't load the file, and what to do about it */
  problem: string | null;
  /** The published COCO weights of a built-in model, rather than the user's own */
  standard: boolean;
}

export interface ModelFileInfo {
  kind: 'name' | 'onnx' | 'bundle' | 'checkpoint' | 'folder';
  name: string;
  model: string | null;
  auto_download?: boolean;
  title: string | null;
  class_names: string[] | null;
  num_classes: number | null;
  input_size: number | null;
  needs: string[];
  problem: string | null;
  given_names: string[] | null;
  names_problem: string | null;
}

export interface CatalogResponse {
  models: CatalogModel[];
  local_files: LocalFile[];
}

export interface LoadedModel {
  id: string;
  label: string;
  target: string;
  weights: string | null;
  device: string;
  runtime: string;
  is_torch: boolean;
  class_names: string[];
  input_size: number | [number, number] | null;
  nms: string;
  default_conf: number;
  default_iou: number;
  supports_half: boolean;
  loaded_at: number | string;
  options: {
    names?: string[] | string;
    config?: string;
    exp?: string;
    size?: number;
    trust?: boolean;
  };
}

export interface MediaItem {
  id: string;
  name: string;
  kind: 'image' | 'video';
  source_kind: 'sample' | 'upload';
  group?: string;
  width: number;
  height: number;
  size_bytes: number;
  fps?: number;
  frame_count?: number;
  duration_s?: number;
  url: string;
  hint?: string;
}

export interface SampleApiItem {
  id: string;
  name: string;
  kind: 'image' | 'video';
  group: string;
  width: number;
  height: number;
  size_bytes: number;
  fps?: number;
  frame_count?: number;
  duration_s?: number;
  url: string;
  hint: string;
}

export interface QualityMetrics {
  ok?: boolean;
  passed?: boolean;
  blur?: number;
  blur_score?: number;
  std_dev?: number;
  std?: number;
  contrast?: number;
  dark_ratio?: number;
  bright_ratio?: number;
  mean_brightness?: number;
  reasons?: string[];
  [key: string]: unknown;
}

export interface TiledConfig {
  enabled: boolean;
  tile_size: number;
  overlap: number;
  full_image: boolean;
  drop_cut_boxes: boolean;
  merge: MergeMethod;
  /** Undefined until the user sets it */
  merge_iou?: number;
}

export interface TTAConfig {
  enabled: boolean;
  flips: string[];
  scales: number[];
  merge: MergeMethod;
  /** Undefined until the user sets it */
  merge_iou?: number;
}

export interface EnsembleConfig {
  enabled: boolean;
  /** Loaded models to combine with the active model */
  model_ids: string[];
  merge: MergeMethod;
  /** Overlap at which two models' boxes are the same object */
  merge_iou: number;
  /** By model id. A model that isn't listed gets 1. Only wbf uses them. */
  weights?: Record<string, number>;
}

export interface EnhancersConfig {
  ensemble?: EnsembleConfig;
  tiled?: TiledConfig;
  tta?: TTAConfig;
}

export interface PredictRequest {
  model_id: string;
  source_kind: 'sample' | 'upload';
  source_id: string;
  conf_floor: number;
  iou?: number;
  enhancers?: {
    ensemble?: EnsembleConfig;
    tiled?: {
      enabled: boolean;
      tile_size: number;
      overlap: number;
      full_image: boolean;
      drop_cut_boxes: boolean;
      merge: MergeMethod;
      merge_iou?: number;
    };
    tta?: {
      enabled: boolean;
      flips: string[];
      scales: number[];
      merge: MergeMethod;
      merge_iou?: number;
    };
  };
  pre?: {
    roi?: [number, number, number, number] | null;
    quality_gate?: {
      enabled: boolean;
      min_blur: number;
    };
  };
  post?: {
    zone?: {
      polygons: Array<Array<[number, number]>>;
      mode: ZoneMode;
    } | null;
    size?: {
      min_area?: number;
      max_area?: number;
    } | null;
  };
}

export interface PredictResponse {
  model_id: string;
  width: number;
  height: number;
  latency_ms: number;
  conf_floor: number;
  boxes: Array<[number, number, number, number]>;
  scores: number[];
  class_ids: number[];
  class_names: string[];
  disagreement: number[] | null;
  quality: QualityMetrics | null;
  tile_grid: Array<[number, number, number, number]> | null;
}

export interface DetectionItem {
  index: number;
  box: [number, number, number, number];
  score: number;
  classId: number;
  className: string;
  disagreement: number | null;
  width: number;
  height: number;
  area: number;
  trackId?: number;
}

export interface DiffSideConfig {
  model_id: string;
  conf: number;
  iou?: number;
  enhancers: {
    tiled?: {
      enabled: boolean;
      tile_size: number;
      overlap: number;
      full_image: boolean;
      drop_cut_boxes: boolean;
      merge: MergeMethod;
    };
    tta?: {
      enabled: boolean;
      flips: string[];
      scales: number[];
      merge: MergeMethod;
    };
  };
}

export interface DiffSideResult {
  latency_ms: number;
  boxes: Array<[number, number, number, number]>;
  scores: number[];
  class_ids: number[];
  class_names: string[];
}

export interface DiffMatch {
  baseline_idx: number;
  candidate_idx: number;
  iou: number;
  score_delta: number;
  same_class: boolean;
}

export interface DiffResponse {
  width: number;
  height: number;
  iou_match: number;
  baseline: DiffSideResult;
  candidate: DiffSideResult;
  matches: DiffMatch[];
  baseline_only: number[];
  candidate_only: number[];
  summary: {
    num_images?: number;
    total_matched?: number;
    total_only_baseline?: number;
    total_only_candidate?: number;
    miss_rate?: number;
    mean_iou?: number | null;
    mean_score_delta?: number | null;
    mean_baseline_ms?: number;
    mean_candidate_ms?: number;
    [key: string]: unknown;
  };
}

export interface TrackFrameEvent {
  index: number;
  timestamp?: number;
  frame_count?: number;
  latency_ms: number;
  width: number;
  height: number;
  jpeg_b64?: string;
  boxes: Array<[number, number, number, number]>;
  scores: number[];
  class_ids: number[];
  class_names: string[];
  track_ids: number[];
}

export interface TrackDoneEvent {
  frames?: number;
  tracks?: number;
  per_class?: Record<string, number>;
  median_latency_ms?: number | null;
  cancelled?: boolean;
  has_mp4?: boolean;
  has_jsonl?: boolean;
  [key: string]: unknown;
}

export interface TrackFrameResponse {
  session_id: string;
  latency_ms: number;
  width: number;
  height: number;
  boxes: Array<[number, number, number, number]>;
  scores: number[];
  class_ids: number[];
  class_names: string[];
  track_ids: number[];
}

export interface BenchResultRow {
  name?: string;
  batch_size?: number;
  device?: string;
  runtime?: string;
  p50_ms?: number;
  p95_ms?: number;
  mean_ms?: number;
  fps?: number;
  pre_ms?: number | null;
  model_ms?: number | null;
  post_ms?: number | null;
  peak_rss_mib?: number | null;
  vram_mib?: number | null;
  [key: string]: unknown;
}

export interface BenchResponse {
  report: {
    results?: BenchResultRow[];
    env?: Record<string, unknown>;
    runs?: number;
    warmup?: number;
    [key: string]: unknown;
  };
}

export interface ExportModelResponse {
  out_dir: string;
  manifest: Record<string, unknown>;
  onnx_bytes: number;
  verified: boolean;
}
