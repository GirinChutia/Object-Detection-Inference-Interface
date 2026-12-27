import type {
  BenchResponse,
  CatalogResponse,
  DiffResponse,
  DiffSideConfig,
  ExportModelResponse,
  HealthResponse,
  LoadedModel,
  MediaItem,
  ModelFileInfo,
  PredictRequest,
  PredictResponse,
  SampleApiItem,
  TrackFrameResponse,
  TrackerMode,
} from './types';

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = 'INTERNAL') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

async function parseError(res: Response): Promise<ApiError> {
  try {
    const data = await res.json();
    const message =
      typeof data?.error === 'string' && data.error.length > 0
        ? data.error
        : `Request failed (${res.status})`;
    const code = typeof data?.code === 'string' ? data.code : 'INTERNAL';
    return new ApiError(message, res.status, code);
  } catch {
    return new ApiError(`Request failed (${res.status} ${res.statusText})`, res.status);
  }
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (err) {
    if (err instanceof TypeError) {
      // fetch only says "Failed to fetch" when the server can't be reached
      throw new Error("Can't reach ODII Studio. Check that `odii ui` is still running.");
    }
    throw err;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await request(url, init);
  if (!res.ok) {
    throw await parseError(res);
  }
  return (await res.json()) as T;
}

export async function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export async function getCatalog(): Promise<CatalogResponse> {
  return requestJson<CatalogResponse>('/api/catalog');
}

export async function getModels(): Promise<LoadedModel[]> {
  const data = await requestJson<{ models: LoadedModel[] }>('/api/models');
  return data.models;
}

export interface LoadModelPayload {
  model: string;
  weights?: string;
  config?: string;
  exp?: string;
  names?: string;
  size?: number;
  device?: string;
  trust?: boolean;
}

export async function inspectModel(
  payload: Pick<LoadModelPayload, 'model' | 'names' | 'config' | 'exp'>,
): Promise<ModelFileInfo> {
  const data = await requestJson<{ info: ModelFileInfo }>('/api/models/inspect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return data.info;
}

/** Hand a file from the file picker to the local server, which keeps it until it stops. */
export async function uploadModelFile(file: File): Promise<{ path: string; name: string }> {
  return requestJson(`/api/models/upload?name=${encodeURIComponent(file.name)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: file,
  });
}

export async function loadModel(payload: LoadModelPayload): Promise<LoadedModel> {
  const data = await requestJson<{ model: LoadedModel }>('/api/models/load', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return data.model;
}

export async function unloadModel(id: string): Promise<void> {
  await requestJson<{ deleted: boolean; id: string }>(`/api/models/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

export async function getSamples(): Promise<MediaItem[]> {
  const data = await requestJson<{ samples: SampleApiItem[] }>('/api/samples');
  return data.samples.map((s) => ({
    ...s,
    source_kind: 'sample',
  }));
}

export async function uploadMedia(file: File): Promise<MediaItem> {
  const form = new FormData();
  form.append('file', file);
  const data = await requestJson<Omit<MediaItem, 'source_kind'>>('/api/media/upload', {
    method: 'POST',
    body: form,
  });
  return {
    ...data,
    source_kind: 'upload',
  };
}

export async function predict(payload: PredictRequest, signal?: AbortSignal): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
}

export interface ExportAnnotationsPayload {
  source_kind: 'sample' | 'upload';
  source_id: string;
  format: 'yolo' | 'coco' | 'csv' | 'json' | 'annotated_png';
  boxes: Array<[number, number, number, number]>;
  scores: number[];
  class_ids: number[];
  class_names: string[];
}

export async function exportAnnotations(payload: ExportAnnotationsPayload): Promise<{ blob: Blob; filename: string }> {
  const res = await request('/api/export-annotations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw await parseError(res);
  }
  const cd = res.headers.get('Content-Disposition') || '';
  const match = cd.match(/filename="?([^";]+)"?/i);
  const extMap: Record<ExportAnnotationsPayload['format'], string> = {
    yolo: 'txt',
    coco: 'coco.json',
    csv: 'csv',
    json: 'json',
    annotated_png: 'annotated.png',
  };
  const filename = match ? match[1] : `detections.${extMap[payload.format]}`;
  const blob = await res.blob();
  return { blob, filename };
}

export interface DiffPayload {
  source_kind: 'sample' | 'upload';
  source_id: string;
  baseline: DiffSideConfig;
  candidate: DiffSideConfig;
  iou_match: number;
}

export async function runDiff(payload: DiffPayload): Promise<DiffResponse> {
  return requestJson<DiffResponse>('/api/diff', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export interface TrackStartPayload {
  model_id: string;
  source_kind: 'sample' | 'upload';
  source_id: string;
  tracker: TrackerMode;
  conf?: number;
  iou?: number;
  lost_seconds?: number;
  max_frames?: number;
  classes?: string[];
  class_groups?: string[][] | 'all' | null;
  save_video?: boolean;
}

export async function startTrack(payload: TrackStartPayload): Promise<{ job_id: string }> {
  return requestJson<{ job_id: string }>('/api/track/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export async function cancelTrack(jobId: string): Promise<void> {
  await requestJson<{ cancelled: boolean }>(`/api/track/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
  });
}

export async function sendTrackFrame(
  params: {
    session_id: string;
    model_id: string;
    tracker: TrackerMode;
    conf: number;
    iou: number;
    lost_seconds: number;
    reset?: boolean;
  },
  jpegBlob: Blob,
  signal?: AbortSignal,
): Promise<TrackFrameResponse> {
  const q = new URLSearchParams({
    session_id: params.session_id,
    model_id: params.model_id,
    tracker: params.tracker,
    conf: String(params.conf),
    iou: String(params.iou),
    lost_seconds: String(params.lost_seconds),
    reset: params.reset ? 'true' : 'false',
  });
  return requestJson<TrackFrameResponse>(`/api/track/frame?${q.toString()}`, {
    method: 'POST',
    headers: { 'Content-Type': 'image/jpeg' },
    body: jpegBlob,
    signal,
  });
}

export interface BenchPayload {
  model_id: string;
  source_kind?: 'sample' | 'upload';
  source_id?: string;
  enhancer?: null | 'tiled' | 'tta';
  batch_sizes: number[];
  runs: number;
  warmup: number;
}

export async function runBench(payload: BenchPayload): Promise<BenchResponse> {
  return requestJson<BenchResponse>('/api/bench', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export interface ExportModelPayload {
  model_id: string;
  out_dir: string;
  opset: number;
  half: boolean;
  verify: boolean;
  force_fixed_size: boolean;
  verify_source_kind?: 'sample' | 'upload';
  verify_source_id?: string;
}

export async function exportModel(payload: ExportModelPayload): Promise<ExportModelResponse> {
  return requestJson<ExportModelResponse>('/api/export-model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
