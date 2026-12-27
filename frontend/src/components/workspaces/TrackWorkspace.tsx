import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Crosshair,
  Download,
  Film,
  Play,
  Square,
  Upload,
} from 'lucide-react';
import { cancelTrack, sendTrackFrame, startTrack } from '../../api';
import type {
  LoadedModel,
  MediaItem,
  TrackDoneEvent,
  TrackFrameEvent,
  TrackerMode,
} from '../../types';
import { OpticalCanvas } from '../OpticalCanvas';
import { InfoTip } from '../InfoTip';
import type { CanvasBox, TrailSeries } from '../../lib/canvasUtils';
import { getTrackColor } from '../../lib/colors';
import { formatDuration, formatMs, parseClassGroupsInput } from '../../lib/format';
import { isVideoFile, VIDEO_ACCEPT } from '../../lib/media';

interface TrackRosterEntry {
  trackId: number;
  classCounts: Map<string, number>;
  dominantClass: string;
  frames: number;
  lastScore: number;
  lastSeenFrame: number;
}

interface TrackWorkspaceProps {
  loadedModels: LoadedModel[];
  activeModel: LoadedModel | null;
  onOpenModelManager: () => void;
  samples: MediaItem[];
  uploads: MediaItem[];
  onUploadFiles: (files: File[]) => Promise<MediaItem[]>;
  preselectVideo: { key: string; nonce: number } | null;
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

function makeCameraSessionId(): string {
  const bytes = new Uint8Array(6);
  crypto.getRandomValues(bytes);
  return `cam-${Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')}`;
}

export function TrackWorkspace({
  loadedModels,
  activeModel,
  onOpenModelManager,
  samples,
  uploads,
  onUploadFiles,
  preselectVideo,
  onToast,
}: TrackWorkspaceProps) {
  const videoSamples = useMemo(() => samples.filter((s) => s.kind === 'video'), [samples]);
  const videoUploads = useMemo(() => uploads.filter((u) => u.kind === 'video'), [uploads]);
  const allVideos = useMemo(() => [...videoUploads, ...videoSamples], [videoUploads, videoSamples]);

  const [sourceMode, setSourceMode] = useState<'video' | 'webcam'>('video');
  const [selectedVideoKey, setSelectedVideoKey] = useState('');
  const [videoDragOver, setVideoDragOver] = useState(false);
  const activeVideo = useMemo(() => {
    if (selectedVideoKey) {
      const f = allVideos.find((v) => `${v.source_kind}:${v.id}` === selectedVideoKey);
      if (f) return f;
    }
    return allVideos[0] || null;
  }, [selectedVideoKey, allVideos]);

  const [modelId, setModelId] = useState('');
  const [tracker, setTracker] = useState<TrackerMode>('bytetrack');
  const [conf, setConf] = useState(0.4);
  const [iou, setIou] = useState(0.45);
  const [lostSeconds, setLostSeconds] = useState(1.0);
  const [maxFrames, setMaxFrames] = useState(150);
  const [classGroupsRaw, setClassGroupsRaw] = useState('');
  const [saveVideo, setSaveVideo] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [trailLength, setTrailLength] = useState(24);

  // Runtime state
  const [running, setRunning] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [doneInfo, setDoneInfo] = useState<TrackDoneEvent | null>(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [totalFrames, setTotalFrames] = useState<number | null>(null);
  const [liveFps, setLiveFps] = useState<number | null>(null);
  const [lastLatency, setLastLatency] = useState<number | null>(null);

  const [frameImage, setFrameImage] = useState<HTMLImageElement | HTMLCanvasElement | null>(null);
  const [frameDims, setFrameDims] = useState({ width: 0, height: 0 });
  const [canvasBoxes, setCanvasBoxes] = useState<CanvasBox[]>([]);
  const [roster, setRoster] = useState<TrackRosterEntry[]>([]);
  const [trails, setTrails] = useState<TrailSeries[]>([]);

  const esRef = useRef<EventSource | null>(null);
  const rosterMapRef = useRef<Map<number, TrackRosterEntry>>(new Map());
  const trailsMapRef = useRef<Map<number, Array<[number, number]>>>(new Map());
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Webcam refs
  const webcamActiveRef = useRef(false);
  const videoElRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const sessionIdRef = useRef(makeCameraSessionId());

  useEffect(() => {
    const valid = loadedModels.some((m) => m.id === modelId);
    if (!valid) {
      setModelId((activeModel || loadedModels[0])?.id ?? '');
    }
  }, [activeModel, loadedModels, modelId]);

  useEffect(() => {
    if (!preselectVideo) return;
    setSourceMode('video');
    setSelectedVideoKey(preselectVideo.key);
  }, [preselectVideo]);

  const stopAll = useCallback(async () => {
    webcamActiveRef.current = false;
    if (esRef.current) {
      esRef.current.close();
      esRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoElRef.current) {
      videoElRef.current.srcObject = null;
    }
    if (jobId) {
      try {
        await cancelTrack(jobId);
      } catch {
        // Ignore cancel errors if job already completed
      }
    }
    setRunning(false);
  }, [jobId]);

  useEffect(() => {
    return () => {
      webcamActiveRef.current = false;
      esRef.current?.close();
      streamRef.current?.getTracks().forEach((t) => t.stop());
      if (videoElRef.current) {
        videoElRef.current.srcObject = null;
      }
    };
  }, []);

  const ingestFrameDetections = useCallback(
    (
      idx: number,
      boxes: Array<[number, number, number, number]>,
      scores: number[],
      classIds: number[],
      classNames: string[],
      trackIds: number[],
    ) => {
      const nextBoxes: CanvasBox[] = [];
      const rMap = rosterMapRef.current;
      const tMap = trailsMapRef.current;

      for (let i = 0; i < boxes.length; i++) {
        const box = boxes[i];
        const tid = trackIds[i] ?? i;
        const score = scores[i] ?? 0;
        const clsName = classNames[i] ?? classNames[classIds[i]] ?? `class_${classIds[i]}`;
        const color = getTrackColor(tid);
        nextBoxes.push({
          id: tid,
          box,
          label: `#${tid} ${clsName} ${score.toFixed(2)}`,
          color,
        });

        const cx = (box[0] + box[2]) / 2;
        const cy = (box[1] + box[3]) / 2;
        const hist = tMap.get(tid) || [];
        hist.push([cx, cy]);
        if (hist.length > trailLength) {
          hist.splice(0, hist.length - trailLength);
        }
        tMap.set(tid, hist);

        const existing = rMap.get(tid);
        if (existing) {
          existing.frames += 1;
          existing.lastScore = score;
          existing.lastSeenFrame = idx;
          const cc = (existing.classCounts.get(clsName) || 0) + 1;
          existing.classCounts.set(clsName, cc);
          let bestCls = existing.dominantClass;
          let bestCnt = 0;
          existing.classCounts.forEach((v, k) => {
            if (v > bestCnt) {
              bestCnt = v;
              bestCls = k;
            }
          });
          existing.dominantClass = bestCls;
        } else {
          const map = new Map<string, number>();
          map.set(clsName, 1);
          rMap.set(tid, {
            trackId: tid,
            classCounts: map,
            dominantClass: clsName,
            frames: 1,
            lastScore: score,
            lastSeenFrame: idx,
          });
        }
      }

      setCanvasBoxes(nextBoxes);
      setRoster(
        Array.from(rMap.values())
          .sort((a, b) => b.lastSeenFrame - a.lastSeenFrame || b.frames - a.frames)
          .slice(0, 60),
      );
      setTrails(
        Array.from(tMap.entries())
          .filter(([, pts]) => pts.length >= 2)
          .map(([id, points]) => ({ id, color: getTrackColor(id), points })),
      );
    },
    [trailLength],
  );

  function resetStats() {
    rosterMapRef.current = new Map();
    trailsMapRef.current = new Map();
    setRoster([]);
    setTrails([]);
    setCanvasBoxes([]);
    setFrameIdx(0);
    setTotalFrames(null);
    setLiveFps(null);
    setLastLatency(null);
    setDoneInfo(null);
  }

  async function handleStartVideoTrack() {
    if (!activeVideo || !modelId) {
      onToast('error', 'Select a loaded model and a video source first.');
      return;
    }
    resetStats();
    const expectedTotal =
      activeVideo.frame_count && maxFrames > 0
        ? Math.min(activeVideo.frame_count, maxFrames)
        : activeVideo.frame_count || (maxFrames > 0 ? maxFrames : null);
    setTotalFrames(expectedTotal);
    setRunning(true);
    const streamStart = performance.now();
    let streamedCount = 0;
    try {
      const { job_id } = await startTrack({
        model_id: modelId,
        source_kind: activeVideo.source_kind,
        source_id: activeVideo.id,
        tracker,
        conf,
        iou,
        lost_seconds: lostSeconds,
        max_frames: maxFrames > 0 ? maxFrames : undefined,
        class_groups: parseClassGroupsInput(classGroupsRaw),
        save_video: saveVideo,
      });
      setJobId(job_id);
      const es = new EventSource(`/api/track/${encodeURIComponent(job_id)}/stream`);
      esRef.current = es;

      es.addEventListener('frame', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent).data) as TrackFrameEvent;
          streamedCount += 1;
          const idx = typeof data.index === 'number' ? data.index + 1 : streamedCount;
          setFrameIdx(idx);
          if (typeof data.frame_count === 'number') setTotalFrames(data.frame_count);
          const elapsed = Math.max(0.01, (performance.now() - streamStart) / 1000);
          setLiveFps(streamedCount / elapsed);
          setLastLatency(data.latency_ms);
          setFrameDims({ width: data.width, height: data.height });

          if (data.jpeg_b64) {
            const img = new Image();
            img.onload = () => setFrameImage(img);
            img.src = `data:image/jpeg;base64,${data.jpeg_b64}`;
          }
          ingestFrameDetections(
            idx,
            data.boxes,
            data.scores,
            data.class_ids,
            data.class_names,
            data.track_ids,
          );
        } catch {
          // Skip malformed event
        }
      });

      es.addEventListener('done', (ev) => {
        try {
          const data = JSON.parse((ev as MessageEvent).data) as TrackDoneEvent;
          setDoneInfo(data);
        } catch {
          setDoneInfo({});
        }
        setRunning(false);
        es.close();
        esRef.current = null;
      });

      es.addEventListener('error', (ev) => {
        if ((ev as MessageEvent).data) {
          try {
            const d = JSON.parse((ev as MessageEvent).data);
            onToast('error', d.error || 'Tracking failed');
          } catch {
            onToast('error', 'Tracking stream interrupted');
          }
        } else {
          onToast('error', "Lost the connection to ODII Studio. Check that `odii ui` is still running.");
        }
        setRunning(false);
        es.close();
        esRef.current = null;
      });
    } catch (err) {
      setRunning(false);
      onToast('error', err instanceof Error ? err.message : 'Failed to start tracking');
    }
  }

  async function handleStartWebcam() {
    if (!modelId) {
      onToast('error', 'Load a model before starting webcam tracking.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      onToast('error', 'Browser webcam API is unavailable on this origin.');
      return;
    }
    resetStats();
    const stopWebcamStream = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoElRef.current) {
        videoElRef.current.srcObject = null;
      }
    };
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      streamRef.current = stream;
      const vid = videoElRef.current;
      if (!vid) {
        stopWebcamStream();
        return;
      }
      vid.srcObject = stream;
      await vid.play();

      webcamActiveRef.current = true;
      setRunning(true);
      let localIdx = 0;
      let isFirst = true;
      const startTime = performance.now();

      const loop = async () => {
        if (!webcamActiveRef.current || !videoElRef.current) return;
        const v = videoElRef.current;
        if (v.videoWidth > 0 && v.videoHeight > 0) {
          const cap = captureCanvasRef.current || document.createElement('canvas');
          captureCanvasRef.current = cap;
          const targetW = Math.min(720, v.videoWidth);
          const scale = targetW / v.videoWidth;
          const targetH = Math.round(v.videoHeight * scale);
          if (cap.width !== targetW || cap.height !== targetH) {
            cap.width = targetW;
            cap.height = targetH;
          }
          const ctx = cap.getContext('2d');
          if (ctx) {
            ctx.drawImage(v, 0, 0, targetW, targetH);
            const blob = await new Promise<Blob | null>((resolve) =>
              cap.toBlob(resolve, 'image/jpeg', 0.8),
            );
            if (blob && webcamActiveRef.current) {
              try {
                const res = await sendTrackFrame(
                  {
                    session_id: sessionIdRef.current,
                    model_id: modelId,
                    tracker,
                    conf,
                    iou,
                    lost_seconds: lostSeconds,
                    reset: isFirst,
                  },
                  blob,
                );
                isFirst = false;
                localIdx += 1;
                const elapsed = Math.max(0.01, (performance.now() - startTime) / 1000);
                setFrameIdx(localIdx);
                setLiveFps(localIdx / elapsed);
                setLastLatency(res.latency_ms);
                setFrameDims({ width: res.width, height: res.height });
                setFrameImage(cap);
                ingestFrameDetections(
                  localIdx,
                  res.boxes,
                  res.scores,
                  res.class_ids,
                  res.class_names,
                  res.track_ids,
                );
              } catch (err) {
                onToast('error', err instanceof Error ? err.message : 'Frame tracking error');
                webcamActiveRef.current = false;
                stopWebcamStream();
                setRunning(false);
                return;
              }
            }
          }
        }
        if (webcamActiveRef.current) {
          window.requestAnimationFrame(() => {
            void loop();
          });
        }
      };

      void loop();
    } catch (err) {
      webcamActiveRef.current = false;
      stopWebcamStream();
      onToast('error', err instanceof Error ? err.message : 'Webcam permission denied');
      setRunning(false);
    }
  }

  async function handleUploadVideo(files: File[]) {
    const valid = files.filter(isVideoFile);
    if (valid.length === 0) {
      onToast('error', 'Select a video file (.mp4, .avi, .mov, .mkv, .webm, .m4v, .ogv).');
      return;
    }
    try {
      const up = await onUploadFiles(valid.slice(0, 1));
      if (up.length > 0) {
        setSelectedVideoKey(`upload:${up[0].id}`);
        onToast('success', `Uploaded ${up[0].name}`);
      }
    } catch (err) {
      onToast('error', err instanceof Error ? err.message : 'Video upload failed');
    }
  }

  const progressPct =
    totalFrames && totalFrames > 0
      ? Math.min(100, Math.round((frameIdx / totalFrames) * 100))
      : 0;

  const uniqueClassesCount = useMemo(() => {
    const set = new Set<string>();
    for (const r of roster) set.add(r.dominantClass);
    return set.size;
  }, [roster]);

  const activeVideoSpec = activeVideo
    ? `${activeVideo.name} · ${activeVideo.width}×${activeVideo.height}${
        activeVideo.duration_s ? ` · ${formatDuration(activeVideo.duration_s)}` : ''
      }`
    : 'No video selected';

  return (
    <div className="odii-columns flex h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* Hidden video element for webcam capture */}
      <video ref={videoElRef} className="hidden" muted playsInline />

      {/* Left Config Rail */}
      <aside className="w-[296px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-r border-[var(--border)] flex flex-col">
        <div className="flex-1 min-h-0 overflow-y-auto divide-y divide-[var(--border-subtle)]">
          {/* Source Toggle */}
          <div className="p-3">
            <div className="grid grid-cols-2 gap-0.5 p-0.5 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border)]">
              <button
                type="button"
                disabled={running}
                onClick={() => setSourceMode('video')}
                className={`flex items-center justify-center gap-1.5 h-7 rounded-[4px] text-[12px] font-medium transition-colors ${
                  sourceMode === 'video'
                    ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border-strong)]'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
                }`}
              >
                <Film size={13} strokeWidth={1.7} />
                Video file
              </button>
              <button
                type="button"
                disabled={running}
                onClick={() => setSourceMode('webcam')}
                className={`flex items-center justify-center gap-1.5 h-7 rounded-[4px] text-[12px] font-medium transition-colors ${
                  sourceMode === 'webcam'
                    ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border-strong)]'
                    : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
                }`}
              >
                <Camera size={13} strokeWidth={1.7} />
                Webcam
              </button>
            </div>
          </div>

          {/* Group 1: Source & model */}
          <div className="p-3 space-y-2.5">
            <div className="text-[11px] font-semibold text-[var(--ink-muted)]">
              Source &amp; model
            </div>

            <div className="space-y-1">
              <label className="block text-[12px] text-[var(--ink-secondary)]">Model</label>
              <select
                value={modelId}
                disabled={running}
                onChange={(e) => setModelId(e.target.value)}
                className="odii-select h-8 w-full px-2.5 text-[12px] font-mono"
              >
                {loadedModels.length === 0 && <option value="">No model loaded</option>}
                {loadedModels.map((m) => (
                  <option key={m.id} value={m.id}>{m.label} ({m.device})</option>
                ))}
              </select>
            </div>

            {sourceMode === 'video' ? (
              <div className="space-y-1.5">
                <label className="block text-[12px] text-[var(--ink-secondary)]">Source video</label>
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    if (!running) setVideoDragOver(true);
                  }}
                  onDragLeave={() => setVideoDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setVideoDragOver(false);
                    if (!running) void handleUploadVideo(Array.from(e.dataTransfer.files));
                  }}
                  onClick={() => {
                    if (!running) fileInputRef.current?.click();
                  }}
                  className={`cursor-pointer min-h-[44px] px-3 py-2 rounded-[6px] border border-dashed flex items-center justify-center gap-2 text-[11.5px] transition-colors ${
                    running ? 'opacity-50 cursor-not-allowed' : ''
                  } ${
                    videoDragOver
                      ? 'border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent-text)]'
                      : 'border-[var(--border-strong)] bg-[var(--bg-well)]/70 text-[var(--ink-secondary)] hover:border-[var(--accent)] hover:bg-[var(--accent-soft)]/40'
                  }`}
                  role="button"
                  tabIndex={running ? -1 : 0}
                  onKeyDown={(e) => {
                    if (!running && (e.key === 'Enter' || e.key === ' ')) fileInputRef.current?.click();
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={VIDEO_ACCEPT}
                    className="hidden"
                    onChange={(e) => {
                      const files = Array.from(e.target.files || []);
                      if (files.length) void handleUploadVideo(files);
                      e.target.value = '';
                    }}
                  />
                  <Upload size={13} strokeWidth={1.7} />
                  <span>Drop video or click to upload</span>
                </div>
                <select
                  value={activeVideo ? `${activeVideo.source_kind}:${activeVideo.id}` : ''}
                  disabled={running}
                  onChange={(e) => setSelectedVideoKey(e.target.value)}
                  className="odii-select h-8 w-full px-2.5 text-[12px]"
                >
                  {allVideos.length === 0 && <option value="">No sample videos found</option>}
                  {allVideos.map((v) => (
                    <option key={`${v.source_kind}:${v.id}`} value={`${v.source_kind}:${v.id}`}>
                      {v.name} ({v.width}×{v.height}{v.duration_s ? `, ${formatDuration(v.duration_s)}` : ''})
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <div className="px-2.5 py-2 rounded-[5px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[11.5px] text-[var(--ink-secondary)]">
                Browser webcam input. Video frames stay local.
              </div>
            )}
          </div>

          {/* Group 2: Tracking parameters */}
          <div className="p-3 space-y-2.5">
            <div className="text-[11px] font-semibold text-[var(--ink-muted)]">
              Tracking parameters
            </div>

            <div className="space-y-1">
              <label className="block text-[12px] text-[var(--ink-secondary)]">Tracker</label>
              <select
                value={tracker}
                disabled={running}
                onChange={(e) => setTracker(e.target.value as TrackerMode)}
                className="odii-select h-8 w-full px-2.5 text-[12px] font-mono"
              >
                <option value="bytetrack">bytetrack (default)</option>
                <option value="cbiou">cbiou</option>
                <option value="botsort">botsort (camera motion)</option>
              </select>
              {tracker === 'botsort' && (
                <p className="text-[11px] text-[var(--ink-muted)] leading-snug">
                  Includes camera-motion compensation for panning or handheld clips.
                </p>
              )}
            </div>

            <div>
              <div className="flex justify-between text-[11.5px] mb-1">
                <span className="text-[var(--ink-secondary)]">Confidence</span>
                <span className="font-mono tabular-nums text-[var(--ink)]">{conf.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                disabled={running}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
                className="odii-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-[11.5px] mb-1">
                <span className="text-[var(--ink-secondary)]">IoU threshold</span>
                <span className="font-mono tabular-nums text-[var(--ink)]">{iou.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                disabled={running}
                value={iou}
                onChange={(e) => setIou(Number(e.target.value))}
                className="odii-slider"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11px] text-[var(--ink-muted)] mb-1">Lost (s)</label>
                <input
                  type="number"
                  min={0.2}
                  max={10}
                  step={0.2}
                  disabled={running}
                  value={lostSeconds}
                  onChange={(e) => setLostSeconds(Number(e.target.value))}
                  className="odii-input h-8 w-full px-2 text-[12px] font-mono tabular-nums"
                />
              </div>
              {sourceMode === 'video' && (
                <div>
                  <label className="block text-[11px] text-[var(--ink-muted)] mb-1">Max frames</label>
                  <input
                    type="number"
                    min={10}
                    max={5000}
                    step={10}
                    disabled={running}
                    value={maxFrames}
                    onChange={(e) => setMaxFrames(Number(e.target.value))}
                    className="odii-input h-8 w-full px-2 text-[12px] font-mono tabular-nums"
                  />
                </div>
              )}
            </div>

            {sourceMode === 'video' && (
              <div className="space-y-1">
                <span className="inline-flex items-center gap-1.5">
                  <label className="text-[11.5px] text-[var(--ink-secondary)]">
                    Class groups
                  </label>
                  <InfoTip
                    label="About class groups"
                    text="Lets objects keep the same track ID when predictions flicker between similar labels, one comma-separated group per line (or type all)."
                  />
                </span>
                <textarea
                  rows={2}
                  disabled={running}
                  value={classGroupsRaw}
                  onChange={(e) => setClassGroupsRaw(e.target.value)}
                  placeholder={'car,truck,bus\nor "all"'}
                  className="odii-input w-full px-2.5 py-1.5 text-[11.5px] font-mono resize-none"
                />
              </div>
            )}
          </div>

          {/* Group 3: Recording & trails */}
          <div className="p-3 space-y-2.5">
            <div className="text-[11px] font-semibold text-[var(--ink-muted)]">
              Recording &amp; trails
            </div>

            {sourceMode === 'video' && (
              <label className="flex items-center gap-2 text-[12px] text-[var(--ink-secondary)] cursor-pointer">
                <input
                  type="checkbox"
                  className="odii-check"
                  disabled={running}
                  checked={saveVideo}
                  onChange={(e) => setSaveVideo(e.target.checked)}
                />
                <span>Save annotated MP4</span>
              </label>
            )}

            <label className="flex items-center gap-2 text-[12px] text-[var(--ink-secondary)] cursor-pointer">
              <input
                type="checkbox"
                className="odii-check"
                checked={showTrails}
                onChange={(e) => setShowTrails(e.target.checked)}
              />
              <span>Motion trails</span>
            </label>

            {showTrails && (
              <div>
                <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-1">
                  <span>Trail length</span>
                  <span className="font-mono tabular-nums">{trailLength} f</span>
                </div>
                <input
                  type="range"
                  min={6}
                  max={60}
                  step={2}
                  value={trailLength}
                  onChange={(e) => setTrailLength(Number(e.target.value))}
                  className="odii-slider"
                />
              </div>
            )}
          </div>
        </div>

        {/* Sticky Footer */}
        <div className="shrink-0 p-3 border-t border-[var(--border)] bg-[var(--bg-chrome)] space-y-2">
          {running ? (
            <button
              type="button"
              onClick={() => void stopAll()}
              className="w-full h-[34px] flex items-center justify-center gap-1.5 px-3 rounded-[6px] bg-[var(--danger)] hover:opacity-90 text-white text-[12.5px] font-medium transition-opacity"
            >
              <Square size={12} fill="currentColor" />
              Stop tracking
            </button>
          ) : (
            <button
              type="button"
              disabled={loadedModels.length === 0 || (sourceMode === 'video' && !activeVideo)}
              onClick={() => {
                if (sourceMode === 'video') void handleStartVideoTrack();
                else void handleStartWebcam();
              }}
              className="odii-btn-primary w-full h-[34px] rounded-[6px] flex items-center justify-center gap-1.5 px-3 text-[12.5px] font-medium"
            >
              <Play size={13} strokeWidth={1.8} />
              {sourceMode === 'video' ? 'Start tracking' : 'Start webcam'}
            </button>
          )}

          {doneInfo && jobId && !running && (
            <div className="space-y-1.5 pt-1">
              <div className="text-[11px] font-medium text-[var(--success)] font-mono tabular-nums">
                {doneInfo.cancelled ? 'Stopped' : 'Complete'} · {doneInfo.tracks ?? rosterMapRef.current.size} tracks
              </div>
              {(doneInfo.has_mp4 || doneInfo.has_jsonl !== false) && (
                <div className="flex items-center gap-1.5">
                  {doneInfo.has_mp4 && (
                    <a
                      href={`/api/track/${encodeURIComponent(jobId)}/download?format=mp4`}
                      className="odii-btn-secondary flex-1 h-7 flex items-center justify-center gap-1 px-2 text-[11.5px]"
                    >
                      <Download size={12} strokeWidth={1.7} />
                      MP4
                    </a>
                  )}
                  {doneInfo.has_jsonl !== false && (
                    <a
                      href={`/api/track/${encodeURIComponent(jobId)}/download?format=jsonl`}
                      className="odii-btn-secondary flex-1 h-7 flex items-center justify-center gap-1 px-2 text-[11.5px]"
                    >
                      <Download size={12} strokeWidth={1.7} />
                      JSONL
                    </a>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {/* Center Stage */}
      <div className="odii-stage flex-1 min-w-0 flex flex-col bg-[var(--bg-stage)] relative" role="region" aria-label="Tracking stage">
        <div className="flex-1 min-h-0 relative">
          <OpticalCanvas
            image={frameImage}
            imageWidth={frameDims.width}
            imageHeight={frameDims.height}
            boxes={canvasBoxes}
            trails={showTrails ? trails : undefined}
            emptySlot={
              !frameImage ? (
                <div className="absolute inset-0 flex items-center justify-center p-6 overflow-hidden">
                  {/* Calibrated optical viewfinder reticle */}
                  <div className="pointer-events-none absolute inset-0" aria-hidden="true">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-[var(--border)]/70" />
                    <div className="absolute top-1/2 left-0 right-0 h-px bg-[var(--border)]/70" />
                    <div className="absolute top-6 left-6 w-7 h-7 border-t border-l border-[var(--stage-mark)]" />
                    <div className="absolute top-6 right-6 w-7 h-7 border-t border-r border-[var(--stage-mark)]" />
                    <div className="absolute bottom-6 left-6 w-7 h-7 border-b border-l border-[var(--stage-mark)]" />
                    <div className="absolute bottom-6 right-6 w-7 h-7 border-b border-r border-[var(--stage-mark)]" />
                  </div>

                  {/* Viewfinder Empty State Card */}
                  <div className="relative z-10 max-w-md w-full stage-chrome rounded-[10px] p-5 text-left space-y-3 shadow-[var(--shadow-modal)]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[10.5px] font-medium px-2 py-0.5 rounded-[4px] text-[var(--optic)] bg-[var(--optic-soft)]">
                        {sourceMode === 'webcam' ? 'LIVE STREAM' : 'VIDEO SOURCE'}
                      </span>
                      <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums truncate max-w-[240px]">
                        {sourceMode === 'webcam' ? 'Browser camera' : activeVideoSpec}
                      </span>
                    </div>

                    <h2 className="text-[15px] font-semibold text-[var(--ink)] leading-snug">
                      {loadedModels.length === 0
                        ? 'Load a detector to start tracking'
                        : sourceMode === 'video'
                          ? `Ready to track ${activeVideo?.name || 'video'}`
                          : 'Ready for live webcam tracking'}
                    </h2>

                    <p className="text-[12.5px] text-[var(--ink-muted)] leading-relaxed">
                      {sourceMode === 'video'
                        ? 'Tracks stream frame by frame with persistent IDs, motion trails, and downloadable MP4 and JSONL outputs.'
                        : 'Frames stay local and stream directly from your browser camera to the ODII server.'}
                    </p>

                    <div className="pt-1">
                      {loadedModels.length === 0 ? (
                        <button
                          type="button"
                          onClick={onOpenModelManager}
                          className="odii-btn-primary h-8 px-3.5 rounded-[6px] text-[12px]"
                        >
                          Open Model Manager
                        </button>
                      ) : (
                        <button
                          type="button"
                          disabled={sourceMode === 'video' && !activeVideo}
                          onClick={() => {
                            if (sourceMode === 'video') void handleStartVideoTrack();
                            else void handleStartWebcam();
                          }}
                          className="odii-btn-primary h-8 px-3.5 rounded-[6px] text-[12px] inline-flex items-center gap-1.5"
                        >
                          <Play size={12.5} strokeWidth={1.8} />
                          {sourceMode === 'video' ? 'Start video tracking' : 'Start webcam'}
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              ) : null
            }
          />
        </div>

        {/* Always-Visible Structured Bottom Transport & Timeline Bar */}
        <footer className="shrink-0 h-10 flex items-center justify-between gap-4 px-3.5 bg-[var(--bg-chrome)] border-t border-[var(--border)] text-[var(--ink)] text-[11.5px] font-mono tabular-nums">
          <div className="flex items-center gap-3 shrink-0">
            <span className="inline-flex items-center gap-2 text-[var(--ink)]">
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ background: running ? 'var(--accent)' : 'var(--border-control)' }}
              />
              <span>
                Frame {frameIdx} / {totalFrames ?? '--'}
              </span>
            </span>
            <span className="text-[var(--ink-muted)]">
              {liveFps !== null ? `${liveFps.toFixed(1)} fps` : '-- fps'}
            </span>
            <span className="text-[var(--ink-muted)]">
              {lastLatency !== null ? formatMs(lastLatency) : '-- ms'}
            </span>
          </div>

          <div className="flex-1 max-w-md mx-4 flex items-center gap-2.5 min-w-[120px]">
            <div className="flex-1 h-1.5 rounded-full bg-[var(--bg-well)] border border-[var(--border-subtle)] overflow-hidden">
              <div
                className="h-full bg-[var(--accent)] transition-[width] duration-150"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <span className="text-[11px] text-[var(--ink-muted)] w-9 text-right">
              {totalFrames ? `${progressPct}%` : '0%'}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <span className="text-[var(--ink-secondary)]">
              {rosterMapRef.current.size} tracks
            </span>
            {doneInfo && jobId && !running && doneInfo.has_mp4 && (
              <a
                href={`/api/track/${encodeURIComponent(jobId)}/download?format=mp4`}
                className="odii-btn-secondary h-7 px-2 text-[11px] inline-flex items-center gap-1"
              >
                <Download size={11} />
                MP4
              </a>
            )}
            {doneInfo && jobId && !running && doneInfo.has_jsonl !== false && (
              <a
                href={`/api/track/${encodeURIComponent(jobId)}/download?format=jsonl`}
                className="odii-btn-secondary h-7 px-2 text-[11px] inline-flex items-center gap-1"
              >
                <Download size={11} />
                JSONL
              </a>
            )}
          </div>
        </footer>
      </div>

      {/* Right Track Roster Rail */}
      <aside className="w-[304px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-l border-[var(--border)] flex flex-col">
        <div className="p-3 border-b border-[var(--border-subtle)] shrink-0">
          <div className="grid grid-cols-2 divide-x divide-[var(--border-subtle)] rounded-[6px] bg-[var(--bg-well)] border border-[var(--border)] overflow-hidden">
            <div className="px-2.5 py-2">
              <div className="text-[10.5px] text-[var(--ink-muted)]">Active IDs</div>
              <div className="font-mono text-[16px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                {rosterMapRef.current.size}
              </div>
            </div>
            <div className="px-2.5 py-2">
              <div className="text-[10.5px] text-[var(--ink-muted)]">Classes</div>
              <div className="font-mono text-[16px] font-semibold tabular-nums text-[var(--ink)] mt-0.5">
                {uniqueClassesCount}
              </div>
            </div>
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto">
          {roster.length === 0 ? (
            <div className="p-6 text-center flex flex-col items-center gap-2 text-[var(--ink-muted)]">
              <Crosshair size={18} strokeWidth={1.6} />
              <p className="text-[12px] leading-relaxed">
                Track IDs and frame lifetimes populate here as video streams.
              </p>
            </div>
          ) : (
            <table className="w-full text-[11.5px] border-collapse">
              <thead className="sticky top-0 bg-[var(--bg-chrome)] border-b border-[var(--border)] text-[var(--ink-muted)]">
                <tr>
                  <th className="text-left font-medium px-2.5 py-1.5">ID</th>
                  <th className="text-left font-medium px-1.5 py-1.5">Class</th>
                  <th className="text-right font-medium px-1.5 py-1.5">Frames</th>
                  <th className="text-right font-medium px-2.5 py-1.5">Conf</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {roster.map((entry) => (
                  <tr key={entry.trackId} className="hover:bg-[var(--bg-hover)]/60 transition-colors">
                    <td className="px-2.5 py-1.5 font-mono tabular-nums font-semibold text-[var(--ink)]">
                      <span className="flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-[1px] shrink-0"
                          style={{ background: getTrackColor(entry.trackId) }}
                        />
                        #{entry.trackId}
                      </span>
                    </td>
                    <td className="px-1.5 py-1.5 truncate max-w-[96px] text-[var(--ink-secondary)]">
                      {entry.dominantClass}
                    </td>
                    <td className="px-1.5 py-1.5 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                      {entry.frames}
                    </td>
                    <td className="px-2.5 py-1.5 text-right font-mono tabular-nums text-[var(--ink)]">
                      {entry.lastScore.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </aside>
    </div>
  );
}
