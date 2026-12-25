import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Download,
  Film,
  Loader2,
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
  onToast: (kind: 'info' | 'success' | 'error', message: string) => void;
}

export function TrackWorkspace({
  loadedModels,
  activeModel,
  onOpenModelManager,
  samples,
  uploads,
  onUploadFiles,
  onToast,
}: TrackWorkspaceProps) {
  const videoSamples = useMemo(() => samples.filter((s) => s.kind === 'video'), [samples]);
  const videoUploads = useMemo(() => uploads.filter((u) => u.kind === 'video'), [uploads]);
  const allVideos = useMemo(() => [...videoUploads, ...videoSamples], [videoUploads, videoSamples]);

  const [sourceMode, setSourceMode] = useState<'video' | 'webcam'>('video');
  const [selectedVideoKey, setSelectedVideoKey] = useState('');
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
  const sessionIdRef = useRef(`cam-${Math.random().toString(36).slice(2, 10)}`);

  useEffect(() => {
    const valid = loadedModels.some((m) => m.id === modelId);
    if (!valid) {
      setModelId((activeModel || loadedModels[0])?.id ?? '');
    }
  }, [activeModel, loadedModels, modelId]);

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
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      });
      streamRef.current = stream;
      const vid = videoElRef.current;
      if (!vid) return;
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
      onToast('error', err instanceof Error ? err.message : 'Webcam permission denied');
      setRunning(false);
    }
  }

  async function handleUploadVideo(files: File[]) {
    const valid = files.filter((f) => f.type.startsWith('video/') || /\.(mp4|ogv|mov|webm)$/i.test(f.name));
    if (valid.length === 0) {
      onToast('error', 'Select a video file (.mp4, .ogv, .mov, .webm).');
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
      : null;

  return (
    <div className="flex h-full min-h-0 overflow-hidden bg-[var(--bg-canvas)]">
      {/* Hidden video element for webcam capture */}
      <video ref={videoElRef} className="hidden" muted playsInline />

      {/* Left Config Rail */}
      <aside className="w-[276px] shrink-0 h-full overflow-y-auto bg-[var(--bg-panel)] border-r border-[var(--border)] p-3 space-y-3.5">
        {/* Source mode toggle */}
        <div className="grid grid-cols-2 gap-1 p-0.5 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]">
          <button
            type="button"
            disabled={running}
            onClick={() => setSourceMode('video')}
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-[3px] text-[12px] font-medium transition-colors ${
              sourceMode === 'video'
                ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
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
            className={`flex items-center justify-center gap-1.5 py-1.5 rounded-[3px] text-[12px] font-medium transition-colors ${
              sourceMode === 'webcam'
                ? 'bg-[var(--bg-elevated)] text-[var(--ink)] border border-[var(--border)]'
                : 'text-[var(--ink-muted)] hover:text-[var(--ink)] border border-transparent'
            }`}
          >
            <Camera size={13} strokeWidth={1.7} />
            Webcam
          </button>
        </div>

        {/* Model selector */}
        <div className="space-y-1">
          <span className="inline-flex items-center gap-1.5">
            <label className="text-[12px] font-semibold text-[var(--ink-secondary)]">Model</label>
            <InfoTip
              label="About tracking model"
              text="Detector invoked on each video frame or webcam capture. Smaller models keep live frame rates responsive."
            />
          </span>
          <select
            value={modelId}
            disabled={running}
            onChange={(e) => setModelId(e.target.value)}
            className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
          >
            {loadedModels.length === 0 && <option value="">No model loaded</option>}
            {loadedModels.map((m) => (
              <option key={m.id} value={m.id}>{m.label} ({m.device})</option>
            ))}
          </select>
        </div>

        {/* Video picker */}
        {sourceMode === 'video' ? (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5">
                <label className="text-[12px] font-semibold text-[var(--ink-secondary)]">Source video</label>
                <InfoTip
                  label="About source video"
                  text="Select a bundled video sample or upload an .mp4, .ogv, .mov, or .webm file. Tracking streams frames over Server-Sent Events."
                />
              </span>
              <button
                type="button"
                disabled={running}
                onClick={() => fileInputRef.current?.click()}
                className="text-[11.5px] text-[var(--coral)] hover:underline flex items-center gap-1"
              >
                <Upload size={11} strokeWidth={1.8} />
                Upload
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="video/*,.ogv"
                className="hidden"
                onChange={(e) => {
                  const files = Array.from(e.target.files || []);
                  if (files.length) void handleUploadVideo(files);
                  e.target.value = '';
                }}
              />
            </div>
            <select
              value={activeVideo ? `${activeVideo.source_kind}:${activeVideo.id}` : ''}
              disabled={running}
              onChange={(e) => setSelectedVideoKey(e.target.value)}
              className="odii-input w-full px-2.5 py-1.5 text-[12px]"
            >
              {allVideos.length === 0 && <option value="">No sample videos found</option>}
              {allVideos.map((v) => (
                <option key={`${v.source_kind}:${v.id}`} value={`${v.source_kind}:${v.id}`}>
                  {v.name} ({v.width}x{v.height}{v.duration_s ? `, ${formatDuration(v.duration_s)}` : ''})
                </option>
              ))}
            </select>
          </div>
        ) : (
          <div className="flex items-center justify-between px-2.5 py-2 rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)] text-[11.5px] text-[var(--ink-secondary)]">
            <span className="inline-flex items-center gap-1.5 font-medium">
              <span>Live webcam input</span>
              <InfoTip
                label="About live webcam tracking"
                text="Captures frames from your browser camera and sends JPEGs to /api/track/frame. Video stays on your local machine."
              />
            </span>
          </div>
        )}

        {/* Tracker mode */}
        <div className="space-y-1">
          <span className="inline-flex items-center gap-1.5">
            <label className="text-[12px] font-semibold text-[var(--ink-secondary)]">Tracker</label>
            <InfoTip
              label="About tracker algorithms"
              text="ByteTrack matches boxes cleanly on fixed cameras. C-BIoU buffers fast motion. BoT-SORT adds camera-motion compensation for panning shots."
            />
          </span>
          <select
            value={tracker}
            disabled={running}
            onChange={(e) => setTracker(e.target.value as TrackerMode)}
            className="odii-input w-full px-2.5 py-1.5 text-[12px] font-mono"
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

        {/* Sliders */}
        <div className="space-y-2.5 pt-2 border-t border-[var(--border-subtle)]">
          <div>
            <div className="flex justify-between text-[11.5px] mb-0.5">
              <span className="text-[var(--ink-secondary)]">Confidence</span>
              <span className="font-mono tabular-nums">{conf.toFixed(2)}</span>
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
            <div className="flex justify-between text-[11.5px] mb-0.5">
              <span className="text-[var(--ink-secondary)]">IoU threshold</span>
              <span className="font-mono tabular-nums">{iou.toFixed(2)}</span>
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
              <label className="block text-[11px] text-[var(--ink-muted)] mb-1">Lost seconds</label>
              <input
                type="number"
                min={0.2}
                max={10}
                step={0.2}
                disabled={running}
                value={lostSeconds}
                onChange={(e) => setLostSeconds(Number(e.target.value))}
                className="odii-input w-full px-2 py-1 text-[12px] font-mono tabular-nums"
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
                  className="odii-input w-full px-2 py-1 text-[12px] font-mono tabular-nums"
                />
              </div>
            )}
          </div>
        </div>

        {/* Class groups & save options */}
        {sourceMode === 'video' && (
          <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
            <span className="inline-flex items-center gap-1.5">
              <label className="block text-[11.5px] font-medium text-[var(--ink-secondary)]">
                Class groups (optional)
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
              className="odii-input w-full px-2 py-1.5 text-[11.5px] font-mono resize-none"
            />
            <label className="flex items-center gap-2 text-[12px] cursor-pointer">
              <input
                type="checkbox"
                className="odii-check"
                disabled={running}
                checked={saveVideo}
                onChange={(e) => setSaveVideo(e.target.checked)}
              />
              <span>Save annotated MP4</span>
            </label>
          </div>
        )}

        {/* Motion trails */}
        <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
          <label className="flex items-center gap-2 text-[12px] cursor-pointer">
            <input
              type="checkbox"
              className="odii-check"
              checked={showTrails}
              onChange={(e) => setShowTrails(e.target.checked)}
            />
            <span className="inline-flex items-center gap-1.5">
              <span>Motion trails</span>
              <InfoTip
                label="About motion trails"
                text="Draws fading centroid paths for active track IDs in the browser canvas without changing saved MP4 or JSONL outputs."
              />
            </span>
          </label>
          {showTrails && (
            <div>
              <div className="flex justify-between text-[11px] text-[var(--ink-muted)] mb-0.5">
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

        {/* Start / Stop action */}
        <div className="pt-2">
          {running ? (
            <button
              type="button"
              onClick={() => void stopAll()}
              className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-[4px] bg-[var(--danger)] hover:opacity-90 text-white text-[12.5px] font-medium transition-opacity"
            >
              <Square size={13} fill="currentColor" />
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
              className="odii-btn-primary w-full flex items-center justify-center gap-1.5 px-3 py-2 text-[12.5px]"
            >
              <Play size={13} strokeWidth={1.8} />
              {sourceMode === 'video' ? 'Start video tracking' : 'Start webcam'}
            </button>
          )}
        </div>

        {/* Download outputs when finished */}
        {doneInfo && jobId && !running && (
          <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1.5">
            <div className="text-[11.5px] font-semibold text-[var(--success)]">
              {doneInfo.cancelled ? 'Run stopped' : 'Run complete'} ({doneInfo.tracks ?? rosterMapRef.current.size} tracks)
            </div>
            {(doneInfo.has_mp4 || doneInfo.has_jsonl !== false) && (
              <div className="flex items-center gap-1.5">
                {doneInfo.has_mp4 && (
                  <a
                    href={`/api/track/${encodeURIComponent(jobId)}/download?format=mp4`}
                    className="odii-btn-secondary flex-1 flex items-center justify-center gap-1 px-2 py-1.5 text-[11.5px]"
                  >
                    <Download size={12} strokeWidth={1.7} />
                    MP4
                  </a>
                )}
                {doneInfo.has_jsonl !== false && (
                  <a
                    href={`/api/track/${encodeURIComponent(jobId)}/download?format=jsonl`}
                    className="odii-btn-secondary flex-1 flex items-center justify-center gap-1 px-2 py-1.5 text-[11.5px]"
                  >
                    <Download size={12} strokeWidth={1.7} />
                    JSONL
                  </a>
                )}
              </div>
            )}
          </div>
        )}
      </aside>

      {/* Center Stage */}
      <div className="flex-1 min-w-0 flex flex-col bg-[#0f1614] relative" role="region" aria-label="Tracking stage">
        <div className="flex-1 min-h-0 relative">
          <OpticalCanvas
            image={frameImage}
            imageWidth={frameDims.width}
            imageHeight={frameDims.height}
            boxes={canvasBoxes}
            trails={showTrails ? trails : undefined}
            emptySlot={
              !frameImage ? (
                <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-[#c9c3b4]">
                  <div className="max-w-md space-y-2.5">
                    <div className="text-[15px] font-semibold text-[#f1e7d6]">
                      {loadedModels.length === 0
                        ? 'Load a model to start multi-object tracking'
                        : sourceMode === 'video'
                          ? 'Ready to stream video tracking'
                          : 'Start webcam for live frame tracking'}
                    </div>
                    <p className="text-[12.5px] text-[#9aa39a]">
                      {sourceMode === 'video'
                        ? 'Tracks stream over SSE with persistent IDs, optional motion trails, and downloadable MP4/JSONL.'
                        : 'Frames are sent directly from your browser camera to the local ODII server.'}
                    </p>
                    {loadedModels.length === 0 && (
                      <button type="button" onClick={onOpenModelManager} className="odii-btn-primary px-3 py-1.5 text-[12px]">
                        Open Model Manager
                      </button>
                    )}
                  </div>
                </div>
              ) : null
            }
          />
        </div>

        {/* Bottom Progress & Telemetry */}
        <footer className="shrink-0 h-10 flex flex-nowrap items-center justify-between gap-4 px-3 bg-[var(--bg-chrome)] border-t border-[var(--border)] text-[var(--ink)] text-[11.5px] font-mono tabular-nums overflow-x-auto no-scrollbar">
          <div className="flex items-center gap-3 shrink-0">
            <span className="flex items-center gap-1.5 text-[var(--ink)]">
              {running && <Loader2 size={12} className="animate-spin text-[var(--accent)]" />}
              Frame {frameIdx}
              {totalFrames ? ` / ${totalFrames}` : ''}
            </span>
            {liveFps !== null && <span className="text-[var(--coral)]">{liveFps.toFixed(1)} fps</span>}
            {lastLatency !== null && <span className="text-[var(--ink-muted)]">{formatMs(lastLatency)}</span>}
          </div>

          {progressPct !== null && (
            <div className="flex items-center gap-2 w-48 shrink-0">
              <div className="flex-1 h-1.5 rounded-[2px] bg-[var(--bg-elevated)] overflow-hidden">
                <div
                  className="h-full bg-[var(--accent)] transition-[width] duration-150"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
              <span className="text-[11px] text-[var(--ink-muted)] w-9 text-right">{progressPct}%</span>
            </div>
          )}
        </footer>
      </div>

      {/* Right Track Roster */}
      <aside className="w-[260px] shrink-0 h-full overflow-hidden bg-[var(--bg-panel)] border-l border-[var(--border)] flex flex-col">
        <div className="px-3 py-2.5 border-b border-[var(--border-subtle)] flex items-center justify-between shrink-0">
          <h2 className="inline-flex items-center gap-1.5 text-[12.5px] font-semibold">
            <span>Track roster</span>
            <InfoTip
              label="About track roster"
              text="Active and recently seen persistent track IDs sorted by most recent frame, showing dominant class, frame count, and latest score."
            />
          </h2>
          <span className="font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
            {rosterMapRef.current.size} total
          </span>
        </div>
        <div className="flex-1 min-h-0 overflow-y-auto">
          {roster.length === 0 ? (
            <div className="p-4 text-[12px] text-[var(--ink-muted)] text-center">
              Persistent track IDs appear here as frames arrive.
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
                  <tr key={entry.trackId}>
                    <td className="px-2.5 py-1.5 font-mono tabular-nums font-semibold">
                      <span className="flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 shrink-0"
                          style={{ background: getTrackColor(entry.trackId) }}
                        />
                        #{entry.trackId}
                      </span>
                    </td>
                    <td className="px-1.5 py-1.5 truncate max-w-[96px]">{entry.dominantClass}</td>
                    <td className="px-1.5 py-1.5 text-right font-mono tabular-nums text-[var(--ink-muted)]">
                      {entry.frames}
                    </td>
                    <td className="px-2.5 py-1.5 text-right font-mono tabular-nums">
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
