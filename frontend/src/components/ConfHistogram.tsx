import { useMemo, useRef } from 'react';
import { InfoTip } from './InfoTip';

const BINS = 18;
const MIN_CONF = 0.05;
const MAX_CONF = 0.95;

export function ConfHistogram({
  scores,
  conf,
  onChangeConf,
}: {
  scores: number[];
  conf: number;
  onChangeConf: (next: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef(false);

  const { counts, maxCount } = useMemo(() => {
    const arr = new Array<number>(BINS).fill(0);
    for (const s of scores) {
      if (s < MIN_CONF) continue;
      const norm = Math.min(0.9999, Math.max(0, (s - MIN_CONF) / (MAX_CONF - MIN_CONF)));
      const idx = Math.floor(norm * BINS);
      arr[idx] += 1;
    }
    return { counts: arr, maxCount: Math.max(1, ...arr) };
  }, [scores]);

  function clientXToConf(clientX: number): number {
    const el = svgRef.current;
    if (!el) return conf;
    const rect = el.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    const val = MIN_CONF + frac * (MAX_CONF - MIN_CONF);
    return Math.round(val * 100) / 100;
  }

  function handlePointerDown(e: React.PointerEvent<SVGSVGElement>) {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    onChangeConf(clientXToConf(e.clientX));
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!draggingRef.current) return;
    onChangeConf(clientXToConf(e.clientX));
  }

  function handlePointerUp(e: React.PointerEvent<SVGSVGElement>) {
    draggingRef.current = false;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if not captured
    }
  }

  const width = 260;
  const height = 68;
  const padTop = 8;
  const padBottom = 16;
  const plotH = height - padTop - padBottom;
  const barW = width / BINS;
  const thresholdX = ((Math.min(MAX_CONF, Math.max(MIN_CONF, conf)) - MIN_CONF) / (MAX_CONF - MIN_CONF)) * width;
  const clampedX = Math.max(4, Math.min(width - 4, thresholdX));

  return (
    <div className="select-none">
      <div className="flex items-center justify-between mb-1.5">
        <span className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-[var(--ink-secondary)]">
          <span>Score distribution</span>
          <InfoTip
            label="About score distribution"
            text="Shows the confidence spread of all raw detections returned by the server. Drag the vertical line to filter instantly without re-running the model."
          />
        </span>
        <span className="font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
          &gt;= {conf.toFixed(2)}
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[68px] cursor-ew-resize rounded-[5px] bg-[var(--bg-well)] border border-[var(--border)]"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        role="slider"
        aria-label="Confidence threshold histogram"
        aria-valuemin={MIN_CONF}
        aria-valuemax={MAX_CONF}
        aria-valuenow={conf}
      >
        {/* Subtle horizontal reference lines at 33% and 66% */}
        <line
          x1={0}
          x2={width}
          y1={padTop + plotH * 0.34}
          y2={padTop + plotH * 0.34}
          stroke="var(--border-subtle)"
          strokeWidth={1}
          strokeDasharray="2 3"
        />
        <line
          x1={0}
          x2={width}
          y1={padTop + plotH * 0.67}
          y2={padTop + plotH * 0.67}
          stroke="var(--border-subtle)"
          strokeWidth={1}
          strokeDasharray="2 3"
        />

        {scores.length === 0 ? (
          <text
            x={width / 2}
            y={padTop + plotH / 2 + 3.5}
            textAnchor="middle"
            fontSize="11"
            fill="var(--ink-muted)"
            fontFamily="IBM Plex Mono, monospace"
          >
            No detections yet
          </text>
        ) : (
          counts.map((c, i) => {
            const binStart = MIN_CONF + (i / BINS) * (MAX_CONF - MIN_CONF);
            const binMid = binStart + (0.5 / BINS) * (MAX_CONF - MIN_CONF);
            const barH = c > 0 ? Math.max(3, (c / maxCount) * plotH) : 0;
            const x = i * barW + 1.25;
            const y = padTop + plotH - barH;
            const kept = binMid >= conf;
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={Math.max(1, barW - 2.5)}
                height={barH}
                rx={1.5}
                fill={kept ? 'var(--optic)' : 'var(--border-strong)'}
                opacity={kept ? 0.92 : 0.35}
              />
            );
          })
        )}

        {/* Baseline axis */}
        <line
          x1={0}
          x2={width}
          y1={padTop + plotH}
          y2={padTop + plotH}
          stroke="var(--border)"
          strokeWidth={1}
        />

        {/* Tick labels */}
        <text x={5} y={height - 3} fontSize="10.5" fill="var(--ink-muted)" fontFamily="IBM Plex Mono, monospace">
          0.05
        </text>
        <text
          x={width / 2}
          y={height - 3}
          textAnchor="middle"
          fontSize="10.5"
          fill="var(--ink-muted)"
          fontFamily="IBM Plex Mono, monospace"
        >
          0.50
        </text>
        <text
          x={width - 5}
          y={height - 3}
          textAnchor="end"
          fontSize="10.5"
          fill="var(--ink-muted)"
          fontFamily="IBM Plex Mono, monospace"
        >
          0.95
        </text>

        {/* Active Signal Orange vernier threshold hairline */}
        <line
          x1={thresholdX}
          x2={thresholdX}
          y1={4}
          y2={padTop + plotH}
          stroke="var(--accent)"
          strokeWidth={1.5}
        />
        <polygon
          points={`${clampedX - 4},0 ${clampedX + 4},0 ${clampedX},6`}
          fill="var(--accent)"
        />
      </svg>
    </div>
  );
}
