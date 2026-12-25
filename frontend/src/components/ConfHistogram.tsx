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
  const height = 64;
  const padTop = 6;
  const padBottom = 16;
  const plotH = height - padTop - padBottom;
  const barW = width / BINS;
  const thresholdX = ((Math.min(MAX_CONF, Math.max(MIN_CONF, conf)) - MIN_CONF) / (MAX_CONF - MIN_CONF)) * width;

  return (
    <div className="select-none">
      <div className="flex items-center justify-between mb-1">
        <span className="inline-flex items-center gap-1.5 text-[11.5px] font-medium text-[var(--ink-secondary)]">
          <span>Score distribution</span>
          <InfoTip
            label="About score distribution"
            text="Shows the confidence spread of all raw detections returned by the server. Drag the vertical line to filter instantly without re-running the model."
          />
        </span>
        <span className="font-mono text-[11px] tabular-nums text-[var(--ink-muted)]">
          drag threshold ({conf.toFixed(2)})
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[64px] cursor-ew-resize rounded-[4px] bg-[var(--bg-well)] border border-[var(--border-subtle)]"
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
        {counts.map((c, i) => {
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
              rx={1}
              fill={kept ? 'var(--peer)' : 'var(--border)'}
              opacity={kept ? 0.95 : 0.48}
            />
          );
        })}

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
        <text x={4} y={height - 3} fontSize="9.5" fill="var(--ink-muted)" fontFamily="IBM Plex Mono, monospace">
          0.05
        </text>
        <text
          x={width / 2}
          y={height - 3}
          textAnchor="middle"
          fontSize="9.5"
          fill="var(--ink-muted)"
          fontFamily="IBM Plex Mono, monospace"
        >
          0.50
        </text>
        <text
          x={width - 4}
          y={height - 3}
          textAnchor="end"
          fontSize="9.5"
          fill="var(--ink-muted)"
          fontFamily="IBM Plex Mono, monospace"
        >
          0.95
        </text>

        {/* Active vermilion threshold hairline */}
        <line
          x1={thresholdX}
          x2={thresholdX}
          y1={0}
          y2={padTop + plotH}
          stroke="var(--accent)"
          strokeWidth={2}
        />
        <rect
          x={Math.max(0, Math.min(width - 6, thresholdX - 3))}
          y={1}
          width={6}
          height={6}
          fill="var(--accent)"
        />
      </svg>
    </div>
  );
}
