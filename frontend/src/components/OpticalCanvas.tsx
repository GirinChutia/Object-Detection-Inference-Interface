import { useCallback, useEffect, useImperativeHandle, useRef, useState, forwardRef } from 'react';
import {
  computeFitViewport,
  drawDetectionBoxes,
  drawRoiOverlay,
  drawTileGrid,
  drawTrails,
  drawZoneOverlay,
  hitTestBox,
  screenToImage,
  zoomAtPoint,
  type CanvasBox,
  type TrailSeries,
  type Viewport,
} from '../lib/canvasUtils';
import type { CanvasTool } from '../types';

export interface OpticalCanvasHandle {
  fit: () => void;
  zoom100: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
  focusBox: (box: [number, number, number, number]) => void;
  getViewport: () => Viewport;
  setViewport: (vp: Viewport) => void;
}

interface OpticalCanvasProps {
  image: HTMLImageElement | HTMLCanvasElement | null;
  imageWidth: number;
  imageHeight: number;
  boxes: CanvasBox[];
  secondaryBoxes?: CanvasBox[];
  curtainRatio?: number | null;
  onCurtainChange?: (ratio: number) => void;
  curtainLeftLabel?: string;
  curtainRightLabel?: string;
  tileGrid?: Array<[number, number, number, number]> | null;
  showTileGrid?: boolean;
  showBoxes?: boolean;
  showLabels?: boolean;
  tool?: CanvasTool;
  roi?: [number, number, number, number] | null;
  onRoiChange?: (roi: [number, number, number, number] | null) => void;
  zone?: Array<[number, number]> | null;
  onZoneChange?: (zone: Array<[number, number]> | null) => void;
  trails?: TrailSeries[];
  hoveredId?: number | null;
  selectedId?: number | null;
  onHoverBox?: (id: number | null) => void;
  onSelectBox?: (id: number | null) => void;
  onZoomChange?: (scale: number) => void;
  externalViewport?: Viewport | null;
  onViewportChange?: (vp: Viewport) => void;
  className?: string;
  emptySlot?: React.ReactNode;
}

export const OpticalCanvas = forwardRef<OpticalCanvasHandle, OpticalCanvasProps>(function OpticalCanvas(
  {
    image,
    imageWidth,
    imageHeight,
    boxes,
    secondaryBoxes,
    curtainRatio = null,
    onCurtainChange,
    curtainLeftLabel = 'Baseline (A)',
    curtainRightLabel = 'Candidate (B)',
    tileGrid = null,
    showTileGrid = false,
    showBoxes = true,
    showLabels = true,
    tool = 'pan',
    roi = null,
    onRoiChange,
    zone = null,
    onZoneChange,
    trails,
    onHoverBox,
    onSelectBox,
    onZoomChange,
    externalViewport = null,
    onViewportChange,
    className = '',
    emptySlot,
  },
  ref,
) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [viewport, setViewportState] = useState<Viewport>({ scale: 1, offsetX: 0, offsetY: 0 });
  const [spaceDown, setSpaceDown] = useState(false);
  const [draftRoi, setDraftRoi] = useState<[number, number, number, number] | null>(null);
  const [draftZone, setDraftZone] = useState<Array<[number, number]>>([]);
  const [tooltip, setTooltip] = useState<{ x: number; y: number; text: string; sub?: string } | null>(null);
  const [themeTick, setThemeTick] = useState(0);
  const fittedKeyRef = useRef<string>('');
  const fittedImgRef = useRef<HTMLImageElement | HTMLCanvasElement | null>(null);
  const userTransformedRef = useRef<boolean>(false);

  const dragStateRef = useRef<{
    mode: 'pan' | 'roi' | 'curtain';
    startX: number;
    startY: number;
    startVp: Viewport;
    startImgX: number;
    startImgY: number;
    moved: boolean;
  } | null>(null);

  const commitViewport = useCallback(
    (next: Viewport, notify = true) => {
      setViewportState(next);
      onZoomChange?.(next.scale);
      if (notify) {
        onViewportChange?.(next);
      }
    },
    [onZoomChange, onViewportChange],
  );

  // Re-render canvas immediately when theme (data-theme) toggles
  useEffect(() => {
    const observer = new MutationObserver(() => {
      setThemeTick((t) => t + 1);
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
    return () => observer.disconnect();
  }, []);

  // Measure container via ResizeObserver
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      setSize({ width: Math.floor(rect.width), height: Math.floor(rect.height) });
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Track Space key for temporary pan mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !e.repeat) {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
          setSpaceDown(true);
        }
      }
      if (e.key === 'Escape') {
        setDraftZone([]);
        setDraftRoi(null);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpaceDown(false);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  // Sync external viewport (used by Synced Split mode in Compare)
  useEffect(() => {
    if (!externalViewport) return;
    commitViewport(externalViewport, false);
  }, [externalViewport, commitViewport]);

  // Fit viewport when new image dimensions arrive, or keep auto-fitted on resize/rail toggle
  const fit = useCallback(() => {
    if (size.width <= 0 || size.height <= 0 || imageWidth <= 0 || imageHeight <= 0) return;
    userTransformedRef.current = false;
    const next = computeFitViewport(size.width, size.height, imageWidth, imageHeight, 24);
    commitViewport(next, true);
  }, [size.width, size.height, imageWidth, imageHeight, commitViewport]);

  useEffect(() => {
    if (size.width <= 0 || size.height <= 0 || imageWidth <= 0 || imageHeight <= 0) return;
    const key = `${imageWidth}x${imageHeight}`;
    const isNewImg =
      image instanceof HTMLImageElement &&
      fittedImgRef.current instanceof HTMLImageElement &&
      image.src !== fittedImgRef.current.src;
    if (fittedKeyRef.current !== key || isNewImg) {
      fittedKeyRef.current = key;
      fittedImgRef.current = image;
      userTransformedRef.current = false;
      const next = computeFitViewport(size.width, size.height, imageWidth, imageHeight, 24);
      commitViewport(next, true);
    } else if (!userTransformedRef.current) {
      fittedImgRef.current = image;
      const next = computeFitViewport(size.width, size.height, imageWidth, imageHeight, 24);
      commitViewport(next, true);
    }
  }, [image, imageWidth, imageHeight, size.width, size.height, commitViewport]);

  const zoom100 = useCallback(() => {
    if (size.width <= 0 || size.height <= 0 || imageWidth <= 0 || imageHeight <= 0) return;
    userTransformedRef.current = true;
    const next: Viewport = {
      scale: 1,
      offsetX: (size.width - imageWidth) / 2,
      offsetY: (size.height - imageHeight) / 2,
    };
    commitViewport(next, true);
  }, [size.width, size.height, imageWidth, imageHeight, commitViewport]);

  const zoomBy = useCallback(
    (factor: number) => {
      userTransformedRef.current = true;
      const next = zoomAtPoint(viewport, factor, size.width / 2, size.height / 2);
      commitViewport(next, true);
    },
    [viewport, size.width, size.height, commitViewport],
  );

  const focusBox = useCallback(
    (box: [number, number, number, number]) => {
      if (size.width <= 0 || size.height <= 0) return;
      userTransformedRef.current = true;
      const [x1, y1, x2, y2] = box;
      const cx = (x1 + x2) / 2;
      const cy = (y1 + y2) / 2;
      const bw = Math.max(12, x2 - x1);
      const bh = Math.max(12, y2 - y1);
      const targetScale = Math.max(
        viewport.scale,
        Math.min(4, (size.width * 0.45) / bw, (size.height * 0.45) / bh),
      );
      commitViewport(
        {
          scale: targetScale,
          offsetX: size.width / 2 - cx * targetScale,
          offsetY: size.height / 2 - cy * targetScale,
        },
        true,
      );
    },
    [size.width, size.height, viewport.scale, commitViewport],
  );

  useImperativeHandle(
    ref,
    () => ({
      fit,
      zoom100,
      zoomIn: () => zoomBy(1.25),
      zoomOut: () => zoomBy(0.8),
      focusBox,
      getViewport: () => viewport,
      setViewport: (vp: Viewport) => commitViewport(vp, false),
    }),
    [fit, zoom100, zoomBy, focusBox, viewport, commitViewport],
  );

  // Clear draft zone when leaving zone tool
  useEffect(() => {
    if (tool !== 'zone' && draftZone.length > 0) {
      setDraftZone([]);
    }
    if (tool !== 'roi' && draftRoi) {
      setDraftRoi(null);
    }
  }, [tool, draftZone.length, draftRoi]);

  // Render pass on DPR-scaled canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || size.width <= 0 || size.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.floor(size.width * dpr) || canvas.height !== Math.floor(size.height * dpr)) {
      canvas.width = Math.floor(size.width * dpr);
      canvas.height = Math.floor(size.height * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const styles = getComputedStyle(containerRef.current ?? document.documentElement);
    const cssVar = (name: string, fallback: string) =>
      styles.getPropertyValue(name).trim() || fallback;

    const bgStage = cssVar('--bg-stage', '#0d1014');
    const stageFrame = cssVar('--stage-frame', 'rgba(255, 255, 255, 0.12)');
    const stageMark = cssVar('--stage-mark', 'rgba(255, 255, 255, 0.22)');
    const stageShadow = cssVar('--stage-shadow', 'rgba(0, 0, 0, 0.45)');
    const bgPopover = cssVar('--bg-popover', '#1c222b');
    const borderStrong = cssVar('--border-strong', '#404b5a');
    const ink = cssVar('--ink', '#f0f3f7');
    const accent = cssVar('--accent', '#ff6b2b');

    ctx.save();
    ctx.scale(dpr, dpr);

    // Theme-aware optical studio matte
    ctx.fillStyle = bgStage;
    ctx.fillRect(0, 0, size.width, size.height);

    if (image && imageWidth > 0 && imageHeight > 0) {
      const ix = Math.round(viewport.offsetX);
      const iy = Math.round(viewport.offsetY);
      const iw = Math.round(imageWidth * viewport.scale);
      const ih = Math.round(imageHeight * viewport.scale);

      // Subtle elevation drop shadow behind the image frame
      ctx.save();
      ctx.shadowColor = stageShadow;
      ctx.shadowBlur = 18;
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = 4;
      ctx.fillStyle = bgStage;
      ctx.fillRect(ix, iy, iw, ih);
      ctx.restore();

      ctx.save();
      ctx.imageSmoothingEnabled = viewport.scale < 2.2;
      ctx.drawImage(
        image,
        viewport.offsetX,
        viewport.offsetY,
        imageWidth * viewport.scale,
        imageHeight * viewport.scale,
      );
      ctx.restore();

      // Subtle 1px perimeter hairline around the image frame
      ctx.strokeStyle = stageFrame;
      ctx.lineWidth = 1;
      ctx.strokeRect(ix + 0.5, iy + 0.5, iw, ih);

      // Subtle 8px L-shaped corner registration marks 6px outside the image frame
      const mGap = 6;
      const mLen = 8;
      ctx.save();
      ctx.strokeStyle = stageMark;
      ctx.lineWidth = 1;
      ctx.beginPath();
      // Top-left
      ctx.moveTo(ix - mGap + 0.5, iy - mGap + mLen + 0.5);
      ctx.lineTo(ix - mGap + 0.5, iy - mGap + 0.5);
      ctx.lineTo(ix - mGap + mLen + 0.5, iy - mGap + 0.5);
      // Top-right
      ctx.moveTo(ix + iw + mGap - mLen + 0.5, iy - mGap + 0.5);
      ctx.lineTo(ix + iw + mGap + 0.5, iy - mGap + 0.5);
      ctx.lineTo(ix + iw + mGap + 0.5, iy - mGap + mLen + 0.5);
      // Bottom-left
      ctx.moveTo(ix - mGap + 0.5, iy + ih + mGap - mLen + 0.5);
      ctx.lineTo(ix - mGap + 0.5, iy + ih + mGap + 0.5);
      ctx.lineTo(ix - mGap + mLen + 0.5, iy + ih + mGap + 0.5);
      // Bottom-right
      ctx.moveTo(ix + iw + mGap - mLen + 0.5, iy + ih + mGap + 0.5);
      ctx.lineTo(ix + iw + mGap + 0.5, iy + ih + mGap + 0.5);
      ctx.lineTo(ix + iw + mGap + 0.5, iy + ih + mGap - mLen + 0.5);
      ctx.stroke();
      ctx.restore();

      if (showTileGrid && tileGrid && tileGrid.length > 0) {
        drawTileGrid(ctx, tileGrid, viewport);
      }

      const activeRoi = draftRoi || roi;
      if (activeRoi) {
        drawRoiOverlay(ctx, imageWidth, imageHeight, activeRoi, viewport);
      }

      if (draftZone.length > 0) {
        drawZoneOverlay(ctx, draftZone, viewport, false);
      } else if (zone && zone.length >= 3) {
        drawZoneOverlay(ctx, zone, viewport, true);
      }

      if (trails && trails.length > 0 && showBoxes) {
        drawTrails(ctx, trails, viewport);
      }

      if (showBoxes) {
        if (curtainRatio !== null && secondaryBoxes) {
          const splitX = Math.round(size.width * curtainRatio);

          // Left side: Baseline (A)
          ctx.save();
          ctx.beginPath();
          ctx.rect(0, 0, splitX, size.height);
          ctx.clip();
          drawDetectionBoxes(ctx, boxes, viewport, showLabels, size.width, size.height);
          ctx.restore();

          // Right side: Candidate (B)
          ctx.save();
          ctx.beginPath();
          ctx.rect(splitX, 0, size.width - splitX, size.height);
          ctx.clip();
          drawDetectionBoxes(ctx, secondaryBoxes, viewport, showLabels, size.width, size.height);
          ctx.restore();

          // Machined split curtain divider line & pill grabber
          ctx.save();
          ctx.strokeStyle = ink;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(splitX + 0.5, 0);
          ctx.lineTo(splitX + 0.5, size.height);
          ctx.stroke();

          const handleY = size.height / 2;
          ctx.fillStyle = bgPopover;
          ctx.strokeStyle = borderStrong;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(splitX - 11, handleY - 19, 22, 38, 5);
          ctx.fill();
          ctx.stroke();

          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.5;
          ctx.lineCap = 'round';
          ctx.beginPath();
          ctx.moveTo(splitX - 2.5, handleY - 7);
          ctx.lineTo(splitX - 2.5, handleY + 7);
          ctx.moveTo(splitX + 2.5, handleY - 7);
          ctx.lineTo(splitX + 2.5, handleY + 7);
          ctx.stroke();
          ctx.restore();
        } else {
          drawDetectionBoxes(ctx, boxes, viewport, showLabels, size.width, size.height);
        }
      }
    }

    ctx.restore();
  }, [
    size,
    image,
    imageWidth,
    imageHeight,
    viewport,
    boxes,
    secondaryBoxes,
    curtainRatio,
    curtainLeftLabel,
    curtainRightLabel,
    tileGrid,
    showTileGrid,
    showBoxes,
    showLabels,
    roi,
    draftRoi,
    zone,
    draftZone,
    trails,
    themeTick,
  ]);

  // Native non-passive wheel listener for smooth zoom toward cursor
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const handleWheel = (e: WheelEvent) => {
      if (!image || imageWidth <= 0) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      userTransformedRef.current = true;
      const next = zoomAtPoint(viewport, factor, cx, cy);
      commitViewport(next, true);
    };
    canvas.addEventListener('wheel', handleWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', handleWheel);
  }, [viewport, image, imageWidth, commitViewport]);

  const effectiveTool: CanvasTool = spaceDown ? 'pan' : tool;

  function clampImgPoint(ix: number, iy: number): [number, number] {
    return [
      Math.max(0, Math.min(imageWidth, ix)),
      Math.max(0, Math.min(imageHeight, iy)),
    ];
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!image || imageWidth <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const [ix, iy] = clampImgPoint(...screenToImage(sx, sy, viewport));

    // Check split curtain handle hit first
    if (curtainRatio !== null && onCurtainChange) {
      const splitX = size.width * curtainRatio;
      if (Math.abs(sx - splitX) <= 14) {
        e.currentTarget.setPointerCapture(e.pointerId);
        dragStateRef.current = {
          mode: 'curtain',
          startX: sx,
          startY: sy,
          startVp: viewport,
          startImgX: ix,
          startImgY: iy,
          moved: true,
        };
        return;
      }
    }

    if (effectiveTool === 'zone') {
      return; // handled in click / double-click
    }

    if (effectiveTool === 'roi') {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDraftRoi([ix, iy, ix, iy]);
      dragStateRef.current = {
        mode: 'roi',
        startX: sx,
        startY: sy,
        startVp: viewport,
        startImgX: ix,
        startImgY: iy,
        moved: false,
      };
      return;
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      mode: 'pan',
      startX: sx,
      startY: sy,
      startVp: viewport,
      startImgX: ix,
      startImgY: iy,
      moved: false,
    };
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (!image || imageWidth <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const drag = dragStateRef.current;

    if (drag) {
      if (drag.mode === 'curtain' && onCurtainChange) {
        const ratio = Math.min(0.96, Math.max(0.04, sx / Math.max(1, size.width)));
        onCurtainChange(ratio);
        return;
      }
      if (drag.mode === 'roi') {
        const [ix, iy] = clampImgPoint(...screenToImage(sx, sy, viewport));
        const x1 = Math.min(drag.startImgX, ix);
        const y1 = Math.min(drag.startImgY, iy);
        const x2 = Math.max(drag.startImgX, ix);
        const y2 = Math.max(drag.startImgY, iy);
        setDraftRoi([x1, y1, x2, y2]);
        if (Math.hypot(sx - drag.startX, sy - drag.startY) > 3) drag.moved = true;
        return;
      }
      if (drag.mode === 'pan') {
        const dx = sx - drag.startX;
        const dy = sy - drag.startY;
        if (Math.hypot(dx, dy) > 3) {
          drag.moved = true;
          userTransformedRef.current = true;
        }
        commitViewport(
          {
            scale: drag.startVp.scale,
            offsetX: drag.startVp.offsetX + dx,
            offsetY: drag.startVp.offsetY + dy,
          },
          true,
        );
        return;
      }
    }

    if (showBoxes && effectiveTool === 'pan' && curtainRatio === null) {
      const [ix, iy] = screenToImage(sx, sy, viewport);
      const hit = hitTestBox(ix, iy, boxes, 4 / Math.max(0.2, viewport.scale));
      onHoverBox?.(hit ? hit.id : null);
      if (hit) {
        setTooltip({
          x: Math.min(sx + 14, size.width - 180),
          y: Math.max(12, sy - 34),
          text: hit.label,
          sub: hit.sublabel,
        });
      } else {
        setTooltip(null);
      }
    } else {
      setTooltip(null);
      if (onHoverBox) onHoverBox(null);
    }
  }

  function handlePointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragStateRef.current;
    dragStateRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
    if (!drag) return;

    if (drag.mode === 'roi') {
      if (draftRoi && draftRoi[2] - draftRoi[0] >= 16 && draftRoi[3] - draftRoi[1] >= 16) {
        onRoiChange?.([
          Math.round(draftRoi[0]),
          Math.round(draftRoi[1]),
          Math.round(draftRoi[2]),
          Math.round(draftRoi[3]),
        ]);
      }
      setDraftRoi(null);
      return;
    }

    if (drag.mode === 'pan' && !drag.moved && onSelectBox && showBoxes && curtainRatio === null) {
      const rect = e.currentTarget.getBoundingClientRect();
      const sx = e.clientX - rect.left;
      const sy = e.clientY - rect.top;
      const [ix, iy] = screenToImage(sx, sy, viewport);
      const hit = hitTestBox(ix, iy, boxes, 4 / Math.max(0.2, viewport.scale));
      onSelectBox(hit ? hit.id : null);
    }
  }

  function handleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (effectiveTool !== 'zone' || !image || imageWidth <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const [ix, iy] = clampImgPoint(...screenToImage(sx, sy, viewport));
    const pt: [number, number] = [Math.round(ix), Math.round(iy)];

    // Close polygon if user clicks near first vertex with >= 3 points
    if (draftZone.length >= 3) {
      const [fx, fy] = draftZone[0];
      const distScreen = Math.hypot(
        (pt[0] - fx) * viewport.scale,
        (pt[1] - fy) * viewport.scale,
      );
      if (distScreen <= 12) {
        onZoneChange?.(draftZone);
        setDraftZone([]);
        return;
      }
    }
    setDraftZone((prev) => [...prev, pt]);
  }

  function handleDoubleClick() {
    if (effectiveTool === 'zone') {
      if (draftZone.length >= 3) {
        onZoneChange?.(draftZone);
      }
      setDraftZone([]);
      return;
    }
    fit();
  }

  const cursorClass =
    curtainRatio !== null
      ? 'cursor-ew-resize'
      : effectiveTool === 'roi' || effectiveTool === 'zone'
        ? 'cursor-crosshair'
        : 'cursor-grab active:cursor-grabbing';

  return (
    <div
      ref={containerRef}
      className={`relative w-full h-full overflow-hidden bg-[var(--bg-stage)] select-none ${className}`}
    >
      <canvas
        ref={canvasRef}
        className={`block w-full h-full touch-none ${cursorClass}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={() => {
          setTooltip(null);
          onHoverBox?.(null);
        }}
        onClick={handleClick}
        onDoubleClick={handleDoubleClick}
      />

      {curtainRatio !== null && secondaryBoxes && showBoxes && image && (
        <>
          <div className="pointer-events-none absolute top-3 left-3 z-10 flex items-center gap-1.5 px-2.5 h-6 rounded-[5px] stage-chrome font-mono text-[11px] font-medium text-[var(--ink)]">
            <span className="w-[6px] h-[6px] rounded-full bg-[var(--warning)] shrink-0" />
            <span>{curtainLeftLabel}</span>
          </div>
          <div className="pointer-events-none absolute top-3 right-3 z-10 flex items-center gap-1.5 px-2.5 h-6 rounded-[5px] stage-chrome font-mono text-[11px] font-medium text-[var(--ink)]">
            <span className="w-[6px] h-[6px] rounded-full bg-[var(--accent)] shrink-0" />
            <span>{curtainRightLabel}</span>
          </div>
        </>
      )}

      {tooltip && (
        <div
          className="pointer-events-none absolute z-10 px-2.5 py-1.5 rounded-[6px] stage-chrome text-[var(--ink)] text-[11px] font-mono tabular-nums whitespace-nowrap"
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          <div className="font-semibold">{tooltip.text}</div>
          {tooltip.sub && <div className="text-[var(--ink-muted)] text-[10px] mt-0.5">{tooltip.sub}</div>}
        </div>
      )}

      {effectiveTool === 'zone' && draftZone.length > 0 && (
        <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 z-10 px-2.5 py-1 rounded-[5px] stage-chrome text-[11.5px]">
          {draftZone.length < 3
            ? `Click to add zone vertices (${draftZone.length}/3 min)`
            : 'Click first vertex or double-click to close zone (Esc to cancel)'}
        </div>
      )}

      {emptySlot}
    </div>
  );
});
