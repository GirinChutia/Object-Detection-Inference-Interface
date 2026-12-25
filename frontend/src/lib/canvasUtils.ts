export interface Viewport {
  scale: number;
  offsetX: number;
  offsetY: number;
}

export interface CanvasBox {
  id: number;
  box: [number, number, number, number];
  label: string;
  color: string;
  dashed?: boolean;
  alpha?: number;
  disagreement?: number | null;
  highlighted?: boolean;
  selected?: boolean;
  sublabel?: string;
}

export interface TrailSeries {
  id: number;
  color: string;
  points: Array<[number, number]>;
}

export function computeFitViewport(
  viewW: number,
  viewH: number,
  imgW: number,
  imgH: number,
  padding = 24,
): Viewport {
  if (viewW <= 0 || viewH <= 0 || imgW <= 0 || imgH <= 0) {
    return { scale: 1, offsetX: 0, offsetY: 0 };
  }
  const availW = Math.max(viewW - padding * 2, 16);
  const availH = Math.max(viewH - padding * 2, 16);
  const scale = Math.min(availW / imgW, availH / imgH, 4);
  const offsetX = (viewW - imgW * scale) / 2;
  const offsetY = (viewH - imgH * scale) / 2;
  return { scale, offsetX, offsetY };
}

export function screenToImage(
  sx: number,
  sy: number,
  vp: Viewport,
): [number, number] {
  return [(sx - vp.offsetX) / vp.scale, (sy - vp.offsetY) / vp.scale];
}

export function imageToScreen(
  ix: number,
  iy: number,
  vp: Viewport,
): [number, number] {
  return [ix * vp.scale + vp.offsetX, iy * vp.scale + vp.offsetY];
}

export function zoomAtPoint(
  vp: Viewport,
  factor: number,
  cx: number,
  cy: number,
  minScale = 0.05,
  maxScale = 16,
): Viewport {
  const nextScale = Math.min(Math.max(vp.scale * factor, minScale), maxScale);
  const [ix, iy] = screenToImage(cx, cy, vp);
  return {
    scale: nextScale,
    offsetX: cx - ix * nextScale,
    offsetY: cy - iy * nextScale,
  };
}

export function hitTestBox(
  ix: number,
  iy: number,
  boxes: CanvasBox[],
  toleranceImg = 4,
): CanvasBox | null {
  // Prefer smallest containing box so nested objects inside large objects stay selectable.
  let best: CanvasBox | null = null;
  let bestArea = Infinity;
  for (const item of boxes) {
    const [x1, y1, x2, y2] = item.box;
    if (
      ix >= x1 - toleranceImg &&
      ix <= x2 + toleranceImg &&
      iy >= y1 - toleranceImg &&
      iy <= y2 + toleranceImg
    ) {
      const area = Math.max(1, (x2 - x1) * (y2 - y1));
      if (area < bestArea) {
        bestArea = area;
        best = item;
      }
    }
  }
  return best;
}

export function drawTileGrid(
  ctx: CanvasRenderingContext2D,
  tiles: Array<[number, number, number, number]>,
  vp: Viewport,
): void {
  ctx.save();
  ctx.strokeStyle = 'rgba(255, 138, 101, 0.55)';
  ctx.lineWidth = 1;
  ctx.setLineDash([5, 4]);
  for (const [x1, y1, x2, y2] of tiles) {
    const [sx1, sy1] = imageToScreen(x1, y1, vp);
    const [sx2, sy2] = imageToScreen(x2, y2, vp);
    ctx.strokeRect(sx1 + 0.5, sy1 + 0.5, sx2 - sx1, sy2 - sy1);
  }
  ctx.setLineDash([]);
  ctx.restore();
}

export function drawRoiOverlay(
  ctx: CanvasRenderingContext2D,
  imgW: number,
  imgH: number,
  roi: [number, number, number, number],
  vp: Viewport,
): void {
  const [ix1, iy1, ix2, iy2] = roi;
  const [sx, sy] = imageToScreen(0, 0, vp);
  const [rx1, ry1] = imageToScreen(ix1, iy1, vp);
  const [rx2, ry2] = imageToScreen(ix2, iy2, vp);

  ctx.save();
  // Dim outside the ROI region cleanly using evenodd fill rule.
  ctx.beginPath();
  ctx.rect(sx, sy, imgW * vp.scale, imgH * vp.scale);
  ctx.rect(rx1, ry1, rx2 - rx1, ry2 - ry1);
  ctx.fillStyle = 'rgba(15, 22, 20, 0.56)';
  ctx.fill('evenodd');

  ctx.strokeStyle = '#f1e7d6';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([6, 3]);
  ctx.strokeRect(rx1, ry1, rx2 - rx1, ry2 - ry1);
  ctx.setLineDash([]);

  const tag = `ROI ${Math.round(ix2 - ix1)}x${Math.round(iy2 - iy1)}`;
  ctx.font = '600 10px "IBM Plex Mono", ui-monospace, monospace';
  const tw = ctx.measureText(tag).width + 10;
  ctx.fillStyle = '#f1e7d6';
  ctx.fillRect(rx1, Math.max(ry1 - 16, 0), tw, 16);
  ctx.fillStyle = '#17211f';
  ctx.fillText(tag, rx1 + 5, Math.max(ry1 - 4, 12));
  ctx.restore();
}

export function drawZoneOverlay(
  ctx: CanvasRenderingContext2D,
  polygon: Array<[number, number]>,
  vp: Viewport,
  closed: boolean,
): void {
  if (polygon.length === 0) return;
  ctx.save();
  ctx.beginPath();
  polygon.forEach(([x, y], i) => {
    const [sx, sy] = imageToScreen(x, y, vp);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
  if (closed && polygon.length >= 3) {
    ctx.closePath();
    ctx.fillStyle = 'rgba(91, 127, 122, 0.18)';
    ctx.fill();
  }
  ctx.strokeStyle = '#7bb0a9';
  ctx.lineWidth = 2;
  ctx.setLineDash(closed ? [] : [5, 4]);
  ctx.stroke();
  ctx.setLineDash([]);

  for (let i = 0; i < polygon.length; i++) {
    const [sx, sy] = imageToScreen(polygon[i][0], polygon[i][1], vp);
    ctx.fillStyle = i === 0 ? '#e4572e' : '#f1e7d6';
    ctx.fillRect(sx - 3.5, sy - 3.5, 7, 7);
    ctx.strokeStyle = '#17211f';
    ctx.lineWidth = 1;
    ctx.strokeRect(sx - 3.5, sy - 3.5, 7, 7);
  }
  ctx.restore();
}

export function drawTrails(
  ctx: CanvasRenderingContext2D,
  trails: TrailSeries[],
  vp: Viewport,
): void {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  for (const series of trails) {
    if (series.points.length < 2) continue;
    for (let i = 1; i < series.points.length; i++) {
      const [x1, y1] = imageToScreen(series.points[i - 1][0], series.points[i - 1][1], vp);
      const [x2, y2] = imageToScreen(series.points[i][0], series.points[i][1], vp);
      const t = i / series.points.length;
      ctx.globalAlpha = 0.18 + t * 0.72;
      ctx.strokeStyle = series.color;
      ctx.lineWidth = 1.5 + t * 2;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  ctx.restore();
}

export function drawDetectionBoxes(
  ctx: CanvasRenderingContext2D,
  boxes: CanvasBox[],
  vp: Viewport,
  showLabels: boolean,
  viewW: number,
  viewH: number,
): void {
  // Draw normal boxes first, then highlighted/selected boxes on top for clarity.
  const ordered = [...boxes].sort((a, b) => {
    const aP = a.selected ? 2 : a.highlighted ? 1 : 0;
    const bP = b.selected ? 2 : b.highlighted ? 1 : 0;
    return aP - bP;
  });

  ctx.save();
  ctx.font = '600 11px "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';
  ctx.textBaseline = 'top';

  for (const item of ordered) {
    const [x1, y1, x2, y2] = item.box;
    const [sx1, sy1] = imageToScreen(x1, y1, vp);
    const [sx2, sy2] = imageToScreen(x2, y2, vp);
    const w = sx2 - sx1;
    const h = sy2 - sy1;
    if (w < 1 || h < 1) continue;
    if (sx2 < -20 || sy2 < -20 || sx1 > viewW + 20 || sy1 > viewH + 20) continue;

    ctx.globalAlpha = item.alpha ?? 1;

    if (item.selected || item.highlighted) {
      ctx.fillStyle = `${item.color}1c`;
      ctx.fillRect(sx1, sy1, w, h);
    }

    ctx.strokeStyle = item.color;
    ctx.lineWidth = item.selected ? 3 : item.highlighted ? 2.5 : 2;
    if (item.dashed) {
      ctx.setLineDash([5, 3]);
    } else {
      ctx.setLineDash([]);
    }
    // Crisp 0px radius boxes matching assets/hero.svg
    const rx = Math.round(sx1);
    const ry = Math.round(sy1);
    const rw = Math.round(w);
    const rh = Math.round(h);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);

    if (showLabels && item.label) {
      const hasDisagreement =
        typeof item.disagreement === 'number' && item.disagreement > 0.01;
      const textWidth = ctx.measureText(item.label).width;
      const extraDot = hasDisagreement ? 10 : 0;
      const tagW = Math.ceil(textWidth + 10 + extraDot);
      const tagH = 16;

      // Flush top-left label tag; flip below top edge if near viewport top.
      const tagX = Math.max(0, Math.min(rx - 1, viewW - tagW));
      const tagY = ry - tagH >= 0 ? ry - tagH : ry;

      ctx.fillStyle = item.color;
      ctx.fillRect(tagX, tagY, tagW, tagH);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(item.label, tagX + 5, tagY + 2.5);

      if (hasDisagreement) {
        const dotX = tagX + tagW - 7;
        const dotY = tagY + tagH / 2;
        ctx.fillStyle = item.disagreement! > 0.3 ? '#ffe082' : '#f1e7d6';
        ctx.beginPath();
        ctx.arc(dotX, dotY, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  ctx.globalAlpha = 1;
  ctx.restore();
}
