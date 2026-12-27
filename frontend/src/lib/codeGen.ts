import type { LoadedModel, MergeMethod, TTAConfig, TiledConfig, ZoneMode } from '../types';

export interface CodeGenState {
  model: LoadedModel | null;
  imageName: string;
  conf: number;
  iou: number;
  /** Models combined with `model`, when ensembling */
  ensemble: {
    members: LoadedModel[];
    merge: MergeMethod;
    /** Left out when it wouldn't change the result */
    mergeIou?: number;
    /** One for `model`, then one for each member */
    weights?: number[];
  } | null;
  tiled: TiledConfig;
  tta: TTAConfig;
  roi: [number, number, number, number] | null;
  zone: Array<[number, number]> | null;
  zoneMode: ZoneMode;
  qualityEnabled: boolean;
  minBlur: number;
  minArea: number;
}

function normalizeCliDevice(device: string | undefined): string | null {
  if (!device || device === 'auto') return null;
  if (device === 'cpu' || device === 'cuda' || device === 'mps') return device;
  // ONNX Runtime reports execution providers like "coreml"; let odii.load auto-select.
  return null;
}

/** Quote a shell argument only when it needs it. */
function shellArg(text: string): string {
  return /^[\w@%+=:,./-]+$/.test(text) ? text : `'${text.replace(/'/g, `'\\''`)}'`;
}

/** `odii.load(...)` for a loaded model, with the hooks and filters in `extra`. */
function loadCall(model: LoadedModel | null, extra: string[]): string {
  const args: string[] = [JSON.stringify(model?.target || 'rfdetr-s')];
  if (model?.weights) args.push(`weights=${JSON.stringify(model.weights)}`);
  const options = model?.options ?? {};
  if (options.names) {
    args.push(
      Array.isArray(options.names)
        ? `class_names=[${options.names.map((n) => JSON.stringify(n)).join(', ')}]`
        : `class_names=${JSON.stringify(options.names)}`,
    );
  }
  if (options.config) args.push(`config=${JSON.stringify(options.config)}`);
  if (options.exp) args.push(`exp=${JSON.stringify(options.exp)}`);
  if (options.size) args.push(`size=${options.size}`);
  if (options.trust) args.push('trust=True');
  const device = normalizeCliDevice(model?.device);
  if (device) args.push(`device=${JSON.stringify(device)}`);
  return `odii.load(${[...args, ...extra].join(', ')})`;
}

export function buildPythonSnippet(s: CodeGenState): string {
  const imports: string[] = ['import odii'];
  const preHooks: string[] = [];
  const postFilters: string[] = [];
  const lines: string[] = [];

  if (s.roi) {
    imports.push('from odii.pre import ROICrop');
    preHooks.push(`ROICrop((${s.roi.map((v) => Math.round(v)).join(', ')}))`);
  }
  if (s.qualityEnabled) {
    imports.push('from odii.pre import InputQualityGate');
  }
  if (s.zone && s.zone.length >= 3) {
    imports.push('from odii.post import ZoneFilter');
    const pts = s.zone.map(([x, y]) => `(${Math.round(x)}, ${Math.round(y)})`).join(', ');
    postFilters.push(`ZoneFilter([[${pts}]], mode=${JSON.stringify(s.zoneMode)})`);
  }
  if (s.minArea > 0) {
    imports.push('from odii.post import SizeFilter');
    postFilters.push(`SizeFilter(min_area=${Math.round(s.minArea)})`);
  }

  lines.push(...imports);
  lines.push('');

  const extra: string[] = [];
  if (preHooks.length > 0) extra.push(`pre_hooks=[${preHooks.join(', ')}]`);
  if (s.qualityEnabled) extra.push(`quality_gate=InputQualityGate(min_blur=${s.minBlur})`);
  if (postFilters.length > 0) extra.push(`post_filters=[${postFilters.join(', ')}]`);

  if (s.ensemble) {
    // every member takes the same hooks and filters
    lines.push('det = odii.ensemble(');
    lines.push('    [');
    for (const model of [s.model, ...s.ensemble.members]) {
      lines.push(`        ${loadCall(model, extra)},`);
    }
    lines.push('    ],');
    if (s.ensemble.weights) lines.push(`    weights=[${s.ensemble.weights.join(', ')}],`);
    lines.push(`    merge=${JSON.stringify(s.ensemble.merge)},`);
    if (s.ensemble.mergeIou !== undefined) lines.push(`    merge_iou=${s.ensemble.mergeIou},`);
    lines.push(')');
  } else {
    lines.push(`det = ${loadCall(s.model, extra)}`);
  }

  const matchArg = (value: number | undefined) =>
    value === undefined ? '' : `, merge_iou=${value}`;

  if (s.tiled.enabled) {
    lines.push(
      `det = odii.tiled(det, tile_size=${s.tiled.tile_size}, overlap=${s.tiled.overlap}, full_image=${s.tiled.full_image ? 'True' : 'False'}, drop_cut_boxes=${s.tiled.drop_cut_boxes ? 'True' : 'False'}, merge=${JSON.stringify(s.tiled.merge)}${matchArg(s.tiled.merge_iou)})`,
    );
  }

  if (s.tta.enabled) {
    const flips = `(${s.tta.flips.map((f) => JSON.stringify(f)).join(', ')}${s.tta.flips.length === 1 ? ',' : ''})`;
    const scales = `(${s.tta.scales.join(', ')}${s.tta.scales.length === 1 ? ',' : ''})`;
    lines.push(
      `det = odii.tta(det, flips=${flips}, scales=${scales}, merge=${JSON.stringify(s.tta.merge)}${matchArg(s.tta.merge_iou)})`,
    );
  }

  lines.push('');
  const nmsFree = [s.model, ...(s.ensemble?.members ?? [])].every((m) => m?.nms === 'none');
  const iouPart = nmsFree ? '' : `, iou=${s.iou.toFixed(2)}`;
  lines.push(`dets = det(${JSON.stringify(s.imageName)}, conf=${s.conf.toFixed(2)}${iouPart})`);
  lines.push('print(dets)');
  lines.push(`# import cv2; dets.save(cv2.imread(${JSON.stringify(s.imageName)}), "out.jpg")`);

  return lines.join('\n');
}

export function buildCliSnippet(s: CodeGenState): string {
  const modelTarget = s.model?.target || 'rfdetr-s';
  const parts: string[] = ['odii predict', shellArg(modelTarget), shellArg(s.imageName)];
  if (s.model?.weights) parts.push('--weights', shellArg(s.model.weights));
  const options = s.model?.options ?? {};
  if (options.names) {
    parts.push('--names', shellArg([options.names].flat().join(',')));
  }
  if (options.config) parts.push('--config', shellArg(options.config));
  if (options.exp) parts.push('--exp', shellArg(options.exp));
  if (options.size) parts.push('--size', String(options.size));
  if (options.trust) parts.push('--trust');
  const safeDevice = normalizeCliDevice(s.model?.device);
  if (safeDevice) parts.push('--device', safeDevice);
  parts.push('--conf', s.conf.toFixed(2));
  if (s.model?.nms !== 'none') {
    parts.push('--iou', s.iou.toFixed(2));
  }
  const cmd = parts.join(' ');
  const pythonOnly: string[] = [];
  if (s.ensemble) pythonOnly.push('model ensembles');
  if (s.tiled.enabled) pythonOnly.push('tiling');
  if (s.tta.enabled) pythonOnly.push('TTA');
  if (s.roi) pythonOnly.push('ROICrop');
  if (s.zone && s.zone.length >= 3) pythonOnly.push('ZoneFilter');
  if (s.qualityEnabled) pythonOnly.push('InputQualityGate');
  if (s.minArea > 0) pythonOnly.push('SizeFilter');
  if (pythonOnly.length > 0) {
    return `${cmd}\n\n# Note: ${pythonOnly.join(', ')} require the Python API tab.`;
  }
  return cmd;
}
