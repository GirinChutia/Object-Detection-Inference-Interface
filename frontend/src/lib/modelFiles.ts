import type { LocalFile } from '../types';
import { formatBytes } from './format';

const KINDS: Record<LocalFile['kind'], string> = {
  onnx: 'ONNX model',
  bundle: 'ODII bundle',
  weights: 'Checkpoint',
  folder: 'Model folder',
};

export function describeLocalFile(file: LocalFile): string {
  const classes = file.num_classes
    ? `${file.num_classes} ${file.num_classes === 1 ? 'class' : 'classes'}`
    : null;
  return [file.title ?? KINDS[file.kind], classes, formatBytes(file.size_bytes)]
    .filter(Boolean)
    .join(', ');
}
