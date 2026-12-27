// Keep these in sync with odii.io.stream._IMAGE_EXTS / _VIDEO_EXTS.
const IMAGE_EXT_RE = /\.(jpe?g|png|bmp|tiff?|webp)$/i;
const VIDEO_EXT_RE = /\.(mp4|avi|mov|mkv|webm|m4v|ogv)$/i;

export const IMAGE_ACCEPT = 'image/*,.jpg,.jpeg,.png,.bmp,.tif,.tiff,.webp';
export const VIDEO_ACCEPT = 'video/*,.mp4,.avi,.mov,.mkv,.webm,.m4v,.ogv';
export const MEDIA_ACCEPT = `${IMAGE_ACCEPT},${VIDEO_ACCEPT}`;

export function isImageFile(file: File): boolean {
  return file.type.startsWith('image/') || IMAGE_EXT_RE.test(file.name);
}

export function isVideoFile(file: File): boolean {
  return file.type.startsWith('video/') || VIDEO_EXT_RE.test(file.name);
}

export function isSupportedMediaFile(file: File): boolean {
  return isImageFile(file) || isVideoFile(file);
}
