import torch
import torch.nn.functional as F
import numpy as np
import torchvision.transforms as transforms
# patched: imgaug removed (training-only dependency); PadSquare re-implemented below.


class RelativeLabels(object):
    def __init__(self, ):
        pass

    def __call__(self, data):
        img, boxes = data
        h, w, _ = img.shape
        boxes[:, [1, 3]] /= w
        boxes[:, [2, 4]] /= h
        return img, boxes


class AbsoluteLabels(object):
    def __init__(self, ):
        pass

    def __call__(self, data):
        img, boxes = data
        h, w, _ = img.shape
        boxes[:, [1, 3]] *= w
        boxes[:, [2, 4]] *= h
        return img, boxes


class PadSquare(object):
    """Zero-pad to a square, centred (same pixels as imgaug's
    `PadToAspectRatio(1.0, position="center-center")`; the odd pixel goes bottom/right).
    Boxes are passed through untouched (inference ignores them)."""

    def __call__(self, data):
        img, boxes = data
        h, w = img.shape[:2]
        if w > h:
            diff = w - h
            pad = ((diff // 2, diff - diff // 2), (0, 0))
        elif h > w:
            diff = h - w
            pad = ((0, 0), (diff // 2, diff - diff // 2))
        else:
            return img, boxes
        pad = pad + ((0, 0),) * (img.ndim - 2)
        return np.pad(img, pad, mode="constant", constant_values=0), boxes


class ToTensor(object):
    def __init__(self, ):
        pass

    def __call__(self, data):
        img, boxes = data
        # Extract image as PyTorch tensor
        img = transforms.ToTensor()(img)

        bb_targets = torch.zeros((len(boxes), 6))
        bb_targets[:, 1:] = transforms.ToTensor()(boxes)

        return img, bb_targets


class Resize(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, data):
        img, boxes = data
        img = F.interpolate(img.unsqueeze(0), size=self.size, mode="nearest").squeeze(0)
        return img, boxes


DEFAULT_TRANSFORMS = transforms.Compose([
    AbsoluteLabels(),
    PadSquare(),
    RelativeLabels(),
    ToTensor(),
])
