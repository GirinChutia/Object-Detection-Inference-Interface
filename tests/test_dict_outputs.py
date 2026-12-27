"""Batching for models whose raw output is made of dicts (torchvision, DETR-style)."""
from collections import OrderedDict

import numpy as np
import pytest

import odii
from odii import Detections, Pipeline
from odii.pre import Letterbox
from odii.stages import ModelStage, Postprocessor, _slice_batch_item


class _Model(ModelStage):
    is_torch = False

    def __init__(self, per_image):
        super().__init__()
        self.per_image = per_image

    def __call__(self, x):
        # one box per image, scored by its brightness
        scores = x.mean(axis=(1, 2, 3)).reshape(-1, 1)
        boxes = np.tile(np.float32([[[8, 8, 40, 40]]]), (len(x), 1, 1))
        if self.per_image:
            return [{"boxes": b, "scores": s} for b, s in zip(boxes, scores)]
        return {"boxes": boxes, "scores": scores, "aux": [{"scores": scores}], "loss": None}


class _Post(Postprocessor):
    def __call__(self, raw, meta, conf, iou):
        if isinstance(raw, dict):
            assert raw["loss"] is None
            assert raw["aux"][0]["scores"].shape == (1, 1)
            raw = [{"boxes": raw["boxes"][0], "scores": raw["scores"][0]}]
        assert len(raw) == 1
        out = raw[0]
        return Detections(out["boxes"], out["scores"], np.zeros(len(out["boxes"]), int))


@pytest.mark.parametrize("per_image", [True, False])
def test_dict_outputs_batch_like_single(per_image):
    det = Pipeline(Letterbox(64), _Model(per_image), _Post(), class_names=["a"])
    images = [np.full((64, 64, 3), v, np.uint8) for v in (150, 200, 250)]
    batched = det(images, conf=0.1)
    singles = [det(im, conf=0.1) for im in images]
    for b, s in zip(batched, singles):
        np.testing.assert_allclose(b.scores, s.scores, rtol=1e-5)
    assert len({float(d.scores[0]) for d in batched}) == 3
    wide = np.full((64, 128, 3), 200, np.uint8)
    assert len(odii.tiled(det, tile_size=64)(wide, conf=0.1)) >= 1


def test_dict_subclass_keeps_its_type():
    out = _slice_batch_item(OrderedDict(logits=np.arange(6).reshape(3, 2)), 1)
    assert type(out) is OrderedDict
    assert out["logits"].tolist() == [[2, 3]]
