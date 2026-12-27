"""Milestone 3 Task 3 tests: native multi-model ensembling (odii.enhancers.ensemble)."""

from __future__ import annotations

import numpy as np
import pytest

import odii
from odii.detections import Detections
from odii.enhancers import EnsemblePipeline, ensemble


class _StaticDet:
    def __init__(self, dets, class_names, conf=0.5, iou=0.45):
        self._dets = dets
        self.class_names = list(class_names)
        self.conf = conf
        self.iou = iou
        self.seen_confs = []
        self.warmup_calls = []
        self.batch_calls = 0

    def warmup(self, n=2, shape=None):
        self.warmup_calls.append((n, shape))
        return self

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        self.seen_confs.append(conf)
        if isinstance(image, (list, tuple)):
            self.batch_calls += 1
            return [self._dets for _ in image]
        return self._dets


class _InnerConfDet(_StaticDet):
    def __init__(self, dets, class_names, conf=0.5, iou=0.45):
        super().__init__(dets, class_names, conf=conf, iou=iou)
        self.seen_inner_confs = []

    def __call__(self, image, conf=None, iou=None, batch_size=8, _inner_conf=None):
        self.seen_confs.append(conf)
        self.seen_inner_confs.append(_inner_conf)
        if isinstance(image, (list, tuple)):
            self.batch_calls += 1
            return [self._dets for _ in image]
        return self._dets


def test_ensemble_aligns_classes_by_name_and_fuses_with_disagreement():
    d1 = _StaticDet(Detections([[10, 10, 50, 50]], [0.9], [0], ["cat", "dog"]), ["cat", "dog"])
    d2 = _StaticDet(
        Detections([[12, 10, 52, 50], [100, 100, 140, 140]], [0.8, 0.7], [2, 1], ["dog", "bird", "cat"]),
        ["dog", "bird", "cat"],
    )
    ens = odii.ensemble([d1, d2], weights=[1.0, 1.0])
    assert isinstance(ens, EnsemblePipeline)
    assert ens is not None
    assert ens.class_names == ["cat", "dog", "bird"]

    img = np.zeros((200, 200, 3), np.uint8)
    out = ens(img, conf=0.3)
    assert out.labels() == ["cat", "bird"]
    # "cat" seen by 2/2 -> low disagreement. "bird" is only in d2's vocabulary, so d1
    # can't disagree about it (and doesn't dilute its score).
    assert out.disagreement[0] < 0.15
    assert out.disagreement[1] == pytest.approx(0.0, abs=1e-5)
    assert out.scores[1] == pytest.approx(0.7, abs=1e-5)
    assert d1.seen_confs[-1] == pytest.approx(0.1) and d2.seen_confs[-1] == pytest.approx(0.1)


def test_ensemble_validation():
    with pytest.raises(ValueError, match="at least one"):
        odii.ensemble([])

    d1 = _StaticDet(Detections.empty(["cat"]), ["cat"])
    d2 = _StaticDet(Detections.empty(["cat"]), ["cat"])

    with pytest.raises(ValueError, match="weights"):
        ensemble([d1, d2], weights=[1.0])
    with pytest.raises(ValueError, match="weights"):
        ensemble([d1, d2], weights=[-1.0, 1.0])
    with pytest.raises(ValueError, match="weights"):
        ensemble([d1, d2], weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="weights"):
        ensemble([d1, d2], weights=[float("nan"), 1.0])
    with pytest.raises(ValueError, match="weights"):
        ensemble([d1, d2], weights=[float("inf"), 1.0])
    with pytest.raises(ValueError, match="merge"):
        ensemble([d1], merge="invalid")
    with pytest.raises(ValueError, match="inner_conf"):
        ensemble([d1], inner_conf=1.5)
    with pytest.raises(ValueError, match="inner_conf"):
        ensemble([d1], inner_conf=-0.1)


def test_ensemble_weights_affect_fused_score():
    d1 = _StaticDet(Detections([[10, 10, 50, 50]], [0.9], [0], ["cat"]), ["cat"])
    d2 = _StaticDet(Detections([[10, 10, 50, 50]], [0.3], [0], ["cat"]), ["cat"])
    img = np.zeros((100, 100, 3), np.uint8)

    high_d1 = ensemble([d1, d2], weights=[3.0, 1.0])(img, conf=0.1)
    high_d2 = ensemble([d1, d2], weights=[1.0, 3.0])(img, conf=0.1)
    assert high_d1.scores[0] > high_d2.scores[0]


def test_ensemble_batch_empty_and_warmup():
    d1 = _StaticDet(Detections([[10, 10, 50, 50]], [0.9], [0], ["cat"]), ["cat"])
    d2 = _StaticDet(Detections([[10, 10, 50, 50]], [0.8], [0], ["cat"]), ["cat"])
    ens = ensemble([d1, d2])

    assert ens.warmup(n=3, shape=(320, 320)) is ens
    assert d1.warmup_calls == [(3, (320, 320))]
    assert d2.warmup_calls == [(3, (320, 320))]

    assert ens([]) == []
    img = np.zeros((100, 100, 3), np.uint8)
    outs = ens([img, img], conf=0.2)
    assert len(outs) == 2
    assert d1.batch_calls == 1 and d2.batch_calls == 1
    assert outs[0].labels() == ["cat"]


def test_ensemble_inner_conf_propagation_and_per_class_conf():
    d1 = _InnerConfDet(
        Detections([[10, 10, 50, 50], [100, 100, 140, 140]], [0.9, 0.45], [0, 1], ["cat", "dog"]),
        ["cat", "dog"],
    )
    d2 = _InnerConfDet(
        Detections([[10, 10, 50, 50], [100, 100, 140, 140]], [0.9, 0.45], [0, 1], ["cat", "dog"]),
        ["cat", "dog"],
    )
    ens = ensemble([d1, d2])
    img = np.zeros((200, 200, 3), np.uint8)
    out = ens(img, conf={"cat": 0.5, "dog": 0.6})
    assert out.labels() == ["cat"]
    assert d1.seen_inner_confs[-1] == pytest.approx(0.1)
    assert d2.seen_inner_confs[-1] == pytest.approx(0.1)


@pytest.mark.parametrize("method", ["nms", "soft_nms", "diou_nms"])
def test_ensemble_non_wbf_mergers(method):
    d1 = _StaticDet(Detections([[10, 10, 50, 50]], [0.9], [0], ["cat"]), ["cat"])
    d2 = _StaticDet(Detections([[12, 10, 52, 50]], [0.8], [0], ["cat"]), ["cat"])
    img = np.zeros((100, 100, 3), np.uint8)
    out = ensemble([d1, d2], merge=method)(img, conf=0.3)
    assert len(out) >= 1
    assert out.labels()[0] == "cat"
