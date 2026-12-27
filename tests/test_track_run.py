"""`odii.track`: streaming a source through a detector and a tracker."""

from __future__ import annotations

import subprocess
import sys
import threading
import warnings

import cv2
import numpy as np
import pytest

import odii
from odii.detections import Detections
from odii.io.stream import stream
from odii.pipeline import Pipeline
from odii.pre import Windowing
from odii.stages import ModelStage, Postprocessor, PreprocessMeta, Preprocessor

W, H, FRAMES = 160, 120, 12
NAMES = ["red", "green", "blue"]
KINDS = ["bytetrack", "cbiou", "botsort"]


def scene(i: int) -> np.ndarray:
    """A red box moving right, a green one moving left, and a blue one from frame 4 on."""
    img = np.zeros((H, W, 3), np.uint8)
    cv2.rectangle(img, (10 + 4 * i, 10), (33 + 4 * i, 33), (0, 0, 255), -1)
    cv2.rectangle(img, (120 - 4 * i, 50), (143 - 4 * i, 73), (0, 255, 0), -1)
    if i >= 4:
        cv2.rectangle(img, (20, 85), (43, 108), (255, 0, 0), -1)
    return img


def find_boxes(image: np.ndarray, score: float = 0.9) -> Detections:
    """One box per colour present, from the pixels that are mostly that colour."""
    boxes, classes = [], []
    for class_id, channel in enumerate((2, 1, 0)):
        others = [c for c in range(3) if c != channel]
        mask = (image[:, :, channel] > 150) & (image[:, :, others] < 110).all(2)
        if mask.sum() > 100:
            ys, xs = np.nonzero(mask)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            classes.append(class_id)
    return Detections(np.reshape(boxes, (-1, 4)), [score] * len(boxes), classes, list(NAMES))


class ColorDetector:
    """Finds the coloured boxes and remembers the thresholds it was called with."""

    class_names = NAMES

    def __init__(self, score: float = 0.9, model_name: str | None = None):
        self.score = score
        self.model_name = model_name
        self.confs: list = []
        self.batches: list[int] = []

    def __call__(self, image, conf=None, iou=None, batch_size=8):
        self.confs.append(conf)
        if isinstance(image, list):
            self.batches.append(len(image))
            return [self._one(im, conf) for im in image]
        return self._one(image, conf)

    def _one(self, image, conf):
        found = find_boxes(image, self.score)
        return found[found.scores >= (conf or 0.0)]


def color_pipeline(dets=find_boxes, **kwargs) -> Pipeline:
    """A real, torch-free ``Pipeline`` around the colour finder."""

    class Pre(Preprocessor):
        def __call__(self, image, device):
            return image[None], PreprocessMeta(image.shape[:2], image.shape[:2])

    class Model(ModelStage):
        is_torch = False

        def __call__(self, x):
            return x

    class Post(Postprocessor):
        def __call__(self, raw, meta, conf, iou):
            found = dets(raw[0])
            return found[found.scores >= conf]

    return Pipeline(Pre(), Model(), Post(), class_names=NAMES, **kwargs)


def write_video(path, frames, fps=10.0) -> str:
    size = (frames[0].shape[1], frames[0].shape[0])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()
    return str(path)


@pytest.fixture
def video(tmp_path) -> str:
    return write_video(tmp_path / "scene.mp4", [scene(i) for i in range(FRAMES)])


def ids_by_name(results) -> list[dict[str, int]]:
    return [dict(zip(r.detections.labels(), r.detections.track_ids.tolist())) for r in results]


# red and green are there from the start; blue appears at 4 and is confirmed at 5
EXPECTED = [{"red": 1, "green": 2}] * 5 + [{"red": 1, "green": 2, "blue": 3}] * (FRAMES - 5)


def reader_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "odii-stream-reader" and t.is_alive()]


@pytest.mark.parametrize("kind", KINDS)
def test_stable_ids_on_a_video(video, kind):
    det = ColorDetector()
    results = list(odii.track(det, video, tracker=kind))

    assert ids_by_name(results) == EXPECTED
    assert [r.index for r in results] == list(range(FRAMES))
    assert [r.timestamp for r in results] == pytest.approx([i / 10 for i in range(FRAMES)], abs=1e-3)
    assert set(det.confs) == {0.1}  # the detector runs at low_conf
    assert all(r.latency_ms >= 0 and r.source == video for r in results)


def test_other_result_fields_are_kept(video):
    plain = list(stream(ColorDetector(), video))
    tracked = list(odii.track(ColorDetector(), video))

    for a, b in zip(plain, tracked):
        assert (a.index, a.source, a.timestamp, a.quality) == (
            b.index, b.source, b.timestamp, b.quality)
        np.testing.assert_array_equal(a.image, b.image)


def test_batched_equals_unbatched(video):
    det = ColorDetector()
    batched = list(odii.track(det, video, batch_size=4))

    assert det.batches == [4, 4, 4]
    single = list(odii.track(ColorDetector(), video))
    assert ids_by_name(batched) == ids_by_name(single)
    for a, b in zip(batched, single):
        np.testing.assert_array_equal(a.detections.xyxy, b.detections.xyxy)


def test_folder_without_timestamps_uses_fps(tmp_path):
    # one object, unseen for 3 frames: with lost_seconds=1 it survives at fps 30, not at fps 2
    for i in range(8):
        img = np.zeros((H, W, 3), np.uint8) if i in (3, 4, 5) else scene(0)
        cv2.imwrite(str(tmp_path / f"{i:02d}.png"), img)

    results = list(odii.track(ColorDetector(), str(tmp_path)))
    assert [r.timestamp for r in results] == [None] * 8
    assert ids_by_name(results)[-1] == {"red": 1, "green": 2}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slow = list(odii.track(ColorDetector(), str(tmp_path), fps=2))
    assert min(slow[-1].detections.track_ids) > 2  # dropped, so new ids


@pytest.mark.parametrize("score, started", [(0.45, False), (0.55, True)])
def test_conf_is_the_strong_box_threshold(video, score, started):
    """A track starts at conf + 0.1, so scores around 0.5 show which conf is in force."""
    results = list(odii.track(ColorDetector(score), video))  # conf 0.4, starts at 0.5
    assert bool(len(results[0].detections)) is started


def _strong_conf(detector, video) -> float:
    """The default conf track() picks, read off a Tracker it builds."""
    from odii.tracking import run

    made = []

    class Spy(run.Tracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self.conf)

    original = run.Tracker
    run.Tracker = Spy
    try:
        run.track(detector, video)  # not iterated, so the detector never runs
    finally:
        run.Tracker = original
    return made[0]


def test_default_conf_by_family_and_wrappers(video, tmp_path):
    dfine = ColorDetector(model_name="dfine-n")
    other = ColorDetector(model_name="yolox-s")

    for name in ("dfine-n", "D-FINE-nano", "dfine-xlarge"):
        assert _strong_conf(ColorDetector(model_name=name), video) == 0.5
    for name in ("yolox-s", "rfdetr-n", "my-dfine-finetune", None):
        assert _strong_conf(ColorDetector(model_name=name), video) == 0.4

    for wrap in (odii.tiled, odii.tta):
        kwargs = {} if wrap is odii.tiled else {"scales": (1.0,)}
        assert _strong_conf(wrap(dfine, **kwargs), video) == 0.5
        assert _strong_conf(wrap(other, **kwargs), video) == 0.4
    assert _strong_conf(odii.ensemble([dfine, dfine]), video) == 0.5
    assert _strong_conf(odii.ensemble([dfine, other]), video) == 0.4
    assert _strong_conf(odii.ensemble([odii.tiled(dfine), dfine]), video) == 0.5
    with odii.shadow(dfine, other, tmp_path / "log") as shadowed:
        assert _strong_conf(shadowed, video) == 0.5


@pytest.mark.parametrize("family, variant, expected", [("dfine", "n", 0.5), ("rfdetr", "n", 0.4)])
def test_default_conf_without_a_model_name(video, tmp_path, family, variant, expected):
    """Loaded models and ONNX bundles carry no name unless provenance is on."""
    from odii.models.detr import DetrPostprocessor, DetrPreprocessor
    from odii.runtime.bundle import load_bundle, serialize_pipeline_manifest, write_manifest

    linear = family == "rfdetr"
    pre = DetrPreprocessor(64, resize="linear" if linear else "pil", normalize=linear)

    class Stage(ModelStage):
        is_torch = False

    pipeline = Pipeline(
        pre, Stage(input_format=pre.output_format, output_format="detr_logits_cxcywh"),
        DetrPostprocessor(3), class_names=NAMES)
    assert pipeline.model_name is None
    assert _strong_conf(pipeline, video) == expected

    write_manifest(serialize_pipeline_manifest(pipeline), tmp_path / "bundle")
    class Arg:
        name = "x"
        shape = ("n", 3, 64, 64)
        type = "tensor(float)"

    class Session:
        def get_inputs(self):
            return [Arg()]

        def get_outputs(self):
            return [Arg(), Arg()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

    bundle = load_bundle(tmp_path / "bundle", _session=Session())
    assert _strong_conf(bundle, video) == expected


def test_per_class_pipeline_conf_is_overridden(video):
    pipeline = color_pipeline(lambda image: find_boxes(image, 0.6), conf={"*": 0.95})
    assert len(pipeline(scene(0))) == 0

    assert ids_by_name(pipeline.track(video)) == EXPECTED


def test_pipeline_class_filter_still_applies(video):
    results = list(odii.track(color_pipeline(classes=["green"]), video))
    assert ids_by_name(results) == [{"green": 1}] * FRAMES


@pytest.mark.parametrize("wrap", ["tiled", "tta", "ensemble", "shadow"])
def test_enhancers_have_track(video, tmp_path, wrap):
    base = color_pipeline()
    if wrap == "tiled":
        det = odii.tiled(base)
    elif wrap == "tta":
        det = odii.tta(base, flips=(), scales=(1.0,))
    elif wrap == "ensemble":
        det = odii.ensemble([base, color_pipeline()])
    else:
        det = odii.shadow(base, color_pipeline(), tmp_path / "log")

    assert ids_by_name(det.track(video)) == EXPECTED
    if wrap == "shadow":
        det.close()


def test_tracker_instance_keeps_its_settings_and_state(video):
    det = ColorDetector()
    tracker = odii.Tracker("cbiou", conf=0.6, low_conf=0.25)

    assert ids_by_name(odii.track(det, video, tracker=tracker)) == EXPECTED
    assert set(det.confs) == {0.25}

    with pytest.raises(ValueError, match=r"call tracker\.reset\(\)"):
        list(odii.track(det, video, tracker=tracker))
    tracker.reset()
    assert ids_by_name(odii.track(det, video, tracker=tracker)) == EXPECTED
    assert not reader_threads()


@pytest.mark.parametrize("setting", ["conf", "low_conf", "lost_seconds", "fps", "class_groups"])
def test_tracker_instance_conflicts_with_settings(video, setting):
    with pytest.raises(ValueError, match=f"{setting} cannot be given"):
        odii.track(ColorDetector(), video, tracker=odii.Tracker(), **{setting: 0.5})


def test_conf_below_default_low_conf(video):
    det = ColorDetector()
    list(odii.track(det, video, conf=0.05))
    assert set(det.confs) == {0.05}


@pytest.mark.parametrize("kwargs, error", [
    ({"tracker": "sort"}, ValueError),
    ({"tracker": 3}, ValueError),
    ({"conf": 2.0}, ValueError),
    ({"conf": {"red": 0.5}}, ValueError),
    ({"low_conf": 0.9}, ValueError),
    ({"lost_seconds": 0}, ValueError),
    ({"fps": 0}, ValueError),
    ({"batch_size": 0}, ValueError),
    ({"prefetch": 0}, ValueError),
    ({"max_reconnects": -1}, ValueError),
    ({"reconnect_delay": -1}, ValueError),
    ({"max_frames": -1}, ValueError),
])
def test_bad_arguments_raise_at_the_call(video, kwargs, error):
    with pytest.raises(error):
        odii.track(ColorDetector(), video, **kwargs)


def test_bad_source_type_raises_at_the_call():
    with pytest.raises(TypeError):
        odii.track(ColorDetector(), 1.5)


def test_max_frames(video):
    assert len(list(odii.track(ColorDetector(), video, max_frames=3))) == 3
    assert list(odii.track(ColorDetector(), video, max_frames=0)) == []


@pytest.mark.parametrize("drop_frames", [False, True])
def test_closing_early_stops_the_reader(video, drop_frames):
    frames = odii.track(ColorDetector(), video, drop_frames=drop_frames, prefetch=1)
    next(frames)
    frames.close()
    assert not reader_threads()


def test_tracker_error_stops_the_reader(video):
    tracker = odii.Tracker()
    tracker.update(Detections.empty())  # no timestamp, so the video's can't follow
    with pytest.raises(ValueError, match="timestamp"):
        list(odii.track(ColorDetector(), video, tracker=tracker))
    assert not reader_threads()


@pytest.mark.parametrize("dtype, channels", [
    (np.uint8, 1), (np.uint16, 1), (np.uint16, 3), (np.int16, 1), (np.float32, 1),
])
def test_botsort_on_gray_and_high_bit_depth_frames(dtype, channels):
    rng = np.random.default_rng(0)
    background = rng.integers(0, 200, (H, W) if channels == 1 else (H, W, 3))
    frames = [background.astype(dtype) for _ in range(3)]

    class Fixed:
        pre_hooks = (Windowing(),)

        def __call__(self, image, conf=None, iou=None):
            return Detections([[10, 10, 40, 40]], [0.9], [0], ["thing"])

    results = list(odii.track(Fixed(), frames, tracker="botsort"))

    assert [r.detections.track_ids.tolist() for r in results] == [[1]] * 3
    assert all(r.image.dtype == dtype for r in results)


def test_import_and_tracking_never_import_torch():
    code = """
import sys
import numpy as np
import odii
assert "odii.tracking.run" not in sys.modules
from odii.detections import Detections

assert callable(odii.track) and odii.Tracker.__name__ == "Tracker"


def fake(image, conf=None, iou=None):
    return Detections([[1, 1, 9, 9]], [0.9], [0], ["cat"])


frames = [np.zeros((32, 32, 3), np.uint8)] * 2
for kind in ("bytetrack", "cbiou", "botsort"):
    assert [r.detections.track_ids.tolist() for r in odii.track(fake, frames, tracker=kind)] == [
        [1], [1]]
import odii.tracking
assert callable(odii.track), "a submodule shadowed odii.track"
assert "torch" not in sys.modules, "torch was imported"
"""
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def flickering_detector():
    """The red box is labelled red or green, frame by frame."""
    calls = []

    class Flicker(ColorDetector):
        def _one(self, image, conf):
            found = find_boxes(image)[:1]
            found.class_ids[:] = len(calls) % 4 // 2
            calls.append(1)
            return found

    return Flicker(), calls


@pytest.mark.parametrize("groups", [[["red", "green"]], [[0, 1]], "all"])
def test_class_groups(video, groups):
    results = list(odii.track(flickering_detector()[0], video, class_groups=groups))

    assert [r.detections.track_ids.tolist() for r in results] == [[1]] * FRAMES
    assert {r.detections.labels()[0] for r in results} == {"red", "green"}


def test_without_class_groups_a_flicker_changes_ids(video):
    results = list(odii.track(flickering_detector()[0], video))
    assert max(i for r in results for i in r.detections.track_ids) > 1


@pytest.mark.parametrize("wrap", [None, "tiled", "tta", "ensemble", "shadow"])
def test_track_methods_take_class_groups(video, tmp_path, wrap):
    det = color_pipeline()
    if wrap == "tiled":
        det = odii.tiled(det)
    elif wrap == "tta":
        det = odii.tta(det, flips=(), scales=(1.0,))
    elif wrap == "ensemble":
        det = odii.ensemble([det, color_pipeline()])
    elif wrap == "shadow":
        det = odii.shadow(det, color_pipeline(), tmp_path / "log")

    with pytest.raises(ValueError, match="Unknown class 'pink'. Known classes"):
        det.track(video, class_groups=[["red", "pink"]])
    assert ids_by_name(det.track(video, class_groups=[["red", "green"]]))[0] == EXPECTED[0]
    if wrap == "shadow":
        det.close()


def test_unknown_group_name_raises_at_the_call_or_the_first_frame(video):
    det, calls = flickering_detector()
    with pytest.raises(ValueError, match="Unknown class 'pink'"):
        odii.track(det, video, class_groups=[["pink"]])
    with pytest.raises(ValueError, match="Unknown class 'pink'"):
        odii.track(det, video, tracker=odii.Tracker(class_groups=[["pink"]]))
    assert calls == []

    def unnamed(image, conf=None, iou=None):
        return find_boxes(image)

    frames = odii.track(unnamed, video, class_groups=[["pink"]])  # nothing to check against
    with pytest.raises(ValueError, match="Unknown class 'pink'"):
        next(frames)
    assert not reader_threads()
