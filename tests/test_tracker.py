"""Tracking on synthetic data: engine maths, matching, track life cycle and camera motion."""

from __future__ import annotations

import subprocess
import sys
import time
import warnings

import numpy as np
import pytest

from odii.detections import Detections
from odii.tracking import Tracker
from odii.tracking._camera import CameraMotion
from odii.tracking._engine import Engine, match


def dets(boxes, scores=None, classes=None) -> Detections:
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    scores = np.full(n, 0.9) if scores is None else scores
    classes = np.zeros(n, int) if classes is None else classes
    return Detections(boxes, scores, classes)


def box(x, y, w=40.0, h=80.0):
    return [x, y, x + w, y + h]


def ids(tracker, boxes, scores=None, classes=None, **kwargs):
    return tracker.update(dets(boxes, scores, classes), **kwargs).track_ids.tolist()


# --- engine ---------------------------------------------------------------


def test_filter_equals_full_8x8_kalman_filter():
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(100):
        engine = Engine(high=0.5, low=0.1, new=0.5, max_age=1000.0, fuse=False)
        b = np.array([[100.0, 100.0, 200.0, 300.0]])
        engine.update(b, [0.9], [0])
        x = np.array([150.0, 200.0, 100.0, 200.0, 0.0, 0.0, 0.0, 0.0])
        std = np.r_[x[[2, 3, 2, 3]] / 10, x[[2, 3, 2, 3]] / 16]
        cov = np.diag(std**2)
        missed = False
        for step in range(20):
            dt = rng.choice([0.5, 1.0, 2.0, 3.7])
            b = b + rng.normal(0, 2, (1, 4))
            if missed:
                x[6:] = 0.0  # a missed track loses its size speed
            f = np.eye(8)
            f[:4, 4:] = np.eye(4) * dt
            size = x[[2, 3, 2, 3]]
            noise = np.diag(np.r_[size / 20, size / 160] ** 2) * dt
            x = f @ x
            cov = f @ cov @ f.T + noise
            missed = step > 3 and not missed and rng.random() < 0.2
            if missed:
                engine.update(np.zeros((0, 4)), [], [], dt=dt)
            else:
                h = np.eye(4, 8)
                r = np.diag(x[[2, 3, 2, 3]] / 20) ** 2
                gain = cov @ h.T @ np.linalg.inv(h @ cov @ h.T + r)
                z = np.r_[(b[0, :2] + b[0, 2:]) / 2, b[0, 2:] - b[0, :2]]
                x = x + gain @ (z - h @ x)
                cov = cov - gain @ h @ cov
                engine.update(b, [0.9], [0], dt=dt)
            assert engine.ids.tolist() == [1]
            state = np.r_[engine.state[0], engine.velocity[0]]
            worst = max(worst, np.abs(state - x).max())
            p, q, r_ = engine.cov[:, 0]
            worst = max(worst, np.abs(p - np.diag(cov)[:4]).max())
            worst = max(worst, np.abs(q - np.diag(cov[:4, 4:])).max())
            worst = max(worst, np.abs(r_ - np.diag(cov)[4:]).max())
    assert worst < 1e-8


def best_total(gain: np.ndarray) -> float:
    """Exhaustive best one-to-one total of a non-negative gain matrix (bitmask search)."""
    if gain.shape[0] > gain.shape[1]:
        gain = gain.T
    best = {0: 0.0}
    for row in gain.tolist():
        step = dict(best)  # leaving the row unmatched
        for mask, total in best.items():
            for col, value in enumerate(row):
                if not mask >> col & 1:
                    key = mask | 1 << col
                    step[key] = max(step.get(key, 0.0), total + value)
        best = step
    return max(best.values())


def check_match(sim, threshold, expected):
    r, c = match(sim, threshold)
    assert len(set(r.tolist())) == len(r)
    assert len(set(c.tolist())) == len(c)
    assert (sim[r, c] > threshold).all()
    assert (sim[r, c] - threshold).sum() == pytest.approx(expected, abs=1e-9)


def random_sim(rng, n, m, density):
    return rng.random((n, m)) * (rng.random((n, m)) < density)


def test_matching_equals_brute_force_on_small_cases():
    rng = np.random.default_rng(1)
    for _ in range(600):
        n, m = rng.integers(1, 7, 2)
        sim = random_sim(rng, n, m, rng.choice([0.2, 0.5, 1.0]))
        threshold = rng.choice([0.1, 0.3, 0.5])
        check_match(sim, threshold, best_total(np.maximum(sim - threshold, 0)))


@pytest.mark.parametrize("shape", [(12, 14), (14, 12)])
def test_matching_is_optimal_on_a_large_dense_group(shape):
    sim = random_sim(np.random.default_rng(2), *shape, 0.8)
    check_match(sim, 0.2, best_total(np.maximum(sim - 0.2, 0)))


def test_matching_is_optimal_across_many_shuffled_groups():
    rng = np.random.default_rng(3)
    blocks = [random_sim(rng, *rng.integers(1, 6, 2), 0.7) for _ in range(40)]
    sim = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)))
    i = j = 0
    for b in blocks:
        sim[i : i + b.shape[0], j : j + b.shape[1]] = b
        i, j = i + b.shape[0], j + b.shape[1]
    sim = sim[rng.permutation(i)][:, rng.permutation(j)]
    check_match(sim, 0.25, sum(best_total(np.maximum(b - 0.25, 0)) for b in blocks))


# --- track life cycle -----------------------------------------------------


@pytest.mark.parametrize("kind", ["bytetrack", "cbiou"])
def test_crossing_objects_of_different_classes_keep_ids(kind):
    tracker = Tracker(kind)
    for k in range(40):
        boxes = [box(100 + 5 * k, 100), box(300 - 5 * k, 100)]
        assert ids(tracker, boxes, classes=[0, 1]) == [1, 2]


def test_classes_never_match():
    tracker = Tracker()
    assert ids(tracker, [box(0, 0)], classes=[0]) == [1]
    assert ids(tracker, [box(0, 0)], classes=[1]) == []
    assert ids(tracker, [box(0, 0)], classes=[1]) == [2]


@pytest.mark.parametrize("gap, same", [(20, True), (29, True), (30, False), (45, False)])
def test_occlusion_shorter_than_lost_seconds_keeps_the_id(gap, same):
    tracker = Tracker()
    for k in range(10):
        assert ids(tracker, [box(2 * k, 0)]) == [1]
    for _ in range(gap):
        assert ids(tracker, []) == []
    x = 2 * (10 + gap)
    first = ids(tracker, [box(x, 0)])
    second = ids(tracker, [box(x + 2, 0)])
    assert (first, second) == (([1], [1]) if same else ([], [2]))


def test_weak_boxes_keep_a_track_alive_but_never_start_one():
    tracker = Tracker(lost_seconds=0.2)
    assert ids(tracker, [box(0, 0)]) == [1]
    for _ in range(30):
        assert ids(tracker, [box(0, 0), box(300, 0)], [0.2, 0.2]) == [1]
    assert ids(tracker, [box(0, 0)], [0.05]) == []  # at or below low_conf


def test_weak_boxes_only_match_tracks_seen_in_the_previous_update():
    tracker = Tracker()
    ids(tracker, [box(0, 0)])
    ids(tracker, [])
    assert ids(tracker, [box(0, 0)], [0.2]) == []
    assert ids(tracker, [box(0, 0)]) == [1]


def test_new_objects_are_returned_from_their_second_consecutive_sighting():
    tracker = Tracker()
    assert ids(tracker, []) == []
    assert ids(tracker, [box(0, 0)]) == []
    second = ids(tracker, [box(0, 0)])
    assert len(second) == 1
    # One miss deletes an unconfirmed track, so the count starts again.
    assert ids(tracker, [box(0, 0), box(300, 0)]) == second
    assert ids(tracker, [box(0, 0)]) == second
    assert ids(tracker, [box(0, 0), box(300, 0)]) == second
    assert len(ids(tracker, [box(0, 0), box(300, 0)])) == 2


def test_new_track_conf():
    tracker = Tracker(conf=0.4)
    assert tracker.new_track_conf == pytest.approx(0.5)
    assert ids(tracker, [box(0, 0), box(300, 0)], [0.45, 0.5]) == [1]  # equal counts
    assert Tracker(conf=0.95).new_track_conf == 1.0
    exact = Tracker(conf=0.6, new_track_conf=0.7)  # 0.7 rounds down in float32
    assert ids(exact, [box(0, 0)], [0.7]) == [1]


def test_cbiou_keeps_a_fast_object_that_bytetrack_loses():
    def run(kind):
        tracker = Tracker(kind)
        return [ids(tracker, [box(35 * k, 0)]) for k in range(15)]

    assert run("cbiou") == [[1]] * 15
    assert run("bytetrack")[1:] == [[]] * 14


def test_missed_track_keeps_its_size():
    engine = Engine(high=0.5, low=0.1, new=0.5, max_age=100.0)
    for k in range(6):
        engine.update(np.array([box(0, 0, 40 + 3 * k, 80)]), [0.9], [0])
    assert engine.velocity[0, 2] > 0
    engine.update(np.zeros((0, 4)), [], [])
    width = engine.state[0, 2]
    for _ in range(5):
        engine.update(np.zeros((0, 4)), [], [])
    assert engine.state[0, 2] == width


# --- time -----------------------------------------------------------------


def test_skipped_frames_with_timestamps_match_the_same_real_motion():
    timed, slow = Tracker(), Tracker(fps=10)
    for k in range(0, 30, 3):
        assert ids(timed, [box(4 * k, 0)], timestamp=1.7e9 + k / 30) == [1]
        assert ids(slow, [box(4 * k, 0)]) == [1]
    np.testing.assert_allclose(timed._engine.state, slow._engine.state, atol=1e-3)
    np.testing.assert_allclose(timed._engine.velocity, slow._engine.velocity, atol=1e-3)
    assert timed._engine.velocity[0, 0] == pytest.approx(4.0, abs=0.2)  # px per 1/30 s


def test_timestamps_carry_a_track_over_dropped_frames():
    def run(timed):
        tracker = Tracker()
        for k in [*range(15), 30]:
            out = ids(tracker, [box(6 * k, 0)], timestamp=k / 30 if timed else None)
        return out

    assert run(True) == [1]
    assert run(False) == []


def test_long_gap_warns_once_and_drops_every_track():
    tracker = Tracker()
    assert ids(tracker, [box(0, 0)], timestamp=0.0) == [1]
    with pytest.warns(UserWarning, match="lost_seconds"):
        assert ids(tracker, [box(0, 0)], timestamp=5.0) == []  # same place, not revived
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ids(tracker, [box(0, 0)], timestamp=10.0) == []
        tracker.reset()
        ids(tracker, [], timestamp=0.0)
        ids(tracker, [], timestamp=9.0)


def test_low_fps_warns_and_exact_lost_seconds_does_not():
    slow = Tracker(fps=0.5)
    ids(slow, [box(0, 0)])
    with pytest.warns(UserWarning, match="frame rate"):
        ids(slow, [box(0, 0)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tracker = Tracker()
        ids(tracker, [box(0, 0)], timestamp=0.1)
        assert ids(tracker, [box(0, 0)], timestamp=1.1) == [1]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.0, 0.5, True, "2"])
def test_bad_timestamps(bad):
    tracker = Tracker()
    ids(tracker, [box(0, 0)], timestamp=1.0)
    with pytest.raises(ValueError, match="timestamp"):
        ids(tracker, [box(0, 0)], timestamp=bad)
    assert ids(tracker, [box(0, 0)], timestamp=1.1) == [1]  # state untouched


def test_timestamp_styles_cannot_be_mixed():
    for first, second in ((None, 1.0), (1.0, None)):
        tracker = Tracker()
        ids(tracker, [], timestamp=first)
        with pytest.raises(ValueError, match="timestamp"):
            ids(tracker, [], timestamp=second)
        tracker.reset()
        ids(tracker, [], timestamp=second)


# --- arguments, input and output ------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conf": float("nan")},
        {"conf": True},
        {"conf": "0.4"},
        {"conf": 1.1},
        {"conf": 0.05},
        {"low_conf": -0.1},
        {"low_conf": 0.5},
        {"new_track_conf": 0.3},
        {"new_track_conf": 1.5},
        {"lost_seconds": 0},
        {"lost_seconds": float("inf")},
        {"lost_seconds": False},
        {"fps": 0},
        {"fps": -30},
        {"fps": float("nan")},
    ],
)
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        Tracker(**kwargs)


def test_unknown_kind_lists_the_valid_names():
    with pytest.raises(ValueError, match="'bytetrack', 'cbiou', 'botsort'"):
        Tracker("sort")


def test_invalid_boxes_are_ignored():
    bad = [
        [np.nan, 0, 10, 10],
        [0, 0, np.inf, 10],
        [5, 0, 5, 10],
        [0, 10, 10, 10],
        [20, 0, 10, 10],
    ]
    tracker = Tracker()
    for _ in range(3):
        out = tracker.update(dets([*bad, box(100, 100), box(300, 0)], [0.9] * 6 + [np.nan]))
        assert out.track_ids.tolist() == [1]
        assert out.xyxy.tolist() == [box(100, 100)]
    assert np.isfinite(tracker._engine.state).all()
    assert len(tracker._engine.ids) == 1


def test_output_is_a_subset_with_original_boxes_and_input_is_untouched():
    rng = np.random.default_rng(4)
    tracker = Tracker()
    for k in range(5):
        boxes = [box(200 * i + 3 * k + rng.normal(), rng.normal()) for i in range(3)]
        given = Detections(
            boxes + [box(900, 0)],
            [0.9, 0.05, 0.8, 0.45],
            [2, 2, 2, 2],
            ["a", "b", "c"],
            disagreement=[0.1, 0.2, 0.3, 0.4],
        )
        before = (given.xyxy.copy(), given.scores.copy(), given.class_ids.copy())
        out = tracker.update(given)
        for was, now in zip(before, (given.xyxy, given.scores, given.class_ids)):
            np.testing.assert_array_equal(was, now)
        assert getattr(given, "track_ids", None) is None
        np.testing.assert_array_equal(out.xyxy, given.xyxy[[0, 2]])
        np.testing.assert_array_equal(out.disagreement, given.disagreement[[0, 2]])
        assert out.class_names == ["a", "b", "c"]
        assert out.track_ids.dtype == np.int64
        assert out.track_ids.tolist() == [1, 2]


def test_empty_frames_and_reset():
    tracker = Tracker()
    for _ in range(100):
        out = tracker.update(Detections.empty())
        assert len(out) == 0 and out.track_ids.dtype == np.int64
    assert ids(tracker, [box(0, 0)]) == []
    assert ids(tracker, [box(0, 0)]) == [1]
    tracker.update(dets([box(0, 0)])[np.zeros(1, bool)])
    tracker.reset()
    assert ids(tracker, [box(0, 0)]) == [1]


# --- camera motion --------------------------------------------------------

SHIFT = (60, 24)


def texture() -> np.ndarray:
    import cv2

    noise = np.random.default_rng(5).integers(0, 256, (75, 100, 3), np.uint8)
    return cv2.resize(noise, (800, 600), interpolation=cv2.INTER_CUBIC)


def view(canvas, dx=0, dy=0):
    """A 640x480 view; moving it by (dx, dy) moves the content by (-dx, -dy)."""
    return canvas[20 + dy : 500 + dy, 20 + dx : 660 + dx]


@pytest.mark.parametrize(
    "convert",
    [
        lambda im: im,
        lambda im: im[..., 1],
        lambda im: im[..., 1:2],
        lambda im: np.dstack((im, im[..., 0])),
        lambda im: im.astype(np.uint16) * 257,
        lambda im: im.astype(np.uint16) * 16,  # 12-bit data
        lambda im: im.astype(np.float32) / 255,
        lambda im: im.astype(np.float64),
        lambda im: im.astype(np.float16) / 255,
        lambda im: im[:, ::-1][:, ::-1],
    ],
    ids=["bgr", "gray", "gray1", "bgra", "u16", "u12", "f01", "f255", "f16", "view"],
)
def test_camera_motion_recovers_a_known_shift(convert):
    canvas = texture()
    camera = CameraMotion()
    assert camera(convert(view(canvas))) is None
    warp = camera(convert(view(canvas, *SHIFT)))
    np.testing.assert_allclose(warp[:, 2], [-SHIFT[0], -SHIFT[1]], atol=1.0)
    np.testing.assert_allclose(warp[:, :2], np.eye(2), atol=0.01)


def test_camera_motion_gives_no_estimate_when_it_cannot():
    canvas = texture()
    camera = CameraMotion()
    camera(view(canvas))
    assert camera(canvas) is None  # size changed
    blank = np.zeros((480, 640), np.uint8)
    camera(blank)
    assert camera(blank) is None
    tiny = np.zeros((1, 2000), np.uint8)
    camera(tiny)
    assert camera(tiny) is None


def test_botsort_keeps_ids_through_a_camera_jump():
    canvas = texture()
    world = [box(150, 150, 30, 60), box(320, 200, 30, 60), box(480, 250, 30, 60)]

    def run(kind):
        tracker = Tracker(kind)
        out = []
        for dx, dy in [(0, 0), (0, 0), (0, 0), SHIFT, SHIFT]:
            boxes = np.array(world) - [dx, dy, dx, dy]
            out.append(ids(tracker, boxes, image=view(canvas, dx, dy)))
        return out

    assert run("botsort") == [[1, 2, 3]] * 5
    assert run("bytetrack")[3] == []


@pytest.mark.parametrize(
    "image",
    [None, np.zeros(10, np.uint8), np.zeros((8, 8, 2), np.uint8), np.zeros((0, 8), np.uint8),
     np.zeros((8, 8), np.int32)],
)
def test_botsort_needs_a_usable_image(image):
    tracker = Tracker("botsort")
    with pytest.raises(ValueError, match="image"):
        tracker.update(Detections.empty(), image=image)
    tracker.update(Detections.empty(), timestamp=1.0, image=np.zeros((8, 8), np.uint8))


# --- footprint ------------------------------------------------------------


def test_no_torch_or_scipy_and_cv2_only_for_camera_motion():
    code = (
        "import sys, numpy as np\n"
        "from odii.detections import Detections\n"
        "from odii.tracking import Tracker\n"
        "d = Detections([[0, 0, 9, 9], [20, 0, 29, 9]], [0.9, 0.9], [0, 0])\n"
        "for kind in ('bytetrack', 'cbiou'):\n"
        "    t = Tracker(kind); t.update(d); t.update(d)\n"
        "assert 'cv2' not in sys.modules\n"
        "Tracker('botsort').update(d, image=np.zeros((32, 32, 3), np.uint8))\n"
        "assert not {'torch', 'scipy'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_update_is_fast_with_50_objects():
    rng = np.random.default_rng(6)
    start = rng.uniform(0, 1500, (50, 2))
    speed = rng.uniform(-4, 4, (50, 2))
    frames = []
    for k in range(100):
        xy = start + speed * k + rng.normal(0, 1, (50, 2))
        frames.append(dets(np.c_[xy, xy + [40, 80]], rng.uniform(0.2, 1.0, 50)))
    tracker = Tracker("cbiou")
    times = []
    for frame in frames:
        t0 = time.perf_counter()
        tracker.update(frame)
        times.append(time.perf_counter() - t0)
    assert len(tracker._engine.ids) >= 40
    assert np.median(times) < 0.010


# --- class groups -----------------------------------------------------------

VEHICLES = ["person", "car", "truck", "bus", "horse", "cow"]


def named(boxes, classes, names=VEHICLES, scores=None) -> Detections:
    found = dets(boxes, scores, classes)
    found.class_names = list(names)
    return found


def flicker(tracker, classes):
    """One vehicle moving right, labelled ``classes`` frame by frame."""
    out = [tracker.update(named([box(4 * i, 0)], [c])) for i, c in enumerate(classes)]
    return [o.track_ids.tolist() for o in out], [o.labels() for o in out]


@pytest.mark.parametrize("kind", ["bytetrack", "cbiou", "botsort"])
@pytest.mark.parametrize("groups", [[["car", "truck"]], [[1, 2]], [["car", 2]],
                                    [(np.int64(1), "truck")], [{"car", "truck"}], "all"])
def test_class_group_keeps_one_id_and_each_frames_label(kind, groups):
    kwargs = {"image": np.zeros((100, 200, 3), np.uint8)} if kind == "botsort" else {}
    tracker = Tracker(kind, class_groups=groups)
    for i, c in enumerate([1, 1, 2, 1, 2, 2, 1]):
        out = tracker.update(named([box(4 * i, 0)], [c]), **kwargs)
        assert out.track_ids.tolist() == [1]
        assert out.class_ids.tolist() == [c]
        assert out.labels() == [VEHICLES[c]]


def test_without_a_group_a_flicker_changes_the_id():
    found, _ = flicker(Tracker(), [1, 1, 2, 2, 1, 1])
    assert found[:2] == [[1], [1]] and found[3] == [2]


@pytest.mark.parametrize("other", [0, 4, 6, 1000])  # ungrouped, another group, unnamed
def test_classes_outside_a_group_never_match(other):
    tracker = Tracker(class_groups=[["car", "truck"], ["horse", "cow"]])
    found, _ = flicker(tracker, [1, 2, other, other])
    assert found[:3] == [[1], [1], []] and found[3] == [2]


def test_groups_do_not_match_each_other():
    tracker = Tracker(class_groups=[["car"], ["truck"]])
    found, _ = flicker(tracker, [1, 1, 2, 2])
    assert found[3] == [2]


@pytest.mark.parametrize("kind", ["bytetrack", "cbiou"])
def test_person_and_vehicle_never_swap(kind):
    tracker = Tracker(kind, class_groups=[["car", "truck"]])
    for i in range(12):  # they cross each other, and the vehicle's label flickers
        out = tracker.update(named([box(5 * i, 0), box(55 - 5 * i, 2)], [1 + i % 2, 0]))
        assert out.track_ids.tolist() == [1, 2]
        assert out.labels()[1] == "person"


@pytest.mark.parametrize("kind", ["bytetrack", "cbiou", "botsort"])
def test_none_matches_the_default_on_random_data(kind):
    rng = np.random.default_rng(3)
    start = rng.uniform(0, 300, (15, 2))
    speed = rng.uniform(-5, 5, (15, 2))
    plain, none = Tracker(kind), Tracker(kind, class_groups=None)
    unused = Tracker(kind, class_groups=[[50, 51]])  # a group no box is in
    for i in range(30):
        xy = start + speed * i + rng.normal(0, 2, (15, 2))
        boxes = np.concatenate((xy, xy + 40), 1)[rng.random(15) < 0.85]
        frame = dets(boxes, rng.random(len(boxes)), rng.integers(0, 3, len(boxes)))
        kwargs = {"image": np.zeros((64, 64, 3), np.uint8)} if kind == "botsort" else {}
        expected = plain.update(frame, **kwargs)
        for other in (none, unused):
            out = other.update(frame, **kwargs)
            np.testing.assert_array_equal(out.track_ids, expected.track_ids)
            np.testing.assert_array_equal(out.xyxy, expected.xyxy)
            np.testing.assert_array_equal(out.class_ids, expected.class_ids)


@pytest.mark.parametrize("groups, message", [
    ("car", "list of class groups"),
    (b"all", "list of class groups"),
    (3, "list of class groups"),
    ({"car": "truck"}, "list of class groups"),
    (["car", "truck"], "wrap your list in another list"),
    ([1, 2], "wrap your list in another list"),
    ([[]], "empty group"),
    ([["car"], []], "empty group"),
    ([[True, "car"]], "name or an integer id"),
    ([[1.0]], "name or an integer id"),
    ([[None]], "name or an integer id"),
    ([[["car"]]], "name or an integer id"),
    ([None], "must be a list"),
    ([["car"], ["car", "bus"]], "'car' is in two class groups"),
    ([[1], [1]], "1 is in two class groups"),
])
def test_bad_class_groups(groups, message):
    with pytest.raises(ValueError, match=message):
        Tracker(class_groups=groups)


def test_repeats_within_a_group_are_fine():
    found, _ = flicker(Tracker(class_groups=[["car", "car", 1, "truck"]]), [1, 2, 1])
    assert found == [[1]] * 3


@pytest.mark.parametrize("groups, message", [
    ([["car", "lorry"]], r"Unknown class 'lorry'. Known classes: \['person', 'car'"),
    ([["car"], [1, "bus"]], "Class id 1 .'car'. is in two class groups"),
])
def test_names_are_checked_at_update(groups, message):
    tracker = Tracker(class_groups=groups)
    for _ in range(2):  # not cached as resolved
        with pytest.raises(ValueError, match=message):
            tracker.update(named([box(0, 0)], [1]), timestamp=1.0)
    assert tracker.update(Detections.empty(), timestamp=1.0).track_ids.tolist() == []


def test_empty_class_names_neither_raise_nor_stick():
    tracker = Tracker(class_groups=[["car", "truck"]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tracker.update(Detections.empty())
    found, _ = flicker(tracker, [1, 2, 1])
    assert found[1:] == [[1], [1]]
    tracker.update(Detections.empty())
    assert tracker.update(named([box(12, 0)], [2])).track_ids.tolist() == [1]


def test_named_groups_without_class_names_warn_once():
    tracker = Tracker(class_groups=[["car", "truck"], [4, 5]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for i, c in enumerate([4, 5, 4]):
            assert tracker.update(dets([box(4 * i, 0)], classes=[c])).track_ids.tolist() == [1]
    assert [str(w.message).startswith("class_groups names classes") for w in caught] == [True]


def test_changed_class_names_are_resolved_again():
    tracker = Tracker(class_groups=[["car", "truck"]])
    names = ["car", "truck", "cat"]
    assert tracker.update(named([box(0, 0)], [0], names)).track_ids.tolist() == [1]
    assert tracker.update(named([box(2, 0)], [1], names)).track_ids.tolist() == [1]
    names = ["cat", "car", "truck"]
    tracker.reset()
    for i, c in enumerate([1, 2, 1]):
        assert tracker.update(named([box(4 * i, 0)], [c], names)).track_ids.tolist() == [1]
    with pytest.raises(ValueError, match="Unknown class 'car'"):
        tracker.update(named([box(12, 0)], [0], ["cat"]))


def test_reset_keeps_class_groups():
    tracker = Tracker(class_groups=[["car", "truck"]])
    for _ in range(2):
        assert flicker(tracker, [1, 2, 1])[0] == [[1]] * 3
        tracker.reset()
