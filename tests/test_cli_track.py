"""`odii track`."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_track_run import FRAMES, H, W, color_pipeline, find_boxes, scene, write_video

import odii
from odii import cli
from odii.detections import Detections
from odii.io.stream import FrameResult


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    """`odii track color ...` gets the colour-finding pipeline."""
    monkeypatch.setattr(cli, "_load", lambda name, **kw: color_pipeline())


@pytest.fixture
def video(tmp_path) -> str:
    return write_video(tmp_path / "scene.mp4", [scene(i) for i in range(FRAMES)], fps=10.0)


def read_video(path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    fps, frames = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines()]


def ids(record: dict) -> dict[str, int]:
    return dict(zip(record["class_names"], record["track_ids"]))


@pytest.mark.parametrize("kind", ["bytetrack", "cbiou", "botsort"])
def test_save_and_json(video, tmp_path, capsys, kind):
    out, log = tmp_path / "new" / "out.mp4", tmp_path / "other" / "out.jsonl"

    code = cli.main(["track", "color", video, "--tracker", kind,
                     "--save", str(out), "--json", str(log)])

    assert code == 0
    frames, fps = read_video(out)
    assert len(frames) == FRAMES and frames[0].shape == (H, W, 3)
    assert fps == pytest.approx(10.0)
    # something was drawn on top of the input
    assert np.abs(frames[0].astype(int) - scene(0)).max() > 100

    records = lines(log.read_text())
    assert [r["index"] for r in records] == list(range(FRAMES))
    assert [r["timestamp"] for r in records] == pytest.approx(
        [i / 10 for i in range(FRAMES)], abs=1e-3)
    assert [ids(r) for r in records] == [{"red": 1, "green": 2}] * 5 + [
        {"red": 1, "green": 2, "blue": 3}] * (FRAMES - 5)
    assert records[0]["source"] == video and len(records[0]["boxes"]) == 2

    summary = capsys.readouterr().out
    assert f"frames: {FRAMES}" in summary
    assert "tracks: 3 (blue 1, green 1, red 1)" in summary
    assert "median detector time:" in summary


def test_json_to_stdout_keeps_stdout_pure(video, monkeypatch, capsys):
    def noisy(image):
        print("chatter from the detector")
        return find_boxes(image)

    monkeypatch.setattr(cli, "_load", lambda name, **kw: color_pipeline(noisy))

    assert cli.main(["track", "color", video, "--json", "-"]) == 0

    out, err = capsys.readouterr()
    assert [r["index"] for r in lines(out)] == list(range(FRAMES))
    assert "chatter" in err and f"frames: {FRAMES}" in err


def test_classes_and_max_frames(video, tmp_path, capsys):
    log = tmp_path / "out.jsonl"

    assert cli.main(["track", "color", video, "--classes", "green, blue",
                     "--max-frames", "8", "--json", str(log)]) == 0

    records = lines(log.read_text())
    assert len(records) == 8
    assert ids(records[0]) == {"green": 1}
    assert ids(records[-1]) == {"green": 1, "blue": 2}
    assert "tracks: 2 (blue 1, green 1)" in capsys.readouterr().out


def test_folder_source_resizes_to_the_first_frame(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "0.png"), scene(0))
    cv2.imwrite(str(images / "1.png"), cv2.resize(scene(1), (W * 2, H * 2)))
    cv2.imwrite(str(images / "2.png"), scene(2))
    out, log = tmp_path / "out.mp4", tmp_path / "out.jsonl"

    for source in (str(images), str(images / "*.png")):
        assert cli.main(["track", "color", source, "--fps", "5",
                         "--save", str(out), "--json", str(log)]) == 0
        frames, fps = read_video(out)
        assert [f.shape for f in frames] == [(H, W, 3)] * 3
        assert fps == pytest.approx(5.0)
        assert [r["timestamp"] for r in lines(log.read_text())] == [None] * 3


def test_camera_index_becomes_an_int(monkeypatch, capsys):
    seen = {}

    def fake_track(detector, source, **kwargs):
        seen["source"] = source
        return iter(())

    monkeypatch.setattr(odii, "track", fake_track, raising=False)

    assert cli.main(["track", "color", "0"]) == 2  # a camera that gives nothing
    assert seen["source"] == 0
    assert "No frames" in capsys.readouterr().err


@pytest.mark.parametrize("source, expected", [("video", 130), ("0", 0)])
def test_ctrl_c_closes_files_and_prints_the_summary(
    video, tmp_path, monkeypatch, capsys, source, expected
):
    from odii.tracking.run import track

    def interrupted(detector, src, **kwargs):
        kwargs.pop("drop_frames")  # read every frame of the stand-in video

        def frames():
            for frame in track(detector, video, **kwargs):
                if frame.index == 6:
                    raise KeyboardInterrupt
                yield frame

        return frames()

    monkeypatch.setattr(odii, "track", interrupted, raising=False)
    out, log = tmp_path / "out.mp4", tmp_path / "out.jsonl"

    code = cli.main(["track", "color", video if source == "video" else source,
                     "--save", str(out), "--json", str(log), "--fps", "10"])

    assert code == expected
    if source == "video":
        assert len(read_video(out)[0]) == 6
    assert len(lines(log.read_text())) == 6
    assert "frames: 6" in capsys.readouterr().out


@pytest.mark.parametrize("extra, message", [
    (["--conf", "3"], "conf"),
    (["--lost-seconds", "0"], "lost_seconds"),
    (["--fps", "-1"], "fps"),
    (["--batch-size", "0"], "batch_size"),
    (["--max-frames", "-1"], "max_frames"),
    (["--classes", "cat"], "Known classes: red, green, blue"),
    (["--classes", ","], "Known classes"),
    (["--save", "out.gif"], "--save needs"),
    (["--class-group", "red,pink"], "Unknown class 'pink'. Known classes"),
    (["--class-group", "all", "--class-group", "red"], "Unknown class 'all'"),
    (["--class-group", ","], "empty group"),
    (["--class-group", "red", "--class-group", "red,blue"], "two class groups"),
])
def test_bad_arguments(video, tmp_path, monkeypatch, capsys, extra, message):
    monkeypatch.chdir(tmp_path)

    assert cli.main(["track", "color", video, "--json", "out.jsonl", *extra]) == 2

    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err
    assert not (tmp_path / "out.jsonl").exists()


def test_missing_source_and_bad_model(tmp_path, monkeypatch, capsys):
    assert cli.main(["track", "color", str(tmp_path / "no.mp4")]) == 2
    assert "Source not found" in capsys.readouterr().err

    monkeypatch.undo()  # the real loader
    (tmp_path / "a.mp4").write_bytes(b"")
    assert cli.main(["track", "nope", str(tmp_path / "a.mp4"), "--weights", "x"]) == 2
    assert "Unknown model" in capsys.readouterr().err


def test_unreadable_source_keeps_old_outputs(tmp_path, capsys):
    bad, log = tmp_path / "bad.mp4", tmp_path / "out.jsonl"
    bad.write_bytes(b"not a video")
    log.write_text("keep\n")

    assert cli.main(["track", "color", str(bad), "--json", str(log)]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert log.read_text() == "keep\n"


@pytest.mark.parametrize("flag", ["--save", "--json"])
def test_never_writes_over_the_input(video, capsys, flag):
    before = Path(video).read_bytes()

    assert cli.main(["track", "color", video, flag, video]) == 2

    assert "Refusing to write over" in capsys.readouterr().err
    assert Path(video).read_bytes() == before


def test_save_and_json_must_differ(video, tmp_path, capsys):
    out = str(tmp_path / "out.mp4")
    assert cli.main(["track", "color", video, "--save", out, "--json", out]) == 2
    assert "different files" in capsys.readouterr().err


def test_unopenable_writer(video, tmp_path, capsys):
    (tmp_path / "out.mp4").mkdir()
    assert cli.main(["track", "color", video, "--save", str(tmp_path / "out.mp4")]) == 2
    assert "video writer" in capsys.readouterr().err


LEVELS = (20, 80, 140, 200, 250)  # grey frames, so the saved video shows which one it holds


def timed_frames(monkeypatch, timestamps) -> dict:
    """Replace ``odii.track`` with grey frames at ``timestamps``; returns what it was given."""
    seen: dict = {}

    def fake_track(detector, source, **kwargs):
        seen.update(kwargs, source=source)
        for i, timestamp in enumerate(timestamps):
            image = np.full((H, W, 3), LEVELS[i], np.uint8)
            found = Detections.empty(["red"])
            found.track_ids = np.zeros(0, np.int64)
            yield FrameResult(i, str(source), image, found, 1.0, timestamp=timestamp)

    monkeypatch.setattr(odii, "track", fake_track, raising=False)
    return seen


def levels_in(path) -> list[int]:
    return [min(LEVELS, key=lambda v: abs(v - frame.mean())) for frame in read_video(path)[0]]


@pytest.mark.parametrize("source, extra, dropping", [
    ("0", [], True),
    ("rtsp://cam/1", [], True),
    ("RTSP://cam/1", [], True),
    ("http://cam/live", [], False),
    ("http://cam/live", ["--drop-frames"], True),
    ("video", [], False),
])
def test_which_sources_drop_frames(video, monkeypatch, source, extra, dropping):
    seen = timed_frames(monkeypatch, [0.0])

    assert cli.main(["track", "color", video if source == "video" else source, *extra]) == 0

    assert seen["drop_frames"] is dropping


@pytest.mark.parametrize("timestamps, expected", [
    # gaps are filled with the frame before, so the new one is not early
    ([100.0, 100.1, 100.4, 100.5], [0, 1, 1, 1, 2, 3]),
    # faster than the 10 fps video: frames 1, 2 and 4 have no slot of their own
    ([0.0, 0.02, 0.04, 0.1, 0.12, 0.2], [0, 3, 5]),
    # a gap after a skipped frame shows the newest earlier frame
    ([0.0, 0.02, 0.3], [0, 1, 1, 2]),
    # a 60 s gap is capped at 5 s of repeats, and later frames don't catch up
    ([0.0, 60.0, 60.1, 60.3], [0] * 51 + [1, 2, 2, 3]),
])
def test_dropped_frames_are_saved_at_real_speed(tmp_path, monkeypatch, timestamps, expected):
    levels = (20, 60, 100, 140, 180, 220)
    monkeypatch.setitem(globals(), "LEVELS", levels)
    timed_frames(monkeypatch, timestamps)
    out, log = tmp_path / "out.mp4", tmp_path / "out.jsonl"

    assert cli.main(["track", "color", "0", "--fps", "10",
                     "--save", str(out), "--json", str(log)]) == 0

    assert levels_in(out) == [levels[i] for i in expected]
    assert len(lines(log.read_text())) == len(timestamps)  # JSON is one line per frame


def test_without_dropping_each_frame_is_written_once(video, tmp_path, monkeypatch):
    timed_frames(monkeypatch, [0.0, 0.01, 3.0])
    monkeypatch.setattr(cli, "_source_fps", lambda source: 10.0)
    out = tmp_path / "out.mp4"

    assert cli.main(["track", "color", video, "--save", str(out)]) == 0

    assert levels_in(out) == list(LEVELS[:3])


@pytest.mark.parametrize("source", ["0", "rtsp://cam/1"])
def test_camera_is_opened_once(tmp_path, monkeypatch, capsys, source):
    opened = []

    class Camera:
        def __init__(self, target):
            opened.append(target)

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.02)
            return True, scene(0)

        def get(self, prop):
            return 0.0

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    out = tmp_path / "out.mp4"

    assert cli.main(["track", "color", source, "--max-frames", "5", "--save", str(out)]) == 0

    assert opened == [0 if source == "0" else source]
    monkeypatch.undo()
    assert read_video(out)[1] == pytest.approx(30.0)


@pytest.mark.parametrize("source, extra, message", [
    ("0", [], "cameras and rtsp always drop frames"),
    ("rtsp://cam/1", [], "cameras and rtsp always drop frames"),
    ("http://cam/live", ["--drop-frames"], "--drop-frames is on"),
])
def test_batching_cannot_be_combined_with_dropping(capsys, source, extra, message):
    assert cli.main(["track", "color", source, "--batch-size", "2", *extra]) == 2

    err = capsys.readouterr().err
    assert "--batch-size must be 1" in err and message in err


def test_batching_a_file_still_works(video, capsys):
    assert cli.main(["track", "color", video, "--batch-size", "4"]) == 0
    assert f"frames: {FRAMES}" in capsys.readouterr().out


def test_interrupt_while_flushing_json_keeps_the_summary_in_step(
    video, tmp_path, monkeypatch, capsys
):
    class Pipe(io.StringIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            if self.flushes == 3:
                raise KeyboardInterrupt

    pipe = Pipe()
    monkeypatch.setattr(sys, "stdout", pipe)
    out = tmp_path / "out.mp4"

    assert cli.main(["track", "color", video, "--json", "-", "--save", str(out)]) == 130

    assert len(lines(pipe.getvalue())) == len(read_video(out)[0]) == 3
    assert "frames: 3" in capsys.readouterr().err


@pytest.mark.parametrize("source", ["video", "image", "folder", "glob"])
def test_drop_frames_is_refused_for_local_sources(video, tmp_path, monkeypatch, capsys, source):
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "0.png"), scene(0))
    path = {"video": video, "image": images / "0.png", "folder": images,
            "glob": images / "*.png"}[source]
    loaded = []
    monkeypatch.setattr(cli, "_load", lambda name, **kw: loaded.append(name))

    assert cli.main(["track", "color", str(path), "--drop-frames"]) == 2

    assert "--drop-frames is for live streams" in capsys.readouterr().err
    assert loaded == []


@pytest.mark.parametrize("groups", [["red, green"], ["all"], []])
def test_class_group_summary_counts_each_track_once(video, tmp_path, monkeypatch, capsys, groups):
    calls = []

    def flicker(image):  # the red box is called green in 3 of the 12 frames
        found = find_boxes(image)[:1]
        found.class_ids[:] = int(len(calls) in (2, 3, 7))
        calls.append(1)
        return found

    monkeypatch.setattr(cli, "_load", lambda name, **kw: color_pipeline(flicker))
    log = tmp_path / "out.jsonl"
    extra = [arg for group in groups for arg in ("--class-group", group)]

    assert cli.main(["track", "color", video, "--json", str(log), *extra]) == 0

    records = lines(log.read_text())
    distinct = {i for r in records for i in r["track_ids"]}
    summary = capsys.readouterr().out
    assert f"tracks: {len(distinct)} (" in summary
    if groups:
        assert distinct == {1} and "tracks: 1 (red 1)" in summary
        assert [r["class_names"][0] for r in records].count("green") == 3
    else:
        assert len(distinct) > 1
