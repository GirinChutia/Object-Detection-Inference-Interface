import numpy as np

import odii
from odii import Pipeline, registry
from odii.post import YoloNMS
from odii.pre import Letterbox
from odii.stages import ModelStage
from odii.weights import file_sha256


class _NumpyModel(ModelStage):
    is_torch = False
    input_format = "rgb_float01_nchw"
    output_format = "yolo_xywh_obj_cls"

    def __call__(self, x):
        b = x.shape[0]
        out = np.zeros((b, 1, 6), np.float32)
        out[:, 0] = [320, 320, 40, 40, 0.9, 1.0]
        return out


def test_provenance_disabled_by_default_and_cached_sha256_when_enabled(tmp_path, monkeypatch):
    wfile = tmp_path / "dummy.bin"
    wfile.write_bytes(b"odii-test-weights")
    expected_sha = file_sha256(wfile)
    assert len(expected_sha) == 64

    # Default provenance=False leaves meta empty
    p_off = Pipeline(Letterbox(640), _NumpyModel(), YoloNMS(), class_names=["obj"])
    img = np.zeros((100, 100, 3), np.uint8)
    assert "provenance" not in p_off(img).meta

    # Register stub model to test odii.load(..., provenance=True) hashes only ONCE
    hash_calls = []
    orig_sha = odii.weights.file_sha256

    def _counting_sha(p):
        hash_calls.append(str(p))
        return orig_sha(p)

    monkeypatch.setattr("odii.weights.file_sha256", _counting_sha)

    def _factory(weights=None, device="auto", class_names=None, **kw):
        return Pipeline(Letterbox(640), _NumpyModel(), YoloNMS(), class_names=["obj"])

    odii.register("_test_prov_model", _factory)
    try:
        det = odii.load("_test_prov_model", weights=wfile, provenance=True)
        d1 = det(img)
        d2 = det(img)
        assert len(hash_calls) == 1  # hashed once at load(), never per-image!
        prov = d1.meta["provenance"]
        assert prov["model"] == "_test_prov_model"
        assert prov["weights_sha256"] == expected_sha
        assert prov["runtime"] == "custom"
        assert prov["latency_ms"] >= 0.0
        assert d2.meta["provenance"]["weights_sha256"] == expected_sha
    finally:
        registry._REGISTRY.pop("_test_prov_model", None)


def test_file_sha256_streaming_chunks(tmp_path):
    data = b"abcdef0123456789" * 100
    wfile = tmp_path / "weights.bin"
    wfile.write_bytes(data)

    import hashlib

    expected = hashlib.sha256(data).hexdigest()
    assert file_sha256(wfile, chunk_size=64) == expected
    assert file_sha256(str(wfile)) == expected


def test_provenance_batch_and_rejected_frame():
    from odii.pre.quality import InputQualityGate

    pipe = Pipeline(
        Letterbox(640),
        _NumpyModel(),
        YoloNMS(),
        class_names=["obj"],
        quality_gate=InputQualityGate(max_dark_ratio=0.9, action="reject"),
        provenance=True,
        model_name="batch_stub",
        weights_sha256="abc123",
    )
    blank = np.zeros((100, 100, 3), np.uint8)
    valid = np.full((100, 100, 3), 128, np.uint8)

    # Single rejected frame
    d_rej = pipe(blank)
    assert len(d_rej) == 0
    assert d_rej.meta["provenance"]["model"] == "batch_stub"
    assert d_rej.meta["provenance"]["weights_sha256"] == "abc123"
    assert d_rej.meta["provenance"]["input_size"] is None
    assert d_rej.meta["provenance"]["latency_ms"] >= 0.0

    # Batch with mixed rejected and valid frames
    dets = pipe([blank, valid, valid])
    assert len(dets) == 3
    for d in dets:
        prov = d.meta["provenance"]
        assert prov["model"] == "batch_stub"
        assert prov["weights_sha256"] == "abc123"
        assert prov["runtime"] == "custom"
        assert prov["latency_ms"] >= 0.0
    assert dets[0].meta["provenance"]["input_size"] is None
    assert dets[1].meta["provenance"]["input_size"] == [640, 640]
