import subprocess
import sys

import pytest

pytest.importorskip("torch")

import odii


def test_listed_without_importing_torch():
    code = ("import sys, odii; names=[m['name'] for m in odii.list_models()]; "
            "assert 'yolox-s' in names and 'yolox-x' in names; "
            "sys.exit(int('torch' in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_alias_and_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="github.com/Megvii"):
        odii.load("yolox_s", weights=tmp_path / "missing.pth")
    bad = tmp_path / "w.pt"
    bad.write_text("x")
    with pytest.raises(ValueError, match=r"\.pth"):
        odii.load("yolox-s", weights=bad)


def test_class_names_validated_against_the_file(tmp_path):
    import torch

    w = tmp_path / "w.pth"
    blocks = {f"backbone.backbone.dark3.1.m.{i}.x": torch.zeros(1) for i in range(3)}
    torch.save({"model": {"head.cls_preds.0.weight": torch.zeros(80, 1), **blocks,
                          "backbone.backbone.stem.conv.conv.weight": torch.zeros(32, 1)}}, w)
    with pytest.raises(ValueError, match="num_classes=80"):
        odii.load("yolox-s", weights=w, class_names=["a", "b"])
    torch.save({"model": {}}, w)
    with pytest.raises(ValueError, match="not a YOLOX checkpoint"):
        odii.load("yolox-s", weights=w)


def test_custom_exp_loads_without_sys_path_change(tmp_path):
    exp = tmp_path / "my_exp.py"
    exp.write_text("from yolox.exp import Exp as MyExp\n"
                   "class Exp(MyExp):\n"
                   "    def __init__(self):\n"
                   "        super().__init__()\n"
                   "        self.depth, self.width, self.num_classes = 0.33, 0.25, 3\n")
    from odii.models.yolox import load_exp_file

    before, mods = list(sys.path), set(sys.modules)
    e = load_exp_file(exp)
    assert e.num_classes == 3
    assert sys.path == before
    assert "yolox" not in sys.modules and not any(m.startswith("yolox.") for m in set(sys.modules) - mods)


def test_custom_exp_head_shape_and_warning(tmp_path):
    exp = tmp_path / "my_exp.py"
    exp.write_text("from yolox.exp import Exp as MyExp\n"
                   "class Exp(MyExp):\n"
                   "    def __init__(self):\n"
                   "        super().__init__()\n"
                   "        self.depth, self.width, self.num_classes = 0.33, 0.25, 3\n")
    import torch

    w = tmp_path / "w.pth"
    from odii.models.yolox import load_exp_file

    torch.save({"model": load_exp_file(exp).get_model().state_dict()}, w)
    with pytest.warns(UserWarning, match="class_0"):
        det = odii.load("yolox-s", weights=w, exp=exp, device="cpu")
    assert det.class_names == ["class_0", "class_1", "class_2"] and det.post.num_classes == 3
