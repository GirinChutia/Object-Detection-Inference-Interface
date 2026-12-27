"""Checks that license and notice files stay present in the package tree."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "odii"


def test_vendor_license_and_notice_files():
    vendor_dir = PKG / "_vendor"
    subdirs = sorted(
        p for p in vendor_dir.iterdir() if p.is_dir() and p.name != "__pycache__"
    )
    assert subdirs, "expected vendored subdirectories in src/odii/_vendor"

    for subdir in subdirs:
        matches = [p for p in subdir.glob("LICENSE*") if p.is_file() and p.stat().st_size > 0]
        assert matches, f"missing non-empty LICENSE* file in {subdir}"

    darknet_notice = vendor_dir / "darknet" / "NOTICE"
    assert darknet_notice.is_file() and darknet_notice.stat().st_size > 0


def test_static_license_files_present_and_synced():
    static_dir = PKG / "ui" / "static"
    public_dir = ROOT / "frontend" / "public"
    filenames = ("FONTS-LICENSE.txt", "THIRD-PARTY-LICENSES.txt")

    for name in filenames:
        static_file = static_dir / name
        assert static_file.is_file(), f"missing {static_file}"
        assert static_file.stat().st_size > 0, f"empty {static_file}"

        if public_dir.is_dir():
            public_file = public_dir / name
            assert public_file.is_file(), f"missing {public_file}"
            assert static_file.read_bytes() == public_file.read_bytes(), (
                f"{static_file} differs from {public_file}; rebuild frontend/"
            )


def test_third_party_js_licenses_contents():
    text = (PKG / "ui" / "static" / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
    for token in (
        "react",
        "react-dom",
        "scheduler",
        "lucide-react",
        "MIT License",
        "ISC License",
    ):
        assert token in text, f"expected {token!r} in THIRD-PARTY-LICENSES.txt"


def test_root_license_and_notice_files():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text

    notice_text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "THIRD-PARTY-LICENSES.txt" in notice_text
    assert "FONTS-LICENSE.txt" in notice_text
