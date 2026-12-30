# Changelog

ODII documents notable changes here using the [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/) format and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Release notes are written by humans, not generated solely from raw commit logs, and explicitly name any fixed CVEs and GitHub security advisories.

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added

- `odii.setup()` shows what is installed, and `odii.setup("export")` installs an optional group from Python, without the menu. `!odii setup --export` works in a notebook cell, and `!odii setup` lists the options there instead of opening the menu.
- `examples/00_colab_kaggle.ipynb`, working demos of ODII's main features that run in Colab, Kaggle, and Jupyter without a clone.
- `docs/notebooks.md`, covering installs, optional tools, GPU, Kaggle without internet, and troubleshooting in notebooks.
- `odii.__version__`, which the bug report form asks for.

### Fixed

- `odii setup` no longer hangs in a notebook cell.

## [0.2.1] - 2026-12-28

### Changed

- On macOS, ODII now installs OpenCV 4 (`opencv-python>=4.8,<5`). OpenCV 5 has no prebuilt package below macOS 15. Other systems keep any OpenCV from 4.8 up. OpenCV 5 finds the same objects in ODII's test photos, but boxes can move by a few pixels, most with YOLOv3 and YOLOv4.

### Fixed

- The official `fasterrcnn-r50` weights load again with PyTorch versions that refuse the old checkpoint format in safe mode.
- YOLOX boxes end at the image edge, as other models' boxes do. They could reach a few pixels past it.
- A long comma-separated `--names` list no longer fails with "File name too long".
- `export_yolo_dir` and `export_coco_json` warn when boxes don't fit the given size. The size is `(height, width)`, now documented.
- Clearer errors for: a missing OpenCV system library, `--device cuda` without CUDA, a Hugging Face model that isn't cached while offline, a low `--opset`, a bad `--batch-sizes` list, `--weights` given with a bundle, exporting an ONNX model, legacy `INFERENCE` model names, and `plot_results` without matplotlib.
- `odii bench`, `odii compare`, and Studio report the installed ODII version instead of "not installed".
- Evaluation reports are named after the model instead of "Pipeline".
- `save_predictions` creates the folder it writes to.
- `odii.track` and `stream` warn about an empty folder or a pattern that matches nothing.
- Models registered by add-ons have `family` and `input_size` in `list_models()`, like the built-ins.
- `odii serve` answers a wrong method on a known path with 405.
- Studio: the code snippet's save line runs, long code lines wrap, narrow windows stack the panels, **Load model** says why it's off, loading the same model again keeps one row, and a stopped server is reported as such.
- Example notebook 08 finds its vehicles and animals by position, so it runs whatever track IDs your versions assign.

## [0.2.0] - 2026-12-27

### Added

- Composable `Pipeline` architecture with lazy, torch-free core imports, native batching, shape grouping, warmup, dtype control, and `Detections` export helpers (crops, YOLO, COCO, CSV).
- `odii.legacy` compatibility shim preserving the `0.1.x` call style with per-method thresholds.
- Support for 24 built-in COCO models across 8 families: RF-DETR (`rfdetr-n`, `-s`, `-m`, `-l`), D-FINE (`dfine-n`, `-s`, `-m`, `-l`, `-x`), Faster R-CNN (`fasterrcnn-r50`, `-r50v2`, `-mobilenet`, `-mobilenet-320`), YOLOX (`yolox-s`, `-m`, `-l`, `-x`), YOLOv9 (`yolov9-t`, `-s`, `-m`, `-c`), YOLOv7 (`yolov7`), YOLOv4 (`yolov4`), and YOLOv3 (`yolov3`).
- Trained-model path loading in Python (`odii.load`), the CLI, and ODII Studio for `.pth`, `.pt`, `.weights`, `.onnx`, Hugging Face `transformers` folders, and ONNX export bundles, with `--names`, `--size`, `--config`, and `--exp` options.
- Loading for standalone YOLO-style `.onnx` files without PyTorch.
- ONNX export bundles (`odii export` / `odii.export`) with `model.onnx`, `odii.json`, parity verification (`--verify-image`), CoreML caching on macOS, and optional `--half` FP16 export where supported.
- Zero-dependency stdlib HTTP server (`odii serve`) with `/health`, `/info`, and `/predict`, request tracing (`trace` JSON field and `X-ODII-*` headers), `--log` JSONL request logging, input size and pixel limits, and `onnx_sha256` verification on startup.
- ODII Studio (`odii ui`) local browser application with multi-model CLI startup, inspect/compare/track/bench/catalog tabs, Combine models in Inspect (per-model weights and a separate merge overlap control), local model manager, and reproducible code snippets.
- Preprocessing and postprocessing tools: `ROICrop`, `Windowing`, `CLAHE`, `ComposePre`, 16-bit image loading, `InputQualityGate` (tri-state quality checks and `Detections.uncertain`), per-class confidence thresholds, class/size/zone filters, `soft_nms`, `diou_nms`, and weighted boxes fusion (`wbf`).
- High-level pipelines: `odii.tiled`, `odii.tta`, and `odii.ensemble` (each accepting `merge_iou` to set merge overlap separately from model NMS IoU), `odii.track` / `odii track`, and `stream()` with latest-frame drop mode and RTSP reconnect.
- Evaluation, comparison, and diagnostics: `odii.evaluate` / `odii eval`, `odii compare` with Pascal VOC support, `odii.diff` / `odii diff` with HTML reports and `--assert-no-regression`, `odii.shadow`, and `odii bench`.
- Container images (`odii:serve` and `odii:full`) with `Dockerfile`, `docker/smoke_test.sh`, and the example inspection client `examples/docker/inspect_client.py`.
- Model provenance metadata with load-time cached SHA-256 hashes for local weights.
- Trust and compliance documentation and GitHub templates (`SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `CITATION.cff`, `.github/CODEOWNERS`, issue forms, and pull request template).
- GitHub Actions CI (`ci.yml`), security scanning (`security.yml`), and release workflows (`release.yml`) with action SHA pinning, Dependabot, CodeQL (`python`, `javascript-typescript`, `actions`), OpenSSF Scorecard, `npm audit`, report-only `pip-audit`, Trivy Docker scans, workflow linting (`actionlint`, `zizmor`), a Studio bundle-vs-build check, bundled frontend JavaScript third-party notices, a release tag/version guard, a torch-free wheel smoke test, wheel-content checks for vendored licenses and `NOTICE`, CycloneDX SBOMs, `actions/attest` provenance, and GitHub Releases.
- Nine example notebooks under `examples/` and user guides under `docs/`, including `docs/combining-models.md`.
- Interactive runtime selector (`odii setup`) backed by `rich` and `questionary`, with `--check`, `--print`, `-y`/`--yes`, and extra flags (`--onnx`, `--torch`, `--detr`, `--export`, `--eval`, `--supervision`, `--all`).

### Changed

- Published the PyPI package under the name `pyodii` (the Python import name and CLI command remain `odii`).
- Relicensed ODII from GPL-3.0 to Apache-2.0 (`0.1.x` releases remain under GPL-3.0).
- Moved `torch` and `torchvision` out of base dependencies into the `pyodii[torch]` extra. Added `pyodii[detr]`, `pyodii[onnx]`, `pyodii[export]`, `pyodii[eval]`, `pyodii[supervision]`, and `pyodii[plot]` extras.
- Added the `pyodii[all]` extra and moved `rich` and `questionary` into core dependencies for `odii setup`.
- Replaced vendored Darknet layers for YOLOv3 and YOLOv4 with MIT-licensed LibreYOLO layers under `src/odii/_vendor/darknet/`, and trimmed vendored YOLOX code under `src/odii/_vendor/yolox/`.
- Added Apple Silicon MPS support alongside CPU and untested CUDA paths.

### Removed

- Removed GPL-licensed YOLOv6 code and model definitions.
- Removed tracked `build/` and `egg-info` artifacts and dropped runtime `sys.path` mutations.

### Fixed

- Applied `conf` and `iou` passed to `odii.load` consistently across built-in models, standalone `.onnx` files, and ONNX export bundles, and rejected values outside 0 to 1.

### Security

- Loaded PyTorch checkpoints in safe mode (`weights_only=True`) by default in `odii.weights.load_checkpoint`; passing `trust=True` or `--trust` is now required for checkpoints that need arbitrary unpickling.
- Bound `odii serve` and `odii ui` to `127.0.0.1` by default, validated `Host` headers in ODII Studio (configurable via `ODII_ALLOWED_HOSTS`), and verified `onnx_sha256` against `model.onnx` on `odii serve` startup.

## [0.1.0-legacy] - 2024-08-10

### Added

- Initial legacy release of ODII under the GPL-3.0 license. Remains under GPL-3.0 and is unsupported.

[Unreleased]: https://github.com/GirinChutia/Object-Detection-Inference-Interface/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/GirinChutia/Object-Detection-Inference-Interface/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/GirinChutia/Object-Detection-Inference-Interface/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/GirinChutia/Object-Detection-Inference-Interface/compare/v0.1.0-legacy...v0.2.0
[0.1.0-legacy]: https://github.com/GirinChutia/Object-Detection-Inference-Interface/releases/tag/v0.1.0-legacy
