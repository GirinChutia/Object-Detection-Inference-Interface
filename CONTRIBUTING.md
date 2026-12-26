# Contributing to ODII

Thank you for contributing to ODII. Read the [Code of Conduct](CODE_OF_CONDUCT.md) before participating, and report security issues privately through [SECURITY.md](SECURITY.md).

## Set up a development environment

ODII requires Python 3.10 or later. Clone the repository, create a virtual environment, and install the development extras:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On macOS or Linux, if you only work on torch-free serving or runtime code, you can still install the minimal extras you need (`pip install -e ".[onnx]"`), but the full test suite uses `.[dev]`.

## Run local checks

Run linting and unit tests before opening a pull request:

```bash
ruff check .
pytest
```

`pytest` skips tests marked `weights` unless you point `ODII_WEIGHTS_DIR` at a folder containing the baseline checkpoints:

```bash
ODII_WEIGHTS_DIR=~/weights pytest
```

The [test notes](tests/README.md) explain the saved baselines and why OpenCV version differences skip parity tests.

If you change anything under `frontend/`, rebuild the Studio bundle and commit the updated output in `src/odii/ui/static/`:

```bash
cd frontend
npm ci
npx tsc --noEmit
npm run build
```

CI checks that the committed files in `src/odii/ui/static/` match a fresh build.

## Project rules

Follow these rules in every change:

- Keep imports lazy and preserve the torch-free runtime. Core modules, ONNX serving, tracking, evaluation helpers, and the Studio backend must import without `torch`. Run the `tests/test_*_torch_free.py` suite when you touch imports or optional dependencies.
- Load PyTorch checkpoints through `odii.weights.load_checkpoint`, which defaults to `weights_only=True`. Never call `torch.load` with `weights_only=False` unless the user explicitly opted in with `trust=True` or `--trust`.
- Include tests with every new feature and bug fix. This repository requires automated regression tests for behavior changes as part of its OpenSSF Best Practices policy.
- Submit only Apache-2.0 compatible code. Do not copy or port GPL or AGPL code into ODII.
- Vendored permissive code under `src/odii/_vendor/` must keep its upstream license file, have an entry in `NOTICE`, and pass the wheel-content check in `.github/workflows/release.yml`.
- Do not state a license for third-party model weights in ODII docs or metadata. Link to the upstream model repository so users check the current weight terms directly.

## Pull requests

Contributions are accepted through standard GitHub pull requests under the repository's [Apache-2.0 license](LICENSE). No CLA or DCO sign-off is required.

Keep pull requests focused on one change so review stays manageable. Explain what changed and why, include the test commands you ran, and update the matching docs under `docs/` or `README.md` whenever behavior or CLI options change.
