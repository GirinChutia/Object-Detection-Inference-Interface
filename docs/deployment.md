# Deployment

This guide covers exporting a model to ONNX, serving it, comparing models, and the command line. To see these steps with their output, open [notebook 6](../examples/06_deploy_onnx_and_serve.ipynb) and [notebook 7](../examples/07_compare_and_monitor.ipynb).

To run these in containers, see [Run ODII with Docker](docker.md).

## ONNX export and serving

```bash
odii export yolox-s --weights weights/yolox_s.pth --out bundle/ --verify-image tests/images/test_image.jpg
odii serve bundle/ --port 8080
curl --data-binary @tests/images/test_image.jpg "http://127.0.0.1:8080/predict?conf=0.5"
```

The bundle contains `model.onnx` and `odii.json`. Load it with `odii.load("bundle/")`, which needs only the `onnx` extra.

`odii export` compares the ONNX model with the original and doesn't write the bundle if they disagree. Pass real photos that contain objects with `--verify-image`, and repeat the option for more than one. Without it, ODII checks with random noise. If the model detects nothing, ODII writes the bundle without having compared any results, and warns you.

ONNX is the only export format. Export works for all the built-in models, and for your own PyTorch model if it uses ODII's pre- and postprocessors, such as `Letterbox` and `YoloNMS`. You can't export a model that you loaded from an `.onnx` file.

`--half` writes FP16 weights, which halves the file size. Skip it unless you need the smaller file. ODII refuses it for D-FINE and Faster R-CNN, and RF-DETR large fails the accuracy check. For RF-DETR nano, small, and medium, the check can pass or fail depending on the verification photo, because half precision shifts low-scoring detections.

A Faster R-CNN bundle accepts any image size and batch size, like the PyTorch model.

### CoreML on macOS

On macOS, bundles use CoreML when it's available, which can shift results slightly. To match PyTorch more closely, load the bundle with `providers=["CPUExecutionProvider"]`. Half-precision RF-DETR always defaults to the CPU, where it's faster. Faster R-CNN bundles also default to the CPU, because CoreML fails on their graphs or shifts the results. If CoreML can't load or run a model, ODII warns you and switches to the CPU.

CoreML has to compile a model before running it, which takes from a few seconds to about 20 for large models, and 30 seconds or more for RF-DETR. ODII saves the compiled RF-DETR, D-FINE, YOLOX-s, and YOLOX-m models, so they load quickly after the first time. They're in `~/.cache/odii/coreml`, or in `coreml` under `ODII_CACHE_DIR` if you set it.

You can still pass a list of images, but with CoreML, ODII runs them one at a time.

### HTTP server

Each `/predict` answer includes a `trace` with the model file's hash, and `--log FILE` records every request. See [Trace a result to its model](docker.md#trace-a-result-to-its-model), which applies without Docker too.

The server also responds to `GET /health` and `GET /info`. Add `annotate=1` to a `/predict` request to get a JPEG with the boxes drawn. An ONNX bundle handles up to `--max-concurrency` requests at once, and a PyTorch model handles one.

> [!IMPORTANT]
> The server doesn't have authentication, so it only accepts local connections by default. To run it in a container or accept remote clients, pass `--host 0.0.0.0` and put it behind a proxy or firewall.

## Exported models compared with PyTorch

Exported models keep PyTorch's accuracy. On the full VOC2007 test set, the 20 built-in RF-DETR, D-FINE, and YOLO models stayed within 0.1 AP after export, as FP32 bundles on CoreML. We haven't run this test on Faster R-CNN. The [accuracy table](models.md#accuracy) has the scores and the device details.

Speed depends on the model, your hardware, and what else is running, so we don't publish times. To measure your models before and after export, use `odii compare`:

```bash
odii compare voc2007 yolox-s=weights/yolox_s.pth rfdetr-s --export
```

Close other apps first, and keep a laptop plugged in. For a quick look, add `--limit 100`. The [evaluation guide](evaluation.md#compare-several-models) describes the results.

`odii compare` exports in FP32. Half precision halves the file size, but the model can run slower, so time a half bundle with `odii bench` before you use it.

## Compare and benchmark models

```bash
odii diff yolox-s bundle/ tests/images --baseline-weights weights/yolox_s.pth --report diff.html --assert-no-regression
odii bench yolox-s --weights weights/yolox_s.pth --image tests/images/test_image.jpg --batch-sizes 1,4
```

`odii diff` measures how well two models agree, matching detections by class name and box overlap. With `--assert-no-regression`, it exits with status 1 if the differences exceed the default limits. To measure accuracy on labeled images, see the [evaluation guide](evaluation.md).

To measure the accuracy and speed of several models in one run, use [`odii compare`](evaluation.md#compare-several-models).

To compare models on live traffic, use `odii.shadow(primary, candidate, log_dir="shadow/")`. It returns the primary model's results and logs the differences in the background.

## Command line

```bash
odii models
odii setup
odii setup --check
odii predict yolov7 tests/images/test_image.jpg --weights weights/v7.pt --conf 0.5 --save out.jpg
odii predict yolov7 tests/images/test_image.jpg --weights weights/v7.pt --json
odii track yolox-s clip.mp4 --weights weights/yolox_s.pth --save tracked.mp4
```

Run `odii setup` to install optional model runtimes and tools interactively, or pass `--print` to show the install command without running it. In a notebook, see [Run ODII in a notebook](notebooks.md).

For a model you trained, pass the path of its file, as in `odii predict best.pth photo.jpg --names data.yaml`. See [Use your trained model](trained-models.md).

The [tracking guide](features.md#tracking) explains `odii track`. To see every option of a command, run `odii <command> --help`.

<details>
<summary><strong>Sample <code>--json</code> output</strong></summary>

```json
{"boxes": [[74.0, 11.0, 900.0, 613.0], [77.0, 149.0, 245.0, 361.0], [560.0, 359.0, 737.0, 565.0], [139.0, 38.0, 414.0, 610.0]], "scores": [0.8257259130477905, 0.8446125388145447, 0.8616957664489746, 0.9366706013679504], "class_ids": [2, 16, 28, 0], "class_names": ["car", "dog", "suitcase", "person"]}
```

</details>

## Verify a release

These commands apply after `0.2.0` (or a prerelease) ships to PyPI and GitHub Releases. Download the distributions without installing them, then check their build provenance with the GitHub CLI, signed in with `gh auth login`:

```bash
pip download pyodii==<version> --no-deps -d dist
gh attestation verify dist/pyodii-<version>-py3-none-any.whl -R GirinChutia/Object-Detection-Inference-Interface
gh attestation verify dist/pyodii-<version>.tar.gz -R GirinChutia/Object-Detection-Inference-Interface
```

Each GitHub Release attaches the wheel, the source distribution (sdist), the Sigstore attestation bundle (`.sigstore.json` or `.intoto.jsonl`), `odii-python-linux-py312-onnx.cdx.json`, and `odii-frontend.cdx.json`. The Python CycloneDX SBOM lists the dependencies resolved on Linux with Python 3.12 and the `onnx` extra at release time; it isn't the universal dependency set of ODII. The frontend CycloneDX SBOM comes from `npm sbom --omit=dev`.

GitHub artifact attestations provide SLSA v1.0 Build Level 2 provenance alongside PyPI PEP 740 attestations. Both attestations cover the wheel and sdist only; they don't cover Docker images or model weights.

For exported bundles, `odii export` writes two hashes into `odii.json`. On startup, `odii serve` checks `onnx_sha256` against `model.onnx` and refuses to start if the file changed, whereas `odii.load()` doesn't run that check. `source_weights_sha256` records the hash for local weight files only and is `null` when you export from a Hugging Face ID.
