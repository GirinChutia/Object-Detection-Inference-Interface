# Deployment

Export a model to ONNX, serve it, compare it with another model, and use the command line. [Notebook 6](../examples/06_deploy_onnx_and_serve.ipynb) and [notebook 7](../examples/07_compare_and_monitor.ipynb) run these steps with saved outputs.

## ONNX export and serving

```bash
odii export yolox-s --weights weights/yolox_s.pth --out bundle/ --verify-image tests/images/test_image.jpg
odii serve bundle/ --port 8080
curl --data-binary @tests/images/test_image.jpg "http://127.0.0.1:8080/predict?conf=0.5"
```

The bundle contains `model.onnx` and `odii.json`. Load it with `odii.load("bundle/")`; it needs the `onnx` extra but not PyTorch.

`odii export` compares the ONNX model with the original and doesn't write the bundle if they disagree. Pass a real photo to `--verify-image` so there are detections to compare.

On macOS, bundles use CoreML when it's available, which can shift results slightly. To match PyTorch more closely, load the bundle with `providers=["CPUExecutionProvider"]`. RF-DETR and D-FINE bundles already default to the CPU, because CoreML can't run them, and they don't support `half=True`. ODII also uses the CPU when CoreML can't load a model, as with YOLOv9.

The server also responds to `GET /health` and `GET /info`. Add `annotate=1` to a `/predict` request to get a JPEG with the boxes drawn. ONNX bundles handle up to `--max-concurrency` requests at once; PyTorch models handle one.

> [!IMPORTANT]
> The server doesn't have authentication, so it only accepts local connections by default. To run it in a container or accept remote clients, pass `--host 0.0.0.0` and put it behind a proxy or firewall.

`odii.export` only supports built-in pre- and postprocessors, such as `Letterbox` and `YoloNMS`.

## Compare and benchmark models

```bash
odii diff yolox-s bundle/ tests/images --baseline-weights weights/yolox_s.pth --report diff.html --assert-no-regression
odii bench yolox-s --weights weights/yolox_s.pth --image tests/images/test_image.jpg --batch-sizes 1,4
```

`odii diff` matches detections by class name and box overlap. With `--assert-no-regression`, it exits with status 1 if the candidate exceeds the default error thresholds. To measure accuracy against labelled images instead of agreement, see the [evaluation guide](evaluation.md).

To compare models on live traffic, use `odii.shadow(primary, candidate, log_dir="shadow/")`. It returns the primary model's results and logs the differences in the background.

## Command line

```bash
odii models
odii predict yolov7 tests/images/test_image.jpg --weights weights/v7.pt --conf 0.5 --save out.jpg
odii predict yolov7 tests/images/test_image.jpg --weights weights/v7.pt --json
odii track yolox-s clip.mp4 --weights weights/yolox_s.pth --save tracked.mp4
```

`odii track` follows objects through a video, folder, or camera and gives each one an ID. The [tracking guide](features.md#tracking) has more.

Run `odii <command> --help` to see every option.

<details>
<summary><strong>Sample <code>--json</code> output</strong></summary>

```json
{"boxes": [[74.0, 11.0, 900.0, 613.0], [77.0, 149.0, 245.0, 361.0], [560.0, 359.0, 737.0, 565.0], [139.0, 38.0, 414.0, 610.0]], "scores": [0.8257259130477905, 0.8446125388145447, 0.8616957664489746, 0.9366706013679504], "class_ids": [2, 16, 28, 0], "class_names": ["car", "dog", "suitcase", "person"]}
```

</details>
