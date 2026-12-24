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

Export writes ONNX, the only supported format. It works for all the built-in models, and for your own PyTorch model if it uses ODII's pre- and postprocessors, such as `Letterbox` and `YoloNMS`. A model you loaded from an `.onnx` file can't be exported again.

`--half` writes FP16 weights. ODII refuses it for D-FINE, and RF-DETR large fails the accuracy check.

On macOS, bundles use CoreML when it's available, which can shift results slightly. To match PyTorch more closely, load the bundle with `providers=["CPUExecutionProvider"]`. ODII also uses the CPU when CoreML can't load a model.

With CoreML, ODII loads a bundle with a batch size of one and runs each image in turn, so passing a list of images still works. RF-DETR and D-FINE bundles use CoreML too, except half-precision RF-DETR, which is faster on the CPU.

CoreML compiles a model when ODII loads it, which takes from a few seconds to about 20 for large models, and 30 seconds or more for RF-DETR. ODII keeps the compiled RF-DETR, D-FINE, YOLOX-s and YOLOX-m models in `~/.cache/odii/coreml`, or in `coreml` under `ODII_CACHE_DIR` if you set it, so later loads of those are quick.

The server also responds to `GET /health` and `GET /info`. Add `annotate=1` to a `/predict` request to get a JPEG with the boxes drawn. ONNX bundles handle up to `--max-concurrency` requests at once; PyTorch models handle one.

> [!IMPORTANT]
> The server doesn't have authentication, so it only accepts local connections by default. To run it in a container or accept remote clients, pass `--host 0.0.0.0` and put it behind a proxy or firewall.

## Exported models compared with PyTorch

Exported models keep PyTorch's accuracy. Whether they run faster depends on the model and the hardware.

We measured on an Apple M5 running macOS. AP change is in AP points against PyTorch, on 200 COCO images with ONNX Runtime on the CPU. Times are milliseconds per image, including pre- and postprocessing: the median of 21 runs over three photos. Other apps were running, so ignore differences under about 20%. We haven't measured CUDA or Linux.

The "Mac GPU" columns use each tool's default: MPS for PyTorch, and CoreML for ONNX. An asterisk marks an ONNX time that ran on the CPU instead. A dagger (†) marks a time measured on the CPU for a model that now runs on CoreML. It runs faster than shown, and we haven't re-timed the table yet.

| Model | AP change, FP32 | AP change, half | Mac GPU: PyTorch | Mac GPU: FP32 | Mac GPU: half | CPU: PyTorch | CPU: FP32 | CPU: half |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolox-s` | 0.00 | -0.03 | 17 | 19 | 136 | 61 | 125 | 131 |
| `yolox-m` | 0.00 | -0.06 | 31 | 25 | 315 | 149 | 308 | 314 |
| `yolox-l` | 0.00 | +0.11 | 67 | 35 | 640 | 255 | 634 | 643 |
| `yolox-x` | 0.00 | +0.13 | 138 | 49 | 1145 | 427 | 1113 | 1119 |
| `yolov3` | 0.00 | -0.08 | 48 | 11 | 292 | 84 | 273 | 296 |
| `yolov4` | 0.00 | -0.12 | 145 | 433 | 794 | 381 | 815 | 779 |
| `yolov7` | 0.00 | -0.20 | 63 | 34 | 464 | 232 | 442 | 455 |
| `yolov9-t` | 0.00 | +0.13 | 17 | 63 † | 60 | 39 | 52 | 56 |
| `yolov9-s` | 0.00 | -0.04 | 18 | 153 † | 146 | 83 | 134 | 143 |
| `yolov9-m` | 0.00 | +0.06 | 45 | 342 † | 352 | 173 | 329 | 345 |
| `yolov9-c` | 0.00 | -0.02 | 53 | 438 † | 464 | 208 | 436 | 461 |
| `rfdetr-n` | 0.00 | -0.21 | 23 | 150 † | 211\* | 60 | 148 | 218 |
| `rfdetr-s` | +0.01 | -0.11 | 36 | 260 † | 385\* | 84 | 275 | 414 |
| `rfdetr-m` | 0.00 | -0.13 | 45 | 346 † | 486\* | 104 | 364 | 533 |
| `rfdetr-l` | 0.00 | n/a | 123 | 600 † | n/a | 224 | 589 | n/a |
| `dfine-n` | 0.00 | n/a | 26 | 59 † | n/a | 73 | 57 | n/a |
| `dfine-s` | 0.00 | n/a | 32 | 157 † | n/a | 108 | 150 | n/a |
| `dfine-m` | 0.00 | n/a | 53 | 285 † | n/a | 213 | 295 | n/a |
| `dfine-l` | 0.00 | n/a | 83 | 432 † | n/a | 317 | 445 | n/a |
| `dfine-x` | 0.00 | n/a | 182 | 882 † | n/a | 567 | 897 | n/a |

- FP32 on the CPU matches PyTorch to within 0.01 AP. With CoreML, FP32 stays within 0.2 AP.
- Half precision halves the file size and stays within 0.21 AP. It isn't faster on this machine.
- Don't use half bundles with CoreML. YOLOv3, YOLOv7, YOLOv9 and YOLOX half bundles run many times slower than FP32 bundles, and YOLOv4 half is nearly twice as slow.
- CoreML once failed partway through an accuracy run with YOLOv4, and ODII switched to the CPU.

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
