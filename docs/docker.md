# Run ODII with Docker

You can run ODII in a container without installing Python. There are two images, both built from a clone of the repository:

| Image | Use it to | Contains PyTorch | Size |
| :--- | :--- | :--- | ---: |
| `odii:serve` | Serve an ONNX bundle or `.onnx` file over HTTP | No | 0.6 GB |
| `odii:full` | Run ODII Studio, export bundles, and use every other command | Yes | 1.9 GB |

The sizes are for CPU images on arm64. On x86-64, the GPU images are 4.5 GB and 10 GB.

## Build the images

The build needs BuildKit, which current versions of Docker use by default.

```bash
docker build --target serve -t odii:serve --build-arg BUILD_ID=$(git rev-parse --short HEAD) .
docker build -t odii:full --build-arg BUILD_ID=$(git rev-parse --short HEAD) .
```

`BUILD_ID` is optional. The server reports it with each result, so you can tell which build answered.

The images aren't published to a registry. To move one to another computer, run `docker save odii:serve -o odii-serve.tar` here and `docker load -i odii-serve.tar` there.

## Open ODII Studio

```bash
docker run --rm -p 127.0.0.1:7860:7860 \
  -v "$PWD/weights:/work/weights" \
  -v odii-cache:/home/odii/.cache \
  odii:full
```

Then open <http://127.0.0.1:7860>. Studio lists the models in the `weights` folder. The `odii-cache` volume keeps downloaded weights between runs.

If port 7860 is taken, for example by an `odii ui` that's already running, use `-p 127.0.0.1:7861:7860` and open port 7861.

## Export a model

The serving image needs a bundle. Create one with the full image:

```bash
mkdir -p models
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models" -v "$PWD/tests/images:/images:ro" \
  odii:full export rfdetr-n --weights Roboflow/rf-detr-nano \
  --out /models/bundle --verify-image /images/test_image.jpg
```

For a model you trained, put its file in `models` and export it by path, as in `export /models/best.pth --names /models/data.yaml --out /models/bundle`. Use one of your own photos with objects in it for `--verify-image`.

`--user` makes the new files yours. On Linux, the container can't write to your folder without it.

## Serve the bundle

```bash
mkdir -p logs
docker run -d --name odii --restart unless-stopped --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models:ro" -v "$PWD/logs:/work/logs" \
  odii:serve serve /models/bundle --log /work/logs/requests.jsonl
```

```bash
curl http://127.0.0.1:8080/health
curl --data-binary @tests/images/test_image.jpg -H "X-Request-ID: part-0042" \
  "http://127.0.0.1:8080/predict?conf=0.5"
```

Serving a bundle needs no network access. To serve a YOLO-style `.onnx` file instead, give its path, as in `serve /models/best.onnx`.

Docker reports the container as `healthy` once the model has loaded and run once. The check uses port 8080, so keep that port inside the container.

An image can be up to 50 MB and 40 megapixels. A truncated image, such as a file that was still being written, gets an error instead of an answer. So does a JPEG without its end marker, which some cameras write. A BMP or TIFF file that's padded to full size before it's written can't be checked, so write images under a temporary name and rename them when they're complete. If an ONNX model returns NaN, the request fails rather than report that nothing was found. `odii serve` doesn't tile large images.

## Trace a result to its model

Each `/predict` answer says which model produced it:

```json
"trace": {"request_id": "part-0042", "odii_version": "0.2.0.dev0", "build": "16a2dfa",
          "model_name": "rfdetr-n", "model_sha256": "6ea3a69abc7c...", "manifest_sha256": "41c0..."}
```

| Field | Meaning |
| :--- | :--- |
| `request_id` | Your `X-Request-ID`, such as a part serial: 1 to 128 letters, digits, or `. _ : -`. Otherwise, a new ID. |
| `odii_version`, `build` | The ODII version and the `BUILD_ID` of the image |
| `model_name` | The name the model was exported or loaded with |
| `model_sha256` | The hash of the model file, computed when the server starts. If an `.onnx` file keeps weights in other files, the hash covers them too. `null` for a Hugging Face ID. |
| `manifest_sha256` | The hash of the bundle's `odii.json`, which holds the class names, thresholds, and filters. `null` without a bundle. |

The hashes don't cover command-line options such as `--names`.

With `annotate=1`, the answer is an image, and the same values are in `X-ODII-*` headers.

The server refuses to start a bundle whose `model.onnx` doesn't match the hash in `odii.json`. This catches a swapped or damaged file, but not someone who edits both.

With `--log`, the server adds one JSON line for each prediction request, including failed ones. The exception is a request turned away because 64 connections are already open. A line holds the trace, the time, the thresholds, a hash of the image, the status, the detections, and the time taken. It doesn't hold the image.

The log isn't rotated, so watch its size. If the server can't open the file, it doesn't start. If a later write fails, it still answers, and reports the failure in `docker logs odii`. When the server stops, it waits up to 8 seconds for requests in progress.

## Example: pass or reject a part

[`examples/docker/inspect_client.py`](../examples/docker/inspect_client.py) sends a photo to the server and turns the answer into a decision. It needs Python but no packages:

```bash
python examples/docker/inspect_client.py tests/images/test_image.jpg --reject dog --part SN-0042
```

```text
REJECT  part=SN-0042  model=rfdetr-n  sha256=6ea3a69abc7c
  dog 0.90 at [69, 152, 246, 346]
```

| Exit code | Meaning |
| ---: | :--- |
| 0 | Pass: none of the `--reject` classes scored at least `--min-score` |
| 1 | Reject |
| 2 | No answer. Treat the part as not inspected, never as passed. |

The example also gives no answer if the photo fails the bundle's quality check, or if the server can't return a `--reject` class. A bundle's zone, size, or region settings still apply, so objects they leave out don't cause a reject.

The example looks for a dog because the built-in models know everyday objects, not defects. For real inspection, export a model trained on your defects.

## Use an NVIDIA GPU

> [!WARNING]
> The GPU images haven't been tested on a GPU.

Build with `ACCEL=cu130`, which uses CUDA 13.0, and run with `--gpus all`:

```bash
docker build --target serve -t odii:serve-cuda --build-arg ACCEL=cu130 .
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" odii:serve-cuda
```

The computer needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and a driver that supports CUDA 13. If ONNX Runtime can't use the GPU, it runs on the CPU, so check `docker logs` for CUDA errors.

These images are for x86-64 and Arm servers. NVIDIA Jetson isn't supported.

## Accept other computers

The commands above publish ports on `127.0.0.1`, so only this computer can connect. Neither server has authentication or encryption. Before you let other computers connect, put the server behind a proxy that adds both, or restrict access with a firewall.

Studio also checks the host name in each request. If people open it by another name, list the name:

```bash
docker run --rm -p 7860:7860 -e ODII_ALLOWED_HOSTS=studio.example.local odii:full
```

> [!CAUTION]
> Anyone who can reach Studio can load models and read files in the container. Loading an untrusted model file can run code.

## Before you rely on it

ODII isn't a medical device and hasn't been validated for clinical or safety-critical use. Validate the model and the whole system for your own purpose. Model weights have their own licenses, separate from ODII's; see the [built-in models](../README.md#built-in-models).
