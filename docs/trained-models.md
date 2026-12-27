# Use your trained model

Give ODII the file your training produced. It reads from the file which model it is, how many classes it has, and usually the input size.

```bash
odii predict best.onnx photo.jpg --save out.jpg
```

```python
import odii

det = odii.load("best.onnx")
det("photo.jpg")
```

In ODII Studio, run `odii ui`, select **Load your model**, and choose the file.

## Which file to use

| You trained with | Give ODII | You may also need |
| :--- | :--- | :--- |
| Ultralytics (YOLOv5u, YOLOv8, YOLO11, YOLO26) | `best.onnx`, from `yolo export model=best.pt format=onnx` | |
| The original YOLOv5, YOLOv7, YOLOv9, or YOLOv10 code | The `.onnx` file from that repository's export script | Class names |
| RF-DETR | The `.pth` file | |
| D-FINE | The `.pth` file | Class names |
| Hugging Face `transformers` (RF-DETR or D-FINE) | The model folder | Class names |
| YOLOX (s, m, l, x) | The `.pth` file | Class names |
| YOLOX (nano, tiny, or a custom size) | The `.pth` file | Class names and the experiment file |
| torchvision (Faster R-CNN) | A `.pth` file of `model.state_dict()` | Class names |
| Darknet (YOLOv3, YOLOv4) | The `.weights` file | Class names and the `.cfg` file |
| MultimediaTechLab/YOLO (YOLOv7, YOLOv9) | The `.pt` file | Class names |
| Something else | An `.onnx` file in a [YOLO-style layout](models.md#yolo-style-onnx-files), or [your own pipeline](custom-models.md) | |

If you give ODII a file it can't open, such as an Ultralytics `.pt` file, the error tells you how to export it. `.pt` and `.pth` files need the `torch` extra (`detr` for RF-DETR and D-FINE), and `.onnx` files need only `onnx`.

## Class names

Some files don't record class names. ODII then warns you and calls the classes `class_0`, `class_1`, and so on. To name them, pass one of these:

- your YOLO `data.yaml`
- a text file with one name per line
- the names themselves, in training order

```bash
odii predict best.pth photo.jpg --names data.yaml
odii predict best.pth photo.jpg --names "helmet, vest, boots"
```

```python
det = odii.load("best.pth", class_names="data.yaml")
det = odii.load("best.pth", class_names=["helmet", "vest", "boots"])
```

ODII refuses a list whose length doesn't match the model.

> [!NOTE]
> A checkpoint with 80 classes and no names gets the COCO names, and so does an RF-DETR or Faster R-CNN file with 90 classes and no names. If yours is a different dataset, pass the names.

## Input size

ODII reads the training size from RF-DETR, D-FINE, and most `.onnx` files, from the Darknet `.cfg`, and from the YOLOX experiment file if you pass one. It can't tell for YOLOv7, YOLOv9, and standard YOLOX files, and uses 640. For Faster R-CNN, `size` is the [length of the shorter side](models.md#faster-r-cnn), and ODII uses torchvision's default. If you trained at another size, pass it:

```bash
odii predict best.pth photo.jpg --names data.yaml --size 512
```

```python
det = odii.load("best.pth", class_names="data.yaml", size=512)
```

## torchvision Faster R-CNN files

Save the weights of your fine-tuned model, not the model itself:

```python
torch.save(model.state_dict(), "best.pth")
```

```bash
odii predict best.pth photo.jpg --names "helmet, vest, boots"
```

ODII reads the number of classes from the file. List your names in the order of your labels, starting with label 1, and leave out the background (label 0). If your model keeps torchvision's 91 COCO outputs, you can pass 90 names, one for each label from 1 to 90.

ODII loads the ResNet-50 FPN, ResNet-50 FPN v2, and MobileNetV3-Large FPN versions with torchvision's anchors. It refuses Mask R-CNN, Keypoint R-CNN, RetinaNet, and Faster R-CNN with custom anchors.

A file from `fasterrcnn_mobilenet_v3_large_320_fpn` looks the same as one from the larger MobileNet model. Pass the model name:

```bash
odii predict fasterrcnn-mobilenet-320 photo.jpg --weights best.pth --names data.yaml
```

## YOLOX and Darknet files

A `.weights` file doesn't describe its network, and neither does a YOLOX checkpoint of a non-standard size. Pass the file that you trained with:

```bash
odii predict best.pth photo.jpg --exp yolox_nano.py --names data.yaml
odii predict yolov4_best.weights photo.jpg --config yolov4.cfg --names obj.names
```

> [!WARNING]
> ODII runs the experiment file as Python code. Use only files you trust.

## In ODII Studio

Run `odii ui` and select **Load your model**. Choose a file, or type the path of a file, model folder, or bundle. Studio shows what it found and asks only for what's missing, such as class names.

Models in the `weights` and `output` folders under the folder you started Studio from are listed under **Your models**, ready to load. To list another folder, use `odii ui --weights-dir runs/`.

To start with your model already loaded, use the same options as the other commands:

```bash
odii ui best.pth --names data.yaml
```

When your model works, select **Code** to copy the Python or command line that does the same. A file you choose with the file picker is copied to a temporary folder until Studio stops, so the code shows only its name.

## In the other commands

`predict`, `track`, `eval`, `bench`, `export`, `serve`, and `ui` all take the path of your model, with `--names`, `--size`, `--config`, and `--exp`.

```bash
odii eval best.pth data.yaml --names data.yaml
odii track best.pth clip.mp4 --names data.yaml --save tracked.mp4
odii export best.pth --names data.yaml --out bundle/ --verify-image photo.jpg
```

The bundle that `odii export` writes contains the names and the size, so you don't need these options again.

`odii compare` takes several models, so each one carries its own options after commas:

```bash
odii compare data.yaml "runs/a/best.pth,names=data.yaml" "runs/b/best.pth,names=data.yaml,size=512" old.onnx
```

`odii diff` takes a `--baseline-` and a `--candidate-` version of `--size`, `--config`, and `--exp`. Its `--names` option applies to both models.

## If ODII refuses the file

ODII loads checkpoints in PyTorch's safe mode, which refuses files that need to run code. If you trust the file, for example because you trained it yourself, add `--trust` or `trust=True`. Studio asks you before it does this.
