# Run ODII in a notebook

This guide covers Google Colab, Kaggle, and Jupyter. To try a working example, open [notebook 00](../examples/00_colab_kaggle.ipynb) in Colab or Kaggle. It needs no clone of the repository.

## Install

In Colab, Kaggle, or Jupyter, one cell is enough:

```python
%pip install -q "pyodii[detr]"
```

On Kaggle, turn on Internet in the notebook settings first. It is needed for pip and for weight downloads.

On Colab, PyTorch, torchvision, transformers, and OpenCV are already installed at versions ODII accepts. Pip keeps them and adds ODII and two small packages. Kaggle images are built from Colab's. On plain Jupyter, the command installs PyTorch too. The install is enough for RF-DETR, D-FINE, YOLO, and Faster R-CNN.

All CLI commands work in a cell with `!`, for example:

```python
!odii predict rfdetr-s photo.jpg --weights Roboflow/rf-detr-small --save out.jpg
```

ODII Studio (`odii ui`) serves on a local address, so use it on your own computer, not in a hosted notebook.

## Optional tools

Install an optional group when you need it:

| What you want | Command |
| :--- | :--- |
| Run ONNX files and exported bundles | `%pip install -q "pyodii[onnx]"` |
| Export models with `odii.export` or `odii export` | `%pip install -q "pyodii[export]"` |
| Measure mAP with `odii.evaluate` or `odii eval` | `%pip install -q "pyodii[eval]"` |

In versions later than 0.2.1, you can also use `odii.setup()`, which shows what is installed. `odii.setup("export")` installs an optional group from Python, without the menu, and says if the session must be restarted. In a cell, `!odii setup --export` installs the same group but does not check whether you need to restart. `!odii setup` alone lists the options there instead of opening the menu. On 0.2.1 and earlier, use `%pip install` as in the table.

## GPU

ODII picks an NVIDIA GPU if it finds one. We haven't tested CUDA. The example notebook prints `det.device` so you can see which device it picked.

## Kaggle without internet

You can run an offline Kaggle notebook with ODII and local model weights. Prepare the files in a notebook with Internet on, then use them in a notebook with Internet off.

In the online notebook, download the wheels:

```python
!pip download -q --no-deps -d wheels pyodii loguru questionary
```

Then save the model weights:

```python
from huggingface_hub import snapshot_download
snapshot_download("Roboflow/rf-detr-small", local_dir="rf-detr-small")
```

Save the output as a Kaggle dataset. Kaggle's mount path can differ. In the offline notebook, add that dataset, copy the folder's path from the notebook's Input panel, and replace `/kaggle/input/<dataset>` in the snippets below. Then install and load:

```python
%pip install -q --no-index --no-deps /kaggle/input/<dataset>/wheels/*.whl
```

```python
import odii

det = odii.load("rfdetr-s", weights="/kaggle/input/<dataset>/rf-detr-small")
```

`odii.load` accepts a local model folder. The folder must hold `config.json` and the safetensors weights that `snapshot_download` writes.

## Troubleshooting

If ODII says the session must be restarted after an install, restart the session and run the notebook again from the top.

On 0.2.1 and earlier, `!odii setup` opens an interactive menu in the cell and can hang. Interrupt the cell, then install with `%pip install` as shown in [Optional tools](#optional-tools).

On Kaggle, if pip says "No matching distribution found" or cannot connect, Internet is off. Turn it on in the notebook settings or use the offline steps.
