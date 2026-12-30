# Example notebooks

| Notebook | What it shows |
|---|---|
| [00 Colab and Kaggle](00_colab_kaggle.ipynb) | Tour ODII's main features in Colab, Kaggle, or Jupyter. Needs no clone |
| [01 Quickstart](01_quickstart.ipynb) | Load a model, detect, read and export results |
| [02 Models](02_models.ipynb) | YOLO, RF-DETR, and D-FINE models, and adding your own |
| [03 Small and hard objects](03_small_and_hard_objects.ipynb) | Tiling, test-time augmentation, and ensembles |
| [04 Pipeline controls](04_pipeline_controls.ipynb) | Preprocessing, quality checks, filters, and review decisions |
| [05 Video and streams](05_video_and_streams.ipynb) | Video files, image folders, and live cameras |
| [06 Deploy](06_deploy_onnx_and_serve.ipynb) | ONNX export, HTTP server, and command line |
| [07 Compare and monitor](07_compare_and_monitor.ipynb) | Model diff, HTML report, shadow mode, and benchmarking |
| [08 Object tracking](08_object_tracking.ipynb) | A beginner's guide to numbering each object in a video and following it |
| [09 Other domains](09_other_domains.ipynb) | A community model that finds red squirrels |

## Run them

From a clone of the repository:

```bash
pip install -e ".[torch,detr,export]" jupyter
jupyter lab examples/
```

The repository doesn't include model weights. Each notebook lists the files it needs, and the
[models guide](../docs/models.md) links to them. Put the files in `./weights`, or set
`ODII_WEIGHTS_DIR` to the folder that holds them.

Four notebooks download files themselves:

- Notebook 0 gets its photos and road video, plus the RF-DETR and D-FINE weights.
- Notebook 2 gets the RF-DETR, D-FINE, and Faster R-CNN weights.
- Notebook 8 gets two short street videos, about 32 MB in total.
- Notebook 9 gets a community model of about 40 MB, which has its own license.

To check that every notebook still works, run `python scripts/run_notebooks.py`.
