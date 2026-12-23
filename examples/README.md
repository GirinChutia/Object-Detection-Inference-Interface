# Example notebooks

| Notebook | What it shows |
|---|---|
| [01 Quickstart](01_quickstart.ipynb) | Load a model, detect, read and export results |
| [02 Models](02_models.ipynb) | YOLO, RF-DETR and D-FINE models, and adding your own |
| [03 Small and hard objects](03_small_and_hard_objects.ipynb) | Tiling, test-time augmentation and ensembles |
| [04 Pipeline controls](04_pipeline_controls.ipynb) | Preprocessing, quality checks, filters and review decisions |
| [05 Video and streams](05_video_and_streams.ipynb) | Video files, image folders and live cameras |
| [06 Deploy](06_deploy_onnx_and_serve.ipynb) | ONNX export, HTTP server and command line |
| [07 Compare and monitor](07_compare_and_monitor.ipynb) | Model diff, HTML report, shadow mode and benchmarking |
| [08 Object tracking](08_object_tracking.ipynb) | A beginner's guide: give each thing in a video, such as a car, an animal or a person, a number and keep it |
| [09 Other domains](09_other_domains.ipynb) | Community models for dental X-rays, circuit boards, aerial photos and wildlife |

## Run them

From a clone of the repository:

```bash
pip install -e ".[torch,detr,export]" jupyter
jupyter lab examples/
```

Model weights aren't included. Each notebook lists the files it needs; put them in `./weights`
or set `ODII_WEIGHTS_DIR`. Notebook 2 downloads the RF-DETR, D-FINE and Faster R-CNN weights itself, and notebook 8 downloads two
short street videos (about 32 MB in total) into `output/`. Notebook 9 downloads four community models (about 240 MB), each with its own licence. The [main README](../README.md#built-in-models) links to every download.

To run all the notebooks and check that they still work: `python scripts/run_notebooks.py`.
