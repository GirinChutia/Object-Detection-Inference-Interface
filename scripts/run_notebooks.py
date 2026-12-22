"""Run the example notebooks from clean kernels, one at a time.

python scripts/run_notebooks.py          # check that they run; files are not changed
python scripts/run_notebooks.py --save   # also write the new outputs into the notebooks
"""

import argparse
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="write outputs into the notebooks")
    args = parser.parse_args()

    failed = []
    for path in sorted(EXAMPLES.glob("[0-9][0-9]_*.ipynb")):
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb, timeout=600, coalesce_streams=True, resources={"metadata": {"path": EXAMPLES}}
        )
        start = time.perf_counter()
        try:
            client.execute()
        except CellExecutionError as error:
            failed.append(path.name)
            print(f"FAIL {path.name}\n{error}")
            continue
        # Saved outputs get published with the repository, so they must not show local paths.
        outputs = str([cell.get("outputs") for cell in nb.cells])
        if str(ROOT) in outputs or str(Path.home()) in outputs:
            failed.append(path.name)
            print(f"FAIL {path.name}: an output contains a local path")
            continue
        if args.save:
            nbformat.write(nb, path)
        print(f"ok   {path.name} ({time.perf_counter() - start:.0f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
