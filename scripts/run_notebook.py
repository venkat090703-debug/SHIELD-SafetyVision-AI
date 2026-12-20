"""Execute the demo notebook in place with *this* interpreter.

Plain ``jupyter nbconvert`` may pick the system Python kernel, which lacks
the project packages. This registers a ``safetyvision`` kernel inside the
current virtual environment and runs the notebook with it.

    python -m scripts.run_notebook
"""

from __future__ import annotations

import subprocess
import sys

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

from scripts.make_notebook import OUT, ROOT

KERNEL = "safetyvision"


def ensure_kernel() -> None:
    """Install a kernelspec for this venv (idempotent)."""
    subprocess.run([sys.executable, "-m", "ipykernel", "install",
                    "--sys-prefix", "--name", KERNEL,
                    "--display-name", "Python (SafetyVision)"],
                   check=True, capture_output=True)


def main() -> None:
    """Run every cell and save the outputs into the notebook."""
    ensure_kernel()
    nb = nbformat.read(OUT, as_version=4)
    ExecutePreprocessor(timeout=1800, kernel_name=KERNEL).preprocess(
        nb, {"metadata": {"path": str(ROOT / "notebooks")}})
    nb.metadata["kernelspec"] = {"name": "python3",
                                 "display_name": "Python 3",
                                 "language": "python"}
    nbformat.write(nb, OUT)
    print(f"Executed {OUT}")


if __name__ == "__main__":
    main()
