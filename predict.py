"""Predict with the saved M3T-Ensemble model. The full ensemble (m3t) is the default."""
from pathlib import Path
import runpy
import sys


def main():
    directory = Path(__file__).resolve().parent / "model_640"
    sys.path.insert(0, str(directory))
    runpy.run_path(str(directory / "predict_new.py"), run_name="__main__")


if __name__ == "__main__":
    main()
