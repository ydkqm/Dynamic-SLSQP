"""Train the current 640-feature, eight-candidate Dynamic-SLSQP model."""
from pathlib import Path
import runpy
import sys

# Keep these helpers import-compatible; the scientific implementation lives once.
from model_640.run import configure_cache, ordered_smiles_hash


def main():
    directory = Path(__file__).resolve().parent / "model_640"
    sys.path.insert(0, str(directory))
    runpy.run_path(str(directory / "03_main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
