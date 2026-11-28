"""Fit Dynamic-SLSQP downstream predictors using the existing 25 networks.

The published entry requires --base-run-dir. It never selects epochs or
re-trains the original feature networks.
"""
import argparse
from pathlib import Path
import runpy
import sys

# Keep these helpers import-compatible; the scientific implementation lives once.
from model_640.run import configure_cache, ordered_smiles_hash


def _original_run_path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError('an existing original-network run path must be supplied')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--base-run-dir', required=True, type=_original_run_path,
                        help='Existing original 25 networks, preprocessors and prediction-parity archive')
    parser.add_argument('--trust-legacy-cache', action='store_true')
    parser.add_argument('--save-ml-models', action='store_true',
                        help='Save all seven regressors per fold for full-ensemble inference')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--head-epochs', type=int, default=50)
    parser.add_argument('--head-batch-size', type=int, default=64)
    parser.add_argument('--head-seed', type=int, default=1024,
                        help='One fixed seed used by the new 640-dimensional MLP in every fold')
    args = parser.parse_args(argv)
    directory = Path(__file__).resolve().parent / "model_640"
    sys.path.insert(0, str(directory))
    implementation = runpy.run_path(str(directory / "03_main.py"), run_name='reused_original_networks')
    return implementation['run'](args)


if __name__ == "__main__":
    main()
