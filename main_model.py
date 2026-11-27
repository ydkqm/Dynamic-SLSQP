"""Compatibility import for the shared feature-extraction network.

Use run.py to train the current Dynamic-SLSQP model, and predict.py for inference.
"""
from model_640.main_model import *

if __name__ == "__main__":
    raise SystemExit("Use python run.py --help to train Dynamic-SLSQP.")
