"""Run synthetic CPU checks of the current Dynamic-SLSQP release.

No research neural network is trained and no ChemBERTa model is downloaded.
"""
from pathlib import Path
import os
import sys
import unittest


def main():
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(name, '1')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern='test_current_model.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print('PASS: current 640-feature Dynamic-SLSQP serialization, candidate replay, '
              'default/root entrypoints, input safeguards and SLSQP constraints.')
        print('Synthetic CPU release checks only; no scientific training or accuracy benchmark.')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
