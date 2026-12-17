"""Run synthetic CPU checks of the current M3T-Ensemble release.

Training uses synthetic features and one-epoch fixtures. No study data or downloads are required.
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
    suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print('PASS: M3T-Ensemble synthetic training, serialization, test replay, '
              'default/root entrypoints, input safeguards and SLSQP constraints.')
        print('These are CPU checks with synthetic inputs. They do not measure predictive accuracy.')
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
