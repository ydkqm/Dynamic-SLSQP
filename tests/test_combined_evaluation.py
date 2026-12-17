import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from model_640 import combined_evaluation as evaluation


class CombinedEvaluationTests(unittest.TestCase):
    def setUp(self):
        area = TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.run = Path(area.name) / 'run'
        self.frame = pd.DataFrame({'SMILES': ['CC', 'CO', 'CN', 'CCC']})
        self.y = np.array([1., 3., 4., 6.])
        self.candidates = np.arange(32, dtype=float).reshape(4, 8) / 10
        self.weights = np.arange(1, 9, dtype=float) / 36
        self.train_labels = np.arange(10, dtype=float)
        self.test_sha256 = '0' * 64

    def write_direct(self):
        return evaluation.write_test(self.run, self.frame, self.y, self.candidates, self.weights,
                                    train_n=len(self.train_labels), test_sha256=self.test_sha256)

    def test_direct_writer_and_cli_replay(self):
        expected = self.write_direct()
        self.assertEqual(expected[0]['model'], 'M3T-Ensemble')
        self.assertEqual({entry['split'] for entry in expected}, {'test'})
        ensemble = self.candidates @ self.weights
        np.savez_compressed(self.run / 'cross_fitted_arrays.npz', y_train=self.train_labels,
                            y_test=self.y, test_candidates=self.candidates,
                            ensemble_test=ensemble, weights=self.weights)
        output = self.run.parent / 'replayed'
        cli = subprocess.run([sys.executable, evaluation.__file__, '--run', str(self.run), '--output', str(output)],
                             capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(cli.stdout), expected)
        self.assertEqual(evaluation.export_test(self.run), expected)
        np.testing.assert_allclose(pd.read_csv(output / 'test_predictions.csv')['y_pred'], ensemble)
        provenance = json.loads((output / 'test_provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['sha256'], {'test.csv': self.test_sha256})
        with np.load(output / 'test_arrays.npz', allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['test_candidates'], self.candidates)
            np.testing.assert_allclose(arrays['ensemble_test'], ensemble)
            np.testing.assert_array_equal(arrays['y_test'], self.y)
        incorrect = pd.read_csv(self.run / 'test_predictions.csv')
        incorrect.loc[0, 'y_pred'] += 1
        incorrect.to_csv(self.run / 'test_predictions.csv', index=False)
        with self.assertRaises(AssertionError):
            evaluation.export_test(self.run)

    def test_replay_checks_stored_ensemble_predictions(self):
        self.write_direct()
        np.savez_compressed(self.run / 'cross_fitted_arrays.npz', y_train=self.train_labels,
                            y_test=self.y, test_candidates=self.candidates, weights=self.weights,
                            ensemble_test=self.candidates @ self.weights + 1)
        with self.assertRaises(AssertionError):
            evaluation.export_test(self.run)

    def test_invalid_weights_and_nonfinite_predictions_are_rejected(self):
        for invalid in [self.weights / 2, np.full(8, np.nan), np.array([-1., 2.] + [0.] * 6)]:
            self.weights = invalid
            with self.assertRaises(ValueError):
                self.write_direct()
        self.weights = np.arange(1, 9, dtype=float) / 36
        self.candidates[0, 1] = np.inf
        with self.assertRaises(ValueError):
            self.write_direct()

    def test_direct_writer_rejects_duplicate_smiles(self):
        self.frame.loc[0, 'SMILES'] = self.frame.loc[1, 'SMILES']
        with self.assertRaisesRegex(ValueError, 'unique SMILES'):
            self.write_direct()
