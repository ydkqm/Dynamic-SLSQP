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
        return evaluation.write_combined_test(self.run, self.frame, self.y, self.candidates, self.weights,
                                              train_n=len(self.train_labels), test_sha256=self.test_sha256)

    def test_direct_writer_and_cli_replay(self):
        expected = self.write_direct()
        dynamic = self.candidates @ self.weights
        np.savez_compressed(self.run / 'cross_fitted_arrays.npz', y_train=self.train_labels,
                            y_combined_test=self.y, combined_test_candidates=self.candidates,
                            dynamic_combined_test=dynamic, weights=self.weights)
        output = self.run.parent / 'replayed'
        cli = subprocess.run([sys.executable, evaluation.__file__, '--run', str(self.run), '--output', str(output)],
                             capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(cli.stdout), expected)
        self.assertEqual(evaluation.export_combined_test(self.run), expected)
        np.testing.assert_allclose(pd.read_csv(output / 'combined_test_predictions.csv')['y_pred'], dynamic)
        provenance = json.loads((output / 'combined_test_provenance.json').read_text(encoding='utf-8'))
        self.assertEqual(provenance['sha256'], {'combined_test.csv': self.test_sha256})
        with np.load(output / 'combined_test_arrays.npz', allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['test_candidates'], self.candidates)
        incorrect = pd.read_csv(self.run / 'combined_test_predictions.csv')
        incorrect.loc[0, 'y_pred'] += 1
        incorrect.to_csv(self.run / 'combined_test_predictions.csv', index=False)
        with self.assertRaises(AssertionError):
            evaluation.export_combined_test(self.run)

    def test_legacy_split_archive_can_still_be_replayed(self):
        expected = self.write_direct()
        np.savez_compressed(self.run / 'cross_fitted_arrays.npz', y_train=self.train_labels,
                            y_val=self.y[:2], y_test=self.y[2:], weights=self.weights,
                            val_candidates=self.candidates[:2], test_candidates=self.candidates[2:])
        for name, part in (('val', slice(2)), ('test', slice(2, None))):
            self.frame.iloc[part].assign(y_true=self.y[part], y_pred=self.candidates[part] @ self.weights).to_csv(
                self.run / f'{name}_predictions.csv', index=False)
        self.assertEqual(evaluation.export_combined_test(self.run), expected)
        combined = pd.read_csv(self.run / 'combined_test_predictions.csv')
        self.assertEqual(combined['source_split'].tolist(), ['val', 'val', 'test', 'test'])
        self.assertEqual(combined['source_row'].tolist(), [0, 1, 0, 1])

    def test_direct_writer_rejects_duplicate_smiles(self):
        self.frame.loc[0, 'SMILES'] = self.frame.loc[1, 'SMILES']
        with self.assertRaisesRegex(ValueError, 'unique SMILES'):
            self.write_direct()
