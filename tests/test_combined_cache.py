"""Validate cache provenance for the two current input files."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


CODE = Path(__file__).resolve().parents[1] / 'model_640'
sys.path.insert(0, str(CODE))
spec = spec_from_file_location('combined_cache_under_test', CODE / 'run.py')
cache = module_from_spec(spec)
spec.loader.exec_module(cache)


class CombinedCacheTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.calls = []
        self.smiles = ['C', 'CC', 'O', 'CO', 'CCO']
        config = SimpleNamespace(CACHE_VERSION='fixture', CHEMBERTA_MODEL='fixture-model')
        self.model = SimpleNamespace(Config=config, np=np, torch=torch,
                                     get_offline_features=self.read_or_extract)

    def path(self, split):
        return self.root / f'fixture_{split}.pt'

    @staticmethod
    def features(rows, marker):
        return tuple(np.full((rows, dim), marker, dtype=np.float32)
                     for dim in (384, 10, 167, 1024, 23))

    def write_cache(self, split, smiles, marker, stamped=True):
        path = self.path(split)
        torch.save(self.features(len(smiles), marker), path)
        if stamped:
            stamp = {'ordered_smiles_sha256': cache.ordered_smiles_hash(smiles), 'rows': len(smiles),
                     'chemberta_model': 'fixture-model', 'cache_version': 'fixture'}
            path.with_suffix('.pt.provenance.json').write_text(json.dumps(stamp), encoding='utf-8')

    def read_or_extract(self, smiles, split):
        self.calls.append(split)
        path = self.path(split)
        if path.is_file():
            return torch.load(path, weights_only=False)
        arrays = self.features(len(smiles), 9)
        torch.save(arrays, path)
        return arrays

    def test_single_test_cache_is_extracted_once_and_reopened(self):
        self.write_cache('train', ['N'], 1)
        cache.configure_cache(self.model, self.root)
        first = self.model.get_offline_features(self.smiles, 'test')
        self.assertEqual(self.calls, ['test'])
        stamp_path = self.path('test').with_suffix('.pt.provenance.json')
        stamp = json.loads(stamp_path.read_text(encoding='utf-8'))
        self.assertEqual(stamp['ordered_smiles_sha256'], cache.ordered_smiles_hash(self.smiles))
        self.assertEqual(stamp['rows'], len(self.smiles))
        self.assertTrue(self.path('test').is_file())
        reopened = self.model.get_offline_features(self.smiles, 'test')
        self.assertEqual(self.calls, ['test', 'test'])
        for expected, actual in zip(first, reopened):
            np.testing.assert_array_equal(expected, actual)
        self.assertEqual({p.name for p in self.root.glob('*.pt')},
                         {self.path('train').name, self.path('test').name})

    def test_wrong_order_or_partial_cache_is_rejected_even_with_trust(self):
        cache.configure_cache(self.model, self.root, trust_legacy=True)
        for rows in [self.smiles[::-1], self.smiles[2:]]:
            with self.subTest(rows=rows):
                self.write_cache('test', rows, 1)
                with self.assertRaisesRegex(ValueError, 'Cache provenance mismatch'):
                    self.model.get_offline_features(self.smiles, 'test')
        self.assertFalse(self.calls)

    def test_unstamped_cache_requires_explicit_trust(self):
        self.write_cache('test', self.smiles, 2, stamped=False)
        cache.configure_cache(self.model, self.root)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            self.model.get_offline_features(self.smiles, 'test')
        cache.configure_cache(self.model, self.root, trust_legacy=True)
        values = self.model.get_offline_features(self.smiles, 'test')
        np.testing.assert_array_equal(values[0][:, 0], [2] * len(self.smiles))
        self.assertTrue(self.path('test').with_suffix('.pt.provenance.json').is_file())

    def test_stamped_cache_still_checks_shape_and_finiteness(self):
        self.write_cache('test', self.smiles, 1)
        cache.configure_cache(self.model, self.root)
        arrays = self.features(len(self.smiles), 1)
        for bad, error in [(arrays[:-1], 'five cached arrays'),
                           (tuple(x[:, :1] for x in arrays), 'Wrong feature shape'),
                           (self.features(len(self.smiles), np.nan), 'Non-finite cache features')]:
            with self.subTest(reason=error):
                torch.save(bad, self.path('test'))
                with self.assertRaisesRegex(ValueError, error):
                    self.model.get_offline_features(self.smiles, 'test')
