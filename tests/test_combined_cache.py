"""Cached feature migration for a single merged test input."""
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
        self.val = ['C', 'CC']
        self.test = ['O', 'CO', 'CCO']
        self.smiles = self.val + self.test
        config = SimpleNamespace(CACHE_VERSION='fixture', CHEMBERTA_MODEL='fixture-model')
        self.model = SimpleNamespace(Config=config, np=np, torch=torch,
                                     get_offline_features=self.read_or_extract)

    def path(self, split):
        return self.root / f'fixture_{split}.pt'

    @staticmethod
    def features(rows, marker):
        return tuple(np.full((rows, dim), marker, dtype=np.float32)
                     for dim in (384, 10, 167, 1024, 23))

    def write_shard(self, split, smiles, marker, stamped=True):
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

    def test_matching_shards_seed_and_reopen_the_combined_cache(self):
        self.write_shard('val', self.val, 1)
        self.write_shard('test', self.test, 2)
        cache.configure_cache(self.model, self.root)
        combined = self.model.get_offline_features(self.smiles, 'combined_test')
        self.assertEqual(self.calls, ['val', 'test'])
        for channel in combined:
            np.testing.assert_array_equal(channel[:, 0], [1, 1, 2, 2, 2])
        stamp_path = self.path('combined_test').with_suffix('.pt.provenance.json')
        stamp = json.loads(stamp_path.read_text(encoding='utf-8'))
        self.assertEqual(stamp['ordered_smiles_sha256'], cache.ordered_smiles_hash(self.smiles))
        reopened = self.model.get_offline_features(self.smiles, 'combined_test')
        self.assertEqual(self.calls, ['val', 'test', 'combined_test'])
        for expected, actual in zip(combined, reopened):
            np.testing.assert_array_equal(expected, actual)

    def test_equal_length_shards_with_different_order_trigger_extraction(self):
        self.write_shard('val', self.val[::-1], 1)
        self.write_shard('test', self.test, 2)
        cache.configure_cache(self.model, self.root)
        combined = self.model.get_offline_features(self.smiles, 'combined_test')
        self.assertEqual(self.calls, ['combined_test'])
        np.testing.assert_array_equal(combined[0][:, 0], [9] * len(self.smiles))

    def test_unstamped_shards_are_ignored_even_with_legacy_trust(self):
        self.write_shard('val', self.val, 1, stamped=False)
        self.write_shard('test', self.test, 2)
        cache.configure_cache(self.model, self.root, trust_legacy=True)
        combined = self.model.get_offline_features(self.smiles, 'combined_test')
        self.assertEqual(self.calls, ['combined_test'])
        np.testing.assert_array_equal(combined[0][:, 0], [9] * len(self.smiles))

    def test_stamped_shards_require_valid_feature_dimensions(self):
        self.write_shard('val', self.val, 1)
        self.write_shard('test', self.test, 2)
        torch.save(tuple(array[:, :1] for array in self.features(len(self.val), 1)), self.path('val'))
        cache.configure_cache(self.model, self.root)
        with self.assertRaisesRegex(ValueError, 'Wrong feature shape'):
            self.model.get_offline_features(self.smiles, 'combined_test')
        self.assertFalse(self.path('combined_test').exists())
