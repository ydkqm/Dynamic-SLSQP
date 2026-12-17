"""Offline smoke test of the fresh two-input training workflow."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch


CODE = Path(__file__).resolve().parents[1] / 'model_640'
sys.path.insert(0, str(CODE))
import train_combined as core
from run import ordered_smiles_hash


class CombinedTrainingTest(unittest.TestCase):
    def test_five_folds_accept_only_train_and_test_csv(self):
        base = core.base
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        rng = np.random.default_rng(42)
        inputs = {
            'train': (['C' * i for i in range(1, 81)], np.linspace(2, 4, 80)),
            'test': (['CCO', 'N', 'CCN', 'C#N', 'O', 'CCF', 'CO'],
                              np.array([3.8, 3.1, 2.4, 3.0, 2.5, 3.3, 2.6])),
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data, cache, output = (root / name for name in ('data', 'cache', 'output'))
            data.mkdir()
            cache.mkdir()
            for split, (smiles, labels) in inputs.items():
                pd.DataFrame({base.Config.SMILES_COL: smiles, base.Config.LABEL_COL: labels}).to_csv(
                    data / f'{split}.csv', index=False)
                arrays = tuple(rng.normal(0, .1, size=(len(smiles), dim)).astype(np.float32)
                               for dim in (384, 10, 167, 1024, 23))
                arrays[-1][:, -1] = 1
                path = cache / f'{base.Config.CACHE_VERSION}_{split}.pt'
                torch.save(arrays, path)
                stamp = {'ordered_smiles_sha256': ordered_smiles_hash(smiles), 'rows': len(smiles),
                         'chemberta_model': base.Config.CHEMBERTA_MODEL, 'cache_version': base.Config.CACHE_VERSION}
                path.with_suffix('.pt.provenance.json').write_text(json.dumps(stamp), encoding='utf-8')

            smiles, labels = inputs['test']
            test_order = []
            original_transform = base.transform_data

            def record_test_order(raw, indices, phys, desc):
                if len(raw[0]) == len(smiles):
                    test_order.append(indices.tolist())
                return original_transform(raw, indices, phys, desc)

            args = SimpleNamespace(data_dir=data, cache_dir=cache, output_dir=output, device='cpu',
                                   head_epochs=1, head_batch_size=64, head_seed=1024,
                                   save_ml_models=True, trust_legacy_cache=False)
            pipelines = [make_pipeline(StandardScaler(), Ridge(alpha=i + 1)) for i in range(7)]
            with ExitStack() as fixture:
                fixture.enter_context(threadpool_limits(limits=1))
                fixture.enter_context(redirect_stdout(io.StringIO()))
                for name in ('DEVICE', 'DATA_DIR', 'OUTPUT_DIR', 'CHECKPOINT_DIR'):
                    fixture.enter_context(patch.object(base.Config, name, getattr(base.Config, name)))
                fixture.enter_context(patch.object(base, 'MODEL_NAMES', base.MODEL_NAMES.copy()))
                feature_lookup = fixture.enter_context(patch.object(
                    base, 'get_offline_features', wraps=base.get_offline_features))
                epoch_selection = fixture.enter_context(patch.object(
                    base, 'select_epoch_without_outer_holdout', return_value=(1, 0.0)))
                fixture.enter_context(patch.object(base, 'transform_data', side_effect=record_test_order))
                fixture.enter_context(patch.object(core, 'make_fixed_ml_pipelines', return_value=pipelines))
                core.run(args)

            self.assertEqual([call.args[1] for call in feature_lookup.call_args_list], list(inputs))
            self.assertEqual(epoch_selection.call_count, 5 * len(base.Config.SEEDS))
            self.assertEqual(test_order, [list(range(len(smiles)))] * 5)
            metadata = json.loads((output / 'run_metadata.json').read_text(encoding='utf-8'))
            self.assertTrue(metadata['slsqp_success'])
            self.assertTrue(metadata['feature_networks_retrained'])
            self.assertEqual(metadata['model_name'], 'M3T-Ensemble')
            self.assertEqual(metadata['prediction_type'], 'm3t_ensemble')
            self.assertEqual(metadata['evaluation_input'], 'test.csv')
            self.assertEqual(metadata['head_seed'], 1024)
            self.assertEqual(metadata['fixed_regularization']['scope'], 'same_across_folds')
            self.assertEqual([entry['fold'] for entry in metadata['folds']], [1, 2, 3, 4, 5])
            self.assertEqual(set(metadata['input_sha256']), set(inputs))
            for split in ('val', 'combined_test'):
                self.assertFalse((output / f'{split}_predictions.csv').exists())

            predictions = pd.read_csv(output / 'test_predictions.csv')
            self.assertEqual(predictions['SMILES'].tolist(), smiles)
            np.testing.assert_allclose(predictions['y_true'], labels)
            with np.load(output / 'test_arrays.npz', allow_pickle=False) as arrays:
                self.assertEqual(arrays['test_candidates'].shape, (len(smiles), 8))
                self.assertAlmostEqual(arrays['weights'].sum(), 1.0)
                np.testing.assert_allclose(predictions['y_pred'], arrays['test_candidates'] @ arrays['weights'])
            with np.load(output / 'cross_fitted_arrays.npz', allow_pickle=False) as arrays:
                self.assertEqual(arrays['oof_candidates'].shape, (80, 8))
                self.assertEqual(arrays['test_candidates'].shape, (len(smiles), 8))
                np.testing.assert_allclose(arrays['ensemble_test'], predictions['y_pred'])
                weights = pd.read_csv(output / 'ensemble_weights.csv')
                self.assertEqual(weights['model'].tolist(), metadata['candidate_names'])
                np.testing.assert_allclose(weights['weight'], arrays['weights'])
                errors = arrays['oof_candidates'] - arrays['y_train'][:, None]
                np.testing.assert_allclose(weights['oof_mse'], np.mean(errors ** 2, axis=0))
            metrics = pd.read_csv(output / 'test_metrics.csv').set_index('model')
            self.assertEqual(metrics.loc['M3T-Ensemble', 'n'], len(smiles))
            self.assertAlmostEqual(metrics.loc['M3T-Ensemble', 'MSE'],
                                   float(np.mean((labels - predictions['y_pred']) ** 2)))
