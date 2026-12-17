"""CPU replay checks of the actual published 640-feature inference entry.

The seven small sklearn fixture estimators are fitted, but all neural weights
are random checkpoints. No research data, model download or neural training.
"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
REPO = Path(__file__).resolve().parents[1]
CODE = REPO / 'model_640'
sys.path.insert(0, str(CODE))

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import main_model as base
from concat_head import ConcatMLP
from prepare_data import prepare, sha256
from fixed_regularization import make_fixed_ml_pipelines
from run import ordered_smiles_hash

spec = importlib.util.spec_from_file_location('current_inference_under_test', CODE / 'predict_new.py')
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)
ORDER = ['ConcatMLP_640', 'Ridge', 'Bayes', 'Elastic', 'GBR', 'RF', 'ET', 'KNN']


def fixture_estimators():
    """Preserve every actual estimator class; lighten only fixture settings."""
    models = [clone(p) for p in make_fixed_ml_pipelines()]
    models[1].set_params(model__max_iter=30)
    models[3].set_params(model__max_iter=3, model__min_samples_leaf=2, model__max_depth=2)
    for model in models[4:6]:
        model.set_params(model__n_estimators=3, model__max_depth=2, model__n_jobs=1)
    return models


class ThreeDimensionalPreprocessingTests(unittest.TestCase):
    def test_invalid_3d_rows_bypass_transform_and_keep_zeros(self):
        continuous = np.array([[0.] * 22, [2.] * 22, [0.] * 22, [4.] * 22], dtype=np.float32)
        flags = np.array([0, 1, 0, 1], dtype=np.float32)
        desc3d = np.column_stack((continuous, flags))
        simple = np.arange(4, dtype=np.float32).reshape(-1, 1)
        raw = (simple, simple, simple, simple, desc3d)
        phys_scaler = StandardScaler().fit(simple)
        fitted = StandardScaler().fit(continuous[flags == 1])
        desc_scaler = Mock(wraps=fitted)
        indices = np.array([3, 0, 1, 2])
        result = base.transform_data(raw, indices, phys_scaler, desc_scaler)[4]

        desc_scaler.transform.assert_called_once()
        np.testing.assert_array_equal(desc_scaler.transform.call_args.args[0], continuous[flags == 1])
        expected = fitted.transform(continuous)
        expected[flags == 0] = 0
        np.testing.assert_array_equal(result, np.column_stack((expected, flags))[indices])

        desc_scaler.reset_mock()
        invalid_raw = (*raw[:4], np.zeros_like(desc3d))
        result = base.transform_data(invalid_raw, indices, phys_scaler, desc_scaler)[4]
        desc_scaler.transform.assert_not_called()
        np.testing.assert_array_equal(result, np.zeros_like(desc3d))


class CurrentModelReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.parent = tempfile.TemporaryDirectory(prefix='m3t_release_')
        cls.root = Path(cls.parent.name)
        cls.run_dir = cls.root / 'run'
        cls.run_dir.mkdir()
        cls.cache = cls.root / 'cache'
        cls.cache.mkdir()
        cls.input_csv = cls.root / 'molecules.csv'
        smiles = ['C', 'CC', 'CCC', 'O', 'CO', 'CCO', 'N']
        pd.DataFrame({'Canonical SMILES': smiles, 'sample_id': range(7)}).to_csv(cls.input_csv, index=False)
        rng = np.random.default_rng(42)
        dims = [384, 10, 167, 1024, 23]
        raw_fit = tuple(rng.normal(0, .2, size=(40, dim)).astype('float32') for dim in dims)
        raw_new = tuple(rng.normal(0, .2, size=(7, dim)).astype('float32') for dim in dims)
        raw_fit[-1][:, -1] = 1
        raw_new[-1][:, -1] = 1
        signature = ordered_smiles_hash(smiles)
        cache_file = cls.cache / f'{base.Config.CACHE_VERSION}_predict_{signature[:16]}.pt'
        torch.save(raw_new, cache_file)
        cls.cache_stamp = Path(str(cache_file) + '.provenance.json')
        cls.cache_stamp.write_text(json.dumps({'ordered_smiles_sha256': signature, 'rows': 7,
            'chemberta_model': base.Config.CHEMBERTA_MODEL, 'cache_version': base.Config.CACHE_VERSION}), encoding='utf-8')
        cls.weights = np.array([.28, .12, .07, .09, .11, .06, .08, .19])
        cls.expected = np.zeros((7, 8), dtype=np.float64)
        cls.records = []
        base.Config.DEVICE = torch.device('cpu')
        y = np.linspace(1., 5., 40)
        for fold, (train, held) in enumerate(KFold(5, shuffle=True, random_state=42).split(y), 1):
            loc = cls.run_dir / 'saved_run/MSformer3DMLP' / f'fold_{fold}'
            loc.mkdir(parents=True)
            phys, desc, label = base.fit_fold_preprocessors(raw_fit, train, y)
            joblib.dump({'phys_scaler': phys, 'desc_scaler': desc, 'label_transformer': label,
                         'outer_train_indices': train, 'outer_oof_indices': held}, loc / 'preprocessors.joblib')
            fit_data = base.transform_data(raw_fit, train, phys, desc)
            new_data = base.transform_data(raw_new, np.arange(7), phys, desc)
            nets = []
            for seed in base.Config.SEEDS:
                torch.manual_seed(seed + 100 * fold)
                net = base.MSformer3DMLP(base.Config)
                net.eval()
                nets.append(net)
                torch.save(net.state_dict(), loc / f'seed_{seed}_epoch_1.pth')
            fit_features, _ = base.extract_features_predictions(base.make_loader(fit_data), nets, label)
            new_features, _ = base.extract_features_predictions(base.make_loader(new_data), nets, label)
            torch.manual_seed(1024)
            head = ConcatMLP()
            head.eval()
            torch.save({'state_dict': head.state_dict(), 'architecture': [640, 256, 128, 1],
                        'fold': fold, 'seed': 1024, 'head_seed_rule': 'fixed_per_fold', 'epochs': 50,
                        'base_seed_order': list(base.Config.SEEDS)}, cls.run_dir / f'concat_head_fold_{fold}.pth')
            target = label.transform(y[train, None]).ravel()
            with threadpool_limits(limits=1):
                models = [model.fit(fit_features, target) for model in fixture_estimators()]
            joblib.dump(models, cls.run_dir / f'fold_{fold}_traditional_models.joblib')
            with torch.inference_mode():
                head_transformed = head(torch.from_numpy(new_features.astype('float32'))).numpy()
            # Independent reference restores each fold before averaging.
            columns = [label.inverse_transform(head_transformed[:, None]).ravel()]
            columns += [label.inverse_transform(np.asarray(model.predict(new_features))[:, None]).ravel()
                        for model in models]
            cls.expected += np.column_stack(columns) / 5
            cls.records.append({'fold': fold, 'selected_epochs': {str(seed): 1 for seed in base.Config.SEEDS},
                                'head_seed': 1024, 'head_seed_rule': 'fixed_per_fold', 'head_epochs': 50})
        assert np.isfinite(cls.expected).all()
        cls.metadata_path = cls.run_dir / 'run_metadata.json'
        cls.metadata = {'model_type': 'frozen_concat_mlp_640', 'prediction_type': 'm3t_ensemble',
                        'model_name': 'M3T-Ensemble',
                        'architecture': [640, 256, 128, 1], 'base_run_dir': None,
                        'traditional_models_saved': True, 'base_seeds': list(base.Config.SEEDS),
                        'head_seed_base': 1024, 'head_seed': 1024, 'head_seed_rule': 'fixed_per_fold',
                        'head_epochs_fixed': 50,
                        'candidate_names': ORDER, 'folds': cls.records}
        cls.metadata_path.write_text(json.dumps(cls.metadata), encoding='utf-8')
        cls.weights_path = cls.run_dir / 'ensemble_weights.csv'
        pd.DataFrame({'model': ORDER, 'weight': cls.weights}).to_csv(cls.weights_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.parent.cleanup()

    def invoke(self, output, extra=()):
        args = ['predict_new.py', '--run-dir', str(self.run_dir), '--input-csv', str(self.input_csv),
                '--output-csv', str(output), '--cache-dir', str(self.cache), '--device', 'cpu', *extra]
        original = base.get_offline_features
        with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
            try:
                inference.main()
            finally:
                base.get_offline_features = original

    def test_default_m3t_reloads_all_folds_and_seven_estimator_classes(self):
        output = self.root / 'default.csv'
        self.invoke(output)
        actual = pd.read_csv(output)
        self.assertEqual(actual['sample_id'].tolist(), list(range(7)))
        self.assertEqual([c for c in actual if c.startswith('pred_')],
                         ['pred_' + name for name in ORDER] + ['pred_pLD50'])
        np.testing.assert_allclose(actual[['pred_' + n for n in ORDER]], self.expected, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(actual['pred_pLD50'], self.expected @ self.weights, rtol=1e-6, atol=1e-7)
        self.assertGreater(np.max(np.abs(self.expected @ self.weights - self.expected[:, 0])), .01)

    def test_root_prediction_launcher_uses_m3t_default(self):
        output = self.root / 'root_predictions.csv'
        p = subprocess.run([sys.executable, str(REPO / 'predict.py'), '--run-dir', str(self.run_dir),
                            '--input-csv', str(self.input_csv), '--output-csv', str(output),
                            '--cache-dir', str(self.cache), '--device', 'cpu'],
                           cwd=self.root, capture_output=True, text=True, timeout=90)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        actual = pd.read_csv(output)
        self.assertIn('pred_KNN', actual)
        np.testing.assert_allclose(actual['pred_pLD50'], self.expected @ self.weights, rtol=1e-6, atol=1e-7)

    def test_legacy_prediction_artifacts_still_replay(self):
        metadata = dict(self.metadata, prediction_type='dynamic_slsqp')
        metadata.pop('model_name')
        before = self.metadata_path.read_bytes()
        old_weights = self.run_dir / 'dynamic_weights.csv'
        old_weights.write_bytes(self.weights_path.read_bytes())
        self.metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
        try:
            output = self.root / 'legacy_predictions.csv'
            self.invoke(output, ['--strategy', 'dynamic'])
            np.testing.assert_allclose(pd.read_csv(output)['pred_pLD50'], self.expected @ self.weights,
                                       rtol=1e-6, atol=1e-7)
        finally:
            self.metadata_path.write_bytes(before)
            old_weights.unlink()

    def test_concat_reference_is_explicit_and_does_not_require_ml(self):
        before = self.metadata_path.read_bytes()
        self.metadata_path.write_text(json.dumps(dict(self.metadata, traditional_models_saved=False)), encoding='utf-8')
        try:
            with self.assertRaisesRegex(FileNotFoundError, 'save-ml-models'):
                self.invoke(self.root / 'missing_ml.csv')
            output = self.root / 'concat.csv'
            self.invoke(output, ['--strategy', 'concatmlp'])
            actual = pd.read_csv(output)
            self.assertNotIn('pred_KNN', actual)
            np.testing.assert_allclose(actual['pred_pLD50'], self.expected[:, 0], rtol=1e-6, atol=1e-7)
        finally:
            self.metadata_path.write_bytes(before)

    def test_rejects_candidate_order_and_invalid_weight_simplex(self):
        before = self.metadata_path.read_bytes()
        self.metadata_path.write_text(json.dumps(dict(self.metadata, candidate_names=ORDER[::-1])), encoding='utf-8')
        try:
            with self.assertRaisesRegex(ValueError, 'candidate names or order'):
                self.invoke(self.root / 'bad_order.csv')
        finally:
            self.metadata_path.write_bytes(before)
        original = self.weights_path.read_bytes()
        for bad in [np.array([-.1, .1, .1, .1, .1, .1, .1, .5]), self.weights * .5, np.full(8, np.nan)]:
            pd.DataFrame({'model': ORDER, 'weight': bad}).to_csv(self.weights_path, index=False)
            try:
                with self.assertRaisesRegex(ValueError, 'Invalid saved ensemble weights'):
                    self.invoke(self.root / 'bad_weights.csv')
            finally:
                self.weights_path.write_bytes(original)

    def test_rejects_cache_order_mismatch_and_output_overwrite(self):
        before = self.cache_stamp.read_bytes()
        wrong = json.loads(before)
        wrong['ordered_smiles_sha256'] = ordered_smiles_hash(['different'])
        self.cache_stamp.write_text(json.dumps(wrong), encoding='utf-8')
        try:
            with self.assertRaisesRegex(ValueError, 'Cache provenance mismatch'):
                self.invoke(self.root / 'bad_cache.csv')
        finally:
            self.cache_stamp.write_bytes(before)
        output = self.root / 'existing.csv'
        output.write_text('keep this', encoding='utf-8')
        with self.assertRaises(FileExistsError):
            self.invoke(output)
        self.assertEqual(output.read_text('utf-8'), 'keep this')

    def test_actual_slsqp_keeps_all_eight_and_satisfies_constraints(self):
        before = list(base.MODEL_NAMES)
        base.MODEL_NAMES[:] = ORDER
        base.artifact_context(self.root / 'slsqp', 'test', 'ensemble')
        y = np.linspace(1., 4., 24)
        columns = np.column_stack([y + .1 * np.sin(y + i) for i in range(8)])
        columns[:, -1] += 100
        try:
            weights, mse, kept, result = base.optimize_weights(columns, y)
            self.assertTrue(result.success, result.message)
            self.assertEqual(list(kept), list(range(8)))
            self.assertGreater(mse[-1], 9000)
            self.assertTrue(np.isfinite(weights).all())
            self.assertGreaterEqual(float(weights.min()), -1e-8)
            self.assertAlmostEqual(float(weights.sum()), 1., places=8)
        finally:
            base.MODEL_NAMES[:] = before


class TrainingEntryPolicyTests(unittest.TestCase):
    @staticmethod
    def load_entry():
        entry_spec = importlib.util.spec_from_file_location('training_entry_under_test', REPO / 'run.py')
        entry = importlib.util.module_from_spec(entry_spec)
        entry_spec.loader.exec_module(entry)
        return entry

    def test_root_training_help_documents_fresh_training(self):
        p = subprocess.run([sys.executable, str(REPO / 'run.py'), '--help'],
                           cwd=REPO, capture_output=True, text=True, timeout=90)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        for arg in ['--head-epochs', '--head-seed', '--save-ml-models', 'test.csv', 'train.csv']:
            self.assertIn(arg, p.stdout)
        self.assertNotIn('--base-run-dir', p.stdout)
        self.assertNotIn('combined_test.csv', p.stdout)
        self.assertIn('from scratch', p.stdout)

    def test_discontinued_training_option_never_loads_entry(self):
        entry = self.load_entry()
        common = ['--data-dir', 'data', '--cache-dir', 'cache', '--output-dir', 'output']
        for extra in [['--base-run-dir', ''], ['--base-run-dir', '   '], ['--base-run-dir', 'original_25']]:
            with self.subTest(base_run_option=extra):
                with patch.object(entry.runpy, 'run_path') as loader, redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        entry.main(common + extra)
                    self.assertEqual(caught.exception.code, 2)
                    loader.assert_not_called()

    def test_training_calls_core_once_with_recorded_defaults(self):
        entry = self.load_entry()
        calls = []

        def downstream(args):
            calls.append(args)
            return 'fixture did not train'

        command = ['--data-dir', 'fixed_data', '--cache-dir', 'raw_cache', '--output-dir', 'new_run',
                   '--save-ml-models', '--device', 'cpu', '--trust-legacy-cache']
        with patch.object(entry.runpy, 'run_path', return_value={'run': downstream}) as loader:
            self.assertEqual(entry.main(command), 'fixture did not train')
        self.assertEqual(len(calls), 1)
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(Path(loader.call_args.args[0]).resolve(), (CODE / '03_main.py').resolve())
        self.assertNotEqual(loader.call_args.kwargs['run_name'], '__main__')
        args = calls[0]
        self.assertFalse(hasattr(args, 'base_run_dir'))
        self.assertEqual((args.head_epochs, args.head_batch_size, args.head_seed), (50, 64, 1024))
        self.assertEqual((args.data_dir, args.cache_dir, args.output_dir), ('fixed_data', 'raw_cache', 'new_run'))
        self.assertEqual(args.device, 'cpu')
        self.assertTrue(args.save_ml_models and args.trust_legacy_cache)
        self.assertTrue(callable(entry.configure_cache) and callable(entry.ordered_smiles_hash))


class PreparationReleaseTests(unittest.TestCase):
    def test_preparation_is_deterministic_and_disjoint(self):
        smiles = ['C','CC','CCC','CCCC','CCCCC','CCCCCC','O','CO','CCO','CCCO','N','CN','CCN','CCCN',
                  'C#N','CC#N','C=C','CC=C','C#C','CC#C','c1ccccc1','c1ccncc1','C1CCCCC1','C1CCOC1',
                  'CC(=O)O','CC(=O)N','Cl','Br','P','S','CS','CCS','CCCl','CCBr','C(F)(F)F','CC(F)F','C=O','CC=O']
        with tempfile.TemporaryDirectory(prefix='prep_release_') as temp:
            root = Path(temp)
            raw = root / 'raw.csv'
            pd.DataFrame({'Canonical SMILES': smiles + [smiles[0], None, 'invalid'],
                          'mouse_intravenous_LD50': list(np.linspace(1, 5, len(smiles))) + [1, 2, 3]}).to_csv(raw, index=False)
            left, right = prepare(raw, root / 'a'), prepare(raw, root / 'b')
            self.assertEqual(left['splits'], right['splits'])
            self.assertEqual(set(left['splits']), {'train', 'test'})
            self.assertFalse((root / 'a' / 'val.csv').exists())
            self.assertFalse((root / 'a' / 'combined_test.csv').exists())
            cleaned = pd.read_csv(root / 'a' / 'cleaned_sim080.csv')
            expected_train, held = train_test_split(cleaned, test_size=0.2, random_state=42)
            # Regression check against the published ordering without using study data.
            first, second = train_test_split(held, test_size=0.5, random_state=42)
            expected_test = pd.concat([first, second], ignore_index=True)
            sets = []
            for name, expected in [('train', expected_train), ('test', expected_test)]:
                path = root / 'a' / f'{name}.csv'
                self.assertEqual(path.read_bytes(), (root / 'b' / path.name).read_bytes())
                self.assertEqual(left['splits'][name], {'rows': len(expected), 'sha256': sha256(path)})
                saved = pd.read_csv(path)
                pd.testing.assert_frame_equal(saved, expected.reset_index(drop=True))
                sets.append(set(saved['Canonical SMILES']))
            self.assertFalse(sets[0] & sets[1])
            self.assertEqual(sets[0] | sets[1], set(cleaned['Canonical SMILES']))
            with self.assertRaises(FileExistsError):
                prepare(raw, root / 'a')

    def test_existing_test_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix='prep_existing_') as temp:
            out = Path(temp)
            existing = out / 'test.csv'
            existing.write_bytes(b'original test data')
            with self.assertRaises(FileExistsError):
                prepare(out / 'nonexistent.csv', out)
            self.assertEqual(existing.read_bytes(), b'original test data')


if __name__ == '__main__':
    unittest.main(verbosity=2)
