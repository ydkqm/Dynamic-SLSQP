#!/usr/bin/env python3
"""Replay-gated conformer sensitivity for the saved Dynamic-SLSQP 640 model.

The first candidate is ConcatMLP-640, never a mean of the five feature-network
outputs. Saved estimators are loaded by default. Explicit recovery may refit
missing downstream estimators using only their original fold-training rows;
the complete eight-candidate replay must pass before conformers are generated.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdMolDescriptors
from sklearn.base import clone
from sklearn.model_selection import KFold

RDLogger.DisableLog('rdApp.*')
CODE_NAMES = ['ConcatMLP_640', 'Ridge', 'Bayes', 'Elastic', 'GBR', 'RF', 'ET', 'KNN']
DISPLAY_NAMES = ['ConcatMLP-640', 'Ridge', 'Bayesian Ridge', 'ElasticNet', 'HGBR', 'RF', 'ET', 'KNN']
SEEDS = [42, 1024, 2026, 8888, 9999]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def ordered_smiles_hash(smiles):
    return hashlib.sha256(json.dumps([str(x) for x in smiles], ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def validate_candidates(meta, weights_frame):
    if meta.get('model_type') != 'frozen_concat_mlp_640' or meta.get('prediction_type') != 'dynamic_slsqp':
        raise ValueError('Expected the current frozen_concat_mlp_640 Dynamic-SLSQP model.')
    if meta.get('architecture') != [640, 256, 128, 1] or meta.get('base_seeds') != SEEDS:
        raise ValueError('Architecture or base-seed order differs from the specified main model.')
    if meta.get('head_epochs_fixed') != 50 or meta.get('head_batch_size') != 64:
        raise ValueError('Expected the specified fixed 50-epoch, batch-size-64 ConcatMLP-640 training protocol.')
    if meta.get('candidate_names') != CODE_NAMES or weights_frame['model'].tolist() != CODE_NAMES:
        raise ValueError('Expected ConcatMLP-640 followed by the seven regressors in the saved order.')
    w = weights_frame['weight'].to_numpy(float)
    if not np.isfinite(w).all() or np.min(w) < -1e-8 or not np.isclose(w.sum(), 1, atol=1e-8):
        raise ValueError('Invalid saved SLSQP weights.')
    return w


def check_replay(reconstructed, expected, tolerance):
    reconstructed, expected = np.asarray(reconstructed, float), np.asarray(expected, float)
    if reconstructed.shape != expected.shape or reconstructed.ndim != 2 or reconstructed.shape[1] != 8:
        raise ValueError('Invalid replay candidate shapes.')
    if not np.isfinite(reconstructed).all() or not np.isfinite(expected).all():
        raise ValueError('Non-finite replay candidates.')
    errors = np.max(np.abs(reconstructed - expected), axis=0)
    if float(errors.max()) > tolerance:
        raise RuntimeError(f'Candidate replay failed: max={errors.max():.9g}, tolerance={tolerance:.9g}. '
                           'No conformer sensitivity result is valid; inspect model artifacts and environment.')
    return errors


def isolated_descriptor(mol_h, conf_id):
    selected = Chem.Mol(mol_h)
    conf = Chem.Conformer(selected.GetConformer(int(conf_id)))
    selected.RemoveAllConformers()
    selected.AddConformer(conf, assignId=True)
    scalar = [
        Descriptors3D.Asphericity(selected, confId=0), Descriptors3D.Eccentricity(selected, confId=0),
        Descriptors3D.InertialShapeFactor(selected, confId=0), Descriptors3D.NPR1(selected, confId=0),
        Descriptors3D.NPR2(selected, confId=0), Descriptors3D.PMI1(selected, confId=0),
        Descriptors3D.PMI2(selected, confId=0), Descriptors3D.PMI3(selected, confId=0),
        Descriptors3D.RadiusOfGyration(selected, confId=0), Descriptors3D.SpherocityIndex(selected, confId=0),
    ]
    values = np.asarray(scalar + list(rdMolDescriptors.GetUSR(selected, confId=0)), dtype=np.float32)
    if values.shape != (22,) or not np.isfinite(values).all():
        raise ValueError('Invalid 22-dimensional continuous conformer descriptor vector.')
    return np.r_[values, np.float32(1)]


def generate_conformers(smiles, count, seed, threads=1):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError('Invalid selected SMILES.')
    mol_h = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.maxIterations = 1000
    params.pruneRmsThresh = 0.5
    params.useRandomCoords = True
    params.numThreads = int(threads)
    ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=int(count), params=params))
    if not ids:
        return []
    mmff = bool(AllChem.MMFFHasAllMoleculeParams(mol_h))
    try:
        if mmff:
            optimization = AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=int(threads),
                                                            maxIters=500, mmffVariant='MMFF94s')
            force_field = 'MMFF94s'
        elif AllChem.UFFHasAllMoleculeParams(mol_h):
            optimization = AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=int(threads), maxIters=500)
            force_field = 'UFF'
        else:
            return []
    except (RuntimeError, ValueError):
        return []
    rows = []
    for pos, cid in enumerate(ids):
        try:
            status, energy = optimization[pos]
            desc = isolated_descriptor(mol_h, cid)
            if np.isfinite(float(energy)):
                rows.append({'conf_id': int(cid), 'energy': float(energy), 'descriptor': desc,
                             'optimization_status': int(status), 'force_field': force_field})
        except (ValueError, RuntimeError, IndexError):
            continue
    return sorted(rows, key=lambda x: x['energy'])


def conformer_input(raw_test, row, descriptors, phys_scaler, desc_scaler):
    desc = np.asarray(descriptors, dtype=np.float32).copy()
    if desc.ndim != 2 or desc.shape[1] != 23 or not np.isfinite(desc).all():
        raise ValueError('Expected finite (n_conformers, 23) raw descriptors.')
    desc[:, :22] = desc_scaler.transform(desc[:, :22])
    desc[desc[:, -1] < 0.5, :22] = 0
    n = len(desc)
    return (np.repeat(raw_test[0][row:row + 1], n, axis=0),
            np.repeat(phys_scaler.transform(raw_test[1][row:row + 1]), n, axis=0),
            np.repeat(raw_test[2][row:row + 1], n, axis=0),
            np.repeat(raw_test[3][row:row + 1], n, axis=0), desc)


def load_raw(base, frame, split, cache_dir, trust_legacy):
    import torch
    path = Path(cache_dir) / f'{base.Config.CACHE_VERSION}_{split}.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Required existing cache is missing: {path}. Feature extraction is not rerun here.')
    stamp = Path(str(path) + '.provenance.json')
    expected = {'ordered_smiles_sha256': ordered_smiles_hash(frame[base.Config.SMILES_COL]),
                'rows': len(frame), 'chemberta_model': base.Config.CHEMBERTA_MODEL,
                'cache_version': base.Config.CACHE_VERSION}
    if stamp.is_file():
        if json.loads(stamp.read_text(encoding='utf-8')) != expected:
            raise ValueError(f'Cache provenance mismatch: {path}')
    elif not trust_legacy:
        raise ValueError('Legacy cache has no ordered-SMILES provenance; independently verify its origin/order '
                         'before explicitly supplying --trust-legacy-cache.')
    raw = torch.load(path, map_location='cpu', weights_only=False)
    if len(raw) != 5:
        raise ValueError('Expected five raw feature arrays.')
    for arr, dim in zip(raw, [384, 10, 167, 1024, 23]):
        if np.asarray(arr).shape != (len(frame), dim) or not np.isfinite(arr).all():
            raise ValueError(f'Wrong cache shape or non-finite features in {path}')
    return tuple(np.asarray(x) for x in raw)


class FoldPredictor:
    def __init__(self, args, base, heads, metadata, raw_train, y_train, fold, recovery):
        import torch
        self.base, self.heads = base, heads
        self.fold, self.device = fold, base.Config.DEVICE
        run = Path(args.run_dir)
        prep_path = run / 'saved_run' / 'MSformer3DMLP' / f'fold_{fold}' / 'preprocessors.joblib'
        self.prep = joblib.load(prep_path)
        if self.prep.get('training_target') != 'Yeo-Johnson, standardize=True':
            raise ValueError('Unexpected target transform in the saved main model.')
        tr, oo = list(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(len(y_train))))[fold - 1]
        if not np.array_equal(self.prep['outer_train_indices'], tr) or not np.array_equal(self.prep['outer_oof_indices'], oo):
            raise ValueError('Saved fold indices differ from the specified five-fold split.')
        self.transformer = self.prep['label_transformer']
        rec = next(x for x in metadata['folds'] if int(x['fold']) == fold)
        if int(rec['head_epochs']) != 50:
            raise ValueError('Each saved main-model ConcatMLP-640 must have been trained for 50 epochs.')
        original = Path(args.base_run_dir or metadata.get('base_run_dir') or run)
        self.networks = []
        for seed in SEEDS:
            epoch = int(rec['selected_epochs'][str(seed)])
            path = original / 'saved_run' / 'MSformer3DMLP' / f'fold_{fold}' / f'seed_{seed}_epoch_{epoch}.pth'
            net = base.MSformer3DMLP(base.Config).to(self.device)
            net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True), strict=True)
            net.eval()
            for param in net.parameters():
                param.requires_grad_(False)
            self.networks.append(net)
        recovery.mkdir(parents=True, exist_ok=True)
        head_path, ml_path = run / f'concat_head_fold_{fold}.pth', run / f'fold_{fold}_traditional_models.joblib'
        recovery_head = recovery / head_path.name
        recovery_ml = recovery / ml_path.name
        if not head_path.is_file() and recovery_head.is_file():
            head_path = recovery_head
        if not ml_path.is_file() and recovery_ml.is_file():
            ml_path = recovery_ml
        needs_head, needs_ml = not head_path.is_file(), not ml_path.is_file()
        if (needs_head or needs_ml) and not args.refit_missing_estimators:
            raise FileNotFoundError('The saved main model lacks downstream estimators. Rerun the main experiment '
                                    'with --save-ml-models, or explicitly request --refit-missing-estimators. '
                                    'Any recovered estimators must pass candidate replay.')
        if needs_head or needs_ml:
            transformed = base.transform_data(raw_train, tr, self.prep['phys_scaler'], self.prep['desc_scaler'])
            x_train, _ = base.extract_features_predictions(base.make_loader(transformed), self.networks, self.transformer)
            y_scaled = self.transformer.transform(y_train[tr].reshape(-1, 1)).ravel()
            if needs_head:
                print(f'fold {fold}/5: recovering ConcatMLP-640 using training rows only', flush=True)
                head = heads.fit_head(x_train, y_scaled, int(rec['head_seed']), self.device,
                                      epochs=int(rec['head_epochs']), batch_size=int(metadata['head_batch_size']))
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                            'architecture': [640, 256, 128, 1], 'base_seed_order': SEEDS,
                            'seed': int(rec['head_seed']), 'epochs': int(rec['head_epochs'])}, recovery_head)
                head_path = recovery_head
                del head
            if needs_ml:
                print(f'fold {fold}/5: recovering seven regressors using training rows only', flush=True)
                classical = [clone(x).fit(x_train, y_scaled) for x in base.make_ml_pipelines()]
                joblib.dump(classical, recovery_ml, compress=3)
                ml_path = recovery_ml
                del classical
            del x_train, y_scaled, transformed
        saved = torch.load(head_path, map_location=self.device, weights_only=True)
        if saved['architecture'] != [640, 256, 128, 1] or saved['base_seed_order'] != SEEDS:
            raise ValueError('Saved ConcatMLP-640 has an unexpected architecture or seed order.')
        if int(saved['seed']) != int(rec['head_seed']) or int(saved['epochs']) != int(rec['head_epochs']):
            raise ValueError('Saved ConcatMLP-640 training identity does not match the main run.')
        self.head = heads.ConcatMLP().to(self.device)
        self.head.load_state_dict(saved['state_dict'], strict=True)
        self.head.eval()
        self.classical = joblib.load(ml_path)
        if len(self.classical) != 7:
            raise ValueError('Expected the seven saved traditional regressors.')
        self.recovered = {'fold': fold, 'head_recovered': bool(needs_head), 'traditional_recovered': bool(needs_ml)}

    def predict_transformed_inputs(self, data):
        features, _unused_seed_predictions = self.base.extract_features_predictions(
            self.base.make_loader(data), self.networks, self.transformer)
        if features.shape != (len(data[0]), 640):
            raise ValueError('Expected the five 128-dimensional representations concatenated into 640 dimensions.')
        cols = [self.heads.predict_head(self.head, features, self.transformer, self.device)]
        cols.extend(self.base.predict_ml_pld50(x, features, self.transformer) for x in self.classical)
        out = np.column_stack(cols)
        if out.shape != (len(features), 8) or not np.isfinite(out).all():
            raise ValueError('Invalid eight-candidate prediction matrix.')
        return out

    def predict_raw_rows(self, raw, rows):
        data = self.base.transform_data(raw, rows, self.prep['phys_scaler'], self.prep['desc_scaler'])
        return self.predict_transformed_inputs(data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code-dir', required=True)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--base-run-dir')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--trust-legacy-cache', action='store_true')
    p.add_argument('--refit-missing-estimators', action='store_true')
    p.add_argument('--max-molecules', type=int, default=20)
    p.add_argument('--min-rotatable-bonds', type=int, default=6)
    p.add_argument('--conformers', type=int, default=10)
    p.add_argument('--selection-seed', type=int, default=20261031)
    p.add_argument('--replay-tolerance', type=float, default=2e-5)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args(argv)
    if min(args.max_molecules, args.conformers, args.threads) < 1 or args.replay_tolerance <= 0:
        raise ValueError('Counts, threads and replay tolerance must be positive.')
    out, run, data_dir = Path(args.output_dir).resolve(), Path(args.run_dir).resolve(), Path(args.data_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Choose an empty output directory; failed replay diagnostics must be retained.')
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(out / '.mplconfig'))
    os.environ.setdefault('JOBLIB_TEMP_FOLDER', str(out / '.joblib_tmp'))
    sys.path.insert(0, str(Path(args.code_dir).resolve()))
    import torch
    base, heads = importlib.import_module('main_model'), importlib.import_module('concat_head')
    if any(Path(x.__file__).resolve().parent != Path(args.code_dir).resolve() for x in (base, heads)):
        raise ValueError('The imported main-model code does not come from --code-dir.')
    base.Config.DEVICE = torch.device(args.device)
    torch.set_num_threads(args.threads)
    meta = json.loads((run / 'run_metadata.json').read_text(encoding='utf-8'))
    weights = validate_candidates(meta, pd.read_csv(run / 'dynamic_weights.csv'))
    frames = {s: pd.read_csv(data_dir / f'{s}.csv') for s in ['train', 'test']}
    for split, frame in frames.items():
        if sha256(data_dir / f'{split}.csv') != meta['input_sha256'][split]:
            raise ValueError(f'{split} data bytes/order differ from the main run.')
        if not {base.Config.SMILES_COL, base.Config.LABEL_COL}.issubset(frame):
            raise ValueError('Input column mismatch.')
    train, test = frames['train'], frames['test']
    raw = {s: load_raw(base, f, s, args.cache_dir, args.trust_legacy_cache) for s, f in frames.items()}
    with np.load(run / 'cross_fitted_arrays.npz', allow_pickle=False) as a:
        expected = np.asarray(a['test_candidates'], float)
        if expected.shape != (len(test), 8) or not np.allclose(a['weights'], weights, atol=1e-12):
            raise ValueError('Saved test candidates or SLSQP weight identity mismatch.')
        if not np.array_equal(a['y_train'], train[base.Config.LABEL_COL].to_numpy(float)) or not np.array_equal(a['y_test'], test[base.Config.LABEL_COL].to_numpy(float)):
            raise ValueError('Saved targets differ from current data.')
        if not np.allclose(a['dynamic_test'], expected @ weights, atol=1e-10, rtol=1e-10):
            raise ValueError('Saved final predictions do not reproduce the saved weights and candidates.')
    y_train = train[base.Config.LABEL_COL].to_numpy(float)
    eligible = []
    for i, smi in enumerate(test[base.Config.SMILES_COL].astype(str)):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and Descriptors.NumRotatableBonds(mol) >= args.min_rotatable_bonds and raw['test'][4][i, -1] > .5:
            eligible.append(i)
    if not eligible:
        raise RuntimeError('No eligible flexible molecules.')
    chosen = np.sort(np.random.default_rng(args.selection_seed).choice(
        eligible, size=min(args.max_molecules, len(eligible)), replace=False))
    replay = np.zeros((len(chosen), 8), float)
    recovery = out / 'recovered_estimators'
    recovery_report = []
    for fold in range(1, 6):
        print(f'Original-conformer replay: fold {fold}/5', flush=True)
        predictor = FoldPredictor(args, base, heads, meta, raw['train'], y_train, fold, recovery)
        replay += predictor.predict_raw_rows(raw['test'], chosen) / 5
        recovery_report.append(predictor.recovered)
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    replay_rows = pd.DataFrame({'test_row': chosen})
    for j, name in enumerate(DISPLAY_NAMES):
        replay_rows['saved_' + name] = expected[chosen, j]
        replay_rows['replayed_' + name] = replay[:, j]
    replay_rows.to_csv(out / 'original_conformer_candidate_replay.csv', index=False, encoding='utf-8-sig')
    unverified_errors = np.max(np.abs(replay - expected[chosen]), axis=0)
    write_json(out / 'replay_verification.json', {'success': False, 'selected_test_rows': chosen.tolist(),
               'max_abs_candidate_error': float(unverified_errors.max()),
               'candidate_errors': dict(zip(DISPLAY_NAMES, unverified_errors.tolist())),
               'tolerance': args.replay_tolerance, 'recovery': recovery_report})
    errors = check_replay(replay, expected[chosen], args.replay_tolerance)
    write_json(out / 'replay_verification.json', {'success': True, 'selected_test_rows': chosen.tolist(),
               'max_abs_candidate_error': float(errors.max()), 'candidate_errors': dict(zip(DISPLAY_NAMES, errors.tolist())),
               'tolerance': args.replay_tolerance, 'recovery': recovery_report})
    print(f'Replay passed: max candidate difference={errors.max():.8g}; generating conformers now', flush=True)
    generated = {}
    selection = []
    for i in chosen:
        smiles = str(test.iloc[i][base.Config.SMILES_COL])
        conformers = generate_conformers(smiles, args.conformers, 42 + int(i), threads=args.threads)
        if len(conformers) < 2:
            selection.append({'test_row': int(i), 'SMILES': smiles, 'included': False, 'valid_conformers': len(conformers)})
            continue
        generated[int(i)] = conformers
        selection.append({'test_row': int(i), 'SMILES': smiles, 'included': True, 'valid_conformers': len(conformers),
                          'pLD50': float(test.iloc[i][base.Config.LABEL_COL]),
                          'rotatable_bonds': int(Descriptors.NumRotatableBonds(Chem.MolFromSmiles(smiles)))})
    pd.DataFrame(selection).to_csv(out / 'selected_molecules.csv', index=False, encoding='utf-8-sig')
    if not generated:
        raise RuntimeError('No selected molecule yielded at least two valid optimized conformers.')
    sums = {i: np.zeros((len(rows), 8), float) for i, rows in generated.items()}
    for fold in range(1, 6):
        print(f'Conformer prediction: fold {fold}/5', flush=True)
        predictor = FoldPredictor(args, base, heads, meta, raw['train'], y_train, fold, recovery)
        for i, rows in generated.items():
            inputs = conformer_input(raw['test'], i, np.vstack([r['descriptor'] for r in rows]),
                                     predictor.prep['phys_scaler'], predictor.prep['desc_scaler'])
            sums[i] += predictor.predict_transformed_inputs(inputs) / 5
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    long_rows, summary_rows = [], []
    for i, rows in generated.items():
        preds = sums[i] @ weights
        for rank, (conformer, pred) in enumerate(zip(rows, preds), 1):
            row = {'test_row': i, 'SMILES': test.iloc[i][base.Config.SMILES_COL], 'conformer_rank_by_energy': rank,
                   'rdkit_conformer_id': conformer['conf_id'], 'force_field': conformer['force_field'],
                   'force_field_energy': conformer['energy'], 'optimization_status': conformer['optimization_status'],
                   'Dynamic-SLSQP_pLD50': float(pred)}
            row.update({'candidate_' + n: float(x) for n, x in zip(DISPLAY_NAMES, sums[i][rank - 1])})
            long_rows.append(row)
        summary_rows.append({'test_row': i, 'SMILES': test.iloc[i][base.Config.SMILES_COL], 'n_conformers': len(rows),
                             'mean_prediction': float(preds.mean()), 'sd_prediction': float(preds.std(ddof=1)),
                             'min_prediction': float(preds.min()), 'max_prediction': float(preds.max()),
                             'prediction_range': float(np.ptp(preds)), 'saved_original_prediction': float(expected[i] @ weights)})
    long_df, summary_df = pd.DataFrame(long_rows), pd.DataFrame(summary_rows)
    long_df.to_csv(out / 'conformer_predictions.csv', index=False, encoding='utf-8-sig')
    summary_df.to_csv(out / 'conformer_sensitivity_summary.csv', index=False, encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.errorbar(np.arange(len(summary_df)), summary_df['mean_prediction'], yerr=summary_df['sd_prediction'], fmt='o', capsize=3)
    ax.set_xticks(np.arange(len(summary_df)), summary_df['test_row'].astype(str), rotation=45, ha='right')
    ax.set_xlabel('Selected internal-test row')
    ax.set_ylabel('Dynamic-SLSQP prediction (pLD50; mean +/- SD)')
    fig.tight_layout()
    fig.savefig(out / 'conformer_sensitivity.png', dpi=300)
    fig.savefig(out / 'conformer_sensitivity.pdf')
    plt.close(fig)
    report = {'model': 'Dynamic-SLSQP', 'deep_candidate': 'ConcatMLP-640', 'architecture': [640, 256, 128, 1],
              'feature_networks_retrained': False, 'recovered_estimators': recovery_report,
              'replay_max_candidate_error': float(errors.max()), 'selection_seed': args.selection_seed,
              'max_molecules': args.max_molecules, 'min_rotatable_bonds': args.min_rotatable_bonds,
              'max_conformers': args.conformers, 'conformer_seed': '42 + test row index',
              'threads': args.threads,
              'embedding': 'ETKDGv3; maxIterations=1000; pruneRmsThresh=0.5; useRandomCoords=True',
              'optimization': 'MMFF94s if available, else UFF; maxIters=500; finite-energy valid descriptors retained',
              'selected_molecules_with_two_or_more_valid_conformers': len(summary_df), 'total_valid_conformers': len(long_df),
              'mean_within_molecule_prediction_sd': float(summary_df['sd_prediction'].mean()),
              'median_within_molecule_prediction_range': float(summary_df['prediction_range'].median()),
              'candidate_names': DISPLAY_NAMES, 'weights': weights.tolist(),
              'main_run_metadata_sha256': sha256(run / 'run_metadata.json'),
              'code_sha256': {name: sha256(Path(args.code_dir) / name) for name in ['main_model.py', 'concat_head.py']},
              'interpretation': 'Computational sensitivity under the specified conformer protocol; not experimental conformer validation.'}
    write_json(out / 'summary.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == '__main__':
    main()
