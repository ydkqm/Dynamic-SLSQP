"""Five-fold 640-feature MLP + seven traditional regressors + SLSQP.

By default, each fold selects training epochs for five seed networks, trains
them from initialization, and freezes their encoders. The five 128-dimensional
representations form a 640-dimensional input for an MLP and seven traditional
regressors, fitted separately in each fold. Ridge and ElasticNet use
fold-invariant regularization settings. SLSQP fits one weight vector from
training-set out-of-fold predictions. The default path reads one combined
test file. The explicit checkpoint replay preserves the earlier split inputs.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

import main_model as base
from concat_head import fit_head, predict_head
from fixed_regularization import fixed_regularization_metadata, make_fixed_ml_pipelines
from run import configure_cache
from runtime_artifacts import artifact_context, save_inner_transformer, save_preprocessors, save_neural_model

NAMES = ['ConcatMLP_640', 'Ridge', 'Bayes', 'Elastic', 'GBR', 'RF', 'ET', 'KNN']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_frames(data_dir):
    result, seen = {}, set()
    for split in ('train', 'val', 'test'):
        frame = pd.read_csv(Path(data_dir) / (split + '.csv'))
        required = {base.Config.SMILES_COL, base.Config.LABEL_COL}
        if not required.issubset(frame.columns) or frame.empty:
            raise ValueError(f'{split}: missing columns or empty data')
        if frame[base.Config.SMILES_COL].isna().any():
            raise ValueError(f'{split}: missing SMILES')
        smiles = frame[base.Config.SMILES_COL].astype(str).tolist()
        if len(set(smiles)) != len(smiles) or seen.intersection(smiles):
            raise ValueError(f'{split}: duplicate or overlapping exact SMILES')
        if any(base.Chem.MolFromSmiles(s) is None for s in smiles):
            raise ValueError(f'{split}: invalid SMILES')
        target = pd.to_numeric(frame[base.Config.LABEL_COL], errors='raise').to_numpy(float)
        if not np.isfinite(target).all():
            raise ValueError(f'{split}: non-finite targets')
        seen.update(smiles)
        result[split] = (frame, target)
    return result


def load_original_checkpoints(root, fold, seeds, expected_train, expected_oof, y):
    root = Path(root)
    diagnostics = json.loads((root / 'diagnostics.json').read_text(encoding='utf-8'))
    recs = [r for r in diagnostics['outer_folds'] if int(r['fold']) == fold]
    if len(recs) != 1:
        raise ValueError(f'Expected exactly one record for fold {fold}')
    folder = root / 'saved_run' / 'MSformer3DMLP' / f'fold_{fold}'
    prep = joblib.load(folder / 'preprocessors.joblib')
    if not np.array_equal(np.asarray(prep['outer_train_indices']), expected_train):
        raise ValueError('Original outer-training indices differ from current split')
    if not np.array_equal(np.asarray(prep['outer_oof_indices']), expected_oof):
        raise ValueError('Original OOF indices differ from current split')
    nets = []
    selected_epochs = {}
    for seed in seeds:
        epoch = int(recs[0]['selected_epochs'][str(seed)])
        net = base.MSformer3DMLP(base.Config).to(base.Config.DEVICE)
        net.load_state_dict(torch.load(folder / f'seed_{seed}_epoch_{epoch}.pth',
                                       map_location=base.Config.DEVICE, weights_only=True))
        net.eval()
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        nets.append(net)
        selected_epochs[seed] = epoch
    return prep, nets, selected_epochs


def run(args):
    if not getattr(args, 'base_run_dir', None):
        from train_combined import run as run_combined
        return run_combined(args)

    data = Path(args.data_dir).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose an empty output directory: {output}')
    if args.device:
        base.Config.DEVICE = torch.device(args.device)
    if args.head_epochs < 1 or args.head_batch_size < 2:
        raise ValueError('Invalid head training epochs or batch size')
    base.Config.OUTPUT_DIR = str(output)
    base.Config.CHECKPOINT_DIR = str(output / 'checkpoints')
    base.MODEL_NAMES[:] = NAMES
    base.set_seed(42)
    frames = read_frames(data)
    if args.base_run_dir:
        archive = Path(args.base_run_dir)
        ref = archive / 'cross_fitted_arrays.npz'
        targets = archive / 'saved_run/MSformer3DMLP/fold_ensemble/candidate_predictions_pld50.npz'
        if not ref.is_file() or not targets.is_file():
            raise ValueError('Checkpoint reuse requires archived original baseline predictions and targets')
        with np.load(targets) as original:
            for split in frames:
                if not np.array_equal(frames[split][1], original['y_' + split]):
                    raise ValueError(f'{split}: targets do not match original training archive')
    configure_cache(base, args.cache_dir, args.trust_legacy_cache)
    raw = {split: base.get_offline_features(frame[base.Config.SMILES_COL].astype(str).tolist(), split)
           for split, (frame, _) in frames.items()}
    counts = {k: len(v[0]) for k, v in frames.items()}
    n = counts['train']
    y = frames['train'][1]
    oof = np.full((n, 8), np.nan)
    old_oof = np.full(n, np.nan)
    sums = {s: np.zeros((counts[s], 8), dtype=np.float64) for s in ('val', 'test')}
    old_sums = {s: np.zeros(counts[s], dtype=np.float64) for s in ('val', 'test')}
    seen = np.zeros(n, dtype=np.int8)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'checkpoints').mkdir()
    # Persist the exact unscaled descriptor values used by this run so that
    # Williams diagnostics do not silently recompute them in another RDKit.
    np.savez_compressed(output / 'raw_phys_features.npz',
        descriptor_names=np.asarray(['MW','MolLogP','TPSA','HBD','HBA','RotB',
                                     'AromaticRings','FractionCSP3','BertzCT','Heteroatoms']),
        **{split: np.asarray(raw[split][1]) for split in frames},
        **{split + '_smiles': frames[split][0][base.Config.SMILES_COL].astype(str).to_numpy(dtype=str)
           for split in frames},
        **{split + '_input_sha256': np.asarray(sha256(data / f'{split}.csv')) for split in frames})
    fold_records = []
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    classical_templates = make_fixed_ml_pipelines()
    for fold, (tr, oo) in enumerate(cv.split(np.arange(n)), start=1):
        artifact_context(output, 'MSformer3DMLP', fold)
        if args.base_run_dir:
            prep, networks, selected_epochs = load_original_checkpoints(args.base_run_dir, fold, base.Config.SEEDS, tr, oo, y)
            phys, desc, transformer = prep['phys_scaler'], prep['desc_scaler'], prep['label_transformer']
            inner_train_idx = inner_stop_idx = None
        else:
            inner_train_idx, inner_stop_idx = train_test_split(
                tr, test_size=base.Config.INNER_STOP_FRACTION, random_state=1000 + fold, shuffle=True)
            ip, idesc, iyj = base.fit_fold_preprocessors(raw['train'], inner_train_idx, y)
            inner_train = base.transform_data(raw['train'], inner_train_idx, ip, idesc)
            inner_stop = base.transform_data(raw['train'], inner_stop_idx, ip, idesc)
            y_inner = iyj.transform(y[inner_train_idx].reshape(-1, 1)).ravel()
            y_stop = iyj.transform(y[inner_stop_idx].reshape(-1, 1)).ravel()
            save_inner_transformer(iyj, inner_train_idx, inner_stop_idx)
            selected_epochs = {}
            for seed in base.Config.SEEDS:
                epoch, _ = base.select_epoch_without_outer_holdout(inner_train, y_inner, inner_stop, y_stop, seed)
                selected_epochs[seed] = int(epoch)
            phys, desc, transformer = base.fit_fold_preprocessors(raw['train'], tr, y)
            train_features = base.transform_data(raw['train'], tr, phys, desc)
            y_scaled = transformer.transform(y[tr].reshape(-1, 1)).ravel()
            train_loader = base.make_loader(train_features, y_scaled, shuffle=True, drop_last=True)
            networks = []
            for seed in base.Config.SEEDS:
                base.set_seed(seed)
                net = base.MSformer3DMLP(base.Config).to(base.Config.DEVICE)
                base.train_for_epochs(net, train_loader, selected_epochs[seed])
                net.eval()
                save_neural_model(net, seed, selected_epochs[seed])
                for param in net.parameters():
                    param.requires_grad_(False)
                networks.append(net)
        save_preprocessors(transformer, phys, desc, tr, oo)

        def extract(split, indices):
            data_fold = base.transform_data(raw[split], indices, phys, desc)
            x, pred = base.extract_features_predictions(base.make_loader(data_fold), networks, transformer)
            if x.shape != (len(indices), 640) or pred.shape != (len(indices), 5):
                raise ValueError('Unexpected 640-feature or five-seed prediction shape')
            return x, pred

        x_train, _ = extract('train', tr)
        y_scaled = transformer.transform(y[tr].reshape(-1, 1)).ravel()
        head_seed = args.head_seed
        head = fit_head(x_train, y_scaled, head_seed, base.Config.DEVICE,
                        epochs=args.head_epochs, batch_size=args.head_batch_size)
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    'architecture': [640, 256, 128, 1], 'fold': fold, 'seed': head_seed,
                    'head_seed_rule': 'fixed_per_fold',
                    'epochs': args.head_epochs, 'base_seed_order': list(base.Config.SEEDS)},
                   output / f'concat_head_fold_{fold}.pth')
        classical = [clone(est).fit(x_train, y_scaled) for est in classical_templates]
        if args.save_ml_models:
            joblib.dump(classical, output / f'fold_{fold}_traditional_models.joblib', compress=3)
        for split, indices in [('train', oo), ('val', np.arange(counts['val'])),
                               ('test', np.arange(counts['test']))]:
            x, old = extract(split, indices)
            cols = [predict_head(head, x, transformer, base.Config.DEVICE, args.head_batch_size)]
            cols += [base.predict_ml_pld50(est, x, transformer) for est in classical]
            candidates = np.column_stack(cols)
            if candidates.shape != (len(indices), 8) or not np.isfinite(candidates).all():
                raise ValueError('Non-finite or invalid candidate predictions')
            if split == 'train':
                oof[indices] = candidates
                old_oof[indices] = old.mean(axis=1)
                seen[indices] += 1
            else:
                sums[split] += candidates / 5
                old_sums[split] += old.mean(axis=1) / 5
        fold_records.append({'fold': fold, 'selected_epochs': selected_epochs,
                             'head_seed': head_seed, 'head_seed_rule': 'fixed_per_fold',
                             'head_epochs': args.head_epochs,
                             'outer_train_size': len(tr), 'outer_oof_size': len(oo)})
        del networks, head, classical, x_train
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'Completed fold {fold}/5', flush=True)
    if not np.all(seen == 1) or not np.isfinite(oof).all():
        raise ValueError('Every training row must receive exactly one valid outer-fold prediction')
    parity = None
    if args.base_run_dir:
        parity = {}
        with np.load(Path(args.base_run_dir) / 'cross_fitted_arrays.npz') as original:
            for split, pred, key in [('train', old_oof, 'oof_candidates'),
                                     ('val', old_sums['val'], 'val_candidates'),
                                     ('test', old_sums['test'], 'test_candidates')]:
                expected = original[key][:, 0]
                if expected.shape != pred.shape or not np.allclose(expected, pred, rtol=1e-4, atol=1e-4):
                    raise ValueError(f'{split}: original MLP prediction parity failed; check cache and environment')
                parity[split] = float(np.max(np.abs(expected - pred)))
    artifact_context(output, 'MSformer3DMLP', 'ensemble')
    weights, candidate_mse, kept, optimization = base.optimize_weights(oof, y)
    if not optimization.success or len(kept) != 8 or not np.isfinite(weights).all() or np.min(weights) < -1e-8 or not np.isclose(weights.sum(), 1):
        raise ValueError('Invalid ensemble weights or unexpected candidate filtering')
    predictions = {split: sums[split] @ weights for split in ('val', 'test')}
    metrics = []
    for split in ('val', 'test'):
        frame, truth = frames[split]
        pd.DataFrame({'SMILES': frame[base.Config.SMILES_COL], 'y_true': truth,
                      'y_pred': predictions[split]}).to_csv(output / f'{split}_predictions.csv', index=False)
        for name, pred in [('ConcatMLP_640', sums[split][:, 0]),
                           ('Static_7ML', sums[split][:, 1:].mean(axis=1)),
                           ('Dynamic_SLSQP_640', predictions[split]),
                           ('Original_seed_average', old_sums[split])]:
            metric_values = {key.lstrip('_'): value for key, value in base.metrics(truth, pred, '').items()}
            metrics.append({'split': split, 'model': name, **metric_values})
    pd.DataFrame(metrics).to_csv(output / 'model_metrics.csv', index=False)
    pd.DataFrame({'model': NAMES, 'weight': weights, 'oof_mse': candidate_mse}).to_csv(
        output / 'dynamic_weights.csv', index=False)
    np.savez_compressed(output / 'cross_fitted_arrays.npz', oof_candidates=oof,
                        val_candidates=sums['val'], test_candidates=sums['test'],
                        dynamic_val=predictions['val'], dynamic_test=predictions['test'],
                        original_oof=old_oof, original_val=old_sums['val'], original_test=old_sums['test'],
                        weights=weights, y_train=y, y_val=frames['val'][1], y_test=frames['test'][1])
    identity = {'model_type': 'frozen_concat_mlp_640', 'prediction_type': 'dynamic_slsqp'}
    (output / 'model_identity.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
    metadata = {**identity, 'architecture': [640, 256, 128, 1], 'hidden_activations': 'BatchNorm1d + GELU',
                'base_seeds': list(base.Config.SEEDS), 'head_seed_base': args.head_seed,
                'head_seed': args.head_seed, 'head_seed_rule': 'fixed_per_fold',
                'head_epochs_fixed': args.head_epochs, 'head_batch_size': args.head_batch_size,
                'head_learning_rate': 3e-4, 'head_weight_decay': 1e-2,
                'base_run_dir': str(Path(args.base_run_dir).resolve()) if args.base_run_dir else None,
                'feature_networks_retrained': not bool(args.base_run_dir),
                'traditional_regressors_refitted': True,
                'fixed_regularization': fixed_regularization_metadata(),
                'trained_base_models_saved': not bool(args.base_run_dir),
                'traditional_models_saved': args.save_ml_models,
                'base_prediction_parity_max_abs_error': parity,
                'input_sha256': {s: sha256(data / f'{s}.csv') for s in frames},
                'raw_phys_archive': 'raw_phys_features.npz',
                'slsqp_success': bool(optimization.success), 'slsqp_message': str(optimization.message),
                'candidate_names': NAMES, 'folds': fold_records,
                'note': 'Frozen base models; fixed-epoch 640 MLP; all eight candidates, no 1.10 screening.'}
    (output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    from combined_evaluation import export_combined_test
    export_combined_test(output)
    print('Completed. Results:', output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--base-run-dir', help='Optional archive of the 25 feature networks for reproducing earlier runs')
    p.add_argument('--trust-legacy-cache', action='store_true')
    p.add_argument('--save-ml-models', action='store_true', help='Required for full later inference; requires disk space')
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--head-epochs', type=int, default=50)
    p.add_argument('--head-batch-size', type=int, default=64)
    p.add_argument('--head-seed', type=int, default=1024,
                   help='One fixed seed used by the new 640-dimensional MLP in every fold')
    args = p.parse_args()
    run(args)


if __name__ == '__main__':
    main()
