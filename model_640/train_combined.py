"""M3T-Ensemble: five-fold prediction for mouse intravenous pLD50.

Each fold selects training epochs for five seed networks, trains
them from initialization, and freezes their encoders. The five 128-dimensional
representations form a 640-dimensional input for an MLP and seven traditional
regressors, fitted separately in each fold. Ridge and ElasticNet use
fold-invariant regularization settings. SLSQP fits one weight vector from
training-set out-of-fold predictions. The inputs are train.csv and a single
test.csv. Every test molecule receives predictions from all five folds.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

import main_model as base
from combined_evaluation import write_test
from concat_head import fit_head, predict_head
from fixed_regularization import fixed_regularization_metadata, make_fixed_ml_pipelines
from run import configure_cache
from runtime_artifacts import artifact_context, save_inner_transformer, save_preprocessors, save_neural_model

NAMES = ['ConcatMLP_640', 'Ridge', 'Bayes', 'Elastic', 'GBR', 'RF', 'ET', 'KNN']
SPLITS = ('train', 'test')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_frames(data_dir):
    result, seen = {}, set()
    for split in SPLITS:
        frame = pd.read_csv(Path(data_dir) / f'{split}.csv')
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


def run(args):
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
    configure_cache(base, args.cache_dir, args.trust_legacy_cache)
    raw = {split: base.get_offline_features(frame[base.Config.SMILES_COL].astype(str).tolist(), split)
           for split, (frame, _) in frames.items()}
    input_sha256 = {split: sha256(data / f'{split}.csv') for split in frames}
    y = frames['train'][1]
    test_frame, y_test = frames['test']
    test_indices = np.arange(len(y_test))
    oof = np.full((len(y), len(NAMES)), np.nan)
    seed_average_oof = np.full(len(y), np.nan)
    test_candidates = np.zeros((len(y_test), len(NAMES)), dtype=np.float64)
    seed_average_test = np.zeros(len(y_test), dtype=np.float64)
    seen = np.zeros(len(y), dtype=np.int8)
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
        **{split + '_input_sha256': np.asarray(digest) for split, digest in input_sha256.items()})
    fold_records = []
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    classical_templates = make_fixed_ml_pipelines()
    for fold, (tr, oo) in enumerate(cv.split(np.arange(len(y))), start=1):
        artifact_context(output, 'MSformer3DMLP', fold)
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
        for split, indices in [('train', oo), ('test', test_indices)]:
            x, seed_predictions = extract(split, indices)
            cols = [predict_head(head, x, transformer, base.Config.DEVICE, args.head_batch_size)]
            cols += [base.predict_ml_pld50(est, x, transformer) for est in classical]
            candidates = np.column_stack(cols)
            if candidates.shape != (len(indices), len(NAMES)) or not np.isfinite(candidates).all():
                raise ValueError('Non-finite or invalid candidate predictions')
            if split == 'train':
                oof[indices] = candidates
                seed_average_oof[indices] = seed_predictions.mean(axis=1)
                seen[indices] += 1
            else:
                test_candidates += candidates / cv.n_splits
                seed_average_test += seed_predictions.mean(axis=1) / cv.n_splits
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
    artifact_context(output, 'MSformer3DMLP', 'ensemble')
    weights, candidate_mse, kept, optimization = base.optimize_weights(oof, y)
    if not optimization.success or len(kept) != 8 or not np.isfinite(weights).all() or np.min(weights) < -1e-8 or not np.isclose(weights.sum(), 1):
        raise ValueError('Invalid ensemble weights or unexpected candidate filtering')
    test_predictions = test_candidates @ weights
    metrics = write_test(
        output, test_frame.assign(SMILES=test_frame[base.Config.SMILES_COL]), y_test,
        test_candidates, weights, train_n=len(y), test_sha256=input_sha256['test'])
    metric_values = {key.lstrip('_'): value for key, value in base.metrics(y_test, seed_average_test, '').items()}
    metrics.append({'split': 'test', 'model': 'Original_seed_average', 'n': len(y_test), **metric_values})
    pd.DataFrame(metrics).to_csv(output / 'model_metrics.csv', index=False)
    pd.DataFrame({'model': NAMES, 'weight': weights, 'oof_mse': candidate_mse}).to_csv(
        output / 'ensemble_weights.csv', index=False)
    np.savez_compressed(output / 'cross_fitted_arrays.npz', oof_candidates=oof,
                        test_candidates=test_candidates, ensemble_test=test_predictions,
                        original_oof=seed_average_oof, original_test=seed_average_test,
                        weights=weights, y_train=y, y_test=y_test)
    identity = {'model_name': 'M3T-Ensemble', 'model_type': 'frozen_concat_mlp_640',
                'prediction_type': 'm3t_ensemble'}
    (output / 'model_identity.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
    metadata = {**identity, 'architecture': [640, 256, 128, 1], 'hidden_activations': 'BatchNorm1d + GELU',
                'base_seeds': list(base.Config.SEEDS), 'head_seed_base': args.head_seed,
                'head_seed': args.head_seed, 'head_seed_rule': 'fixed_per_fold',
                'head_epochs_fixed': args.head_epochs, 'head_batch_size': args.head_batch_size,
                'head_learning_rate': 3e-4, 'head_weight_decay': 1e-2,
                'base_run_dir': None,
                'feature_networks_retrained': True,
                'traditional_regressors_refitted': True,
                'fixed_regularization': fixed_regularization_metadata(),
                'trained_base_models_saved': True,
                'traditional_models_saved': args.save_ml_models,
                'base_prediction_parity_max_abs_error': None,
                'input_sha256': input_sha256,
                'evaluation_input': 'test.csv', 'train_n': len(y), 'test_n': len(y_test),
                'reference_study': 'Test performance was inspected when choosing the MLP seed. '
                                   'Reported performance is specific to this data split.',
                'raw_phys_archive': 'raw_phys_features.npz',
                'slsqp_success': bool(optimization.success), 'slsqp_message': str(optimization.message),
                'candidate_names': NAMES, 'folds': fold_records,
                'note': 'Feature networks are frozen after training; all eight regressors contribute predictions.'}
    (output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print('M3T-Ensemble results:', output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, help='Directory containing train.csv and test.csv')
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--output-dir', required=True)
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
