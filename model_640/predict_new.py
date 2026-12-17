"""Predict with M3T-Ensemble, or explicitly select the MLP-only reference.

The original feature networks must be available for either strategy. The
ensemble strategy additionally requires seven saved regressors per fold.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import main_model as base
from concat_head import ConcatMLP, predict_head
from run import configure_cache, ordered_smiles_hash


def extract_concat_features(data, models):
    """Extract hidden representations without evaluating original output heads."""
    chunks = []
    with torch.inference_mode():
        for batch in base.make_loader(data):
            inputs = base.move_inputs(batch)
            chunks.append(np.concatenate(
                [net.extract_deep_features(*inputs).cpu().numpy() for net in models], axis=1))
    features = np.vstack(chunks)
    if features.ndim != 2 or features.shape[1] != 640 or not np.isfinite(features).all():
        raise ValueError('Expected finite concatenated 640-dimensional features')
    return features


def load_traditional_models(root, shared, fold, replace):
    models = list(joblib.load(shared / f'fold_{fold}_traditional_models.joblib'))
    if len(models) != 7:
        raise ValueError('Expected seven traditional models')
    if replace:
        fixed = joblib.load(root / f'fold_{fold}_fixed_regressors.joblib')
        if not isinstance(fixed, (list, tuple)) or len(fixed) != 2 or not all(
                callable(getattr(model, 'predict', None)) for model in fixed):
            raise ValueError('Expected fitted Ridge and ElasticNet replacements, in that order')
        models[0], models[2] = fixed
    return models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--input-csv', required=True)
    p.add_argument('--output-csv', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--base-run-dir', help='Override original base run if it was moved')
    p.add_argument('--shared-artifacts-run-dir', help='Override the saved models used by the fixed-parameter run')
    p.add_argument('--smiles-col', default='Canonical SMILES')
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--strategy', choices=['m3t', 'concatmlp', 'dynamic'], default='m3t',
                   help='Select m3t (default), concatmlp for MLP only, or dynamic as an alias for m3t')
    args = p.parse_args()
    use_ensemble = args.strategy in ('m3t', 'dynamic')
    root = Path(args.run_dir).resolve()
    meta = json.loads((root / 'run_metadata.json').read_text(encoding='utf-8'))
    if meta.get('model_type') != 'frozen_concat_mlp_640' or meta.get('prediction_type') not in ('m3t_ensemble', 'dynamic_slsqp'):
        raise ValueError('Expected saved M3T-Ensemble model artifacts')
    if use_ensemble and not meta.get('traditional_models_saved'):
        raise FileNotFoundError('Traditional models were not saved; train with --save-ml-models')
    if args.device:
        base.Config.DEVICE = torch.device(args.device)
    shared_archive = meta.get('shared_artifacts_run_dir')
    if args.shared_artifacts_run_dir and not shared_archive:
        p.error('--shared-artifacts-run-dir requires a run that uses shared artifacts')
    shared = root
    if shared_archive:
        shared = (Path(args.shared_artifacts_run_dir) if args.shared_artifacts_run_dir
                  else root / shared_archive).resolve()
        if not shared.is_dir():
            raise FileNotFoundError(f'Shared archive not found: {shared}. Set --shared-artifacts-run-dir.')
    original = Path(args.base_run_dir or (shared if shared_archive else meta.get('base_run_dir') or root)).resolve()
    target = Path(args.output_csv)
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    frame = pd.read_csv(args.input_csv)
    if frame.empty or args.smiles_col not in frame or frame[args.smiles_col].isna().any():
        raise ValueError('Input must contain a nonempty SMILES column')
    smiles = frame[args.smiles_col].astype(str).tolist()
    if any(base.Chem.MolFromSmiles(value) is None for value in smiles):
        raise ValueError('Input contains invalid SMILES')
    configure_cache(base, args.cache_dir)
    raw = base.get_offline_features(smiles, 'predict_' + ordered_smiles_hash(smiles)[:16])
    expected = meta['candidate_names']
    expected_names = ['ConcatMLP_640', 'Ridge', 'Bayes', 'Elastic', 'GBR', 'RF', 'ET', 'KNN']
    if expected != expected_names:
        raise ValueError('Saved candidate names or order are inconsistent')
    if use_ensemble:
        # Accept the previous on-disk format only for runs identified as such.
        weights_file = 'ensemble_weights.csv' if meta['prediction_type'] == 'm3t_ensemble' else 'dynamic_weights.csv'
        weights = pd.read_csv(root / weights_file, float_precision='round_trip')
        if weights['model'].tolist() != expected or len(weights) != 8:
            raise ValueError('Saved weight names or order are inconsistent')
        w = weights['weight'].to_numpy(float)
        if not np.isfinite(w).all() or np.any(w < -1e-8) or not np.isclose(w.sum(), 1):
            raise ValueError('Invalid saved ensemble weights')
    total = np.zeros((len(smiles), 8 if use_ensemble else 1), dtype=float)
    for fold in range(1, 6):
        prep = joblib.load(shared / 'saved_run' / 'MSformer3DMLP' / f'fold_{fold}' / 'preprocessors.joblib')
        data = base.transform_data(raw, np.arange(len(smiles)), prep['phys_scaler'], prep['desc_scaler'])
        rec = next(r for r in meta['folds'] if int(r['fold']) == fold)
        models = []
        for seed in meta['base_seeds']:
            epoch = int(rec['selected_epochs'][str(seed)])
            checkpoint = original / 'saved_run' / 'MSformer3DMLP' / f'fold_{fold}' / f'seed_{seed}_epoch_{epoch}.pth'
            net = base.MSformer3DMLP(base.Config).to(base.Config.DEVICE)
            net.load_state_dict(torch.load(checkpoint, map_location=base.Config.DEVICE, weights_only=True))
            net.eval()
            models.append(net)
        features = extract_concat_features(data, models)
        checkpoint = torch.load(shared / f'concat_head_fold_{fold}.pth', map_location=base.Config.DEVICE, weights_only=True)
        if checkpoint.get('fold') != fold or checkpoint['architecture'] != [640, 256, 128, 1] or checkpoint['base_seed_order'] != meta['base_seeds']:
            raise ValueError('Saved 640-MLP or seed order is inconsistent')
        head = ConcatMLP().to(base.Config.DEVICE)
        head.load_state_dict(checkpoint['state_dict'])
        predictions = [predict_head(head, features, prep['label_transformer'], base.Config.DEVICE)]
        if use_ensemble:
            heads = load_traditional_models(root, shared, fold, bool(shared_archive))
            predictions.extend(base.predict_ml_pld50(m, features, prep['label_transformer']) for m in heads)
        candidates = np.column_stack(predictions)
        if candidates.shape != total.shape or not np.isfinite(candidates).all():
            raise ValueError('Invalid fold candidate predictions')
        total += candidates / 5
    final = total @ w if use_ensemble else total[:, 0]
    if not np.isfinite(final).all():
        raise ValueError('Non-finite final predictions')
    result = frame.copy()
    for i, name in enumerate(expected if use_ensemble else expected[:1]):
        result['pred_' + name] = total[:, i]
    result['pred_pLD50'] = final
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    print('Predictions saved:', target.resolve())


if __name__ == '__main__':
    main()
