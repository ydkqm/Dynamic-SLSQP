"""Export the single held-out test evaluation from a fixed Dynamic-SLSQP run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_SPLITS = ('val', 'test')


def metrics(observed, predicted):
    residual = observed - predicted
    mse = np.mean(residual ** 2)
    total = np.sum((observed - observed.mean()) ** 2)
    if total == 0:
        raise ValueError('R² requires nonconstant test labels.')
    return {'MSE': float(mse), 'MAE': float(np.mean(np.abs(residual))),
            'RMSE': float(np.sqrt(mse)), 'R2': float(1 - np.sum(residual ** 2) / total)}


def _write_results(output, test, y, candidates, weights):
    predictions = {'Dynamic_SLSQP_640': candidates @ weights,
                   'ConcatMLP_640': candidates[:, 0],
                   'Static_7ML': candidates[:, 1:].mean(axis=1)}
    records = [{'split': 'combined_test', 'model': name, 'n': len(y), **metrics(y, pred)}
               for name, pred in predictions.items()]
    test['y_pred'] = predictions['Dynamic_SLSQP_640']
    output.mkdir(parents=True, exist_ok=True)
    test.to_csv(output / 'combined_test_predictions.csv', index=False)
    np.savez_compressed(output / 'combined_test_arrays.npz', y_test=y, test_candidates=candidates,
                        weights=weights, dynamic_test=predictions['Dynamic_SLSQP_640'])
    pd.DataFrame(records).to_csv(output / 'combined_test_metrics.csv', index=False)
    return records


def write_combined_test(output, frame, y, candidates, weights, *, train_n, test_sha256):
    """Write evaluation outputs for runs that read combined_test.csv directly."""
    output = Path(output)
    n = len(frame)
    y = np.asarray(y, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (n == 0 or list(frame.columns).count('SMILES') != 1
            or frame['SMILES'].isna().any() or frame['SMILES'].duplicated().any()):
        raise ValueError('Expected nonempty combined test data with unique SMILES.')
    if (y.shape != (n,) or candidates.shape != (n, 8)
            or not np.isfinite(y).all() or not np.isfinite(candidates).all()):
        raise ValueError('Combined test labels and eight-way predictions must be finite and aligned.')
    if (weights.shape != (8,) or not np.isfinite(weights).all()
            or np.any(weights < -1e-12) or not np.isclose(weights.sum(), 1.0)):
        raise ValueError('Expected one valid set of eight fitted ensemble weights.')

    test = pd.DataFrame({'SMILES': frame['SMILES'].to_numpy(), 'y_true': y, 'y_pred': np.nan})
    for column in ('source_split', 'source_row'):
        if column in frame:
            test[column] = frame[column].to_numpy()
    records = _write_results(output, test, y, candidates, weights)
    provenance = {'release': '2026-12-14', 'train_n': int(train_n), 'combined_test_n': n,
                  'test_input': 'combined_test.csv',
                  'evaluation': 'row-wise predictions on the combined held-out test input',
                  'fitting': 'newly trained feature networks, refitted regressors and newly optimized SLSQP weights',
                  'historical_model_selection': 'both source splits were examined when choosing the MLP seed',
                  'sha256': {'combined_test.csv': test_sha256}}
    (output / 'combined_test_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return records


def _export_direct_result(run, output, arrays):
    frame = pd.read_csv(run / 'combined_test_predictions.csv', float_precision='round_trip')
    provenance = json.loads((run / 'combined_test_provenance.json').read_text(encoding='utf-8-sig'))
    y = arrays['y_combined_test']
    candidates = arrays['combined_test_candidates']
    weights = arrays['weights']
    np.testing.assert_allclose(frame['y_true'], y, atol=1e-12, rtol=0)
    predictions = candidates @ weights
    np.testing.assert_allclose(frame['y_pred'], predictions, atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays['dynamic_combined_test'], predictions, atol=1e-12, rtol=0)
    return write_combined_test(output, frame, y, candidates, weights,
                               train_n=len(arrays['y_train']), test_sha256=provenance['sha256']['combined_test.csv'])


def export_combined_test(run, output=None):
    run = Path(run)
    output = Path(output) if output is not None else run
    array_path = run / 'cross_fitted_arrays.npz'
    source_frames, matrices, labels, hashes = [], [], [], {}
    with np.load(array_path, allow_pickle=False) as arrays:
        if 'combined_test_candidates' in arrays:
            return _export_direct_result(run, output, arrays)
        weights = np.asarray(arrays['weights'], dtype=np.float64).reshape(-1)
        train_labels = np.asarray(arrays['y_train']).reshape(-1)
        if weights.shape != (8,) or np.any(weights < -1e-12) or not np.isclose(weights.sum(), 1.0):
            raise ValueError('Expected one valid set of eight fitted ensemble weights.')
        for split in SOURCE_SPLITS:
            path = run / f'{split}_predictions.csv'
            frame = pd.read_csv(path, float_precision='round_trip')
            file_labels = np.asarray(arrays[f'y_{split}'], dtype=np.float64).reshape(-1)
            matrix = np.asarray(arrays[f'{split}_candidates'], dtype=np.float64)
            if (len(frame) == 0 or matrix.shape != (len(frame), 8) or not np.isfinite(matrix).all()
                    or not np.isfinite(file_labels).all() or frame['SMILES'].isna().any()):
                raise ValueError(f'Invalid or misaligned archive inputs for {split}.')
            np.testing.assert_allclose(frame['y_true'], file_labels, atol=1e-12, rtol=0)
            np.testing.assert_allclose(frame['y_pred'], matrix @ weights, atol=1e-12, rtol=0)
            frame = frame.assign(source_split=split, source_row=np.arange(len(frame)))
            source_frames.append(frame)
            matrices.append(matrix)
            labels.append(file_labels)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    test = pd.concat(source_frames, ignore_index=True)
    if test['SMILES'].duplicated().any():
        raise ValueError('Duplicate exact SMILES in the combined test set.')
    test_matrix = np.concatenate(matrices)
    y = np.concatenate(labels)
    records = _write_results(output, test, y, test_matrix, weights)
    fitting = 'saved fold predictions and full-precision ensemble weights'
    metadata_path = run / 'run_metadata.json'
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
        if metadata.get('feature_networks_retrained') is True:
            fitting = 'newly trained feature networks, refitted regressors and newly optimized SLSQP weights'
    provenance = {'release': '2026-12-14', 'train_n': int(len(train_labels)), 'combined_test_n': int(len(y)),
                  'source_splits_in_order': {s: len(f) for s, f in zip(SOURCE_SPLITS, source_frames)},
                  'evaluation': 'row-wise predictions on the pooled held-out test set',
                  'fitting': fitting,
                  'historical_model_selection': 'both source splits were examined when choosing the MLP seed',
                  'sha256': {array_path.name: hashlib.sha256(array_path.read_bytes()).hexdigest(), **hashes}}
    (output / 'combined_test_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(export_combined_test(args.run, args.output), indent=2))
