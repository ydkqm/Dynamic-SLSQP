"""Write and verify M3T-Ensemble predictions from a single test input."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def metrics(observed, predicted):
    residual = observed - predicted
    mse = np.mean(residual ** 2)
    total = np.sum((observed - observed.mean()) ** 2)
    if total == 0:
        raise ValueError('R² requires nonconstant test labels.')
    return {'MSE': float(mse), 'MAE': float(np.mean(np.abs(residual))),
            'RMSE': float(np.sqrt(mse)), 'R2': float(1 - np.sum(residual ** 2) / total)}


def _write_results(output, test, y, candidates, weights):
    predictions = {'M3T-Ensemble': candidates @ weights,
                   'ConcatMLP_640': candidates[:, 0],
                   'Static_7ML': candidates[:, 1:].mean(axis=1)}
    records = [{'split': 'test', 'model': name, 'n': len(y), **metrics(y, pred)}
               for name, pred in predictions.items()]
    test['y_pred'] = predictions['M3T-Ensemble']
    output.mkdir(parents=True, exist_ok=True)
    test.to_csv(output / 'test_predictions.csv', index=False)
    np.savez_compressed(output / 'test_arrays.npz', y_test=y, test_candidates=candidates,
                        weights=weights, ensemble_test=predictions['M3T-Ensemble'])
    pd.DataFrame(records).to_csv(output / 'test_metrics.csv', index=False)
    return records


def write_test(output, frame, y, candidates, weights, *, train_n, test_sha256):
    """Write evaluation outputs for runs that read test.csv directly."""
    output = Path(output)
    n = len(frame)
    y = np.asarray(y, dtype=np.float64)
    candidates = np.asarray(candidates, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if (n == 0 or list(frame.columns).count('SMILES') != 1
            or frame['SMILES'].isna().any() or frame['SMILES'].duplicated().any()):
        raise ValueError('Expected nonempty test data with unique SMILES.')
    if (y.shape != (n,) or candidates.shape != (n, 8)
            or not np.isfinite(y).all() or not np.isfinite(candidates).all()):
        raise ValueError('Test labels and eight-way predictions must be finite and aligned.')
    if (weights.shape != (8,) or not np.isfinite(weights).all()
            or np.any(weights < -1e-12) or not np.isclose(weights.sum(), 1.0)):
        raise ValueError('Expected one valid set of eight fitted ensemble weights.')

    test = pd.DataFrame({'SMILES': frame['SMILES'].to_numpy(), 'y_true': y, 'y_pred': np.nan})
    records = _write_results(output, test, y, candidates, weights)
    provenance = {'model_name': 'M3T-Ensemble', 'train_n': int(train_n), 'test_n': n,
                  'test_input': 'test.csv',
                  'evaluation': 'molecule-level predictions on test.csv in the original pLD50 scale',
                  'fitting': 'one global weight vector estimated by SLSQP from training cross-validation predictions',
                  'reference_study': 'Test performance was inspected when choosing the MLP seed. '
                                     'Reported performance is specific to this data split.',
                  'sha256': {'test.csv': test_sha256}}
    (output / 'test_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    return records


def _export_direct_result(run, output, arrays):
    frame = pd.read_csv(run / 'test_predictions.csv', float_precision='round_trip')
    provenance = json.loads((run / 'test_provenance.json').read_text(encoding='utf-8-sig'))
    y = arrays['y_test']
    candidates = arrays['test_candidates']
    weights = arrays['weights']
    np.testing.assert_allclose(frame['y_true'], y, atol=1e-12, rtol=0)
    predictions = candidates @ weights
    np.testing.assert_allclose(frame['y_pred'], predictions, atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays['ensemble_test'], predictions, atol=1e-12, rtol=0)
    return write_test(output, frame, y, candidates, weights,
                               train_n=len(arrays['y_train']), test_sha256=provenance['sha256']['test.csv'])


def export_test(run, output=None):
    """Replay the stored test predictions. No parameters are fitted here."""
    run = Path(run)
    output = Path(output) if output is not None else run
    with np.load(run / 'cross_fitted_arrays.npz', allow_pickle=False) as arrays:
        return _export_direct_result(run, output, arrays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(export_test(args.run, args.output), indent=2))
