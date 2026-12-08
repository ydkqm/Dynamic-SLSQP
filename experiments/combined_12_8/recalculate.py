"""Recalculate pooled held-out metrics from the verified 12.4 result ZIP.

This is a post-hoc pooled evaluation of saved predictions, not a model retrain.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-results-zip', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    src, out = args.reference_results_zip.resolve(), args.output_dir.resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'Choose a new or empty output directory: {out}')
    if src == out or out in src.parents:
        raise ValueError('Output cannot contain or overwrite the input archive')
    with ZipFile(src) as z:
        def read(member):
            return pd.read_csv(io.BytesIO(z.read(member)))

        refs = {s: read(f'00_主模型结果/{s}_predictions.csv') for s in ('val', 'test')}
        for s in refs:
            if len(refs[s]) != 1432 or not refs[s].SMILES.is_unique:
                raise ValueError(f'Unexpected {s} reference')
        if set(refs['val'].SMILES) & set(refs['test'].SMILES):
            raise ValueError('Overlapping held-out SMILES')

        rows = []
        def score(section, model, source, frames):
            for s in ('val', 'test'):
                d, ref = frames[s], refs[s]
                if not d.SMILES.equals(ref.SMILES) or not np.allclose(d.y_true, ref.y_true, atol=1e-10, rtol=0):
                    raise ValueError(f'Row identity mismatch: {section}/{model}/{s}')
                if not np.isfinite(d[['y_true', 'y_pred']].to_numpy(float)).all():
                    raise ValueError(f'Non-finite predictions: {model}/{s}')
            for split, d in [('validation', frames['val']), ('test', frames['test']), ('combined_heldout', pd.concat([frames['val'], frames['test']], ignore_index=True))]:
                y, p = d.y_true.to_numpy(float), d.y_pred.to_numpy(float)
                e, denom = p-y, np.sum((y-y.mean())**2)
                if denom <= 0:
                    raise ValueError('Cannot compute R2 for a constant target')
                mse = float(np.mean(e**2))
                rows.append(dict(section=section, model=model, split=split, n=len(y), MSE=mse, MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(mse)), R2=float(1-np.sum(e**2)/denom), source=source))

        score('main', 'Dynamic-SLSQP', '00_主模型结果', refs)
        names = z.namelist()
        for section, folder in [('fusion', 'section31_fusion'), ('ablation', 'section34_ablation')]:
            prefix = f'03_四节主模型重跑/results/{folder}/'
            models = sorted({n[len(prefix):].split('/')[0] for n in names if n.startswith(prefix) and '/' in n[len(prefix):]})
            if not models:
                raise ValueError(f'No models found in {prefix}')
            for model in models:
                frames = {s: read(f'{prefix}{model}/{s}_predictions.csv') for s in ('val', 'test')}
                score(section, model, f'{prefix}{model}', frames)
        score('fusion', 'LinearGate-Fusion-3D (formal main)', '00_主模型结果', refs)
        score('ablation', 'Full model', '00_主模型结果', refs)

        for section, prefix in [('strategy', '02_交叉注意力对比/comparison_same_matrix'), ('baseline', '01_机器学习模型对比/results')]:
            suffix = 'five_strategy_predictions.csv' if section == 'strategy' else 'all_predictions.csv'
            frames = {s: read(f'{prefix}/{s}_{suffix}') for s in ('val', 'test')}
            if list(frames['val'].columns) != list(frames['test'].columns):
                raise ValueError(f'{section} columns differ')
            for s in frames:
                if not np.allclose(frames[s]['Dynamic-SLSQP'], refs[s].y_pred, atol=1e-7, rtol=0):
                    raise ValueError(f'{section} main predictions mismatch: {s}')
            for model in frames['val'].columns:
                if model in ('SMILES', 'y_true'):
                    continue
                score(section, model, prefix, {s:frames[s][['SMILES', 'y_true', model]].rename(columns={model:'y_pred'}) for s in frames})
    out.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out/'combined_recalculated.csv', index=False, encoding='utf-8-sig', float_format='%.12g')
    (out/'provenance.json').write_text(json.dumps({'source_zip': str(src), 'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(), 'description':'Saved predictions, val then test; no model retraining; both subsets were previously inspected.'}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result[result['split']=='combined_heldout'].to_string(index=False))
    print('Results:', out)


if __name__ == '__main__':
    main()
