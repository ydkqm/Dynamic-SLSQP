from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import hashlib, json
import numpy as np
import pandas as pd

import argparse
p=argparse.ArgumentParser(description='Recalculate pooled baseline and ensemble results from saved predictions')
p.add_argument('--reference-results-zip',type=Path,required=True)
p.add_argument('--output-dir',type=Path,required=True)
a=p.parse_args()
src=a.reference_results_zip.resolve()
out=a.output_dir.resolve()
if not src.is_file(): raise FileNotFoundError(src)
if out.exists() and (not out.is_dir() or any(out.iterdir())): raise FileExistsError(f'Choose a new or empty output directory: {out}')
if out == src or out in src.parents: raise ValueError('Output cannot contain the input archive')
z=ZipFile(src)
out.mkdir(parents=True,exist_ok=True)
def read(name): return pd.read_csv(BytesIO(z.read(name)))
groups={
 'baseline':('01_机器学习模型对比/results/val_all_predictions.csv','01_机器学习模型对比/results/test_all_predictions.csv'),
 'ensemble':('02_交叉注意力对比/comparison_same_matrix/val_five_strategy_predictions.csv','02_交叉注意力对比/comparison_same_matrix/test_five_strategy_predictions.csv')}
source_hash=hashlib.sha256(src.read_bytes()).hexdigest()
provenance={'source':str(src),'source_sha256':source_hash,'groups':{},'note':'Official 12.4 seed1024, fixed Ridge/Elastic per user; non-nested attention, tests used in development. Combined pool is fixed val+test, 1432 each; no refitting.'}
for group,(vn,tn) in groups.items():
    val,test=read(vn),read(tn)
    assert list(val.columns)==list(test.columns)
    assert len(val)==len(test)==1432
    assert val.SMILES.is_unique and test.SMILES.is_unique and not set(val.SMILES)&set(test.SMILES)
    for split, frame in [('val',val),('test',test)]:
        ref=read(f'00_主模型结果/{split}_predictions.csv')
        assert (frame.SMILES==ref.SMILES).all()
        assert np.allclose(frame.y_true,ref.y_true,rtol=0,atol=1e-10)
        assert np.allclose(frame['Dynamic-SLSQP'],ref.y_pred,rtol=0,atol=1e-7)
    pooled=pd.concat([val.assign(split='val'),test.assign(split='test')],ignore_index=True)
    pooled.to_csv(out/f'{group}_combined_predictions.csv',index=False,encoding='utf-8-sig')
    y=pooled.y_true.to_numpy(float)
    rows=[]
    for col in val.columns:
        if col in ['SMILES','y_true']:continue
        pred=pooled[col].to_numpy(float)
        if not np.isfinite(pred).all(): raise ValueError(f'nonfinite {col}')
        mse=float(np.mean((y-pred)**2));rows.append(dict(model=col,n=len(y),MSE=mse,MAE=float(np.mean(abs(y-pred))),RMSE=float(np.sqrt(mse)),R2=float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)),Pearson_r=float(np.corrcoef(y,pred)[0,1]),Spearman_rho=float(np.corrcoef(pd.Series(y).rank(),pd.Series(pred).rank())[0,1])))
    pd.DataFrame(rows).to_csv(out/f'{group}_combined_metrics.csv',index=False,encoding='utf-8-sig',float_format='%.12g')
    provenance['groups'][group]={'val_member':vn,'test_member':tn,'val_sha256':hashlib.sha256(z.read(vn)).hexdigest(),'test_sha256':hashlib.sha256(z.read(tn)).hexdigest(),'val_n':len(val),'test_n':len(test),'columns':list(val.columns),'smiles_and_targets_match_formal_12_4':True,'dynamic_slsqp_matches_formal_12_4_atol_1e-7':True}
(out/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
