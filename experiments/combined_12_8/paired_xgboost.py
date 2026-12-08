import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
parser = argparse.ArgumentParser(description='Paired XGBoost comparison on the pooled held-out set')
parser.add_argument('--predictions', required=True, type=Path)
parser.add_argument('--output-dir', required=True, type=Path)
args = parser.parse_args()
p = args.output_dir
p.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(args.predictions)
if len(d) != 2864 or not d.SMILES.is_unique:
    raise ValueError('Expected 2,864 unique, aligned predictions.')
y=d.y_true.to_numpy();a=d['Dynamic-SLSQP'].to_numpy();b=d['XGBoost-640-5seed'].to_numpy()
ea=np.abs(y-a);eb=np.abs(y-b);rng=np.random.default_rng(20261126);maes=[];rmses=[]
for start in range(0,10000,100):
 i=rng.integers(0,len(y),size=(100,len(y)))
 maes.extend(np.mean(eb[i]-ea[i],axis=1))
 rmses.extend(np.sqrt(np.mean((b[i]-y[i])**2,axis=1))-np.sqrt(np.mean((a[i]-y[i])**2,axis=1)))
result={'n':len(y),'bootstrap_iterations':10000,'seed':20261126,'comparison':'XGBoost minus Dynamic-SLSQP','mae_diff':float(eb.mean()-ea.mean()),'rmse_diff':float(np.sqrt(np.mean((b-y)**2))-np.sqrt(np.mean((a-y)**2))),'mae_ci_95_percentile':list(map(float,np.quantile(maes,[.025,.975]))),'rmse_ci_95_percentile':list(map(float,np.quantile(rmses,[.025,.975]))),'wilcoxon_two_sided_p_unadjusted':float(wilcoxon(eb,ea,alternative='two-sided').pvalue),'limitations':'Exploratory paired post-hoc analysis; validation and test inspected previously; fixed fitted models; no multiple-comparison adjustment.'}
(p/'paired_xgboost_combined.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
