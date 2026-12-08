import os, sys, json, gc, warnings
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description='Replay the fixed ensemble for selected conformers')
parser.add_argument('--reference-archive', required=True, type=Path, help='Unpacked, verified original 11.27 archive')
parser.add_argument('--fixed-model-run', required=True, type=Path, help='12.4 model run containing two fold-fixed regressors')
parser.add_argument('--output-dir', required=True, type=Path)
parser.add_argument('--rdkit-path', type=Path)
args = parser.parse_args()
if args.rdkit_path:
    sys.path.insert(0, str(args.rdkit_path.resolve()))
import numpy as np
import pandas as pd
import torch, joblib
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors
from threadpoolctl import threadpool_limits
from sklearn.exceptions import InconsistentVersionWarning

package = Path(__file__).resolve().parents[2]
out = args.output_dir.resolve()
out.mkdir(parents=True, exist_ok=True)
reference = args.reference_archive.resolve()
os.environ['DYNAMIC_SLSQP_REFERENCE_ARCHIVE'] = str(reference)
model = reference / '主模型发布代码' / 'model_640'
code = package / 'source' / 'worker_code'
replay_dir = package / 'experiments' / 'fixed_12_4'
sys.path[:0] = [str(model), str(code), str(replay_dir)]
import main_model as base
import replay
from predict_new import ConcatMLP, extract_concat_features, predict_head
from conformer_sensitivity_640 import generate_conformers, DISPLAY_NAMES

assert rdBase.rdkitVersion=='2026.03.2', rdBase.rdkitVersion
run = args.fixed_model_run.resolve()
meta=json.loads((run/'run_metadata.json').read_text(encoding='utf-8'))
with np.load(run/'cross_fitted_arrays.npz',allow_pickle=False) as z:
    weights=z['weights'].copy()
    ys={s:z['y_'+s].copy() for s in ('val','test')}
    expected={s:z[s+'_candidates'].copy() for s in ('val','test')}
raw={s:replay.read_raw(s,meta,ys[s])[0] for s in ys}
frames={s:pd.read_csv(replay.verified(replay.CHAPTER/'source/data'/f'{s}.csv'),float_precision='round_trip') for s in ys}
eligible=[]
for split in ('val','test'):
    for i,smiles in enumerate(frames[split]['Canonical SMILES'].astype(str)):
        mol=Chem.MolFromSmiles(smiles)
        if mol is not None and Descriptors.NumRotatableBonds(mol)>=6 and raw[split][4][i,-1]>.5:
            eligible.append((split,i,smiles))
chosen=np.sort(np.random.default_rng(20261031).choice(len(eligible),size=min(20,len(eligible)),replace=False))
select=[eligible[i] for i in chosen];print('Eligible',len(eligible),'selected',len(select),flush=True)
generated=[];records=[];status=[]
for ordinal,(split,i,smiles) in enumerate(select):
    items=generate_conformers(smiles,10,42+i,threads=4)
    status.append(dict(source_split=split,original_row=i,SMILES=smiles,seed=42+i,valid_conformers=len(items),included=len(items)>=2))
    print('Generated',ordinal+1,'/',len(select),split,i,len(items),flush=True)
    if len(items)<2: continue
    for rank,item in enumerate(items,1):
        generated.append((split,i,item['descriptor']))
        records.append(dict(source_split=split,original_row=i,SMILES=smiles,conformer_rank=rank,conformer_id=item['conf_id'],energy=item['energy'],force_field=item['force_field'],optimization_status=item['optimization_status']))
assert generated
raw_pert=tuple(np.stack([raw[s][j][i] for s,i,_ in generated]) for j in range(4))+(np.stack([d for _,_,d in generated]),)
raw_orig=tuple(np.stack([raw[s][j][i] for s,i,_ in generated]) for j in range(5))
target=np.stack([expected[s][i] for s,i,_ in generated])
replay.set_archive_compatibility();warnings.filterwarnings('ignore',category=InconsistentVersionWarning)
base.Config.DEVICE=torch.device('cpu');torch.set_num_threads(2)
pred=np.zeros((len(generated),8));check=np.zeros_like(pred)
with threadpool_limits(limits=2):
 for fold in range(1,6):
    print('Replaying fold',fold,flush=True)
    loc=replay.MAIN/'saved_run/MSformer3DMLP'/f'fold_{fold}'
    prep=joblib.load(replay.verified(loc/'preprocessors.joblib'))
    old=joblib.load(replay.verified(replay.MAIN/f'fold_{fold}_traditional_models.joblib'))
    fixed=joblib.load(run/f'fold_{fold}_fixed_regressors.joblib');old[0],old[2]=fixed
    fr=next(x for x in meta['folds'] if x['fold']==fold);nets=[]
    for seed in meta['base_seeds']:
        net=base.MSformer3DMLP(base.Config).eval();path=loc/f"seed_{seed}_epoch_{fr['selected_epochs'][str(seed)]}.pth"
        net.load_state_dict(torch.load(replay.verified(path),map_location='cpu',weights_only=True));nets.append(net)
    saved=torch.load(replay.verified(replay.MAIN/f'concat_head_fold_{fold}.pth'),map_location='cpu',weights_only=True)
    assert saved['seed']==1024 and saved['fold']==fold
    head=ConcatMLP().eval();head.load_state_dict(saved['state_dict'])
    def predict(source):
        inputs=base.transform_data(source,np.arange(len(generated)),prep['phys_scaler'],prep['desc_scaler'])
        x=extract_concat_features(inputs,nets);tf=prep['label_transformer']
        return np.column_stack([predict_head(head,x,tf,base.Config.DEVICE)]+[base.predict_ml_pld50(m,x,tf) for m in old])
    check+=predict(raw_orig)/5;pred+=predict(raw_pert)/5
    del nets,head,old;gc.collect()
err=float(np.max(abs(check-target)));print('Replay max error',err,flush=True)
if err>2e-5: raise RuntimeError(f'Original candidates do not replay: {err}')
frame=pd.DataFrame(records);frame['prediction_pld50']=pred@weights
for j,name in enumerate(DISPLAY_NAMES): frame['candidate_'+name]=pred[:,j]
summ=frame.groupby(['source_split','original_row','SMILES'],sort=False).prediction_pld50.agg(['count','mean','std','min','max']).reset_index();summ['range']=summ['max']-summ['min']
frame.to_csv(out/'conformer_predictions.csv',index=False,encoding='utf-8-sig');summ.to_csv(out/'conformer_summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(status).to_csv(out/'selection.csv',index=False,encoding='utf-8-sig')
provenance=dict(rdkit=rdBase.rdkitVersion,seed_selection=20261031,selection_population='val then test: valid 3D, >=6 rotatable bonds',seed_conformer='42 + original row within original split',main_model=str(run),eligible=len(eligible),selected=len(select),included=len(summ),conformers=len(frame),replay_max_abs_error=err,mean_sd=float(summ['std'].mean()),median_range=float(summ['range'].median()))
(out/'provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8');print(json.dumps(provenance),flush=True)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(9,5));x=np.arange(len(summ));ax.errorbar(x,summ['mean'],yerr=summ['std'],fmt='o',capsize=3);ax.set_xticks(x,[f"{s}:{i}" for s,i in zip(summ.source_split,summ.original_row)],rotation=50,ha='right',fontsize=7);ax.set_ylabel('Predicted pLD50 (mean ± SD)');ax.set_xlabel('Original split and row');fig.tight_layout();fig.savefig(out/'conformer_sensitivity.png',dpi=300);fig.savefig(out/'conformer_sensitivity.pdf');plt.close(fig)
