from pathlib import Path
import argparse
import sys, zipfile, io, json

parser = argparse.ArgumentParser(description='Run the pooled cliff and Williams diagnostics')
parser.add_argument('--reference-results-zip', required=True, type=Path)
parser.add_argument('--predictions', required=True, type=Path)
parser.add_argument('--output-dir', required=True, type=Path)
parser.add_argument('--rdkit-path', type=Path)
args = parser.parse_args()
if args.rdkit_path:
    sys.path.insert(0, str(args.rdkit_path.resolve()))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem,DataStructs,RDLogger,rdBase
from rdkit.Chem import Descriptors,rdFingerprintGenerator
from sklearn.preprocessing import StandardScaler
RDLogger.DisableLog('rdApp.*')
if rdBase.rdkitVersion != '2026.03.2':
    raise RuntimeError(f'RDKit 2026.03.2 required to reproduce this experiment; found {rdBase.rdkitVersion}')
O = args.output_dir
O.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(args.reference_results_zip)
def csv(n):return pd.read_csv(io.BytesIO(z.read(n)))
def npz(n):return np.load(io.BytesIO(z.read(n)),allow_pickle=False)
d=pd.read_csv(args.predictions); assert len(d)==2864
y=d.y_true.to_numpy(float); pred=d['Dynamic-SLSQP'].to_numpy(float)
mols=[Chem.MolFromSmiles(s) for s in d.SMILES];assert all(m is not None for m in mols)
can=[Chem.MolToSmiles(m) for m in mols]
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
fps=[gen.GetFingerprint(m) for m in mols]
rows=[]
for i in range(len(mols)-1):
 sims=np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i],fps[i+1:]))
 ix=np.flatnonzero((sims>=.6)&(np.abs(y[i+1:]-y[i])>=.75))
 for off in ix:
  j=i+1+int(off);rows.append((i,j,can[i],can[j],float(sims[off]),float(y[i]),float(y[j]),float(pred[i]),float(pred[j]),d.split.iloc[i],d.split.iloc[j]))
pairs=pd.DataFrame(rows,columns=['idx1','idx2','smiles1','smiles2','Tanimoto','pLD50_1','pLD50_2','pred_1','pred_2','split1','split2'])
pairs['true_signed']=pairs.pLD50_2-pairs.pLD50_1;pairs['pred_signed']=pairs.pred_2-pairs.pred_1
pairs['true_abs']=pairs.true_signed.abs();pairs['pred_abs']=pairs.pred_signed.abs();pairs['direction_correct']=np.sign(pairs.true_signed)==np.sign(pairs.pred_signed);pairs['underestimated']=pairs.pred_abs<pairs.true_abs
strict=pairs[(pairs.Tanimoto>=.7)&(pairs.true_abs>=1)].copy();relaxed=pairs.copy()
def keypairs(frame,a,b):return {tuple(sorted((x,y))) for x,y in zip(frame[a],frame[b])}
checks={}
for name,frame,refname in [('strict',strict,'03_strict_structure_toxicity_cliffs.csv'),('relaxed',relaxed,'04_relaxed_structure_toxicity_cliffs.csv')]:
 ref=csv('03_四节主模型重跑/results/posthoc/test_cliffs/'+refname)
 testonly=frame[(frame.split1=='test')&(frame.split2=='test')]
 checks[name+'_test_pairs_match_archived']=keypairs(ref,'smiles1','smiles2')==keypairs(testonly,'smiles1','smiles2')
 checks[name+'_archived_test_n']=len(ref);checks[name+'_recomputed_test_n']=len(testonly)
 if not checks[name+'_test_pairs_match_archived']:raise ValueError('Pair replay mismatch '+name)
 frame.to_csv(O/f'cliff_{name}_combined_private.csv',index=False,encoding='utf-8-sig')
def summ(frame):
 return {'n_pairs':len(frame),'n_unique_molecules':len(set(frame.smiles1)|set(frame.smiles2)),'mean_true_abs_delta':float(frame.true_abs.mean()),'mean_pred_abs_delta':float(frame.pred_abs.mean()),'direction_accuracy':float(frame.direction_correct.mean()),'underestimated_fraction':float(frame.underestimated.mean()),'underestimated_count':int(frame.underestimated.sum()),'pair_abs_delta_mae':float(np.mean(abs(frame.true_abs-frame.pred_abs))),'split_pair_counts':{f'{x}-{y}':int(((frame.split1==x)&(frame.split2==y)).sum()) for x,y in [('val','val'),('val','test'),('test','test')]}}
cliff={'rdkit_version':rdBase.rdkitVersion,'strict':summ(strict),'relaxed':summ(relaxed),'replay_validation':checks,'thresholds':'strict Tanimoto>=0.70 and |delta pLD50|>=1; relaxed Tanimoto>=0.60 and |delta pLD50|>=0.75; relaxed includes strict','scope':'2864 pooled fixed holdout molecules, including cross-split pairs; pairs are dependent; observed-label defined; exploratory'}
(O/'cliff_summary.json').write_text(json.dumps(cliff,indent=2,ensure_ascii=False),encoding='utf-8')
fig,axs=plt.subplots(1,2,figsize=(10,4.3))
for ax,frame,title in zip(axs,[strict,relaxed],['Strict criteria','Relaxed criteria']):
 ax.scatter(frame.true_abs,frame.pred_abs,s=22,alpha=.7,color='#287c83'); mx=max(frame.true_abs.max(),frame.pred_abs.max())*1.08;ax.plot([0,mx],[0,mx],'--',color='#777777');ax.set(xlim=(0,mx),ylim=(0,mx),xlabel='Observed |ΔpLD₅₀|',ylabel='Predicted |ΔpLD₅₀|',title=f'{title} (n={len(frame)} pairs)')
fig.tight_layout();fig.savefig(O/'combined_cliffs.png',dpi=300,bbox_inches='tight');fig.savefig(O/'combined_cliffs.pdf',bbox_inches='tight');plt.close(fig)
features=npz('03_四节主模型重跑/results/posthoc/williams/descriptor_values.npz');xtr=np.asarray(features['train']); xtest=np.asarray(features['test']); assert xtr.shape==(11454,10) and xtest.shape==(1432,10)
fns=[Descriptors.MolWt,Descriptors.MolLogP,Descriptors.TPSA,Descriptors.NumHDonors,Descriptors.NumHAcceptors,Descriptors.NumRotatableBonds,Descriptors.NumAromaticRings,Descriptors.FractionCSP3,Descriptors.BertzCT,Descriptors.NumHeteroatoms]
xval=np.asarray([[f(m) for f in fns] for m in mols[:1432]],float)
xtest_replay=np.asarray([[f(m) for f in fns] for m in mols[1432:]],float)
maxerr=float(np.max(np.abs(xtest_replay-xtest)));assert np.allclose(xtest_replay,xtest,rtol=1e-6,atol=1e-6),maxerr
sc=StandardScaler().fit(xtr);A=np.column_stack([np.ones(len(xtr)),sc.transform(xtr)]);B=np.column_stack([np.ones(len(d)),sc.transform(np.vstack([xval,xtest]))]);inv=np.linalg.pinv(A.T@A,hermitian=True)
ht=np.einsum('ij,jk,ik->i',A,inv,A);hh=np.einsum('ij,jk,ik->i',B,inv,B)
ar=npz('00_主模型结果/cross_fitted_arrays.npz'); yp=np.asarray(ar['oof_candidates'])@np.asarray(ar['weights']); yt=np.asarray(ar['y_train']); resid=yt-yp;sd=float(np.std(resid,ddof=1));zt=resid/sd;zh=(y-pred)/sd;hs=33/len(yt)
def counts(h,v):return {'n':len(h),'high_leverage':int((h>hs).sum()),'abs_standardized_residual_gt_3':int((np.abs(v)>3).sum())}
will={'train':counts(ht,zt),'combined':counts(hh,zh),'validation':counts(hh[:1432],zh[:1432]),'test':counts(hh[1432:],zh[1432:]),'leverage_threshold':hs,'train_oof_residual_sd':sd,'rdkit_version':rdBase.rdkitVersion,'recomputed_test_descriptor_max_abs_diff':maxerr,'limits':'OOF weights fitted on same train OOF; descriptor-space leverage is not exact nonlinear model applicability domain; validation descriptors recomputed with historical RDKit 2026.03.2.'}
(O/'williams_summary.json').write_text(json.dumps(will,indent=2),encoding='utf-8')
fig,ax=plt.subplots(figsize=(7,5.3));ax.scatter(ht,zt,s=7,alpha=.17,label='Training OOF (weights fitted)',c='#4c78a8');ax.scatter(hh,zh,s=13,alpha=.5,label='Combined held-out',c='#d36652');ax.axvline(hs,c='black',ls='--',lw=1);ax.axhline(3,c='gray',ls='--',lw=1);ax.axhline(-3,c='gray',ls='--',lw=1);ax.set(xlabel='Leverage in standardized 10-descriptor space',ylabel='Residual / SD(training OOF residuals)');ax.legend(frameon=False);fig.tight_layout();fig.savefig(O/'combined_williams.png',dpi=300,bbox_inches='tight');fig.savefig(O/'combined_williams.pdf',bbox_inches='tight');plt.close(fig)
print(json.dumps({'cliffs':cliff,'williams':will},indent=2))
