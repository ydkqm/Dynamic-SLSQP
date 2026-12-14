# Dynamic-SLSQP: 640-dimensional feature workflow

This directory contains the Dynamic-SLSQP implementation for mouse intravenous acute toxicity prediction on the pLD₅₀ scale. The workflow trains 25 feature networks from initialization by default, fits one 640-dimensional MLP and seven conventional regressors in each fold, and combines their predictions using weights fitted to training-set out-of-fold predictions.

## Training procedure

Each of the five folds uses feature-network seeds 42, 1024, 2026, 8888 and 9999. The fold's training portion is split 90%/10% for epoch selection. Preprocessing is fitted on the 90% subset. For each seed, the lowest Log-Cosh loss on the 10% stopping subset over epochs 1–50 determines the epoch count. Preprocessing is then fitted on the complete training portion of the fold, and the reinitialized networks are trained there for their selected durations.

The scaler for the 22 continuous 3D descriptors is fitted on valid conformers from the corresponding training subset. At application time, it receives only rows with valid conformers. The continuous channels of invalid rows enter the network directly as zeros, with the binary validity flag carried through unchanged.

Each fitted feature network outputs a 128-dimensional hidden representation. The five networks are frozen and their representations are concatenated in seed order to produce 640 features. One new MLP and seven conventional regressors are fitted independently in each round. The MLP architecture is 640→256→128→1, with batch normalization and GELU after the two hidden layers. It uses Log-Cosh loss and AdamW with learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻², batch size 64 and a fixed 50 epochs. The new MLP's default seed is 1024 in every fold; no fold index is added to it. This setting does not change the original five feature-network seeds. Each checkpoint and run record stores the actual head seed and the rule `fixed_per_fold`. The output is transformed back to the original pLD₅₀ scale using the corresponding round's target transformer.

Across all five folds Ridge uses a fixed regularization strength of `453.48785081285916`. ElasticNet uses a fixed overall strength of `0.0059316562159696905` and an L1 mixing ratio of `0.1`. Each fixed strength is the median of the corresponding five fold-selected strengths in the previous training run.

The eight candidates, in order, are `ConcatMLP_640`, `Ridge`, `Bayes`, `Elastic`, `GBR`, `RF`, `ET`, and `KNN`; `GBR` denotes the histogram gradient boosting regressor. Each training molecule receives a prediction from the round in which it was held out. SLSQP optimizes one nonnegative weight per candidate, constrained to sum to one, using the complete training out-of-fold prediction matrix. All eight candidates are included. The objective is mean squared error plus 0.015 times the variance of the training labels times the sum of squared deviations from reference weights: 0.5 for the MLP and 0.5/7 for each regressor. The fitted weights are shared across molecules. The metric obtained on this same matrix after fitting weights is not independent validation of the ensemble.

For validation, test and new molecules, candidate predictions are inverse-transformed separately for each round and then averaged over the five rounds. The resulting eight values are combined with the fixed SLSQP weights. The standalone `ConcatMLP_640` value is available as a reference; it is one candidate, not the complete Dynamic-SLSQP prediction.

## Setup and training

Install the packages in `requirements.txt` and a PyTorch build appropriate for your hardware. The feature extractor uses `DeepChem/ChemBERTa-77M-MTR`. Supply separate `train.csv`, `val.csv`, and `test.csv` with `Canonical SMILES` and `mouse_intravenous_LD50` columns; labels are already pLD₅₀ values. The dataset and trained weights are not distributed here.

Use the training entry from the repository root.

```bash
python run.py --data-dir /path/to/splits --cache-dir /path/to/cache --output-dir /path/to/results --device cuda --save-ml-models
```

The root entry delegates to `03_main.py`. The command trains 25 feature networks, fits five 640-dimensional MLPs and 35 conventional regressors, and estimates eight SLSQP weights. Choose an empty output directory. The fitted conventional regressors needed for full-ensemble inference are saved with `--save-ml-models`.

`model_metrics.csv` gives metrics for each input partition. `cross_fitted_arrays.npz` records candidate predictions and weights. The two original input partitions have separate prediction files and are pooled for `combined_test_metrics.csv`. `raw_phys_features.npz` records the unscaled physicochemical descriptors used in the run.

For the historical workflow, `--base-run-dir` explicitly selects a run containing `diagnostics.json`, `cross_fitted_arrays.npz`, the original target-parity archive, and `saved_run/MSformer3DMLP/fold_1` through `fold_5`, each with its five selected network checkpoints and `preprocessors.joblib`. The archived run must remain available or be supplied again at prediction time. Use `--trust-legacy-cache` after checking the legacy cache source and molecule order.

## Predict

From this directory:

```bash
python predict_new.py --run-dir /path/to/results --input-csv /path/to/new_molecules.csv --cache-dir /path/to/new_cache --output-csv /path/to/predictions.csv
```

The default `--strategy dynamic` returns the eight candidates and the ensemble prediction in `pred_pLD50`. It requires saved regressors, feature networks, preprocessors, MLP heads and SLSQP weights. `--strategy concatmlp` returns only the standalone MLP reference. If an original feature-network run was reused and moved, pass `--base-run-dir` with its current location. Existing output files are not overwritten.

## Historical reference from 4 December

The 4 December 2026 reference keeps the original feature networks, preprocessors, seed-1024 MLPs and five other conventional candidate columns. Ridge and ElasticNet were fitted again on each fold with the fixed settings above. SLSQP weights were then fitted to the eight updated out-of-fold prediction columns. The earlier MLP seed comparison is documented in the [selection record](../results/reference_20261128/selection_record.json).

| Split | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Validation | 0.1980840980 | 0.2943761518 | 0.4450663973 | 0.6300871264 |
| Test | 0.2050772080 | 0.3072621824 | 0.4528545109 | 0.6117088425 |

These metrics were recomputed from the saved seed-1024 candidate predictions and weights. The fixed validation and test sets had been inspected previously, so comparisons are exploratory rather than independent external validation.

The [12.4 reference summaries](../results/reference_20261204/) contain the updated metrics and SLSQP weights. [Previous summaries](../results/reference_20261128/) document the per-fold selection protocol and historical seed comparison.

### Prediction strategy comparison on the 4 December fits

ConcatMLP-640 uses the first candidate column. Static-7ML is the equal mean of the same seven regressor columns used by Dynamic-SLSQP and Cross-Attention; it is not independently refitted. MLP-mean is the original feature-network prediction mean recorded in this same extraction run. Cross-Attention was fitted anew using the identical eight-candidate OOF matrix and the unchanged attention architecture and training settings. Its training duration was selected again from this run's training OOF predictions, giving 14 epochs.

| Strategy | Validation RMSE | Test RMSE |
|---|---:|---:|
| ConcatMLP-640 | 0.4459236376 | 0.4544492962 |
| Static-7ML | 0.4483898887 | 0.4539985493 |
| Dynamic-SLSQP | 0.4450663973 | 0.4528545109 |
| MLP-mean | 0.4462096036 | 0.4539245502 |
| Cross-Attention | 0.4454423286 | 0.4527752173 |

Dynamic-SLSQP had the lowest validation RMSE and Cross-Attention had the lowest test RMSE on this fixed split. The attention training duration was selected from the training candidate matrix. These fixed-split differences do not by themselves establish statistical significance.

A portable saved run can contain the verified original checkpoints directly under `saved_run/MSformer3DMLP/fold_N/`, with `base_run_dir` set to null. The predictor then loads them from the run directory. A saved run with replacement Ridge and ElasticNet models may share the other model artifacts from an earlier run. Supply `--shared-artifacts-run-dir` if that earlier run was moved. `trained_base_models_saved: false` records that these networks were reused rather than newly trained and does not prevent inference.

## Combined test evaluation on 14 December

For the 14 December full retraining, the two source files were pooled after fold-wise prediction to evaluate 2,864 molecules. Dynamic-SLSQP achieved MSE 0.2014944999, MAE 0.3007200107, RMSE 0.4488813874 and R² 0.6216637896. Both source partitions had been examined in the earlier MLP seed comparison. The reported metrics apply to this fixed split. [14 December reference](../results/reference_20261214/)
