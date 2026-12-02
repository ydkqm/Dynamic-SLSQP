# Dynamic-SLSQP: 640-dimensional feature workflow

This directory contains the scientific implementation of Dynamic-SLSQP for mouse intravenous acute toxicity prediction on the pLD₅₀ scale. The published workflow reuses the original 25 feature networks and their corresponding preprocessors, fits a new 640-dimensional MLP and seven conventional regressors separately, and combines their predictions using weights fitted to training-set out-of-fold predictions.

## Training procedure

The original feature networks had already been trained on five folds using seeds 42, 1024, 2026, 8888 and 9999. During that earlier training, each round's training portion was split 90%/10% to select each network's epoch from at most 50 epochs; the preprocessors and reinitialized networks were then fitted on the complete training portion. The current workflow loads the resulting 25 networks and five corresponding preprocessors. It verifies their fold indices, label order and original predictions against the supplied data, and does not repeat epoch selection or update those network parameters.

The scaler for the 22 continuous 3D descriptors is fitted on valid conformers from the corresponding training subset. At application time, it receives only rows with valid conformers. The continuous channels of invalid rows enter the network directly as zeros, with the binary validity flag carried through unchanged.

Each fitted feature network outputs a 128-dimensional hidden representation. The five networks are frozen and their representations are concatenated in seed order to produce 640 features. One new MLP and seven conventional regressors are fitted independently in each round. The MLP architecture is 640→256→128→1, with batch normalization and GELU after the two hidden layers. It uses Log-Cosh loss and AdamW with learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻², batch size 64 and a fixed 50 epochs. The new MLP's default seed is 1024 in every fold; no fold index is added to it. This setting does not change the original five feature-network seeds. Each checkpoint and run record stores the actual head seed and the rule `fixed_per_fold`. The output is transformed back to the original pLD₅₀ scale using the corresponding round's target transformer.

The eight candidates, in order, are `ConcatMLP_640`, `Ridge`, `Bayes`, `Elastic`, `GBR`, `RF`, `ET`, and `KNN`; `GBR` denotes the histogram gradient boosting regressor. Each training molecule receives a prediction from the round in which it was held out. SLSQP optimizes one nonnegative weight per candidate, constrained to sum to one, using the complete training out-of-fold prediction matrix. All eight candidates are included. The objective is mean squared error plus 0.015 times the variance of the training labels times the sum of squared deviations from reference weights: 0.5 for the MLP and 0.5/7 for each regressor. The fitted weights are shared across molecules. The metric obtained on this same matrix after fitting weights is not independent validation of the ensemble.

For validation, test and new molecules, candidate predictions are inverse-transformed separately for each round and then averaged over the five rounds. The resulting eight values are combined with the fixed SLSQP weights. The standalone `ConcatMLP_640` value is available as a reference; it is one candidate, not the complete Dynamic-SLSQP prediction.

## Setup and training

Install the packages in `requirements.txt` and a PyTorch build appropriate for your hardware. The feature extractor uses `DeepChem/ChemBERTa-77M-MTR`. Supply separate `train.csv`, `val.csv`, and `test.csv` with `Canonical SMILES` and `mouse_intravenous_LD50` columns; labels are already pLD₅₀ values. The dataset and trained weights are not distributed here.

Use the reuse-enforcing entry from the repository root:

```bash
python run.py --data-dir /path/to/splits --cache-dir /path/to/cache --base-run-dir /path/to/original_model --output-dir /path/to/results --save-ml-models
```

The root `run.py` requires a nonempty `--base-run-dir`, so a missing argument cannot silently cause the original 25 networks to be retrained. It parses the same downstream options as `03_main.py` and calls its `run(args)` function once. The scientific `03_main.py` is preserved for source provenance; its lower-level from-scratch branch is not the published reuse entry.

Choose an empty output directory. This command loads and freezes the original 25 networks, then trains five new 640-dimensional MLPs, fits seven regressors per fold and estimates the SLSQP weights. `--save-ml-models` is needed to run the full ensemble on new molecules. `model_metrics.csv` separates `Dynamic_SLSQP_640` from its standalone and other reference predictors. `cross_fitted_arrays.npz` records candidate predictions and weights; `val_predictions.csv` and `test_predictions.csv` contain the full weighted model predictions. `raw_phys_features.npz` records the exact unscaled physicochemical descriptor values used for this downstream run.

The supplied original run must contain `diagnostics.json`, `cross_fitted_arrays.npz`, the original target-parity archive, and `saved_run/MSformer3DMLP/fold_1` through `fold_5`, each with its five selected network checkpoints and `preprocessors.joblib`. It must remain available or be supplied again at prediction time. `--trust-legacy-cache` allows unsigned feature caches and should only be used after independently checking their source and molecule order; a new cache is preferable when provenance is unknown.

The root main-model entry does not accept `--existing-main-run`. Predicting with an already fitted downstream model uses the prediction entry below; fitting downstream predictors again creates a separate run.

## Predict

From this directory:

```bash
python predict_new.py --run-dir /path/to/results --input-csv /path/to/new_molecules.csv --cache-dir /path/to/new_cache --output-csv /path/to/predictions.csv
```

The default `--strategy dynamic` returns the eight candidates and the ensemble prediction in `pred_pLD50`. It requires saved regressors, feature networks, preprocessors, MLP heads and SLSQP weights. `--strategy concatmlp` returns only the standalone MLP reference. If an original feature-network run was reused and moved, pass `--base-run-dir` with its current location. Existing output files are not overwritten.

The current reference uses seed 1024 for the five new MLPs and newly fitted SLSQP weights. The original 25 feature networks, their preprocessors and the fitted seven-regressor models are reused; the seven conventional candidate columns are unchanged from the verified seed-42 run. Seed 1024 was selected after inspecting the fixed validation and test results for seeds 42, 1024, 2026, 8888 and 9999. These fixed-split results are therefore exploratory. The [selection record](../results/reference_20261128/selection_record.json), [all five seed results](../results/reference_20261128/per_seed_metrics.csv) and [across-seed summary](../results/reference_20261128/summary_mean_std.csv) are retained.

| Split | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Validation | 0.1980830742 | 0.2943759694 | 0.4450652472 | 0.6300890382 |
| Test | 0.2050754954 | 0.3072608773 | 0.4528526200 | 0.6117120851 |

These metrics were recomputed from the saved seed-1024 candidate predictions and weights. The fixed validation and test sets had been inspected previously, so comparisons are exploratory rather than independent external validation.

The [reference summaries](../results/reference_20261128/) include the complete metric tables, SLSQP weights, seed repetitions and aggregate analysis diagnostics.

## Same-matrix prediction strategy comparison

ConcatMLP-640 uses the first candidate column. Static-7ML is the equal mean of the same seven regressor columns used by Dynamic-SLSQP and Cross-Attention; it is not independently refitted. MLP-mean is the original feature-network prediction mean recorded in this same extraction run. Cross-Attention was fitted anew using the identical eight-candidate OOF matrix and the unchanged attention architecture and training settings. Its training duration was selected again from this run's training OOF predictions, giving 11 epochs.

| Strategy | Validation RMSE | Test RMSE |
|---|---:|---:|
| ConcatMLP-640 | 0.4459236376 | 0.4544492962 |
| Static-7ML | 0.4483879150 | 0.4539946984 |
| Dynamic-SLSQP | 0.4450652472 | 0.4528526200 |
| MLP-mean | 0.4462096036 | 0.4539245502 |
| Cross-Attention | 0.4453948811 | 0.4528894224 |

Attention stopping on OOF rows is not strict nested validation. These fixed-split differences do not by themselves establish statistical significance.

A portable saved run can contain the verified original checkpoints directly under `saved_run/MSformer3DMLP/fold_N/`, with `base_run_dir` set to null. The predictor then loads them from the run directory. `trained_base_models_saved: false` records that these networks were reused rather than newly trained and does not prevent inference.
