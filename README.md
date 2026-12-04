# Dynamic-SLSQP

Dynamic-SLSQP predicts mouse intravenous acute toxicity on the pLD₅₀ scale. The current workflow **reuses the previously trained 25 feature networks and their corresponding preprocessors**. In each fold, the five networks provide 128-dimensional representations that are concatenated into 640 features. A new MLP and seven conventional regressors use those features separately; SLSQP combines their eight predictions using weights fitted from training-set out-of-fold predictions.

## Model and evaluation

The original feature networks combine ChemBERTa representations, two-dimensional molecular features and three-dimensional conformer descriptors. They were previously trained using five folds and five random seeds: 42, 1024, 2026, 8888 and 9999. Their training epochs had already been selected using internal stopping sets. The current workflow loads those saved networks and the matching preprocessing objects, verifies the fold indices and original predictions, and keeps the networks fixed. It does not repeat the original epoch search or update the original network parameters.

In each round, the five 128-dimensional representations form a 640-dimensional vector for one new 640→256→128→1 MLP and, independently, seven regression models: Ridge, Bayesian Ridge, ElasticNet, histogram gradient boosting, random forest, extra trees, and K-nearest neighbors. These downstream predictors are fitted using only that round's training portion.

The 3D standardizer is fitted on training molecules with valid conformers and applied only to their 22 continuous descriptor channels and to the same channels of other molecules with valid conformers. Invalid conformers bypass the transform and enter the model with 22 zero descriptors. The final validity flag retains its original value.

The new MLP uses batch normalization, GELU, Log-Cosh loss and AdamW, with a learning rate of 3 × 10⁻⁴, weight decay of 1 × 10⁻², batch size of 64 and 50 training epochs per fold. Its default random seed is 1024, used unchanged in each of the five folds. The original feature-network seeds remain 42, 1024, 2026, 8888 and 9999. KNN predicts from stored training samples using distance-weighted neighbours.

Across all five folds Ridge uses a fixed regularization strength of `453.48785081285916`. ElasticNet uses a fixed overall strength of `0.0059316562159696905` and an L1 mixing ratio of `0.1`. Each fixed strength is the median of the corresponding five fold-selected strengths in the previous training run.

All eight candidates enter SLSQP; there is no 1.10 candidate-screening step. One nonnegative weight vector summing to one is fitted using the training out-of-fold matrix and labels, with a squared penalty toward a reference weight of 0.5 for the new MLP and 0.5/7 for each regressor. For a validation, test or new molecule, predictions are restored to the original pLD₅₀ scale and averaged across the five folds before applying the fixed weights. The fitted weights are global, not molecule-specific. The ensemble error calculated on the same out-of-fold predictions used to fit the weights is a fitting diagnostic, not an independent estimate of generalization.

The 4 December 2026 reference keeps the original feature networks, preprocessors, seed-1024 MLPs and five other conventional candidate columns. Ridge and ElasticNet were fitted again on each fold with the fixed settings above. SLSQP weights were then fitted to the eight updated out-of-fold prediction columns. The earlier MLP seed comparison is documented in the [selection record](results/reference_20261128/selection_record.json).

| Split | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Validation | 0.1980840980 | 0.2943761518 | 0.4450663973 | 0.6300871264 |
| Test | 0.2050772080 | 0.3072621824 | 0.4528545109 | 0.6117088425 |

These metrics were recomputed from the saved seed-1024 candidate predictions and weights. The fixed validation and test sets had been inspected previously, so comparisons are exploratory rather than independent external validation.

The [12.4 reference summaries](results/reference_20261204/) contain the updated metrics and SLSQP weights. [Previous summaries](results/reference_20261128/) document the per-fold selection protocol and historical seed comparison.

## Setup and data

Install a PyTorch build appropriate to your device and the packages in `model_640/requirements.txt`. Feature extraction uses the pretrained `DeepChem/ChemBERTa-77M-MTR` model, which must be available locally or downloaded on first use. Data, trained model artifacts and feature caches are not included.

Place `train.csv`, `val.csv` and `test.csv` in `data/fixed/`. Each must contain `Canonical SMILES` and `mouse_intravenous_LD50`; labels must already be on the pLD₅₀ scale. The recorded split contains 11,454 training, 1,432 validation and 1,432 test molecules. The original endpoint dataset was downloaded from [TOXRIC](https://toxric.bioinforai.tech/download) on 21 November 2025.

Install the main-model dependencies:

```bash
python -m pip install -r requirements.txt
```

## Reuse the original networks and fit downstream predictors

From the repository root, choose new cache and output directories and run:

```bash
python run.py --data-dir data/fixed --cache-dir cache/main --base-run-dir /path/to/original_model --output-dir results/main --save-ml-models
```

`--base-run-dir` is required by the root training entry. Omitting it, or providing an empty path, is rejected before the scientific training function is called. The supplied original run must contain its 25 network checkpoints, five matching preprocessors, selected-epoch records and original prediction-parity arrays. An incompatible archive is rejected. The original networks are kept fixed; this command fits five new 640-dimensional MLPs, seven regressors per fold, and the final SLSQP weights.

`--save-ml-models` saves the fitted conventional regressors required for later full-ensemble prediction and can require substantial disk space. Without it, the full eight-candidate ensemble cannot be replayed on new molecules. Preserve the original run as well as the new downstream run. The new run records that the fitted regressors were saved. Full inference requires the complete corresponding model files and successful saved-candidate replay.

## Predict new molecules

Provide an input CSV with a `Canonical SMILES` column; labels are not needed:

```bash
python predict.py --run-dir results/main --input-csv data/new_molecules.csv --cache-dir cache/new --output-csv results/new_predictions.csv
```

The default prediction is Dynamic-SLSQP, also selectable with `--strategy dynamic`. The output includes the eight candidate predictions and their weighted result in `pred_pLD50`. `--strategy concatmlp` instead returns the standalone 640-dimensional MLP as a reference; it is not the full ensemble. The output path must not already exist. If feature networks were reused from another run and moved, provide their location using `--base-run-dir`.

See [model_640/README.md](model_640/README.md) for training details, saved artifacts and provenance. The root entry enforces reuse and then calls the scientific downstream fitting implementation once. It does not accept the separate four-section runner's `--existing-main-run` argument; use `predict.py` to predict with an already fitted downstream run.

## Same-matrix prediction strategy comparison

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

## Verification

Run `python verify_release.py` for CPU checks of the saved 640-feature prediction path. These checks use synthetic offline inputs; they do not retrain the research experiment or download ChemBERTa. `model_provenance.json` identifies the verified training source, and `environment/reference_run_20261128.json` records the separate research-server environment.
