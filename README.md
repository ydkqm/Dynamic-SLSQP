# Dynamic-SLSQP

Dynamic-SLSQP predicts mouse intravenous acute toxicity on the pLD₅₀ scale. The default workflow trains all 25 feature networks from initialization. In each fold, the five fitted networks provide 128-dimensional representations that are concatenated into 640 features. An MLP and seven conventional regressors use those features separately. SLSQP combines their eight predictions using weights fitted from training-set out-of-fold predictions.

## Model and evaluation

The feature networks combine ChemBERTa representations, two-dimensional molecular features and three-dimensional conformer descriptors. Five networks in each fold use seeds 42, 1024, 2026, 8888 and 9999. Each network is trained for 50 epochs on the 90% inner training subset and evaluated on the 10% stopping subset after each epoch. The lowest stopping loss determines the epoch count. The preprocessing parameters and reinitialized networks are then fitted on the complete training portion of the fold. The fitted networks are frozen for feature extraction.

In each round, the five 128-dimensional representations form a 640-dimensional vector for one new 640→256→128→1 MLP and, independently, seven regression models: Ridge, Bayesian Ridge, ElasticNet, histogram gradient boosting, random forest, extra trees, and K-nearest neighbors. These downstream predictors are fitted using only that round's training portion.

The 3D standardizer is fitted on training molecules with valid conformers and applied only to their 22 continuous descriptor channels and to the same channels of other molecules with valid conformers. Invalid conformers bypass the transform and enter the model with 22 zero descriptors. The final validity flag retains its original value.

The new MLP uses batch normalization, GELU, Log-Cosh loss and AdamW, with a learning rate of 3 × 10⁻⁴, weight decay of 1 × 10⁻², batch size of 64 and 50 training epochs per fold. Its default random seed is 1024, used unchanged in each of the five folds. The original feature-network seeds remain 42, 1024, 2026, 8888 and 9999. KNN predicts from stored training samples using distance-weighted neighbours.

Across all five folds Ridge uses a fixed regularization strength of `453.48785081285916`. ElasticNet uses a fixed overall strength of `0.0059316562159696905` and an L1 mixing ratio of `0.1`. Each fixed strength is the median of the corresponding five fold-selected strengths in the previous training run.

All eight candidates enter SLSQP; there is no 1.10 candidate-screening step. One nonnegative weight vector summing to one is fitted using the training out-of-fold matrix and labels, with a squared penalty toward a reference weight of 0.5 for the new MLP and 0.5/7 for each regressor. For a test or new molecule, predictions are restored to the original pLD₅₀ scale and averaged across the five folds before applying the fixed weights. The fitted weights are global, not molecule-specific. The ensemble error calculated on the same out-of-fold predictions used to fit the weights is a fitting diagnostic, not an independent estimate of generalization.

The 14 December 2026 reference uses 11,454 training molecules and a pooled test set of 2,864 molecules. Both constituent subsets were examined during the earlier MLP seed comparison, so these metrics describe the fixed split. This run refits the feature networks, all 40 fold-specific regressors and the eight ensemble weights using the same input splits and cached molecular features as the 8 December reference.

| Set | n | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Combined test | 2,864 | 0.2014944999 | 0.3007200107 | 0.4488813874 | 0.6216637896 |

The metrics, weights and training configuration for the current main model are in the [14 December reference](results/reference_20261214/). The earlier fits and analyses are documented in the [8 December summaries](results/reference_20261208/), the [4 December reference](results/reference_20261204/) and the [MLP seed selection record](results/reference_20261128/selection_record.json).

## Setup and data

Install a PyTorch build appropriate to your device and the packages in `model_640/requirements.txt`. Feature extraction uses the pretrained `DeepChem/ChemBERTa-77M-MTR` model, which must be available locally or downloaded on first use. Data, trained model artifacts and feature caches are not included.

Place `train.csv` and `combined_test.csv` in `data/fixed/`. Each must contain `Canonical SMILES` and `mouse_intravenous_LD50`, with labels already on the pLD₅₀ scale. For the reference data, place the 1,432 rows from the original validation file first and the 1,432 rows from the original test file second. The fresh workflow reads the combined test file and extracts its features as one set. Only `train.csv` supplies samples for fitting the preprocessing parameters, regressors and ensemble weights. The original endpoint dataset was downloaded from [TOXRIC](https://toxric.bioinforai.tech/download) on 21 November 2025.

Install the main-model dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train from scratch

From the repository root, use an empty output directory. The following command trains on a CUDA GPU.

```bash
python run.py --data-dir data/fixed --cache-dir cache/main --output-dir results/main --device cuda --save-ml-models
```

The command selects training epochs, fits all five folds and estimates the ensemble weights. For a CPU run, use `--device cpu`. The combined test cache can reuse the original feature values when provenance records verify both historical cache files against the corresponding ordered rows. Otherwise, the combined features are computed from the combined input. The archived 14 December results record the original prediction run. To reproduce the earlier checkpoint workflow, supply its original three input files and an archived run via `--base-run-dir`.

`--save-ml-models` saves the fitted conventional regressors needed for full-ensemble prediction on new molecules. The combined evaluation is written to `combined_test_metrics.csv`, `combined_test_predictions.csv`, `combined_test_arrays.npz` and `combined_test_provenance.json`. Export them from an existing run with the evaluation command below.

```bash
python model_640/combined_evaluation.py --run results/main --output results/combined_test
```

## Predict new molecules

Provide an input CSV with a `Canonical SMILES` column; labels are not needed:

```bash
python predict.py --run-dir results/main --input-csv data/new_molecules.csv --cache-dir cache/new --output-csv results/new_predictions.csv
```

The default prediction is Dynamic-SLSQP, also selectable with `--strategy dynamic`. The output includes the eight candidate predictions and their weighted result in `pred_pLD50`. `--strategy concatmlp` instead returns the standalone 640-dimensional MLP as a reference; it is not the full ensemble. The output path must not already exist. If feature networks were reused from another run and moved, provide their location using `--base-run-dir`.

See the [model implementation notes](model_640/README.md) for training details and saved artifacts.

## Historical prediction strategy comparison on 8 December

The following comparison uses the 8 December candidate matrix. ConcatMLP-640 uses the first candidate column. Static-7ML is the equal mean of the same seven regressor columns used by Dynamic-SLSQP and Cross-Attention. MLP-mean is the mean of the five feature-network predictions from that run. Cross-Attention was fitted on the same eight-candidate OOF matrix. Its training duration was selected from those training predictions, giving 14 epochs.

| Strategy | Combined test RMSE |
|---|---:|
| ConcatMLP-640 | 0.4502066489 |
| Static-7ML | 0.4512029338 |
| Dynamic-SLSQP | 0.4489773413 |
| MLP-mean | 0.4500836076 |
| Cross-Attention | 0.4491237388 |

The same 2,864 molecules are used for all five strategies. The RMSE difference between Dynamic-SLSQP and Cross-Attention is approximately 0.00015 in this comparison.

For a from-scratch run, the predictor loads the feature networks directly from `saved_run/MSformer3DMLP/fold_N/` inside the fitted run. A historical run with replacement Ridge and ElasticNet models can share the other model artifacts. For a moved historical run of this type, use `--shared-artifacts-run-dir`.

## Verification

Run `python verify_release.py` for CPU checks of the entry points and the saved 640-feature prediction path with synthetic offline inputs. The scientific run and runtime are documented in the [14 December provenance](results/reference_20261214/provenance.json).
