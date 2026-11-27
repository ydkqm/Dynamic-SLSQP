# Dynamic-SLSQP: 640-dimensional feature workflow

This directory contains the main Dynamic-SLSQP workflow for mouse intravenous acute toxicity prediction on the pLD₅₀ scale. It trains a 640-dimensional MLP and seven conventional regressors separately, then combines their predictions using weights fitted to training-set out-of-fold predictions.

## Training procedure

The training set is divided into five folds using a fixed random seed. In each round, the other four folds are used to train five feature networks, with seeds 42, 1024, 2026, 8888 and 9999. Within that training portion, a 90%/10% split is used to select each network's training epoch from at most 50 epochs. Preprocessors are then fitted again on the full training portion, and the network is reinitialized and trained on it for its selected number of epochs.

Each fitted feature network outputs a 128-dimensional hidden representation. The five networks are frozen and their representations are concatenated in seed order to produce 640 features. One new MLP and seven conventional regressors are fitted independently in each round. The MLP architecture is 640→256→128→1, with batch normalization and GELU after the two hidden layers. The recorded run used Log-Cosh loss and AdamW with learning rate 3 × 10⁻⁴, weight decay 1 × 10⁻², batch size 64 and a fixed 50 epochs for each new MLP. The output is transformed back to the original pLD₅₀ scale using the corresponding round's target transformer.

The eight candidates, in order, are `ConcatMLP_640`, `Ridge`, `Bayes`, `Elastic`, `GBR`, `RF`, `ET`, and `KNN`; `GBR` denotes the histogram gradient boosting regressor. Each training molecule receives a prediction from the round in which it was held out. SLSQP optimizes one nonnegative weight per candidate, constrained to sum to one, using the complete training out-of-fold prediction matrix. All eight candidates are included. The objective is mean squared error plus 0.015 times the variance of the training labels times the sum of squared deviations from reference weights: 0.5 for the MLP and 0.5/7 for each regressor. The fitted weights are shared across molecules. The metric obtained on this same matrix after fitting weights is not independent validation of the ensemble.

For validation, test and new molecules, candidate predictions are inverse-transformed separately for each round and then averaged over the five rounds. The resulting eight values are combined with the fixed SLSQP weights. The standalone `ConcatMLP_640` value is available as a reference; it is one candidate, not the complete Dynamic-SLSQP prediction.

## Setup and training

Install the packages in `requirements.txt` and a PyTorch build appropriate for your hardware. The feature extractor uses `DeepChem/ChemBERTa-77M-MTR`. Supply separate `train.csv`, `val.csv`, and `test.csv` with `Canonical SMILES` and `mouse_intravenous_LD50` columns; labels are already pLD₅₀ values. The dataset and trained weights are not distributed here.

From this directory:

```bash
python 03_main.py --data-dir /path/to/splits --cache-dir /path/to/cache --output-dir /path/to/results --save-ml-models
```

Choose an empty output directory. `--save-ml-models` is needed to run the full ensemble on new molecules. `model_metrics.csv` separates `Dynamic_SLSQP_640` from its standalone and other reference predictors. `cross_fitted_arrays.npz` records candidate predictions and weights; `val_predictions.csv` and `test_predictions.csv` contain the full weighted model predictions. `raw_phys_features.npz` records the exact unscaled physicochemical descriptor values used for this run.

An existing compatible feature-network run can be supplied with `--base-run-dir`; it must remain available or be supplied again at prediction time. `--trust-legacy-cache` allows unsigned feature caches and should only be used after independently checking their source and molecule order; a new cache is preferable when provenance is unknown.

## Predict

From this directory:

```bash
python predict_new.py --run-dir /path/to/results --input-csv /path/to/new_molecules.csv --cache-dir /path/to/new_cache --output-csv /path/to/predictions.csv
```

The default `--strategy dynamic` returns the eight candidates and the ensemble prediction in `pred_pLD50`. It requires saved regressors, feature networks, preprocessors, MLP heads and SLSQP weights. `--strategy concatmlp` returns only the standalone MLP reference. If an original feature-network run was reused and moved, pass `--base-run-dir` with its current location. Existing output files are not overwritten.

The run verified and archived on 27 November 2026 obtained validation RMSE 0.4452658173 and test RMSE 0.4526551329 on the fixed split. The validation and test sets were previously inspected, so these figures are exploratory and do not constitute independent external validation.
