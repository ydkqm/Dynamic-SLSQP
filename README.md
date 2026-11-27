# Dynamic-SLSQP

Dynamic-SLSQP predicts mouse intravenous acute toxicity on the pLD₅₀ scale. Its main model combines ChemBERTa representations, two-dimensional molecular features, and three-dimensional conformer descriptors. Five 128-dimensional neural representations are concatenated into 640 features, which are used by a new MLP and seven conventional regressors. Their eight predictions are combined with SLSQP weights fitted from training-set out-of-fold predictions.

## Model and evaluation

Five-fold cross-validation is performed on the training set. In each round, five feature networks are trained with different random seeds. An internal stopping split selects the training duration for each network; its preprocessing is then refitted and the network is reinitialized and trained on the full training portion for the selected duration. The five trained feature networks are frozen. Their 128-dimensional outputs form a 640-dimensional vector for a new 640→256→128→1 MLP and, independently, seven regression models: RidgeCV, BayesianRidge, ElasticNetCV, histogram gradient boosting, random forest, extra trees, and K-nearest neighbors.

The new MLP uses batch normalization, GELU, Log-Cosh loss and AdamW. The recorded run used a learning rate of 3 × 10⁻⁴, weight decay of 1 × 10⁻², batch size of 64 and 50 training epochs per fold. The seven regressors use their respective training objectives.

All eight candidates enter SLSQP; there is no 1.10 candidate-screening step. One nonnegative weight vector summing to one is fitted using the training out-of-fold matrix and labels, with a squared penalty toward a reference weight of 0.5 for the new MLP and 0.5/7 for each regressor. For a validation, test or new molecule, predictions are restored to the original pLD₅₀ scale and averaged across the five folds before applying the fixed weights. The fitted weights are global, not molecule-specific. The ensemble error calculated on the same out-of-fold predictions used to fit the weights is a fitting diagnostic, not an independent estimate of generalization.

For the run verified and archived on 27 November 2026, Dynamic-SLSQP achieved validation MSE 0.198262, MAE 0.294764, RMSE 0.445266 and R² 0.629756; test MSE 0.204897, MAE 0.307750, RMSE 0.452655 and R² 0.612051. These results refer to one fixed split; the validation and test sets had been inspected during previous experiments, so comparisons are exploratory rather than independent external validation.

## Setup and data

Install a PyTorch build appropriate to your device and the packages in `model_640/requirements.txt`. Feature extraction uses the pretrained `DeepChem/ChemBERTa-77M-MTR` model, which must be available locally or downloaded on first use. Data, trained model artifacts and feature caches are not included.

Place `train.csv`, `val.csv` and `test.csv` in `data/fixed/`. Each must contain `Canonical SMILES` and `mouse_intravenous_LD50`; labels must already be on the pLD₅₀ scale. The recorded split contains 11,454 training, 1,432 validation and 1,432 test molecules. The original endpoint dataset was downloaded from [TOXRIC](https://toxric.bioinforai.tech/download) on 21 November 2025.

Install the main-model dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train

From the repository root, choose new cache and output directories and run:

```bash
python run.py --data-dir data/fixed --cache-dir cache/main --output-dir results/main --save-ml-models
```

`--save-ml-models` saves the fitted conventional regressors required for later full-ensemble prediction and can require substantial disk space. Without it, the full eight-candidate ensemble cannot be replayed on new molecules. For reproducible feature extraction, preserve the data, run metadata, preprocessors and feature-network checkpoints together with the fitted 640-dimensional predictors and weights.

## Predict new molecules

Provide an input CSV with a `Canonical SMILES` column; labels are not needed:

```bash
python predict.py --run-dir results/main --input-csv data/new_molecules.csv --cache-dir cache/new --output-csv results/new_predictions.csv
```

The default prediction is Dynamic-SLSQP, also selectable with `--strategy dynamic`. The output includes the eight candidate predictions and their weighted result in `pred_pLD50`. `--strategy concatmlp` instead returns the standalone 640-dimensional MLP as a reference; it is not the full ensemble. The output path must not already exist. If feature networks were reused from another run and moved, provide their location using `--base-run-dir`.

See [model_640/README.md](model_640/README.md) for training details, saved artifacts and provenance. The top-level entry points delegate to this implementation.

## Verification

Run `python verify_release.py` for CPU checks of the saved 640-feature prediction path. These checks use synthetic offline inputs; they do not retrain the research experiment or download ChemBERTa. `model_provenance.json` identifies the verified training source, and `environment/reference_run_20261127.json` records the separate research-server environment.
