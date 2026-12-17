# M3T-Ensemble implementation

The entry point `python run.py` in the repository root delegates to `model_640/03_main.py`. The implementation reads training molecules from `train.csv` and test molecules from `test.csv`. It checks for missing values, invalid SMILES, duplicate SMILES strings and overlap between files. The cache records the ordered SMILES hash and checks feature dimensions.

## Representation and training

Five shuffled folds partition the training set (seed 42). In each round, four folds supply training examples. A subset of about 10% of these examples selects the epoch with the lowest Log-Cosh loss among 50 epochs for each feature network. Preprocessing is then fitted again on the complete four folds. Five networks initialized with seeds 42, 1024, 2026, 8888 and 9999 train for the selected epoch counts. The remaining fold supplies out-of-fold predictions.

Each network receives a ChemBERTa representation, 2D features (10 continuous descriptors, 167 MACCS keys and a 1,024-bit Morgan fingerprint) and 3D features. The 3D standardizer uses the 22 continuous channels from training molecules with valid conformers. Invalid conformers keep zero descriptors. The validity flag remains unchanged.

The five frozen networks produce a 640-dimensional representation by concatenating five 128-dimensional vectors in seed order. Eight regressors use this representation independently.

- The 640 → 256 → 128 → 1 MLP uses batch normalization, GELU, Log-Cosh loss and AdamW. Each fold uses seed 1024, learning rate 0.0003, weight decay 0.01, batch size 64 and 50 epochs.
- Ridge uses alpha 453.48785081285916. ElasticNet uses alpha 0.0059316562159696905 and an L1 ratio of 0.1. These settings are fixed across folds.
- The other regressors are Bayesian Ridge, histogram gradient boosting, random forest, extra trees and distance-weighted K-nearest neighbors.

## Weight estimation and prediction

Predictions are transformed back to pLD₅₀ before aggregation. SLSQP minimizes the mean squared error of the weighted out-of-fold predictions plus a squared distance penalty toward a reference vector. The penalty multiplier is 0.015 times the variance of the training labels. The reference vector assigns 0.5 to the MLP and 0.5/7 to each other regressor. It also initializes the optimizer. Weights are nonnegative and sum to one.

For each test molecule, average the five fold predictions for each regressor, then take the weighted sum of the eight averages. Use full precision for all computations. The training residuals computed with these weights describe the fit of the ensemble to its weight-estimation data.

The [current reference](../results/reference_20261214/) describes the test results and the use of test performance in seed selection. See the [main instructions](../README.md) for training and prediction commands.
