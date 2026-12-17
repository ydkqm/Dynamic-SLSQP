# M3T-Ensemble

**Multimodal Molecular Toxicity Ensemble** predicts mouse intravenous acute toxicity on the pLD₅₀ scale. The model integrates ChemBERTa sequence representations, 2D molecular features and 3D conformer features. It uses eight regressors. Sequential least squares programming (SLSQP) estimates one set of weights shared by all molecules.

## Evaluation on the reference split

The dataset contains 14,318 compounds from [TOXRIC](https://toxric.bioinforai.tech/download). The training set contains 11,454 compounds and the test set contains 2,864. The training procedure estimates the ensemble weights from out-of-fold predictions on the training set. Test performance was examined when choosing the MLP initialization seed. The metrics below describe this split. An independent dataset would be needed to assess external generalization.

| Model | Test molecules | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| M3T-Ensemble | 2,864 | 0.2015 | 0.3007 | 0.4489 | 0.6217 |

The [reference files](results/reference_20261214/) report the full-precision values, weights, epoch counts and computing environment from the 14 December 2026 run. The 17 December update preserves these predictions and reports the test set using a single row index. The [seed selection record](results/reference_20261128/selection_record.json) documents earlier model selection.

![Test predictions, threshold sensitivity, test-set cliffs, Williams plot and conformer sensitivity](results/reference_20261214/M3T-Ensemble_Fig1.png)

**Figure 1.** Panel a compares predictions with measurements on 2,864 test compounds. Panel b counts structure–toxicity cliff pairs across all 14,318 compounds. Panel c compares experimental and predicted absolute differences in pLD₅₀ for 14 strict and 71 relaxed pairs in the test set. The strict pairs are included in the relaxed group. Panel d shows leverage and standardized residuals. Panel e shows the mean and sample standard deviation across conformers of 20 test compounds. Its labels are zero-based row indices in `test.csv`.

## Reproduce the workflow

Install a build of PyTorch appropriate for the target hardware. Run the following commands from the repository root. Feature extraction requires access to `DeepChem/ChemBERTa-77M-MTR` locally or on first download.

```bash
python -m pip install -r requirements.txt
python prepare_data.py --raw-csv data/raw.csv --output-dir data/fixed
python run.py --data-dir data/fixed --cache-dir cache/m3t --output-dir results/main --device cuda --save-ml-models
```

Use `--device cpu` for CPU execution. Start with an empty output directory and a fresh cache. If the fixed files are available, place `train.csv` and `test.csv` in `data/fixed` and skip data preparation. Both require `Canonical SMILES` and `mouse_intravenous_LD50`. The latter must contain pLD₅₀ values. See [data preparation](data/README.md) for the retention rule and row order. The repository excludes molecule-level data and trained artifacts.

The training entry selects epochs and fits 25 feature networks from initialization. For each fold it concatenates five 128-dimensional representations, fits one MLP and seven conventional regressors and predicts the held-out training fold. The resulting 11,454 × 8 matrix and experimental pLD₅₀ values determine the ensemble weights. [Implementation notes](model_640/README.md) describe preprocessing and optimization.

## Evaluate a saved run

```bash
python model_640/combined_evaluation.py --run results/main --output results/replay
```

The evaluation checks stored predictions against the weighted candidate matrix. It writes `test_metrics.csv`, `test_predictions.csv`, `test_arrays.npz` and `test_provenance.json`. The training run stores full-precision weights in `ensemble_weights.csv`.

## Predict new molecules

```bash
python predict.py --run-dir results/main --input-csv data/new_molecules.csv --cache-dir cache/new --output-csv results/new_predictions.csv
```

The input requires `Canonical SMILES`. The default strategy `m3t` writes the eight predictions and the M3T-Ensemble prediction in `pred_pLD50`. Use `--strategy concatmlp` for the MLP alone. Keep the regressors saved by `--save-ml-models` for ensemble prediction.

## Checks and historical records

Run `python verify_release.py` for synthetic CPU tests of preparation, training, cache consistency, inference and metric calculation. These tests check software behavior. Reported test metrics come from the saved reference predictions.

Earlier dated results and the scripts in `experiments/` retain their original protocols and file conventions. Use the corresponding historical revision to replay an earlier experiment. The [change log](CHANGELOG.md) records the current release.
