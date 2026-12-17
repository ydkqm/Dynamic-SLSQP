# M3T-Ensemble reference results

The 14 December 2026 experiment trained 25 feature networks, five MLP regressors and 35 conventional regressors. The 17 December update uses the same predictions and weights. The reported data split contains 11,454 training molecules and 2,864 test molecules. Performance on the test molecules informed the choice of MLP seed, which limits the interpretation of these results.

| File | Contents |
|---|---|
| [test_metrics.csv](test_metrics.csv) | Test scores for M3T-Ensemble and two component-based comparisons |
| [ensemble_weights.csv](ensemble_weights.csv) | Eight global weights and individual training out-of-fold MSE values |
| [strategy_metrics.csv](strategy_metrics.csv) | Five strategies evaluated using the same test molecules |
| [fusion_ablation_metrics.csv](fusion_ablation_metrics.csv) | Feature combinations and ablations with the recorded experiment dates |
| [baseline_metrics.csv](baseline_metrics.csv) | Regressor comparisons using the shared features |
| [M3T-Ensemble_Fig1.png](M3T-Ensemble_Fig1.png) | Predictions, cliff analyses, applicability domain and conformer sensitivity |
| [provenance.json](provenance.json) | Training configuration, selected epochs, file hashes and original execution record |

Cross-Attention used a separate training-duration selection step on the training out-of-fold predictions. The lowest selection loss was at epoch 14. The attention model was initialized again and fitted on all 11,454 training rows for 14 epochs. The underlying regressors had already generated the candidate predictions. The duration selection did not rerun the base-model folds. The 640-dimensional MLP regressor used 50 epochs in every fold.
