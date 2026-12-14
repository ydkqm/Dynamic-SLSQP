# Dynamic-SLSQP reference for 14 December 2026

The AutoDL run trained 25 feature networks from initialization, fitted five 640-dimensional MLPs and 35 conventional regressors, and optimized one SLSQP weight vector. It used the same 11,454 training molecules and the same cached features as the 8 December reference. The evaluation pooled 2,864 molecules from the two 1,432-molecule source files. Both source files had been examined during the earlier MLP seed comparison.

| Model | n | MSE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|---:|
| Dynamic-SLSQP | 2,864 | 0.2014944999 | 0.3007200107 | 0.4488813874 | 0.6216637896 |

The combined metrics were checked against the saved per-molecule predictions and full-precision ensemble weights. The metrics file includes the standalone MLP and the equal mean of the seven conventional predictions from the same fit. [Metrics CSV](combined_test_metrics.csv)

The MLP head used seed 1024, 50 epochs and a batch size of 64 in all five folds. The provenance records the training flag values, selected feature-network epochs, input checksums and AutoDL environment. [Run provenance](provenance.json)

The eight weights were fitted to the 11,454 × 8 training prediction matrix. Each row was produced by the five-fold round that held out that molecule. The OOF MSE values in the file are per candidate. [Weight CSV](dynamic_weights.csv)

To run with the verified legacy caches in the reference experiment, use the following command from the repository root. The cache files contain molecular input features and must match the ordered data.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u run.py --data-dir data/fixed --cache-dir cache/main \
  --output-dir results/main --trust-legacy-cache --device cuda \
  --head-seed 1024 --head-epochs 50 --head-batch-size 64 --save-ml-models
```

The supplementary comparisons from the previous fit are recorded in the [8 December reference](../reference_20261208/).
