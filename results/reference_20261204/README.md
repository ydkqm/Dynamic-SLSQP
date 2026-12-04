# Dynamic-SLSQP reference results, 4 December 2026

This directory reports the fixed-regularization model and corresponding analyses on the established data split. The fixed strengths were selected as the medians of the previous fold-specific strengths. The training data, feature extractors, other six candidate fits and fold assignments were reused for the main-model update. The repository distributes aggregate results.

## Dependent analyses

The aggregate files cover the refreshed fusion and ablation runs, the frozen-baseline comparison and paired bootstrap, toxicity cliffs, descriptor-space coverage, conformer sensitivity and the literature model comparison. The 640-dimensional MLP and the other five untouched prediction columns were reused. The conformer check regenerated 195 conformers for the same 20 molecules using the archived settings and RDKit 2026.03.2. The earlier archived generation contained 193 conformers. Three independent ElasticNet fits in the fusion or ablation variants reached their 5000-iteration cap.
