# Fixed seed1024 reference summaries

The main model uses seed1024 for its new 640-dimensional MLP in all five folds. The original25 feature networks and their preprocessing are fixed. The seven conventional predictors are the verified fitted models from the seed42 run, with identical candidate prediction columns. SLSQP weights are fitted to the new eight-column training OOF matrix.

`model_metrics.csv` and `dynamic_weights.csv` summarize this main run. `strategy_metrics.csv` compares strategies using the same candidate matrix. `per_seed_metrics.csv` contains the five independent head-seed repetitions; `summary_mean_std.csv` records their mean and sample standard deviation. Predictions from these repetitions are not averaged to produce the main model.

Seed1024 was selected by the user after inspecting the fixed validation and test results. `selection_record.json` retains that choice. These metrics describe an inspected fixed split.

`artifact_sha256.json` identifies the archived source predictions and model objects; these source objects are not distributed here. `analysis_summary.json` and `cliff_summary_metrics.csv` contain aggregate diagnostics. Molecule structures, labels, individual predictions, caches and model binaries are excluded.
