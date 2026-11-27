# Changelog

## 640-dimensional Dynamic-SLSQP workflow

- The main predictor combines a new MLP trained on five concatenated 128-dimensional representations with seven conventional regressors. All eight predictions enter the SLSQP optimization; no 1.10 candidate-screening rule is used.
- The default new-molecule prediction is the weighted Dynamic-SLSQP ensemble. The standalone `ConcatMLP_640` predictor remains available as an explicitly selected reference.
- The 27 November 2026 run and its fixed-split results are identified separately from earlier model runs. Its validation and test data had been inspected in previous experiments; the reported comparison is exploratory.
- Feature-network checkpoints, fitted preprocessors, new MLP heads, fitted conventional regressors and ensemble weights are required to replay the full model. Data and trained artifacts are not included.
- The 640-dimensional workflow records the run's unscaled physicochemical descriptor values alongside prediction and metadata files.

## Earlier packaging

The earlier release packaged data preparation, cache provenance, model training, and saved-predictor replay for the previous ensemble workflow. That workflow's `DL_mean` candidate is not the 640-dimensional MLP candidate used in the current main model.
