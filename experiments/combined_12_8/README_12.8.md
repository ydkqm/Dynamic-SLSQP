# Additional December 8 analyses

Run `calculate_additional.py --reference-results-zip <12.4-results.zip> --output-dir <work>` to build `baseline_combined_predictions.csv`.

```bash
python experiments/combined_12_8/paired_xgboost.py --predictions <work>/baseline_combined_predictions.csv --output-dir <work>
python experiments/combined_12_8/robustness.py --reference-results-zip <12.4-results.zip> --predictions <work>/baseline_combined_predictions.csv --output-dir <work>
python experiments/combined_12_8/conformer_sensitivity.py --reference-archive <unpacked-11.27> --fixed-model-run <complete-12.4-model-run> --output-dir <work>/conformers
```

The diagnostics with molecular descriptors use RDKit 2026.03.2. The conformation command requires the verified, unpacked 11.27 checkpoints, preprocessors, original feature cache and old downstream models, together with the five 12.4 fixed-regressor bundles. The 12.8 result ZIP preserves the lighter reference prediction inputs. The separately saved model cache contains the model artifacts. Pass `--rdkit-path` if that RDKit build is installed outside the active Python environment.
