# Changelog

## 2026-12-17

Use the name M3T-Ensemble (Multimodal Molecular Toxicity Ensemble). The current training entry reads train.csv and test.csv directly. Test row indices are zero-based and align with the conformer analysis. The updated figure and tables preserve the December 14 predictions. SLSQP estimates the eight shared weights. The reported results are specific to the test set examined during MLP seed selection.

The previous release is available at commit cfadbad20477b0f7e89c907379405e692fbb3e96. Historical scripts and dated summaries retain the identifiers that were used to run those experiments.

## 2026-12-14

Train all 25 feature networks from initialization by default. Refit the five MLPs, 35 conventional regressors and SLSQP weights. Report the pooled test metrics from the AutoDL run and retain the December 8 case as a dated reference.

## 2026-12-08

Evaluate the fixed December 4 reference on the two pooled held-out subsets. Report the 2,864-molecule test metrics from individual predictions.

## 4 December 2026: fixed regularization across folds

- Fix the Ridge and ElasticNet regularization strengths across the five folds while fitting each fold separately.
- Refit SLSQP on the eight candidates and Cross-Attention on the same out-of-fold matrix.
- Add 12.4 summaries and retain the previous per-fold-selection results for reference.

## 2 December 2026: skip 3D scaling for invalid conformers

- Apply the existing fold scaler only to valid 3D rows. Invalid rows enter the network with zero continuous descriptors and the original validity flag.
- Matched the original model inputs and verified identical saved-model predictions under both preprocessing paths for the fixed validation and test splits.

## 28 November 2026: fixed seed1024 for the new 640-dimensional MLP

- Kept the original25 feature networks, matching preprocessing and fitted seven-regressor models unchanged.
- Fixed seed1024 in all five new MLPs, with the architecture, loss, optimizer and other training settings unchanged; refitted SLSQP on the new OOF matrix.
- Updated main/strategy/weight summaries from saved predictions, and refitted the unchanged Cross-Attention combiner on the same eight columns (11 epochs).
- Recorded that seed1024 was selected after fixed validation/test inspection; retained all five seed summaries.
- Kept molecule rows, raw datasets, feature caches and trained binaries out of the public source repository.

## 27 November 2026: downstream refit with the original 25 networks fixed

- Reused the verified original 25 feature networks and matching preprocessors without updating their parameters.
- Fitted five new 640-dimensional MLPs, seven conventional regressors per fold and new training-OOF SLSQP weights; saved fitted inference objects.
- Updated the reference metrics from this actual completed downstream run.
- Refit the unchanged Cross-Attention method on this exact new eight-candidate matrix. Static-7ML now uses the arithmetic mean of this same matrix's seven regressor columns.
- The root training entry continues to require a nonempty original-network archive; the scientific training implementation and attention formulas were not changed.
- Data, per-molecule predictions, raw feature caches and trained binary objects are not bundled in the source repository.
