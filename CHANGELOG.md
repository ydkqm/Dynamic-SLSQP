# Changelog

## 27 November 2026: downstream refit with the original 25 networks fixed

- Reused the verified original 25 feature networks and matching preprocessors without updating their parameters.
- Fitted five new 640-dimensional MLPs, seven conventional regressors per fold and new training-OOF SLSQP weights; saved fitted inference objects.
- Updated the reference metrics from this actual completed downstream run.
- Refit the unchanged Cross-Attention method on this exact new eight-candidate matrix. Static-7ML now uses the arithmetic mean of this same matrix's seven regressor columns.
- The root training entry continues to require a nonempty original-network archive; the scientific training implementation and attention formulas were not changed.
- Data, per-molecule predictions, raw feature caches and trained binary objects are not bundled in the source repository.
