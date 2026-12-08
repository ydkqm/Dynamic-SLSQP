# December 8, 2026 reference

Dynamic-SLSQP uses the training fit, model settings and eight fixed ensemble weights of the December 4 reference. The two original held-out subsets were combined after verifying sample identities and alignment. Test metrics are computed over the 2,864 pooled individual predictions. Both subsets had previously been examined during MLP seed selection.

The fusion, ablation, strategy and baseline tables were recomputed from aligned per-molecule predictions. Paired XGBoost statistics, the combined-set cliff analysis, the descriptor-space Williams diagnostic and the 20-molecule conformer sensitivity analysis were rerun on the combined evaluation scope. Conformer selection starts from the larger test pool and retains the archived conformer seed per molecule.

The December 4 literature comparison survives as a historical record. Its three baselines do not have verified pooled test results.
