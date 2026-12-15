Do not commit raw datasets by default. Obtain mouse intravenous LD50 data from
https://toxric.bioinforai.tech/download and confirm that the supplied labels are
already negative-logarithmic molar-dose pLD50 values. The scripts do not convert
mass doses or apply an additional negative logarithm.
The original study download date was 2025-11-21. Data redistribution permissions
must be checked before publishing data. Dataset files are not included here.

Fresh training reads `train.csv` and `combined_test.csv`. Keep the validation rows
before the original test rows when building the reference combined file.
`prepare_data.py` exports the historical subsets for replay workflows.
