# Input data

The mouse intravenous LD₅₀ data were obtained from [TOXRIC](https://toxric.bioinforai.tech/download) on 21 November 2025. Keep the source column names `Canonical SMILES` and `mouse_intravenous_LD50`. Values must already be on the pLD₅₀ scale. The scripts read them directly.

Run `python prepare_data.py --raw-csv data/raw.csv --output-dir data/fixed` from the project root. Keep the input order fixed. After SMILES checks, the ordered filter retains a molecule when its maximum Tanimoto similarity to previously retained compounds is below 0.80, using a radius-2, 2,048-bit Morgan fingerprint. The script checks labels and uses seed 42 to assign the 80% training and 20% test sets. A fixed reordering within the test set preserves published row indices.

| Input | Compounds | Use |
|---|---:|---|
| `train.csv` | 11,454 | Fold-wise preprocessing, epoch selection, regression fitting and weight estimation |
| `test.csv` | 2,864 | Test predictions and evaluation |

The published results are specific to this split. The MLP initialization seed was chosen after inspecting test performance. The two training inputs are listed in `preparation_audit.json` along with file checksums. The first data row has index 0. Raw data and molecule-level predictions are kept outside the public repository.
