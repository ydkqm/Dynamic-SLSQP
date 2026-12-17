"""Train M3T-Ensemble from initialization using train.csv and test.csv."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_combined import main, run


if __name__ == '__main__':
    main()
