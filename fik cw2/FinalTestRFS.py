"""FinalTestRFS.py - predict relapse-free survival (RFS) for a test file.

Usage (from the project folder):
    python FinalTestRFS.py

Reads the test file at TEST_PATH and writes RFSPrediction.csv
(patient ID in column 1, predicted RFS in column 2).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dev"))                 # so utils.py can be imported
from utils import load_data, load_test, build_pipeline, REQUIRED_COLS

MODEL_PATH = ROOT / "models" / "rfs_model.joblib"
TRAIN_PATH = ROOT / "data" / "TrainDataset2026.xls"
TEST_PATH = ROOT / "data" / "FinalTestDataset2026.xls"
OUT_PATH = ROOT / "output" / "RFSPrediction.csv"


def train_again():
    """Backup: same model as notebook 04, trained again from the training file."""
    X, y = load_data(TRAIN_PATH, "rfs")
    drop = [c for c in X.columns if c not in REQUIRED_COLS]        # keep ER, HER2, Gene only
    model = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs")
    pipe = build_pipeline(model, X, gene_mode="onehot", drop_cols=drop)
    return pipe.fit(X, y)


def main():
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Test file not found: {TEST_PATH}. Put it there, or change TEST_PATH.")

    ids, X_test = load_test(TEST_PATH)               # 999 -> missing, no rows removed

    absent = [c for c in REQUIRED_COLS if c not in X_test.columns]
    if absent:
        raise ValueError(f"Test file is missing required columns: {absent}")

    try:
        pred = joblib.load(MODEL_PATH).predict(X_test)
    except Exception as err:
        print(f"Saved model could not be used ({err}). Training again from the training file.")
        pred = train_again().predict(X_test)

    pred = np.clip(pred, 0, None)                     # survival time cannot be negative

    out = pd.DataFrame({"ID": ids, "RFS": pred.round(2)})
    OUT_PATH.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(out)} patients | predicted RFS from {out['RFS'].min():.1f} to {out['RFS'].max():.1f} "
          f"(median {out['RFS'].median():.1f})")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()