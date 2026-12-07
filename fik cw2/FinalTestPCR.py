"""FinalTestPCR.py - predict pCR for a test file.

Usage (from the project folder):
    python FinalTestPCR.py

Reads the test file at TEST_PATH and writes PCRPrediction.csv
(patient ID in column 1, predicted pCR 0/1 in column 2).
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dev"))                 # so utils.py can be imported
from utils import load_data, load_test, build_pipeline, RANDOM_STATE, REQUIRED_COLS

MODEL_PATH = ROOT / "models" / "pcr_model.joblib"
TRAIN_PATH = ROOT / "data" / "TrainDataset2026.xls"
TEST_PATH = ROOT / "data" / "FinalTestDataset2026.xls"   # change the name here if the test file is called something else
OUT_PATH = ROOT / "output" / "PCRPrediction.csv"


def train_again():
    """Backup: same model as notebook 02, trained again from the training file."""
    X, y = load_data(TRAIN_PATH, "pcr")
    drop = [c for c in X.columns if c not in REQUIRED_COLS]        # keep ER, HER2, Gene only
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    pipe = build_pipeline(model, X, gene_mode="onehot", ordinal_mode="number", drop_cols=drop)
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

    out = pd.DataFrame({"ID": ids, "pCR": pred})
    OUT_PATH.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(out)} patients | predicted pCR: {int(out['pCR'].sum())} ({out['pCR'].mean():.0%})")
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()