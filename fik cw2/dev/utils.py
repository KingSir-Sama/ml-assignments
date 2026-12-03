"""Helper functions for the pCR and RFS notebooks and the FinalTest scripts:
loading data, preprocessing, pipelines and cross-validation."""

import numpy as np
import pandas as pd

from IPython.display import display

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, PowerTransformer,
                                   QuantileTransformer, RobustScaler, StandardScaler)

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
RANDOM_STATE = 42       # Seed
MISSING_CODE = 999      # Missing Data

ID_COL = "ID"
PCR_COL = "pCR (outcome)"
RFS_COL = "RelapseFreeSurvival (outcome)"

# Clinical columns, grouped by type
BINARY_COLS = ["ER", "PgR", "HER2", "TrippleNegative", "LNStatus", "HistologyType"]
ORDINAL_COLS = ["ChemoGrade", "Proliferation", "TumourStage"]                       # ordered levels
AGE_COL = "Age"
GENE_COL = "Gene"                                                                   # 0/1, but many missing
REQUIRED_COLS = ["ER", "HER2", "Gene"]

# ----------------------------------------------------------------------
# Loading and cleaning data
# ----------------------------------------------------------------------
def load_data(path, task):
    """
    Return X (features) and y (target).
    task = "pcr" for classification, "rfs" for regression.
    """
    df = pd.read_excel(path)

    # turn 999 into nan
    df = df.replace(MISSING_CODE, np.nan)

    # Remove duplicates (cheap safety check)
    df = df.drop_duplicates().drop_duplicates(subset=ID_COL)

    # Drop the 5 pCR rows with blank output (RFS has none)
    target = PCR_COL if task == "pcr" else RFS_COL
    df = df.dropna(subset=[target])

    # Features = everything except the ID and the two targets
    X = df.drop(columns=[ID_COL, PCR_COL, RFS_COL])
    y = df[target]
    if task == "pcr":
        y = y.astype(int)
    return X, y

def load_test(path):
    """Read a test file, no rows removal (every patient needs a prediction)."""
    df = pd.read_excel(path).replace(MISSING_CODE, np.nan)
    to_drop = [c for c in [ID_COL, PCR_COL, RFS_COL] if c in df.columns]
    return df[ID_COL], df.drop(columns=to_drop)   # (ids, X_test)

def get_columns(X):
    """Split columns into (clinical_cols, mri_cols). MRI = everything not clinical."""
    clinical_cols = BINARY_COLS + ORDINAL_COLS + [AGE_COL, GENE_COL]
    mri_cols = [c for c in X.columns if c not in clinical_cols]
    return clinical_cols, mri_cols

# ----------------------------------------------------------------------
# Building the preprocessing + pipeline
# ----------------------------------------------------------------------
def _signed_log(x):
    """log that also works for negative numbers (some MRI features are negative)."""
    return np.sign(x) * np.log1p(np.abs(x))

def make_transform(name):
    """The 'reduce skew' step for MRI features."""
    if name == "yeo-johnson":
        return PowerTransformer(method="yeo-johnson", standardize=False)
    if name == "quantile":
        return QuantileTransformer(n_quantiles=100, output_distribution="normal",
                                   random_state=RANDOM_STATE)
    if name == "signed-log":
        return FunctionTransformer(_signed_log)
    raise ValueError(f"unknown transform: {name}")
    
def make_preprocessor(X, scaler="standard", transform=None, pca=None,
                      gene_mode="mode", ordinal_mode="number",
                      drop_cols=None, mri_only=False):
    """
    Build the cleaning steps.

    scaler       : "standard" or "robust"
    transform    : None, "yeo-johnson", "quantile" or "signed-log" (reduces skew in MRI features)
    pca          : None, or a number like 0.95 (keep 95% of the variance, MRI features only)
    gene_mode    : "mode", "indicator" or "onehot" (3 ways to handle missing Gene)
    ordinal_mode : "number" (ChemoGrade, Proliferation, TumourStage as scaled numbers)
                   or "onehot" (one 0/1 column per level). Age is always a number.
    drop_cols    : list of columns to remove, e.g. ["TrippleNegative"]
    mri_only     : True = use ONLY the MRI columns (no clinical, so no ER, HER2, Gene).
                   Only for checking how much signal MRI has by itself, never for a final model.
    """
    drop_cols = drop_cols or []
    if not mri_only and any(c in REQUIRED_COLS for c in drop_cols):
        raise ValueError("ER, HER2 and Gene must stay in the model")

    _, mri_cols = get_columns(X)
    mri_cols = [c for c in mri_cols if c not in drop_cols]
    binary_cols = [c for c in BINARY_COLS if c not in drop_cols]
    ordinal_cols = [c for c in ORDINAL_COLS if c not in drop_cols]
    age_cols = [c for c in [AGE_COL] if c not in drop_cols]

    # ordinal columns are numbers (scaled) or one-hot; Age is always a number
    num_cols = age_cols + (ordinal_cols if ordinal_mode == "number" else [])
    onehot_cols = ordinal_cols if ordinal_mode == "onehot" else []

    def make_scaler():
        return RobustScaler() if scaler == "robust" else StandardScaler()

    # MRI features: fill gaps -> (reduce skew) -> scale -> (PCA)
    mri_steps = [("fill", SimpleImputer(strategy="median"))]
    if transform is not None:
        mri_steps.append(("transform", make_transform(transform)))
    mri_steps.append(("scale", make_scaler()))
    if pca is not None:
        mri_steps.append(("pca", PCA(n_components=pca, svd_solver="full", random_state=RANDOM_STATE)))

    if mri_only:                                                    
        return ColumnTransformer([("mri", Pipeline(mri_steps), mri_cols)])

    # Numeric columns: fill gaps -> scale
    num_steps = [("fill", SimpleImputer(strategy="median")), ("scale", make_scaler())]

    # Ordinal columns as one-hot: fill gaps with the most common level -> one 0/1 column per level
    onehot_steps = [("fill", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))]

    # Gene has its own rule because many values are missing
    if gene_mode == "onehot":
        gene_step = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    else:
        gene_step = SimpleImputer(strategy="most_frequent",
                                  add_indicator=(gene_mode == "indicator"))

    return ColumnTransformer([
        # 0/1 columns: just fill gaps, no scaling needed
        ("binary", SimpleImputer(strategy="most_frequent"), binary_cols),
        ("gene", gene_step, [GENE_COL]),
        ("numeric", Pipeline(num_steps), num_cols),
        ("ordinal_onehot", Pipeline(onehot_steps), onehot_cols),
        ("mri", Pipeline(mri_steps), mri_cols),
    ])
    
class LassoSelect(BaseEstimator, TransformerMixin):
    """
    Pick features with an L1 (Lasso-style) model; features it sets to zero are dropped.
    The columns in keep_idx (ER, HER2, Gene) are always kept.
    pcr: C is the inverse penalty (smaller = fewer features).
    rfs: C is used as the Lasso alpha (larger = fewer features).
    """

    def __init__(self, task="pcr", C=0.1, keep_idx=()):
        self.task = task
        self.C = C
        self.keep_idx = keep_idx

    def fit(self, X, y):
        if self.task == "pcr":
            l1_model = LogisticRegression(
                l1_ratio=1,                  # pure L1 penalty: weak features get weight 0
                solver="liblinear",          # solver that supports L1
                C=self.C,                    # smaller C = stronger penalty
                class_weight="balanced",     # rare pCR class gets more weight
                random_state=RANDOM_STATE)
            l1_model.fit(X, y)
            weights = np.abs(l1_model.coef_).ravel()
        else:
            y_std = (np.asarray(y) - np.mean(y)) / np.std(y)    # standardise the target
            l1_model = Lasso(alpha=self.C, random_state=RANDOM_STATE)
            l1_model.fit(X, y_std)
            weights = np.abs(l1_model.coef_)
        keep = set(np.flatnonzero(weights > 0)) | set(self.keep_idx)   # selected + always-keep
        self.keep_idx_ = sorted(keep)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_idx_]

def build_lasso_pipeline(model, X, C, task="pcr", **prep_options):
    """Same as build_pipeline, with a Lasso selection step between prep and model."""
    drop_cols = prep_options.get("drop_cols") or []
    binary_cols = [c for c in BINARY_COLS if c not in drop_cols]
    n_gene = {"mode": 1, "indicator": 2, "onehot": 3}[prep_options.get("gene_mode", "mode")]

    # positions (in the prep output) of ER, HER2 and all Gene columns
    keep_idx = [binary_cols.index("ER"), binary_cols.index("HER2")]
    keep_idx += list(range(len(binary_cols), len(binary_cols) + n_gene))

    return Pipeline([
        ("prep", make_preprocessor(X, **prep_options)),
        ("select", LassoSelect(task=task, C=C, keep_idx=keep_idx)),
        ("model", model),
    ])

def build_pipeline(model, X, **prep_options):
    """Preprocessing + model in one object. Everything is fitted per fold."""
    return Pipeline([
        ("prep", make_preprocessor(X, **prep_options)),
        ("model", model),
    ])

# ----------------------------------------------------------------------
# Cross-validation
# ----------------------------------------------------------------------
def run_cv(pipeline, X, y, task, n_splits=5, n_repeats=3, train_score=False):
    """
    Score a pipeline with repeated cross-validation.
    pcr -> balanced accuracy (stratified folds), rfs -> mean absolute error.
    Returns (average validation score, std of the fold scores).
    With train_score=True it also returns the average training score.
    """
    if task == "pcr":
        # "Stratified" keeps the same share of pCR in every fold.
        splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                           random_state=RANDOM_STATE)
        metric, to_score = "balanced_accuracy", 1
        
    else:
        splitter = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                 random_state=RANDOM_STATE)
        # sklearn returns MAE as a negative number, so flip the sign back
        metric, to_score = "neg_mean_absolute_error", -1

    results = cross_validate(pipeline, X, y, cv=splitter, scoring=metric,
                             return_train_score=train_score)
    
    valid_scores = to_score * results["test_score"]          # one score per fold
    
    if not train_score:
        return valid_scores.mean(), valid_scores.std()
    train_mean = (to_score * results["train_score"]).mean()
    
    return valid_scores.mean(), valid_scores.std(), train_mean

# ----------------------------------------------------------------------
# Data exploration (used only in 00_data_understanding.ipynb)
# --------------------------------------------------------------------
    
def feature_summary(X, col, targets=None):
    """Show missing count and value counts of one column.
    targets: optional dict {"RFS": (X_rfs, y_rfs), "pCR": (X_pcr, y_pcr)}.
    Adds the mean of each target per value, using that target's own X.
    For RFS it also shows the std; for pCR (coded 0/1) the mean is the pCR rate
    and count is the number of pCR patients."""
    values = X[col]
    n_missing = values.isna().sum()
    print(f"{col} | unique: {values.nunique()} | missing: {n_missing} ({n_missing / len(values):.1%})")

    if values.nunique() <= 10:
        values = _as_int_if_possible(values)                   # show 1 instead of 1.0
        level_counts = values.value_counts(dropna=False).sort_index()
        table = pd.DataFrame({"n": level_counts, "%": (level_counts / len(values) * 100).round(1)})

        for target_name, (X_target, y_target) in (targets or {}).items():
            y_series = y_target.astype(float)
            is_binary = set(y_series.unique()) <= {0.0, 1.0}   # pCR: True, RFS: False
            by_level = y_series.groupby(_as_int_if_possible(X_target[col]), dropna=False)

            table[f"{target_name} mean"] = by_level.mean().round(2)
            if is_binary:
                table[f"{target_name} count"] = by_level.sum().astype(int)       # number of pCR patients
            else:
                table[f"{target_name} std"] = by_level.std(ddof=0).round(1)   # ddof=0: divide by n (same as numpy), not n-1
            print(f"{target_name}: mean computed on {len(X_target)} patients")
        print(table.to_string())

    else:
        print(values.describe().round(1).to_string())
        for target_name, (X_target, y_target) in (targets or {}).items():
            target_series = y_target.astype(float)
            print(f"Spearman with {target_name}: {X_target[col].corr(target_series, method='spearman'):.3f}")


def _as_int_if_possible(series):
    """0.0 -> 0, so levels print as 0 and 1 (keeps missing values as <NA>)."""
    try:
        return series.astype("Int64")
    except (TypeError, ValueError):
        return series

def mri_class_summary(X, cols, targets=None):
    """One-row summary of a block of MRI columns (for exploration only).
    targets: optional dict {"RFS": (X_rfs, y_rfs), "pCR": (X_pcr, y_pcr)}."""
    scaled = StandardScaler().fit_transform(X[cols])

    # how many PCA directions are needed to keep 90% of the variance
    pca = PCA().fit(scaled)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n_dims_90 = int(np.searchsorted(cumulative_variance, 0.90) + 1)
    summary = {"n_features": len(cols),
               "dims_for_90%": n_dims_90,
               "PC1 variance %": round(100 * pca.explained_variance_ratio_[0], 1)}

    # features with a very skewed distribution
    summary["skewed (|skew|>1)"] = int((X[cols].skew().abs() > 1).sum())

    # near-twin pairs: count each pair once (upper triangle, without the diagonal)
    corr_matrix = X[cols].corr(method="spearman").abs().to_numpy()
    upper_triangle = corr_matrix[np.triu_indices_from(corr_matrix, k=1)]
    summary["pairs |rho|>0.9"] = int((upper_triangle > 0.9).sum())

    # first main direction (PC1) vs each target; the sign of PC1 is arbitrary, so use |rho|
    for target_name, (X_target, y_target) in (targets or {}).items():
        pc1_scores = PCA(n_components=1).fit_transform(
            StandardScaler().fit_transform(X_target[cols])).ravel()
        # np.asarray drops the patient labels on purpose: pc1_scores has none,
        # so both sides are matched by position
        rho = pd.Series(pc1_scores).corr(pd.Series(np.asarray(y_target, dtype=float)),
                                         method="spearman")
        summary[f"|PC1 vs {target_name}|"] = round(abs(rho), 3)
    return summary