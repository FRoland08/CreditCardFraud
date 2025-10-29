# frauddet/core.py

# - Helpers for runs and to hold eval results.
# - Load/validate the credit card dataset.
# - Time-based split (train early, test later) to not leak data.
# - Scale features on train only (avoid leaking test info) time feature is optional
# - PCA fit on train only
# - Turn raw anomaly scores into top-rate flags for comparison
# - Compute/print the metrics

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# ───────── Utilities & dataclasses ─────────
def seed_everything(seed: int = 42) -> None:
    # Fixed RNG
    random.seed(seed)
    np.random.seed(seed)

    # Result class for each model
@dataclass
class EvalResult:
    name: str
    precision: float
    recall: float
    f1: float
    support: int
    cm: np.ndarray


# ───────── Data loading & splitting ─────────
def load_data(csv_path: str) -> pd.DataFrame:
    # Load the CSV and validate columns
    df = pd.read_csv(csv_path)
    required_cols = {"Time", "Amount", "Class"}
    pca_cols = {f"V{i}" for i in range(1, 29)}
    missing = (required_cols | pca_cols) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing expected columns: {missing}")
    return df


def subsample_df(
    df: pd.DataFrame,
    normals_n: int = 0,
    normals_frac: float = 0.0,
    random_state: int = 42,
    stratified_by_time: bool = True,
) -> pd.DataFrame:
    fraud = df[df.Class == 1]
    normal = df[df.Class == 0]
    
    if stratified_by_time and (normals_n > 0 or normals_frac > 0):
        # Sample uniformly across time
        normal = normal.sort_values("Time")
        if normals_n > 0:
            step = len(normal) // normals_n if normals_n < len(normal) else 1
            normal = normal.iloc[::max(step, 1)].head(normals_n)
        elif normals_frac > 0:
            normal = normal.sample(frac=normals_frac, random_state=random_state)

    out = pd.concat([fraud, normal]).sort_values("Time").reset_index(drop=True)
    return out


def train_test_split_time(df: pd.DataFrame, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Split along time to not poison data
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be in (0,1).")

    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n = len(df_sorted)
    split_idx = int((1.0 - test_size) * n)
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df


# ───────── Feature scaling & PCA ─────────
def scale_fit_transform(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_type: str = "standard",
    use_time_feature: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Fit the scaler on train only to avoid peeking at test
    feature_cols: List[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    if use_time_feature:
        feature_cols.append("Time")

    X_train = train_df[feature_cols].values.astype(np.float64)
    X_test = test_df[feature_cols].values.astype(np.float64)
    y_train = train_df["Class"].values.astype(int)
    y_test = test_df["Class"].values.astype(int)

    scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def run_pca_train_only(
    X_train_scaled: np.ndarray, X_test_scaled: np.ndarray, n_components: int = 2
) -> Tuple[np.ndarray, np.ndarray, PCA]:
    # Learn PCA directions from train and apply to both
    pca = PCA(n_components=n_components)
    Xtr_pca = pca.fit_transform(X_train_scaled)
    Xte_pca = pca.transform(X_test_scaled)
    return Xtr_pca, Xte_pca, pca


# ───────── Thresholding & metrics ─────────
def scores_to_binary(scores: np.ndarray, top_rate: float) -> np.ndarray:
    # Convert scores to binary predictions by flagging the top X% as anomalies.
    # Compare models fairly even when they use different scoring scales
    n = len(scores)
    k = max(1, int(n * top_rate))
    thresh = np.partition(scores, -k)[-k]
    return (scores >= thresh).astype(int)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> EvalResult:
    # precision/recall/F1 plus the confusion matrix for counts
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    support_pos = int((y_true == 1).sum())
    return EvalResult(name, float(precision), float(recall), float(f1), support_pos, cm)


def print_eval(er: EvalResult) -> None:
    # Clean printout so it’s easy to compare models in the CLI
    print(f"\n{'='*70}")
    print(f"{er.name}")
    print(f"{'='*70}")
    print(f"Precision: {er.precision:.4f} | Recall: {er.recall:.4f} | F1-Score: {er.f1:.4f}")
    print(f"Frauds in test set: {er.support}")
    print(
        f"Confusion Matrix: TN={er.cm[0,0]:,} FP={er.cm[0,1]:,} "
        f"FN={er.cm[1,0]:,} TP={er.cm[1,1]:,}"
    )
