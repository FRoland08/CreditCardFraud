import argparse
import os
import time
import random
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import NearestNeighbors

from sklearn.metrics import (
    silhouette_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# ----------------------------
# Utilities
# ----------------------------

def seed_everything(seed: int = 42) -> None:
    """Seed common RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class EvalResult:
    name: str
    precision: float
    recall: float
    f1: float
    support: int
    cm: np.ndarray


def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load Kaggle creditcard.csv with expected columns:
    Time, V1..V28, Amount, Class
    """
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
) -> pd.DataFrame:
    """
    Keep ALL frauds. Sample normals by count or fraction (if provided).
    Preserves Time order AFTER sampling by re-sorting.
    """
    fraud = df[df.Class == 1]
    normal = df[df.Class == 0]
    if normals_n > 0:
        normal = normal.sample(n=min(normals_n, len(normal)), random_state=random_state)
    elif normals_frac > 0:
        normals_frac = float(np.clip(normals_frac, 0.0, 1.0))
        normal = normal.sample(frac=normals_frac, random_state=random_state)
    out = pd.concat([fraud, normal]).sort_values("Time").reset_index(drop=True)
    return out


def train_test_split_time(df: pd.DataFrame, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split to avoid leakage: earliest -> train, latest -> test.
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError("--test_size must be in (0,1).")
    df_sorted = df.sort_values("Time").reset_index(drop=True)
    n = len(df_sorted)
    split_idx = int((1.0 - test_size) * n)
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df


def scale_fit_transform(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_type: str = "standard",
    use_time_feature: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit scaler on train only; transform train and test.
    Returns: X_train_scaled, X_test_scaled, y_train, y_test, (Amount,Time) for test
    """
    feature_cols: List[str] = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    if use_time_feature:
        feature_cols.append("Time")

    X_train = train_df[feature_cols].values.astype(np.float64)
    X_test = test_df[feature_cols].values.astype(np.float64)

    y_train = train_df["Class"].values.astype(int)
    y_test = test_df["Class"].values.astype(int)

    if scaler_type == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    test_amount_time = test_df[["Amount", "Time"]].values.astype(np.float64)
    return X_train_scaled, X_test_scaled, y_train, y_test, test_amount_time


def run_pca_train_only(
    X_train_scaled: np.ndarray, X_test_scaled: np.ndarray, n_components: int = 2
) -> Tuple[np.ndarray, np.ndarray, PCA]:
    """Fit PCA on train only and transform both splits (for visualization)."""
    pca = PCA(n_components=n_components)
    Xtr_pca = pca.fit_transform(X_train_scaled)
    Xte_pca = pca.transform(X_test_scaled)
    return Xtr_pca, Xte_pca, pca


def elbow_and_silhouette(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    sil_sample_size: int = 5000,
    sil_on_pca: bool = False,
    sil_pca_components: int = 10,
    kmeans_n_init: int = 10,
    kmeans_max_iter: int = 300,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """
    Fast elbow+silhouette:
      - prints timing per K (so you know it's alive)
      - uses silhouette sampling to avoid O(n^2) on full data
      - optional: compute silhouette on a PCA projection for extra speed
    """
    X_for_sil = X
    if sil_on_pca:
        _pca = PCA(n_components=sil_pca_components)
        X_for_sil = _pca.fit_transform(X)

    inertias: Dict[int, float] = {}
    silhouettes: Dict[int, float] = {}
    print(
        f"[elbow/sil] k from {k_min}..{k_max} | sil_sample_size={sil_sample_size} | sil_on_pca={sil_on_pca}"
    )
    for k in range(k_min, k_max + 1):
        t0 = time.time()
        km = KMeans(
            n_clusters=k,
            n_init=kmeans_n_init,
            max_iter=kmeans_max_iter,
            random_state=42,
        )
        labels = km.fit_predict(X)
        t_km = time.time()

        inertias[k] = float(km.inertia_)
        try:
            # sample_size makes it *much* faster; set random_state for reproducibility
            s = silhouette_score(
                X_for_sil,
                labels,
                sample_size=min(sil_sample_size, len(X_for_sil)),
                random_state=42,
            )
        except Exception as e:  # noqa: BLE001 - we want to keep going across k
            print(f"[elbow/sil] silhouette failed for k={k}: {e}")
            s = float("nan")
        silhouettes[k] = s
        t_sil = time.time()
        print(
            f"[elbow/sil] k={k}: kmeans={t_km - t0:.2f}s, silhouette={t_sil - t_km:.2f}s, total={t_sil - t0:.2f}s"
        )
    return inertias, silhouettes


def kmeans_train(X_train: np.ndarray, k: int = 2) -> KMeans:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X_train)
    return km


def kmeans_scores_test(model: KMeans, X_test: np.ndarray) -> np.ndarray:
    labels = model.predict(X_test)
    centers = model.cluster_centers_
    dists = np.linalg.norm(X_test - centers[labels], axis=1)
    return dists


def dbscan_train(X_train: np.ndarray, eps: float = 2.5, min_samples: int = 30) -> Tuple[DBSCAN, np.ndarray]:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels_train = db.fit_predict(X_train)
    return db, labels_train


def dbscan_predict_test_inductive(
    X_train: np.ndarray,
    eps: float,
    min_samples: int,
    X_test: np.ndarray,
    n_jobs: int = -1,
) -> np.ndarray:
    """
    DBSCAN is non-inductive; emulate prediction for TEST:
    Count how many TRAIN points lie within `eps` of each TEST point using NearestNeighbors.
    If count < min_samples -> anomaly (1), else normal (0).

    Note: NearestNeighbors no longer accepts `n_jobs` in recent scikit-learn versions.
    Parallelism can be controlled via environment vars like OMP_NUM_THREADS.
    The `n_jobs` arg is kept for backward compatibility but is unused.
    """
    _ = n_jobs  # unused, kept for API compatibility
    nn = NearestNeighbors(radius=eps, algorithm="auto").fit(X_train)
    # radius_neighbors returns lists of indices (ragged)
    ind_list = nn.radius_neighbors(X_test, return_distance=False)
    counts = np.array([len(ix) for ix in ind_list])
    return (counts < min_samples).astype(int)


def isolation_forest_train(
    X_train: np.ndarray, contamination: float = 0.002, n_jobs: int = -1
) -> IsolationForest:
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=n_jobs,
    )
    iso.fit(X_train)
    return iso


def ocsvm_train(X_train: np.ndarray, nu: float = 0.002) -> OneClassSVM:
    svm = OneClassSVM(nu=nu, kernel="rbf", gamma="scale")
    svm.fit(X_train)
    return svm


def scores_to_binary(scores: np.ndarray, top_rate: float) -> np.ndarray:
    """
    Flag the top X% (by anomaly score) as fraud (1). Ensures at least one positive.
    """
    n = len(scores)
    k = max(1, int(n * top_rate))
    thresh = np.partition(scores, -k)[-k]
    return (scores >= thresh).astype(int)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> EvalResult:
    # Compute support manually (positive class count) to avoid None from sklearn
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    support_pos = int((y_true == 1).sum())
    return EvalResult(name, float(precision), float(recall), float(f1), support_pos, cm)


def print_eval(er: EvalResult) -> None:
    print(f"\n=== {er.name} ===")
    print(
        f"Precision: {er.precision:.4f} | Recall: {er.recall:.4f} | F1: {er.f1:.4f} | Support (fraud in TEST): {er.support}"
    )
    print("Confusion matrix [[TN FP]\n                   [FN TP]]:")
    print(er.cm)


# ----------------------------
# Plot helpers (headless-safe)
# ----------------------------

def _finalize_plot(save_dir: str, fname_stub: str) -> None:
    """
    Save PNG if a directory is provided; always close figure (no GUI .show()).
    """
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        path = os.path.join(save_dir, f"{fname_stub}_{ts}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        print(f"Saved plot -> {path}")
    plt.close()


def scatter_pca(
    X_pca: np.ndarray, y: Optional[np.ndarray], title: str, save_dir: str = "", plot_max: int = 20000
) -> None:
    idx = np.arange(len(X_pca))
    if len(idx) > plot_max:
        idx = np.random.RandomState(42).choice(idx, size=plot_max, replace=False)
    Xp = X_pca[idx]
    yp = (y[idx] if y is not None else None)

    plt.figure()
    if yp is None:
        plt.scatter(Xp[:, 0], Xp[:, 1], s=4, alpha=0.4)
    else:
        mask_fraud = yp == 1
        plt.scatter(Xp[~mask_fraud, 0], Xp[~mask_fraud, 1], s=3, alpha=0.3, label="Normal")
        plt.scatter(Xp[mask_fraud, 0], Xp[mask_fraud, 1], s=12, alpha=0.7, label="Fraud")
        plt.legend()
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _finalize_plot(save_dir, title.lower().replace(" ", "_"))


def scatter_pca_pred(
    X_pca: np.ndarray, y_pred: np.ndarray, title: str, save_dir: str = "", plot_max: int = 20000
) -> None:
    idx = np.arange(len(X_pca))
    if len(idx) > plot_max:
        idx = np.random.RandomState(42).choice(idx, size=plot_max, replace=False)
    Xp = X_pca[idx]
    yp = y_pred[idx]

    plt.figure()
    mask = yp == 1
    plt.scatter(Xp[~mask, 0], Xp[~mask, 1], s=3, alpha=0.3, label="Pred: Normal")
    plt.scatter(Xp[mask, 0], Xp[mask, 1], s=12, alpha=0.7, label="Pred: Fraud/Anomaly")
    plt.legend()
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    _finalize_plot(save_dir, title.lower().replace(" ", "_"))


def plot_elbow_silhouette(inertias: Dict[int, float], silhouettes: Dict[int, float], save_dir: str = "") -> None:
    ks = sorted(inertias.keys())

    plt.figure()
    plt.plot(ks, [inertias[k] for k in ks], marker="o")
    plt.title("K-Means Elbow: Inertia vs K (train)")
    plt.xlabel("K")
    plt.ylabel("Inertia")
    _finalize_plot(save_dir, "kmeans_elbow_train")

    plt.figure()
    plt.plot(ks, [silhouettes[k] for k in ks], marker="o")
    plt.title("K-Means Silhouette vs K (train)")
    plt.xlabel("K")
    plt.ylabel("Silhouette Score")
    _finalize_plot(save_dir, "kmeans_silhouette_train")


# --- EDA plots to match slides ---

def plot_amount_time_histograms(df: pd.DataFrame, save_dir: str = "") -> None:
    plt.figure()
    plt.hist(df["Amount"].values, bins=100, alpha=0.8)
    plt.title("Histogram: Amount")
    plt.xlabel("Amount")
    plt.ylabel("Count")
    _finalize_plot(save_dir, "hist_amount")

    plt.figure()
    plt.hist(df["Time"].values, bins=100, alpha=0.8)
    plt.title("Histogram: Time")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Count")
    _finalize_plot(save_dir, "hist_time")


def plot_corr_heatmap(df: pd.DataFrame, save_dir: str = "", cols: Optional[List[str]] = None) -> None:
    if cols is None:
        cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]  # exclude Time to mirror PCA feature set
    C = df[cols].corr().values
    plt.figure(figsize=(8, 6))
    plt.imshow(C, interpolation="nearest", aspect="auto")
    plt.title("Heatmap: Feature Correlation")
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=90, fontsize=6)
    plt.yticks(range(len(cols)), cols, fontsize=6)
    _finalize_plot(save_dir, "heatmap_correlation")


def plot_top_fraud_features_bars(df: pd.DataFrame, save_dir: str = "") -> None:
    feats = ["V10", "V12", "V14", "V17"]
    fraud = df[df.Class == 1][feats].astype(float).mean()
    normal = df[df.Class == 0][feats].astype(float).mean()
    diff = (fraud - normal).abs()

    plt.figure()
    plt.bar(feats, diff.values)
    plt.title("Bar: Top Fraud Features (|mean_fraud - mean_normal|)")
    plt.ylabel("|Δ mean|")
    _finalize_plot(save_dir, "bars_top_fraud_features")


# ----------------------------
# Main experiment pipeline
# ----------------------------

def main(args: argparse.Namespace) -> None:
    seed_everything(42)

    print("Loading data...")
    df = load_data(args.csv)

    # Optional speed-up: subsample normals (keeps all frauds)
    if args.subsample_normals > 0 or args.subsample_frac > 0:
        before = len(df)
        df = subsample_df(
            df,
            normals_n=args.subsample_normals,
            normals_frac=args.subsample_frac,
        )
        after = len(df)
        fraud_rate = df["Class"].mean()
        print(
            f"Subsampled: {before} -> {after} rows | Frauds kept: {df['Class'].sum()} | New fraud rate: {fraud_rate:.4f}"
        )

    # --- EDA / Visualization (slides) ---
    if args.make_plots:
        print(
            "Generating EDA plots (Amount/Time histograms, correlation heatmap, fraud-feature bars)..."
        )
        plot_amount_time_histograms(df, save_dir=args.save_plots)
        plot_corr_heatmap(df, save_dir=args.save_plots)
        plot_top_fraud_features_bars(df, save_dir=args.save_plots)

    # Time-aware split (no leakage)
    train_df, test_df = train_test_split_time(df, test_size=args.test_size)
    print(f"Chronological split -> train: {len(train_df)}, test: {len(test_df)}")
    print(
        f"Train fraud rate: {train_df['Class'].mean():.6f} | Test fraud rate: {test_df['Class'].mean():.6f}"
    )

    # Fit scaler on TRAIN only
    Xtr, Xte, ytr, yte, _ = scale_fit_transform(
        train_df, test_df, scaler_type=args.scaler, use_time_feature=args.use_time_feature
    )

    # PCA for visualization: fit on TRAIN only, transform TEST
    Xtr_pca, Xte_pca, _ = run_pca_train_only(Xtr, Xte, n_components=2)
    if args.make_plots:
        scatter_pca(
            Xtr_pca,
            ytr,
            title="PCA (2D) TRAIN by TRUE label",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )
        scatter_pca(
            Xte_pca,
            yte,
            title="PCA (2D) TEST by TRUE label",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )

    # Choose K for KMeans (on TRAIN only)
    if args.k > 0:
        k_best = args.k
        print(f"Using user-provided K: {k_best}")
    elif args.elbow:
        print(f"Running elbow/silhouette on TRAIN K={args.kmin}..{args.kmax}...")
        inertias, silhouettes = elbow_and_silhouette(
            Xtr,
            k_min=args.kmin,
            k_max=args.kmax,
            sil_sample_size=args.sil_sample_size,
            sil_on_pca=args.sil_on_pca,
            sil_pca_components=args.sil_pca_components,
            kmeans_n_init=args.kmeans_n_init,
            kmeans_max_iter=args.kmeans_max_iter,
        )
        if args.make_plots:
            plot_elbow_silhouette(inertias, silhouettes, save_dir=args.save_plots)
        # pick best K by silhouette, fallback to 2 if all NaN
        valid_items = [(kk, vv) for kk, vv in silhouettes.items() if not np.isnan(vv)]
        if valid_items:
            k_best = max(valid_items, key=lambda kv: kv[1])[0]
        else:
            k_best = 2
            print("All silhouette scores were NaN; falling back to K=2.")
        print(f"Selected K (by TRAIN silhouette): {k_best}")
    else:
        k_best = 2
        print("Elbow disabled; defaulting to K=2. Use --k or --elbow to change.")

    # Determine anomaly fraction from TRAIN prevalence (safer) unless user overrides
    if args.top_rate < 0:
        top_rate = float(np.clip(ytr.mean(), 1e-6, 0.5))
        print(f"Auto top_rate set to TRAIN fraud prevalence: {top_rate:.6f}")
    else:
        top_rate = float(args.top_rate)
        print(f"Using user top_rate: {top_rate:.6f}")

    results: List[EvalResult] = []

    # ----------------- K-MEANS (train -> test) -----------------
    print("K-Means ...")
    km = kmeans_train(Xtr, k=k_best)
    km_scores_test = kmeans_scores_test(km, Xte)
    km_pred_test = scores_to_binary(km_scores_test, top_rate=top_rate)
    er_km = evaluate(yte, km_pred_test, f"KMeans TEST (K={k_best}, top_rate={top_rate:.4f})")
    print_eval(er_km)
    results.append(er_km)
    if args.make_plots:
        scatter_pca_pred(
            Xte_pca,
            km_pred_test,
            title=f"KMeans predictions (TEST, K={k_best})",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )

    # ----------------- DBSCAN (train -> test via neighbor count) -----------------
    print("DBSCAN ...")
    _db, _train_labels = dbscan_train(Xtr, eps=args.dbscan_eps, min_samples=args.dbscan_min_samples)
    print(f"DBSCAN TRAIN outliers (label=-1): {(_train_labels == -1).sum()} / {len(_train_labels)}")
    db_pred_test = dbscan_predict_test_inductive(
        Xtr,
        eps=args.dbscan_eps,
        min_samples=args.dbscan_min_samples,
        X_test=Xte,
        n_jobs=args.n_jobs,
    )
    er_db = evaluate(yte, db_pred_test, f"DBSCAN TEST (eps={args.dbscan_eps}, min_samples={args.dbscan_min_samples})")
    print_eval(er_db)
    results.append(er_db)
    if args.make_plots:
        scatter_pca_pred(
            Xte_pca,
            db_pred_test,
            title="DBSCAN predictions (TEST)",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )

    # ----------------- ISOLATION FOREST (train -> test) -----------------
    print("IsolationForest ...")
    iso = isolation_forest_train(Xtr, contamination=top_rate, n_jobs=args.n_jobs)
    iso_scores_test = -iso.decision_function(Xte)  # higher = more anomalous
    iso_pred_test = scores_to_binary(iso_scores_test, top_rate=top_rate)
    er_iso = evaluate(yte, iso_pred_test, f"IsolationForest TEST (contamination={top_rate:.4f})")
    print_eval(er_iso)
    results.append(er_iso)
    if args.make_plots:
        scatter_pca_pred(
            Xte_pca,
            iso_pred_test,
            title="IsolationForest predictions (TEST)",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )

    # ----------------- ONE-CLASS SVM (train -> test) -----------------
    print("One-Class SVM ...")
    svm = ocsvm_train(Xtr, nu=top_rate)
    svm_scores_test = -svm.decision_function(Xte)
    svm_pred_test = scores_to_binary(svm_scores_test, top_rate=top_rate)
    er_svm = evaluate(yte, svm_pred_test, f"OneClassSVM TEST (nu={top_rate:.4f})")
    print_eval(er_svm)
    results.append(er_svm)
    if args.make_plots:
        scatter_pca_pred(
            Xte_pca,
            svm_pred_test,
            title="One-Class SVM predictions (TEST)",
            save_dir=args.save_plots,
            plot_max=args.plot_max,
        )

    # ----------------- Summary -----------------
    rows = []
    for er in results:
        rows.append(
            {
                "Model": er.name,
                "Precision": er.precision,
                "Recall": er.recall,
                "F1": er.f1,
                "Fraud Support (TEST)": er.support,
                "TN": int(er.cm[0, 0]),
                "FP": int(er.cm[0, 1]),
                "FN": int(er.cm[1, 0]),
                "TP": int(er.cm[1, 1]),
            }
        )
    res_df = pd.DataFrame(rows).sort_values("F1", ascending=False)
    print("\n=== TEST Summary (sorted by F1) ===")
    with pd.option_context("display.max_colwidth", 120, "display.width", 200):
        print(res_df.to_string(index=False))

    if args.save_summary:
        os.makedirs(os.path.dirname(args.save_summary) or ".", exist_ok=True)
        res_df.to_csv(args.save_summary, index=False)
        print(f"\nSaved summary to: {args.save_summary}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unsupervised Fraud Detection with Time-Aware Train/Test Split + EDA"
    )
    parser.add_argument("--csv", type=str, required=True, help="Path to Kaggle creditcard.csv")
    # Time-aware split
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.30,
        help="Fraction of data reserved for TEST (chronological split).",
    )
    # Time feature (default ON, with safe chronological split + train-only scaling)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use_time_feature",
        dest="use_time_feature",
        action="store_true",
        help="Include 'Time' as a model feature (default ON).",
    )
    group.add_argument(
        "--no_time_feature",
        dest="use_time_feature",
        action="store_false",
        help="Disable 'Time' as a feature.",
    )
    parser.set_defaults(use_time_feature=True)

    # Speed & sampling
    parser.add_argument(
        "--subsample_normals", type=int, default=0, help="Keep all frauds, sample this many normals (0=keep all)"
    )
    parser.add_argument(
        "--subsample_frac",
        type=float,
        default=0.0,
        help="Keep all frauds, sample this fraction of normals (0=keep all)",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=-1, help="Parallelism for IsolationForest (neighbors uses thread env vars)"
    )
    # Scaling
    parser.add_argument("--scaler", type=str, default="standard", choices=["standard", "minmax"])
    # KMeans options
    parser.add_argument(
        "--k",
        type=int,
        default=0,
        help="If >0, use this K directly for KMeans (skip elbow). Default 0 lets the script choose.",
    )
    parser.add_argument("--elbow", action="store_true", help="If set, run elbow/silhouette sweep on TRAIN")
    parser.add_argument("--kmin", type=int, default=2)
    parser.add_argument("--kmax", type=int, default=6, help="Upper K for elbow search")
    # Fast elbow controls
    parser.add_argument(
        "--sil_sample_size", type=int, default=4000, help="Silhouette sample size (lower = faster)."
    )
    parser.add_argument(
        "--sil_on_pca", action="store_true", help="Compute silhouette on a PCA projection for speed."
    )
    parser.add_argument("--sil_pca_components", type=int, default=10, help="Components for silhouette PCA.")
    parser.add_argument("--kmeans_n_init", type=int, default=10, help="KMeans n_init during elbow.")
    parser.add_argument("--kmeans_max_iter", type=int, default=300, help="KMeans max_iter during elbow.")
    # Anomaly fraction (threshold on scores)
    parser.add_argument(
        "--top_rate",
        type=float,
        default=-1.0,
        help="Anomaly fraction (alert rate). Default -1 uses TRAIN prevalence automatically.",
    )
    # DBSCAN (stricter defaults to reduce FPs)
    parser.add_argument("--dbscan_eps", type=float, default=3.5)
    parser.add_argument("--dbscan_min_samples", type=int, default=60)
    # Plots / outputs (headless-safe)
    parser.add_argument("--make_plots", action="store_true", help="Generate plots (saved/closed; no GUI)")
    parser.add_argument(
        "--save_plots",
        type=str,
        default="",
        help="Directory to save plots (PNG). If empty, plots are just closed.",
    )
    parser.add_argument(
        "--plot_max", type=int, default=20000, help="Max points in scatter plots (sampling for speed)"
    )
    parser.add_argument(
        "--save_summary", type=str, default="", help="Optional CSV path to save test summary metrics"
    )
    args = parser.parse_args()
    # If elbow explicitly requested, turn on faster silhouette-by-PCA by default
    if args.elbow and not args.sil_on_pca:
        args.sil_on_pca = True
    main(args)