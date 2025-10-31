# frauddet/plots.py
# What this file is for:
# - Quick visuals
# - Save everything with timestamped filenames so no overwrite
# - Central place for ALL plotting

import os
import time
from typing import Dict, Optional, Iterable, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def ensure_plot_dir(root: str, subdir: str, description: str = "") -> str:
    # Make a subfolder under root and drop a README.txt the first time
    if not root:
        root = "."
    path = os.path.join(root, subdir)
    os.makedirs(path, exist_ok=True)
    if description:
        readme = os.path.join(path, "README.txt")
        if not os.path.exists(readme):
            with open(readme, "w", encoding="utf-8") as f:
                f.write(description.strip() + "\n")
    return path


def _save_plot(save_dir: str, fname_stub: str) -> None:
    # Save the current figure with a timestamp; close so memory doesn’t blow up
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"{fname_stub}_{ts}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()


# ───────── PCA scatters ─────────
def scatter_pca(
    X_pca: np.ndarray,
    y: Optional[np.ndarray],
    title: str,
    save_dir: str = "",
    plot_max: int = 20000,
) -> None:
    # PCA scatter; if labels exist, color fraud vs normal to make it readable
    idx = np.arange(len(X_pca))
    if len(idx) > plot_max:
        idx = np.random.RandomState(42).choice(idx, size=plot_max, replace=False)
    Xp = X_pca[idx]
    yp = y[idx] if y is not None else None

    plt.figure(figsize=(10, 6))
    if yp is None:
        plt.scatter(Xp[:, 0], Xp[:, 1], s=4, alpha=0.4)
    else:
        mask_fraud = yp == 1
        plt.scatter(
            Xp[~mask_fraud, 0], Xp[~mask_fraud, 1],
            s=3, alpha=0.3, c="blue", label="Normal"
        )
        plt.scatter(
            Xp[mask_fraud, 0], Xp[mask_fraud, 1],
            s=20, alpha=0.8, c="red", label="Fraud",
            edgecolors="black", linewidth=0.5
        )
        plt.legend()
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Principal Component 1", fontsize=12)
    plt.ylabel("Principal Component 2", fontsize=12)
    plt.grid(True, alpha=0.3)
    _save_plot(save_dir, title.lower().replace(" ", "_"))


def scatter_pca_pred(
    X_pca: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_dir: str = "",
    plot_max: int = 20000,
) -> None:
    # Same scatter but colored by model predictions to see where flags land
    idx = np.arange(len(X_pca))
    if len(idx) > plot_max:
        idx = np.random.RandomState(42).choice(idx, size=plot_max, replace=False)
    Xp = X_pca[idx]
    yp = y_pred[idx]

    plt.figure(figsize=(10, 6))
    mask = yp == 1
    plt.scatter(
        Xp[~mask, 0], Xp[~mask, 1],
        s=3, alpha=0.3, c="blue", label="Predicted Normal"
    )
    plt.scatter(
        Xp[mask, 0], Xp[mask, 1],
        s=20, alpha=0.8, c="red", label="Predicted Fraud",
        edgecolors="black", linewidth=0.5
    )
    plt.legend()
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Principal Component 1", fontsize=12)
    plt.ylabel("Principal Component 2", fontsize=12)
    plt.grid(True, alpha=0.3)
    _save_plot(save_dir, title.lower().replace(" ", "_"))


# ───────── Elbow/Silhouette and EDA ─────────
def plot_elbow_silhouette(
    inertias: Dict[int, float],
    silhouettes: Dict[int, float],
    save_dir: str = "",
) -> None:
    # Two quick curves to pick K: elbow shows “diminishing returns”, silhouette shows how good clusters are
    ks = sorted(inertias.keys())

    plt.figure(figsize=(10, 5))
    plt.plot(ks, [inertias[k] for k in ks], marker="o", linewidth=2, markersize=8)
    plt.title("K-Means Elbow Curve", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    plt.grid(True, alpha=0.3)
    _save_plot(save_dir, "kmeans_elbow")

    plt.figure(figsize=(10, 5))
    plt.plot(ks, [silhouettes[k] for k in ks], marker="o", linewidth=2, markersize=8, color="green")
    plt.title("K-Means Silhouette Score", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Silhouette Score", fontsize=12)
    plt.grid(True, alpha=0.3)
    _save_plot(save_dir, "kmeans_silhouette")


def plot_eda(df: pd.DataFrame, save_dir: str = "") -> None:
    # Basic distributions to spot skew and odd spikes before modeling
    plt.figure(figsize=(10, 5))
    plt.hist(df["Amount"].values, bins=50, alpha=0.7, color="steelblue", edgecolor="black")
    plt.title("Transaction Amount Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Transaction Amount ($)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, alpha=0.3, axis="y")
    _save_plot(save_dir, "hist_amount")

    plt.figure(figsize=(10, 5))
    plt.hist(df["Time"].values, bins=50, alpha=0.7, color="coral", edgecolor="black")
    plt.title("Transaction Time Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Time (seconds from first transaction)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, alpha=0.3, axis="y")
    _save_plot(save_dir, "hist_time")

    # Compare amounts by class
    fraud_df = df[df.Class == 1]
    normal_df = df[df.Class == 0]

    plt.figure(figsize=(10, 5))
    plt.hist(
        [normal_df["Amount"].values, fraud_df["Amount"].values],
        bins=50, label=["Normal", "Fraud"], alpha=0.7, color=["blue", "red"]
    )
    plt.title("Amount Distribution by Class", fontsize=14, fontweight="bold")
    plt.xlabel("Transaction Amount ($)", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    _save_plot(save_dir, "hist_amount_by_class")

    # Heatmap to catch correlated features
    cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    C = df[cols].corr().values
    plt.figure(figsize=(12, 10))
    im = plt.imshow(C, interpolation="nearest", aspect="auto", cmap="RdBu_r")
    plt.colorbar(im)
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save_plot(save_dir, "heatmap_correlation")


# ───────── SHAP helpers (tree + kernel) ─────────
def _lazy_import_shap():
    try:
        import shap
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning, module="shap")
        return shap
    except Exception as e:
        print(f"SHAP not available: {e}")
        return None

def plot_tree_shap_summary(
    model,
    X: np.ndarray,
    save_dir: str = "",
    sample_size: int = 200,
    feature_perturbation: str = "tree_path_dependent",
    model_output: str = "raw",
    random_state: int = 42,
    fname_stub: str = "tree_shap_summary",
) -> None:
    shap = _lazy_import_shap()
    if shap is None or len(X) == 0:
        print("Tree SHAP skipped: unavailable lib or empty input.")
        return

    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    sample = X[idx]

    try:
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation=feature_perturbation,
            model_output=model_output,
        )
        shap_values = explainer.shap_values(sample)
    except Exception as e:
        print(f"Tree SHAP failed: {e}")
        return

    sv = shap_values[1] if isinstance(shap_values, (list, tuple)) and len(shap_values) > 1 else shap_values
    shap.summary_plot(sv, sample, show=False)
    _save_plot(save_dir, fname_stub)


def plot_kernel_shap_summary(
    predict_fn,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    save_dir: str = "",
    background_method: str = "kmeans",
    background_k: int = 20,              
    explain_size: int = 200,             
    nsamples: int = 200,                 
    l1_reg: str | int | float = "num_features(8)",
    random_state: int = 42,
    fname_stub: str = "kernel_shap_summary",
    **kwargs,
) -> None:
    shap = _lazy_import_shap()
    if shap is None or len(X_background) == 0 or len(X_explain) == 0:
        print("Kernel SHAP skipped: unavailable lib or empty input.")
        return

    # Summarized background
    try:
        if background_method == "kmeans":
            bg = shap.kmeans(X_background, background_k)
        elif background_method == "sample":
            bg = shap.sample(X_background, background_k, random_state=random_state)
        else:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(len(X_background), size=min(background_k, len(X_background)), replace=False)
            bg = X_background[idx]
    except Exception as e:
        print(f"Background summarization failed; fallback sample: {e}")
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X_background), size=min(background_k, len(X_background)), replace=False)
        bg = X_background[idx]

    # Cap explain set
    rng = np.random.default_rng(random_state)
    ex_idx = rng.choice(len(X_explain), size=min(explain_size, len(X_explain)), replace=False)
    ex = X_explain[ex_idx]

    try:
        explainer = shap.KernelExplainer(predict_fn, bg)
        shap_values = explainer.shap_values(ex, nsamples=nsamples, l1_reg=l1_reg)
    except Exception as e:
        print(f"Kernel SHAP failed: {e}")
        return

    sv = shap_values[1] if isinstance(shap_values, (list, tuple)) and len(shap_values) > 1 else shap_values
    shap.summary_plot(sv, ex, show=False)
    _save_plot(save_dir, fname_stub)



# ───────── Misc helpers (hist, curves, comparisons) ─────────
def plot_histogram(
    values: np.ndarray,
    title: str,
    xlabel: str,
    save_dir: str = "",
    bins: int = 50,
    fname_stub: Optional[str] = None,
) -> None:
    # helper for score distributions
    plt.figure(figsize=(8, 5))
    plt.hist(values, bins=bins, color="purple", edgecolor="black")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.grid(True, alpha=0.3, axis="y")
    _save_plot(save_dir, (fname_stub or title.lower().replace(" ", "_")))


def plot_loss_curve(
    history_values: Iterable[float],
    title: str,
    ylabel: str,
    save_dir: str = "",
    fname_stub: Optional[str] = None,
) -> None:
    # simple training curve from a sequence of numbers
    if history_values is None:
        print("Loss curve skipped: no history values.")
        return
    plt.figure(figsize=(8, 5))
    plt.plot(history_values, linewidth=2)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, alpha=0.3)
    _save_plot(save_dir, (fname_stub or title.lower().replace(" ", "_")))


def plot_model_comparison(res_df: pd.DataFrame, save_dir: str = "") -> None:
    # Bars to see model F1 scores next to each other
    if res_df is None or res_df.empty:
        print("Model comparison skipped: no results.")
        return
    plt.figure(figsize=(8, 5))
    plt.bar(res_df["Model"], res_df["F1-Score"].astype(float), color="skyblue")
    plt.xticks(rotation=30, ha="right")
    plt.title("Model F1-Score Comparison", fontsize=14, fontweight="bold")
    plt.ylabel("F1-Score")
    plt.tight_layout()
    _save_plot(save_dir, "model_comparison")


def plot_history_key(
    history: Optional[dict],
    key: str,
    title: str,
    ylabel: str,
    save_dir: str,
    fname_stub: Optional[str] = None,
) -> None:
    # Pull a metric from a history dict and plot it if present
    if not history or key not in history:
        print(f"{key} not found in history; skipping.")
        return
    plot_loss_curve(history[key], title=title, ylabel=ylabel, save_dir=save_dir, fname_stub=fname_stub)
