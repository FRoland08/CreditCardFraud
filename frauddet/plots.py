# frauddet/plots.py
import os
import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _save_plot(save_dir: str, fname_stub: str) -> None:
    """Save plot to file and close."""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(save_dir, f"{fname_stub}_{ts}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {path}")
    plt.close()


# -------------------------
# PCA scatters
# -------------------------
def scatter_pca(
    X_pca: np.ndarray,
    y: Optional[np.ndarray],
    title: str,
    save_dir: str = "",
    plot_max: int = 20000,
) -> None:
    """Create PCA scatter plot colored by true labels (if provided)."""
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
    """Create PCA scatter plot colored by predictions."""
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


# -------------------------
# Elbow/Silhouette and EDA
# -------------------------
def plot_elbow_silhouette(
    inertias: Dict[int, float],
    silhouettes: Dict[int, float],
    save_dir: str = "",
) -> None:
    """Plot elbow and silhouette curves for K-Means."""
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
    """Generate exploratory data analysis plots."""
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

    cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    C = df[cols].corr().values
    plt.figure(figsize=(12, 10))
    im = plt.imshow(C, interpolation="nearest", aspect="auto", cmap="RdBu_r")
    plt.colorbar(im)
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save_plot(save_dir, "heatmap_correlation")
