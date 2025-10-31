# frauddet/cli.py
# Whats in this script:
# - (down)Load/trim/scale the dataset
# - Split by time so test data is “later” than train other wise it leaks future data back in time.
# - Try all the models
# - Turn scores into top-rate flags for comparison
# - Make quick plots

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore", category=FutureWarning, module="shap")

from .core import (
    seed_everything,
    load_data,
    subsample_df,
    train_test_split_time,
    scale_fit_transform,
    run_pca_train_only,
    scores_to_binary,
    evaluate,
    print_eval,
)
from .models import (
    kmeans_train,
    kmeans_scores_test,
    dbscan_train,
    dbscan_predict_test,
    isolation_forest_train,
    ocsvm_train,
    random_forest_train,
    elbow_and_silhouette,
)
from .plots import (
    plot_eda,
    scatter_pca,
    scatter_pca_pred,
    plot_elbow_silhouette,
    plot_histogram,
    plot_loss_curve,
    plot_model_comparison,
    plot_history_key,
    plot_tree_shap_summary,
    plot_kernel_shap_summary,
    ensure_plot_dir,
)


def run(args: argparse.Namespace) -> None:
    seed_everything(42)

    # Path to /data folder inside project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(project_root, "data")
    csv_path = os.path.join(data_dir, "creditcard.csv")

    # Ensure data folder is there
    if not os.path.isdir(data_dir):
        print(f"Creating data directory at {data_dir}...")
        os.makedirs(data_dir, exist_ok=True)

    # Download dataset if missing
    if not os.path.exists(csv_path):
        print("Dataset not found locally.")
        url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
        try:
            df = pd.read_csv(url)
            df.to_csv(csv_path, index=False)
            print(f"Saved dataset to {csv_path}")
        except Exception as e:
            print(f"Download failed {e}")
            return

    # use the local copy
    args.csv = csv_path

    # SHAP background settings
    bg_method = "kmeans"
    bg_k = 20
    explain_size = 200
    nsamples = 200

    # plot subfolders
    root_plots = args.save_plots or "plots"
    eda_dir = ensure_plot_dir(
        root_plots, "01_eda",
        "Exploratory data analysis: distributions, class splits, and feature correlations."
    )
    embed_dir = ensure_plot_dir(
        root_plots, "02_embeddings",
        "Low-dimensional views (PCA / t-SNE) to eyeball separation and cluster shapes."
    )
    kmeans_dir = ensure_plot_dir(
        root_plots, "03_kmeans",
        "K-Means: elbow/silhouette, PCA scatter of predictions, and SHAP on distance-to-center."
    )
    dbscan_dir = ensure_plot_dir(
        root_plots, "04_dbscan",
        "DBSCAN: training density stats, PCA scatter of predictions, and SHAP on local density."
    )
    iforest_dir = ensure_plot_dir(
        root_plots, "05_isolation_forest",
        "Isolation Forest: PCA scatter of predictions and tree-SHAP feature attributions."
    )
    ocsvm_dir = ensure_plot_dir(
        root_plots, "06_ocsvm",
        "One-Class SVM: PCA scatter of predictions and kernel-SHAP on decision score."
    )
    ae_dir = ensure_plot_dir(
        root_plots, "07_autoencoder",
        "Unsupervised Autoencoder: PCA scatter, reconstruction-error histogram, loss curve, kernel-SHAP."
    )
    sae_dir = ensure_plot_dir(
        root_plots, "08_supervised_autoencoder",
        "Supervised Autoencoder: PCA scatter, loss/AUC curves, kernel-SHAP on classifier probability."
    )
    rf_dir = ensure_plot_dir(
        root_plots, "09_random_forest",
        "Random Forest baseline: PCA scatter of predictions and tree-SHAP feature attributions."
    )
    summary_dir = ensure_plot_dir(
        root_plots, "10_summary",
        "Overall model comparison plots and any run-level summaries."
    )
    kmeans_sel_dir = ensure_plot_dir(kmeans_dir, "selection", "Elbow and silhouette curves used to pick K.")

    print(f"\n{'='*70}")
    print("FRAUD DETECTION - UNSUPERVISED MACHINE LEARNING")
    print(f"{'='*70}\n")

    print("Loading data...")
    df = load_data(args.csv)
    total_transactions = len(df)
    total_frauds = df['Class'].sum()
    fraud_rate = df['Class'].mean()
    print(f"Dataset: {total_transactions:,} transactions")
    print(f"Frauds: {total_frauds:,} ({fraud_rate:.4%})")
    print(f"Normal: {total_transactions - total_frauds:,} ({1-fraud_rate:.4%})")

    # Optional downsampling: I kept crashing my wsl so I added downsampling
    if args.subsample_normals > 0 or args.subsample_frac > 0:
        print(f"\nSubsampling normal transactions...")
        before = len(df)
        df = subsample_df(
            df,
            normals_n=args.subsample_normals,
            normals_frac=args.subsample_frac,
        )
        after = len(df)
        print(f"Before: {before:,} transactions")
        print(f"After: {after:,} transactions ({df['Class'].sum()} frauds kept)")
        print(f"New fraud rate: {df['Class'].mean():.4%}")

    # Quick plot to see distributions, if I did it correctly
    if args.make_plots:
        print(f"\n{'='*70}")
        print("Generating Exploratory Data Analysis plots...")
        print(f"{'='*70}")
        plot_eda(df, save_dir=eda_dir)

    # Time-aware split because otherwise it leaks
    print(f"\n{'='*70}")
    print("Creating chronological train/test split...")
    print(f"{'='*70}")
    train_df, test_df = train_test_split_time(df, test_size=args.test_size)
    print(f"Train set: {len(train_df):,} samples")
    print(f"  Frauds: {train_df['Class'].sum():,} ({train_df['Class'].mean():.4%})")
    print(f"Test set: {len(test_df):,} samples")
    print(f"  Frauds: {test_df['Class'].sum():,} ({test_df['Class'].mean():.4%})")

    # Scale so each feature is "equal"
    print(f"\nScaling features (method: {args.scaler})...")
    Xtr, Xte, ytr, yte = scale_fit_transform(
        train_df, test_df, scaler_type=args.scaler, use_time_feature=args.use_time_feature
    )
    print(f"Feature dimensions: {Xtr.shape[1]} features")
    print(f"  Time feature: {'Included' if args.use_time_feature else 'Excluded'}")

    # 2D views (PCA/t-SNE) just to eyeball separation
    if args.make_plots:
        print(f"\n{'='*70}")
        print("Generating PCA visualizations...")
        print(f"{'='*70}")
        Xtr_pca, Xte_pca, pca_model = run_pca_train_only(Xtr, Xte, n_components=2)
        var_explained = pca_model.explained_variance_ratio_
        print(f"PCA variance explained: PC1={var_explained[0]:.2%}, PC2={var_explained[1]:.2%}")
        scatter_pca(Xtr_pca, ytr, "Train Set - True Labels (PCA)", save_dir=embed_dir)
        scatter_pca(Xte_pca, yte, "Test Set - True Labels (PCA)", save_dir=embed_dir)
        Xte_tsne = TSNE(n_components=2, random_state=42).fit_transform(Xte)
        scatter_pca(Xte_tsne, yte, "t-SNE True Labels", save_dir=embed_dir)
    else:
        Xtr_pca, Xte_pca, _ = run_pca_train_only(Xtr, Xte, n_components=2)

    # Pick K for K-Means using scores "silhouette"
    print(f"\n{'='*70}")
    print("Determining optimal K for K-Means...")
    print(f"{'='*70}")

    if args.elbow:
        inertias, silhouettes = elbow_and_silhouette(
            Xtr, k_min=args.kmin, k_max=args.kmax
        )
        if args.make_plots:
            plot_elbow_silhouette(inertias, silhouettes, save_dir=kmeans_sel_dir)
        valid_items = [(k, v) for k, v in silhouettes.items() if not np.isnan(v)]
        k_best = max(valid_items, key=lambda x: x[1])[0] if valid_items else 2
        print(f"\nOptimal K selected: {k_best} (highest silhouette score)")
    elif args.k > 0:
        k_best = args.k
        print(f"Using user-specified K: {k_best}")
    else:
        k_best = 2
        print(f"Using default K: {k_best}")

    # Decide how many samples count as anomalies so all models use the same cutoff
    if args.top_rate < 0:
        base_rate = float(ytr.mean())
        top_rate = float(np.clip(base_rate, 1e-6, 0.5))
        print(f"\nAnomaly rate auto-detected: {top_rate:.4%} (base fraud rate: {base_rate:.4%})")
    else:
        top_rate = float(args.top_rate)
        print(f"\nUsing specified anomaly rate: {top_rate:.4%}")

    results = []
    rf = None  # a handle thats needed for random forest

    # K-MEANS: distance to nearest center is sus score
    if not args.skip_kmeans:
        print(f"\n{'='*70}")
        print(f"TRAINING: K-Means Clustering (K={k_best})")
        print(f"{'='*70}")
        km = kmeans_train(Xtr, k=k_best)
        print(f"Model trained successfully")
        print(f"Computing anomaly scores on test set...")
        km_scores = kmeans_scores_test(km, Xte)
        km_pred = scores_to_binary(km_scores, top_rate=top_rate)
        er_km = evaluate(yte, km_pred, f"K-Means (K={k_best})")
        print_eval(er_km)
        results.append(er_km)
        if args.make_plots:
            scatter_pca_pred(Xte_pca, km_pred, f"K-Means Predictions (K={k_best})",
                             save_dir=kmeans_dir)
            centers = km.cluster_centers_
            def km_predict_fn(X):
                lbls = km.predict(X)
                return np.linalg.norm(X - centers[lbls], axis=1)
            plot_kernel_shap_summary(
                predict_fn=km_predict_fn,
                X_background=Xtr,
                X_explain=Xte,
                save_dir=kmeans_dir,
                background_method=bg_method,
                background_k=bg_k,
                explain_size=explain_size,
                nsamples=nsamples,
                l1_reg="num_features(8)",
                fname_stub="kmeans_kernel_shap"
            )

    # DBSCAN: label dense regions as clusters, mark outliers as sus
    if not args.skip_dbscan:
        print(f"\n{'='*70}")
        print(f"TRAINING: DBSCAN (eps={args.dbscan_eps}, min_samples={args.dbscan_min_samples})")
        print(f"{'='*70}")
        db, train_labels = dbscan_train(Xtr, eps=args.dbscan_eps,
                                        min_samples=args.dbscan_min_samples)
        n_outliers = (train_labels == -1).sum()
        n_clusters = len(set(train_labels)) - (1 if -1 in train_labels else 0)
        print(f"Training complete:")
        print(f"  Clusters found: {n_clusters}")
        print(f"  Outliers in training: {n_outliers:,}/{len(train_labels):,} ({n_outliers/len(train_labels):.2%})")

        print(f"Computing predictions on test set...")
        db_pred = dbscan_predict_test(Xtr, args.dbscan_eps, args.dbscan_min_samples,
                                      Xte, batch_size=args.dbscan_batch_size)
        er_db = evaluate(yte, db_pred, f"DBSCAN (eps={args.dbscan_eps}, min_samples={args.dbscan_min_samples})")
        print_eval(er_db)
        results.append(er_db)
        if args.make_plots:
            scatter_pca_pred(Xte_pca, db_pred, "DBSCAN Predictions",
                             save_dir=dbscan_dir)
            nn = NearestNeighbors(radius=args.dbscan_eps, algorithm="auto").fit(Xtr)
            def db_predict_fn(X):
                inds = nn.radius_neighbors(X, return_distance=False)
                cnts = np.array([len(ix) for ix in inds])
                return -cnts.astype(float)
            plot_kernel_shap_summary(
                predict_fn=db_predict_fn,
                X_background=Xtr,
                X_explain=Xte,
                save_dir=dbscan_dir,
                background_method=bg_method,
                background_k=bg_k,
                explain_size=explain_size,
                nsamples=nsamples,
                l1_reg="num_features(8)",
                fname_stub="dbscan_kernel_shap"
            )

    # Isolation Forest: isolates anomalies using random splits
    if not args.skip_iforest:
        print(f"\n{'='*70}")
        print(f"TRAINING: Isolation Forest (contamination={top_rate:.4%})")
        print(f"{'='*70}")
        iso = isolation_forest_train(Xtr, contamination=top_rate, n_jobs=args.n_jobs)
        print(f"Model trained with 200 trees")
        print(f"Computing anomaly scores on test set...")
        iso_scores = -iso.decision_function(Xte)
        iso_pred = scores_to_binary(iso_scores, top_rate=top_rate)
        er_iso = evaluate(yte, iso_pred, f"Isolation Forest")
        print_eval(er_iso)
        results.append(er_iso)
        if args.make_plots:
            scatter_pca_pred(Xte_pca, iso_pred, "Isolation Forest Predictions",
                             save_dir=iforest_dir)
            plot_tree_shap_summary(model=iso, X=Xte, save_dir=iforest_dir, fname_stub="iforest_tree_shap")

    # One-Class SVM: learn the normal boundary; points outside are sus
    if not args.skip_ocsvm:
        print(f"\n{'='*70}")
        print(f"TRAINING: One-Class SVM (nu={top_rate:.4%})")
        print(f"{'='*70}")
        svm = ocsvm_train(Xtr, nu=top_rate)
        print(f"Model trained successfully")
        print(f"Computing anomaly scores on test set...")
        svm_scores = -svm.decision_function(Xte)
        svm_pred = scores_to_binary(svm_scores, top_rate=top_rate)
        er_svm = evaluate(yte, svm_pred, f"One-Class SVM")
        print_eval(er_svm)
        results.append(er_svm)
        if args.make_plots:
            scatter_pca_pred(Xte_pca, svm_pred, "One-Class SVM Predictions",
                             save_dir=ocsvm_dir)
            def ocsvm_predict_fn(X):
                return (-svm.decision_function(X)).astype(float)
            plot_kernel_shap_summary(
                predict_fn=ocsvm_predict_fn,
                X_background=Xtr,
                X_explain=Xte,
                save_dir=ocsvm_dir,
                background_method=bg_method,
                background_k=bg_k,
                explain_size=explain_size,
                nsamples=nsamples,
                l1_reg="num_features(8)",
                fname_stub="ocsvm_kernel_shap"
            )

    # Autoencoder: compress then try to reconstruct; bad recon = sus
    if not getattr(args, "skip_autoencoder", False):
        print(f"\n{'='*70}")
        print("TRAINING: Autoencoder (unsupervised neural network)")
        print(f"{'='*70}")

        from .autoencoder import autoencoder_train, autoencoder_scores

        ae, history = autoencoder_train(
            Xtr,
            encoding_dim=args.ae_encoding_dim,
            epochs=args.ae_epochs
        )

        print("Computing reconstruction errors on test set...")
        ae_scores = autoencoder_scores(ae, Xte)
        ae_pred = scores_to_binary(ae_scores, top_rate=top_rate)
        er_ae = evaluate(yte, ae_pred, "Autoencoder (unsupervised)")
        print_eval(er_ae)
        results.append(er_ae)

        if args.make_plots:
            scatter_pca_pred(Xte_pca, ae_pred, "Autoencoder Predictions", save_dir=ae_dir)
            plot_histogram(ae_scores, title="Autoencoder Reconstruction Error Distribution",
                           xlabel="Reconstruction Error", save_dir=ae_dir,
                           fname_stub="autoencoder_error_hist")

            if history is not None and hasattr(history, "history") and "loss" in history.history:
                plot_loss_curve(history.history["loss"], title="Autoencoder Training Loss",
                                ylabel="MSE Loss", save_dir=ae_dir,
                                fname_stub="autoencoder_loss_curve")

            def ae_predict_fn(X):
                recon = ae.predict(X, verbose=0)
                return np.mean(np.square(X - recon), axis=1).astype(float)
            plot_kernel_shap_summary(
                predict_fn=ae_predict_fn,
                X_background=Xtr,
                X_explain=Xte,
                save_dir=ae_dir,
                background_method=bg_method,
                background_k=bg_k,
                explain_size=explain_size,
                nsamples=nsamples,
                l1_reg="num_features(8)",
                fname_stub="autoencoder_kernel_shap"
            )

    # Supervised Autoencoder: same idea but also tries to do it for fraud scores
    if not getattr(args, "skip_sae", False):
        print(f"\n{'='*70}")
        print("TRAINING: Supervised Autoencoder (reconstruction + classification)")
        print(f"{'='*70}")

        from .autoencoder import supervised_autoencoder_train, supervised_autoencoder_scores

        # chatgpt said this: rebalancing when positives are rare
        if args.sae_class_weight == "balanced":
            n = len(ytr)
            n1 = max(1, int(ytr.sum()))
            n0 = max(1, n - n1)
            cw = {0: n / (2.0 * n0), 1: n / (2.0 * n1)}
        else:
            cw = None

        sae, sae_history = supervised_autoencoder_train(
            Xtr, ytr.astype(np.float32),
            encoding_dim=args.sae_encoding_dim,
            epochs=args.sae_epochs,
            alpha=args.sae_alpha,
            beta=args.sae_beta,
            dropout=args.sae_dropout,
            class_weight=cw,  # pass the weights through
        )

        print("Computing classifier probabilities on test set...")
        sae_scores = supervised_autoencoder_scores(sae, Xte)
        sae_pred = scores_to_binary(sae_scores, top_rate=top_rate)

        er_sae = evaluate(yte, sae_pred, "Supervised Autoencoder")
        print_eval(er_sae)
        results.append(er_sae)

        if args.make_plots:
            scatter_pca_pred(Xte_pca, sae_pred, "Supervised AE Predictions", save_dir=sae_dir)

            if sae_history is not None and hasattr(sae_history, "history"):
                h = sae_history.history
                if "loss" in h:
                    plot_loss_curve(h["loss"], title="Supervised AE Total Loss",
                                    ylabel="Loss", save_dir=sae_dir,
                                    fname_stub="sae_total_loss")
                for key in ["classification_auc", "classification_AUC", "classification_auc_1"]:
                    if key in h:
                        plot_loss_curve(h[key], title="Supervised AE AUC",
                                        ylabel="AUC", save_dir=sae_dir,
                                        fname_stub="sae_auc")
                        break

            def sae_predict_fn(X):
                _, proba = sae.predict(X, verbose=0)
                return np.squeeze(proba, axis=-1).astype(float)
            plot_kernel_shap_summary(
                predict_fn=sae_predict_fn,
                X_background=Xtr,
                X_explain=Xte,
                save_dir=sae_dir,
                background_method=bg_method,
                background_k=bg_k,
                explain_size=explain_size,
                nsamples=nsamples,
                l1_reg="num_features(8)",
                fname_stub="sae_kernel_shap"
            )

    # Random Forest: supervised baseline to compare with the unsupervised stuff
    if not args.skip_rf:
        print(f"\n{'='*70}")
        print(
            f"TRAINING: Random Forest (n_estimators={args.rf_n_estimators}, "
            f"class_weight={args.rf_class_weight})"
        )
        print(f"{'='*70}")
        max_depth = None if args.rf_max_depth <= 0 else args.rf_max_depth
        rf = random_forest_train(
            Xtr, ytr,
            n_estimators=args.rf_n_estimators,
            max_depth=max_depth,
            class_weight=(None if args.rf_class_weight == 'none' else args.rf_class_weight),
            n_jobs=args.n_jobs,
        )
        print("Model trained successfully")
        print("Computing probabilities on test set...")
        rf_scores = rf.predict_proba(Xte)[:, 1]
        rf_pred = scores_to_binary(rf_scores, top_rate=top_rate)
        er_rf = evaluate(yte, rf_pred, "Random Forest (supervised)")
        print_eval(er_rf)
        results.append(er_rf)
        if args.make_plots:
            scatter_pca_pred(Xte_pca, rf_pred, "Random Forest Predictions",
                             save_dir=rf_dir)
            plot_tree_shap_summary(model=rf, X=Xte, save_dir=rf_dir, fname_stub="rf_tree_shap")

    # Text + table summary also in cli so it’s easy to compare runs without needing to dig thru the plots
    if results:
        print(f"\n{'='*70}")
        print("FINAL RESULTS SUMMARY - ALL MODELS")
        print(f"{'='*70}\n")

        rows = []
        for er in results:
            rows.append({
                "Model": er.name,
                "Precision": f"{er.precision:.4f}",
                "Recall": f"{er.recall:.4f}",
                "F1-Score": f"{er.f1:.4f}",
                "TP": int(er.cm[1, 1]),
                "FP": int(er.cm[0, 1]),
                "FN": int(er.cm[1, 0]),
                "TN": int(er.cm[0, 0]),
            })

        res_df = pd.DataFrame(rows)
        res_df['F1_numeric'] = res_df['F1-Score'].astype(float)
        res_df = res_df.sort_values("F1_numeric", ascending=False).drop(columns=['F1_numeric'])

        print(res_df.to_string(index=False))
        print(f"\n{'='*70}")

        best_model = res_df.iloc[0]['Model']
        best_f1 = res_df.iloc[0]['F1-Score']
        print(f"Best performing model: {best_model} (F1={best_f1})")

        if args.save_summary:
            os.makedirs(os.path.dirname(args.save_summary) or ".", exist_ok=True)
            res_df.to_csv(args.save_summary, index=False)
            print(f"Results saved to: {args.save_summary}")

        # Bar chart
        plot_model_comparison(res_df, save_dir=summary_dir)

    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fraud Detection using Unsupervised Machine Learning (Optimized for 16GB RAM)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--csv", type=str, required=True, help="Path to creditcard.csv")
    parser.add_argument("--test_size", type=float, default=0.30, help="Fraction of data for test set")
    parser.add_argument("--subsample_normals", type=int, default=20000,
                        help="Max normal transactions for training (keeps all frauds)")
    parser.add_argument("--subsample_frac", type=float, default=0.0,
                        help="Fraction of normals to keep (overrides subsample_normals if >0)")
    parser.add_argument("--use_time_feature", action="store_true", default=True,
                        help="Include Time as a feature")
    parser.add_argument("--scaler", type=str, default="standard", choices=["standard", "minmax"],
                        help="Feature scaling method")
    parser.add_argument("--k", type=int, default=0, help="K for K-Means (0=auto via elbow method)")
    parser.add_argument("--elbow", action="store_true", default=True,
                        help="Run elbow analysis to find optimal K")
    parser.add_argument("--kmin", type=int, default=2, help="Minimum K for elbow analysis")
    parser.add_argument("--kmax", type=int, default=10, help="Maximum K for elbow analysis")
    parser.add_argument("--top_rate", type=float, default=-1.0,
                        help="Anomaly rate (-1=auto-detect from training data)")
    parser.add_argument("--dbscan_eps", type=float, default=3.5, help="DBSCAN epsilon parameter")
    parser.add_argument("--dbscan_min_samples", type=int, default=60, help="DBSCAN min_samples parameter")
    parser.add_argument("--dbscan_batch_size", type=int, default=10000, help="Batch size for DBSCAN test prediction")
    parser.add_argument("--n_jobs", type=int, default=-1, help="Number of CPU cores for Isolation Forest (-1=all)")

    parser.add_argument("--skip_kmeans", action="store_true", default=False, help="Skip K-Means algorithm")
    parser.add_argument("--skip_dbscan", action="store_true", default=False, help="Skip DBSCAN algorithm")
    parser.add_argument("--skip_iforest", action="store_true", default=False, help="Skip Isolation Forest algorithm")
    parser.add_argument("--skip_ocsvm", action="store_true", default=False, help="Skip One-Class SVM algorithm")

    parser.add_argument("--make_plots", action="store_true", default=True, help="Generate visualization plots")
    parser.add_argument("--save_plots", type=str, default="plots", help="Directory to save plots")
    parser.add_argument("--save_summary", type=str, default="results.csv", help="Path to save results CSV")

    parser.add_argument("--skip_rf", action="store_true", default=False,
                        help="Skip Random Forest classifier (supervised)")
    parser.add_argument("--rf_n_estimators", type=int, default=500, help="Number of trees for Random Forest")
    parser.add_argument("--rf_max_depth", type=int, default=0, help="Max depth for Random Forest (<=0 means unlimited)")
    parser.add_argument("--rf_class_weight", type=str, default="balanced_subsample",
                        choices=["none", "balanced", "balanced_subsample"],
                        help="Class weighting strategy for Random Forest")
    
    parser.add_argument("--skip_autoencoder", action="store_true", default=False, help="Skip Autoencoder model")
    parser.add_argument("--ae_epochs", type=int, default=20, help="Training epochs for Autoencoder")
    parser.add_argument("--ae_encoding_dim", type=int, default=16, help="Latent dimension for Autoencoder")

    parser.add_argument("--skip_sae", action="store_true", default=False, help="Skip Supervised Autoencoder")
    parser.add_argument("--sae_epochs", type=int, default=20, help="Training epochs for Supervised AE")
    parser.add_argument("--sae_encoding_dim", type=int, default=16, help="Latent dimension for Supervised AE")
    parser.add_argument("--sae_alpha", type=float, default=1.0, help="Loss weight for reconstruction")
    parser.add_argument("--sae_beta", type=float, default=1.0, help="Loss weight for classification")
    parser.add_argument("--sae_dropout", type=float, default=0.0, help="Dropout on classifier head")
    parser.add_argument("--sae_class_weight", type=str, default="balanced",
                        choices=["none", "balanced"], help="Class weighting for classifier head")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args)
