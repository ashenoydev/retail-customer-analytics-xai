"""Part 2: RFM Quantile Scoring, Clustering Comparison & Explainable AI (SHAP/LIME).

Runs locally without Google Colab. Expects `Online Retail.xlsx` at `--data`
(default: `data/Online Retail.xlsx`), or pass `--download` to fetch it via kagglehub.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-darkgrid")


def load_dataset(data_path: Path, download: bool = False) -> pd.DataFrame:
    if not data_path.exists():
        if not download:
            raise FileNotFoundError(
                f"Dataset not found at '{data_path}'. Download 'Online Retail.xlsx' "
                "from https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset "
                "into data/ or re-run with --download."
            )
        import kagglehub

        dl_dir = Path(kagglehub.dataset_download("yasserh/customer-segmentation-dataset"))
        matches = list(dl_dir.rglob("Online Retail.xlsx"))
        if not matches:
            raise FileNotFoundError(f"Could not find 'Online Retail.xlsx' under {dl_dir}")
        data_path = matches[0]

    print(f"Loading dataset from: {data_path}")
    return pd.read_excel(data_path)


def build_rfm_with_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["CustomerID", "Description"]).copy()
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    ref_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (ref_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )

    rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    return rfm


def compare_clustering_algorithms(X_scaled: np.ndarray, out_dir: Path) -> pd.DataFrame:
    """Compare K-Means, Agglomerative (Ward/Complete), and GMM for k=3..6."""
    rows = []
    for k in range(3, 7):
        candidates = {
            f"K-Means (k={k})": KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled),
            f"Hierarchical-ward (k={k})": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_scaled),
            f"Hierarchical-complete (k={k})": AgglomerativeClustering(n_clusters=k, linkage="complete").fit_predict(X_scaled),
            f"GMM (k={k})": GaussianMixture(n_components=k, random_state=42).fit_predict(X_scaled),
        }
        for name, labels in candidates.items():
            rows.append(
                {
                    "Algorithm": name,
                    "Silhouette Score": silhouette_score(X_scaled, labels),
                    "Davies-Bouldin Index": davies_bouldin_score(X_scaled, labels),
                    "Calinski-Harabasz Score": calinski_harabasz_score(X_scaled, labels),
                }
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "clustering_metrics_comparison.csv", index=False)
    print("\nClustering Comparison (top 5 by Silhouette):")
    print(metrics_df.sort_values("Silhouette Score", ascending=False).head(5).to_string(index=False))
    return metrics_df


def run_xai(rfm: pd.DataFrame, out_dir: Path) -> None:
    """Train Random Forest on RFM + Scores and generate SHAP & LIME explanations."""
    feature_cols = ["Recency", "Frequency", "Monetary", "R_Score", "F_Score", "M_Score"]
    X = rfm[feature_cols]
    X_scaled = StandardScaler().fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    y = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X_scaled)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    print(f"\nXAI Random Forest — Train Acc: {accuracy_score(y_train, rf.predict(X_train)):.4f} | "
          f"Test Acc: {accuracy_score(y_test, rf.predict(X_test)):.4f}")

    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nFeature Importance:")
    print(imp.to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=imp.values, y=imp.index, ax=ax)
    ax.set_title("Random Forest Feature Importance (XAI)")
    plt.tight_layout()
    plt.savefig(out_dir / "rf_feature_importance_xai.png", dpi=150)
    plt.close()

    # Optional SHAP
    try:
        import shap

        sample = X_test.iloc[:200]
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(sample)
        shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(out_dir / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("Saved SHAP summary plot.")
    except ImportError:
        print("SHAP not installed; skipping SHAP plot. Run `pip install shap`.")

    # Optional LIME
    try:
        from lime.lime_tabular import LimeTabularExplainer

        lime_exp = LimeTabularExplainer(
            X_train.values,
            feature_names=feature_cols,
            class_names=[f"Cluster {i}" for i in range(4)],
            mode="classification",
        )
        exp = lime_exp.explain_instance(X_test.iloc[0].values, rf.predict_proba, num_features=6)
        exp.save_to_file(str(out_dir / "lime_local_explanation.html"))
        print("Saved LIME HTML explanation.")
    except ImportError:
        print("LIME not installed; skipping LIME explanation. Run `pip install lime`.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 2: RFM Scoring & Explainable AI")
    parser.add_argument("--data", type=Path, default=Path("data/Online Retail.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("outputs/local_runs/part2"))
    parser.add_argument("--download", action="store_true", help="Download dataset via kagglehub if missing")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.data, download=args.download)
    rfm = build_rfm_with_scores(df)
    X_scaled = StandardScaler().fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    compare_clustering_algorithms(X_scaled, args.out)
    run_xai(rfm, args.out)
    rfm.to_csv(args.out / "rfm_scored.csv", index=False)
    print(f"\nAll Part 2 outputs saved to: {args.out}")


if __name__ == "__main__":
    main()
