"""Part 1: RFM Customer Segmentation, Clustering Comparison & Supervised Classification.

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
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


def load_dataset(data_path: Path, download: bool = False) -> pd.DataFrame:
    """Load the Online Retail Excel dataset from disk (or kagglehub if requested)."""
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


def clean_and_build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw transactions and compute log-transformed RFM features."""
    print(f"Raw shape: {df.shape}")
    df = df.dropna(subset=["CustomerID", "Description"]).copy()
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df["TotalSum"] = df["Quantity"] * df["UnitPrice"]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    print(f"Cleaned shape: {df.shape}")

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalSum", "sum"),
        )
        .reset_index()
    )

    for col in ("Recency", "Frequency", "Monetary"):
        rfm[f"{col}_log"] = np.log1p(rfm[col])

    print(f"Unique customers: {len(rfm)}")
    return rfm


def save_rfm_distributions(rfm: pd.DataFrame, out_dir: Path) -> None:
    """Plot raw vs log-transformed RFM distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    cols = ["Recency", "Frequency", "Monetary"]
    for i, col in enumerate(cols):
        sns.histplot(rfm[col], kde=True, ax=axes[0, i])
        axes[0, i].set_title(f"Raw {col} (skew={rfm[col].skew():.2f})")
        sns.histplot(rfm[f"{col}_log"], kde=True, ax=axes[1, i], color="teal")
        axes[1, i].set_title(f"Log {col} (skew={rfm[f'{col}_log'].skew():.2f})")
    plt.tight_layout()
    plt.savefig(out_dir / "rfm_distributions_log_transform.png", dpi=150)
    plt.close()


def run_clustering(rfm: pd.DataFrame, out_dir: Path, optimal_k: int = 4) -> np.ndarray:
    """Evaluate K-Means (k=2..10), compare with DBSCAN, and save plots."""
    features = rfm[["Recency_log", "Frequency_log", "Monetary_log"]].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    ks = list(range(2, 11))
    wcss, sils, dbs, chs = [], [], [], []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        wcss.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, labels))
        dbs.append(davies_bouldin_score(X_scaled, labels))
        chs.append(calinski_harabasz_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ks, wcss, marker="o")
    axes[0].set_title("Elbow Method (WCSS)")
    axes[0].set_xlabel("k")
    axes[1].plot(ks, sils, marker="o", color="green")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[2].plot(ks, dbs, marker="o", color="orange")
    axes[2].set_title("Davies-Bouldin Index")
    axes[2].set_xlabel("k")
    plt.tight_layout()
    plt.savefig(out_dir / "kmeans_optimal_k_metrics.png", dpi=150)
    plt.close()

    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)
    print(f"\nK-Means (k={optimal_k}):")
    print(f"  Silhouette:         {silhouette_score(X_scaled, rfm['Cluster']):.4f}")
    print(f"  Davies-Bouldin:     {davies_bouldin_score(X_scaled, rfm['Cluster']):.4f}")
    print(f"  Calinski-Harabasz:  {calinski_harabasz_score(X_scaled, rfm['Cluster']):.2f}")

    print("\nCluster Summary (mean RFM):")
    print(rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].agg(["count", "mean"]))

    # DBSCAN check
    min_pts = 6
    nn = NearestNeighbors(n_neighbors=min_pts).fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(distances[:, min_pts - 1])
    db_labels = DBSCAN(eps=1.6085, min_samples=min_pts).fit_predict(X_scaled)
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise = int((db_labels == -1).sum())
    print(f"\nDBSCAN (eps=1.6085, min_samples={min_pts}): {n_clusters_db} cluster(s), {n_noise} noise point(s)")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k_dists)
    ax.set_title("DBSCAN K-Distance Plot (k=6)")
    ax.set_xlabel("Points sorted by distance")
    ax.set_ylabel("6-th Nearest Neighbor Distance")
    plt.tight_layout()
    plt.savefig(out_dir / "dbscan_k_distance_plot.png", dpi=150)
    plt.close()

    return X_scaled


def run_supervised(rfm: pd.DataFrame, X_scaled: np.ndarray, out_dir: Path) -> None:
    """Train Logistic Regression, Random Forest, and MLP to predict K-Means clusters."""
    y = rfm["Cluster"].values
    X_raw = rfm[["Recency_log", "Frequency_log", "Monetary_log"]].values

    X_train_s, X_test_s, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
    X_train_r, X_test_r, _, _ = train_test_split(
        X_raw, y, test_size=0.3, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), X_train_s, X_test_s),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42), X_train_r, X_test_r),
        "Neural Network (MLP)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42), X_train_s, X_test_s),
    }

    results = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    feature_names = ["Recency_log", "Frequency_log", "Monetary_log"]

    for ax, (name, (model, Xtr, Xte)) in zip(axes, models.items()):
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, model.predict_proba(Xte), multi_class="ovr")
        results.append({"Model": name, "Accuracy": acc, "ROC-AUC (OvR)": auc})

        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f} | ROC-AUC (OvR): {auc:.4f}")
        print(classification_report(y_test, preds))

        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"{name}\nAcc={acc:.4f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        perm = permutation_importance(model, Xte, y_test, n_repeats=10, random_state=42)
        imp_str = ", ".join(f"{f}={m:.4f}" for f, m in zip(feature_names, perm.importances_mean))
        print(f"Permutation importance: {imp_str}")

    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close()

    res_df = pd.DataFrame(results)
    res_df.to_csv(out_dir / "supervised_model_comparison.csv", index=False)
    print("\nModel Comparison Summary:")
    print(res_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Part 1: RFM Segmentation & Classification")
    parser.add_argument("--data", type=Path, default=Path("data/Online Retail.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("outputs/local_runs/part1"))
    parser.add_argument("--k", type=int, default=4, help="Number of K-Means clusters")
    parser.add_argument("--download", action="store_true", help="Download dataset via kagglehub if missing")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    df = load_dataset(args.data, download=args.download)
    rfm = clean_and_build_rfm(df)
    save_rfm_distributions(rfm, args.out)
    X_scaled = run_clustering(rfm, args.out, optimal_k=args.k)
    run_supervised(rfm, X_scaled, args.out)
    rfm.to_csv(args.out / "rfm_segmented.csv", index=False)
    print(f"\nAll Part 1 outputs saved to: {args.out}")


if __name__ == "__main__":
    main()
