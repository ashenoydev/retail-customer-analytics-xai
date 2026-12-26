# Retail Customer Analytics: Segmentation, Classification & Explainable AI

An end-to-end machine learning pipeline for **retail customer segmentation, predictive segment classification, and model interpretability (XAI)** using **RFM (Recency, Frequency, Monetary)** analysis on transactional e-commerce data (`Online Retail.xlsx`, 541,909 transactions).

---

## Key Highlights

- **Data Engineering & RFM Extraction:** Cleaned 541,909 raw transactions down to 397,884 valid records (26.58% reduction; 4,372 unique customers), applied `log1p` transforms to cut skewness (**Monetary: 19.32 → 0.39**, **Frequency: 12.07 → 1.21**, **Recency: 1.25 → -0.38**), and standardized features with `StandardScaler`.
- **Unsupervised Clustering Benchmark:** Evaluated **K-Means**, **DBSCAN**, **Hierarchical (Ward & Complete)**, and **Gaussian Mixture Models (GMM)** using Elbow/WCSS, Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Score.
- **Supervised Segment Classification:** Trained **Logistic Regression**, **Random Forest**, and **Neural Network (MLP)** classifiers with 5-fold `GridSearchCV` on K-Means cluster labels (`k=4`), achieving **99.85% test accuracy**, **1.0000 Macro ROC-AUC**, and **0.0194 Log Loss** with Logistic Regression.
- **Explainable AI (XAI):** Interpreted model predictions globally and locally using **Permutation Importance**, **SHAP**, and **LIME**, identifying **Recency** as the single strongest driver of customer segment membership.

---

## Project Architecture

```text
Raw Transactions (Online Retail.xlsx)
        │
        ▼
Phase 1: Data Cleaning & RFM Feature Engineering
  • Drop missing CustomerID / Description, returns (Quantity ≤ 0), invalid prices
  • Compute Recency, Frequency, Monetary + log1p transform + StandardScaler
  • Compute quantile-based R/F/M scores (1–5) & composite RFM Score (3–15)
        │
        ▼
Phase 2: Unsupervised Customer Segmentation
  • K-Means (k=2..15), DBSCAN (k-distance tuning), Hierarchical (Ward/Complete), GMM
  • Selected k=4 for business interpretability: Champions, Potential, At Risk
        │
        ▼
Phase 3: Supervised Classification & Explainable AI
  • Logistic Regression vs. Random Forest vs. MLPClassifier (70/30 stratified split)
  • Interpretability: Permutation Importance, SHAP (global/local), LIME (local)
```

---

## Key Results

### 1. Customer Segments (K-Means, `k=4`, Part 1)

| Cluster | Segment | Avg Recency (days) | Avg Frequency | Avg Monetary ($) | Customers | Share |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Champions** | 12.13 | 13.71 | 8,074.27 | 716 | 16.5% |
| 0 | **Potential (Recent)** | 18.12 | 2.15 | 551.82 | 837 | 19.3% |
| 2 | **Potential (Mid)** | 71.08 | 4.08 | 1,802.83 | 1,173 | 27.0% |
| 3 | **At Risk** | 182.50 | 1.32 | 343.45 | 1,612 | 37.2% |

### 2. Clustering Comparison (Part 1)

| Algorithm | Clusters | Noise Points | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **K-Means (`k=4`)** | 4 | 0 | 0.3371 | 1.0101 | 3328.99 |
| **DBSCAN (`eps=0.5`)** | 1 | 1 | N/A | N/A | N/A |

### 3. Supervised Model Benchmark (Hold-Out Test Set, `n = 1,302`)

| Model | Test Accuracy | ROC-AUC (Macro) | Log Loss | Best Hyperparameters |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | **0.9985** | **1.0000** | **0.0194** | `C=100, solver='lbfgs', max_iter=500` |
| **Neural Network (MLP)** | 0.9885 | 0.9999 | 0.0271 | `hidden=(32, 16), alpha=1e-4, lr=0.01` |
| **Random Forest** | 0.9731 | 0.9991 | 0.0853 | `n_estimators=100, max_depth=None` |

### 4. Feature Importance (Explainable AI)

| Feature | Random Forest Importance (Log-RFM) |
| :--- | :---: |
| **Recency** | **0.4077** |
| **Monetary** | 0.3142 |
| **Frequency** | 0.2781 |

- **Permutation Importance (Part 1, `log1p` RFM):** Recency (`0.436–0.449`) > Monetary (`0.348–0.354`) > Frequency (`0.309–0.319`)
- **Random Forest XAI (Part 2, raw + quantile scores):** `Recency` (`0.6211`) + `R_Score` (`0.2935`) account for **91.46%** of total importance, confirmed by both **SHAP** global summary plots and **LIME** local instance explanations.

---

## Visual Outputs

| RFM Before & After Log Transform | Optimal `k` Metrics (K-Means) |
| :---: | :---: |
| ![RFM Distributions](outputs/figures/01_rfm_distributions_log_transform.png) | ![K-Means Optimal k](outputs/figures/02_kmeans_optimal_k_metrics.png) |

| 3D RFM Customer Segmentation | K-Means vs. DBSCAN |
| :---: | :---: |
| ![3D RFM Segmentation](outputs/figures/03_rfm_3d_segmentation.png) | ![K-Means vs DBSCAN](outputs/figures/05_kmeans_vs_dbscan.png) |

| Supervised Model Comparison | Confusion Matrices |
| :---: | :---: |
| ![Model Comparison](outputs/figures/06_supervised_model_comparison.png) | ![Confusion Matrices](outputs/figures/07_confusion_matrices.png) |

| SHAP Summary (Bar) | SHAP Summary (Beeswarm) |
| :---: | :---: |
| ![SHAP Bar](outputs/figures/14_shap_summary_bar.png) | ![SHAP Beeswarm](outputs/figures/15_shap_summary_beeswarm.png) |

| LIME Local Explanation | Clustering Algorithms Comparison |
| :---: | :---: |
| ![LIME Explanation](outputs/figures/16_lime_local_explanation.png) | ![Clustering Comparison](outputs/figures/17_clustering_algorithms_comparison.png) |

---

## Repository Structure

```text
├── src/
│   ├── part1_pipeline.py          # Standalone local script: RFM, K-Means/DBSCAN, Classification
│   └── part2_xai_pipeline.py      # Standalone local script: RFM Scoring, Clustering Benchmark, SHAP/LIME
├── notebooks/
│   ├── 01_rfm_segmentation_and_classification.ipynb   # Original Colab notebook (Part 1, with outputs)
│   └── 02_rfm_scoring_and_xai.ipynb                   # Original Colab notebook (Part 2, with outputs)
├── outputs/
│   └── figures/                   # Extracted visualizations from notebooks
├── docs/
│   ├── Project_Report.pdf         # Full project report
│   └── Project_Presentation.pdf   # Slide deck
├── requirements.txt
└── .gitignore
```

---

## Running Locally

The original notebooks were written for **Google Colab** using `kagglehub`. Standalone local Python scripts are provided in `src/` with no Colab dependencies.

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the Dataset

Download `Online Retail.xlsx` from [Kaggle — Customer Segmentation Dataset](https://www.kaggle.com/datasets/yasserh/customer-segmentation-dataset) and place it at `data/Online Retail.xlsx`.  
Alternatively, pass `--download` to automatically fetch it with `kagglehub`.

### 3. Run the Pipelines

```bash
# Part 1: Data Engineering, K-Means/DBSCAN Clustering & Supervised Classification
python src/part1_pipeline.py --data "data/Online Retail.xlsx"

# Part 2: RFM Scoring, Clustering Algorithm Benchmark & Explainable AI (SHAP/LIME)
python src/part2_xai_pipeline.py --data "data/Online Retail.xlsx"
```

Generated CSVs, plots, and LIME HTML reports are saved under `outputs/local_runs/`.
