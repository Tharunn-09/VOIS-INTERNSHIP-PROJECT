# AquaAnalytics — Water Quality Prediction & Diagnostic Analytics

**VOIS for Tech / AICTE Internship Batch 2 (2026–2027) — Major Project**

An end-to-end, zero-leakage machine learning pipeline, explainability study, and interactive **Streamlit + Plotly** screening dashboard built on physicochemical water quality measurements (`water_potability.csv`).

> **Mandatory Safety Disclaimer:** This project is an exploratory data-science and preliminary screening tool built strictly on 9 physicochemical measurements. It **cannot** detect biological pathogens (such as *E. coli*, coliforms, or viruses) or heavy metals/toxins (lead, arsenic, nitrates, PFAS), and **must never** replace certified WHO / EPA / BIS laboratory water testing.

---

## 1. Project Overview & Problem Statement

Drinking water potability depends on multiple interacting chemical, physical, and treatment parameters—not any single isolated threshold. Raw environmental datasets present three practical machine learning challenges:

1. **Significant Missing Sensor Data:** `1,434` missing cells concentrated across 3 columns (`Sulfate`, `ph`, `Trihalomethanes`), leaving `38.61%` (`1,265` of `3,276`) rows incomplete.
2. **Class Imbalance:** `1,998` Non-Potable (`60.99%`) vs. `1,278` Potable (`39.01%`) samples (`1.56 : 1` ratio), causing naive accuracy-optimized models to predict all samples as Non-Potable.
3. **Zero Linear Separability:** Every single feature has near-zero Pearson correlation with `Potability` (`|r| <= 0.0337`) and overlapping univariate distributions (all Mann-Whitney U `p > 0.12`), requiring non-linear ensemble modeling.

This project solves these challenges through:
- Leak-free `scikit-learn` `Pipeline` preprocessing fitted strictly inside training folds.
- Cross-validated comparison of imputation strategies and 9 distinct classification pipelines.
- Hyperparameter optimization (`GridSearchCV`) and CV F1-optimal threshold tuning (`TunedThresholdClassifierCV`).
- Global and local model explainability (Gini MDI, Held-Out Permutation Importance, 1D Partial Dependence + ICE curves, and 2D decision surfaces).
- A production-ready 6-tab **Streamlit** analytics and single/batch CSV screening dashboard (`app.py`).

---

## 2. Dataset Audit & Usage (`water_potability.csv`)

- **Dimensions:** `3,276` samples × `10` columns (`9` numeric `float64` features + binary `Potability` target; `0` duplicate rows).
- **Target Distribution:** `1,998` Non-Potable (`0`, `60.99%`) | `1,278` Potable (`1`, `39.01%`).
- **Row Completeness Breakdown:**
  - `2,011` rows (`61.39%`) have `0` missing sensors (potable rate `40.33%`).
  - `1,265` rows (`38.61%`) have `>= 1` missing sensor (potable rate `36.92%`): `1,105` missing `1`, `151` missing `2`, and `9` missing all `3`.

| Feature | Unit | Missing Count (%) | Median (Train Split) | Mann-Whitney U `p` | Within WHO/EPA Band |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ph` | pH (`0–14`) | `491` (`14.99%`) | `7.0350` | `0.9084` | `47.68%` (`6.5–8.5`) |
| `Hardness` | mg/L as CaCO₃ | `0` (`0.00%`) | `196.9281` | `0.5439` | `54.52%` (`60–200`) |
| `Solids` | ppm (TDS) | `0` (`0.00%`) | `20866.3358` | `0.1333` | `0.06%` (`<= 1,000`) |
| `Chloramines` | ppm | `0` (`0.00%`) | `7.1182` | `0.1529` | `2.72%` (`<= 4.0`) |
| `Sulfate` | mg/L | `781` (`23.84%`) | `333.0735` | `0.4050` | `2.32%` (`<= 250`) |
| `Conductivity` | µS/cm | `0` (`0.00%`) | `424.9413` | `0.5523` | `40.11%` (`<= 400`) |
| `Organic_carbon` | ppm | `0` (`0.00%`) | `14.2148` | `0.1255` | `0.03%` (`<= 4.0`) |
| `Trihalomethanes` | µg/L | `162` (`4.95%`) | `66.5657` | `0.7672` | `80.67%` (`<= 80`) |
| `Turbidity` | NTU | `0` (`0.00%`) | `3.9696` | `0.9504` | `90.42%` (`<= 5.0`) |

### Key Preprocessing Decisions
1. **Stratified Split Before Imputation:** `train_test_split(..., test_size=0.20, random_state=42, stratify=y)` produced `2,620` training samples (`39.01%` potable) and `656` held-out test samples (`400` non-potable / `256` potable, `39.02%` potable).
2. **Leak-Free Imputation Selection (5-Fold Stratified CV on `X_train` Only):**
   - `SimpleImputer(strategy='median')`: **CV ROC-AUC = `0.6963`** | CV F1 = `0.5398` *(Selected)*
   - `SimpleImputer(strategy='median', add_indicator=True)`: CV ROC-AUC = `0.6854` | CV F1 = `0.5319`
   - `StandardScaler + KNNImputer(n_neighbors=5)`: CV ROC-AUC = `0.6846` | CV F1 = `0.5242`
3. **Outlier Retention:** `1.5 × IQR` outliers (e.g., `83` in Hardness, `61` in Chloramines, `47` in Solids, `46` in pH) represent genuine chemical/mineral extremes and are retained rather than clipped or dropped.

---

## 3. Model Benchmark, Tuning & Explainability

### Held-Out Test & 5-Fold CV Results (`models/model_comparison.csv`)

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tuned Random Forest (thr=0.50)** | `0.6980` | **`0.6692`** | `0.6154` | `0.4062` | `0.4894` | **`0.6789`** | **`0.6193`** |
| **Tuned Random Forest (thr=0.39)** | `0.6980` | `0.5777` | `0.4734` | **`0.7305`** | **`0.5745`** | **`0.6789`** | **`0.6193`** |
| Extra Trees (Balanced) | `0.6978` | `0.6646` | `0.6837` | `0.2617` | `0.3785` | `0.6598` | `0.5876` |
| Random Forest (Balanced) | `0.6963` | `0.6494` | `0.5691` | `0.4180` | `0.4820` | `0.6597` | `0.5932` |
| Random Forest (Default) | `0.6858` | `0.6631` | `0.6378` | `0.3164` | `0.4230` | `0.6566` | `0.5969` |
| SVC RBF (Balanced) | `0.6997` | `0.6585` | `0.6111` | `0.3438` | `0.4400` | `0.6451` | `0.5766` |
| HistGradientBoosting (Balanced) | `0.6756` | `0.6357` | `0.5385` | `0.4648` | `0.4990` | `0.6442` | `0.5843` |
| Tuned HistGradientBoosting (0.50) | `0.6845` | `0.6235` | `0.5198` | `0.4609` | `0.4886` | `0.6387` | `0.5924` |
| Decision Tree (Balanced) | `0.6106` | `0.6433` | `0.5833` | `0.3008` | `0.3969` | `0.6189` | `0.5134` |
| KNN (`k=15`) | `0.6544` | `0.6174` | `0.5214` | `0.2383` | `0.3271` | `0.6051` | `0.4991` |
| Logistic Regression (Default) | `0.4774` | `0.6098` | `0.0000` | `0.0000` | `0.0000` | `0.5481` | `0.4900` |
| Logistic Regression (Balanced) | `0.4768` | `0.5244` | `0.4146` | `0.5312` | `0.4658` | `0.5474` | `0.4841` |

### Champion Configuration & Threshold Trade-off
- **Best Hyperparameters (`GridSearchCV`):** `n_estimators=600`, `max_depth=14`, `min_samples_leaf=4`, `max_features=None`, `class_weight='balanced_subsample'`.
- **Default Threshold (`0.500`):** `TN=335`, `FP=65`, `FN=152`, `TP=104` (higher Precision `61.54%`, fewer unsafe False Positives).
- **CV F1-Optimal Threshold (`0.3883`):** `TN=192`, `FP=208`, `FN=69`, `TP=187` (lifts Recall from `40.62%` to `73.05%` and F1 to `0.5745`).

### Top Predictive Drivers (Held-Out Permutation Importance)
While Gini impurity (MDI) spreads `7.7%–16.1%` weight across all features, unbiased **Permutation Importance (ROC-AUC Drop)** on `X_test` shows real signal concentrates in:
1. **`Sulfate`** (`+0.1077`)
2. **`ph`** (`+0.1038`)
3. **`Chloramines`** (`+0.0447`)
4. **`Hardness`** (`+0.0442`)
5. **`Solids`** (`+0.0413`)

1D Partial Dependence + ICE curves confirm predicted potability peaks inside the neutral pH window (`6.5–8.5`).

---

## 4. Interactive Dashboard (`app.py`)

**AquaAnalytics** provides 6 interactive tabs powered by Streamlit and Plotly:
1. **Overview & Data Health:** KPI cards, class-balance donut, missingness audit, row completeness breakdown, 5-fold CV imputation comparison, IQR/WHO statistical audit, and filterable raw data explorer.
2. **Exploratory Analysis:** Interactive histograms + marginal boxplots with WHO/EPA overlay bands, 2D scatter & 6×6 empirical potability rate grid, Pearson correlation matrix, and full 9-feature Mann-Whitney U table.
3. **Model Benchmark & Threshold Lab:** 12-row evaluation leaderboard, live classification threshold slider (`0.15–0.85`), dynamic confusion matrix, ROC/PR curves with live operating point, threshold sensitivity sweep, probability distribution overlap, and False Positive / False Negative inspector.
4. **Feature Importance & Drivers:** Gini MDI vs. Held-Out Permutation Importance, 1D Partial Dependence with 20 ICE curves, and 2D binned model decision surface.
5. **Live Predictor & Batch Screener:** Single-sample screening console with one-click presets, offline `NaN` sensor toggles (handled automatically by the saved pipeline imputer), probability gauge, Z-deviation profile, WHO audit table, plus a **Batch CSV Screening Engine** with downloadable predictions.
6. **Methodology, Q&A & Limitations:** 6-step architecture summary, evidence-backed answers to all project guiding questions, saved artifact inventory, and safety disclaimer.

---

## 5. Repository Structure

```text
VOIS-INTERNSHIP-PROJECT/
├── .streamlit/
│   └── config.toml                              # Light-theme & headless server config
├── models/
│   ├── best_water_potability_model.joblib       # Tuned 600-tree RF leak-free pipeline
│   ├── tuned_rf_threshold_optimized.joblib      # TunedThresholdClassifierCV wrapper (thr=0.3883)
│   ├── logistic_regression_balanced.joblib      # Linear comparator pipeline
│   ├── model_comparison.csv                     # 12-model CV & held-out test metrics
│   └── model_metadata.json                      # Training medians, best params, thresholds
├── Water_Quality_Prediction.ipynb               # Complete 29-cell executed ML notebook
├── app.py                                       # AquaAnalytics 6-tab Streamlit dashboard
├── water_potability.csv                         # Source dataset (3,276 rows × 10 columns)
├── requirements.txt                             # Pinned Python dependencies for deployment
├── PPT_Presentation_Guide.txt                   # 10-slide PPT text guide & technical notes
├── Major_Project_WaterQualityPrediction.docx    # VOIS AICTE project brief
├── VOIS_Major_Project_PPT_Submission_Template.pptx
└── README.md
```

---

## 6. Quick Start & Local Deployment

### Prerequisites
- Python `3.10+` (tested on Python `3.14` with `scikit-learn==1.9.0`)

### Installation & Run
```bash
git clone https://github.com/Tharunn-09/VOIS-INTERNSHIP-PROJECT.git
cd VOIS-INTERNSHIP-PROJECT
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens locally (default `http://localhost:8501`) and is also ready for direct deployment on **Streamlit Community Cloud** by pointing the main file path to `app.py`.

---

## 7. License & Attribution

Developed as part of the **VOIS for Tech / AICTE Internship Batch 2 (2026–2027) — Machine Learning Major Project**.
