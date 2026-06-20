# Liver Disease Prediction — Indian Liver Patient Dataset (ILPD)
**Project Ref:** PRCP — DataMites AI Capstone 03  
**Domain:** Clinical ML · Binary Classification · Hepatology  
**Dataset:** Indian Liver Patient Dataset (ILPD)  
**Models:** Logistic Regression · SVM · Random Forest · Gradient Boosting · KNN

---

## Project Summary

Trained and evaluated five machine learning classifiers on 583 Indian liver patient records to predict liver disease (binary: liver patient vs. non-liver patient). **Logistic Regression** was recommended for production, achieving the highest ROC-AUC (0.8320) and excellent recall (96.39%) — critical for not missing actual liver disease cases.

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **Logistic Regression** | 73.50% | 74.07% | **96.39%** | **83.77%** | **83.20%** |
| Support Vector Machine | 70.94% | 70.94% | 100.00% | 83.00% | 68.53% |
| Random Forest | 72.65% | **75.76%** | 90.36% | 82.42% | 76.26% |
| Gradient Boosting | 68.38% | 73.00% | 87.95% | 79.78% | 74.34% |
| K-Nearest Neighbors | 68.38% | 73.96% | 85.54% | 79.33% | 70.89% |

> **Best Model: Logistic Regression** — highest ROC-AUC (83.20%) and strong recall (96.39%), indicating superior ability to distinguish true liver patients from non-patients while catching nearly all actual cases.

---

## Dataset

- **Source:** Indian Liver Patient Dataset (ILPD) — Andhra Pradesh, India
- **File:** `Indian Liver Patient Dataset (ILPD).csv`
- **Records:** 583 patients (loaded without header; column names assigned manually)
- **Features:** 10 clinical features (after encoding)
- **Target:** `Dataset` — 1 = Liver patient (416, 71.3%), 2 = Non-liver patient (167, 28.7%)
- **Class Imbalance:** ~3:1 ratio (liver patients vs. healthy)
- **Missing Values:** 4 missing values in `Albumin_and_Globulin_Ratio` — imputed with column mean

---

## Features

| Feature | Clinical Meaning |
|---------|-----------------|
| `Age` | Patient age |
| `Gender` | Male / Female (one-hot encoded, `drop_first=True`) |
| `Total_Bilirubin` | Total bilirubin level (liver function marker) |
| `Direct_Bilirubin` | Direct (conjugated) bilirubin |
| `Alkaline_Phosphotase` | ALP — liver/bone enzyme |
| `Alamine_Aminotransferase` | ALT — liver cell damage marker |
| `Aspartate_Aminotransferase` | AST — liver damage (also cardiac) |
| `Total_Protiens` | Total protein (hepatic synthesis capacity) |
| `Albumin` | Albumin level (key liver synthesis marker) |
| `Albumin_and_Globulin_Ratio` | A:G ratio (liver and immune function) |

---

## Pipeline

```
Raw CSV (583 rows, no header)
     ↓
Reload with column_names list (header=None)
     ↓
Missing Values
  • Albumin_and_Globulin_Ratio: 4 NaN → imputed with mean
     ↓
EDA
  • Target: 71.3% liver patients / 28.7% non-liver (imbalanced)
  • Gender: 75.6% Male / 24.4% Female
  • Right-skewed distributions in bilirubin and aminotransferase features
  • High correlations: Total/Direct Bilirubin (0.87), ALT/AST (0.79)
     ↓
Preprocessing
  • One-Hot Encoding → Gender_Male (0/1)
  • Target remapping: 2→0, 1→1 (standard binary format)
  • StandardScaler on all continuous features
  • Train/Test Split: 80/20 = 466 train / 117 test (stratified)
     ↓
Model Training: LR · SVM · RF · GBM · KNN
     ↓
Evaluation: Accuracy · Precision · Recall · F1 · ROC-AUC
     ↓
Best Model: Logistic Regression → Coefficient Analysis
```

---

## Feature Importance (Logistic Regression Coefficients)

| Rank | Feature | Coefficient (abs) |
|------|---------|------------------|
| 1 | `Alamine_Aminotransferase` | 1.0798 |
| 2 | `Aspartate_Aminotransferase` | 0.7906 |
| 3 | `Direct_Bilirubin` | 0.6389 |
| 4 | `Albumin` | −0.6096 (negative → higher albumin = less likely liver disease) |
| 5 | `Total_Protiens` | 0.4999 |
| 6 | `Age` | 0.3248 |
| 7 | `Alkaline_Phosphotase` | 0.2901 |
| 8 | `Total_Bilirubin` | 0.2749 |

---

## Insights: Why SVM's Perfect Recall Doesn't Win

SVM achieved **Recall = 1.0** but ROC-AUC = 0.6853 — only marginally above a naive classifier. This combination suggests the SVM was likely predicting "liver patient" for nearly all cases (classifier bias toward majority class), which artificially inflates recall while the probability estimates are unreliable.

Logistic Regression's ROC-AUC = 0.8320 reflects genuine discriminative power — it ranks positive cases above negative cases 83% of the time across all probability thresholds.

---

## Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| CSV had no header — first data row treated as column names | Reloaded with `header=None` and assigned `column_names` list |
| 4 missing values in `Albumin_and_Globulin_Ratio` | Mean imputation (small proportion, <1%) |
| Logistic Regression `ConvergenceWarning` | Feature scaling + `max_iter=1000` resolved convergence |
| Class imbalance (3:1 liver vs. non-liver) | `stratify=y` in train/test split; monitor recall for minority class |
| High correlation between feature pairs (0.87 bilirubin pair, 0.79 enzyme pair) | Noted for future PCA/VIF analysis; LR still converged effectively |
| `FutureWarning` from `df['col'].fillna(val, inplace=True)` | Switched to explicit assignment: `df['col'] = df['col'].fillna(val)` |

---

## Clinical Recommendations

1. **ALT and AST are the strongest predictors** — elevated liver enzymes should trigger immediate liver function panel evaluation
2. **Low albumin is protective signal** — albumin has a negative coefficient; low albumin levels are associated with liver disease, as albumin is synthesized by the liver
3. **Bilirubin monitoring** — both Direct and Total bilirubin feature in the top 8; jaundice workup should be prioritized in screening
4. **Age as a risk factor** — liver disease risk increases with age; over-40 populations should receive routine LFT screening
5. **Gender-aware protocols** — male patients (75.6% of dataset) may benefit from more aggressive early screening given higher representation in liver disease populations

---

## Technologies

`Python` · `Pandas` · `scikit-learn` · `Matplotlib` · `Seaborn` · `NumPy`

---

## Files

| File | Description |
|------|-------------|
| `liver_disease_capstone_03.ipynb` | Full pipeline notebook |

---

*Project completed as part of the DataMites Certified AI Expert Programme.*  
*Author: Reema Hussain Mohamed Sulthan · PharmD · AI Expert (IABAC)*
