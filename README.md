# 🍷 Wine Quality — Data Preprocessing & Feature Engineering

A complete hands-on ML preprocessing pipeline using the **Wine Quality dataset** from UCI / Kaggle.  
Covers everything from raw data cleaning to feature engineering and train/test splitting.

---

## 📁 Project Structure

```
wine-quality-preprocessing/
│
├── data/
│   ├── winequality-red.csv        # Raw red wine dataset
│   └── winequality-white.csv      # Raw white wine dataset
│
├── notebooks/
│   └── wine_preprocessing.ipynb   # Main Jupyter notebook
│
├── outputs/
│   ├── wine_processed.csv         # Final cleaned dataset
│   └── plots/                     # Saved figures
│       ├── outliers_boxplot.png
│       ├── correlation_heatmap.png
│       ├── feature_importance.png
│       └── alcohol_bins.png
│
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

**Wine Quality Dataset** — UCI Machine Learning Repository

| Property | Details |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/wine+quality) / [Kaggle](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009) |
| Rows | 1,599 (red) + 4,898 (white) |
| Features | 11 physicochemical inputs + 1 quality score |
| Target | `quality` (score 0–10) |
| Task | Classification or Regression |

### Features

| Feature | Description |
|---|---|
| `fixed acidity` | Tartaric acid concentration |
| `volatile acidity` | Acetic acid — high = vinegar taste |
| `citric acid` | Freshness and flavor |
| `residual sugar` | Sugar remaining after fermentation |
| `chlorides` | Salt content |
| `free sulfur dioxide` | Prevents microbial growth |
| `total sulfur dioxide` | Free + bound SO₂ |
| `density` | Depends on alcohol and sugar |
| `pH` | Acidity level (0–14) |
| `sulphates` | Wine preservative |
| `alcohol` | Alcohol percentage |
| `quality` | ⭐ Target variable (score 0–10) |

---

## ⚙️ Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/wine-quality-preprocessing.git
cd wine-quality-preprocessing

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter
jupyter notebook notebooks/wine_preprocessing.ipynb
```

### `requirements.txt`

```
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
jupyter
```

---

## 🧹 PART 1 — Preprocessing

### Step 0 · Load Data

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

df = pd.read_csv("data/winequality-red.csv", sep=";")
print("Shape:", df.shape)
print(df.head())
```

---

### Step 1 · Check & Handle Missing Data

```python
# --- Check ---
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print(pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct}))

# --- Handle: Fill with median (robust to outliers) ---
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].median(), inplace=True)

print("Missing values after handling:", df.isnull().sum().sum())
```

> 💡 The Wine Quality dataset has no missing values by default — but this step is essential practice for real-world data.

---

### Step 2 · Check & Handle Duplicates

```python
# --- Check ---
print("Duplicate rows found:", df.duplicated().sum())

# --- Remove ---
df = df.drop_duplicates().reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)
```

> ⚠️ The Wine Quality dataset contains **240 duplicate rows** — always check!

---

### Step 3 · Detect & Treat Outliers

```python
# --- Detection using IQR ---
def flag_outliers(df, cols):
    report = {}
    for col in cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        report[col] = {'Lower Bound': round(lower, 3), 'Upper Bound': round(upper, 3),
                       'Outlier Count': n, 'Outlier %': round(n / len(df) * 100, 2)}
    return pd.DataFrame(report).T

num_cols = df.select_dtypes(include=np.number).columns.drop('quality')
print(flag_outliers(df, num_cols))

# --- Visualize ---
df[num_cols].plot(kind='box', subplots=True, layout=(3, 4),
                  figsize=(16, 10), title='Boxplots — Outlier Detection')
plt.tight_layout()
plt.savefig("outputs/plots/outliers_boxplot.png")
plt.show()

# --- Treatment: Capping (Winsorization) ---
def cap_outliers(df, cols):
    df_c = df.copy()
    for col in cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df_c[col] = df_c[col].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)
    return df_c

df = cap_outliers(df, num_cols)
print("Outliers capped.")
```

| Strategy | Best For |
|---|---|
| **Cap / Winsorize** | Keep all rows, reduce extreme influence |
| **Remove rows** | Clear data errors, small % affected |
| **Log transform** | Right-skewed features (e.g., `residual sugar`) |
| **Keep as-is** | Tree-based models are robust to outliers |

---

### Step 4 · Encode Categorical Variables

```python
# Add wine_type if merging red + white datasets
df_red = pd.read_csv("data/winequality-red.csv", sep=";")
df_white = pd.read_csv("data/winequality-white.csv", sep=";")
df_red['wine_type'] = 'red'
df_white['wine_type'] = 'white'
df = pd.concat([df_red, df_white], ignore_index=True)

# --- Label Encoding (binary) ---
le = LabelEncoder()
df['wine_type_encoded'] = le.fit_transform(df['wine_type'])  # red=1, white=0

# --- One-Hot Encoding (multi-class) ---
df = pd.get_dummies(df, columns=['wine_type'], drop_first=True)

print(df[['wine_type_red']].value_counts())
```

---

### Step 5 · Feature Scaling

```python
features = df.select_dtypes(include=np.number).columns.drop('quality')

# --- Standardization: mean=0, std=1 ---
# Best for: SVM, Logistic Regression, PCA, KNN
scaler_std = StandardScaler()
df_standardized = df.copy()
df_standardized[features] = scaler_std.fit_transform(df[features])

# --- Min-Max Normalization: range [0, 1] ---
# Best for: Neural Networks, distance-based models
scaler_mm = MinMaxScaler()
df_normalized = df.copy()
df_normalized[features] = scaler_mm.fit_transform(df[features])

print(df_standardized[features].describe().round(2))
```

| Method | Formula | Output Range | Use When |
|---|---|---|---|
| **Standardization** | `(x − μ) / σ` | (−∞, +∞) | Normal-ish distribution, outliers present |
| **Min-Max** | `(x − min) / (max − min)` | [0, 1] | Bounded range needed (neural networks) |
| **Robust Scaler** | `(x − median) / IQR` | Varies | Heavy outliers present |

---

### Step 6 · Train / Test Split

```python
X = df_standardized.drop(columns=['quality'])
y = (df['quality'] >= 7).astype(int)   # binary: good (1) vs not good (0)

print("Class balance:\n", y.value_counts(normalize=True).round(3))

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # preserve class ratio
)

print(f"\nTrain: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")
```

---

## 🛠️ PART 2 — Feature Engineering

### Step 7 · Create New Features

```python
df_fe = df.copy()

# Freshness: ratio of free to total SO2
df_fe['so2_ratio'] = df_fe['free sulfur dioxide'] / (df_fe['total sulfur dioxide'] + 1e-5)

# Net acidity balance
df_fe['acidity_balance'] = df_fe['fixed acidity'] - df_fe['volatile acidity']

# Alcohol relative to density
df_fe['alcohol_density_ratio'] = df_fe['alcohol'] / df_fe['density']

# Sugar per unit of alcohol
df_fe['sugar_per_alcohol'] = df_fe['residual sugar'] / (df_fe['alcohol'] + 1e-5)

print("New features:", ['so2_ratio', 'acidity_balance', 'alcohol_density_ratio', 'sugar_per_alcohol'])
```

---

### Step 8 · Binning Features

```python
# --- Bin alcohol into named categories ---
df_fe['alcohol_bin'] = pd.cut(
    df_fe['alcohol'],
    bins=[0, 9, 11, 13, 20],
    labels=['Low', 'Medium', 'High', 'Very High']
)

# --- Bin pH into acidity levels ---
df_fe['ph_category'] = pd.cut(
    df_fe['pH'],
    bins=[0, 3.0, 3.3, 3.6, 14],
    labels=['Very Acidic', 'Acidic', 'Moderate', 'Low Acid']
)

# --- Encode binned columns ---
df_fe['alcohol_bin_enc'] = LabelEncoder().fit_transform(df_fe['alcohol_bin'])
df_fe['ph_category_enc'] = LabelEncoder().fit_transform(df_fe['ph_category'])

# Visualize
df_fe['alcohol_bin'].value_counts().plot(kind='bar', color='steelblue', edgecolor='black')
plt.title("Alcohol Content by Bin")
plt.xlabel("Category")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/plots/alcohol_bins.png")
plt.show()
```

---

### Step 9 · Feature Selection

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

X_fs = df_fe.select_dtypes(include=np.number).drop(columns=['quality'])
y_fs = (df_fe['quality'] >= 7).astype(int)

# --- Method A: Correlation with target ---
corr_target = X_fs.corrwith(y_fs.astype(float)).abs().sort_values(ascending=False)
print("Top features by correlation:\n", corr_target.head(8))

# --- Method B: SelectKBest (ANOVA F-test) ---
selector = SelectKBest(score_func=f_classif, k=8)
selector.fit(X_fs, y_fs)
kbest_features = X_fs.columns[selector.get_support()].tolist()
print("\nSelectKBest top features:", kbest_features)

# --- Method C: Random Forest Importance ---
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_fs, y_fs)
importances = pd.Series(rf.feature_importances_, index=X_fs.columns).sort_values(ascending=False)

importances.head(10).plot(kind='barh', color='steelblue', edgecolor='black', figsize=(8, 5))
plt.title("Feature Importances — Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/plots/feature_importance.png")
plt.show()
```

---

### Step 10 · Correlation Heatmap

```python
corr = df_fe.select_dtypes(include=np.number).corr()

plt.figure(figsize=(14, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))   # show lower triangle only
sns.heatmap(
    corr,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5,
    square=True,
    cbar_kws={"shrink": 0.8}
)
plt.title("Correlation Matrix — Wine Features + Engineered Features", fontsize=14)
plt.tight_layout()
plt.savefig("outputs/plots/correlation_heatmap.png")
plt.show()

# Flag highly correlated pairs
threshold = 0.85
high_corr = [
    (corr.columns[i], corr.columns[j], round(corr.iloc[i, j], 3))
    for i in range(len(corr.columns))
    for j in range(i + 1, len(corr.columns))
    if abs(corr.iloc[i, j]) > threshold
]

print(f"Highly correlated pairs (|r| > {threshold}):")
for a, b, r in high_corr:
    print(f"  {a}  ↔  {b}:  r = {r}")
```

---

## 💾 Save Processed Dataset

```python
df_fe.to_csv("outputs/wine_processed.csv", index=False)
print("Saved → outputs/wine_processed.csv")
```

---

## 📋 Full Checklist

| # | Step | Done |
|---|---|---|
| 1 | Load dataset | ☐ |
| 2 | Check & handle missing values | ☐ |
| 3 | Check & remove duplicates | ☐ |
| 4 | Detect & treat outliers (IQR + capping) | ☐ |
| 5 | Encode categorical variables | ☐ |
| 6 | Feature scaling (standardization / normalization) | ☐ |
| 7 | Train / test split (stratified 80/20) | ☐ |
| 8 | Engineer new features | ☐ |
| 9 | Bin continuous features | ☐ |
| 10 | Feature selection (RF + SelectKBest) | ☐ |
| 11 | Correlation heatmap | ☐ |
| 12 | Save processed dataset | ☐ |
| 13 | Push to GitHub | ☐ |

---

## 🚀 GitHub Push

```bash
# First-time setup
git init
git remote add origin https://github.com/your-username/wine-quality-preprocessing.git

# Commit and push
git add .
git commit -m "feat: complete preprocessing and feature engineering pipeline"
git branch -M main
git push -u origin main

# Subsequent updates
git add .
git commit -m "update: add feature importance plots"
git push
```

**Recommended `.gitignore`:**

```
venv/
__pycache__/
*.pyc
.ipynb_checkpoints/
.DS_Store
outputs/wine_processed.csv
```

---

## 📊 Key Findings (Template — Fill After Running)

```
Dataset       : Wine Quality (Red) — 1,599 rows × 12 columns
After Dedup   : 1,359 rows remaining (240 duplicates removed)
Missing Values: 0

Outlier-Heavy Features : chlorides, sulphates, residual sugar → capped
Scaling Applied        : StandardScaler (for ML) / MinMaxScaler (for NNs)
Train / Test Split     : 80% / 20% (stratified)

Top Features (RF Importance):
  1. alcohol
  2. volatile acidity
  3. sulphates
  4. so2_ratio  ← engineered

Engineered Features:
  - so2_ratio              (freshness index)
  - acidity_balance        (fixed − volatile acidity)
  - alcohol_density_ratio
  - sugar_per_alcohol
  - alcohol_bin            (Low / Medium / High / Very High)
  - ph_category            (Very Acidic / Acidic / Moderate / Low Acid)
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-2.x-lightblue?logo=pandas)
![Scikit--learn](https://img.shields.io/badge/Scikit--learn-1.x-orange?logo=scikit-learn)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-teal)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)

---

## 📚 References

- Cortez et al. (2009). *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems.
- [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/datasets/wine+quality)
- [Kaggle Wine Quality](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009)

---

## 📄 License

This project is licensed under the MIT License.
