# SF Crime Classification System 🔍

A machine learning pipeline that classifies San Francisco crime incidents into 39 categories.
Built as a university project — the goal was educational: implement, tune, and compare multiple classical ML models with and without PCA, then actually understand why each one behaves the way it does.

[📦 Dataset — Kaggle SF Crime](https://www.kaggle.com/c/sf-crime)

---

## 📊 Dataset

| Split | Rows |
|-------|------|
| Train | 878,049 |
| Test  | 884,262 |

- **39 crime categories** — severely imbalanced (29,150x ratio between most and least frequent class)
- **Date range:** 2003–2015
- **Most common:** LARCENY/THEFT &nbsp;|&nbsp; **Rarest:** TREA (6 incidents)

---

## ⚙️ Pipeline

**Preprocessing**
- Removed 2,323 duplicate rows
- Extracted temporal features from `Dates`: Year, Month, Day, Hour
- Added cyclic encodings: `Hour_sin/cos`, `Month_sin/cos`
- Binary flags: `Is_night`, `Is_weekend`, `is_intersection`
- Street name extraction + LabelEncoding
- `StandardScaler` on numerical features, `OneHotEncoder` on `DayOfWeek` and `PdDistrict`
- Final feature count: **31 features**

**Dimensionality Reduction**
PCA retaining 95% variance: 31 → 19 components

**Class Imbalance**
Balanced class weights clipped to [1.0, 10.0]. All accuracy numbers below are with balanced weights — this intentionally hurts raw accuracy but gives the model a fair shot at rare classes. Without balancing, the Neural Network reached ~30% accuracy by mostly predicting majority classes.

---

## 🤖 Models & Results

Each model was trained before and after PCA — for educational comparison, not because PCA was expected to help.

| Model | PCA | Val Accuracy | F1 (weighted) |
|-------|-----|-------------|----------------|
| Neural Network | Before PCA | **25.76%** | **0.197** |
| Neural Network | After PCA  | 25.18% | 0.186 |
| SVM (RBF, cuML) | Before PCA | 15.00% | 0.143 |
| SVM (RBF, cuML) | After PCA  | 14.16% | 0.135 |
| Logistic Regression | Before PCA | 6.11% | 0.073 |
| Logistic Regression | After PCA  | 3.84% | 0.048 |
| Decision Tree | Before/After PCA | ~5.09% | 0.005 |

> The ~22–26% ceiling is a dataset constraint, not a modeling failure. With only temporal and spatial features — no text, no description — 39-class discrimination is fundamentally limited.

---

## 🧠 How It Works

**Neural Network** (best performing model, runs fully on GPU via TensorFlow)
```
Dense(512, relu) → BatchNorm → Dropout
Dense(256, relu) → BatchNorm → Dropout
Dense(128, relu) → BatchNorm → Dropout
Dense(64,  relu) → Dropout
Dense(39,  softmax)
```
Optimizer: AdamW | Tuned via Optuna (135 trials)

**SVM** runs on GPU via [cuML](https://github.com/rapidsai/cuml) (RAPIDS). Only the SVM uses cuML — the other models use sklearn to conserve VRAM.

---

## 🔧 Hyperparameter Tuning

All models tuned with Optuna, persisted to SQLite so trials survive crashes and kernel restarts.

| Model | Trials | Best Val Acc |
|-------|--------|-------------|
| Neural Network | 135 | 26.23% |
| Decision Tree | 310+ | 6.92% |
| Logistic Regression | 77 | ~6.1% |
| SVM (cuML, 50K sample) | ~12 | 16.19% |

---

## 💻 The Hardware Problem

This project was built on a laptop with a 6GB VRAM GPU. That sounds fine until you account for:
- 878K rows of raw data
- Full preprocessing pipeline loaded in memory
- Optuna trial history across 4 models
- cuML SVM kernels that need contiguous GPU memory blocks

The NN tuning alone ran for **~3,816 minutes** before hitting an OOM crash.

To work around this, the pipeline was split into two stages:

**Stage 1 (Cells 1–35):** Load data → preprocess → tune → train NN, LR, DT → save everything to disk (models, processed data, trial DBs, label encoder)

**Stage 2 (Cells 39+):** Fresh kernel restart → load only what the SVM needs from disk → run SVM with the full VRAM available

This brought total runtime from days to under 30 minutes per full run, with all prior work recovered from disk.

The SQLite-backed Optuna studies also meant that if a trial crashed mid-run, progress wasn't lost — the next run picks up where it left off.

---

## 🚀 Quick Start

**Requirements**
- Python 3.10+
- CUDA 12.x + cuDNN 9.x (for GPU acceleration)
- cuML / RAPIDS (for SVM on GPU)
- 6GB+ VRAM recommended; 8GB+ for running the full pipeline in one stage

```bash
pip install tensorflow torch scikit-learn optuna cuml-cu12 joblib pandas numpy matplotlib seaborn
```

**Dataset**

Download from [Kaggle SF Crime](https://www.kaggle.com/c/sf-crime) and place `train.csv` and `test.csv` in your working directory. Update the paths in the notebook accordingly.

**Run**

```bash
jupyter notebook All_Tuning_Resumable.ipynb
```

If you're on a low-VRAM machine (≤6GB), run Cells 1–35 first, restart the kernel, then run from Cell 39.

---

## 👥 Team

| Name |
|------|
| Amr Abdelftah Mahmoud Abdelmonem |
| Mustafa Mahmoud Ibrahim Shahata |
| Layla Khaled Mohamed Salama |
| Rahma Mahmoud Mansour |
| Kirlos Hany Magdy |
| Ayatullah Mohamed Abd-ElHamyd Mahmoud |
| Ziad Sherif Mostafa Yassien Halawa |
| Jana Mahmoud Mohamed Elhadidy |
| Ahmed Mohamed Mostafa Yussef |
| Hoor Amir Isa Ali |
