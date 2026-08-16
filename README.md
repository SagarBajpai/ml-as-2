# Dry Bean Variety Classification

A complete end-to-end machine learning project for **BITS Pilani M.Tech
(AIML/DSE) - Machine Learning, Assignment 2**. It trains six classification
models on the UCI Dry Bean dataset, evaluates them with six metrics, and serves
an interactive Streamlit web app for evaluation on uploaded test data.

---

## a. Problem Statement

Given 16 morphological measurements extracted from high-resolution images of
dry bean grains (area, perimeter, axis lengths, eccentricity, extent, solidity,
roundness, compactness and four shape factors), the task is to **classify each
grain into one of seven registered Turkish bean varieties**: `SEKER`,
`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ` and `SIRA`.

This is a **supervised, multiclass classification** problem. The project
implements six classifiers, evaluates them against a held-out test split using
Accuracy, AUC, Precision, Recall, F1 and MCC, and exposes the results through a
deployed Streamlit application.

## b. Dataset Description

| Attribute            | Value                                                        |
| -------------------- | ------------------------------------------------------------ |
| **Dataset**          | Dry Bean Dataset                                             |
| **Source**           | UCI Machine Learning Repository                              |
| **URL**              | https://archive.ics.uci.edu/dataset/602/dry+bean+dataset     |
| **Instances**        | 13,611 grains (13,543 after dropping 68 exact duplicates)    |
| **Features**         | 16 (all numeric / continuous)                                |
| **Target**           | `Class` - bean variety (7 classes)                           |
| **Missing values**   | 0                                                             |
| **Reference**        | Koklu, M. & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. *Computers and Electronics in Agriculture*, 174, 105507. |

**Class distribution (after duplicate removal):**

| Class     | Count |
| --------- | ----- |
| DERMASON  | 3,546 |
| SIRA      | 2,636 |
| SEKER     | 2,027 |
| HOROZ     | 1,928 |
| CALI      | 1,630 |
| BARBUNYA  | 1,322 |
| BOMBAY    | 522   |

![Class distribution](results/class_distribution.png)

**Preprocessing performed**
- Loaded the original `.xlsx` workbook from UCI.
- Dropped 68 exact duplicate rows.
- Verified zero missing values and all-numeric features.
- Stratified 70/30 train/test split (preserves class balance in both splits).
- Feature scaling (`StandardScaler`) applied **only** where the model needs it
  (Logistic Regression, kNN, SVM) so distance- and gradient-based models are not
  dominated by high-magnitude features.

No data leakage: the test split is never used for training or hyperparameter
selection.

## c. GitHub Repository Link

**TODO - paste your repository URL here after pushing**, for example:

```
https://github.com/<your-username>/dry-bean-classifier
```

The repository contains the complete source code, `requirements.txt`, this
README, the trained models, the training notebook and `test_data.csv`.

## d. Models Used

Six models were implemented on the same dataset (the five models listed in the
assignment plus SVM as the sixth, to satisfy the assignment's "all the 6 ML
models" statement):

1. **Logistic Regression** - linear model, `lbfgs` solver, multinomial for the
   7 classes, features scaled.
2. **Decision Tree Classifier** - single CART tree, depth/leaf pruning to
   control overfitting.
3. **K-Nearest Neighbors (kNN)** - features scaled, `n_neighbors` and
   `weights` tuned.
4. **Naive Bayes (Gaussian)** - chosen because every feature is continuous;
   assumes per-class Gaussian feature distributions.
5. **Random Forest (Ensemble)** - bagging of 100-300 trees, tuned max depth.
6. **Support Vector Machine (SVM, RBF kernel)** - features scaled, `C` and
   `gamma` tuned.

### Hyperparameters (chosen by 3-fold cross-validation on the training split)

| Model                | Best hyperparameters                      |
| -------------------- | ----------------------------------------- |
| Logistic Regression  | `C=100`                                   |
| Decision Tree        | `max_depth=10`, `min_samples_split=5`     |
| kNN                  | `n_neighbors=15`, `weights=distance`      |
| Naive Bayes          | none (no tunable parameters)              |
| Random Forest        | `n_estimators=200`, `max_depth=20`        |
| SVM (RBF)            | `C=10`, `gamma=0.1`                       |

A small grid was used per model (a few candidates per parameter) rather than an
exhaustive search, to keep the project simple while still choosing sensible,
reproducible settings.

## Evaluation Metrics

| Metric      | Definition used here                                                                     |
| ----------- | ---------------------------------------------------------------------------------------- |
| **Accuracy**| Fraction of correctly classified samples.                                                 |
| **AUC**     | Area under the ROC curve; **one-vs-rest with macro averaging** for the 7 classes.         |
| **Precision** | Of the samples predicted as class X, how many are actually X (**macro average**).       |
| **Recall**  | Of all actual class X samples, how many were found (**macro average**).                   |
| **F1**      | Harmonic mean of precision and recall (**macro average**).                                |
| **MCC**     | Matthews correlation coefficient; a balanced measure that works well for imbalanced multiclass data. |

Because the target has 7 classes, precision / recall / F1 use macro averaging
and AUC uses the OvR decomposition. Every number below was produced by actually
running the pipeline on the held-out test split (`test_data.csv`, 4,063 rows).

## Model Comparison (actual test results)

| ML Model Name          | Accuracy | AUC    | Precision | Recall | F1     | MCC    |
| ---------------------- | -------- | ------ | --------- | ------ | ------ | ------ |
| Logistic Regression    | 0.9220   | 0.9946 | 0.9345    | 0.9328 | 0.9335 | 0.9057 |
| Decision Tree          | 0.9020   | 0.9712 | 0.9176    | 0.9164 | 0.9169 | 0.8815 |
| kNN                    | 0.9188   | 0.9905 | 0.9330    | 0.9306 | 0.9316 | 0.9018 |
| Naive Bayes (Gaussian) | 0.7640   | 0.9670 | 0.7752    | 0.7701 | 0.7677 | 0.7157 |
| Random Forest (Ensemble)| 0.9195  | 0.9931 | 0.9327    | 0.9312 | 0.9319 | 0.9026 |
| SVM (RBF)              | **0.9257** | 0.9934 | **0.9373** | **0.9358** | **0.9365** | **0.9101** |

![Model comparison](results/model_comparison.png)

## Observations

| ML Model Name           | Observation about model performance                                                                                                                                                                                                  |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic Regression     | Best AUC of all models (0.9946) and second-best accuracy (0.9220). A linear model performing this well shows the classes are largely separable in the 16-D feature space. Slightly behind SVM on the other five metrics.                |
| Decision Tree           | Lowest accuracy among the non-Naive-Bayes models (0.9020, MCC 0.8815). A single tree is high-variance and, even after pruning to `max_depth=10`, cannot capture all class boundaries as well as ensembles or kernels. Most interpretable. |
| kNN                    | Solid all-rounder (accuracy 0.9188, F1 0.9316). Sensitive to scaling, which is why `StandardScaler` is applied. Larger neighborhoods (`n_neighbors=15`, `weights=distance`) give a smoother, more stable boundary.                       |
| Naive Bayes (Gaussian)  | Clearly the weakest (accuracy 0.7640, MCC 0.7157). Its independence and normality assumptions are violated by the strongly correlated, skewed morphological features, so the probability estimates are poorer.                           |
| Random Forest (Ensemble) | Strong performer (accuracy 0.9195, AUC 0.9931). Averaging 200 trees fixes the single-tree variance problem and gives near-best AUC; a small accuracy gap to SVM/LR remains.                                                            |
| SVM (RBF)               | **Overall winner** - highest accuracy (0.9257), precision (0.9373), recall (0.9358), F1 (0.9365) and MCC (0.9101), with the second-best AUC (0.9934). The RBF kernel captures non-linear boundaries between the 7 varieties.            |

## Overall Winner

**SVM (RBF)** is the overall winner on this dataset. It achieves the highest
score on five of the six metrics and the second-highest AUC, trailing Logistic
Regression by only 0.0012 on AUC (0.9934 vs 0.9946) - a difference that is
practically negligible. On every other metric SVM is ahead, and its MCC lead
(0.9101 vs 0.9057) shows the most balanced performance across all seven classes.
The RBF kernel's ability to model curved decision boundaries is the key reason
it edges out the linear logistic regression and the tree-based models.

Trade-off note: if only AUC mattered, Logistic Regression would win; if
interpretability mattered most, the Decision Tree would be preferred. But for
overall predictive quality across all six metrics, SVM (RBF) is the most
defensible winner.

## Streamlit Application

The app (`app.py`) loads the pre-trained model pipelines and lets a user either
use the bundled test split or upload their own CSV, then evaluate any of the
six models. Features:

- **Dataset upload (CSV)** with schema validation and friendly error messages
  (missing columns, non-numeric values, missing target).
- **Model selection dropdown** for all six models.
- **Evaluation metrics** - Accuracy, AUC, Precision, Recall, F1 and MCC.
- **Confusion matrix** (matplotlib/seaborn heatmap) and **classification
  report**.
- Per-class precision / recall / F1 table and predicted-variety notes.
- **Model comparison** section showing the training-run results table and a
  bar chart.

### Run the app locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
dry-bean-classifier/
├── app.py                     # Streamlit web application
├── requirements.txt           # dependencies
├── README.md                  # this file
├── test_data.csv              # held-out test split (4,063 rows)
├── .gitignore
├── data/
│   └── DryBeanDataset/        # raw UCI source (.xlsx / .txt / .arff)
├── models/                    # saved, fitted pipelines (joblib)
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── naive_bayes.joblib
│   ├── random_forest.joblib
│   └── svm.joblib
├── notebooks/
│   └── Dry_Bean_Training.ipynb  # full training walkthrough (EDA + training)
├── src/
│   ├── config.py              # shared paths, columns, constants
│   ├── preprocessing.py       # load / clean / validate / split
│   ├── evaluate.py            # the six metrics
│   ├── train.py               # training pipeline (python -m src.train)
│   └── plots.py               # README figures
└── results/
    ├── metrics_summary.csv    # comparison table used by the app
    ├── best_params.json
    ├── class_distribution.png
    ├── model_comparison.png
    └── confusion_matrix_winner.png
```

## How to Reproduce the Experiments

```bash
# 1. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Train every model, evaluate, and save artefacts
python -m src.train

# 3. (Optional) regenerate the README figures
python -m src.plots

# 4. Launch the app
streamlit run app.py
```

The notebook `notebooks/Dry_Bean_Training.ipynb` walks through the same steps
(EDA -> split -> training -> evaluation) interactively.

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. Go to https://streamlit.io/cloud and sign in with your GitHub account.
3. Click **New app** → select your repository → branch `main` → main file
   `app.py`.
4. Click **Deploy**.
5. The app URL is generated automatically, e.g.
   `https://<app-name>.streamlit.app` (**TODO - paste your deployed URL here**).

The app requires no secrets and loads pre-trained models, so it runs within the
free tier limits.

## Test Data

`test_data.csv` is the actual held-out test split (30%, 4,063 rows) from the
UCI dataset, saved by the training pipeline. It contains all 16 features plus
the ground-truth `Class` column, so the app can compute every metric and draw
the confusion matrix. The file is small (≈1 MB) for Streamlit free-tier
compatibility.

## Conclusion

The project implements a complete classification workflow on the UCI Dry Bean
dataset: data cleaning, stratified splitting, six models with tuned
hyperparameters, evaluation on a held-out test set using all six requested
metrics, persistence of the fitted pipelines, and an interactive Streamlit app.
SVM (RBF) is the overall winner with 92.6% accuracy and an MCC of 0.91, closely
followed by Logistic Regression (best AUC) and Random Forest. The deployment
makes the trained models available to anyone with a CSV upload.
