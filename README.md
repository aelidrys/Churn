# Bank Customer Churn Prediction

<img src="https://www.kaggle.com/code/sriharshaeedala/bank-customer-churn-analysis-prediction" width=1000 />

Predict which bank customers will leave the bank in the next 3 months, using classic machine learning and neural networks (scikit-learn, Keras, TensorFlow, and a from-scratch NumPy implementation).

> Project 01 of the 42 *Intro to Neural Networks* module.

---

## Table of Contents

1. [Overview](#1-overview)
2. [Problem Definition](#2-problem-definition)
3. [Dataset](#3-dataset)
4. [Repository Structure](#4-repository-structure)
5. [Installation](#5-installation)
6. [Methodology](#6-methodology)
7. [Models](#7-models)
8. [Results](#8-results)
9. [How to Reproduce](#9-how-to-reproduce)
10. [Conclusions and Limitations](#10-conclusions-and-limitations)
11. [Author](#11-author)

---

## 1. Overview

A bank loses money when customers leave. If we can spot them early, the bank can try to keep them.

In this project I:

- clean and prepare real bank customer data,
- train several models, from a trivial baseline to neural networks,
- compare them with the same metrics (accuracy and AUC),
- build a small neural network **from scratch with NumPy** to understand how training really works.

**Main result:** (one sentence, e.g. "the best neural network reaches AUC 0.845 on my validation split").

---

## 2. Problem Definition

| | |
|---|---|
| **Task** | Binary classification |
| **Input** | Information about one customer (age, services used, transactions, turnover, ...) |
| **Output** | `TARGET` = 1 if the customer leaves in the next 3 months, 0 otherwise |
| **Main metric** | **AUC** (area under the ROC curve) |
| **Required** | AUC >= 0.8183 with a neural network (bonus: 0.83 and 0.85) |

**Why AUC and not only accuracy?** Only about 8% of customers leave. A model that always answers "stays" is right 92% of the time but is useless. AUC measures how well the model *ranks* leavers above stayers, so it is not fooled by the imbalance. Accuracy is still reported for completeness.

---

## 3. Dataset

Data from a Russian bank, in two files placed in `data/`:

| File | Rows | Columns | Labels |
|---|---|---|---|
| `bank_data_train.csv` | 355,190 | 116 | yes |
| `bank_data_test.csv` | 88,798 | 116 | no (`TARGET` is empty) |

- **Class balance (train):** 326,265 stay (0) / 28,925 leave (1), about 8.1% positives.
- **Feature types:** mostly numeric (financial information, fractions of spending by category, turnover dynamics) plus some categorical columns.
- **Missing values:** many columns have them.

The test file has no labels, so I keep **20% of the training data** as a validation set (stratified) to measure my models.

---

## 4. Repository Structure

TODO: adjust names to match your repo.

```
.
├── README.md
├── churn.ipynb            # all the work: preprocessing, models, results table
├── requirements.txt       # Python dependencies
├── data/
│   ├── bank_data_train.csv
│   └── bank_data_test.csv
└── submitiong.csv        # final file with ID and TARGET
```

---

## 5. Installation

Python 3 is required.

```bash
git clone <your-repo-url>
cd churn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unzip data.zip
```

Main libraries: `numpy`, `pandas`, `scikit-learn`, `tensorflow` (Keras), `matplotlib`, `seaborn`.

Put the two CSV files in the `data/` folder, then start Jupyter and open `churn.ipynb`.

---

## 6. Methodology

### 6.1 Split

Stratified 80% / 20% train / validation split, so both parts keep the same ~8% of leavers.

### 6.2 Preprocessing

TODO: check each line against your notebook.

1. **Missing values:** flag columns that had missing values (`<col>_na`), add the fraction of missing values per row, then fill with the median.
2. **Categorical columns:** frequency encoding for all, one-hot encoding for columns with few categories (rare categories grouped together).
3. **Skewed numbers:** `log1p` on non-negative columns.
4. **Scaling:** standardization (fitted on the training part only).
5. **Feature selection:** keep the most useful features, ranked by permutation importance of a gradient boosting model (top 35).

### 6.3 Handling imbalance

Only 8% of customers leave, so the neural networks use a **class weight** (or weighted loss) to give leavers more importance during training.

### 6.4 Regularization

**Dropout** is used in the neural networks to limit overfitting, together with early stopping on a validation split.

---

## 7. Models

Each model is trained on the same split and compared with the same metrics.

| # | Model | Library | Idea |
|---|---|---|---|
| 1 | Baseline | scikit-learn | Always predict the most frequent class |
| 2 | Random Forest | scikit-learn | Many decision trees, hyperparameters chosen with grid search |
| 3 | MLPClassifier | scikit-learn | Simple multilayer perceptron, grid search |
| 4 | Keras MLP | TensorFlow / Keras | Dense layers + dropout + early stopping |
| 5 | TensorFlow MLP | TensorFlow (low level) | Same idea, written with a custom class and training loop |
| 6 | NumPy MLP | NumPy only | Forward pass, backpropagation and optimizer written by hand (OOP) |

### Final architecture


- Input: 35 features
- Hidden layers: 128 -> 64, `tanh`
- Dropout: 0.3
- Output: 1 neuron, `sigmoid`
- Loss: binary cross-entropy (weighted)
- Optimizer: Adam, learning-rate decay, early stopping

---

## 8. Results

Scores are measured on the 20% validation split.

| Library | Model | Main hyperparameters | Accuracy | AUC |
|---|---|---|---|---|
| scikit-learn | Baseline (most frequent) | - | ~0.919 | 0.500 |
| scikit-learn | Random Forest | `class_weight=balanced`, `max_depth=25`, `min_samples_split=200`, `n_estimators=300`, `random_state=42` | 0.852 | 0.843 |
| scikit-learn | MLPClassifier | `h_layers=(64, 32)`, `activation=tanh`, `alpha=0.001`, `lr_init=0.001`, `lr=adaptive`, `max_iter=200`, `batch_size=512`, `solver=adam` | 0.869 | 0.838 |
| TensorFlow | Keras | `units=(128, 64)`, `activation=tanh`, `optimizer='adam'`, `epochs=250`, `batch_size=512`, `loss=binary_crossentropy` | 0.869 | 0.845 |
| TensorFlow | Costum Tf Loop | `layers=(128, 64)`, `activation=tanh`, `initial_lr=0.001`, `epochs=250`, `batch_size=512`, `pos_weight=Auto` | 0.860 | 0.843 |
| NumPy | MLP (from scratch) | `h_layers=(64, 32)`, `activation=tanh`, `initial_lr=0.001`, `epochs=250`, `batch_size=512`, `pos_weight=Auto` | 0.919 |  0.840 |


**Submission file:** `submition.csv` has two columns, `ID` and `TARGET`, in the same order as the test file. `TARGET` is the predicted probability of leaving, produced by TODO (model name).

**Requirement check:**

| Goal | Target AUC | Reached |
|---|---|---|
| Mandatory | 0.8183 | Yes |
| Bonus 1 | 0.83 | Yes |
| Bonus 2 | 0.85 | No |

The real test AUC is computed by the 42 checker, because the test file has no labels. The numbers above are on my validation split.

---

## 9. How to Reproduce

1. Install the dependencies (section 5).
2. Place the data in `data/`.
3. Open `churn.ipynb` and run **Restart & Run All**.
4. The last cells print the results table and write `submition.csv`.

Seeds are fixed (`random_state=42`) so results should be close from one run to the next. Small differences can still appear with neural networks.

---

## 10. Conclusions and Limitations

**What I learned**

- With 8% positives, accuracy is misleading: AUC is the metric to watch.
- Good preprocessing (log transform, scaling, missing-value flags) matters as much as the model.
- Writing backpropagation by hand in NumPy made the Keras and TensorFlow code much easier to understand.

**Limitations**

- The score is measured on my own validation split, not on the real test labels.
- TODO: anything that is not perfect (e.g. NumPy model is smaller than the Keras one, no cross-validation).

**Ideas to improve**

- Try gradient boosting as a stronger reference.
- Tune the number of selected features and the network size.
- Train the final model on train + validation.
- Average several seeds.

---

*Dataset provided by the 42 curriculum (Russian bank churn data). Used for educational purposes.*
