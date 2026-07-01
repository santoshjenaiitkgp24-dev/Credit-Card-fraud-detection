# Credit-Card-fraud-detection
A hybrid machine learning pipeline combining a PyTorch autoencoder for unsupervised feature extraction and an XGBoost classifier for cost-sensitive fraud detection.

> A controlled ablation study testing whether an autoencoder's unsupervised anomaly signal improves gradient-boosted fraud detection over raw transaction features alone — on a real, heavily imbalanced dataset where fraud is 0.17% of all transactions.

---

## Overview

Fraud detection is a textbook extreme-imbalance problem: the event you care about is vanishingly rare, and a model that ignores it entirely can still post near-perfect accuracy. This project does not just train a classifier — it runs a controlled ablation to answer a specific, unresolved design question that comes up in real production fraud systems:

> *Does adding an unsupervised anomaly signal — reconstruction error and latent embeddings from an autoencoder trained only on normal transactions — give a supervised gradient-boosted model anything it does not already get from the raw features?*

Both a baseline model (raw features only) and an augmented model (raw features + autoencoder-derived features) are trained on the same split and evaluated on the same held-out test set, so the comparison isolates the effect of the added signal rather than confounding it with other changes. Whichever arm wins on PR-AUC becomes the final deliverable model — the answer is not assumed in advance.

---

## Dataset

**Source:** [Kaggle — Credit Card Fraud Detection (mlg-ulb)](https://www.kaggle.com/mlg-ulb/creditcardfraud)
Anonymized European cardholder transactions from September 2013.

| Property | Value |
|---|---|
| Total rows | 284,807 |
| Total fraud cases | 492 (0.1727%) |
| Columns | 31 |
| Missing values | 0 |
| Input features | `Time`, `V1`–`V28`, `Amount` (all numeric) |
| Target | `Class` (0 = normal, 1 = fraud) |

> Total row count confirmed arithmetically from the actual run: 227,845 training rows ÷ 0.80 split ratio = 284,806 ≈ 284,807.

**Feature breakdown:**
- `Time` — seconds elapsed since the first transaction in the dataset (not a wall-clock timestamp)
- `V1`–`V28` — 28 PCA-transformed components; the original raw transaction features were never publicly released, only their post-PCA projections. No categorical encoding is needed — all features are numeric.
- `Amount` — raw transaction value, in original currency units
- `Class` — binary target: 0 = normal, 1 = fraud

**Split (confirmed from actual run):**

| Split | Total rows | Fraud cases | Fraud % |
|---|---|---|---|
| Train | 227,845 | 394 | 0.173% |
| Test | 56,962 | 98 | 0.172% |

Stratified splitting preserved the class ratio to 3 decimal places across both sets.

> `creditcard.csv` (~150 MB) is not committed to this repository. Download it directly from the Kaggle link above and place it in the project root before running any script.

---

## Methodology

### 1. Stratified 80/20 train/test split
Split on `Class` so both splits preserve the same ~0.17% fraud ratio. A plain random split risks leaving the test set with too few fraud cases to evaluate meaningfully at this prevalence.

### 2. Scale only `Time` and `Amount`
`V1`–`V28` arrive already PCA-transformed and roughly standardized by construction — re-scaling them would be redundant. `Time` and `Amount` are on raw, very different scales, so a `StandardScaler` is fit on training data only and applied to both splits, avoiding the most common form of leakage in this kind of pipeline.

### 3. Train an autoencoder on normal-class training rows only
A `30 → 16 → 8 → 16 → 30` feedforward network (PyTorch, CUDA) learns to reconstruct normal transactions exclusively — it never sees a fraud example or a test row during training. The logic: a model that has only practiced reconstructing normal behaviour should reconstruct fraud poorly, since fraud does not follow the patterns it learned.

**Confirmed from actual run (227,451 normal training rows):**

| Epoch | Reconstruction MSE |
|---|---|
| 1/30 | 0.6574 |
| 5/30 | 0.3774 |
| 10/30 | 0.3487 |
| 15/30 | 0.3252 |
| 20/30 | 0.3216 |
| 25/30 | 0.3170 |
| **30/30** | **0.2976** |

**Mean reconstruction error (final model):**

| Class | Mean reconstruction error |
|---|---|
| Normal transactions | 0.2963 |
| Fraud transactions | 18.3430 |
| **Gap (fraud ÷ normal)** | **~62×** |

Fraud transactions reconstruct nearly 62 times worse than normal ones — the autoencoder has learned a strong boundary between "normal" and "anomalous" without ever seeing a single fraud label during training. This validates the core premise of the hybrid approach before any supervised model is trained.

This produces two derived signals per transaction:
- **Reconstruction error** — a scalar "weirdness score" (MSE between input and reconstructed output)
- **Latent embedding** — the 8-dimensional bottleneck representation

### 4. Score every row through the trained autoencoder
Train and test rows, normal and fraud alike, are passed through the fitted autoencoder in inference mode only. This is a forward pass through an already-fitted model and introduces no label leakage — the same way applying a fitted scaler to new data does not leak.

### 5. Build two feature sets
- **Baseline** — 30 raw columns (`Time`, `V1`–`V28`, `Amount`)
- **Augmented** — 39 columns: 30 raw + 1 reconstruction error + 8 latent dimensions

Both feature sets are joined by row position from an identical split. Both scripts import `load_and_split()` from the shared `data_utils.py` module — keeping the split logic in one place makes row-position misalignment impossible rather than something you have to remember to keep in sync.

### 6. Train XGBoost twice — one arm per feature set
`scale_pos_weight` is set dynamically to the actual train-set imbalance ratio (~578:1) rather than using synthetic oversampling (SMOTE). This avoids fabricating synthetic points in an already PCA-transformed feature space, where interpolated points can land in regions that do not correspond to any plausible real transaction.

### 7. Evaluate both on the same held-out test set
Select the winner by PR-AUC. Run cost-sensitive threshold analysis and SHAP explainability on the winning model.

**Known rigor limitation, stated plainly:** the F1-optimal and cost-optimal decision thresholds were both selected by evaluating on the test set itself. This is not label leakage into the model, but it is a mild form of tuning a decision rule on the same data used to report final numbers. A stricter pipeline would hold out a third validation split for threshold selection and touch the test set exactly once.

---

## Results

### Ablation: Baseline vs. Augmented

| Metric | Baseline (30 features) | Augmented (39 features) |
|---|---|---|
| **PR-AUC** | 0.8464 | **0.8486** ✓ |
| ROC-AUC | 0.9847 | 0.9782 |
| F1-optimal threshold | 0.9549 | 0.9892 |
| Confusion matrix (TN / FP / FN / TP) | 56,854 / 10 / 18 / 80 | 56,851 / 13 / 20 / 78 |
| Precision @ threshold | 0.889 | 0.857 |
| Recall @ threshold | 0.816 | 0.796 |
| F1 @ threshold | ≈ 0.851 | ≈ 0.825 |

![Ablation PR Curves](outputs/final/ablation_pr_curves.png)

**Why PR-AUC and not accuracy or ROC-AUC:** at 0.17% positive prevalence, a model predicting "not fraud" on every single transaction scores 99.83% accuracy while catching zero fraud. ROC-AUC also tends to look overly optimistic under heavy imbalance because its false-positive-rate denominator (all normal transactions) is so large that even a worse model can still post a high score. PR-AUC, by focusing on precision and recall specifically with respect to the positive class, is the metric that actually reflects separation of the rare class.

**The honest finding:** the augmented model wins on aggregate PR-AUC by 0.0022. At the specific threshold each model would actually operate at in deployment, the baseline is strictly better across every other metric — fewer false positives, fewer false negatives, higher precision, higher recall, higher F1, and higher ROC-AUC. This project reports that as a result worth stating rather than a result to explain away: the autoencoder's anomaly signal is informative (confirmed by the 62× reconstruction gap and SHAP ranking), but the supervised XGBoost model was already capturing much of the same signal indirectly through the raw PCA components — so the marginal aggregate benefit is real but small.

### SHAP Feature Importance (Final augmented model)

![SHAP Summary](outputs/final/shap_summary.png)

| Rank | Feature | Mean \|SHAP\| | Source |
|---|---|---|---|
| 1 | `recon_error` | **1.7866** | Autoencoder (DL) |
| 2 | V14 | 0.9718 | Raw PCA |
| 3 | V4 | 0.8165 | Raw PCA |
| 4 | V12 | 0.3806 | Raw PCA |
| 5 | V26 | 0.3245 | Raw PCA |
| 6 | V10 | 0.3130 | Raw PCA |
| 7 | Time | 0.2724 | Raw |
| 8 | `latent_7` | 0.2527 | Autoencoder (DL) |
| 9 | V18 | 0.2404 | Raw PCA |
| 10 | V3 | 0.2191 | Raw PCA |

The autoencoder's reconstruction error is the single most influential feature at 1.7866 — nearly 2× the next-highest raw feature (V14 at 0.9718). A second autoencoder-derived feature (`latent_7`) also appears in the top 10. Two of the top 10 features by importance were generated entirely from unsupervised learning — the model is leaning heavily on the DL-derived signal even though the net PR-AUC gain it produces is small.

### Cost-Sensitive Threshold Analysis

![Cost-Sensitive Threshold](outputs/final/cost_sensitive_threshold.png)

Using illustrative costs of **$500 per missed fraud** and **$5 per false alarm**, the cost-optimal threshold for the final (augmented) model is **0.300**, with an estimated total assumed cost of **$5,985** — compared to the F1-optimal threshold of 0.9892, which would incur a substantially higher cost by prioritising precision over recall in a regime where missed fraud is far more expensive than a false alarm. The gap between these two thresholds illustrates that "best model" is a business decision, not just a leaderboard metric.

---

## Project Structure

```
fraud-detection/
├── data_utils.py               # shared stratified split + StandardScaler logic
│                               # imported by both autoencoder and train scripts;
│                               # keeps row ordering identical across both runs
│
├── 01_eda.py                   # exploratory data analysis
├── autoencoder_features.py     # trains autoencoder on normal-class rows only;
│                               # saves reconstruction error + latent embeddings
├── train_evaluate.py           # ablation (baseline vs augmented XGBoost),
│                               # cost-sensitive threshold, SHAP explainability
│
├── outputs/
│   ├── eda/
│   │   ├── class_imbalance.png
│   │   ├── amount_distribution.png
│   │   ├── time_distribution.png
│   │   └── top_separating_features.png
│   │
│   ├── dl_features/
│   │   ├── autoencoder.pt          # saved model weights
│   │   ├── train_recon_error.npy
│   │   ├── train_latent.npy
│   │   ├── test_recon_error.npy
│   │   └── test_latent.npy
│   │
│   └── final/
│       ├── final_model.joblib      # winning XGBoost model
│       ├── final_summary.json      # all metrics in one place
│       ├── ablation_pr_curves.png
│       ├── cost_sensitive_threshold.png
│       └── shap_summary.png
│
├── .gitignore
└── README.md
```

> `creditcard.csv` is excluded via `.gitignore` — it is ~150 MB and exceeds GitHub's file size limit.

---

## How to Run

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost torch shap matplotlib seaborn joblib
```

> GPU is supported automatically — `autoencoder_features.py` checks `torch.cuda.is_available()` and uses CUDA if found. Full pipeline runs in ~15 seconds on GPU across all 284,807 transactions.

### 2. Download the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the project root.

### 3. Run in order

```bash
# Optional but recommended — no dependencies, run any time
python 01_eda.py --data creditcard.csv --outdir outputs/eda

# Step 1: train autoencoder + extract DL features (must run before train_evaluate.py)
python autoencoder_features.py --data creditcard.csv --outdir outputs/dl_features --epochs 30 --latent_dim 8

# Step 2: ablation, evaluation, SHAP (depends on outputs/dl_features/)
python train_evaluate.py --data creditcard.csv --dl_features outputs/dl_features --outdir outputs/final
```

> `data_utils.py` is never run directly — it is a shared module imported by `autoencoder_features.py` and `train_evaluate.py`. It just needs to sit in the same folder as the other scripts.

**Important:** `autoencoder_features.py` must complete before `train_evaluate.py` is run. The second script loads the `.npy` files the first one saves — running them out of order will produce a `FileNotFoundError`.

---

## Tech Stack

| Library | Role |
|---|---|
| PyTorch (CUDA) | Autoencoder training and inference |
| XGBoost | Gradient-boosted classifier (both ablation arms) |
| scikit-learn | `StandardScaler`, stratified `train_test_split`, `precision_recall_curve`, `confusion_matrix` |
| SHAP | `TreeExplainer` — feature importance on the winning model |
| pandas / numpy | Data handling throughout |
| matplotlib / seaborn | All visualizations |
| joblib | Final model serialization |

---

## Limitations & Future Work

- **Static snapshot, no drift handling.** The data is a 2-day snapshot from 2013. Fraud patterns drift continuously as fraudsters adapt; a real system needs ongoing retraining (commonly daily to weekly in production) and a mechanism for detecting when performance has degraded. Neither exists here.

- **No identity-level or behavioural signal.** Features are PCA-anonymized with no merchant, device, location, or cardholder-identity information. Production fraud systems typically rely heavily on transaction velocity per card, geolocation jumps, device fingerprinting, and merchant risk category — none of which exist in this dataset.

- **Threshold selection used the test set.** Both decision thresholds were chosen by evaluating on the test set rather than a separate validation split — a mild form of tuning-on-the-evaluation-data that a production pipeline should remove.

- **No per-transaction latency measurement.** Only total pipeline runtime (~15 seconds on GPU) is known. An actual measured per-transaction inference latency would be needed to make a defensible real-time deployment claim.

- **Labeling latency is a structural problem.** Confirmed fraud labels (via chargebacks) typically arrive days or weeks after a transaction, which constrains how quickly any model could be retrained on fresh ground truth in production.

- **Natural next steps:**
  - **Isolation Forest / LOF** as a lighter-weight, training-free alternative for generating the anomaly signal
  - **Variational Autoencoder (VAE)** — produces a probabilistic reconstruction likelihood rather than a deterministic MSE, which can give a better-calibrated anomaly score at the cost of more tuning complexity
  - **Sequence modelling per cardholder** — real fraud often shows up as a pattern across a cardholder's history (velocity spikes, geographic jumps) rather than in a single isolated transaction. Requires a richer dataset with persistent cardholder identifiers, which this one does not have.

---

*This README documents an offline methodological study comparing supervised and hybrid supervised/unsupervised approaches to fraud detection. It is not a description of a deployed production system.*
