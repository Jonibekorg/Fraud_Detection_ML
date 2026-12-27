# Credit Card Fraud Detection

Unsupervised anomaly detection for card transactions. The model does not learn from fraud labels. It scores how unusual each transaction is, so an analyst can review the riskiest **1%** of the day's traffic.

**Author:** Jonibek Ergashev

**[Live demo: fraud alert desk](https://fraud-alert-desk.vercel.app)** (source in [`web/`](web/)). Choose how many payments the team can check and see how many frauds are caught. It publishes scores and ranks only, no transactions.

## Problem

`train.csv` has no labels (60,001 rows). `val.csv` has 49 frauds out of 10,000 rows (0.49%) and is used only to compare models and set the review threshold. `test.csv` has 30,001 unlabeled rows; every row gets a score.

A model that predicts "not fraud" for everyone is 99.5% accurate and useless. Accuracy is not the metric.

The business output is a ranking, not a card block:

| Metric | What it answers on val.csv | This model |
| --- | --- | ---: |
| PR-AUC | Can the model rank rare frauds above normal rows? | **0.802** |
| ROC-AUC | Does a random fraud score higher than a random normal row? | 0.946 |
| Precision@1% | Of the 100 alerts analysts can read, how many are fraud? | **0.41** (41/100) |
| Recall@1% | Of the 49 frauds, how many fall inside those 100 alerts? | **0.84** (41/49) |

Random scoring has PR-AUC about 0.005. Scoring by amount alone is just as weak (PR-AUC 0.0065), because many frauds are small.

Missing a fraud costs the customer money. A false alarm, if it blocked the card automatically, would hit an honest customer. Here the score only orders the queue. At this threshold the queue is 41 frauds and 59 honest transactions.

## What the shipped model is

**Isolation Forest** on eight PCA features: `V17`, `V14`, `V12`, `V11`, `V10`, `V16`, `V4`, `V3`.

- `RobustScaler` is fit on `train.csv` only, then applied to val and test.
- 66 duplicate train rows are removed. No val or test row is dropped.
- Forest: `n_estimators=200`, `max_samples=256`, `random_state=42`.
- `score_samples()` is higher for normal points, so the submitted score is the negative of that.
- Review threshold on val: score >= **0.605** (the top 100 scores). Confusion matrix: TN 9892, FP 59, FN 8, TP 41.

Those eight features were the ones that separated fraud from normal in EDA (single-feature PR-AUC on `val.csv`). The forest itself is fit on unlabeled train rows only. There is no supervised classifier on `Class`. Using validation labels to choose features can make the validation PR-AUC look optimistic. The test labels are not available to check it.

The full lab, with plots, is in `Fraud_Detection_Notebook_Jonibek.ipynb`. Scores for all 30,001 test rows are in `submission_Jonibek.csv`.

## Why this model won

| Detector | PR-AUC | ROC-AUC | Precision@1% | Recall@1% |
| --- | ---: | ---: | ---: | ---: |
| **Isolation Forest, top 8 V features** | **0.802** | **0.946** | **0.41** | **0.84** |
| Isolation Forest, all features | 0.389 | 0.933 | 0.26 | 0.53 |
| Ensemble (0.85 Iso + 0.15 PCA) | 0.387 | 0.933 | 0.26 | 0.53 |
| PCA reconstruction, k=5 | 0.261 | 0.935 | 0.23 | 0.47 |
| Autoencoder, bottleneck 8 | 0.183 | 0.888 | 0.19 | 0.39 |
| One-Class SVM | 0.135 | 0.913 | 0.21 | 0.43 |
| Max robust z-score | 0.089 | 0.922 | 0.12 | 0.24 |
| LOF, k=100 | 0.059 | 0.832 | 0.09 | 0.18 |
| Higher amount | 0.007 | 0.430 | 0.02 | 0.04 |
| Random score | 0.006 | 0.541 | 0.00 | 0.00 |

Isolation Forest worked best because a fraud is easy to isolate: a random tree cuts it off in few splits. With 33 columns, most of those random splits land on `V` features where fraud looks normal, so the all-feature forest only reaches PR-AUC 0.39. Restricting the splits to the eight separating features lifts PR-AUC to 0.80 and Recall@1% from 0.53 to 0.84.

The other detectors, in one line each:

- **Robust z-score.** How many IQRs a value sits from the training median. Flags a row that is extreme in any one column.
- **PCA reconstruction.** Normal rows live in a small linear subspace. Fraud rows rebuild poorly. Best k was 5, not the 25 components that keep 95% of variance.
- **LOF.** Compares local density with neighbors (`novelty=True`). Weak here, and slow in 33 dimensions.
- **One-Class SVM.** RBF boundary around normal data. Tuned on 10,000 rows because fit time grows fast (about 0.3s, 5s, 27s at 10k, 30k, 60k).
- **Autoencoder.** A 33 to 24 to bottleneck to 24 to 33 network rebuilds the row. Score is reconstruction MSE. Best bottleneck was 8.
- **Ensemble.** Z-scored Isolation Forest, PCA, and autoencoder scores. Did not beat feature-selected Isolation Forest.

Engineered features (`Log_Amount`, `Hour_sin`, `Hour_cos`, `Is_Zero_Amount`, `V_L2_Norm`) moved the all-feature forest from PR-AUC 0.350 to 0.381. They are not in the winning model. Raw `Time` is dropped because it is a two-day clock and would drift.

## Limits

- Eight of the 49 validation frauds sit inside the normal cloud on `V14` and `V17`, so they are missed. See `docs/error_analysis.md`.
- The model only knows today's normal cloud. A new fraud pattern that looks normal gets a low score.
- Extreme but honest transactions take alert slots.
- `V1`–`V28` are anonymized PCA components. The score is not an explanation you can give a customer.
- The top 1% threshold should be rechecked when volume or the fraud rate shifts.
- The score orders an analyst queue. It should not block a card by itself.
