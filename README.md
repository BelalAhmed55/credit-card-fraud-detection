# Credit Card Fraud Detection: lowest money lost, with a limited review team

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BelalAhmed55/credit-card-fraud-detection/blob/main/notebooks/fraud_detection_cost_and_capacity.ipynb)

**The problem.** Only 0.17% of card transactions are fraud, so a model that never flags anything is 99.8% "accurate" and useless.
What a bank actually cares about is **how much money is lost**, and how much fraud a **small review team** can catch.

## Data
[Kaggle: Credit Card Fraud Detection (mlg-ulb/creditcardfraud)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
284,807 transactions by European cardholders over two days in September 2013, 492 of them fraud.
Columns: `Time`, `Amount`, `Class` and `V1`-`V28` (anonymised PCA components; the original features are confidential).
The notebook downloads the data itself. No data is stored in this repo.

## My angle
Most projects on this dataset tune for F1. I tune for **money**, and for a team that has limited time:

1. **Money lost.** Each alert threshold is scored by
   `total loss = Amount of the fraud we miss + 5 x number of alerts` (5 = assumed cost of reviewing one alert).
   I pick the rule with the lowest total loss on a validation set, not the best F1.
2. **Review capacity.** If the team can check only the top K transactions (K = 25 ... 1000), how much fraud and how much
   fraud money do they catch, and does it matter how the list is sorted?

## Approach
- Checked the file against its description (rows, columns, 492 frauds, 48 hours). Dropped 1,081 exact duplicate rows.
- Features: `V1`-`V28`, `log(1 + Amount)`, and hour of day as sin/cos. Raw `Time` dropped.
- Stratified split 60/20/20 (train/validation/test), `random_state=42`. The test set was used only at the end.
- "Never fraud" baseline, then Logistic Regression and Random Forest, each plain, with class weights, and with SMOTE.
  Scaling and SMOTE sit inside an `imblearn` Pipeline, so they only ever see training data.
- Compared on validation: PR-AUC, precision, recall, F1, confusion counts and total loss. Picked the model with the lowest
  validation loss (Random Forest + SMOTE), then compared three decision rules:
  best-F1 threshold, lowest-loss threshold, and an **expected-loss rule**: alert when `risk score x Amount >= T`.

![Precision-recall curves on validation](reports/figures/pr_curves_validation.png)

Random Forest ranks fraud better than Logistic Regression (PR-AUC about 0.78-0.80 vs 0.69-0.70 on validation).
SMOTE and class weights barely change the ranking; they mostly shift where the scores fall.

## Results (test set: 56,746 transactions, 95 frauds, 12,973 money units of fraud)

| Model and rule (tuned on validation) | Precision | Recall | F1 | Alerts | Fraud money missed | Total loss | Saved vs no model |
|---|---|---|---|---|---|---|---|
| No model | - | 0% | - | 0 | 12,973 | 12,973 | 0% |
| Random Forest + SMOTE, best-F1 threshold | 0.96 | 0.78 | **0.86** | 77 | 4,824 | 5,209 | 59.8% |
| Random Forest + SMOTE, lowest-loss threshold | 0.97 | 0.73 | 0.83 | 71 | 5,197 | 5,552 | 57.2% |
| Random Forest + SMOTE, expected-loss rule | 0.12 | 0.39 | 0.18 | 315 | 1,427 | **3,002** | **76.9%** |
| Logistic Regression (weighted), best-F1 threshold | 0.89 | 0.75 | 0.81 | 80 | 3,030 | 3,430 | 73.6% |

PR-AUC on test: Random Forest + SMOTE 0.859, Logistic Regression (weighted) 0.730.

![Confusion matrices on the test set](reports/figures/confusion_matrices_test.png)

**What this says.**
- The **expected-loss rule cuts total loss by 42%** compared with the best-F1 threshold (3,002 vs 5,209), even though its
  F1 is far worse. It catches fewer frauds, but the *expensive* ones.
- Moving a single risk threshold barely changes money lost: the frauds the model is most sure about are mostly small.
  The threshold picked for lowest loss on validation did *worse* than the best-F1 one on test, which is noise from only
  94 validation frauds.
- A higher PR-AUC did not mean less money lost: Logistic Regression ranks fraud worse but misses less fraud money than
  the Random Forest at their best-F1 thresholds.

![Total loss by threshold](reports/figures/loss_vs_threshold_validation.png)

**Review team (top K of the test set, Random Forest + SMOTE).**

| Reviews (K) | Sorted by risk score: frauds / fraud money | Sorted by risk x Amount: frauds / fraud money | Largest amount first |
|---|---|---|---|
| 25 | 25 / 7.1% | 14 / 64.7% | 0 / 0% |
| 50 | 48 / 20.9% | 18 / 68.2% | 0 / 0% |
| 100 | 80 / 80.9% | 29 / 82.8% | 0 / 0% |

With only 25 reviews, sorting by risk x Amount catches **65% of fraud money** against 7% for sorting by risk.
Sorting by risk catches more *cases*. Which list is better depends on what the team is measured on.

![Review capacity](reports/figures/review_capacity_test.png)

## Limits
- `V1`-`V28` have no real-world names, so the model cannot explain fraud "reasons" in business terms.
- The review cost of 5 is an assumption, and a caught fraud is assumed fully recovered. The notebook shows the rule at review
  costs of 2, 5, 10 and 20.
- Two days of data and 95 test frauds: results are noisy. The expected-loss rule was added after a first full run, so the
  test set was seen more than once while developing, and the test numbers may be slightly optimistic.
- The `Amount` currency is not stated (most likely euros), so results are in "money units".

## How to run
**Colab (recommended):** click the badge above, then *Runtime > Run all*. No GPU needed; the whole notebook takes a few minutes.

**Locally:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/fraud_detection_cost_and_capacity.ipynb
```
If you already have `creditcard.csv`, set `CREDITCARD_CSV=/path/to/creditcard.csv` to skip the download.

## Repo layout
```
notebooks/fraud_detection_cost_and_capacity.ipynb   the full analysis, with outputs
reports/figures/                                    charts saved by the notebook
reports/metrics.json                                every number in this README, written by the notebook
DOCUMENTATION.md                                    step-by-step walkthrough (Arabic)
```

## Next steps
- Choose the model and the decision rule together, with cross-validation on train + validation, to reduce noise.
- Calibrate the scores (`CalibratedClassifierCV`) so `risk x Amount` is a real expected loss and `T = review cost` can be used directly.
- Train on day 1 and test on day 2 to check the result holds over time.
- Try gradient boosting (e.g. LightGBM) and compare on money lost, not only PR-AUC.
