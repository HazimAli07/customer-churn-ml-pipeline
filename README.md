# Customer Churn Machine-Learning Pipeline

[![Tests](https://github.com/HazimAli07/customer-churn-ml-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/HazimAli07/customer-churn-ml-pipeline/actions/workflows/tests.yml)

[Open Retention Desk](https://hazimali07.github.io/customer-churn-ml-pipeline/) to compare retail outreach policies on a chronological holdout from real transaction records.

## Real-data study: retail inactivity

The UCI **Online Retail II** release contains **1,067,371 line items** from a UK online retailer across December 2009 to December 2011. The pipeline reconciled 779,423 qualifying purchase lines after excluding 243,007 missing-customer rows, 18,815 other non-qualifying rows and 26,126 exact duplicates among the remaining rows.

At each cutoff, eligible customers had purchased in the prior 90 days. The label indicates no qualifying order in the following 60 days. The model uses recency, invoice frequency, purchase value, product variety, observed tenure and purchase days from before the cutoff. The baseline ranks by days since the last order.

| October 2011 holdout | Purchase-history model | Recency ranking |
| --- | ---: | ---: |
| Average precision | 55.4% | 47.1% |
| ROC AUC | 0.681 | 0.558 |
| Inactive among the 216 selected at the 10% outreach scenario | 126 | 119 |
| Selected customers who purchased again | 90 | 97 |

The test cohort contained 2,151 eligible customers, of whom 880 made no qualifying purchase in 60 days. The same shopper can appear across cohorts. Inactivity applies only to the 60-day horizon, and the simulation does not estimate outreach effectiveness. [Evaluation evidence](docs/retail.json)

```bash
python -m pip install -r requirements-retail.txt
curl --fail --location 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip' -o online-retail-ii.zip
python -m src.retail_retention online-retail-ii.zip
```

Source: Chen, D. (2012). *Online Retail II*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5CG6D) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Original telecom benchmark

The rest of this README covers the existing IBM Telco sample. The original scikit-learn pipeline handles mixed numeric and categorical data and keeps preprocessing within the training fold.

## Business Goal

Customer retention teams cannot contact every subscriber. A churn-risk model
can help prioritize customers for proactive service, support, or retention
offers. Because failing to identify a true churner can be expensive, this
project deliberately gives **recall** more importance than raw accuracy.

## Tools

Python · pandas · NumPy · scikit-learn · matplotlib · pytest · GitHub Actions

## Verified Results

The final model was evaluated on a stratified 20% holdout set containing 1,409
customers.

| Metric | Result |
| --- | ---: |
| ROC-AUC | **0.841** |
| Recall | **0.783** |
| Precision | 0.504 |
| F1 score | 0.614 |
| Accuracy | 0.738 |
| 5-fold cross-validated ROC-AUC | **0.846 ± 0.012** |

At the default decision threshold, the model identified **293 of 374** actual
churners in the test set. Class weighting improves churn detection, with the
trade-off of sending some retention offers to customers who would have stayed.

![Confusion matrix](reports/figures/confusion_matrix.png)

## What the threshold means for a retention team

At the default threshold, **581 of 1,409** held-out customers would enter the review queue. The model flagged **293** actual churners and **288** customers who stayed. It missed **81** churners.

That is a workload estimate under the model’s default rule. A business would also need the cost per contact and the effectiveness of a retention offer before selecting an operating threshold.

## Model Workflow

1. Load and validate the IBM Telco Customer Churn data.
2. Convert blank `TotalCharges` values into missing numeric values.
3. Split the data before learning any preprocessing values.
4. Median-impute and standardize numeric features.
5. Most-frequent-impute and one-hot encode categorical features.
6. Train a class-balanced logistic-regression classifier.
7. Evaluate on a held-out test set and with five-fold cross-validation.

All learned transformations and the classifier are contained in one
`Pipeline`, so the same preprocessing is applied during training and
prediction. Unseen categories are safely ignored rather than causing an error.

## Analysis Highlights

The dataset is imbalanced: about 26.5% of customers churned.

![Churn distribution](reports/figures/churn_distribution.png)

The model separates churners from non-churners substantially better than a
random classifier.

![ROC curve](reports/figures/roc_curve.png)

The strongest model signals include contract type, internet service, tenure,
and customer charges. Coefficients describe associations in this model; they
do not prove that a feature causes churn.

![Strongest coefficients](reports/figures/top_coefficients.png)

## Repository Structure

```text
customer-churn-ml-pipeline/
├── .github/workflows/tests.yml
├── data/
│   ├── README.md
│   └── raw/Telco-Customer-Churn.csv
├── notebooks/customer_churn_analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── churn_pipeline.py
│   └── train.py
├── tests/test_pipeline.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Run Locally

```bash
git clone https://github.com/HazimAli07/customer-churn-ml-pipeline.git
cd customer-churn-ml-pipeline

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate
```

Install dependencies and run the complete workflow:

```bash
pip install -r requirements.txt
python -m src.train
```

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

## Data Source

This project uses IBM's fictional
[Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv),
which contains 7,043 customer records. Dataset details and attribution are in
[`data/README.md`](data/README.md).

## Limitations and Next Steps

- The data represents a fictional telecom company, not a live production system.
- Model performance should be monitored for drift before operational use.
- The probability threshold should be selected using real retention costs.
- Future work could compare tree-based models, calibrate probabilities, and
  expose predictions through a small web application or API.

## Portfolio context

This project is part of Hazim Ali's applied AI/data portfolio. It demonstrates a complete, testable classification workflow while keeping the fictional-data and model-association limits explicit.

## Author

**Hazim Ali** — Artificial Intelligence: Development and Applications student at Sheridan
College with a mechanical engineering and industrial-systems/technical-operations background.
