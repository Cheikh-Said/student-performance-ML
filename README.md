# Machine Learning Semester Project (2026–2027)

End-to-end applied Machine Learning project (University of Kasdi Merbah Ouargla):
data preparation, EDA, at least two ML tasks (regression/classification/clustering),
model validation and comparison, interpretation, report and presentation.

## Dataset

Currently available locally: `data/student_performance_updated_1000.csv` (1000 rows).
Candidate Kaggle datasets from the project brief:

- Student Admission — https://www.kaggle.com/datasets/zeeshier/student-admission-records
- Fashion Retail Sales — https://www.kaggle.com/datasets/atharvasoundankar/fashion-retail-sales
- Student Performance Predictions — https://www.kaggle.com/datasets/haseebindata/student-performance-predictions
- Diabetes — https://www.kaggle.com/datasets/imtkaggleteam/diabetes
- Card Fraud Detection — https://www.kaggle.com/datasets/pratyushpuri/payment-card-fraud-detection-with-ml-models-

## Environment setup

Requires Python 3.11+ (verified on Python 3.14).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Jupyter kernel `Python (ML Project)` is registered for use in notebooks.
If it is missing on another machine, register it with:

```bash
.venv/bin/python -m ipykernel install --user --name ml-project --display-name 'Python (ML Project)'
```

## Running

```bash
source .venv/bin/activate
jupyter lab                        # open notebooks/ and select the ML Project kernel
```

## Reproducibility

- Depend on `requirements.txt`; set random seeds for all stochastic algorithms.
- Keep preprocessing inside sklearn Pipelines to avoid data leakage.
- Organize notebooks into: data preparation, modeling, evaluation, visualization.

## Deliverables (per project brief)

Jupyter Notebook (.ipynb), written report (.pdf, ~1500–2000 words),
presentation (.pptx/.pdf, 12–15 slides), and this README.
Final folder naming: `StudentName ProjectTitle YYYYMMDD.zip`.
