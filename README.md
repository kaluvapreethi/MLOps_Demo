# Mini MLOps Project: MLflow + Evidently

## Overview
This project demonstrates a **minimal MLOps workflow** for a Data Engineer:
- Train & log a model using **MLflow** (experiment tracking, model registry).
- Serve predictions from a registered model.
- Monitor **data drift** with **Evidently AI**.

## Tools
- MLflow → experiment tracking, model registry
- Evidently AI → drift monitoring & data quality checks
- Scikit-learn → simple ML model (RandomForest)

## How to Run
```bash
pip install -r requirements.txt
python scripts/train.py
mlflow ui   # open http://127.0.0.1:5000

python scripts/drift_check.py  # generates monitoring/drift_report.html
```
