import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

# Load train (reference) and test (new/prod) data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Drop label column for drift comparison
train_features = train.drop("target", axis=1)
test_features = test.drop("target", axis=1)

# Create drift report
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=train_features, current_data=test_features)

# Save as HTML
report.save_html("monitoring/drift_report.html")

print("Drift report generated: monitoring/drift_report.html")
