import mlflow
import pandas as pd

# Load test dataset (simulate prod)
df = pd.read_csv("data/test.csv")
X_test = df.drop("target", axis=1)

# Load last model from MLflow
logged_model = 'runs:/<RUN_ID>/model'  # replace with your MLflow run_id
model = mlflow.sklearn.load_model(logged_model)

preds = model.predict(X_test)
print(preds[:10])
