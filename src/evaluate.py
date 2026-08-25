import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="models/model.pkl")
parser.add_argument("--input", default="data/processed.csv")
parser.add_argument("--output", default="metrics/metrics.json")
args = parser.parse_args()

model = joblib.load(args.model)

df = pd.read_csv(args.input)

test_df = df[df["split"] == "test"]

X_test = test_df.drop(columns=["label", "split"])
y_test = test_df["label"]

predictions = model.predict(X_test)

metrics = {
    "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
    "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
    "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
    "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4)
}

Path(args.output).parent.mkdir(parents=True, exist_ok=True)

with open(args.output, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))