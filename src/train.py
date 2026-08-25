import argparse
from pathlib import Path
import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/processed.csv")
parser.add_argument("--output", default="models/model.pkl")
parser.add_argument("--params", default="params.yaml")
args = parser.parse_args()

with open(args.params, "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

df = pd.read_csv(args.input)

train_df = df[df["split"] == "train"]

X = train_df.drop(columns=["label", "split"])
y = train_df["label"]

categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
numerical_columns = X.select_dtypes(exclude=["object"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ("numerical", "passthrough", numerical_columns)
])

model = RandomForestClassifier(
    n_estimators=params["model"]["n_estimators"],
    max_depth=params["model"]["max_depth"],
    random_state=params["train"]["random_state"]
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

pipeline.fit(X, y)

Path(args.output).parent.mkdir(parents=True, exist_ok=True)
joblib.dump(pipeline, args.output)

print(f"Model saved to {args.output}")