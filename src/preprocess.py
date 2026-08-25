import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/dataset.csv")
parser.add_argument("--output", default="data/processed.csv")
args = parser.parse_args()

df = pd.read_csv(args.input)

# Remove missing values and duplicates
df = df.dropna().drop_duplicates().reset_index(drop=True)

# Target: pass/fail based on math score
df["label"] = (df["math score"] >= 50).astype(int)

# Remove target source column to avoid data leakage
df = df.drop(columns=["math score"])

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df = train_df.assign(split="train")
test_df = test_df.assign(split="test")

processed = pd.concat([train_df, test_df], ignore_index=True)

Path(args.output).parent.mkdir(parents=True, exist_ok=True)
processed.to_csv(args.output, index=False)

print(f"Processed dataset written to {args.output}: {len(processed)} rows")