# ML DVC Reproducible Experiment

A reproducible machine-learning experiment using Git + DVC. The project uses the Iris dataset and a Random Forest classifier.

## Pipeline

```text
data/dataset.csv
        |
        v
   preprocess
        |
        v
data/processed.csv
        |
        v
      train
        |
        v
models/model.pkl
        |
        v
    evaluate
        |
        v
metrics/metrics.json
```

## Requirements

- Python 3.10+
- Git
- DVC

Install dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Initialize Git and DVC

```bash
git init
dvc init
```

The dataset is already described by `data/dataset.csv.dvc`. If starting from the raw dataset yourself, use:

```bash
dvc add data/dataset.csv
```

## Run the experiment

```bash
dvc repro
dvc metrics show
```

The pipeline creates:

- `data/processed.csv`
- `models/model.pkl`
- `metrics/metrics.json`
- `dvc.lock`

## Experiment 1

Initial parameters:

```yaml
model:
  n_estimators: 100
  max_depth: 5
```

Commit:

```bash
git add .
git commit -m "Experiment 1: Initial ML model"
```

## Experiment 2

Change `params.yaml`:

```yaml
model:
  n_estimators: 200
  max_depth: 10
```

Then run:

```bash
dvc repro
dvc metrics show
dvc metrics diff
git add .
git commit -m "Experiment 2: Updated model parameters"
```

This demonstrates that Git versions the source code and parameters while DVC versions the dataset, pipeline stages, outputs, and metrics.

## GitHub

Create an empty GitHub repository and connect it:

```bash
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
```

## DVC Remote

Configure a remote supported by DVC, for example:

```bash
dvc remote add -d storage <remote-location>
dvc push
```

Do not commit private cloud credentials.

## Expected result

The evaluation stage writes `metrics/metrics.json` with:

```json
{
  "accuracy": 0.94,
  "precision": 0.94,
  "recall": 0.94,
  "f1_score": 0.94
}
```

The exact values can vary with library versions and parameter changes. Run `dvc repro` to generate the authoritative metrics for your environment.
