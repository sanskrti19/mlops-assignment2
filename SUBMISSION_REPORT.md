# Assignment 2 — Git + DVC ML Experiment

## Objective

Build a reproducible ML experiment in which data, source code, parameters, pipeline outputs, and metrics can be version-controlled.

## Dataset

Iris dataset with 150 samples and four numerical features:
- sepal length
- sepal width
- petal length
- petal width

The target is the iris species.

## Model

Random Forest Classifier.

Initial configuration:
- `n_estimators = 100`
- `max_depth = 5`
- `random_state = 42`

## Pipeline

1. **Preprocessing:** removes missing/duplicate rows and creates an 80/20 stratified train/test split.
2. **Training:** trains the Random Forest model using the versioned parameters.
3. **Evaluation:** calculates accuracy, precision, recall, and F1 score and stores them in `metrics/metrics.json`.

## Versioning

- Git tracks Python source code, `params.yaml`, DVC metadata, and pipeline definitions.
- DVC tracks the dataset and generated pipeline artifacts.
- `dvc.lock` records the exact pipeline state after `dvc repro`.
- `dvc metrics diff` compares experiment metrics between Git/DVC versions.

## Commands Demonstrated

```bash
git init
dvc init
dvc add data/dataset.csv
dvc repro
dvc metrics show
dvc metrics diff
git add .
git commit -m "Experiment 1: Initial ML model"
```

For the second experiment, change the model parameters, run `dvc repro`, compare metrics, and commit the new version.

## Reproducibility

Another user can clone the repository, install `requirements.txt`, configure the DVC remote if the dataset is stored remotely, and run:

```bash
dvc pull
dvc repro
```

The same pipeline and versioned parameters are then used to regenerate the experiment artifacts and metrics.
