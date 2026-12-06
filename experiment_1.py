import numpy as np
import pandas as pd

from pathlib import Path
from autoprognosis.studies.classifiers import ClassifierStudy

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score
)

# (1) Load training and testing datasets

X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")

y_train = pd.read_csv("y_train.csv")["Relapse"]
y_test = pd.read_csv("y_test.csv")["Relapse"]

# (2) Combine training predictors and response variable

train_data = X_train.copy()
train_data["Relapse"] = y_train

print("Training data:", train_data.shape)
print("Testing data:", X_test.shape)

# (3) Configure AutoPrognosis

study = ClassifierStudy(
    dataset=train_data,
    target="Relapse",

    study_name="UC_complete_data_v1",
    workspace=Path("autoprognosis_workspace"),

    classifiers=[
        "logistic_regression",
        "random_forest",
        "xgboost"
    ],

    feature_scaling=["nop", "scaler"],
    feature_selection=["nop"],

    imputers=["mean"],

    num_iter=5,
    num_study_iter=1,
    num_ensemble_iter=5,

    timeout=60,
    n_folds_cv=3,
    ensemble_size=3,

    metric="aucroc",
    score_threshold=0.0,
    random_state=42
)

# Train the AI model
print("\nStarting AutoPrognosis training...")

model = study.fit()

print("\nTraining complete!")

print("\nSelected model:")
print(model.name())

# Generate Predictions
# Predicted probabilities

y_prob = np.asarray(
    model.predict_proba(X_test)
)[:, 1]

# Convert probabilities into binary predictions
# using a threshold of 0.5

y_pred = (y_prob >= 0.5).astype(int)

print("\nFirst 10 predicted probabilities:")
print(y_prob[:10])

print("\nFirst 10 predicted classifications:")
print(y_pred[:10])

# Evaluate performances
tn, fp, fn, tp = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
).ravel()

results = {
    "Model": "AutoPrognosis - Complete Data",
    "Accuracy": accuracy_score(y_test, y_pred),
    "ROC_AUC": roc_auc_score(y_test, y_prob),
    "Average_Precision": average_precision_score(
        y_test, y_prob
    ),
    "Sensitivity": tp / (tp + fn),
    "Specificity": tn / (tn + fp),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp
}

results_df = pd.DataFrame([results])

print("\nAUTOPROGNOSIS RESULTS")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "experiment_1_results.csv",
    index=False
)

# Compare Against the Baseline
baseline_results = pd.read_csv(
    "baseline_results.csv"
)

comparison = pd.concat(
    [baseline_results, results_df],
    ignore_index=True
)

print("\nMODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "model_comparison.csv",
    index=False
)