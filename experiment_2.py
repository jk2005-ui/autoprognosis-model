# BIO427 - AutoPrognosis
# Experiment 2: Predicting UC relapse with missing biomarker data

import numpy as np
import pandas as pd
from pathlib import Path
from autoprognosis.studies.classifiers import ClassifierStudy
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    confusion_matrix, precision_score
)


def main():
    # (1) Load the same training and testing datasets as Experiment 1
    X_train = pd.read_csv("X_train.csv")
    X_test = pd.read_csv("X_test.csv")
    y_train = pd.read_csv("y_train.csv")["Relapse"]
    y_test = pd.read_csv("y_test.csv")["Relapse"]

    # (2) Introduce missing data in 20% of patients in each dataset
    # Use a fixed random seed for reproducibility.
    rng = np.random.default_rng(42)
    missing_train = rng.choice(X_train.index, size=int(0.2 * len(X_train)), replace=False)
    missing_test = rng.choice(X_test.i.ndex, size=int(0.2 * len(X_test)), replace=False)

    # Remove both current FC and FC change because FC change is derived
    # from current and previous FC. Keeping it would reveal missing FC.
    X_train.loc[missing_train, ["FC_Current", "FC_Change"]] = np.nan # replace generated vals with NaN to simulate missing data
    X_test.loc[missing_test, ["FC_Current", "FC_Change"]] = np.nan

    print("Missing training values:")
    print(X_train.isnull().sum())
    print("\nMissing testing values:")
    print(X_test.isnull().sum())

    # (3) Combine training predictors and response variable
    train_data = X_train.copy()
    train_data["Relapse"] = y_train
    print("\nTraining data:", train_data.shape)
    print("Testing data:", X_test.shape)

    # (4) Configure AutoPrognosis using the same search settings as Experiment 1
    # Mean imputation is requested within the AutoPrognosis pipeline.
    # The test dataset is not passed to the study during training.
    study = ClassifierStudy(
        dataset=train_data,
        target="Relapse",
        study_name="UC_missing_data_v1",
        workspace=Path("autoprognosis_workspace"),
        classifiers=["logistic_regression", "random_forest", "xgboost"],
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

    # (5) Train AutoPrognosis and display the selected model
    print("\nStarting AutoPrognosis training...")
    model = study.fit()
    print("\nTraining complete!")
    print("\nSelected model:")
    print(model.name())

    # (6) Predict relapse probabilities for the held-out testing patients
    # Use the same classification threshold as Experiment 1.
    y_prob = np.asarray(model.predict_proba(X_test))[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    print("\nFirst 10 predicted probabilities:")
    print(y_prob[:10])
    print("\nFirst 10 predicted classifications:")
    print(y_pred[:10])

    # (7) Evaluate model performance using the same metrics as Experiment 1
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    results = {
        "Model": "AutoPrognosis - Missing Data",
        "Accuracy": accuracy_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
        "Average_Precision": average_precision_score(y_test, y_prob),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp
    }
    results_df = pd.DataFrame([results])
    print("\nAUTOPROGNOSIS RESULTS - MISSING DATA")
    print(results_df.round(4).to_string(index=False))
    results_df.to_csv("experiment_2_results.csv", index=False)

    # (8) Compare results with the baseline models and Experiment 1
    baseline_results = pd.read_csv("baseline_results.csv")
    experiment_1_results = pd.read_csv("experiment_1_results.csv")
    comparison = pd.concat(
        [baseline_results, experiment_1_results, results_df], ignore_index=True
    )
    print("\nMODEL COMPARISON")
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv("model_comparison.csv", index=False)


# Entry point guard for Windows multiprocessing compatibility.
if __name__ == "__main__":
    main()