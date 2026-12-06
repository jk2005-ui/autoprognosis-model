import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score
)

df = pd.read_csv("synthetic_uc_data.csv")

# Predictor variables
X = df.drop(columns=["Patient_ID", "Relapse"])

# Response variable
y = df["Relapse"]

print("Predictor variables:")
print(X.columns.tolist())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining dataset:", X_train.shape)
print("Testing dataset:", X_test.shape)

# 500 synthetic patients -- 400 training, 100 test
def evaluate_model(name, y_true, y_pred, y_prob):

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    results = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "Average_Precision": average_precision_score(
            y_true, y_prob
        ),
        "Sensitivity": tp / (tp + fn),
        "Specificity": tn / (tn + fp),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }

    return results

# Single biomarker logistical regression
# Model 1: FC alone

fc_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

fc_model.fit(
    X_train[["FC_Current"]],
    y_train
)

fc_pred = fc_model.predict(
    X_test[["FC_Current"]]
)

fc_prob = fc_model.predict_proba(
    X_test[["FC_Current"]]
)[:, 1]

fc_results = evaluate_model(
    "FC-only Logistic Regression",
    y_test,
    fc_pred,
    fc_prob
)

# Multivariable logistic regression
# Model 2: All predictor variables

multi_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

multi_model.fit(X_train, y_train)

multi_pred = multi_model.predict(X_test)

multi_prob = multi_model.predict_proba(
    X_test
)[:, 1]

multi_results = evaluate_model(
    "Multivariable Logistic Regression",
    y_test,
    multi_pred,
    multi_prob
)

# Save + display results
results = pd.DataFrame([
    fc_results,
    multi_results
])

print("\nBASELINE MODEL RESULTS")
print(results.round(4).to_string(index=False))

results.to_csv(
    "baseline_results.csv",
    index=False
)

# Save the exact data splits for future experiments

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)

y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)