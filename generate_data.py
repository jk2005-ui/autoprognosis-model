import numpy as np
import pandas as pd

# (1) Set random seed for reproducibility
np.random.seed(42)

# Number of patients
n = 500

# (2) Generate patient characteristics
patient_id = np.arange(1, n + 1)
age = np.random.randint(18, 80, n)

# (3) Generate inflammatory biomarkers

# Fecal calprotectin (ug/g)
fc_previous = np.random.lognormal(4.5, 0.7, n)

fc_change = np.random.normal(20, 70, n)

fc_current = np.maximum(
    fc_previous + fc_change, 5
)

# Recalculate actual change
fc_change = fc_current - fc_previous

# Fecal lactoferrin (ug/g)
fl = np.maximum(
    0.4 * fc_current + np.random.normal(0, 20, n),
    1
)

# C-reactive protein (mg/L)
crp = np.maximum(
    0.03 * fc_current + np.random.normal(0, 2, n),
    0.1
)

# (4) Generate clinical characteristics

# Medication adherence (0 to 1)
adherence = np.random.beta(8, 2, n)

# Daily stool frequency
stool_frequency = np.random.poisson(3, n) + 1

# Rectal bleeding (0 = no, 1 = yes)
rectal_bleeding = np.random.binomial(1, 0.15, n)

# (5) Generate underlying relapse risk

risk = (
    -4
    + 0.008 * fc_current
    + 0.012 * fc_change
    + 0.008 * fl
    + 0.12 * crp
    + 2 * (1 - adherence)
    + 0.15 * stool_frequency
    + 0.8 * rectal_bleeding
    + np.random.normal(0, 0.5, n)
)

# Convert risk into a probability between 0 and 1
probability = 1 / (1 + np.exp(-risk))

# Generate binary relapse outcomes
relapse = np.random.binomial(1, probability)

# (6) Create pandas dataframe

df = pd.DataFrame({
    "Patient_ID": patient_id,
    "Age": age,
    "FC_Previous": fc_previous,
    "FC_Current": fc_current,
    "FC_Change": fc_change,
    "FL": fl,
    "CRP": crp,
    "Adherence": adherence,
    "Stool_Frequency": stool_frequency,
    "Rectal_Bleeding": rectal_bleeding,
    "Relapse": relapse
})

# Round numerical measurements
df = df.round(3)

# (7) Save dataset
df.to_csv("synthetic_uc_data.csv", index=False)

# (8) Examine dataset
print("Dataset dimensions:")
print(df.shape)

print("\nFirst five patients:")
print(df.head())

print("\nRelapse distribution:")
print(df["Relapse"].value_counts())

print("\nRelapse percentages:")
print(df["Relapse"].value_counts(normalize=True) * 100)

print("\nSummary statistics:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())