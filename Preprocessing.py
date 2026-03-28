import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

# Load dataset
df = pd.read_csv(r"C:\Users\ARYAN\Desktop\RESEARCH\Implementation\Dataset\merged_dataset.csv")

print("Initial Shape:", df.shape)

# -------------------------------
# 1) Remove NaN & Infinity values
# -------------------------------
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("After NaN & Inf removal:", df.shape)

# -------------------------------
# 2) Remove Duplicate Rows
# -------------------------------
df.drop_duplicates(inplace=True)

print("After duplicate removal:", df.shape)

# -------------------------------
# 3) Remove Outliers (IQR Method)
# -------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns

Q1 = df[numeric_cols].quantile(0.25)
Q3 = df[numeric_cols].quantile(0.75)
IQR = Q3 - Q1

df = df[~((df[numeric_cols] < (Q1 - 1.5 * IQR)) | 
          (df[numeric_cols] > (Q3 + 1.5 * IQR))).any(axis=1)]

print("After outlier removal:", df.shape)

# -------------------------------
# 4) Label Encoding (before SMOTE)
# -------------------------------
label_encoders = {}

for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("After label encoding:", df.shape)

# -------------------------------
# 5) Min-Max Scaling (combined step)
# -------------------------------
scaler = MinMaxScaler()

# Exclude target column from scaling
target_col = "Label"   # change if needed
feature_cols = df.columns.drop(target_col)

df[feature_cols] = scaler.fit_transform(df[feature_cols])

print("After MinMax scaling:", df.shape)

# -------------------------------
# 6) SMOTE (after scaling)
# -------------------------------
X = df[feature_cols]
y = df[target_col]

smote = SMOTE(random_state=42, n_jobs=-1)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Final dataset
df_final = pd.concat([
    pd.DataFrame(X_resampled, columns=feature_cols),
    pd.DataFrame(y_resampled, columns=[target_col])
], axis=1)

print("After SMOTE balancing:", df_final.shape)

# Save final dataset
df_final.to_csv("processed_cicids2018.csv", index=False)

print("Preprocessing Completed Successfully ✅")