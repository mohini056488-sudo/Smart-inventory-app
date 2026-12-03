import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# 1. Dataset Load Karna
# (Aap apne dataset file ka path 'WA_Fn-UseC_-Telco-Customer-Churn.csv' ya apne CSV path se replace kar sakte hain)
file_path = 'Telco-Customer-Churn.csv' 
df = pd.read_csv(file_path)

print("--- Initial Data Overview ---")
print(df.info())
print("\nFirst 5 Rows:")
print(df.head())

# 2. Data Preprocessing & Missing Values Handle Karna

# 'TotalCharges' column ko numeric me convert karna (kabhi kabhi strings/blank spaces hote hain)
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Numeric missing values ko median se fill karna
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

# Categorical missing values ko mode (most frequent value) se fill karna
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

# Unnecessary columns (jaise Unique Customer ID) remove karna
if 'customerID' in df.columns:
    df.drop(columns=['customerID'], inplace=True)

# 3. Categorical Variables Encoding

# Binary Categorical Features (Yes/No ya Male/Female) ke liye Label Encoding
label_encoder = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    if df[col].nunique() == 2:
        df[col] = label_encoder.fit_transform(df[col])

# Multi-class Categorical Features ke liye One-Hot Encoding
multi_categorical_cols = df.select_dtypes(include=['object']).columns
df = pd.get_dummies(df, columns=multi_categorical_cols, drop_first=True)

# Boolean columns ko integer (0/1) me convert karna
bool_cols = df.select_dtypes(include=['bool']).columns
df[bool_cols] = df[bool_cols].astype(int)

# 4. Processed Data Verification
print("\n--- Processed Dataset Info ---")
print(df.info())

# Processed data ko save karna
df.to_csv('processed_customer_churn.csv', index=False)
print("\nData preparation complete! Processed file 'processed_customer_churn.csv' name se save ho gayi hai.")