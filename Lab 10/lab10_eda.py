import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("insurance.csv")

print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Count:")
print(df.duplicated().sum())
plt.hist(df["charges"], bins=20)
plt.title("Insurance Charges Distribution")
plt.xlabel("Charges")
plt.ylabel("Frequency")
plt.show()
# Data Cleaning
clean_df = df.copy()

# Remove duplicate rows
clean_df = clean_df.drop_duplicates()

# Handle missing values
for col in clean_df.columns:
    if clean_df[col].isnull().any():
        if clean_df[col].dtype == "object":
            clean_df[col] = clean_df[col].fillna(clean_df[col].mode()[0])
        else:
            clean_df[col] = clean_df[col].fillna(clean_df[col].median())

# Correct data types
clean_df["age"] = clean_df["age"].astype(int)
clean_df["children"] = clean_df["children"].astype(int)

# Encode categorical columns
clean_df = pd.get_dummies(clean_df, columns=["sex", "smoker", "region"], drop_first=True)
print("\nBefore Cleaning Rows:", len(df))
print("After Cleaning Rows:", len(clean_df))
print("\nCleaned Dataset:")
print(clean_df.head())
# Save processed dataset
clean_df.to_csv("insurance_cleaned.csv", index=False)

print("\nProcessed Dataset Saved Successfully!")