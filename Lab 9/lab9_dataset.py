
import pandas as pd

df = pd.read_csv("insurance.csv")

print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

target = "charges"
features = ["age", "sex", "bmi", "children", "smoker", "region"]

print("\nPrediction Target:", target)
print("Input Features:", features)
s