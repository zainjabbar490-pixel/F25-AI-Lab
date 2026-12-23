
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic Dataset
df = pd.read_csv("train.csv")

# Dataset Overview
print("First 5 Rows:")
print(df.head())

print("\nLast 5 Rows:")
print(df.tail())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Count:")
print(df.duplicated().sum())

# Target and Features
target = "Survived"
features = ["Pclass", "Sex", "Age", "SibSp",
            "Parch", "Fare", "Embarked"]

print("\nTarget:", target)
print("Selected Features:", features)

print("\nTarget Distribution:")
print(df[target].value_counts())

# Plot 1: Survival Distribution
sns.countplot(data=df, x="Survived")
plt.title("Titanic Survival Distribution")
plt.savefig("01_survival_distribution.png")
plt.show()

# Plot 2: Survival by Gender
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig("02_survival_gender.png")
plt.show()

# Plot 3: Survival by Passenger Class
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.savefig("03_survival_class.png")
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Remove duplicate rows
df = df.drop_duplicates()

# Select features and target
features = ["Pclass", "Sex", "Age", "SibSp",
            "Parch", "Fare", "Embarked"]

X = df[features]
y = df["Survived"]

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# Numerical preprocessing
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols)
])

# 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nPreprocessing Completed!")
print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))
print("Numerical Columns:", list(num_cols))
print("Categorical Columns:", list(cat_cols))
print("Training Missing Values:", X_train.isnull().sum().to_dict())

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Create four ML models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM": SVC()
}

# Train and compare models
results = {}
best_model = None
best_accuracy = 0

for name, classifier in models.items():
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy

    print(f"\n{name} Accuracy: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline

# Show best model
print("\nBest Model:", max(results, key=results.get))
print("Best Accuracy:", best_accuracy)

# Detailed evaluation
best_predictions = best_model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, best_predictions))

# Save complete preprocessing and model pipeline
joblib.dump(best_model, "titanic_best_model.pkl")
print("\nBest Model Saved Successfully!")

# Model Comparison Table
comparison = pd.DataFrame({
    "Model": list(results.keys()),
    "Test Accuracy": list(results.values())
})

comparison = comparison.sort_values(
    by="Test Accuracy", ascending=False
)

print("\n===== MODEL COMPARISON TABLE =====")
print(comparison.to_string(index=False))

print("\nHighest Accuracy Model:")
print(comparison.iloc[0]["Model"])
