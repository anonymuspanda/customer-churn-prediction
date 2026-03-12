import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib
import os

# Create directories if they don't exist
os.makedirs("model", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

print("Loading dataset...")
# Load dataset
data = pd.read_csv("dataset/churn_data.csv")

# Drop customerID
data = data.drop("customerID", axis=1)

# Convert TotalCharges to numeric
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
data = data.dropna()

# Separate features and target
X = data.drop("Churn", axis=1)
y = data["Churn"].map({"Yes": 1, "No": 0})

# Identify categorical columns
categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
print(f"Categorical columns: {categorical_columns}")

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_columns)
    ],
    remainder="passthrough"
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")
# Train model
pipeline.fit(X_train, y_train)

# Save pipeline
joblib.dump(pipeline, "model/churn_pipeline.pkl")
print("Pipeline trained and saved successfully!")

# Get feature names after encoding
try:
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
except:
    # For older sklearn versions
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names()

# Get importance from Random Forest
importances = pipeline.named_steps["model"].feature_importances_

# Clean up feature names
cleaned_names = []
for name in feature_names:
    # Remove prefixes
    name = name.replace('cat__', '').replace('remainder__', '')
    # For categorical features, keep just the base feature name
    if '_' in name and not any(x in name for x in ['tenure', 'Monthly', 'Total']):
        name = name.split('_')[0]
    cleaned_names.append(name)

importance_df = pd.DataFrame({
    "feature": cleaned_names,
    "importance": importances
})

importance_df = importance_df.sort_values(by="importance", ascending=False)
# Save only top 10 for reference
importance_df.head(10).to_csv("feature_importance.csv", index=False)

print("Top 5 Features by Importance:")
print(importance_df.head(5).to_string(index=False))
print(f"\nModel accuracy on test set: {pipeline.score(X_test, y_test):.4f}")