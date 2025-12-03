import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import dagshub
import joblib
import mlflow

# 1. SETUP
dagshub.init(repo_owner='shawnSpencerPsychicDetective', repo_name='churn-project', mlflow=True)

# 2. LOAD DATA
df = pd.read_csv("data.csv")

# --- THE FIX IS HERE ---
# We must convert text to numbers and replace blanks with 0
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
# -----------------------

# Filter dataset
features = ['Contract', 'InternetService', 'TotalCharges']
target = 'Churn'

X = df[features]
y = df[target].apply(lambda x: 1 if x == "Yes" else 0)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. DEFINE PIPELINE
categorical_cols = ['Contract', 'InternetService']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ], remainder='passthrough')

pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100))
])

# 4. TRAIN & SAVE
print("Training Lite Model...")
with mlflow.start_run():
    pipeline.fit(X_train, y_train)

    acc = accuracy_score(y_test, pipeline.predict(X_test))
    print(f"Accuracy: {acc}")

    mlflow.log_metric("accuracy", acc)

    # Save locally
    joblib.dump(pipeline, "model.pkl")
    print("Saved model.pkl")

    # Log to cloud
    mlflow.log_artifact("model.pkl")