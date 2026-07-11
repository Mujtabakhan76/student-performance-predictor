"""
Student Performance Predictor - Model Training
------------------------------------------------
Trains a Random Forest classifier on the synthetic dataset and saves
the model + label encoder + feature list for use in the Streamlit app.
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# This makes the script work no matter where the project folder is located
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE_DIR, "data", "student_performance.csv"))

FEATURES = [
    "attendance_percentage", "late_arrivals", "leaves_taken", "class_participation",
    "study_hours_per_day", "self_study_hours", "homework_completion_rate",
    "assignment_on_time_rate", "revision_frequency", "library_visits_per_week",
    "group_study_hours", "sleep_hours", "mobile_usage_hours", "social_media_hours",
    "internet_study_hours", "stress_level", "motivation_level", "extracurricular_hours"
]

X = df[FEATURES]
y = df["performance_category"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Test Accuracy: {acc*100:.2f}%\n")
print(classification_report(y_test, preds, target_names=le.classes_))

# Feature importance
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop feature importances:")
print(importance.head(10))

# Save model artifacts
joblib.dump(model, os.path.join(BASE_DIR, "model", "rf_model.pkl"))
joblib.dump(le, os.path.join(BASE_DIR, "model", "label_encoder.pkl"))
joblib.dump(FEATURES, os.path.join(BASE_DIR, "model", "features.pkl"))

print("\nModel saved successfully.")
