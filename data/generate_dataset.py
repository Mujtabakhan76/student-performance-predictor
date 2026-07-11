"""
Student Performance Predictor - Synthetic Dataset Generator
-------------------------------------------------------------
This script generates a REALISTIC synthetic dataset (not pure random).
Each student's features are generated based on a hidden "student archetype"
(hardworking / average / at-risk) so that features correlate naturally with
each other, just like in real life. Then a weighted scoring formula converts
these correlated features into a performance category. Small random noise is
added so the data isn't mechanically perfect (real data never is).
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

N = 3000  # number of synthetic students

# ----------------------------------------------------------------------
# Step 1: Assign each student a hidden "archetype" that drives behavior
# ----------------------------------------------------------------------
# This is what makes the dataset realistic: a hardworking student doesn't
# just have high study hours in isolation -- they ALSO tend to have good
# attendance, low mobile usage, good sleep, etc. Real-world traits cluster.
archetypes = np.random.choice(
    ["hardworking", "average", "at_risk", "inconsistent"],
    size=N,
    p=[0.28, 0.37, 0.20, 0.15]
)

def clip(arr, lo, hi):
    return np.clip(arr, lo, hi)

data = {}

# ----------------------------------------------------------------------
# Step 2: Generate each feature conditioned on archetype + noise
# ----------------------------------------------------------------------

base_params = {
    # feature: (hardworking_mean, average_mean, at_risk_mean, inconsistent_mean, std)
    "attendance_percentage":     (94, 82, 60, 75, 6),
    "late_arrivals":             (1, 3, 8, 6, 1.5),      # per month
    "leaves_taken":              (1, 3, 7, 5, 1.5),      # per month
    "class_participation":       (8.5, 6, 3, 5, 1.2),    # score /10
    "study_hours_per_day":       (4.2, 2.3, 0.8, 1.8, 0.7),
    "self_study_hours":          (2.5, 1.2, 0.3, 1.0, 0.5),
    "homework_completion_rate":  (95, 78, 45, 65, 8),     # %
    "revision_frequency":        (5.5, 3, 1, 2, 1.0),     # times per week
    "library_visits_per_week":   (3.5, 1.5, 0.3, 1.0, 0.8),
    "group_study_hours":         (3, 1.5, 0.4, 1.2, 0.7), # per week
    "sleep_hours":                (7.5, 6.8, 5.5, 6.0, 0.7),
    "mobile_usage_hours":        (1.5, 3.2, 5.5, 4.5, 1.0),
    "social_media_hours":        (1.0, 2.5, 4.5, 3.8, 0.9),
    "internet_study_hours":      (2.2, 1.2, 0.4, 1.0, 0.5),
    "stress_level":              (4, 5.5, 7.5, 6.5, 1.3),  # /10
    "motivation_level":          (8.5, 6, 3, 5, 1.2),      # /10
    "extracurricular_hours":     (3, 2, 0.5, 1.8, 1.0),    # per week
}

archetype_index = {"hardworking": 0, "average": 1, "at_risk": 2, "inconsistent": 3}

for feat, (h, a, r, i, std) in base_params.items():
    means = np.array([h, a, r, i])[[archetype_index[x] for x in archetypes]]
    data[feat] = np.random.normal(means, std, N)

# ----------------------------------------------------------------------
# Step 3: Assignment submission status (categorical, archetype-linked)
# ----------------------------------------------------------------------
on_time_prob = {"hardworking": 0.93, "average": 0.72, "at_risk": 0.35, "inconsistent": 0.55}
data["assignment_on_time_rate"] = clip(
    np.array([np.random.normal(on_time_prob[a]*100, 8) for a in archetypes]), 0, 100
)

df = pd.DataFrame(data)

# ----------------------------------------------------------------------
# Step 4: Clip everything to realistic real-world ranges
# ----------------------------------------------------------------------
df["attendance_percentage"] = clip(df["attendance_percentage"], 30, 100)
df["late_arrivals"] = clip(df["late_arrivals"], 0, 20).round().astype(int)
df["leaves_taken"] = clip(df["leaves_taken"], 0, 15).round().astype(int)
df["class_participation"] = clip(df["class_participation"], 0, 10).round(1)
df["study_hours_per_day"] = clip(df["study_hours_per_day"], 0, 10).round(1)
df["self_study_hours"] = clip(df["self_study_hours"], 0, 6).round(1)
df["homework_completion_rate"] = clip(df["homework_completion_rate"], 0, 100).round(1)
df["assignment_on_time_rate"] = df["assignment_on_time_rate"].round(1)
df["revision_frequency"] = clip(df["revision_frequency"], 0, 7).round().astype(int)
df["library_visits_per_week"] = clip(df["library_visits_per_week"], 0, 7).round().astype(int)
df["group_study_hours"] = clip(df["group_study_hours"], 0, 8).round(1)
df["sleep_hours"] = clip(df["sleep_hours"], 3, 10).round(1)
df["mobile_usage_hours"] = clip(df["mobile_usage_hours"], 0, 10).round(1)
df["social_media_hours"] = clip(df["social_media_hours"], 0, 8).round(1)
df["internet_study_hours"] = clip(df["internet_study_hours"], 0, 6).round(1)
df["stress_level"] = clip(df["stress_level"], 1, 10).round(1)
df["motivation_level"] = clip(df["motivation_level"], 1, 10).round(1)
df["extracurricular_hours"] = clip(df["extracurricular_hours"], 0, 8).round(1)

# ----------------------------------------------------------------------
# Step 5: Compute a weighted "academic performance score" from features
# (this simulates the ground truth -- like a real outcome influenced by
#  many factors, not a single exam score)
# ----------------------------------------------------------------------
def normalize(s, invert=False):
    n = (s - s.min()) / (s.max() - s.min())
    return 1 - n if invert else n

score = (
    normalize(df["attendance_percentage"]) * 0.14 +
    normalize(df["late_arrivals"], invert=True) * 0.04 +
    normalize(df["leaves_taken"], invert=True) * 0.04 +
    normalize(df["class_participation"]) * 0.08 +
    normalize(df["study_hours_per_day"]) * 0.12 +
    normalize(df["self_study_hours"]) * 0.07 +
    normalize(df["homework_completion_rate"]) * 0.09 +
    normalize(df["assignment_on_time_rate"]) * 0.06 +
    normalize(df["revision_frequency"]) * 0.05 +
    normalize(df["library_visits_per_week"]) * 0.03 +
    normalize(df["group_study_hours"]) * 0.03 +
    normalize(df["sleep_hours"]) * 0.04 +
    normalize(df["mobile_usage_hours"], invert=True) * 0.05 +
    normalize(df["social_media_hours"], invert=True) * 0.03 +
    normalize(df["internet_study_hours"]) * 0.03 +
    normalize(df["stress_level"], invert=True) * 0.04 +
    normalize(df["motivation_level"]) * 0.09 +
    normalize(df["extracurricular_hours"]) * 0.02
)

# add small noise so it's not a deterministic formula (real life has exceptions)
score = score + np.random.normal(0, 0.035, N)
score = clip(score, 0, 1)

# ----------------------------------------------------------------------
# Step 6: Convert score into 4 performance categories
# ----------------------------------------------------------------------
def categorize(s):
    if s >= 0.72:
        return "Excellent"
    elif s >= 0.52:
        return "Good"
    elif s >= 0.33:
        return "Average"
    else:
        return "Poor"

df["performance_category"] = score.apply(categorize) if hasattr(score, "apply") else [categorize(x) for x in score]

# shuffle rows so archetype order isn't visible in the file
df = df.sample(frac=1, random_state=1).reset_index(drop=True)

df.to_csv(os.path.join(BASE_DIR, "student_performance.csv"), index=False)

print("Dataset generated:", df.shape)
print(df["performance_category"].value_counts())
print(df.head())
