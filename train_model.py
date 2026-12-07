from pathlib import Path

import joblib
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

# 1. Load processed wafer data
data_path = "data/processed/wafervision_dataset.npz"

# This NPZ was generated in our own Kaggle notebook
with np.load(data_path, allow_pickle=True) as data:
    X = data["X"].astype(np.float32)
    y = data["y"].astype(str)
    lots = data["lot_ids"].astype(str)

print("Total samples:", len(X))
print("Features:", X.shape[1])

# 2. Split by manufacturing lot
splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=lots)
)

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

# Check that no lots overlap
train_lots = set(lots[train_idx])
test_lots = set(lots[test_idx])

overlap = train_lots.intersection(test_lots)

print("Training samples:", len(X_train))
print("Test samples:", len(X_test))
print("Overlapping lots:", len(overlap))

assert len(overlap) == 0

# 3. Train Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

# 4. Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n=== WaferVision Results ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=np.unique(y),
    zero_division=0
))

# 5. Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(
    model,
    "models/wafervision_rf.joblib"
)

print("\nModel saved successfully!")
