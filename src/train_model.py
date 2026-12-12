# -*- coding: utf-8 -*-
"""AeroSense — model training pipeline.

Trains two models on the labelled air-quality dataset:
  1. XGBoost classifier  -> current air-quality level
  2. LSTM network        -> short-term air-quality forecast

LEGACY: training script of the original application. It uses all rows of the dataset, including
the oversampled rows, stratified random splits and labels computed from the inputs, so the accuracies
it reports overstate performance on new data. For the leakage-free evaluation see reanalysis/.

Run from the repository root:  python src/train_model.py
Reads the dataset from  data/  and writes trained artifacts to  models/.
"""

# ===== A1. Imports =====
import os

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from xgboost import XGBClassifier
import joblib

import matplotlib.pyplot as plt

# For LSTM
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# ===== Paths (resolved relative to repo root) =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
DATASET_PATH = os.path.join(DATA_DIR, "Sensor_Dataset.csv")

# ===== A2. Load dataset =====
data_path = DATASET_PATH
df = pd.read_csv(data_path)

print("Shape:", df.shape)
print(df.head())
print("\nClass distribution:")
print(df["Air_Quality_Level"].value_counts())

# ===== A3. Prepare features & target =====
feature_cols = [
    "Humidity", "Temperature", "CO2_ppm", "NH3_ppm", "NOX_ppm",
    "Alcohol_ppm", "Benzene_ppm", "Toluene_ppm", "Smoke_ppm",
    "MQ135_ppm_raw", "Dust", "PM2.5", "PM10"
]
target_col = "Air_Quality_Level"

X = df[feature_cols]
y = df[target_col]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nClasses (label -> encoded):")
for cls, idx in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"{cls} -> {idx}")

# ===== A4. Train / Test split =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ===== A5. Define base XGBoost model =====
num_classes = len(label_encoder.classes_)

xgb_base = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    eval_metric="mlogloss",
    tree_method="hist",
    use_label_encoder=False,
    random_state=42
)

# ===== A6. Hyperparameter search (can reduce n_iter if slow) =====
param_distributions = {
    "n_estimators": [200, 400, 600],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.2]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=param_distributions,
    n_iter=30,          # you can increase if you want
    scoring="accuracy",
    cv=cv,
    verbose=2,
    n_jobs=-1,
    random_state=42
)

print("===== Starting RandomizedSearchCV for XGBoost =====")
random_search.fit(X_train, y_train)

print("\nBest CV accuracy:", random_search.best_score_)
print("Best parameters:", random_search.best_params_)

best_xgb = random_search.best_estimator_

# ===== A7. Evaluate on test set =====
y_pred = best_xgb.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print("\n===== XGBoost Test performance =====")
print("Test Accuracy:", test_accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
# Keep a safe copy of XGBoost test data for later comparisons
X_test_xgb = X_test.copy()
y_test_xgb = y_test.copy()
y_pred_xgb = y_pred.copy()

cm = confusion_matrix(y_test, y_pred)
# ===== Confusion Matrix Heatmap =====
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)
plt.title("Confusion Matrix - XGBoost Air Quality Classification")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.show()

# ===== A8. Save XGBoost model + label encoder =====
joblib.dump(best_xgb, os.path.join(MODELS_DIR, "xgb_air_quality_model.pkl"))
joblib.dump(label_encoder, os.path.join(MODELS_DIR, "air_quality_label_encoder.pkl"))

print("\nSaved:")
print("  xgb_air_quality_model.pkl")
print("  air_quality_label_encoder.pkl")

# ============================================================
# 0. Install (run once if needed)
# ============================================================
# Uncomment these if modules are missing:
# !pip install tensorflow seaborn

# ============================================================
# 1. Imports
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# For reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================
# 2. Load dataset
# ============================================================
data_path = DATASET_PATH
df = pd.read_csv(data_path)

print("Shape:", df.shape)
print("\nClass distribution:")
print(df["Air_Quality_Level"].value_counts())

# ============================================================
# 3. Features & target
# ============================================================
feature_cols = [
    "Humidity", "Temperature", "CO2_ppm", "NH3_ppm", "NOX_ppm",
    "Alcohol_ppm", "Benzene_ppm", "Toluene_ppm", "Smoke_ppm",
    "MQ135_ppm_raw", "Dust", "PM2.5", "PM10"
]
target_col = "Air_Quality_Level"

X_raw = df[feature_cols].values.astype(float)
y_raw = df[target_col].values

# Label encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_raw)
class_names = label_encoder.classes_
num_classes = len(class_names)

print("\nClasses (label -> encoded):")
for cls, idx in zip(class_names, range(num_classes)):
    print(f"{cls} -> {idx}")

# ============================================================
# 4. Scale features
# ============================================================
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)

# ============================================================
# 5. Create sequences for LSTM
#    Each training sample: last SEQ_LEN timesteps -> label at time t
# ============================================================
SEQ_LEN = 20  # you can tune this (e.g., 10, 20, 30)

def create_sequences(X, y, seq_len):
    X_seq = []
    y_seq = []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i-seq_len:i])   # shape: (seq_len, num_features)
        y_seq.append(y[i])            # label at time i
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X_scaled, y_encoded, SEQ_LEN)

print("\nSequence data shapes:")
print("  X_seq:", X_seq.shape)   # (num_samples, seq_len, num_features)
print("  y_seq:", y_seq.shape)   # (num_samples,)

# ============================================================
# 6. Train / Test split (STRATIFIED, to keep all 7 classes)
# ============================================================
# We stratify on y_seq so that all 7 classes appear in both train and test
X_train, X_test, y_train, y_test = train_test_split(
    X_seq,
    y_seq,
    test_size=0.2,
    shuffle=True,           # shuffle sequences
    stratify=y_seq,         # keep label distribution
    random_state=42
)

print("\nTrain sequences:", X_train.shape[0])
print("Test sequences :", X_test.shape[0])

# One-hot encode labels for training
y_train_cat = to_categorical(y_train, num_classes=num_classes)
y_test_cat = to_categorical(y_test, num_classes=num_classes)

# ============================================================
# 7. Build LSTM model (multi-class classification)
# ============================================================
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, X_seq.shape[2])),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()

# ============================================================
# 8. Train with EarlyStopping + ModelCheckpoint
# ============================================================
es = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True,
    verbose=1
)

mc = ModelCheckpoint(
    os.path.join(MODELS_DIR, "lstm_air_quality_forecast_best.h5"),
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

history = model.fit(
    X_train, y_train_cat,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[es, mc],
    verbose=1
)

# ============================================================
# 9. Evaluate on test set
# ============================================================
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

lstm_acc = accuracy_score(y_test, y_pred)
print("\n===== LSTM Test performance =====")
print("Test Accuracy:", lstm_acc)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# ============================================================
# 10. Confusion Matrix with seaborn heatmap
# ============================================================
cm = confusion_matrix(y_test, y_pred, labels=range(num_classes))

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - LSTM Air Quality Forecasting")
plt.tight_layout()
plt.show()

# Optional: normalized confusion matrix
cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Normalized Confusion Matrix - LSTM Air Quality Forecasting")
plt.tight_layout()
plt.show()
# After LSTM evaluation
y_test_lstm = y_test.copy()
y_pred_lstm = y_pred.copy()
y_pred_prob_lstm = y_pred_prob.copy()


# ============================================================
# 11. Save model + scaler + label encoder
# ============================================================
model.save(os.path.join(MODELS_DIR, "lstm_air_quality_forecast.h5"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "lstm_feature_scaler.pkl"))
joblib.dump(label_encoder, os.path.join(MODELS_DIR, "air_quality_label_encoder.pkl"))  # same encoder for both models

print("\nSaved:")
print("  lstm_air_quality_forecast.h5")
print("  lstm_feature_scaler.pkl")
print("  air_quality_label_encoder.pkl")

# ============================================
# Advanced Visualization: 6 Complex Graphs
# ============================================
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

class_names = label_encoder.classes_
num_classes = len(class_names)

# ------------------------------------------------
# G1. Normalized Confusion Matrix – XGBoost
# ------------------------------------------------
cm_xgb = confusion_matrix(y_test_xgb, y_pred_xgb, labels=range(num_classes))
cm_xgb_norm = cm_xgb.astype("float") / cm_xgb.sum(axis=1, keepdims=True)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm_xgb_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title("G1: Normalized Confusion Matrix – XGBoost")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.tight_layout()
plt.show()

# ------------------------------------------------
# G2. LSTM Training Accuracy vs Epochs
# ------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("G2: LSTM Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ------------------------------------------------
# G3. LSTM Training Loss vs Epochs
# ------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("G3: LSTM Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ------------------------------------------------
# G4. XGBoost Feature Importance (sorted)
# ------------------------------------------------
importances = best_xgb.feature_importances_
indices = np.argsort(importances)[::-1]
sorted_features = np.array(feature_cols)[indices]

plt.figure(figsize=(10, 6))
sns.barplot(
    x=importances[indices],
    y=sorted_features,
    orient="h"
)
plt.title("G4: XGBoost Feature Importance (Gain-based)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# ------------------------------------------------
# G5. Multi-class ROC Curves – XGBoost
# ------------------------------------------------
# Binarize labels for one-vs-rest ROC
y_test_xgb_bin = label_binarize(y_test_xgb, classes=range(num_classes))
y_proba_xgb = best_xgb.predict_proba(X_test_xgb)

fpr = dict()
tpr = dict()
roc_auc = dict()

# Per-class ROC
for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_xgb_bin[:, i], y_proba_xgb[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Micro-average ROC
fpr["micro"], tpr["micro"], _ = roc_curve(
    y_test_xgb_bin.ravel(), y_proba_xgb.ravel()
)
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

plt.figure(figsize=(8, 7))
# Plot micro-average ROC
plt.plot(
    fpr["micro"],
    tpr["micro"],
    label=f"micro-average ROC (AUC = {roc_auc['micro']:.3f})",
    linewidth=2
)

# Plot each class ROC
for i in range(num_classes):
    plt.plot(
        fpr[i],
        tpr[i],
        linewidth=1.5,
        label=f"Class {class_names[i]} (AUC = {roc_auc[i]:.3f})"
    )

plt.plot([0, 1], [0, 1], "k--", linewidth=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("G5: Multi-class ROC Curves – XGBoost")
plt.legend(loc="lower right", fontsize="small")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ------------------------------------------------
# G6. Model Comparison – Accuracy & Macro F1
# ------------------------------------------------
# XGBoost metrics
xgb_report = classification_report(
    y_test_xgb,
    y_pred_xgb,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)
xgb_acc = xgb_report["accuracy"]
xgb_macro_f1 = xgb_report["macro avg"]["f1-score"]

# LSTM metrics
lstm_report = classification_report(
    y_test_lstm,
    y_pred_lstm,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)
lstm_acc = lstm_report["accuracy"]
lstm_macro_f1 = lstm_report["macro avg"]["f1-score"]

models = ["XGBoost", "LSTM"]
accuracy_vals = [xgb_acc, lstm_acc]
macro_f1_vals = [xgb_macro_f1, lstm_macro_f1]

x = np.arange(len(models))
width = 0.35

plt.figure(figsize=(8, 6))
plt.bar(x - width/2, accuracy_vals, width, label="Accuracy")
plt.bar(x + width/2, macro_f1_vals, width, label="Macro F1-score")

for i, v in enumerate(accuracy_vals):
    plt.text(x[i] - width/2, v + 0.005, f"{v:.3f}", ha="center", va="bottom")
for i, v in enumerate(macro_f1_vals):
    plt.text(x[i] + width/2, v + 0.005, f"{v:.3f}", ha="center", va="bottom")

plt.xticks(x, models)
plt.ylim(0.0, 1.1)
plt.ylabel("Score")
plt.title("G6: Model Comparison – XGBoost vs LSTM (Accuracy & Macro F1)")
plt.legend()
plt.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()