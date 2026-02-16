import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from imblearn.over_sampling import SMOTE

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================
# 1️⃣ Load Dataset
# =========================
df = pd.read_csv("../dataset/upi_transactions.csv")

# =========================
# 2️⃣ Encoding
# =========================
device_encoder = LabelEncoder()
location_encoder = LabelEncoder()

df["device_type"] = device_encoder.fit_transform(df["device_type"])
df["location"] = location_encoder.fit_transform(df["location"])

X = df[["amount", "device_type", "location", "time"]]
y = df["label"]

# =========================
# 3️⃣ Scaling
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# =========================
# 4️⃣ Train Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 5️⃣ Handle Imbalance
# =========================
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)

# =========================
# 6️⃣ Reshape for CNN + LSTM
# =========================
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# =========================
# 7️⃣ Build Model
# =========================
model = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    Conv1D(64, 2, activation="relu"),
    MaxPooling1D(2),
    LSTM(64),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =========================
# 8️⃣ Create Folders
# =========================
os.makedirs("../models", exist_ok=True)
os.makedirs("../plots", exist_ok=True)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "../models/best_model.keras",
    save_best_only=True
)

# =========================
# 9️⃣ Train Model (35 Epochs Visible)
# =========================
history = model.fit(
    X_train,
    y_train,
    epochs=35,   # At least 30 epochs
    batch_size=64,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, checkpoint],
    verbose=1   # This ensures epochs are visible
)

# =========================
# 🔟 Save Model & Encoders
# =========================
model.save("../models/cnn_lstm_model.keras")
joblib.dump(scaler, "../models/scaler.pkl")
joblib.dump(device_encoder, "../models/device_encoder.pkl")
joblib.dump(location_encoder, "../models/location_encoder.pkl")

print("✅ Model & Preprocessors Saved Successfully!")

# =========================
# 1️⃣1️⃣ Evaluation
# =========================
y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype(int)

print(classification_report(y_test, y_pred_classes))

# =========================
# 1️⃣2️⃣ Confusion Matrix
# =========================
cm = confusion_matrix(y_test, y_pred_classes)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("../plots/confusion_matrix.png")
plt.close()

# =========================
# 1️⃣3️⃣ ROC Curve
# =========================
fpr, tpr, _ = roc_curve(y_test, y_pred)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.legend()
plt.title("ROC Curve")
plt.savefig("../plots/roc_curve.png")
plt.close()

# =========================
# 1️⃣4️⃣ Accuracy Curve
# =========================
plt.figure()
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.legend()
plt.title("Accuracy Curve")
plt.savefig("../plots/accuracy_curve.png")
plt.close()

# =========================
# 1️⃣5️⃣ Loss Curve
# =========================
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.legend()
plt.title("Loss Curve")
plt.savefig("../plots/loss_curve.png")
plt.close()

print("📊 All Plots Saved in /plots folder")
