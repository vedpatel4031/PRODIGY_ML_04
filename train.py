# ============================================================
# Main Training + Evaluation Script
# File: train.py
# Run: python train.py
# Expected output: trained model in models/, charts in outputs/
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)

from src.data_loader import load_dataset, preprocess, get_augmented_generator
from src.model       import build_model, compile_model

# ── 0. Create output directories ────────────────────────────
os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── 1. Load dataset ─────────────────────────────────────────
print("=" * 55)
print("STEP 1 — Loading dataset …")
images, labels = load_dataset()

# ── 2. Preprocess ───────────────────────────────────────────
print("\nSTEP 2 — Preprocessing …")
splits, le, class_names, num_classes = preprocess(images, labels)

X_train = splits["X_train"];  y_train = splits["y_train"]
X_val   = splits["X_val"];    y_val   = splits["y_val"]
X_test  = splits["X_test"];   y_test  = splits["y_test"]

# Save label encoder — needed later for inference (app.py)
with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
print("Label encoder saved → models/label_encoder.pkl")

# ── 3. Build & compile model ─────────────────────────────────
print("\nSTEP 3 — Building model …")
model = build_model(input_shape=(64, 64, 1), num_classes=num_classes)
model = compile_model(model, learning_rate=1e-3)
model.summary()

# ── 4. Callbacks ────────────────────────────────────────────
callbacks = [
    # Stop early if val_loss doesn't improve for 10 epochs
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    # Save checkpoint whenever val_accuracy improves
    ModelCheckpoint(
        filepath="models/best_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    # Halve the learning rate when val_loss plateaus for 4 epochs
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
        verbose=1
    ),
]

# ── 5. Data augmentation generator ──────────────────────────
BATCH_SIZE      = 32
train_gen       = get_augmented_generator(X_train, y_train, BATCH_SIZE)
steps_per_epoch = len(X_train) // BATCH_SIZE

# ── 6. Train ─────────────────────────────────────────────────
print("\nSTEP 4 — Training (up to 50 epochs, EarlyStopping enabled) …")
EPOCHS = 50

history = model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
    verbose=1
)

# Also save final model weights
model.save("models/gesture_model.h5")
print("\nFinal model saved → models/gesture_model.h5")

# ── 7. Plot training curves ──────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["accuracy"],     label="Train Acc",  color="royalblue")
    axes[0].plot(history.history["val_accuracy"], label="Val Acc",    color="tomato")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(True)

    axes[1].plot(history.history["loss"],     label="Train Loss", color="royalblue")
    axes[1].plot(history.history["val_loss"], label="Val Loss",   color="tomato")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", dpi=150)
    plt.show()
    print("Saved → outputs/training_curves.png")

plot_history(history)

# ── 8. Evaluate on test set ──────────────────────────────────
print("\nSTEP 5 — Evaluating on test set …")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy : {test_acc * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")

y_pred_probs = model.predict(X_test)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = np.argmax(y_test, axis=1)

# ── 9. Classification report ─────────────────────────────────
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

# ── 10. Confusion matrix ─────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names
)
plt.title("Confusion Matrix")
plt.ylabel("True Label"); plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150)
plt.show()
print("Saved → outputs/confusion_matrix.png")

# ── 11. Per-class accuracy bar chart ────────────────────────
per_class_acc = cm.diagonal() / cm.sum(axis=1)
plt.figure(figsize=(10, 5))
bars = plt.bar(class_names, per_class_acc, color="teal", edgecolor="black")
plt.title("Per-Class Accuracy")
plt.xlabel("Gesture"); plt.ylabel("Accuracy")
plt.ylim([0, 1.05])
plt.xticks(rotation=30)
for i, v in enumerate(per_class_acc):
    plt.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/per_class_accuracy.png", dpi=150)
plt.show()
print("Saved → outputs/per_class_accuracy.png")

print("\nAll done! Check the models/ and outputs/ folders.")
