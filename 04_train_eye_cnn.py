import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

# ---------- Exact Absolute Path Setup ----------
BASE_DIR = Path(r"C:\Users\rraks\Desktop\VisionWake")
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

IMG_SIZE = 64
BATCH = 64
EPOCHS = 30
CLASS_NAMES = ["closed", "open"]   # 0 = closed, 1 = open

MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 1. load data from directories ----------
def load_split(split_name, shuffle):
    split_path = DATA_DIR / split_name
    if not split_path.exists():
        raise FileNotFoundError(
            f"❌ Error: Split directory not found at '{split_path}'. "
            f"Please ensure you ran your image preprocessing script first."
        )
    return tf.keras.utils.image_dataset_from_directory(
        str(split_path),
        labels="inferred",
        label_mode="binary",
        class_names=CLASS_NAMES,
        color_mode="grayscale",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH,
        shuffle=shuffle,
        seed=42
    )

print("Loading dataset splits from directories...")
train_raw = load_split("train", shuffle=True)
val_raw = load_split("val", shuffle=False)
test_raw = load_split("test", shuffle=False)

# ---------- 2. class weights (handles imbalance) ----------
train_labels = np.concatenate([y.numpy().ravel() for _, y in train_raw]).astype(int)
w = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_labels)
class_weight = {0: float(w[0]), 1: float(w[1])}
print(f"Train class counts: closed = {(train_labels == 0).sum()} | open = {(train_labels == 1).sum()}")
print("Class weights:", class_weight)

# ---------- 3. normalise (0-1) and speed up ----------
AUTOTUNE = tf.data.AUTOTUNE
norm = lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)

train_ds = train_raw.map(norm, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
val_ds = val_raw.map(norm, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
test_ds = test_raw.map(norm, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)

# ---------- 4. model architecture ----------
model = models.Sequential([
    layers.Input((IMG_SIZE, IMG_SIZE, 1)),

    # augmentation (active only during training)
    layers.RandomRotation(0.05),
    layers.RandomTranslation(0.05, 0.05),
    layers.RandomBrightness(0.2, value_range=(0, 1)),
    layers.RandomContrast(0.2),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="binary_crossentropy",
              metrics=["accuracy"])
model.summary()

# ---------- 5. train ----------
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
    tf.keras.callbacks.ModelCheckpoint(str(MODELS_DIR / "eye_cnn.keras"), save_best_only=True),
]

hist = model.fit(
    train_ds, 
    validation_data=val_ds,
    epochs=EPOCHS, 
    class_weight=class_weight,
    callbacks=callbacks
)

# ---------- 6. evaluate on the test set ----------
loss, acc = model.evaluate(test_ds, verbose=0)
print(f"\nTest accuracy: {acc * 100:.2f}%  | Test loss: {loss:.4f}")

y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)
y_pred = (model.predict(test_ds, verbose=0).ravel() > 0.5).astype(int)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(y_true, y_pred)
print("Confusion matrix:\n", cm)

# ---------- 7. save graphs for the report ----------
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(hist.history["accuracy"], label="train")
plt.plot(hist.history["val_accuracy"], label="validation")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()

plt.subplot(1, 2, 2)
plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="validation")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()

plt.tight_layout()
plt.savefig(str(OUTPUTS_DIR / "eye_cnn_training_curves.png"), dpi=150)
plt.close()

ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues")
plt.title("Eye CNN Confusion Matrix")
plt.savefig(str(OUTPUTS_DIR / "eye_cnn_confusion_matrix.png"), dpi=150)
plt.close()

# ---------- 8. save final model ----------
model.save(str(MODELS_DIR / "eye_cnn.keras"))
print(f"\nSaved model  -> {MODELS_DIR / 'eye_cnn.keras'}")
print(f"Saved graphs -> {OUTPUTS_DIR / 'eye_cnn_training_curves.png'}, {OUTPUTS_DIR / 'eye_cnn_confusion_matrix.png'}")