
import numpy as np
import tensorflow as tf
from pathlib import Path

CLASSES = [
    "Neutrophil",
    "Lymphocyte",
    "Monocyte",
    "Eosinophil",
    "Basophil"
]

BASE = (
    Path.home()
    / ".cache/kagglehub/datasets/masoudnickparvar"
    / "white-blood-cells-dataset/versions/1"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    BASE / "Test-A",
    labels="inferred",
    label_mode="int",
    class_names=CLASSES,
    image_size=(128, 128),
    batch_size=16,
    shuffle=False
)

model = tf.keras.models.load_model(
    "models/best_wbc_model.keras"
)

y_true = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

probabilities = model.predict(test_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

print("\nACTUAL CLASS DISTRIBUTION")
for i, name in enumerate(CLASSES):
    print(f"{name:12}: {np.sum(y_true == i)}")

print("\nPREDICTED CLASS DISTRIBUTION")
for i, name in enumerate(CLASSES):
    print(f"{name:12}: {np.sum(y_pred == i)}")

print("\nAVERAGE PREDICTION PROBABILITY")
for i, name in enumerate(CLASSES):
    print(f"{name:12}: {probabilities[:, i].mean():.4f}")

print("\nAVERAGE CONFIDENCE:", probabilities.max(axis=1).mean())

