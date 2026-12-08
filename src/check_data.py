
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

train_ds = tf.keras.utils.image_dataset_from_directory(
    BASE / "Train",
    validation_split=0.2,
    subset="training",
    seed=42,
    class_names=CLASSES,
    image_size=(128, 128),
    batch_size=16,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    BASE / "Train",
    validation_split=0.2,
    subset="validation",
    seed=42,
    class_names=CLASSES,
    image_size=(128, 128),
    batch_size=16,
    label_mode="int"
)

for name, dataset in [("TRAIN", train_ds), ("VALIDATION", val_ds)]:
    counts = np.zeros(5, dtype=int)
    pixel_min = 255
    pixel_max = 0

    for images, labels in dataset:
        counts += np.bincount(labels.numpy(), minlength=5)
        pixel_min = min(pixel_min, int(tf.reduce_min(images)))
        pixel_max = max(pixel_max, int(tf.reduce_max(images)))

    print(f"\n{name}")
    print("Class counts:")
    for i, cls in enumerate(CLASSES):
        print(f"{cls:12}: {counts[i]}")

    print("Pixel range:", pixel_min, "-", pixel_max)

