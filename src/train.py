
import os
import json
import argparse
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- CONFIGURATION ----------------

SEED = 42
IMG_SIZE = (128, 128)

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

TRAIN_DIR = BASE / "Train"
TEST_DIR = BASE / "Test-A"

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ---------------- GPU SETUP ----------------

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("TensorFlow:", tf.__version__)
print("GPUs:", gpus)

# ---------------- DATA LOADING ----------------

def load_datasets(batch_size):

    common = dict(
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        seed=SEED
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.2,
        subset="training",
        shuffle=True,
        **common
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        validation_split=0.2,
        subset="validation",
        shuffle=True,
        **common
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        shuffle=False,
        **common
    )

    print("\nClass order:", train_ds.class_names)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


# ---------------- CLASS WEIGHTS ----------------

def get_class_weights():

    counts = np.array([
        len(list((TRAIN_DIR / cls).glob("*")))
        for cls in CLASSES
    ])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASSES)),
        y=np.repeat(np.arange(len(CLASSES)), counts)
    )

    result = {i: float(w) for i, w in enumerate(weights)}

    print("\nClass weights:")
    for cls, weight in zip(CLASSES, weights):
        print(f"{cls:12}: {weight:.3f}")

    return result


# ---------------- CNN MODEL ----------------

def build_model():

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomFlip("horizontal_and_vertical")
    ], name="augmentation")

    inputs = tf.keras.Input(shape=(128, 128, 3))

    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)

    for filters, dropout in [
        (64, 0.25),
        (128, 0.25),
        (256, 0.30),
        (512, 0.40)
    ]:

        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu"
        )(x)

        x = tf.keras.layers.Conv2D(
            filters, 3, padding="same", activation="relu"
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(dropout)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)

    outputs = tf.keras.layers.Dense(
        len(CLASSES),
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ---------------- TRAINING ----------------

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    train_ds, val_ds, test_ds = load_datasets(args.batch_size)


    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "no_class_weights_best.keras",
            monitor="val_loss",
            save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=2,
            factor=0.2,
            min_lr=1e-6
        )
    ]

    print("\nStarting CNN training...")

    history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=args.epochs,
    callbacks=callbacks,
    shuffle=False
)

    # ---------------- EVALUATION ----------------

    print("\nEvaluating on Test-A...")

    test_loss, test_accuracy = model.evaluate(test_ds)

    y_true = np.concatenate([
        labels.numpy() for _, labels in test_ds
    ])

    probabilities = model.predict(test_ds)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
        target_names=CLASSES,
        zero_division=0
    ))

    # ---------------- CONFUSION MATRIX ----------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES))
    )

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES
    )

    plt.title("White Blood Cell Classification")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    # ---------------- TRAINING GRAPHS ----------------

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Model Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Model Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(RESULT_DIR / "training_history.png", dpi=200)
    plt.close()

    # ---------------- SAVE MODEL AND METRICS ----------------

    model.save(MODEL_DIR / "wbc_classification_model.keras")

    with open(ROOT / "classes.json", "w") as f:
        json.dump(CLASSES, f, indent=4)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": args.batch_size
    }

    with open(RESULT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nTraining completed!")
    print("Test accuracy:", round(test_accuracy * 100, 2), "%")
    print("Model:", MODEL_DIR)
    print("Results:", RESULT_DIR)


if __name__ == "__main__":
    main()

