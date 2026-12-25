
import os
import json
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications import MobileNetV2

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# =====================================
# 1. PENGATURAN
# =====================================

DATASET_DIR = "dataset_baru"
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 30

os.makedirs("models", exist_ok=True)

# =====================================
# 2. MEMBACA DATASET
# =====================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    seed=42
)

class_names = train_ds.class_names
num_classes = len(class_names)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "validation"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=class_names,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    class_names=class_names,
    shuffle=False
)

if num_classes < 3:
    raise ValueError("Dataset harus memiliki minimal 3 kelas.")

print("\nKELAS DATASET:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# =====================================
# 3. AUGMENTASI GAMBAR
# =====================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1)
])

# =====================================
# 4. FUNGSI EVALUASI
# =====================================

results = {}

def evaluate_model(model, model_name):

    print(f"\nEVALUASI {model_name}")

    y_true = np.concatenate([
        np.argmax(labels.numpy(), axis=1)
        for images, labels in test_ds
    ])

    predictions = model.predict(test_ds)
    y_pred = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    results[model_name] = {
        "accuracy": float(accuracy),
        "precision": float(report["weighted avg"]["precision"]),
        "recall": float(report["weighted avg"]["recall"]),
        "f1_score": float(report["weighted avg"]["f1-score"])
    }

    print(classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes))
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix {model_name}")
    plt.colorbar()
    plt.xticks(range(num_classes), class_names, rotation=45)
    plt.yticks(range(num_classes), class_names)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(f"models/confusion_{model_name}.png")
    plt.close()


# =====================================
# 5. MODEL PERTAMA: CUSTOM CNN
# =====================================

print("\n================================")
print("TRAINING MODEL 1: CUSTOM CNN")
print("================================")

cnn = models.Sequential([
    layers.Input(shape=(160, 160, 3)),

    data_augmentation,
    layers.Rescaling(1./255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    layers.Dense(num_classes, activation="softmax")
])

cnn.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

cnn.summary()

cnn_callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "models/best_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

start_cnn = time.time()

history_cnn = cnn.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=cnn_callbacks
)

time_cnn = time.time() - start_cnn

cnn.save("models/rumah_adat_model.keras")

evaluate_model(cnn, "CNN")


# =====================================
# 6. MODEL KEDUA: MOBILENETV2
# =====================================

print("\n================================")
print("TRAINING MODEL 2: MOBILENETV2")
print("================================")

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Membekukan layer pretrained
base_model.trainable = False

mobilenet = models.Sequential([
    layers.Input(shape=(160, 160, 3)),

    data_augmentation,

    # Normalisasi khusus MobileNetV2
    layers.Rescaling(1./127.5, offset=-1),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(num_classes, activation="softmax")
])

mobilenet.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

mobilenet.summary()

mobilenet_callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "models/best_mobilenetv2.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

start_mobilenet = time.time()

history_mobilenet = mobilenet.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=mobilenet_callbacks
)

time_mobilenet = time.time() - start_mobilenet

mobilenet.save("models/mobilenetv2.keras")

evaluate_model(mobilenet, "MobileNetV2")


# =====================================
# 7. MENYIMPAN NAMA KELAS
# =====================================

with open("models/class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)


# =====================================
# 8. MENYIMPAN HASIL PERBANDINGAN
# =====================================

results["training_time"] = {
    "CNN": round(time_cnn, 2),
    "MobileNetV2": round(time_mobilenet, 2)
}

with open("models/results.json", "w") as f:
    json.dump(results, f, indent=4)


# =====================================
# 9. GRAFIK AKURASI CNN
# =====================================

plt.figure(figsize=(8, 5))
plt.plot(history_cnn.history["accuracy"], label="Training")
plt.plot(history_cnn.history["val_accuracy"], label="Validation")
plt.title("Grafik Akurasi CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("models/akurasi.png")
plt.close()


# =====================================
# 10. GRAFIK LOSS CNN
# =====================================

plt.figure(figsize=(8, 5))
plt.plot(history_cnn.history["loss"], label="Training")
plt.plot(history_cnn.history["val_loss"], label="Validation")
plt.title("Grafik Loss CNN")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("models/loss.png")
plt.close()


# =====================================
# 11. GRAFIK PERBANDINGAN MODEL
# =====================================

model_names = ["CNN", "MobileNetV2"]

accuracies = [
    results["CNN"]["accuracy"],
    results["MobileNetV2"]["accuracy"]
]

plt.figure(figsize=(8, 5))
plt.bar(model_names, accuracies)
plt.title("Perbandingan Akurasi CNN dan MobileNetV2")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.savefig("models/perbandingan_model.png")
plt.close()


# =====================================
# 12. HASIL AKHIR
# =====================================

print("\n================================")
print("HASIL PERBANDINGAN MODEL")
print("================================")

for name in model_names:
    print(f"\n{name}")

    for metric, value in results[name].items():
        print(f"{metric}: {value:.4f}")

print("\nWAKTU TRAINING")
print("CNN:", round(time_cnn, 2), "detik")
print("MobileNetV2:", round(time_mobilenet, 2), "detik")

print("\nSEMUA TRAINING SELESAI!")
print("Model tersimpan di folder models/")
