import sys
import os
import time

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

IMG_WIDTH = 64
IMG_HEIGHT = 34
CHANNELS = 1
BATCH_SIZE = 16  # Tune: Giảm Batch Size từ 32 về 16

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(SCRIPT_DIR, "data")

LABELS = ["sleepy", "awake"]
CLASS_NAMES = ["Closed", "Open"]


def get_split_path(root, split_name):
    candidate = os.path.join(root, split_name)
    if os.path.exists(candidate):
        return candidate
    candidate_cap = os.path.join(root, split_name.capitalize())
    if os.path.exists(candidate_cap):
        return candidate_cap
    return candidate


def get_data(dir_path):
    data = []
    for label in LABELS:
        path = os.path.join(dir_path, label)
        class_num = LABELS.index(label)
        print(f"[INFO - V4 Batch16] Đang đọc '{label}' (class {class_num}) từ {path} ...")
        if not os.path.exists(path):
            print(f"[WARNING] Không tìm thấy thư mục: {path}")
            continue
        count = 0
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img_array is None:
                    continue
                resized = cv2.resize(img_array, (IMG_WIDTH, IMG_HEIGHT))
                data.append([resized, class_num])
                count += 1
            except Exception as e:
                print(f"[ERROR] Lỗi ảnh {img_name}: {e}")
        print(f"      -> Đọc được {count} ảnh")
    return data


def to_xy(raw_data):
    raw_data = np.array(raw_data, dtype=object)
    X = np.array([item[0] for item in raw_data])
    y = np.array([item[1] for item in raw_data])
    return X, y


if __name__ == "__main__":

    # STEP 1: Load data
    print("--- THỬ NGHIỆM V4: TUNE BATCH SIZE = 16 & DROPOUT = 0.3 ---")
    train_raw = get_data(get_split_path(DATASET_ROOT, "train"))
    val_raw = get_data(get_split_path(DATASET_ROOT, "val"))
    test_raw = get_data(get_split_path(DATASET_ROOT, "test"))

    X_train, y_train = to_xy(train_raw)
    X_val, y_val = to_xy(val_raw)
    X_test, y_test = to_xy(test_raw)

    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # STEP 2: Normalize & Reshape
    print("--- STEP 2: NORMALIZE & RESHAPE ---")
    X_train = X_train.astype("float32") / 255.0
    X_val = X_val.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    X_train = X_train.reshape(-1, IMG_HEIGHT, IMG_WIDTH, CHANNELS)
    X_val = X_val.reshape(-1, IMG_HEIGHT, IMG_WIDTH, CHANNELS)
    X_test = X_test.reshape(-1, IMG_HEIGHT, IMG_WIDTH, CHANNELS)

    # STEP 3: Class weights
    print("--- STEP 3: COMPUTING CLASS WEIGHTS ---")
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"[INFO] Class weights: {class_weight_dict}")

    # STEP 4: One-hot encode
    y_train_cat = to_categorical(y_train, num_classes=2)
    y_val_cat = to_categorical(y_val, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)

    # STEP 5: Augmentation với Batch Size = 16
    print("--- STEP 5: DATA AUGMENTATION (BATCH SIZE = 16) ---")
    seed = 42
    train_datagen = ImageDataGenerator(
        zoom_range=0.2,
        horizontal_flip=True,
        rotation_range=30
    )
    val_datagen = ImageDataGenerator()
    test_datagen = ImageDataGenerator()

    train_flow = train_datagen.flow(X_train, y_train_cat, batch_size=BATCH_SIZE, shuffle=True, seed=seed)
    val_flow = val_datagen.flow(X_val, y_val_cat, batch_size=BATCH_SIZE, shuffle=False)
    test_flow = test_datagen.flow(X_test, y_test_cat, batch_size=BATCH_SIZE, shuffle=False)

    # STEP 6: Build Model với Dropout = 0.3
    print("--- STEP 6: BUILDING MODEL (DROPOUT = 0.3) ---")
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(IMG_HEIGHT, IMG_WIDTH, CHANNELS)),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(2, 2),

        Flatten(),
        Dropout(0.3),  # Tune: Dropout 0.3

        Dense(64, activation="relu"),
        Dense(2, activation="softmax")
    ])

    optimizer_v4 = tf.keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=1e-4)

    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer_v4,
        metrics=["accuracy"]
    )
    model.summary()

    # STEP 7: Callbacks & Train
    print("--- STEP 7: TRAINING V4 (BATCH 16) ---")
    callbacks = [
        ModelCheckpoint(
            filepath="drowiness_v4_batch16.h5",
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        ),
        CSVLogger("v4_batch16_training_log.csv", append=False)
    ]

    history = model.fit(
        train_flow,
        epochs=50,
        validation_data=val_flow,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        shuffle=True
    )

    # STEP 8: Plot
    print("--- STEP 8: PLOTTING ---")
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, "b", label="Training Accuracy")
    plt.plot(epochs_range, val_acc, "r", label="Validation Accuracy")
    plt.legend()
    plt.title("V4 Batch 16 - Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, "b", label="Training Loss")
    plt.plot(epochs_range, val_loss, "r", label="Validation Loss")
    plt.legend()
    plt.title("V4 Batch 16 - Loss")

    plt.savefig("v4_batch16_results.png")
    print("[INFO] Đã lưu biểu đồ: v4_batch16_results.png")

    # STEP 9: Evaluate & Measure Speed
    print("--- STEP 9: EVALUATION ON TEST SET (V4 BATCH 16) ---")
    start_time = time.time()
    preds_raw = model.predict(X_test, batch_size=BATCH_SIZE)
    elapsed_time = time.time() - start_time
    
    y_pred = np.argmax(preds_raw, axis=1)
    y_true = y_test

    total_images = len(X_test)
    avg_inference_ms = (elapsed_time / total_images) * 1000
    fps = total_images / elapsed_time

    print(f"\n[BENCHMARK THỜI GIAN SUY LUẬN - V4 BATCH 16]")
    print(f"-> Tổng thời gian dự đoán {total_images} ảnh Test: {elapsed_time:.2f} giây")
    print(f"-> Thời gian trung bình 1 ảnh: {avg_inference_ms:.3f} ms")
    print(f"-> Tốc độ xử lý (FPS): {fps:.2f} frames/sec")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # STEP 10: Save model
    print("--- STEP 10: SAVING MODEL V4 ---")
    model.save("drowiness_v4_batch16_final.h5")
    print("[INFO] Đã lưu model: drowiness_v4_batch16_final.h5")
