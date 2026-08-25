import sys
import os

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

# Thư mục gốc chứa 3 folder: train / val / test
# Mỗi folder con lại chứa 2 lớp: "awake" và "sleepy"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(SCRIPT_DIR, "data")

# Quy ước nhãn: 0 = Closed (sleepy - mắt nhắm), 1 = Open (awake - mắt mở)
LABELS = ["sleepy", "awake"]
CLASS_NAMES = ["Closed", "Open"]  # dùng khi in report cho dễ hiểu


def get_split_path(root, split_name):
    """Tìm đường dẫn chính xác cho split folder (ví dụ: Train hoặc train)"""
    candidate = os.path.join(root, split_name)
    if os.path.exists(candidate):
        return candidate
    candidate_cap = os.path.join(root, split_name.capitalize())
    if os.path.exists(candidate_cap):
        return candidate_cap
    return candidate


def get_data(dir_path):
    """
    Đọc toàn bộ ảnh trong 1 split (train/val/test).
    Cấu trúc kỳ vọng: dir_path/awake/*.jpg , dir_path/sleepy/*.jpg
    """
    data = []
    for label in LABELS:
        path = os.path.join(dir_path, label)
        class_num = LABELS.index(label)
        print(f"[INFO] Đang đọc '{label}' (class {class_num}) từ {path} ...")
        if not os.path.exists(path):
            print(f"[WARNING] Không tìm thấy thư mục: {path}")
            continue
        count = 0
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img_array = cv2.imread(img_path, cv2.IMREAD_COLOR)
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

    # STEP 1: Load data — đã được chia sẵn thành train/val/test, không cần train_test_split nữa
    print("--- STEP 1: LOADING DATA ---")
    train_raw = get_data(get_split_path(DATASET_ROOT, "train"))
    val_raw = get_data(get_split_path(DATASET_ROOT, "val"))
    test_raw = get_data(get_split_path(DATASET_ROOT, "test"))


    X_train, y_train = to_xy(train_raw)
    X_val, y_val = to_xy(val_raw)
    X_test, y_test = to_xy(test_raw)

    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"[INFO] Train - Closed(sleepy): {np.sum(y_train == 0)}, Open(awake): {np.sum(y_train == 1)}")
    print(f"[INFO] Val   - Closed(sleepy): {np.sum(y_val == 0)}, Open(awake): {np.sum(y_val == 1)}")
    print(f"[INFO] Test  - Closed(sleepy): {np.sum(y_test == 0)}, Open(awake): {np.sum(y_test == 1)}")

    # STEP 2: Normalize
    print("--- STEP 2: NORMALIZE ---")
    X_train = X_train.astype("float32") / 255.0
    X_val = X_val.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    X_train = X_train.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)
    X_val = X_val.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)
    X_test = X_test.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)

    # STEP 3: Class weights — tính trên tập train, xử lý mất cân bằng Closed vs Open
    print("--- STEP 3: COMPUTING CLASS WEIGHTS ---")
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"[INFO] Class weights: {class_weight_dict}")

    # STEP 4: One-hot encode label
    y_train_cat = to_categorical(y_train, num_classes=2)
    y_val_cat = to_categorical(y_val, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)

    # STEP 5: Augmentation — chỉ áp dụng cho train, val/test giữ nguyên để đánh giá khách quan
    print("--- STEP 5: DATA AUGMENTATION ---")
    seed = 42
    train_datagen = ImageDataGenerator(
        zoom_range=0.2,
        horizontal_flip=True,
        rotation_range=30
    )
    val_datagen = ImageDataGenerator()
    test_datagen = ImageDataGenerator()

    train_flow = train_datagen.flow(X_train, y_train_cat, batch_size=32, shuffle=True, seed=seed)
    val_flow = val_datagen.flow(X_val, y_val_cat, batch_size=32, shuffle=False)
    test_flow = test_datagen.flow(X_test, y_test_cat, batch_size=32, shuffle=False)

    # STEP 6: Build model
    print("--- STEP 6: BUILDING MODEL ---")
    model = Sequential([
        Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(2, 2),

        Flatten(),
        Dropout(0.5),

        Dense(64, activation="relu"),
        Dense(2, activation="softmax")
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    model.summary()

    # STEP 7: Callbacks & Training — validation dùng tập val riêng (KHÔNG dùng test để tránh rò rỉ dữ liệu)
    print("--- STEP 7: SETTING CALLBACKS & TRAINING ---")
    callbacks = [
        ModelCheckpoint(
            filepath="drowiness_best.h5",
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
        CSVLogger("baseline_training_log.csv", append=False)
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
    plt.title("Training and Validation Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, "b", label="Training Loss")
    plt.plot(epochs_range, val_loss, "r", label="Validation Loss")
    plt.legend()
    plt.title("Training and Validation Loss")

    plt.savefig("training_results_fixed.png")
    print("[INFO] Đã lưu biểu đồ: training_results_fixed.png")

    # STEP 9: Evaluate cuối cùng trên tập TEST (chưa từng được model nhìn thấy)
    print("--- STEP 9: EVALUATION ON TEST SET ---")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = y_test


    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # STEP 10: Save model
    print("--- STEP 10: SAVING MODEL ---")
    model.save("drowiness_fixed.h5")
    print("[INFO] Đã lưu model: drowiness_fixed.h5")