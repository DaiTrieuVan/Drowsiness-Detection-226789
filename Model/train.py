import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.layers import (
    Dense, Flatten, Conv2D, MaxPooling2D, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Activation
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_WIDTH = 64
IMG_HEIGHT = 34

DATASET_ROOT = r"D:\duAnPython\TrainAIDetectEYES2\Model\data"

LABELS = ["sleepy", "awake"]   # class 0 = sleepy (mắt nhắm), class 1 = awake (mắt mở)
CLASS_NAMES = ["Closed", "Open"]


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

    print("--- STEP 1: LOADING DATA ---")
    train_raw = get_data(os.path.join(DATASET_ROOT, "train"))
    val_raw = get_data(os.path.join(DATASET_ROOT, "val"))
    test_raw = get_data(os.path.join(DATASET_ROOT, "test"))

    X_train, y_train = to_xy(train_raw)
    X_val, y_val = to_xy(val_raw)
    X_test, y_test = to_xy(test_raw)

    print(f"[INFO] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"[INFO] Train - Closed(sleepy): {np.sum(y_train == 0)}, Open(awake): {np.sum(y_train == 1)}")
    print(f"[INFO] Val   - Closed(sleepy): {np.sum(y_val == 0)}, Open(awake): {np.sum(y_val == 1)}")
    print(f"[INFO] Test  - Closed(sleepy): {np.sum(y_test == 0)}, Open(awake): {np.sum(y_test == 1)}")

    print("--- STEP 2: NORMALIZE ---")
    X_train = X_train.astype("float32") / 255.0
    X_val = X_val.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    X_train = X_train.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)
    X_val = X_val.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)
    X_test = X_test.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)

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

    print("--- STEP 5: DATA AUGMENTATION ---")
    seed = SEED
    train_datagen = ImageDataGenerator(
        zoom_range=0.2,
        horizontal_flip=True,
        rotation_range=15,        
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=[0.7, 1.3]
    )
    val_datagen = ImageDataGenerator()
    test_datagen = ImageDataGenerator()

    train_flow = train_datagen.flow(X_train, y_train_cat, batch_size=32, shuffle=True, seed=seed)
    val_flow = val_datagen.flow(X_val, y_val_cat, batch_size=32, shuffle=False)
    test_flow = test_datagen.flow(X_test, y_test_cat, batch_size=32, shuffle=False)

    # STEP 6: Build model
    print("--- STEP 6: BUILDING MODEL ---")
    model = Sequential([
        Conv2D(32, (3, 3), padding="same", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(2, 2),

        Conv2D(64, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(2, 2),

        Conv2D(128, (3, 3), padding="same"),
        BatchNormalization(),
        Activation("relu"),
        MaxPooling2D(2, 2),

        GlobalAveragePooling2D(),
        Dropout(0.4),

        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(2, activation="softmax")
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"]
    )
    model.summary()
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=50, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=10, min_lr=1e-6),
        ModelCheckpoint("drowiness_best.h5", monitor="val_loss", save_best_only=True)
    ]

    print("--- STEP 7: TRAINING ---")
    history = model.fit(
        train_flow,
        epochs=500,
        validation_data=val_flow,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        shuffle=True
    )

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

    plt.savefig("training_results_v2.png")
    print("[INFO] Đã lưu biểu đồ: training_results_v2.png")

    print("--- STEP 9: EVALUATION ON TEST SET ---")
    y_pred = np.argmax(model.predict(test_flow), axis=1)
    y_true = y_test

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    print("--- STEP 10: SAVING FINAL MODEL ---")
    model.save("drowiness_final.h5")
    print("[INFO] Đã lưu model: drowiness_final.h5 (bản tốt nhất: drowiness_best.h5)")