# -*- coding: utf-8 -*-
"""
Script đánh giá (evaluate) mô hình CNN drowiness_new6.h5 trên tập TEST offline.

Mục đích: đo chính xác hiệu suất phân loại mắt nhắm/mở của model,
TÁCH BIỆT HOÀN TOÀN khỏi pipeline detect khuôn mặt (dlib) dùng trong demo webcam.
Nói cách khác: đây là con số "chuẩn" phản ánh đúng năng lực của model,
không bị nhiễu bởi lỗi crop/detect mặt thời gian thực.

Cấu trúc thư mục test mong đợi (sửa lại CLASS_FOLDERS nếu khác):
    test_dir/
        Closed/   <- ảnh mắt nhắm
        Open/     <- ảnh mắt mở
"""

import os
import sys
import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")  # chỉ lưu ảnh ra file, không cần hiển thị màn hình
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# CẤU HÌNH - chỉnh lại cho đúng với máy của bạn
# -----------------------------------------------------------------------------
MODEL_PATH = "drowiness_fixed.h5"
TEST_DIR = r"D:\duAnPython\TrainAIDetectEYES2\Train2"          # thư mục chứa tập test
IMG_WIDTH = 64
IMG_HEIGHT = 34

# Nhãn: 0 = Closed, 1 = Open (đồng bộ với thứ tự dùng trong file test webcam)
CLASS_FOLDERS = {
    0: "Closed",
    1: "Open",
}

OUTPUT_DIR = "eval_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_test_set(test_dir, class_folders):
    """Đọc toàn bộ ảnh test, trả về (images, labels, filepaths)."""
    images, labels, paths = [], [], []

    for label, folder_name in class_folders.items():
        folder_path = os.path.join(test_dir, folder_name)
        if not os.path.isdir(folder_path):
            print(f"[WARNING] Không tìm thấy thư mục '{folder_path}', bỏ qua.")
            continue

        filenames = [f for f in os.listdir(folder_path)
                     if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]

        print(f"[INFO] Đang đọc {len(filenames)} ảnh từ '{folder_path}' (label={label})...")

        for fname in filenames:
            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath)  # đọc bằng cv2 -> BGR, đồng bộ với file test webcam
            if img is None:
                print(f"[WARNING] Không đọc được ảnh: {fpath}")
                continue

            img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_CUBIC)
            images.append(img_resized)
            labels.append(label)
            paths.append(fpath)

    return np.array(images), np.array(labels), paths


def plot_confusion_matrix(cm, class_names, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Đã lưu confusion matrix tại: {save_path}")


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Không tìm thấy file mô hình '{MODEL_PATH}'!")
        sys.exit(1)

    if not os.path.isdir(TEST_DIR):
        print(f"[ERROR] Không tìm thấy thư mục test '{TEST_DIR}'!")
        sys.exit(1)

    print("[INFO] Đang tải mô hình...")
    model = tf.keras.models.load_model(MODEL_PATH)

    print("[INFO] Đang đọc tập test...")
    images, labels, paths = load_test_set(TEST_DIR, CLASS_FOLDERS)

    if len(images) == 0:
        print("[ERROR] Không đọc được ảnh nào. Kiểm tra lại TEST_DIR/CLASS_FOLDERS.")
        sys.exit(1)

    print(f"[INFO] Tổng số ảnh test: {len(images)}")

    # Tiền xử lý giống lúc train (rescale 1/255)
    x_test = images.astype("float32") / 255.0
    y_true = labels

    print("[INFO] Đang chạy predict trên toàn bộ tập test...")
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # ----- Các chỉ số đánh giá -----
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_FOLDERS.keys()))
    class_names = [CLASS_FOLDERS[k] for k in sorted(CLASS_FOLDERS.keys())]
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    print("\n========== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST ==========")
    print(f"Accuracy tổng thể: {acc * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(report)

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)

    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Accuracy tong the: {acc * 100:.2f}%\n\n")
        f.write("Confusion Matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n\nClassification Report:\n")
        f.write(report)
    print(f"[INFO] Đã lưu báo cáo chi tiết tại: {report_path}")

    # ----- Lưu danh sách ảnh bị model dự đoán sai (để soi lỗi) -----
    misclassified_path = os.path.join(OUTPUT_DIR, "misclassified.txt")
    with open(misclassified_path, "w", encoding="utf-8") as f:
        count = 0
        for path, true_label, pred_label in zip(paths, y_true, y_pred):
            if true_label != pred_label:
                f.write(f"{path}\tTrue={CLASS_FOLDERS[true_label]}\tPred={CLASS_FOLDERS[pred_label]}\n")
                count += 1
    print(f"[INFO] Số ảnh bị phân loại sai: {count} (chi tiết tại {misclassified_path})")


if __name__ == "__main__":
    main()
