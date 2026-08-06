import numpy as np
import os
import cv2
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

IMG_WIDTH = 64
IMG_HEIGHT = 34

# Đường dẫn tới model đã train sẵn (KHÔNG train lại ở đây)
# LƯU Ý: dùng đường dẫn tuyệt đối để tránh lỗi tìm nhầm thư mục khi chạy file
# từ một vị trí khác (ví dụ chạy trong test_other_dataset/ thay vì thư mục gốc project)
MODEL_PATH = r"D:\duAnPython\TrainAIDetectEYES2\drowiness_fixed.h5"

# Đường dẫn tới dataset mới, dùng để đánh giá cross-dataset (out-of-domain test)
CROSS_DATASET_ROOT = r"D:\duAnPython\Dataset\TestSet"

# Gộp Left/Right vào chung 1 lớp Closed / Open
# 0 = Closed, 1 = Open  (giữ đúng quy ước nhãn như lúc train)
FOLDER_TO_CLASS = {
    "Closed": 0,
    "Opened": 1,
}
CLASS_NAMES = ["Closed", "Open"]


def load_cross_dataset(root_dir):
    """
    Chỉ đọc ảnh để inference, không có bước fit/transform nào ở đây
    -> không có chuyện tham số bị học từ tập này.
    """
    data = []
    for folder_name, class_num in FOLDER_TO_CLASS.items():
        path = os.path.join(root_dir, folder_name)
        print(f"[INFO] Đang đọc '{folder_name}' -> class {class_num} ({CLASS_NAMES[class_num]}) ...")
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


if __name__ == "__main__":

    # STEP 1: Load model đã train — dùng nguyên trạng, không compile lại với dữ liệu mới
    print("--- STEP 1: LOADING TRAINED MODEL ---")
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"[INFO] Đã load model từ: {MODEL_PATH}")

    # STEP 2: Load dataset mới — chỉ để test, không đụng vào train/val
    print("--- STEP 2: LOADING CROSS-DATASET (OUT-OF-DOMAIN TEST) ---")
    raw_data = load_cross_dataset(CROSS_DATASET_ROOT)
    raw_data = np.array(raw_data, dtype=object)

    X_cross = np.array([item[0] for item in raw_data])
    y_cross = np.array([item[1] for item in raw_data])

    print(f"[INFO] Tổng ảnh cross-dataset: {len(X_cross)}")

    if len(X_cross) == 0:
        raise FileNotFoundError(
            f"Không đọc được ảnh nào từ '{CROSS_DATASET_ROOT}'. "
            f"Kiểm tra lại CROSS_DATASET_ROOT có đúng là đường dẫn tuyệt đối "
            f"tới thư mục chứa closedLeftEyes/closedRightEyes/openLeftEyes/openRightEyes hay không."
        )

    print(f"[INFO] Closed: {np.sum(y_cross == 0)}, Open: {np.sum(y_cross == 1)}")

    # STEP 3: Normalize — dùng CHÍNH XÁC cách xử lý giống lúc train (không refit gì cả)
    print("--- STEP 3: PREPROCESSING (giống hệt lúc train) ---")
    X_cross = X_cross.astype("float32") / 255.0
    X_cross = X_cross.reshape(-1, IMG_HEIGHT, IMG_WIDTH, 3)

    # STEP 4: Chỉ predict — KHÔNG fit, KHÔNG train, KHÔNG cập nhật trọng số
    print("--- STEP 4: PREDICTING (inference only, no training) ---")
    y_pred_prob = model.predict(X_cross)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # STEP 5: Đánh giá kết quả out-of-domain
    print("--- STEP 5: CROSS-DATASET EVALUATION ---")
    print("\nConfusion Matrix (Cross-dataset):")
    print(confusion_matrix(y_cross, y_pred))

    print("\nClassification Report (Cross-dataset):")
    print(classification_report(y_cross, y_pred, target_names=CLASS_NAMES))

    acc = np.mean(y_pred == y_cross)
    print(f"\n[SUMMARY] Cross-dataset accuracy: {acc * 100:.2f}%")
    print("[NOTE] Đây là kết quả out-of-domain (dataset khác hoàn toàn với tập train/val/test gốc).")
    print("[NOTE] Không dùng kết quả này để chỉnh lại model — chỉ dùng để báo cáo khả năng tổng quát hóa.")