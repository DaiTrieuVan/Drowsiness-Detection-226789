# -*- coding: utf-8 -*-
"""
Chương trình kiểm thử mô hình CNN (drowiness_new6.h5) phát hiện buồn ngủ qua Webcam.
Cắt vùng mắt theo thời gian thực và phân loại bằng mô hình Deep Learning.

Tác giả: Chuyên gia Computer Vision & Kỹ sư AI
"""

import os
import sys
import time

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import cv2
import dlib
import numpy as np
import tensorflow as tf


# Kích thước ảnh đầu vào mô hình CNN
IMG_WIDTH = 64
IMG_HEIGHT = 34

def shape_to_np(shape, dtype="int"):
    """Chuyển đổi đối tượng shape của dlib thành mảng NumPy (68, 2)."""
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(0, 68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

def crop_eye_region(img, eye_pts, padding_ratio=1.5):
    """
    Cắt ảnh vùng mắt từ khuôn mặt và resize về kích thước 64x34 chuẩn của mô hình.
    Đồng bộ chính xác logic với drowsiness_data_prep.py.
    """
    x_pts = [pt[0] for pt in eye_pts]
    y_pts = [pt[1] for pt in eye_pts]
    
    x_min, x_max = min(x_pts), max(x_pts)
    y_min, y_max = min(y_pts), max(y_pts)
    
    eye_width = x_max - x_min
    center_x = int((x_min + x_max) / 2)
    center_y = int((y_min + y_max) / 2)
    
    # Tính kích thước crop theo tỷ lệ 64:34
    crop_w = int(eye_width * padding_ratio)
    crop_h = int(crop_w * 34.0 / 64.0)
    
    x1 = max(0, int(center_x - crop_w / 2))
    x2 = min(img.shape[1], int(center_x + crop_w / 2))
    y1 = max(0, int(center_y - crop_h / 2))
    y2 = min(img.shape[0], int(center_y + crop_h / 2))
    
    eye_crop = img[y1:y2, x1:x2]
    if eye_crop.size == 0 or eye_crop.shape[0] == 0 or eye_crop.shape[1] == 0:
        return None
        
    eye_resized = cv2.resize(eye_crop, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_CUBIC)
    return eye_resized

def preprocess_eye_for_model(eye_img, target_h, target_w, target_c):
    """
    Tiền xử lý ảnh vùng mắt phù hợp với cấu hình đầu vào của mô hình:
    - Resize về kích thước chuẩn (target_w, target_h)
    - Chuyển đổi hệ màu (Grayscale 1 kênh hoặc RGB/BGR 3 kênh) theo đúng kiến trúc mô hình
    - Chuẩn hóa giá trị pixel về [0, 1]
    - Thêm batch dimension để sẵn sàng đưa vào model.predict()
    """
    if eye_img is None:
        return None
        
    # Đảm bảo đúng kích thước (target_w, target_h)
    if eye_img.shape[0] != target_h or eye_img.shape[1] != target_w:
        resized = cv2.resize(eye_img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    else:
        resized = eye_img.copy()

    if target_c == 1:
        # Chuyển đổi sang ảnh xám (Grayscale) cho các model V1 -> V10
        if len(resized.shape) == 3 and resized.shape[2] == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        elif len(resized.shape) == 3 and resized.shape[2] == 1:
            gray = resized[:, :, 0]
        else:
            gray = resized
        normalized = gray.astype("float32") / 255.0
        # Shape: (1, target_h, target_w, 1)
        inp = np.expand_dims(normalized, axis=(0, -1))
    else:
        # Ảnh màu 3 kênh cho model V0
        if len(resized.shape) == 2 or (len(resized.shape) == 3 and resized.shape[2] == 1):
            color = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        else:
            color = resized
        normalized = color.astype("float32") / 255.0
        # Shape: (1, target_h, target_w, 3)
        inp = np.expand_dims(normalized, axis=0)

    return inp


def main():
    # -------------------------------------------------------------------------
    # Cấu hình đường dẫn mô hình và dlib
    # -------------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))

    # Đường dẫn mô hình mặc định (có thể đổi sang bất kỳ model nào từ V0 đến V10)
    # Ví dụ:
    # - V10 Ultimate: os.path.join(project_root, "Kết quả train", "V10_UltimateHybrid", "drowiness_v10_ultimate.h5")
    # - V4 Batch16:  os.path.join(project_root, "Kết quả train", "V4_BatchSize16_Dropout03", "drowiness_v4_batch16.h5")
    # - V0 Baseline: os.path.join(project_root, "Kết quả train", "V0_Baseline_RGB", "drowiness_v0_baseline.h5")
    model_path = os.path.join(project_root, "Kết quả train", "V10_UltimateHybrid", "drowiness_v10_ultimate.h5")
    predictor_path = os.path.join(project_root, "models", "shape_predictor_68_face_landmarks.dat")
    
    # Số khung hình liên tiếp nhắm cả hai mắt để đưa ra cảnh báo buồn ngủ
    CONSEC_FRAMES_ALERT = 15
    counter = 0

    # Kiểm tra sự tồn tại của các file mô hình
    if not os.path.exists(model_path):
        print(f"[ERROR] Không tìm thấy file mô hình '{model_path}'!")
        print("Vui lòng kiểm tra lại đường dẫn mô hình hoặc chạy huấn luyện trước.")
        sys.exit(1)

    if not os.path.exists(predictor_path):
        print(f"[ERROR] Không tìm thấy file dlib landmarks '{predictor_path}'!")
        sys.exit(1)

    # 1. Tải mô hình CNN phân loại mắt nhắm/mở
    print(f"[INFO] Đang tải mô hình CNN Keras từ: {model_path} ...")
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        print("[INFO] Đã tải mô hình thành công.")
    except Exception as e:
        print(f"[ERROR] Lỗi khi tải mô hình CNN: {e}")
        sys.exit(1)

    # Tự động trích xuất kích thước đầu vào và số kênh màu từ mô hình
    input_shape = model.input_shape
    print(f"[INFO] Cấu hình đầu vào của Model (input_shape): {input_shape}")
    
    if len(input_shape) == 4:
        target_h = input_shape[1] if input_shape[1] is not None else 34
        target_w = input_shape[2] if input_shape[2] is not None else 64
        target_c = input_shape[3] if input_shape[3] is not None else 1
    elif len(input_shape) == 3:
        target_h = input_shape[1] if input_shape[1] is not None else 34
        target_w = input_shape[2] if input_shape[2] is not None else 64
        target_c = 1
    else:
        target_h, target_w, target_c = 34, 64, 1

    color_mode = "Grayscale (1 kênh)" if target_c == 1 else "Color BGR (3 kênh)"
    print(f"[INFO] -> Model yêu cầu: Kích thước ({target_w}x{target_h}), Hệ màu: {color_mode}")

    # 2. Khởi tạo dlib detector và predictor
    print("[INFO] Đang tải bộ dò khuôn mặt dlib...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(predictor_path)

    # Vị trí các điểm mốc cho mắt phải (36->41) và mắt trái (42->47)
    (rStart, rEnd) = (36, 42)
    (lStart, lEnd) = (42, 48)

    # 3. Khởi động Webcam (Dùng cv2.CAP_DSHOW để sửa lỗi Windows MSMF -1072875772)
    print("[INFO] Đang mở Webcam...")
    cap = None
    for cam_idx in [0, 1, 2]:
        for api in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            temp_cap = cv2.VideoCapture(cam_idx, api)
            if temp_cap.isOpened():
                ret, test_frame = temp_cap.read()
                if ret and test_frame is not None:
                    cap = temp_cap
                    print(f"[INFO] Kết nối Webcam thành công (Index: {cam_idx})")
                    break
                temp_cap.release()
        if cap is not None:
            break

    if cap is None or not cap.isOpened():
        print("[ERROR] Không thể truy cập Webcam! Vui lòng kiểm tra xem có ứng dụng khác (Zoom, Teams, Camera) đang dùng camera không.")
        sys.exit(1)

    time.sleep(0.5)
    print("[INFO] Bắt đầu nhận diện. Nhấn 'q' để thoát.")

    consec_fail = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            consec_fail += 1
            if consec_fail > 10:
                print("[WARNING] Thất bại liên tiếp khi đọc khung hình từ Webcam. Dừng chương trình.")
                break
            time.sleep(0.05)
            continue
        consec_fail = 0

        # Chuẩn hóa kích thước khung hình hiển thị
        height, width = frame.shape[:2]
        target_width = 640
        ratio = target_width / float(width)
        display_frame = cv2.resize(frame, (target_width, int(height * ratio)))
        
        # Chuyển sang ảnh xám để dò khuôn mặt
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)

        left_status = "N/A"
        right_status = "N/A"
        left_conf = 0.0
        right_conf = 0.0
        
        if len(rects) > 0:
            # Lấy khuôn mặt đầu tiên phát hiện được
            rect = rects[0]
            shape = predictor(gray, rect)
            shape_pts = shape_to_np(shape)

            # Lấy các điểm mốc cho hai mắt
            right_eye_pts = shape_pts[rStart:rEnd]
            left_eye_pts = shape_pts[lStart:lEnd]

            # Cắt ảnh vùng mắt trái và mắt phải
            left_eye_img = crop_eye_region(display_frame, left_eye_pts)
            right_eye_img = crop_eye_region(display_frame, right_eye_pts)

            is_left_closed = False
            is_right_closed = False

            if left_eye_img is not None:
                # Tiền xử lý tự động theo shape của model
                left_inp = preprocess_eye_for_model(left_eye_img, target_h, target_w, target_c)
                
                pred_l = model.predict(left_inp, verbose=0)[0]
                pred_l_class = np.argmax(pred_l) # 0: Closed, 1: Open
                left_conf = float(pred_l[pred_l_class]) * 100
                left_status = "CLOSED" if pred_l_class == 0 else "OPEN"
                is_left_closed = (pred_l_class == 0)

                # Vẽ ảnh mắt trái thu nhỏ lên góc trên màn hình để theo dõi trực quan
                display_frame[10:10+34, 10:10+64] = left_eye_img
                cv2.rectangle(display_frame, (10, 10), (10+64, 10+34), (0, 255, 0), 1)
                cv2.putText(display_frame, f"L: {left_status} ({left_conf:.0f}%)", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if not is_left_closed else (0, 0, 255), 1)

            if right_eye_img is not None:
                # Tiền xử lý tự động theo shape của model
                right_inp = preprocess_eye_for_model(right_eye_img, target_h, target_w, target_c)
                
                pred_r = model.predict(right_inp, verbose=0)[0]
                pred_r_class = np.argmax(pred_r)
                right_conf = float(pred_r[pred_r_class]) * 100
                right_status = "CLOSED" if pred_r_class == 0 else "OPEN"
                is_right_closed = (pred_r_class == 0)

                # Vẽ ảnh mắt phải thu nhỏ lên góc trên màn hình
                display_frame[10:10+34, 110:110+64] = right_eye_img
                cv2.rectangle(display_frame, (110, 10), (110+64, 10+34), (0, 255, 0), 1)
                cv2.putText(display_frame, f"R: {right_status} ({right_conf:.0f}%)", (110, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if not is_right_closed else (0, 0, 255), 1)

            # Vẽ các điểm landmarks xung quanh khuôn mặt và mắt
            for (x, y) in shape_pts:
                cv2.circle(display_frame, (x, y), 1, (0, 255, 255), -1)
            
            # Vẽ đường viền quanh mắt
            cv2.drawContours(display_frame, [cv2.convexHull(left_eye_pts)], -1, (0, 255, 0), 1)
            cv2.drawContours(display_frame, [cv2.convexHull(right_eye_pts)], -1, (0, 255, 0), 1)

            # Đánh giá trạng thái nhắm cả hai mắt
            if is_left_closed and is_right_closed:
                counter += 1
                if counter >= CONSEC_FRAMES_ALERT:
                    cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU!", (150, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    # Vẽ viền cảnh báo màu đỏ
                    cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], display_frame.shape[0]), (0, 0, 255), 6)
            else:
                counter = 0

            # Hiển thị thông số đếm ngược lên màn hình
            cv2.putText(display_frame, f"Frames nham mat: {counter}/{CONSEC_FRAMES_ALERT}", (200, display_frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        else:
            counter = 0
            cv2.putText(display_frame, "KHONG PHAT HIEN KHUON MAT", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

        # Hiển thị trạng thái chung của hai mắt
        cv2.putText(display_frame, f"Left Eye: {left_status}", (10, display_frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if left_status == "OPEN" else (0, 0, 255), 1)
        cv2.putText(display_frame, f"Right Eye: {right_status}", (10, display_frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if right_status == "OPEN" else (0, 0, 255), 1)

        # Hiển thị cửa sổ OpenCV
        cv2.imshow("Webcam CNN Eye Drowsiness Detector Test", display_frame)

        # Nhấn phím 'q' để dừng kiểm thử
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Đã giải phóng camera và đóng cửa sổ thành công.")

if __name__ == "__main__":
    main()
