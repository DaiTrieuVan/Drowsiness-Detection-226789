# -*- coding: utf-8 -*-
"""
Chương trình phát hiện tài xế buồn ngủ dựa trên quy tắc (Rule-based Drowsiness Detection)
Xử lý dữ liệu tuần tự từ tập hợp ảnh (dataset) để mô phỏng lại luồng camera thời gian thực.

Tác giả: Chuyên gia Computer Vision & Kỹ sư AI
"""

import os
import sys
import time
import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist

def shape_to_np(shape, dtype="int"):
    """
    Chuyển đổi đối tượng shape của dlib thành ma trận NumPy chứa tọa độ (x, y) của 68 điểm mốc.
    
    Args:
        shape: Đối tượng chứa các điểm mốc khuôn mặt trả về từ dlib predictor.
        dtype: Kiểu dữ liệu của tọa độ (mặc định là int).
        
    Returns:
        coords: Ma trận NumPy có kích thước (68, 2) chứa tọa độ của các điểm mốc.
    """
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(0, 68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

def eye_aspect_ratio(eye):
    """
    Tính toán Chỉ số Aspect Ratio của mắt (EAR - Eye Aspect Ratio).
    Công thức: EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    Trong đó p1, p2, p3, p4, p5, p6 là 6 điểm mốc của mắt.
    
    Args:
        eye: Ma trận NumPy chứa tọa độ 6 điểm mốc của mắt.
        
    Returns:
        ear: Giá trị EAR tính toán được.
    """
    # Tính khoảng cách Euclidean theo chiều dọc giữa các cặp điểm mốc mắt
    # p2 và p6 (chỉ số 1 và 5), p3 và p5 (chỉ số 2 và 4)
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])

    # Tính khoảng cách Euclidean theo chiều ngang giữa điểm đầu và điểm cuối mắt: p1 và p4 (chỉ số 0 và 3)
    C = dist.euclidean(eye[0], eye[3])

    # Áp dụng công thức EAR
    ear = (A + B) / (2.0 * C)
    return ear

def main():
    # =========================================================================
    # 1. CẤU HÌNH THÔNG SỐ VÀ ĐƯỜNG DẪN DỮ LIỆU
    # =========================================================================
    
    # Biến đường dẫn thư mục dataset ảnh mắt/khuôn mặt được sắp xếp theo thời gian.
    # Mặc định sử dụng thư mục "openraw" sẵn có trong dự án.
    DATASET_DIR = "D:\duAnPython\TrainAIDetectEYES2\dataset\open"  # Bạn có thể đổi thành "closeraw" hoặc đường dẫn thư mục của bạn
    
    # Cho phép ghi đè đường dẫn thư mục dataset từ tham số dòng lệnh nếu có
    if len(sys.argv) > 1:
        DATASET_DIR = sys.argv[1]
    
    # Ngưỡng EAR cố định (dưới ngưỡng này được coi là nhắm mắt)
    EAR_THRESHOLD = 0.25
    
    # Số khung hình nhắm mắt liên tiếp để kích hoạt cảnh báo buồn ngủ
    CONSEC_FRAMES = 20
    
    # Đường dẫn tới file dlib predictor 68 landmarks
    PREDICTOR_PATH = os.path.join("models", "shape_predictor_68_face_landmarks.dat")

    # Kiểm tra sự tồn tại của thư mục dataset
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Thư mục dataset không tồn tại: {DATASET_DIR}")
        sys.exit(1)

    # Kiểm tra sự tồn tại của file predictor dlib
    if not os.path.exists(PREDICTOR_PATH):
        print(f"[ERROR] Không tìm thấy file mô hình tại: {PREDICTOR_PATH}")
        print("Vui lòng tải file 'shape_predictor_68_face_landmarks.dat' vào thư mục models/.")
        sys.exit(1)

    # =========================================================================
    # 2. KHỞI TẠO BỘ PHÁT HIỆN VÀ DỰ ĐOÁN MỐC KHUÔN MẶT
    # =========================================================================
    print("[INFO] Đang tải bộ phát hiện khuôn mặt dlib...")
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(PREDICTOR_PATH)

    # Chỉ số điểm mốc của hai mắt trong mô hình 68 điểm của dlib (0-indexed)
    (rStart, rEnd) = (36, 42)  # Mắt phải (Viewer's left)
    (lStart, lEnd) = (42, 48)  # Mắt trái (Viewer's right)

    # =========================================================================
    # 3. ĐỌC DANH SÁCH ẢNH TỪ THƯ MỤC VÀ SẮP XẾP THEO THỨ TỰ THỜI GIAN
    # =========================================================================
    print(f"[INFO] Đang đọc các tệp ảnh từ thư mục: {DATASET_DIR}")
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    
    # Lấy danh sách tất cả các ảnh và sắp xếp theo tên file để đảm bảo tính tuần tự theo thời gian
    images = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(valid_extensions)]
    images.sort()
    
    if len(images) == 0:
        print(f"[WARNING] Không tìm thấy tệp ảnh hợp lệ nào trong thư mục: {DATASET_DIR}")
        sys.exit(0)
        
    print(f"[INFO] Tìm thấy {len(images)} ảnh. Bắt đầu mô phỏng luồng video...")

    # Khởi tạo biến đếm toàn cục (số khung hình liên tiếp nhắm mắt)
    COUNTER = 0

    # Lặp tuần tự qua từng bức ảnh trong danh sách
    for idx, img_name in enumerate(images):
        img_path = os.path.join(DATASET_DIR, img_name)
        
        # Đọc ảnh bằng OpenCV
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[ERROR] Không thể đọc ảnh: {img_path}")
            continue

        # Chuẩn hóa kích thước khung hình (rộng 640px) để hiển thị đồng đều và tối ưu tốc độ xử lý dlib
        h, w = frame.shape[:2]
        target_width = 640
        ratio = target_width / float(w)
        frame = cv2.resize(frame, (target_width, int(h * ratio)))

        # Chuyển ảnh sang ảnh xám để dlib xử lý
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = np.ascontiguousarray(gray, dtype=np.uint8)

        # Phát hiện các khuôn mặt trong ảnh xám
        rects = detector(gray, 0)

        # Biến phụ trợ lưu giá trị EAR hiện tại để hiển thị
        current_ear = 0.0
        face_detected = False

        if len(rects) > 0:
            face_detected = True
            # Lấy khuôn mặt đầu tiên phát hiện được
            rect = rects[0]
            
            # Dự đoán 68 điểm mốc khuôn mặt
            shape = predictor(gray, rect)
            shape = shape_to_np(shape)

            # Trích xuất tọa độ 6 điểm mốc của mắt trái và mắt phải
            rightEye = shape[rStart:rEnd]
            leftEye = shape[lStart:lEnd]

            # Tính chỉ số EAR cho từng mắt độc lập
            rightEAR = eye_aspect_ratio(rightEye)
            leftEAR = eye_aspect_ratio(leftEye)

            # Chỉ số EAR trung bình của 2 mắt làm giá trị EAR đại diện cho khung hình
            current_ear = (rightEAR + leftEAR) / 2.0

            # Vẽ contour bao quanh mắt (màu xanh lá) để trực quan hóa
            rightHull = cv2.convexHull(rightEye)
            leftHull = cv2.convexHull(leftEye)
            cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)

            # Vẽ các điểm landmarks nhỏ màu vàng lên toàn bộ khuôn mặt
            for (x, y) in shape:
                cv2.circle(frame, (x, y), 2, (0, 255, 255), -1)

            # =================================================================
            # 4. LOGIC QUYẾT ĐỊNH (RULE-BASED)
            # =================================================================
            # Nếu EAR thấp hơn ngưỡng EAR_THRESHOLD -> Có dấu hiệu nhắm mắt (Buồn ngủ/Nháy mắt)
            if current_ear < EAR_THRESHOLD:
                # Tăng biến đếm số khung hình nhắm mắt liên tiếp lên 1 đơn vị
                COUNTER += 1

                # Nếu số khung hình nhắm mắt liên tục đạt hoặc vượt ngưỡng CONSEC_FRAMES
                if COUNTER >= CONSEC_FRAMES:
                    # In thông báo cảnh báo ra cửa sổ Terminal kèm mốc thời gian và chi tiết
                    print(f"[{time.strftime('%X')}] CẢNH BÁO: TÀI XẾ BUỒN NGỦ! (EAR: {current_ear:.3f}, Frames: {COUNTER})")
                    
                    # Vẽ dòng chữ cảnh báo màu đỏ lên góc trên của khung hình
                    cv2.putText(frame, "CANH BAO: TAI XE BUON NGU!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    
                    # Vẽ một khung viền màu đỏ đậm bao quanh ảnh để nhấn mạnh mức độ nguy hiểm
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 5)
            else:
                # CƠ CHẾ RESET BỘ ĐẾM:
                # Khi tài xế mở mắt ra (EAR >= EAR_THRESHOLD), biến đếm COUNTER lập tức được đưa về 0.
                # Điều này giúp loại trừ các trường hợp nháy mắt tự nhiên (blink) không phải buồn ngủ,
                # và chỉ báo động khi có hành vi nhắm mắt lâu và liên tục (nhắm mắt kéo dài).
                COUNTER = 0

        else:
            # Trường hợp không tìm thấy khuôn mặt trong khung hình:
            # Tùy chọn: Ta có thể giữ nguyên bộ đếm hoặc reset bộ đếm để tránh báo động giả
            # khi tài xế quay đầu hoặc cảm biến bị che khuất tạm thời. Ở đây ta reset bộ đếm.
            COUNTER = 0
            cv2.putText(frame, "KHONG PHAT HIEN KHUON MAT", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 165, 255), 2)

        # =========================================================================
        # 5. HIỂN THỊ THÔNG TIN VÀ ĐẦU RA TRÊN KHUNG HÌNH
        # =========================================================================
        
        # Hiển thị thông tin chỉ số EAR hiện tại
        ear_text = f"EAR: {current_ear:.3f}" if face_detected else "EAR: N/A"
        cv2.putText(frame, f"{ear_text} (Nguong: {EAR_THRESHOLD})", (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Hiển thị số khung hình nhắm mắt tích lũy liên tiếp hiện tại
        cv2.putText(frame, f"Frames nham mat: {COUNTER}/{CONSEC_FRAMES}", (10, frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Hiển thị tên file ảnh hiện tại đang mô phỏng
        cv2.putText(frame, f"File: {img_name}", (10, frame.shape[0] - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Mở cửa sổ OpenCV hiển thị khung hình kết quả
        cv2.imshow("Rule-based Drowsiness Detection (Dataset Simulation)", frame)

        # Tạo một khoảng trễ nhỏ giữa các ảnh (ví dụ: 100ms) để mắt người dùng có thể theo dõi logic chạy.
        # Nhấn phím 'q' trên bàn phím để dừng luồng xử lý và thoát chương trình bất cứ lúc nào.
        key = cv2.waitKey(100) & 0xFF
        if key == ord("q"):
            print("[INFO] Đã nhấn 'q'. Dừng chương trình...")
            break

    # Đóng tất cả các cửa sổ OpenCV sau khi chạy xong
    cv2.destroyAllWindows()
    print("[INFO] Đã xử lý xong luồng ảnh dataset.")

if __name__ == "__main__":
    main()
