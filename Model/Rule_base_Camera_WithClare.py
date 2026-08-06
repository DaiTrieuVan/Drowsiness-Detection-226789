import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import winsound
import threading

# Dùng API mới: mediapipe.tasks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

EAR_THRESHOLD = 0.20
CONSEC_FRAMES = 15  # Số khung hình nhắm mắt liên tiếp để kích hoạt còi báo động

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def apply_clahe_color(frame, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Áp dụng CLAHE lên kênh L (Lightness) của hệ màu LAB để cải thiện độ tương phản cục bộ."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# Download model: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
base_options = mp_python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

# Khởi động webcam (0 là cam mặc định của laptop)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Khong the mo camera!")
    exit()

window_name = "Detection - press 'q' to quit"
cv2.namedWindow(window_name)
# Khởi tạo giá trị trackbar: 100 tương ứng với độ lệch 0 (offset = val - 100, phạm vi từ -100 đến 100)
cv2.createTrackbar("Brightness", window_name, 100, 200, lambda x: None)

print("Dang mo camera. Nhan 'c' de BAT/TAT CLAHE. Nhan 'q' de thoat.")
print("Nhan '+' de tang do sang, '-' de giam do sang (hoac keo thanh cuon trackbar).")

closed_eyes_counter = 0
last_alarm_time = 0
use_clahe = True  # Mặc định bật CLAHE
brightness_offset = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Khong the doc frame tu camera.")
        break

    frame = cv2.flip(frame, 1)
    
    trackbar_val = cv2.getTrackbarPos("Brightness", window_name)
    if trackbar_val != -1:
        brightness_offset = trackbar_val - 100

    
    if brightness_offset != 0:
        frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=brightness_offset)
    

    if use_clahe:
        display_frame = apply_clahe_color(frame)
    else:
        display_frame = frame.copy()

    h, w = display_frame.shape[:2]
    
    img_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)

    clahe_text = "CLAHE: ON (c: toggle)" if use_clahe else "CLAHE: OFF (c: toggle)"
    clahe_color = (0, 255, 255) if use_clahe else (200, 200, 200)
    cv2.putText(display_frame, clahe_text, (w - 260, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, clahe_color, 2)

    brightness_text = f"Brightness: {brightness_offset:+} (Keys: +/-)"
    cv2.putText(display_frame, brightness_text, (w - 260, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if not result.face_landmarks:
        cv2.putText(display_frame, "KHONG PHAT HIEN KHUON MAT", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        lm = result.face_landmarks[0]
        ear_left  = compute_ear(lm, LEFT_EYE,  w, h)
        ear_right = compute_ear(lm, RIGHT_EYE, w, h)
        ear_avg   = (ear_left + ear_right) / 2.0

        status = "MO" if ear_avg >= EAR_THRESHOLD else "NHAM"
        color  = (0, 255, 0) if status == "MO" else (0, 0, 255)

        if status == "NHAM":
            closed_eyes_counter += 1
            if closed_eyes_counter >= CONSEC_FRAMES:
                # Vẽ khung viền cảnh báo màu đỏ xung quanh màn hình
                cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 10)
                # Hiển thị chữ cảnh báo
                cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU!!!", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                
                # Phát tiếng bip cảnh báo bằng winsound trong thread phụ để tránh đơ camera
                current_time = time.time()
                if current_time - last_alarm_time > 1.0:  # Giới hạn phát beep 1 lần/giây
                    last_alarm_time = current_time
                    threading.Thread(target=lambda: winsound.Beep(1000, 500), daemon=True).start()
        else:
            closed_eyes_counter = 0

        # Vẽ đường viền mắt và các điểm mốc
        for eye_pts in [LEFT_EYE, RIGHT_EYE]:
            pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
            for p in pts_px:
                cv2.circle(display_frame, p, 2, color, -1)
            cv2.polylines(display_frame, [np.array(pts_px)], True, color, 1)

        # Hiển thị thông tin EAR và Trạng thái lên màn hình
        cv2.putText(display_frame, f"EAR: {ear_avg:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(display_frame, f"MAT: {status}",      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
        cv2.putText(display_frame, f"Closed Frames: {closed_eyes_counter}/{CONSEC_FRAMES}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow(window_name, display_frame)
    
    # Đọc phím nhấn
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        use_clahe = not use_clahe
    elif key == ord('+') or key == ord('='):
        current_val = cv2.getTrackbarPos("Brightness", window_name)
        if current_val != -1 and current_val < 200:
            cv2.setTrackbarPos("Brightness", window_name, min(200, current_val + 10))
    elif key == ord('-') or key == ord('_'):
        current_val = cv2.getTrackbarPos("Brightness", window_name)
        if current_val != -1 and current_val > 0:
            cv2.setTrackbarPos("Brightness", window_name, max(0, current_val - 10))

# Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()