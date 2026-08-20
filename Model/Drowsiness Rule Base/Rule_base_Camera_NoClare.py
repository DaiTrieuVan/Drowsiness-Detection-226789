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

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 15  # Số khung hình nhắm mắt liên tiếp để kích hoạt còi báo động

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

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
    print("Không thể mở camera!")
    exit()

print("Đang mở camera. Nhấn 'q' để thoát.")

closed_eyes_counter = 0
last_alarm_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Không thể đọc frame từ camera.")
        break

    # Lật ngược ảnh để thuận mắt (giống soi gương)
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    
    # Chuyển màu sang RGB để làm việc với MediaPipe
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        cv2.putText(frame, "KHONG PHAT HIEN KHUON MAT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        lm = result.face_landmarks[0]
        ear_left  = compute_ear(lm, LEFT_EYE,  w, h)
        ear_right = compute_ear(lm, RIGHT_EYE, w, h)
        ear_avg   = (ear_left + ear_right) / 2.0

        status = "MO" if ear_avg >= EAR_THRESHOLD else "NHAM"
        color  = (0, 255, 0) if status == "MO" else (0, 0, 255)

        # Kiểm tra trạng thái và đếm khung hình nhắm mắt liên tiếp
        if status == "NHAM":
            closed_eyes_counter += 1
            if closed_eyes_counter >= CONSEC_FRAMES:
                # Vẽ khung viền cảnh báo màu đỏ xung quanh màn hình
                cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
                # Hiển thị chữ cảnh báo
                cv2.putText(frame, "CANH BAO: TAI XE BUON NGU!!!", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                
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
                cv2.circle(frame, p, 2, color, -1)
            cv2.polylines(frame, [np.array(pts_px)], True, color, 1)

        # Hiển thị thông tin EAR và Trạng thái lên màn hình
        cv2.putText(frame, f"EAR: {ear_avg:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"MAT: {status}",      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
        cv2.putText(frame, f"Closed Frames: {closed_eyes_counter}/{CONSEC_FRAMES}", (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Detection - press 'q' to quit", frame)
    
    # Nhấn 'q' để thoát
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()