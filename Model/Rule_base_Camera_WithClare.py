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

CONSEC_FRAMES_EYE = 15           # Số khung hình nhắm mắt liên tiếp để kích hoạt báo động buồn ngủ
CONSEC_FRAMES_YAWN = 20          # Số khung hình mở miệng rộng liên tiếp để tính là 1 lần ngáp (dài hơn EAR vì ngáp giữ lâu hơn chớp/nhắm mắt)

CALIBRATION_FRAMES = 60          # ~2s ở 30fps, có thể tăng 90-100 cho ổn định hơn
EAR_THRESHOLD_RATIO = 0.75       # eye_threshold = baseline_ear * ratio (0.7-0.8, cần tune thực nghiệm)
MAR_THRESHOLD_RATIO = 2.2        # mar_threshold = baseline_mar (miệng ngậm) * ratio (2.0-2.5, cần tune thực nghiệm)

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# Landmark miệng: khóe trái/phải (61, 291), môi trên/dưới mép trong (13, 14)
MOUTH = [61, 291, 13, 14]


def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)


def compute_mar(landmarks, mouth_indices, w, h):
    """MAR = khoảng cách mở miệng theo chiều dọc / chiều rộng miệng theo chiều ngang."""
    left, right, top, bottom = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
    vertical = distance.euclidean(top, bottom)
    horizontal = distance.euclidean(left, right)
    return vertical / horizontal


def apply_clahe_color(frame, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Áp dụng CLAHE lên kênh L (Lightness) của hệ màu LAB để cải thiện độ tương phản cục bộ."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def get_ear_mar_from_frame(detector, frame_bgr):
    """Trả về (ear_avg, mar, landmarks) hoặc None nếu không phát hiện khuôn mặt."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None

    lm = result.face_landmarks[0]
    ear_left = compute_ear(lm, LEFT_EYE, w, h)
    ear_right = compute_ear(lm, RIGHT_EYE, w, h)
    ear_avg = (ear_left + ear_right) / 2.0
    mar = compute_mar(lm, MOUTH, w, h)
    return ear_avg, mar, lm


def calibrate_baseline(detector, cap, calibration_frames=CALIBRATION_FRAMES):
    """
    Pha calibration: yêu cầu người dùng nhìn thẳng camera, mắt mở bình thường,
    miệng ngậm bình thường (không nói chuyện) trong vài giây, để tính baseline
    EAR và MAR riêng cho từng người.
    """
    ear_samples = []
    mar_samples = []
    print(f"[Calibration] Nhin thang camera, mat mo va mieng ngam binh thuong ({calibration_frames} frames)...")

    while len(ear_samples) < calibration_frames:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        enhanced = apply_clahe_color(frame)  # calibrate trên ảnh đã CLAHE để đồng nhất điều kiện với lúc detect

        out = get_ear_mar_from_frame(detector, enhanced)
        display = enhanced.copy()

        if out is not None:
            ear_avg, mar, _ = out
            ear_samples.append(ear_avg)
            mar_samples.append(mar)
            cv2.putText(display, f"Calibrating... {len(ear_samples)}/{calibration_frames}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
            cv2.putText(display, f"EAR: {ear_avg:.3f}  MAR: {mar:.3f}",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        else:
            cv2.putText(display, "Khong phat hien khuon mat, giu mat huong camera",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

        cv2.imshow("Calibration - EAR & MAR baseline", display)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC de huy giua chung
            break

    cv2.destroyWindow("Calibration - EAR & MAR baseline")

    if len(ear_samples) == 0:
        raise RuntimeError("Khong thu duoc mau nao trong qua trinh calibration.")

    # Median thay vi mean de han che nhieu (chop mat, mim mieng thoang qua) lam lech baseline
    baseline_ear = float(np.median(ear_samples))
    baseline_mar = float(np.median(mar_samples))
    eye_threshold = baseline_ear * EAR_THRESHOLD_RATIO
    yawn_threshold = baseline_mar * MAR_THRESHOLD_RATIO

    print(f"[Calibration] Baseline EAR = {baseline_ear:.4f} -> eye_threshold = {eye_threshold:.4f}")
    print(f"[Calibration] Baseline MAR = {baseline_mar:.4f} -> yawn_threshold = {yawn_threshold:.4f}")

    return baseline_ear, eye_threshold, baseline_mar, yawn_threshold


def draw_ear_gauge(img, ear_avg, baseline_ear, threshold, x=20, y=220, width=250, height=20, ear_max=0.45):
    """Vạch vàng = baseline, vạch cam = threshold, chấm tròn = giá trị hiện tại."""
    def val_to_x(value, vmax):
        ratio = np.clip(value / vmax, 0, 1)
        return int(x + ratio * width)

    cv2.rectangle(img, (x, y), (x + width, y + height), (60, 60, 60), 1)

    thr_x = val_to_x(threshold, ear_max)
    cv2.rectangle(img, (x, y), (thr_x, y + height), (0, 0, 120), -1)

    base_x = val_to_x(baseline_ear, ear_max)
    cv2.line(img, (base_x, y - 5), (base_x, y + height + 5), (255, 255, 0), 2)

    thr_x2 = val_to_x(threshold, ear_max)
    cv2.line(img, (thr_x2, y - 5), (thr_x2, y + height + 5), (0, 165, 255), 2)

    cur_x = val_to_x(ear_avg, ear_max)
    marker_color = (0, 200, 0) if ear_avg >= threshold else (0, 0, 220)
    cv2.circle(img, (cur_x, y + height // 2), 6, marker_color, -1)
    cv2.putText(img, "EAR gauge", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


# Download model: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
MODEL_PATH = r"D:\duAnPython\TrainAIDetectEYES2\face_landmarker.task"
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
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
cv2.createTrackbar("Brightness", window_name, 100, 200, lambda x: None)

# Bước 1: Calibration để lấy baseline + threshold riêng cho người đang ngồi trước camera (cả EAR lẫn MAR)
baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap)

print("Dang mo camera. Nhan 'c' de BAT/TAT CLAHE. Nhan 'r' de calibrate lai. Nhan 'q' de thoat.")
print("Nhan '+' de tang do sang, '-' de giam do sang (hoac keo thanh cuon trackbar).")

closed_eyes_counter = 0
yawn_counter = 0
yawn_count_total = 0
last_alarm_time = 0
last_yawn_alarm_time = 0
was_yawning = False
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
        mar       = compute_mar(lm, MOUTH, w, h)

        # --- Xử lý cảnh báo mắt nhắm ---
        eye_status = "MO" if ear_avg >= eye_threshold else "NHAM"
        eye_color  = (0, 255, 0) if eye_status == "MO" else (0, 0, 255)

        if eye_status == "NHAM":
            closed_eyes_counter += 1
            if closed_eyes_counter >= CONSEC_FRAMES_EYE:
                cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 10)
                cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU!!!", (20, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

                current_time = time.time()
                if current_time - last_alarm_time > 1.0:  # Gioi han phat beep 1 lan/giay
                    last_alarm_time = current_time
                    threading.Thread(target=lambda: winsound.Beep(1000, 500), daemon=True).start()
        else:
            closed_eyes_counter = 0

        # --- Xử lý phát hiện ngáp (MAR) ---
        is_yawning_frame = mar >= yawn_threshold
        mouth_color = (0, 165, 255) if is_yawning_frame else (0, 255, 0)

        if is_yawning_frame:
            yawn_counter += 1
            if yawn_counter >= CONSEC_FRAMES_YAWN:
                cv2.putText(display_frame, "PHAT HIEN NGAP - DAU HIEU BUON NGU SOM", (20, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 3)

                current_time = time.time()
                if current_time - last_yawn_alarm_time > 1.5:  # Beep tan so khac de phan biet voi canh bao mat
                    last_yawn_alarm_time = current_time
                    threading.Thread(target=lambda: winsound.Beep(600, 400), daemon=True).start()

                if not was_yawning:  # chỉ đếm 1 lần mỗi chu kỳ ngáp, không đếm từng frame
                    yawn_count_total += 1
                was_yawning = True
        else:
            yawn_counter = 0
            was_yawning = False

        # --- Vẽ landmark mắt ---
        for eye_pts in [LEFT_EYE, RIGHT_EYE]:
            pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
            for p in pts_px:
                cv2.circle(display_frame, p, 2, eye_color, -1)
            cv2.polylines(display_frame, [np.array(pts_px)], True, eye_color, 1)

        # --- Vẽ landmark miệng ---
        mouth_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in MOUTH]
        for p in mouth_pts:
            cv2.circle(display_frame, p, 2, mouth_color, -1)

        # --- Hiển thị thông tin ---
        cv2.putText(display_frame, f"EAR: {ear_avg:.3f} (nguong: {eye_threshold:.3f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)
        cv2.putText(display_frame, f"MAT: {eye_status}",      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, eye_color, 2)
        cv2.putText(display_frame, f"Closed Frames: {closed_eyes_counter}/{CONSEC_FRAMES_EYE}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_color, 2)

        cv2.putText(display_frame, f"MAR: {mar:.3f} (nguong: {yawn_threshold:.3f})", (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
        cv2.putText(display_frame, f"Yawn Frames: {yawn_counter}/{CONSEC_FRAMES_YAWN}  | So lan ngap: {yawn_count_total}", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mouth_color, 2)

        cv2.putText(display_frame, f"Baseline EAR/MAR: {baseline_ear:.3f} / {baseline_mar:.3f} (r: calibrate lai)", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

        draw_ear_gauge(display_frame, ear_avg, baseline_ear, eye_threshold)

    cv2.imshow(window_name, display_frame)

    # Đọc phím nhấn
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        use_clahe = not use_clahe
    elif key == ord('r'):
        # Calibrate lại giữa chừng, ví dụ đổi người lái hoặc điều kiện ánh sáng thay đổi nhiều
        baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap)
        closed_eyes_counter = 0
        yawn_counter = 0
        yawn_count_total = 0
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