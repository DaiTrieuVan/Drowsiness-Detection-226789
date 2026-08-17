import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import winsound
import threading
from dataclasses import dataclass, field

# Dùng API mới: mediapipe.tasks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# =============================================================================
# CENTRAL CONFIGURATION AREA (STORY 1)
# =============================================================================
@dataclass
class DrowsinessConfig:
    """
    Tập trung toàn bộ threshold, duration, trọng số và cấu hình cho hệ thống.
    Giúp việc tuning và phát triển các luật (rules) mới trở nên dễ dàng.
    """
    # -------------------------------------------------------------------------
    # 1. Model & Landmark Indices Config
    # -------------------------------------------------------------------------
    model_path: str = r"D:\duAnPython\TrainAIDetectEYES2\face_landmarker.task"
    left_eye: list[int] = field(default_factory=lambda: [362, 385, 387, 263, 373, 380])
    right_eye: list[int] = field(default_factory=lambda: [33, 160, 158, 133, 153, 144])
    # Landmark miệng: khóe trái/phải (61, 291), môi trên/dưới mép trong (13, 14)
    mouth: list[int] = field(default_factory=lambda: [61, 291, 13, 14])

    # -------------------------------------------------------------------------
    # 2. Calibration Config
    # -------------------------------------------------------------------------
    calibration_frames: int = 60          # ~2s ở 30fps
    ear_threshold_ratio: float = 0.75     # eye_threshold = baseline_ear * ratio
    mar_threshold_ratio: float = 2.2      # yawn_threshold = baseline_mar * ratio

    # -------------------------------------------------------------------------
    # 3. Eye & EAR Detection Rule Config
    # -------------------------------------------------------------------------
    consec_frames_eye: int = 15           # Số frame nhắm mắt liên tiếp để kích hoạt báo động
    ear_alarm_cooldown_sec: float = 1.0   # Giới hạn tần suất phát chuông báo nhắm mắt (giây)

    # -------------------------------------------------------------------------
    # 4. Mouth & MAR / Yawn Rule Config
    # -------------------------------------------------------------------------
    consec_frames_yawn: int = 20          # Số frame mở miệng rộng liên tiếp để tính 1 lượt ngáp
    yawn_alarm_cooldown_sec: float = 1.5  # Giới hạn tần suất phát chuông báo ngáp (giây)
    yawn_duration_sec: float = 2.5        # Thời gian duy trì ngáp tối thiểu để ghi nhận ngáp sâu

    # -------------------------------------------------------------------------
    # 5. PERCLOS Config (Chuẩn bị cho Story tiếp theo)
    # -------------------------------------------------------------------------
    perclos_window_frames: int = 150      # Cửa sổ quan sát PERCLOS (~5s ở 30fps)
    perclos_threshold: float = 0.20       # Ngưỡng PERCLOS (>20% thời gian nhắm mắt)

    # -------------------------------------------------------------------------
    # 6. Head Pose Config (Chuẩn bị cho Story tiếp theo)
    # -------------------------------------------------------------------------
    head_pitch_threshold: float = 20.0    # Ngưỡng góc cúi đầu (độ)
    head_down_duration_sec: float = 2.0   # Thời gian cúi đầu liên tiếp (giây)

    # -------------------------------------------------------------------------
    # 7. Drowsiness Score & Weights Config (Chuẩn bị cho Story tiếp theo)
    # -------------------------------------------------------------------------
    weight_ear: float = 0.35
    weight_perclos: float = 0.30
    weight_mar: float = 0.20
    weight_head_pose: float = 0.15
    drowsy_score_warning: float = 0.50    # Ngưỡng cảnh báo nhẹ
    drowsy_score_alert: float = 0.70      # Ngưỡng báo động nguy hiểm

    # -------------------------------------------------------------------------
    # 8. Image Processing & Audio UI Config
    # -------------------------------------------------------------------------
    use_clahe_default: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    beep_eye_freq: int = 1000
    beep_eye_dur_ms: int = 500
    beep_yawn_freq: int = 600
    beep_yawn_dur_ms: int = 400


# Khởi tạo bản ghi cấu hình mặc định cho hệ thống
CONFIG = DrowsinessConfig()


# =============================================================================
# CORE UTILITY FUNCTIONS
# =============================================================================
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


def apply_clahe_color(frame, config: DrowsinessConfig = CONFIG):
    """Áp dụng CLAHE lên kênh L (Lightness) của hệ màu LAB để cải thiện độ tương phản cục bộ."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def get_ear_mar_from_frame(detector, frame_bgr, config: DrowsinessConfig = CONFIG):
    """Trả về (ear_avg, mar, landmarks) hoặc None nếu không phát hiện khuôn mặt."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None

    lm = result.face_landmarks[0]
    ear_left = compute_ear(lm, config.left_eye, w, h)
    ear_right = compute_ear(lm, config.right_eye, w, h)
    ear_avg = (ear_left + ear_right) / 2.0
    mar = compute_mar(lm, config.mouth, w, h)
    return ear_avg, mar, lm


def calibrate_baseline(detector, cap, config: DrowsinessConfig = CONFIG):
    """
    Pha calibration: yêu cầu người dùng nhìn thẳng camera, mắt mở bình thường,
    miệng ngậm bình thường (không nói chuyện) trong vài giây, để tính baseline
    EAR và MAR riêng cho từng người.
    """
    ear_samples = []
    mar_samples = []
    print(f"[Calibration] Nhin thang camera, mat mo va mieng ngam binh thuong ({config.calibration_frames} frames)...")

    while len(ear_samples) < config.calibration_frames:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        enhanced = apply_clahe_color(frame, config)  # calibrate trên ảnh đã CLAHE để đồng nhất điều kiện với lúc detect

        out = get_ear_mar_from_frame(detector, enhanced, config)
        display = enhanced.copy()

        if out is not None:
            ear_avg, mar, _ = out
            ear_samples.append(ear_avg)
            mar_samples.append(mar)
            cv2.putText(display, f"Calibrating... {len(ear_samples)}/{config.calibration_frames}",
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
    eye_threshold = baseline_ear * config.ear_threshold_ratio
    yawn_threshold = baseline_mar * config.mar_threshold_ratio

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


# =============================================================================
# MAIN APPLICATION LOOP
# =============================================================================
def main(config: DrowsinessConfig = CONFIG):
    base_options = mp_python.BaseOptions(model_asset_path=config.model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Khởi động webcam (0 là cam mặc định của laptop)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Khong the mo camera!")
        return

    window_name = "Detection - press 'q' to quit"
    cv2.namedWindow(window_name)
    cv2.createTrackbar("Brightness", window_name, 100, 200, lambda x: None)

    # Bước 1: Calibration để lấy baseline + threshold riêng cho người đang ngồi trước camera (cả EAR lẫn MAR)
    baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap, config)

    print("Dang mo camera. Nhan 'c' de BAT/TAT CLAHE. Nhan 'r' de calibrate lai. Nhan 'q' de thoat.")
    print("Nhan '+' de tang do sang, '-' de giam do sang (hoac keo thanh cuon trackbar).")

    closed_eyes_counter = 0
    yawn_counter = 0
    yawn_count_total = 0
    last_alarm_time = 0
    last_yawn_alarm_time = 0
    was_yawning = False
    use_clahe = config.use_clahe_default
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
            display_frame = apply_clahe_color(frame, config)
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
            ear_left  = compute_ear(lm, config.left_eye,  w, h)
            ear_right = compute_ear(lm, config.right_eye, w, h)
            ear_avg   = (ear_left + ear_right) / 2.0
            mar       = compute_mar(lm, config.mouth, w, h)

            # --- Xử lý cảnh báo mắt nhắm ---
            eye_status = "MO" if ear_avg >= eye_threshold else "NHAM"
            eye_color  = (0, 255, 0) if eye_status == "MO" else (0, 0, 255)

            if eye_status == "NHAM":
                closed_eyes_counter += 1
                if closed_eyes_counter >= config.consec_frames_eye:
                    cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 10)
                    cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU!!!", (20, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

                    current_time = time.time()
                    if current_time - last_alarm_time > config.ear_alarm_cooldown_sec:
                        last_alarm_time = current_time
                        threading.Thread(
                            target=lambda: winsound.Beep(config.beep_eye_freq, config.beep_eye_dur_ms),
                            daemon=True
                        ).start()
            else:
                closed_eyes_counter = 0

            # --- Xử lý phát hiện ngáp (MAR) ---
            is_yawning_frame = mar >= yawn_threshold
            mouth_color = (0, 165, 255) if is_yawning_frame else (0, 255, 0)

            if is_yawning_frame:
                yawn_counter += 1
                if yawn_counter >= config.consec_frames_yawn:
                    cv2.putText(display_frame, "PHAT HIEN NGAP - DAU HIEU BUON NGU SOM", (20, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 3)

                    current_time = time.time()
                    if current_time - last_yawn_alarm_time > config.yawn_alarm_cooldown_sec:
                        last_yawn_alarm_time = current_time
                        threading.Thread(
                            target=lambda: winsound.Beep(config.beep_yawn_freq, config.beep_yawn_dur_ms),
                            daemon=True
                        ).start()

                    if not was_yawning:  # chỉ đếm 1 lần mỗi chu kỳ ngáp, không đếm từng frame
                        yawn_count_total += 1
                    was_yawning = True
            else:
                yawn_counter = 0
                was_yawning = False

            # --- Vẽ landmark mắt ---
            for eye_pts in [config.left_eye, config.right_eye]:
                pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
                for p in pts_px:
                    cv2.circle(display_frame, p, 2, eye_color, -1)
                cv2.polylines(display_frame, [np.array(pts_px)], True, eye_color, 1)

            # --- Vẽ landmark miệng ---
            mouth_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in config.mouth]
            for p in mouth_pts:
                cv2.circle(display_frame, p, 2, mouth_color, -1)

            # --- Hiển thị thông tin ---
            cv2.putText(display_frame, f"EAR: {ear_avg:.3f} (nguong: {eye_threshold:.3f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)
            cv2.putText(display_frame, f"MAT: {eye_status}",      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, eye_color, 2)
            cv2.putText(display_frame, f"Closed Frames: {closed_eyes_counter}/{config.consec_frames_eye}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_color, 2)

            cv2.putText(display_frame, f"MAR: {mar:.3f} (nguong: {yawn_threshold:.3f})", (20, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
            cv2.putText(display_frame, f"Yawn Frames: {yawn_counter}/{config.consec_frames_yawn}  | So lan ngap: {yawn_count_total}", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mouth_color, 2)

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
            baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap, config)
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


if __name__ == "__main__":
    main()