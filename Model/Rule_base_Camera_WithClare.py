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

# Import mô-đun mới được phân tách cho Story 6
from config import EyeStatus, MouthStatus, HeadStatus, DrowsinessConfig, CONFIG
from temporal_state_manager import TemporalStateManager, TemporalStateSnapshot


# =============================================================================
# 3D FACE MODEL FOR HEAD POSE ESTIMATION
# =============================================================================
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (Landmark 1)
    (0.0, -330.0, -65.0),        # Chin (Landmark 152)
    (-225.0, 170.0, -135.0),     # Left eye outer corner (Landmark 33)
    (225.0, 170.0, -135.0),      # Right eye outer corner (Landmark 263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (Landmark 61)
    (150.0, -150.0, -125.0)      # Right mouth corner (Landmark 291)
], dtype=np.float64)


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


def estimate_head_pose(landmarks, w: int, h: int) -> tuple[float, float, float]:
    """
    Ước lượng tư thế đầu (Head Pose) bằng SolvePnP.
    Trả về (pitch, yaw, roll) tính bằng độ (°).
    """
    image_points = np.array([
        (landmarks[1].x * w, landmarks[1].y * h),     # Nose tip
        (landmarks[152].x * w, landmarks[152].y * h), # Chin
        (landmarks[33].x * w, landmarks[33].y * h),   # Left eye outer corner
        (landmarks[263].x * w, landmarks[263].y * h), # Right eye outer corner
        (landmarks[61].x * w, landmarks[61].y * h),   # Left mouth corner
        (landmarks[291].x * w, landmarks[291].y * h)  # Right mouth corner
    ], dtype=np.float64)

    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rot_vec, trans_vec = cv2.solvePnP(
        MODEL_POINTS_3D, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0

    rot_mat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)

    pitch = float(angles[0])
    yaw = float(angles[1])
    roll = float(angles[2])

    return pitch, yaw, roll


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
        enhanced = apply_clahe_color(frame, config)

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

    baseline_ear = float(np.median(ear_samples))
    baseline_mar = float(np.median(mar_samples))
    eye_threshold = baseline_ear * config.ear_threshold_ratio
    yawn_threshold = baseline_mar * config.mar_threshold_ratio

    print(f"[Calibration] Baseline EAR = {baseline_ear:.4f} -> eye_threshold = {eye_threshold:.4f}")
    print(f"[Calibration] Baseline MAR = {baseline_mar:.4f} -> yawn_threshold = {yawn_threshold:.4f}")

    return baseline_ear, eye_threshold, baseline_mar, yawn_threshold


def draw_ear_gauge(img, ear_avg, baseline_ear, threshold, x=20, y=370, width=250, height=20, ear_max=0.45):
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
# MAIN APPLICATION LOOP (STORY 6 INTEGRATION)
# =============================================================================
def main(config: DrowsinessConfig = CONFIG):
    base_options = mp_python.BaseOptions(model_asset_path=config.model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Khởi động webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Khong the mo camera!")
        return

    window_name = "Detection - press 'q' to quit"
    cv2.namedWindow(window_name)
    cv2.createTrackbar("Brightness", window_name, 100, 200, lambda x: None)

    # Calibration lấy baseline EAR và MAR
    baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap, config)

    print("Dang mo camera. Nhan 'c' de BAT/TAT CLAHE. Nhan 'r' de calibrate lai. Nhan 'q' de thoat.")
    print("Nhan '+' de tang do sang, '-' de giam do sang (hoac keo thanh cuon trackbar).")

    # Khởi tạo Quản lý trạng thái theo chuỗi thời gian (Story 6)
    state_manager = TemporalStateManager(config)

    last_alarm_time = 0
    last_yawn_alarm_time = 0
    use_clahe = config.use_clahe_default
    brightness_offset = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Khong the doc frame tu camera.")
            break

        frame = cv2.flip(frame, 1)
        current_time = time.time()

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

        is_face_detected = result.face_landmarks is not None and len(result.face_landmarks) > 0

        if not is_face_detected:
            # Cập nhật TemporalStateManager khi không phát hiện khuôn mặt
            snapshot = state_manager.update_frame(
                ear_avg=0.0, mar=0.0, pitch=0.0, yaw=0.0, roll=0.0,
                eye_threshold=eye_threshold, yawn_threshold=yawn_threshold,
                is_face_detected=False, current_time=current_time
            )
            cv2.putText(display_frame, "KHONG PHAT HIEN KHUON MAT", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            ear_avg = 0.0
        else:
            lm = result.face_landmarks[0]

            ear_left  = compute_ear(lm, config.left_eye,  w, h)
            ear_right = compute_ear(lm, config.right_eye, w, h)
            ear_avg   = (ear_left + ear_right) / 2.0
            mar       = compute_mar(lm, config.mouth, w, h)
            pitch, yaw, roll = estimate_head_pose(lm, w, h)

            # Cập nhật TemporalStateManager nhận snapshot bất biến (Story 6 Core)
            snapshot = state_manager.update_frame(
                ear_avg=ear_avg, mar=mar, pitch=pitch, yaw=yaw, roll=roll,
                eye_threshold=eye_threshold, yawn_threshold=yawn_threshold,
                is_face_detected=True, current_time=current_time
            )

            # --- Thiết lập màu sắc và cảnh báo dựa trên Snapshot ---
            if snapshot.eye_status == EyeStatus.OPEN:
                eye_color = (0, 255, 0)
            elif snapshot.eye_status == EyeStatus.CLOSED:
                eye_color = (0, 165, 255)
            else:  # LONG_CLOSED
                eye_color = (0, 0, 255)
                cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 10)
                cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU (LONG EYE CLOSURE)!!!",
                            (20, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

                if snapshot.trigger_eye_alarm and (current_time - last_alarm_time > config.ear_alarm_cooldown_sec):
                    last_alarm_time = current_time
                    threading.Thread(
                        target=lambda: winsound.Beep(config.beep_eye_freq, config.beep_eye_dur_ms),
                        daemon=True
                    ).start()

            if snapshot.mouth_status == MouthStatus.CLOSED:
                mouth_color = (0, 255, 0)
            elif snapshot.mouth_status == MouthStatus.OPEN:
                mouth_color = (0, 255, 255)
            else:  # YAWNING
                mouth_color = (0, 165, 255)
                cv2.putText(display_frame, "PHAT HIEN NGAP - DAU HIEU BUON NGU SOM",
                            (20, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 3)

                if (snapshot.trigger_yawn_alarm or snapshot.is_yawning) and (current_time - last_yawn_alarm_time > config.yawn_alarm_cooldown_sec):
                    last_yawn_alarm_time = current_time
                    threading.Thread(
                        target=lambda: winsound.Beep(config.beep_yawn_freq, config.beep_yawn_dur_ms),
                        daemon=True
                    ).start()

            if snapshot.head_status == HeadStatus.NORMAL:
                head_color = (0, 255, 0)
            elif snapshot.head_status == HeadStatus.DOWN:
                head_color = (0, 0, 255)
            else:  # TURNED
                head_color = (0, 255, 255)

            # --- Vẽ landmark mắt & miệng ---
            for eye_pts in [config.left_eye, config.right_eye]:
                pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
                for p in pts_px:
                    cv2.circle(display_frame, p, 2, eye_color, -1)
                cv2.polylines(display_frame, [np.array(pts_px)], True, eye_color, 1)

            mouth_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in config.mouth]
            for p in mouth_pts:
                cv2.circle(display_frame, p, 2, mouth_color, -1)

            # --- Hiển thị thông tin Overlay đọc trực tiếp từ Snapshot (Story 6 UI Decoupled) ---
            cv2.putText(display_frame, f"EAR: {ear_avg:.3f} (nguong: {eye_threshold:.3f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)
            cv2.putText(display_frame, f"EYE STATUS: {snapshot.eye_status.value}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, eye_color, 2)
            cv2.putText(display_frame, f"Closed Dur: {snapshot.eye_closed_duration_sec:.1f}s", (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, eye_color, 2)
            cv2.putText(display_frame, f"Blinks: {snapshot.blink_count}  |  Long Closures: {snapshot.long_blink_count}",
                        (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            perclos_color = (0, 0, 255) if snapshot.is_high_perclos else (0, 255, 0)
            perclos_tag = "[HIGH PERCLOS]" if snapshot.is_high_perclos else "[NORMAL]"
            cv2.putText(display_frame, f"PERCLOS: {snapshot.perclos_percentage:.1f}% {perclos_tag}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.75, perclos_color, 2)

            cv2.putText(display_frame, f"MAR: {mar:.3f} (nguong: {yawn_threshold:.3f})", (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
            cv2.putText(display_frame, f"MOUTH: {snapshot.mouth_status.value}", (20, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
            yawn_yes_no = "YES" if snapshot.is_yawning else "NO"
            cv2.putText(display_frame, f"YAWN: {yawn_yes_no}  |  Yawn Count: {snapshot.yawn_count}", (20, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mouth_color, 2)

            cv2.putText(display_frame, f"Pitch: {snapshot.pitch_deg:+.1f}\u00b0  |  Yaw: {snapshot.yaw_deg:+.1f}\u00b0", (20, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.7, head_color, 2)
            cv2.putText(display_frame, f"HEAD: {snapshot.head_status.value}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, head_color, 2)

            cv2.putText(display_frame, f"Baseline EAR/MAR: {baseline_ear:.3f} / {baseline_mar:.3f} (r: calibrate lai)", (20, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)

            draw_ear_gauge(display_frame, ear_avg, baseline_ear, eye_threshold)

        cv2.imshow(window_name, display_frame)

        # Đọc phím nhấn
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            use_clahe = not use_clahe
        elif key == ord('r'):
            baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap, config)
            state_manager.reset_all()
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