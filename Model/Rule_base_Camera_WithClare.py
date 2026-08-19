import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance
import time
import winsound
import threading
from dataclasses import dataclass, field
from enum import Enum
from collections import deque

# Dùng API mới: mediapipe.tasks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


# =============================================================================
# CENTRAL CONFIGURATION AREA (STORY 1 - 5)
# =============================================================================
class EyeStatus(Enum):
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    LONG_CLOSED = "LONG CLOSED"


class MouthStatus(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    YAWNING = "YAWNING"


class HeadStatus(Enum):
    NORMAL = "NORMAL"
    DOWN = "DOWN"
    TURNED = "TURNED"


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
    consec_frames_eye: int = 15           # Số frame nhắm mắt liên tiếp để kích hoạt LONG CLOSED báo động
    ear_alarm_cooldown_sec: float = 1.0   # Giới hạn tần suất phát chuông báo nhắm mắt (giây)
    face_loss_tolerance_frames: int = 5   # Số frame dung thứ khi mất dấu khuôn mặt trước khi reset

    # -------------------------------------------------------------------------
    # 4. Mouth & MAR / Yawn Rule Config
    # -------------------------------------------------------------------------
    consec_frames_yawn: int = 20          # Số frame mở miệng rộng liên tiếp để tính 1 lượt ngáp
    yawn_alarm_cooldown_sec: float = 1.5  # Giới hạn tần suất phát chuông báo ngáp (giây)
    yawn_duration_sec: float = 2.5        # Thời gian duy trì ngáp tối thiểu để ghi nhận ngáp sâu

    # -------------------------------------------------------------------------
    # 5. PERCLOS Config
    # -------------------------------------------------------------------------
    perclos_window_frames: int = 60       # Cửa sổ quan sát PERCLOS (60 frames ~2s ở 30fps)
    perclos_threshold: float = 0.20       # Ngưỡng PERCLOS (>20% thời gian nhắm mắt)

    # -------------------------------------------------------------------------
    # 6. Head Pose Config (Story 5 Enhanced)
    # -------------------------------------------------------------------------
    head_pitch_threshold: float = 15.0    # Ngưỡng góc cúi đầu (độ)
    head_yaw_threshold: float = 25.0      # Ngưỡng góc quay đầu (độ)
    consec_frames_head_down: int = 15     # Số frame cúi đầu liên tiếp để xác nhận HEAD_DOWN
    consec_frames_head_turn: int = 15     # Số frame quay đầu liên tiếp để xác nhận HEAD_TURNED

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
# EYE TRACKER STATE MACHINE (STORY 2)
# =============================================================================
@dataclass
class EyeTracker:
    """
    Theo dõi trạng thái mắt liên tục, phân biệt chớp mắt ngắn (Blink)
    và nhắm mắt kéo dài (Long Closure), quản lý bộ đếm và dung thứ mất mặt.
    """
    status: EyeStatus = EyeStatus.OPEN
    closed_frames: int = 0
    closed_start_time: float = 0.0
    closed_duration_sec: float = 0.0
    blink_count: int = 0
    long_closure_count: int = 0
    face_lost_counter: int = 0
    was_long_closed: bool = False

    def update(self, is_closed: bool, current_time: float, config: DrowsinessConfig = CONFIG) -> bool:
        """
        Cập nhật trạng thái mắt dựa trên EAR frame hiện tại.
        Trả về True nếu trạng thái là LONG_CLOSED (cần phát tiếng chuông báo động).
        """
        trigger_alarm = False

        if is_closed:
            if self.closed_frames == 0:
                self.closed_start_time = current_time

            self.closed_frames += 1
            self.closed_duration_sec = current_time - self.closed_start_time

            if self.closed_frames >= config.consec_frames_eye:
                self.status = EyeStatus.LONG_CLOSED
                self.was_long_closed = True
                trigger_alarm = True
            else:
                self.status = EyeStatus.CLOSED
        else:
            # Mắt vừa mở lại sau chu kỳ nhắm
            if self.closed_frames > 0:
                if self.was_long_closed or self.closed_frames >= config.consec_frames_eye:
                    self.long_closure_count += 1
                else:
                    self.blink_count += 1

            self.status = EyeStatus.OPEN
            self.closed_frames = 0
            self.closed_duration_sec = 0.0
            self.was_long_closed = False

        return trigger_alarm

    def handle_face_lost(self, config: DrowsinessConfig = CONFIG):
        """
        Xử lý an toàn khi không phát hiện khuôn mặt trong frame.
        Dung thứ cho mất mặt ngắn (dưới tolerance frames) mà không reset đột ngột.
        """
        self.face_lost_counter += 1
        if self.face_lost_counter > config.face_loss_tolerance_frames:
            self.closed_frames = 0
            self.closed_duration_sec = 0.0
            self.status = EyeStatus.OPEN
            self.was_long_closed = False

    def reset_face_lost(self):
        self.face_lost_counter = 0

    def reset_all(self):
        self.status = EyeStatus.OPEN
        self.closed_frames = 0
        self.closed_start_time = 0.0
        self.closed_duration_sec = 0.0
        self.blink_count = 0
        self.long_closure_count = 0
        self.face_lost_counter = 0
        self.was_long_closed = False


# =============================================================================
# PERCLOS CALCULATOR (STORY 3)
# =============================================================================
@dataclass
class PERCLOSCalculator:
    """
    Tính toán chỉ số PERCLOS (Percentage of Eye Closure over Time)
    sử dụng cấu trúc dữ liệu Sliding Window (deque).
    """
    window_size: int = 60
    window: deque = field(default_factory=lambda: deque(maxlen=60))

    def __post_init__(self):
        self.window = deque(maxlen=self.window_size)

    def add_frame(self, is_closed: bool):
        """Thêm kết quả kiểm tra EAR của frame hiện tại vào sliding window."""
        self.window.append(1 if is_closed else 0)

    def get_perclos(self) -> float:
        """Trả về tỷ lệ PERCLOS từ 0.0 đến 1.0."""
        if not self.window:
            return 0.0
        return sum(self.window) / float(len(self.window))

    def get_perclos_percentage(self) -> float:
        """Trả về tỷ lệ phần trăm PERCLOS (%) từ 0.0% đến 100.0%."""
        return self.get_perclos() * 100.0

    def is_high_perclos(self, config: DrowsinessConfig = CONFIG) -> bool:
        """Kiểm tra chỉ số PERCLOS có vượt ngưỡng perclos_threshold hay không."""
        return self.get_perclos() >= config.perclos_threshold

    def reset(self):
        """Xóa sạch sliding window."""
        self.window.clear()


# =============================================================================
# MOUTHTRACKER STATE MACHINE (STORY 4)
# =============================================================================
@dataclass
class MouthTracker:
    """
    Theo dõi trạng thái miệng liên tục, phân biệt cử động nói chuyện (OPEN ngắn)
    và hành vi ngáp (YAWNING duy trì kéo dài).
    """
    status: MouthStatus = MouthStatus.CLOSED
    open_frames: int = 0
    open_start_time: float = 0.0
    open_duration_sec: float = 0.0
    yawn_count: int = 0
    is_yawning: bool = False
    was_yawning: bool = False

    def update(self, is_mar_high: bool, current_time: float, config: DrowsinessConfig = CONFIG) -> bool:
        """
        Cập nhật trạng thái miệng dựa trên MAR frame hiện tại.
        Trả về True nếu trạng thái là YAWNING vừa được kích hoạt (cần phát tiếng chuông báo ngáp).
        """
        trigger_alarm = False

        if is_mar_high:
            if self.open_frames == 0:
                self.open_start_time = current_time

            self.open_frames += 1
            self.open_duration_sec = current_time - self.open_start_time

            if self.open_frames >= config.consec_frames_yawn:
                self.status = MouthStatus.YAWNING
                self.is_yawning = True

                if not self.was_yawning:
                    self.yawn_count += 1
                    self.was_yawning = True
                    trigger_alarm = True
            else:
                self.status = MouthStatus.OPEN
                self.is_yawning = False
        else:
            self.status = MouthStatus.CLOSED
            self.is_yawning = False
            self.was_yawning = False
            self.open_frames = 0
            self.open_duration_sec = 0.0

        return trigger_alarm

    def reset(self):
        self.status = MouthStatus.CLOSED
        self.open_frames = 0
        self.open_start_time = 0.0
        self.open_duration_sec = 0.0
        self.yawn_count = 0
        self.is_yawning = False
        self.was_yawning = False


# =============================================================================
# HEAD POSE TRACKER & ESTIMATION (STORY 5)
# =============================================================================
# 3D Generic Facial Model Points cho SolvePnP (Mũi, Cằm, Khóe mắt L/R, Khóe miệng L/R)
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (Landmark 1)
    (0.0, -330.0, -65.0),        # Chin (Landmark 152)
    (-225.0, 170.0, -135.0),     # Left eye outer corner (Landmark 33)
    (225.0, 170.0, -135.0),      # Right eye outer corner (Landmark 263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (Landmark 61)
    (150.0, -150.0, -125.0)      # Right mouth corner (Landmark 291)
], dtype=np.float64)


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


@dataclass
class HeadPoseTracker:
    """
    Theo dõi góc Pitch và Yaw của đầu, phân loại các trạng thái:
    - HEAD_NORMAL: Hướng nhìn bình thường
    - HEAD_DOWN: Cúi đầu kéo dài (Dấu hiệu ngủ gật)
    - HEAD_TURNED: Quay trái/phải kéo dài (Dấu hiệu mất tập trung - không tự động coi là buồn ngủ)
    """
    status: HeadStatus = HeadStatus.NORMAL
    down_frames: int = 0
    turned_frames: int = 0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    is_head_down: bool = False
    is_head_turned: bool = False

    def update(self, pitch: float, yaw: float, roll: float, config: DrowsinessConfig = CONFIG):
        self.pitch = pitch
        self.yaw = yaw
        self.roll = roll

        # Phán đoán góc nghiêng: pitch < -threshold (cúi đầu), |yaw| > threshold (quay đầu)
        is_down_frame = pitch < -config.head_pitch_threshold
        is_turned_frame = abs(yaw) > config.head_yaw_threshold

        if is_down_frame:
            self.down_frames += 1
            self.turned_frames = 0
            if self.down_frames >= config.consec_frames_head_down:
                self.status = HeadStatus.DOWN
                self.is_head_down = True
                self.is_head_turned = False
            else:
                self.status = HeadStatus.NORMAL
                self.is_head_down = False
                self.is_head_turned = False
        elif is_turned_frame:
            self.turned_frames += 1
            self.down_frames = 0
            if self.turned_frames >= config.consec_frames_head_turn:
                self.status = HeadStatus.TURNED
                self.is_head_turned = True
                self.is_head_down = False
            else:
                self.status = HeadStatus.NORMAL
                self.is_head_down = False
                self.is_head_turned = False
        else:
            self.down_frames = 0
            self.turned_frames = 0
            self.status = HeadStatus.NORMAL
            self.is_head_down = False
            self.is_head_turned = False

    def reset(self):
        self.status = HeadStatus.NORMAL
        self.down_frames = 0
        self.turned_frames = 0
        self.pitch = 0.0
        self.yaw = 0.0
        self.roll = 0.0
        self.is_head_down = False
        self.is_head_turned = False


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
# MAIN APPLICATION LOOP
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

    # Khởi tạo EyeTracker, PERCLOSCalculator, MouthTracker, và HeadPoseTracker
    eye_tracker = EyeTracker()
    perclos_calc = PERCLOSCalculator(window_size=config.perclos_window_frames)
    mouth_tracker = MouthTracker()
    head_tracker = HeadPoseTracker()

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

        if not result.face_landmarks:
            # Xử lý mất dấu khuôn mặt an toàn
            eye_tracker.handle_face_lost(config)
            cv2.putText(display_frame, "KHONG PHAT HIEN KHUON MAT", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            eye_tracker.reset_face_lost()
            lm = result.face_landmarks[0]

            ear_left  = compute_ear(lm, config.left_eye,  w, h)
            ear_right = compute_ear(lm, config.right_eye, w, h)
            ear_avg   = (ear_left + ear_right) / 2.0
            mar       = compute_mar(lm, config.mouth, w, h)

            # --- Story 5: Head Pose Estimation & Tracking ---
            pitch, yaw, roll = estimate_head_pose(lm, w, h)
            head_tracker.update(pitch, yaw, roll, config)

            # --- Story 2: Eye closure update ---
            is_eye_closed_frame = ear_avg < eye_threshold
            trigger_eye_alarm = eye_tracker.update(is_eye_closed_frame, current_time, config)

            # --- Story 3: PERCLOS Calculation ---
            perclos_calc.add_frame(is_eye_closed_frame)
            perclos_pct = perclos_calc.get_perclos_percentage()
            is_high_perclos = perclos_calc.is_high_perclos(config)

            # --- Story 4: Mouth & Yawn Detection ---
            is_mar_high_frame = mar >= yawn_threshold
            trigger_yawn_alarm = mouth_tracker.update(is_mar_high_frame, current_time, config)

            # Thiết lập màu sắc và cảnh báo theo trạng thái mắt
            if eye_tracker.status == EyeStatus.OPEN:
                eye_color = (0, 255, 0)      # Xanh lá: Mắt mở
            elif eye_tracker.status == EyeStatus.CLOSED:
                eye_color = (0, 165, 255)    # Cam: Chớp mắt / Nhắm mắt ngắn
            else:  # LONG_CLOSED
                eye_color = (0, 0, 255)      # Đỏ: Mắt nhắm kéo dài

                cv2.rectangle(display_frame, (0, 0), (w, h), (0, 0, 255), 10)
                cv2.putText(display_frame, "CANH BAO: TAI XE BUON NGU (LONG EYE CLOSURE)!!!",
                            (20, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

                if trigger_eye_alarm and (current_time - last_alarm_time > config.ear_alarm_cooldown_sec):
                    last_alarm_time = current_time
                    threading.Thread(
                        target=lambda: winsound.Beep(config.beep_eye_freq, config.beep_eye_dur_ms),
                        daemon=True
                    ).start()

            # Thiết lập màu sắc và cảnh báo theo trạng thái miệng
            if mouth_tracker.status == MouthStatus.CLOSED:
                mouth_color = (0, 255, 0)     # Xanh lá: Miệng ngậm
            elif mouth_tracker.status == MouthStatus.OPEN:
                mouth_color = (0, 255, 255)   # Vàng: Mở miệng ngắn / Nói chuyện (Không báo động)
            else:  # YAWNING
                mouth_color = (0, 165, 255)   # Cam/Đỏ: Ngáp thực sự

                cv2.putText(display_frame, "PHAT HIEN NGAP - DAU HIEU BUON NGU SOM",
                            (20, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 3)

                if (trigger_yawn_alarm or mouth_tracker.is_yawning) and (current_time - last_yawn_alarm_time > config.yawn_alarm_cooldown_sec):
                    last_yawn_alarm_time = current_time
                    threading.Thread(
                        target=lambda: winsound.Beep(config.beep_yawn_freq, config.beep_yawn_dur_ms),
                        daemon=True
                    ).start()

            # Thiết lập màu sắc trạng thái đầu (Story 5)
            if head_tracker.status == HeadStatus.NORMAL:
                head_color = (0, 255, 0)      # Xanh lá: Bình thường
            elif head_tracker.status == HeadStatus.DOWN:
                head_color = (0, 0, 255)      # Đỏ: Cúi đầu kéo dài (Ngủ gật)
            else:  # TURNED
                head_color = (0, 255, 255)    # Vàng: Quay đầu sang bên (Mất tập trung - không coi là buồn ngủ độc lập)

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

            # --- Hiển thị thông tin Overlay (Story 5 Updated) ---
            cv2.putText(display_frame, f"EAR: {ear_avg:.3f} (nguong: {eye_threshold:.3f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, eye_color, 2)
            cv2.putText(display_frame, f"EYE STATUS: {eye_tracker.status.value}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, eye_color, 2)
            cv2.putText(display_frame, f"Closed Frames: {eye_tracker.closed_frames}/{config.consec_frames_eye} ({eye_tracker.closed_duration_sec:.1f}s)",
                        (20, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.65, eye_color, 2)
            cv2.putText(display_frame, f"Blinks: {eye_tracker.blink_count}  |  Long Closures: {eye_tracker.long_closure_count}",
                        (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Story 3: PERCLOS
            perclos_color = (0, 0, 255) if is_high_perclos else (0, 255, 0)
            perclos_tag = "[HIGH PERCLOS]" if is_high_perclos else "[NORMAL]"
            cv2.putText(display_frame, f"PERCLOS: {perclos_pct:.1f}% {perclos_tag}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.75, perclos_color, 2)

            # Story 4: MAR & Mouth/Yawn Status Overlay
            cv2.putText(display_frame, f"MAR: {mar:.3f} (nguong: {yawn_threshold:.3f})", (20, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
            cv2.putText(display_frame, f"MOUTH: {mouth_tracker.status.value}", (20, 245), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mouth_color, 2)
            yawn_yes_no = "YES" if mouth_tracker.is_yawning else "NO"
            cv2.putText(display_frame, f"YAWN: {yawn_yes_no}  |  Yawn Count: {mouth_tracker.yawn_count}", (20, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mouth_color, 2)

            # Story 5: Head Pose Overlay (Pitch, Yaw, HEAD status)
            cv2.putText(display_frame, f"Pitch: {pitch:+.1f}\u00b0  |  Yaw: {yaw:+.1f}\u00b0", (20, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.7, head_color, 2)
            cv2.putText(display_frame, f"HEAD: {head_tracker.status.value}", (20, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, head_color, 2)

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
            # Calibrate lại giữa chừng
            baseline_ear, eye_threshold, baseline_mar, yawn_threshold = calibrate_baseline(detector, cap, config)
            eye_tracker.reset_all()
            perclos_calc.reset()
            mouth_tracker.reset()
            head_tracker.reset()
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