from dataclasses import dataclass, field
from enum import Enum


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


class DriverLevel(Enum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DROWSY = "DROWSY"


@dataclass
class DrowsinessConfig:
    """
    Tập trung toàn bộ threshold, duration, trọng số và cấu hình cho hệ thống Drowsiness.
    Giúp việc tuning và phát triển các luật (rules) mới trở nên dễ dàng.
    """
    # -------------------------------------------------------------------------
    # 1. Model & Landmark Indices Config
    # -------------------------------------------------------------------------
    model_path: str = r"D:\duAnPython\TrainAIDetectEYES2\face_landmarker.task"
    left_eye: list[int] = field(default_factory=lambda: [362, 385, 387, 263, 373, 380])
    right_eye: list[int] = field(default_factory=lambda: [33, 160, 158, 133, 153, 144])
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
    # 6. Head Pose Config
    # -------------------------------------------------------------------------
    head_pitch_threshold: float = 15.0    # Ngưỡng góc cúi đầu (độ)
    head_yaw_threshold: float = 25.0      # Ngưỡng góc quay đầu (độ)
    consec_frames_head_down: int = 15     # Số frame cúi đầu liên tiếp để xác nhận HEAD_DOWN
    consec_frames_head_turn: int = 15     # Số frame quay đầu liên tiếp để xác nhận HEAD_TURNED

    # -------------------------------------------------------------------------
    # 7. Drowsiness Score & Weights Config
    # -------------------------------------------------------------------------
    weight_long_eye_closure: int = 3
    weight_high_perclos: int = 2
    weight_long_blink: int = 1
    weight_yawn: int = 1
    weight_head_down: int = 2

    score_threshold_warning: int = 3
    score_threshold_drowsy: int = 5

    # -------------------------------------------------------------------------
    # 8. Alarm & Audio UI Config (Story 8 Enhanced)
    # -------------------------------------------------------------------------
    use_clahe_default: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    
    alarm_cooldown_sec: float = 1.5       # Thời gian giãn cách tối thiểu giữa 2 lần còi alarm (giây)
    alarm_drowsy_freq: int = 1200         # Tần số còi báo động nguy hiểm (Hz)
    alarm_drowsy_dur_ms: int = 600        # Độ dài mỗi tiếng bíp âm thanh (ms)
    drowsy_consec_frames: int = 5         # Số frame DROWSY liên tiếp để chốt phát còi alarm

    beep_eye_freq: int = 1000
    beep_eye_dur_ms: int = 500
    beep_yawn_freq: int = 600
    beep_yawn_dur_ms: int = 400


# Khởi tạo bản ghi cấu hình mặc định cho hệ thống
CONFIG = DrowsinessConfig()
