from dataclasses import dataclass, field
from collections import deque
from config import EyeStatus, MouthStatus, HeadStatus, DriverLevel, DrowsinessConfig, CONFIG
from drowsiness_score import calculate_drowsiness_score
from alarm_manager import AlarmManager


@dataclass(frozen=True)
class TemporalStateSnapshot:
    """
    Bản chụp trạng thái bất biến (Immutable Snapshot) của tài xế theo thời gian.
    Tách biệt hoàn toàn logic quản lý trạng thái khỏi giao diện người dùng (UI Decoupled).
    """
    eye_status: EyeStatus
    mouth_status: MouthStatus
    head_status: HeadStatus

    # Các thông số mắt
    eye_closed_duration_sec: float
    long_blink_count: int
    blink_count: int

    # Các thông số PERCLOS
    perclos_value: float
    perclos_percentage: float
    is_high_perclos: bool

    # Các thông số ngáp/miệng
    yawn_duration_sec: float
    yawn_count: int
    is_yawning: bool

    # Các thông số tư thế đầu
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    head_down_duration_sec: float
    head_turned_duration_sec: float

    # Story 7: Drowsiness Score & Driver Level
    drowsiness_score: int
    driver_level: DriverLevel
    active_signals: tuple[str, ...]

    # Story 8: Alarm System Integration
    is_alarm_active: bool

    # Cờ tín hiệu báo động & trạng thái
    trigger_eye_alarm: bool
    trigger_yawn_alarm: bool
    is_face_detected: bool


# =============================================================================
# INTERNAL TRACKER MODULES
# =============================================================================
@dataclass
class EyeTracker:
    status: EyeStatus = EyeStatus.OPEN
    closed_frames: int = 0
    closed_start_time: float = 0.0
    closed_duration_sec: float = 0.0
    blink_count: int = 0
    long_closure_count: int = 0
    face_lost_counter: int = 0
    was_long_closed: bool = False

    def update(self, is_closed: bool, current_time: float, config: DrowsinessConfig = CONFIG) -> bool:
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
        """Khả năng chống nhiễu (Noise Resilience) khi mất dấu khuôn mặt ngắn."""
        self.face_lost_counter += 1
        if self.face_lost_counter > config.face_loss_tolerance_frames:
            self.closed_frames = 0
            self.closed_duration_sec = 0.0
            self.status = EyeStatus.OPEN
            self.was_long_closed = False

    def reset_face_lost(self):
        self.face_lost_counter = 0

    def reset(self):
        self.status = EyeStatus.OPEN
        self.closed_frames = 0
        self.closed_start_time = 0.0
        self.closed_duration_sec = 0.0
        self.blink_count = 0
        self.long_closure_count = 0
        self.face_lost_counter = 0
        self.was_long_closed = False


@dataclass
class PERCLOSCalculator:
    window_size: int = 60
    window: deque = field(default_factory=lambda: deque(maxlen=60))

    def __post_init__(self):
        self.window = deque(maxlen=self.window_size)

    def add_frame(self, is_closed: bool):
        self.window.append(1 if is_closed else 0)

    def get_perclos(self) -> float:
        if not self.window:
            return 0.0
        return sum(self.window) / float(len(self.window))

    def get_perclos_percentage(self) -> float:
        return self.get_perclos() * 100.0

    def is_high_perclos(self, config: DrowsinessConfig = CONFIG) -> bool:
        return self.get_perclos() >= config.perclos_threshold

    def reset(self):
        self.window.clear()


@dataclass
class MouthTracker:
    status: MouthStatus = MouthStatus.CLOSED
    open_frames: int = 0
    open_start_time: float = 0.0
    open_duration_sec: float = 0.0
    yawn_count: int = 0
    is_yawning: bool = False
    was_yawning: bool = False

    def update(self, is_mar_high: bool, current_time: float, config: DrowsinessConfig = CONFIG) -> bool:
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


@dataclass
class HeadPoseTracker:
    status: HeadStatus = HeadStatus.NORMAL
    down_frames: int = 0
    turned_frames: int = 0
    down_start_time: float = 0.0
    turned_start_time: float = 0.0
    head_down_duration_sec: float = 0.0
    head_turned_duration_sec: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    is_head_down: bool = False
    is_head_turned: bool = False

    def update(self, pitch: float, yaw: float, roll: float, current_time: float, config: DrowsinessConfig = CONFIG):
        self.pitch = pitch
        self.yaw = yaw
        self.roll = roll

        is_down_frame = pitch < -config.head_pitch_threshold
        is_turned_frame = abs(yaw) > config.head_yaw_threshold

        if is_down_frame:
            if self.down_frames == 0:
                self.down_start_time = current_time

            self.down_frames += 1
            self.head_down_duration_sec = current_time - self.down_start_time
            self.turned_frames = 0
            self.head_turned_duration_sec = 0.0

            if self.down_frames >= config.consec_frames_head_down:
                self.status = HeadStatus.DOWN
                self.is_head_down = True
                self.is_head_turned = False
            else:
                self.status = HeadStatus.NORMAL
                self.is_head_down = False
                self.is_head_turned = False

        elif is_turned_frame:
            if self.turned_frames == 0:
                self.turned_start_time = current_time

            self.turned_frames += 1
            self.head_turned_duration_sec = current_time - self.turned_start_time
            self.down_frames = 0
            self.head_down_duration_sec = 0.0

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
            self.head_down_duration_sec = 0.0
            self.head_turned_duration_sec = 0.0
            self.status = HeadStatus.NORMAL
            self.is_head_down = False
            self.is_head_turned = False

    def reset(self):
        self.status = HeadStatus.NORMAL
        self.down_frames = 0
        self.turned_frames = 0
        self.head_down_duration_sec = 0.0
        self.head_turned_duration_sec = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.roll = 0.0
        self.is_head_down = False
        self.is_head_turned = False


# =============================================================================
# TEMPORAL STATE MANAGER (STORY 6, 7 & 8 MAIN CLASS)
# =============================================================================
class TemporalStateManager:
    """
    Lớp quản lý trạng thái tài xế theo chuỗi thời gian (Temporal State Manager).
    Nhận dữ liệu thô từ từng frame (EAR, MAR, Pitch, Yaw, Roll) và tổng hợp
    thành TemporalStateSnapshot hoàn chỉnh.
    """
    def __init__(self, config: DrowsinessConfig = CONFIG):
        self.config = config
        self.eye_tracker = EyeTracker()
        self.perclos_calc = PERCLOSCalculator(window_size=config.perclos_window_frames)
        self.mouth_tracker = MouthTracker()
        self.head_tracker = HeadPoseTracker()
        self.alarm_manager = AlarmManager(config)

    def update_frame(
        self,
        ear_avg: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        eye_threshold: float,
        yawn_threshold: float,
        is_face_detected: bool,
        current_time: float
    ) -> TemporalStateSnapshot:
        """
        Cập nhật dữ liệu từ 1 frame và trả về TemporalStateSnapshot chứa trạng thái tổng hợp.
        """
        trigger_eye_alarm = False
        trigger_yawn_alarm = False

        if not is_face_detected:
            # Xử lý chống nhiễu khi mất mặt (Noise Resilience)
            self.eye_tracker.handle_face_lost(self.config)
        else:
            self.eye_tracker.reset_face_lost()

            # 1. Update Eye State
            is_eye_closed = ear_avg < eye_threshold
            trigger_eye_alarm = self.eye_tracker.update(is_eye_closed, current_time, self.config)

            # 2. Update PERCLOS
            self.perclos_calc.add_frame(is_eye_closed)

            # 3. Update Mouth / Yawn State
            is_mar_high = mar >= yawn_threshold
            trigger_yawn_alarm = self.mouth_tracker.update(is_mar_high, current_time, self.config)

            # 4. Update Head Pose State
            self.head_tracker.update(pitch, yaw, roll, current_time, self.config)

        # 5. Story 7: Tính toán Drowsiness Score & Driver Level
        is_high_perclos = self.perclos_calc.is_high_perclos(self.config)
        drowsiness_score, driver_level, active_signals = calculate_drowsiness_score(
            eye_status=self.eye_tracker.status,
            is_high_perclos=is_high_perclos,
            is_yawning=self.mouth_tracker.is_yawning,
            head_status=self.head_tracker.status,
            config=self.config
        )

        # 6. Story 8: Xử lý Alarm decision qua AlarmManager
        is_alarm_active, _ = self.alarm_manager.process_alarm(driver_level, current_time)

        # Đóng gói thành Snapshot bất biến độc lập với UI
        return TemporalStateSnapshot(
            eye_status=self.eye_tracker.status,
            mouth_status=self.mouth_tracker.status,
            head_status=self.head_tracker.status,

            eye_closed_duration_sec=self.eye_tracker.closed_duration_sec,
            long_blink_count=self.eye_tracker.long_closure_count,
            blink_count=self.eye_tracker.blink_count,

            perclos_value=self.perclos_calc.get_perclos(),
            perclos_percentage=self.perclos_calc.get_perclos_percentage(),
            is_high_perclos=is_high_perclos,

            yawn_duration_sec=self.mouth_tracker.open_duration_sec,
            yawn_count=self.mouth_tracker.yawn_count,
            is_yawning=self.mouth_tracker.is_yawning,

            pitch_deg=pitch if is_face_detected else self.head_tracker.pitch,
            yaw_deg=yaw if is_face_detected else self.head_tracker.yaw,
            roll_deg=roll if is_face_detected else self.head_tracker.roll,
            head_down_duration_sec=self.head_tracker.head_down_duration_sec,
            head_turned_duration_sec=self.head_tracker.head_turned_duration_sec,

            drowsiness_score=drowsiness_score,
            driver_level=driver_level,
            active_signals=tuple(active_signals),

            is_alarm_active=is_alarm_active,

            trigger_eye_alarm=trigger_eye_alarm,
            trigger_yawn_alarm=trigger_yawn_alarm,
            is_face_detected=is_face_detected
        )

    def reset_all(self):
        """Reset toàn bộ bộ đếm và trạng thái tích lũy theo thời gian."""
        self.eye_tracker.reset()
        self.perclos_calc.reset()
        self.mouth_tracker.reset()
        self.head_tracker.reset()
        self.alarm_manager.reset()
