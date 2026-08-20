import time
import winsound
import threading
from config import DriverLevel, DrowsinessConfig, CONFIG


class AlarmManager:
    """
    Bộ điều khiển Cảnh báo Âm thanh (Alarm Controller) chuyên biệt cho Story 8.
    Kết nối Drowsiness Score và DriverLevel với còi báo động:
      - NORMAL  -> Không alarm
      - WARNING -> Chưa alarm (chỉ cảnh báo thị giác)
      - DROWSY  -> Alarm âm thanh (Chống giật lag thread phụ, giới hạn Cooldown)
    """
    def __init__(self, config: DrowsinessConfig = CONFIG):
        self.config = config
        self.last_alarm_time: float = 0.0
        self.drowsy_consec_counter: int = 0
        self.is_alarm_active: bool = False

    def process_alarm(self, driver_level: DriverLevel, current_time: float) -> tuple[bool, bool]:
        """
        Xử lý logic quyết định báo động âm thanh.
        Trả về: (is_alarm_active, sound_fired)
        """
        sound_fired = False

        # NORMAL và WARNING -> Không kích hoạt còi alarm
        if driver_level != DriverLevel.DROWSY:
            self.drowsy_consec_counter = 0
            self.is_alarm_active = False
            return False, False

        # DROWSY -> Tăng bộ đếm frame chốt báo động
        self.drowsy_consec_counter += 1

        if self.drowsy_consec_counter >= self.config.drowsy_consec_frames:
            self.is_alarm_active = True

            # Kiểm tra Cooldown trước khi phát bíp âm thanh
            if (current_time - self.last_alarm_time) >= self.config.alarm_cooldown_sec:
                self.last_alarm_time = current_time
                sound_fired = True

                # Kích hoạt luồng phụ phát âm thanh không block camera loop
                threading.Thread(
                    target=lambda: winsound.Beep(self.config.alarm_drowsy_freq, self.config.alarm_drowsy_dur_ms),
                    daemon=True
                ).start()

        return self.is_alarm_active, sound_fired

    def reset(self):
        self.last_alarm_time = 0.0
        self.drowsy_consec_counter = 0
        self.is_alarm_active = False
