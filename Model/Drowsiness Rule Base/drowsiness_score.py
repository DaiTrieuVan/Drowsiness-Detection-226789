from config import EyeStatus, MouthStatus, HeadStatus, DriverLevel, DrowsinessConfig, CONFIG


def calculate_drowsiness_score(
    eye_status: EyeStatus,
    is_high_perclos: bool,
    is_yawning: bool,
    head_status: HeadStatus,
    config: DrowsinessConfig = CONFIG
) -> tuple[int, DriverLevel, list[str]]:
    """
    Hàm riêng tính toán Drowsiness Score realtime bằng cách tổng hợp đa tín hiệu.

    Weights (có thể tùy chỉnh trong DrowsinessConfig):
      - Long Eye Closure: +3
      - High PERCLOS:     +2
      - Long Blink:       +1
      - Yawn:             +1
      - Head Down:        +2

    Classification:
      - Score 0-2 -> NORMAL
      - Score 3-4 -> WARNING
      - Score >=5 -> DROWSY

    Trả về: (score, driver_level, active_signals)
    """
    score = 0
    active_signals: list[str] = []

    # 1. Tín hiệu mắt: Nhắm mắt kéo dài (+3) hoặc Nhắm mắt ngắn/chớp mắt dài (+1)
    if eye_status == EyeStatus.LONG_CLOSED:
        score += config.weight_long_eye_closure
        active_signals.append("LONG_EYE_CLOSURE")
    elif eye_status == EyeStatus.CLOSED:
        score += config.weight_long_blink
        active_signals.append("LONG_BLINK")

    # 2. Tín hiệu PERCLOS cao (+2)
    if is_high_perclos:
        score += config.weight_high_perclos
        active_signals.append("HIGH_PERCLOS")

    # 3. Tín hiệu ngáp (+1)
    if is_yawning:
        score += config.weight_yawn
        active_signals.append("YAWN")

    # 4. Tín hiệu cúi đầu (+2)
    if head_status == HeadStatus.DOWN:
        score += config.weight_head_down
        active_signals.append("HEAD_DOWN")

    # Phân loại DriverLevel
    if score >= config.score_threshold_drowsy:
        level = DriverLevel.DROWSY
    elif score >= config.score_threshold_warning:
        level = DriverLevel.WARNING
    else:
        level = DriverLevel.NORMAL

    return score, level, active_signals
