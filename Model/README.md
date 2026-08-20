# 🚗 Drowsiness Detection System — Rule-Based Architecture

Hệ thống giám sát và phát hiện buồn ngủ tài xế theo thời gian thực (Real-time Driver Drowsiness & Fatigue Detection System) dựa trên các quy tắc xử lý chuỗi thời gian (Rule-Based Temporal State Processing) và thị giác máy tính.

---

## 📌 1. Tổng Quan Hệ Thống

Hệ thống kết hợp phân tích đa tín hiệu sinh học và tư thế khuôn mặt (Multi-Modal Signal Fusion) để phát hiện sớm các dấu hiệu mệt mỏi, chớp mắt kéo dài, ngáp và gật gù của tài xế. 

Toàn bộ thuật toán được tối ưu hóa để chạy trực tiếp trên luồng webcam thời gian thực ($30+\text{ FPS}$) với độ chính xác cao, không phụ thuộc vào GPU nặng và loại bỏ hoàn toàn tình trạng báo động giả.

---

## 🛠️ 2. Công Nghệ & Thư Viện Sử Dụng

| Công nghệ / Thư viện | Vai trò trong hệ thống |
| :--- | :--- |
| **Python 3.10+** | Ngôn ngữ phát triển cốt lõi |
| **OpenCV (`cv2`)** | Xử lý khung hình video, cân bằng sáng CLAHE, vẽ landmark & EAR gauge |
| **MediaPipe Tasks (`vision.FaceLandmarker`)** | Trích xuất 478 điểm mốc khuôn mặt 3D (3D Face Landmarks) thời gian thực |
| **SciPy (`scipy.spatial.distance`)** | Tính toán khoảng cách Euclidean giữa các điểm mốc mắt và miệng |
| **SolvePnP (`cv2.solvePnP`)** | Ước lượng tư thế đầu (Head Pose Estimation: Pitch, Yaw, Roll) |
| **Tkinter & Pillow (`PIL`)** | Giao diện bảng điều khiển thời gian thực (Realtime Dashboard GUI) Dark Mode |
| **Winsound & Threading** | Phát âm thanh cảnh báo còi báo động bất đồng bộ (Non-blocking Async Audio) |

---

## 🏗️ 3. Kiến Trúc Mô-đun & Thành Phần Cốt Lõi

Toàn bộ mã nguồn được thiết kế theo nguyên lý **Clean Architecture**, phân tách hoàn toàn giữa xử lý tín hiệu, logic trạng thái và giao diện người dùng:

```
Drowsiness Rule Base/
├── config.py                       # Cấu hình tập trung threshold, duration, trọng số & âm thanh
├── temporal_state_manager.py       # Quản lý trạng thái tích lũy thời gian & Immutable Snapshot
├── drowsiness_score.py             # Động cơ tính điểm buồn ngủ đa tín hiệu (Scoring Engine)
├── alarm_manager.py                # Bộ điều khiển còi báo động bất đồng bộ & Rate Limiting
├── dashboard_gui.py                # Giao diện Tkinter Realtime Dashboard Dark Mode (Story 9)
├── Rule_base_Camera_WithClare.py   # Trình chạy camera OpenCV trực tiếp kèm CLAHE
├── Rule_base_Camera_NoClare.py     # Trình chạy camera cơ bản
├── Rule_base_Picture_WithClare.py  # Xử lý hình ảnh tĩnh kèm CLAHE
├── Rule_base_Picture_NoClare.py    # Xử lý hình ảnh tĩnh cơ bản
└── drowsiness_detector_rule_based.py # Mô-đun phụ trợ
```

---

## 📐 4. Các Quy Tắc Nhận Diện (Rule-Based Engines)

### 👁️ A. Eye Aspect Ratio (EAR) & PERCLOS (`EyeTracker` & `PERCLOSCalculator`)
1. **Individual Baseline Calibration**: Tính trung vị (Median) EAR trong 60 frames đầu khi mắt mở bình thường:
   $$\text{eye\_threshold} = \text{baseline\_ear} \times 0.75$$
2. **EAR Formula**: Tính tỉ lệ mở mắt dựa trên 6 mốc cực mắt:
   $$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \|p_1 - p_4\|}$$
3. **Eye State Machine**:
   - `OPEN`: $\text{EAR} \ge \text{threshold}$
   - `CLOSED`: $\text{EAR} < \text{threshold}$
   - `LONG CLOSED`: Nhắm mắt liên tiếp $\ge 15$ frames (~$0.5\text{s}$) $\rightarrow$ Kích hoạt cờ báo động.
4. **PERCLOS Sliding Window**: Cửa sổ trượt 60 frames theo dõi tỉ lệ mắt nhắm:
   $$\text{PERCLOS} = \frac{\text{closed\_frames}}{\text{total\_window\_frames}}$$
   Nếu $\text{PERCLOS} \ge 20\% \rightarrow$ Phát tín hiệu `HIGH_PERCLOS`.

---

### 👄 B. Mouth Aspect Ratio (MAR) & Yawn Detection (`MouthTracker`)
1. **MAR Formula**: Tỉ lệ mở miệng theo chiều dọc / chiều ngang:
   $$\text{MAR} = \frac{\|p_{\text{top}} - p_{\text{bottom}}\|}{\|p_{\text{left}} - p_{\text{right}}\|}$$
2. **Yawn State Machine**:
   - Hiệu chuẩn baseline: $\text{yawn\_threshold} = \text{baseline\_mar} \times 2.2$.
   - Phân biệt nói chuyện ngắn với ngáp sâu: Mở miệng rộng liên tục $\ge 20$ frames (~$0.7\text{s}$) $\rightarrow$ Xác nhận `YAWNING`.

---

### 👤 C. Head Pose Estimation (`HeadPoseTracker`)
1. **3D SolvePnP Solver**: Khôi phục góc xoay 3D dựa trên mô hình khuôn mặt chuẩn và 6 điểm mốc chính (mũi, cằm, khóe mắt, khóe miệng).
2. **Classification**:
   - `HEAD_DOWN`: $\text{Pitch} < -15^\circ$ duy trì $\ge 15$ frames (Dấu hiệu ngủ gật/gật gù).
   - `HEAD_TURNED`: $|\text{Yaw}| > 25^\circ$ duy trì $\ge 15$ frames (Dấu hiệu mất tập trung quan sát).

---

### 📊 D. Multi-Modal Drowsiness Scoring (`drowsiness_score.py`)
Mỗi frame, hệ thống tính toán **Drowsiness Score** bằng cách cộng dồn các tín hiệu trọng số:

| Tín hiệu đang kích hoạt | Trọng số điểm |
| :--- | :---: |
| **Long Eye Closure** (Nhắm mắt kéo dài) | $+3$ |
| **Head Down** (Cúi đầu ngủ gật) | $+2$ |
| **High PERCLOS** ($\ge 20\%$) | $+2$ |
| **Long Blink** (Chớp mắt chậm) | $+1$ |
| **Yawn** (Ngáp) | $+1$ |

**Cấp độ tài xế (Driver Level Classification):**
- $\text{Score} < 3 \rightarrow$ **`NORMAL`** (Bình thường - Giao diện màu Xanh lá)
- $3 \le \text{Score} \le 4 \rightarrow$ **`WARNING`** (Mệt mỏi nhẹ - Giao diện màu Vàng, chưa bật còi)
- $\text{Score} \ge 5 \rightarrow$ **`DROWSY`** (Buồn ngủ nguy hiểm - Giao diện màu Đỏ, bật còi báo động)

---

### 🔔 E. Async Rate-Limited Alarm Engine (`alarm_manager.py`)
- **Non-blocking Execution**: Lệnh `winsound.Beep(1200Hz, 600ms)` chạy trong `threading.Thread(daemon=True)`, đảm bảo camera loop đạt 30+ FPS không bị khựng đơ.
- **Frame Lock**: Trạng thái `DROWSY` phải duy trì đủ $\ge 5$ frames liên tiếp mới chốt phát còi.
- **Cooldown Interval**: Giãn cách tối thiểu $1.5$ giây giữa các tiếng bíp để tránh spam âm thanh dồn dập.

---

## 🖥️ 5. Giao Diện Tkinter Dashboard (`dashboard_gui.py`)

Giao diện Dark Mode chia đôi màn hình độc đáo:
- **Bên trái**: Luồng Video Camera realtime có tích hợp vạch **EAR Gauge** đo độ mở mắt.
- **Bên phải**: Thẻ chỉ số chi tiết (`Driver Level Badge`, `Drowsiness Score`, `Active Signals`, `EAR`, `MAR`, `PERCLOS`, `Pitch/Yaw`, `CLAHE Toggle`, `Recalibrate`, `Brightness Slider`).

---

## 🚀 6. Hướng Dẫn Khởi Chạy

### Cách 1: Khởi chạy Giao diện Tkinter Realtime Dashboard (Khuyên dùng)
```bash
python "Drowsiness Rule Base/dashboard_gui.py"
```

### Cách 2: Khởi chạy Trình xem OpenCV trực tiếp
```bash
python "Drowsiness Rule Base/Rule_base_Camera_WithClare.py"
```

---
*Phát triển bởi đội ngũ Kỹ sư Lập trình AI — Nhánh `feat/RuleBase`.*
