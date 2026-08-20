import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
from scipy.spatial import distance
import time
import winsound
import threading
import os
import sys

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# Import các mô-đun phân tách
from config import EyeStatus, MouthStatus, HeadStatus, DriverLevel, DrowsinessConfig, CONFIG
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


def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)


def compute_mar(landmarks, mouth_indices, w, h):
    left, right, top, bottom = [(landmarks[i].x * w, landmarks[i].y * h) for i in mouth_indices]
    vertical = distance.euclidean(top, bottom)
    horizontal = distance.euclidean(left, right)
    return vertical / horizontal


def estimate_head_pose(landmarks, w: int, h: int) -> tuple[float, float, float]:
    image_points = np.array([
        (landmarks[1].x * w, landmarks[1].y * h),
        (landmarks[152].x * w, landmarks[152].y * h),
        (landmarks[33].x * w, landmarks[33].y * h),
        (landmarks[263].x * w, landmarks[263].y * h),
        (landmarks[61].x * w, landmarks[61].y * h),
        (landmarks[291].x * w, landmarks[291].y * h)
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
    return float(angles[0]), float(angles[1]), float(angles[2])


def apply_clahe_color(frame, config: DrowsinessConfig = CONFIG):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=config.clahe_clip_limit, tileGridSize=config.clahe_tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)


def draw_ear_gauge(img, ear_avg, baseline_ear, threshold, x=20, y=410, width=250, height=20, ear_max=0.45):
    """Vạch EAR gauge truyền thống trên khung hình OpenCV."""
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
# REALTIME TKINTER DASHBOARD APP (STORY 9)
# =============================================================================
class DrowsinessDashboardApp:
    def __init__(self, root: tk.Tk, config: DrowsinessConfig = CONFIG):
        self.root = root
        self.config = config

        self.root.title("Realtime Drowsiness Detection Dashboard - Driver Safety System")
        self.root.geometry("1280x760")
        self.root.configure(bg="#121212")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Trạng thái điều khiển
        self.use_clahe = tk.BooleanVar(value=config.use_clahe_default)
        self.brightness_offset = tk.IntVar(value=0)
        self.is_calibrating = False

        # Khởi tạo detector & camera
        base_options = mp_python.BaseOptions(model_asset_path=config.model_path)
        options = vision.FaceLandmarkerOptions(base_options=base_options, num_faces=1)
        self.detector = vision.FaceLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Lỗi Camera", "Không thể kết nối tới webcam!")
            sys.exit(1)

        self.state_manager = TemporalStateManager(config)

        # Baseline mặc định
        self.baseline_ear = 0.30
        self.eye_threshold = 0.22
        self.baseline_mar = 0.18
        self.yawn_threshold = 0.39

        # Xây dựng giao diện Tkinter
        self._build_ui()

        # Thực hiện Calibration ban đầu
        self.root.after(500, self.start_calibration)

        # Bắt đầu vòng lặp camera update
        self.root.after(1000, self.update_loop)

    def _build_ui(self):
        """Xây dựng giao diện Dark Mode hiện đại chia 2 cột (Left: Video, Right: Dashboard)."""
        # Header Title
        header_frame = tk.Frame(self.root, bg="#1e1e1e", height=50)
        header_frame.pack(fill="x", side="top", padx=5, pady=5)

        title_lbl = tk.Label(
            header_frame,
            text="REALTIME DROWSINESS DETECTION DASHBOARD",
            font=("Segoe UI", 16, "bold"),
            fg="#007acc",
            bg="#1e1e1e"
        )
        title_lbl.pack(side="left", padx=15, pady=8)

        # Main Split Container
        main_container = tk.Frame(self.root, bg="#121212")
        main_container.pack(fill="both", expand=True, padx=5, pady=5)

        # Left Column: Video Feed
        self.left_frame = tk.Frame(main_container, bg="#1e1e1e", bd=1, relief="sunken")
        self.left_frame.pack(side="left", fill="both", expand=True, padx=5, pady=5)

        self.video_label = tk.Label(self.left_frame, bg="#000000")
        self.video_label.pack(fill="both", expand=True, padx=5, pady=5)

        # Right Column: Dashboard Panel
        self.right_frame = tk.Frame(main_container, bg="#121212", width=460)
        self.right_frame.pack(side="right", fill="both", expand=False, padx=5, pady=5)

        # --- Card 1: DRIVER STATUS & SCORE ---
        status_card = tk.LabelFrame(self.right_frame, text=" DRIVER STATUS & SCORE ", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e", bd=1)
        status_card.pack(fill="x", pady=4, padx=5)

        self.status_badge = tk.Label(
            status_card, text="STATUS: CALIBRATING...", font=("Segoe UI", 14, "bold"),
            fg="#ffffff", bg="#6c757d", width=26, height=2
        )
        self.status_badge.pack(fill="x", padx=10, pady=8)

        score_frame = tk.Frame(status_card, bg="#1e1e1e")
        score_frame.pack(fill="x", padx=10, pady=4)

        self.score_lbl = tk.Label(score_frame, text="DROWSINESS SCORE: 0 / 5", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e")
        self.score_lbl.pack(side="left")

        self.alarm_badge = tk.Label(score_frame, text="ALARM: OFF", font=("Segoe UI", 10, "bold"), fg="#ffffff", bg="#6c757d", padx=8, pady=2)
        self.alarm_badge.pack(side="right")

        self.signals_lbl = tk.Label(status_card, text="Active Signals: [None]", font=("Segoe UI", 9, "italic"), fg="#aaaaaa", bg="#1e1e1e")
        self.signals_lbl.pack(anchor="w", padx=10, pady=4)

        # --- Card 2: EYE & PERCLOS METRICS ---
        eye_card = tk.LabelFrame(self.right_frame, text=" EYE & PERCLOS METRICS ", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e", bd=1)
        eye_card.pack(fill="x", pady=4, padx=5)

        self.ear_lbl = tk.Label(eye_card, text="EAR: --- | Baseline: --- | Thr: ---", font=("Segoe UI", 10), fg="#00ff00", bg="#1e1e1e")
        self.ear_lbl.pack(anchor="w", padx=10, pady=2)

        self.eye_status_lbl = tk.Label(eye_card, text="EYE STATUS: OPEN", font=("Segoe UI", 10, "bold"), fg="#00ff00", bg="#1e1e1e")
        self.eye_status_lbl.pack(anchor="w", padx=10, pady=2)

        self.eye_stats_lbl = tk.Label(eye_card, text="Closed Dur: 0.0s | Blinks: 0 | Long Closures: 0", font=("Segoe UI", 9), fg="#cccccc", bg="#1e1e1e")
        self.eye_stats_lbl.pack(anchor="w", padx=10, pady=2)

        self.perclos_lbl = tk.Label(eye_card, text="PERCLOS: 0.0% [NORMAL]", font=("Segoe UI", 10, "bold"), fg="#00ff00", bg="#1e1e1e")
        self.perclos_lbl.pack(anchor="w", padx=10, pady=4)

        # --- Card 3: MOUTH & YAWN METRICS ---
        mouth_card = tk.LabelFrame(self.right_frame, text=" MOUTH & YAWN METRICS ", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e", bd=1)
        mouth_card.pack(fill="x", pady=4, padx=5)

        self.mar_lbl = tk.Label(mouth_card, text="MAR: --- | Baseline: --- | Thr: ---", font=("Segoe UI", 10), fg="#00ff00", bg="#1e1e1e")
        self.mar_lbl.pack(anchor="w", padx=10, pady=2)

        self.mouth_status_lbl = tk.Label(mouth_card, text="MOUTH STATUS: CLOSED", font=("Segoe UI", 10, "bold"), fg="#00ff00", bg="#1e1e1e")
        self.mouth_status_lbl.pack(anchor="w", padx=10, pady=2)

        self.yawn_stats_lbl = tk.Label(mouth_card, text="YAWN: NO | Yawn Count: 0", font=("Segoe UI", 10, "bold"), fg="#00ff00", bg="#1e1e1e")
        self.yawn_stats_lbl.pack(anchor="w", padx=10, pady=4)

        # --- Card 4: HEAD POSE METRICS ---
        head_card = tk.LabelFrame(self.right_frame, text=" HEAD POSE METRICS ", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e", bd=1)
        head_card.pack(fill="x", pady=4, padx=5)

        self.head_angles_lbl = tk.Label(head_card, text="Pitch: +0.0° | Yaw: +0.0° | Roll: +0.0°", font=("Segoe UI", 10), fg="#00ff00", bg="#1e1e1e")
        self.head_angles_lbl.pack(anchor="w", padx=10, pady=2)

        self.head_status_lbl = tk.Label(head_card, text="HEAD STATUS: NORMAL", font=("Segoe UI", 10, "bold"), fg="#00ff00", bg="#1e1e1e")
        self.head_status_lbl.pack(anchor="w", padx=10, pady=4)

        # --- Card 5: INTERACTIVE CONTROLS ---
        control_card = tk.LabelFrame(self.right_frame, text=" CONTROLS ", font=("Segoe UI", 11, "bold"), fg="#ffffff", bg="#1e1e1e", bd=1)
        control_card.pack(fill="x", pady=6, padx=5)

        btn_frame = tk.Frame(control_card, bg="#1e1e1e")
        btn_frame.pack(fill="x", padx=10, pady=5)

        self.clahe_btn = tk.Button(
            btn_frame, text="CLAHE: ON", font=("Segoe UI", 9, "bold"),
            fg="#ffffff", bg="#007acc", width=14, command=self.toggle_clahe
        )
        self.clahe_btn.pack(side="left", padx=4)

        self.recal_btn = tk.Button(
            btn_frame, text="Recalibrate", font=("Segoe UI", 9, "bold"),
            fg="#ffffff", bg="#28a745", width=14, command=self.start_calibration
        )
        self.recal_btn.pack(side="left", padx=4)

        bright_frame = tk.Frame(control_card, bg="#1e1e1e")
        bright_frame.pack(fill="x", padx=10, pady=4)

        tk.Label(bright_frame, text="Brightness:", font=("Segoe UI", 9), fg="#ffffff", bg="#1e1e1e").pack(side="left")
        self.bright_scale = tk.Scale(
            bright_frame, from_=-100, to=100, orient="horizontal",
            bg="#1e1e1e", fg="#ffffff", highlightthickness=0,
            variable=self.brightness_offset
        )
        self.bright_scale.pack(side="right", fill="x", expand=True, padx=5)

    def toggle_clahe(self):
        self.use_clahe.set(not self.use_clahe.get())
        text = "CLAHE: ON" if self.use_clahe.get() else "CLAHE: OFF"
        color = "#007acc" if self.use_clahe.get() else "#6c757d"
        self.clahe_btn.config(text=text, bg=color)

    def start_calibration(self):
        """Thực hiện Calibration baseline EAR/MAR trong luồng phụ hoặc frame đếm."""
        self.is_calibrating = True
        self.status_badge.config(text="CALIBRATING BASELINE...", bg="#ffc107", fg="#000000")

        ear_samples = []
        mar_samples = []
        calib_target = self.config.calibration_frames

        def calib_loop():
            nonlocal ear_samples, mar_samples
            while len(ear_samples) < calib_target and self.is_calibrating:
                ret, frame = self.cap.read()
                if not ret:
                    continue
                frame = cv2.flip(frame, 1)
                enhanced = apply_clahe_color(frame, self.config)
                h, w = enhanced.shape[:2]

                rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.detector.detect(mp_image)

                if res.face_landmarks:
                    lm = res.face_landmarks[0]
                    ear_l = compute_ear(lm, self.config.left_eye, w, h)
                    ear_r = compute_ear(lm, self.config.right_eye, w, h)
                    ear_avg = (ear_l + ear_r) / 2.0
                    mar = compute_mar(lm, self.config.mouth, w, h)
                    ear_samples.append(ear_avg)
                    mar_samples.append(mar)

                time.sleep(0.03)

            if len(ear_samples) > 0:
                self.baseline_ear = float(np.median(ear_samples))
                self.baseline_mar = float(np.median(mar_samples))
                self.eye_threshold = self.baseline_ear * self.config.ear_threshold_ratio
                self.yawn_threshold = self.baseline_mar * self.config.mar_threshold_ratio

            self.state_manager.reset_all()
            self.is_calibrating = False

        threading.Thread(target=calib_loop, daemon=True).start()

    def update_loop(self):
        """Vòng lặp chính đọc camera và cập nhật Dashboard realtime (30+ FPS)."""
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(15, self.update_loop)
            return

        frame = cv2.flip(frame, 1)
        current_time = time.time()

        # Điều chỉnh độ sáng
        bright = self.brightness_offset.get()
        if bright != 0:
            frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=bright)

        # CLAHE
        if self.use_clahe.get():
            display_frame = apply_clahe_color(frame, self.config)
        else:
            display_frame = frame.copy()

        h, w = display_frame.shape[:2]
        img_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = self.detector.detect(mp_image)

        is_face_detected = result.face_landmarks is not None and len(result.face_landmarks) > 0

        if not is_face_detected:
            snapshot = self.state_manager.update_frame(
                ear_avg=0.0, mar=0.0, pitch=0.0, yaw=0.0, roll=0.0,
                eye_threshold=self.eye_threshold, yawn_threshold=self.yawn_threshold,
                is_face_detected=False, current_time=current_time
            )
            cv2.putText(display_frame, "KHONG PHAT HIEN KHUON MAT", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            ear_avg = 0.0
            mar = 0.0
        else:
            lm = result.face_landmarks[0]
            ear_left = compute_ear(lm, self.config.left_eye, w, h)
            ear_right = compute_ear(lm, self.config.right_eye, w, h)
            ear_avg = (ear_left + ear_right) / 2.0
            mar = compute_mar(lm, self.config.mouth, w, h)
            pitch, yaw, roll = estimate_head_pose(lm, w, h)

            snapshot = self.state_manager.update_frame(
                ear_avg=ear_avg, mar=mar, pitch=pitch, yaw=yaw, roll=roll,
                eye_threshold=self.eye_threshold, yawn_threshold=self.yawn_threshold,
                is_face_detected=True, current_time=current_time
            )

            # Vẽ landmark mắt & miệng
            eye_color = (0, 0, 255) if snapshot.eye_status == EyeStatus.LONG_CLOSED else ((0, 165, 255) if snapshot.eye_status == EyeStatus.CLOSED else (0, 255, 0))
            mouth_color = (0, 165, 255) if snapshot.mouth_status == MouthStatus.YAWNING else ((0, 255, 255) if snapshot.mouth_status == MouthStatus.OPEN else (0, 255, 0))

            for eye_pts in [self.config.left_eye, self.config.right_eye]:
                pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
                for p in pts_px:
                    cv2.circle(display_frame, p, 2, eye_color, -1)
                cv2.polylines(display_frame, [np.array(pts_px)], True, eye_color, 1)

            mouth_pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in self.config.mouth]
            for p in mouth_pts:
                cv2.circle(display_frame, p, 2, mouth_color, -1)

            # Vẽ EAR Gauge truyền thống trên OpenCV Frame (Yêu cầu Acceptance Criteria)
            draw_ear_gauge(display_frame, ear_avg, self.baseline_ear, self.eye_threshold)

        # Cập nhật thông số Tkinter Dashboard Panel nếu không trong pha calibration
        if not self.is_calibrating:
            self._update_dashboard_panel(snapshot, ear_avg, mar)

        # Hiển thị OpenCV Frame lên Tkinter Label
        frame_rgb_disp = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(frame_rgb_disp)
        img_tk = ImageTk.PhotoImage(image=img_pil)
        self.video_label.img_tk = img_tk
        self.video_label.config(image=img_tk)

        # Gọi vòng lặp tiếp theo sau 15ms (~60 FPS Target)
        self.root.after(15, self.update_loop)

    def _update_dashboard_panel(self, snapshot: TemporalStateSnapshot, ear_avg: float, mar: float):
        """Cập nhật các thẻ thông số realtime trên giao diện Tkinter."""
        # 1. Driver Status Badge
        if snapshot.driver_level == DriverLevel.NORMAL:
            self.status_badge.config(text="STATUS: NORMAL", bg="#28a745", fg="#ffffff")
        elif snapshot.driver_level == DriverLevel.WARNING:
            self.status_badge.config(text="STATUS: WARNING", bg="#ffc107", fg="#000000")
        else:  # DROWSY
            self.status_badge.config(text="STATUS: DROWSY", bg="#dc3545", fg="#ffffff")

        # 2. Score & Alarm Badge
        self.score_lbl.config(text=f"DROWSINESS SCORE: {snapshot.drowsiness_score} / 5")
        if snapshot.is_alarm_active:
            self.alarm_badge.config(text="ALARM: ON", bg="#dc3545", fg="#ffffff")
        else:
            self.alarm_badge.config(text="ALARM: OFF", bg="#6c757d", fg="#ffffff")

        signals_str = ", ".join(snapshot.active_signals) if snapshot.active_signals else "None"
        self.signals_lbl.config(text=f"Active Signals: [{signals_str}]")

        # 3. Eye Metrics
        self.ear_lbl.config(text=f"EAR: {ear_avg:.3f} | Baseline: {self.baseline_ear:.3f} | Thr: {self.eye_threshold:.3f}")
        eye_color = "#dc3545" if snapshot.eye_status == EyeStatus.LONG_CLOSED else ("#ffc107" if snapshot.eye_status == EyeStatus.CLOSED else "#28a745")
        self.eye_status_lbl.config(text=f"EYE STATUS: {snapshot.eye_status.value}", fg=eye_color)
        self.eye_stats_lbl.config(text=f"Closed Dur: {snapshot.eye_closed_duration_sec:.1f}s | Blinks: {snapshot.blink_count} | Long: {snapshot.long_blink_count}")

        perclos_color = "#dc3545" if snapshot.is_high_perclos else "#28a745"
        perclos_tag = "[HIGH PERCLOS]" if snapshot.is_high_perclos else "[NORMAL]"
        self.perclos_lbl.config(text=f"PERCLOS: {snapshot.perclos_percentage:.1f}% {perclos_tag}", fg=perclos_color)

        # 4. Mouth & Yawn Metrics
        self.mar_lbl.config(text=f"MAR: {mar:.3f} | Baseline: {self.baseline_mar:.3f} | Thr: {self.yawn_threshold:.3f}")
        mouth_color = "#ffc107" if snapshot.mouth_status == MouthStatus.YAWNING else ("#007acc" if snapshot.mouth_status == MouthStatus.OPEN else "#28a745")
        self.mouth_status_lbl.config(text=f"MOUTH STATUS: {snapshot.mouth_status.value}", fg=mouth_color)

        yawn_yes_no = "YES" if snapshot.is_yawning else "NO"
        self.yawn_stats_lbl.config(text=f"YAWN: {yawn_yes_no} | Yawn Count: {snapshot.yawn_count}", fg=mouth_color)

        # 5. Head Pose Metrics
        self.head_angles_lbl.config(text=f"Pitch: {snapshot.pitch_deg:+.1f}° | Yaw: {snapshot.yaw_deg:+.1f}° | Roll: {snapshot.roll_deg:+.1f}°")
        head_color = "#dc3545" if snapshot.head_status == HeadStatus.DOWN else ("#ffc107" if snapshot.head_status == HeadStatus.TURNED else "#28a745")
        self.head_status_lbl.config(text=f"HEAD STATUS: {snapshot.head_status.value}", fg=head_color)

    def on_close(self):
        self.is_calibrating = False
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = DrowsinessDashboardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
