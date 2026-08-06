# -*- coding: utf-8 -*-
"""
Công cụ Tiền xử lý dữ liệu và Trích xuất đặc trưng vùng mắt (Dataset Creator)
Phục vụ chuẩn bị dữ liệu (nguyên liệu thô) để huấn luyện mô hình học máy nhận diện buồn ngủ.

Hỗ trợ:
1. Mở camera chụp mắt mở/nhắm thủ công, tính EAR và cắt vùng mắt kích thước 64x34.
2. Quét hàng loạt thư mục ảnh khuôn mặt, tự động phát hiện mặt, tính toán đặc trưng và cắt mắt.
3. Xuất toàn bộ thông số đặc trưng (EAR, điểm mốc) ra file CSV.

Tác giả: Chuyên gia Computer Vision & Kỹ sư AI
"""

import os
import sys
import time
import csv
import threading
import queue
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import dlib
import numpy as np
from PIL import Image, ImageTk
from scipy.spatial import distance as dist

def shape_to_np(shape, dtype="int"):
    """Chuyển đổi đối tượng landmarks của dlib thành mảng numpy."""
    coords = np.zeros((68, 2), dtype=dtype)
    for i in range(0, 68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

# Định nghĩa ngoại lệ khi không tìm thấy khuôn mặt
class FaceMissingException(Exception):
    pass

class DrowsinessDataPrepApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Drowsiness Data Prep & Feature Extractor")
        self.root.geometry("1100x820")
        self.root.minsize(1050, 780)
        
        # Thiết lập bảng màu giao diện tối (Dark theme)
        self.bg_color = "#1e1e24"
        self.panel_color = "#2a2b36"
        self.text_color = "#ffffff"
        self.accent_color = "#0084ff"
        self.green_color = "#28a745"
        self.red_color = "#dc3545"
        self.yellow_color = "#ffc107"
        self.log_bg = "#141419"
        self.log_fg = "#00ff66"
        
        self.root.configure(bg=self.bg_color)
        
        # Đường dẫn file mô hình landmarks dlib
        self.predictor_path = os.path.join("models", "shape_predictor_68_face_landmarks.dat")
        
        # Khởi tạo dlib
        try:
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(self.predictor_path)
        except Exception as e:
            messagebox.showerror("Lỗi hệ thống", f"Không thể tải mô hình dlib từ '{self.predictor_path}'!\nChi tiết: {e}")
            sys.exit(1)
            
        # Biến cấu hình ứng dụng
        self.dataset_dir = tk.StringVar(value="./dataset")
        self.padding_factor = tk.DoubleVar(value=1.5)
        self.camera_id = tk.StringVar(value="0")
        
        # Biến cấu hình ngưỡng EAR mới
        self.thresh_method = tk.IntVar(value=1) # 1: Cố định, 2: Động
        self.ear_open_fixed = tk.DoubleVar(value=0.25)
        self.ear_closed_fixed = tk.DoubleVar(value=0.18)
        self.baseline_ear = tk.DoubleVar(value=0.30)
        self.is_calibrated = False
        
        # Biến trạng thái đo Baseline
        self.calibration_active = False
        self.calibration_start_time = 0.0
        self.calibration_list = []
        
        # Biến trạng thái camera và đa luồng
        self.cap = None
        self.camera_running = False
        self.frame_queue = queue.Queue(maxsize=1)
        self.camera_thread = None
        
        # Trạng thái ảnh cắt mắt mới nhất thu được từ camera (dùng để lưu thủ công)
        self.latest_eyes = {
            "left": None, "right": None,
            "left_ear": 0.0, "right_ear": 0.0,
            "left_pts": [], "right_pts": [],
            "frame_orig": None
        }
        
        # Tạo cấu trúc thư mục mặc định
        self.init_directories()
        
        # Xây dựng giao diện đồ họa
        self.build_ui()
        
    def init_directories(self):
        """Khởi tạo các thư mục lưu trữ dataset mặc định."""
        base_dir = self.dataset_dir.get()
        os.makedirs(os.path.join(base_dir, "open"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "closed"), exist_ok=True)
        
        # Tạo file CSV tiêu đề nếu chưa tồn tại
        csv_path = os.path.join(base_dir, "dataset_features.csv")
        if not os.path.exists(csv_path):
            with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(["FileName", "OriginalSource", "EyeSide", "EAR", "Landmarks", "Label", "Timestamp"])

    def build_ui(self):
        """Xây dựng bố cục giao diện Tkinter."""
        # --- TIÊU ĐỀ CHÍNH ---
        title_label = tk.Label(
            self.root, 
            text="CÔNG CỤ TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG MẮT (AI DATA PREPARATION)",
            font=("Helvetica", 12, "bold"),
            bg=self.bg_color,
            fg=self.text_color,
            pady=6
        )
        title_label.pack(side=tk.TOP, fill=tk.X)
        
        # ==========================================
        # KHUNG DƯỚI CÙNG: LOG LỊCH SỬ XỬ LÝ (CONSOLE LOG)
        # ==========================================
        log_container = tk.Frame(self.root, bg=self.bg_color)
        log_container.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=False, padx=10, pady=(5, 10))
        
        tk.Label(log_container, text="LỊCH SỬ TIỀN XỬ LÝ (LOG CONSOLE)", font=("Helvetica", 9, "bold"), bg=self.bg_color, fg=self.text_color, anchor="w").pack(fill=tk.X)
        
        log_scroll = tk.Scrollbar(log_container)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.log_txt = tk.Text(log_container, height=4, bg=self.log_bg, fg=self.log_fg, font=("Courier New", 9), yscrollcommand=log_scroll.set)
        self.log_txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.config(command=self.log_txt.yview)

        # Khung chứa chính (chia 2 cột trái/phải)
        main_container = tk.Frame(self.root, bg=self.bg_color)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=2)
        
        # ==========================================
        # CỘT TRÁI: HIỂN THỊ HÌNH ẢNH (CAMERA / FILE)
        # ==========================================
        left_frame = tk.Frame(main_container, bg=self.bg_color)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        # Tiêu đề khung ảnh
        self.img_title = tk.Label(
            left_frame, 
            text="LUỒNG HÌNH ẢNH (CHƯA KÍCH HOẠT)", 
            font=("Helvetica", 9, "bold"),
            bg=self.panel_color,
            fg=self.text_color,
            pady=4
        )
        self.img_title.pack(fill=tk.X)
        
        # Canvas hiển thị ảnh
        self.video_canvas = tk.Canvas(left_frame, bg="#0f0f12", height=420, width=580, highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, pady=4)
        
        # Bảng thông số nhanh dưới camera
        self.info_bar = tk.Frame(left_frame, bg=self.panel_color, pady=4)
        self.info_bar.pack(fill=tk.X)
        
        self.lbl_live_ear = tk.Label(self.info_bar, text="EAR Hiện tại: --", font=("Helvetica", 10, "bold"), bg=self.panel_color, fg=self.text_color)
        self.lbl_live_ear.pack(side=tk.LEFT, padx=10)
        
        self.lbl_face_status = tk.Label(self.info_bar, text="Trạng thái: CAMERA TẮT", font=("Helvetica", 10, "bold"), bg=self.panel_color, fg=self.yellow_color)
        self.lbl_face_status.pack(side=tk.RIGHT, padx=10)

        # ==========================================
        # CỘT PHẢI: BẢNG ĐIỀU KHIỂN & CẤU HÌNH
        # ==========================================
        right_frame = tk.Frame(main_container, bg=self.bg_color, width=380)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        right_frame.pack_propagate(False)
        
        # 1. Cấu hình & Thư mục Dataset
        config_frame = tk.LabelFrame(right_frame, text="1. Cấu hình & Thư mục Dataset", bg=self.panel_color, fg=self.text_color, padx=8, pady=4, font=("Helvetica", 9, "bold"))
        config_frame.pack(fill=tk.X, pady=2)
        
        # Folder row
        folder_sub = tk.Frame(config_frame, bg=self.panel_color)
        folder_sub.pack(fill=tk.X, pady=2)
        txt_path = tk.Entry(folder_sub, textvariable=self.dataset_dir, width=28, bg="#1e1e24", fg=self.text_color, insertbackground="white")
        txt_path.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        btn_browse = tk.Button(folder_sub, text="Chọn Thư mục", bg=self.accent_color, fg=self.text_color, command=self.browse_dataset_dir, relief=tk.FLAT)
        btn_browse.pack(side=tk.RIGHT)
        
        # Padding Factor row
        pad_lbl_frame = tk.Frame(config_frame, bg=self.panel_color)
        pad_lbl_frame.pack(fill=tk.X, pady=(2, 0))
        tk.Label(pad_lbl_frame, text="Hệ số lề cắt (Padding Factor):", bg=self.panel_color, fg=self.text_color).pack(side=tk.LEFT)
        self.lbl_pad_val = tk.Label(pad_lbl_frame, text="1.5x", bg=self.panel_color, fg=self.accent_color, font=("Helvetica", 9, "bold"))
        self.lbl_pad_val.pack(side=tk.RIGHT)
        
        pad_slider = ttk.Scale(config_frame, from_=1.0, to=2.2, variable=self.padding_factor, command=self.on_padding_change)
        pad_slider.pack(fill=tk.X, pady=2)
        
        # 2. Cấu hình Ngưỡng Phân loại (EAR)
        thresh_frame = tk.LabelFrame(right_frame, text="2. Cấu hình Ngưỡng Phân loại (EAR)", bg=self.panel_color, fg=self.text_color, padx=8, pady=4, font=("Helvetica", 9, "bold"))
        thresh_frame.pack(fill=tk.X, pady=2)
        
        rb_method1 = tk.Radiobutton(
            thresh_frame, text="Cách 1: Ngưỡng cố định (Fixed)", 
            variable=self.thresh_method, value=1, 
            bg=self.panel_color, fg=self.text_color, 
            selectcolor=self.panel_color, activebackground=self.panel_color, activeforeground=self.text_color,
            command=self.update_thresh_ui_state
        )
        rb_method1.pack(anchor="w")
        
        self.fixed_frame = tk.Frame(thresh_frame, bg=self.panel_color, padx=5)
        self.fixed_frame.pack(fill=tk.X, pady=(1, 3))
        
        open_lbl_frame = tk.Frame(self.fixed_frame, bg=self.panel_color)
        open_lbl_frame.pack(fill=tk.X)
        tk.Label(open_lbl_frame, text="EAR_OPEN (Mở >=):", bg=self.panel_color, fg="#aaaaaa").pack(side=tk.LEFT)
        self.lbl_ear_open_val = tk.Label(open_lbl_frame, text="0.25", bg=self.panel_color, fg=self.green_color, font=("Helvetica", 9, "bold"))
        self.lbl_ear_open_val.pack(side=tk.RIGHT)
        
        self.slider_ear_open = ttk.Scale(self.fixed_frame, from_=0.20, to=0.35, variable=self.ear_open_fixed, command=lambda v: self.lbl_ear_open_val.config(text=f"{float(v):.2f}"))
        self.slider_ear_open.pack(fill=tk.X, pady=(0, 3))
        
        closed_lbl_frame = tk.Frame(self.fixed_frame, bg=self.panel_color)
        closed_lbl_frame.pack(fill=tk.X)
        tk.Label(closed_lbl_frame, text="EAR_CLOSED (Nhắm <=):", bg=self.panel_color, fg="#aaaaaa").pack(side=tk.LEFT)
        self.lbl_ear_closed_val = tk.Label(closed_lbl_frame, text="0.18", bg=self.panel_color, fg=self.red_color, font=("Helvetica", 9, "bold"))
        self.lbl_ear_closed_val.pack(side=tk.RIGHT)
        
        self.slider_ear_closed = ttk.Scale(self.fixed_frame, from_=0.10, to=0.22, variable=self.ear_closed_fixed, command=lambda v: self.lbl_ear_closed_val.config(text=f"{float(v):.2f}"))
        self.slider_ear_closed.pack(fill=tk.X)
        
        rb_method2 = tk.Radiobutton(
            thresh_frame, text="Cách 2: Ngưỡng động (Dynamic Baseline)", 
            variable=self.thresh_method, value=2, 
            bg=self.panel_color, fg=self.text_color, 
            selectcolor=self.panel_color, activebackground=self.panel_color, activeforeground=self.text_color,
            command=self.update_thresh_ui_state
        )
        rb_method2.pack(anchor="w", pady=(3, 0))
        
        self.dynamic_frame = tk.Frame(thresh_frame, bg=self.panel_color, padx=5)
        self.dynamic_frame.pack(fill=tk.X, pady=(1, 3))
        
        self.btn_calibrate = tk.Button(
            self.dynamic_frame, text="Đo Baseline (2 giây)", 
            bg=self.accent_color, fg=self.text_color, 
            font=("Helvetica", 9, "bold"),
            command=self.start_calibration, relief=tk.FLAT
        )
        self.btn_calibrate.pack(fill=tk.X, pady=2)
        
        self.lbl_dynamic_status = tk.Label(
            self.dynamic_frame, 
            text="Baseline: Chưa đo\n(Mặc định: Open >= 0.25, Closed <= 0.19)", 
            font=("Helvetica", 8, "italic"), bg=self.panel_color, fg="#aaaaaa", justify="left"
        )
        self.lbl_dynamic_status.pack(fill=tk.X, pady=1)
        
        # 3. Thu thập dữ liệu trực tiếp từ Camera
        webcam_frame = tk.LabelFrame(right_frame, text="3. Thu thập từ Webcam trực tiếp", bg=self.panel_color, fg=self.text_color, padx=8, pady=4, font=("Helvetica", 9, "bold"))
        webcam_frame.pack(fill=tk.X, pady=2)
        
        cam_sel_frame = tk.Frame(webcam_frame, bg=self.panel_color)
        cam_sel_frame.pack(fill=tk.X, pady=(0, 3))
        tk.Label(cam_sel_frame, text="Nguồn Camera (ID):", bg=self.panel_color, fg=self.text_color).pack(side=tk.LEFT)
        self.cam_entry = tk.Entry(cam_sel_frame, textvariable=self.camera_id, width=5, bg="#1e1e24", fg=self.text_color, justify="center")
        self.cam_entry.pack(side=tk.LEFT, padx=5)
        
        self.btn_camera = tk.Button(cam_sel_frame, text="Mở Camera", bg=self.accent_color, fg=self.text_color, font=("Helvetica", 9, "bold"), command=self.toggle_camera, relief=tk.FLAT, width=12)
        self.btn_camera.pack(side=tk.RIGHT)
        
        btn_capture_frame = tk.Frame(webcam_frame, bg=self.panel_color)
        btn_capture_frame.pack(fill=tk.X, pady=3)
        
        self.btn_cap_open = tk.Button(
            btn_capture_frame, 
            text="CHỤP MẮT MỞ\n(Save Open)", 
            bg=self.green_color, 
            fg=self.text_color, 
            font=("Helvetica", 9, "bold"),
            command=lambda: self.save_webcam_capture("open"),
            state=tk.DISABLED,
            relief=tk.FLAT
        )
        self.btn_cap_open.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        
        self.btn_cap_closed = tk.Button(
            btn_capture_frame, 
            text="CHỤP MẮT NHẮM\n(Save Closed)", 
            bg=self.red_color, 
            fg=self.text_color, 
            font=("Helvetica", 9, "bold"),
            command=lambda: self.save_webcam_capture("closed"),
            state=tk.DISABLED,
            relief=tk.FLAT
        )
        self.btn_cap_closed.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))
        
        # 4. Tiền xử lý hàng loạt thư mục ảnh thô có sẵn
        batch_frame = tk.LabelFrame(right_frame, text="4. Tiền xử lý hàng loạt từ thư mục", bg=self.panel_color, fg=self.text_color, padx=8, pady=4, font=("Helvetica", 9, "bold"))
        batch_frame.pack(fill=tk.X, pady=2)
        
        self.selected_batch_dir = tk.StringVar(value="")
        batch_choose_frame = tk.Frame(batch_frame, bg=self.panel_color)
        batch_choose_frame.pack(fill=tk.X)
        
        tk.Label(batch_choose_frame, text="Thư mục ảnh thô:", bg=self.panel_color, fg=self.text_color).pack(side=tk.LEFT)
        btn_select_batch = tk.Button(batch_choose_frame, text="Chọn Thư mục", bg=self.accent_color, fg=self.text_color, command=self.browse_batch_dir, relief=tk.FLAT)
        btn_select_batch.pack(side=tk.RIGHT)
        
        self.lbl_batch_path = tk.Label(batch_frame, text="(Chưa chọn)", font=("Helvetica", 8, "italic"), bg=self.panel_color, fg="#aaaaaa", anchor="w")
        self.lbl_batch_path.pack(fill=tk.X, pady=2)
        
        self.btn_run_batch = tk.Button(
            batch_frame, 
            text="BẮT ĐẦU TRÍCH XUẤT VÀ CẮT MẮT HÀNG LOẠT", 
            bg=self.yellow_color, 
            fg="#121212", 
            font=("Helvetica", 9, "bold"),
            command=self.run_batch_processing,
            relief=tk.FLAT
        )
        self.btn_run_batch.pack(fill=tk.X, pady=(3, 0))
        
        # Cập nhật trạng thái widget ban đầu
        self.update_thresh_ui_state()
        
        # Ghi log bắt đầu
        self.log("Khởi động ứng dụng chuẩn bị dữ liệu AI Drowsiness.")
        self.log(f"Mô hình điểm mốc dlib: {self.predictor_path}")
        self.log(f"Thư mục dataset lưu: {os.path.abspath(self.dataset_dir.get())}")

    # -------------------------------------------------------------------------
    # HÀM LOG & CẤU HÌNH
    # -------------------------------------------------------------------------
    def log(self, message):
        """Ghi thông báo vào log box của GUI."""
        timestamp = time.strftime("%H:%M:%S")
        self.log_txt.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_txt.see(tk.END)
        
    def browse_dataset_dir(self):
        dir_path = filedialog.askdirectory(initialdir=".")
        if dir_path:
            self.dataset_dir.set(dir_path)
            self.init_directories()
            self.log(f"Đã thay đổi thư mục lưu dataset thành: {os.path.abspath(dir_path)}")
            
    def browse_batch_dir(self):
        dir_path = filedialog.askdirectory(initialdir=".")
        if dir_path:
            self.selected_batch_dir.set(dir_path)
            self.lbl_batch_path.config(text=os.path.abspath(dir_path))
            self.log(f"Đã chọn thư mục ảnh thô cần trích xuất: {os.path.abspath(dir_path)}")
            
    def on_padding_change(self, val):
        self.lbl_pad_val.config(text=f"{float(val):.2f}x")
        
    def update_thresh_ui_state(self):
        """Cập nhật trạng thái bật/tắt các thanh trượt/nút của hai cách phân loại."""
        method = self.thresh_method.get()
        if method == 1:
            self.slider_ear_open.config(state=tk.NORMAL)
            self.slider_ear_closed.config(state=tk.NORMAL)
            self.btn_calibrate.config(state=tk.DISABLED)
        else:
            self.slider_ear_open.config(state=tk.DISABLED)
            self.slider_ear_closed.config(state=tk.DISABLED)
            self.btn_calibrate.config(state=tk.NORMAL)

    def start_calibration(self):
        """Khởi động đo baseline mắt mở bình thường trong 2 giây."""
        if not self.camera_running:
            messagebox.showwarning("Cảnh báo", "Vui lòng mở Camera trước khi đo Baseline!")
            return
        self.calibration_active = True
        self.calibration_start_time = time.time()
        self.calibration_list = []
        self.btn_calibrate.config(state=tk.DISABLED, text="ĐANG ĐO (2s)...")
        self.log("Bắt đầu đo Baseline trong 2 giây. Vui lòng nhìn thẳng và mở mắt bình thường...")

    # -------------------------------------------------------------------------
    # HÀM TÍNH TOÁN EAR VÀ CẮT MẮT
    # -------------------------------------------------------------------------
    def calculate_eye_ear(self, eye_pts):
        """Tính toán chỉ số EAR cho 6 điểm mốc của mắt."""
        A = dist.euclidean(eye_pts[1], eye_pts[5])
        B = dist.euclidean(eye_pts[2], eye_pts[4])
        C = dist.euclidean(eye_pts[0], eye_pts[3])
        return (A + B) / (2.0 * C)

    def crop_eye_region(self, img, eye_pts, padding_ratio=1.5):
        """
        Cắt ảnh vùng mắt từ ảnh khuôn mặt, giữ nguyên tỷ lệ aspect ratio 64:34.
        
        Args:
            img: Ảnh đầu vào BGR.
            eye_pts: Mảng chứa tọa độ 6 điểm mốc của mắt.
            padding_ratio: Hệ số lề mở rộng.
            
        Returns:
            eye_resized: Ảnh vùng mắt đã crop và resize về 64x34.
        """
        # Tìm bounding box thô của mắt
        x_pts = [pt[0] for pt in eye_pts]
        y_pts = [pt[1] for pt in eye_pts]
        
        x_min, x_max = min(x_pts), max(x_pts)
        y_min, y_max = min(y_pts), max(y_pts)
        
        eye_width = x_max - x_min
        center_x = int((x_min + x_max) / 2)
        center_y = int((y_min + y_max) / 2)
        
        # Kích thước vùng cắt tính toán để đạt tỷ lệ 64:34 mà không bị bóp méo hình
        # Rộng crop = Rộng mắt thô * padding
        crop_w = int(eye_width * padding_ratio)
        # Cao crop tính từ rộng crop theo tỷ lệ 64:34 (approx 1.88)
        crop_h = int(crop_w * 34.0 / 64.0)
        
        # Tọa độ bounding box cắt vùng mắt
        x1 = max(0, int(center_x - crop_w / 2))
        x2 = min(img.shape[1], int(center_x + crop_w / 2))
        y1 = max(0, int(center_y - crop_h / 2))
        y2 = min(img.shape[0], int(center_y + crop_h / 2))
        
        # Cắt mắt
        eye_crop = img[y1:y2, x1:x2]
        
        # Kiểm tra xem ảnh cắt có hợp lệ không
        if eye_crop.size == 0 or eye_crop.shape[0] == 0 or eye_crop.shape[1] == 0:
            # Dự phòng nếu sát viền ảnh
            return None
            
        # Resize về kích thước chuẩn 64x34 cho CNN
        eye_resized = cv2.resize(eye_crop, (64, 34), interpolation=cv2.INTER_CUBIC)
        return eye_resized

    # -------------------------------------------------------------------------
    # LUỒNG XỬ LÝ CAMERA (WEBCAM)
    # -------------------------------------------------------------------------
    def toggle_camera(self):
        """Kích hoạt hoặc ngắt kết nối Camera."""
        if not self.camera_running:
            # Bật Camera
            try:
                cam_source = int(self.camera_id.get())
            except ValueError:
                cam_source = self.camera_id.get() # Nếu là chuỗi (đường dẫn luồng rtsp)
                
            self.cap = cv2.VideoCapture(cam_source)
            if not self.cap.isOpened():
                messagebox.showerror("Lỗi Camera", "Không thể kết nối tới nguồn Camera!")
                return
                
            self.camera_running = True
            self.btn_camera.config(text="Đóng Camera", bg=self.red_color)
            self.btn_cap_open.config(state=tk.NORMAL)
            self.btn_cap_closed.config(state=tk.NORMAL)
            self.cam_entry.config(state=tk.DISABLED)
            
            # Khởi chạy luồng đọc camera chạy song song
            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.camera_thread.start()
            
            self.log(f"Đã mở camera nguồn: {cam_source}")
            self.lbl_face_status.config(text="ĐANG QUÉT...", fg=self.yellow_color)
            
            # Bắt đầu vòng lặp cập nhật giao diện
            self.update_gui_frame()
        else:
            # Tắt Camera
            self.camera_running = False
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.btn_camera.config(text="Mở Camera", bg=self.accent_color)
            self.btn_cap_open.config(state=tk.DISABLED)
            self.btn_cap_closed.config(state=tk.DISABLED)
            self.cam_entry.config(state=tk.NORMAL)
            
            # Xóa canvas
            self.video_canvas.delete("all")
            self.lbl_live_ear.config(text="EAR Hiện tại: --")
            self.lbl_face_status.config(text="CAMERA TẮT", fg=self.yellow_color)
            self.log("Đã đóng camera.")

    def camera_loop(self):
        """Vòng lặp đọc camera chạy trong Thread phụ."""
        while self.camera_running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            # Đẩy frame vào hàng đợi để Tkinter cập nhật
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(frame)
            time.sleep(0.02) # Giới hạn khoảng 40-50 FPS đầu vào

    def update_gui_frame(self):
        """Cập nhật frame từ hàng đợi lên Canvas và xử lý trích xuất mặt."""
        if not self.camera_running:
            return
            
        try:
            # Lấy frame thô từ queue
            frame = self.frame_queue.get_nowait()
            
            # Lưu bản sao ảnh thô để lưu file chất lượng gốc khi chụp
            self.latest_eyes["frame_orig"] = frame.copy()
            
            # Chuẩn hóa kích thước hiển thị
            h, w = frame.shape[:2]
            target_w = 600
            ratio = target_w / float(w)
            display_frame = cv2.resize(frame, (target_w, int(h * ratio)))
            
            # Đảm bảo ảnh là BGR trước khi chuyển sang Gray
            if len(display_frame.shape) == 2:
                gray = display_frame
            else:
                gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
            
            # Ép kiểu contiguous uint8 cho dlib để tránh lỗi Unsupported image type
            gray = np.ascontiguousarray(gray, dtype=np.uint8)
            rects = self.detector(gray, 0)
            
            if len(rects) > 0:
                rect = rects[0] # Chỉ lấy khuôn mặt đầu tiên phát hiện
                
                # Dự đoán các điểm mốc
                shape = self.predictor(gray, rect)
                shape_pts = shape_to_np(shape)
                
                # Trích xuất 6 điểm mắt trái (42->47) và mắt phải (36->41)
                # Tọa độ này dựa trên kích thước của display_frame
                right_eye_pts = shape_pts[36:42]
                left_eye_pts = shape_pts[42:48]
                
                # Tính EAR
                r_ear = self.calculate_eye_ear(right_eye_pts)
                l_ear = self.calculate_eye_ear(left_eye_pts)
                avg_ear = (r_ear + l_ear) / 2.0
                
                # Kiểm tra đo Baseline
                if self.calibration_active:
                    elapsed = time.time() - self.calibration_start_time
                    if elapsed < 2.0:
                        self.calibration_list.append(avg_ear)
                        cv2.putText(display_frame, f"DO BASELINE: {2.0 - elapsed:.1f}s", (20, 40), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    else:
                        self.calibration_active = False
                        self.btn_calibrate.config(state=tk.NORMAL, text="Đo Baseline (2 giây)")
                        if len(self.calibration_list) > 0:
                            avg_base = np.mean(self.calibration_list)
                            self.baseline_ear.set(avg_base)
                            self.is_calibrated = True
                            self.lbl_dynamic_status.config(
                                text=f"Baseline: {avg_base:.3f}\n(Open >= {avg_base*0.85:.3f}, Closed <= {avg_base*0.65:.3f})",
                                fg=self.green_color
                            )
                            self.log(f"Đo Baseline thành công! Baseline EAR = {avg_base:.3f}")
                        else:
                            messagebox.showerror("Lỗi", "Không đo được Baseline. Hãy nhìn thẳng vào camera.")
                            self.log("Đo Baseline thất bại. Không thu thập được dữ liệu mắt.")
                
                # Phân loại để hiển thị trạng thái lên GUI
                method = self.thresh_method.get()
                if method == 1:
                    ear_open = self.ear_open_fixed.get()
                    ear_closed = self.ear_closed_fixed.get()
                else:
                    base = self.baseline_ear.get()
                    ear_open = base * 0.85
                    ear_closed = base * 0.65
                
                if avg_ear >= ear_open:
                    state_text = "MAT MO (OPEN)"
                    state_color = self.green_color
                elif avg_ear <= ear_closed:
                    state_text = "MAT NHAM (CLOSED)"
                    state_color = self.red_color
                else:
                    state_text = "TRUNG GIAN (SKIP)"
                    state_color = self.yellow_color
                
                # Vẽ 68 landmarks màu vàng
                for (x, y) in shape_pts:
                    cv2.circle(display_frame, (x, y), 2, (0, 255, 255), -1)
                    
                # Vẽ viền xanh lá bao quanh mắt
                left_hull = cv2.convexHull(left_eye_pts)
                right_hull = cv2.convexHull(right_eye_pts)
                cv2.drawContours(display_frame, [left_hull], -1, (0, 255, 0), 1)
                cv2.drawContours(display_frame, [right_hull], -1, (0, 255, 0), 1)
                
                # Cập nhật thông số hiển thị nhanh
                self.lbl_live_ear.config(text=f"EAR Hiện tại: {avg_ear:.2f}")
                self.lbl_face_status.config(text=f"Trạng thái: {state_text}", fg=state_color)
                
                # Trích xuất mắt từ ảnh gốc (để giữ độ sắc nét tốt nhất khi làm dataset)
                # Để cắt từ ảnh gốc, ta cần tính toán tọa độ tương ứng trên ảnh gốc
                scale_inv = 1.0 / ratio
                orig_right_pts = (right_eye_pts * scale_inv).astype(int)
                orig_left_pts = (left_eye_pts * scale_inv).astype(int)
                
                pad = self.padding_factor.get()
                left_eye_crop = self.crop_eye_region(frame, orig_left_pts, pad)
                right_eye_crop = self.crop_eye_region(frame, orig_right_pts, pad)
                
                # Lưu thông tin mắt mới nhất để ghi file khi bấm nút chụp
                self.latest_eyes["left"] = left_eye_crop
                self.latest_eyes["right"] = right_eye_crop
                self.latest_eyes["left_ear"] = l_ear
                self.latest_eyes["right_ear"] = r_ear
                self.latest_eyes["left_pts"] = orig_left_pts.tolist()
                self.latest_eyes["right_pts"] = orig_right_pts.tolist()
                
            else:
                # Nếu vẫn đang calibration hoạt động nhưng không thấy mặt
                if self.calibration_active:
                    elapsed = time.time() - self.calibration_start_time
                    if elapsed < 2.0:
                        cv2.putText(display_frame, f"KHONG THAY MAT... {2.0 - elapsed:.1f}s", (20, 40), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    else:
                        self.calibration_active = False
                        self.btn_calibrate.config(state=tk.NORMAL, text="Đo Baseline (2 giây)")
                        self.log("Đo Baseline kết thúc nhưng không phát hiện thấy mặt.")
                
                self.lbl_live_ear.config(text="EAR Hiện tại: --")
                self.lbl_face_status.config(text="KHÔNG THẤY KHUÔN MẶT", fg=self.red_color)
                self.latest_eyes["left"] = None
                self.latest_eyes["right"] = None
                
            # Đổi định dạng hiển thị lên Tkinter Canvas
            cv2_img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cv2_img)
            img_tk = ImageTk.PhotoImage(image=img)
            
            # Cập nhật Canvas
            self.video_canvas.image = img_tk
            self.video_canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
            
        except queue.Empty:
            pass
        except Exception as e:
            # Ghi lỗi nhẹ lên nhãn trạng thái để người dùng biết mà không crash giao diện
            self.lbl_live_ear.config(text="EAR Hiện tại: --")
            self.lbl_face_status.config(text=f"LỖI: {str(e)[:25]}...", fg=self.red_color)
            
        # Lặp lại cập nhật sau 20ms
        self.root.after(20, self.update_gui_frame)

    # -------------------------------------------------------------------------
    # HÀM CHỤP LƯU TRỰC TIẾP TỪ WEBCAM (THỦ CÔNG)
    # -------------------------------------------------------------------------
    def save_webcam_capture(self, label):
        """Lưu hai ảnh vùng mắt hiện tại từ webcam vào dataset."""
        if not self.camera_running:
            return
            
        if self.latest_eyes["left"] is None or self.latest_eyes["right"] is None:
            messagebox.showwarning("Cảnh báo", "Không thể chụp! Hiện không phát hiện thấy khuôn mặt/mắt.")
            return
            
        base_dir = self.dataset_dir.get()
        target_folder = os.path.join(base_dir, label)
        os.makedirs(target_folder, exist_ok=True)
        
        timestamp = int(time.time() * 1000)
        csv_path = os.path.join(base_dir, "dataset_features.csv")
        
        # Lưu mắt trái
        left_filename = f"eye_left_{timestamp}.jpg"
        left_path = os.path.join(target_folder, left_filename)
        cv2.imwrite(left_path, self.latest_eyes["left"])
        
        # Lưu mắt phải
        right_filename = f"eye_right_{timestamp}.jpg"
        right_path = os.path.join(target_folder, right_filename)
        cv2.imwrite(right_path, self.latest_eyes["right"])
        
        # Ghi thông số vào CSV
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Ghi mắt trái
            writer.writerow([
                left_filename, "webcam", "left", 
                f"{self.latest_eyes['left_ear']:.4f}", 
                str(self.latest_eyes['left_pts']), 
                label, time.strftime("%Y-%m-%d %H:%M:%S")
            ])
            # Ghi mắt phải
            writer.writerow([
                right_filename, "webcam", "right", 
                f"{self.latest_eyes['right_ear']:.4f}", 
                str(self.latest_eyes['right_pts']), 
                label, time.strftime("%Y-%m-%d %H:%M:%S")
            ])
            
        self.log(f"Đã lưu mắt ({label.upper()}): L_EAR={self.latest_eyes['left_ear']:.2f}, R_EAR={self.latest_eyes['right_ear']:.2f}")
        
        # Tạo hiệu ứng nhấp nháy màn hình báo hiệu chụp thành công
        self.video_canvas.config(bg="white")
        self.root.after(50, lambda: self.video_canvas.config(bg="#0f0f12"))

    # -------------------------------------------------------------------------
    # HÀM TIỀN XỬ LÝ HÀNG LOẠT (BATCH PROCESSING)
    # -------------------------------------------------------------------------
    def run_batch_processing(self):
        """Khởi động luồng chạy xử lý hàng loạt để không đơ GUI."""
        src_dir = self.selected_batch_dir.get()
        if not src_dir or not os.path.exists(src_dir):
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn thư mục chứa ảnh thô hợp lệ trước!")
            return
            
        # Disable các nút bấm để tránh click chồng chéo
        self.btn_run_batch.config(state=tk.DISABLED, text="ĐANG XỬ LÝ HÀNG LOẠT...")
        self.btn_camera.config(state=tk.DISABLED)
        
        # Tạo thread phụ xử lý
        batch_thread = threading.Thread(target=self.batch_worker, args=(src_dir,), daemon=True)
        batch_thread.start()

    def batch_worker(self, src_dir):
        """Luồng chạy phụ xử lý quét ảnh, trích xuất đặc trưng và cắt mắt."""
        # Tìm danh sách file ảnh
        valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        files = [f for f in os.listdir(src_dir) if f.lower().endswith(valid_extensions)]
        
        total_files = len(files)
        if total_files == 0:
            self.root.after(0, lambda: self.finish_batch_job(0, "Thư mục không chứa bất kỳ ảnh nào!"))
            return
            
        self.root.after(0, lambda: self.log(f"Bắt đầu tiền xử lý hàng loạt {total_files} ảnh..."))
        
        success_count = 0
        skip_count = 0
        
        base_dir = self.dataset_dir.get()
        csv_path = os.path.join(base_dir, "dataset_features.csv")
        pad = self.padding_factor.get()
        
        # Lấy ngưỡng phân loại theo cấu hình được chọn
        method = self.thresh_method.get()
        if method == 1:
            ear_open = self.ear_open_fixed.get()
            ear_closed = self.ear_closed_fixed.get()
        else:
            base = self.baseline_ear.get()
            ear_open = base * 0.85
            ear_closed = base * 0.65
        
        try:
            for idx, filename in enumerate(files):
                try:
                    file_path = os.path.join(src_dir, filename)
                    img = cv2.imread(file_path)
                    
                    if img is None:
                        self.root.after(0, lambda f=filename: self.log(f"[BỎ QUA] Lỗi đọc ảnh {f}"))
                        skip_count += 1
                        continue
                        
                    # Đảm bảo ảnh là BGR trước khi chuyển sang Gray
                    if len(img.shape) == 2:
                        gray = img
                    else:
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    
                    # Ép kiểu contiguous uint8 cho dlib
                    gray = np.ascontiguousarray(gray, dtype=np.uint8)
                    rects = self.detector(gray, 0)
                    
                    if len(rects) == 0:
                        self.root.after(0, lambda f=filename: self.log(f"[BỎ QUA] Không tìm thấy khuôn mặt trong {f}"))
                        skip_count += 1
                        continue
                        
                    # Xử lý khuôn mặt đầu tiên phát hiện được
                    rect = rects[0]
                    shape = self.predictor(gray, rect)
                    shape_pts = shape_to_np(shape)
                    
                    # Lấy tọa độ mắt
                    right_eye_pts = shape_pts[36:42]
                    left_eye_pts = shape_pts[42:48]
                    
                    # Tính chỉ số EAR
                    r_ear = self.calculate_eye_ear(right_eye_pts)
                    l_ear = self.calculate_eye_ear(left_eye_pts)
                    avg_ear = (r_ear + l_ear) / 2.0
                    
                    # Phân loại nhãn tự động dựa trên hai ngưỡng (bỏ qua khoảng chuyển tiếp lờ đờ)
                    if avg_ear >= ear_open:
                        label = "open"
                    elif avg_ear <= ear_closed:
                        label = "closed"
                    else:
                        # Nằm trong khoảng chuyển tiếp lờ đờ, bỏ qua để làm sạch dữ liệu
                        self.root.after(0, lambda f=filename, e=avg_ear: 
                                       self.log(f"[BỎ QUA] {f} -> EAR: {e:.3f} (Khoảng trung gian: {ear_closed:.2f} - {ear_open:.2f})"))
                        skip_count += 1
                        continue
                        
                    target_folder = os.path.join(base_dir, label)
                    os.makedirs(target_folder, exist_ok=True)
                    
                    # Tiến hành crop mắt
                    left_crop = self.crop_eye_region(img, left_eye_pts, pad)
                    right_crop = self.crop_eye_region(img, right_eye_pts, pad)
                    
                    if left_crop is None or right_crop is None:
                        self.root.after(0, lambda f=filename: self.log(f"[BỎ QUA] Vùng mắt bị sát biên không thể cắt trong {f}"))
                        skip_count += 1
                        continue
                        
                    # Lưu ảnh mắt trái/phải đã cắt
                    base_name, _ = os.path.splitext(filename)
                    left_eye_filename = f"eye_left_{base_name}.jpg"
                    right_eye_filename = f"eye_right_{base_name}.jpg"
                    
                    cv2.imwrite(os.path.join(target_folder, left_eye_filename), left_crop)
                    cv2.imwrite(os.path.join(target_folder, right_eye_filename), right_crop)
                    
                    # Ghi thông số vào CSV
                    with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            left_eye_filename, filename, "left", 
                            f"{l_ear:.4f}", str(left_eye_pts.tolist()), 
                            label, time.strftime("%Y-%m-%d %H:%M:%S")
                        ])
                        writer.writerow([
                            right_eye_filename, filename, "right", 
                            f"{r_ear:.4f}", str(right_eye_pts.tolist()), 
                            label, time.strftime("%Y-%m-%d %H:%M:%S")
                        ])
                        
                    success_count += 1
                    progress = int((idx + 1) / total_files * 100)
                    self.root.after(0, lambda f=filename, e=avg_ear, l=label, p=progress: 
                                   self.log(f"[{p}%] Đã xử lý: {f} -> EAR: {e:.2f} -> Phân loại: {l.upper()}"))
                except Exception as file_err:
                    self.root.after(0, lambda f=filename, err=str(file_err): self.log(f"[LỖI] Lỗi khi xử lý {f}: {err}"))
                    skip_count += 1
        except Exception as e:
            self.root.after(0, lambda err=str(e): self.log(f"[LỖI HỆ THỐNG] Lỗi nghiêm trọng: {err}"))
        finally:
            # Hoàn thành xử lý hàng loạt
            msg = f"Đã trích xuất thành công {success_count * 2} mắt từ {success_count} ảnh mặt. Bỏ qua {skip_count} ảnh."
            self.root.after(0, lambda: self.finish_batch_job(success_count, msg))

    def finish_batch_job(self, success_count, message):
        """Khôi phục trạng thái nút bấm trên giao diện và hiển thị thông báo hoàn thành."""
        self.btn_run_batch.config(state=tk.NORMAL, text="BẮT ĐẦU TRÍCH XUẤT VÀ CẮT MẮT HÀNG LOẠT")
        self.btn_camera.config(state=tk.NORMAL)
        self.log(message)
        messagebox.showinfo("Hoàn thành", message)

if __name__ == "__main__":
    # Thiết lập thư mục gốc
    os.makedirs("models", exist_ok=True)
    
    root = tk.Tk()
    app = DrowsinessDataPrepApp(root)
    root.mainloop()
