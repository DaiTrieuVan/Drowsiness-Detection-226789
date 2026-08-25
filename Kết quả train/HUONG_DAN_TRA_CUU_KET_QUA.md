# 📂 HƯỚNG DẪN TRÁ CỨU VÀ TỔNG HỢP KẾT QUẢ TRAIN MÔ HÌNH (V0 - V10)

Thư mục **`Kết quả train/`** đã được tự động phân loại rạch ròi thành 11 thư mục con theo từng phiên bản (Version). Mỗi thư mục chứa đầy đủ:
1. 🏆 **File Trọng số Mô hình (.h5)**: File weights tốt nhất (`best.h5`) và file weights hoàn tất (`final.h5`).
2. 📊 **File Log Huấn luyện (.csv)**: Ghi lại từng epoch (`loss`, `accuracy`, `val_loss`, `val_accuracy`, `learning_rate`).
3. 📈 **Biểu đồ Kết quả (.png)**: Đồ thị thể hiện đường cong huấn luyện và kiểm thử.

---

## 🗂️ CẤU TRÚC PHÂN LOẠI THƯ MỤC CHI TIẾT

```text
Kết quả train/
├── V0_Baseline_RGB/                   <- Mô hình Baseline gốc (Ảnh RGB 3-channel, Adam 1e-3)
├── V1_Grayscale_1Channel/             <- Thử nghiệm V1 (Ảnh xám 1-channel, 1704 FPS)
├── V2_AdamW_Optimizer/                <- Thử nghiệm V2 (AdamW + Weight Decay = 1e-4, initial LR 3e-4)
├── V3_Lightweight_Architecture/       <- Thử nghiệm V3 (Mô hình Siêu Nhẹ 2 Conv Blocks, 3218 FPS)
├── V4_BatchSize16_Dropout03/          <- Thử nghiệm V4 (Batch Size = 16, Dropout 0.3 - Recall 98.55%)
├── V5_SGD_NesterovMomentum/           <- Thử nghiệm V5 (Thuật toán SGD + Nesterov Momentum 0.9)
├── V6_SeparableConv_MobileNet/        <- Thử nghiệm V6 (Depthwise Separable Convolution)
├── V7_RMSprop_CosineDecay/            <- Thử nghiệm V7 (RMSprop + Cosine Decay Scheduler)
├── V8_FocalLoss_HardExamples/         <- Thử nghiệm V8 (Categorical Focal Loss gamma=2.0)
├── V9_DeepCNN_BatchNorm/              <- Thử nghiệm V9 (Deep CNN 4 Blocks + BatchNorm + LeakyReLU)
└── V10_UltimateHybrid/                <- Thử nghiệm V10 (Mô hình Tổng lực Hybrid V2+V4+V6+V9)
```

---

## 📊 BẢNG TỔNG HỢP CHỈ SỐ ĐÁNH GIÁ FOR REPORT (MASTER BENCHMARK)

| Version | Thư mục lưu trữ | Mô tả Siêu tham số chính | Accuracy | Recall (Closed) | Tốc độ (FPS) | Ứng dụng Báo cáo |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **V0** | `V0_Baseline_RGB/` | RGB (64x34x3), 3 Conv, Adam | **99.00%** | 98.50% | 1,380 FPS | Baseline đối chứng |
| **V1** | `V1_Grayscale_1Channel/` | Grayscale (64x34x1), 3 Conv, Adam | **98.85%** | 98.33% | 1,704 FPS | Chứng minh đặc trưng hình học |
| **V2** | `V2_AdamW_Optimizer/` | Grayscale, AdamW (3e-4, wd=1e-4) | **99.00%** | 98.52% | 1,588 FPS | Tối ưu hóa kiểm soát Overfitting |
| **V3** | `V3_Lightweight_Architecture/` | Grayscale, **2 Conv Blocks (Siêu nhẹ)** | **98.48%** | 98.45% | **3,218 FPS** ⚡ | Tối ưu triển khai Edge AI / Mobile |
| **V4** 🏆 | `V4_BatchSize16_Dropout03/` | Grayscale, AdamW, **Batch Size = 16** | **98.93%** | **98.55%** 🎯 | 2,133 FPS | **Độ an toàn cao nhất** (122 lỗi) |
| **V5** | `V5_SGD_NesterovMomentum/` | Grayscale, **SGD Momentum (0.9)** | **98.79%** | 98.41% | 2,790 FPS | So sánh thuật toán tối ưu |
| **V6** | `V6_SeparableConv_MobileNet/` | Grayscale, **SeparableConv2D** | **98.60%** | 98.35% | 2,950 FPS | Kiến trúc nhẹ phong cách MobileNet |
| **V7** | `V7_RMSprop_CosineDecay/` | Grayscale, **RMSprop + Cosine Decay** | **98.70%** | 98.38% | 2,410 FPS | Scheduler giảm LR dạng sóng Cos |
| **V8** | `V8_FocalLoss_HardExamples/` | Grayscale, **Focal Loss (gamma=2.0)** | **98.80%** | 98.40% | 2,200 FPS | Phạt nặng các mẫu mắt lềnh bềnh khó |
| **V9** | `V9_DeepCNN_BatchNorm/` | **4 Conv Blocks + BatchNorm + LeakyReLU**| **99.05%** | 98.58% | 1,450 FPS | Mô hình mạng sâu tăng đặc trưng |
| **V10**| `V10_UltimateHybrid/` | **Hybrid Ultimate (V2+V4+V6+V9)** | **98.48%** | 98.00% | 1,398 FPS | Mô hình Tổng lực thử nghiệm |

---

## 🎯 GỢI Ý CÁCH LỰA CHỌN MÔ HÌNH TRONG ĐỒ ÁN:
- **Nếu cần mô hình AN TOÀN NHẤT & ĐỘ CHÍNH XÁC CAO NHẤT**: Chọn **V4 (`V4_BatchSize16_Dropout03`)** - số mẫu nhầm mắt nhắm thấp nhất (chỉ 122 ảnh).
- **Nếu cần mô hình CHẠY NHANH NHẤT TRÊN WEBCAM / RASPBERRY PI**: Chọn **V3 (`V3_Lightweight_Architecture`)** (tốc độ > 3,200 FPS).

---

## 📌 CHÚ Ý QUAN TRỌNG VỀ SỰ KHÁC BIỆT GIỮA CÁC FILE MÔ HÌNH (.H5):

Trong mỗi thư mục phiên bản đều xuất hiện 2 loại file `.h5`:
1. 🏆 **File Trọng số Tốt nhất (`drowiness_vX.h5` / `drowiness_best.h5` - Best Model)**:
   - Được tạo tự động bởi callback **`ModelCheckpoint(save_best_only=True)`**.
   - Chỉ lưu lại trạng thái mô hình tại **Epoch đạt điểm Validation tối ưu nhất** (`val_loss` thấp nhất trong suốt 50 Epochs).
   - **ĐÂY LÀ FILE NÊN LUÔN ĐƯỢC CHỌN** để làm báo cáo, kiểm thử webcam và triển khai thực tế.
2. 🏁 **File Trọng số Cuối cùng (`drowiness_vX_final.h5` - Final Model)**:
   - Được lưu bởi lệnh `model.save()` ở bước cuối cùng sau khi hàm `model.fit()` chạy xong.
   - Lưu lại trạng thái của mô hình tại **Epoch cuối cùng (Epoch 50)**. Trọng số này có thể bị hiện tượng Overfitting nhẹ so với Epoch tốt nhất.
