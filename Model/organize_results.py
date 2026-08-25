import sys
import os
import shutil

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_BASE = os.path.join(ROOT_DIR, "Kết quả train")

MAPPINGS = {
    "V0_Baseline_RGB": [
        "drowiness_best.h5", "drowiness_fixed.h5", "drowiness_final.h5",
        "baseline_training_log.csv", "training_results_fixed.png"
    ],
    "V1_Grayscale_1Channel": [
        "drowiness_v1_grayscale.h5", "drowiness_v1_grayscale_final.h5",
        "v1_grayscale_training_log.csv", "v1_grayscale_results.png"
    ],
    "V2_AdamW_Optimizer": [
        "drowiness_v2_adamw.h5", "drowiness_v2_adamw_final.h5",
        "v2_adamw_training_log.csv", "v2_adamw_results.png"
    ],
    "V3_Lightweight_Architecture": [
        "drowiness_v3_lightweight.h5", "drowiness_v3_lightweight_final.h5",
        "v3_lightweight_training_log.csv", "v3_lightweight_results.png"
    ],
    "V4_BatchSize16_Dropout03": [
        "drowiness_v4_batch16.h5", "drowiness_v4_batch16_final.h5",
        "v4_batch16_training_log.csv", "v4_batch16_results.png"
    ],
    "V5_SGD_NesterovMomentum": [
        "drowiness_v5_sgd.h5", "drowiness_v5_sgd_final.h5",
        "v5_sgd_training_log.csv", "v5_sgd_results.png"
    ],
    "V6_SeparableConv_MobileNet": [
        "drowiness_v6_separable.h5", "drowiness_v6_separable_final.h5",
        "v6_separable_conv_training_log.csv", "v6_separable_conv_results.png"
    ],
    "V7_RMSprop_CosineDecay": [
        "drowiness_v7_rmsprop.h5", "drowiness_v7_rmsprop_final.h5",
        "v7_rmsprop_cosine_training_log.csv", "v7_rmsprop_cosine_results.png"
    ],
    "V8_FocalLoss_HardExamples": [
        "drowiness_v8_focal.h5", "drowiness_v8_focal_final.h5",
        "v8_focal_loss_training_log.csv", "v8_focal_loss_results.png"
    ],
    "V9_DeepCNN_BatchNorm": [
        "drowiness_v9_deep.h5", "drowiness_v9_deep_final.h5",
        "v9_deep_batchnorm_log.csv", "v9_deep_batchnorm_results.png"
    ],
    "V10_UltimateHybrid": [
        "drowiness_v10_ultimate.h5", "drowiness_v10_ultimate_final.h5",
        "v10_ultimate_hybrid_log.csv", "v10_ultimate_hybrid_results.png"
    ]
}

def organize():
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    print("=" * 60)
    print("🚀 ĐANG TIẾN HÀNH DI CHUYỂN VÀ DỌN DẸP THƯ MỤC CẤP RỄ...")
    print("=" * 60)

    moved_count = 0
    for folder, files in MAPPINGS.items():
        folder_path = os.path.join(OUTPUT_BASE, folder)
        os.makedirs(folder_path, exist_ok=True)
        count_in_folder = 0
        for f in files:
            src = os.path.join(ROOT_DIR, f)
            dst = os.path.join(folder_path, f)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                os.remove(src)
                count_in_folder += 1
                moved_count += 1
            elif os.path.exists(dst):
                count_in_folder += 1
        print(f" -> [Folder] {folder}: Đang lưu trữ {count_in_folder}/{len(files)} tệp tin.")

    print(f"\n✅ ĐÃ DỌN DẸP XONG! Đã di chuyển {moved_count} tệp tin từ thư mục gốc vào 'Kết quả train/'.")

if __name__ == "__main__":
    organize()

