import sys
import os
import subprocess
import time

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

EXPERIMENTS = [
    ("Thử nghiệm V6 (SeparableConv / MobileNet Style)", os.path.join(SCRIPT_DIR, "train_v6_separable_conv.py")),
    ("Thử nghiệm V7 (RMSprop + Cosine Decay)", os.path.join(SCRIPT_DIR, "train_v7_rmsprop_cosine.py")),
    ("Thử nghiệm V8 (Focal Loss / Hard Example Mining)", os.path.join(SCRIPT_DIR, "train_v8_focal_loss.py")),
    ("Thử nghiệm V9 (Deep CNN 4-Blocks + BatchNorm + LeakyReLU)", os.path.join(SCRIPT_DIR, "train_v9_deep_batchnorm.py")),
    ("Thử nghiệm V10 (Ultimate Hybrid Model)", os.path.join(SCRIPT_DIR, "train_v10_ultimate_hybrid.py"))
]

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 BẮT ĐẦU CHƯƠNG TRÌNH HUẤN LUYỆN TỰ ĐỘNG BAN ĐÊM (V6 -> V10)")
    print(f"-> Tổng số thử nghiệm: {len(EXPERIMENTS)}")
    print("=" * 70)

    start_total_time = time.time()
    results = []

    os.environ["PYTHONIOENCODING"] = "utf-8"

    for idx, (name, script_path) in enumerate(EXPERIMENTS, start=6):
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] 🟢 BẮT ĐẦU {name} ...")
        t0 = time.time()
        
        cmd = [sys.executable, script_path]
        try:
            res = subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
            elapsed = time.time() - t0
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ✅ HOÀN THÀNH {name} (Thời gian: {elapsed/60:.2f} phút)")
            results.append((name, "Thành công", f"{elapsed/60:.2f} phút"))
        except Exception as e:
            elapsed = time.time() - t0
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] ❌ LỖI KHI CHẠY {name}: {e}")
            results.append((name, f"Lỗi: {e}", f"{elapsed/60:.2f} phút"))

    total_elapsed = time.time() - start_total_time
    print("\n" + "=" * 70)
    print(f"🎉 TẤT CẢ CÁC THỬ NGHIỆM ĐÊM NAY (V6 -> V10) ĐÃ HOÀN TẤT!")
    print(f"-> Tổng thời gian chạy: {total_elapsed/3600:.2f} giờ ({total_elapsed/60:.2f} phút)")
    print("=" * 70)
    for name, status, duration in results:
        print(f" - {name}: {status} ({duration})")
