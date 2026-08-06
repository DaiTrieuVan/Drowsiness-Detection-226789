import os
import cv2
import time
import argparse
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description="Capture webcam frames to images for training")
    p.add_argument("--output", "-o", default="data/frames", help="Output directory (relative to script)")
    p.add_argument("--prefix", "-p", default="frame", help="Filename prefix")
    p.add_argument("--every", "-e", type=int, default=1, help="Save every Nth frame (default 1)")
    p.add_argument("--interval", "-i", type=float, default=0.0, help="Minimum seconds between saves (0 to disable)")
    p.add_argument("--max", "-m", type=int, default=0, help="Maximum images to save (0 = unlimited)")
    p.add_argument("--resize", "-r", type=int, default=0, help="Resize shorter edge to this size (0 to keep original)")
    p.add_argument("--camera", type=int, default=0, help="Camera index for cv2.VideoCapture")
    return p.parse_args()


def main():
    args = parse_args()
    base = Path(__file__).parent
    outdir = base.joinpath(args.output)
    orig_dir = outdir.joinpath("orig")
    orig_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Cannot open camera. Check the camera index or drivers.")
        return

    frame_idx = 0
    saved = 0
    last_saved = 0.0
    saving_mode = False

    print("Nhấn 's' để bắt đầu/dừng lưu (toggle), 'q' để thoát")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            if args.resize > 0:
                h, w = frame.shape[:2]
                if h < w:
                    nh = args.resize
                    nw = int(w * (args.resize / h))
                else:
                    nw = args.resize
                    nh = int(h * (args.resize / w))
                frame = cv2.resize(frame, (nw, nh))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s'):
                saving_mode = not saving_mode

            save_now = False
            if saving_mode:
                # interval-based takes priority if >0
                if args.interval > 0.0:
                    if (time.time() - last_saved) >= args.interval:
                        save_now = True
                else:
                    if (frame_idx % max(1, args.every)) == 0:
                        save_now = True

            if save_now and (args.max == 0 or saved < args.max):
                orig_out = orig_dir.joinpath(f"{args.prefix}_orig_{saved:06d}.jpg")
                orig_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                cv2.imwrite(str(orig_out), orig_img)

                saved += 1
                last_saved = time.time()
                print(f"Saved {saved} original images")

            display = frame.copy()
            # draw UI buttons in top-left
            cv2.rectangle(display, (8, 8), (260, 80), (50, 50, 50), -1)
            cv2.putText(display, "S: Start/Stop Save", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(display, "Q: Quit", (16, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            status_text = "RECORDING" if saving_mode else "IDLE"
            status_color = (0, 180, 0) if saving_mode else (0, 0, 180)
            cv2.putText(display, status_text, (180, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
            cv2.putText(display, f"Saved: {saved}", (16, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.imshow("Capture", display)
            frame_idx += 1

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Finished. Total images saved: {saved}")


if __name__ == "__main__":
    main()
