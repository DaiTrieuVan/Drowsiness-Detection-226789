import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance

# Dùng API mới: mediapipe.tasks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

EAR_THRESHOLD = 0.25
IMG_PATH = r"D:\gta5\0 FaceImages\Fatigue Subjects\image_9831 (2).jpg"

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

def compute_ear(landmarks, eye_indices, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]
    A = distance.euclidean(pts[1], pts[5])
    B = distance.euclidean(pts[2], pts[4])
    C = distance.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C)

def apply_clahe_color(frame, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Áp dụng CLAHE lên kênh L (Lightness) của hệ màu LAB để cải thiện độ tương phản cục bộ."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# Download model: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
base_options = mp_python.BaseOptions(model_asset_path='face_landmarker.task')
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1
)
detector = vision.FaceLandmarker.create_from_options(options)

img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    print(f"Không thể đọc ảnh tại: {IMG_PATH}")
    exit()

h, w = img_bgr.shape[:2] #lấy chiều cao và chiều rộng của ảnh

# Áp dụng CLAHE màu để cân bằng ánh sáng trước khi đưa vào MediaPipe
img_enhanced = apply_clahe_color(img_bgr)
img_rgb = cv2.cvtColor(img_enhanced, cv2.COLOR_BGR2RGB) #Chuyển ảnh sang định dạng RGB

mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb) #tạo ảnh
result = detector.detect(mp_image) #detection khuôn mặt

if not result.face_landmarks:
    print("Không phát hiện khuôn mặt!")
else:
    lm = result.face_landmarks[0]
    print(type(lm))
    ear_left  = compute_ear(lm, LEFT_EYE,  w, h)
    ear_right = compute_ear(lm, RIGHT_EYE, w, h)
    ear_avg   = (ear_left + ear_right) / 2.0

    status = "MO" if ear_avg >= EAR_THRESHOLD else "NHAM"
    color  = (0, 200, 0) if status == "MO" else (0, 0, 220)

    for eye_pts in [LEFT_EYE, RIGHT_EYE]:
        pts_px = [(int(lm[i].x * w), int(lm[i].y * h)) for i in eye_pts]
        for p in pts_px:
            cv2.circle(img_enhanced, p, 3, color, -1)
        cv2.polylines(img_enhanced, [np.array(pts_px)], True, color, 1)

    cv2.putText(img_enhanced, f"EAR: {ear_avg:.3f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(img_enhanced, f"MAT: {status}",      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

    print(f"EAR: {ear_avg:.4f} → {status}")
    cv2.imwrite("result.jpg", img_enhanced)
    cv2.imshow("Original Frame", img_bgr)
    cv2.imshow("Enhanced Frame with CLAHE", img_enhanced)
    cv2.waitKey(0)