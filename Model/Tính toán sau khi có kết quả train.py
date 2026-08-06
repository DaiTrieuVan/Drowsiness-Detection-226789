import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Config
MODEL_PATH = "drowiness.h5"
TRAIN_DIR = "Train"
IMG_WIDTH = 64
IMG_HEIGHT = 34
RANDOM_STATE = 42 

# Load data
X, y = [], []
classes = {"Closed": 0, "Open": 1}

for label_name, label_idx in classes.items():
    folder = os.path.join(TRAIN_DIR, label_name)
    for fname in os.listdir(folder):
        img_path = os.path.join(folder, fname)
        img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        X.append(img_to_array(img) / 255.0)
        y.append(label_idx)

X = np.array(X)
y = np.array(y)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE
)

# Evaluate
model = load_model(MODEL_PATH)
y_pred = np.argmax(model.predict(X_test), axis=1)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Closed", "Open"]))