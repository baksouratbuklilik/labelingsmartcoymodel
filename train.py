import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
from tqdm import tqdm
import time

# ------------------------
# Pilihan scaler
# ------------------------
use_scaler = True      # True/False, aktifkan scaling
scaler_type = "minmax" # "standard" atau "minmax"

if use_scaler:
    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "minmax":
        scaler = MinMaxScaler()
else:
    scaler = None

# ------------------------
# HOG Descriptor
# ------------------------
hog = cv2.HOGDescriptor(_winSize=(128,128),
                        _blockSize=(16,16),
                        _blockStride=(8,8),
                        _cellSize=(8,8),
                        _nbins=9)

# ------------------------
# Fungsi augmentasi
# ------------------------
def augment_image(img):
    aug_list = []
    # Flip horizontal
    aug_list.append(cv2.flip(img, 1))
    # Rotasi 90 / 180 / 270
    aug_list.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    aug_list.append(cv2.rotate(img, cv2.ROTATE_180))
    aug_list.append(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
    # Brightness
    aug_list.append(cv2.convertScaleAbs(img, alpha=1.2, beta=10))
    aug_list.append(cv2.convertScaleAbs(img, alpha=0.8, beta=-10))
    return aug_list

# ------------------------
# Load dataset per folder
# ------------------------
def load_images_from_folder(folder_path, label, augment=False):
    features = []
    labels = []

    file_list = os.listdir(folder_path)
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')

    print(f"\n📂 Memuat folder: {folder_path} ({len(file_list)} file)")

    for filename in tqdm(file_list, desc=f"Loading {folder_path}"):
        if not filename.lower().endswith(valid_ext):
            continue  # skip non-image

        img_path = os.path.join(folder_path, filename)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Resize & grayscale
        img = cv2.resize(img, (128,128))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # HOG features
        features.append(hog.compute(gray).flatten())
        labels.append(label)

        # Augmentasi jika diminta
        if augment:
            for aug in augment_image(gray):
                features.append(hog.compute(aug).flatten())
                labels.append(label)

    return features, labels

# ------------------------
# Load dataset
# ------------------------
dataset_dir = "DataLabel/train/"
classes = ["bercak_daun", "daun_berlubang", "daun_busuk", "hijau_sehat"]

X = []
y = []

print("🔍 Mendeteksi kelas:", classes)

for idx, class_name in enumerate(classes):
    path = os.path.join(dataset_dir, class_name)
    # Augment hanya untuk kelas minor
    augment = True if class_name in ["daun_berlubang", "daun_busuk"] else False
    feat, lab = load_images_from_folder(path, idx, augment=augment)
    X.extend(feat)
    y.extend(lab)

X = np.array(X)
y = np.array(y)

# ------------------------
# Split dataset
# ------------------------
print("\n📊 Split dataset menjadi train/test...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ------------------------
# Scaling
# ------------------------
if scaler is not None:
    print("⚙️ Normalisasi fitur dengan", scaler_type, "...")
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
else:
    print("⚙️ Scaling dimatikan, pakai HOG raw features")

# ------------------------
# Train SVM dengan class_weight
# ------------------------
print("\n🚀 Melatih model SVM... mohon tunggu")
for _ in tqdm(range(100), desc="Training progress"):
    time.sleep(0.01)  # gimmick progress

model = SVC(kernel='rbf', C=50, gamma=0.005, probability=True, class_weight='balanced')
model.fit(X_train, y_train)

# ------------------------
# Evaluasi
# ------------------------
print("\n📈 Evaluasi model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Akurasi:", acc)

# ------------------------
# Save model & scaler
# ------------------------
joblib.dump(model, "svm_hog_model_balanced.pkl")
if scaler is not None:
    joblib.dump(scaler, "hog_scaler.pkl")
    print("\n💾 Model dan scaler berhasil disimpan sebagai svm_hog_model_balanced.pkl dan hog_scaler.pkl")
else:
    print("\n💾 Model berhasil disimpan sebagai svm_hog_model_balanced.pkl (tanpa scaler)")
