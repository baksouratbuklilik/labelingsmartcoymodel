import cv2
import joblib
import numpy as np
import os

# -----------------------------
# Load model dan scaler
# -----------------------------
model = joblib.load("svm_hog_model_balanced.pkl")
scaler = joblib.load("hog_scaler.pkl")  # jika pakai scaler
hog = cv2.HOGDescriptor(_winSize=(128,128),
                        _blockSize=(16,16),
                        _blockStride=(8,8),
                        _cellSize=(8,8),
                        _nbins=9)

classes = ["bercak_daun", "daun_berlubang", "daun_busuk", "hijau_sehat"]

# -----------------------------
# Fungsi ekstrak HOG dari file gambar
# -----------------------------
def extract_hog_from_file(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (128,128))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = hog.compute(gray).flatten().reshape(1,-1)
    if scaler is not None:
        features = scaler.transform(features)
    return features

# -----------------------------
# Test satu file atau folder
# -----------------------------
test_path = "test/images/testing (138).jpg"   # ganti ke file tunggal jika ingin

if os.path.isfile(test_path):
    files_to_test = [test_path]
else:
    # Ambil semua file gambar dari folder
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    files_to_test = [os.path.join(test_path, f) for f in os.listdir(test_path)
                     if f.lower().endswith(valid_ext)]

print(f"\n📂 Mengetes {len(files_to_test)} file...")

for f in files_to_test:
    features = extract_hog_from_file(f)
    if features is None:
        print(f"⚠️ Gagal membuka {f}")
        continue

    # Prediksi kelas dan confidence
    pred_index = model.predict(features)[0]
    pred_class = classes[pred_index]

    conf = model.predict_proba(features)[0][pred_index]
    conf_text = f"{conf*100:.2f}%"

    # Jika confidence rendah, bisa ditandai
    if conf < 0.6:
        print(f"{os.path.basename(f)} -> {pred_class} (Confidence: {conf_text}) ⚠️ Ragu-ragu")
    else:
        print(f"{os.path.basename(f)} -> {pred_class} (Confidence: {conf_text}) ✅")
