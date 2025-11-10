import os
import cv2
import joblib
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import random

# --- 1. KONFIGURASI ---
DATA_DIR = 'shorter_images'
CATEGORIES = ['diseased', 'healthy'] # Sesuaikan jika nama folder beda
MODEL_FILE = 'pakcoy_svm_model.pkl'
SCALER_FILE = 'svm_scaler.pkl'

# Parameter untuk HOG dan Resizing
IMG_SIZE = (128, 128) # Ukuran gambar untuk di-resize
HOG_PPC = (16, 16)    # Piksel per sel untuk HOG
HOG_CPB = (2, 2)      # Sel per blok untuk HOG

# --- 2. FUNGSI UNTUK MEMUAT DATA & EKSTRAKSI FITUR ---

def load_and_extract_features(data_dir):
    """
    Memuat semua gambar dari folder train dan valid,
    mengekstrak fitur HOG, dan mengembalikan data (fitur) dan label.
    """
    print(f"Memulai ekstraksi fitur dari: {data_dir}")
    features = []
    labels = []
    
    # Kita gabungkan train dan valid untuk SVM
    # Kita akan split lagi nanti menggunakan train_test_split
    for split in ['train', 'valid']:
        split_path = os.path.join(data_dir, split)
        
        for category in CATEGORIES:
            path = os.path.join(split_path, category)
            class_num = CATEGORIES.index(category) # 0 untuk 'diseased', 1 untuk 'healthy'
            
            if not os.path.isdir(path):
                print(f"Warning: Folder {path} tidak ditemukan. Melewati...")
                continue

            for img_name in os.listdir(path):
                try:
                    img_path = os.path.join(path, img_name)
                    # Baca sebagai grayscale
                    img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) 
                    
                    # Resize gambar
                    resized_img = cv2.resize(img_array, IMG_SIZE)
                    
                    # Ekstraksi Fitur HOG
                    # visualize=False hanya mengembalikan array fiturnya
                    hog_features = hog(
                        resized_img, 
                        orientations=9, 
                        pixels_per_cell=HOG_PPC,
                        cells_per_block=HOG_CPB, 
                        visualize=False, 
                        block_norm='L2-Hys'
                    )
                    
                    features.append(hog_features)
                    labels.append(class_num)
                    
                except Exception as e:
                    print(f"Error memproses {img_path}: {e}")

    print(f"Ekstraksi selesai. Total {len(features)} gambar diproses.")
    return np.array(features), np.array(labels)

# --- 3. PROSES UTAMA ---
if __name__ == "__main__":
    
    # Muat data dan ekstraksi fitur
    data, labels = load_and_extract_features(DATA_DIR)
    
    if len(data) == 0:
        print("Tidak ada data yang dimuat. Periksa konfigurasi DATA_DIR dan CATEGORIES.")
    else:
        print(f"Bentuk data fitur: {data.shape}") # (jumlah_gambar, jumlah_fitur_hog)
        print(f"Bentuk data label: {labels.shape}")

        # Pisahkan data menjadi set training dan testing (kita gunakan 80/20)
        # Kita acak datanya dengan shuffle=True
        X_train, X_test, y_train, y_test = train_test_split(
            data, 
            labels, 
            test_size=0.2, # 20% untuk validasi/test
            shuffle=True, 
            random_state=42
        )
        
        print(f"Data dibagi: {len(X_train)} train, {len(X_test)} test.")
        
        # --- 4. NORMALISASI FITUR ---
        # SVM sangat sensitif terhadap skala fitur. Ini langkah penting!
        print("Menyesuaikan skala fitur (StandardScaler)...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test) # Hanya .transform() di data test
        
        # --- 5. LATIH MODEL SVM ---
        print("Memulai training LinearSVC (SVM)...")
        # C='auto' akan mencoba mencari C terbaik
        # max_iter=10000 agar konvergen (mungkin perlu dinaikkan jika datanya sulit)
        model = LinearSVC(random_state=42, tol=1e-5, max_iter=10000, C=1.0)
        model.fit(X_train_scaled, y_train)
        print("Training SVM selesai.")
        
        # --- 6. EVALUASI MODEL ---
        print("\n--- Mengevaluasi Model ---")
        y_pred = model.predict(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Akurasi Model: {accuracy * 100:.2f}%")
        
        print("\nLaporan Klasifikasi:")
        print(classification_report(y_test, y_pred, target_names=CATEGORIES))
        
        # --- 7. SIMPAN MODEL ---
        print("\nMenyimpan model...")
        
        # Simpan model SVM yang sudah dilatih
        joblib.dump(model, MODEL_FILE)
        print(f"Model disimpan ke: {MODEL_FILE}")
        
        # Simpan juga scaler-nya! Ini SANGAT PENTING untuk prediksi nanti.
        joblib.dump(scaler, SCALER_FILE)
        print(f"Scaler disimpan ke: {SCALER_FILE}")