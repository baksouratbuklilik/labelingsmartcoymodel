import cv2
import joblib
from skimage.feature import hog
import numpy as np
import os
import time
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# --- 1. KONFIGURASI ---
MODEL_FILE = 'pakcoy_svm_model.pkl'
SCALER_FILE = 'svm_scaler.pkl'
CATEGORIES = ['diseased', 'healthy'] # HARUS SAMA DENGAN SAAT TRAINING
PATH_TO_WATCH = "images_testing"     # Folder yang akan dipantau

# Parameter HOG & Resize (HARUS SAMA PERSIS DENGAN SAAT TRAINING)
IMG_SIZE = (128, 128)
HOG_PPC = (16, 16)
HOG_CPB = (2, 2)
# ---------------------

def load_model_and_scaler():
    """Memuat model SVM dan Scaler dari file."""
    try:
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        print(f"Model '{MODEL_FILE}' dan '{SCALER_FILE}' berhasil dimuat.")
        return model, scaler
    except FileNotFoundError:
        print(f"Error: File model atau scaler tidak ditemukan.")
        print(f"Pastikan '{MODEL_FILE}' dan '{SCALER_FILE}' ada di folder ini.")
        return None, None
    except Exception as e:
        print(f"Error saat memuat model: {e}")
        return None, None

def process_single_image(image_path):
    """
    Memproses satu gambar:
    1. Baca Grayscale -> 2. Resize -> 3. Ekstraksi Fitur HOG
    """
    try:
        # 1. Baca sebagai grayscale
        img_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img_array is None:
            print(f"Error: Gagal membaca gambar di {image_path}")
            return None

        # 2. Resize gambar
        resized_img = cv2.resize(img_array, IMG_SIZE)
        
        # 3. Ekstraksi Fitur HOG
        hog_features = hog(
            resized_img, 
            orientations=9, 
            pixels_per_cell=HOG_PPC,
            cells_per_block=HOG_CPB, 
            visualize=False, 
            block_norm='L2-Hys'
        )
        
        # Mengubah bentuk array agar bisa di-scale (dari 1D ke 2D)
        return hog_features.reshape(1, -1)
        
    except Exception as e:
        print(f"Error saat memproses gambar {image_path}: {e}")
        return None

def predict_image(image_path, model, scaler):
    """Fungsi lengkap untuk memproses dan memprediksi satu gambar."""
    
    print(f"\n--- Deteksi Baru ---")
    print(f"File terdeteksi: {os.path.basename(image_path)}")
    
    # 1. Proses gambar (grayscale, resize, HOG)
    hog_features = process_single_image(image_path)
    
    if hog_features is not None:
        try:
            # 2. Scale fitur (Ini langkah wajib!)
            scaled_features = scaler.transform(hog_features)
            
            # 3. Lakukan prediksi
            prediction = model.predict(scaled_features)
            
            # 4. Tampilkan hasil
            result_index = prediction[0]
            result_label = CATEGORIES[result_index]
            
            print(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f">>> HASIL PREDIKSI: {result_label.upper()} (Index: {result_index})")
            
        except Exception as e:
            print(f"Gagal melakukan prediksi: {e}")
    else:
        print(f"Gagal memproses gambar {image_path}, prediksi dibatalkan.")

# --- 4. KELAS WATCHDOG HANDLER ---

class ImageHandler(FileSystemEventHandler):
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler
        print("Handler pemantau gambar siap...")

    def on_created(self, event):
        """Dipanggil saat file baru dibuat di folder."""
        if not event.is_directory:
            file_path = event.src_path
            
            # Cek apakah file adalah gambar
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                
                # Beri jeda 0.5 detik untuk memastikan file selesai ditulis/dicopy
                time.sleep(0.5) 
                
                # Panggil fungsi prediksi
                predict_image(file_path, self.model, self.scaler)

# --- 5. FUNGSI UTAMA UNTUK MENJALANKAN WATCHDOG ---
if __name__ == "__main__":
    
    # Buat folder images_testing jika belum ada
    os.makedirs(PATH_TO_WATCH, exist_ok=True)
    
    # 1. Muat model dan scaler (hanya 1x di awal)
    model, scaler = load_model_and_scaler()

    if model and scaler:
        # 2. Siapkan Watchdog
        event_handler = ImageHandler(model, scaler)
        observer = Observer()
        observer.schedule(event_handler, PATH_TO_WATCH, recursive=False) # recursive=False agar tidak memantau subfolder
        
        # 3. Mulai Watchdog
        observer.start()
        print(f"\n--- SERVER DETEKSI SIAP ---")
        print(f"Memantau folder: {os.path.abspath(PATH_TO_WATCH)}")
        print("Letakkan file gambar (.jpg, .png) di folder ini untuk deteksi otomatis.")
        print("Tekan CTRL+C untuk berhenti.")
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()
            print("Observer dihentikan.")
        observer.join()
    else:
        print("Gagal memulai. Tidak bisa memuat model atau scaler.")