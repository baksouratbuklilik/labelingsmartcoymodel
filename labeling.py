import cv2
import os
import random
import shutil
import time

# --- 1. KONFIGURASI ---
IMAGE_DIR = "data_mentah_raw"            # 1. Folder SUMBER gambar mentah Anda
SVM_DATASET_DIR = "data_svm_3_kelas"     # 2. Folder OUTPUT untuk data SVM baru
PROCESSED_DIR = "data_mentah_processed"  # 3. Folder backup gambar mentah
SPLIT_RATIO = 0.8                        # 80% untuk data training

# --- 2. Konfigurasi Kelas ---
# INI ADALAH KUNCINYA
CLASS_MAP = {
    'h': 0,  # 'h' untuk Hijau Sehat
    'c': 1,  # 'c' untuk Coklat Sakit
    'k': 2   # 'k' untuk Kuning Sedang
}
CLASS_NAMES = {
    0: 'hijau_sehat',
    1: 'coklat_sakit',
    2: 'kuning_sedang'
}
# -----------------------------------

# Variabel global untuk tracking mouse
drawing = False
ix, iy = -1, -1
box = None 
img = None
img_copy = None


def draw_rectangle(event, x, y, flags, param):
    """Callback function untuk mouse events"""
    global ix, iy, drawing, box, img_copy, img
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        box = None
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy = img.copy()
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 255, 0), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)
        box = (x1, y1, x2, y2)
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)


# --- FUNGSI UTAMA (LABELING & CROPPING) ---
def start_labeling_and_crop():
    global box, img, img_copy
    
    print("Membuat struktur folder di", SVM_DATASET_DIR)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for folder in ['train', 'val']: # Kita buat train & val saja, test bisa diambil manual
        for class_name in CLASS_NAMES.values():
            os.makedirs(os.path.join(SVM_DATASET_DIR, folder, class_name), exist_ok=True)
    
    # Pastikan folder sumber ada
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Folder sumber '{IMAGE_DIR}' tidak ditemukan.")
        print("Silakan buat folder tersebut dan isi dengan gambar mentah Anda.")
        return
            
    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    if not image_files:
        print(f"Tidak ada gambar di {IMAGE_DIR}.")
        print("Pastikan gambar mentah Anda ada di sana.")
        return

    print("--- MEMULAI ALAT LABELING & CROP (3 KELAS) ---")
    print(f"Total gambar ditemukan: {len(image_files)}")
    print("Kontrol:")
    print("   - 'h' : Pilih kelas 'Hijau Sehat' (ID 0)")
    print("   - 'c' : Pilih kelas 'Coklat Sakit' (ID 1)")
    print("   - 'k' : Pilih kelas 'Kuning Sedang' (ID 2)")
    print("   - 'ENTER' : Simpan CROP & lanjut")
    print("   - 'r' : Reset kotak")
    print("   - 'ESC' : Keluar")
    print("-------------------------------------")

    cv2.namedWindow('Labeling Tool', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('Labeling Tool', draw_rectangle)
    
    i = 0
    while i < len(image_files):
        img_name = image_files[i]
        img_path = os.path.join(IMAGE_DIR, img_name)
        
        if not os.path.exists(img_path):
            i += 1
            continue
            
        img = cv2.imread(img_path)
        if img is None:
            print(f"Error: Gagal memuat {img_path}")
            i += 1
            continue
            
        img_copy = img.copy()
        box = None
        current_class_id = None
        feedback_text = "Pilih kelas: (h)ijau, (c)oklat, (k)uning"
        
        print(f"\n({i+1}/{len(image_files)}) Menampilkan: {img_name}")
        
        while True:
            display_frame = img_copy.copy() 
            text_color = (0, 255, 255) # Kuning
            if "PILIH" in feedback_text or "KOTAK" in feedback_text:
                text_color = (0, 0, 255) # Merah
            elif "KELAS" in feedback_text:
                text_color = (0, 255, 0) # Hijau

            cv2.putText(display_frame, feedback_text, (15, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, text_color, 2)
            
            cv2.imshow('Labeling Tool', display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('h'):
                current_class_id = CLASS_MAP['h']
                feedback_text = f"KELAS: {CLASS_NAMES[current_class_id]}"
            elif key == ord('c'):
                current_class_id = CLASS_MAP['c']
                feedback_text = f"KELAS: {CLASS_NAMES[current_class_id]}"
            elif key == ord('k'):
                current_class_id = CLASS_MAP['k']
                feedback_text = f"KELAS: {CLASS_NAMES[current_class_id]}"

            elif key == 13: # Tombol ENTER
                if current_class_id is None:
                    feedback_text = "!! PILIH KELAS (h,c,k) DULU !!"
                    continue
                if box is None:
                    feedback_text = "!! GAMBAR KOTAK DULU !!"
                    continue

                x1, y1, x2, y2 = box
                roi = img[y1:y2, x1:x2]
                if roi.size == 0:
                    feedback_text = "!! KOTAK TIDAK VALID !!"
                    continue
                    
                class_name = CLASS_NAMES[current_class_id]
                dest_type = 'train' if random.random() < SPLIT_RATIO else 'val'
                save_dir = os.path.join(SVM_DATASET_DIR, dest_type, class_name)
                
                # Buat nama file unik untuk crop
                base_name = os.path.splitext(img_name)[0]
                timestamp = int(time.time() * 1000) # Hindari nama file ganda
                save_path = os.path.join(save_dir, f"{base_name}_crop_{timestamp}.png")
                
                cv2.imwrite(save_path, roi)
                shutil.move(img_path, os.path.join(PROCESSED_DIR, img_name))
                print(f"   -> Crop [{class_name}] disimpan ke {save_path}")

                i += 1
                break  

            elif key == ord('r'): # Tombol 'r'
                box = None
                img_copy = img.copy()
                feedback_text = "Pilih kelas: (h)ijau, (c)oklat, (k)uning"
            elif key == 27: # Tombol ESC
                print("Keluar dari program labeling.")
                cv2.destroyAllWindows()
                return 

    print("\n--- Selesai. Semua gambar di folder 'data_mentah_raw' sudah diproses. ---")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_labeling_and_crop()