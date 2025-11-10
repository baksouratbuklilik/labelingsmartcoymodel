import pandas as pd
import os
import shutil

# --- KONFIGURASI ---
# 1. Direktori output diubah ke 'shorter_images'
BASE_OUTPUT_DIR = 'shorter_images' 

# 2. Daftar folder diubah menjadi 'valid' (bukan 'val')
SPLITS = ['train', 'valid', 'test']

# 3. Nama kolom dari file CSV Anda (berdasarkan screenshot Anda sebelumnya)
LABEL_COLUMNS = ['diseased', 'healthy']

# 4. Nama file .csv yang dibaca (asumsi _classec.csv adalah salah ketik)
CSV_FILENAME = '_classes.csv'
# ---------------------

def process_split(split_name):
    """
    Fungsi untuk membaca CSV, mem-parsing label, 
    dan memindahkan gambar ke folder kelas yang benar.
    """
    csv_path = os.path.join(split_name, CSV_FILENAME)
    image_dir = os.path.join(split_name)
    output_dir = os.path.join(BASE_OUTPUT_DIR, split_name)
    
    print(f"\n--- Memproses {split_name} ---")
    
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"!!! ERROR: File {csv_path} tidak ditemukan. Melewati...")
        print("Pastikan nama file .csv Anda sudah benar (di kode diatur ke _annotations.csv)")
        return

    # Hitung jumlah file yang dipindahkan
    moved_count = 0
    
    # Loop melalui setiap baris di file CSV
    for index, row in df.iterrows():
        # Pastikan nama kolom 'filename' ada
        if 'filename' not in row:
            print("!!! ERROR: Kolom 'filename' tidak ada di CSV. Cek file CSV Anda.")
            break
            
        filename = row['filename']
        
        # Tentukan nama label berdasarkan nilai 1 atau 0
        label_name = "unknown" # Default
        if row['diseased'] == 1 and row['healthy'] == 0:
            label_name = 'diseased'
        elif row['healthy'] == 1 and row['diseased'] == 0:
            label_name = 'healthy'
        else:
            # Anda bisa menangani kasus lain di sini (misal: 0,0 atau 1,1)
            print(f"Melewati {filename}, label tidak jelas: {row[LABEL_COLUMNS].values}")
            continue
            
        # 1. Buat folder tujuan (misal: shorter_images/train/healthy)
        dest_folder = os.path.join(output_dir, label_name)
        os.makedirs(dest_folder, exist_ok=True)
        
        # 2. Tentukan path file sumber dan tujuan
        src_file = os.path.join(image_dir, filename)
        dest_file = os.path.join(dest_folder, filename)
        
        # 3. Pindahkan filenya
        if os.path.exists(src_file):
            try:
                shutil.move(src_file, dest_file)
                moved_count += 1
            except Exception as e:
                print(f"Gagal memindahkan {src_file}: {e}")
        else:
            # Ini akan sering muncul jika file sudah dipindahkan sebelumnya
            # print(f"Warning: File {src_file} tidak ditemukan di folder sumber.")
            pass

    print(f"--- Selesai. Total {moved_count} gambar dipindahkan untuk {split_name}. ---")

# --- JALANKAN KONVERSI ---
if __name__ == "__main__":
    print("Memulai konversi format CSV ke Struktur Folder...")
    for split in SPLITS:
        process_split(split)
    
    print("\n=========================")
    print(f"KONVERSI SELESAI!")
    print(f"Data Anda sekarang siap di folder '{BASE_OUTPUT_DIR}'")
    print("Folder 'train', 'valid', 'test' yang asli sekarang seharusnya hanya berisi file .csv.")