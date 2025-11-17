import cv2
import os
import random
import shutil

# ==============================
# KONFIGURASI
# ==============================

RAW_DIR = "RawDataset"
OUTPUT_DIR = "DataLabel"
SPLIT_RATIO = 0.8   # 80% train, 20% val

CLASSES = [
    "hijau_sehat",
    "bercak_daun",
    "daun_berlubang",
    "daun_busuk",
    "tanaman"
]

COLORS = {
    0: (0, 255, 0),      # Hijau
    1: (255, 0, 0),      # Biru
    2: (0, 255, 255),    # Kuning
    3: (0, 0, 255),      # Merah
    4: (255, 0, 255)     # Ungu
}

# ==============================
# Variabel Global
# ==============================

drawing = False
ix, iy = -1, -1

temp_box = None
current_class = 0

layer_base = None
layer_draw = None

current_boxes = []  # (class_id, (x1,y1,x2,y2))


# ==============================
# Mouse Callback (Sudah FIX)
# ==============================
def mouse_callback(event, x, y, flags, param):
    global ix, iy, drawing, temp_box, layer_draw, layer_base, current_class

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        layer_draw = layer_base.copy()

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        layer_draw = layer_base.copy()
        cv2.rectangle(layer_draw, (ix, iy), (x, y), COLORS[current_class], 2)
        temp_box = (ix, iy, x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)

        temp_box = (x1, y1, x2, y2)
        current_boxes.append((current_class, temp_box))

        # simpan ke layer_base
        cv2.rectangle(layer_base, (x1, y1), (x2, y2), COLORS[current_class], 2)

        layer_draw = None


# ==============================
# Simpan anotasi bounding box
# ==============================
def save_annotation(save_txt_path, boxes):
    with open(save_txt_path, "w") as f:
        for cls_id, (x1, y1, x2, y2) in boxes:
            class_name = CLASSES[cls_id]
            f.write(f"{class_name} {x1} {y1} {x2} {y2}\n")


# ==============================
# Fungsi Utama
# ==============================
def main():
    global layer_base, layer_draw, current_boxes, current_class

    # Setup folder
    for subset in ["train", "val"]:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUTPUT_DIR, subset, cls), exist_ok=True)

    image_files = [f for f in os.listdir(RAW_DIR)
                   if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    if not image_files:
        print("⚠ Tidak ada gambar di RawDataset.")
        return

    cv2.namedWindow("LabelTool", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("LabelTool", mouse_callback)

    idx = 0
    while idx < len(image_files):
        img_name = image_files[idx]
        img_path = os.path.join(RAW_DIR, img_name)

        img = cv2.imread(img_path)
        if img is None:
            idx += 1
            continue

        layer_base = img.copy()
        layer_draw = None
        current_boxes = []

        print(f"\n({idx+1}/{len(image_files)}) -> {img_name}")
        print("Tekan angka 1–5 untuk pilih kelas")
        print("Kelas:")
        for i, cname in enumerate(CLASSES):
            print(f"  {i+1}: {cname}")
        print("\nENTER = Simpan  |  d = hapus box terakhir  |  ESC = keluar")

        while True:
            frame = layer_base.copy()
            if layer_draw is not None:
                frame = layer_draw.copy()

            cv2.putText(frame, f"Kelas aktif: {CLASSES[current_class]}",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

            cv2.imshow("LabelTool", frame)
            key = cv2.waitKey(1) & 0xFF

            # Ganti kelas
            if key in [ord("1"), ord("2"), ord("3"), ord("4"), ord("5")]:
                current_class = int(chr(key)) - 1
                print("-> Kelas aktif:", CLASSES[current_class])

            # Hapus box terakhir
            elif key == ord("d"):
                if current_boxes:
                    print("Hapus box terakhir")
                    current_boxes.pop()
                    layer_base = img.copy()
                    for cls_id, (x1, y1, x2, y2) in current_boxes:
                        cv2.rectangle(layer_base, (x1, y1), (x2, y2), COLORS[cls_id], 2)

            # Simpan dan lanjut
            elif key == 13:  # ENTER
                subset = "train" if random.random() < SPLIT_RATIO else "val"

                save_dir = os.path.join(OUTPUT_DIR, subset, CLASSES[current_class])
                save_img_path = os.path.join(save_dir, img_name)

                shutil.copy(img_path, save_img_path)

                save_txt_path = save_img_path.replace(".jpg", ".txt").replace(".png", ".txt")
                save_annotation(save_txt_path, current_boxes)

                print("✔ Disimpan ke:", save_img_path)
                idx += 1
                break

            elif key == 27:  # ESC
                print("Keluar")
                cv2.destroyAllWindows()
                return

    print("\n========================")
    print("  SELESAI LABELLING")
    print("========================")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
