
import os

DATASET_DIR = "dataset_baru"
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

total = 0

print("=== PEMERIKSAAN DATASET RUMAH ADAT ===")

for bagian in ["train", "validation", "test"]:

    folder_bagian = os.path.join(DATASET_DIR, bagian)
    jumlah_bagian = 0

    print(f"\n{bagian.upper()}")

    for kelas in os.listdir(folder_bagian):

        folder_kelas = os.path.join(folder_bagian, kelas)

        if not os.path.isdir(folder_kelas):
            continue

        jumlah = sum(
            1
            for file in os.listdir(folder_kelas)
            if file.lower().endswith(EXTENSIONS)
        )

        print(f"{kelas}: {jumlah} gambar")
        jumlah_bagian += jumlah

    print(f"Total {bagian}: {jumlah_bagian}")
    total += jumlah_bagian

print("\n================================")
print("TOTAL SELURUH GAMBAR:", total)
print("TARGET: 5000 GAMBAR")
print("================================")

if total >= 5000:
    print("TARGET 5000 GAMBAR TERCAPAI!")
else:
    print("MASIH KURANG:", 5000 - total, "GAMBAR")

