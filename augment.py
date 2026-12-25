
import os
import random
from PIL import Image, ImageEnhance, ImageOps

print("=== PROGRAM AUGMENTASI DIMULAI ===")

TRAIN_DIR = "dataset_baru/train"

TARGET_ADDITIONAL = {
    "Gadang": 376,
    "Honai": 543,
    "Joglo": 356,
    "Panjang": 470,
    "Tongkonan": 191
}

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

random.seed(42)
total_created = 0

for kelas, tambahan in TARGET_ADDITIONAL.items():

    print(f"\nMemproses kelas {kelas}...")

    folder = os.path.join(TRAIN_DIR, kelas)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder tidak ditemukan: {folder}")

    images = [
        os.path.join(folder, file)
        for file in os.listdir(folder)
        if file.lower().endswith(EXTENSIONS)
        and not file.startswith("aug_")
    ]

    if not images:
        raise ValueError(f"Tidak ada gambar asli di {kelas}")

    created = 0

    while created < tambahan:

        source = random.choice(images)

        try:
            with Image.open(source) as original:
                img = original.convert("RGB")

                img = img.rotate(
                    random.uniform(-12, 12),
                    fillcolor=(255, 255, 255)
                )

                if random.choice([True, False]):
                    img = ImageOps.mirror(img)

                img = ImageEnhance.Brightness(img).enhance(
                    random.uniform(0.85, 1.15)
                )

                img = ImageEnhance.Contrast(img).enhance(
                    random.uniform(0.85, 1.15)
                )

                img = ImageEnhance.Color(img).enhance(
                    random.uniform(0.85, 1.15)
                )

                filename = f"aug_{created + 1}.jpg"
                output = os.path.join(folder, filename)

                if os.path.exists(output):
                    created += 1
                    continue

                img.save(output, quality=95)

            created += 1
            total_created += 1

            if created % 50 == 0 or created == tambahan:
                print(f"{kelas}: {created}/{tambahan} selesai")

        except Exception as e:
            print("Gagal memproses gambar:", source, e)

print("\n================================")
print("AUGMENTASI SELESAI!")
print("Total gambar tambahan:", total_created)
print("================================")

input("Tekan ENTER untuk keluar...")
