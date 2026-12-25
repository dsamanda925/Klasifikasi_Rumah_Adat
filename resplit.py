
import os
import random
import hashlib
import shutil

SOURCE = "dataset"
DESTINATION = "dataset_baru"

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
random.seed(42)

classes = ["Gadang", "Honai", "Joglo", "Panjang", "Tongkonan"]

for split in ["train", "validation", "test"]:
    for kelas in classes:
        os.makedirs(
            os.path.join(DESTINATION, split, kelas),
            exist_ok=True
        )

grand_total = 0

for kelas in classes:
    unique_images = {}
    
    # Kumpulkan gambar dari ketiga folder
    for split in ["train", "validation", "test"]:
        class_folder = os.path.join(SOURCE, split, kelas)

        if not os.path.isdir(class_folder):
            continue

        for root, dirs, files in os.walk(class_folder):
            for file in files:
                if file.lower().endswith(EXTENSIONS):
                    path = os.path.join(root, file)

                    with open(path, "rb") as f:
                        image_hash = hashlib.sha256(
                            f.read()
                        ).hexdigest()

                    if image_hash not in unique_images:
                        unique_images[image_hash] = path

    images = list(unique_images.values())
    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    splits = {
        "train": images[:train_end],
        "validation": images[train_end:val_end],
        "test": images[val_end:]
    }

    print(f"\n{kelas}: {total} gambar unik")

    for split, files in splits.items():
        for i, source_path in enumerate(files):
            ext = os.path.splitext(source_path)[1]

            destination = os.path.join(
                DESTINATION,
                split,
                kelas,
                f"{kelas}_{i+1}{ext}"
            )

            shutil.copy2(source_path, destination)

        print(f"{split}: {len(files)} gambar")

    grand_total += total

print("\n========================")
print("PEMBAGIAN SELESAI")
print("TOTAL GAMBAR UNIK:", grand_total)
print("========================")
