
import os
import hashlib

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
splits = ["train", "validation", "test"]

def get_hashes(folder):
    hashes = set()

    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(EXTENSIONS):
                path = os.path.join(root, file)

                with open(path, "rb") as f:
                    hashes.add(hashlib.sha256(f.read()).hexdigest())

    return hashes

data = {}

for split in splits:
    data[split] = get_hashes(os.path.join("dataset", split))
    print(split, ":", len(data[split]), "gambar unik")

print("\nPemeriksaan duplikasi:")

for i in range(len(splits)):
    for j in range(i + 1, len(splits)):
        a, b = splits[i], splits[j]
        sama = data[a] & data[b]

        print(f"{a} dan {b}: {len(sama)} gambar sama")
