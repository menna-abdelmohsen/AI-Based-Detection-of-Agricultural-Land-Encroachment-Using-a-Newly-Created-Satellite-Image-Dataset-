import os
import shutil
import numpy as np
from PIL import Image

# =========================
# 🔹 SOURCE (LEVIR-CD+ عندك)
# =========================
levir_path = r"D:\my project changedetection\LEVIR-CD+"

# =========================
# 🔹 OUTPUT
# =========================
output_path = r"D:\my project changedetection\levir_converted"

splits = ["train", "val", "test"]

# =========================
# 🔥 CREATE FOLDERS
# =========================
def create_dirs():
    for split in splits:
        for folder in ["before", "after", "label"]:
            os.makedirs(os.path.join(output_path, split, folder), exist_ok=True)

# =========================
# 🔥 PROCESS EACH SPLIT
# =========================
def process_split(split):

    print(f"\n🚀 Processing {split}...")

    A_path = os.path.join(levir_path, split, "A")
    B_path = os.path.join(levir_path, split, "B")
    label_path = os.path.join(levir_path, split, "label")

    # ⚠️ check paths exist
    if not os.path.exists(A_path):
        print(f"❌ Missing path: {A_path}")
        return

    files = os.listdir(A_path)

    for i, name in enumerate(files):

        imgA_path = os.path.join(A_path, name)
        imgB_path = os.path.join(B_path, name)
        lbl_path  = os.path.join(label_path, name)

        # =========================
        # 🔥 READ MASK
        # =========================
        mask = np.array(Image.open(lbl_path))

        # convert mask → binary label
        label = 1 if np.sum(mask) > 0 else 0

        # =========================
        # SAVE OUTPUT
        # =========================
        shutil.copy(imgA_path, os.path.join(output_path, split, "before", f"{i}.jpg"))
        shutil.copy(imgB_path, os.path.join(output_path, split, "after", f"{i}.jpg"))

        with open(os.path.join(output_path, split, "label", f"{i}.txt"), "w") as f:
            f.write(str(label))

        # progress
        if i % 500 == 0:
            print(f"✔ {split}: {i} samples processed")

    print(f"✅ {split} finished!")

# =========================
# 🔥 RUN
# =========================
create_dirs()

for s in splits:
    process_split(s)

print("\n🔥 LEVIR conversion completed successfully!")