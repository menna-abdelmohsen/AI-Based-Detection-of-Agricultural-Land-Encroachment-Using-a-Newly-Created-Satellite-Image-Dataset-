import os
import random
import shutil

# =========================
# 🔹 PATHS
# =========================
source_root = r"D:\my project changedetection\LEVIR-CD+\train"
target_root = r"D:\my project changedetection\LEVIR-CD+\split_train"

# =========================
# 🔥 CREATE FOLDERS
# =========================
for split in ["train", "val"]:
    for folder in ["A", "B", "label"]:
        os.makedirs(os.path.join(target_root, split, folder), exist_ok=True)

# =========================
# 🔹 LOAD FILES
# =========================
A_path = os.path.join(source_root, "A")
files = os.listdir(A_path)

# shuffle عشان العشوائية
random.shuffle(files)

# =========================
# 🔥 SPLIT RATIO
# =========================
split_idx = int(len(files) * 0.8)

train_files = files[:split_idx]
val_files = files[split_idx:]

# =========================
# 🔥 FUNCTION TO COPY
# =========================
def copy_files(file_list, split_name):
    for i, name in enumerate(file_list):

        A_file = os.path.join(source_root, "A", name)
        B_file = os.path.join(source_root, "B", name)
        L_file = os.path.join(source_root, "label", name)

        shutil.copy(A_file, os.path.join(target_root, split_name, "A", f"{i}.png"))
        shutil.copy(B_file, os.path.join(target_root, split_name, "B", f"{i}.png"))
        shutil.copy(L_file, os.path.join(target_root, split_name, "label", f"{i}.png"))

# =========================
# 🔥 RUN
# =========================
copy_files(train_files, "train")
copy_files(val_files, "val")

print("✅ Train/Val split done successfully!")