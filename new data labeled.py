import os
import random
import shutil

# =========================
# PATHS
# =========================
source_base = r"D:\my project\data"
target_base = r"D:\my project changedetection\dataset"

agri_path = os.path.join(source_base, "train", "agriculture")
urban_path = os.path.join(source_base, "train", "urban")

agri_images = [f for f in os.listdir(agri_path) if os.path.isfile(os.path.join(agri_path, f))]
urban_images = [f for f in os.listdir(urban_path) if os.path.isfile(os.path.join(urban_path, f))]

random.shuffle(agri_images)
random.shuffle(urban_images)

# =========================
# PARAMETERS
# =========================
TOTAL = 10000

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# =========================
# SPLIT CALC
# =========================
train_end = int(TOTAL * train_ratio)
val_end = int(TOTAL * (train_ratio + val_ratio))

# =========================
# CREATE DIRS
# =========================
def create_dirs():
    for split in ["train", "val", "test"]:
        for folder in ["before", "after", "label"]:
            os.makedirs(os.path.join(target_base, split, folder), exist_ok=True)

# =========================
# SPLIT SELECTOR
# =========================
def get_split(i):
    if i < train_end:
        return "train"
    elif i < val_end:
        return "val"
    else:
        return "test"

# =========================
# GENERATE
# =========================
def generate():
    create_dirs()

    for i in range(TOTAL):

        img1_name = random.choice(agri_images)
        img1 = os.path.join(agri_path, img1_name)

        if random.random() < 0.5:
            img2 = img1
            label = 0
        else:
            img2_name = random.choice(urban_images)
            img2 = os.path.join(urban_path, img2_name)
            label = 1

        split = get_split(i)

        shutil.copy(img1, os.path.join(target_base, split, "before", f"{i}.jpg"))
        shutil.copy(img2, os.path.join(target_base, split, "after", f"{i}.jpg"))

        with open(os.path.join(target_base, split, "label", f"{i}.txt"), "w") as f:
            f.write(str(label))

        if i % 1000 == 0:
            print(f"{i} processed...")

    print("✅ Dataset created: train/val/test")

# RUN
generate()