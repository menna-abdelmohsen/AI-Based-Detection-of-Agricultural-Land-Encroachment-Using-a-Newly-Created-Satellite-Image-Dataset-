import os
import random
import shutil

source_base = r"D:\my project\data"
target_base = r"D:\my project changedetection\dataset"

split = "train"
MAX_SAMPLES = 10000

# امسحي القديم
if os.path.exists(target_base):
    shutil.rmtree(target_base)

# create folders
for folder in ["before", "after", "label"]:
    os.makedirs(os.path.join(target_base, split, folder), exist_ok=True)

agri_path = os.path.join(source_base, split, "agriculture")
urban_path = os.path.join(source_base, split, "urban")

agri_images = os.listdir(agri_path)
urban_images = os.listdir(urban_path)

count = 0

while count < MAX_SAMPLES:
    img1_name = random.choice(agri_images)
    img1 = os.path.join(agri_path, img1_name)

    if random.random() < 0.5:
        img2 = img1
        label = 0
    else:
        img2_name = random.choice(urban_images)
        img2 = os.path.join(urban_path, img2_name)
        label = 1

    shutil.copy(img1, os.path.join(target_base, split, "before", f"{count}.jpg"))
    shutil.copy(img2, os.path.join(target_base, split, "after", f"{count}.jpg"))

    with open(os.path.join(target_base, split, "label", f"{count}.txt"), "w") as f:
        f.write(str(label))

    count += 1

    if count % 1000 == 0:
        print(f"{count} pairs created...")

print("✅ Dataset ready!")