import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
from torchvision.models import ResNet18_Weights
from PIL import Image
import os
import torchvision.transforms as T
from multiprocessing import freeze_support

# =========================
# 🧠 MODEL
# =========================
class ChangeModel(nn.Module):
    def __init__(self):
        super().__init__()

        base = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        self.encoder = nn.Sequential(*list(base.children())[:-1])

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        f1 = self.encoder(x1)
        f2 = self.encoder(x2)
        return self.fc(torch.abs(f1 - f2))

# =========================
# 📦 DATASET
# =========================
class ChangeDataset(Dataset):
    def __init__(self, root):

        self.before = os.path.join(root, "before")
        self.after = os.path.join(root, "after")
        self.label = os.path.join(root, "label")

        self.files = [
            f for f in os.listdir(self.before)
            if f.lower().endswith((".jpg", ".png"))
        ]

        print(f"📊 Dataset size: {len(self.files)}")

        self.t = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):

        name = self.files[i]

        img1_path = os.path.join(self.before, name)
        img2_path = os.path.join(self.after, name)

        try:
            img1 = Image.open(img1_path).convert("RGB")
            img2 = Image.open(img2_path).convert("RGB")
        except:
            return self.__getitem__((i + 1) % len(self.files))

        img1 = self.t(img1)
        img2 = self.t(img2)

        label_path = os.path.join(
            self.label,
            os.path.splitext(name)[0] + ".txt"
        )

        try:
            with open(label_path, "r") as f:
                label = float(f.read().strip())
        except:
            label = 0.0

        return img1, img2, torch.tensor([label], dtype=torch.float32)

# =========================
# 🚀 MAIN (IMPORTANT FIX)
# =========================
if __name__ == "__main__":
    freeze_support()

    print("🚀 Script started")

    # =========================
    # ⚙️ DEVICE
    # =========================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("🖥 Device:", device)

    # =========================
    # 🔄 MODEL LOAD
    # =========================
    model = ChangeModel().to(device)

    model_path = r"D:\my project changedetection\project\model_levir.pth"

    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("✅ Loaded pretrained model")
    else:
        print("⚠ Training from scratch")

    # =========================
    # ❄️ FREEZE ENCODER
    # =========================
    for p in model.encoder.parameters():
        p.requires_grad = False

    # =========================
    # 📊 DATA
    # =========================
    dataset_path = r"D:\my project changedetection\dataset\train"

    data = ChangeDataset(dataset_path)

    loader = DataLoader(
        data,
        batch_size=16,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )

    # =========================
    # 🔧 OPTIMIZER
    # =========================
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.BCELoss()

    # =========================
    # 🚀 TRAIN
    # =========================
    print("🚀 Training started...")

    for epoch in range(25):
        total_loss = 0

        for i, (x1, x2, y) in enumerate(loader):

            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = model(x1, x2)
            loss = loss_fn(pred, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

            if i % 50 == 0:
                print(f"Epoch {epoch+1} | Batch {i} | Loss: {loss.item():.4f}")

        print(f"🔥 Epoch {epoch+1} DONE | Loss: {total_loss:.4f}")

    # =========================
    # 💾 SAVE
    # =========================
    torch.save(model.state_dict(), "model_final.pth")

    print("🔥 Training finished successfully!")