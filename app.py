import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import torchvision.transforms as T

# =========================
# 🎨 UI CONFIG
# =========================
st.set_page_config(page_title="Change Detection AI", page_icon="🌍", layout="centered")

st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: white;
    }
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    }
    .title {
        font-size:40px;
        font-weight: bold;
        text-align: center;
        color: #00ffe5;
    }
    .result-box {
        padding:20px;
        border-radius:15px;
        text-align:center;
        font-size:24px;
        font-weight:bold;
        margin-top:20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🌍 Change Detection AI System</div>", unsafe_allow_html=True)

# =========================
# 🧠 MODEL
# =========================
class ChangeModel(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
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

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ChangeModel().to(device)
model.load_state_dict(torch.load("model_levir.pth", map_location=device))
model.eval()

# =========================
# 🔄 TRANSFORM
# =========================
transform = T.Compose([
    T.Resize((256,256)),
    T.ToTensor()
])

# =========================
# 📤 UPLOAD IMAGES
# =========================
col1, col2 = st.columns(2)

with col1:
    img1_file = st.file_uploader("📷 Upload BEFORE image", type=["jpg","png","jpeg"])

with col2:
    img2_file = st.file_uploader("📷 Upload AFTER image", type=["jpg","png","jpeg"])

# =========================
# 🧠 PREDICTION
# =========================
if img1_file and img2_file:

    img1 = Image.open(img1_file).convert("RGB")
    img2 = Image.open(img2_file).convert("RGB")

    st.image([img1, img2], caption=["Before", "After"], width=300)

    x1 = transform(img1).unsqueeze(0).to(device)
    x2 = transform(img2).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(x1, x2).item()

    # =========================
    # 🎯 RESULT
    # =========================
    if pred > 0.5:
        st.markdown(f"""
        <div class='result-box' style='background-color:#ff4b4b;'>
        🔴 CHANGE DETECTED<br>
        Confidence: {pred*100:.2f}%
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class='result-box' style='background-color:#00c853;'>
        🟢 NO CHANGE<br>
        Confidence: {(1-pred)*100:.2f}%
        </div>
        """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("""
<hr>
<div style='text-align:center; color:#aaa'>
Built for Satellite Change Detection 🚀
</div>
""", unsafe_allow_html=True)