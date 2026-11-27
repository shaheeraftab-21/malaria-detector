import glob
import os

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms
import matplotlib.cm as cm
from PIL import Image

# The trained model is stored in a free Hugging Face model repository.
MODEL_REPO = "shaheer-aftab/malaria-model"
MODEL_FILE = "malaria_model.pth"
CLASSES = ["Parasitized", "Uninfected"]


# ---------- model definitions (must match the notebook) ----------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*block(3, 16), *block(16, 32), *block(32, 64), *block(64, 128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, x):
        return self.classifier(self.features(x))


class ViTWrap(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import ViTConfig, ViTForImageClassification
        self.m = ViTForImageClassification(ViTConfig(num_labels=2))

    def forward(self, x):
        return self.m(pixel_values=x).logits


def build_model(arch):
    if arch == "cnn":
        return SimpleCNN()
    if arch == "resnet18":
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(512, 2)
        return m
    if arch == "vit":
        return ViTWrap()
    raise ValueError("Unknown architecture: " + arch)


def target_layer(model, arch):
    if arch == "cnn":
        return model.features[-1]
    if arch == "resnet18":
        return model.layer4[-1]
    return None  # Grad-CAM is not shown for the transformer


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if os.path.exists(MODEL_FILE):
        path = MODEL_FILE
    else:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["arch"]


TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def gradcam(model, layer, x, cls):
    store = {}

    def fwd_hook(module, inp, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    h = layer.register_forward_hook(fwd_hook)
    model.zero_grad()
    with torch.enable_grad():
        out = model(x)
        out[0, cls].backward()
    h.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def overlay(pil_img, cam):
    heat = cm.jet(cam)[..., :3]
    base = np.asarray(pil_img.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    out = 0.55 * base + 0.45 * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ---------- web page ----------
st.set_page_config(page_title="Malaria Cell Detector", page_icon="🔬")
st.title("🔬 Malaria Parasite Detection")
st.write(
    "Upload a single blood smear cell image. The model predicts whether the cell is "
    "**Parasitized** (malaria parasite present) or **Uninfected**."
)
st.caption("Demo only - not for medical diagnosis.")

model, ARCH = load_model()

examples = sorted(glob.glob("examples/*.png"))
options = ["Upload an image"] + (["Use an example image"] if examples else [])
source = st.radio("Image source", options, horizontal=True)

img = None
if source == "Upload an image":
    f = st.file_uploader("Choose a cell image", type=["png", "jpg", "jpeg"])
    if f is not None:
        img = Image.open(f).convert("RGB")
else:
    name = st.selectbox("Choose an example", examples, format_func=os.path.basename)
    img = Image.open(name).convert("RGB")

if img is not None:
    x = TF(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    pred = int(probs.argmax())
    conf = float(probs[pred]) * 100

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Input image")
    with col2:
        layer = target_layer(model, ARCH)
        heat = None
        if layer is not None:
            try:
                heat = overlay(img, gradcam(model, layer, x, pred))
            except Exception:
                heat = None
        if heat is not None:
            st.image(heat, caption="Grad-CAM: where the model looked")

    if pred == 0:
        st.error(f"Prediction: **{CLASSES[0]}** ({conf:.1f}% confidence)")
    else:
        st.success(f"Prediction: **{CLASSES[1]}** ({conf:.1f}% confidence)")
    for i, c in enumerate(CLASSES):
        st.write(f"{c}: {float(probs[i]) * 100:.1f}%")
        st.progress(float(probs[i]))
