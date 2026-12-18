import base64
import io
import os
import time
import requests
import streamlit as st
from PIL import Image, ImageOps

API_URL = os.getenv("API_URL")  # unset = local model
API_KEY = os.getenv("API_KEY", "")

GREEN, RED = "#22b14c", "#e5322d"

st.set_page_config(page_title="Hot dog detector", page_icon="🌭", layout="centered")

st.markdown(
    f"""
<style>
.block-container {{ max-width: 460px; padding-top: 1.5rem; }}
.result {{ margin-top: 0.5rem; }}
.banner {{
    position: relative; text-align: center; color: #fff;
    font-size: 2.6rem; font-weight: 800; letter-spacing: -1px;
    padding: 0.6rem 0 1.1rem; border-radius: 14px;
    box-shadow: 0 4px 10px rgba(0,0,0,.18);
}}
.banner.yes {{ background: {GREEN}; }}
.banner.no  {{ background: {RED}; }}
.badge {{
    position: absolute; left: 50%; bottom: -26px; transform: translateX(-50%);
    width: 52px; height: 52px; border-radius: 50%;
    background: #fff; border: 4px solid; display: flex;
    align-items: center; justify-content: center;
    font-size: 1.8rem; font-weight: 900; line-height: 1;
}}
.badge.yes {{ color: {GREEN}; border-color: {GREEN}; }}
.badge.no  {{ color: {RED};   border-color: {RED}; }}
.frame {{ position: relative; margin-top: 2.2rem; border-radius: 14px; overflow: hidden; }}
.frame img {{ display: block; width: 100%; }}
.frame i {{ position: absolute; width: 34px; height: 34px; border: 0 solid #fff; opacity: .95; }}
.frame i.tl {{ top: 12px; left: 12px;  border-top-width: 4px; border-left-width: 4px;  border-top-left-radius: 10px; }}
.frame i.tr {{ top: 12px; right: 12px; border-top-width: 4px; border-right-width: 4px; border-top-right-radius: 10px; }}
.frame i.bl {{ bottom: 12px; left: 12px;  border-bottom-width: 4px; border-left-width: 4px;  border-bottom-left-radius: 10px; }}
.frame i.br {{ bottom: 12px; right: 12px; border-bottom-width: 4px; border-right-width: 4px; border-bottom-right-radius: 10px; }}
.meta {{ margin-top: 0.8rem; font-size: 0.95rem; }}
.meta b {{ color: {GREEN}; }}
.meta .conf {{ font-weight: 700; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    from svic.models.resnet import load_model
    from svic.utils.helpers import get_device

    device = get_device()
    return load_model(device), device


def prob_hot_dog_local(img: Image.Image) -> float:
    import torch
    from svic.data import val_transform

    model, device = get_model()
    x = val_transform(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        return 1 - torch.sigmoid(model(x)).item()


def prob_hot_dog_api(img: Image.Image) -> float:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    r = requests.post(
        f"{API_URL}/predict",
        files={"file": ("photo.jpg", buf.getvalue(), "image/jpeg")},
        headers={"X-API-Key": API_KEY},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["prob_hot_dog"]


def load_image(file) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((1024, 1024))
    return img


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def render_result(img: Image.Image, p: float, seconds: float):
    is_hd = p > 0.5
    cls, label, icon = ("yes", "Hotdog", "✓") if is_hd else ("no", "Not Hotdog", "✕")
    conf = p if is_hd else 1 - p
    # No indentation / blank lines: Markdown would turn them into a code block
    html = (
        '<div class="result">'
        f'<div class="banner {cls}">{label}<div class="badge {cls}">{icon}</div></div>'
        f'<div class="frame"><img src="{to_data_uri(img)}">'
        '<i class="tl"></i><i class="tr"></i><i class="bl"></i><i class="br"></i></div>'
        f'<div class="meta"><b>✔</b> Reasoned for {seconds:.1f} seconds<br>'
        f'<span class="conf">Confidence: {conf:.1%}</span> '
        f'({"hot dog" if is_hd else "not hot dog"})</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


st.title("🌭 Hot dog detector")

tab_cam, tab_up = st.tabs(["📷 Camera", "🖼️ Upload / phone photo"])
with tab_cam:
    cam = st.camera_input("Take a picture", label_visibility="collapsed")
with tab_up:
    up = st.file_uploader(
        "Choose or take a photo", type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

file = cam or up
if file:
    img = load_image(file)
    t0 = time.perf_counter()
    try:
        p = prob_hot_dog_api(img) if API_URL else prob_hot_dog_local(img)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()
    render_result(img, p, time.perf_counter() - t0)
