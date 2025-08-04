import streamlit as st
from PIL import Image
import tempfile
import os
import torch
from torchvision import transforms
from transformers import BlipProcessor, BlipForConditionalGeneration
from ultralytics import YOLO

# Load BLIP
@st.cache_resource
def load_blip():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("cuda" if torch.cuda.is_available() else "cpu")
    return processor, model

# Load YOLO
@st.cache_resource
def load_yolo():
    return YOLO("yolov8m.pt")

# Mô tả vùng ảnh bằng BLIP
def describe_with_blip(pil_image):
    processor, model = load_blip()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs)
    return processor.decode(out[0], skip_special_tokens=True)

# Xử lý ảnh với YOLO + BLIP
def analyze_image(image_path):
    image = Image.open(image_path).convert("RGB")
    yolo = load_yolo()
    results = yolo(image_path)[0]

    objects = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = results.names[int(box.cls[0])]
        conf = float(box.conf[0])

        # Cắt vùng ảnh
        cropped = image.crop((x1, y1, x2, y2))
        caption = describe_with_blip(cropped)

        objects.append({
            "label": label,
            "confidence": conf,
            "caption": caption,
            "crop": cropped
        })
    return image, objects

# Giao diện Streamlit
st.set_page_config(page_title="Object + Caption", layout="wide")
st.title("📷 Nhận diện và mô tả từng đối tượng trong ảnh")

file = st.file_uploader("📤 Tải ảnh lên", type=["jpg", "jpeg", "png"])
if file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp_path = tmp.name
        img = Image.open(file).convert("RGB")
        img.save(tmp_path)

    st.image(img, caption="Ảnh đầu vào", use_column_width=True)
    with st.spinner("🔎 Đang phân tích..."):
        original, objects = analyze_image(tmp_path)

    st.success("✅ Phân tích xong!")
    for obj in objects:
        col1, col2 = st.columns([1, 3])
        with col1:
            st.image(obj["crop"], caption=f"{obj['label']} ({obj['confidence']:.2%})", use_column_width=True)
        with col2:
            st.markdown(f"**Label:** `{obj['label']}`")
            st.markdown(f"**Confidence:** `{obj['confidence']:.2%}`")
            st.markdown(f"**Mô tả:** *{obj['caption']}*")

    os.remove(tmp_path)
