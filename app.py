import streamlit as st
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import numpy as np


st.title("AeroDetect - Visdrone Kucuk Nesne Tespiti")

st.markdown("YOLOv11s + SAHI ile VisDrone veri setinde küçük nesne tespiti. Yüksek irtifa drone görüntülerinde yaya, araç ve motosiklet gibi küçük nesneleri sliced inference ile yakalar.")

@st.cache_resource
def load_model():
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=r"C:\Users\erdog\aerodetect-project\runs\detect\aerodetect\sahi_finetune\weights\best.pt",
        confidence_threshold=0.25,
        device="cuda:0"
    )
    return model

model = load_model()


upload_file = st.file_uploader("Bir drone goruntusu yükleyin", type=["png", "jpg", "jpeg"])

if upload_file is not None:
    image = Image.open(upload_file)
    
    image_np = np.array(image)
    with st.spinner("Tahmin yapılıyor..."):
        result = get_sliced_prediction(image_np, model, slice_height=512, slice_width=512, overlap_height_ratio=0.2, overlap_width_ratio=0.2)
        result.export_visuals(export_dir="temp_output")
        st.success(f"{len(result.object_prediction_list)} nesne tespit edildi")
        col1, col2 = st.columns(2)
        col1.image(image, caption="Orijinal")
        col2.image("temp_output/prediction_visual.png", caption="SAHI Tespiti")
        print(help(result.export_visuals))



