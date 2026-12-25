
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image

# =========================
# 1. KONFIGURASI
# =========================

st.set_page_config(
    page_title="Klasifikasi Rumah Adat Indonesia",
    page_icon="🏠",
    layout="wide"
)

MODEL_DIR = "models"

# =========================
# 2. TAMPILAN
# =========================

st.title("Klasifikasi Rumah Adat Indonesia")
st.write(
    "Aplikasi identifikasi dan klasifikasi rumah adat "
    "Indonesia menggunakan Deep Learning."
)

st.divider()

# =========================
# 3. CEK MODEL
# =========================

cnn_path = os.path.join(MODEL_DIR, "cnn.keras")
mobilenet_path = os.path.join(MODEL_DIR, "mobilenetv2.keras")
class_path = os.path.join(MODEL_DIR, "class_names.json")

if not all(os.path.exists(p) for p in [
    cnn_path, mobilenet_path, class_path
]):
    st.error(
        "Model belum tersedia. Jalankan train.py terlebih dahulu."
    )
    st.stop()

# =========================
# 4. PILIH MODEL
# =========================

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model(cnn_path)
    mobilenet = tf.keras.models.load_model(mobilenet_path)

    with open(class_path, "r") as f:
        class_names = json.load(f)

    return cnn, mobilenet, class_names

cnn_model, mobilenet_model, class_names = load_models()

model_choice = st.selectbox(
    "Pilih Model Klasifikasi",
    ["CNN", "MobileNetV2"]
)

# =========================
# 5. UPLOAD GAMBAR
# =========================

st.subheader("Upload Foto Rumah Adat")

uploaded_file = st.file_uploader(
    "Pilih gambar rumah adat",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Gambar yang diunggah",
            use_container_width=True
        )

    # =========================
    # 6. PREDIKSI
    # =========================

    if st.button("Klasifikasikan Rumah Adat"):

        resized_image = image.resize((160, 160))

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        if model_choice == "CNN":
            prediction = cnn_model.predict(image_array)
        else:
            prediction = mobilenet_model.predict(image_array)

        predicted_index = np.argmax(prediction[0])
        predicted_class = class_names[predicted_index]
        confidence = float(prediction[0][predicted_index]) * 100

        with col2:
            st.success("Hasil Klasifikasi")
            st.subheader(predicted_class)
            st.metric(
                "Tingkat Keyakinan Model",
                f"{confidence:.2f}%"
            )

        st.divider()

        st.subheader("Probabilitas Setiap Kelas")

        probability_data = {
            class_names[i]: float(prediction[0][i]) * 100
            for i in range(len(class_names))
        }

        st.bar_chart(probability_data)

        st.info(
            f"Model {model_choice} memprediksi gambar "
            f"sebagai rumah adat {predicted_class}."
        )

st.divider()

st.caption(
    "Proyek Klasifikasi Rumah Adat Indonesia "
    "| CNN dan MobileNetV2"
)
