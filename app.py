
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

# ==========================================
# 1. KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="Rumah Adat Indonesia",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS - ELEGANT HERITAGE
# ==========================================

st.markdown("""
<style>

/* GLOBAL */
.stApp {
    background-color: #F7F6F1;
    color: #263B32;
    font-family: 'Segoe UI', Arial, sans-serif;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #F7F6F1;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* HERO */
.hero {
    background: linear-gradient(125deg, #153C30, #245541, #386B50);
    padding: 48px 45px;
    border-radius: 22px;
    margin-bottom: 35px;
    box-shadow: 0 8px 25px rgba(25,55,40,0.12);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 40px !important;
    font-weight: 800 !important;
    margin-bottom: 15px;
    line-height: 1.4;
}

.hero p {
    color: #F4F7F1 !important;
    font-size: 18px !important;
    line-height: 1.8;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #EDECE3;
    border-right: 1px solid #D9D8CC;
}

section[data-testid="stSidebar"] > div {
    padding: 25px 20px;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #193D32 !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #263B32 !important;
    font-size: 15px !important;
}

/* HEADING */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #193D32 !important;
    font-weight: 750 !important;
}

.stApp h1 { font-size: 34px !important; }
.stApp h2 { font-size: 29px !important; }
.stApp h3 { font-size: 23px !important; }

/* TEXT */
.stApp p,
.stApp li {
    color: #35483D;
    font-size: 16px;
    line-height: 1.8;
}

/* INFORMATION CARD */
.info-card {
    background: #FFFFFF;
    border: 1px solid #E5E2D7;
    border-radius: 18px;
    padding: 27px;
    min-height: 165px;
    margin-bottom: 18px;
    box-shadow: 0 5px 18px rgba(30,55,40,0.06);
    transition: 0.25s;
}

.info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(30,55,40,0.10);
}

.info-card h3 {
    color: #193D32 !important;
    font-size: 21px !important;
}

.info-card p {
    color: #47594D !important;
    font-size: 15px !important;
}

/* CNN CARD */
.model-cnn {
    background: #EDF4EC;
    border: 1px solid #C9DCC8;
    border-left: 6px solid #47785C;
    border-radius: 17px;
    padding: 28px;
    box-shadow: 0 5px 15px rgba(30,55,40,0.05);
}

/* MOBILENET CARD */
.model-mobile {
    background: #F8EEE5;
    border: 1px solid #EBD5C3;
    border-left: 6px solid #C88961;
    border-radius: 17px;
    padding: 28px;
    box-shadow: 0 5px 15px rgba(30,55,40,0.05);
}

/* MODEL TEXT */
.model-name {
    font-size: 18px;
    font-weight: 800;
    color: #193D32 !important;
    letter-spacing: 1px;
}

.prediction {
    font-size: 32px;
    font-weight: 850;
    color: #193D32 !important;
    margin-top: 15px;
    margin-bottom: 10px;
    line-height: 1.4;
}

.model-cnn p,
.model-mobile p {
    color: #35483D !important;
    font-size: 17px !important;
    font-weight: 600;
}

/* UPLOAD AREA */
[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 2px dashed #79977F !important;
    border-radius: 17px;
    padding: 22px;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {
    color: #193D32 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] button {
    background: #315D48 !important;
    color: #FFFFFF !important;
    border-radius: 9px;
    border: none;
}

/* BUTTON */
.stButton > button {
    background: #315D48;
    color: #FFFFFF !important;
    border-radius: 11px;
    border: none;
    padding: 10px 22px;
    font-size: 16px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #193D32;
    color: #FFFFFF !important;
}

/* METRIC */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5E2D7;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 4px 14px rgba(30,55,40,0.05);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #35483D !important;
    font-size: 16px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #193D32 !important;
    font-size: 32px !important;
    font-weight: 800 !important;
}

/* CUSTOM MESSAGE */
.custom-message {
    padding: 22px 25px;
    border-radius: 14px;
    margin: 15px 0;
    font-size: 17px;
    font-weight: 650;
    line-height: 1.8;
}

.message-success {
    background: #E5F2E7;
    border: 1px solid #A9C9AC;
    border-left: 6px solid #47785C;
    color: #193D32 !important;
}

.message-warning {
    background: #FFF3DF;
    border: 1px solid #E8D1A8;
    border-left: 6px solid #C8893E;
    color: #63451F !important;
}

.message-info {
    background: #EAF0EB;
    border: 1px solid #B8CBB9;
    border-left: 6px solid #47785C;
    color: #193D32 !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid #E5E2D7;
    border-radius: 13px;
}

/* PLOTLY */
[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E5E2D7;
    border-radius: 16px;
    padding: 12px;
}

/* DIVIDER */
hr {
    border: none;
    border-top: 1px solid #DCDACF;
    margin-top: 30px;
    margin-bottom: 30px;
}

/* CAPTION */
[data-testid="stCaptionContainer"] p {
    color: #526258 !important;
    font-size: 14px !important;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #526258 !important;
    font-size: 14px;
    line-height: 2;
    padding: 35px 10px;
    border-top: 1px solid #DEDCD1;
    margin-top: 40px;
    letter-spacing: 0.5px;
}

/* RESPONSIVE */
@media (max-width: 768px) {
    .hero {
        padding: 28px 23px;
    }

    .hero h1 {
        font-size: 28px !important;
    }

    .prediction {
        font-size: 24px;
    }
}
.stApp .hero h1 {
    color: #FFFFFF !important;
    font-size: 42px !important;
    font-weight: 850 !important;
    visibility: visible !important;
    opacity: 1 !important;
}

.stApp .hero p {
    color: #F4F7F1 !important;
    font-size: 18px !important;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_models():

    cnn = tf.keras.models.load_model(
        "models/rumah_adat_model.keras"
    )

    mobilenet = tf.keras.models.load_model(
        "models/mobilenetv2.keras"
    )

    with open("models/class_names.json", "r") as f:
        class_names = json.load(f)

    with open("models/results.json", "r") as f:
        results = json.load(f)

    return cnn, mobilenet, class_names, results


# ==========================================
# 4. HERO HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🏛️ Rumah Adat Indonesia</h1>
    <p>
        Mengenal kekayaan arsitektur tradisional Nusantara
        melalui teknologi Artificial Intelligence dan Deep Learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 5. SIDEBAR NAVIGASI
# ==========================================

with st.sidebar:

    st.markdown("## 🏛️ HERITAGE AI")

    st.caption("INDONESIAN CULTURAL CLASSIFICATION")

    st.divider()

    menu = st.radio(
        "NAVIGASI",
        [
            "Beranda & Klasifikasi",
            "Evaluasi Model",
            "Tentang Proyek"
        ]
    )

    st.divider()

    st.markdown("### Teknologi")

    st.markdown("""
    - Custom CNN
    - MobileNetV2
    - TensorFlow
    - Streamlit
    """)

    st.divider()

    st.caption("Proyek Pembelajaran Mesin")


# ==========================================
# 6. LOAD DATA
# ==========================================

try:

    cnn, mobilenet, class_names, results = load_models()

    # ======================================
    # HALAMAN 1: KLASIFIKASI
    # ======================================

    if menu == "Beranda & Klasifikasi":

        st.subheader("Selamat Datang!")

        st.write(
            "Unggah foto rumah adat untuk mengetahui "
            "jenis rumah adat yang teridentifikasi oleh kedua model."
        )

        # INFORMASI MODEL
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="info-card">
                <h3>01 · Custom CNN</h3>
                <p>Model klasifikasi gambar berbasis Convolutional Neural Network.</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="info-card">
                <h3>02 · MobileNetV2</h3>
                <p>Model klasifikasi gambar menggunakan Transfer Learning.</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="info-card">
                <h3>03 · AI Prediction</h3>
                <p>Membandingkan hasil prediksi dari dua model sekaligus.</p>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        st.subheader("Unggah Gambar Rumah Adat")

        st.markdown("""
        <div class="custom-message message-info">
            Silakan unggah gambar rumah adat untuk memulai proses identifikasi.
            Format gambar yang didukung: JPG, JPEG, dan PNG.
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Pilih gambar dari perangkat kamu",
            type=["jpg", "jpeg", "png"],
            help="Gunakan gambar rumah adat yang jelas."
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            image_array = np.array(
                image.resize((160, 160))
            )

            image_array = np.expand_dims(
                image_array, axis=0
            )

            # PREDIKSI CNN
            cnn_predictions = cnn.predict(
                image_array, verbose=0
            )[0]

            cnn_index = np.argmax(cnn_predictions)
            cnn_class = class_names[cnn_index]

            cnn_confidence = float(
                cnn_predictions[cnn_index] * 100
            )

            # PREDIKSI MOBILENETV2
            mobile_predictions = mobilenet.predict(
                image_array, verbose=0
            )[0]

            mobile_index = np.argmax(mobile_predictions)
            mobile_class = class_names[mobile_index]

            mobile_confidence = float(
                mobile_predictions[mobile_index] * 100
            )

            st.divider()

            # GAMBAR DAN HASIL
            image_col, result_col = st.columns([1, 1.3])

            with image_col:

                st.markdown("### Foto yang Diunggah")

                st.image(
                    image,
                    use_container_width=True
                )

                st.caption(
                    f"Nama file: {uploaded_file.name}"
                )

            with result_col:

                st.markdown("### Hasil Identifikasi")

                st.markdown(f"""
                <div class="model-cnn">
                    <div class="model-name">🌿 CUSTOM CNN</div>
                    <div class="prediction">{cnn_class}</div>
                    <p>Confidence: {cnn_confidence:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

                st.write("")

                st.markdown(f"""
                <div class="model-mobile">
                    <div class="model-name">🏛️ MOBILENETV2</div>
                    <div class="prediction">{mobile_class}</div>
                    <p>Confidence: {mobile_confidence:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

            # KESIMPULAN PREDIKSI
            st.markdown("### Kesimpulan Prediksi")

            if cnn_class == mobile_class:

                st.markdown(f"""
                <div class="custom-message message-success">
                    ✓ Kedua model memberikan hasil yang sama.
                    <br>
                    Hasil identifikasi: {cnn_class}
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="custom-message message-warning">
                    ! Kedua model memberikan hasil prediksi berbeda.
                    <br>
                    Custom CNN: {cnn_class}
                    <br>
                    MobileNetV2: {mobile_class}
                    <br>
                    Perhatikan hasil masing-masing model.
                </div>
                """, unsafe_allow_html=True)

            # GRAFIK CONFIDENCE
            st.markdown("### Perbandingan Confidence")

            confidence_df = pd.DataFrame({
                "Model": ["Custom CNN", "MobileNetV2"],
                "Confidence": [
                    cnn_confidence,
                    mobile_confidence
                ]
            })

            fig = px.bar(
                confidence_df,
                x="Model",
                y="Confidence",
                color="Model",
                text="Confidence",
                color_discrete_sequence=[
                    "#47785C", "#C88961"
                ],
                range_y=[0, 115]
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside",
                textfont=dict(
                    family="Arial",
                    size=17,
                    color="#193D32"
                ),
                marker_line_color="#FFFFFF",
                marker_line_width=1
            )

            fig.update_layout(
                font=dict(
                    family="Arial, sans-serif",
                    size=17,
                    color="#193D32"
                ),
                title_font=dict(
                    family="Arial",
                    size=23,
                    color="#193D32"
                ),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                yaxis_title="Confidence (%)",
                xaxis_title="",
                showlegend=False,
                height=400,
                margin=dict(t=40, b=50, l=50, r=35),
                yaxis=dict(
                    title_font=dict(size=17, color="#193D32"),
                    tickfont=dict(size=15, color="#193D32"),
                    gridcolor="#E5E9E3",
                    range=[0, 115]
                ),
                xaxis=dict(
                    tickfont=dict(
                        size=16,
                        color="#193D32"
                    ),
                    showgrid=False
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # DETAIL PREDIKSI
            st.markdown("### Detail Prediksi Setiap Kelas")

            detail_df = pd.DataFrame({
                "Nama Kelas": class_names,
                "CNN (%)": cnn_predictions * 100,
                "MobileNetV2 (%)": mobile_predictions * 100
            })

            st.dataframe(
                detail_df.style.format({
                    "CNN (%)": "{:.2f}",
                    "MobileNetV2 (%)": "{:.2f}"
                }),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.markdown("""
            <div class="custom-message message-info">
                Silakan unggah gambar rumah adat untuk memulai klasifikasi.
                <br>
                Sistem akan menganalisis gambar menggunakan Custom CNN
                dan MobileNetV2.
            </div>
            """, unsafe_allow_html=True)


    # ======================================
    # HALAMAN 2: EVALUASI MODEL
    # ======================================

    elif menu == "Evaluasi Model":

        st.subheader("Evaluasi Performa Model")

        st.write(
            "Perbandingan hasil evaluasi Custom CNN "
            "dan MobileNetV2 berdasarkan dataset pengujian."
        )

        metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1_score"
        ]

        labels = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ]

        cnn_values = [
            results["CNN"][m] * 100 for m in metrics
        ]

        mobile_values = [
            results["MobileNetV2"][m] * 100
            for m in metrics
        ]

        # METRIC CARDS
        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### 🌿 Custom CNN")

            st.metric(
                "Accuracy",
                f"{cnn_values[0]:.2f}%"
            )

            st.metric(
                "F1-Score",
                f"{cnn_values[3]:.2f}%"
            )

        with col2:

            st.markdown("### 🏛️ MobileNetV2")

            st.metric(
                "Accuracy",
                f"{mobile_values[0]:.2f}%"
            )

            st.metric(
                "F1-Score",
                f"{mobile_values[3]:.2f}%"
            )

        st.divider()

        # TABEL PERBANDINGAN
        st.markdown("### Tabel Perbandingan")

        df = pd.DataFrame({
            "Metrik": labels,
            "CNN (%)": cnn_values,
            "MobileNetV2 (%)": mobile_values
        })

        st.dataframe(
            df.style.format({
                "CNN (%)": "{:.2f}",
                "MobileNetV2 (%)": "{:.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # GRAFIK
        st.markdown("### Grafik Perbandingan Performa")

        chart_df = pd.DataFrame({
            "Metrik": labels * 2,
            "Model": ["CNN"] * 4 + ["MobileNetV2"] * 4,
            "Nilai": cnn_values + mobile_values
        })

        fig = px.bar(
            chart_df,
            x="Metrik",
            y="Nilai",
            color="Model",
            barmode="group",
            text="Nilai",
            color_discrete_map={
                "CNN": "#47785C",
                "MobileNetV2": "#C88961"
            },
            range_y=[0, 115]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside",
            textfont=dict(
                family="Arial",
                size=15,
                color="#193D32"
            )
        )

        fig.update_layout(
            font=dict(
                family="Arial, sans-serif",
                size=16,
                color="#193D32"
            ),
            title_font=dict(
                size=23,
                color="#193D32"
            ),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=460,
            margin=dict(t=45, b=60, l=55, r=35),
            yaxis_title="Nilai (%)",
            xaxis_title="",
            legend=dict(
                font=dict(
                    size=15,
                    color="#193D32"
                )
            ),
            yaxis=dict(
                tickfont=dict(size=14, color="#193D32"),
                title_font=dict(size=16, color="#193D32"),
                gridcolor="#E5E9E3"
            ),
            xaxis=dict(
                tickfont=dict(size=15, color="#193D32")
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # TRAINING TIME
        st.divider()

        st.markdown("### Waktu Training")

        time_data = results["training_time"]

        t1, t2 = st.columns(2)

        t1.metric(
            "Custom CNN",
            f'{time_data["CNN"]} detik'
        )

        t2.metric(
            "MobileNetV2",
            f'{time_data["MobileNetV2"]} detik'
        )

        # KESIMPULAN
        st.divider()

        st.markdown("### Analisis Hasil")

        if results["MobileNetV2"]["accuracy"] > results["CNN"]["accuracy"]:

            difference = (
                results["MobileNetV2"]["accuracy"]
                - results["CNN"]["accuracy"]
            ) * 100

            st.markdown(f"""
            <div class="custom-message message-success">
                MobileNetV2 memperoleh performa akurasi
                lebih tinggi sebesar {difference:.2f}
                poin persentase dibandingkan Custom CNN.
            </div>
            """, unsafe_allow_html=True)

        elif results["CNN"]["accuracy"] > results["MobileNetV2"]["accuracy"]:

            difference = (
                results["CNN"]["accuracy"]
                - results["MobileNetV2"]["accuracy"]
            ) * 100

            st.markdown(f"""
            <div class="custom-message message-success">
                Custom CNN memperoleh performa akurasi
                lebih tinggi sebesar {difference:.2f}
                poin persentase dibandingkan MobileNetV2.
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="custom-message message-info">
                Kedua model memperoleh nilai akurasi yang sama.
            </div>
            """, unsafe_allow_html=True)

        # CONFUSION MATRIX
        st.divider()

        st.markdown("### Confusion Matrix")

        cm1, cm2 = st.columns(2)

        with cm1:

            st.markdown("**Custom CNN**")

            if os.path.exists("models/confusion_CNN.png"):

                st.image(
                    "models/confusion_CNN.png",
                    use_container_width=True
                )

            else:
                st.warning("Confusion matrix CNN belum tersedia.")

        with cm2:

            st.markdown("**MobileNetV2**")

            if os.path.exists("models/confusion_MobileNetV2.png"):

                st.image(
                    "models/confusion_MobileNetV2.png",
                    use_container_width=True
                )

            else:
                st.warning("Confusion matrix MobileNetV2 belum tersedia.")


    # ======================================
    # HALAMAN 3: TENTANG PROYEK
    # ======================================

    elif menu == "Tentang Proyek":

        st.subheader("Tentang Proyek")

        st.markdown("""
        <div class="info-card">
            <h3>🏛️ Klasifikasi Rumah Adat Indonesia</h3>
            <p>
            Proyek ini dikembangkan untuk mengidentifikasi dan
            mengklasifikasikan rumah adat Indonesia menggunakan
            teknologi Artificial Intelligence dan Deep Learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### Tujuan Pengembangan")

        st.write("""
        1. Mengembangkan sistem identifikasi rumah adat Indonesia.
        2. Menerapkan metode Deep Learning untuk klasifikasi gambar.
        3. Membandingkan performa dua arsitektur model.
        4. Mengembangkan aplikasi klasifikasi berbasis web.
        """)

        st.divider()

        st.markdown("### Model Deep Learning")

        c1, c2 = st.columns(2)

        with c1:

            st.markdown("""
            <div class="model-cnn">
                <h3>Custom CNN</h3>
                <p>
                Menggunakan lapisan convolution, pooling,
                dan fully connected untuk mengenali fitur gambar.
                </p>
            </div>
            """, unsafe_allow_html=True)

        with c2:

            st.markdown("""
            <div class="model-mobile">
                <h3>MobileNetV2</h3>
                <p>
                Menggunakan arsitektur pretrained dan
                transfer learning untuk klasifikasi gambar.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        st.markdown("### Teknologi yang Digunakan")

        st.write("""
        - Python
        - TensorFlow dan Keras
        - NumPy
        - Pandas
        - Matplotlib
        - Plotly
        - Streamlit
        - Pillow
        """)

        st.markdown("### Manfaat Proyek")

        st.write(
            "Membantu memperkenalkan keragaman rumah adat "
            "Indonesia sekaligus menerapkan teknologi AI "
            "dalam pelestarian pengetahuan budaya."
        )


# ==========================================
# 7. ERROR HANDLING
# ==========================================

except Exception as e:

    st.error(f"Terjadi kesalahan: {e}")

    st.info(
        "Periksa kembali file model dan hasil evaluasi "
        "di dalam folder models."
    )


# ==========================================
# 8. FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    RUMAH ADAT INDONESIA · HERITAGE AI<br>
    Deep Learning Based Classification System
</div>
""", unsafe_allow_html=True)
