
# 🏛️ Klasifikasi Rumah Adat Indonesia

## Deskripsi Proyek

Proyek ini merupakan aplikasi Artificial Intelligence berbasis web yang dikembangkan untuk mengidentifikasi dan mengklasifikasikan rumah adat Indonesia menggunakan teknologi Deep Learning.

Sistem ini menggunakan dua model Deep Learning, yaitu Custom Convolutional Neural Network (CNN) dan MobileNetV2. Kedua model digunakan untuk melakukan prediksi gambar rumah adat dan membandingkan hasil klasifikasinya.

Aplikasi dikembangkan menggunakan Python dan Streamlit agar pengguna dapat mengunggah gambar rumah adat dan memperoleh hasil identifikasi secara langsung.

## Tujuan Proyek

1. Mengembangkan sistem klasifikasi gambar rumah adat Indonesia.
2. Menerapkan algoritma Deep Learning untuk pengenalan gambar.
3. Membandingkan performa model Custom CNN dan MobileNetV2.
4. Mengevaluasi model menggunakan metrik Accuracy, Precision, Recall, dan F1-Score.
5. Mengembangkan aplikasi klasifikasi berbasis web menggunakan Streamlit.

## Teknologi yang Digunakan

- Python
- TensorFlow dan Keras
- Custom CNN
- MobileNetV2
- Transfer Learning
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Plotly
- Streamlit
- Pillow

## Struktur Proyek

```text
UAP-Klasifikasi-Rumah-Adat/
│
├── dataset_baru/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   ├── rumah_adat_model.keras
│   ├── mobilenetv2.keras
│   ├── best_model.keras
│   ├── best_mobilenetv2.keras
│   ├── class_names.json
│   ├── results.json
│   ├── akurasi.png
│   ├── loss.png
│   ├── perbandingan_model.png
│   ├── confusion_CNN.png
│   └── confusion_MobileNetV2.png
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset

Dataset yang digunakan berupa gambar rumah adat Indonesia yang dibagi menjadi tiga bagian:

- Training: Data untuk melatih model.
- Validation: Data untuk memvalidasi proses training.
- Testing: Data untuk menguji performa model.

Sumber dataset: [Masukkan sumber dataset yang digunakan]

Dataset disusun berdasarkan folder kelas masing-masing agar dapat dibaca menggunakan fungsi `image_dataset_from_directory` dari TensorFlow.

## Model Deep Learning

### 1. Custom CNN

Custom CNN merupakan model Convolutional Neural Network yang dibangun menggunakan beberapa lapisan:

- Convolutional Layer
- Max Pooling Layer
- Flatten Layer
- Dense Layer
- Dropout Layer
- Softmax Output Layer

Model ini digunakan untuk mempelajari fitur gambar rumah adat berdasarkan dataset training.

### 2. MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang menggunakan pendekatan Transfer Learning.

Model menggunakan bobot pretrained ImageNet dan dilakukan pembekuan layer pretrained untuk proses ekstraksi fitur.

Selanjutnya, ditambahkan Global Average Pooling dan Dense Layer untuk menyesuaikan model dengan klasifikasi rumah adat Indonesia.

## Evaluasi Model

Kedua model dievaluasi menggunakan beberapa metrik:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Waktu Training

Hasil evaluasi disimpan dalam folder `models` dalam bentuk file JSON dan gambar grafik.

Perbandingan hasil model dapat dilihat melalui aplikasi web pada menu Evaluasi Model.

## Fitur Aplikasi Web

Aplikasi ini memiliki beberapa fitur utama:

1. **Beranda & Klasifikasi**
   - Mengunggah gambar rumah adat.
   - Melakukan prediksi menggunakan Custom CNN.
   - Melakukan prediksi menggunakan MobileNetV2.
   - Menampilkan hasil dan confidence dari kedua model.

2. **Evaluasi Model**
   - Menampilkan perbandingan Accuracy.
   - Menampilkan Precision, Recall, dan F1-Score.
   - Menampilkan grafik perbandingan performa.
   - Menampilkan Confusion Matrix.
   - Menampilkan waktu training.

3. **Tentang Proyek**
   - Menjelaskan tujuan pengembangan.
   - Menjelaskan model yang digunakan.
   - Menjelaskan teknologi yang diterapkan.

## Instalasi dan Cara Menjalankan

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/NAMA-REPOSITORY.git
```

### 2. Masuk ke Folder Proyek

```bash
cd UAP-Klasifikasi-Rumah-Adat
```

### 3. Buat Virtual Environment

```bash
python -m venv .venv
```

### 4. Aktifkan Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Library

```bash
pip install -r requirements.txt
```

### 6. Training Model

Pastikan dataset sudah tersedia di folder `dataset_baru`, kemudian jalankan:

```bash
python train.py
```

Proses training akan menghasilkan model dan file evaluasi di folder `models`.

### 7. Menjalankan Aplikasi Web

Setelah proses training selesai, jalankan:

```bash
streamlit run app.py
```

Aplikasi akan berjalan melalui browser.

## Hasil dan Analisis

Hasil perbandingan Custom CNN dan MobileNetV2 disimpan dalam:

- `models/results.json`
- `models/akurasi.png`
- `models/loss.png`
- `models/perbandingan_model.png`
- `models/confusion_CNN.png`
- `models/confusion_MobileNetV2.png`

Nilai hasil evaluasi akan ditampilkan berdasarkan hasil pengujian pada dataset testing.

## Demo Aplikasi

Link Demo: [Masukkan tautan deployment aplikasi]

## Repository GitHub

Link Repository: [Masukkan tautan GitHub]

## Penutup

Proyek ini diharapkan dapat membantu mengenali dan memperkenalkan keberagaman rumah adat Indonesia melalui penerapan teknologi Artificial Intelligence dan Deep Learning.
