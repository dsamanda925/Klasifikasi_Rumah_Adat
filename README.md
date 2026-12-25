# 🏛️ Klasifikasi Rumah Adat Indonesia

## 1. Deskripsi Proyek

Proyek ini merupakan aplikasi Artificial Intelligence berbasis web yang dikembangkan untuk mengidentifikasi dan mengklasifikasikan berbagai jenis rumah adat Indonesia menggunakan teknologi Deep Learning.

Pengembangan proyek ini dilatarbelakangi oleh keberagaman rumah adat di Indonesia yang memiliki bentuk, desain, dan karakteristik berbeda-beda. Melalui teknologi pengolahan citra, sistem ini diharapkan dapat membantu mengenali jenis rumah adat berdasarkan gambar yang diunggah oleh pengguna.

Proyek ini menggunakan dua model Deep Learning, yaitu **Custom Convolutional Neural Network (CNN)** dan **MobileNetV2**. Kedua model diterapkan untuk melakukan klasifikasi gambar dan dibandingkan berdasarkan hasil evaluasinya.

Aplikasi dikembangkan menggunakan Python dan Streamlit sehingga pengguna dapat mengunggah gambar rumah adat dan memperoleh hasil prediksi secara langsung.

### Tujuan Proyek

1. Mengembangkan sistem klasifikasi gambar rumah adat Indonesia.
2. Menerapkan algoritma Deep Learning untuk pengenalan gambar.
3. Membandingkan performa model Custom CNN dan MobileNetV2.
4. Mengevaluasi performa model menggunakan Accuracy, Precision, Recall, dan F1-Score.
5. Mengembangkan aplikasi klasifikasi berbasis web menggunakan Streamlit.

## 2. Teknologi yang Digunakan

- Python
- TensorFlow dan Keras
- Custom Convolutional Neural Network (CNN)
- MobileNetV2
- Transfer Learning
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Plotly
- Streamlit
- Pillow

## 3. Struktur Proyek

```text
Klasifikasi_Rumah_Adat/
│
├── dataset/
│   ├── test/
│   ├── train/
│   └── validation/
│
├── models/
│   ├── akurasi.png
│   ├── best_mobilenetv2.keras
│   ├── best_model.keras
│   ├── class_names.json
│   ├── cnn_accuracy.png
│   ├── cnn.keras
│   ├── confusion_CNN.png
│   ├── confusion_MobileNetV2.png
│   ├── loss.png
│   ├── mobilenetv2_accuracy.png
│   ├── mobilenetv2.keras
│   ├── perbandingan_model.png
│   ├── result.json
│   └── rumah_adat_model.keras
│
├── .gitignore
├── app.py
├── augment.py
├── cek_dataset.py
├── cek_duplikasi.py
├── README.md
├── requirements.txt
├── resplit.py
├── train.py
└── uap mesin.py
```


## 4. Dataset

Dataset yang digunakan berupa kumpulan gambar rumah adat Indonesia yang dikelompokkan berdasarkan kelas atau jenis rumah adat.

Dataset dibagi menjadi tiga bagian:

- **Training:** Digunakan untuk melatih model.
- **Validation:** Digunakan untuk memantau performa model selama proses pelatihan.
- **Testing:** Digunakan untuk menguji kemampuan model dalam mengklasifikasikan gambar yang belum digunakan selama pelatihan.

Dataset disusun berdasarkan folder kelas masing-masing agar dapat diproses menggunakan TensorFlow.

Sumber dataset: [Isi sumber dataset yang digunakan]

## 5. Deskripsi Model

### 5.1 Custom Convolutional Neural Network (CNN)

Custom CNN merupakan model Deep Learning yang dibangun menggunakan beberapa lapisan untuk mengekstraksi fitur dari gambar.

Arsitektur model terdiri dari:

- Convolutional Layer
- Max Pooling Layer
- Flatten Layer
- Dense Layer
- Dropout Layer
- Softmax Output Layer

Model ini mempelajari pola dan karakteristik gambar rumah adat berdasarkan dataset yang digunakan selama proses training.

### 5.2 MobileNetV2

MobileNetV2 merupakan arsitektur Deep Learning yang menggunakan pendekatan Transfer Learning.

Model ini memanfaatkan bobot pretrained dari ImageNet sebagai dasar ekstraksi fitur gambar. Selanjutnya, lapisan klasifikasi disesuaikan dengan jumlah kelas rumah adat yang digunakan dalam penelitian.

MobileNetV2 digunakan sebagai model pembanding terhadap Custom CNN untuk mengetahui perbedaan performa kedua pendekatan tersebut.

## 6. Langkah-langkah Instalasi

### 6.1 Clone Repository

```bash
git clone https://github.com/dsamanda925/Klasifikasi_Rumah_Adat.git
```

### 6.2 Masuk ke Folder Proyek

```bash
cd Klasifikasi_Rumah_Adat
```

### 6.3 Membuat Virtual Environment

```bash
python -m venv .venv
```

### 6.4 Mengaktifkan Virtual Environment

Untuk Windows:

```bash
.venv\Scripts\activate
```

### 6.5 Menginstal Dependensi

```bash
pip install -r requirements.txt
```

### 6.6 Menjalankan Aplikasi

Jalankan perintah berikut:

```bash
streamlit run app.py
```

Setelah berhasil dijalankan, aplikasi dapat diakses melalui browser menggunakan alamat lokal yang ditampilkan oleh Streamlit.

### 6.7 Training Model

Jika ingin melakukan pelatihan ulang model, pastikan dataset sudah tersedia sesuai struktur yang dibutuhkan oleh program, kemudian jalankan:

```bash
python train.py
```

## 7. Hasil dan Analisis

Evaluasi dilakukan untuk membandingkan performa Custom CNN dan MobileNetV2 berdasarkan beberapa metrik pengujian.

Metrik yang digunakan meliputi:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Waktu Training

### 7.1 Tabel Perbandingan Model

| Metrik Evaluasi | Custom CNN | MobileNetV2 |
|---|---|---|
| Accuracy | [92.90] | [97.42] |
| Precision | [92.91] | [97.44] |
| Recall | [92.90] | [97.42] |
| F1-Score | [92.85] | [97.42] |
| Waktu Training | [406.59s] | [443.58s] |


### 7.2 Grafik Perbandingan Model

Hasil evaluasi model ditampilkan dalam bentuk grafik untuk memudahkan analisis perbandingan performa kedua model.

Tambahkan grafik hasil evaluasi dari folder `models`:

```markdown
![Perbandingan Model](models/perbandingan_model.png)
```

### 7.3 Confusion Matrix

Confusion Matrix digunakan untuk melihat hasil klasifikasi yang benar maupun kesalahan prediksi pada setiap kelas rumah adat.

**Custom CNN:**

```markdown
![Confusion Matrix CNN](models/confusion_CNN.png)
```

**MobileNetV2:**

```markdown
![Confusion Matrix MobileNetV2](models/confusion_MobileNetV2.png)
```

### 7.4 Analisis Hasil

Berdasarkan hasil pengujian, kedua model dibandingkan untuk mengetahui kemampuan masing-masing dalam mengklasifikasikan gambar rumah adat Indonesia.

Analisis dilakukan dengan memperhatikan nilai Accuracy, Precision, Recall, F1-Score, serta Confusion Matrix. Model dengan performa terbaik ditentukan berdasarkan hasil evaluasi aktual pada data testing.

## 8. Fitur Aplikasi Web

Aplikasi klasifikasi rumah adat memiliki beberapa fitur utama:

### 8.1 Beranda dan Klasifikasi

- Mengunggah gambar rumah adat.
- Melakukan prediksi menggunakan Custom CNN.
- Melakukan prediksi menggunakan MobileNetV2.
- Menampilkan hasil klasifikasi dan confidence dari kedua model.

### 8.2 Evaluasi Model

- Menampilkan perbandingan Accuracy.
- Menampilkan Precision, Recall, dan F1-Score.
- Menampilkan grafik perbandingan performa.
- Menampilkan Confusion Matrix.
- Menampilkan waktu training.

### 8.3 Tentang Proyek

Menampilkan informasi mengenai tujuan proyek, teknologi yang digunakan, dan model Deep Learning yang diterapkan.

## 9. Demo Aplikasi

Aplikasi dapat diakses secara online melalui Streamlit Community Cloud.

**Link Demo:** (https://klasifikasirumahadatgit-e5nptochhm9nsn29jy4c85.streamlit.app/)

## 10. Repository GitHub

Source code dan file pendukung proyek dapat diakses melalui repository berikut:

https://github.com/dsamanda925/Klasifikasi_Rumah_Adat

## 11. Penutup

Proyek Klasifikasi Rumah Adat Indonesia merupakan penerapan teknologi Artificial Intelligence dan Deep Learning dalam bidang pengenalan citra.

Melalui perbandingan model Custom CNN dan MobileNetV2, proyek ini bertujuan untuk mengetahui pendekatan yang memberikan performa terbaik dalam mengklasifikasikan berbagai jenis rumah adat Indonesia.

Aplikasi berbasis web yang dikembangkan menggunakan Streamlit diharapkan dapat memudahkan pengguna dalam mengenali dan mempelajari keberagaman rumah adat Indonesia.