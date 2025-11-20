# Skin Disease AI – Demo Lokal

Proyek ini adalah sistem deteksi jenis lesi kulit berbasis _image classification_.
Model akan memprediksi salah satu dari 7 kelas:

- **AKIEC** – Actinic keratoses / intraepithelial carcinoma
- **BCC**   – Basal cell carcinoma
- **BKL**   – Benign keratosis-like lesions
- **DF**    – Dermatofibroma
- **MEL**   – Melanoma
- **NV**    – Melanocytic nevi
- **VASC**  – Vascular lesions

> ⚠️ **Disclaimer:**  
> Sistem ini hanya untuk keperluan pembelajaran dan demo.  
> **Bukan** alat diagnosis medis dan **tidak boleh** digunakan sebagai dasar pengambilan keputusan klinis.

---

## 1. Arsitektur Sistem

Struktur besar proyek:

- `backend/`
  - API berbasis **FastAPI** + **Uvicorn**
  - Memuat model Keras (`model_skin_ann.h5`)
  - Endpoint utama:
    - `GET /health` – cek status server
    - `POST /predict` – menerima foto lesi kulit dan mengembalikan hasil prediksi
- `frontend/`
  - Halaman statis `index.html` (HTML + CSS + JS murni)
  - Menyediakan:
    - Upload gambar (klik/drag & drop)
    - Tampil preview gambar
    - Tampil label prediksi utama + probabilitas tiap kelas
    - Penjelasan singkat model untuk pengguna non-teknis
- `models/`
  - File model Keras: `model_skin_ann.h5`
  - (Opsional) versi model lain / eksperimen ke depan
- `notebooks/` *(opsional, belum semua dipindahkan)*
  - Notebook Google Colab untuk:
    - Preprocessing dataset
    - Ekstraksi fitur dengan EfficientNetB0
    - Training model klasifikasi (ANN / model lain)
    - Evaluasi dan analisis hasil

---

## 2. Dataset & Pipeline Training (ringkas)

### 2.1 Dataset

Proyek ini menggunakan gabungan dua dataset publik:

1. **HAM10000** – dataset klasik lesi kulit (7 kelas utama)
2. **ISIC 2019** – digunakan sebagai tambahan data untuk kelas-kelas tertentu

Langkah yang sudah dilakukan:

- Menggabungkan metadata HAM10000 + sebagian ISIC2019
- Menyamakan label ke 7 kategori target (`AKIEC, BCC, BKL, DF, MEL, NV, VASC`)
- Melakukan _filtering_ dan pengecekan konsistensi file gambar
- Melakukan _sampling_ hingga total sekitar **6459 sampel** untuk eksperimen saat ini  
  (angka ini bisa berubah seiring eksperimen berikutnya)

### 2.2 Ekstraksi Fitur

- Backbone: **EfficientNetB0** (pretrained ImageNet)
- Input gambar di-*resize* ke `224 x 224 x 3`
- Langkah:

  1. Gambar → `tf.data.Dataset` dengan _batching_
  2. Normalisasi + `preprocess_input` EfficientNet
  3. _Forward pass_ tanpa training (`training=False`)
  4. Menyimpan fitur ke `X_features.npy` dengan shape kurang lebih `(n_samples, 1280)`
  5. Menyimpan label ke `y_labels.npy`

Fitur inilah yang kemudian dipakai untuk melatih model klasifikasi.

### 2.3 Model Klasifikasi

Eksperimen yang sudah dilakukan:

- Beberapa metode klasik: **Decision Tree, Naive Bayes, Random Forest, KNN, SVM**
- Saat ini, untuk deployment lokal, digunakan:
  - **ANN (Artificial Neural Network)** di atas fitur EfficientNetB0
  - Disimpan sebagai `model_skin_ann.h5`

> Catatan: detail arsitektur ANN (jumlah layer, neuron, aktivasi, dll.) bisa dijelaskan
> lebih teknis di dokumen laporan (lihat file tahap B).

---

## 3. Menjalankan Backend (FastAPI)

### 3.1 Persiapan venv

Dari folder `backend/`:

```bash
cd backend
python3 -m venv .venv_infer
source .venv_infer/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
# atau jika belum ada requirements.txt:
# pip install fastapi uvicorn tensorflow keras numpy opencv-python-headless
