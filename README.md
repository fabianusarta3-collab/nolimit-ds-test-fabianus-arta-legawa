# NoLimit Indonesia — Data Scientist Hiring Test  
## Task A: Sentiment Classification (Hugging Face + Embedding + XGBoost)

Author: Fabianus Arta Legawa

---

## 1. Project Overview

Project ini merupakan bagian dari proses recruitment data science di Nolimit Indonesia.

Tujuan sistem adalah melakukan klasifikasi sentimen pada komentar e-commerce Bahasa Indonesia menggunakan:

- Hugging Face dataset
- Sentence-Transformer embeddings
- FAISS untuk similarity search
- XGBoost sebagai classifier

Pipeline dibuat modular dan bisa dijalankan langsung melalui file `nolimit.py`.

---

## 2. Dataset

Dataset diambil dari Hugging Face:

Nama: AIbnuHibban/e-commerce-sentiment-bahasa-indonesia  
URL: https://huggingface.co/datasets/AIbnuHibban/e-commerce-sentiment-bahasa-indonesia  
License: MIT  

Jumlah data: 21.840 komentar  
Label:
- positive  
- neutral  
- negative  

Dataset berisi komentar e-commerce Bahasa Indonesia termasuk variasi ekspresi seperti sarkasme ringan dan rating produk.

---

## 3. Model dan Pendekatan

### Embedding Model
Model yang digunakan:
sentence-transformers/paraphrase-multilingual-mpnet-base-v2

Alasan pemilihan:
- Mendukung Bahasa Indonesia
- Menghasilkan representasi semantik yang lebih baik dibanding TF-IDF
- Cocok untuk similarity search dan feature input classifier

### Classifier
Model: XGBoost (multi-class classification)

Embedding digunakan sebagai fitur input ke model XGBoost.

Pendekatan ini dipilih agar:
- Training lebih ringan dibanding fine-tuning transformer
- Tetap memanfaatkan kekuatan semantic embedding

### Similarity Search
FAISS digunakan untuk membangun index vektor embedding.

Fungsi:
- Mencari komentar yang paling mirip secara semantik
- Demonstrasi penggunaan embedding untuk retrieval

---

## 4. Pipeline

1. Load dataset dari Hugging Face  
2. Preprocessing (hapus URL dan spasi berlebih)  
3. Encode label dengan LabelEncoder  
4. Generate embedding menggunakan SentenceTransformer  
5. Build FAISS index  
6. Split data train-test  
7. Train XGBoost classifier  
8. Evaluasi model (classification report & confusion matrix)  
9. Simpan model dan label encoder  
10. Jalankan contoh prediksi dan similarity search  

Flowchart pipeline disertakan dalam file:
`flowchart_nolimit_ds_test.pdf`

---

## 5. Output

Saat dijalankan, script akan menghasilkan:

- Classification report (precision, recall, f1-score)
- Confusion matrix
- Contoh prediksi sentimen
- Hasil similarity search (Top-K komentar paling mirip)

Contoh input:
```
Barangnya bagus tapi pengirimannya lama
```

Output (contoh):
```
Sentiment: neutral
```

---

## 6. Cara Menjalankan

### Install dependency

```
pip install -r requirements.txt
```

### Jalankan script

```
python nolimit.py
```

Model akan otomatis:
- Train
- Evaluate
- Save file:
  - xgb_model.json
  - label_encoder.pkl

---

## 7. Struktur Repository

```
nolimit-ds-test-fabianus/
│
├── nolimit.py
├── requirements.txt
├── README.md
├── flowchart_nolimit_ds_test.png
└── sample_input.csv
```

---

## 8. Catatan Tambahan

- Embedding digunakan sebagai representasi fitur utama.
- FAISS digunakan untuk menunjukkan penggunaan embedding dalam retrieval/search.
- Model tidak melakukan fine-tuning transformer untuk menjaga pipeline tetap ringan dan reproducible.

---

## 9. Kesimpulan

Project ini menunjukkan implementasi end-to-end NLP pipeline menggunakan Hugging Face model dan embedding-based classification.

## 10. Deployment

Model dan pipeline telah di-deploy pada Hugging Face Spaces menggunakan Gradio interface.

Link Deployment:
https://huggingface.co/spaces/fabianusarta/nolimit-ds-test-fabianus

### Fitur Deployment
- User dapat memasukkan teks komentar secara langsung.
- Sistem akan mengembalikan:
  - Prediksi sentimen
  - Probabilitas kelas
  - Contoh hasil similarity search berdasarkan embedding.

### Teknologi Deployment
- Hugging Face Spaces
- Gradio Interface
- Model yang di-deploy:
  - Sentence Transformer Embedding Model
    - paraphrase-multilingual-mpnet-base-v2
  - XGBoost Classifier
  - Label Encoder

### Cara Menggunakan Deployment
1. Buka link Hugging Face Spaces.
2. Masukkan teks komentar pada textbox input.
3. Klik submit untuk mendapatkan hasil prediksi sentimen.
