# Deploy RF-DETR ONNX Deteksi Buah Sawit

Aplikasi Streamlit yang menjalankan model RF-DETR dalam format ONNX (onnxruntime) untuk mendeteksi kematangan buah kelapa sawit. File model diunduh otomatis dengan gdown saat aplikasi dijalankan.

## Isi repositori

- `rf_detr.py`: aplikasi Streamlit
- `requirements.txt, packages.txt`: daftar paket

## Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run rf_detr.py
```

Untuk Streamlit Community Cloud, `requirements.txt` berisi paket Python dan `packages.txt` berisi paket sistem (apt) yang dibutuhkan.
