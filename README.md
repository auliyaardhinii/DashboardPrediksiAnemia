# Dashboard Prediksi Klasifikasi Anemia

## Tujuan
Aplikasi Streamlit ini berfokus pada input data hematologi pasien dan prediksi status anemia menggunakan model utama Random Forest (RF). Halaman performa dan informasi dataset menjadi menu pendukung.

## Model prediksi
Berdasarkan ringkasan eksperimen notebook yang tersedia, RF memperoleh hasil hold-out tertinggi pada skenario 90:10 tanpa resampling (akurasi 99,42%). `export_colab.py` memilih baris RF dengan akurasi tertinggi dari `HASIL_HO`, kemudian melatih ulang model pada data latih dan teknik resampling yang bersesuaian. Data uji tidak digunakan untuk melatih model.

## Menyiapkan model
1. Buka notebook penelitian di Google Colab dan jalankan seluruh sel sampai eksperimen selesai.
2. Buka notebook `notebook_dengan_export.ipynb` yang disertakan dan jalankan seluruh sel sampai selesai. Sel paling akhir sudah berisi kode ekspor model; jalankan sel tersebut.
3. Colab mengunduh `dashboard_export.zip` yang berisi `rf_model.joblib` dan tabel pendukung.
4. Ekstrak isi ZIP tersebut ke folder yang sama dengan `app.py`.
5. Pastikan `rf_model.joblib` berada tepat di samping `app.py`.

Notebook perlu dijalankan dengan dataset penelitian asli. File model terlatih tidak dapat dibangun dari tabel metrik saja.

## Menjalankan aplikasi
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Input prediksi
- Umur (tahun dan tambahan bulan)
- Jenis kelamin
- WBC, RBC, HGB, MCV, PCV, PLT

MCH, MCHC, Mentzer, logPLT, logWBC, logUmur, dan variabel kelompok umur/jenis kelamin dibuat otomatis dengan rumus yang sama seperti notebook.

## Catatan
- Pastikan versi scikit-learn sama dengan versi saat model diekspor dari Colab.
- Jangan memuat file joblib dari sumber yang tidak tepercaya.
- Probabilitas model belum tentu terkalibrasi.
- Hasil aplikasi adalah keluaran model penelitian, bukan diagnosis medis atau pengganti penilaian tenaga kesehatan.
- Akurasi 99,42% merupakan hasil evaluasi pada satu skenario hold-out yang dipilih dari sejumlah eksperimen; jangan ditafsirkan sebagai jaminan kinerja untuk populasi pasien baru.
