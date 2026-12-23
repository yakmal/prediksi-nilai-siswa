# Prediksi Nilai Akhir Siswa

Aplikasi Streamlit untuk memperkirakan nilai akhir (G3, skala 0–20) mata pelajaran Bahasa Portugis.

## Dataset
Student Performance (Cortez & Silva, UCI Machine Learning Repository): `student-por.csv`, 649 siswa.

## Atribut
G1, G2, ketidakhadiran, kegagalan sebelumnya, waktu belajar (kategori), sekolah, dan keinginan kuliah.

## Model
Pipeline: imputasi, StandardScaler (numerik), OneHotEncoder (kategorikal), Gradient Boosting Regressor. Disimpan dengan joblib.
Model dipilih lewat 5-fold cross-validation pada data latih (80%), lalu diuji pada 20% data uji.

| Model | R² CV | R² uji | MAE | RMSE |
|---|---|---|---|---|
| Linear Regression | 0,841 | 0,859 | 0,76 | 1,17 |
| Random Forest | 0,838 | 0,847 | 0,75 | 1,22 |
| Gradient Boosting | 0,845 | 0,844 | 0,73 | 1,23 |

Selisih skor CV ketiga model sangat kecil. Akurasi terutama berasal dari G1 dan G2, sehingga model ini cocok untuk prediksi setelah dua periode penilaian.

## Cara menjalankan
Gunakan Python 3.12.

    pip install -r requirements.txt
    python train.py
    streamlit run app.py
