import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DIR = Path(__file__).parent

# nama kolom: (label, minimum, maksimum, nilai awal)
ANGKA = {
    "G1": ("Nilai periode 1 (0–20)", 0, 20, 11),
    "G2": ("Nilai periode 2 (0–20)", 0, 20, 11),
    "absences": ("Jumlah ketidakhadiran", 0, 93, 2),
    "failures": ("Jumlah kegagalan kelas sebelumnya", 0, 3, 0),
}
BELAJAR = {1: "< 2 jam", 2: "2–5 jam", 3: "5–10 jam", 4: "> 10 jam"}
SEKOLAH = {"GP": "Gabriel Pereira (GP)", "MS": "Mousinho da Silveira (MS)"}
YA_TIDAK = {"yes": "Ya", "no": "Tidak"}
LABEL = {**{k: v[0] for k, v in ANGKA.items()},
         "studytime": "Waktu belajar per minggu", "school": "Sekolah",
         "higher": "Ingin kuliah"}

st.set_page_config(page_title="Prediksi Nilai Akhir Siswa", page_icon="🎓")


@st.cache_resource
def muat_model():
    return joblib.load(DIR / "model.joblib")


@st.cache_data
def muat_info():
    return json.loads((DIR / "model_info.json").read_text())


st.title("Prediksi Nilai Akhir Siswa")
st.write("Masukkan data siswa untuk memperkirakan nilai akhir (G3) mapel Bahasa Portugis.")

try:
    model = muat_model()
    info = muat_info()
except FileNotFoundError as e:
    st.error(f"File tidak ditemukan: {Path(e.filename).name}. "
             "Jalankan `python train.py` lalu unggah hasilnya.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat. Periksa versi library. Detail: {e}")
    st.stop()

with st.form("form_prediksi"):
    kolom = st.columns(2)
    nilai = {}
    for i, (nama, (label, bawah, atas, awal)) in enumerate(ANGKA.items()):
        nilai[nama] = kolom[i % 2].number_input(
            label, min_value=bawah, max_value=atas, value=awal, step=1, key=nama)
    nilai["studytime"] = kolom[0].selectbox(
        LABEL["studytime"], list(BELAJAR), index=1,
        format_func=BELAJAR.get, key="studytime")
    nilai["school"] = kolom[1].selectbox(
        LABEL["school"], list(SEKOLAH), format_func=SEKOLAH.get, key="school")
    nilai["higher"] = st.radio(
        "Ingin melanjutkan kuliah?", list(YA_TIDAK),
        format_func=YA_TIDAK.get, horizontal=True, key="higher")
    kirim = st.form_submit_button("Prediksi", type="primary")

if kirim:
    if nilai["G1"] == 0 or nilai["G2"] == 0:
        st.error("Nilai periode 1 dan 2 harus lebih dari 0.")
    else:
        luar = [ANGKA[n][0] for n in ANGKA
                if not info["rentang"][n][0] <= nilai[n] <= info["rentang"][n][1]]
        if luar:
            st.warning("Di luar rentang data latih, hasil kurang dapat dipercaya: "
                       + "; ".join(luar))
        try:
            hasil = float(model.predict(pd.DataFrame([nilai]))[0])
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
        else:
            hasil = min(max(hasil, 0.0), 20.0)
            st.metric("Perkiraan nilai akhir (G3)", f"{hasil:.2f} / 20")

st.divider()
st.subheader("Tentang model")
skor = info["hasil"][info["algoritma"]]
st.write(f"Algoritma: **{info['algoritma']}**. Dataset: Student Performance "
         f"(Portugis), {info['jumlah_data']} siswa, 7 atribut.")
a, b, c = st.columns(3)
a.metric("R² (data uji)", f"{skor['r2']:.3f}")
b.metric("MAE", f"{skor['mae']:.2f}")
c.metric("RMSE", f"{skor['rmse']:.2f}")

st.write("Tingkat kepentingan atribut")
penting = pd.Series({LABEL[n]: v for n, v in info["kepentingan"].items()})
st.bar_chart(penting.sort_values(), horizontal=True)
