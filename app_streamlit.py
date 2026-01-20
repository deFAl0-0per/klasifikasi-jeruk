import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Belajar Klasifikasi Jeruk",
    page_icon=":tangerine:"
)

model = joblib.load("model_klasifikasi_jeruk.joblib")

st.title(":tangerine: Belajar Klasifikasi Jeruk")
st.markdown("Aplikasi Mechine Learning Classification untuk memprediksi kualitas jeruk")

diameter = st.slider("Diameter: ", 4.0, 10.0, 5.5)
berat = st.slider("Berat: ", 90, 250, 220)
tebal_kulit	= st.slider("Tebal Kulit: ", 0.1, 1.0, 0.5)
kadar_gula = st.slider("Kadar Gula: ", 8.0, 17.0, 12.0)	
asal_daerah = st.pills("Asal Daerah", ["Malang", "Bali","Bandung","Bogor","Medan" ], default="Bandung")
warna = st.pills("Warna: ", ["Merah", "Kuning", "Hijau"], default="Merah")
musim_panen = st.pills("Musim Panen: ", ["Kemarau", "Hujan"], default="Hujan")

if st.button("Prediksi", type='primary'):
    data_baru = pd.DataFrame([[diameter, berat, tebal_kulit, kadar_gula, asal_daerah, warna, musim_panen]], columns=["diameter",	"berat",	"tebal_kulit",	"kadar_gula",	"asal_daerah",	"warna",	"musim_panen"])
    prediksi = model.predict(data_baru)[0]
    presentase = max(model.predict_proba(data_baru)[0])
    st.table(data_baru)
    st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")