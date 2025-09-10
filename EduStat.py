import pandas as pd
import streamlit as st
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# -------------------------------
# Fungsi Halaman Beranda
# -------------------------------
def home_page():
    st.title("🏡 Beranda")
    st.header("Aplikasi Prediksi Cluster Provinsi dan Top 3 Policy Based on Data")
    st.write(
        "Aplikasi ini dibuat untuk memprediksi klaster provinsi di Indonesia "
        "dan memberikan 3 Kebijakan yang Harus Diambil "
        "berdasarkan analisis data beberapa fasilitas pendidikan & sosial-ekonomi."
    )
    st.subheader("Inisiator dari Universitas Diponegoro:")
    st.markdown("Elsa Ika Rahmani")
    st.markdown("Suci Oktaviani")
    st.markdown("Umar Faqih")

# -------------------------------
# Fungsi Halaman Analisis (Decision Tree Data Aktual 2024)
# -------------------------------
def analysis_page():
    urgent_messages = {
        'AL': "⚡ Pemerintah harus mempercepat pembangunan infrastruktur listrik "
        "terutama di daerah terpencil, dengan memanfaatkan energi terbarukan (PLTS, mikrohidro), "
        "serta memberikan subsidi jaringan listrik perlu diarahkan agar keluarga miskin tetap mampu "
        "mengakses listrik yang stabil.",
        'IBO': "🌐 Internet untuk Pembelajaran Online Lemah: Perluasan jaringan internet berbasis BTS dan fiber optic "
        "harus diprioritaskan, terutama di sekolah pedesaan serta menghadirkan paket data edukasi murah bagi siswa dan guru.",
        'RGM': "👩‍🏫 Rasio Murid dan Guru SMA Tidak Seimbang: Rekrutmen dan distribusi guru perlu diperbaiki agar pemerataan lebih "
        "terjamin. Daerah dengan kekurangan guru bisa diberi program insentif, seperti tunjangan khusus atau kontrak ikatan dinas.",
        'KG': "📚 Kualitas Guru Rendah: Pemerintah harus meningkatkan kualitas melalui pelatihan berkelanjutan "
        "(continuous professional development) berbasis teknologi. Sistem sertifikasi guru juga harus lebih menekankan "
        "pada kompetensi pedagogik dan digital.",
        'APS': "🎓 Angka Partisipasi Sekolah (APS) SMA Rendah: Pemerintah dapat memberikan "
        "beasiswa afirmatif untuk siswa miskin, memperkuat program KIP Kuliah/KIP Sekolah, "
        "serta membangun lebih banyak SMA/SMK di daerah minim sekolah. Kampanye kesadaran pentingnya pendidikan juga perlu ditingkatkan.",
        'K': "💸 Angka Kemiskinan Tinggi: Program perlindungan sosial (PKH, BLT, sembako) harus disinergikan "
        "dengan program pemberdayaan ekonomi, seperti pelatihan kerja, akses kredit UMKM, dan padat karya. "
        "Pendidikan vokasi bisa diarahkan agar sesuai dengan kebutuhan pasar kerja lokal.",
        'GR': "⚖ Gini Rasio Tinggi (ketimpangan lebar): Kebijakan redistribusi harus diperkuat,"
        " misalnya melalui pajak progresif, subsidi tepat sasaran, "
        "serta pemerataan pembangunan antarwilayah. Di sisi pendidikan, harus dipastikan semua kalangan (miskin maupun kaya) "
        "mendapat akses yang setara terhadap layanan sekolah berkualitas."
    }

    try:
        df = pd.read_excel("Dataset SIC 1.xlsx", dtype={'Cluster': str})
    except FileNotFoundError:
        st.error("❌ File 'Dataset SIC 1.xlsx' tidak ditemukan.")
        st.stop()

    st.title("📊 Analisis Decision Tree (Data 2024)")
    provinsi = st.selectbox("Pilih Provinsi:", df['Provinsi'].unique())
    row = df[df['Provinsi'] == provinsi].iloc[0]

    AL, IBO, RGM, KG, APS, K, GR = (
        row['AL'], row['IBO'], row['RGM'],
        row['KG'], row['APS'], row['K'], row['GR']
    )
    hasil_cluster = row['Cluster']

    st.subheader(f"Data Provinsi: {provinsi}")
    st.write(f"Akses Listrik={AL}, IBO={IBO}, RGM={RGM}, KG={KG}, APS={APS}, K={K}, GR={GR}")
    st.success(f"✅ Provinsi {provinsi} termasuk Cluster {hasil_cluster}")

    st.markdown("---")
    st.subheader("🚨 Analisis Faktor Urgent")
    urgent_variables = []

    # Logika DT lama
    if GR <= 0.146:
        if K > 2.177:
            urgent_variables.append('K')
    else:
        if RGM <= -0.193:
            if APS <= -0.212:
                urgent_variables.extend(['RGM', 'APS'])
            else:
                urgent_variables.append('RGM')
        else:
            if AL <= -1.542:
                urgent_variables.append('AL')

    if GR > 0.146 and 'GR' not in urgent_variables:
        urgent_variables.append('GR')

    if urgent_variables:
        for var in urgent_variables:
            st.warning(f"⚠ Variabel {var} termasuk kategori urgent.")
            st.info(urgent_messages[var])
    else:
        st.info("🎉 Tidak ada variabel urgent untuk provinsi ini.")

# -------------------------------
# Fungsi Halaman Prediksi Centroid
# -------------------------------
def centroid_page():
    st.title("📍 Prediksi dengan Distance to Centroid")
    features = ["AL", "IBO", "RGM", "KG", "APS", "K", "GR"]

    urgent_messages = {
       'AL': "⚡ Pemerintah harus mempercepat pembangunan infrastruktur listrik "
        "terutama di daerah terpencil, dengan memanfaatkan energi terbarukan (PLTS, mikrohidro), "
        "serta memberikan subsidi jaringan listrik perlu diarahkan agar keluarga miskin tetap mampu "
        "mengakses listrik yang stabil.",
        'IBO': "🌐 Internet untuk Pembelajaran Online Lemah: Perluasan jaringan internet berbasis BTS dan fiber optic "
        "harus diprioritaskan, terutama di sekolah pedesaan serta menghadirkan paket data edukasi murah bagi siswa dan guru.",
        'RGM': "👩‍🏫 Rasio Murid dan Guru SMA Tidak Seimbang: Rekrutmen dan distribusi guru perlu diperbaiki agar pemerataan lebih "
        "terjamin. Daerah dengan kekurangan guru bisa diberi program insentif, seperti tunjangan khusus atau kontrak ikatan dinas.",
        'KG': "📚 Kualitas Guru Rendah: Pemerintah harus meningkatkan kualitas melalui pelatihan berkelanjutan "
        "(continuous professional development) berbasis teknologi. Sistem sertifikasi guru juga harus lebih menekankan "
        "pada kompetensi pedagogik dan digital.",
        'APS': "🎓 Angka Partisipasi Sekolah (APS) SMA Rendah: Pemerintah dapat memberikan "
        "beasiswa afirmatif untuk siswa miskin, memperkuat program KIP Kuliah/KIP Sekolah, "
        "serta membangun lebih banyak SMA/SMK di daerah minim sekolah. Kampanye kesadaran pentingnya pendidikan juga perlu ditingkatkan.",
        'K': "💸 Angka Kemiskinan Tinggi: Program perlindungan sosial (PKH, BLT, sembako) harus disinergikan "
        "dengan program pemberdayaan ekonomi, seperti pelatihan kerja, akses kredit UMKM, dan padat karya. "
        "Pendidikan vokasi bisa diarahkan agar sesuai dengan kebutuhan pasar kerja lokal.",
        'GR': "⚖ Gini Rasio Tinggi (ketimpangan lebar): Kebijakan redistribusi harus diperkuat,"
        " misalnya melalui pajak progresif, subsidi tepat sasaran, "
        "serta pemerataan pembangunan antarwilayah. Di sisi pendidikan, harus dipastikan semua kalangan (miskin maupun kaya) "
        "mendapat akses yang setara terhadap layanan sekolah berkualitas."
    }

    # Training ulang jika model belum ada
    if not (os.path.exists("scaler.pkl") and os.path.exists("kmeans.pkl")):
        try:
            df = pd.read_excel("Dataset SIC 1.xlsx")
        except FileNotFoundError:
            st.error("❌ File 'Dataset SIC 1.xlsx' tidak ditemukan.")
            st.stop()

        X = df[features]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(X_scaled)

        joblib.dump(scaler, "scaler.pkl")
        joblib.dump(kmeans, "kmeans.pkl")
        st.info("📦 Model baru ditraining & disimpan.")

    # Load model
    scaler = joblib.load("scaler.pkl")
    kmeans = joblib.load("kmeans.pkl")

    inputs = {}
    st.subheader("Masukkan Data Provinsi Baru")
    for f in features:
        inputs[f] = st.number_input(f"Nilai {f}", value=0.0)

    if st.button("Prediksi Cluster & Kebijakan"):
        x_new = np.array([list(inputs.values())]).astype(float)
        x_scaled = scaler.transform(x_new)

        cluster_pred = kmeans.predict(x_scaled)[0]
        centroid = kmeans.cluster_centers_[cluster_pred]

        diffs = np.abs(x_scaled - centroid)[0]
        contrib = pd.DataFrame({
            "Feature": features,
            "Selisih": diffs
        }).sort_values("Selisih", ascending=False)

        top3 = contrib.head(3)

        st.success(f"✅ Data diprediksi masuk *Cluster {cluster_pred}*")
        st.subheader("Top 3 Rekomendasi Kebijakan")
        st.table(top3)

        # 🔥 Tambahkan penjelasan kebijakan
        st.markdown("### 📌 Penjelasan Rekomendasi Kebijakan")
        for var in top3["Feature"]:
            if var in urgent_messages:
                st.info(f"{var}: {urgent_messages[var]}")

# -------------------------------
# Navigasi Sidebar
# -------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"

st.sidebar.title("🔎 Navigasi")
if st.sidebar.button("Beranda"):
    st.session_state.page = "home"
if st.sidebar.button("Analisis (Decision Tree 2024)"):
    st.session_state.page = "analysis"
if st.sidebar.button("Prediksi Centroid"):
    st.session_state.page = "centroid"

if st.session_state.page == "home":
    home_page()
elif st.session_state.page == "analysis":
    analysis_page()
elif st.session_state.page == "centroid":
    centroid_page()