import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# 1. KONFIGURASI APLIKASI
st.set_page_config(
    page_title="California Housing Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Nama file
MODEL_PATH = "modelprak10.joblib"
METADATA_PATH = "model_metadata.json"
EVALUATION_PATH = "model_evaluation.csv"
CV_PATH = "cross_validation_results.csv"
IMPORTANCE_PATH = "feature_importance.csv"

# 2. CSS / TAMPILAN
st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
}

.metric-card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.prediction-result {
    background-color: #e8f5e9;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
}

.small-text {
    color: #64748b;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# 3. LOAD MODEL DENGAN CACHING
@st.cache_resource(show_spinner="Memuat model Machine Learning...")
def load_model(model_path):

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"File model tidak ditemukan: {model_path}"
        )

    model = joblib.load(model_path)

    return model

# 4. LOAD METADATA
@st.cache_data
def load_metadata(path):

    if not os.path.exists(path):
        return {}

    with open(path, "r") as file:
        return json.load(file)

# 5. LOAD HASIL EVALUASI
@st.cache_data
def load_evaluation(path):

    if not os.path.exists(path):
        return pd.DataFrame()

    return pd.read_csv(path)

@st.cache_data
def load_importance(path):

    if not os.path.exists(path):
        return pd.DataFrame()

    return pd.read_csv(path)

# 6. SIDEBAR NAVIGATION
st.sidebar.title("🏠 California Housing")

st.sidebar.caption(
    "House Price Prediction System"
)

st.sidebar.divider()

menu = st.sidebar.radio(
    "NAVIGASI MENU",
    [
        "Dashboard",
        "Prediksi Harga Rumah",
        "Evaluasi Model",
        "Tentang Sistem"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Aplikasi ini menggunakan Machine Learning "
    "untuk memperkirakan median harga rumah "
    "berdasarkan karakteristik perumahan."
)

st.sidebar.caption(
    "California Housing Prediction System"
)

# 7. MEMUAT MODEL DAN DATA PENDUKUNG
model = None
metadata = {}
evaluation_df = pd.DataFrame()
importance_df = pd.DataFrame()
cv_df = pd.DataFrame()

model_error = None

try:

    model = load_model(MODEL_PATH)

except FileNotFoundError as e:

    model_error = str(e)

except Exception as e:

    model_error = (
        "Gagal memuat model. Periksa file model "
        "dan kompatibilitas library. Detail: " + str(e)
    )

metadata = load_metadata(METADATA_PATH)

evaluation_df = load_evaluation(EVALUATION_PATH)

importance_df = load_importance(IMPORTANCE_PATH)

cv_df = load_evaluation(CV_PATH)

# 8. INFORMASI MODEL
model_name = metadata.get(
    "model_name",
    "Belum tersedia"
)

evaluation = metadata.get(
    "evaluation",
    {}
)

test_mae = evaluation.get("Test_MAE")
test_rmse = evaluation.get("Test_RMSE")
test_r2 = evaluation.get("Test_R2")

# 9. HALAMAN DASHBOARD
if menu == "Dashboard":

    st.title("🏠 California Housing Price Prediction")

    st.write(
        "Sistem prediksi median harga rumah di California "
        "menggunakan algoritma Machine Learning."
    )

    st.divider()

    st.subheader("Ringkasan Sistem")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Jenis Machine Learning",
            "Supervised Learning"
        )

    with col2:
        st.metric(
            "Jenis Permasalahan",
            "Regression"
        )

    with col3:
        st.metric(
            "Model Terbaik",
            model_name
        )

    st.divider()

    st.subheader("Performa Model")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "MAE",
            f"${test_mae:,.2f}"
            if test_mae is not None else "N/A"
        )

    with c2:

        st.metric(
            "RMSE",
            f"${test_rmse:,.2f}"
            if test_rmse is not None else "N/A"
        )

    with c3:

        st.metric(
            "R² Score",
            f"{test_r2:.4f}"
            if test_r2 is not None else "N/A"
        )

    st.divider()

    st.subheader("Informasi Dataset")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        **Dataset:** California Housing Dataset

        **Jumlah data:** 20.640 baris

        **Jumlah atribut:** 10 kolom

        **Target:** median_house_value

        **Satuan target:** US Dollar (USD)
        """)

    with col2:

        st.markdown("""
        **Algoritma:** {}

        **Pendekatan:** Supervised Learning

        **Metode:** Regression

        **Evaluasi:** MAE, MSE, RMSE, dan R²
        """.format(model_name))

    st.divider()

    st.subheader("Perbandingan Algoritma")

    if not evaluation_df.empty:

        chart_data = evaluation_df.set_index("Model")[
            ["RMSE"]
        ]

        st.bar_chart(chart_data)

    else:

        st.info(
            "File model_evaluation.csv belum tersedia."
        )

    st.caption(
        "Catatan: Hasil prediksi merupakan estimasi "
        "median nilai rumah pada wilayah berdasarkan "
        "dataset, bukan penilaian resmi properti."
    )



# 10. HALAMAN PREDIKSI HARGA RUMAH


elif menu == "Prediksi Harga Rumah":

    st.title("🔍 Prediksi Harga Rumah")

    st.write(
        "Masukkan karakteristik wilayah perumahan "
        "untuk memperoleh estimasi median harga rumah."
    )

    st.divider()

    if model is None:

        st.error(
            "Model belum dapat digunakan. " + str(model_error)
        )

        st.info(
            "Pastikan file modelprak10.joblib berada "
            "dalam folder yang sama dengan app.py."
        )

    else:

        st.subheader("Input Karakteristik Perumahan")

        with st.form("prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                longitude = st.number_input(
                    "(Garis Bujur) Longitude",
                    min_value=-125.0,
                    max_value=-114.0,
                    value=-122.23,
                    step=0.01,
                    format="%.2f",
                    help="Garis bujur lokasi perumahan."
                )

                latitude = st.number_input(
                    "(Garis Lintang) Latitude",
                    min_value=32.0,
                    max_value=42.0,
                    value=37.88,
                    step=0.01,
                    format="%.2f",
                    help="Garis lintang lokasi perumahan."
                )

                housing_median_age = st.number_input(
                    "Usia Rumah (Tahun)",
                    min_value=1,
                    max_value=52,
                    value=20,
                    step=1
                )

                total_rooms = st.number_input(
                    "Total Ruangan",
                    min_value=1,
                    max_value=100000,
                    value=10,
                    step=1
                )

                total_bedrooms = st.number_input(
                    "Total Kamar Tidur",
                    min_value=1,
                    max_value=100000,
                    value=5,
                    step=1
                )

            with col2:

                population = st.number_input(
                    "Jumlah Penduduk",
                    min_value=1,
                    max_value=100000,
                    value=800,
                    step=1
                )

                households = st.number_input(
                    "Jumlah Rumah Tangga",
                    min_value=1,
                    max_value=100000,
                    value=250,
                    step=1
                )

                median_income = st.number_input(
                    "Pendapatan median (USD)",
                    min_value=0.1,
                    max_value=20.0,
                    value=4.0,
                    step=0.1,
                    format="%.2f",
                    help="Median pendapatan wilayah dalam satuan puluhan ribu USD."
                )

                ocean_proximity = st.selectbox(
                    "Kedekatan Lokasi dengan Laut",
                    [
                        "<1H OCEAN",
                        "INLAND",
                        "ISLAND",
                        "NEAR BAY",
                        "NEAR OCEAN"
                    ],
                    format_func=lambda x: {
                        "<1H OCEAN": "Kurang dari 1 jam menuju laut",
                        "INLAND": "Wilayah daratan (jauh dari pesisir)",
                        "ISLAND": "Wilayah pulau",
                        "NEAR BAY": "Dekat teluk",
                        "NEAR OCEAN": "Dekat samudra"
                    }[x]
                )

            st.divider()

            submitted = st.form_submit_button(
                "🔍 Prediksi Harga Rumah",
                width="stretch"
            )

        # VALIDASI DAN PROSES PREDIKSI
        if submitted:

            errors = []

            # Validasi jumlah kamar
            if total_bedrooms > total_rooms:

                errors.append(
                    "Total Kamar tidak boleh lebih "
                    "besar dari Total Ruangan."
                )

            # Validasi jumlah penduduk
            if population < households:

                errors.append(
                    "Jumlah Penduduk sebaiknya tidak lebih "
                    "kecil dari jumlah rumah tangga."
                )

            # Validasi angka
            numeric_values = [
                longitude,
                latitude,
                housing_median_age,
                total_rooms,
                total_bedrooms,
                population,
                households,
                median_income
            ]

            if not np.all(
                np.isfinite(numeric_values)
            ):

                errors.append(
                    "Semua input harus berupa angka yang valid."
                )

            # Menampilkan kesalahan validasi
            if errors:

                for error in errors:

                    st.error(error)

            else:

                # Membentuk input sesuai fitur training
                input_data = pd.DataFrame([{

                    "longitude": longitude,

                    "latitude": latitude,

                    "housing_median_age": housing_median_age,

                    "total_rooms": total_rooms,

                    "total_bedrooms": total_bedrooms,

                    "population": population,

                    "households": households,

                    "median_income": median_income,

                    "ocean_proximity": ocean_proximity

                }])

                try:

                    # Melakukan prediksi
                    prediction = model.predict(
                        input_data
                    )

                    predicted_price = float(
                        prediction[0]
                    )

                    if not np.isfinite(predicted_price):

                        raise ValueError(
                            "Model menghasilkan nilai prediksi "
                            "yang tidak valid."
                        )

                    # Menampilkan hasil
                    st.divider()

                    st.subheader(
                        "Hasil Prediksi Harga Rumah"
                    )

                    st.markdown(
                        f"""
                        <div class="prediction-result">

                        <p style="color:#166534;
                        font-size:18px;">
                        Estimasi Median Harga Rumah
                        </p>

                        <h1 style="color:#15803d;
                        font-size:38px;">
                        ${predicted_price:,.2f}
                        </h1>

                        <p style="color:#166534;">
                        Hasil prediksi menggunakan {model_name}
                        </p>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.success(
                        "Prediksi berhasil dilakukan!"
                    )

                    # Detail input
                    with st.expander(
                        "Lihat detail data input"
                    ):

                        st.dataframe(
                            input_data,
                            width="stretch"
                        )

                    st.caption(
                        "Hasil merupakan estimasi median "
                        "harga berdasarkan pola dataset "
                        "California Housing. Bukan appraisal "
                        "atau harga pasar terkini."
                    )

                except Exception as e:

                    st.error(
                        "Terjadi kegagalan saat melakukan prediksi."
                    )

                    st.exception(e)

# 11. HALAMAN EVALUASI MODEL
elif menu == "Evaluasi Model":

    st.title("📊 Evaluasi Model Machine Learning")

    st.write(
        "Halaman ini menampilkan hasil perbandingan "
        "algoritma dan performa model."
    )

    st.divider()

    st.subheader("Metrik Evaluasi Model")

    if test_mae is not None and test_rmse is not None:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "MAE",
            f"${test_mae:,.2f}"
        )

        c2.metric(
            "RMSE",
            f"${test_rmse:,.2f}"
        )

        c3.metric(
            "R²",
            f"{test_r2:.4f}"
            if test_r2 is not None else "N/A"
        )

    else:

        st.warning(
            "Metadata evaluasi belum tersedia."
        )

    st.divider()

    st.subheader("Perbandingan Empat Algoritma")

    if not evaluation_df.empty:

        st.dataframe(
            evaluation_df.style.format({
                "MAE": "${:,.2f}",
                "MSE": "{:,.2f}",
                "RMSE": "${:,.2f}",
                "R2": "{:.4f}"
            }),
            width="stretch"
        )

        # Visualisasi RMSE
        st.markdown("#### Perbandingan RMSE")

        if "RMSE" in evaluation_df.columns:

            rmse_chart = evaluation_df.set_index(
                "Model"
            )[["RMSE"]]

            st.bar_chart(rmse_chart)

        # Visualisasi R2
        st.markdown("#### Perbandingan R²")

        if "R2" in evaluation_df.columns:

            r2_chart = evaluation_df.set_index(
                "Model"
            )[["R2"]]

            st.bar_chart(r2_chart)

    else:

        st.warning(
            "File model_evaluation.csv belum ditemukan."
        )

    st.divider()

    st.subheader("Cross Validation")

    if not cv_df.empty:

        st.dataframe(
            cv_df,
            width="stretch"
        )

    else:

        st.info(
            "Data Cross Validation belum tersedia."
        )

    st.divider()

    st.subheader("Feature Importance")

    if not importance_df.empty:

        st.write(
            "Kontribusi masing-masing fitur terhadap "
            "kemampuan prediksi model."
        )

        if "Feature" in importance_df.columns:

            importance_chart = importance_df.set_index(
                "Feature"
            )[["Importance"]]

            st.bar_chart(
                importance_chart
            )

        st.dataframe(
            importance_df,
            width="stretch"
        )

    else:

        st.info(
            "File feature_importance.csv belum tersedia."
        )

# 12. HALAMAN TENTANG SISTEM
elif menu == "Tentang Sistem":

    st.title("ℹ️ Tentang Sistem")
    st.write(
        "Informasi mengenai tujuan pembangunan "
        "California Housing Price Prediction System."
    )

    st.divider()

    st.subheader("1. Business Problem")

    st.write(
        """
        Penentuan harga rumah merupakan salah satu
        permasalahan dalam industri properti. Harga rumah
        dapat dipengaruhi oleh lokasi geografis, jumlah
        kamar, usia rumah, pendapatan masyarakat, dan
        kedekatan dengan laut.

        Sistem ini dibangun untuk membantu menghasilkan
        estimasi median harga rumah berdasarkan
        karakteristik wilayah perumahan menggunakan
        Machine Learning.
        """
    )

    st.divider()

    st.subheader("2. Data Problem")

    st.write(
        """
        Dataset memiliki beberapa tantangan dalam
        pengolahan data, antara lain:

        - Missing value pada total_bedrooms.
        - Variabel kategorikal ocean_proximity.
        - Perbedaan skala antarvariabel numerik.
        - Distribusi target yang memiliki batas maksimum
          sebesar 500.001 USD.

        Permasalahan tersebut ditangani melalui
        preprocessing dan analisis eksploratif.
        """
    )

    st.divider()

    st.subheader("3. Informasi Dataset")

    st.write(
        """
        Dataset: California Housing Dataset

        Jumlah data: 20.640 baris

        Jumlah atribut: 10 kolom

        Fitur prediktor: 9 atribut

        Target: median_house_value
        """
    )

    st.divider()

    st.subheader("4. Algoritma Machine Learning")

    st.write(
        """
        Sistem menggunakan pendekatan Supervised Learning
        dengan jenis permasalahan Regression.

        Algoritma yang dibandingkan:

        1. Linear Regression
        2. Decision Tree Regressor
        3. Random Forest Regressor
        4. Gradient Boosting Regressor

        Model terbaik ditentukan berdasarkan hasil
        Cross Validation dan pengujian pada data testing.
        """
    )

    st.divider()

    st.subheader("5. Metrik Evaluasi")

    st.write(
        """
        MAE  : Mengukur rata-rata kesalahan absolut.

        MSE  : Mengukur rata-rata kesalahan kuadrat.

        RMSE : Mengukur akar rata-rata kesalahan kuadrat.

        R²   : Mengukur proporsi variasi target yang
               dapat dijelaskan oleh model.
        """
    )

    st.divider()

    st.subheader("6. Tujuan Sistem")

    st.success(
        "Membangun sistem yang dapat membantu pengguna "
        "memperkirakan median harga rumah berdasarkan "
        "karakteristik perumahan secara berbasis data."
    )

# 13. FOOTER
st.sidebar.divider()

st.sidebar.caption(
    "California Housing Price Prediction"
)

st.sidebar.caption(
    "Machine Learning Project"
)
