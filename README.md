# California Housing Price Prediction

Aplikasi **California Housing Price Prediction** adalah aplikasi
berbasis web menggunakan Streamlit dan Machine Learning untuk
memperkirakan nilai median rumah berdasarkan karakteristik suatu wilayah
di California.

> **Catatan:** Hasil prediksi merupakan perkiraan nilai median rumah
> pada suatu wilayah, bukan penilaian harga pasti untuk satu rumah
> tertentu.

## 1. Tujuan Aplikasi

Aplikasi membantu pengguna memperkirakan nilai median rumah berdasarkan
lokasi geografis, usia rumah, jumlah kamar, jumlah penduduk, jumlah
rumah tangga, pendapatan median, dan kedekatan wilayah dengan laut.

## 2. Dataset

Dataset yang digunakan adalah **California Housing Dataset**.

  -----------------------------------------------------------------------
  Nama fitur                          Keterangan
  ----------------------------------- -----------------------------------
  `longitude`                         Garis bujur lokasi

  `latitude`                          Garis lintang lokasi

  `housing_median_age`                Usia median rumah dalam tahun

  `total_rooms`                       Total jumlah kamar dalam wilayah

  `total_bedrooms`                    Total jumlah kamar tidur dalam
                                      wilayah

  `population`                        Jumlah penduduk dalam wilayah

  `households`                        Jumlah rumah tangga dalam wilayah

  `median_income`                     Pendapatan median rumah tangga
                                      dalam wilayah

  `ocean_proximity`                   Kategori kedekatan wilayah dengan
                                      laut atau teluk
  -----------------------------------------------------------------------

Target prediksi adalah `median_house_value`, yaitu nilai median rumah
dalam wilayah pengamatan.

### Kategori Kedekatan dengan Laut

  Kategori       Arti
  -------------- -------------------------------------
  `<1H OCEAN`    Kurang dari satu jam menuju samudra
  `INLAND`       Wilayah daratan
  `ISLAND`       Wilayah pulau
  `NEAR BAY`     Dekat teluk
  `NEAR OCEAN`   Dekat samudra

## 3. Algoritma dan Evaluasi

Aplikasi menggunakan model Machine Learning yang telah dilatih
sebelumnya. Model yang digunakan mengikuti model terbaik berdasarkan
proses pelatihan dan evaluasi pada notebook.

Metrik evaluasi yang dapat ditampilkan: - **MAE:** rata-rata besar
kesalahan prediksi secara absolut. - **MSE:** rata-rata kuadrat
kesalahan prediksi. - **RMSE:** akar dari rata-rata kuadrat kesalahan
prediksi. - **R²:** ukuran kemampuan model menjelaskan variasi target.

Nilai metrik bergantung pada file hasil evaluasi yang tersedia.

## 4. Struktur Folder

Simpan file aplikasi dan file pendukung dalam satu folder. Contoh:

``` text
california_housing_project/
├── app.py
├── modelprak10.joblib
├── model_metadata.json
├── model_evaluation.csv
├── cross_validation_results.csv
├── feature_importance.csv
├── requirements.txt
└── README.md
```

Sesuaikan nama file pada `app.py` jika nama model atau file pendukung
berbeda. Nama model yang dipanggil aplikasi harus sama persis dengan
nama file model.

## 5. Persyaratan

-   Python 3.11 atau versi yang sesuai dengan lingkungan saat model
    disimpan.
-   Streamlit
-   pandas
-   numpy
-   scikit-learn
-   joblib

**Penting:** Gunakan versi `scikit-learn` yang sama dengan versi saat
model dilatih dan disimpan. Perbedaan versi dapat menyebabkan file
`.joblib` gagal dimuat, termasuk error pada komponen internal
`sklearn.compose._column_transformer`.

Periksa versi scikit-learn:

``` bash
python -c "import sklearn; print(sklearn.__version__)"
```

Jika perlu, pasang versi yang sama dengan lingkungan pelatihan. Ganti
`X.Y.Z` dengan versi yang benar:

``` bash
python -m pip install scikit-learn==X.Y.Z
```

## 6. Instalasi dan Menjalankan Aplikasi

### Langkah 1: Buka folder proyek

Buka terminal pada folder yang berisi `app.py`.

### Langkah 2: Buat lingkungan virtual (opsional)

Pada Windows:

``` bash
python -m venv venv
venv\Scripts\activate
```

### Langkah 3: Instal library

``` bash
python -m pip install -r requirements.txt
```

### Langkah 4: Jalankan aplikasi

``` bash
streamlit run app.py
```

Aplikasi akan terbuka melalui browser. Jika tidak terbuka otomatis, buka
alamat lokal yang ditampilkan terminal, biasanya
`http://localhost:8501`.

## 7. Cara Menggunakan

1.  Buka aplikasi melalui browser.
2.  Pilih halaman **Prediksi Harga Rumah** pada menu sidebar.
3.  Masukkan informasi wilayah pada setiap kolom.
4.  Pilih kategori kedekatan lokasi dengan laut.
5.  Tekan tombol prediksi.
6.  Baca hasil perkiraan nilai median rumah.
7.  Buka halaman evaluasi model untuk melihat metrik atau visualisasi
    jika file pendukung tersedia.

Masukkan nilai sesuai satuan dan rentang yang diminta aplikasi. Data
harus mengikuti fitur dan format yang digunakan saat model dilatih.

## 8. Penanganan Masalah

### Model gagal dimuat

Periksa hal berikut: - File `modelprak10.joblib` berada di folder yang
sama dengan `app.py`, atau lokasi file pada kode sudah benar. - Nama
file pada kode sama persis dengan nama file model. - Versi scikit-learn
sesuai dengan versi saat model dibuat. - Library yang diperlukan sudah
terpasang.

### Prediksi gagal dijalankan

-   Pastikan semua kolom masukan berisi nilai yang valid.
-   Pastikan nama dan format fitur sesuai dengan fitur saat pelatihan.
-   Pastikan model berhasil dimuat sebelum melakukan prediksi.

### Informasi evaluasi tidak muncul

Pastikan file `model_metadata.json`, `model_evaluation.csv`,
`cross_validation_results.csv`, dan `feature_importance.csv` tersedia
jika aplikasi menggunakannya. Periksa nama dan struktur kolom file agar
sesuai dengan kode aplikasi.

## 9. Batasan Aplikasi

-   Dataset menggambarkan wilayah California, bukan kondisi pasar
    perumahan di Indonesia.
-   Prediksi merupakan estimasi nilai median rumah pada wilayah
    pengamatan, bukan harga transaksi aktual atau penilaian individual
    sebuah rumah.
-   Kualitas prediksi bergantung pada kualitas dataset, proses
    pelatihan, dan kesesuaian data masukan.
-   Nilai target `median_house_value` pada dataset memiliki batas atas
    sebesar 500.001. Prediksi untuk wilayah dengan nilai rumah sangat
    tinggi perlu ditafsirkan secara hati-hati.

## 10. Teknologi

-   **Python** --- bahasa pemrograman.
-   **Pandas dan NumPy** --- pengolahan data.
-   **Scikit-learn** --- pemodelan dan evaluasi Machine Learning.
-   **Joblib** --- penyimpanan dan pemuatan model.
-   **Streamlit** --- pembuatan antarmuka aplikasi web.

------------------------------------------------------------------------

**Proyek:** California Housing Price Prediction\
**Jenis aplikasi:** Aplikasi prediksi berbasis Machine Learning\
**Antarmuka:** Streamlit
