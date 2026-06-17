## H. METODOLOGI PENELITIAN / DESAIN SISTEM

### a. Objek penelitian

Objek penelitian adalah prediksi satu langkah ke depan (`1-step ahead`) untuk candlestick `EUR/USD` dalam format `OHLC`. Penelitian dirancang untuk dua timeframe, yaitu `4H` dan `1D`, tetapi capaian implementasi yang sudah komparatif penuh saat ini berfokus pada timeframe `4H`.

### b. Data dan sumber data

Data historis berasal dari file `EURUSD_H4_25Oct17.csv` dan `EURUSD_D1_25Oct17.csv` yang tersedia di repo. Kedua file menggunakan delimiter tab dan memiliki rentang tanggal yang sama, yaitu 2 Januari 2018 sampai 16 Oktober 2025.

Tabel 1. Ringkasan dataset utama

| Dataset | Timeframe | Jumlah baris | Rentang tanggal | Duplikasi timestamp | Missing value |
|---|---|---:|---|---:|---:|
| `EURUSD_H4_25Oct17.csv` | 4H | 12128 | 2018-01-02 s.d. 2025-10-16 | 0 | 0 |
| `EURUSD_D1_25Oct17.csv` | 1D | 2023 | 2018-01-02 s.d. 2025-10-16 | 0 | 0 |

### c. Tahapan penelitian / alur sistem

Alur penelitian yang dijalankan di repo dapat diringkas sebagai berikut:

1. membaca data mentah `EUR/USD` dan memeriksa integritas timestamp serta konsistensi OHLC;
2. melakukan `EDA` untuk melihat distribusi, korelasi, dan karakter dasar data;
3. menjalankan uji stasioneritas sebagai dasar justifikasi preprocessing dan baseline statistik;
4. membangun baseline `ARIMA` untuk empat komponen OHLC secara terpisah;
5. membangun pipeline `FLF-LSTM` dan `FLF-BiLSTM` untuk prediksi OHLC simultan;
6. menjalankan tuning hyperparameter bertahap pada kedua model FLF;
7. mengevaluasi model dengan skenario `walk-forward fixed 72 bulan train / 1 bulan test` pada fold 17-21;
8. merangkum hasil ke dalam report komparatif, analisis konvergensi, dan dokumen progres tesis.

### d. Metode / algoritma / instrumen

Instrumen komputasi utama penelitian ini adalah `Python`, dengan `TensorFlow/Keras` untuk model deep learning, `statsmodels` untuk baseline statistik, serta `pandas` dan `numpy` untuk pengolahan data. Implementasi penting dalam repo meliputi:

- `data_prep_eurusd.py` untuk persiapan data;
- `FLF_BILSTM/eurusd_pipeline_runner.py` dan `FLF_BILSTM/rolling_fixed_runner.py` untuk `FLF-BiLSTM`;
- `FLF_LSTM/eurusd_lstm_pipeline_runner.py` untuk `FLF-LSTM`;
- `Arima/arima_ohlc_experiment.py` dan `Arima/arima_rolling_runner.py` untuk `ARIMA`.

Pada model FLF, input dibentuk dengan mekanisme `sliding window` sehingga setiap sampel memuat sejumlah candle historis dan targetnya adalah candle berikutnya. Normalisasi dilakukan berdasarkan statistik data latih saja agar tidak terjadi `data leakage`.

Tabel 2. Ringkasan metode yang dibandingkan

| Model | Jenis | Input | Output | Catatan utama |
|---|---|---|---|---|
| `ARIMA` | Statistik univariat | Satu seri harga per model | Satu komponen OHLC | 4 model terpisah untuk O, H, L, C |
| `FLF-LSTM` | Deep learning | Urutan candle OHLC | 4 komponen OHLC | Loss memakai `FLF` |
| `FLF-BiLSTM` | Deep learning | Urutan candle OHLC | 4 komponen OHLC | Loss memakai `FLF`, parameter lebih besar |

Tabel 3. Ruang tuning hyperparameter `FLF-BiLSTM`

| Stage | Fokus | Grid |
|---|---|---|
| 1 | `window` | 12, 16, 20 |
| 2 | `units` | 128, 200, 256 |
| 3 | `activation` + `learning rate` | `(tanh,1e-4)`, `(tanh,3e-4)`, `(relu,3e-4)`, `(relu,5e-4)`, `(relu,7e-4)` |
| 4 | `lambda` + `sigma` | `(0.8,0.15)`, `(0.9,0.1)`, `(1.0,0.05)` |
| 5 | `batch` | 64, 128 |
| 6 | `epochs` | 30, 39, 50 |

Tabel 4. Ruang tuning hyperparameter `FLF-LSTM`

| Stage | Fokus | Grid |
|---|---|---|
| 1 | `window` | 10, 12, 14 |
| 2 | `units` | 224, 256 |
| 3 | `learning rate` | `5e-4`, `7e-4`, `9e-4` |
| 4 | `lambda` + `sigma` | `(0.8,0.15)`, `(0.9,0.1)`, `(0.8,0.1)` |
| 5 | `batch` | 96, 128 |
| 6 | `epochs` | 40, 50, 60 |

### e. Analisis / evaluasi

`EDA` pada dataset `4H` menunjukkan korelasi antar komponen OHLC yang sangat tinggi, tidak ada missing value, tidak ada duplikasi timestamp, dan terdapat `412` irregular time gaps yang berkaitan dengan akhir pekan atau hari libur pasar. Hasil serupa juga muncul pada dataset `1D`, sehingga kualitas data dapat dinilai baik untuk kebutuhan forecasting.

Tabel 5. Ringkasan hasil uji stasioneritas

| Timeframe | Level harga OHLC | Log return close | Implikasi |
|---|---|---|---|
| 4H | Non-stationary (`ADF p-value` sekitar 0.20-0.31; `KPSS p-value` 0.01) | Stationary (`ADF p-value` 0.0000; `KPSS p-value` 0.1000) | `ARIMA` memerlukan representasi stasioner, sedangkan model FLF tetap memakai level harga dengan normalisasi |
| 1D | Non-stationary (`ADF p-value` sekitar 0.20-0.21; `KPSS p-value` 0.01) | Stationary (`ADF p-value` 0.0000; `KPSS p-value` 0.1000) | Timeframe `1D` siap dipakai sebagai perluasan eksperimen |

Skenario evaluasi utama penelitian adalah `walk-forward fixed 72 bulan train / 1 bulan test` pada lima fold terakhir, yaitu fold 17 sampai 21. Skenario ini dipilih karena sudah tersedia untuk `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`, sehingga perbandingan dapat dilakukan secara fair. Metrik yang dipakai meliputi:

1. `MAE` sebagai error absolut rata-rata;
2. `MAE(pips)` sebagai error utama yang lebih mudah dibaca dalam domain forex;
3. `corr^2 avg HLC` sebagai metrik pendukung untuk melihat tingkat kesesuaian pola antara prediksi dan aktual pada komponen `High`, `Low`, dan `Close`;
4. `directional accuracy` body candle sebagai metrik pendukung untuk membaca ketepatan arah bullish-bearish candle;
5. kurva `loss` dan `val_loss` untuk model FLF serta diagnostik residual untuk `ARIMA`.

Pada penelitian ini, `MAE(pips)` diposisikan sebagai metrik utama karena paling langsung merepresentasikan kualitas error numerik dalam satuan yang relevan untuk forex. Sementara itu, `corr^2 avg HLC` dan `directional accuracy` dipakai sebagai metrik pelengkap agar evaluasi tidak hanya menilai kedekatan angka prediksi, tetapi juga menilai kesesuaian pola harga dan ketepatan arah candle. Dengan demikian, model terbaik tidak ditentukan hanya dari satu sudut pandang, tetapi dari kombinasi akurasi numerik, kesesuaian pola, dan pembacaan arah yang proporsional.

::: pagebreak
