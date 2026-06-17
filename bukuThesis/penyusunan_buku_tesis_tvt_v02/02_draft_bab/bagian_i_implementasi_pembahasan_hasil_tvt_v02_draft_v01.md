# I. Implementasi dan Pembahasan Hasil

Bagian ini membahas implementasi, protokol pengujian, hasil evaluasi, dan pembahasan terhadap tiga pendekatan prediksi `Open`, `High`, `Low`, dan `Close` (OHLC) pada pasangan mata uang `EUR/USD`. Tiga pendekatan yang dievaluasi adalah `ARIMA` sebagai baseline statistik klasik, `FLF-LSTM`, dan `FLF-BiLSTM`. Evaluasi dilakukan pada dua timeframe, yaitu `H4` sebagai skenario utama dan `D1` sebagai validasi lintas-timeframe.

Seluruh angka utama pada bagian ini menggunakan hasil eksperimen `TVT v02 last3`. Dengan demikian, angka dari eksperimen lama `WF72 last5` tidak digunakan sebagai dasar klaim final. Eksperimen `TVT v02` memisahkan fold tuning dan fold evaluasi akhir secara kronologis. Fold `13-18` digunakan untuk tuning hyperparameter, sedangkan fold `19-21` digunakan sebagai evaluasi akhir setelah konfigurasi model dibekukan. Pemisahan ini penting agar hasil akhir tidak tercampur dengan fold yang sebelumnya sudah dipakai untuk memilih konfigurasi.

## I.1 Ruang Lingkup Implementasi dan Sumber Angka

Implementasi penelitian difokuskan pada prediksi satu langkah ke depan (`1-step ahead`) terhadap empat komponen harga `Open`, `High`, `Low`, dan `Close` pada pasangan `EUR/USD`. Pada tahap ini, input model dibatasi pada data `OHLC-only`. Artinya, eksperimen utama belum memasukkan indikator teknikal tambahan seperti `RSI`, `MACD`, `ATR`, volume, kalender ekonomi, maupun fitur eksternal lain. Pembatasan ini dilakukan agar kemampuan dasar masing-masing model dapat dinilai terlebih dahulu sebelum penelitian dilanjutkan ke tahap feature engineering.

Tiga model yang dibandingkan memiliki karakter yang berbeda. `ARIMA` digunakan sebagai baseline statistik klasik dan memprediksi setiap komponen OHLC secara terpisah. `FLF-LSTM` dan `FLF-BiLSTM` merupakan model deep learning berbasis `Forex Loss Function` yang memprediksi empat komponen OHLC secara simultan. Dengan perbedaan tersebut, bagian ini tidak hanya membandingkan nilai error akhir, tetapi juga membahas implikasi struktural dari cara setiap model menghasilkan prediksi candle.

Skenario `H4` ditempatkan sebagai jalur utama penelitian karena jumlah data uji per fold lebih besar dan merepresentasikan dinamika intraday. Skenario `D1` ditempatkan sebagai validasi lintas-timeframe untuk melihat apakah pola keunggulan model tetap bertahan pada data harian yang lebih kasar dan memiliki jumlah sampel lebih kecil.

Sumber angka utama yang digunakan pada bagian ini adalah artefak perbandingan `TVT v02` berikut:

| Timeframe | Artefak ringkasan utama |
| --- | --- |
| H4 | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv` |
| D1 | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv` |

## I.2 Lingkungan Implementasi dan Struktur Pipeline

Implementasi dilakukan menggunakan bahasa pemrograman Python. Jalur deep learning dibangun dengan `TensorFlow/Keras`, sedangkan baseline statistik `ARIMA` dibangun menggunakan pustaka `statsmodels`. Pengolahan data, agregasi metrik, dan pembuatan laporan dibantu oleh `pandas`, `numpy`, serta `plotly`.

Lingkungan komputasi yang digunakan mendukung eksekusi deep learning dengan GPU. Pada setup eksperimen, TensorFlow yang digunakan adalah versi `2.15.1`, dan GPU yang terdeteksi adalah `NVIDIA GeForce GTX 1660 SUPER`. Pipeline juga dilengkapi mekanisme detached run agar eksperimen panjang dapat berjalan di latar belakang dan tetap dapat diaudit melalui log.

Struktur implementasi utama diringkas pada Tabel I.1.

**Tabel I.1 Lingkungan dan struktur implementasi**

| Komponen | Keterangan |
| --- | --- |
| Bahasa | Python |
| Deep learning | TensorFlow/Keras |
| Baseline statistik | statsmodels ARIMA |
| Pengolahan data | pandas, numpy |
| Visualisasi/report | plotly, HTML report |
| Jalur FLF-LSTM | `FLF_LSTM/` |
| Jalur FLF-BiLSTM | `FLF_BILSTM/` |
| Jalur ARIMA | `Arima/` |
| Split final | `results/splits/tvt_v02/` |
| Comparison final | `comparison/tvt_v02/` |

Pipeline eksperimen juga memiliki beberapa artefak operasional. Script `scripts/status_tvt_v02.sh` digunakan untuk memantau status run, sedangkan `agentactivity.md` mencatat aktivitas eksekusi penting. Untuk jalur `D1`, run lengkap yang berjalan secara detached tercatat pada `logs/detached/tvt_d1_v02_e2e_full_20260425_083059.log` dan dirangkum dalam `results/d1_ohlc/tvt_v02/runbook_d1_tvt_v02_detached.md`.

## I.3 Dataset, Prapemrosesan, dan Desain Split TVT v02

Dataset yang digunakan adalah data candlestick `EUR/USD` pada timeframe `H4` dan `D1`. File sumber untuk `H4` adalah `EURUSD_H4_25Oct17.csv`, sedangkan file sumber untuk `D1` adalah `EURUSD_D1_25Oct17.csv`. Kedua dataset dinormalisasi ke struktur kolom `open`, `high`, `low`, dan `close`.

Setiap fold pada `TVT v02` dibangun secara kronologis dari tiga segmen berurutan, yaitu `train_core`, `validation`, dan `test`. Segmen `train_core` digunakan untuk melatih model, segmen `validation` digunakan untuk monitoring model deep learning dan proses tuning, sedangkan segmen `test` digunakan untuk evaluasi akhir pada fold tersebut. Dengan desain ini, urutan waktu tetap dijaga dan data uji tidak digunakan untuk memilih konfigurasi.

### I.3.1 Kebijakan Split TVT v02

Pada desain `TVT v02`, subset tuning dan subset evaluasi akhir dipisahkan secara tegas. Fold `13-18` digunakan sebagai subset tuning, sedangkan fold `19-21` digunakan sebagai subset evaluasi akhir. Tidak ada overlap antara dua subset tersebut.

**Tabel I.2 Kebijakan fold TVT v02**

| Komponen | Fold |
| --- | --- |
| Jendela recent window | 13, 14, 15, 16, 17, 18, 19, 20, 21 |
| Subset tuning | 13, 14, 15, 16, 17, 18 |
| Subset evaluasi akhir | 19, 20, 21 |
| Overlap tuning dan evaluasi | Tidak ada |

Kebijakan ini memperbaiki desain sebelumnya yang masih berisiko mencampurkan fold tuning dan evaluasi. Dengan memisahkan subset tersebut, performa pada fold evaluasi akhir dapat dibaca sebagai hasil yang lebih independen terhadap proses seleksi hyperparameter.

### I.3.2 Split Evaluation H4

Untuk timeframe `H4`, pola split yang digunakan adalah `71 bulan train_core`, `1 bulan validation`, dan `1 bulan test`. Ringkasan fold evaluasi akhir H4 ditunjukkan pada Tabel I.3.

**Tabel I.3 Split evaluation H4 TVT v02**

| Fold | Train Core | Validation | Test | Train Samples | Val Samples | Test Samples |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 s.d. 2025-05-30 | 2025-06-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 9211 | 132 | 138 |
| 20 | 2019-08-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 9205 | 138 | 126 |
| 21 | 2019-09-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 2025-09-02 s.d. 2025-10-01 | 9217 | 126 | 132 |

Jumlah sampel test H4 relatif lebih besar daripada D1. Oleh karena itu, hasil H4 menjadi dasar utama pemilihan model pada penelitian ini.

### I.3.3 Split Evaluation D1

Untuk timeframe `D1`, pola split yang digunakan adalah `69 bulan train_core`, `3 bulan validation`, dan `1 bulan test`. Validation dibuat lebih panjang dibanding H4 karena jumlah candle harian dalam satu bulan relatif sedikit. Ringkasan fold evaluasi akhir D1 ditunjukkan pada Tabel I.4.

**Tabel I.4 Split evaluation D1 TVT v02**

| Fold | Train Core | Validation | Test | Train Samples | Val Samples | Test Samples |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 s.d. 2025-04-01 | 2025-04-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 1493 | 65 | 23 |
| 20 | 2019-08-02 s.d. 2025-05-01 | 2025-05-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 1492 | 66 | 21 |
| 21 | 2019-09-02 s.d. 2025-05-30 | 2025-06-02 s.d. 2025-09-01 | 2025-09-02 s.d. 2025-10-01 | 1492 | 66 | 22 |

Jumlah sampel test D1 hanya sekitar 21 sampai 23 candle per fold. Karena itu, hasil D1 tetap penting sebagai validasi lintas-timeframe, tetapi interpretasinya harus lebih hati-hati dibanding H4.

## I.4 Implementasi Model

### I.4.1 Implementasi FLF-LSTM

`FLF-LSTM` dibangun sebagai model recurrent neural network yang menerima input berupa jendela historis OHLC dan menghasilkan empat output sekaligus, yaitu prediksi `Open`, `High`, `Low`, dan `Close`. Dengan desain ini, model mempelajari relasi antarkomponen candle secara simultan.

Arsitektur dasar `FLF-LSTM` terdiri atas `InputLayer`, satu layer `LSTM`, dan layer output `Dense(4)`. Fungsi loss yang digunakan adalah `Forex Loss Function`, yang memiliki parameter `lambda` dan `sigma`. Parameter `lambda` berperan mengatur bobot komponen loss, sedangkan `sigma` mengatur sensitivitas penalty. Pada bagian ini, `lambda` dan `sigma` dibahas sebagai bagian dari desain loss, bukan sebagai jaminan bahwa model otomatis menghasilkan candle yang sempurna secara arah.

Path implementasi utama `FLF-LSTM` adalah:

- `FLF_LSTM/lstm_flf_experiment_tvt_v01.py`
- `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/eurusd_lstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_runner_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_d1_runner_v02.py`

### I.4.2 Implementasi FLF-BiLSTM

`FLF-BiLSTM` menggunakan arsitektur `Bidirectional(LSTM(...))`. Secara input dan output, model ini sama dengan `FLF-LSTM`, yaitu menerima window OHLC dan menghasilkan prediksi empat komponen OHLC secara simultan. Perbedaannya terletak pada penggunaan representasi dua arah pada layer LSTM.

Penggunaan `BiLSTM` pada penelitian ini diposisikan sebagai pembanding arsitektural terhadap `LSTM`, bukan sebagai asumsi bahwa model dua arah pasti lebih unggul. Hasil eksperimen justru menunjukkan bahwa keunggulan arsitektur bersifat kontekstual terhadap timeframe: `FLF-LSTM` lebih kuat pada H4, sedangkan `FLF-BiLSTM` lebih kuat pada D1.

Path implementasi utama `FLF-BiLSTM` adalah:

- `FLF_BILSTM/bilstm_flf_experiment_tvt_v01.py`
- `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/eurusd_bilstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_d1_runner_v02.py`

### I.4.3 Implementasi ARIMA

`ARIMA` digunakan sebagai baseline statistik klasik. Karena `ARIMA` bersifat univariat, prediksi OHLC dilakukan dengan membangun model terpisah untuk setiap komponen harga. Dengan demikian, pada setiap fold terdapat empat model `ARIMA`, masing-masing untuk `Open`, `High`, `Low`, dan `Close`.

Pemilihan orde `ARIMA` dilakukan menggunakan grid search terbatas berbasis `AIC`. Ruang kandidat yang digunakan adalah `p = [0, 1, 2]`, `d = [0, 1]`, dan `q = [0, 1, 2]`. Pemilihan orde dilakukan pada data latih, sehingga data test tetap diposisikan sebagai data yang belum terlihat oleh model.

Keterbatasan utama desain ini adalah koherensi candle tidak dijamin otomatis. Karena setiap komponen OHLC diprediksi secara independen, sangat mungkin `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`, meskipun `pred_high` tidak lebih kecil daripada `pred_low`.

Path implementasi utama `ARIMA` adalah:

- `Arima/arima_tvt_runner_v02.py`
- `Arima/arima_ohlc_experiment.py`
- `Arima/generate_arima_html_report.py`

## I.5 Optimasi Hyperparameter

Optimasi hyperparameter untuk `FLF-LSTM` dan `FLF-BiLSTM` dilakukan dengan pendekatan grid search bertahap. Setiap stage menguji satu kelompok hyperparameter, lalu kandidat terbaik dibandingkan dengan konfigurasi terbaik global yang sudah ditemukan pada stage sebelumnya. Dengan mekanisme ini, konfigurasi akhir diambil dari `global incumbent`, bukan sekadar pemenang stage terakhir.

Tuning dilakukan pada fold `13-18`. Setelah konfigurasi final dibekukan, evaluasi akhir dilakukan pada fold `19-21`. Hasil tuning disimpan dalam file `stage*_summary.csv`, progres pemilihan konfigurasi disimpan dalam `best_progression.csv`, dan pembekuan konfigurasi final dicatat dalam `audit_finalize_report.md`.

**Tabel I.5 Konfigurasi final model FLF**

| Timeframe | Model | Window | Units | Activation | LR | Epochs | Lambda | Sigma | Batch | L2 Reg |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10 | 256 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 | 0.0 |
| H4 | FLF-BiLSTM | 12 | 256 | tanh | 0.0003 | 50 | 0.8 | 0.15 | 128 | 0.0 |
| D1 | FLF-LSTM | 4 | 128 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 | 0.00001 |
| D1 | FLF-BiLSTM | 4 | 256 | relu | 0.0007 | 50 | 1.0 | 0.05 | 32 | 0.0 |

**Tabel I.6 Ringkasan konfigurasi terpilih hasil tuning**

| Timeframe | Model | Final Selected | Mean MAE AVG Tuning |
| --- | --- | --- | ---: |
| H4 | FLF-LSTM | `lstm_tvt_s5_w10_h256_actrelu_lr0.0009_e60_lam0.8_sig0.1_b96` | 13.038886 |
| H4 | FLF-BiLSTM | `bilstm_tvt_s6_w12_h256_acttanh_lr0.0003_e50_lam0.8_sig0.15_b128` | 13.665059 |
| D1 | FLF-LSTM | `lstm_d1_s7_w4_h128_actrelu_lr0.0009_e60_lam0.8_sig0.1_b96` | 38.184672 |
| D1 | FLF-BiLSTM | `bilstm_d1_s7_w4_h256_actrelu_lr0.0007_e50_lam1_sig0.05_b32` | 30.685042 |

Hasil tuning menunjukkan bahwa konfigurasi terbaik tidak selalu berasal dari model yang paling kompleks. Pada H4, `FLF-LSTM` menjadi konfigurasi paling kuat pada evaluasi akhir meskipun `FLF-BiLSTM` memiliki struktur yang lebih besar. Sebaliknya, pada D1, `FLF-BiLSTM` menjadi konfigurasi paling kuat. Hal ini memperlihatkan bahwa manfaat arsitektur bergantung pada karakter timeframe.

## I.6 Protokol Evaluasi dan Metrik

Evaluasi dilakukan pada fold `19-21` setelah konfigurasi final dibekukan. Metrik utama yang digunakan adalah `MAE` dalam satuan pips. Metrik ini dipilih karena langsung mengukur besarnya deviasi prediksi terhadap nilai aktual pada konteks harga forex.

**Tabel I.7 Definisi metrik evaluasi**

| Metrik | Definisi | Fungsi interpretasi |
| --- | --- | --- |
| `MAE Open` | Rata-rata absolut error komponen Open | Membaca error per komponen |
| `MAE High` | Rata-rata absolut error komponen High | Membaca error range atas |
| `MAE Low` | Rata-rata absolut error komponen Low | Membaca error range bawah |
| `MAE Close` | Rata-rata absolut error komponen Close | Membaca error penutupan |
| `MAE AVG` | Rata-rata MAE Open, High, Low, Close | Metrik utama agregat |
| `MAE AVG HLC` | Rata-rata MAE High, Low, Close | Fokus pada range dan close |
| `R^2 AVG HLC` | Rata-rata koefisien determinasi High, Low, Close | Membaca kesesuaian pola dan daya jelaskan prediksi |
| `Directional Accuracy` | Kesesuaian tanda `close - open` | Metrik pendukung arah body |
| `MAE AVG / ATR12` | Rasio MAE AVG terhadap ATR12 | Membaca error relatif terhadap volatilitas |
| Candle coherence | Audit validitas hubungan OHLC prediksi | Penting untuk output candle |

`Directional Accuracy` tidak dijadikan dasar utama pemilihan model. Metrik ini hanya membaca apakah arah body candle prediksi sama dengan aktual. Pada penelitian ini, model lebih aman dibaca sebagai alat estimasi level dan range harga OHLC daripada sebagai generator sinyal bullish-bearish candle yang siap dipakai untuk trading.

## I.7 Hasil Pengujian H4 TVT v02

Hasil H4 menjadi jalur utama pembahasan karena jumlah sampel evaluasi lebih besar dan dinamika intraday lebih kaya dibanding D1. Pada evaluasi akhir, ketiga model dibandingkan pada fold `19-21`.

### I.7.1 Ringkasan Hasil H4

**Tabel I.8 Ringkasan hasil H4 TVT v02 last3**

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean R^2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.1898 | 13.8948 | 0.8760 | 50.25% | 21 | 396 |
| FLF-LSTM | 10.5792 | 12.6981 | 0.9044 | 50.00% | 21 | 396 |
| FLF-BiLSTM | 11.3987 | 13.3796 | 0.8894 | 52.21% | 21 | 396 |

Berdasarkan Tabel I.8, `FLF-LSTM` menjadi model terbaik pada H4 berdasarkan `Mean MAE AVG` dan `Mean R^2 AVG HLC`. Model ini menghasilkan `MAE AVG` sebesar `10.5792` pips, lebih rendah daripada `FLF-BiLSTM` sebesar `11.3987` pips dan `ARIMA` sebesar `14.1898` pips. Dari sisi daya jelaskan prediksi, `FLF-LSTM` juga menghasilkan `R^2 AVG HLC` tertinggi, yaitu `0.9044`.

`FLF-BiLSTM` unggul pada `Directional Accuracy` dengan nilai `52.21%`. Namun, karena DA hanya mengukur arah body candle dan tidak mengukur besarnya deviasi harga, keunggulan ini tidak cukup untuk menjadikan `FLF-BiLSTM` sebagai model utama H4. `ARIMA` tetap penting sebagai baseline statistik, tetapi performa agregatnya masih tertinggal dari dua model FLF.

![Gambar I.1 Ringkasan perbandingan model H4 TVT v02](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_comparison_summary.png)

### I.7.2 Perbandingan Per Komponen OHLC H4

Perbandingan per komponen diperlukan karena pemenang agregat tidak selalu unggul pada seluruh komponen OHLC. Ringkasan per komponen H4 ditunjukkan pada Tabel I.9.

**Tabel I.9 Perbandingan per komponen OHLC H4**

| Model | MAE Open | MAE High | MAE Low | MAE Close | R^2 Open | R^2 High | R^2 Low | R^2 Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 15.0749 | 13.4538 | 13.4440 | 14.7866 | 0.8653 | 0.8743 | 0.8847 | 0.8691 |
| FLF-LSTM | 4.2225 | 11.6703 | 11.0871 | 15.3369 | 0.9924 | 0.9116 | 0.9409 | 0.8608 |
| FLF-BiLSTM | 5.4557 | 12.1892 | 11.9967 | 15.9530 | 0.9835 | 0.8991 | 0.9221 | 0.8470 |

Pada H4, `FLF-LSTM` sangat kuat pada komponen `Open`, `High`, dan `Low`. Namun, komponen `Close` memperlihatkan pola yang lebih bernuansa karena ARIMA menghasilkan `MAE Close` sedikit lebih rendah daripada dua model FLF. Dengan demikian, kesimpulan bahwa `FLF-LSTM` menjadi model utama H4 didasarkan pada performa agregat dan stabilitas pola, bukan klaim bahwa model tersebut memenangkan seluruh komponen secara absolut.

### I.7.3 Perbandingan Per Fold H4

Perbandingan per fold menunjukkan bahwa keunggulan `FLF-LSTM` pada H4 tidak disebabkan oleh satu fold tertentu. Model ini menang pada `MAE AVG` dan `R^2 AVG HLC` di seluruh fold evaluasi.

**Tabel I.10 Pemenang per fold H4**

| Fold | Winner MAE AVG | Winner R^2 AVG HLC | Winner DA |
| ---: | --- | --- | --- |
| 19 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 20 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 21 | FLF-LSTM | FLF-LSTM | ARIMA |

Pola pada Tabel I.10 memperkuat posisi `FLF-LSTM` sebagai model utama H4. Meskipun `FLF-BiLSTM` memenangkan DA pada fold `19` dan `20`, model tersebut tidak memenangkan metrik error dan pola. Pada fold `21`, DA justru dimenangkan oleh ARIMA. Hal ini kembali menunjukkan bahwa DA bersifat fluktuatif dan tidak cukup kuat jika berdiri sendiri.

### I.7.4 Konvergensi dan Visual Prediksi H4

Selain tabel metrik, hasil H4 perlu dibaca melalui kurva training dan visual aktual-prediksi. Kurva loss dan validation loss digunakan untuk melihat apakah model deep learning sudah konvergen secara wajar, sedangkan plot actual vs predicted OHLC digunakan untuk memeriksa apakah model mengikuti level dan range harga aktual.

Gambar yang disisipkan pada subbagian ini berasal dari artefak HTML `TVT v02` yang sudah dikonversi ke PDF dan PNG.

![Gambar I.2 Kurva loss FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_loss.png)

![Gambar I.3 Kurva loss FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_loss.png)

![Gambar I.4 Actual vs predicted OHLC FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_ohlc.png)

![Gambar I.5 Actual vs predicted OHLC FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_ohlc.png)

![Gambar I.6 Report visual ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_report.png)

Visual ini perlu digunakan untuk memperkuat pembacaan bahwa `FLF-LSTM` bukan hanya menang secara rata-rata, tetapi juga lebih konsisten mengikuti pola `HLC` pada fold evaluation H4.

### I.7.5 MAE AVG terhadap ATR12 H4

Untuk memberi konteks praktis terhadap nilai MAE, error rata-rata dibandingkan dengan `ATR12`. Rasio ini menunjukkan seberapa besar error model terhadap volatilitas pasar pada periode yang sama.

**Tabel I.11 Hubungan MAE AVG dan ATR12 H4**

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.1898 | 29.4582 | 48.17% | 92.29% | 7.71% |
| FLF-LSTM | 10.5792 | 29.4582 | 35.91% | 97.01% | 2.99% |
| FLF-BiLSTM | 11.3987 | 29.4582 | 38.69% | 96.02% | 3.98% |

`FLF-LSTM` tidak hanya menghasilkan MAE paling rendah, tetapi juga error paling kecil relatif terhadap ATR12. Nilai `MAE AVG / ATR12` sebesar `35.91%` menunjukkan bahwa rata-rata error model jauh di bawah ukuran volatilitas pasar. Selain itu, `97.01%` titik prediksi `FLF-LSTM` memiliki `Average Absolute Error` di bawah ATR12.

Rangkaian Gambar I.7 sampai Gambar I.15 menampilkan tiga jenis bukti visual untuk H4. Halaman ringkasan MAE/ATR digunakan untuk membaca metrik agregat dan catatan outlier; overlay candle `true vs predicted` digunakan untuk memeriksa bentuk candle dan level harga; sedangkan grafik `Error AVG per Candle vs ATR` digunakan untuk melihat apakah lonjakan error masih berada dalam konteks volatilitas pasar.

![Gambar I.7 MAE/ATR FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_mae_atr.png)

![Gambar I.8 Overlay candle true vs predicted FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_candle_overlay.png)

![Gambar I.9 Error AVG per candle vs ATR FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_error_avg_atr.png)

![Gambar I.10 MAE/ATR FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_mae_atr.png)

![Gambar I.11 Overlay candle true vs predicted FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_candle_overlay.png)

![Gambar I.12 Error AVG per candle vs ATR FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_error_avg_atr.png)

![Gambar I.13 MAE/ATR ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_mae_atr.png)

![Gambar I.14 Overlay candle true vs predicted ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_candle_overlay.png)

![Gambar I.15 Error AVG per candle vs ATR ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_error_avg_atr.png)

Pada overlay candle H4, `FLF-LSTM` dan `FLF-BiLSTM` sama-sama mengikuti level harga utama, tetapi candle prediksi tampak lebih halus daripada candle aktual ketika terjadi ekspansi range. Pola ini sejalan dengan grafik `Error AVG vs ATR`: mayoritas titik error berada di bawah ATR12, tetapi beberapa spike muncul ketika candle aktual bergerak jauh lebih besar daripada volatilitas rata-rata. `ARIMA` tetap berguna sebagai pembanding level, namun overlay ARIMA harus dibaca bersama audit candle coherence karena komponen OHLC diprediksi secara independen.

### I.7.6 Audit Outlier H4

Meskipun performa agregat `FLF-LSTM` paling kuat pada H4, inspeksi detail terhadap grafik `Error AVG vs ATR` menunjukkan adanya outlier. Dua outlier utama berada pada global index `135` dan `226`. Index `135` berada pada fold `19` dengan timestamp `2025-08-01 12:00:00`, sedangkan index `226` berada pada fold `20` dengan timestamp `2025-08-22 16:00:00`.

Pada `FLF-LSTM`, global index `135` menghasilkan lonjakan error rata-rata sekitar `67.06` pips. Candle aktual memiliki range `167.0` pips dan body `138.8` pips, sedangkan prediksi hanya membentuk range `39.0` pips dan body `1.4` pips. Pada global index `226`, error rata-rata sekitar `59.31` pips; candle aktual memiliki range `134.7` pips dan body `113.2` pips, sedangkan prediksi hanya membentuk range `26.8` pips dan body `2.5` pips.

Pada `FLF-BiLSTM`, dua titik yang sama juga menjadi outlier. Global index `135` menghasilkan error rata-rata sekitar `68.22` pips, dengan prediksi range `32.5` pips dan body `0.4` pips terhadap candle aktual yang jauh lebih besar. Global index `226` menghasilkan error rata-rata sekitar `63.01` pips, dengan prediksi range `27.1` pips dan body `0.5` pips. Dengan demikian, outlier H4 bukan masalah visualisasi, melainkan sinyal bahwa kedua model FLF masih cenderung `smooth` dan `underreact` terhadap `shock candle` beramplitudo besar.

### I.7.7 Audit Candle Coherence ARIMA H4

Karena ARIMA memprediksi setiap komponen OHLC secara independen, koherensi candle perlu diaudit secara khusus. Hasil audit H4 ditunjukkan pada Tabel I.12.

**Tabel I.12 Audit candle coherence ARIMA H4**

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 39 |
| 20 | 0 | 25 |
| 21 | 0 | 26 |

Pada H4, ARIMA tidak menghasilkan kasus `pred_high < pred_low`. Namun, terdapat `90` invalid candle dari `396` sampel, atau sekitar `22.73%`. Invalid candle terutama disebabkan oleh `pred_open` atau `pred_close` yang keluar dari rentang `[pred_low, pred_high]`. Hal ini memperlihatkan keterbatasan struktural ARIMA ketika digunakan untuk menghasilkan prediksi candle OHLC yang koheren.

### I.7.8 Diagnostik Residual ARIMA H4

Diagnostik residual dilakukan untuk memeriksa apakah error ARIMA masih menyimpan pola sistematis. Residual dihitung sebagai `actual - predicted` dalam satuan pips. Nilai bias positif berarti prediksi cenderung lebih rendah daripada aktual, sedangkan nilai bias negatif berarti prediksi cenderung lebih tinggi daripada aktual.

**Tabel I.13 Diagnostik residual ARIMA H4 pada gabungan fold 19-21**

| Komponen | n | Bias Mean | Std Residual | MAE | RMSE | Lag-1 Autocorr | Ljung-Box p Lag 10 | Ljung-Box p Lag 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 396 | -0.1505 | 21.7000 | 15.0973 | 21.6731 | -0.0278 | 0.0278 | 0.0028 |
| High | 396 | -0.1563 | 21.0091 | 13.4798 | 20.9831 | -0.0697 | 0.0869 | 0.0065 |
| Low | 396 | -0.1071 | 20.6190 | 13.4866 | 20.5932 | -0.0588 | 0.0951 | 0.0566 |
| Close | 396 | -0.2379 | 21.4592 | 14.8110 | 21.4334 | -0.0126 | 0.1129 | 0.0149 |

Hasil pada Tabel I.13 menunjukkan bahwa bias rata-rata residual H4 sangat kecil, berada di sekitar `-0.11` sampai `-0.24` pips. Namun, hasil Ljung-Box memperlihatkan bahwa sebagian residual masih menyimpan struktur autokorelasi. Komponen `Open` memiliki p-value lag 10 sebesar `0.0278` dan lag 20 sebesar `0.0028`, komponen `High` memiliki p-value lag 20 sebesar `0.0065`, dan komponen `Close` memiliki p-value lag 20 sebesar `0.0149`. Dengan demikian, ARIMA H4 relatif tidak bias secara rata-rata, tetapi belum sepenuhnya menghilangkan pola residual pada seluruh komponen OHLC.

Artefak diagnostik residual H4 disimpan pada `Arima/result/tvt_v02/h4_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.html`, dengan file pendukung `arima_residual_diagnostics_tvt_v02_last3_summary.csv`, `arima_residual_diagnostics_tvt_v02_last3_residuals.csv`, dan `arima_residual_diagnostics_tvt_v02_last3_validation.csv`. File validasi menunjukkan bahwa MAE hasil hitung residual sama dengan metrik ARIMA pada comparison `TVT v02`.

![Gambar I.16 Diagnostik residual ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_residual.png)

### I.7.9 Kesimpulan H4

Berdasarkan `MAE AVG`, `R^2 AVG HLC`, konsistensi per fold, dan rasio terhadap ATR12, `FLF-LSTM` dipilih sebagai model utama untuk timeframe H4. `FLF-BiLSTM` tetap penting sebagai pembanding arsitektural dan memiliki DA lebih tinggi, tetapi tidak unggul pada metrik utama. ARIMA dipertahankan sebagai baseline klasik yang interpretatif, tetapi memiliki keterbatasan pada akurasi agregat dan koherensi candle.

## I.8 Hasil Pengujian D1 TVT v02

Pengujian D1 dilakukan untuk melihat apakah temuan pada H4 tetap bertahan pada timeframe harian. Karena jumlah sampel D1 lebih kecil, hasil pada bagian ini diposisikan sebagai validasi lintas-timeframe dan perlu dibaca dengan kehati-hatian yang lebih besar.

### I.8.1 Ringkasan Hasil D1

**Tabel I.14 Ringkasan hasil D1 TVT v02 last3**

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean R^2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 37.6320 | 36.0114 | 0.2506 | 40.69% | 20 | 66 |
| FLF-LSTM | 32.3139 | 37.1877 | 0.3784 | 51.66% | 20 | 66 |
| FLF-BiLSTM | 26.2271 | 32.3518 | 0.4501 | 51.66% | 20 | 66 |

Berbeda dari H4, model terbaik pada D1 adalah `FLF-BiLSTM`. Model ini menghasilkan `MAE AVG` sebesar `26.2271` pips, lebih rendah daripada `FLF-LSTM` sebesar `32.3139` pips dan `ARIMA` sebesar `37.6320` pips. `FLF-BiLSTM` juga unggul pada `MAE AVG HLC` dan `R^2 AVG HLC`, serta setara tertinggi dengan `FLF-LSTM` pada `Directional Accuracy`.

Hasil ini menunjukkan bahwa keunggulan arsitektur tidak bersifat universal. `FLF-LSTM` lebih kuat pada H4, tetapi `FLF-BiLSTM` lebih kuat pada D1. Meskipun demikian, keluarga model FLF tetap konsisten mengungguli ARIMA pada akurasi agregat.

![Gambar I.17 Ringkasan perbandingan model D1 TVT v02](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_comparison_summary.png)

### I.8.2 Perbandingan Per Komponen OHLC D1

Perbandingan per komponen D1 memperlihatkan bahwa keunggulan `FLF-BiLSTM` lebih merata dibanding pada H4.

**Tabel I.15 Perbandingan per komponen OHLC D1**

| Model | MAE Open | MAE High | MAE Low | MAE Close | R^2 Open | R^2 High | R^2 Low | R^2 Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 42.4940 | 33.3827 | 33.4592 | 41.1922 | -0.1025 | 0.3947 | 0.2276 | 0.1296 |
| FLF-LSTM | 17.6927 | 30.7771 | 31.7334 | 49.0525 | 0.7835 | 0.5569 | 0.5153 | 0.0631 |
| FLF-BiLSTM | 7.8530 | 27.5982 | 27.4066 | 42.0504 | 0.9749 | 0.5863 | 0.6382 | 0.1259 |

Pada D1, `FLF-BiLSTM` menghasilkan MAE terendah pada komponen `Open`, `High`, dan `Low`, sedangkan `ARIMA` sedikit lebih rendah pada `MAE Close`. Namun, secara agregat `FLF-BiLSTM` tetap paling kuat karena selisih besar pada `Open`, `High`, dan `Low` lebih dominan daripada keunggulan ARIMA pada `Close`. Dari sisi `R^2`, `FLF-BiLSTM` paling kuat pada `Open`, `High`, `Low`, dan rata-rata HLC; sedangkan `ARIMA` sedikit lebih tinggi pada `R^2 Close`.

### I.8.3 Perbandingan Per Fold D1

Perbandingan per fold D1 memperlihatkan bahwa `FLF-BiLSTM` memenangkan `MAE AVG` pada seluruh fold evaluasi.

**Tabel I.16 Pemenang per fold D1**

| Fold | Winner MAE AVG | Winner R^2 AVG HLC | Winner DA |
| ---: | --- | --- | --- |
| 19 | FLF-BiLSTM | FLF-BiLSTM | ARIMA, FLF-LSTM, dan FLF-BiLSTM |
| 20 | FLF-BiLSTM | FLF-LSTM | FLF-LSTM dan FLF-BiLSTM |
| 21 | FLF-BiLSTM | FLF-BiLSTM | FLF-LSTM dan FLF-BiLSTM |

Pada D1, kemenangan `FLF-BiLSTM` pada MAE konsisten di semua fold. Namun, `R^2 AVG HLC` pada fold `20` dimenangkan oleh `FLF-LSTM`, sedangkan DA pada fold `19` dan `20` mengalami tie. Hal ini menunjukkan bahwa pada sampel D1 yang kecil, metrik daya jelaskan dan arah dapat lebih mudah berubah antar fold. Oleh karena itu, kesimpulan utama tetap bertumpu pada agregasi metrik utama dan bukan pada satu fold tunggal.

### I.8.4 Konvergensi dan Visual Prediksi D1

Visual D1 dibutuhkan untuk membaca hasil pada jumlah sampel yang lebih kecil. Kurva loss dan validation loss membantu menilai apakah pelatihan stabil, sedangkan plot actual vs predicted OHLC membantu melihat apakah model hanya mengikuti level rata-rata atau benar-benar mengikuti pola candle harian.

Gambar yang disisipkan pada subbagian ini berasal dari artefak HTML `TVT v02` yang sudah dikonversi ke PDF dan PNG.

![Gambar I.18 Kurva loss FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_loss.png)

![Gambar I.19 Kurva loss FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_loss.png)

![Gambar I.20 Actual vs predicted OHLC FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_ohlc.png)

![Gambar I.21 Actual vs predicted OHLC FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_ohlc.png)

![Gambar I.22 Report visual ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_report.png)

Visual ini perlu dibaca bersama ukuran sampel. Pada D1, satu fold test hanya memuat sekitar 21 sampai 23 candle, sehingga satu atau dua candle ekstrem dapat memengaruhi kesan visual dan nilai metrik.

### I.8.5 MAE AVG terhadap ATR12 D1

**Tabel I.17 Hubungan MAE AVG dan ATR12 D1**

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 37.6320 | 81.2892 | 46.29% | 98.55% | 1.45% |
| FLF-LSTM | 32.3139 | 81.2892 | 39.75% | 98.55% | 1.45% |
| FLF-BiLSTM | 26.2271 | 81.2892 | 32.26% | 100.00% | 0.00% |

`FLF-BiLSTM` merupakan model paling hemat error terhadap volatilitas D1. Rasio `MAE AVG / ATR12` sebesar `32.26%` menunjukkan bahwa rata-rata error model berada jauh di bawah volatilitas harian. Selain itu, seluruh titik prediksi `FLF-BiLSTM` memiliki `Average Absolute Error` di bawah ATR12.

Rangkaian Gambar I.23 sampai Gambar I.31 menampilkan ringkasan MAE/ATR, overlay candle `true vs predicted`, dan grafik `Error AVG per Candle vs ATR` untuk tiga model pada D1. Karena jumlah sampel D1 hanya `66` candle pada fold evaluasi akhir, grafik ini penting untuk memastikan bahwa kesimpulan tidak hanya ditarik dari angka rata-rata.

![Gambar I.23 MAE/ATR FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_mae_atr.png)

![Gambar I.24 Overlay candle true vs predicted FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_candle_overlay.png)

![Gambar I.25 Error AVG per candle vs ATR FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_error_avg_atr.png)

![Gambar I.26 MAE/ATR FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_mae_atr.png)

![Gambar I.27 Overlay candle true vs predicted FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_candle_overlay.png)

![Gambar I.28 Error AVG per candle vs ATR FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_error_avg_atr.png)

![Gambar I.29 MAE/ATR ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_mae_atr.png)

![Gambar I.30 Overlay candle true vs predicted ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_candle_overlay.png)

![Gambar I.31 Error AVG per candle vs ATR ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_error_avg_atr.png)

Pada D1, overlay candle memperlihatkan bahwa `FLF-BiLSTM` lebih kuat secara agregat, tetapi tetap mengalami pelebaran error pada beberapa candle ekspansif di fold `19`. Pada `FLF-LSTM`, outlier terbesar muncul di global index `19` tanggal `2025-07-29` dengan error rata-rata sekitar `110.50` pips, serta global index `22` tanggal `2025-08-01` dengan error rata-rata sekitar `83.70` pips. Pada `FLF-BiLSTM`, outlier utama berada pada global index `22` tanggal `2025-08-01` dengan error rata-rata sekitar `81.56` pips dan global index `18` tanggal `2025-07-28` dengan error rata-rata sekitar `77.56` pips.

Temuan D1 ini penting karena `FLF-BiLSTM` tetap menjadi model terbaik walaupun terdapat shock candle. Seluruh titik `Error AVG` FLF-BiLSTM masih berada di bawah ATR12 pada ringkasan agregat, sedangkan `FLF-LSTM` dan `ARIMA` masing-masing memiliki `1.45%` titik di atas ATR12. Dengan demikian, keunggulan D1 tidak hanya berasal dari nilai MAE rata-rata, tetapi juga dari kestabilan error relatif terhadap volatilitas harian.

### I.8.6 Audit Candle Coherence ARIMA D1

**Tabel I.18 Audit candle coherence ARIMA D1**

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 3 |
| 20 | 0 | 5 |
| 21 | 0 | 5 |

Pada D1, ARIMA menghasilkan `13` invalid candle dari `66` sampel, atau sekitar `19.70%`. Seperti pada H4, tidak ada kasus `pred_high < pred_low`. Masalah utama tetap berada pada `pred_open` atau `pred_close` yang keluar dari rentang `[pred_low, pred_high]`. Dengan demikian, keterbatasan koherensi candle ARIMA muncul secara konsisten pada dua timeframe.

### I.8.7 Diagnostik Residual ARIMA D1

Diagnostik residual D1 dilakukan dengan definisi yang sama, yaitu `actual - predicted` dalam satuan pips. Karena jumlah sampel D1 lebih kecil daripada H4, hasil diagnostik ini harus dibaca sebagai indikasi pendukung, bukan bukti statistik yang berdiri sendiri.

**Tabel I.19 Diagnostik residual ARIMA D1 pada gabungan fold 19-21**

| Komponen | n | Bias Mean | Std Residual | MAE | RMSE | Lag-1 Autocorr | Ljung-Box p Lag 10 | Ljung-Box p Lag 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 66 | -1.0001 | 56.5123 | 42.4079 | 56.0915 | -0.1010 | 0.8225 | 0.7108 |
| High | 66 | -0.8548 | 48.7303 | 33.6300 | 48.3673 | -0.2069 | 0.1796 | 0.2720 |
| Low | 66 | -0.7253 | 44.6918 | 33.4513 | 44.3578 | -0.0299 | 0.3599 | 0.6556 |
| Close | 66 | -1.4341 | 55.4245 | 41.3521 | 55.0217 | -0.0630 | 0.8812 | 0.7847 |

Pada D1, seluruh p-value Ljung-Box lag 10 dan lag 20 berada di atas `0.05`. Artinya, pada gabungan fold 19-21 tidak terdapat bukti kuat autokorelasi residual untuk keempat komponen OHLC. Bias rata-rata juga relatif kecil dibanding simpangan residual. Namun, standar deviasi residual D1 masih besar karena skala pergerakan harian lebih lebar dan jumlah sampel hanya `66` titik. Dengan demikian, ARIMA D1 relatif tidak meninggalkan pola autokorelasi yang kuat, tetapi error level/range-nya tetap lebih besar daripada model FLF.

Artefak diagnostik residual D1 disimpan pada `Arima/result/tvt_v02/d1_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.html`, dengan file pendukung `arima_residual_diagnostics_tvt_v02_last3_summary.csv`, `arima_residual_diagnostics_tvt_v02_last3_residuals.csv`, dan `arima_residual_diagnostics_tvt_v02_last3_validation.csv`. File validasi menunjukkan bahwa MAE hasil hitung residual sama dengan metrik ARIMA pada comparison `TVT v02`.

![Gambar I.32 Diagnostik residual ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_residual.png)

### I.8.8 Kesimpulan D1

Pada timeframe D1, `FLF-BiLSTM` menjadi model utama karena unggul pada `MAE AVG`, `MAE AVG HLC`, `R^2 AVG HLC`, dan rasio `MAE AVG / ATR12`, serta setara tertinggi pada `Directional Accuracy`. `FLF-LSTM` tetap kompetitif dan masih mengungguli ARIMA pada MAE agregat, tetapi tidak menjadi pemenang utama D1. ARIMA tetap relevan sebagai baseline statistik, namun performa agregatnya tertinggal dari model FLF.

## I.9 Analisis Kinerja Arsitektur Deep Learning

Analisis arsitektur diperlukan agar perbedaan `FLF-LSTM` dan `FLF-BiLSTM` tidak hanya dibaca dari angka akhir. Pada bagian ini, kedua model dibandingkan dari sisi kapasitas, stabilitas, dan manfaat performa terhadap kompleksitas.

### I.9.1 Kapasitas Model

**Tabel I.20 Kapasitas arsitektur model FLF**

| Timeframe | Model | Params | Window | Units | Activation | Epochs | Batch |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| H4 | FLF-LSTM | 268292 | 10 | 256 | relu | 60 | 96 |
| H4 | FLF-BiLSTM | 536580 | 12 | 256 | tanh | 50 | 128 |
| D1 | FLF-LSTM | 68612 | 4 | 128 | relu | 60 | 96 |
| D1 | FLF-BiLSTM | 536580 | 4 | 256 | relu | 50 | 32 |

Jumlah parameter menunjukkan bahwa `FLF-BiLSTM` memiliki kapasitas lebih besar daripada `FLF-LSTM`. Namun, kapasitas yang lebih besar tidak selalu menghasilkan performa terbaik. Pada H4, `FLF-LSTM` tetap unggul meskipun jumlah parameternya lebih kecil. Pada D1, kapasitas `FLF-BiLSTM` tampak lebih bermanfaat karena model tersebut unggul pada metrik utama.

### I.9.2 Stabilitas dan Fold Wins

**Tabel I.21 Stabilitas performa model FLF**

| Timeframe | Model | MAE AVG | Std MAE AVG | CV MAE AVG | R^2 AVG HLC | DA | MAE/ATR12 | Fold Wins MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10.5792 | 1.9350 | 18.29% | 0.9044 | 50.00% | 35.91% | 3/3 |
| H4 | FLF-BiLSTM | 11.3987 | 1.7339 | 15.21% | 0.8894 | 52.21% | 38.69% | 0/3 |
| D1 | FLF-LSTM | 32.3139 | 7.1094 | 22.00% | 0.3784 | 51.66% | 39.75% | 0/3 |
| D1 | FLF-BiLSTM | 26.2271 | 4.6236 | 17.63% | 0.4501 | 51.66% | 32.26% | 3/3 |

Pada H4, `FLF-LSTM` memenangkan MAE pada seluruh fold, walaupun `FLF-BiLSTM` memiliki coefficient of variation yang sedikit lebih rendah. Pada D1, `FLF-BiLSTM` unggul baik dari sisi rata-rata MAE maupun stabilitas relatif. Hasil ini memperkuat kesimpulan bahwa pemilihan arsitektur harus mempertimbangkan timeframe.

### I.9.3 Generalisasi dari Tuning ke Evaluation

**Tabel I.22 Perbandingan MAE tuning dan evaluation**

| Timeframe | Model | MAE AVG Tuning | MAE AVG Evaluation | Catatan |
| --- | --- | ---: | ---: | --- |
| H4 | FLF-LSTM | 13.0389 | 10.5792 | Evaluation lebih baik dari tuning |
| H4 | FLF-BiLSTM | 13.6651 | 11.3987 | Evaluation lebih baik dari tuning |
| D1 | FLF-LSTM | 38.1847 | 32.3139 | Evaluation lebih baik dari tuning |
| D1 | FLF-BiLSTM | 30.6850 | 26.2271 | Evaluation lebih baik dari tuning |

Pada seluruh konfigurasi, nilai evaluation lebih baik daripada nilai tuning. Hal ini menunjukkan bahwa konfigurasi yang dipilih pada fold tuning tetap dapat bekerja baik pada fold evaluation. Namun, karena evaluation final hanya terdiri atas tiga fold, hasil ini tidak boleh dibaca sebagai bukti statistik final yang terlalu kuat. Interpretasi yang lebih tepat adalah bahwa konfigurasi final tidak menunjukkan degradasi performa pada jendela evaluasi akhir.

## I.10 Sintesis Lintas-Timeframe

Hasil H4 dan D1 menunjukkan pola yang tidak sepenuhnya identik. Pada H4, model utama adalah `FLF-LSTM`, sedangkan pada D1 model utama bergeser ke `FLF-BiLSTM`.

**Tabel I.23 Sintesis hasil lintas-timeframe**

| Timeframe | Model Terbaik MAE AVG | Model Terbaik R^2 AVG HLC | Model Terbaik DA | Kesimpulan Utama |
| --- | --- | --- | --- | --- |
| H4 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM | FLF-LSTM model utama H4 |
| D1 | FLF-BiLSTM | FLF-BiLSTM | FLF-LSTM dan FLF-BiLSTM | FLF-BiLSTM model utama D1 |

Pergeseran model terbaik menunjukkan bahwa keunggulan arsitektur bersifat kontekstual terhadap timeframe. `FLF-LSTM` lebih efektif pada dinamika H4, sedangkan `FLF-BiLSTM` lebih efektif pada D1. Meskipun demikian, pola yang konsisten adalah bahwa keluarga model FLF mengungguli ARIMA pada akurasi agregat di kedua timeframe.

## I.11 Pembahasan Hasil

### I.11.1 Makna Keunggulan FLF terhadap ARIMA

Keunggulan model FLF terhadap ARIMA dapat dijelaskan dari perbedaan cara model membangun prediksi. `FLF-LSTM` dan `FLF-BiLSTM` memprediksi empat komponen OHLC secara simultan, sehingga relasi antarkomponen candle dapat dipelajari dalam satu model. Sebaliknya, ARIMA memprediksi setiap komponen secara independen. Pendekatan ARIMA lebih mudah diinterpretasikan, tetapi tidak secara langsung menjaga hubungan struktural antar komponen OHLC.

Karena itu, ARIMA tetap penting sebagai baseline klasik, tetapi bukan model utama pada hasil final. Baseline ini membantu menunjukkan bahwa peningkatan model FLF bukan hanya muncul dari perbedaan skala metrik, melainkan dari kemampuan model deep learning menangkap pola multivariat OHLC secara lebih baik.

### I.11.2 Trade-off MAE, R^2, dan Directional Accuracy

`MAE AVG` menjadi dasar utama karena langsung mengukur error dalam pips. `R^2 AVG HLC` mendukung pembacaan daya jelaskan prediksi, terutama pada komponen `High`, `Low`, dan `Close`. `Directional Accuracy` memberikan informasi tambahan tentang arah body candle, tetapi tidak cukup untuk menjadi dasar tunggal pemilihan model.

Pada H4, `FLF-BiLSTM` unggul pada DA, tetapi kalah pada MAE dan R^2. Karena tujuan utama penelitian ini adalah estimasi level dan range harga OHLC, `FLF-LSTM` tetap dipilih sebagai model utama H4. Pada D1, `FLF-BiLSTM` unggul pada MAE dan R^2 serta setara tertinggi pada DA, sehingga posisinya sebagai model utama D1 tetap kuat. Namun, hasil D1 tetap perlu dibaca hati-hati karena jumlah sampel evaluasi lebih kecil.

### I.11.3 Makna MAE terhadap ATR

Perbandingan `MAE AVG` terhadap `ATR12` memberi konteks volatilitas. Pada H4, `FLF-LSTM` menghasilkan rasio `MAE AVG / ATR12` sebesar `35.91%`. Pada D1, `FLF-BiLSTM` menghasilkan rasio `32.26%`. Nilai ini menunjukkan bahwa error model terbaik berada jauh di bawah ukuran volatilitas rata-rata pasar.

Grafik `Error AVG per Candle vs ATR` memperkuat pembacaan tersebut. Pada H4, `97.01%` titik `FLF-LSTM` berada di bawah ATR12, sedangkan `FLF-BiLSTM` berada pada `96.02%` dan ARIMA pada `92.29%`. Pada D1, `FLF-BiLSTM` mencapai `100.00%` titik di bawah ATR12, sedangkan `FLF-LSTM` dan ARIMA masing-masing berada pada `98.55%`. Dengan demikian, keunggulan model tidak hanya terlihat dari angka MAE yang lebih kecil, tetapi juga dari fakta bahwa error tersebut relatif kecil terhadap amplitudo pergerakan harga.

Overlay candle `true vs predicted` memberi bukti visual yang tidak terlihat dari tabel agregat. Model FLF dapat mengikuti level harga utama, tetapi bentuk candle prediksi cenderung lebih halus ketika candle aktual mengalami ekspansi range yang tajam. Oleh karena itu, grafik overlay dan grafik error-vs-ATR perlu dibaca bersama: overlay menunjukkan bentuk deviasi candle, sedangkan error-vs-ATR menunjukkan apakah deviasi tersebut masih wajar terhadap volatilitas.

### I.11.4 Outlier dan Shock Candle

Outlier H4 pada index `135` dan `226` menunjukkan bahwa model FLF masih memiliki keterbatasan dalam menghadapi candle impulsif. Pada D1, pola serupa muncul terutama di fold `19`: `FLF-LSTM` memiliki outlier pada index `19` dan `22`, sedangkan `FLF-BiLSTM` memiliki outlier pada index `22` dan `18`. Model neural cenderung menghasilkan prediksi yang halus, sehingga dapat underreact ketika terjadi pergerakan harga yang sangat tajam.

Temuan ini mengarah pada kebutuhan eksperimen lanjutan. Feature engineering berbasis volatilitas, indikator teknikal, atau informasi eksternal dapat diuji untuk melihat apakah model lebih responsif terhadap shock candle. Namun, fitur tambahan tersebut belum menjadi bagian dari hasil utama pada bagian ini.

### I.11.5 Koherensi Candle ARIMA

Audit candle coherence menunjukkan bahwa ARIMA tidak menghasilkan kasus `pred_high < pred_low`, baik pada H4 maupun D1. Namun, ARIMA menghasilkan invalid candle karena `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`. Pada H4, invalid candle berjumlah `90/396` atau `22.73%`. Pada D1, invalid candle berjumlah `13/66` atau `19.70%`.

Temuan ini memperlihatkan bahwa ARIMA lebih aman dibaca sebagai baseline level per komponen, bukan sebagai generator candle OHLC yang sepenuhnya koheren. Jika output candle valid diperlukan, pendekatan ARIMA membutuhkan aturan post-processing.

### I.11.6 Diagnostik Residual ARIMA

Diagnostik residual memberi konteks tambahan terhadap baseline ARIMA. Pada H4, residual `Close` memiliki bias rata-rata `-0.2379` pips, lag-1 autocorrelation `-0.0126`, p-value Ljung-Box `0.1129` pada lag 10, dan `0.0149` pada lag 20. Angka ini menunjukkan bahwa bias rata-rata relatif kecil, tetapi sebagian struktur residual masih tampak pada horizon lag 20. Indikasi serupa juga muncul pada `Open` dan `High`, sehingga ARIMA H4 belum sepenuhnya menghilangkan pola residual pada seluruh komponen OHLC.

Pada D1, seluruh komponen OHLC memiliki p-value Ljung-Box lag 10 dan lag 20 di atas `0.05`. Artinya, pada gabungan fold `19-21`, tidak ditemukan bukti kuat autokorelasi residual ARIMA D1. Meskipun demikian, standar deviasi residual D1 masih besar, terutama pada komponen `Open` sebesar `56.5123` pips dan `Close` sebesar `55.4245` pips. Dengan demikian, ARIMA dapat menghasilkan residual yang relatif tidak berpola secara autokorelasi, tetapi tetap kalah dari model FLF pada akurasi level/range.

### I.11.7 Keterbatasan Penelitian

Penelitian ini memiliki beberapa keterbatasan. Pertama, input yang digunakan masih `OHLC-only`, sehingga model belum memanfaatkan indikator teknikal, informasi volatilitas tambahan, maupun variabel eksternal. Kedua, evaluasi final hanya menggunakan fold `19-21`, sehingga ukuran sampel fold terbatas. Ketiga, sampel D1 jauh lebih kecil daripada H4, sehingga hasil D1 harus diposisikan sebagai validasi lintas-timeframe.

Keempat, `Directional Accuracy` belum cukup kuat untuk dijadikan dasar operasional. Kelima, ARIMA memiliki keterbatasan struktural karena memprediksi OHLC secara independen. Keenam, outlier shock candle menunjukkan bahwa model FLF masih dapat underreact pada kondisi volatilitas ekstrem. Ketujuh, hasil ini belum memasukkan transaction cost, spread, slippage, atau simulasi strategi trading live.

### I.11.8 Implikasi Penelitian

Secara metodologis, desain `TVT v02` memperjelas pemisahan tuning dan evaluasi akhir. Hal ini membuat hasil lebih mudah dipertanggungjawabkan dibanding desain yang mencampurkan fold tuning dan fold evaluasi. Secara model, `FLF-LSTM` layak diposisikan sebagai model utama H4, sedangkan `FLF-BiLSTM` layak diposisikan sebagai model utama D1.

Secara praktis, hasil penelitian ini lebih aman digunakan sebagai dasar estimasi level dan range harga OHLC, bukan sebagai sistem sinyal transaksi langsung. Untuk tahap berikutnya, baseline `TVT v02 OHLC-only` dapat digunakan sebagai pembanding ketika fitur baru atau arsitektur baru diuji.

## I.12 Reproducibility dan Artefak Eksperimen

Seluruh eksperimen utama menghasilkan artefak yang dapat ditelusuri ulang. Artefak perbandingan akhir tersedia dalam format HTML dan CSV, sedangkan hasil per model tersedia dalam folder evaluasi masing-masing.

**Tabel I.24 Artefak utama eksperimen TVT v02**

| Kategori | H4 | D1 |
| --- | --- | --- |
| Comparison report | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01.html` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01.html` |
| Summary CSV | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv` |
| Pairwise fold | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_pairwise.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_pairwise.csv` |
| ATR relation | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv` |
| ARIMA audit | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_candle_audit.csv` |
| ARIMA residual diagnostics | `Arima/result/tvt_v02/h4_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.html` | `Arima/result/tvt_v02/d1_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.html` |
| LSTM evaluation | `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/` | `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/` |
| BiLSTM evaluation | `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/` | `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/` |
| ARIMA evaluation | `Arima/result/tvt_v02/h4_evaluation_last3/` | `Arima/result/tvt_v02/d1_evaluation_last3/` |

Artefak tambahan untuk audit workflow adalah `agentactivity.md`, `scripts/status_tvt_v02.sh`, `scripts/run_d1_tvt_v02_end_to_end.sh`, `scripts/launch_d1_tvt_v02_end_to_end_detached.sh`, `scripts/generate_d1_tvt_v02_reports.sh`, dan `results/d1_ohlc/tvt_v02/runbook_d1_tvt_v02_detached.md`.

Diagnostik residual ARIMA pada bagian ini sudah dibuat ulang khusus untuk `TVT v02 last3`. Report residual lama `WF72 last5` tidak digunakan sebagai bukti final untuk eksperimen `TVT v02`.

## I.13 Kesimpulan Bagian I

Bagian ini menunjukkan bahwa tiga jalur pemodelan, yaitu `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`, telah berhasil diimplementasikan dan dievaluasi pada desain `TVT v02`. Pemisahan fold tuning `13-18` dan fold evaluation `19-21` membuat proses pemilihan konfigurasi dan pelaporan hasil akhir lebih bersih secara metodologis.

Pada timeframe H4, `FLF-LSTM` menjadi model utama karena unggul pada `MAE AVG`, `R^2 AVG HLC`, konsistensi per fold, dan rasio error terhadap ATR12. Pada timeframe D1, `FLF-BiLSTM` menjadi model utama karena unggul pada metrik ringkasan utama dan menghasilkan error paling kecil relatif terhadap ATR12. Dengan demikian, keunggulan arsitektur bersifat kontekstual terhadap timeframe.

Secara keseluruhan, keluarga model berbasis `Forex Loss Function` mengungguli baseline ARIMA pada akurasi agregat di kedua timeframe. ARIMA tetap penting sebagai baseline statistik yang interpretatif, tetapi memiliki keterbatasan struktural dalam menjaga koherensi candle. Hasil penelitian ini paling tepat ditafsirkan sebagai keberhasilan estimasi level dan range harga OHLC, bukan sebagai sistem sinyal trading live yang sudah siap digunakan.
