# Outline Bab Implementasi dan Pembahasan Hasil TVT v02

Dokumen ini adalah outline kerja untuk menyusun bab implementasi, pengujian, hasil, dan pembahasan berdasarkan hasil terbaru `TVT v02` pada dua timeframe: `H4` dan `D1`.

Catatan penting: angka pada draft lama yang masih memakai skenario `WF72 last5` atau hasil `1D` versi lama harus diganti dengan angka `TVT v02 last3` pada dokumen ini.

## A. Posisi Bab

Judul bab yang disarankan:

**Bab IV. Implementasi, Pengujian, dan Pembahasan Hasil**

Fungsi bab:

1. Menjelaskan implementasi teknis tiga metode: `FLF-LSTM`, `FLF-BiLSTM`, dan `ARIMA`.
2. Menjelaskan desain eksperimen `TVT v02`, termasuk split data, tuning, evaluation, dan protokol non-overlap.
3. Menyajikan hasil utama pada `H4` sebagai skenario utama.
4. Menyajikan hasil `D1` sebagai validasi lintas-timeframe.
5. Membahas makna hasil, trade-off metrik, keterbatasan, dan implikasi penelitian.

## B. Struktur Bab Yang Disarankan

### 4.1 Lingkungan Implementasi

Isi yang perlu ditulis:

- Bahasa dan pustaka utama:
  - Python.
  - TensorFlow/Keras untuk `FLF-LSTM` dan `FLF-BiLSTM`.
  - `statsmodels` untuk baseline `ARIMA`.
  - `pandas`, `numpy`, dan `plotly` untuk pengolahan data, metrik, dan laporan HTML.
- Lingkungan komputasi:
  - TensorFlow `2.15.1`.
  - GPU terdeteksi: `NVIDIA GeForce GTX 1660 SUPER`.
- Struktur repository:
  - `FLF_LSTM/` untuk jalur `FLF-LSTM`.
  - `FLF_BILSTM/` untuk jalur `FLF-BiLSTM`.
  - `Arima/` untuk jalur `ARIMA`.
  - `results/splits/tvt_v02/` untuk hasil split data.
  - `comparison/tvt_v02/` untuk laporan perbandingan akhir.
- Mekanisme detached processing:
  - `scripts/launch_d1_tvt_v02_end_to_end_detached.sh`.
  - `scripts/status_tvt_v02.sh`.
  - `agentactivity.md` sebagai catatan aktivitas eksperimen.

Output yang dapat dirujuk:

- `agentactivity.md`
- `logs/detached/tvt_d1_v02_e2e_full_20260425_083059.log`
- `results/d1_ohlc/tvt_v02/runbook_d1_tvt_v02_detached.md`

### 4.2 Dataset dan Prapemrosesan

Isi yang perlu ditulis:

- Objek penelitian:
  - Pasangan mata uang `EUR/USD`.
  - Komponen harga: `Open`, `High`, `Low`, `Close`.
- Timeframe:
  - `H4` sebagai skenario utama.
  - `D1` sebagai validasi lintas-timeframe.
- Batasan input:
  - `OHLC-only`.
  - Tidak memakai feature engineering tambahan seperti `RSI`, `MACD`, atau indikator teknikal lain pada hasil utama.
- Pembersihan data:
  - Data dibuat konsisten secara waktu.
  - Baris split disimpan dalam `train_core.csv`, `validation.csv`, `test.csv`, dan `combined.csv`.
- Split `TVT v02`:
  - Tuning memakai fold `13-18`.
  - Evaluation final memakai fold `19-21`.
  - Skema tidak mencampurkan fold tuning dengan fold evaluation.

Subbagian yang perlu ada:

#### 4.2.1 Split Data TVT v02 H4

Tuliskan:

- Lokasi split: `results/splits/tvt_v02/h4/`.
- Fold tuning: `13-18`.
- Fold evaluation: `19-21`.
- Hasil H4 menjadi dasar utama kesimpulan model.

#### 4.2.2 Split Data TVT v02 D1

Tuliskan:

- Lokasi split: `results/splits/tvt_v02/d1/`.
- Fold tuning: `13-18`.
- Fold evaluation: `19-21`.
- D1 dipakai untuk melihat apakah temuan pada H4 tetap konsisten pada granularitas waktu yang lebih kasar.

Tabel wajib:

- Tabel jumlah sampel train, validation, test untuk fold evaluation H4.
- Tabel jumlah sampel train, validation, test untuk fold evaluation D1.
- Tabel ringkas kebijakan split: tuning folds, evaluation folds, non-overlap, dan jumlah fold.

### 4.3 Implementasi Model

#### 4.3.1 Implementasi FLF-LSTM

Isi yang perlu ditulis:

- `FLF-LSTM` memprediksi empat komponen OHLC secara simultan.
- Input berupa jendela historis dengan ukuran `window` sesuai konfigurasi final.
- Output model adalah `pred_open`, `pred_high`, `pred_low`, dan `pred_close`.
- Loss menggunakan `Forex Loss Function` dengan parameter `lambda` dan `sigma`.
- Jelaskan peran `lambda` dan `sigma` secara konseptual, tanpa klaim berlebihan:
  - `lambda` mengatur bobot loss utama.
  - `sigma` mengatur sensitivitas bentuk penalty.

Path implementasi:

- `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/eurusd_lstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_runner_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_d1_runner_v02.py`

#### 4.3.2 Implementasi FLF-BiLSTM

Isi yang perlu ditulis:

- `FLF-BiLSTM` menggunakan layer bidirectional LSTM.
- Model tetap memprediksi OHLC secara simultan.
- Secara parameter, model lebih besar daripada `FLF-LSTM`.
- Jelaskan alasan metodologis penggunaan `BiLSTM`:
  - sebagai pembanding arsitektural terhadap `LSTM`;
  - bukan karena secara otomatis lebih unggul.

Path implementasi:

- `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/eurusd_bilstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_d1_runner_v02.py`

#### 4.3.3 Implementasi ARIMA

Isi yang perlu ditulis:

- `ARIMA` digunakan sebagai baseline statistik klasik.
- Karena `ARIMA` univariat, setiap komponen OHLC dimodelkan terpisah:
  - satu model untuk `Open`,
  - satu model untuk `High`,
  - satu model untuk `Low`,
  - satu model untuk `Close`.
- Pemilihan orde dilakukan dengan grid search berbasis `AIC`.
- Grid final:
  - `p = [0, 1, 2]`
  - `d = [0, 1]`
  - `q = [0, 1, 2]`
- Keterbatasan penting:
  - Karena OHLC diprediksi per series secara independen, koherensi candle tidak dijamin otomatis.

Path implementasi:

- `Arima/arima_tvt_runner_v02.py`
- `Arima/arima_ohlc_experiment.py`
- `Arima/generate_arima_html_report.py`

### 4.4 Tuning Hyperparameter

Isi yang perlu ditulis:

- Tuning dilakukan pada fold `13-18`.
- Evaluation final dilakukan pada fold `19-21`.
- Konfigurasi final dipilih berdasarkan `MAE avg` pada hasil tuning.
- Setiap stage tuning disimpan dalam `stage*_summary.csv`.
- Progres pemilihan disimpan dalam `best_progression.csv`.
- Hasil audit dan pembekuan konfigurasi disimpan dalam `audit_finalize_report.md`.

Tabel wajib: konfigurasi final model FLF.

| Timeframe | Model | Window | Units | Activation | LR | Epochs | Lambda | Sigma | Batch |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10 | 256 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 |
| H4 | FLF-BiLSTM | 12 | 256 | tanh | 0.0003 | 50 | 0.8 | 0.15 | 128 |
| D1 | FLF-LSTM | 4 | 128 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 |
| D1 | FLF-BiLSTM | 4 | 256 | relu | 0.0007 | 50 | 1.0 | 0.05 | 32 |

Tabel tambahan yang disarankan:

| Timeframe | Model | Final selected | Mean MAE avg tuning |
| --- | --- | --- | ---: |
| H4 | FLF-LSTM | `lstm_tvt_s5_w10_h256_actrelu_lr0.0009_e60_lam0.8_sig0.1_b96` | 13.038886 |
| H4 | FLF-BiLSTM | `bilstm_tvt_s6_w12_h256_acttanh_lr0.0003_e50_lam0.8_sig0.15_b128` | 13.665059 |
| D1 | FLF-LSTM | `lstm_d1_s7_w4_h128_actrelu_lr0.0009_e60_lam0.8_sig0.1_b96` | 38.184672 |
| D1 | FLF-BiLSTM | `bilstm_d1_s7_w4_h256_actrelu_lr0.0007_e50_lam1_sig0.05_b32` | 30.685042 |

Artefak audit:

- `FLF_LSTM/results/tvt_v02/lstm_pipeline_h4_tuning_last6/audit_finalize_report.md`
- `FLF_BILSTM/results/tvt_v02/bilstm_pipeline_h4_tuning_last6/audit_finalize_report.md`
- `FLF_LSTM/results/tvt_v02/d1_ohlc/lstm_pipeline_d1_tuning_last6/audit_finalize_report.md`
- `FLF_BILSTM/results/tvt_v02/d1_ohlc/bilstm_pipeline_d1_tuning_last6/audit_finalize_report.md`

### 4.5 Protokol Evaluasi dan Metrik

Metrik wajib dijelaskan:

1. `MAE pips`
   - Metrik utama.
   - Dihitung untuk `Open`, `High`, `Low`, dan `Close`.
   - `MAE AVG` adalah rata-rata empat komponen OHLC.
   - `MAE AVG HLC` adalah rata-rata komponen `High`, `Low`, dan `Close`.
2. `corr2`
   - Kuadrat korelasi Pearson.
   - Digunakan untuk membaca kesesuaian pola prediksi terhadap aktual.
   - Fokus pelaporan: `corr2 AVG HLC`.
3. `Directional Accuracy`
   - Kecocokan arah body candle berdasarkan tanda `close - open`.
   - Diposisikan sebagai metrik pendukung, bukan dasar utama pemilihan model.
4. `MAE AVG vs ATR12`
   - Membaca error terhadap volatilitas pasar.
   - Wajib membedakan:
     - rasio mean `MAE AVG` terhadap mean `ATR12`;
     - frekuensi candle dengan `Average Absolute Error <= ATR12`;
     - frekuensi candle dengan `Average Absolute Error > ATR12`.
5. Candle coherence
   - Khususnya penting untuk `ARIMA`.
   - Audit:
     - `pred_high < pred_low`,
     - `pred_open > pred_high`,
     - `pred_open < pred_low`,
     - `pred_close > pred_high`,
     - `pred_close < pred_low`.
6. Outlier error
   - Khusus untuk FLF pada H4, catat outlier global index `135` dan `226`.
   - Interpretasi: actual expansion candle atau breakout candle, model underreact.
7. Loss dan validasi
   - Loss curve dan validation loss untuk FLF.
   - Residual/diagnostic report untuk ARIMA jika diperlukan.

#### 4.5.1 Kerangka Analisis Kinerja Arsitektur Deep Learning

Subbagian ini perlu disiapkan sejak awal karena penelitian berikutnya akan membandingkan perubahan `feature engineering` dan perubahan arsitektur deep learning. Analisis arsitektur tidak boleh hanya memakai `MAE` akhir, tetapi harus membaca akurasi, stabilitas, efisiensi, dan perilaku generalisasi.

Ukuran yang wajib dicatat untuk `FLF-LSTM` dan `FLF-BiLSTM`:

1. Akurasi prediksi
   - `MAE AVG`.
   - `MAE AVG HLC`.
   - `MAE Open`, `MAE High`, `MAE Low`, `MAE Close`.
   - Persentase improvement terhadap `ARIMA`.
   - Persentase improvement antar arsitektur deep learning.
2. Kesesuaian pola
   - `corr2 Open`, `corr2 High`, `corr2 Low`, `corr2 Close`.
   - `corr2 AVG HLC`.
   - Perubahan `corr2` dari fold ke fold.
3. Stabilitas antar fold
   - mean, standard deviation, dan coefficient of variation untuk `MAE AVG`.
   - jumlah fold yang dimenangkan tiap model.
   - ranking model per fold.
   - apakah pemenang agregat konsisten atau hanya menang karena satu fold tertentu.
4. Generalisasi model
   - gap antara hasil tuning dan hasil evaluation final.
   - gap `train loss` dan `validation loss`.
   - posisi epoch minimum `validation loss`.
   - indikasi underfitting atau overfitting.
5. Efisiensi arsitektur
   - jumlah parameter.
   - waktu training per fold jika tersedia pada log.
   - jumlah epoch aktual.
   - perbandingan akurasi terhadap kompleksitas model.
6. Ketahanan terhadap volatilitas
   - `MAE AVG / ATR12`.
   - frekuensi `Average Absolute Error <= ATR12`.
   - frekuensi `Average Absolute Error > ATR12`.
   - jumlah outlier besar pada candle impulsif.
7. Kualitas output candle
   - audit `pred_high < pred_low`.
   - audit `pred_open` dan `pred_close` terhadap range `[pred_low, pred_high]`.
   - bias arah body candle bullish/bearish jika tersedia.
8. Kesiapan untuk eksperimen lanjutan
   - semua eksperimen baru harus dibandingkan terhadap baseline `TVT v02 OHLC-only`.
   - split, fold evaluation, dan metrik harus tetap sama agar perbandingan adil.
   - perubahan fitur dan perubahan arsitektur sebaiknya diuji bertahap, bukan digabung sekaligus.

Tabel wajib untuk analisis arsitektur:

| Timeframe | Model | Params | MAE AVG | corr2 AVG HLC | DA | MAE/ATR12 | Std MAE AVG | Fold Wins | Catatan Generalisasi |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H4 | FLF-LSTM | TBD | 10.5792 | 0.9120 | 50.00% | 35.91% | TBD | TBD | TBD |
| H4 | FLF-BiLSTM | TBD | 11.3987 | 0.8931 | 52.21% | 38.69% | TBD | TBD | TBD |
| D1 | FLF-LSTM | TBD | 31.7767 | 0.5499 | 50.07% | 39.09% | TBD | TBD | TBD |
| D1 | FLF-BiLSTM | TBD | 26.2271 | 0.5963 | 51.66% | 32.26% | TBD | TBD | TBD |

Catatan penulisan:

- `TBD` diisi setelah audit parameter, log training, dan ringkasan per fold dikunci.
- Untuk saat ini, analisis inferensial statistik formal tidak dipaksakan karena fold evaluation hanya `19-21`. Jika dipakai, posisikan sebagai indikatif, bukan bukti final.
- Analisis arsitektur harus menjawab pertanyaan: apakah model lebih baik karena arsitekturnya memang lebih efektif, atau hanya karena lebih besar, lebih lama dilatih, atau menang pada kondisi fold tertentu.

### 4.6 Hasil Pengujian H4 TVT v02

Fungsi subbab:

- Menjadi hasil utama penelitian.
- Menentukan model utama pada timeframe `H4`.

#### 4.6.1 Ringkasan Hasil H4

Tabel wajib:

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean corr2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.2175 | 13.9396 | 0.8825 | 50.12% | 21 | 397 |
| FLF-LSTM | 10.5792 | 12.6981 | 0.9120 | 50.00% | 21 | 396 |
| FLF-BiLSTM | 11.3987 | 13.3796 | 0.8931 | 52.21% | 21 | 396 |

Narasi utama:

- `FLF-LSTM` adalah model terbaik pada `H4` berdasarkan `MAE AVG` dan `corr2 AVG HLC`.
- `FLF-BiLSTM` unggul pada `Directional Accuracy`, tetapi tidak unggul pada MAE dan corr2.
- `ARIMA` tetap relevan sebagai baseline, terutama karena beberapa komponen seperti `Close` dapat tetap kompetitif.

#### 4.6.2 Perbandingan Per Komponen OHLC H4

Isi:

- Bahas `MAE Open`, `MAE High`, `MAE Low`, `MAE Close`.
- Bahas `corr2 Open`, `corr2 High`, `corr2 Low`, `corr2 Close`.
- Tekankan bahwa pemenang agregat tidak harus menang semua komponen.

Grafik wajib:

- Bar chart `Mean MAE per Komponen`.
- Bar chart `Mean corr2 per Komponen`.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01.html`
- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv`

#### 4.6.3 Perbandingan Per Fold H4

Isi:

- Jelaskan fold `19`, `20`, `21`.
- Tampilkan pemenang per fold untuk:
  - `MAE AVG`,
  - `corr2 AVG HLC`,
  - `Directional Accuracy`.
- Tegaskan konsistensi `FLF-LSTM` pada MAE dan corr2.

Grafik wajib:

- Line chart `MAE AVG per Fold`.
- Line chart `corr2 AVG HLC per Fold`.
- Line chart `Directional Accuracy per Fold`.

#### 4.6.4 MAE AVG vs ATR H4

Tabel wajib:

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.2175 | 29.5035 | 48.19% | 92.30% | 7.70% |
| FLF-LSTM | 10.5792 | 29.4582 | 35.91% | 97.01% | 2.99% |
| FLF-BiLSTM | 11.3987 | 29.4582 | 38.69% | 96.02% | 3.98% |

Narasi:

- `FLF-LSTM` bukan hanya paling kecil MAE, tetapi juga paling hemat error relatif terhadap ATR12.
- Error mayoritas candle tetap berada di bawah ATR12.
- Bagian ini memberi makna praktis terhadap MAE.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv`
- `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`
- `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`
- `Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`

#### 4.6.5 Audit Outlier H4

Isi:

- Jelaskan outlier pada grafik `Error AVG vs ATR`.
- Untuk `FLF-LSTM` dan `FLF-BiLSTM`, outlier utama:
  - global index `135`, fold `19`, `2025-08-01 12:00:00`;
  - global index `226`, fold `20`, `2025-08-22 16:00:00`.
- Interpretasi:
  - candle aktual sangat impulsif;
  - model menghasilkan prediksi yang lebih halus;
  - model underreact terhadap breakout atau expansion candle.

Narasi akademik:

- Outlier bukan bug grafik.
- Outlier memperlihatkan keterbatasan OHLC-only dalam mengantisipasi shock volatilitas.

#### 4.6.6 Audit Candle Coherence ARIMA H4

Tabel ringkas wajib:

| Fold | Invalid Candle |
| ---: | ---: |
| 19 | 39 |
| 20 | 26 |
| 21 | 26 |

Angka utama:

- `pred_high < pred_low`: `0`.
- Total invalid candle: `91/397` atau `22.92%`.
- Penyebab:
  - `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`.

Narasi:

- ARIMA tidak menghasilkan high-low terbalik.
- Namun koherensi candle tetap bermasalah karena prediksi OHLC dilakukan independen.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv`
- `Arima/result/tvt_v02/h4_evaluation_last3/index.html`

#### 4.6.7 Kesimpulan H4

Isi:

- `FLF-LSTM` dipilih sebagai model utama H4.
- `FLF-BiLSTM` tetap penting karena unggul pada arah body candle.
- `ARIMA` dipertahankan sebagai baseline klasik dan interpretatif.

### 4.7 Hasil Pengujian D1 TVT v02

Fungsi subbab:

- Menjadi validasi lintas-timeframe.
- Menunjukkan apakah pola hasil H4 bertahan pada timeframe harian.

#### 4.7.1 Ringkasan Hasil D1

Tabel wajib:

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean corr2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 38.3932 | 37.1584 | 0.5368 | 42.42% | 21 | 68 |
| FLF-LSTM | 31.7767 | 36.9048 | 0.5499 | 50.07% | 20 | 66 |
| FLF-BiLSTM | 26.2271 | 32.3518 | 0.5963 | 51.66% | 20 | 66 |

Narasi utama:

- Pada `D1`, model terbaik bergeser ke `FLF-BiLSTM`.
- `FLF-BiLSTM` unggul pada:
  - `MAE AVG`,
  - `MAE AVG HLC`,
  - `corr2 AVG HLC`,
  - `Directional Accuracy`.
- `FLF-LSTM` tetap lebih baik daripada `ARIMA` pada MAE dan DA.
- `ARIMA` tetap menjadi baseline pembanding, tetapi tertinggal pada akurasi agregat.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01.html`
- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv`

#### 4.7.2 Perbandingan Per Komponen OHLC D1

Isi:

- Jelaskan apakah keunggulan `FLF-BiLSTM` merata pada komponen OHLC.
- Bahas komponen yang masih menjadi kekuatan `ARIMA` jika ada.
- Hindari klaim bahwa DA sudah kuat secara operasional jika MAE/corr2 menjadi dasar utama.

Grafik wajib:

- Bar chart `Mean MAE per Komponen D1`.
- Bar chart `Mean corr2 per Komponen D1`.

#### 4.7.3 Perbandingan Per Fold D1

Isi:

- Bahas fold `19`, `20`, `21`.
- Tampilkan pemenang per fold untuk:
  - `MAE AVG`,
  - `corr2 AVG HLC`,
  - `Directional Accuracy`.
- Tekankan jumlah sampel D1 lebih kecil daripada H4.

Catatan interpretasi:

- Hasil D1 perlu dibaca dengan hati-hati karena total sampel evaluation hanya `66-68` candle per model.

#### 4.7.4 MAE AVG vs ATR D1

Tabel wajib:

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 38.3932 | 81.5210 | 47.10% | 98.61% | 1.39% |
| FLF-LSTM | 31.7767 | 81.2892 | 39.09% | 98.55% | 1.45% |
| FLF-BiLSTM | 26.2271 | 81.2892 | 32.26% | 100.00% | 0.00% |

Narasi:

- `FLF-BiLSTM` paling hemat error terhadap ATR12 pada `D1`.
- Semua candle `FLF-BiLSTM` memiliki `Average Absolute Error <= ATR12`.
- Ini memperkuat pemilihan `FLF-BiLSTM` sebagai model terbaik D1.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv`
- `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html`
- `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html`
- `Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.html`

#### 4.7.5 Audit Candle Coherence ARIMA D1

Tabel ringkas wajib:

| Fold | Invalid Candle |
| ---: | ---: |
| 19 | 3 |
| 20 | 5 |
| 21 | 5 |

Angka utama:

- `pred_high < pred_low`: `0`.
- Total invalid candle: `13/68` atau `19.12%`.
- Masalah tetap sama dengan H4:
  - `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`.

Narasi:

- Masalah koherensi ARIMA muncul di dua timeframe.
- Ini adalah konsekuensi dari pemodelan OHLC per series independen.

#### 4.7.6 Kesimpulan D1

Isi:

- `FLF-BiLSTM` menjadi model terbaik pada D1.
- `FLF-LSTM` tetap kompetitif, tetapi tidak menjadi pemenang utama D1.
- `ARIMA` tetap baseline yang perlu dilaporkan karena memberi pembanding statistik klasik.

### 4.8 Sintesis Lintas-Timeframe H4 dan D1

Fungsi subbab:

- Menyatukan hasil H4 dan D1.
- Menjawab apakah model terbaik konsisten di semua timeframe.

Tabel wajib:

| Timeframe | Model Terbaik MAE AVG | Model Terbaik corr2 AVG HLC | Model Terbaik DA | Kesimpulan Utama |
| --- | --- | --- | --- | --- |
| H4 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM | FLF-LSTM model utama H4 |
| D1 | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM model utama D1 |

Narasi utama:

- Keunggulan arsitektur bersifat kontekstual terhadap timeframe.
- `FLF-LSTM` lebih kuat pada `H4`.
- `FLF-BiLSTM` lebih kuat pada `D1`.
- Keluarga model `FLF` secara konsisten mengungguli `ARIMA` pada akurasi agregat.
- `Directional Accuracy` tidak boleh menjadi satu-satunya dasar pemilihan model.

Poin diskusi:

- `H4` memiliki jumlah sampel lebih banyak dan dinamika intraday lebih granular.
- `D1` memiliki sampel lebih sedikit tetapi pergerakan rata-rata lebih besar.
- `BiLSTM` dapat lebih bermanfaat pada timeframe harian karena pola level/range harian lebih halus dan konteks sekuens dua arah pada training dapat membantu representasi.
- Namun interpretasi ini harus ditulis hati-hati sebagai dugaan berbasis hasil, bukan klaim kausal mutlak.

### 4.9 Pembahasan Hasil

Subbagian ini harus lebih dari sekadar mengulang tabel.

#### 4.9.1 Makna Keunggulan Model FLF terhadap ARIMA

Isi:

- `FLF-LSTM` dan `FLF-BiLSTM` memprediksi OHLC secara multivariat.
- `ARIMA` memprediksi per komponen secara independen.
- Ini menjelaskan mengapa model FLF lebih kuat pada akurasi level/range.
- Namun `ARIMA` tetap penting karena:
  - lebih interpretatif;
  - menjadi baseline klasik;
  - membantu menunjukkan besarnya peningkatan model FLF.

#### 4.9.2 Trade-off MAE, corr2, dan Directional Accuracy

Isi:

- `MAE` adalah metrik utama karena langsung mengukur error dalam pips.
- `corr2` mendukung pembacaan pola.
- `DA` membaca arah body candle, tetapi harus hati-hati.
- Pada H4, `FLF-BiLSTM` unggul DA tetapi kalah MAE dan corr2.
- Pada D1, `FLF-BiLSTM` unggul semua metrik utama, tetapi jumlah sampel lebih kecil.

Kesimpulan interpretatif:

- Pemilihan model final tidak boleh hanya berdasarkan DA.
- Model harus dinilai berdasarkan tujuan:
  - estimasi level/range harga;
  - pembacaan pola;
  - pembacaan arah body candle.

#### 4.9.3 Makna MAE terhadap ATR

Isi:

- Perbandingan MAE terhadap ATR memberi konteks volatilitas.
- Error model dinilai lebih bermakna jika berada jauh di bawah ATR12.
- Pada H4:
  - `FLF-LSTM` paling baik dengan `35.91%` dari ATR12.
- Pada D1:
  - `FLF-BiLSTM` paling baik dengan `32.26%` dari ATR12.

Narasi praktis:

- Model tidak hanya lebih kecil error-nya secara numerik.
- Error juga relatif kecil terhadap amplitudo pergerakan pasar.

#### 4.9.4 Audit Outlier dan Shock Candle

Isi:

- Bahas outlier H4 pada index `135` dan `226`.
- Jelaskan bahwa model neural cenderung smooth saat menghadapi candle impulsif.
- Hubungkan dengan keterbatasan input `OHLC-only`.

Implikasi:

- Feature engineering volatilitas, berita, kalender ekonomi, atau indikator teknikal dapat diuji di penelitian lanjutan.
- Namun pada bab ini jangan memasukkan feature engineering sebagai hasil utama karena belum menjadi bagian eksperimen final.

#### 4.9.5 Audit Koherensi Candle ARIMA

Isi:

- Pada H4:
  - invalid candle `91/397` atau `22.92%`.
- Pada D1:
  - invalid candle `13/68` atau `19.12%`.
- Tidak ada kasus `pred_high < pred_low`.
- Masalah utama adalah `pred_open` atau `pred_close` keluar dari `[pred_low, pred_high]`.

Implikasi:

- ARIMA lebih aman dibaca sebagai estimasi level per komponen daripada generator candle OHLC yang sepenuhnya koheren.
- Jika output candle harus valid, perlu post-processing rule.

#### 4.9.6 Kinerja Arsitektur Deep Learning

Fungsi subbagian:

- Menilai apakah `FLF-LSTM` dan `FLF-BiLSTM` berbeda secara substantif sebagai arsitektur, bukan hanya berbeda angka akhir.
- Menjadi baseline akademis untuk eksperimen berikutnya ketika fitur baru atau arsitektur baru ditambahkan.
- Memisahkan pembahasan akurasi, stabilitas, efisiensi, dan generalisasi.

Isi wajib:

1. Perbandingan kapasitas model
   - jumlah parameter `FLF-LSTM` dan `FLF-BiLSTM`;
   - ukuran window;
   - units;
   - activation;
   - learning rate;
   - batch size;
   - epochs.
2. Perbandingan performa terhadap kompleksitas
   - apakah model dengan parameter lebih besar memberi error lebih kecil;
   - apakah peningkatan DA sebanding dengan kenaikan kompleksitas;
   - apakah `BiLSTM` memberi manfaat konsisten atau hanya pada timeframe tertentu.
3. Perbandingan generalisasi
   - hasil tuning versus hasil evaluation final;
   - pola `loss` dan `val_loss`;
   - fold yang menunjukkan indikasi overfitting;
   - gap performa antar fold.
4. Perbandingan stabilitas
   - standard deviation `MAE AVG` antar fold;
   - coefficient of variation;
   - ranking model pada fold 19, 20, dan 21;
   - konsistensi pemenang pada H4 dan D1.
5. Perbandingan sensitivitas volatilitas
   - rasio `MAE AVG / ATR12`;
   - frekuensi error di atas ATR12;
   - respons terhadap outlier H4 index `135` dan `226`.
6. Interpretasi arsitektural
   - Pada `H4`, `FLF-LSTM` lebih efektif untuk estimasi level/range agregat.
   - Pada `D1`, `FLF-BiLSTM` lebih efektif pada MAE, corr2, dan DA.
   - Perbedaan ini harus ditulis sebagai temuan empiris pada setting `TVT v02`, bukan klaim bahwa satu arsitektur selalu lebih unggul.
7. Posisi untuk eksperimen lanjutan
   - hasil `TVT v02 OHLC-only` menjadi baseline arsitektur awal;
   - eksperimen feature engineering harus dibandingkan ke baseline ini;
   - perubahan arsitektur baru harus memakai split dan metrik yang sama;
   - jika dua perubahan dilakukan sekaligus, kontribusi masing-masing tidak bisa dipisahkan.

Tabel yang disarankan:

| Timeframe | Model | Params | Window | Units | MAE AVG | corr2 AVG HLC | DA | MAE/ATR12 | Kompleksitas vs Manfaat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H4 | FLF-LSTM | TBD | 10 | 256 | 10.5792 | 0.9120 | 50.00% | 35.91% | Model utama H4 |
| H4 | FLF-BiLSTM | TBD | 12 | 256 | 11.3987 | 0.8931 | 52.21% | 38.69% | DA lebih tinggi, error lebih besar |
| D1 | FLF-LSTM | TBD | 4 | 128 | 31.7767 | 0.5499 | 50.07% | 39.09% | Kompetitif tetapi bukan pemenang |
| D1 | FLF-BiLSTM | TBD | 4 | 256 | 26.2271 | 0.5963 | 51.66% | 32.26% | Model utama D1 |

Grafik yang disarankan:

- Bar chart `MAE AVG vs jumlah parameter`.
- Bar chart `corr2 AVG HLC vs jumlah parameter`.
- Line chart `MAE AVG per fold` khusus `FLF-LSTM` dan `FLF-BiLSTM`.
- Line chart `validation loss` per fold jika artefak tersedia.
- Scatter `MAE/ATR12` vs kompleksitas model.

Narasi akademik yang harus dijaga:

- Jangan menyimpulkan bahwa `BiLSTM` selalu lebih baik hanya karena lebih kompleks.
- Jangan menyimpulkan bahwa `LSTM` selalu lebih efisien jika belum ada parameter count dan waktu training final.
- Gunakan istilah "pada setting eksperimen ini" atau "berdasarkan evaluasi TVT v02" untuk membatasi klaim.
- Hubungkan hasil arsitektur dengan rencana eksperimen lanjutan secara eksplisit.

#### 4.9.7 Keterbatasan Penelitian

Wajib dicantumkan:

1. Input masih `OHLC-only`.
2. Evaluation final hanya fold `19-21`.
3. Sampel `D1` lebih kecil daripada `H4`.
4. `Directional Accuracy` belum cukup kuat untuk dijadikan dasar operasional.
5. ARIMA memiliki keterbatasan struktural karena memprediksi OHLC secara independen.
6. Outlier shock candle menunjukkan model FLF masih underreact pada kondisi volatilitas ekstrem.
7. Hasil belum mencakup transaction cost, spread, slippage, atau strategi trading live.
8. Analisis arsitektur deep learning belum lengkap jika parameter count, waktu training, dan generalization gap belum ditabulasikan.

#### 4.9.8 Implikasi Penelitian

Isi:

- Secara metodologis:
  - desain `TVT v02` membantu memisahkan tuning dan evaluation.
  - laporan HTML dan CSV membuat eksperimen dapat diaudit.
- Secara model:
  - `FLF-LSTM` cocok sebagai model utama `H4`.
  - `FLF-BiLSTM` cocok sebagai model utama `D1`.
  - `ARIMA` tetap menjadi baseline pembanding.
- Secara praktis:
  - model lebih layak dipakai untuk estimasi level/range harga daripada sinyal trading langsung.

### 4.10 Reproducibility dan Artefak Eksperimen

Fungsi subbab:

- Menunjukkan bahwa eksperimen dapat ditelusuri ulang.
- Memudahkan lampiran tesis.

Tabel artefak wajib:

| Kategori | H4 | D1 |
| --- | --- | --- |
| Comparison report | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01.html` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01.html` |
| Summary CSV | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv` |
| ATR relation | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv` |
| ARIMA audit | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_candle_audit.csv` |
| LSTM MAE/ATR | `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html` | `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html` |
| BiLSTM MAE/ATR | `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html` | `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html` |
| ARIMA MAE/ATR | `Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html` | `Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.html` |

Tambahkan juga:

- `agentactivity.md`
- `scripts/status_tvt_v02.sh`
- `results/d1_ohlc/tvt_v02/runbook_d1_tvt_v02_detached.md`
- `bukuThesis/bahan/panduan_workflow_tvt_v02.md`

### 4.11 Kesimpulan Bab

Isi kesimpulan:

1. Tiga metode berhasil diimplementasikan dan dievaluasi:
   - `ARIMA`,
   - `FLF-LSTM`,
   - `FLF-BiLSTM`.
2. Pada `H4`, `FLF-LSTM` menjadi model terbaik berdasarkan `MAE AVG` dan `corr2 AVG HLC`.
3. Pada `D1`, `FLF-BiLSTM` menjadi model terbaik berdasarkan `MAE AVG` dan `corr2 AVG HLC`.
4. Keluarga model `FLF` mengungguli `ARIMA` pada akurasi agregat di kedua timeframe.
5. `ARIMA` tetap penting sebagai baseline dan menunjukkan keterbatasan struktural pada koherensi candle.
6. `Directional Accuracy` harus dibaca sebagai metrik pendukung.
7. Hasil penelitian paling aman ditafsirkan sebagai kemampuan estimasi level/range harga OHLC, bukan sebagai sistem sinyal trading siap pakai.

## C. Daftar Tabel Yang Jangan Sampai Ketinggalan

1. Tabel lingkungan implementasi.
2. Tabel pembagian data `TVT v02` H4.
3. Tabel pembagian data `TVT v02` D1.
4. Tabel konfigurasi final `FLF-LSTM` dan `FLF-BiLSTM`.
5. Tabel ringkasan tuning final.
6. Tabel definisi metrik.
7. Tabel ringkasan hasil H4.
8. Tabel ringkasan hasil D1.
9. Tabel `MAE AVG vs ATR12` H4.
10. Tabel `MAE AVG vs ATR12` D1.
11. Tabel audit candle coherence ARIMA H4.
12. Tabel audit candle coherence ARIMA D1.
13. Tabel sintesis lintas-timeframe.
14. Tabel kinerja arsitektur deep learning.
15. Tabel artefak eksperimen dan reproducibility.

## D. Daftar Gambar atau Grafik Yang Jangan Sampai Ketinggalan

1. Grafik perbandingan mean MAE per komponen H4.
2. Grafik perbandingan mean corr2 per komponen H4.
3. Grafik MAE AVG per fold H4.
4. Grafik corr2 AVG HLC per fold H4.
5. Grafik Directional Accuracy per fold H4.
6. Grafik MAE AVG sebagai persentase ATR12 H4.
7. Grafik frekuensi Error AVG terhadap ATR12 H4.
8. Grafik MAE/ATR all-full H4 untuk `FLF-LSTM`.
9. Grafik MAE/ATR all-full H4 untuk `FLF-BiLSTM`.
10. Grafik MAE/ATR all-full H4 untuk `ARIMA`.
11. Grafik perbandingan mean MAE per komponen D1.
12. Grafik perbandingan mean corr2 per komponen D1.
13. Grafik MAE AVG per fold D1.
14. Grafik corr2 AVG HLC per fold D1.
15. Grafik Directional Accuracy per fold D1.
16. Grafik MAE AVG sebagai persentase ATR12 D1.
17. Grafik frekuensi Error AVG terhadap ATR12 D1.
18. Grafik MAE/ATR all-full D1 untuk `FLF-LSTM`.
19. Grafik MAE/ATR all-full D1 untuk `FLF-BiLSTM`.
20. Grafik MAE/ATR all-full D1 untuk `ARIMA`.
21. Grafik `MAE AVG vs jumlah parameter` untuk model deep learning.
22. Grafik `corr2 AVG HLC vs jumlah parameter` untuk model deep learning.
23. Grafik atau tabel `train loss` dan `validation loss` jika artefak final tersedia.

## E. Catatan Migrasi dari Draft Lama

Bagian lama yang perlu diperbarui:

1. Semua angka `WF72 last5` harus diganti dengan `TVT v02 last3`.
2. Hasil `1D` lama harus diganti dengan hasil terbaru:
   - `ARIMA MAE AVG = 38.3932`
   - `FLF-LSTM MAE AVG = 31.7767`
   - `FLF-BiLSTM MAE AVG = 26.2271`
3. Path lama `FLF_LSTM/results/d1_ohlc/tvt_v02/...` dan `FLF_BILSTM/results/d1_ohlc/tvt_v02/...` tidak dipakai lagi.
4. Path baru `D1` yang benar:
   - `FLF_LSTM/results/tvt_v02/d1_ohlc/...`
   - `FLF_BILSTM/results/tvt_v02/d1_ohlc/...`
5. Narasi lama yang menyebut `D1` sebagai rencana harus diganti menjadi hasil yang sudah selesai.
6. Narasi final harus menyebut:
   - H4: model utama `FLF-LSTM`.
   - D1: model utama `FLF-BiLSTM`.
   - ARIMA: baseline klasik, bukan model utama.
   - DA: metrik pendukung.
   - ATR relation: bukti praktis bahwa error relatif terhadap volatilitas pasar.

## F. Rumusan Narasi Inti Bab

Paragraf inti yang dapat dikembangkan:

Penelitian ini berhasil mengimplementasikan tiga jalur pemodelan prediksi OHLC EUR/USD, yaitu baseline statistik ARIMA, FLF-LSTM, dan FLF-BiLSTM. Dengan desain TVT v02, proses tuning dan evaluasi akhir dipisahkan secara temporal agar hasil final tidak bercampur dengan fold yang digunakan untuk pemilihan konfigurasi. Pada skenario utama H4, FLF-LSTM menjadi model terbaik berdasarkan MAE AVG dan corr2 AVG HLC. Pada validasi lintas-timeframe D1, model terbaik bergeser ke FLF-BiLSTM. Pergeseran ini menunjukkan bahwa keunggulan arsitektur bersifat kontekstual terhadap granularitas waktu. Meskipun demikian, keluarga model FLF konsisten mengungguli ARIMA pada akurasi agregat di kedua timeframe. ARIMA tetap penting sebagai baseline interpretatif, tetapi audit candle coherence menunjukkan keterbatasan struktural karena OHLC diprediksi secara independen. Oleh karena itu, hasil penelitian ini paling kuat dibaca sebagai keberhasilan estimasi level dan range harga OHLC, sedangkan arah body candle dan penggunaan sebagai sinyal trading langsung masih memerlukan pengujian lanjutan.

## G. Checklist Final Sebelum Ditulis ke Naskah Utama

- [ ] Semua angka memakai `TVT v02 last3`, bukan `WF72 last5`.
- [ ] H4 dan D1 dibedakan secara eksplisit.
- [ ] Tuning fold `13-18` dan evaluation fold `19-21` disebut jelas.
- [ ] `train_core`, `validation`, dan `test` dijelaskan.
- [ ] Tiga metode disebut lengkap: `ARIMA`, `FLF-LSTM`, `FLF-BiLSTM`.
- [ ] ARIMA dijelaskan sebagai per-series independent forecasting.
- [ ] FLF dijelaskan sebagai prediksi simultan OHLC.
- [ ] Metrik `MAE`, `corr2`, `DA`, `ATR relation`, dan candle coherence dijelaskan.
- [ ] H4 menyimpulkan `FLF-LSTM` sebagai model utama.
- [ ] D1 menyimpulkan `FLF-BiLSTM` sebagai model utama.
- [ ] DA tidak dijadikan dasar utama pemilihan model.
- [ ] Outlier H4 index `135` dan `226` dibahas.
- [ ] ARIMA invalid candle H4 `91/397` dibahas.
- [ ] ARIMA invalid candle D1 `13/68` dibahas.
- [ ] Keterbatasan `OHLC-only` ditulis eksplisit.
- [ ] Tidak ada klaim trading live, profit, atau sinyal operasional tanpa pengujian tambahan.
- [ ] Semua path artefak di lampiran memakai struktur terbaru.
