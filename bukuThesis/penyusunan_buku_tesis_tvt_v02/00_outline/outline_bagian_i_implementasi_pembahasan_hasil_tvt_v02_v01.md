# I. Implementasi dan Pembahasan Hasil

Dokumen ini adalah outline kerja untuk bagian **I. Implementasi dan Pembahasan Hasil** dengan penomoran subbab `I.1`, `I.2`, dan seterusnya. Format ini mengikuti kebutuhan naskah progres yang memakai bagian berhuruf Romawi, bukan format `Bab IV` atau penomoran `4.x`.

Sumber angka utama harus memakai hasil final `TVT v02 last3`. Draft lama `WF72 last5` hanya boleh dipakai sebagai referensi gaya penulisan, bukan sumber angka final.

## Audit Singkat dari Outline Lama

Outline lama sudah mencakup inti implementasi dan hasil, tetapi ada beberapa penyesuaian penting agar naskah tidak tertinggal bagian metodologis:

1. Penomoran perlu diubah dari `4.x` menjadi `I.x`.
2. Judul perlu ditulis sebagai `I. Implementasi dan Pembahasan Hasil`.
3. Perlu ada subbab khusus untuk ruang lingkup dan sumber angka agar pembaca tahu bahwa semua angka memakai `TVT v02 last3`.
4. Perlu eksplisit membedakan `H4` sebagai skenario utama dan `D1` sebagai validasi lintas-timeframe.
5. Perlu ada audit integritas split: tuning fold `13-18`, evaluation fold `19-21`, dan tidak ada pencampuran fold.
6. Perlu memasukkan evaluasi stabilitas arsitektur deep learning, bukan hanya tabel hasil akhir.
7. Perlu mencatat parameter count, standard deviation `MAE AVG`, dan fold wins jika akan membahas arsitektur.
8. Perlu memperjelas bahwa ARIMA residual diagnostics lama `WF72 last5` tidak boleh dipakai sebagai bukti final `TVT v02` kecuali diregenerasi untuk `TVT v02`.
9. Perlu memasukkan audit body direction/bullish-bearish sebagai pendukung, tetapi tidak menjadikannya dasar utama pemilihan model.
10. Perlu memasukkan reproducibility dan daftar artefak final agar naskah mudah diaudit.

## Prinsip Penulisan Bagian I

1. Semua angka hasil memakai `comparison/tvt_v02/...`.
2. Semua path `D1` untuk FLF memakai struktur baru:
   - `FLF_LSTM/results/tvt_v02/d1_ohlc/...`
   - `FLF_BILSTM/results/tvt_v02/d1_ohlc/...`
3. H4 diposisikan sebagai skenario utama.
4. D1 diposisikan sebagai validasi lintas-timeframe.
5. `MAE AVG` dan `corr2 AVG HLC` menjadi dasar utama kesimpulan model.
6. `Directional Accuracy` dipakai sebagai metrik pendukung, bukan dasar tunggal pemilihan model.
7. Hasil dibaca sebagai prediksi level/range OHLC, bukan sebagai sistem sinyal trading live.
8. Feature engineering belum menjadi hasil utama bagian ini; ia hanya boleh muncul sebagai arah pengembangan.

## I.1 Ruang Lingkup Implementasi dan Sumber Angka

Fungsi subbab ini adalah membuka bagian hasil dengan batasan yang jelas.

Isi yang perlu ditulis:

- Penelitian mengimplementasikan prediksi satu langkah ke depan untuk `Open`, `High`, `Low`, dan `Close` pasangan `EUR/USD`.
- Eksperimen utama memakai input `OHLC-only`.
- Model yang dibahas:
  - `ARIMA` sebagai baseline statistik klasik.
  - `FLF-LSTM`.
  - `FLF-BiLSTM`.
- Timeframe yang dibahas:
  - `H4` sebagai skenario utama.
  - `D1` sebagai validasi lintas-timeframe.
- Desain final memakai `TVT v02`:
  - tuning fold `13-18`;
  - evaluation fold `19-21`;
  - angka final dari evaluation `last3`.
- Tekankan bahwa angka lama `WF72 last5` tidak dipakai untuk klaim final.

Narasi inti:

Bagian ini membahas implementasi dan hasil evaluasi tiga pendekatan prediksi OHLC EUR/USD pada desain `TVT v02`. Pemisahan fold tuning dan fold evaluation dilakukan agar konfigurasi model dipilih tanpa menggunakan fold yang kemudian menjadi dasar klaim performa final.

## I.2 Lingkungan Implementasi dan Struktur Pipeline

Fungsi subbab ini adalah menjelaskan kondisi teknis yang membuat eksperimen dapat direplikasi.

Isi wajib:

- Bahasa pemrograman: Python.
- Pustaka utama:
  - TensorFlow/Keras untuk `FLF-LSTM` dan `FLF-BiLSTM`.
  - `statsmodels` untuk `ARIMA`.
  - `pandas`, `numpy`, dan `plotly` untuk data, metrik, dan laporan.
- Lingkungan komputasi:
  - TensorFlow `2.15.1`.
  - GPU terdeteksi: `NVIDIA GeForce GTX 1660 SUPER`.
- Struktur repository:
  - `FLF_LSTM/` untuk jalur `FLF-LSTM`.
  - `FLF_BILSTM/` untuk jalur `FLF-BiLSTM`.
  - `Arima/` untuk jalur `ARIMA`.
  - `results/splits/tvt_v02/` untuk split data.
  - `comparison/tvt_v02/` untuk perbandingan akhir.
- Mekanisme eksekusi dan audit:
  - `scripts/status_tvt_v02.sh`.
  - `scripts/launch_d1_tvt_v02_end_to_end_detached.sh`.
  - `logs/detached/tvt_d1_v02_e2e_full_20260425_083059.log`.
  - `agentactivity.md`.

Tabel wajib:

| Komponen | Isi |
| --- | --- |
| Bahasa | Python |
| Deep learning | TensorFlow/Keras |
| Baseline statistik | statsmodels ARIMA |
| Data dan metrik | pandas, numpy |
| Visual/report | plotly, HTML report |
| Split final | `results/splits/tvt_v02/` |
| Comparison final | `comparison/tvt_v02/` |

## I.3 Dataset, Prapemrosesan, dan Desain Split TVT v02

Fungsi subbab ini adalah menjelaskan data, target prediksi, dan desain evaluasi temporal.

### I.3.1 Dataset dan Target Prediksi

Isi yang perlu ditulis:

- Objek data: `EUR/USD`.
- Timeframe: `H4` dan `D1`.
- Kolom target: `Open`, `High`, `Low`, `Close`.
- Output model:
  - `pred_open`
  - `pred_high`
  - `pred_low`
  - `pred_close`
- Input dibatasi `OHLC-only`.
- Tidak memakai indikator teknikal tambahan pada hasil utama.

### I.3.2 Prapemrosesan dan Pembentukan Fold

Isi yang perlu ditulis:

- Data dibersihkan agar urutan waktu konsisten.
- Split fold disimpan sebagai:
  - `train_core.csv`
  - `validation.csv`
  - `test.csv`
  - `combined.csv`
- `train_core` dipakai untuk training utama.
- `validation` dipakai untuk monitoring/tuning pada model deep learning.
- `test` dipakai untuk evaluasi final tiap fold.

### I.3.3 Split TVT v02 H4

Lokasi split:

- `results/splits/tvt_v02/h4/`

Fold evaluation H4:

| Fold | Train Core | Validation | Test | Train Samples | Val Samples | Test Samples |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 sampai 2025-05-30 | 2025-06-02 sampai 2025-07-01 | 2025-07-02 sampai 2025-08-01 | 9211 | 132 | 138 |
| 20 | 2019-08-02 sampai 2025-07-01 | 2025-07-02 sampai 2025-08-01 | 2025-08-04 sampai 2025-09-01 | 9205 | 138 | 126 |
| 21 | 2019-09-02 sampai 2025-08-01 | 2025-08-04 sampai 2025-09-01 | 2025-09-02 sampai 2025-10-01 | 9217 | 126 | 132 |

Catatan interpretasi:

- H4 memiliki sampel evaluation lebih besar daripada D1.
- H4 menjadi dasar utama kesimpulan model karena jumlah titik uji lebih banyak dan lebih merepresentasikan dinamika intraday.

### I.3.4 Split TVT v02 D1

Lokasi split:

- `results/splits/tvt_v02/d1/`

Fold evaluation D1:

| Fold | Train Core | Validation | Test | Train Samples | Val Samples | Test Samples |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 sampai 2025-04-01 | 2025-04-02 sampai 2025-07-01 | 2025-07-02 sampai 2025-08-01 | 1493 | 65 | 23 |
| 20 | 2019-08-02 sampai 2025-05-01 | 2025-05-02 sampai 2025-08-01 | 2025-08-04 sampai 2025-09-01 | 1492 | 66 | 21 |
| 21 | 2019-09-02 sampai 2025-05-30 | 2025-06-02 sampai 2025-09-01 | 2025-09-02 sampai 2025-10-01 | 1492 | 66 | 22 |

Catatan interpretasi:

- D1 memiliki total sampel evaluation yang lebih kecil.
- Kesimpulan D1 harus dibaca sebagai validasi lintas-timeframe, bukan pengganti hasil utama H4.

### I.3.5 Audit Integritas Split

Bagian ini jangan dilewatkan karena menjadi dasar metodologis `TVT v02`.

Isi wajib:

- Tuning memakai fold `13-18`.
- Evaluation final memakai fold `19-21`.
- Tidak ada fold evaluation yang dipakai untuk memilih hyperparameter.
- Semua model dibandingkan pada fold evaluation yang sama.
- Jika ada selisih jumlah sampel prediksi antar model, jelaskan sebagai akibat kebutuhan windowing model sekuensial.

## I.4 Implementasi Model

Fungsi subbab ini adalah menjelaskan bagaimana tiga model dibangun dan bagaimana outputnya dibandingkan secara adil.

### I.4.1 Implementasi FLF-LSTM

Isi wajib:

- Model menggunakan layer `LSTM`.
- Input berupa window historis OHLC.
- Output berupa empat nilai OHLC secara simultan.
- Loss memakai `Forex Loss Function`.
- Parameter FLF:
  - `lambda` mengatur bobot komponen loss.
  - `sigma` mengatur sensitivitas penalty.
- Jelaskan bahwa FLF-LSTM memodelkan OHLC secara multivariat, berbeda dari ARIMA.

Path implementasi:

- `FLF_LSTM/lstm_flf_experiment_tvt_v01.py`
- `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/eurusd_lstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_runner_v02.py`
- `FLF_LSTM/rolling_tvt_lstm_d1_runner_v02.py`

### I.4.2 Implementasi FLF-BiLSTM

Isi wajib:

- Model menggunakan `Bidirectional(LSTM(...))`.
- Input dan output tetap sama dengan `FLF-LSTM`.
- Tujuan `BiLSTM` adalah pembanding arsitektural terhadap LSTM.
- Jangan menulis bahwa `BiLSTM` otomatis lebih baik; hasil menunjukkan keunggulannya bergantung timeframe.

Path implementasi:

- `FLF_BILSTM/bilstm_flf_experiment_tvt_v01.py`
- `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/eurusd_bilstm_d1_pipeline_runner_tvt_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py`
- `FLF_BILSTM/rolling_tvt_bilstm_d1_runner_v02.py`

### I.4.3 Implementasi ARIMA

Isi wajib:

- ARIMA dipakai sebagai baseline statistik klasik.
- Karena ARIMA univariat, setiap komponen OHLC diprediksi terpisah.
- Ada empat model per fold:
  - `Open`
  - `High`
  - `Low`
  - `Close`
- Pemilihan orde memakai grid berbasis `AIC`.
- Grid final:
  - `p = [0, 1, 2]`
  - `d = [0, 1]`
  - `q = [0, 1, 2]`
- Keterbatasan utama: koherensi candle tidak dijamin karena OHLC diprediksi independen.

Path implementasi:

- `Arima/arima_tvt_runner_v02.py`
- `Arima/arima_ohlc_experiment.py`
- `Arima/generate_arima_html_report.py`

### I.4.4 Output dan Struktur Artefak Model

Isi yang perlu ditulis:

- Setiap model menghasilkan file prediksi per fold.
- Model deep learning menghasilkan `history.csv` untuk membaca loss dan validation loss.
- Laporan perbandingan akhir dibuat di `comparison/tvt_v02/`.
- Laporan `MAE vs ATR` dibuat per model dan per timeframe.

## I.5 Optimasi Hyperparameter

Fungsi subbab ini adalah menjelaskan bagaimana konfigurasi final dipilih.

Isi wajib:

- Tuning dilakukan pada fold `13-18`.
- Evaluation final dilakukan pada fold `19-21`.
- Pemilihan konfigurasi berbasis `MAE avg` hasil tuning.
- Setiap stage tuning disimpan pada `stage*_summary.csv`.
- Progres konfigurasi disimpan pada `best_progression.csv`.
- Pembekuan konfigurasi disimpan pada `audit_finalize_report.md`.

Tabel konfigurasi final:

| Timeframe | Model | Window | Units | Activation | LR | Epochs | Lambda | Sigma | Batch |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10 | 256 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 |
| H4 | FLF-BiLSTM | 12 | 256 | tanh | 0.0003 | 50 | 0.8 | 0.15 | 128 |
| D1 | FLF-LSTM | 4 | 128 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 |
| D1 | FLF-BiLSTM | 4 | 256 | relu | 0.0007 | 50 | 1.0 | 0.05 | 32 |

Tabel ringkasan tuning final:

| Timeframe | Model | Final Selected | Mean MAE AVG Tuning |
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

## I.6 Protokol Evaluasi dan Metrik

Fungsi subbab ini adalah menjelaskan ukuran performa sebelum hasil dibahas.

Metrik wajib:

1. `MAE pips`
   - Metrik utama.
   - Dihitung untuk `Open`, `High`, `Low`, dan `Close`.
   - `MAE AVG` adalah rata-rata empat komponen OHLC.
   - `MAE AVG HLC` adalah rata-rata `High`, `Low`, dan `Close`.
2. `corr2`
   - Kuadrat korelasi Pearson.
   - Dipakai untuk membaca kesesuaian pola.
   - Fokus ringkasan: `corr2 AVG HLC`.
3. `Directional Accuracy`
   - Kesesuaian arah body candle berdasarkan tanda `close - open`.
   - Dipakai sebagai metrik pendukung.
4. `MAE AVG / ATR12`
   - Mengukur error relatif terhadap volatilitas pasar.
   - Harus dibedakan dari frekuensi `Average Absolute Error <= ATR12`.
5. Candle coherence
   - Khusus penting untuk ARIMA.
   - Audit kondisi:
     - `pred_high < pred_low`
     - `pred_open > pred_high`
     - `pred_open < pred_low`
     - `pred_close > pred_high`
     - `pred_close < pred_low`
6. Loss dan validation loss
   - Dipakai untuk membaca konvergensi model FLF.
7. Body direction/bullish-bearish bias
   - Dipakai sebagai pendukung pembacaan `Directional Accuracy`.
   - Tidak dijadikan klaim trading.

Tabel definisi metrik wajib dimasukkan sebelum tabel hasil.

## I.7 Hasil Pengujian H4 TVT v02

Fungsi subbab ini adalah menyajikan hasil utama penelitian.

### I.7.1 Ringkasan Hasil H4

Tabel wajib:

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean corr2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.2175 | 13.9396 | 0.8825 | 50.12% | 21 | 397 |
| FLF-LSTM | 10.5792 | 12.6981 | 0.9120 | 50.00% | 21 | 396 |
| FLF-BiLSTM | 11.3987 | 13.3796 | 0.8931 | 52.21% | 21 | 396 |

Narasi utama:

- `FLF-LSTM` menjadi model terbaik H4 berdasarkan `MAE AVG` dan `corr2 AVG HLC`.
- `FLF-BiLSTM` unggul pada `Directional Accuracy`, tetapi tidak unggul pada error dan kesesuaian pola.
- `ARIMA` tetap penting sebagai baseline interpretatif.

### I.7.2 Perbandingan Per Komponen OHLC H4

Isi wajib:

- Bahas `MAE Open`, `MAE High`, `MAE Low`, dan `MAE Close`.
- Bahas `corr2 Open`, `corr2 High`, `corr2 Low`, dan `corr2 Close`.
- Tekankan bahwa pemenang agregat tidak harus menang semua komponen.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_lstm_metrics.csv`
- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_bilstm_metrics.csv`
- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_metrics.csv`

### I.7.3 Perbandingan Per Fold H4

Tabel ringkas pemenang per fold:

| Fold | Winner MAE AVG | Winner corr2 AVG HLC | Winner DA |
| ---: | --- | --- | --- |
| 19 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 20 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 21 | FLF-LSTM | FLF-LSTM | ARIMA |

Narasi:

- `FLF-LSTM` konsisten menang pada `MAE AVG` dan `corr2 AVG HLC` di semua fold H4.
- `Directional Accuracy` lebih fluktuatif dan tidak selalu sejalan dengan error.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_pairwise.csv`

### I.7.4 Konvergensi dan Visual Prediksi H4

Bagian ini perlu ada agar hasil tidak hanya berupa tabel.

Isi wajib:

- Tampilkan loss/validation loss `FLF-LSTM` H4.
- Tampilkan loss/validation loss `FLF-BiLSTM` H4.
- Tampilkan plot actual vs predicted OHLC gabungan fold `19-21`.
- Jelaskan apakah prediksi mengikuti pola level/range atau hanya mendekati rata-rata.

Artefak:

- `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/loss_h4_tvt_v02_lstm_last3.html`
- `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/loss_h4_tvt_v02_bilstm_last3.html`
- `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/ohlc_dot_h4_tvt_v02_lstm_last3_all.html`
- `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/ohlc_dot_h4_tvt_v02_bilstm_last3_all.html`
- `Arima/result/tvt_v02/h4_evaluation_last3/index.html`

### I.7.5 MAE AVG vs ATR12 H4

Tabel wajib:

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.2175 | 29.5035 | 48.19% | 92.30% | 7.70% |
| FLF-LSTM | 10.5792 | 29.4582 | 35.91% | 97.01% | 2.99% |
| FLF-BiLSTM | 11.3987 | 29.4582 | 38.69% | 96.02% | 3.98% |

Narasi:

- `FLF-LSTM` paling hemat error relatif terhadap ATR12.
- Sebagian besar candle memiliki error rata-rata di bawah ATR12.
- Bagian ini memberi makna praktis terhadap angka MAE.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv`
- `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`
- `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`
- `Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.html`

### I.7.6 Audit Outlier H4

Isi wajib:

- Bahas outlier pada grafik `Error AVG vs ATR`.
- Outlier utama FLF:
  - global index `135`, fold `19`, `2025-08-01 12:00:00`;
  - global index `226`, fold `20`, `2025-08-22 16:00:00`.
- Interpretasi:
  - candle aktual bersifat impulsif;
  - model menghasilkan prediksi lebih halus;
  - model underreact terhadap breakout atau expansion candle.
- Tekankan bahwa outlier bukan bug grafik, tetapi indikasi keterbatasan input `OHLC-only`.

### I.7.7 Audit Candle Coherence ARIMA H4

Tabel wajib:

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 39 |
| 20 | 0 | 26 |
| 21 | 0 | 26 |

Angka utama:

- Total invalid candle: `91/397` atau `22.92%`.
- Tidak ada kasus `pred_high < pred_low`.
- Masalah utama: `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`.

Artefak:

- `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv`

### I.7.8 Kesimpulan H4

Isi:

- `FLF-LSTM` dipilih sebagai model utama H4.
- `FLF-BiLSTM` tetap penting karena menjadi pembanding arsitektural dan unggul DA.
- `ARIMA` tetap diperlukan sebagai baseline statistik klasik.

## I.8 Hasil Pengujian D1 TVT v02

Fungsi subbab ini adalah menguji konsistensi hasil pada timeframe harian.

### I.8.1 Ringkasan Hasil D1

Tabel wajib:

| Model | Mean MAE AVG | Mean MAE AVG HLC | Mean corr2 AVG HLC | Directional Accuracy | Best Fold | Total Samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 38.3932 | 37.1584 | 0.5368 | 42.42% | 21 | 68 |
| FLF-LSTM | 31.7767 | 36.9048 | 0.5499 | 50.07% | 20 | 66 |
| FLF-BiLSTM | 26.2271 | 32.3518 | 0.5963 | 51.66% | 20 | 66 |

Narasi utama:

- Pada D1, model terbaik bergeser ke `FLF-BiLSTM`.
- `FLF-BiLSTM` unggul pada `MAE AVG`, `MAE AVG HLC`, `corr2 AVG HLC`, dan `Directional Accuracy`.
- `FLF-LSTM` tetap mengungguli ARIMA pada MAE dan DA.
- Karena jumlah sampel D1 kecil, kesimpulan D1 harus ditulis lebih hati-hati daripada H4.

### I.8.2 Perbandingan Per Komponen OHLC D1

Isi wajib:

- Bahas apakah keunggulan `FLF-BiLSTM` merata pada `Open`, `High`, `Low`, dan `Close`.
- Bahas komponen yang masih relatif kuat untuk ARIMA jika ada.
- Jangan mengubah DA menjadi klaim operasional.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_lstm_metrics.csv`
- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_bilstm_metrics.csv`
- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_metrics.csv`

### I.8.3 Perbandingan Per Fold D1

Tabel ringkas pemenang per fold:

| Fold | Winner MAE AVG | Winner corr2 AVG HLC | Winner DA |
| ---: | --- | --- | --- |
| 19 | FLF-BiLSTM | FLF-BiLSTM | ARIMA |
| 20 | FLF-BiLSTM | ARIMA | FLF-BiLSTM |
| 21 | FLF-BiLSTM | FLF-BiLSTM | FLF-LSTM dan FLF-BiLSTM |

Narasi:

- `FLF-BiLSTM` menang MAE pada semua fold D1.
- `corr2` pada D1 lebih bervariasi karena sampel evaluation kecil.
- Hasil DA tidak boleh dipakai sendiri untuk memilih model.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_pairwise.csv`

### I.8.4 Konvergensi dan Visual Prediksi D1

Isi wajib:

- Tampilkan loss/validation loss `FLF-LSTM` D1.
- Tampilkan loss/validation loss `FLF-BiLSTM` D1.
- Tampilkan plot actual vs predicted OHLC gabungan fold `19-21`.
- Jelaskan bahwa D1 memiliki sampel lebih sedikit, sehingga visual per fold perlu dibaca hati-hati.

Artefak:

- `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/loss_d1_tvt_v02_lstm_last3.html`
- `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/loss_d1_tvt_v02_bilstm_last3.html`
- `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/ohlc_dot_d1_tvt_v02_lstm_last3_all.html`
- `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/ohlc_dot_d1_tvt_v02_bilstm_last3_all.html`
- `Arima/result/tvt_v02/d1_evaluation_last3/index.html`

### I.8.5 MAE AVG vs ATR12 D1

Tabel wajib:

| Model | MAE AVG | Mean ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 38.3932 | 81.5210 | 47.10% | 98.61% | 1.39% |
| FLF-LSTM | 31.7767 | 81.2892 | 39.09% | 98.55% | 1.45% |
| FLF-BiLSTM | 26.2271 | 81.2892 | 32.26% | 100.00% | 0.00% |

Narasi:

- `FLF-BiLSTM` paling hemat error terhadap ATR12 pada D1.
- Semua titik error `FLF-BiLSTM` berada di bawah ATR12.
- Ini memperkuat kesimpulan `FLF-BiLSTM` sebagai model utama D1.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv`
- `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html`
- `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.html`
- `Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.html`

### I.8.6 Audit Candle Coherence ARIMA D1

Tabel wajib:

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 3 |
| 20 | 0 | 5 |
| 21 | 0 | 5 |

Angka utama:

- Total invalid candle: `13/68` atau `19.12%`.
- Tidak ada kasus `pred_high < pred_low`.
- Masalah sama seperti H4: `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`.

Artefak:

- `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_candle_audit.csv`

### I.8.7 Kesimpulan D1

Isi:

- `FLF-BiLSTM` menjadi model utama D1.
- `FLF-LSTM` tetap kompetitif dan masih lebih baik daripada ARIMA pada MAE.
- ARIMA tetap relevan sebagai baseline, tetapi kalah pada akurasi agregat.

## I.9 Analisis Kinerja Arsitektur Deep Learning

Fungsi subbab ini adalah membahas `FLF-LSTM` dan `FLF-BiLSTM` sebagai arsitektur, bukan hanya sebagai nama model.

### I.9.1 Kapasitas dan Kompleksitas Model

Tabel yang disarankan:

| Timeframe | Model | Params | Window | Units | Activation | Epochs | Batch |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| H4 | FLF-LSTM | 268292 | 10 | 256 | relu | 60 | 96 |
| H4 | FLF-BiLSTM | 536580 | 12 | 256 | tanh | 50 | 128 |
| D1 | FLF-LSTM | 68612 | 4 | 128 | relu | 60 | 96 |
| D1 | FLF-BiLSTM | 536580 | 4 | 256 | relu | 50 | 32 |

Catatan:

- Parameter count dihitung dari arsitektur `InputLayer -> LSTM/Bidirectional LSTM -> Dense(4)` dengan `feature_dim=4`.
- Jika naskah final meminta angka dari `model.summary()`, angka ini perlu diverifikasi ulang dari run final.

### I.9.2 Akurasi, Stabilitas, dan Fold Wins

Tabel yang disarankan:

| Timeframe | Model | MAE AVG | Std MAE AVG | CV MAE AVG | corr2 AVG HLC | DA | MAE/ATR12 | Fold Wins MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10.5792 | 1.9350 | 18.29% | 0.9120 | 50.00% | 35.91% | 3/3 |
| H4 | FLF-BiLSTM | 11.3987 | 1.7339 | 15.21% | 0.8931 | 52.21% | 38.69% | 0/3 |
| D1 | FLF-LSTM | 31.7767 | 7.6512 | 24.08% | 0.5499 | 50.07% | 39.09% | 0/3 |
| D1 | FLF-BiLSTM | 26.2271 | 4.6236 | 17.63% | 0.5963 | 51.66% | 32.26% | 3/3 |

Narasi:

- Pada H4, `FLF-LSTM` lebih akurat walaupun `FLF-BiLSTM` sedikit lebih stabil berdasarkan CV.
- Pada D1, `FLF-BiLSTM` unggul pada akurasi dan stabilitas.
- Keunggulan arsitektur tidak universal; hasil bergantung pada timeframe.

### I.9.3 Generalisasi Tuning ke Evaluation

Isi wajib:

- Bandingkan `mean MAE AVG tuning` dengan `mean MAE AVG evaluation`.
- Jelaskan gap sebagai indikasi apakah konfigurasi tuning tetap kuat pada fold evaluation.
- Jangan menyimpulkan signifikansi statistik kuat karena evaluation hanya tiga fold.

Tabel yang disarankan:

| Timeframe | Model | MAE AVG Tuning | MAE AVG Evaluation | Catatan |
| --- | --- | ---: | ---: | --- |
| H4 | FLF-LSTM | 13.0389 | 10.5792 | Evaluation lebih baik dari tuning |
| H4 | FLF-BiLSTM | 13.6651 | 11.3987 | Evaluation lebih baik dari tuning |
| D1 | FLF-LSTM | 38.1847 | 31.7767 | Evaluation lebih baik dari tuning |
| D1 | FLF-BiLSTM | 30.6850 | 26.2271 | Evaluation lebih baik dari tuning |

### I.9.4 Interpretasi Arsitektural

Isi:

- `BiLSTM` tidak otomatis lebih baik hanya karena lebih kompleks.
- Pada H4, LSTM satu arah lebih efektif untuk level/range agregat.
- Pada D1, BiLSTM lebih efektif untuk MAE, corr2, DA, dan MAE/ATR12.
- Dugaan interpretatif: pola harian D1 mungkin lebih diuntungkan oleh representasi dua arah saat training, tetapi ini harus ditulis sebagai temuan empiris, bukan klaim kausal mutlak.

## I.10 Sintesis Lintas-Timeframe

Fungsi subbab ini adalah menyatukan H4 dan D1.

Tabel wajib:

| Timeframe | Model Terbaik MAE AVG | Model Terbaik corr2 AVG HLC | Model Terbaik DA | Kesimpulan Utama |
| --- | --- | --- | --- | --- |
| H4 | FLF-LSTM | FLF-LSTM | FLF-BiLSTM | FLF-LSTM model utama H4 |
| D1 | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM model utama D1 |

Narasi utama:

- Keunggulan arsitektur bersifat kontekstual terhadap timeframe.
- Keluarga FLF konsisten mengungguli ARIMA pada akurasi agregat.
- ARIMA tetap penting karena interpretatif dan menjadi baseline klasik.
- DA mendukung analisis, tetapi tidak boleh berdiri sendiri.

## I.11 Pembahasan Hasil

Fungsi subbab ini adalah membahas makna angka, bukan mengulang tabel.

### I.11.1 Makna Keunggulan FLF terhadap ARIMA

Isi:

- FLF memprediksi OHLC secara simultan.
- ARIMA memprediksi setiap komponen secara independen.
- Ini menjelaskan mengapa FLF lebih kuat pada agregat OHLC.
- Namun ARIMA tetap berguna sebagai baseline yang transparan.

### I.11.2 Trade-off MAE, corr2, dan Directional Accuracy

Isi:

- MAE adalah dasar utama karena langsung mengukur error pips.
- corr2 membantu membaca kesesuaian pola.
- DA membaca arah body candle, tetapi tidak cukup untuk klaim trading.
- Pada H4, BiLSTM unggul DA tetapi kalah MAE dan corr2.
- Pada D1, BiLSTM unggul semua metrik ringkasan, tetapi sampel lebih kecil.

### I.11.3 Makna MAE terhadap ATR

Isi:

- `MAE AVG / ATR12` memberi konteks volatilitas.
- H4 terbaik: `FLF-LSTM` dengan `35.91%` dari ATR12.
- D1 terbaik: `FLF-BiLSTM` dengan `32.26%` dari ATR12.
- Rasio ini menunjukkan error model relatif kecil dibanding amplitudo pergerakan pasar.

### I.11.4 Outlier dan Shock Candle

Isi:

- Bahas outlier H4 global index `135` dan `226`.
- Hubungkan dengan sifat model neural yang cenderung smooth.
- Jelaskan keterbatasan `OHLC-only` untuk mengantisipasi pergerakan impulsif.

### I.11.5 Koherensi Candle ARIMA

Isi:

- H4: invalid candle `91/397` atau `22.92%`.
- D1: invalid candle `13/68` atau `19.12%`.
- Tidak ada kasus `pred_high < pred_low`.
- Masalah utama adalah `pred_open` dan `pred_close` keluar dari range `[pred_low, pred_high]`.
- Jika output candle valid diperlukan, ARIMA butuh post-processing rule.

### I.11.6 Keterbatasan Penelitian

Wajib dicantumkan:

1. Input masih `OHLC-only`.
2. Evaluation final hanya fold `19-21`.
3. Sampel D1 lebih kecil daripada H4.
4. DA belum cukup kuat untuk dasar operasional.
5. ARIMA memiliki keterbatasan struktural karena prediksi OHLC independen.
6. Model FLF masih underreact pada shock candle.
7. Belum ada transaction cost, spread, slippage, atau strategi live trading.
8. Analisis statistik formal dibatasi karena jumlah fold evaluation hanya tiga.

### I.11.7 Implikasi Penelitian

Isi:

- Secara metodologis, `TVT v02` memperjelas pemisahan tuning dan evaluation.
- Secara model, `FLF-LSTM` cocok sebagai model utama H4 dan `FLF-BiLSTM` cocok sebagai model utama D1.
- Secara praktis, hasil lebih aman dibaca sebagai estimasi level/range harga daripada sinyal transaksi.
- Secara pengembangan, eksperimen feature engineering berikutnya harus dibandingkan dengan baseline `TVT v02 OHLC-only`.

## I.12 Reproducibility dan Artefak Eksperimen

Fungsi subbab ini adalah memastikan hasil dapat ditelusuri ulang.

Tabel artefak wajib:

| Kategori | H4 | D1 |
| --- | --- | --- |
| Comparison report | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01.html` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01.html` |
| Summary CSV | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv` |
| Pairwise fold | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_pairwise.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_pairwise.csv` |
| ATR relation | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv` |
| ARIMA audit | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_candle_audit.csv` |
| LSTM evaluation | `FLF_LSTM/results/tvt_v02/h4_evaluation_last3/` | `FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/` |
| BiLSTM evaluation | `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/` | `FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/` |
| ARIMA evaluation | `Arima/result/tvt_v02/h4_evaluation_last3/` | `Arima/result/tvt_v02/d1_evaluation_last3/` |

Artefak runbook dan audit:

- `agentactivity.md`
- `scripts/status_tvt_v02.sh`
- `scripts/run_d1_tvt_v02_end_to_end.sh`
- `scripts/launch_d1_tvt_v02_end_to_end_detached.sh`
- `scripts/generate_d1_tvt_v02_reports.sh`
- `results/d1_ohlc/tvt_v02/runbook_d1_tvt_v02_detached.md`
- `results/d1_ohlc/tvt_v02/audit_d1_tvt_v02_readiness.md`

Catatan penting:

- Jika ingin membahas residual diagnostics ARIMA untuk `TVT v02`, report residual perlu dibuat ulang khusus `TVT v02 last3`.
- File residual lama `Arima/result/arima_residual_diagnostics_wf72_test1_last5.html` dan `Arima/result/d1_ohlc/arima_residual_diagnostics_wf72_test1_last5_d1_v01.html` tidak boleh dijadikan bukti final `TVT v02`.

## I.13 Kesimpulan Bagian I

Isi kesimpulan:

1. Tiga metode berhasil diimplementasikan dan dievaluasi: `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`.
2. Desain `TVT v02` memisahkan tuning fold `13-18` dan evaluation fold `19-21`.
3. Pada H4, `FLF-LSTM` menjadi model utama berdasarkan `MAE AVG` dan `corr2 AVG HLC`.
4. Pada D1, `FLF-BiLSTM` menjadi model utama berdasarkan `MAE AVG`, `corr2 AVG HLC`, DA, dan `MAE/ATR12`.
5. Keluarga FLF mengungguli ARIMA pada akurasi agregat di kedua timeframe.
6. ARIMA tetap penting sebagai baseline, tetapi memiliki keterbatasan struktural pada koherensi candle.
7. Hasil paling aman ditafsirkan sebagai kemampuan estimasi level/range OHLC, bukan sistem sinyal trading siap pakai.

## Daftar Tabel Wajib

1. Tabel lingkungan implementasi.
2. Tabel split evaluation H4.
3. Tabel split evaluation D1.
4. Tabel konfigurasi final FLF.
5. Tabel ringkasan tuning final.
6. Tabel definisi metrik.
7. Tabel ringkasan hasil H4.
8. Tabel per-fold winner H4.
9. Tabel `MAE AVG vs ATR12` H4.
10. Tabel audit candle coherence ARIMA H4.
11. Tabel ringkasan hasil D1.
12. Tabel per-fold winner D1.
13. Tabel `MAE AVG vs ATR12` D1.
14. Tabel audit candle coherence ARIMA D1.
15. Tabel kapasitas arsitektur deep learning.
16. Tabel stabilitas arsitektur deep learning.
17. Tabel sintesis lintas-timeframe.
18. Tabel artefak reproducibility.

## Daftar Gambar atau Grafik Wajib

1. Loss dan validation loss `FLF-LSTM` H4.
2. Loss dan validation loss `FLF-BiLSTM` H4.
3. Actual vs predicted OHLC `FLF-LSTM` H4.
4. Actual vs predicted OHLC `FLF-BiLSTM` H4.
5. Actual vs predicted OHLC ARIMA H4.
6. MAE/ATR all-full `FLF-LSTM` H4.
7. MAE/ATR all-full `FLF-BiLSTM` H4.
8. MAE/ATR all-full ARIMA H4.
9. Loss dan validation loss `FLF-LSTM` D1.
10. Loss dan validation loss `FLF-BiLSTM` D1.
11. Actual vs predicted OHLC `FLF-LSTM` D1.
12. Actual vs predicted OHLC `FLF-BiLSTM` D1.
13. Actual vs predicted OHLC ARIMA D1.
14. MAE/ATR all-full `FLF-LSTM` D1.
15. MAE/ATR all-full `FLF-BiLSTM` D1.
16. MAE/ATR all-full ARIMA D1.
17. Grafik `MAE AVG` per fold H4 dan D1.
18. Grafik `corr2 AVG HLC` per fold H4 dan D1.
19. Grafik `Directional Accuracy` per fold H4 dan D1.
20. Grafik `MAE AVG vs jumlah parameter` untuk FLF.

## Checklist Final Sebelum Menulis Naskah

- [ ] Judul memakai `I. Implementasi dan Pembahasan Hasil`.
- [ ] Semua subbab memakai format `I.1`, `I.2`, dan seterusnya.
- [ ] Semua angka memakai `TVT v02 last3`.
- [ ] Tidak ada angka final dari `WF72 last5`.
- [ ] H4 dan D1 dipisahkan jelas.
- [ ] Fold tuning `13-18` dan fold evaluation `19-21` disebut jelas.
- [ ] `train_core`, `validation`, dan `test` dijelaskan.
- [ ] Semua model disebut lengkap: `ARIMA`, `FLF-LSTM`, `FLF-BiLSTM`.
- [ ] ARIMA dijelaskan sebagai prediksi independen per komponen.
- [ ] FLF dijelaskan sebagai prediksi simultan OHLC.
- [ ] Metrik `MAE`, `corr2`, DA, ATR relation, dan candle coherence dijelaskan.
- [ ] H4 menyimpulkan `FLF-LSTM` sebagai model utama.
- [ ] D1 menyimpulkan `FLF-BiLSTM` sebagai model utama.
- [ ] DA tidak dijadikan dasar utama pemilihan model.
- [ ] Outlier H4 index `135` dan `226` dibahas.
- [ ] ARIMA invalid candle H4 `91/397` dibahas.
- [ ] ARIMA invalid candle D1 `13/68` dibahas.
- [ ] Keterbatasan `OHLC-only` ditulis eksplisit.
- [ ] Tidak ada klaim profit, live trading, atau sinyal operasional.
- [ ] Path artefak D1 memakai struktur baru `results/tvt_v02/d1_ohlc`.
- [ ] Jika residual diagnostics ARIMA dibahas, report harus versi `TVT v02`, bukan `WF72 last5`.
