# Laporan Desain Grid Optimasi Hyperparameter FLF-LSTM dan FLF-BiLSTM EUR/USD 4H TVT v01

Versi: `v01`  
Tanggal: `24 April 2026`

## 1. Tujuan Dokumen

Dokumen ini merangkum desain grid optimasi hyperparameter yang digunakan untuk eksperimen `EUR/USD 4H` pada skema `TVT v01`. Fokus dokumen ini adalah menjelaskan:

1. ruang kandidat hyperparameter yang diuji;
2. alasan penggunaan grid search bertahap;
3. pemisahan fold tuning dan fold evaluasi akhir;
4. status eksekusi eksperimen per `24 April 2026`.

Dokumen ini disusun sebagai referensi kerja yang lebih spesifik daripada dokumen optimasi hyperparameter sebelumnya, karena desain yang dipakai di sini sudah mengikuti keputusan akhir eksperimen, yaitu `tuning pada 10 fold terakhir` dan `evaluasi akhir pada 5 fold terakhir`.

## 2. Ruang Lingkup Eksperimen

| Komponen | Nilai |
| --- | --- |
| Objek data | `EUR/USD 4H` |
| File data bersih | `results/EURUSD_H4_clean.csv` |
| Total fold lengkap | `21 fold` |
| Fold tuning resmi | `fold 12-21` |
| Jumlah fold tuning | `10 fold` |
| Fold evaluasi akhir | `fold 17-21` |
| Jumlah fold evaluasi akhir | `5 fold` |
| Dokumen scope | `results/splits/tvt_v01/h4/fold_scope_tvt_v01.json` |
| Jadwal tuning | `results/splits/tvt_v01/h4/fold_schedule_tuning.csv` |
| Jadwal evaluasi | `results/splits/tvt_v01/h4/fold_schedule_evaluation.csv` |

Kebijakan ini dipilih agar proses tuning tetap cukup kaya secara temporal, tetapi tidak terlalu berat secara komputasi. Dengan desain ini, model dituning pada segmen pasar yang lebih dekat dengan periode evaluasi akhir, sehingga tetap relevan dengan karakter pasar terbaru.

## 3. Prinsip Desain Grid

Desain optimasi hyperparameter pada eksperimen ini memakai `prosedur grid search bertahap`. Dalam prosedur ini:

1. satu kelompok hyperparameter diuji pada setiap stage;
2. hyperparameter lain dipertahankan pada baseline aktif;
3. kandidat terbaik dalam satu stage menjadi baseline untuk stage berikutnya;
4. penilaian kandidat dilakukan dengan `mean MAE(avg) pips` pada seluruh `10 fold tuning`;
5. urutan temporal data dipertahankan karena seluruh kandidat menggunakan fold schedule yang sama.

Secara metodologis, pendekatan ini dipilih karena lebih realistis dibanding `full exhaustive grid search`. Bila seluruh kombinasi diuji secara penuh, ruang eksperimen menjadi terlalu besar. Karena itu, desain ini lebih tepat dipahami sebagai `staged local search over a predefined grid`, bukan pencarian optimum global yang lengkap.

## 4. Fungsi Objektif dan Kriteria Pemilihan

Implementasi runner `tvt_v01` menggunakan ringkasan berikut untuk setiap kandidat:

| Metrik agregasi | Definisi |
| --- | --- |
| `fold_count` | jumlah fold yang berhasil dijalankan |
| `mae_avg_pips` | rerata `MAE(avg)` dalam satuan pips pada seluruh fold tuning |
| `mae_avg_std_pips` | simpangan baku `MAE(avg)` antarfold |
| `mae_open_pips`, `mae_high_pips`, `mae_low_pips`, `mae_close_pips` | rerata MAE per komponen OHLC |

Kandidat terbaik di dalam satu stage dipilih dengan aturan sederhana:

1. kandidat dengan `mean mae_avg_pips` paling kecil dipilih sebagai pemenang stage;
2. pemenang stage diteruskan sebagai baseline stage berikutnya.

Catatan implementasi penting:

- runner saat ini `tidak` menyimpan `global incumbent` lintas-stage secara terpisah;
- akibatnya, bila pemenang stage berikutnya lebih buruk daripada pemenang stage sebelumnya, runner tetap meneruskan pemenang stage terbaru sebagai baseline;
- dengan demikian, output `best_progression.csv` adalah `best per stage`, bukan jaminan `best global so far`.

## 5. Baseline Konfigurasi Awal

Sebelum tuning `TVT v01` dijalankan, kedua model memakai baseline awal yang diambil dari konfigurasi `4H` yang sudah ada.

### 5.1 FLF-LSTM

File baseline:

`FLF_LSTM/lstm_flf_config_wf72_test1_best.json`

| Hyperparameter | Nilai awal |
| --- | --- |
| `window` | `12` |
| `units` | `256` |
| `activation` | `relu` |
| `lr` | `0.0009` |
| `epochs` | `60` |
| `lambda_coef` | `0.8` |
| `sigma_coef` | `0.1` |
| `batch` | `128` |

### 5.2 FLF-BiLSTM

File baseline:

`FLF_BILSTM/temp_wf72_test1_bilstm_last5_config.json`

| Hyperparameter | Nilai awal |
| --- | --- |
| `window` | `12` |
| `units` | `256` |
| `activation` | `relu` |
| `lr` | `0.0007` |
| `epochs` | `50` |
| `lambda_coef` | `0.8` |
| `sigma_coef` | `0.15` |
| `batch` | `128` |

## 6. Desain Grid FLF-LSTM 4H TVT v01

Sumber runner:

`FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v01.py`

| Stage | Fokus | Kandidat |
| --- | --- | --- |
| 1 | Window sweep | `window ∈ {10, 12, 14}` |
| 2 | Units sweep | `units ∈ {224, 256}` |
| 3 | Learning rate sweep | `(activation=relu, lr) ∈ {(0.0005), (0.0007), (0.0009)}` |
| 4 | Lambda / sigma sweep | `(lambda, sigma) ∈ {(0.8,0.15), (0.9,0.1), (0.8,0.1)}` |
| 5 | Batch size sweep | `batch ∈ {96, 128}` |
| 6 | Epoch sweep | `epochs ∈ {40, 50, 60}` |

Jumlah job stage-wise untuk `FLF-LSTM`:

| Komponen | Nilai |
| --- | --- |
| Jumlah kandidat seluruh stage | `16 job` |
| Jika dievaluasi pada `10 fold tuning` | `160 fold-run` |
| Kombinasi penuh ekuivalen | `3 × 2 × 3 × 3 × 2 × 3 = 324 job` |
| Fold-run bila exhaustive | `3240 fold-run` |
| Penghematan beban komputasi | sekitar `95.06%` lebih sedikit dibanding exhaustive grid |

## 7. Desain Grid FLF-BiLSTM 4H TVT v01

Sumber runner:

`FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v01.py`

| Stage | Fokus | Kandidat |
| --- | --- | --- |
| 1 | Window sweep | `window ∈ {12, 16, 20}` |
| 2 | Units sweep | `units ∈ {128, 200, 256}` |
| 3 | Activation + learning rate sweep | `(activation, lr) ∈ {(tanh,0.0001), (tanh,0.0003), (relu,0.0003), (relu,0.0005), (relu,0.0007)}` |
| 4 | Lambda / sigma sweep | `(lambda, sigma) ∈ {(0.8,0.15), (0.9,0.1), (1.0,0.05)}` |
| 5 | Batch size sweep | `batch ∈ {64, 128}` |
| 6 | Epoch sweep | `epochs ∈ {30, 39, 50}` |

Jumlah job stage-wise untuk `FLF-BiLSTM`:

| Komponen | Nilai |
| --- | --- |
| Jumlah kandidat seluruh stage | `19 job` |
| Jika dievaluasi pada `10 fold tuning` | `190 fold-run` |
| Kombinasi penuh ekuivalen | `3 × 3 × 5 × 3 × 2 × 3 = 810 job` |
| Fold-run bila exhaustive | `8100 fold-run` |
| Penghematan beban komputasi | sekitar `97.65%` lebih sedikit dibanding exhaustive grid |

## 8. Status Eksekusi Aktual per 24 April 2026

### 8.1 FLF-LSTM

Folder output aktif:

`FLF_LSTM/results/tvt_v01/lstm_pipeline_h4_tuning_last10`

Status yang sudah terkonfirmasi:

| Stage | Status | Catatan |
| --- | --- | --- |
| Stage 1 | selesai | `stage1_summary.csv` tersedia |
| Stage 2 | selesai | `stage2_summary.csv` tersedia |
| Stage 3 | belum dijalankan pada sesi ini | menjadi next step eksperimen |
| Stage 4 | belum | belum ada artefak stage |
| Stage 5 | belum | belum ada artefak stage |
| Stage 6 | belum | belum ada artefak stage |

Ringkasan hasil yang sudah ada:

| Stage | Pemenang stage | Mean `MAE(avg)` pips |
| --- | --- | --- |
| Stage 1 | `window=12` | `12.5685` |
| Stage 2 | `units=256` | `12.7610` |

Interpretasi awal:

- `window=12` menjadi kandidat terbaik pada stage 1 untuk `10 fold tuning`;
- pada stage 2, `units=256` tetap lebih baik daripada `units=224`;
- namun skor stage 2 lebih buruk daripada skor stage 1, sehingga ini menegaskan catatan bahwa runner menyimpan `best per stage`, bukan `global incumbent`.

### 8.2 FLF-BiLSTM

Folder output yang direncanakan:

`FLF_BILSTM/results/tvt_v01/bilstm_pipeline_h4_tuning_last10`

Status saat audit ini dilakukan:

| Komponen | Status |
| --- | --- |
| Runner `tvt_v01` | tersedia |
| Jadwal tuning 10 fold | tersedia |
| Folder output tuning `last10` | belum ditemukan |
| Stage summary | belum tersedia |

Artinya, desain grid `BiLSTM` untuk `TVT v01` sudah siap secara metodologis dan implementatif, tetapi jejak eksekusi tuning `last10` belum tercatat di workspace pada saat audit ini dilakukan.

## 9. Posisi Desain Grid dalam Alur Eksperimen

Desain grid ini menempati urutan kerja berikut:

1. menyiapkan data `EUR/USD 4H` dan split `TVT v01`;
2. menjalankan smoke/evaluation awal untuk memastikan pipeline berjalan;
3. menjalankan tuning `10 fold terakhir` dengan grid bertahap;
4. membekukan konfigurasi terbaik yang dipilih untuk tiap model;
5. mengevaluasi model final pada `5 fold terakhir` (`fold 17-21`);
6. baru setelah itu membandingkan `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM` pada evaluasi akhir.

Dengan struktur ini, `tuning` dan `evaluasi akhir` dipisahkan secara jelas sehingga hasil evaluasi akhir tidak tercampur dengan proses seleksi hyperparameter.

## 10. Artefak Acuan

| Jenis artefak | Path |
| --- | --- |
| Scope fold | `results/splits/tvt_v01/h4/fold_scope_tvt_v01.json` |
| Jadwal tuning | `results/splits/tvt_v01/h4/fold_schedule_tuning.csv` |
| Jadwal evaluasi | `results/splits/tvt_v01/h4/fold_schedule_evaluation.csv` |
| Runner tuning LSTM | `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v01.py` |
| Runner tuning BiLSTM | `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v01.py` |
| Evaluasi akhir LSTM | `FLF_LSTM/results/tvt_v01/h4_evaluation_last5` |
| Evaluasi akhir BiLSTM | `FLF_BILSTM/results/tvt_v01/h4_evaluation_last5` |
| Hasil tuning LSTM | `FLF_LSTM/results/tvt_v01/lstm_pipeline_h4_tuning_last10` |
| Handover sesi lama | `bukuThesis/handover_hyperparameter_chat.md` |

## 11. Kesimpulan

Desain grid optimasi hyperparameter `TVT v01` untuk `EUR/USD 4H` telah didefinisikan secara jelas untuk dua model utama, yaitu `FLF-LSTM` dan `FLF-BiLSTM`. Desain ini menggunakan `10 fold terakhir` sebagai ruang tuning resmi dan `5 fold terakhir` sebagai ruang evaluasi akhir, sehingga pembagian antara seleksi konfigurasi dan pengujian komparatif tetap terjaga. Secara metodologis, penggunaan `grid search bertahap` memberi keseimbangan antara transparansi, kontrol komputasi, dan validitas temporal.

Pada saat laporan ini dibuat, tuning `FLF-LSTM` sudah berjalan sampai `Stage 2`, sedangkan tuning `FLF-BiLSTM` baru siap pada level desain dan runner. Karena itu, langkah eksperimen yang paling tepat setelah dokumen ini adalah melanjutkan `Stage 3 - Learning Rate Sweep` untuk `FLF-LSTM`, lalu menjalankan tuning `BiLSTM` dengan desain grid yang sudah disusun.
