# Laporan Desain Grid Optimasi Hyperparameter FLF-LSTM dan FLF-BiLSTM EUR/USD 4H TVT v02

Versi: `v02`  
Tanggal: `24 April 2026`

## 1. Tujuan Dokumen

Dokumen ini merangkum desain grid optimasi hyperparameter untuk eksperimen `EUR/USD 4H` pada skema `TVT v02`. Fokus dokumen ini adalah:

1. menjelaskan ruang kandidat hyperparameter yang diuji;
2. menjelaskan pemisahan antara fold tuning dan fold evaluasi akhir;
3. mendokumentasikan runner baru yang mengarah ke namespace `tvt_v02`;
4. menegaskan bahwa seleksi konfigurasi final memakai `global incumbent`, bukan sekadar pemenang stage terakhir.

Dokumen ini hanya membahas jalur `4H`, karena runner `TVT v02` yang disiapkan pada tahap ini memang diturunkan untuk eksperimen `4H`.

## 2. Ruang Lingkup Eksperimen

| Komponen | Nilai |
| --- | --- |
| Objek data | `EUR/USD 4H` |
| Total fold lengkap | `21 fold` |
| Fold tuning resmi | `fold 13-18` |
| Jumlah fold tuning | `6 fold` |
| Fold evaluasi akhir | `fold 19-21` |
| Jumlah fold evaluasi akhir | `3 fold` |
| Overlap tuning vs evaluasi | `tidak ada` |
| Dokumen scope | `results/splits/tvt_v02/h4/fold_scope_tvt_v02.json` |
| Jadwal tuning | `results/splits/tvt_v02/h4/fold_schedule_tuning.csv` |
| Jadwal evaluasi | `results/splits/tvt_v02/h4/fold_schedule_evaluation.csv` |

Desain ini dipilih untuk menurunkan beban komputasi, menjaga fokus pada rezim pasar terbaru, dan sekaligus menghilangkan overlap antara seleksi hyperparameter dan evaluasi akhir.

## 3. Prinsip Desain Grid

Optimasi hyperparameter pada `TVT v02` tetap memakai `grid search bertahap`. Dalam prosedur ini:

1. satu kelompok hyperparameter diuji pada setiap stage;
2. hyperparameter lain dipertahankan pada baseline aktif;
3. kandidat terbaik dievaluasi dengan `mean MAE(avg) pips` pada seluruh `6 fold tuning`;
4. baseline stage berikutnya ditentukan oleh `global incumbent terbaik sejauh ini`.

Pendekatan ini sengaja dipilih sebagai kompromi antara transparansi dan biaya komputasi. Ruang kandidat tetap terbuka untuk diaudit, tetapi jumlah job tidak membesar seperti `full exhaustive grid search`.

## 4. Fungsi Objektif dan Aturan Seleksi

Ringkasan metrik per kandidat tetap sama:

| Metrik agregasi | Definisi |
| --- | --- |
| `fold_count` | jumlah fold yang berhasil dijalankan |
| `mae_avg_pips` | rerata `MAE(avg)` dalam satuan pips pada seluruh fold tuning |
| `mae_avg_std_pips` | simpangan baku `MAE(avg)` antarfold |
| `mae_open_pips`, `mae_high_pips`, `mae_low_pips`, `mae_close_pips` | rerata MAE per komponen OHLC |

Aturan seleksi pada `TVT v02` adalah:

1. tentukan `stage best`, yaitu kandidat dengan `mean mae_avg_pips` terkecil pada stage aktif;
2. bandingkan `stage best` dengan `global incumbent`;
3. jika `stage best` lebih buruk, baseline `carry_forward` dari incumbent sebelumnya;
4. konfigurasi final diambil dari `global incumbent`, bukan otomatis dari stage terakhir.

Perubahan ini penting karena pada desain sebelumnya konfigurasi final dapat memburuk bila pemenang stage terakhir ternyata lebih lemah daripada kandidat terbaik yang ditemukan pada stage lebih awal.

## 5. Baseline Konfigurasi Awal

Baseline awal masih diambil dari konfigurasi `4H` yang sudah ada.

### 5.1 FLF-LSTM

File baseline:

`FLF_LSTM/lstm_flf_config_h4_tvt_v02_base.json`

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

`FLF_BILSTM/bilstm_flf_config_h4_tvt_v02_base.json`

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

## 6. Desain Grid FLF-LSTM 4H TVT v02

Sumber runner:

`FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py`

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
| Jika dievaluasi pada `6 fold tuning` | `96 fold-run` |
| Kombinasi penuh ekuivalen | `3 × 2 × 3 × 3 × 2 × 3 = 324 job` |
| Fold-run bila exhaustive | `1944 fold-run` |
| Penghematan beban komputasi | sekitar `95.06%` lebih sedikit dibanding exhaustive grid |

## 7. Desain Grid FLF-BiLSTM 4H TVT v02

Sumber runner:

`FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py`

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
| Jika dievaluasi pada `6 fold tuning` | `114 fold-run` |
| Kombinasi penuh ekuivalen | `3 × 3 × 5 × 3 × 2 × 3 = 810 job` |
| Fold-run bila exhaustive | `4860 fold-run` |
| Penghematan beban komputasi | sekitar `97.65%` lebih sedikit dibanding exhaustive grid |

## 8. Runner dan Output Namespace Baru

Runner yang disiapkan untuk `TVT v02` adalah:

| Komponen | Path |
| --- | --- |
| Runner tuning LSTM 4H | `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py` |
| Runner tuning BiLSTM 4H | `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py` |
| Runner evaluasi/fold execution LSTM 4H | `FLF_LSTM/rolling_tvt_lstm_runner_v02.py` |
| Runner evaluasi/fold execution BiLSTM 4H | `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py` |

Default output yang dituju runner tersebut adalah:

| Artefak | Path |
| --- | --- |
| Hasil tuning LSTM | `FLF_LSTM/results/tvt_v02/lstm_pipeline_h4_tuning_last6` |
| Hasil tuning BiLSTM | `FLF_BILSTM/results/tvt_v02/bilstm_pipeline_h4_tuning_last6` |
| Evaluasi akhir LSTM | `FLF_LSTM/results/tvt_v02/h4_evaluation_last3` |
| Evaluasi akhir BiLSTM | `FLF_BILSTM/results/tvt_v02/h4_evaluation_last3` |

Dengan pemisahan namespace ini, artefak `TVT v01` tetap aman dan tidak tercampur dengan eksperimen `TVT v02`.

## 9. Posisi Desain Grid dalam Alur Eksperimen

Urutan kerja yang benar untuk `TVT v02` adalah:

1. menyiapkan split `TVT v02` non-overlap;
2. menjalankan tuning pada `fold 13-18`;
3. membekukan konfigurasi final dari `global incumbent`;
4. menjalankan evaluasi akhir pada `fold 19-21`;
5. baru setelah itu membuat comparison akhir.

Dengan struktur ini, fold evaluasi akhir benar-benar berada di luar proses seleksi hyperparameter.

## 10. Artefak Acuan

| Jenis artefak | Path |
| --- | --- |
| Scope fold | `results/splits/tvt_v02/h4/fold_scope_tvt_v02.json` |
| Jadwal tuning | `results/splits/tvt_v02/h4/fold_schedule_tuning.csv` |
| Jadwal evaluasi | `results/splits/tvt_v02/h4/fold_schedule_evaluation.csv` |
| Runner tuning LSTM | `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py` |
| Runner tuning BiLSTM | `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py` |
| Runner evaluasi LSTM | `FLF_LSTM/rolling_tvt_lstm_runner_v02.py` |
| Runner evaluasi BiLSTM | `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py` |

## 11. Kesimpulan

Desain grid `TVT v02` mempertahankan struktur stage-wise yang sudah ada, tetapi memindahkan eksperimen ke kebijakan fold yang lebih ringan dan lebih bersih: `6 fold tuning` pada `13-18` dan `3 fold evaluasi akhir` pada `19-21`. Selain itu, runner `TVT v02` sekarang diarahkan ke namespace hasil baru dan memakai logika `global incumbent`, sehingga konfigurasi final tidak lagi ditentukan secara naif oleh pemenang stage terakhir.

Dengan demikian, `TVT v02` siap dipakai sebagai jalur eksperimen baru yang non-overlap dan lebih defensible untuk tuning `4H`.
