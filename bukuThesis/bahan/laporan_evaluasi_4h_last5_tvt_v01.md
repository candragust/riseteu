## Laporan Evaluasi 4H Last5 TVT v01

### 1. Tujuan

Laporan ini mendokumentasikan rerun evaluasi `4H` pada `5` fold terakhir dengan protokol split `train/validation/test` yang baru. Tujuan utamanya adalah memastikan bahwa evaluasi model tidak lagi memakai segmen `test` sebagai `validation_data`, sehingga `EarlyStopping` dan pemilihan epoch hanya bergantung pada data `validation` yang terpisah secara kronologis.

### 2. Protokol Evaluasi

Evaluasi dilakukan pada subset resmi `5` fold terakhir, yaitu `fold 17-21`, dengan skema berikut:

| Komponen | Nilai |
|---|---|
| Timeframe | `4H` |
| Fold evaluasi | `17, 18, 19, 20, 21` |
| `train_core` | `71 bulan` |
| `validation` | `1 bulan` |
| `test` | `1 bulan` |
| Python runtime | `/home/hduser/miniconda3/envs/test/bin/python` |

Runner yang dipakai:

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/rolling_tvt_lstm_runner_v01.py`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/rolling_tvt_bilstm_runner_v01.py`

Script eksperimen yang dipakai:

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/lstm_flf_experiment_tvt_v01.py`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/bilstm_flf_experiment_tvt_v01.py`

### 3. Hasil FLF-LSTM

Ringkasan hasil `FLF-LSTM` pada `fold 17-21` adalah sebagai berikut.

| Fold | `MAE(avg)` pips | `MAE(open)` | `MAE(high)` | `MAE(low)` | `MAE(close)` |
|---:|---:|---:|---:|---:|---:|
| 17 | `13.0488` | `5.2872` | `12.6485` | `14.9749` | `19.2845` |
| 18 | `11.7243` | `4.9064` | `13.0659` | `11.1420` | `17.7828` |
| 19 | `12.4477` | `5.6235` | `12.5004` | `13.5215` | `18.1452` |
| 20 | `10.6020` | `3.1806` | `12.8245` | `10.9711` | `15.4318` |
| 21 | `9.0176` | `3.3535` | `10.1992` | `9.1173` | `13.4004` |
| **Mean** | **`11.3681`** |  |  |  |  |

Artefak hasil tersimpan pada:

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/tvt_v01/h4_evaluation_last5`

### 4. Hasil FLF-BiLSTM

Ringkasan hasil `FLF-BiLSTM` pada `fold 17-21` adalah sebagai berikut.

| Fold | `MAE(avg)` pips | `MAE(open)` | `MAE(high)` | `MAE(low)` | `MAE(close)` |
|---:|---:|---:|---:|---:|---:|
| 17 | `12.4052` | `4.0970` | `11.8126` | `14.4277` | `19.2835` |
| 18 | `17.5624` | `12.9892` | `19.1429` | `16.3893` | `21.7282` |
| 19 | `21.8592` | `17.7742` | `19.1175` | `23.3095` | `27.2356` |
| 20 | `10.3090` | `3.9808` | `12.5342` | `9.6371` | `15.0838` |
| 21 | `9.3681` | `3.5689` | `10.6180` | `9.7377` | `13.5476` |
| **Mean** | **`14.3008`** |  |  |  |  |

Artefak hasil tersimpan pada:

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/tvt_v01/h4_evaluation_last5`

### 5. Temuan Utama

Pada rerun `4H last5` ini, `FLF-LSTM` memperoleh rerata `MAE(avg) = 11.3681 pips`, sedangkan `FLF-BiLSTM` memperoleh rerata `MAE(avg) = 14.3008 pips`. Dengan demikian, pada protokol split yang telah dipisah menjadi `train_core`, `validation`, dan `test`, `FLF-LSTM` menunjukkan performa yang lebih stabil dan lebih baik daripada `FLF-BiLSTM` pada subset evaluasi akhir `fold 17-21`.

Secara metodologis, hasil ini lebih kuat daripada hasil sebelumnya karena data `test` tidak lagi dipakai sebagai dasar `EarlyStopping`. Konsekuensinya, angka evaluasi baru ini lebih layak dipakai sebagai hasil komparatif `4H` yang bersih secara akademis. Pada saat yang sama, perubahan hasil yang cukup besar pada `FLF-BiLSTM` menunjukkan bahwa model tersebut lebih sensitif terhadap perbaikan protokol validasi dibanding `FLF-LSTM`.

### 6. Kesimpulan

Evaluasi `4H last5` pada protokol `TVT v01` telah berhasil dijalankan penuh untuk `FLF-LSTM` dan `FLF-BiLSTM`. Jalur evaluasi baru ini sudah memisahkan `train_core`, `validation`, dan `test` secara kronologis, serta menghasilkan artefak prediksi dan riwayat training per fold yang dapat diaudit. Pada tahap ini, hasil `FLF-LSTM` lebih baik daripada `FLF-BiLSTM` pada subset evaluasi akhir `fold 17-21`, sehingga jalur `TVT v01` sudah siap dijadikan dasar untuk langkah berikutnya, yaitu tuning ulang pada subset `12` fold resmi dan evaluasi lanjutan pada timeframe `1D`.
