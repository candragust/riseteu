## Laporan Penyiapan Dataset dan Split Data TVT v01

### 1. Latar Belakang

Penyiapan dataset ini dilakukan untuk memperbaiki kelemahan pada pipeline sebelumnya, yaitu segmen data yang berperan sebagai `validation` masih sama dengan segmen `test`. Kondisi tersebut menyebabkan data uji ikut memengaruhi proses `EarlyStopping` dan pemilihan konfigurasi model. Untuk menghilangkan masalah tersebut, dataset pada setiap fold disusun ulang menjadi tiga segmen yang terpisah secara kronologis, yaitu `train_core`, `validation`, dan `test`.

Dengan penataan ulang ini, `validation` dipakai untuk memantau `val_loss`, menghentikan training, dan memilih konfigurasi model, sedangkan `test` dipakai hanya untuk evaluasi akhir. Tujuan utama tahap ini adalah menyiapkan fondasi data yang lebih defensible secara metodologis sebelum tuning ulang dan evaluasi model dilakukan kembali.

### 2. Sumber Dataset

Dataset mentah yang dipakai pada penyiapan ini berasal dari dua file utama berikut.

| Timeframe | File sumber | Keterangan |
|---|---|---|
| `4H` | `/home/hduser/jupyter/gust/RisetEU/EURUSD_H4_25Oct17.csv` | data candle `EUR/USD` timeframe 4 jam |
| `1D` | `/home/hduser/jupyter/gust/RisetEU/EURUSD_D1_25Oct17.csv` | data candle `EUR/USD` timeframe harian |

Kedua dataset diparsing dengan format waktu `%Y.%m.%d %H:%M`. Setelah parsing datetime, data dinormalisasi ke kolom `open`, `high`, `low`, dan `close` (`OHLC`) tanpa menambahkan feature engineering tambahan. Pada tahap ini, fokus tetap pada baseline `OHLC-only`.

### 3. Desain Split Data

Split data dilakukan secara kronologis, bukan acak, agar sesuai dengan karakter data deret waktu. Setiap fold dibangun dari tiga blok yang berurutan, yaitu `train_core`, `validation`, dan `test`. Komposisi split yang digunakan adalah sebagai berikut.

| Timeframe | `train_core` | `validation` | `test` | Catatan |
|---|---:|---:|---:|---|
| `4H` | `71 bulan` | `1 bulan` | `1 bulan` | cocok karena jumlah candle per bulan relatif besar |
| `1D` | `69 bulan` | `3 bulan` | `1 bulan` | validation diperpanjang agar jumlah observasi memadai |

Secara metodologis, blok `validation` diambil dari ujung data historis sebelum `test`, sehingga `test` tetap benar-benar berada di masa depan relatif terhadap `train_core` dan `validation`. Dengan desain ini, narasi evaluasi akhir dapat dipertahankan sebagai skema `walk-forward` dengan horizon historis 72 bulan sebelum 1 bulan pengujian, tetapi blok 72 bulan tersebut kini sudah dipisah menjadi data pelatihan inti dan data validasi.

### 4. Implementasi Generator Split

Generator split dibuat pada file berikut:

`/home/hduser/jupyter/gust/RisetEU/split_fold_data_tvt_v01.py`

Script tersebut melakukan empat langkah utama:

1. memuat dataset mentah `4H` atau `1D`,
2. mengidentifikasi dan menormalkan kolom `OHLC`,
3. membangun fold secara kronologis sesuai profil split,
4. menyimpan hasil split per fold ke folder output baru.

Generator ini memakai dua profil bawaan:

- `h4`: `71 + 1 + 1`
- `d1`: `69 + 3 + 1`

Hasil split disimpan terpisah dari artefak eksperimen lama agar tidak mencampur hasil lama dengan hasil kerja ulang yang memakai desain `train/validation/test` yang benar. Pada tahap ini juga ditetapkan dua subset fold yang berbeda fungsi, yaitu:

- **subset tuning**: `10` fold terakhir (`fold 12-21`)
- **subset evaluasi akhir**: `5` fold terakhir (`fold 17-21`)

Pembagian ini dipilih agar optimasi hyperparameter tidak terlalu sempit seperti hanya 5 fold, tetapi juga tidak melebar ke seluruh histori. Dengan 10 fold, tuning masih berfokus pada rezim pasar terbaru dan tetap realistis secara komputasi, sedangkan 5 fold terakhir dipertahankan sebagai dasar pelaporan utama agar hasil komparatif akhir tetap tajam dan konsisten dengan fokus penelitian.

### 5. Hasil Split Timeframe 4H

Untuk timeframe `4H`, generator menghasilkan `21` fold penuh. Fold parsial terakhir dibuang agar semua fold memiliki `validation` dan `test` yang lengkap sesuai horizon kalender yang ditentukan.

Ringkasan umum split `4H` adalah sebagai berikut.

| Ukuran | Nilai |
|---|---|
| Jumlah fold | `21` |
| Rentang fold | `1` s.d. `21` |
| Subset tuning resmi | `10` fold terakhir: `12, 13, 14, 15, 16, 17, 18, 19, 20, 21` |
| Subset evaluasi akhir | `5` fold terakhir: `17, 18, 19, 20, 21` |
| Rentang `train_core_samples` | `9198` s.d. `9222` |
| Rata-rata `train_core_samples` | `9211.05` |
| Rentang `validation_samples` | `114` s.d. `139` |
| Rata-rata `validation_samples` | `129.19` |
| Rentang `test_samples` | `120` s.d. `139` |
| Rata-rata `test_samples` | `130.05` |
| Test pertama | `2024-01-02` s.d. `2024-02-01` |
| Test terakhir | `2025-09-02` s.d. `2025-10-01` |

Ringkasan subset evaluasi akhir `4H` (`5` fold terakhir) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 17 | `2019-05-02 00:00:00` | `2025-04-02 00:00:00` | `2025-05-02 00:00:00` | 9211 | 132 | 126 |
| 18 | `2019-06-03 00:00:00` | `2025-05-02 00:00:00` | `2025-06-02 00:00:00` | 9211 | 126 | 132 |
| 19 | `2019-07-02 00:00:00` | `2025-06-02 00:00:00` | `2025-07-02 00:00:00` | 9211 | 132 | 138 |
| 20 | `2019-08-02 00:00:00` | `2025-07-02 00:00:00` | `2025-08-04 00:00:00` | 9205 | 138 | 126 |
| 21 | `2019-09-02 00:00:00` | `2025-08-04 00:00:00` | `2025-09-02 00:00:00` | 9217 | 126 | 132 |

Secara praktis, hasil ini menunjukkan bahwa validation `4H` sebesar 1 bulan masih memberikan jumlah sampel yang cukup untuk pembacaan `val_loss` dan `EarlyStopping`.

### 6. Hasil Split Timeframe 1D

Untuk timeframe `1D`, generator juga menghasilkan `21` fold penuh. Pada jalur ini, validation diperluas menjadi `3 bulan` karena validation `1 bulan` hanya menghasilkan sekitar `20` observasi trading dan dianggap terlalu tipis untuk mendukung seleksi model yang stabil.

Ringkasan umum split `1D` adalah sebagai berikut.

| Ukuran | Nilai |
|---|---|
| Jumlah fold | `21` |
| Rentang fold | `1` s.d. `21` |
| Subset tuning resmi | `10` fold terakhir: `12, 13, 14, 15, 16, 17, 18, 19, 20, 21` |
| Subset evaluasi akhir | `5` fold terakhir: `17, 18, 19, 20, 21` |
| Rentang `train_core_samples` | `1491` s.d. `1494` |
| Rata-rata `train_core_samples` | `1492.33` |
| Rentang `validation_samples` | `63` s.d. `67` |
| Rata-rata `validation_samples` | `64.81` |
| Rentang `test_samples` | `20` s.d. `24` |
| Rata-rata `test_samples` | `21.71` |
| Test pertama | `2024-01-02` s.d. `2024-02-01` |
| Test terakhir | `2025-09-02` s.d. `2025-10-01` |

Ringkasan subset evaluasi akhir `1D` (`5` fold terakhir) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 17 | `2019-05-02 00:00:00` | `2025-02-03 00:00:00` | `2025-05-02 00:00:00` | 1494 | 64 | 21 |
| 18 | `2019-06-03 00:00:00` | `2025-03-03 00:00:00` | `2025-06-02 00:00:00` | 1492 | 65 | 22 |
| 19 | `2019-07-02 00:00:00` | `2025-04-02 00:00:00` | `2025-07-02 00:00:00` | 1493 | 65 | 23 |
| 20 | `2019-08-02 00:00:00` | `2025-05-02 00:00:00` | `2025-08-04 00:00:00` | 1492 | 66 | 21 |
| 21 | `2019-09-02 00:00:00` | `2025-06-02 00:00:00` | `2025-09-02 00:00:00` | 1492 | 66 | 22 |

Dengan validation `3 bulan`, jumlah observasi validasi pada `1D` meningkat ke kisaran `63-67` candle trading. Ini jauh lebih memadai daripada validation `1 bulan`, sehingga lebih layak dipakai untuk `EarlyStopping` dan seleksi hyperparameter.

### 7. Struktur Output Split

Artefak hasil split disimpan pada dua folder berikut:

- `/home/hduser/jupyter/gust/RisetEU/results/splits/tvt_v01/h4`
- `/home/hduser/jupyter/gust/RisetEU/results/splits/tvt_v01/d1`

Pada setiap fold, file yang dihasilkan adalah:

| File | Fungsi |
|---|---|
| `train_core.csv` | data pelatihan inti |
| `validation.csv` | data validasi untuk `val_loss` dan `EarlyStopping` |
| `test.csv` | data uji akhir |
| `combined.csv` | gabungan ketiga segmen dengan label `segment` |
| `metadata.json` | metadata tanggal dan jumlah sampel |

Selain itu, pada level folder profile tersedia:

| File | Fungsi |
|---|---|
| `fold_schedule.csv` | ringkasan seluruh fold |
| `fold_schedule_last10.csv` | arsip subset 10 fold terakhir |
| `fold_schedule_last12.csv` | arsip subset 12 fold terakhir |
| `fold_schedule_last5.csv` | ringkasan lima fold terakhir |
| `fold_schedule_tuning.csv` | subset resmi untuk tuning hyperparameter (`fold 12-21`) |
| `fold_schedule_evaluation.csv` | subset resmi untuk evaluasi akhir (`fold 17-21`) |
| `fold_scope_tvt_v01.json` | manifest kebijakan subset tuning dan evaluasi |

Dengan struktur ini, proses audit split menjadi lebih mudah karena batas tanggal dan jumlah sampel setiap fold dapat diperiksa langsung tanpa harus menelusuri runner training.

### 8. Kesimpulan

Penyiapan dataset dan split data `TVT v01` telah menghasilkan kerangka fold yang lebih bersih secara metodologis dibanding pipeline sebelumnya. Pada tahap ini, `validation` dan `test` sudah dipisah secara kronologis, sehingga data uji tidak lagi dipakai sebagai dasar `EarlyStopping` maupun seleksi model. Timeframe `4H` menggunakan komposisi `71 + 1 + 1`, sedangkan timeframe `1D` menggunakan komposisi `69 + 3 + 1`, dan keduanya menghasilkan `21` fold penuh. Dari total tersebut, `10` fold terakhir (`12-21`) ditetapkan sebagai subset tuning, sedangkan `5` fold terakhir (`17-21`) ditetapkan sebagai subset evaluasi komparatif akhir.

Dengan demikian, artefak split pada `results/splits/tvt_v01` sudah siap dipakai sebagai fondasi untuk kerja ulang tuning, training, dan evaluasi model `FLF-LSTM` serta `FLF-BiLSTM` pada protokol `train/validation/test` yang lebih defensible secara akademis. Pada skema ini, tuning diarahkan ke 10 fold terakhir (`fold 12-21`), sedangkan evaluasi komparatif akhir diarahkan ke 5 fold terakhir (`fold 17-21`).
