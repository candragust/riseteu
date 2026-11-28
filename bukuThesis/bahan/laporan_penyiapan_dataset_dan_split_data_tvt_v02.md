## Laporan Penyiapan Dataset dan Split Data TVT v02

### 1. Latar Belakang

Penyiapan dataset `TVT v02` dilakukan untuk dua tujuan sekaligus. Tujuan pertama adalah mempertahankan pemisahan kronologis `train_core`, `validation`, dan `test` agar data uji tidak lagi dipakai untuk `EarlyStopping` maupun seleksi model. Tujuan kedua adalah memperbaiki kebijakan subset fold agar `tuning` dan `evaluasi akhir` tidak saling beririsan. Pada desain sebelumnya, subset tuning dan evaluasi akhir masih overlap di beberapa fold, sehingga hasil evaluasi akhir tidak sepenuhnya independen dari proses seleksi hyperparameter.

Pada `TVT v02`, overlap tersebut dihilangkan. Fold yang dipakai untuk tuning dipisahkan tegas dari fold yang dipakai untuk evaluasi akhir. Dengan demikian, artefak split baru ini lebih layak dijadikan dasar eksperimen yang defensible secara metodologis.

### 2. Sumber Dataset

Dataset mentah yang dipakai tetap berasal dari dua file berikut.

| Timeframe | File sumber | Keterangan |
|---|---|---|
| `4H` | `/home/hduser/jupyter/gust/RisetEU/EURUSD_H4_25Oct17.csv` | data candle `EUR/USD` timeframe 4 jam |
| `1D` | `/home/hduser/jupyter/gust/RisetEU/EURUSD_D1_25Oct17.csv` | data candle `EUR/USD` timeframe harian |

Kedua dataset diparsing dengan format waktu `%Y.%m.%d %H:%M` lalu dinormalisasi ke kolom `open`, `high`, `low`, dan `close` (`OHLC`). Pada tahap ini belum ada penambahan feature engineering baru; fokus tetap pada baseline `OHLC-only`.

### 3. Desain Split Data

Split data dilakukan secara kronologis. Setiap fold dibangun dari tiga blok yang berurutan, yaitu `train_core`, `validation`, dan `test`.

| Timeframe | `train_core` | `validation` | `test` | Catatan |
|---|---:|---:|---:|---|
| `4H` | `71 bulan` | `1 bulan` | `1 bulan` | validation 1 bulan masih cukup karena jumlah candle bulanan relatif besar |
| `1D` | `69 bulan` | `3 bulan` | `1 bulan` | validation diperpanjang agar observasi validasi tidak terlalu tipis |

Di atas struktur dasar tersebut, `TVT v02` menetapkan dua subset fold resmi yang **tidak beririsan**:

- **subset tuning**: `6 fold`, yaitu `fold 13-18`
- **subset evaluasi akhir**: `3 fold`, yaitu `fold 19-21`

Pilihan `6 + 3` ini dipakai sebagai kompromi pragmatis. Enam fold tuning masih memberi cakupan beberapa bulan pasar terbaru untuk seleksi hyperparameter, sedangkan tiga fold terakhir disisihkan sebagai evaluasi akhir yang benar-benar independen.

Secara konseptual, kebijakan ini berarti:

1. `6 fold tuning` dipakai untuk memilih konfigurasi hyperparameter;
2. `3 fold evaluasi akhir` dipakai hanya setelah konfigurasi final dibekukan;
3. hasil pada `3 fold` tersebut tidak ikut memengaruhi proses seleksi hyperparameter.

Dengan demikian, `TVT v02` tidak lagi memosisikan fold evaluasi akhir sebagai bagian dari ruang tuning, tetapi sebagai `holdout folds` yang disisihkan untuk pelaporan hasil final.

### 4. Implementasi Generator Split

Generator split `TVT v02` berada pada file:

`/home/hduser/jupyter/gust/RisetEU/split_fold_data_tvt_v02.py`

Script ini melakukan empat langkah:

1. memuat dataset mentah `4H` atau `1D`,
2. menormalkan kolom `OHLC`,
3. membangun fold lengkap secara kronologis,
4. menyimpan subset tuning dan evaluasi akhir yang non-overlap.

Profil bawaan yang dipakai adalah:

- `h4`: `71 + 1 + 1`
- `d1`: `69 + 3 + 1`

Kebijakan subset `TVT v02` dibentuk dari jendela 9 fold terbaru:

- `6` fold pertama pada jendela itu dipakai untuk tuning,
- `3` fold terakhir dipakai untuk evaluasi akhir.

Dengan total `21` fold lengkap, kebijakan ini secara otomatis menghasilkan:

- tuning `13-18`
- evaluasi akhir `19-21`

Selain itu, generator juga menyimpan `fold_schedule_recent_window.csv`, yaitu jendela `9 fold` terakhir yang menjadi dasar pembentukan kebijakan `6 + 3`. Ini memudahkan audit bila nanti perlu ditelusuri kembali mengapa subset tuning dan evaluasi akhir dipilih dari fold tertentu.

### 4.1 Verifikasi Kebijakan Non-Overlap

Verifikasi subset resmi `TVT v02` dapat diringkas sebagai berikut.

| Komponen | Fold |
|---|---|
| Jendela recent window | `13, 14, 15, 16, 17, 18, 19, 20, 21` |
| Subset tuning | `13, 14, 15, 16, 17, 18` |
| Subset evaluasi akhir | `19, 20, 21` |
| Irisan subset | `kosong` |

Dengan struktur ini, fold evaluasi akhir sepenuhnya berada setelah seluruh fold tuning. Artinya, dari sudut pandang pelaporan, eksperimen akhir tidak lagi menggunakan fold yang sebelumnya sudah dipakai sebagai dasar seleksi konfigurasi model.

### 5. Hasil Split Timeframe 4H

Untuk timeframe `4H`, generator menghasilkan `21` fold penuh. Fold parsial terakhir tetap dibuang agar setiap fold memiliki `validation` dan `test` yang lengkap.

Ringkasan umum split `4H` adalah sebagai berikut.

| Ukuran | Nilai |
|---|---|
| Jumlah fold | `21` |
| Rentang fold | `1` s.d. `21` |
| Subset tuning resmi | `6` fold: `13, 14, 15, 16, 17, 18` |
| Subset evaluasi akhir | `3` fold: `19, 20, 21` |
| Overlap tuning vs evaluasi | `tidak ada` |
| Rentang `train_core_samples` | `9198` s.d. `9222` |
| Rata-rata `train_core_samples` | `9211.05` |
| Rentang `validation_samples` | `114` s.d. `139` |
| Rata-rata `validation_samples` | `129.19` |
| Rentang `test_samples` | `120` s.d. `139` |
| Rata-rata `test_samples` | `130.05` |
| Test pertama | `2024-01-02 00:00:00` s.d. `2024-02-01 20:00:00` |
| Test terakhir | `2025-09-02 00:00:00` s.d. `2025-10-01 20:00:00` |

Ringkasan subset evaluasi akhir `4H` (`fold 19-21`) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 19 | `2019-07-02 00:00:00` | `2025-06-02 00:00:00` | `2025-07-02 00:00:00` | `9211` | `132` | `138` |
| 20 | `2019-08-02 00:00:00` | `2025-07-02 00:00:00` | `2025-08-04 00:00:00` | `9205` | `138` | `126` |
| 21 | `2019-09-02 00:00:00` | `2025-08-04 00:00:00` | `2025-09-02 00:00:00` | `9217` | `126` | `132` |

Secara praktis, validation `4H` sebesar 1 bulan tetap memadai untuk pembacaan `val_loss` dan `EarlyStopping`.

Ringkasan subset tuning `4H` (`fold 13-18`) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 13 | `2019-01-02 00:00:00` | `2024-12-02 00:00:00` | `2025-01-02 00:00:00` | `9217` | `126` | `132` |
| 14 | `2019-02-04 00:00:00` | `2025-01-02 00:00:00` | `2025-02-03 00:00:00` | `9205` | `132` | `120` |
| 15 | `2019-03-04 00:00:00` | `2025-02-03 00:00:00` | `2025-03-03 00:00:00` | `9217` | `120` | `132` |
| 16 | `2019-04-02 00:00:00` | `2025-03-03 00:00:00` | `2025-04-02 00:00:00` | `9211` | `132` | `132` |
| 17 | `2019-05-02 00:00:00` | `2025-04-02 00:00:00` | `2025-05-02 00:00:00` | `9211` | `132` | `126` |
| 18 | `2019-06-03 00:00:00` | `2025-05-02 00:00:00` | `2025-06-02 00:00:00` | `9211` | `126` | `132` |

Tabel ini menunjukkan bahwa tuning `4H` pada `TVT v02` tetap berfokus pada rezim pasar terbaru, tetapi berhenti satu langkah sebelum jendela evaluasi akhir dimulai.

### 6. Hasil Split Timeframe 1D

Untuk timeframe `1D`, generator juga menghasilkan `21` fold penuh.

Ringkasan umum split `1D` adalah sebagai berikut.

| Ukuran | Nilai |
|---|---|
| Jumlah fold | `21` |
| Rentang fold | `1` s.d. `21` |
| Subset tuning resmi | `6` fold: `13, 14, 15, 16, 17, 18` |
| Subset evaluasi akhir | `3` fold: `19, 20, 21` |
| Overlap tuning vs evaluasi | `tidak ada` |
| Rentang `train_core_samples` | `1491` s.d. `1494` |
| Rata-rata `train_core_samples` | `1492.33` |
| Rentang `validation_samples` | `63` s.d. `67` |
| Rata-rata `validation_samples` | `64.81` |
| Rentang `test_samples` | `20` s.d. `24` |
| Rata-rata `test_samples` | `21.71` |
| Test pertama | `2024-01-02 00:00:00` s.d. `2024-02-01 00:00:00` |
| Test terakhir | `2025-09-02 00:00:00` s.d. `2025-10-01 00:00:00` |

Ringkasan subset evaluasi akhir `1D` (`fold 19-21`) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 19 | `2019-07-02 00:00:00` | `2025-04-02 00:00:00` | `2025-07-02 00:00:00` | `1493` | `65` | `23` |
| 20 | `2019-08-02 00:00:00` | `2025-05-02 00:00:00` | `2025-08-04 00:00:00` | `1492` | `66` | `21` |
| 21 | `2019-09-02 00:00:00` | `2025-06-02 00:00:00` | `2025-09-02 00:00:00` | `1492` | `66` | `22` |

Dengan validation `3 bulan`, jalur `1D` tetap memiliki observasi validasi yang cukup untuk seleksi model, meskipun `test 1 bulan` pada timeframe harian relatif kecil.

Ringkasan subset tuning `1D` (`fold 13-18`) adalah sebagai berikut.

| Fold | `train_core_start` | `validation_start` | `test_start` | `train_core_samples` | `validation_samples` | `test_samples` |
|---:|---|---|---|---:|---:|---:|
| 13 | `2019-01-02 00:00:00` | `2024-10-02 00:00:00` | `2025-01-02 00:00:00` | `1493` | `65` | `22` |
| 14 | `2019-02-04 00:00:00` | `2024-11-04 00:00:00` | `2025-02-03 00:00:00` | `1494` | `63` | `20` |
| 15 | `2019-03-04 00:00:00` | `2024-12-02 00:00:00` | `2025-03-03 00:00:00` | `1494` | `63` | `22` |
| 16 | `2019-04-02 00:00:00` | `2025-01-02 00:00:00` | `2025-04-02 00:00:00` | `1494` | `64` | `22` |
| 17 | `2019-05-02 00:00:00` | `2025-02-03 00:00:00` | `2025-05-02 00:00:00` | `1494` | `64` | `21` |
| 18 | `2019-06-03 00:00:00` | `2025-03-03 00:00:00` | `2025-06-02 00:00:00` | `1492` | `65` | `22` |

Tabel ini menunjukkan bahwa tuning `1D` tetap dibatasi pada periode terbaru yang relevan, tetapi dengan validation yang lebih panjang agar jumlah observasi validasi tidak terlalu kecil.

### 7. Struktur Output Split

Artefak split baru disimpan pada:

- `/home/hduser/jupyter/gust/RisetEU/results/splits/tvt_v02/h4`
- `/home/hduser/jupyter/gust/RisetEU/results/splits/tvt_v02/d1`

Pada setiap fold, file yang dihasilkan adalah:

| File | Fungsi |
|---|---|
| `train_core.csv` | data pelatihan inti |
| `validation.csv` | data validasi untuk `val_loss` dan `EarlyStopping` |
| `test.csv` | data uji akhir |
| `combined.csv` | gabungan ketiga segmen dengan label `segment` |
| `metadata.json` | metadata tanggal dan jumlah sampel |

Pada level folder profile tersedia file tambahan berikut.

| File | Fungsi |
|---|---|
| `fold_schedule.csv` | ringkasan seluruh fold |
| `fold_schedule_recent_window.csv` | jendela 9 fold terbaru yang dipakai untuk kebijakan `6 + 3` |
| `fold_schedule_last6.csv` | arsip subset tuning |
| `fold_schedule_last3.csv` | arsip subset evaluasi akhir |
| `fold_schedule_tuning.csv` | subset resmi tuning (`fold 13-18`) |
| `fold_schedule_evaluation.csv` | subset resmi evaluasi akhir (`fold 19-21`) |
| `fold_scope_tvt_v02.json` | manifest kebijakan subset non-overlap |

### 7.1 Artefak Penting untuk Audit

Untuk audit cepat, file yang paling penting adalah:

| File | Fungsi audit |
|---|---|
| `fold_schedule_tuning.csv` | memastikan fold tuning yang benar-benar dipakai runner |
| `fold_schedule_evaluation.csv` | memastikan fold evaluasi akhir yang benar-benar dipakai runner |
| `fold_scope_tvt_v02.json` | memverifikasi kebijakan resmi `6 + 3` dan status `overlap = false` |
| `metadata.json` di tiap fold | memverifikasi tanggal aktual dan jumlah sampel per fold |

Dengan struktur ini, audit split tidak perlu membaca ulang seluruh generator; cukup memeriksa file schedule dan metadata hasil split.

### 8. Kesimpulan

`TVT v02` telah menghasilkan kerangka split yang lebih bersih daripada `TVT v01` karena dua hal. Pertama, `validation` dan `test` tetap dipisahkan secara kronologis pada setiap fold. Kedua, subset tuning dan evaluasi akhir kini tidak lagi beririsan. Timeframe `4H` tetap memakai komposisi `71 + 1 + 1`, sedangkan timeframe `1D` tetap memakai `69 + 3 + 1`, dan keduanya menghasilkan `21` fold penuh.

Dalam kebijakan baru ini:

- tuning resmi diarahkan ke `6 fold` yaitu `13-18`,
- evaluasi akhir diarahkan ke `3 fold` yaitu `19-21`.

Dengan demikian, artefak split pada `results/splits/tvt_v02` sudah siap dipakai sebagai fondasi tuning dan evaluasi akhir yang non-overlap untuk eksperimen berikutnya. Secara metodologis, laporan ini sekarang memuat tiga hal yang paling penting untuk audit: desain split dasar per timeframe, subset tuning dan evaluasi akhir yang eksplisit, serta bukti bahwa keduanya tidak beririsan.
