# Eksperimen S1 Feature Engineering TVT v02

Folder ini disiapkan untuk eksperimen lanjutan sesuai sub bab J/K pada dokumen:

`bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/Progres1_bab_progress_J__skenario_pengujian_v05_equation_revisi.docx`

## Tujuan

S1 menguji apakah penambahan fitur turunan dari OHLC historis dapat memperbaiki prediksi OHLC satu langkah ke depan pada EUR/USD H4 dan D1. Pembanding utama tetap S0 OHLC-only dengan protokol walk-forward TVT v02 yang sama.

## Isi Folder

- `data/features/h4` dan `data/features/d1`: dataset penuh dengan fitur S1.
- `splits/h4` dan `splits/d1`: fold `train_core`, `validation`, dan `test` yang mengikuti jadwal S0.
- `configs/flf_lstm` dan `configs/flf_bilstm`: tempat konfigurasi model S1.
- `runs`: tempat output training/evaluasi FLF-LSTM dan FLF-BiLSTM.
- `reports`: tempat ringkasan metrik, grafik, dan interpretasi.
- `metadata`: manifest fitur dan manifest dataset hasil build.
- `scripts/build_s1_feature_folds.py`: builder dataset fitur dan fold S1.

## Fitur S1

Input model terdiri dari OHLC dasar ditambah fitur berikut:

`RSI_14, MACD_line, MACD_signal, MACD_hist, range, body, signed_body, upper_shadow, lower_shadow, return_1, log_return, true_range, ATR_14`

Target tetap `open, high, low, close` pada candle berikutnya. Semua fitur dihitung dari candle saat ini dan histori sebelumnya, tanpa memakai informasi masa depan.

## Build Dataset

Dari root proyek:

```powershell
python experiments/s1_feature_engineering_tvt_v02/scripts/build_s1_feature_folds.py
```

Output utama:

- `experiments/s1_feature_engineering_tvt_v02/data/features/h4/eurusd_h4_s1_features.csv`
- `experiments/s1_feature_engineering_tvt_v02/data/features/d1/eurusd_d1_s1_features.csv`
- `experiments/s1_feature_engineering_tvt_v02/splits/h4/foldXX/*.csv`
- `experiments/s1_feature_engineering_tvt_v02/splits/d1/foldXX/*.csv`

Gunakan `fold_schedule_tuning.csv` untuk tuning enam fold terakhir sebelum evaluasi, dan `fold_schedule_evaluation.csv` untuk tiga fold evaluasi akhir.
