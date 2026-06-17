# Inventaris Sumber Bab I Baru (4H dan 1D Setara)

## Status

Bab I lama tidak lagi cukup dipakai sebagai sumber utama karena:

1. versi manual awal masih 4H-sentris,
2. `master_buku_progres_tesis_v18.docx` sudah menjadi dokumen hasil integrasi bertahap,
3. hasil `1D` sekarang sudah cukup lengkap untuk diperlakukan setara dengan `4H`.

Karena itu, Bab I idealnya ditulis ulang dari sumber yang lebih bersih, bukan dari master yang sudah terpatch.

## Rencana kerja

1. Tetapkan satu source-of-truth baru untuk Bab I.
2. Ambil isi dari artefak hasil `4H` dan `1D` yang sudah final.
3. Susun Bab I dengan struktur simetris:
   - optimasi hyperparameter `4H`
   - optimasi hyperparameter `1D`
   - implementasi dan hasil `4H`
   - implementasi dan hasil `1D`
   - sintesis lintas-timeframe
4. Gunakan master hanya sebagai dokumen hasil build, bukan tempat menyusun isi.

## Sumber narasi dan baseline dokumen

### Arsip baseline lama

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/progress_bab-implementasi_dan_hasil_pembahasan_updated.docx`

Catatan:
- ini adalah Bab I lama yang masih ringkas dan dominan `4H`;
- pakai hanya sebagai referensi struktur awal, bukan source aktif.

### Source kerja Bab I yang sekarang paling kaya

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/Progres_bab_implementasi_hasil.docx`

Catatan:
- ini sumber kerja Bab I yang saat ini paling dekat dengan isi nyata repo;
- sudah memuat pembahasan visual `4H`, collapse arah candle, dan caveat `Directional Accuracy`.

### Source markdown yang sudah memuat pengayaan 1D

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/naskah/03_implementasi_hasil.md`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/draft_sisipan_hasil_1d_v01.md`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/draft_I_implementasi_dan_percobaan_hasil_pembahasan.md`

Catatan:
- `03_implementasi_hasil.md` sudah memuat blok `1D`, visual `1D`, dan sintesis `4H-1D`;
- ini kandidat terbaik untuk dijadikan bahan penulisan ulang Bab I berbasis markdown.

### Dokumen analisis pendukung

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/analisis_konvergensi_dan_diagnostik_model_wf72_test1_last5.md`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/analisis_konvergensi_dan_diagnostik_model_wf72_test1_last5.docx`

## Sumber hasil 4H

### Tuning hyperparameter 4H

#### FLF-LSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/best_progression.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage1_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage2_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage3_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage4_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage5_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/stage6_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/lstm_pipeline_wf72_test1/eurusd_lstm_pipeline_summary.html`

#### FLF-BiLSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/best_progression.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage1_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage2_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage3_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage4_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage5_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/stage6_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/eurusd_pipeline/eurusd_pipeline_summary.html`

### Evaluasi utama 4H: walk-forward 72 bulan / 1 bulan / fold 17-21

#### FLF-LSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/wf72_test1_lstm_last5/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/validation_report_wf72_test1_lstm_last5.html`

#### FLF-BiLSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/rolling_train72_test1_last5/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/validation_report_wf72_test1_last5_bilstm.html`

#### ARIMA 4H

- `/home/hduser/jupyter/gust/RisetEU/Arima/result/arima_wf72_test1_last5/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/arima_residual_diagnostics_wf72_test1_last5.html`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/index.html`

### Perbandingan agregat 4H

- `/home/hduser/jupyter/gust/RisetEU/comparison/comparison_models_wf72_test1_last5.html`
- `/home/hduser/jupyter/gust/RisetEU/comparison/comparison_lstm_vs_bilstm_wf72_test1_last5.html`

### Visual utama 4H

#### Diagram arsitektur neural network

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/figures/arsitektur_flf_lstm.svg`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/figures/png/arsitektur_flf_lstm.png`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/figures/arsitektur_flf_bilstm.svg`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/figures/png/arsitektur_flf_bilstm.png`

Catatan:
- dua file ini disiapkan khusus untuk Bab I baru;
- letak idealnya pada subbagian implementasi model `FLF-LSTM` dan `FLF-BiLSTM`, bukan pada bagian tuning.

#### FLF-LSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/wf72_test1_lstm_last5/loss_wf72_test1_lstm_last5.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/wf72_test1_lstm_last5/loss_gradient_wf72_test1_lstm_last5.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/wf72_test1_lstm_last5/ohlc_dot_wf72_test1_lstm_last5_all.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/wf72_test1_lstm/mae_atr_fold21_full.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/screenshots/loss_wf72_test1_lstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/screenshots/ohlc_dot_wf72_test1_last5_lstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/screenshots/mae_atr_fold21_overlay_lstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/screenshots/mae_atr_fold21_error_avg_atr_lstm.png`

#### FLF-BiLSTM 4H

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/loss_wf72_test1_last5_bilstm.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/loss_gradient_wf72_test1_last5_bilstm.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/ohlc_dot_wf72_test1_last5_all_folds.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/mae_atr_wf72_test1_fold21_full.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/screenshots/loss_wf72_test1_last5_bilstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/screenshots/ohlc_dot_wf72_test1_last5_bilstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/screenshots/mae_atr_fold21_overlay_bilstm.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/screenshots/mae_atr_fold21_error_avg_atr_bilstm.png`

## Sumber hasil 1D

### Tuning hyperparameter 1D

#### FLF-LSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/best_progression.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage1_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage2_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage3_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage4_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage5_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage6_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/stage7_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/tuning_v01/eurusd_lstm_d1_pipeline_summary_v01.html`

#### FLF-BiLSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/best_progression.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage1_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage2_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage3_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage4_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage5_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage6_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/stage7_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/tuning_v01/eurusd_bilstm_d1_pipeline_summary_v01.html`

### Evaluasi utama 1D: walk-forward 72 bulan / 1 bulan / fold 17-21

#### FLF-LSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/wf72_test1_last5_v01/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/validation_report_wf72_test1_lstm_d1_last5_v01.html`

#### FLF-BiLSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/wf72_test1_last5_v01/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/validation_report_wf72_test1_bilstm_d1_last5_v01.html`

#### ARIMA 1D

- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/arima_wf72_test1_last5_v01/rolling_fixed_summary.csv`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/arima_wf72_test1_last5_report_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/arima_residual_diagnostics_wf72_test1_last5_d1_v01.html`

### Perbandingan agregat 1D

- `/home/hduser/jupyter/gust/RisetEU/comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01_summary.json`
- `/home/hduser/jupyter/gust/RisetEU/comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01_pairwise.csv`

### Visual utama 1D

#### FLF-LSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/loss_wf72_test1_lstm_d1_last5_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/loss_gradient_wf72_test1_lstm_d1_last5_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/ohlc_dot_wf72_test1_lstm_d1_last5_all_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/mae_atr_wf72_test1_lstm_d1_last5_v02.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_lstm_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_lstm_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_lstm_d1_v01.png`

#### FLF-BiLSTM 1D

- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/loss_wf72_test1_bilstm_d1_last5_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/loss_gradient_wf72_test1_bilstm_d1_last5_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/ohlc_dot_wf72_test1_bilstm_d1_last5_all_v01.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/mae_atr_wf72_test1_bilstm_d1_last5_v02.html`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_bilstm_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_bilstm_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_bilstm_d1_v01.png`

#### ARIMA 1D

- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/mae_atr_wf72_test1_arima_d1_last5_v02.html`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_arima_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/screenshots/mae_atr_fold21_overlay_arima_d1_v01.png`
- `/home/hduser/jupyter/gust/RisetEU/Arima/result/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_arima_d1_v01.png`

## File yang sebaiknya tidak lagi dijadikan sumber utama Bab I

- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/master_buku_progres_tesis_v18.docx`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/master_buku_progres_tesis_v17.docx`
- `/home/hduser/jupyter/gust/RisetEU/bukuThesis/master_buku_progres_tesis_v16.docx`

Alasan:
- ketiganya sudah merupakan hasil integrasi bertahap;
- isi Bab I di sana bukan sumber bersih, tetapi hasil patch dari beberapa script integrasi.

## Posisi khusus master v18

`master_buku_progres_tesis_v18.docx` tetap penting, tetapi fungsinya harus dibatasi sebagai:

1. **audit visual Bab I**, dan
2. **daftar gambar yang perlu dipertahankan** pada Bab I baru.

Jadi, `master_v18` tidak dipakai sebagai sumber narasi utama, tetapi tetap dipakai untuk mengecek apakah semua grafik penting sudah terbawa ke Bab I baru.

### Temuan visual pada master v18

`master_v18` memuat sekitar `20` inline shapes dan sejumlah caption gambar yang relevan untuk Bab I. Gambar-gambar penting yang perlu dipertahankan antara lain:

- `Gambar 3` plot data `EURUSD 4H`
- `Gambar 4` plot data `EURUSD 1D`
- `Gambar 5` diagram sistem kerangka kerja `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`
- `Gambar 6` loss `FLF-BiLSTM 4H`
- `Gambar 7` loss `FLF-LSTM 4H`
- `Gambar 8` OHLC dot `FLF-BiLSTM 4H`
- `Gambar 9` OHLC dot `FLF-LSTM 4H`
- `Gambar 10` overlay candle `FLF-LSTM 4H`
- `Gambar 11` error avg vs `ATR6/ATR12` `FLF-LSTM 4H`
- `Gambar 12` overlay candle `FLF-BiLSTM 4H`
- `Gambar 13` error avg vs `ATR6/ATR12` `FLF-BiLSTM 4H`
- `Gambar 14` OHLC dot `FLF-BiLSTM 1D`
- `Gambar 15` OHLC dot `FLF-LSTM 1D`
- `Gambar 16` overlay candle `FLF-LSTM 1D`
- `Gambar 17` error avg vs `ATR6/ATR12` `FLF-LSTM 1D`
- `Gambar 18` overlay candle `FLF-BiLSTM 1D`
- `Gambar 19` error avg vs `ATR6/ATR12` `FLF-BiLSTM 1D`
- `Gambar 20` OHLC dot `ARIMA 1D`
- `Gambar 21` overlay candle `ARIMA 1D`
- `Gambar 22` error avg vs `ATR6/ATR12` `ARIMA 1D`

### Implikasi praktis

Saat Bab I baru ditulis ulang, checklist visualnya harus mengikuti `master_v18`, yaitu:

- gambar hasil `4H` tetap lengkap,
- gambar hasil `1D` tetap lengkap,
- gambar `ARIMA 1D` tetap dipertahankan,
- tetapi susunan narasinya dibangun ulang dari source yang lebih bersih.

Dengan kata lain, `master_v18` diperlakukan sebagai **visual checklist**, bukan sebagai **source of truth isi Bab I**.

## Rekomendasi source-of-truth berikutnya

Untuk penulisan ulang Bab I, source-of-truth yang paling aman adalah:

1. source naskah baru berbasis markdown, lalu
2. build ke Word setelah struktur final disetujui.

Pilihan file kerja yang disarankan:

- source baru yang akan dibuat: `bukuThesis/naskah/03_implementasi_hasil_dual_tf.md`

Sumber penyusunnya:

- kerangka narasi lama:
  - `/home/hduser/jupyter/gust/RisetEU/bukuThesis/Progres_bab_implementasi_hasil.docx`
  - `/home/hduser/jupyter/gust/RisetEU/bukuThesis/naskah/03_implementasi_hasil.md`
- sisipan `1D`:
  - `/home/hduser/jupyter/gust/RisetEU/bukuThesis/bahan/draft_sisipan_hasil_1d_v01.md`
- artefak hasil final:
  - semua file pada inventaris `4H` dan `1D` di atas
