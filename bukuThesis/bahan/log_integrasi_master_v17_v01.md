# Log Integrasi Master v17

Tanggal kerja: `2026-04-23`

## Basis

- Sumber master: `bukuThesis/master_buku_progres_tesis_v16.docx`
- Output baru: `bukuThesis/master_buku_progres_tesis_v17.docx`
- Script integrasi: `bukuThesis/integrate_d1_visuals_into_master_v17.py`

## Artefak 1D yang ditambahkan

### Report detail

- `FLF_LSTM/results/d1_ohlc/mae_atr_wf72_test1_lstm_d1_last5_v02.html`
- `FLF_BILSTM/results/d1_ohlc/mae_atr_wf72_test1_bilstm_d1_last5_v02.html`
- `results/d1_ohlc/index_d1_reports_v02.html`

### Static assets untuk Word

- `FLF_LSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_lstm_d1_v01.png`
- `FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_lstm_d1_v01.png`
- `FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_lstm_d1_v01.png`
- `FLF_BILSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_bilstm_d1_v01.png`
- `FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_bilstm_d1_v01.png`
- `FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_bilstm_d1_v01.png`

## Perubahan pada Bab I

1. Menambahkan `4.5 Visualisasi Hasil Kalkulasi 1D`.
2. Menambahkan `Gambar 14` sampai `Gambar 19` untuk:
   - OHLC dot `1D last5` FLF-BiLSTM
   - OHLC dot `1D last5` FLF-LSTM
   - overlay candle `fold 21` FLF-LSTM
   - error avg vs ATR `fold 21` FLF-LSTM
   - overlay candle `fold 21` FLF-BiLSTM
   - error avg vs ATR `fold 21` FLF-BiLSTM
3. Menambahkan analisis visual `1D` yang konsisten dengan gaya analisis `4H` pada `v15`.
4. Memperluas `5.5 Sintesis Hasil 4H dan 1D` dengan pembacaan visual `fold 21`.

## Angka kunci yang dipakai di naskah

### FLF-LSTM 1D fold 21

- `MAE avg = 31.8096 pips`
- `ATR6 mean = 74.6227 pips`
- `ATR12 mean = 76.3758 pips`
- `MAE avg ≈ 42.63% ATR6`
- `MAE avg ≈ 41.65% ATR12`
- `95.45%` error avg berada di bawah `ATR6`
- `95.45%` error avg berada di bawah `ATR12`
- prediksi arah: `20 bullish`, `2 bearish`
- aktual: `11 bullish`, `11 bearish`

### FLF-BiLSTM 1D fold 21

- `MAE avg = 24.2658 pips`
- `ATR6 mean = 74.6227 pips`
- `ATR12 mean = 76.3758 pips`
- `MAE avg ≈ 32.52% ATR6`
- `MAE avg ≈ 31.77% ATR12`
- `100%` error avg berada di bawah `ATR6`
- `100%` error avg berada di bawah `ATR12`
- prediksi arah: `2 bullish`, `20 bearish`
- aktual: `11 bullish`, `11 bearish`

## Catatan teknis

- `mae_atr_report.py` dipatch agar bisa menghitung `ATR6` dan `ATR12` langsung dari file `OHLC` bila kolom ATR belum tersedia.
- Script generator baru:
  `build_d1_visual_reports_and_assets_v01.py`
- `v17` adalah ekstensi terkontrol dari `v16`; `v16` tidak diubah.
