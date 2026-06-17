# Manifest Gambar Metodologi TVT v02 Satu Halaman

Dibuat: 2026-04-30 15:46:39

Output:

- `gambar_metodologi_tvt_v02_1halaman_editable.pptx`

Karakter:

- 1 slide widescreen.
- Dibuat dengan `python-pptx`.
- Semua komponen diagram berupa shape/line/text PowerPoint editable.
- Setiap ikon dibuat sebagai 1 objek shape PowerPoint, bukan pecahan garis/sub-komponen.
- Tidak memakai gambar raster.

Ikon editable satu objek yang dibuat dari shape:

- database data EUR/USD
- candlestick OHLC
- timeline split train_core-validation-test
- neural network LSTM/BiLSTM
- chart ARIMA
- metrik/bar chart
- diagnostik/magnifier
- gear optimasi

Isi metodologi:

- TVT v02 last3.
- H4 dan D1.
- ARIMA, FLF-LSTM, FLF-BiLSTM.
- Tuning fold 13-18.
- Evaluasi fold 19-21.
- H4: 71 bulan train_core, 1 bulan validation, 1 bulan test.
- D1: 69 bulan train_core, 3 bulan validation, 1 bulan test.
- H4 final: FLF-LSTM.
- D1 final: FLF-BiLSTM.
- Ruang optimasi lanjutan: fitur volatilitas/teknikal, struktur neural network baru, dan loss/constraint candle.
