# Rencana Eksperimen EUR/USD 1D OHLC

## Tujuan

Membangun baseline `EUR/USD 1D` dengan `OHLC-only` yang sebanding dengan eksperimen utama `4H`, sehingga perubahan performa dapat dibaca sebagai efek `timeframe`, bukan efek campuran dari `timeframe` dan `feature engineering`.

## Prinsip Utama

1. Protokol evaluasi tetap `walk-forward 72 bulan train + 1 bulan test + shift 1 bulan`.
2. Pelaporan utama tetap memakai `5 fold terakhir`, agar sejajar dengan eksperimen `4H`.
3. Prosedur tuning tetap `grid search bertahap`, tetapi ruang pencariannya disesuaikan untuk `1D`.
4. Hyperparameter `4H` dipakai sebagai titik awal, bukan sebagai nilai final yang langsung di-copy.
5. Tujuan utama tuning adalah `prediksi terbaik yang tetap stabil`, bukan hanya angka terbaik pada satu fold.

## Struktur Folder

```text
results/
  EURUSD_D1_clean.csv

FLF_LSTM/
  configs/
    d1_ohlc/
      lstm_flf_config_d1_ohlc_base.json
      lstm_flf_config_d1_ohlc_best.json
  results/
    d1_ohlc/
      smoke/
      tuning/
      wf72_test1/
      wf72_test1_last5/
      screenshots/

FLF_BILSTM/
  configs/
    d1_ohlc/
      bilstm_flf_config_d1_ohlc_base.json
      bilstm_flf_config_d1_ohlc_best.json
  results/
    d1_ohlc/
      smoke/
      tuning/
      rolling_train72_test1/
      rolling_train72_test1_last5/
      screenshots/

Arima/
  result/
    d1_ohlc/
      arima_wf72_test1/
      arima_wf72_test1_last5/

comparison/
  d1_ohlc/
    comparison_models_d1_wf72_test1_last5.html
    comparison_lstm_vs_bilstm_d1_wf72_test1_last5.html
  h4_vs_d1/
```

## Data dan Fold

- Sumber data: `EURUSD_D1_25Oct17.csv`
- Target keluaran data bersih: `results/EURUSD_D1_clean.csv`
- Format akhir data: `datetime, open, high, low, close`
- Jumlah fold valid yang terbentuk pada `72/1/1` adalah `21 fold`
- Analisis utama difokuskan pada `fold 17-21`

## Metrik dan Aturan Pemilihan Model

Urutan prioritas pemilihan kandidat:

1. `mean MAE avg pips` paling rendah pada `5 fold terakhir`
2. jika selisih `MAE` antarkandidat sangat tipis, pilih `corr2 avg HLC` yang lebih tinggi
3. jika masih tipis, pilih `Directional Accuracy` yang lebih tinggi
4. jika masih berdekatan, pilih kandidat yang lebih stabil:
   - `std MAE` antar fold lebih rendah
   - gap `train loss` dan `validation loss` lebih kecil
   - epoch terbaik tidak terlalu ekstrem dan tidak menunjukkan overfitting jelas

Makna praktisnya:

- `MAE` tetap metrik utama
- `corr2` membaca `kesesuaian pola`
- `Directional Accuracy` membaca `sensitivitas arah candle`
- stabilitas tetap diperhitungkan agar model final tidak hanya bagus pada satu fold

## Strategi Tuning

Strategi terbaik untuk `1D` adalah `transfer tuning`.

- Konfigurasi terbaik `4H` dipakai sebagai baseline awal
- pencarian dilakukan di sekitar nilai tersebut
- parameter yang paling wajib ditinjau ulang adalah `window`
- parameter kapasitas model juga perlu ditinjau karena sampel `1D` jauh lebih sedikit daripada `4H`

## Baseline 4H Saat Ini

### FLF-LSTM 4H terbaik

- `window = 12`
- `units = 256`
- `activation = relu`
- `lr = 0.0009`
- `epochs = 60`
- `lambda = 0.8`
- `sigma = 0.1`
- `batch = 128`
- `dropout = 0.0`
- `recurrent_dropout = 0.0`
- `l2_reg = 0.0`

### FLF-BiLSTM 4H terbaik

- `window = 12`
- `units = 256`
- `activation = relu`
- `lr = 0.0005`
- `epochs = 50`
- `lambda = 1.0`
- `sigma = 0.05`
- `batch = 128`

## Rencana Tuning FLF-LSTM 1D

### Konfigurasi dasar

- mulai dari konfigurasi `4H` terbaik
- `EarlyStopping` tetap aktif
- `min-test-samples` untuk `1D` diturunkan ke kisaran `15-18`

### Stage 0 - Smoke Check

Tujuan:

- memastikan pipeline `1D` terbaca benar
- memastikan fold `17-21` valid
- memastikan hasil prediksi, history, dan summary keluar tanpa error

Set awal:

- pakai config `4H` terbaik apa adanya
- jalankan hanya `fold 21` lalu `last 5`

### Stage 1 - Window Sweep

Ini stage paling penting karena arti `window` berubah total pada `1D`.

Kandidat:

- `window = 4`
- `window = 6`
- `window = 8`
- `window = 12`

Catatan:

- jika hasil `window = 12` masih dominan, `window = 16` bisa ditambahkan sebagai verifikasi
- hindari `window` terlalu besar pada `1D`, karena test bulanan hanya sekitar `21-23 candle`

### Stage 2 - Units Sweep

Kandidat:

- `units = 128`
- `units = 192`
- `units = 256`

Catatan:

- `1D` memiliki sampel lebih sedikit, jadi kapasitas model yang terlalu besar belum tentu optimal

### Stage 3 - Learning Rate Sweep

Kandidat:

- `lr = 0.0005`
- `lr = 0.0007`
- `lr = 0.0009`

Catatan:

- tetap fokus di sekitar rentang yang sudah terbukti pada `4H`

### Stage 4 - Lambda / Sigma Sweep

Kandidat:

- `lambda = 0.7, sigma = 0.10`
- `lambda = 0.8, sigma = 0.10`
- `lambda = 0.8, sigma = 0.15`
- `lambda = 0.9, sigma = 0.10`

Catatan:

- stage ini menentukan keseimbangan error harga dan struktur candlestick
- ruang pencarian tetap lokal agar tetap efisien dan defensible

### Stage 5 - Batch Sweep

Kandidat:

- `batch = 64`
- `batch = 96`
- `batch = 128`

Catatan:

- pada `1D`, batch yang lebih kecil bisa membantu generalisasi

### Stage 6 - Epoch Ceiling Sweep

Kandidat:

- `epochs = 30`
- `epochs = 40`
- `epochs = 50`

Catatan:

- `EarlyStopping` tetap memutus training jika perbaikan validation loss berhenti
- jadi angka ini adalah ceiling, bukan jumlah epoch pasti

### Stage 7 - Regularization Check

Stage ini bersifat kondisional.

Jalankan hanya jika:

- gap `loss` dan `val_loss` membesar
- hasil antar fold tidak stabil

Kandidat:

- `dropout = 0.0` vs `0.05`
- `l2_reg = 0.0` vs `1e-5`

## Rencana Tuning FLF-BiLSTM 1D

### Konfigurasi dasar

- mulai dari konfigurasi `4H` terbaik
- karena arsitektur lebih kompleks, ruang pencarian dibuat sedikit lebih konservatif

### Stage 0 - Smoke Check

- jalankan config dasar pada `fold 21`
- lanjutkan ke `last 5` jika hasil pipeline stabil

### Stage 1 - Window Sweep

Kandidat:

- `window = 4`
- `window = 6`
- `window = 8`
- `window = 12`

### Stage 2 - Units Sweep

Kandidat:

- `units = 96`
- `units = 128`
- `units = 192`

Catatan:

- dibanding `LSTM`, `BiLSTM` perlu kapasitas yang sedikit lebih hati-hati pada `1D`

### Stage 3 - Learning Rate Sweep

Kandidat:

- `lr = 0.0003`
- `lr = 0.0005`
- `lr = 0.0007`

### Stage 4 - Lambda / Sigma Sweep

Kandidat:

- `lambda = 0.8, sigma = 0.15`
- `lambda = 0.9, sigma = 0.10`
- `lambda = 1.0, sigma = 0.05`

### Stage 5 - Batch Sweep

Kandidat:

- `batch = 32`
- `batch = 64`
- `batch = 96`

### Stage 6 - Epoch Ceiling Sweep

Kandidat:

- `epochs = 30`
- `epochs = 40`
- `epochs = 50`

### Stage 7 - Regularization Check

Jalankan hanya jika tanda overfitting mulai terlihat.

Kandidat:

- `dropout = 0.0` vs `0.05`
- `l2_reg = 0.0` vs `1e-5`

## Urutan Eksekusi yang Direkomendasikan

1. Bersihkan data `1D`
2. Validasi pembentukan `21 fold`
3. Jalankan smoke test `LSTM` dan `BiLSTM`
4. Tuning `FLF-LSTM` lebih dulu
5. Bekukan config terbaik `LSTM`
6. Tuning `FLF-BiLSTM`
7. Jalankan `ARIMA` baseline pada skenario `1D`
8. Generate comparison `ARIMA vs FLF-LSTM vs FLF-BiLSTM`
9. Bandingkan `4H vs 1D`
10. Pilih satu baseline terbaik untuk tahap `feature engineering`

## Kriteria Selesai

Eksperimen baseline `1D OHLC` dianggap selesai jika:

- data bersih `1D` sudah baku
- config terbaik `LSTM` dan `BiLSTM` sudah dibekukan
- hasil `last 5 folds` sudah tersedia
- comparison `1D` sudah jadi
- narasi pembanding `4H vs 1D` sudah bisa ditulis

## Keputusan Akhir

Untuk menghasilkan prediksi terbaik tanpa mengorbankan kekuatan analisis tesis:

- `prioritas berikutnya adalah 1D OHLC-only`
- `prosedur tuning tetap sama, tetapi ruang pencarian disesuaikan`
- `window` menjadi fokus tuning utama
- `feature engineering` baru dilakukan setelah baseline `1D` selesai dan model terbaik terpilih
