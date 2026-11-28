## J. PROGRESS PENELITIAN / CAPAIAN PENELITIAN

Tabel 9. Ringkasan capaian penelitian saat ini

| No | Capaian | Status | Artefak utama |
|---|---|---|---|
| 1 | Proposal tesis dan kerangka teori dasar | Selesai | `bukuThesis/propos tesis - candraAgustinus-1225800007- V14Revis.docx` |
| 2 | `EDA` untuk `EUR/USD` timeframe `4H` | Selesai | `EDA/eda_eurusd_h4.md`, `EDA/EDA_Draft_Tesis.docx` |
| 3 | `EDA` untuk `EUR/USD` timeframe `1D` | Selesai | `EDA/eda_eurusd_d1.md`, `EDA/EDA_Draft_Tesis_EURUSD_D1.docx` |
| 4 | Uji stasioneritas `4H` dan `1D` | Selesai | `EDA/stationarity_summary.md`, `EDA/stationarity_summary_d1.md` |
| 5 | Implementasi baseline `ARIMA` | Selesai | `Arima/result/arima_wf72_test1_last5/` |
| 6 | Implementasi `FLF-BiLSTM` lengkap | Selesai | `FLF_BILSTM/eurusd_pipeline_runner.py`, `FLF_BILSTM/rolling_fixed_runner.py`, `FLF_BILSTM/results/` |
| 7 | Implementasi `FLF-LSTM` pembanding | Selesai | `FLF_LSTM/eurusd_lstm_pipeline_runner.py`, `FLF_LSTM/results/` |
| 8 | Tuning hyperparameter kedua model FLF | Selesai | `bukuThesis/optimasi_hyperparameter_flf_bilstm_lstm_eurusd.md` |
| 9 | Report komparatif tiga model pada skenario utama | Selesai | `comparison/comparison_models_wf72_test1_last5.html` |
| 10 | Analisis konvergensi dan residual model | Selesai | `bukuThesis/bahan/analisis_konvergensi_dan_diagnostik_model_wf72_test1_last5.md` |
| 11 | Komparasi final `4H` versus `1D` | Belum final | Baru tahap `EDA` dan kesiapan data |
| 12 | Integrasi final indikator teknikal (`RSI`, `MACD`, `ATR`) | Belum final | Sebagian fitur tersedia, belum menjadi hasil utama tesis |

Secara umum, progres penelitian sudah melewati tahap desain dan telah menghasilkan artefak implementasi yang cukup lengkap. Bagian yang tersisa terutama berkaitan dengan konsolidasi hasil, perluasan skenario `1D`, dan harmonisasi dokumen final.

## K. SKENARIO PENGUJIAN

Tabel 10. Skenario pengujian yang sudah digunakan

| Kode | Skenario | Tujuan | Status |
|---|---|---|---|
| S1 | `Holdout temporal 70:30` pada `EUR/USD 4H` | Tuning awal `FLF-BiLSTM` | Selesai |
| S2 | `Latest-fold holdout 72 bulan / 1 bulan` | Tuning operasional `FLF-LSTM` | Selesai |
| S3 | `Walk-forward fixed 72 bulan train / 1 bulan test`, fold 17-21 | Komparasi utama `ARIMA` vs `FLF-LSTM` vs `FLF-BiLSTM` | Selesai |
| S4 | `EDA` dan uji stasioneritas pada `EUR/USD 1D` | Menyiapkan perluasan eksperimen lintas timeframe | Selesai |
| S5 | Integrasi indikator `RSI`, `MACD`, `ATR` | Perluasan feature engineering | Belum final |

Skenario `S3` diposisikan sebagai skenario utama karena merupakan titik temu yang paling stabil antara kelengkapan artefak, fairness antar model, dan relevansi terhadap kondisi pasar terbaru. Skenario lain tetap penting, tetapi fungsinya saat ini lebih sebagai penopang metodologi dan arah pengembangan berikutnya.
