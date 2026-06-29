# Terminologi Laporan Tesis

Daftar ini dipakai sebagai rujukan kosa kata singkat agar istilah laporan konsisten dan tetap ilmiah.

## Istilah Utama

| Istilah | Padanan pendek |
| --- | --- |
| Eksperimen | eksperimen |
| Desain eksperimen | desain eksperimen |
| Fold | fold |
| Subset tuning | subset tuning |
| Subset evaluasi akhir | subset evaluasi akhir |
| Baseline | baseline |
| Baseline statistik klasik | baseline statistik |
| Deep learning | deep learning |
| Model neural | model neural |
| Timeframe | kerangka waktu |
| Lintas-timeframe | lintas-kerangka waktu |
| Time series forecasting | prediksi deret waktu |
| Candlestick | candlestick |
| Candle | candle |
| Candle coherence | candle coherence |
| Invalid candle | invalid candle |
| Outlier | outlier |
| Shock candle | shock candle |
| Expansion candle | expansion candle |
| Underreaction | underreaction |
| Range candle | range candle |
| Body candle | body candle |
| Residual | residual |
| Diagnostik residual | diagnostik residual |
| Grid search | grid search |
| Hyperparameter | hiperparameter |
| Final config | konfigurasi akhir |
| Evaluation | evaluasi |
| Final evaluation | evaluasi akhir |
| Training | pelatihan |
| Validation | validasi |
| Test | uji |
| Report | laporan |
| Artifact | luaran |
| Workflow | alur kerja |
| Pipeline | pipeline pemodelan |

## Metrik

| Istilah | Padanan pendek |
| --- | --- |
| MAE | MAE |
| MAE AVG | MAE AVG |
| MAE AVG HLC | MAE AVG HLC |
| R² | R² |
| R² AVG HLC | R² AVG HLC |
| Directional Accuracy | Directional Accuracy / DA |
| ATR12 | ATR12 |
| Error AVG vs ATR | Error AVG vs ATR |
| Ljung-Box | Ljung-Box |
| Lag-1 autocorrelation | autokorelasi lag-1 |
| Bias mean | rerata bias |
| Standard deviation | simpangan baku |
| Coefficient of variation | koefisien variasi |

## Padanan Analisis

| Hindari | Pakai |
| --- | --- |
| Muara H4 | Simpulan Analisis H4 |
| Muara D1 | Simpulan Analisis D1 |
| Muara analisis lintas-kerangka waktu | Sintesis Lintas-Kerangka Waktu |
| Muara kesimpulan | Kesimpulan |
| Bermuara pada | memuat / menunjukkan / menghasilkan |
| Temuan akhir | temuan utama |
| Jalur model | pipeline pemodelan |
| Jalur statistik | pendekatan statistik |
| Jalur deep learning | pendekatan deep learning |
| Arah pembacaan | fokus analisis |
| Bukti gambar | dukungan visual |
| Grafik bersih | visual aktual-prediksi OHLC |
| Menang | unggul / menunjukkan nilai terbaik |
| Pemenang per fold | model unggul per fold |
| Kemenangan model | keunggulan model |
| Memenangkan metrik | unggul pada metrik / memperoleh nilai terbaik |
| Dimenangkan oleh | nilai terbaik diperoleh oleh |

## Penulisan yang Dihindari

| Hindari | Pakai |
| --- | --- |
| `tvtv02` / `TVT v02` | eksperimen |
| Eksperimen lama | tidak perlu disebut |
| Nama file sumber angka | topik/konten utama |
| Path implementasi | tidak ditulis di naskah |
| Path artefak | tidak ditulis di naskah |
| Nama folder hasil | luaran eksperimen |
| Nama script | proses / pipeline pemodelan |
| `R^2` | `R²` |
| Sinyal transaksi langsung | estimasi level dan range OHLC |
| Sistem sinyal perdagangan | estimasi level dan range OHLC |
| Generator sinyal bullish-bearish | pembacaan arah body candle |

## Penulisan Konfigurasi

| Hindari | Pakai |
| --- | --- |
| `lstm_tvt_s5_w10_h256_actrelu_lr0.0009_e60_lam0.8_sig0.1_b96` | `window=10`, `units=256`, `activation=relu`, `lr=0.0009`, `epochs=60`, `lambda=0.8`, `sigma=0.1`, `batch=96` |
| Nama file hasil | ringkasan perbandingan / metrik per fold / diagnostik residual |
| Path implementasi | proses implementasi |
| Nama folder hasil | luaran eksperimen |
| Nama script | proses / pipeline pemodelan |
