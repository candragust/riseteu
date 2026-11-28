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
| R² squared correlation | R²_corr |
| R² coefficient of determination | R²_det |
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
| Jalur statistik | pipeline statistik / pendekatan statistik |
| Jalur deep learning | pipeline deep learning / pendekatan deep learning |
| Arah pembacaan | fokus analisis |
| Bukti gambar | dukungan visual |
| Grafik bersih | visual aktual-prediksi OHLC |
| Menang | unggul / menunjukkan nilai terbaik |
| Pemenang per fold | MAE terbaik per fold / model dengan nilai terbaik per fold |
| Kemenangan model | keunggulan model |
| Memenangkan metrik | unggul pada metrik / memperoleh nilai terbaik |
| Dimenangkan oleh | nilai terbaik diperoleh oleh |

## Frasa Generatif yang Perlu Diwaspadai

Frasa berikut tidak selalu salah, tetapi perlu dibatasi dan divariasikan agar naskah tidak terasa generatif. Gunakan kalimat langsung jika maknanya sudah jelas.

| Waspadai | Alternatif yang lebih ilmiah / ringkas |
| --- | --- |
| kerangka evaluasi utama yang defensif secara metodologis | kerangka evaluasi utama yang dapat dipertanggungjawabkan secara metodologis |
| mekanisme eksekusi latar belakang | mekanisme pemantauan eksperimen / mekanisme pencatatan proses eksperimen |
| Visual ini perlu digunakan untuk memperkuat pembacaan | Visual ini mendukung pembacaan |
| tetap kalah dari model | masih tertinggal dari model / belum melampaui model |
| tidak hanya ..., tetapi juga ... | pecah menjadi dua kalimat langsung / gunakan `selain itu` secukupnya |
| Dengan demikian, | Hasil ini menunjukkan / Temuan ini menegaskan / Secara ringkas |
| perlu dibaca sebagai | menunjukkan / mengindikasikan / ditafsirkan sebagai |
| dibaca sebagai | menunjukkan / menggambarkan / ditafsirkan sebagai |
| diposisikan sebagai | digunakan sebagai / berperan sebagai / menjadi |
| lebih aman dibaca sebagai | lebih tepat ditafsirkan sebagai |
| dalam konteks ini | pada eksperimen ini / pada evaluasi akhir |
| secara keseluruhan | ringkasnya / pada agregat hasil / hapus jika kalimat tetap jelas |
| bukan sebagai sinyal perdagangan | hapus; cukup tulis `estimasi level dan range OHLC` |
| sistem sinyal transaksi langsung | estimasi level dan range OHLC |
| generator sinyal bullish-bearish | pembacaan arah body candle |

## Variasi Kalimat Analisis

Gunakan variasi berikut secara bergantian agar alur analisis tetap padat.

| Fungsi kalimat | Variasi yang disarankan |
| --- | --- |
| Menyatakan hasil utama | Hasil evaluasi menunjukkan ... |
| Menegaskan konsistensi | Pola ini konsisten pada ... |
| Menjelaskan pengecualian | Namun, metrik ... memberi catatan berbeda. |
| Mengaitkan metrik | Temuan ini sejalan dengan nilai ... |
| Membatasi interpretasi | Interpretasi ini perlu mempertimbangkan ... |
| Menutup paragraf | Oleh karena itu, model ... lebih tepat digunakan sebagai ... |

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
