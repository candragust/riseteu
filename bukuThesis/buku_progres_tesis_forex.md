# Forex Time-Series Forecasting Using Deep Learning Models: FLF-LSTM and FLF-BiLSTM

BUKU PROGRES TESIS

Candra Eko Agustinus

NRP. 1225800007

DOSEN PEMBIMBING:

Dr. Ferry Astika Saputra, S.T., MSc.

Prof. Iwan Syarif, S.Kom., M.Kom., MSc., Ph.D.

PROGRAM STUDI MAGISTER TERAPAN

TEKNIK INFORMATIKA DAN KOMPUTER

PROGRAM PASCASARJANA TEKNOLOGI REKAYASA

POLITEKNIK ELEKTRONIKA NEGERI SURABAYA

2026

Dokumen ini disusun dari artefak repo `RisetEU` per 22 April 2026. Struktur isi mengikuti pola buku progres tesis pada folder `bukuThesis/contoh buku progress`. Daftar isi, penomoran halaman, caption gambar, dan tata letak akhir masih perlu dirapikan di Microsoft Word.

::: pagebreak

## DAFTAR ISI

Daftar isi final disarankan dibuat otomatis di Microsoft Word menggunakan heading pada dokumen ini. Susunan utamanya telah mengikuti format progres tesis: A sampai P.

::: pagebreak

## A. JUDUL TESIS

Forex Time-Series Forecasting Using Deep Learning Models: FLF-LSTM and FLF-BiLSTM.

## B. LATAR BELAKANG

Peramalan harga forex dalam bentuk candlestick `Open`, `High`, `Low`, dan `Close` (OHLC) merupakan masalah time-series yang menantang karena data bersifat volatil, nonlinier, dan tetap harus menjaga konsistensi struktur candle. Pada konteks ini, model yang hanya meminimalkan error numerik belum tentu menghasilkan prediksi candlestick yang realistis. Oleh karena itu, penelitian prediksi forex perlu menilai dua hal sekaligus: ketepatan nilai prediksi dan kewajaran bentuk candle yang dihasilkan.

Studi Ahmed et al. [1] menunjukkan bahwa `FLF-LSTM` dapat mengungguli baseline statistik seperti `ARIMA` karena menggunakan `Forex Loss Function` (FLF) yang secara eksplisit memperhitungkan struktur candlestick. Temuan tersebut penting, tetapi masih menyisakan ruang pengembangan. Pertama, arsitektur `BiLSTM` belum diuji bersama FLF. Kedua, pembandingan antara `FLF-LSTM` dan `FLF-BiLSTM` pada skenario evaluasi temporal yang ketat masih terbatas. Ketiga, pipeline eksperimen yang sistematis untuk tuning hyperparameter, validasi walk-forward, dan analisis diagnostik model masih perlu dirapikan agar layak menjadi naskah tesis.

Di dalam workspace `RisetEU`, penelitian ini telah berkembang dari proposal menjadi artefak eksperimen yang dapat diuji ulang. Repo telah memuat pipeline `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`; dokumen `EDA`; hasil tuning hyperparameter; report komparatif; serta analisis konvergensi dan residual model. Dengan bahan yang sudah tersedia ini, buku progres tesis perlu disusun ulang agar seluruh capaian tersebut dapat dibaca sebagai satu narasi penelitian yang konsisten.

Fokus eksperimen yang paling matang saat ini adalah prediksi satu langkah ke depan (`1-step ahead`) untuk pasangan mata uang `EUR/USD` timeframe `4H`, menggunakan baseline `OHLC-only`, dan dievaluasi dengan skenario utama `walk-forward fixed 72 bulan train / 1 bulan test` pada lima fold terakhir. Fokus ini dipilih karena sudah memiliki tiga model yang berjalan pada protokol yang sama, sehingga hasilnya dapat dipertanggungjawabkan secara metodologis dan relevan untuk kebutuhan operasional jangka pendek.

## C. PERMASALAHAN

1. Bagaimana performa komparatif `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM` dalam memprediksi candle OHLC `EUR/USD` pada timeframe `4H`?
2. Konfigurasi hyperparameter seperti apa yang paling efektif untuk meningkatkan performa `FLF-LSTM` dan `FLF-BiLSTM` pada data forex yang dievaluasi secara temporal?
3. Bagaimana dinamika konvergensi, indikasi overfitting, dan kualitas residual forecast dari ketiga model pada skenario evaluasi utama?
4. Bagaimana menyusun capaian implementasi repo menjadi buku progres tesis yang selaras dengan format kampus dan siap dikembangkan menuju naskah tesis final?

## D. TUJUAN TESIS

1. Mengimplementasikan baseline statistik `ARIMA` serta model deep learning `FLF-LSTM` dan `FLF-BiLSTM` untuk prediksi satu langkah OHLC `EUR/USD`.
2. Menentukan konfigurasi hyperparameter yang paling rasional melalui prosedur tuning bertahap yang tetap menjaga urutan temporal data.
3. Mengevaluasi performa model menggunakan `MAE`, `MAE(pips)`, `corr^2`, `directional accuracy`, dan analisis diagnostik model.
4. Menyusun dokumen buku progres tesis yang merangkum latar belakang, metodologi, implementasi, hasil, capaian, dan rencana lanjut penelitian secara konsisten.

## E. KONTRIBUSI TESIS

### 1. Kontribusi akademik

Penelitian ini memperluas kajian tentang prediksi OHLC berbasis `Forex Loss Function` dengan membawa pembandingan ke dua arsitektur recurrent, yaitu `LSTM` dan `BiLSTM`, serta menempatkannya berdampingan dengan baseline statistik `ARIMA`. Dengan demikian, penelitian tidak hanya menguji apakah FLF efektif, tetapi juga apakah arsitektur dua arah benar-benar memberi keuntungan pada skenario evaluasi yang sama.

### 2. Kontribusi metodologis

Kontribusi metodologis utama penelitian ini adalah penyusunan pipeline eksperimen yang dapat diaudit ulang: dimulai dari `EDA`, uji stasioneritas, pembentukan baseline `OHLC-only`, tuning hyperparameter bertahap, validasi `walk-forward`, sampai analisis konvergensi dan residual model. Pendekatan ini membuat proses seleksi model tidak bergantung pada satu hasil run saja, tetapi pada artefak eksperimen yang dapat ditelusuri kembali.

### 3. Kontribusi praktis

Dari sisi praktis, penelitian ini menyediakan model prediksi harga forex yang lebih informatif daripada baseline klasik. `FLF-LSTM` dan `FLF-BiLSTM` mampu memprediksi empat komponen OHLC secara simultan, sehingga lebih dekat dengan kebutuhan analisis candlestick dibanding model univariat. Hasilnya dapat menjadi dasar untuk sistem analitik, simulasi trading, atau pengembangan eksperimen lanjutan berbasis indikator teknikal.

## F. PENELITIAN TERKAIT

### 1. Ahmed et al. (2020): FLF-LSTM untuk prediksi OHLC forex

Ahmed et al. [1] merupakan referensi inti penelitian ini karena memperkenalkan `Forex Loss Function` pada arsitektur `LSTM`. Kontribusi utamanya adalah menunjukkan bahwa fungsi loss yang mempertahankan struktur candlestick dapat menghasilkan prediksi OHLC yang lebih baik daripada loss generik. Batasannya, studi ini belum menguji `BiLSTM` dan belum menyusun pembandingan arsitektural yang lebih luas pada skenario evaluasi yang identik.

### 2. Simsek et al. (2024): hybrid feature extraction untuk prediksi harga

Simsek et al. [2] memperlihatkan bahwa kinerja forecasting finansial tidak hanya dipengaruhi oleh model inti, tetapi juga oleh rancangan fitur dan strategi pemodelan lanjutan. Relevansinya terhadap tesis ini terletak pada justifikasi bahwa rancangan input dan tuning hyperparameter memang penting. Namun, fokus penelitian tersebut bukan pada prediksi OHLC simultan maupun loss yang sadar struktur candle.

### 3. Chen dan Huang (2021): indikator tambahan dan model prediksi harga

Chen dan Huang [4] menunjukkan manfaat indikator tambahan pada prediksi harga, terutama ketika fitur teknikal dikombinasikan dengan model pembelajaran mesin. Hal ini mendukung rencana tahap lanjutan penelitian untuk menambahkan `RSI`, `MACD`, dan `ATR`. Walaupun demikian, capaian repo saat ini masih dipusatkan pada baseline `OHLC-only` agar perbandingan awal antar model tidak tercampur oleh variasi feature engineering.

### 4. Zhang dan Pinsky (2025): evaluasi sistematis hyperparameter LSTM

Zhang dan Pinsky [7] relevan sebagai landasan bahwa hyperparameter seperti `window size`, `epoch`, dan kapasitas jaringan perlu diuji secara sistematis. Penelitian ini mengadopsi semangat tersebut melalui prosedur `stage-wise sequential tuning`, yaitu memvariasikan satu kelompok hyperparameter pada setiap tahap sambil mempertahankan baseline terbaik dari tahap sebelumnya.

### 5. Dakalbab et al. (2025) dan Abolmakarem et al. (2024): tuning modular dan multi-stage

Dakalbab et al. [8] serta Abolmakarem et al. [10] mendukung ide bahwa eksperimen prediksi finansial dapat dirancang secara modular atau multi-stage. Bagi tesis ini, dukungan tersebut penting karena metode tuning yang dipakai bukan `Bayesian optimization` atau metaheuristik, melainkan prosedur pencarian bertahap yang transparan dan lebih mudah direplikasi.

### Sintesis dan celah penelitian

Kajian terhadap penelitian sebelumnya menunjukkan beberapa celah yang langsung dijawab oleh repo ini:

1. belum banyak studi yang menerapkan `Forex Loss Function` pada `BiLSTM`;
2. pembandingan langsung `FLF-LSTM` versus `FLF-BiLSTM` pada data `EUR/USD` masih terbatas;
3. evaluasi yang menggabungkan `MAE(pips)`, `corr^2`, `directional accuracy`, serta diagnostik konvergensi dan residual model masih jarang disajikan dalam satu pipeline yang konsisten;
4. banyak penelitian menilai performa model, tetapi tidak selalu menyajikan artefak tuning dan evaluasi temporal yang mudah diaudit ulang.

## G. TEORI PENUNJANG / LANDASAN TEORI

### 1. Candlestick OHLC

Representasi `Open`, `High`, `Low`, dan `Close` menangkap struktur harga intraperiode, bukan hanya level penutupan. Dalam data forex, kombinasi empat komponen ini penting karena pergerakan `high-low`, body candle, dan shadow sering dipakai untuk analisis teknikal. Model yang hanya fokus pada satu nilai, misalnya `Close`, berisiko kehilangan sebagian informasi struktur candle.

### 2. Deret waktu dan forecasting finansial

Forecasting deret waktu finansial berbeda dari data i.i.d. biasa karena observasi bersifat berurutan, dipengaruhi kondisi pasar terbaru, dan rawan `data leakage` jika pemisahan train-test tidak dilakukan secara kronologis. Oleh sebab itu, evaluasi pada penelitian ini menggunakan skenario `holdout temporal` dan `walk-forward fixed`, bukan pemecahan acak.

### 3. ARIMA sebagai baseline statistik

`ARIMA` digunakan sebagai baseline karena masih menjadi acuan penting pada forecasting univariat. Dalam penelitian ini, baseline dibangun sebagai empat model terpisah untuk `Open`, `High`, `Low`, dan `Close`. Pemilihan orde dilakukan pada data latih tiap fold menggunakan pencarian grid terbatas berbasis `AIC`, sehingga baseline tetap fair terhadap model deep learning.

### 4. Long Short-Term Memory (LSTM)

`LSTM` dirancang untuk menangani ketergantungan temporal pada urutan data dan mengurangi masalah `vanishing gradient`. Pada penelitian ini, `FLF-LSTM` dipakai untuk memprediksi empat komponen OHLC sekaligus, sehingga dependensi antarkomponen harga dapat dipelajari dalam satu model multivariat.

### 5. Bidirectional LSTM (BiLSTM)

`BiLSTM` memproses urutan data dari dua arah pada jendela input yang sama. Secara konseptual, arsitektur ini berpotensi memberi representasi yang lebih kaya karena state forward dan backward digabungkan sebelum tahap output. Namun, konsekuensinya adalah jumlah parameter lebih besar dan risiko overfitting juga meningkat. Karena itu, manfaat `BiLSTM` perlu diverifikasi secara empiris, bukan diasumsikan otomatis lebih baik.

### 6. Forex Loss Function (FLF)

`Forex Loss Function` merupakan fungsi rugi yang disusun agar prediksi tetap mendekati nilai aktual sekaligus mempertahankan struktur candlestick. Pada implementasi repo, dua parameter yang sangat menentukan adalah `lambda_coef` dan `sigma_coef`. Keduanya diperlakukan sebagai hyperparameter, bukan konstanta yang langsung dianggap optimal.

### 7. Tuning hyperparameter bertahap

Prosedur tuning pada penelitian ini diposisikan sebagai `grid search bertahap`. Artinya, satu kelompok hyperparameter diuji pada satu tahap, lalu konfigurasi terbaik diteruskan ke tahap berikutnya. Pendekatan ini lebih ringan secara komputasi daripada full Cartesian search, tetapi tetap cukup kuat untuk penelitian terapan selama ruang pencarian dan metrik evaluasinya dijelaskan secara transparan.

### 8. Metrik evaluasi

Metrik utama yang dipakai adalah `MAE` dan `MAE(pips)`, karena keduanya langsung menjelaskan besarnya error numerik rata-rata antara prediksi dan nilai aktual. Pada konteks forex, `MAE(pips)` lebih mudah dibaca karena error dinyatakan dalam satuan yang lazim dipakai pada pergerakan harga.

Sebagai metrik pendukung, penelitian ini juga memakai `corr^2 avg HLC` dan `directional accuracy` body candle. `corr^2 avg HLC` dipakai untuk membaca tingkat kesesuaian pola antara prediksi dan data aktual pada komponen `High`, `Low`, dan `Close`. Semakin tinggi nilainya, semakin baik model mengikuti bentuk pergerakan harga, walaupun belum tentu memiliki error absolut paling kecil. `Directional accuracy` dipakai untuk membaca seberapa sering model berhasil menebak arah body candle dengan benar, sehingga berguna untuk melihat sensitivitas model terhadap arah bullish-bearish candle.

Dengan demikian, `MAE` menjawab seberapa jauh prediksi meleset, `corr^2` menjawab seberapa baik pola prediksi mengikuti pola aktual, dan `directional accuracy` menjawab seberapa sering arah candle terbaca benar. Di luar metrik agregat tersebut, penelitian ini menambahkan analisis `loss`, `val_loss`, dan diagnostik residual `ARIMA` agar kesimpulan performa tidak hanya bergantung pada satu angka error.

::: pagebreak

## H. METODOLOGI PENELITIAN / DESAIN SISTEM

### a. Objek penelitian

Objek penelitian adalah prediksi satu langkah ke depan (`1-step ahead`) untuk candlestick `EUR/USD` dalam format `OHLC`. Penelitian dirancang untuk dua timeframe, yaitu `4H` dan `1D`, tetapi capaian implementasi yang sudah komparatif penuh saat ini berfokus pada timeframe `4H`.

### b. Data dan sumber data

Data historis berasal dari file `EURUSD_H4_25Oct17.csv` dan `EURUSD_D1_25Oct17.csv` yang tersedia di repo. Kedua file menggunakan delimiter tab dan memiliki rentang tanggal yang sama, yaitu 2 Januari 2018 sampai 16 Oktober 2025.

Tabel 1. Ringkasan dataset utama

| Dataset | Timeframe | Jumlah baris | Rentang tanggal | Duplikasi timestamp | Missing value |
|---|---|---:|---|---:|---:|
| `EURUSD_H4_25Oct17.csv` | 4H | 12128 | 2018-01-02 s.d. 2025-10-16 | 0 | 0 |
| `EURUSD_D1_25Oct17.csv` | 1D | 2023 | 2018-01-02 s.d. 2025-10-16 | 0 | 0 |

### c. Tahapan penelitian / alur sistem

Alur penelitian yang dijalankan di repo dapat diringkas sebagai berikut:

1. membaca data mentah `EUR/USD` dan memeriksa integritas timestamp serta konsistensi OHLC;
2. melakukan `EDA` untuk melihat distribusi, korelasi, dan karakter dasar data;
3. menjalankan uji stasioneritas sebagai dasar justifikasi preprocessing dan baseline statistik;
4. membangun baseline `ARIMA` untuk empat komponen OHLC secara terpisah;
5. membangun pipeline `FLF-LSTM` dan `FLF-BiLSTM` untuk prediksi OHLC simultan;
6. menjalankan tuning hyperparameter bertahap pada kedua model FLF;
7. mengevaluasi model dengan skenario `walk-forward fixed 72 bulan train / 1 bulan test` pada fold 17-21;
8. merangkum hasil ke dalam report komparatif, analisis konvergensi, dan dokumen progres tesis.

### d. Metode / algoritma / instrumen

Instrumen komputasi utama penelitian ini adalah `Python`, dengan `TensorFlow/Keras` untuk model deep learning, `statsmodels` untuk baseline statistik, serta `pandas` dan `numpy` untuk pengolahan data. Implementasi penting dalam repo meliputi:

- `data_prep_eurusd.py` untuk persiapan data;
- `FLF_BILSTM/eurusd_pipeline_runner.py` dan `FLF_BILSTM/rolling_fixed_runner.py` untuk `FLF-BiLSTM`;
- `FLF_LSTM/eurusd_lstm_pipeline_runner.py` untuk `FLF-LSTM`;
- `Arima/arima_ohlc_experiment.py` dan `Arima/arima_rolling_runner.py` untuk `ARIMA`.

Pada model FLF, input dibentuk dengan mekanisme `sliding window` sehingga setiap sampel memuat sejumlah candle historis dan targetnya adalah candle berikutnya. Normalisasi dilakukan berdasarkan statistik data latih saja agar tidak terjadi `data leakage`.

Tabel 2. Ringkasan metode yang dibandingkan

| Model | Jenis | Input | Output | Catatan utama |
|---|---|---|---|---|
| `ARIMA` | Statistik univariat | Satu seri harga per model | Satu komponen OHLC | 4 model terpisah untuk O, H, L, C |
| `FLF-LSTM` | Deep learning | Urutan candle OHLC | 4 komponen OHLC | Loss memakai `FLF` |
| `FLF-BiLSTM` | Deep learning | Urutan candle OHLC | 4 komponen OHLC | Loss memakai `FLF`, parameter lebih besar |

Tabel 3. Ruang tuning hyperparameter `FLF-BiLSTM`

| Stage | Fokus | Grid |
|---|---|---|
| 1 | `window` | 12, 16, 20 |
| 2 | `units` | 128, 200, 256 |
| 3 | `activation` + `learning rate` | `(tanh,1e-4)`, `(tanh,3e-4)`, `(relu,3e-4)`, `(relu,5e-4)`, `(relu,7e-4)` |
| 4 | `lambda` + `sigma` | `(0.8,0.15)`, `(0.9,0.1)`, `(1.0,0.05)` |
| 5 | `batch` | 64, 128 |
| 6 | `epochs` | 30, 39, 50 |

Tabel 4. Ruang tuning hyperparameter `FLF-LSTM`

| Stage | Fokus | Grid |
|---|---|---|
| 1 | `window` | 10, 12, 14 |
| 2 | `units` | 224, 256 |
| 3 | `learning rate` | `5e-4`, `7e-4`, `9e-4` |
| 4 | `lambda` + `sigma` | `(0.8,0.15)`, `(0.9,0.1)`, `(0.8,0.1)` |
| 5 | `batch` | 96, 128 |
| 6 | `epochs` | 40, 50, 60 |

### e. Analisis / evaluasi

`EDA` pada dataset `4H` menunjukkan korelasi antar komponen OHLC yang sangat tinggi, tidak ada missing value, tidak ada duplikasi timestamp, dan terdapat `412` irregular time gaps yang berkaitan dengan akhir pekan atau hari libur pasar. Hasil serupa juga muncul pada dataset `1D`, sehingga kualitas data dapat dinilai baik untuk kebutuhan forecasting.

Tabel 5. Ringkasan hasil uji stasioneritas

| Timeframe | Level harga OHLC | Log return close | Implikasi |
|---|---|---|---|
| 4H | Non-stationary (`ADF p-value` sekitar 0.20-0.31; `KPSS p-value` 0.01) | Stationary (`ADF p-value` 0.0000; `KPSS p-value` 0.1000) | `ARIMA` memerlukan representasi stasioner, sedangkan model FLF tetap memakai level harga dengan normalisasi |
| 1D | Non-stationary (`ADF p-value` sekitar 0.20-0.21; `KPSS p-value` 0.01) | Stationary (`ADF p-value` 0.0000; `KPSS p-value` 0.1000) | Timeframe `1D` siap dipakai sebagai perluasan eksperimen |

Skenario evaluasi utama penelitian adalah `walk-forward fixed 72 bulan train / 1 bulan test` pada lima fold terakhir, yaitu fold 17 sampai 21. Skenario ini dipilih karena sudah tersedia untuk `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`, sehingga perbandingan dapat dilakukan secara fair. Metrik yang dipakai meliputi:

1. `MAE` sebagai error absolut rata-rata;
2. `MAE(pips)` sebagai error utama yang lebih mudah dibaca dalam domain forex;
3. `corr^2 avg HLC` sebagai metrik pendukung untuk melihat tingkat kesesuaian pola antara prediksi dan aktual pada komponen `High`, `Low`, dan `Close`;
4. `directional accuracy` body candle sebagai metrik pendukung untuk membaca ketepatan arah bullish-bearish candle;
5. kurva `loss` dan `val_loss` untuk model FLF serta diagnostik residual untuk `ARIMA`.

Pada penelitian ini, `MAE(pips)` diposisikan sebagai metrik utama karena paling langsung merepresentasikan kualitas error numerik dalam satuan yang relevan untuk forex. Sementara itu, `corr^2 avg HLC` dan `directional accuracy` dipakai sebagai metrik pelengkap agar evaluasi tidak hanya menilai kedekatan angka prediksi, tetapi juga menilai kesesuaian pola harga dan ketepatan arah candle. Dengan demikian, model terbaik tidak ditentukan hanya dari satu sudut pandang, tetapi dari kombinasi akurasi numerik, kesesuaian pola, dan pembacaan arah yang proporsional.

::: pagebreak

## I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN

### 1. Spesifikasi / lingkungan penelitian

Implementasi penelitian dilakukan pada lingkungan komputasi berbasis `Python`. Jalur deep learning menggunakan `TensorFlow/Keras`, baseline statistik menggunakan `statsmodels`, dan pelaporan hasil dibantu oleh `pandas` serta `numpy`. Artefak eksperimen disimpan di repo `RisetEU` dalam folder `results`, `FLF_LSTM/results`, `Arima/result`, `EDA`, dan `bukuThesis`.

File-file inti yang dipakai dalam jalur implementasi adalah:

- `data_prep_eurusd.py`
- `FLF_BILSTM/eurusd_pipeline_runner.py`
- `FLF_BILSTM/rolling_fixed_runner.py`
- `FLF_LSTM/eurusd_lstm_pipeline_runner.py`
- `Arima/arima_ohlc_experiment.py`
- `Arima/arima_rolling_runner.py`
- `compare_models_wf72_test1_last5.py`
- `generate_model_diagnostics_docs.py`

### 2. Implementasi Modul 1

Modul pertama adalah baseline statistik `ARIMA`. Karena `ARIMA` bersifat univariat, baseline dibangun sebagai empat model terpisah untuk komponen `Open`, `High`, `Low`, dan `Close`. Pada setiap fold, orde model dipilih menggunakan pencarian grid terbatas `p = {0,1,2}`, `d = {0,1}`, dan `q = {0,1,2}` berdasarkan `AIC`, dengan seluruh seleksi dilakukan hanya pada data latih.

Pada skenario utama `72 bulan / 1 bulan`, hasil implementasi menunjukkan orde terbaik yang relatif stabil, yaitu `ARIMA(1,0,0)` untuk seri `Open` dan `Close`, serta `ARIMA(2,1,2)` untuk seri `High` dan `Low`. Rata-rata `MAE(pips)` baseline ini adalah `15.3941`, dengan performa terbaik pada fold `21` sebesar `12.4482` pips. Nilai ini dipakai sebagai acuan untuk menilai apakah model berbasis FLF benar-benar memberikan peningkatan yang bermakna.

### 3. Implementasi Modul 2

Modul kedua adalah model deep learning `FLF-LSTM` dan `FLF-BiLSTM`. Keduanya memprediksi empat komponen OHLC secara simultan dari urutan candle historis. Perbedaan utamanya terletak pada arsitektur recurrent dan jumlah parameter.

Pada jalur `FLF-LSTM`, konfigurasi terbaik yang digunakan pada evaluasi utama adalah `window = 12`, `units = 256`, `activation = relu`, `learning rate = 0.0009`, `lambda = 0.8`, `sigma = 0.1`, `batch = 128`, dan `epochs = 60`, dengan jumlah parameter `268,292`.

Pada jalur `FLF-BiLSTM`, konfigurasi akhir yang digunakan adalah `window = 12`, `units = 256`, `activation = relu`, `learning rate = 0.0007`, `lambda = 0.8`, `sigma = 0.15`, `batch = 128`, dan `epochs = 50`, dengan jumlah parameter `536,580`.

#### 3.1 Optimasi hyperparameter model FLF

Tabel 6. Ringkasan hasil tuning `FLF-BiLSTM` dan `FLF-LSTM`

| Model | Konfigurasi akhir hasil tuning | `MAE_avg_pips` pada holdout tuning | Catatan |
|---|---|---:|---|
| `FLF-BiLSTM` | `window=12, units=256, activation=relu, lr=0.0007, lambda=0.8, sigma=0.15, batch=128, epochs=50` | 9.0889 | Perbaikan utama muncul pada stage `activation + learning rate` serta `lambda + sigma` |
| `FLF-LSTM` | `window=12, units=256, activation=relu, lr=0.0009, lambda=0.8, sigma=0.1, batch=128, epochs=60` | 8.9525 | Perbaikan utama muncul pada stage `learning rate` dan `epochs` |

Hasil di atas menunjukkan bahwa peningkatan performa tidak hanya berasal dari kapasitas jaringan, tetapi juga dari penyesuaian dinamika optimisasi dan bobot FLF. Pipeline tuning bertahap membuat pengaruh setiap kelompok hyperparameter lebih mudah ditelusuri.

### 4. Pengujian dan Analisis

Pengujian utama difokuskan pada fold 17 sampai 21 dari skenario `walk-forward fixed 72 bulan train / 1 bulan test`. Fokus pada lima fold terakhir dipilih agar analisis lebih relevan terhadap rezim pasar terbaru dan tetap fair untuk ketiga model.

Tabel 7. Hasil pengujian utama tiga model pada skenario `72 bulan / 1 bulan`

| Model | Basis implementasi | Mean `MAE(pips)` | Best fold | Best-fold `MAE(pips)` | `corr^2 avg HLC` | `Directional Accuracy` (%) | Jumlah parameter |
|---|---|---:|---:|---:|---:|---:|---:|
| `ARIMA` | 4 model univariat + seleksi orde `AIC` | 15.3941 | 21 | 12.4482 | - | - | - |
| `FLF-BiLSTM` | Prediksi simultan OHLC berbasis `FLF` | 12.3993 | 21 | 10.6951 | 0.9164 | 53.3870 | 536580 |
| `FLF-LSTM` | Prediksi simultan OHLC berbasis `FLF` | 11.3646 | 21 | 8.9525 | 0.9224 | 51.5688 | 268292 |

Berdasarkan tabel tersebut, `FLF-LSTM` memberikan performa agregat terbaik. Dibandingkan `ARIMA`, model ini menurunkan rata-rata error sebesar `4.0295` pips atau sekitar `26.18%`. `FLF-BiLSTM` juga lebih baik daripada `ARIMA`, dengan penurunan error sebesar `2.9948` pips atau sekitar `19.45%`.

Jika `FLF-LSTM` dibandingkan langsung dengan `FLF-BiLSTM`, `FLF-LSTM` masih unggul sekitar `1.0347` pips atau `8.34%` relatif terhadap `FLF-BiLSTM`. Akan tetapi, `FLF-BiLSTM` memiliki `Directional Accuracy` yang sedikit lebih tinggi, sehingga secara praktis masih relevan bila arah body candle diberi bobot penting.

#### 4.1 Analisis konvergensi, overfitting, dan diagnostik residual model

Tabel 8. Ringkasan diagnostik model

| Model | Epoch rata-rata | `loss_end` | `val_end` | Gap akhir | Diagnostik utama |
|---|---:|---:|---:|---:|---|
| `FLF-LSTM` | 53.8 | 0.000485 | 0.000547 | 0.000062 | Konvergen, overfitting ringan, generalisasi paling stabil |
| `FLF-BiLSTM` | 37.6 | 0.000498 | 0.000597 | 0.000099 | Konvergen, lebih cepat jenuh, overfitting ringan hingga moderat |
| `ARIMA` | - | - | - | - | Residual relatif stabil; `Ljung-Box p-value` lag 10 = 0.0566 |

Pada `FLF-LSTM`, validation loss umumnya mencapai titik minimum pada bagian akhir training, yaitu sekitar `95.89%` dari total epoch. Pola ini menunjukkan training yang sehat dan tidak memperlihatkan gejala underfitting. Pada `FLF-BiLSTM`, titik minimum validation loss muncul lebih awal, sekitar `89.30%` dari total epoch, lalu beberapa fold menunjukkan kenaikan validation loss ketika training loss masih turun. Artinya, model tetap konvergen tetapi lebih rentan overfitting.

Untuk `ARIMA`, analisis yang relevan bukan kurva loss per epoch, melainkan diagnostik residual forecast. Pada lima fold terakhir, `ARIMA` menghasilkan `combined close residual bias = 0.7157` pips, `combined residual std = 22.3251` pips, dan `lag-1 autocorrelation = -0.0018`. Hasil ini menunjukkan residual yang relatif stabil tanpa bukti kuat autokorelasi serial pada lag pendek.

### 5. Pembahasan Hasil

Hasil implementasi menegaskan bahwa pendekatan berbasis `Forex Loss Function` memang memberikan keuntungan dibanding baseline statistik klasik. Kedua model FLF mengungguli `ARIMA`, yang berarti pendekatan sekuensial multivariat lebih mampu menangkap hubungan nonlinier antar komponen harga dibanding pemodelan univariat terpisah.

Pada skenario evaluasi utama, `FLF-LSTM` justru menjadi model terbaik. Temuan ini penting karena menunjukkan bahwa arsitektur yang lebih kompleks tidak otomatis menghasilkan performa lebih baik. Dalam konteks repo ini, `BiLSTM` memberikan representasi yang lebih kaya, tetapi biaya parameter yang hampir dua kali lipat tidak berhasil dikonversi menjadi rata-rata error yang lebih rendah.

Walaupun begitu, `FLF-BiLSTM` tetap memiliki nilai ilmiah. Model ini masih lebih baik dari `ARIMA` dan memperlihatkan `Directional Accuracy` yang sedikit lebih tinggi. Dengan kata lain, `FLF-BiLSTM` tetap layak dipertahankan sebagai model pembanding arsitektural, sementara `FLF-LSTM` saat ini menjadi kandidat model utama pada skenario `EUR/USD 4H`, `OHLC-only`, dan `72 bulan / 1 bulan`.

::: pagebreak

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

## L. TEMPAT UJI COBA / LOKASI PENELITIAN

Penelitian ini merupakan penelitian komputasional berbasis data historis sekunder, sehingga tempat uji coba tidak merujuk pada lokasi lapangan fisik, melainkan pada lingkungan komputasi penelitian yang digunakan untuk menjalankan seluruh pipeline eksperimen.

Seluruh proses preprocessing data, optimasi hyperparameter, pelatihan model, evaluasi `walk-forward`, serta penyusunan artefak hasil dilakukan pada workspace penelitian `RisetEU` berbasis `Python`. Secara akademik, penelitian ini dilaksanakan dalam konteks Program Pascasarjana Teknologi Rekayasa, Politeknik Elektronika Negeri Surabaya, dengan objek uji berupa data historis pasangan mata uang `EUR/USD` timeframe `4H` serta pengembangan lanjutan pada timeframe `1D`.

## M. JADWAL PELAKSANAAN

Tabel 11. Jadwal pelaksanaan penelitian

| Tahap | Kegiatan utama | Status |
|---|---|---|
| Semester 1 | Kajian literatur, perumusan masalah, penyusunan proposal | Selesai |
| Semester 2 | Pengumpulan data, `EDA`, uji stasioneritas, baseline awal | Selesai |
| Semester 3 | Implementasi `ARIMA`, `FLF-LSTM`, `FLF-BiLSTM`, tuning hyperparameter | Selesai |
| Semester 4 | Penyusunan buku progres, konsolidasi hasil utama, harmonisasi dokumen | Sedang berjalan |
| Lanjutan akhir | Perluasan `1D`, indikator teknikal, finalisasi naskah tesis | Rencana berikutnya |

## N. DATA PENELITI

| Komponen | Keterangan |
|---|---|
| Nama | Candra Eko Agustinus |
| NRP | 1225800007 |
| Program Studi | Magister Terapan Teknik Informatika dan Komputer |
| Perguruan Tinggi | Program Pascasarjana Teknologi Rekayasa, Politeknik Elektronika Negeri Surabaya |
| Dosen Pembimbing 1 | Dr. Ferry Astika Saputra, S.T., MSc. |
| Dosen Pembimbing 2 | Prof. Iwan Syarif, S.Kom., M.Kom., MSc., Ph.D. |

::: pagebreak

## O. DAFTAR PUSTAKA

1. S. Ahmed, S.-U. Hassan, N. R. Aljohani, and R. Nawaz, "FLF-LSTM: A novel prediction system using Forex Loss Function," Applied Soft Computing, vol. 97, p. 106780, 2020.
2. A. I. Simsek, E. Bulut, Y. E. Gur, and E. Gultekin Tarla, "A novel approach to Predict WTI crude spot oil price: LSTM-based feature extraction with XGBoost Regressor," Energy, vol. 309, p. 133102, 2024.
3. Y. Liang, Y. Lin, and Q. Lu, "Forecasting gold price using a novel hybrid model with ICEEMDAN and LSTM-CNN-CBAM," Expert Systems with Applications, vol. 206, p. 117847, 2022.
4. Y.-C. Chen and W.-C. Huang, "Constructing a stock-price forecast CNN model with gold and crude oil indicators," Applied Soft Computing, vol. 112, p. 107760, 2021.
5. H. Harbaoui and E. A. Elhadjamor, "Enhancing Stock Price Prediction: LSTM-RNN Fusion Model," Procedia Computer Science, vol. 246, pp. 920-929, 2024.
6. E. Koo and G. Kim, "Centralized decomposition approach in LSTM for Bitcoin price prediction," Expert Systems with Applications, vol. 237, p. 121401, 2024.
7. X. Zhang and E. Pinsky, "S&P-500 vs. Nasdaq-100 price movement prediction with LSTM for different daily periods," Machine Learning with Applications, vol. 19, p. 100617, 2025.
8. F. Dakalbab, A. Kumar, M. A. Talib, and Q. Nasir, "Advancing Forex prediction through multimodal text-driven model and attention mechanisms," Intelligent Systems with Applications, vol. 26, p. 200518, 2025.
9. S. Perla, R. Bisoi, and P. K. Dash, "A hybrid neural network and optimization algorithm for forecasting and trend detection of Forex market indices," Decision Analytics Journal, vol. 6, p. 100193, 2023.
10. S. Abolmakarem, F. Abdi, K. Khalili-Damghani, and H. Didehkhani, "A multi-stage machine learning approach for stock price prediction: Engineered and derivative indices," Intelligent Systems with Applications, vol. 24, p. 200449, 2024.

## P. LAMPIRAN

Lampiran utama yang disarankan untuk mendukung buku progres tesis ini adalah sebagai berikut:

1. Ringkasan `EDA` timeframe `4H`: `EDA/eda_eurusd_h4.md`
2. Ringkasan `EDA` timeframe `1D`: `EDA/eda_eurusd_d1.md`
3. Hasil uji stasioneritas `4H`: `EDA/stationarity_summary.md`
4. Hasil uji stasioneritas `1D`: `EDA/stationarity_summary_d1.md`
5. Dokumen optimasi hyperparameter: `bukuThesis/optimasi_hyperparameter_flf_bilstm_lstm_eurusd.md`
6. Dokumen analisis konvergensi dan residual model: `bukuThesis/bahan/analisis_konvergensi_dan_diagnostik_model_wf72_test1_last5.md`
7. Report komparatif utama: `comparison/comparison_models_wf72_test1_last5.html`
8. Report loss dan gradient loss `FLF-BiLSTM`: `results/loss_wf72_test1_last5_bilstm.html` dan `results/loss_gradient_wf72_test1_last5_bilstm.html`
9. Report loss `FLF-LSTM`: `FLF_LSTM/results/wf72_test1_lstm/loss_wf72_test1_lstm.html`
10. Contoh artefak visual untuk dimasukkan ke Word:
- `EDA/assets/close_series.png`
- `EDA/assets/candlestick_h4.png`
- `EDA/assets_d1/close_series_d1.png`
- `EDA/assets_d1/candlestick_d1.png`

Catatan akhir: dokumen ini sudah mengikuti struktur format progres tesis, tetapi caption gambar, tabel, nomor halaman, dan daftar isi otomatis tetap perlu dibenahi pada tahap pengeditan Word.
