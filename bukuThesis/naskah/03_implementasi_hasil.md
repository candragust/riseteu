## I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN

### 1. Spesifikasi / lingkungan penelitian

Implementasi penelitian dilakukan pada lingkungan komputasi berbasis Python dengan fokus pada prediksi satu langkah ke depan (`1-step ahead`) untuk nilai `Open`, `High`, `Low`, dan `Close` (OHLC) pasangan mata uang `EUR/USD`. Pada tahap ini, eksperimen utama masih menggunakan baseline `OHLC-only`, sehingga masukan model dibatasi pada informasi candlestick historis tanpa penambahan feature engineering `RSI`, `MACD`, dan `ATR`. Pembatasan tersebut dilakukan agar kemampuan dasar masing-masing model dapat diamati terlebih dahulu sebelum tahap pengayaan fitur dilakukan.

Secara perangkat lunak, implementasi model deep learning menggunakan `TensorFlow/Keras`, sedangkan baseline statistik menggunakan `statsmodels`. Pengolahan data dan pelaporan hasil dibantu oleh `pandas` dan `numpy`. Jalur implementasi `FLF-BiLSTM` dikelola melalui pipeline utama pada `FLF_BILSTM/eurusd_pipeline_runner.py` dan `FLF_BILSTM/rolling_fixed_runner.py`, jalur `FLF-LSTM` dikelola melalui runner di folder `FLF_LSTM`, sedangkan baseline `ARIMA` diimplementasikan melalui `Arima/arima_ohlc_experiment.py` dan `Arima/arima_rolling_runner.py`.

Seluruh model diuji dengan pendekatan temporal agar urutan waktu tetap terjaga. Untuk pembahasan hasil utama pada bagian ini, skenario yang dipakai adalah `walk-forward fixed 72 bulan data latih dan 1 bulan data uji` pada lima fold terakhir, yaitu fold `17` sampai fold `21`. Pemilihan skenario ini dimaksudkan agar perbandingan antar model dilakukan pada horizon historis dan horizon pengujian yang sama.

### 2. Implementasi Modul 1

Modul pertama yang diimplementasikan adalah baseline statistik `ARIMA` sebagai pembanding klasik terhadap model deep learning. Karena `ARIMA` bersifat univariat, implementasi dilakukan dengan membangun empat model `ARIMA` terpisah, masing-masing untuk komponen `Open`, `High`, `Low`, dan `Close`. Dengan desain ini, baseline tetap dapat digunakan untuk tugas prediksi candle OHLC walaupun mekanisme pemodelannya tidak simultan seperti pada model `FLF-LSTM` dan `FLF-BiLSTM`.

Pada baseline ini, pemilihan orde `ARIMA` tidak ditetapkan secara tetap, tetapi dioptimasi pada data latih tiap fold menggunakan pencarian grid terbatas berbasis `AIC`. Ruang kandidat yang digunakan adalah `p = {0,1,2}`, `d = {0,1}`, dan `q = {0,1,2}`. Dengan demikian, pemilihan orde dilakukan hanya pada segmen data latih, sehingga data uji 1 bulan tetap diperlakukan sebagai data yang belum terlihat oleh model pada saat seleksi struktur `ARIMA`.

Hasil implementasi menunjukkan bahwa orde terbaik yang terpilih cukup stabil di berbagai fold, yaitu `ARIMA(1,0,0)` untuk seri `Open` dan `Close`, serta `ARIMA(2,1,2)` untuk seri `High` dan `Low`. Konsistensi ini menunjukkan bahwa struktur dasar dinamika harga historis cukup seragam pada fold yang diuji. Pada lima fold terakhir skema `72 bulan/1 bulan`, baseline `ARIMA` menghasilkan rata-rata `MAE(pips) = 15.3941`, dengan performa terbaik pada fold `21` sebesar `12.4482` pips. Nilai tersebut kemudian dijadikan acuan baseline statistik untuk menilai apakah model berbasis `Forex Loss Function` benar-benar memberikan peningkatan kinerja yang substantif.

### 3. Implementasi Modul 2

Modul kedua adalah implementasi model deep learning berbasis `Forex Loss Function (FLF)`, yaitu `FLF-LSTM` dan `FLF-BiLSTM`. Kedua model dibangun untuk memprediksi empat komponen harga OHLC secara langsung dari urutan candle historis. Berbeda dengan baseline `ARIMA` yang memodelkan masing-masing seri secara terpisah, kedua model ini mempelajari dependensi antarkomponen harga secara bersama-sama melalui representasi sekuensial.

Pada jalur `FLF-LSTM`, konfigurasi terbaik yang digunakan dalam evaluasi `walk-forward 72 bulan/1 bulan` adalah `window = 12`, `units = 256`, `activation = relu`, `learning rate = 0.0009`, `lambda = 0.8`, `sigma = 0.1`, `batch = 128`, dan `epochs = 60`. Jumlah parameter model ini adalah `268,292`. Pada jalur `FLF-BiLSTM`, konfigurasi akhir yang digunakan adalah `window = 12`, `units = 256`, `activation = relu`, `learning rate = 0.0007`, `lambda = 0.8`, `sigma = 0.15`, `batch = 128`, dan `epochs = 50`, dengan jumlah parameter `536,580`.

Dari sisi implementasi, `FLF-BiLSTM` sudah memiliki pipeline eksperimen yang paling matang karena mencakup persiapan data, pembentukan sekuens, pelatihan model, tuning hyperparameter bertahap, evaluasi `walk-forward`, serta generator laporan hasil. Jalur `FLF-LSTM` juga telah tersedia dan berhasil digunakan sebagai model pembanding yang setara pada skema `72 bulan/1 bulan`. Dengan demikian, pada tahap ini kedua model `FLF` sudah dapat diposisikan sebagai model utama penelitian, sedangkan `ARIMA` berfungsi sebagai baseline statistik pembanding.

#### 3.1 Optimasi hyperparameter model FLF

Implementasi tuning hyperparameter dilakukan melalui runner pipeline terpisah untuk `FLF-BiLSTM` dan `FLF-LSTM`, yaitu `FLF_BILSTM/eurusd_pipeline_runner.py` dan `FLF_LSTM/eurusd_lstm_pipeline_runner.py`. Kedua runner tersebut mengeksekusi serangkaian stage tuning, menyimpan ringkasan `MAE(pips)` tiap kandidat pada berkas summary CSV, lalu membawa konfigurasi terbaik dari satu stage ke stage berikutnya melalui berkas `best_progression.csv`. Dengan mekanisme ini, proses seleksi dapat diaudit ulang secara langsung dari artefak eksperimen.

Pada `FLF-BiLSTM`, stage tuning meliputi `window sweep`, `units sweep`, `activation dan learning rate`, `lambda dan sigma`, `batch size`, serta `epochs`. Pada `FLF-LSTM`, struktur stage hampir sama, tetapi `activation` dikunci pada `relu` sehingga stage ketiga hanya memfokuskan pada `learning rate`. Perbedaan ini mengikuti kondisi implementasi aktif pada masing-masing runner dan menjaga tuning tetap dekat dengan baseline yang benar-benar dijalankan.

| Model | Konfigurasi akhir hasil tuning | `MAE_avg_pips` pada holdout tuning | Perbaikan dari stage awal |
|---|---|---:|---:|
| `FLF-BiLSTM` | `window=12, units=256, activation=relu, lr=0.0007, lambda=0.8, sigma=0.15, batch=128, epochs=50` | 9.0889 | 0.2823 pips (3.01%) |
| `FLF-LSTM` | `window=12, units=256, activation=relu, lr=0.0009, lambda=0.8, sigma=0.1, batch=128, epochs=60` | 8.9525 | 0.2392 pips (2.60%) |

Hasil tersebut menunjukkan bahwa kontribusi tuning tidak hanya berasal dari penambahan kapasitas jaringan, tetapi terutama dari penyesuaian dinamika optimisasi dan bobot `FLF`. Pada `FLF-BiLSTM`, perubahan paling menentukan terjadi pada tahap `activation` dan `learning rate` serta tahap `lambda` dan `sigma`. Pada `FLF-LSTM`, perbaikan terbesar muncul pada `learning rate` dan `epochs`. Konfigurasi hasil tuning inilah yang kemudian digunakan dalam evaluasi `walk-forward` lima fold terakhir pada bagian Pengujian dan Analisis.

### 4. Pengujian dan Analisis

Pengujian utama pada bagian ini difokuskan pada lima fold terakhir skema `walk-forward fixed 72 bulan data latih dan 1 bulan data uji`, yaitu fold `17` sampai fold `21`. Pemilihan lima fold terakhir dilakukan untuk merepresentasikan kondisi pasar terbaru yang lebih relevan bagi penggunaan operasional pada analisis trading forex, sekaligus memastikan bahwa `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM` dibandingkan pada horizon historis dan horizon pengujian yang sama. Dengan demikian, hasil pada bagian ini diinterpretasikan sebagai kinerja komparatif model pada rezim pasar terbaru, bukan sebagai satu-satunya estimasi performa model pada seluruh horizon historis. Metrik utama yang digunakan adalah `MAE(pips)`, karena metrik ini tetap proporsional terhadap `MAE` asli namun lebih mudah diinterpretasikan dalam konteks forex. Untuk perbandingan `FLF-LSTM` dan `FLF-BiLSTM`, analisis juga dilengkapi dengan `corr^2 avg HLC` dan `Directional Accuracy` body candle.

Tabel berikut merangkum hasil pengujian utama ketiga model.

| Model | Basis implementasi | Mean `MAE(pips)` | Best fold | Best-fold `MAE(pips)` | `corr^2 avg HLC` | `Directional Accuracy` (%) | Jumlah parameter |
|---|---|---:|---:|---:|---:|---:|---:|
| `ARIMA` | 4 model univariat + seleksi orde `AIC` | 15.3941 | 21 | 12.4482 | - | - | - |
| `FLF-BiLSTM` | Prediksi simultan OHLC berbasis `FLF` | 12.3993 | 21 | 10.6951 | 0.9164 | 53.3870 | 536,580 |
| `FLF-LSTM` | Prediksi simultan OHLC berbasis `FLF` | 11.3646 | 21 | 8.9525 | 0.9224 | 51.5688 | 268,292 |

Berdasarkan tabel tersebut, model `FLF-LSTM` memberikan performa agregat terbaik pada skema pengujian yang sama. Dibandingkan baseline `ARIMA`, `FLF-LSTM` menurunkan rata-rata error sebesar `4.0295` pips atau sekitar `26.18%`. Sementara itu, `FLF-BiLSTM` juga masih lebih baik daripada `ARIMA`, dengan penurunan error sebesar `2.9948` pips atau sekitar `19.45%`.

Jika `FLF-LSTM` dibandingkan langsung dengan `FLF-BiLSTM`, model `FLF-LSTM` masih unggul pada rata-rata error sebesar `1.0347` pips atau sekitar `8.34%` relatif terhadap `FLF-BiLSTM`. Selain itu, `FLF-LSTM` mencapai `corr^2 avg HLC` yang sedikit lebih tinggi, yaitu `0.9224` dibanding `0.9164` pada `FLF-BiLSTM`. Di sisi lain, `FLF-BiLSTM` masih menunjukkan `Directional Accuracy` yang sedikit lebih baik, yaitu `53.3870%` dibanding `51.5688%` pada `FLF-LSTM`.

#### 4.1 Analisis konvergensi, overfitting, dan diagnostik residual model

Analisis tambahan dilakukan untuk memastikan bahwa perbedaan performa antar model tidak hanya dibaca dari `MAE(pips)`, tetapi juga dari perilaku pelatihan dan kualitas residual forecast. Pada `FLF-LSTM` dan `FLF-BiLSTM`, analisis dilakukan melalui kurva `loss` dan `val_loss`, sedangkan pada `ARIMA` analisis yang setara dilakukan melalui diagnostik residual, `AIC/BIC`, dan uji autokorelasi residual. Adapun grafik `gradient loss` pada artefak repo diperlakukan sebagai proxy perubahan loss per epoch (`dLoss`), sehingga fungsinya adalah membaca kecepatan konvergensi dan plateau, bukan gradient parameter model.

Pada `FLF-LSTM`, rata-rata epoch berjalan selama lima fold terakhir adalah `53.8`, dengan rata-rata `loss_end = 0.000485`, `val_end = 0.000547`, dan gap akhir `val_loss - loss = 0.000062`. Validation loss umumnya mencapai titik minimum pada bagian akhir training, yaitu sekitar `95.89%` dari total epoch, dan hanya menunjukkan pola overfitting ringan pada `3 dari 5 fold`. Temuan ini menunjukkan bahwa `FLF-LSTM` berhasil konvergen, tidak underfit, dan memiliki generalisasi yang relatif stabil pada skenario `walk-forward 72 bulan / 1 bulan`.

Pada `FLF-BiLSTM`, rata-rata epoch berjalan adalah `37.6`, dengan `loss_end = 0.000498`, `val_end = 0.000597`, dan gap akhir `0.000099`. Validation loss cenderung mencapai titik minimum lebih awal, yaitu sekitar `89.30%` dari total epoch, lalu pada beberapa fold meningkat kembali ketika training loss masih menurun. Pola tersebut muncul pada `3 dari 5 fold`, sehingga `FLF-BiLSTM` dapat dinyatakan tetap konvergen dan tidak underfit, tetapi lebih rentan terhadap overfitting dibanding `FLF-LSTM`.

Untuk baseline `ARIMA`, analisis tidak dilakukan melalui kurva loss berbasis epoch karena mekanisme modelnya berbeda dari neural network. Evaluasi yang lebih tepat adalah diagnostik residual forecast. Pada lima fold terakhir, `ARIMA` menghasilkan `combined close residual bias = 0.7157` pips, `combined residual std = 22.3251` pips, `lag-1 autocorrelation = -0.0018`, `Ljung-Box p-value lag 10 = 0.0566`, dan `lag 20 = 0.0500`. Hasil ini menunjukkan bahwa residual forecast `ARIMA` relatif stabil dan tidak memperlihatkan bukti kuat autokorelasi serial pada lag pendek, walaupun pada horizon gabungan yang lebih panjang masih terdapat indikasi lemah bahwa sebagian struktur temporal belum sepenuhnya hilang.

Secara komparatif, analisis ini mendukung hasil `MAE(pips)` sebelumnya. `FLF-LSTM` bukan hanya memberikan error agregat terendah, tetapi juga menunjukkan dinamika pelatihan yang paling sehat dan stabil. `FLF-BiLSTM` masih kompetitif dan tetap mengungguli `ARIMA`, namun generalisasinya lebih cepat jenuh. Sementara itu, `ARIMA` tetap valid sebagai baseline statistik yang stabil dan mudah diinterpretasikan, tetapi belum mampu menyamai kualitas generalisasi model `FLF` pada skenario evaluasi utama.

#### 4.4 Hasil pengujian pada timeframe 1D OHLC

Untuk menguji konsistensi temuan pada timeframe yang lebih kasar, protokol evaluasi yang sama kemudian diterapkan pada data `EUR/USD 1D` dengan input `OHLC-only`. Skema yang digunakan tetap `walk-forward fixed 72 bulan data latih dan 1 bulan data uji`, dengan fokus pelaporan pada lima fold terakhir (`fold 17-21`) agar pembacaan hasil tetap sejajar dengan eksperimen utama `4H`. Pada tahap ini, konfigurasi final `1D` diperoleh dari tuning bertahap yang tetap mengikuti desain metodologis penelitian: `FLF-LSTM` menggunakan `window=4`, `units=128`, `learning rate=0.0009`, `lambda=0.9`, `sigma=0.1`, `batch=64`, dan batas `epoch=60`, sedangkan `FLF-BiLSTM` menggunakan `window=6`, `units=256`, `learning rate=0.0005`, `lambda=1.0`, `sigma=0.05`, `batch=32`, dan batas `epoch=50`.

| Model | Mean `MAE_avg_pips` | Mean `corr^2 avg HLC` | Mean `DA body` (%) | Best fold | Best fold `MAE_avg_pips` |
|---|---:|---:|---:|---:|---:|
| `ARIMA` | 40.2983 | 0.6019 | 43.64 | 21 | 36.0492 |
| `FLF-LSTM` | 33.2964 | 0.6436 | 51.74 | 19 | 30.6734 |
| `FLF-BiLSTM` | 28.5463 | 0.6919 | 46.36 | 21 | 24.2658 |

Hasil pada tabel di atas menunjukkan bahwa pada timeframe `1D`, `FLF-BiLSTM` memberikan performa terbaik untuk dua metrik yang menjadi dasar pembacaan utama, yaitu mean `MAE_avg` `28.5463` pips dan mean `corr^2 avg HLC` `0.6919`. `FLF-LSTM` berada di posisi kedua dengan mean `MAE_avg` `33.2964` pips dan mean `corr^2 avg HLC` `0.6436`, sedangkan `ARIMA` tertinggal dengan mean `MAE_avg` `40.2983` pips dan mean `corr^2 avg HLC` `0.6019`. Dengan demikian, dua model berbasis `Forex Loss Function` tetap mengungguli baseline statistik pada skenario `1D`, tetapi arsitektur yang paling kuat bergeser dari `FLF-LSTM` pada `4H` menjadi `FLF-BiLSTM` pada `1D`.

`Directional Accuracy` pada `1D` menunjukkan pola trade-off yang berbeda, di mana `FLF-LSTM` mencatat nilai rata-rata `51.74%`, sedikit lebih tinggi dibanding `FLF-BiLSTM` `46.36%` dan `ARIMA` `43.64%`. Namun, sejalan dengan kehati-hatian interpretasi pada pembahasan `4H`, metrik arah pada penelitian ini tetap diposisikan sebagai metrik pendukung. Oleh karena itu, klaim utama pada `1D` tetap bertumpu pada akurasi level/range harga dan kesesuaian pola `HLC`, bukan pada kemampuan menghasilkan representasi arah bullish-bearish candle yang sudah mapan. Artefak report lengkap untuk `1D` tetap disimpan pada repo agar dapat diaudit lebih rinci di luar badan utama dokumen.

#### 4.5 Visualisasi hasil kalkulasi 1D

Subbagian ini menambahkan inspeksi visual untuk eksperimen `1D` agar pembacaan hasil tidak berhenti pada tabel ringkasan. Seperti pada `4H`, visual yang dipilih difokuskan pada dua lapis informasi: pertama, kedekatan level prediksi terhadap data aktual pada gabungan lima fold terakhir; kedua, perilaku detail prediksi pada `fold 21` melalui overlay candle dan hubungan error avg terhadap `ATR6` serta `ATR12`.

Pada `Gambar 14` dan `Gambar 15`, visualisasi actual vs predicted `OHLC` untuk lima fold terakhir menunjukkan bahwa kedua model `FLF` masih mampu mengikuti struktur umum pergerakan `1D`, tetapi `FLF-BiLSTM` terlihat lebih rapat terhadap data aktual pada komponen `HLC`. Pembacaan ini konsisten dengan hasil kuantitatif pada tabel `1D`, di mana `FLF-BiLSTM` mencapai mean `MAE avg` `28.5463` pips dan `corr^2 avg HLC` `0.6919`, lebih baik daripada `FLF-LSTM` yang mencatat `33.2964` pips dan `0.6436`. Dengan demikian, visual agregat `1D` memperkuat kesimpulan bahwa pada timeframe harian, `BiLSTM` lebih efektif menjaga akurasi level/range harga.

Detail `fold 21` pada `Gambar 16` dan `Gambar 17` memperlihatkan karakter `FLF-LSTM` pada `1D` secara lebih spesifik. Prediksi `FLF-LSTM` pada fold ini menghasilkan `20` candle bullish dan `2` candle bearish, sedangkan data aktual terdiri dari `11` candle bullish dan `11` candle bearish. Artinya, berbeda dari collapse penuh pada contoh `4H`, hasil `1D` masih menunjukkan variasi arah, tetapi bias polaritas body tetap kuat. Dari sisi deviasi level/range, mean `MAE avg` `fold 21` sebesar `31.8096` pips masih lebih kecil daripada `ATR6` rata-rata `74.6227` pips dan `ATR12` rata-rata `76.3758` pips. Secara proporsional, error rata-rata ini hanya sekitar `42.63%` dari `ATR6` dan `41.65%` dari `ATR12`, dengan sekitar `95.45%` titik error avg berada di bawah kedua acuan volatilitas tersebut.

`Gambar 18` dan `Gambar 19` menunjukkan bahwa `FLF-BiLSTM` pada `fold 21` justru memiliki bias arah yang berlawanan: hanya `2` candle bullish dan `20` candle bearish, sementara data aktual tetap seimbang `11` bullish dan `11` bearish. Jadi, keunggulan `BiLSTM` pada `1D` tidak boleh dibaca sebagai perbaikan total pada polaritas body candle, melainkan terutama pada ketelitian level/range. Hal ini tercermin pada error avg `fold 21` yang turun menjadi `24.2658` pips, atau sekitar `32.52%` dari `ATR6` dan `31.77%` dari `ATR12`, dengan seluruh titik error avg berada di bawah `ATR6` maupun `ATR12`. Dengan kata lain, `BiLSTM 1D` lebih ketat terhadap volatilitas pasar dibanding `LSTM`, tetapi masalah bias arah candle masih belum sepenuhnya terselesaikan.

Audit cepat lima fold terakhir juga menunjukkan bahwa problem arah pada `1D` masih perlu dibaca hati-hati. Pada `FLF-LSTM`, tiga fold bersifat sepenuhnya satu arah dan dua fold sisanya masih sangat didominasi satu polaritas. Pada `FLF-BiLSTM`, dua fold sepenuhnya satu arah, sedangkan beberapa fold lain masih memperlihatkan bias yang kuat meskipun tidak total. Karena itu, eksperimen `1D` mendukung pembacaan yang sama seperti `4H`: model `FLF` pada tahap ini lebih kuat untuk estimasi level/range `OHLC` daripada untuk reproduksi arah bullish-bearish body candle yang benar-benar stabil.

Sebagai pembanding baseline, `Gambar 20` sampai `Gambar 22` memperlihatkan visualisasi `ARIMA` pada skenario `1D` yang sama. Dibanding dua model `FLF`, distribusi arah body candle `ARIMA` pada `fold 21` tampak lebih seimbang, yaitu `12` candle bullish dan `10` candle bearish, sangat dekat dengan data aktual yang terdiri dari `11` candle bullish dan `11` candle bearish. Namun keseimbangan arah ini tidak diikuti akurasi level/range yang lebih baik. Mean `MAE avg ARIMA` pada `fold 21` mencapai `36.0492` pips, lebih tinggi daripada `FLF-LSTM` `31.8096` pips maupun `FLF-BiLSTM` `24.2658` pips. Secara proporsional, error rata-rata `ARIMA` masih berada di kisaran `48.31%` dari `ATR6` dan `47.20%` dari `ATR12`, sehingga baseline ini tetap lebih longgar terhadap volatilitas acuan pasar dibanding kedua model `FLF`.

Halaman residual diagnostics `ARIMA 1D` juga memberi konteks tambahan terhadap posisi baseline ini. Pada gabungan lima fold terakhir, `p-value Ljung-Box` residual `close` berada pada `0.4610` untuk `lag 10` dan `0.8580` untuk `lag 20`, sehingga tidak ada bukti kuat autokorelasi serial residual `close` pada horizon gabungan tersebut. Dengan kata lain, struktur error `ARIMA` relatif stabil dan interpretatif. Akan tetapi, mean `MAE avg` agregat `ARIMA` tetap sebesar `40.2983` pips dengan `combined close bias` `5.1585` pips, sehingga secara keseluruhan `ARIMA` lebih tepat dipertahankan sebagai baseline statistik yang transparan daripada sebagai model prediktif utama untuk skenario `1D OHLC`.

Referensi aset visual `1D` yang dipakai pada integrasi Bab I adalah:

- `Gambar 14`: `FLF_BILSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_bilstm_d1_v01.png`
- `Gambar 15`: `FLF_LSTM/results/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_lstm_d1_v01.png`
- `Gambar 16`: `FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_lstm_d1_v01.png`
- `Gambar 17`: `FLF_LSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_lstm_d1_v01.png`
- `Gambar 18`: `FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_overlay_bilstm_d1_v01.png`
- `Gambar 19`: `FLF_BILSTM/results/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_bilstm_d1_v01.png`
- `Gambar 20`: `Arima/result/d1_ohlc/screenshots/ohlc_dot_wf72_test1_last5_arima_d1_v01.png`
- `Gambar 21`: `Arima/result/d1_ohlc/screenshots/mae_atr_fold21_overlay_arima_d1_v01.png`
- `Gambar 22`: `Arima/result/d1_ohlc/screenshots/mae_atr_fold21_error_avg_atr_arima_d1_v01.png`

Catatan: artefak HTML detail `1D` tetap dipertahankan pada repo, khususnya report detail `MAE vs ATR` `FLF-LSTM`, `FLF-BiLSTM`, dan `ARIMA`, report residual diagnostics `ARIMA 1D`, serta indeks report `D1` terbaru, sedangkan versi gambar statis pada subbagian ini digunakan agar pembacaan hasil `1D` dapat langsung dilakukan di dokumen progres tanpa membuka file terpisah.

### 5. Pembahasan Hasil

Hasil implementasi menunjukkan bahwa penggunaan model berbasis `Forex Loss Function` memberikan keuntungan yang nyata dibandingkan baseline statistik klasik `ARIMA`. Hal ini terlihat dari penurunan `MAE(pips)` yang konsisten pada skema pengujian yang sama. Secara substantif, temuan ini menunjukkan bahwa pemodelan sekuensial berbasis jaringan saraf lebih mampu menangkap hubungan nonlinier antarkomponen harga dibanding pendekatan `ARIMA` yang memodelkan masing-masing seri secara terpisah.

Di antara dua model utama penelitian, `FLF-LSTM` menunjukkan kompromi terbaik antara akurasi dan efisiensi model pada skenario utama `4H`. Walaupun `FLF-BiLSTM` memanfaatkan informasi dua arah pada urutan sekuens, pada horizon uji pendek `1 bulan` model tersebut tidak menghasilkan rata-rata error yang lebih rendah daripada `FLF-LSTM`. Sebaliknya, `FLF-BiLSTM` membutuhkan parameter sekitar dua kali lebih besar, yaitu `536,580` dibanding `268,292` pada `FLF-LSTM`. Dengan demikian, untuk skenario evaluasi `72 bulan train / 1 bulan test`, model `FLF-LSTM` dapat dipandang sebagai model yang paling efisien sekaligus paling akurat pada jalur utama `4H`.

Namun demikian, `FLF-BiLSTM` tetap memiliki nilai metodologis penting. Model ini masih mampu mengungguli `ARIMA` dan memperlihatkan `Directional Accuracy` yang sedikit lebih tinggi. Artinya, arsitektur dua arah tersebut masih relevan ketika fokus penelitian tidak hanya pada kecilnya error numerik, tetapi juga pada konsistensi arah pergerakan candle. Oleh karena itu, `FLF-BiLSTM` tetap layak dipertahankan sebagai model pembanding arsitektural terhadap `FLF-LSTM`.

Sementara itu, baseline `ARIMA` tetap penting sebagai pembanding karena mewakili pendekatan statistik yang lebih sederhana dan lebih mudah diinterpretasikan. Hasil implementasi menunjukkan bahwa `ARIMA` masih mampu menghasilkan prediksi yang stabil, terutama setelah orde model dipilih secara adaptif dengan `AIC` pada data latih. Akan tetapi, rata-rata error yang lebih tinggi menunjukkan bahwa baseline ini kurang mampu mengikuti kompleksitas dinamika `OHLC EUR/USD 4H` dibanding model `FLF`. Dengan demikian, posisi `ARIMA` dalam penelitian ini lebih tepat sebagai baseline referensi, bukan sebagai kandidat model utama.

Secara keseluruhan, hasil implementasi dan pengujian pada bagian ini mendukung kesimpulan bahwa penelitian telah berhasil membangun tiga jalur eksperimen yang saling melengkapi, yaitu baseline statistik `ARIMA`, model utama `FLF-LSTM`, dan model pembanding `FLF-BiLSTM`. Pada tahap baseline `OHLC-only`, `FLF-LSTM` menjadi model dengan performa terbaik untuk skema pengujian utama `4H`, `FLF-BiLSTM` menjadi pembanding deep learning yang masih kompetitif, sedangkan `ARIMA` menjadi baseline klasik yang diperlukan untuk menunjukkan besarnya peningkatan yang diberikan oleh pendekatan berbasis `Forex Loss Function`.

#### 5.5 Sintesis hasil 4H dan 1D

Jika dibaca lintas timeframe, penelitian ini menunjukkan pola yang lebih bernuansa daripada sekadar memilih satu arsitektur untuk semua kondisi. Pada skenario utama `EUR/USD 4H`, `FLF-LSTM` tetap menjadi model paling kuat pada level agregat karena unggul pada `MAE`, lebih konsisten antar fold, dan menunjukkan dinamika pelatihan yang lebih sehat. Sebaliknya, pada skenario `EUR/USD 1D` dengan protokol evaluasi yang sama, `FLF-BiLSTM` menjadi model terbaik untuk `MAE` dan `corr^2`. Temuan ini menunjukkan bahwa keunggulan arsitektur ternyata bersifat kontekstual terhadap granularitas waktu dan karakter data yang diuji, bukan mutlak seragam pada semua timeframe.

Walaupun demikian, ada satu pola yang konsisten di kedua timeframe: keluarga model berbasis `Forex Loss Function` tetap berada di atas baseline `ARIMA` untuk pembacaan agregat `OHLC`. Hal ini memperkuat kontribusi utama penelitian, yaitu bahwa integrasi `FLF` pada arsitektur recurrent network layak dipertimbangkan sebagai pendekatan prediksi multivariat `EUR/USD` yang lebih adaptif dibanding baseline statistik univariat. Pada saat yang sama, hasil lintas-timeframe ini juga menegaskan bahwa pengembangan berikutnya tidak cukup berhenti pada pemilihan arsitektur, tetapi perlu diarahkan pada audit hubungan `open-close`, penguatan validitas metrik arah, dan evaluasi feature engineering secara bertahap agar peningkatan performa tidak bercampur dengan terlalu banyak perubahan desain sekaligus.

Dengan posisi tersebut, hasil `1D` pada buku progres ini lebih tepat dibaca sebagai validasi lintas-timeframe yang memperkaya kesimpulan `4H`, bukan sebagai pengganti skenario utama. Karena itu, pembahasan `4H` tetap menjadi jalur utama argumentasi tesis, sedangkan `1D` berfungsi untuk menunjukkan bahwa arah keunggulan model `FLF` terhadap baseline statistik tidak hanya terjadi pada satu granularitas waktu.

Pembacaan visual `1D` pada `fold 21` juga memberi nuansa tambahan terhadap sintesis lintas-timeframe. Pada sisi akurasi level/range, `FLF-BiLSTM` tampak lebih rapat dan lebih hemat error terhadap volatilitas acuan pasar daripada `FLF-LSTM`. Namun pada sisi struktur arah body candle, kedua model masih memperlihatkan bias polaritas yang kuat. Dengan demikian, hasil `1D` memperluas kesimpulan penelitian: pergantian model terbaik dari `LSTM` ke `BiLSTM` memang terjadi pada timeframe harian, tetapi problem reliabilitas arah candle tetap muncul sebagai isu metodologis bersama yang belum tuntas.

Temuan `ARIMA 1D` juga menambahkan nuansa penting pada sintesis lintas-timeframe. Pada satu sisi, baseline statistik ini menunjukkan distribusi arah candle yang lebih seimbang serta residual `close` gabungan yang tidak lagi menyimpan bukti kuat autokorelasi serial. Namun pada sisi lain, akurasi level/range-nya tetap tertinggal dari dua model `FLF`. Ini berarti keunggulan keluarga `FLF` atas `ARIMA` pada penelitian ini tidak hanya muncul dalam bentuk error yang lebih kecil, tetapi juga dalam kemampuan menjaga kualitas prediksi multivariat `OHLC` pada dua timeframe yang berbeda, sementara `ARIMA` tetap berfungsi sebagai baseline yang lebih mudah diinterpretasikan.

::: pagebreak

## Catatan Pemakaian

Draft ini disusun berdasarkan artefak implementasi yang tersedia pada saat penulisan, khususnya:

1. hasil perbandingan tiga model pada `comparison/comparison_models_wf72_test1_last5.html`,
2. hasil tuning `FLF-LSTM` dan `FLF-BiLSTM` pada `bukuThesis/optimasi_hyperparameter_flf_bilstm_lstm_eurusd.md`,
3. baseline `ARIMA` pada `Arima/result/arima_wf72_test1_last5/`,
4. analisis konvergensi dan diagnostik model pada `bukuThesis/bahan/analisis_konvergensi_dan_diagnostik_model_wf72_test1_last5.md`,
5. hasil perbandingan tiga model pada skenario `1D OHLC` di `comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01.html`,
6. runbook eksperimen `1D OHLC` pada `results/d1_ohlc/runbook_1d_ohlc_v01.md`,
7. indeks report `1D OHLC` pada `results/d1_ohlc/index_d1_reports_v01.html`,
8. report detail `MAE vs ATR 1D` `FLF-LSTM` pada `FLF_LSTM/results/d1_ohlc/mae_atr_wf72_test1_lstm_d1_last5_v02.html`,
9. report detail `MAE vs ATR 1D` `FLF-BiLSTM` pada `FLF_BILSTM/results/d1_ohlc/mae_atr_wf72_test1_bilstm_d1_last5_v02.html`,
10. indeks report `1D OHLC` terbaru pada `results/d1_ohlc/index_d1_reports_v03.html`,
11. report detail `MAE vs ATR 1D` `ARIMA` pada `Arima/result/d1_ohlc/mae_atr_wf72_test1_arima_d1_last5_v02.html`,
12. report residual diagnostics `ARIMA 1D` pada `Arima/result/d1_ohlc/arima_residual_diagnostics_wf72_test1_last5_d1_v01.html`.

Jika bagian ini akan dimasukkan ke dokumen tesis final, maka penomoran bab dan gaya heading dapat disesuaikan kembali dengan template utama Word yang digunakan.
