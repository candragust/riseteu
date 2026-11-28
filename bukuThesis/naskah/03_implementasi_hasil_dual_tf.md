## I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN

### 1. Spesifikasi / Lingkungan Penelitian

Implementasi penelitian dilakukan pada lingkungan komputasi berbasis Python untuk tugas prediksi satu langkah ke depan (`1-step ahead`) terhadap empat komponen harga `Open`, `High`, `Low`, dan `Close` (`OHLC`) pasangan mata uang `EUR/USD`. Pada tahap ini, eksperimen difokuskan pada baseline `OHLC-only`, sehingga masukan model dibatasi pada deret candlestick historis tanpa penambahan feature engineering `RSI`, `MACD`, dan `ATR`. Pembatasan ini penting agar kemampuan dasar masing-masing model dapat diamati terlebih dahulu sebelum tahap pengayaan fitur dilakukan.

Seluruh eksperimen dijalankan pada dua granularitas waktu yang diperlakukan setara, yaitu `EUR/USD 4H` dan `EUR/USD 1D`. Untuk kedua timeframe tersebut, protokol evaluasi utama dibuat sama, yaitu `walk-forward fixed 72 bulan data latih dan 1 bulan data uji`, dengan fokus pembacaan pada lima fold terakhir (`fold 17-21`). Keseragaman protokol ini diperlukan agar perbandingan lintas-model dan lintas-timeframe dilakukan pada horizon historis serta horizon pengujian yang konsisten.

Dari sisi perangkat lunak, model deep learning diimplementasikan menggunakan `TensorFlow/Keras`, sedangkan baseline statistik menggunakan `statsmodels`. Pengolahan data, perhitungan metrik, dan penyusunan artefak hasil dibantu oleh `pandas` dan `numpy`. Jalur `FLF-LSTM` dikelola melalui runner pada folder `FLF_LSTM`, jalur `FLF-BiLSTM` dikelola melalui pipeline pada folder `FLF_BILSTM`, sedangkan baseline `ARIMA` diimplementasikan melalui runner pada folder `Arima`. Dengan susunan ini, seluruh model dapat dievaluasi di bawah kerangka eksperimen yang sebanding.

Dalam desain eksperimen ini, `ARIMA` diposisikan sebagai baseline statistik untuk membandingkan apakah model berbasis `Forex Loss Function` benar-benar memberi peningkatan yang substantif. Karena `ARIMA` bersifat univariat, prediksi candle `OHLC` dibentuk melalui empat model terpisah untuk `Open`, `High`, `Low`, dan `Close`, sedangkan `FLF-LSTM` dan `FLF-BiLSTM` memprediksi empat komponen tersebut secara simultan dalam satu model multivariat. Perbedaan ini penting untuk dinyatakan sejak awal agar pembaca memahami bahwa penelitian tidak hanya membandingkan dua arsitektur deep learning, tetapi juga membandingkannya terhadap baseline statistik yang lebih sederhana dan lebih mudah diinterpretasikan.

### 2. Optimasi Hyperparameter Model

Sebelum hasil pengujian utama dibahas, bagian ini terlebih dahulu memaparkan optimasi hyperparameter karena konfigurasi akhir `FLF-LSTM` dan `FLF-BiLSTM` tidak dipilih secara arbitrer. Seluruh konfigurasi model yang dipakai pada eksperimen final diperoleh melalui prosedur tuning yang terstruktur, sehingga pembahasan implementasi yang logis memang harus dimulai dari bagaimana konfigurasi tersebut dipilih.

Pada penelitian ini, himpunan hyperparameter yang dituning dapat dinyatakan sebagai `h = {w, u, η, E, B, λ, σ}`, dengan `w` menyatakan panjang jendela input (*window*), `u` jumlah unit tersembunyi (*units*), `η` laju pembelajaran (*learning rate*), `E` jumlah epoch, `B` ukuran batch, serta `λ` dan `σ` sebagai koefisien pada *Forex Loss Function* (`FLF`). Hyperparameter `w` menentukan panjang konteks historis yang digunakan untuk membentuk satu sampel input, `u` mengatur kapasitas representasi jaringan, `η` mengendalikan besar langkah pembaruan bobot, sedangkan `E` dan `B` memengaruhi stabilitas serta efisiensi proses pelatihan. Pada fungsi loss, `λ` dan `σ` berperan mengatur kekuatan penalti terhadap deviasi nilai `OHLC` dan struktur candle.

Karena data penelitian berbentuk deret waktu, optimasi hyperparameter harus menjaga urutan kronologis agar tidak terjadi kebocoran informasi. Oleh karena itu, penelitian ini menggunakan prosedur *grid search* bertahap (*stage-wise sequential tuning*), yaitu satu kelompok hyperparameter divariasikan pada setiap stage, sementara konfigurasi terbaik dari stage sebelumnya dipertahankan sebagai baseline untuk stage berikutnya. Pendekatan ini tidak dimaksudkan untuk membuktikan optimum global dari seluruh ruang kandidat, melainkan untuk memperoleh konfigurasi yang lebih baik secara sistematis dalam ruang pencarian yang telah didefinisikan secara terarah dan dapat dipertanggungjawabkan secara metodologis.

Perlu dibedakan bahwa pembahasan pada bagian ini dikhususkan untuk optimasi hyperparameter model `FLF-LSTM` dan `FLF-BiLSTM`. Baseline `ARIMA` tidak dituning melalui skema yang sama, melainkan melalui seleksi orde `ARIMA(p,d,q)` berbasis `AIC` pada data latih. Dengan demikian, `ARIMA` tetap masuk dalam kerangka eksperimen Bab I, tetapi posisinya adalah baseline statistik dengan mekanisme seleksi model yang berbeda secara prinsip dari tuning `FLF`. Rincian implementasi `ARIMA`, termasuk pemodelan empat seri `OHLC` secara terpisah dan hasil seleksi orde pada fold evaluasi, akan dibahas pada bagian implementasi model dan pipeline eksperimen.

#### 2.1 Optimasi hyperparameter pada 4H

Pada timeframe `4H`, optimasi hyperparameter dilakukan pada dua jalur model utama, yaitu `FLF-LSTM` dan `FLF-BiLSTM`, menggunakan ruang kandidat yang berdekatan dengan konfigurasi yang masih stabil dijalankan pada lingkungan komputasi penelitian. Kedua jalur berbagi pola stage yang hampir sama, yaitu `window sweep`, `units sweep`, `learning rate`, `lambda dan sigma`, `batch size`, dan `epoch sweep`, dengan perbedaan bahwa pada jalur `FLF-BiLSTM` eksplorasi `activation` dipertahankan pada stage awal, sedangkan pada jalur `FLF-LSTM` `activation` dikunci pada `relu`. Secara metodologis, perbedaan ini dapat diterima karena yang dipertahankan adalah prinsip evaluasi temporal dan carry-forward konfigurasi terbaik, bukan keharusan bahwa seluruh stage harus identik secara harfiah.

Hasil tuning `4H` menunjukkan bahwa pada jalur `FLF-BiLSTM`, konfigurasi terbaik awal pada `stage 1` menghasilkan `MAE_avg = 9.3712` pips, lalu membaik hingga `9.0889` pips pada `stage 5`. Pada `stage 6`, pengecekan `epoch sweep` tidak lagi memperbaiki hasil, sehingga konfigurasi praktis yang dipakai pada eksperimen final tetap dibaca sebagai konfigurasi hasil terbaik yang telah dicapai sebelum kenaikan error tersebut, yaitu `w = 12`, `u = 256`, `η = 0.0007`, `E = 50`, `B = 128`, `λ = 0.8`, dan `σ = 0.15`. Dengan pembacaan ini, tuning `FLF-BiLSTM 4H` menurunkan error sekitar `0.2823` pips atau sekitar `3.01%` dibanding baseline terbaik awal `stage 1`.

Pada jalur `FLF-LSTM 4H`, konfigurasi terbaik awal pada `stage 1` menghasilkan `MAE_avg = 9.1917` pips, lalu membaik menjadi `8.9525` pips pada konfigurasi akhir. Penurunan error ini setara sekitar `0.2392` pips atau sekitar `2.60%`. Konfigurasi akhir `FLF-LSTM 4H` adalah `w = 12`, `u = 256`, `η = 0.0009`, `E = 60`, `B = 128`, `λ = 0.8`, dan `σ = 0.1`.

Dua temuan penting dapat dicatat dari tuning `4H`. Pertama, kedua model akhirnya memilih `window` dan `units` yang sama, yaitu `w = 12` dan `u = 256`, sehingga keduanya berangkat dari kapasitas representasi historis yang setara. Kedua, perbedaan hasil akhir lebih banyak ditentukan oleh dinamika optimisasi dan bobot `FLF`, yaitu pada `η`, `E`, dan `σ`. Dengan demikian, eksperimen final `4H` tidak memperbandingkan dua model yang diatur secara sembarang, tetapi dua konfigurasi hasil seleksi terstruktur yang sudah melalui proses tuning yang dapat diaudit.

Tabulasi progres tuning `4H` disajikan pada tabel berikut agar alur perbaikan tiap stage dapat dibaca secara eksplisit.

**Tabel 1. Progres tuning hyperparameter FLF-BiLSTM pada timeframe 4H per stage.**

| Stage | Fokus | Best `MAE_avg` (pips) | Delta vs stage sebelumnya (pips) |
|---:|---|---:|---:|
| 1 | `Window sweep` | 9.3712 | 0.0000 |
| 2 | `Units sweep` | 9.3378 | 0.0333 |
| 3 | `Activation + learning rate` | 9.2032 | 0.1346 |
| 4 | `Lambda + sigma` | 9.0975 | 0.1057 |
| 5 | `Batch size` | 9.0889 | 0.0086 |
| 6 | `Epoch sweep` | 9.1196 | -0.0307 |

**Tabel 2. Progres tuning hyperparameter FLF-LSTM pada timeframe 4H per stage.**

| Stage | Fokus | Best `MAE_avg` (pips) | Delta vs stage sebelumnya (pips) |
|---:|---|---:|---:|
| 1 | `Window sweep` | 9.1917 | 0.0000 |
| 2 | `Units sweep` | 9.1917 | 0.0000 |
| 3 | `Learning rate` | 9.0669 | 0.1248 |
| 4 | `Lambda + sigma` | 9.0514 | 0.0155 |
| 5 | `Batch size` | 9.0514 | 0.0000 |
| 6 | `Epoch sweep` | 8.9525 | 0.0989 |

Pada `FLF-BiLSTM 4H`, tabel menunjukkan bahwa perbaikan terbaik praktis berhenti pada `stage 5`, sedangkan `stage 6` tidak lagi memberi penurunan error. Sebaliknya, pada `FLF-LSTM 4H`, justru `stage 6` masih memberi perbaikan tambahan yang membuat konfigurasi akhirnya lebih bersih untuk ditetapkan langsung dari stage terakhir.

#### 2.2 Optimasi hyperparameter pada 1D

Pada timeframe `1D`, optimasi hyperparameter dijalankan kembali karena karakter data harian berbeda dari `4H`, baik dari sisi jumlah sampel, skala volatilitas, maupun dinamika pola temporal yang mungkin ditangkap model. Oleh karena itu, konfigurasi final `1D` tidak diambil langsung dari hasil `4H`, tetapi ditentukan ulang melalui tuning bertahap yang tetap menjaga urutan temporal data. Pada `1D`, kedua jalur model juga menjalankan `regularization check` sebagai `stage 7`, sehingga artefak tuning memuat evaluasi tambahan terhadap `dropout` dan `l2_reg`.

Pada jalur `FLF-LSTM 1D`, konfigurasi terbaik awal pada `stage 1` menghasilkan `MAE_avg = 33.6557` pips. Setelah melalui serangkaian stage tuning, konfigurasi terpilih akhir adalah `w = 4`, `u = 128`, `η = 0.0009`, `E = 60`, `B = 64`, `λ = 0.9`, dan `σ = 0.1`, dengan `dropout = 0` dan `l2_reg = 0`, serta `selected_mae_avg_pips = 25.2757`. Artinya, tuning menurunkan error sekitar `8.3800` pips atau sekitar `24.90%` dibanding baseline terbaik awal `stage 1`. Perlu dicatat bahwa pada `stage 7`, kandidat terbaik secara lokal tidak mengalahkan konfigurasi sebelumnya, sehingga sistem mempertahankan hasil `carry_forward` dari stage terdahulu. Ini menunjukkan bahwa mekanisme pemilihan akhir pada `1D` tidak sekadar mengambil hasil stage terakhir, tetapi benar-benar mempertahankan konfigurasi global terbaik yang telah ditemukan sepanjang proses tuning.

Pada jalur `FLF-BiLSTM 1D`, konfigurasi terbaik awal pada `stage 1` menghasilkan `MAE_avg = 28.3708` pips. Setelah tuning lengkap, konfigurasi akhir terpilih menjadi `w = 6`, `u = 256`, `η = 0.0005`, `E = 50`, `B = 32`, `λ = 1.0`, dan `σ = 0.05`, dengan `dropout = 0` dan `l2_reg = 0`, serta `selected_mae_avg_pips = 24.5686`. Ini berarti tuning menurunkan error sekitar `3.8022` pips atau sekitar `13.40%` dibanding baseline terbaik pada `stage 1`.

Berbeda dari `4H`, hasil tuning `1D` menunjukkan divergensi konfigurasi yang lebih jelas antara `LSTM` dan `BiLSTM`. `FLF-LSTM 1D` cenderung memilih jendela historis yang lebih pendek dan kapasitas yang lebih ramping, sedangkan `FLF-BiLSTM 1D` mempertahankan kapasitas besar tetapi mengompensasinya dengan `learning rate` yang lebih kecil dan `batch size` yang lebih sempit. Pola ini menunjukkan bahwa perpindahan dari `4H` ke `1D` tidak sekadar mengubah angka performa, tetapi juga mengubah titik kerja optimum arsitektur. Oleh karena itu, pemisahan tuning `4H` dan `1D` memang diperlukan secara metodologis.

Karena jalur `1D` sudah memakai mekanisme `carry_forward`, tabulasi progres pada timeframe ini perlu menampilkan bukan hanya hasil terbaik lokal pada setiap stage, tetapi juga status apakah hasil stage tersebut benar-benar dipilih sebagai konfigurasi aktif atau justru hanya menjadi kandidat lokal yang tidak mengalahkan konfigurasi sebelumnya.

**Tabel 3. Progres tuning hyperparameter FLF-BiLSTM pada timeframe 1D per stage.**

| Stage | Fokus | Best `MAE_avg` pada stage (pips) | Delta vs stage sebelumnya (pips) | Status seleksi |
|---:|---|---:|---:|---|
| 1 | `Window sweep` | 28.3708 | 0.0000 | `stage_best` |
| 2 | `Units sweep` | 31.1822 | -2.8114 | `carry_forward` |
| 3 | `Learning rate` | 28.8245 | 2.3577 | `carry_forward` |
| 4 | `Lambda + sigma` | 33.5683 | -4.7438 | `carry_forward` |
| 5 | `Batch size` | 24.5686 | 8.9998 | `stage_best` |
| 6 | `Epoch sweep` | 24.5686 | 0.0000 | `stage_best` |
| 7 | `Regularization check` | 24.5686 | 0.0000 | `stage_best` |

**Tabel 4. Progres tuning hyperparameter FLF-LSTM pada timeframe 1D per stage.**

| Stage | Fokus | Best `MAE_avg` pada stage (pips) | Delta vs stage sebelumnya (pips) | Status seleksi |
|---:|---|---:|---:|---|
| 1 | `Window sweep` | 33.6557 | 0.0000 | `stage_best` |
| 2 | `Units sweep` | 31.8674 | 1.7883 | `stage_best` |
| 3 | `Learning rate` | 31.8674 | 0.0000 | `stage_best` |
| 4 | `Lambda + sigma` | 31.8186 | 0.0489 | `stage_best` |
| 5 | `Batch size` | 25.2757 | 6.5428 | `stage_best` |
| 6 | `Epoch sweep` | 31.8096 | -6.5339 | `carry_forward` |
| 7 | `Regularization check` | 31.8096 | 0.0000 | `carry_forward` |

Tabulasi di atas memperlihatkan perbedaan perilaku seleksi yang penting. Pada `FLF-BiLSTM 1D`, peningkatan paling besar justru terjadi saat `batch size` diturunkan pada `stage 5`, lalu hasil itu bertahan hingga `stage 7`. Pada `FLF-LSTM 1D`, perbaikan paling besar juga terjadi pada `stage 5`, tetapi `stage 6` dan `stage 7` hanya menghasilkan kandidat lokal yang lebih buruk. Karena itu, konfigurasi final `FLF-LSTM 1D` harus dibaca sebagai hasil `carry_forward` dari `stage 5`, bukan sebagai hasil terbaik lokal dari stage terakhir.

#### 2.3 Ringkasan konfigurasi final 4H dan 1D

Ringkasan konfigurasi akhir yang dipakai pada eksperimen final disajikan pada tabel berikut.

| Timeframe | Model | `w` | `u` | `η` | `E` | `B` | `λ` | `σ` | Catatan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4H` | `FLF-LSTM` | 12 | 256 | 0.0009 | 60 | 128 | 0.8 | 0.1 | hasil akhir tuning `4H` |
| `4H` | `FLF-BiLSTM` | 12 | 256 | 0.0007 | 50 | 128 | 0.8 | 0.15 | hasil akhir tuning `4H` |
| `1D` | `FLF-LSTM` | 4 | 128 | 0.0009 | 60 | 64 | 0.9 | 0.1 | `selected_from = carry_forward` |
| `1D` | `FLF-BiLSTM` | 6 | 256 | 0.0005 | 50 | 32 | 1.0 | 0.05 | hasil akhir stage terbaik |

Tabel di atas menunjukkan bahwa dua timeframe menghasilkan titik kerja optimum yang berbeda. Pada `4H`, kedua model cenderung memilih konteks historis menengah (`w = 12`) dan kapasitas besar (`u = 256`), sedangkan pada `1D` panjang jendela optimum justru memendek dan parameter optimisasi menjadi lebih spesifik terhadap arsitektur. Temuan ini penting karena menegaskan bahwa hyperparameter tidak dapat diperlakukan universal lintas-timeframe. Dengan kata lain, jika `4H` dan `1D` memang diposisikan setara dalam penelitian ini, maka tuning keduanya juga harus dibaca sebagai dua proses seleksi yang berbeda, bukan sebagai satu konfigurasi yang sekadar dipindahkan dari satu timeframe ke timeframe lain.

Dari sisi penulisan Bab I, posisi optimasi hyperparameter pada awal bab tetap valid karena bagian inilah yang menjembatani desain metodologis dengan konfigurasi model yang benar-benar dijalankan pada eksperimen final. Setelah pembaca memahami bagaimana konfigurasi `4H` dan `1D` dipilih, pembahasan dapat bergerak lebih natural ke implementasi pipeline dan hasil pengujian pada masing-masing timeframe.

### 3. Implementasi dan Hasil Pengujian pada Timeframe 4H

#### 3.1 Implementasi model dan pipeline eksperimen 4H

Pada timeframe `4H`, penelitian ini menjalankan tiga jalur eksperimen yang setara secara protokol evaluasi, yaitu baseline statistik `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`. Ketiganya diuji pada skema `walk-forward fixed 72 bulan data latih dan 1 bulan data uji`, dengan fokus pelaporan pada `fold 17-21`. Perbedaan utama di antara ketiganya terletak pada mekanisme pemodelan. `ARIMA` memodelkan masing-masing komponen `Open`, `High`, `Low`, dan `Close` secara terpisah melalui empat model univariat, sedangkan `FLF-LSTM` dan `FLF-BiLSTM` memprediksi empat komponen `OHLC` secara simultan dalam satu model multivariat.

Pada jalur `ARIMA 4H`, implementasi dilakukan dengan membentuk empat model `ARIMA` terpisah dan memilih orde terbaik `ARIMA(p,d,q)` pada setiap fold menggunakan `AIC` hanya pada data latih. Hasil seleksi orde menunjukkan pola yang relatif stabil, yaitu `ARIMA(1,0,0)` untuk seri `Open` dan `Close`, serta `ARIMA(2,1,2)` untuk seri `High` dan `Low`. Dengan demikian, baseline yang dipakai pada penelitian ini bukan baseline arbitrer, melainkan baseline statistik yang memiliki spesifikasi cukup konsisten terhadap struktur data yang diuji.

Pada jalur `FLF-LSTM 4H`, model menerima urutan candle historis sepanjang `w = 12` dan memetakan representasi recurrent satu arah ke empat keluaran linear `OHLC`. Konfigurasi final yang dipakai adalah `u = 256`, `η = 0.0009`, `E = 60`, `B = 128`, `λ = 0.8`, dan `σ = 0.1`, dengan jumlah parameter `268,292`. Sementara itu, pada jalur `FLF-BiLSTM 4H`, arsitektur recurrent dibangun dengan `Bidirectional(LSTM(...))` sehingga representasi dari arah maju dan arah balik digabung sebelum diproyeksikan ke keluaran `OHLC`. Konfigurasi final `FLF-BiLSTM 4H` adalah `w = 12`, `u = 256`, `η = 0.0007`, `E = 50`, `B = 128`, `λ = 0.8`, dan `σ = 0.15`, dengan jumlah parameter `536,580`.

Secara teknis, perbedaan penting antara dua model `FLF` bukan hanya pada jumlah parameter, tetapi juga pada cara mereka membentuk representasi sekuens. `FLF-LSTM` menggunakan representasi satu arah yang lebih sederhana dan lebih hemat parameter, sedangkan `FLF-BiLSTM` memakai representasi dua arah yang secara teoritis lebih kaya, tetapi juga lebih kompleks dan lebih berisiko jenuh lebih cepat. Diagram arsitektur pada Gambar 1 dan Gambar 2 memperlihatkan bentuk umum kedua model yang dipakai pada eksperimen `4H`.

![Gambar 1. Diagram arsitektur FLF-LSTM untuk prediksi OHLC EUR/USD.](../figures/png/arsitektur_flf_lstm.png)

![Gambar 2. Diagram arsitektur FLF-BiLSTM untuk prediksi OHLC EUR/USD.](../figures/png/arsitektur_flf_bilstm.png)

#### 3.2 Ringkasan hasil kuantitatif 4H

Ringkasan performa agregat untuk skenario `4H` disajikan pada tabel berikut.

| Model | Mean `MAE_avg_pips` | Best fold | Best-fold `MAE_avg_pips` | `corr^2 avg HLC` | `DA body` (%) | Jumlah parameter |
|---|---:|---:|---:|---:|---:|---:|
| `ARIMA` | 15.3941 | 21 | 12.4482 | - | - | - |
| `FLF-BiLSTM` | 12.3993 | 21 | 10.6951 | 0.9164 | 53.3870 | 536580 |
| `FLF-LSTM` | 11.3646 | 21 | 8.9525 | 0.9224 | 51.5688 | 268292 |

Berdasarkan tabel tersebut, `FLF-LSTM` memberikan performa agregat terbaik pada skenario `4H`. Dibandingkan baseline `ARIMA`, model ini menurunkan rata-rata error sebesar `4.0295` pips atau sekitar `26.18%`. `FLF-BiLSTM` juga tetap lebih baik daripada `ARIMA`, dengan penurunan error sebesar `2.9948` pips atau sekitar `19.45%`, tetapi masih tertinggal `1.0347` pips dari `FLF-LSTM`. Dengan demikian, pada pembacaan agregat `4H`, model terbaik tetap berada pada jalur `FLF-LSTM`.

Jika hasil dibaca per fold, `FLF-LSTM` memenangkan `4 dari 5 fold`, `FLF-BiLSTM` memenangkan `1 fold`, dan `ARIMA` tidak memenangkan fold mana pun. Temuan ini memperkuat kesimpulan bahwa keunggulan `FLF-LSTM` pada `4H` bukan hanya kebetulan rata-rata, tetapi juga didukung oleh konsistensi performa pada sebagian besar fold evaluasi. Selain itu, `FLF-LSTM` juga memiliki `corr^2 avg HLC` tertinggi, yaitu `0.9224`, yang menunjukkan bahwa kesesuaian pola `High-Low-Close` terhadap data aktual sedikit lebih baik daripada `FLF-BiLSTM`.

Namun pembacaan kuantitatif ini harus tetap proporsional. `Directional Accuracy` pada `FLF-BiLSTM` memang sedikit lebih tinggi daripada `FLF-LSTM`, yaitu `53.3870%` dibanding `51.5688%`, tetapi metrik arah ini tidak boleh langsung dibaca sebagai keunggulan yang kokoh. Audit visual pada subbagian berikut menunjukkan adanya problem collapse arah body candle pada sebagian keluaran prediksi, sehingga keunggulan tipis pada `Directional Accuracy` masih harus diperlakukan hati-hati. Selain itu, pada komponen `Close`, baseline `ARIMA` masih lebih baik daripada kedua model `FLF`, sehingga superioritas model deep learning pada penelitian ini lebih tepat dibaca sebagai keunggulan agregat pada struktur `OHLC`, bukan dominasi absolut pada setiap target individual.

#### 3.3 Analisis konvergensi, overfitting, dan diagnostik residual model 4H

Analisis lanjutan pada skenario `4H` dilakukan agar model terbaik tidak hanya ditentukan oleh error yang kecil, tetapi juga oleh kualitas proses pelatihan dan perilaku residual forecast. Pada `FLF-LSTM` dan `FLF-BiLSTM`, pembacaan dilakukan melalui kurva `loss` dan `val_loss`, sedangkan pada `ARIMA` pembacaan yang setara dilakukan melalui diagnostik residual, `AIC/BIC`, dan uji autokorelasi residual. Grafik `gradient loss` yang tersedia pada repo diperlakukan sebagai proxy perubahan loss per epoch (`dLoss`), sehingga fungsinya adalah membaca kecepatan konvergensi dan plateau, bukan gradient parameter model.

| Model | Rata-rata epoch | `loss_end` | `val_end` | Gap akhir | Pembacaan umum |
|---|---:|---:|---:|---:|---|
| `FLF-LSTM` | 53.8 | 0.000485 | 0.000547 | 0.000062 | konvergen, overfitting ringan, generalisasi paling stabil |
| `FLF-BiLSTM` | 37.6 | 0.000498 | 0.000597 | 0.000099 | konvergen, lebih cepat jenuh, overfitting ringan hingga moderat |

Pada `FLF-LSTM`, validation loss umumnya mencapai titik minimum mendekati akhir training, yaitu sekitar `95.89%` dari total epoch. Pola ini menunjukkan bahwa model berhasil konvergen tanpa indikasi underfitting, dan gejala overfitting yang muncul masih tergolong ringan. Pada `FLF-BiLSTM`, titik minimum validation loss rata-rata tercapai lebih awal, sekitar `89.30%` dari total epoch, lalu pada beberapa fold validation loss memburuk ketika training loss masih turun. Dengan demikian, `FLF-BiLSTM` juga konvergen, tetapi generalisasinya lebih cepat jenuh dibanding `FLF-LSTM`.

Untuk baseline `ARIMA`, analisis yang relevan bukan kurva loss berbasis epoch, melainkan diagnostik residual forecast. Pada lima fold terakhir skenario `4H`, `ARIMA` menghasilkan `combined close residual bias = 0.7157` pips, `combined residual std = 22.3251` pips, `lag-1 autocorrelation = -0.0018`, `Ljung-Box p-value lag 10 = 0.0566`, dan `lag 20 = 0.0500`. Hasil ini menunjukkan bahwa residual forecast `ARIMA` relatif stabil dan tidak memperlihatkan bukti kuat autokorelasi serial pada lag pendek, walaupun pada horizon gabungan yang lebih panjang masih ada indikasi lemah bahwa sebagian struktur temporal belum sepenuhnya hilang. Dengan kata lain, `ARIMA` tetap merupakan baseline statistik yang interpretatif dan cukup stabil, tetapi kualitas generalisasinya pada skenario `4H` masih berada di bawah dua model `FLF`.

Secara keseluruhan, analisis ini memperkuat pembacaan kuantitatif sebelumnya. `FLF-LSTM` tidak hanya memiliki error agregat terendah, tetapi juga menunjukkan dinamika pelatihan yang paling sehat dan stabil. `FLF-BiLSTM` tetap kompetitif dan masih mengungguli `ARIMA`, tetapi lebih cepat jenuh. Sementara itu, `ARIMA` tetap relevan sebagai baseline statistik yang stabil dan mudah dibaca, terutama karena ia masih kompetitif pada komponen `Close`.

#### 3.4 Visualisasi hasil kalkulasi 4H

Visualisasi pada skenario `4H` disusun bertahap, dimulai dari kurva loss, dilanjutkan dengan visualisasi actual vs predicted `OHLC` pada lima fold terakhir, lalu diakhiri dengan inspeksi detail `fold 21` melalui overlay candle dan hubungan error avg terhadap `ATR6` serta `ATR12`. Susunan ini sengaja dipilih agar pembacaan gambar mengikuti alur analisis: dari perilaku pelatihan, ke kualitas prediksi agregat, lalu ke bentuk detail output prediksi pada satu fold representatif.

Kurva loss pada Gambar 3 dan Gambar 4 menunjukkan perbedaan dinamika pelatihan dua model `FLF`. `FLF-LSTM` mencapai plateau yang lebih stabil dan mempertahankan validation loss yang lebih sehat hingga akhir training, sedangkan `FLF-BiLSTM` lebih cepat jenuh. Pembacaan visual ini konsisten dengan analisis kuantitatif pada subbagian sebelumnya.

![Gambar 3. Kurva loss dan validation loss FLF-BiLSTM pada lima fold terakhir skenario 4H.](../../FLF_BILSTM/results/screenshots/loss_wf72_test1_last5_bilstm.png)

![Gambar 4. Kurva loss dan validation loss FLF-LSTM pada lima fold terakhir skenario 4H.](../../FLF_LSTM/results/screenshots/loss_wf72_test1_lstm.png)

Gambar 5 dan Gambar 6 memperlihatkan visualisasi actual vs predicted `OHLC` pada gabungan lima fold terakhir. Secara umum, garis aktual dan prediksi bertumpang tindih cukup rapat pada komponen `Open`, `High`, dan `Low`, terutama pada `FLF-LSTM`. Temuan visual ini konsisten dengan hasil kuantitatif bahwa keunggulan model berbasis `FLF` terutama tampak pada kemampuan menjaga struktur multivariat candle. Namun pada komponen `Close`, visualisasi tetap harus dibaca bersama hasil metrik, karena `ARIMA` masih lebih baik pada target tersebut.

![Gambar 5. Visualisasi actual vs predicted OHLC FLF-BiLSTM pada lima fold terakhir skenario 4H.](../../FLF_BILSTM/results/screenshots/ohlc_dot_wf72_test1_last5_bilstm.png)

![Gambar 6. Visualisasi actual vs predicted OHLC FLF-LSTM pada lima fold terakhir skenario 4H.](../../FLF_LSTM/results/screenshots/ohlc_dot_wf72_test1_last5_lstm.png)

Inspeksi detail pada `fold 21` memperlihatkan persoalan penting yang harus diakui secara eksplisit. Pada `FLF-LSTM`, seluruh candle prediksi pada fold ini bersifat bullish, yaitu `132 dari 132` sampel memiliki `pred_close > pred_open`, sedangkan data aktual terdiri dari `70` candle bullish, `61` candle bearish, dan `1` doji. Artinya, overlay candle pada Gambar 7 masih berguna untuk membaca kedekatan level harga dan rentang candle, tetapi belum dapat dibaca sebagai bukti bahwa model telah mempelajari polaritas body candle dengan benar. Masalah serupa juga muncul pada `FLF-BiLSTM`, di mana seluruh candle prediksi pada fold 21 juga bullish. Karena itu, baik pada `LSTM` maupun `BiLSTM`, visual overlay harus dibaca sebagai ilustrasi kedekatan level/range, bukan sebagai bukti kematangan sinyal bullish-bearish.

![Gambar 7. Cuplikan overlay true vs predicted candle FLF-LSTM pada fold 21 skenario 4H.](../../FLF_LSTM/results/screenshots/mae_atr_fold21_overlay_lstm.png)

![Gambar 8. Perbandingan error avg per candle FLF-LSTM terhadap ATR6 dan ATR12 pada fold 21 skenario 4H.](../../FLF_LSTM/results/screenshots/mae_atr_fold21_error_avg_atr_lstm.png)

Pada Gambar 8, `FLF-LSTM` menunjukkan mean `MAE avg fold 21 = 8.9525` pips, sedangkan rata-rata `ATR6` dan `ATR12` masing-masing sekitar `26.7937` pips dan `26.7016` pips. Dengan demikian, error rata-rata model hanya sekitar `33.41%` dari `ATR6` dan `33.53%` dari `ATR12`, dengan sekitar `98.48%` titik error avg berada di bawah `ATR6` dan `97.73%` di bawah `ATR12`. Pembacaan ini penting karena menunjukkan bahwa deviasi level/range prediksi masih relatif kecil dibanding volatilitas acuan pasar. Akan tetapi, batas klaimnya harus dijaga: hubungan `MAE` terhadap `ATR` di sini hanya mendukung interpretasi akurasi level harga, bukan pembuktian bahwa arah bullish-bearish candle telah direpresentasikan dengan benar ataupun bahwa model telah tervalidasi sebagai sistem trading lengkap.

![Gambar 9. Cuplikan overlay true vs predicted candle FLF-BiLSTM pada fold 21 skenario 4H.](../../FLF_BILSTM/results/screenshots/mae_atr_fold21_overlay_bilstm.png)

![Gambar 10. Perbandingan error avg per candle FLF-BiLSTM terhadap ATR6 dan ATR12 pada fold 21 skenario 4H.](../../FLF_BILSTM/results/screenshots/mae_atr_fold21_error_avg_atr_bilstm.png)

Pada `FLF-BiLSTM`, mean `MAE avg fold 21 = 10.6951` pips, sedangkan `ATR6` dan `ATR12` rata-ratanya juga berada di sekitar `26.7937` pips dan `26.7016` pips. Artinya, error rata-rata model masih hanya sekitar `39.92%` dari `ATR6` dan `40.05%` dari `ATR12`, dengan sekitar `94.70%` titik error avg berada di bawah `ATR6` maupun `ATR12`. Ini menunjukkan bahwa prediksi `BiLSTM` juga cukup dekat terhadap volatilitas acuan pasar pada level harga, tetapi margin errornya memang sedikit lebih besar daripada `FLF-LSTM`. Audit cepat terhadap lima fold terakhir juga menunjukkan bahwa problem collapse arah body bukan insiden tunggal pada satu gambar, karena pola satu-arah muncul pada `4 dari 5 fold` terakhir untuk kedua model `FLF`.

#### 3.5 Pembacaan praktis dan keterbatasan 4H

Jika dibaca dari sisi praktis, hasil `4H` menunjukkan bahwa `FLF-LSTM` dan `FLF-BiLSTM` sudah cukup kuat sebagai alat bantu estimasi level/range `OHLC`, terutama ketika error dibaca relatif terhadap volatilitas pasar melalui `ATR`. Pada level ini, model dapat memberi gambaran tentang posisi harga berikutnya yang masih masuk akal terhadap rentang pergerakan pasar terbaru. Namun interpretasi tersebut harus dibatasi pada fungsi analitis untuk mendukung pembacaan pasar, bukan sebagai klaim bahwa model telah tervalidasi sebagai sistem trading lengkap.

Keterbatasan utama pada skenario `4H` terletak pada struktur arah body candle. Walaupun `Directional Accuracy` masih dapat dihitung, metrik ini menjadi rawan bias ketika keluaran model collapse ke satu arah dominan. Pada `fold 21`, nilai `Directional Accuracy` yang mendekati proporsi bullish aktual tidak lagi mencerminkan kemampuan diskriminatif model dalam membedakan bullish dan bearish. Karena itu, pada tahap ini model `FLF` lebih aman dibaca sebagai prediktor level/range harga daripada sebagai generator sinyal arah body candle yang sudah mapan.

Dari seluruh pembacaan `4H`, posisi model dapat diringkas sebagai berikut. `FLF-LSTM` adalah model paling kuat untuk skenario utama karena unggul pada `MAE_avg_pips`, `corr^2 avg HLC`, konsistensi antar fold, dan kesehatan dinamika pelatihan. `FLF-BiLSTM` tetap relevan sebagai pembanding arsitektural karena masih berada di atas `ARIMA` pada pembacaan agregat, walaupun generalisasinya lebih cepat jenuh. Sementara itu, `ARIMA` tetap penting sebagai baseline statistik yang sederhana, interpretatif, dan masih kompetitif pada komponen `Close`. Dengan dasar ini, eksperimen `4H` sudah memberi fondasi yang kuat untuk kemudian dibandingkan secara simetris dengan hasil `1D`.
