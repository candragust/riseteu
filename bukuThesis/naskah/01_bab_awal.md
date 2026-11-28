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
