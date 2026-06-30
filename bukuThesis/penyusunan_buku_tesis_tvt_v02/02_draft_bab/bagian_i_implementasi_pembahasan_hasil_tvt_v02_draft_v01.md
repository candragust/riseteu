# I. IMPLEMENTASI DAN PEMBAHASAN HASIL

Bagian ini membahas implementasi, protokol pengujian, hasil evaluasi, dan pembahasan terhadap tiga pendekatan prediksi `Open`, `High`, `Low`, dan `Close` (OHLC) pada pasangan mata uang `EUR/USD`. Tiga pendekatan yang dievaluasi adalah `ARIMA` sebagai baseline statistik klasik, `FLF-LSTM`, dan `FLF-BiLSTM`. Evaluasi dilakukan pada dua kerangka waktu, yaitu `H4` sebagai skenario utama dan `D1` sebagai validasi lintas-kerangka waktu.

Seluruh angka utama pada bagian ini menggunakan hasil eksperimen akhir. Desain eksperimen memisahkan fold tuning dan fold evaluasi akhir secara kronologis. Fold `13-18` digunakan untuk tuning hiperparameter, sedangkan fold `19-21` digunakan sebagai evaluasi akhir setelah konfigurasi model dibekukan. Pemisahan ini penting agar hasil akhir tidak tercampur dengan fold yang sebelumnya sudah dipakai untuk memilih konfigurasi.

Alur pembahasan pada Bagian I ditunjukkan pada Gambar 6. Diagram ini menempatkan alur implementasi, evaluasi H4, evaluasi D1, sintesis lintas-kerangka waktu, dan kesimpulan sebagai satu rangkaian pembahasan.

![Gambar 6. Alur pembahasan Bagian I](diagram_alur_analisis_bagian_i.png)

## I.1 Ruang Lingkup Implementasi dan Dasar Pelaporan

Implementasi penelitian difokuskan pada prediksi satu langkah ke depan (`1-step ahead`) terhadap empat komponen harga `Open`, `High`, `Low`, dan `Close` pada pasangan `EUR/USD`. Pada tahap ini, input model dibatasi pada data `OHLC-only`. Artinya, eksperimen utama belum memasukkan indikator teknikal tambahan seperti `RSI`, `MACD`, `ATR`, volume, kalender ekonomi, maupun fitur eksternal lain. Pembatasan ini dilakukan agar kemampuan dasar masing-masing model dapat dinilai terlebih dahulu sebelum penelitian dilanjutkan ke tahap rekayasa fitur.

Tiga model yang dibandingkan memiliki karakter yang berbeda. `ARIMA` digunakan sebagai baseline statistik klasik dan memprediksi setiap komponen OHLC secara terpisah. `FLF-LSTM` dan `FLF-BiLSTM` merupakan model deep learning berbasis `Forex Loss Function` yang memprediksi empat komponen OHLC secara simultan. Perbedaan tersebut membuat pembahasan mencakup nilai error akhir dan implikasi struktural dari cara setiap model menghasilkan prediksi candle.

Skenario `H4` ditempatkan sebagai skenario utama penelitian karena jumlah data uji per fold lebih besar dan merepresentasikan dinamika intraday. Skenario `D1` ditempatkan sebagai validasi lintas-kerangka waktu untuk melihat apakah pola keunggulan model tetap bertahan pada data harian yang lebih kasar dan memiliki jumlah sampel lebih kecil.

Angka utama pada bagian ini diturunkan dari kelompok konten evaluasi berikut.

**Ringkasan kelompok konten evaluasi**

| Kelompok konten | Peran dalam pelaporan |
| --- | --- |
| Ringkasan perbandingan H4 | Dasar pemilihan model utama pada skenario intraday |
| Ringkasan perbandingan D1 | Dasar validasi lintas-kerangka waktu |
| Metrik per komponen OHLC | Dasar analisis kekuatan dan kelemahan tiap komponen harga |
| Metrik per fold | Dasar pemeriksaan konsistensi hasil evaluasi |
| Relasi MAE terhadap ATR dan diagnostik residual | Dasar pembacaan error relatif terhadap volatilitas dan pola residual |

## I.2 Lingkungan Implementasi dan Alur Eksperimen

Implementasi dilakukan menggunakan bahasa pemrograman Python. Pipeline deep learning dibangun dengan `TensorFlow/Keras`, sedangkan baseline statistik `ARIMA` dibangun menggunakan pustaka `statsmodels`. Pengolahan data, agregasi metrik, dan pembuatan visualisasi dibantu oleh `pandas`, `numpy`, serta `plotly`.

Lingkungan komputasi yang digunakan mendukung eksekusi deep learning dengan GPU. Pada konfigurasi lingkungan eksperimen, TensorFlow yang digunakan adalah versi `2.15.1`, dan GPU yang terdeteksi adalah `NVIDIA GeForce GTX 1660 SUPER`. Alur eksperimen juga dilengkapi mekanisme pemantauan dan pencatatan proses eksperimen agar eksperimen panjang tetap dapat diaudit.

Struktur implementasi utama diringkas pada Tabel 8.

**Tabel 8. Lingkungan dan struktur implementasi**

| Komponen | Keterangan |
| --- | --- |
| Bahasa | Python |
| Deep learning | TensorFlow/Keras |
| Baseline statistik | statsmodels ARIMA |
| Pengolahan data | pandas, numpy |
| Visualisasi | plotly |
| Pipeline FLF-LSTM | Pelatihan, tuning, evaluasi, dan visualisasi model LSTM |
| Pipeline FLF-BiLSTM | Pelatihan, tuning, evaluasi, dan visualisasi model BiLSTM |
| Pipeline ARIMA | Pemodelan statistik, evaluasi, dan diagnostik residual |
| Split eksperimen | Pembagian kronologis data latih, validasi, dan uji |
| Evaluasi akhir | Ringkasan metrik, perbandingan model, dan audit pendukung |

Keterlacakan eksperimen dijaga melalui catatan eksekusi, ringkasan metrik, dan visual evaluasi. Dalam naskah ini, jejak teknis tersebut diringkas berdasarkan topik dan fungsi tanpa menampilkan lokasi penyimpanan atau nama internal alur kerja.

## I.3 Dataset, Prapemrosesan, dan Desain Split Eksperimen

Dataset yang digunakan adalah data candlestick `EUR/USD` pada kerangka waktu `H4` dan `D1`. Kedua dataset dinormalisasi ke struktur kolom `open`, `high`, `low`, dan `close`.

Setiap fold pada eksperimen dibangun secara kronologis dari tiga segmen berurutan, yaitu data latih inti, data validasi, dan data uji. Segmen latih inti digunakan untuk melatih model, segmen validasi digunakan untuk pemantauan model deep learning dan proses tuning, sedangkan segmen uji digunakan untuk evaluasi akhir pada fold tersebut. Dengan desain ini, urutan waktu tetap dijaga dan data uji tidak digunakan untuk memilih konfigurasi.

### I.3.1 Kebijakan Split Eksperimen

Pada desain eksperimen ini, subset tuning dan subset evaluasi akhir dipisahkan secara tegas. Fold `13-18` digunakan sebagai subset tuning, sedangkan fold `19-21` digunakan sebagai subset evaluasi akhir. Tidak ada overlap antara dua subset tersebut.

**Tabel 9. Kebijakan fold eksperimen**

| Komponen | Fold |
| --- | --- |
| Jendela fold terkini | 13, 14, 15, 16, 17, 18, 19, 20, 21 |
| Subset tuning | 13, 14, 15, 16, 17, 18 |
| Subset evaluasi akhir | 19, 20, 21 |
| Overlap tuning dan evaluasi | Tidak ada |

Dengan memisahkan subset tuning dan evaluasi, performa pada fold evaluasi akhir menjadi hasil yang lebih independen terhadap proses seleksi hiperparameter.

### I.3.2 Split Evaluasi H4

Untuk kerangka waktu `H4`, pola split yang digunakan adalah `71 bulan` data latih inti, `1 bulan` data validasi, dan `1 bulan` data uji. Ringkasan fold evaluasi akhir H4 ditunjukkan pada Tabel 10.

**Tabel 10. Split evaluasi H4**

| Fold | Data Latih Inti | Data Validasi | Data Uji | Sampel Latih | Sampel Validasi | Sampel Uji |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 s.d. 2025-05-30 | 2025-06-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 9211 | 132 | 138 |
| 20 | 2019-08-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 9205 | 138 | 126 |
| 21 | 2019-09-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 2025-09-02 s.d. 2025-10-01 | 9217 | 126 | 132 |

Jumlah sampel uji H4 relatif lebih besar daripada D1. Oleh karena itu, hasil H4 menjadi dasar utama pemilihan model pada penelitian ini.

### I.3.3 Split Evaluasi D1

Untuk kerangka waktu `D1`, pola split yang digunakan adalah `69 bulan` data latih inti, `3 bulan` data validasi, dan `1 bulan` data uji. Periode validasi dibuat lebih panjang dibanding H4 karena jumlah candle harian dalam satu bulan relatif sedikit. Ringkasan fold evaluasi akhir D1 ditunjukkan pada Tabel 11.

**Tabel 11. Split evaluasi D1**

| Fold | Data Latih Inti | Data Validasi | Data Uji | Sampel Latih | Sampel Validasi | Sampel Uji |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 19 | 2019-07-02 s.d. 2025-04-01 | 2025-04-02 s.d. 2025-07-01 | 2025-07-02 s.d. 2025-08-01 | 1493 | 65 | 23 |
| 20 | 2019-08-02 s.d. 2025-05-01 | 2025-05-02 s.d. 2025-08-01 | 2025-08-04 s.d. 2025-09-01 | 1492 | 66 | 21 |
| 21 | 2019-09-02 s.d. 2025-05-30 | 2025-06-02 s.d. 2025-09-01 | 2025-09-02 s.d. 2025-10-01 | 1492 | 66 | 22 |

Jumlah sampel uji D1 hanya sekitar 21 sampai 23 candle per fold. Karena itu, hasil D1 tetap penting sebagai validasi lintas-kerangka waktu, tetapi interpretasinya harus lebih hati-hati dibanding H4.

## I.4 Implementasi Model

### I.4.1 Implementasi FLF-LSTM

`FLF-LSTM` dibangun sebagai model recurrent neural network yang menerima input berupa jendela historis OHLC dan menghasilkan empat output sekaligus, yaitu prediksi `Open`, `High`, `Low`, dan `Close`. Dengan desain ini, model mempelajari relasi antarkomponen candle secara simultan.

Arsitektur dasar `FLF-LSTM` terdiri atas `InputLayer`, satu layer `LSTM`, dan layer output `Dense(4)`. Fungsi loss yang digunakan adalah `Forex Loss Function`, yang memiliki parameter `lambda` dan `sigma`. Parameter `lambda` berperan mengatur bobot komponen loss, sedangkan `sigma` mengatur sensitivitas penalty. Pada bagian ini, `lambda` dan `sigma` dibahas sebagai bagian dari desain loss, bukan sebagai jaminan bahwa model otomatis menghasilkan candle yang sempurna secara arah.

Secara operasional, pipeline `FLF-LSTM` mencakup pembacaan data, pembentukan window, standardisasi berdasarkan data latih, pelatihan model, penyimpanan prediksi, pencatatan riwayat loss, dan agregasi metrik evaluasi.

### I.4.2 Implementasi FLF-BiLSTM

`FLF-BiLSTM` menggunakan arsitektur `Bidirectional(LSTM(...))`. Secara input dan output, model ini sama dengan `FLF-LSTM`, yaitu menerima window OHLC dan menghasilkan prediksi empat komponen OHLC secara simultan. Perbedaannya terletak pada penggunaan representasi dua arah pada layer LSTM.

`BiLSTM` digunakan sebagai pembanding arsitektural terhadap `LSTM`, bukan sebagai asumsi bahwa model dua arah pasti lebih unggul. Hasil eksperimen justru menunjukkan bahwa keunggulan arsitektur bersifat kontekstual terhadap kerangka waktu: `FLF-LSTM` lebih kuat pada H4, sedangkan `FLF-BiLSTM` lebih kuat pada D1.

Secara operasional, pipeline `FLF-BiLSTM` mengikuti prosedur yang sama dengan `FLF-LSTM`, tetapi menggunakan layer LSTM dua arah sebelum layer output. Perbandingan kedua model tetap adil karena perbedaan utamanya berada pada arsitektur recurrent.

### I.4.3 Implementasi ARIMA

`ARIMA` digunakan sebagai baseline statistik klasik. Karena `ARIMA` bersifat univariat, prediksi OHLC dilakukan dengan membangun model terpisah untuk setiap komponen harga. Pada setiap fold terdapat empat model `ARIMA`, masing-masing untuk `Open`, `High`, `Low`, dan `Close`.

Pemilihan orde `ARIMA` dilakukan menggunakan grid search terbatas berbasis `AIC`. Ruang kandidat yang digunakan adalah `p = [0, 1, 2]`, `d = [0, 1]`, dan `q = [0, 1, 2]`. Pemilihan orde dilakukan pada data latih, sehingga data uji tetap menjadi data yang belum terlihat oleh model.

Keterbatasan utama desain ini adalah candle coherence tidak dijamin otomatis. Karena setiap komponen OHLC diprediksi secara independen, sangat mungkin `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`, meskipun `pred_high` tidak lebih kecil daripada `pred_low`.

Secara operasional, pipeline `ARIMA` mencakup pemilihan orde, pelatihan model per komponen OHLC, prediksi pada segmen uji, agregasi metrik, audit candle coherence, dan diagnostik residual.

## I.5 Optimasi Hiperparameter

Optimasi hiperparameter untuk `FLF-LSTM` dan `FLF-BiLSTM` dilakukan dengan pendekatan grid search bertahap. Setiap tahap menguji satu kelompok hiperparameter, lalu kandidat terbaik dibandingkan dengan konfigurasi terbaik global yang sudah ditemukan pada tahap sebelumnya. Dengan mekanisme ini, konfigurasi akhir diambil dari konfigurasi global terbaik, bukan sekadar kandidat tahap terakhir.

Tuning dilakukan pada fold `13-18`. Setelah konfigurasi akhir dibekukan, evaluasi akhir dilakukan pada fold `19-21`. Setiap tahap tuning diringkas berdasarkan nilai `MAE AVG`, kemudian konfigurasi terbaik global dibawa ke tahap berikutnya apabila kandidat baru tidak memperbaiki performa.

**Tabel 12. Konfigurasi akhir model FLF**

| Kerangka Waktu | Model | Window | Units | Activation | LR | Epochs | Lambda | Sigma | Batch | L2 Reg |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10 | 256 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 | 0.0 |
| H4 | FLF-BiLSTM | 12 | 256 | tanh | 0.0003 | 50 | 0.8 | 0.15 | 128 | 0.0 |
| D1 | FLF-LSTM | 4 | 128 | relu | 0.0009 | 60 | 0.8 | 0.1 | 96 | 0.00001 |
| D1 | FLF-BiLSTM | 4 | 256 | relu | 0.0007 | 50 | 1.0 | 0.05 | 32 | 0.0 |

**Tabel 13. Ringkasan konfigurasi terpilih hasil tuning**

| Kerangka Waktu | Model | Konfigurasi terpilih | Rerata MAE AVG Tuning |
| --- | --- | --- | ---: |
| H4 | FLF-LSTM | `window=10`, `units=256`, `activation=relu`, `lr=0.0009`, `epochs=60`, `lambda=0.8`, `sigma=0.1`, `batch=96` | 13.038886 |
| H4 | FLF-BiLSTM | `window=12`, `units=256`, `activation=tanh`, `lr=0.0003`, `epochs=50`, `lambda=0.8`, `sigma=0.15`, `batch=128` | 13.665059 |
| D1 | FLF-LSTM | `window=4`, `units=128`, `activation=relu`, `lr=0.0009`, `epochs=60`, `lambda=0.8`, `sigma=0.1`, `batch=96`, `l2=0.00001` | 38.184672 |
| D1 | FLF-BiLSTM | `window=4`, `units=256`, `activation=relu`, `lr=0.0007`, `epochs=50`, `lambda=1.0`, `sigma=0.05`, `batch=32` | 30.685042 |

Hasil tuning menunjukkan bahwa konfigurasi terbaik tidak selalu berasal dari model yang paling kompleks. Pada H4, `FLF-LSTM` menjadi konfigurasi paling kuat pada evaluasi akhir meskipun `FLF-BiLSTM` memiliki struktur yang lebih besar. Sebaliknya, pada D1, `FLF-BiLSTM` menjadi konfigurasi paling kuat. Hal ini memperlihatkan bahwa manfaat arsitektur bergantung pada karakter kerangka waktu.

## I.6 Protokol Evaluasi dan Metrik

Evaluasi dilakukan pada fold `19-21` setelah konfigurasi akhir dibekukan. Metrik utama yang digunakan adalah `MAE` dalam satuan pips. Metrik ini dipilih karena langsung mengukur besarnya deviasi prediksi terhadap nilai aktual pada konteks harga forex.

**Tabel 14. Definisi metrik evaluasi**

| Metrik | Definisi | Fungsi interpretasi |
| --- | --- | --- |
| `MAE Open` | Rata-rata absolut error komponen Open | Membaca error per komponen |
| `MAE High` | Rata-rata absolut error komponen High | Membaca error range atas |
| `MAE Low` | Rata-rata absolut error komponen Low | Membaca error range bawah |
| `MAE Close` | Rata-rata absolut error komponen Close | Membaca error penutupan |
| `MAE AVG` | Rata-rata MAE Open, High, Low, Close | Metrik utama agregat |
| `MAE AVG HLC` | Rata-rata MAE High, Low, Close | Fokus pada range dan close |
| `R²_corr AVG HLC` | Rata-rata squared correlation High, Low, Close | Membaca kesesuaian pola aktual-prediksi |
| `R²_det AVG HLC` | Rata-rata koefisien determinasi (coefficient of determination) High, Low, Close | Membaca proporsi variasi aktual yang dijelaskan oleh prediksi |
| `Akurasi Arah (DA)` | Kesesuaian tanda `close - open` | Metrik pendukung arah body |
| `MAE AVG / ATR12` | Rasio MAE AVG terhadap ATR12 | Membaca error relatif terhadap volatilitas |
| Candle coherence | Audit validitas hubungan OHLC prediksi | Penting untuk output candle |

`R²_corr` dihitung dengan persamaan `R²_corr = corr(y, y_hat)²`, sedangkan `R²_det` dihitung dengan persamaan `R²_det = 1 - sum((y_i - y_hat_i)^2) / sum((y_i - y_bar)^2)`. Pemisahan ini diperlukan agar squared correlation tidak disamakan dengan koefisien determinasi berbasis error kuadrat. `Akurasi Arah (DA)` tidak dijadikan dasar utama pemilihan model. Metrik ini hanya membaca apakah arah body candle prediksi sama dengan aktual. Pada penelitian ini, model lebih tepat dipahami sebagai alat estimasi level dan range harga OHLC daripada sebagai pembacaan arah body candle yang siap dipakai untuk perdagangan langsung.

## I.7 Hasil Pengujian H4

Hasil H4 menjadi fokus utama pembahasan karena jumlah sampel evaluasi lebih besar dan dinamika intraday lebih kaya dibanding D1. Pada evaluasi akhir, ketiga model dibandingkan pada fold `19-21`.

### I.7.1 Ringkasan Hasil H4

**Tabel 15. Ringkasan hasil H4**

| Model | Rerata MAE AVG | Rerata MAE AVG HLC | Rerata R²_corr HLC | Rerata R²_det HLC | Akurasi Arah (DA) | Fold MAE Terendah | Total Sampel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.1898 | 13.8948 | 0.8821 | 0.8760 | 50.25% | 21 | 396 |
| FLF-LSTM | 10.5792 | 12.6981 | 0.9120 | 0.9044 | 50.00% | 21 | 396 |
| FLF-BiLSTM | 11.3987 | 13.3796 | 0.8931 | 0.8894 | 52.21% | 21 | 396 |

Berdasarkan Tabel 15, `FLF-LSTM` menjadi model utama pada H4 berdasarkan rerata `MAE AVG`, `R²_corr AVG HLC`, dan `R²_det AVG HLC`. Model ini menghasilkan `MAE AVG` sebesar `10.5792` pips, lebih rendah daripada `FLF-BiLSTM` sebesar `11.3987` pips dan `ARIMA` sebesar `14.1898` pips. Dari sisi kesesuaian pola aktual-prediksi, `FLF-LSTM` menghasilkan `R²_corr AVG HLC` tertinggi, yaitu `0.9120`. Dari sisi koefisien determinasi, `FLF-LSTM` juga menghasilkan `R²_det AVG HLC` tertinggi, yaitu `0.9044`.

`FLF-BiLSTM` unggul pada `Akurasi Arah (DA)` dengan nilai `52.21%`. Namun, karena DA hanya mengukur arah body candle dan tidak mengukur besarnya deviasi harga, keunggulan ini tidak cukup untuk menjadikan `FLF-BiLSTM` sebagai model utama H4. `ARIMA` tetap penting sebagai baseline statistik, tetapi performa agregatnya masih tertinggal dari dua model FLF.

![Gambar 7. Ringkasan perbandingan model H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_comparison_summary.png)

Gambar 7 memperjelas bahwa `FLF-LSTM` merupakan model utama pada H4. Model ini menghasilkan `MAE AVG` sebesar `10.5792` pips, lebih rendah daripada `ARIMA` sebesar `14.1898` pips dan `FLF-BiLSTM` sebesar `11.3987` pips. Selisih `FLF-LSTM` terhadap `ARIMA` mencapai `3.6106` pips atau sekitar `25.45%`, sedangkan selisihnya terhadap `FLF-BiLSTM` mencapai `0.8195` pips atau sekitar `7.19%`. Dari sisi kesesuaian pola, `FLF-LSTM` menghasilkan `R²_corr AVG HLC` tertinggi sebesar `0.9120`. Dari sisi koefisien determinasi, `FLF-LSTM` juga menghasilkan `R²_det AVG HLC` tertinggi sebesar `0.9044`.

Temuan pada Gambar 7 juga menunjukkan konsistensi keunggulan `FLF-LSTM`, bukan sekadar nilai rata-rata yang lebih baik. Model ini memperoleh nilai terbaik pada `MAE AVG`, `R²_corr AVG HLC`, dan `R²_det AVG HLC` di seluruh fold evaluasi. Pada pembacaan per komponen, `FLF-LSTM` unggul untuk `Open`, `High`, dan `Low`, sedangkan `ARIMA` masih lebih rendah pada `MAE Close`. Pola ini menunjukkan bahwa `FLF-LSTM` lebih kuat dalam membaca struktur harga intraperiode, terutama pada komponen yang berkaitan dengan range candle.

Metrik `Akurasi Arah (DA)` memberi catatan berbeda. `FLF-BiLSTM` memiliki DA tertinggi sebesar `52.21%` dan memperoleh nilai DA terbaik pada dua dari tiga fold, tetapi metrik arah ini tidak sejalan dengan metrik error agregat, `R²_corr`, dan `R²_det`. DA berperan sebagai indikator pendukung arah body candle, bukan dasar utama pemilihan model. Gambar tersebut juga menegaskan keterbatasan baseline ARIMA dari sisi candle coherence, yaitu terdapat `90` invalid candle dari `396` sampel atau sekitar `22.73%`, meskipun tidak ditemukan kasus `pred_high < pred_low`. `ARIMA` tetap berguna sebagai baseline statistik, tetapi pemilihan model utama H4 lebih tepat diarahkan pada `FLF-LSTM` karena model ini menyeimbangkan error rendah, kesesuaian pola yang kuat, dan konsistensi fold.

### I.7.2 Perbandingan Per Komponen OHLC H4

Perbandingan per komponen diperlukan karena model dengan performa agregat terbaik tidak selalu unggul pada seluruh komponen OHLC. Ringkasan per komponen H4 ditunjukkan pada Tabel 16.

**Tabel 16. Perbandingan per komponen OHLC H4**

| Model | MAE Open | MAE High | MAE Low | MAE Close | R²_corr Open | R²_corr High | R²_corr Low | R²_corr Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 15.0749 | 13.4538 | 13.4440 | 14.7866 | 0.8729 | 0.8802 | 0.8911 | 0.8750 |
| FLF-LSTM | 4.2225 | 11.6703 | 11.0871 | 15.3369 | 0.9941 | 0.9198 | 0.9462 | 0.8699 |
| FLF-BiLSTM | 5.4557 | 12.1892 | 11.9967 | 15.9530 | 0.9846 | 0.9018 | 0.9250 | 0.8526 |

Pada H4, `FLF-LSTM` sangat kuat pada komponen `Open`, `High`, dan `Low`. Namun, komponen `Close` memperlihatkan pola yang lebih bernuansa karena ARIMA menghasilkan `MAE Close` sedikit lebih rendah daripada dua model FLF. Kesimpulan bahwa `FLF-LSTM` menjadi model utama H4 didasarkan pada performa agregat dan stabilitas pola, bukan klaim bahwa model tersebut memiliki nilai terbaik pada seluruh komponen secara absolut.

### I.7.3 Perbandingan Per Fold H4

Perbandingan per fold menunjukkan bahwa keunggulan `FLF-LSTM` pada H4 tidak disebabkan oleh satu fold tertentu. Model ini memperoleh nilai terbaik pada `MAE AVG`, `R²_corr AVG HLC`, dan `R²_det AVG HLC` di seluruh fold evaluasi.

**Tabel 17. Model unggul per fold H4**

| Fold | Model unggul MAE AVG | Model unggul R²_corr HLC | Model unggul R²_det HLC | Model unggul DA |
| ---: | --- | --- | --- | --- |
| 19 | FLF-LSTM | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 20 | FLF-LSTM | FLF-LSTM | FLF-LSTM | FLF-BiLSTM |
| 21 | FLF-LSTM | FLF-LSTM | FLF-LSTM | ARIMA |

Pola pada Tabel 17 memperkuat posisi `FLF-LSTM` sebagai model utama H4. Meskipun `FLF-BiLSTM` memperoleh DA tertinggi pada fold `19` dan `20`, model tersebut tidak memperoleh nilai terbaik pada metrik error dan pola. Pada fold `21`, DA tertinggi diperoleh oleh ARIMA. Hal ini kembali menunjukkan bahwa DA bersifat fluktuatif dan tidak cukup kuat jika berdiri sendiri.

### I.7.4 Konvergensi dan Visual Prediksi H4

Selain tabel metrik, hasil H4 dianalisis melalui kurva pelatihan dan visual aktual-prediksi. Kurva loss pelatihan dan loss validasi digunakan untuk melihat apakah model deep learning sudah konvergen secara wajar, sedangkan plot aktual-prediksi OHLC digunakan untuk memeriksa apakah model mengikuti level dan range harga aktual.

Gambar yang disisipkan pada subbagian ini berasal dari laporan visual dan data prediksi eksperimen yang sudah dirapikan untuk kebutuhan naskah tesis.

![Gambar 8. Kurva loss FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_loss.png)

![Gambar 9. Kurva loss FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_loss.png)

Gambar 8 dan Gambar 9 menunjukkan bahwa proses pelatihan model FLF pada H4 mencapai konvergensi secara cepat. Nilai loss turun tajam pada epoch awal, kemudian bergerak mendatar pada nilai yang rendah. Pola val_loss yang relatif dekat dengan loss menunjukkan bahwa model tidak memperlihatkan divergensi validasi yang kuat pada fold evaluasi akhir. Perbedaan performa H4 terutama ditentukan oleh kualitas prediksi OHLC dan respons terhadap candle ekstrem, bukan oleh kegagalan konvergensi pelatihan.

![Gambar 10. Aktual vs prediksi OHLC FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_ohlc.png)

![Gambar 11. Aktual vs prediksi OHLC FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_ohlc.png)

![Gambar 12. Aktual vs prediksi OHLC ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_ohlc_actual_pred.png)

Gambar 10 sampai Gambar 12 memperlihatkan kesesuaian aktual dan prediksi pada komponen `Open`, `High`, `Low`, dan `Close`. Visual ini mendukung pembacaan bahwa `FLF-LSTM` kuat secara rata-rata dan konsisten mengikuti pola `HLC` pada fold evaluasi H4.

### I.7.5 MAE AVG terhadap ATR12 H4

Untuk memberi konteks praktis terhadap nilai MAE, error rata-rata dibandingkan dengan `ATR12`. Rasio ini menunjukkan seberapa besar error model terhadap volatilitas pasar pada periode yang sama.

**Tabel 18. Hubungan MAE AVG dan ATR12 H4**

| Model | MAE AVG | Rerata ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 14.1898 | 29.4582 | 48.17% | 92.29% | 7.71% |
| FLF-LSTM | 10.5792 | 29.4582 | 35.91% | 97.01% | 2.99% |
| FLF-BiLSTM | 11.3987 | 29.4582 | 38.69% | 96.02% | 3.98% |

`FLF-LSTM` menghasilkan MAE paling rendah sekaligus error paling kecil relatif terhadap ATR12. Nilai `MAE AVG / ATR12` sebesar `35.91%` menunjukkan bahwa rata-rata error model jauh di bawah ukuran volatilitas pasar. Selain itu, `97.01%` titik prediksi `FLF-LSTM` memiliki `Average Absolute Error` di bawah ATR12.

Rangkaian Gambar 13 sampai Gambar 21 menampilkan tiga jenis bukti visual untuk H4. Ringkasan MAE/ATR digunakan untuk membaca metrik agregat dan catatan outlier; overlay candle aktual-prediksi digunakan untuk memeriksa bentuk candle dan level harga; sedangkan grafik `Error AVG per Candle vs ATR` digunakan untuk melihat apakah lonjakan error masih berada dalam konteks volatilitas pasar.

![Gambar 13. MAE/ATR FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_mae_atr.png)

Gambar 13 memperlihatkan bahwa lonjakan `Error AVG` pada `FLF-LSTM` terutama muncul ketika candle aktual bergerak sangat impulsif, sementara prediksi model tetap relatif halus. Pada indeks gabungan `135` tanggal `2025-08-01 12:00:00`, error rata-rata mencapai sekitar `67.06` pips; candle aktual memiliki range `167.0` pips dan body `138.8` pips, sedangkan prediksi hanya membentuk range `39.0` pips dan body `1.4` pips. Pada indeks gabungan `226` tanggal `2025-08-22 16:00:00`, error rata-rata mencapai sekitar `59.31` pips; candle aktual memiliki range `134.7` pips dan body `113.2` pips, sedangkan prediksi hanya membentuk range `26.8` pips dan body `2.5` pips. Outlier pada gambar ini mengindikasikan underreaction terhadap shock candle beramplitudo besar, bukan gangguan visualisasi.

![Gambar 14. Overlay candle aktual-prediksi FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_candle_overlay.png)

![Gambar 15. Error AVG per candle vs ATR FLF-LSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_lstm_error_avg_atr.png)

![Gambar 16. MAE/ATR FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_mae_atr.png)

Gambar 16 menunjukkan pola yang sejenis pada `FLF-BiLSTM`. Pada indeks gabungan `135`, error rata-rata sekitar `68.22` pips terjadi ketika candle aktual memiliki range `167.0` pips dan body `138.8` pips, sedangkan prediksi hanya membentuk range `32.5` pips dan body `0.4` pips. Pada indeks gabungan `226`, error rata-rata sekitar `63.01` pips terjadi ketika candle aktual memiliki range `134.7` pips dan body `113.2` pips, sedangkan prediksi hanya membentuk range `27.1` pips dan body `0.5` pips. Temuan ini menunjukkan bahwa arsitektur bidirectional belum otomatis membuat prediksi lebih responsif terhadap expansion candle; model masih cenderung meratakan amplitudo candle yang ekstrem.

![Gambar 17. Overlay candle aktual-prediksi FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_candle_overlay.png)

![Gambar 18. Error AVG per candle vs ATR FLF-BiLSTM H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_bilstm_error_avg_atr.png)

![Gambar 19. MAE/ATR ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_mae_atr.png)

Gambar 19 memberi catatan khusus untuk `ARIMA` terkait candle coherence. Karena setiap komponen OHLC diprediksi sebagai deret yang terpisah, struktur candle hasil prediksi tidak selalu koheren. Pada H4 tidak ditemukan kasus `pred_high < pred_low`, tetapi terdapat `90` invalid candle dari `396` sampel, atau sekitar `22.73%`. Invalid candle terutama terjadi karena `pred_open` atau `pred_close` berada di luar rentang `[pred_low, pred_high]`. Oleh sebab itu, visual ARIMA lebih aman digunakan untuk membaca estimasi level dan range harga daripada bentuk candle yang sepenuhnya valid.

![Gambar 20. Overlay candle aktual-prediksi ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_candle_overlay.png)

![Gambar 21. Error AVG per candle vs ATR ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_error_avg_atr.png)

Pada overlay candle H4, `FLF-LSTM` dan `FLF-BiLSTM` sama-sama mengikuti level harga utama, tetapi candle prediksi tampak lebih halus daripada candle aktual ketika terjadi ekspansi range. Pola ini sejalan dengan grafik `Error AVG vs ATR`: mayoritas titik error berada di bawah ATR12, tetapi beberapa lonjakan muncul ketika candle aktual bergerak jauh lebih besar daripada volatilitas rata-rata. `ARIMA` tetap berguna sebagai pembanding level, namun overlay ARIMA harus dibaca bersama audit candle coherence karena komponen OHLC diprediksi secara independen.

### I.7.6 Audit Outlier H4

Rincian pada Gambar 13 dan Gambar 16 menunjukkan bahwa outlier H4 terkonsentrasi pada candle beramplitudo besar. Pada dua titik utama, yaitu indeks gabungan `135` dan `226`, kedua model FLF masih menghasilkan candle prediksi yang jauh lebih sempit daripada candle aktual. Secara metodologis, temuan ini penting karena memperlihatkan batas kemampuan model `OHLC-only`: model dapat mengikuti level harga utama, tetapi belum selalu menangkap perubahan amplitudo secara cepat ketika terjadi shock candle. Outlier H4 bukan masalah visualisasi, melainkan indikasi keterbatasan respons model terhadap ekspansi range yang mendadak.

### I.7.7 Audit Candle Coherence ARIMA H4

Karena ARIMA memprediksi setiap komponen OHLC secara independen, candle coherence perlu diaudit secara khusus. Hasil audit H4 ditunjukkan pada Tabel 19.

**Tabel 19. Audit candle coherence ARIMA H4**

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 39 |
| 20 | 0 | 25 |
| 21 | 0 | 26 |

Pada H4, ARIMA tidak menghasilkan kasus `pred_high < pred_low`. Namun, terdapat `90` invalid candle dari `396` sampel, atau sekitar `22.73%`. Invalid candle terutama disebabkan oleh `pred_open` atau `pred_close` yang keluar dari rentang `[pred_low, pred_high]`. Hal ini memperlihatkan keterbatasan struktural ARIMA ketika digunakan untuk menghasilkan prediksi candle OHLC yang koheren.

### I.7.8 Diagnostik Residual ARIMA H4

Diagnostik residual dilakukan untuk memeriksa apakah error ARIMA masih menyimpan pola sistematis. Residual dihitung sebagai `aktual - prediksi` dalam satuan pips. Nilai bias positif berarti prediksi cenderung lebih rendah daripada aktual, sedangkan nilai bias negatif berarti prediksi cenderung lebih tinggi daripada aktual.

**Tabel 20. Diagnostik residual ARIMA H4 pada gabungan fold 19-21**

| Komponen | n | Rerata Bias | Simpangan Baku Residual | MAE | RMSE | Autokorelasi Lag-1 | Ljung-Box p Lag 10 | Ljung-Box p Lag 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 396 | -0.1505 | 21.7000 | 15.0973 | 21.6731 | -0.0278 | 0.0278 | 0.0028 |
| High | 396 | -0.1563 | 21.0091 | 13.4798 | 20.9831 | -0.0697 | 0.0869 | 0.0065 |
| Low | 396 | -0.1071 | 20.6190 | 13.4866 | 20.5932 | -0.0588 | 0.0951 | 0.0566 |
| Close | 396 | -0.2379 | 21.4592 | 14.8110 | 21.4334 | -0.0126 | 0.1129 | 0.0149 |

Hasil pada Tabel 20 menunjukkan bahwa bias rata-rata residual H4 sangat kecil, berada di sekitar `-0.11` sampai `-0.24` pips. Namun, hasil Ljung-Box memperlihatkan bahwa sebagian residual masih menyimpan struktur autokorelasi. Komponen `Open` memiliki p-value lag 10 sebesar `0.0278` dan lag 20 sebesar `0.0028`, komponen `High` memiliki p-value lag 20 sebesar `0.0065`, dan komponen `Close` memiliki p-value lag 20 sebesar `0.0149`. ARIMA H4 relatif tidak bias secara rata-rata, tetapi belum sepenuhnya menghilangkan pola residual pada seluruh komponen OHLC.

Ringkasan diagnostik residual H4 disusun dari residual pada fold evaluasi akhir dan divalidasi terhadap metrik utama ARIMA. Validasi ini memastikan bahwa nilai residual yang dianalisis konsisten dengan hasil perbandingan model.

![Gambar 22. Diagnostik residual ARIMA H4](../03_tabel_gambar/assets_bagian_i_tvt_v02/h4_arima_residual.png)

Gambar 22 memperkuat hasil diagnostik residual H4. Sebaran residual berada di sekitar nol sehingga bias rata-rata ARIMA relatif kecil, tetapi pola autokorelasi belum sepenuhnya hilang pada beberapa komponen. Temuan ini konsisten dengan hasil Ljung-Box pada Tabel 20: ARIMA dapat menjadi baseline level harga yang cukup interpretatif, tetapi belum sepenuhnya menangkap struktur temporal residual pada seluruh komponen OHLC.

### I.7.9 Kesimpulan H4

Berdasarkan `MAE AVG`, `R²_corr AVG HLC`, `R²_det AVG HLC`, konsistensi per fold, dan rasio terhadap ATR12, `FLF-LSTM` dipilih sebagai model utama untuk kerangka waktu H4. `FLF-BiLSTM` tetap penting sebagai pembanding arsitektural dan memiliki DA lebih tinggi, tetapi tidak menunjukkan nilai terbaik pada metrik utama. ARIMA dipertahankan sebagai baseline klasik yang interpretatif, tetapi memiliki keterbatasan pada akurasi agregat dan candle coherence.

## I.8 Hasil Pengujian D1

Pengujian D1 dilakukan untuk melihat apakah temuan pada H4 tetap bertahan pada kerangka waktu harian. Karena jumlah sampel D1 lebih kecil, hasil pada bagian ini berfungsi sebagai validasi lintas-kerangka waktu dan memerlukan kehati-hatian yang lebih besar.

### I.8.1 Ringkasan Hasil D1

**Tabel 21. Ringkasan hasil D1**

| Model | Rerata MAE AVG | Rerata MAE AVG HLC | Rerata R²_corr HLC | Rerata R²_det HLC | Akurasi Arah (DA) | Fold MAE Terendah | Total Sampel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 37.6320 | 36.0114 | 0.4923 | 0.2506 | 40.69% | 20 | 66 |
| FLF-LSTM | 32.3139 | 37.1877 | 0.5531 | 0.3784 | 51.66% | 20 | 66 |
| FLF-BiLSTM | 26.2271 | 32.3518 | 0.5963 | 0.4501 | 51.66% | 20 | 66 |

Berbeda dari H4, model utama pada D1 adalah `FLF-BiLSTM`. Model ini menghasilkan `MAE AVG` sebesar `26.2271` pips, lebih rendah daripada `FLF-LSTM` sebesar `32.3139` pips dan `ARIMA` sebesar `37.6320` pips. `FLF-BiLSTM` juga unggul pada `MAE AVG HLC`, `R²_corr AVG HLC`, dan `R²_det AVG HLC`, serta setara tertinggi dengan `FLF-LSTM` pada `Akurasi Arah (DA)`.

Hasil ini menunjukkan bahwa keunggulan arsitektur tidak bersifat universal. `FLF-LSTM` lebih kuat pada H4, tetapi `FLF-BiLSTM` lebih kuat pada D1. Meskipun demikian, keluarga model FLF tetap konsisten mengungguli ARIMA pada akurasi agregat.

![Gambar 23. Ringkasan perbandingan model D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_comparison_summary.png)

Gambar 23 menegaskan bahwa `FLF-BiLSTM` merupakan model utama pada D1. Model ini menghasilkan `MAE AVG` sebesar `26.2271` pips, lebih rendah daripada `ARIMA` sebesar `37.6320` pips dan `FLF-LSTM` sebesar `32.3139` pips. Selisih `FLF-BiLSTM` terhadap `ARIMA` mencapai `11.4049` pips atau sekitar `30.31%`, sedangkan selisihnya terhadap `FLF-LSTM` mencapai `6.0868` pips atau sekitar `18.84%`. Dari sisi kesesuaian pola, `FLF-BiLSTM` memiliki `R²_corr AVG HLC` tertinggi sebesar `0.5963`. Dari sisi koefisien determinasi, `FLF-BiLSTM` juga menghasilkan `R²_det AVG HLC` tertinggi sebesar `0.4501`.

Temuan pada Gambar 23 memperlihatkan bahwa keunggulan `FLF-BiLSTM` pada D1 lebih merata dibanding pola H4. Pada metrik MAE per komponen, `FLF-BiLSTM` unggul untuk `Open`, `High`, dan `Low`, sedangkan `ARIMA` masih lebih rendah pada `MAE Close`. Pada metrik `R²_corr`, `FLF-BiLSTM` unggul pada seluruh komponen OHLC, termasuk `Close` secara tipis. Pola ini menunjukkan bahwa `FLF-BiLSTM` lebih kuat dalam membaca struktur range candle harian, meskipun error komponen penutupan masih menjadi ruang kelemahan relatif bagi model FLF.

Metrik `Akurasi Arah (DA)` pada D1 menunjukkan nilai tertinggi yang sama untuk `FLF-LSTM` dan `FLF-BiLSTM`, yaitu `51.66%`. Kesamaan ini menunjukkan bahwa keunggulan `FLF-BiLSTM` tidak terutama berasal dari kemampuan membaca arah body candle, melainkan dari penurunan error agregat dan peningkatan kesesuaian pola. Gambar 23 juga menegaskan keterbatasan struktural `ARIMA` dari sisi candle coherence, yaitu terdapat `13` invalid candle dari `66` sampel atau sekitar `19.70%`, meskipun tidak ditemukan kasus `pred_high < pred_low`. Hasil D1 mendukung pemilihan `FLF-BiLSTM` sebagai model utama pada kerangka waktu harian, sedangkan `ARIMA` tetap dipertahankan sebagai baseline statistik.

### I.8.2 Perbandingan Per Komponen OHLC D1

Perbandingan per komponen D1 memperlihatkan bahwa keunggulan `FLF-BiLSTM` lebih merata dibanding pada H4.

**Tabel 22. Perbandingan per komponen OHLC D1**

| Model | MAE Open | MAE High | MAE Low | MAE Close | R²_corr Open | R²_corr High | R²_corr Low | R²_corr Close |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 42.4940 | 33.3827 | 33.4592 | 41.1922 | 0.4279 | 0.5218 | 0.5778 | 0.3772 |
| FLF-LSTM | 17.6927 | 30.7771 | 31.7334 | 49.0525 | 0.8243 | 0.6469 | 0.6583 | 0.3540 |
| FLF-BiLSTM | 7.8530 | 27.5982 | 27.4066 | 42.0504 | 0.9829 | 0.6776 | 0.7296 | 0.3816 |

Pada D1, `FLF-BiLSTM` menghasilkan MAE terendah pada komponen `Open`, `High`, dan `Low`, sedangkan `ARIMA` sedikit lebih rendah pada `MAE Close`. Namun, secara agregat `FLF-BiLSTM` tetap paling kuat karena selisih besar pada `Open`, `High`, dan `Low` lebih dominan daripada keunggulan ARIMA pada `Close`. Dari sisi `R²_corr`, `FLF-BiLSTM` paling kuat pada seluruh komponen OHLC dan rata-rata HLC.

### I.8.3 Perbandingan Per Fold D1

Perbandingan per fold D1 memperlihatkan bahwa `FLF-BiLSTM` memperoleh nilai `MAE AVG` terendah pada seluruh fold evaluasi.

**Tabel 23. Model unggul per fold D1**

| Fold | Model unggul MAE AVG | Model unggul R²_corr HLC | Model unggul R²_det HLC | Model unggul DA |
| ---: | --- | --- | --- | --- |
| 19 | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM | ARIMA, FLF-LSTM, dan FLF-BiLSTM |
| 20 | FLF-BiLSTM | FLF-LSTM | FLF-LSTM | FLF-LSTM dan FLF-BiLSTM |
| 21 | FLF-BiLSTM | FLF-BiLSTM | FLF-BiLSTM | FLF-LSTM dan FLF-BiLSTM |

Pada D1, nilai `MAE AVG` terendah konsisten diperoleh `FLF-BiLSTM` di semua fold. Namun, `R²_corr AVG HLC` dan `R²_det AVG HLC` pada fold `20` memperoleh nilai tertinggi pada `FLF-LSTM`, sedangkan DA pada fold `19` dan `20` mengalami tie. Hal ini menunjukkan bahwa pada sampel D1 yang kecil, metrik kesesuaian pola dan arah dapat lebih mudah berubah antar fold. Oleh karena itu, kesimpulan utama tetap bertumpu pada agregasi metrik utama dan bukan pada satu fold tunggal.

### I.8.4 Konvergensi dan Visual Prediksi D1

Visual D1 dibutuhkan untuk membaca hasil pada jumlah sampel yang lebih kecil. Kurva loss pelatihan dan loss validasi membantu menilai apakah pelatihan stabil, sedangkan plot aktual-prediksi OHLC membantu melihat apakah model hanya mengikuti level rata-rata atau benar-benar mengikuti pola candle harian.

Gambar yang disisipkan pada subbagian ini berasal dari laporan visual dan data prediksi eksperimen yang sudah dirapikan untuk kebutuhan naskah tesis.

![Gambar 24. Kurva loss FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_loss.png)

![Gambar 25. Kurva loss FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_loss.png)

Gambar 24 dan Gambar 25 menunjukkan pola konvergensi yang serupa pada D1. Loss menurun tajam pada epoch awal dan kemudian cenderung stabil, sedangkan val_loss tidak menunjukkan pelebaran jarak yang ekstrem terhadap loss. Karena itu, keunggulan `FLF-BiLSTM` pada D1 lebih tepat ditafsirkan sebagai perbedaan kemampuan arsitektur dalam membaca pola candle harian, bukan sekadar akibat proses pelatihan yang tidak stabil pada model pembanding.

![Gambar 26. Aktual vs prediksi OHLC FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_ohlc.png)

![Gambar 27. Aktual vs prediksi OHLC FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_ohlc.png)

![Gambar 28. Aktual vs prediksi OHLC ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_ohlc_actual_pred.png)

Gambar 26 sampai Gambar 28 memperlihatkan kesesuaian aktual dan prediksi pada komponen `Open`, `High`, `Low`, dan `Close`. Visual ini ditafsirkan bersama ukuran sampel. Pada D1, satu fold uji hanya memuat sekitar 21 sampai 23 candle, sehingga satu atau dua candle ekstrem dapat memengaruhi kesan visual dan nilai metrik.

### I.8.5 MAE AVG terhadap ATR12 D1

**Tabel 24. Hubungan MAE AVG dan ATR12 D1**

| Model | MAE AVG | Rerata ATR12 | MAE AVG / ATR12 | Error AVG <= ATR12 | Error AVG > ATR12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 37.6320 | 81.2892 | 46.29% | 98.55% | 1.45% |
| FLF-LSTM | 32.3139 | 81.2892 | 39.75% | 98.55% | 1.45% |
| FLF-BiLSTM | 26.2271 | 81.2892 | 32.26% | 100.00% | 0.00% |

`FLF-BiLSTM` merupakan model paling hemat error terhadap volatilitas D1. Rasio `MAE AVG / ATR12` sebesar `32.26%` menunjukkan bahwa rata-rata error model berada jauh di bawah volatilitas harian. Selain itu, seluruh titik prediksi `FLF-BiLSTM` memiliki `Average Absolute Error` di bawah ATR12.

Rangkaian Gambar 29 sampai Gambar 37 menampilkan ringkasan MAE/ATR, overlay candle aktual-prediksi, dan grafik `Error AVG per Candle vs ATR` untuk tiga model pada D1. Karena jumlah sampel D1 hanya `66` candle pada fold evaluasi akhir, grafik ini penting agar kesimpulan tidak bertumpu hanya pada angka rata-rata.

![Gambar 29. MAE/ATR FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_mae_atr.png)

Gambar 29 menunjukkan bahwa `FLF-LSTM` pada D1 juga mengalami underreaction pada candle ekstrem. Pada indeks gabungan `19` tanggal `2025-07-29`, error rata-rata mencapai sekitar `110.50` pips; candle aktual memiliki range `80.3` pips dan body `44.8` pips, sedangkan prediksi membentuk range `60.0` pips dan body `15.9` pips. Pada indeks gabungan `22` tanggal `2025-08-01`, error rata-rata sekitar `83.70` pips terjadi pada candle aktual dengan range `205.4` pips dan body `170.4` pips, sementara prediksi hanya membentuk range `85.2` pips dan body `19.2` pips. Pola ini menunjukkan bahwa error D1 berasal bukan semata dari pergeseran level harga, melainkan juga dari kegagalan menangkap pelebaran body candle secara memadai.

![Gambar 30. Overlay candle aktual-prediksi FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_candle_overlay.png)

![Gambar 31. Error AVG per candle vs ATR FLF-LSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_lstm_error_avg_atr.png)

![Gambar 32. MAE/ATR FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_mae_atr.png)

Gambar 32 memperlihatkan bahwa `FLF-BiLSTM` tetap memiliki catatan outlier meskipun menjadi model terbaik pada D1. Pada indeks gabungan `22` tanggal `2025-08-01`, error rata-rata sekitar `81.56` pips muncul ketika candle aktual memiliki range `205.4` pips dan body `170.4` pips, sedangkan prediksi hanya membentuk range `93.7` pips dan body `9.2` pips. Pada indeks gabungan `18` tanggal `2025-07-28`, error rata-rata sekitar `77.56` pips terjadi ketika candle aktual memiliki range `185.1` pips dan body `167.8` pips, sedangkan prediksi membentuk range `85.0` pips dan body `12.1` pips. Artinya, keunggulan agregat `FLF-BiLSTM` tidak menghilangkan risiko underreaction terhadap candle harian yang sangat ekspansif.

![Gambar 33. Overlay candle aktual-prediksi FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_candle_overlay.png)

![Gambar 34. Error AVG per candle vs ATR FLF-BiLSTM D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_bilstm_error_avg_atr.png)

![Gambar 35. MAE/ATR ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_mae_atr.png)

Gambar 35 menunjukkan bahwa masalah candle coherence pada `ARIMA` juga muncul pada D1. Tidak terdapat kasus `pred_high < pred_low`, tetapi terdapat `13` invalid candle dari `66` sampel, atau sekitar `19.70%`. Invalid candle muncul karena `pred_open` atau `pred_close` berada di luar rentang `[pred_low, pred_high]`. Keterbatasan struktural ARIMA bersifat konsisten pada dua kerangka waktu: model dapat menjadi baseline level harga, tetapi tidak menjamin bentuk candle prediksi yang koheren.

![Gambar 36. Overlay candle aktual-prediksi ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_candle_overlay.png)

![Gambar 37. Error AVG per candle vs ATR ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_error_avg_atr.png)

Pada D1, overlay candle memperlihatkan bahwa `FLF-BiLSTM` lebih kuat secara agregat, tetapi tetap mengalami pelebaran error pada beberapa candle ekspansif di fold `19`. Rincian pada Gambar 29 dan Gambar 32 menunjukkan bahwa model FLF cenderung membentuk candle prediksi dengan range dan body yang lebih kecil daripada candle aktual ketika pasar bergerak impulsif. Performa D1 karenanya perlu dianalisis dari dua sisi: `FLF-BiLSTM` unggul secara agregat, tetapi risiko underreaction pada shock candle tetap menjadi catatan interpretatif.

Temuan D1 ini penting karena `FLF-BiLSTM` tetap menjadi model terbaik walaupun terdapat shock candle. Seluruh titik `Error AVG` FLF-BiLSTM masih berada di bawah ATR12 pada ringkasan agregat, sedangkan `FLF-LSTM` dan `ARIMA` masing-masing memiliki `1.45%` titik di atas ATR12. Keunggulan D1 berasal dari nilai MAE rata-rata dan kestabilan error relatif terhadap volatilitas harian.

### I.8.6 Audit Candle Coherence ARIMA D1

**Tabel 25. Audit candle coherence ARIMA D1**

| Fold | `pred_high < pred_low` | Invalid Candle |
| ---: | ---: | ---: |
| 19 | 0 | 3 |
| 20 | 0 | 5 |
| 21 | 0 | 5 |

Pada D1, ARIMA menghasilkan `13` invalid candle dari `66` sampel, atau sekitar `19.70%`. Seperti pada H4, tidak ada kasus `pred_high < pred_low`. Masalah utama tetap berada pada `pred_open` atau `pred_close` yang keluar dari rentang `[pred_low, pred_high]`. Keterbatasan candle coherence ARIMA muncul secara konsisten pada dua kerangka waktu.

### I.8.7 Diagnostik Residual ARIMA D1

Diagnostik residual D1 dilakukan dengan definisi yang sama, yaitu `aktual - prediksi` dalam satuan pips. Karena jumlah sampel D1 lebih kecil daripada H4, hasil diagnostik ini berfungsi sebagai indikasi pendukung, bukan bukti statistik yang berdiri sendiri.

**Tabel 26. Diagnostik residual ARIMA D1 pada gabungan fold 19-21**

| Komponen | n | Rerata Bias | Simpangan Baku Residual | MAE | RMSE | Autokorelasi Lag-1 | Ljung-Box p Lag 10 | Ljung-Box p Lag 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 66 | -1.0001 | 56.5123 | 42.4079 | 56.0915 | -0.1010 | 0.8225 | 0.7108 |
| High | 66 | -0.8548 | 48.7303 | 33.6300 | 48.3673 | -0.2069 | 0.1796 | 0.2720 |
| Low | 66 | -0.7253 | 44.6918 | 33.4513 | 44.3578 | -0.0299 | 0.3599 | 0.6556 |
| Close | 66 | -1.4341 | 55.4245 | 41.3521 | 55.0217 | -0.0630 | 0.8812 | 0.7847 |

Pada D1, seluruh p-value Ljung-Box lag 10 dan lag 20 berada di atas `0.05`. Artinya, pada gabungan fold 19-21 tidak terdapat bukti kuat autokorelasi residual untuk keempat komponen OHLC. Bias rata-rata juga relatif kecil dibanding simpangan residual. Namun, standar deviasi residual D1 masih besar karena skala pergerakan harian lebih lebar dan jumlah sampel hanya `66` titik. ARIMA D1 relatif tidak meninggalkan pola autokorelasi yang kuat, tetapi error level/range-nya tetap lebih besar daripada model FLF.

Ringkasan diagnostik residual D1 disusun dari residual pada fold evaluasi akhir dan divalidasi terhadap metrik utama ARIMA. Validasi ini memastikan bahwa nilai residual yang dianalisis konsisten dengan hasil perbandingan model.

![Gambar 38. Diagnostik residual ARIMA D1](../03_tabel_gambar/assets_bagian_i_tvt_v02/d1_arima_residual.png)

Gambar 38 menunjukkan bahwa residual ARIMA D1 tidak memperlihatkan autokorelasi yang kuat pada gabungan fold evaluasi akhir. Hal ini sejalan dengan p-value Ljung-Box pada Tabel 26 yang berada di atas ambang signifikansi untuk seluruh komponen. Meskipun demikian, simpangan residual tetap besar karena skala pergerakan D1 lebih lebar dan jumlah sampel lebih kecil. Oleh karena itu, diagnostik residual D1 mendukung penggunaan ARIMA sebagai baseline statistik, tetapi tidak mengubah kesimpulan bahwa model FLF lebih unggul pada akurasi agregat.

### I.8.8 Kesimpulan D1

Pada kerangka waktu D1, `FLF-BiLSTM` menjadi model utama karena unggul pada `MAE AVG`, `MAE AVG HLC`, `R²_corr AVG HLC`, `R²_det AVG HLC`, dan rasio `MAE AVG / ATR12`, serta setara tertinggi pada `Akurasi Arah (DA)`. `FLF-LSTM` tetap kompetitif dan masih memiliki MAE agregat lebih rendah daripada ARIMA, tetapi tidak menjadi model utama D1. ARIMA tetap relevan sebagai baseline statistik, namun performa agregatnya berada di bawah model FLF.

## I.9 Analisis Kinerja Arsitektur Pembelajaran Mendalam

Analisis arsitektur diperlukan agar perbedaan `FLF-LSTM` dan `FLF-BiLSTM` tidak direduksi pada angka akhir. Pada bagian ini, kedua model dibandingkan dari sisi kapasitas, stabilitas, dan manfaat performa terhadap kompleksitas.

### I.9.1 Kapasitas Model

**Tabel 27. Kapasitas arsitektur model FLF**

| Kerangka Waktu | Model | Params | Window | Units | Activation | Epochs | Batch |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| H4 | FLF-LSTM | 268292 | 10 | 256 | relu | 60 | 96 |
| H4 | FLF-BiLSTM | 536580 | 12 | 256 | tanh | 50 | 128 |
| D1 | FLF-LSTM | 68612 | 4 | 128 | relu | 60 | 96 |
| D1 | FLF-BiLSTM | 536580 | 4 | 256 | relu | 50 | 32 |

Jumlah parameter menunjukkan bahwa `FLF-BiLSTM` memiliki kapasitas lebih besar daripada `FLF-LSTM`. Namun, kapasitas yang lebih besar tidak selalu menghasilkan performa terbaik. Pada H4, `FLF-LSTM` tetap unggul meskipun jumlah parameternya lebih kecil. Pada D1, kapasitas `FLF-BiLSTM` tampak lebih bermanfaat karena model tersebut unggul pada metrik utama.

### I.9.2 Stabilitas dan Model Unggul per Fold

**Tabel 28. Stabilitas performa model FLF**

| Kerangka Waktu | Model | MAE AVG | Std MAE AVG | CV MAE AVG | R²_corr HLC | R²_det HLC | DA | MAE/ATR12 | MAE Terbaik per Fold |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H4 | FLF-LSTM | 10.5792 | 1.9350 | 18.29% | 0.9120 | 0.9044 | 50.00% | 35.91% | 3/3 |
| H4 | FLF-BiLSTM | 11.3987 | 1.7339 | 15.21% | 0.8931 | 0.8894 | 52.21% | 38.69% | 0/3 |
| D1 | FLF-LSTM | 32.3139 | 7.1094 | 22.00% | 0.5531 | 0.3784 | 51.66% | 39.75% | 0/3 |
| D1 | FLF-BiLSTM | 26.2271 | 4.6236 | 17.63% | 0.5963 | 0.4501 | 51.66% | 32.26% | 3/3 |

Pada H4, `FLF-LSTM` memperoleh MAE terendah pada seluruh fold, walaupun `FLF-BiLSTM` memiliki koefisien variasi yang sedikit lebih rendah. Pada D1, `FLF-BiLSTM` unggul baik dari sisi rata-rata MAE maupun stabilitas relatif. Hasil ini memperkuat kesimpulan bahwa pemilihan arsitektur harus mempertimbangkan kerangka waktu.

### I.9.3 Generalisasi dari Tuning ke Evaluasi

**Tabel 29. Perbandingan MAE tuning dan evaluasi**

| Kerangka Waktu | Model | MAE AVG Tuning | MAE AVG Evaluasi | Catatan |
| --- | --- | ---: | ---: | --- |
| H4 | FLF-LSTM | 13.0389 | 10.5792 | Evaluasi lebih baik dari tuning |
| H4 | FLF-BiLSTM | 13.6651 | 11.3987 | Evaluasi lebih baik dari tuning |
| D1 | FLF-LSTM | 38.1847 | 32.3139 | Evaluasi lebih baik dari tuning |
| D1 | FLF-BiLSTM | 30.6850 | 26.2271 | Evaluasi lebih baik dari tuning |

Pada seluruh konfigurasi, nilai evaluasi lebih baik daripada nilai tuning. Hal ini menunjukkan bahwa konfigurasi yang dipilih pada fold tuning tetap dapat bekerja baik pada fold evaluasi. Namun, karena evaluasi akhir hanya terdiri atas tiga fold, hasil ini belum cukup sebagai bukti statistik akhir yang terlalu kuat. Interpretasi yang lebih tepat adalah bahwa konfigurasi akhir tidak menunjukkan degradasi performa pada jendela evaluasi akhir.

## I.10 Sintesis Lintas-Kerangka Waktu

Analisis lintas-kerangka waktu dilakukan untuk melihat apakah pola kinerja model tetap konsisten ketika resolusi data berubah dari H4 ke D1. Perbandingan ini tidak dapat hanya dilakukan dengan membandingkan nilai `MAE AVG` secara mentah, karena candle D1 merepresentasikan horizon waktu yang lebih panjang dan memiliki volatilitas yang lebih besar. Oleh karena itu, pembacaan lintas-kerangka waktu perlu menggabungkan `MAE AVG`, `R²_corr AVG HLC`, `R²_det AVG HLC`, rasio `MAE AVG / ATR12`, konsistensi fold, dan visual aktual-prediksi OHLC.

Hasil H4 dan D1 menunjukkan pola yang tidak sepenuhnya identik. Pada H4, model utama adalah `FLF-LSTM`, sedangkan pada D1 model utama bergeser ke `FLF-BiLSTM`. Pergeseran ini menunjukkan bahwa model yang paling baik pada satu kerangka waktu tidak otomatis menjadi model terbaik pada kerangka waktu lain.

**Tabel 30. Sintesis hasil lintas-kerangka waktu**

| Aspek Pembacaan | H4 | D1 | Makna Lintas-Kerangka Waktu |
| --- | --- | --- | --- |
| Model utama | FLF-LSTM | FLF-BiLSTM | Tidak ada satu arsitektur yang dominan pada seluruh kerangka waktu |
| Dasar pemilihan | MAE AVG, R²_corr AVG HLC, R²_det AVG HLC, MAE terbaik per fold, MAE/ATR12 | MAE AVG, R²_corr AVG HLC, R²_det AVG HLC, MAE terbaik per fold, MAE/ATR12 | Pemilihan model perlu berbasis beberapa indikator, bukan satu metrik tunggal |
| Rasio MAE AVG / ATR12 model utama | 35.91% | 32.26% | Error model utama pada kedua kerangka waktu masih relatif kecil terhadap volatilitas |
| Konsistensi fold model utama | 3/3 MAE terbaik per fold | 3/3 MAE terbaik per fold | Model utama pada masing-masing kerangka waktu menunjukkan konsistensi internal |
| Karakter evaluasi | Sampel uji lebih banyak dan lebih granular | Sampel uji lebih kecil dan lebih agregatif | Hasil D1 lebih sensitif terhadap candle ekstrem |
| Posisi ARIMA | Nilai metrik utama di bawah FLF-LSTM | Nilai metrik utama di bawah FLF-BiLSTM | Baseline ARIMA berada di bawah model FLF pada kedua kerangka waktu |

Pada H4, `FLF-LSTM` lebih sesuai karena mampu menjaga error rendah serta nilai `R²_corr AVG HLC` dan `R²_det AVG HLC` tinggi secara konsisten pada seluruh fold evaluasi. Pada D1, `FLF-BiLSTM` menjadi lebih sesuai karena menghasilkan error relatif paling kecil terhadap volatilitas dan unggul pada metrik agregat utama. Hasil lintas-kerangka waktu menunjukkan bahwa keluarga model FLF bersifat stabil terhadap perubahan kerangka waktu, tetapi pilihan arsitektur terbaik tetap bergantung pada karakter temporal data.

Perbedaan nilai MAE antara H4 dan D1 juga harus dibaca secara proporsional. MAE D1 lebih besar dalam satuan pips karena candle D1 mencakup rentang waktu dan volatilitas yang lebih besar. Namun, setelah dinormalisasi terhadap `ATR12`, model utama D1 justru menghasilkan rasio error yang sedikit lebih kecil daripada model utama H4. Hal ini menunjukkan bahwa performa D1 tidak dapat dianggap lebih buruk hanya karena MAE absolutnya lebih besar.

## I.11 Pembahasan Hasil

### I.11.1 Makna Keunggulan FLF terhadap ARIMA

Keunggulan model FLF terhadap ARIMA dapat dijelaskan dari perbedaan cara model membangun prediksi. `FLF-LSTM` dan `FLF-BiLSTM` memprediksi empat komponen OHLC secara simultan, sehingga relasi antarkomponen candle dapat dipelajari dalam satu model. Sebaliknya, ARIMA memprediksi setiap komponen secara independen. Pendekatan ARIMA lebih mudah diinterpretasikan, tetapi tidak secara langsung menjaga hubungan struktural antar komponen OHLC.

Karena itu, ARIMA tetap penting sebagai baseline klasik, tetapi bukan model utama pada hasil akhir. Baseline ini membantu menunjukkan bahwa peningkatan model FLF bukan hanya muncul dari perbedaan skala metrik, melainkan dari kemampuan model deep learning menangkap pola multivariat OHLC secara lebih baik.

### I.11.2 Kompromi antara MAE, R²_corr, R²_det, dan Akurasi Arah

`MAE AVG` menjadi dasar utama karena langsung mengukur error dalam pips. `R²_corr AVG HLC` mendukung pembacaan kesesuaian pola aktual-prediksi, terutama pada komponen `High`, `Low`, dan `Close`. `R²_det AVG HLC` melengkapi pembacaan tersebut dengan ukuran koefisien determinasi berbasis error kuadrat terhadap variasi aktual. `Akurasi Arah (DA)` memberikan informasi tambahan tentang arah body candle, tetapi tidak cukup untuk menjadi dasar tunggal pemilihan model.

Pada hasil eksperimen, `R²_corr` dan `R²_det` memberi arah evaluasi yang konsisten terhadap pemilihan model utama. Perbedaannya terletak pada makna metrik: `R²_corr` membaca kedekatan pola aktual-prediksi, sedangkan `R²_det` lebih ketat karena menghitung penurunan error kuadrat terhadap variasi aktual. Nilai `R²_det` lebih rendah terutama pada D1, tetapi tidak mengubah urutan model utama.

Pada H4, `FLF-BiLSTM` unggul pada DA, tetapi nilai MAE, `R²_corr`, dan `R²_det` lebih mendukung `FLF-LSTM`. Karena tujuan utama penelitian ini adalah estimasi level dan range harga OHLC, `FLF-LSTM` tetap dipilih sebagai model utama H4. Pada D1, `FLF-BiLSTM` unggul pada MAE, `R²_corr`, dan `R²_det` serta setara tertinggi pada DA, sehingga posisinya sebagai model utama D1 tetap kuat. Namun, hasil D1 tetap memerlukan kehati-hatian karena jumlah sampel evaluasi lebih kecil.

### I.11.3 Makna MAE terhadap ATR

Perbandingan `MAE AVG` terhadap `ATR12` memberi konteks volatilitas. Pada H4, `FLF-LSTM` menghasilkan rasio `MAE AVG / ATR12` sebesar `35.91%`. Pada D1, `FLF-BiLSTM` menghasilkan rasio `32.26%`. Nilai ini menunjukkan bahwa error model terbaik berada jauh di bawah ukuran volatilitas rata-rata pasar.

Grafik `Error AVG per Candle vs ATR` memperkuat pembacaan tersebut. Pada H4, `97.01%` titik `FLF-LSTM` berada di bawah ATR12, sedangkan `FLF-BiLSTM` berada pada `96.02%` dan ARIMA pada `92.29%`. Pada D1, `FLF-BiLSTM` mencapai `100.00%` titik di bawah ATR12, sedangkan `FLF-LSTM` dan ARIMA masing-masing berada pada `98.55%`. Keunggulan model terlihat dari angka MAE yang lebih kecil dan error yang relatif kecil terhadap amplitudo pergerakan harga.

Overlay candle aktual-prediksi memberi bukti visual yang tidak terlihat dari tabel agregat. Model FLF dapat mengikuti level harga utama, tetapi bentuk candle prediksi cenderung lebih halus ketika candle aktual mengalami ekspansi range yang tajam. Grafik overlay dan grafik error terhadap ATR dianalisis bersama: overlay menunjukkan bentuk deviasi candle, sedangkan error terhadap ATR menunjukkan apakah deviasi tersebut masih wajar terhadap volatilitas.

### I.11.4 Analisis Lintas-Kerangka Waktu

Analisis lintas-kerangka waktu memperlihatkan bahwa keunggulan model tidak bersifat universal, melainkan dipengaruhi oleh karakter data pada masing-masing kerangka waktu. Pada H4, jumlah candle evaluasi lebih besar dan pola pergerakan harga lebih granular. Dalam kondisi ini, `FLF-LSTM` sudah cukup kuat untuk menangkap dinamika sekuensial tanpa membutuhkan kapasitas tambahan yang lebih besar. Pada D1, jumlah sampel lebih kecil, tetapi setiap candle merangkum pergerakan harga yang lebih panjang. Kondisi ini membuat `FLF-BiLSTM` lebih efektif karena representasi sekuensial yang lebih kaya di dalam jendela input tampak membantu menangkap pola agregatif harian.

Perbedaan MAE absolut antara H4 dan D1 tidak dapat digunakan sebagai perbandingan langsung kualitas model. D1 secara alami memiliki range candle dan volatilitas yang lebih besar, sehingga error dalam pips juga cenderung lebih besar. Pembacaan yang lebih adil adalah melihat rasio error terhadap `ATR12`. Berdasarkan rasio tersebut, model utama H4 menghasilkan `MAE AVG / ATR12` sebesar `35.91%`, sedangkan model utama D1 menghasilkan `32.26%`. Artinya, setelah mempertimbangkan volatilitas, kedua model utama sama-sama menghasilkan error yang berada jauh di bawah amplitudo rata-rata pergerakan harga.

Hasil lintas-kerangka waktu mendukung dua kesimpulan. Pertama, pendekatan FLF berbasis deep learning lebih unggul daripada baseline ARIMA pada H4 maupun D1. Kedua, pemilihan arsitektur final tetap perlu disesuaikan dengan kerangka waktu, karena `FLF-LSTM` lebih tepat untuk H4, sedangkan `FLF-BiLSTM` lebih tepat untuk D1.

### I.11.5 Outlier dan Shock Candle

Outlier H4 pada indeks `135` dan `226` menunjukkan bahwa model FLF masih memiliki keterbatasan dalam menghadapi shock candle. Pada D1, pola serupa muncul terutama di fold `19`: `FLF-LSTM` memiliki outlier pada indeks `19` dan `22`, sedangkan `FLF-BiLSTM` memiliki outlier pada indeks `22` dan `18`. Model jaringan saraf cenderung menghasilkan prediksi yang halus, sehingga dapat kurang responsif ketika terjadi pergerakan harga yang sangat tajam.

Temuan ini mengarah pada kebutuhan eksperimen lanjutan. Rekayasa fitur berbasis volatilitas, indikator teknikal, atau informasi eksternal dapat diuji untuk melihat apakah model lebih responsif terhadap shock candle. Namun, fitur tambahan tersebut belum menjadi bagian dari hasil utama pada bagian ini.

### I.11.6 Koherensi Candle ARIMA

Audit candle coherence menunjukkan bahwa ARIMA tidak menghasilkan kasus `pred_high < pred_low`, baik pada H4 maupun D1. Namun, ARIMA menghasilkan invalid candle karena `pred_open` atau `pred_close` keluar dari rentang `[pred_low, pred_high]`. Pada H4, invalid candle berjumlah `90/396` atau `22.73%`. Pada D1, invalid candle berjumlah `13/66` atau `19.70%`.

Temuan ini memperlihatkan bahwa ARIMA lebih tepat dipahami sebagai baseline level per komponen, bukan sebagai generator candle OHLC yang sepenuhnya koheren. Jika output candle valid diperlukan, pendekatan ARIMA membutuhkan aturan pascaproses.

### I.11.7 Diagnostik Residual ARIMA

Diagnostik residual memberi konteks tambahan terhadap baseline ARIMA. Pada H4, residual `Close` memiliki bias rata-rata `-0.2379` pips, autokorelasi lag-1 `-0.0126`, p-value Ljung-Box `0.1129` pada lag 10, dan `0.0149` pada lag 20. Angka ini menunjukkan bahwa bias rata-rata relatif kecil, tetapi sebagian struktur residual masih tampak pada horizon lag 20. Indikasi serupa juga muncul pada `Open` dan `High`, sehingga ARIMA H4 belum sepenuhnya menghilangkan pola residual pada seluruh komponen OHLC.

Pada D1, seluruh komponen OHLC memiliki p-value Ljung-Box lag 10 dan lag 20 di atas `0.05`. Artinya, pada gabungan fold `19-21`, tidak ditemukan bukti kuat autokorelasi residual ARIMA D1. Meskipun demikian, standar deviasi residual D1 masih besar, terutama pada komponen `Open` sebesar `56.5123` pips dan `Close` sebesar `55.4245` pips. ARIMA dapat menghasilkan residual yang relatif tidak berpola secara autokorelasi, tetapi akurasi level/range-nya tetap berada di bawah model FLF.

### I.11.8 Keterbatasan Penelitian

Penelitian ini memiliki beberapa keterbatasan. Pertama, input yang digunakan masih `OHLC-only`, sehingga model belum memanfaatkan indikator teknikal, informasi volatilitas tambahan, maupun variabel eksternal. Kedua, evaluasi akhir hanya menggunakan fold `19-21`, sehingga ukuran sampel fold terbatas. Ketiga, sampel D1 jauh lebih kecil daripada H4, sehingga hasil D1 sebaiknya diperlakukan sebagai validasi lintas-kerangka waktu.

Keempat, `Akurasi Arah (DA)` belum cukup kuat untuk dijadikan dasar operasional. Kelima, ARIMA memiliki keterbatasan struktural karena memprediksi OHLC secara independen. Keenam, outlier pada shock candle menunjukkan bahwa model FLF masih dapat kurang responsif pada kondisi volatilitas ekstrem. Ketujuh, hasil ini belum memasukkan biaya transaksi, spread, slippage, atau simulasi strategi perdagangan langsung.

### I.11.9 Implikasi Penelitian

Secara metodologis, desain eksperimen memperjelas pemisahan tuning dan evaluasi akhir. Hal ini membuat hasil lebih mudah dipertanggungjawabkan karena proses pemilihan konfigurasi tidak memakai fold evaluasi akhir. Secara model, `FLF-LSTM` layak menjadi model utama H4, sedangkan `FLF-BiLSTM` layak menjadi model utama D1.

Secara praktis, hasil penelitian ini digunakan sebagai dasar estimasi level dan range harga OHLC. Untuk tahap berikutnya, konfigurasi acuan `OHLC-only` dapat digunakan sebagai pembanding ketika fitur baru atau arsitektur baru diuji.

## I.12 Keterlacakan Eksperimen

Seluruh eksperimen utama menghasilkan luaran yang dapat ditelusuri ulang. Dalam naskah tesis, keterlacakan tersebut disajikan berdasarkan topik pengujian, nomor tabel, dan nomor gambar, tanpa menampilkan lokasi penyimpanan teknis.

**Tabel 31. Luaran utama eksperimen**

| Kategori | H4 | D1 |
| --- | --- | --- |
| Ringkasan perbandingan model | Tersedia pada Tabel 15 dan Gambar 7 | Tersedia pada Tabel 21 dan Gambar 23 |
| Metrik per komponen OHLC | Tersedia pada Tabel 16 | Tersedia pada Tabel 22 |
| Model unggul per fold | Tersedia pada Tabel 17 | Tersedia pada Tabel 23 |
| Relasi MAE terhadap ATR12 | Tersedia pada Tabel 18 dan Gambar 13-21 | Tersedia pada Tabel 24 dan Gambar 29-37 |
| Audit candle coherence ARIMA | Tersedia pada Tabel 19 | Tersedia pada Tabel 25 |
| Diagnostik residual ARIMA | Tersedia pada Tabel 20 dan Gambar 22 | Tersedia pada Tabel 26 dan Gambar 38 |
| Konvergensi model deep learning | Tersedia pada Gambar 8-9 | Tersedia pada Gambar 24-25 |
| Visual aktual-prediksi | Tersedia pada Gambar 10-12 | Tersedia pada Gambar 26-28 |

Catatan eksekusi dan ringkasan teknis disimpan di luar naskah sebagai bahan audit internal. Pada laporan tesis, informasi tersebut cukup dirujuk melalui topik evaluasi, tabel, dan gambar yang relevan.

## I.13 Kesimpulan Bagian I

Bagian ini menunjukkan bahwa tiga pipeline pemodelan, yaitu `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM`, telah berhasil diimplementasikan dan dievaluasi melalui desain eksperimen yang memisahkan tahap pemilihan konfigurasi dan tahap evaluasi akhir. Pemisahan tersebut membuat pelaporan hasil lebih bersih secara metodologis karena model yang dilaporkan pada evaluasi akhir tidak dipilih dari data evaluasi yang sama.

Pada kerangka waktu H4, `FLF-LSTM` menjadi model utama karena unggul pada `MAE AVG`, `R²_corr AVG HLC`, `R²_det AVG HLC`, konsistensi per fold, dan rasio error terhadap `ATR12`. Grafik aktual-prediksi OHLC juga mendukung hasil tersebut karena prediksi model ini lebih konsisten mengikuti level dan pola `HLC`. Pada kerangka waktu D1, `FLF-BiLSTM` menjadi model utama karena menghasilkan error agregat paling rendah, `R²_corr AVG HLC` dan `R²_det AVG HLC` paling kuat, serta rasio `MAE AVG / ATR12` paling kecil dibanding model lain.

Analisis lintas-kerangka waktu menunjukkan bahwa pendekatan FLF berbasis deep learning stabil pada H4 maupun D1, tetapi arsitektur terbaiknya bersifat bergantung pada kerangka waktu. `FLF-LSTM` lebih sesuai untuk H4, sedangkan `FLF-BiLSTM` lebih sesuai untuk D1. Perbedaan ini juga menunjukkan bahwa MAE absolut antar kerangka waktu tidak dapat dibandingkan secara langsung, karena D1 memiliki rentang candle dan volatilitas yang lebih besar. Pembacaan yang lebih tepat adalah menggunakan metrik relatif seperti `MAE AVG / ATR12`, `R²_corr AVG HLC`, `R²_det AVG HLC`, konsistensi fold, dan visual OHLC aktual-prediksi.

Secara keseluruhan, keluarga model berbasis `Forex Loss Function` mengungguli baseline ARIMA pada akurasi agregat di kedua kerangka waktu. ARIMA tetap penting sebagai baseline statistik yang interpretatif, tetapi memiliki keterbatasan struktural dalam menjaga candle coherence karena komponen OHLC diprediksi secara independen. Hasil penelitian ini paling tepat ditafsirkan sebagai keberhasilan estimasi level dan range harga OHLC.

Jawaban utama dari eksperimen ini adalah bahwa model FLF mampu meningkatkan kualitas prediksi OHLC dibanding baseline ARIMA, tetapi pemilihan arsitektur final harus mempertimbangkan kerangka waktu. Hasil ini menjadi dasar metodologis untuk eksperimen lanjutan yang dapat menambahkan fitur volatilitas, indikator teknikal, atau informasi eksternal untuk meningkatkan respons model terhadap outlier dan shock candle.

