# Draft Sisipan Hasil 1D untuk Master v16

Dokumen ini menyimpan naskah sisipan hasil `EUR/USD 1D OHLC` yang akan dimasukkan ke `master_buku_progres_tesis_v16.docx` tanpa menimpa `master_buku_progres_tesis_v15.docx`.

## Bab I

### 4.4 Hasil Pengujian pada Timeframe 1D OHLC

Untuk menguji konsistensi temuan pada timeframe yang lebih kasar, protokol evaluasi yang sama kemudian diterapkan pada data EUR/USD 1D dengan input OHLC-only. Skema yang digunakan tetap walk-forward fixed 72 bulan data latih dan 1 bulan data uji, dengan fokus pelaporan pada lima fold terakhir (fold 17-21) agar pembacaan hasil tetap sejajar dengan eksperimen utama 4H. Pada tahap ini, konfigurasi final 1D diperoleh dari tuning bertahap yang tetap mengikuti desain metodologis penelitian: FLF-LSTM menggunakan `window=4`, `units=128`, `learning rate=0.0009`, `lambda=0.9`, `sigma=0.1`, `batch=64`, dan batas `epoch=60`, sedangkan FLF-BiLSTM menggunakan `window=6`, `units=256`, `learning rate=0.0005`, `lambda=1.0`, `sigma=0.05`, `batch=32`, dan batas `epoch=50`.

Tabel 4. Ringkasan hasil pengujian EUR/USD 1D OHLC pada lima fold terakhir.

| Model | Mean MAE Avg (pips) | Mean Corr2 Avg HLC | Mean DA Body (%) | Best Fold | Best Fold MAE Avg (pips) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 40.2983 | 0.6019 | 43.64 | 21 | 36.0492 |
| FLF-LSTM | 33.2964 | 0.6436 | 51.74 | 19 | 30.6734 |
| FLF-BiLSTM | 28.5463 | 0.6919 | 46.36 | 21 | 24.2658 |

Hasil pada Tabel 4 menunjukkan bahwa pada timeframe 1D, FLF-BiLSTM memberikan performa terbaik untuk dua metrik yang menjadi dasar pembacaan utama, yaitu mean MAE avg `28.5463` pips dan mean corr2 avg HLC `0.6919`. FLF-LSTM berada di posisi kedua dengan mean MAE avg `33.2964` pips dan mean corr2 avg HLC `0.6436`, sedangkan ARIMA tertinggal dengan mean MAE avg `40.2983` pips dan mean corr2 avg HLC `0.6019`. Dengan demikian, dua model berbasis Forex Loss Function tetap mengungguli baseline statistik pada skenario 1D, tetapi arsitektur yang paling kuat bergeser dari FLF-LSTM pada 4H menjadi FLF-BiLSTM pada 1D.

Directional Accuracy pada 1D menunjukkan pola trade-off yang berbeda, di mana FLF-LSTM mencatat nilai rata-rata `51.74%`, sedikit lebih tinggi dibanding FLF-BiLSTM `46.36%` dan ARIMA `43.64%`. Namun, sejalan dengan kehati-hatian interpretasi pada pembahasan 4H, metrik arah pada penelitian ini tetap diposisikan sebagai metrik pendukung. Oleh karena itu, klaim utama pada 1D tetap bertumpu pada akurasi level/range harga dan kesesuaian pola HLC, bukan pada kemampuan menghasilkan representasi arah bullish-bearish candle yang sudah mapan. Artefak report lengkap untuk 1D tetap disimpan pada repo agar dapat diaudit lebih rinci di luar badan utama dokumen.

### 5.5 Sintesis Hasil 4H dan 1D

Jika dibaca lintas timeframe, penelitian ini menunjukkan pola yang lebih bernuansa daripada sekadar memilih satu arsitektur untuk semua kondisi. Pada skenario utama EUR/USD 4H, FLF-LSTM tetap menjadi model paling kuat pada level agregat karena unggul pada MAE, lebih konsisten antar fold, dan menunjukkan dinamika pelatihan yang lebih sehat. Sebaliknya, pada skenario EUR/USD 1D dengan protokol evaluasi yang sama, FLF-BiLSTM menjadi model terbaik untuk MAE dan corr2. Temuan ini menunjukkan bahwa keunggulan arsitektur ternyata bersifat kontekstual terhadap granularitas waktu dan karakter data yang diuji, bukan mutlak seragam pada semua timeframe.

Walaupun demikian, ada satu pola yang konsisten di kedua timeframe: keluarga model berbasis Forex Loss Function tetap berada di atas baseline ARIMA untuk pembacaan agregat OHLC. Hal ini memperkuat kontribusi utama penelitian, yaitu bahwa integrasi FLF pada arsitektur recurrent network layak dipertimbangkan sebagai pendekatan prediksi multivariat EUR/USD yang lebih adaptif dibanding baseline statistik univariat. Pada saat yang sama, hasil lintas-timeframe ini juga menegaskan bahwa pengembangan berikutnya tidak cukup berhenti pada pemilihan arsitektur, tetapi perlu diarahkan pada audit hubungan open-close, penguatan validitas metrik arah, dan evaluasi feature engineering secara bertahap agar peningkatan performa tidak bercampur dengan terlalu banyak perubahan desain sekaligus.

Dengan posisi tersebut, hasil 1D pada buku progres ini lebih tepat dibaca sebagai validasi lintas-timeframe yang memperkaya kesimpulan 4H, bukan sebagai pengganti skenario utama. Karena itu, pembahasan 4H tetap menjadi jalur utama argumentasi tesis, sedangkan 1D berfungsi untuk menunjukkan bahwa arah keunggulan model FLF terhadap baseline statistik tidak hanya terjadi pada satu granularitas waktu.

## Paragraf yang Diperbarui

### 5.4 Implikasi Praktis, Keterbatasan, dan Tindak Lanjut

Dari sisi praktis, ARIMA tetap berguna sebagai baseline yang mudah diinterpretasikan, dan fakta bahwa ia masih unggul pada komponen Close menunjukkan bahwa baseline statistik tidak boleh diposisikan sekadar sebagai pembanding lemah. Penelitian ini juga memiliki keterbatasan yang harus dinyatakan eksplisit, terutama karena pembahasan utama difokuskan pada lima fold terakhir skema walk-forward 72 bulan / 1 bulan, pada konfigurasi input OHLC-only, dan pada uji inferensial yang masih bersifat eksploratif akibat ukuran sampel fold yang kecil. Di samping itu, inspeksi overlay candle menunjukkan adanya problem collapse arah body pada sebagian keluaran prediksi, sehingga pada tahap ini model lebih aman dibaca sebagai alat bantu estimasi level/range harga daripada sebagai generator sinyal bullish-bearish candle yang sudah mapan. Oleh karena itu, tindak lanjut yang paling relevan setelah tahap ini bukan lagi sekadar membuka baseline 1D, melainkan menyintesiskan temuan 4H dan 1D, melakukan audit khusus terhadap relasi open-close, desain loss, dan langkah pascaproses prediksi, lalu memperluas pengujian secara bertahap ke feature engineering, uji signifikansi statistik yang lebih kuat, atau horizon evaluasi yang lebih beragam.

### Paragraf kesimpulan Bab I

Secara keseluruhan, hasil implementasi, pengujian, dan pembahasan pada skenario utama 4H mendukung kesimpulan bahwa penelitian berhasil membangun tiga jalur eksperimen yang saling melengkapi: baseline statistik ARIMA, FLF-BiLSTM, dan FLF-LSTM. Pada skenario evaluasi utama 4H, FLF-LSTM tampil sebagai model paling kuat pada level agregat karena unggul secara akurasi, lebih konsisten antar fold, dan menunjukkan dinamika pelatihan yang paling sehat. Akan tetapi, kesimpulan ini harus dibaca secara proporsional: FLF-BiLSTM masih kompetitif pada level OHLC agregat, sedangkan metrik directional accuracy pada kedua model FLF masih perlu diperlakukan hati-hati karena problem collapse arah body belum terselesaikan. ARIMA sendiri tetap relevan karena unggul pada komponen Close dan menyediakan baseline yang interpretatif.

## Update Progress dan Skenario

### J. Progress Penelitian

- Progress kini dinyatakan sudah masuk ke tahap implementasi-komparatif lintas-timeframe.
- Baseline `1D OHLC-only` dinyatakan sudah selesai, bukan lagi rencana.
- Pekerjaan tersisa dipindahkan ke sintesis `4H-1D`, finalisasi dokumen, dan feature engineering.

### K. Skenario Pengujian

- Skenario `1D` tidak lagi ditulis sebagai rencana, tetapi sebagai baseline yang sudah dieksekusi dengan protokol yang sama seperti `4H`.
- Skenario dengan feature engineering tetap diposisikan sebagai perluasan lanjutan, bukan hasil utama pada progres saat ini.

### L. Lokasi Penelitian

- Objek uji diubah menjadi `EUR/USD 4H sebagai skenario utama` dan `EUR/USD 1D sebagai validasi lintas-timeframe`.

## Referensi Artefak Tambahan

Tambahkan referensi berikut pada `Catatan Pemakaian` dan `Lampiran`:

- `comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01.html`
- `results/d1_ohlc/runbook_1d_ohlc_v01.md`
- `results/d1_ohlc/index_d1_reports_v01.html`
