# Manifest Gambar Metodologi TVT v02

Dibuat: 2026-04-30 15:21:54

Output utama:

- `gambar_metodologi_tvt_v02_editable.pptx`

Karakter output:

- Dibuat dengan `python-pptx`.
- Berisi shape PowerPoint editable, bukan raster tunggal.
- Kotak, teks, dan panah dapat diedit langsung di PowerPoint.

Basis metodologi:

- TVT v02 last3.
- Model: ARIMA, FLF-LSTM, FLF-BiLSTM.
- Timeframe: H4 dan D1.
- Fold tuning: 13-18.
- Fold evaluasi akhir: 19-21.
- Split H4: 71 bulan train_core, 1 bulan validation, 1 bulan test.
- Split D1: 69 bulan train_core, 3 bulan validation, 1 bulan test.
- Pemenang H4: FLF-LSTM.
- Pemenang D1: FLF-BiLSTM.

Slide:
1. Kerangka Metodologi Penelitian TVT v02
   - Kerangka ini mengikuti Bab I Implementasi dan Pembahasan Hasil TVT v02.
   - Semua objek pada slide adalah shape PowerPoint editable.
2. Desain Split Kronologis dan Anti-Leakage
   - Slide ini menjelaskan alasan metodologis TVT v02.
   - Durasi split dan fold bisa diedit langsung pada kotak.
3. Pipeline Tiga Model yang Dibandingkan
   - Slide ini memisahkan baseline ARIMA dan model FLF.
   - Bagian output dipisah agar mudah diedit saat metodologi berubah.
4. Baseline Neural Network dan Ruang Optimasi Berikutnya
   - Slide ini disiapkan untuk tahap penelitian berikutnya.
   - Kotak fitur, arsitektur, dan loss/constraint sengaja dipisah agar mudah diedit.
5. Evaluasi, Diagnostik, dan Keputusan Model
   - Slide ini cocok untuk penutup metodologi atau transisi ke eksperimen lanjutan.
   - Angka pemenang mengikuti Bab I TVT v02.

Catatan edit:

- Untuk menambah fitur baru, edit slide 4 bagian `Ruang Fitur Baru`.
- Untuk mengubah struktur neural network, edit slide 4 bagian `Ruang Struktur NN`.
- Untuk mengubah loss atau constraint, edit slide 4 bagian `Ruang Loss/Constraint`.
- Untuk menjaga konsistensi metodologi, jangan memakai angka/fold WF72 last5 sebagai hasil final.
