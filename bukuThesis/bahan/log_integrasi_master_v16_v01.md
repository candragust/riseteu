# Log Integrasi Master v16

Tanggal kerja: `2026-04-22`

## File acuan

- Sumber master: `bukuThesis/master_buku_progres_tesis_v15.docx`
- Output baru: `bukuThesis/master_buku_progres_tesis_v16.docx`
- Script integrasi: `bukuThesis/integrate_d1_results_into_master_v16.py`
- Draft narasi sisipan: `bukuThesis/bahan/draft_sisipan_hasil_1d_v01.md`

## Perubahan utama

1. Menambahkan subbagian `4.4 Hasil Pengujian pada Timeframe 1D OHLC` pada Bab I.
2. Menambahkan `Tabel 4` berisi ringkasan hasil `ARIMA`, `FLF-LSTM`, dan `FLF-BiLSTM` untuk `EUR/USD 1D OHLC` pada `fold 17-21`.
3. Menambahkan subbagian `5.5 Sintesis Hasil 4H dan 1D`.
4. Memperbarui paragraf `5.4` agar tindak lanjut tidak lagi menulis `1D` sebagai pekerjaan yang belum dijalankan.
5. Memperbarui paragraf kesimpulan Bab I agar eksplisit menyebut `4H` sebagai skenario utama.
6. Memperbarui `J. Progress Penelitian` sehingga baseline `1D OHLC-only` dinyatakan sudah selesai.
7. Memperbarui `K. Skenario Pengujian` sehingga skenario `1D` dinyatakan sudah dieksekusi dengan protokol yang sama seperti `4H`.
8. Memperbarui `L. Lokasi Penelitian` agar objek uji menyebut `4H` dan `1D`.
9. Menambahkan referensi artefak `1D` ke `Catatan Pemakaian` dan `Lampiran`.

## Angka inti yang dimasukkan

- `ARIMA`: `MAE avg 40.2983`, `corr2 0.6019`, `DA 43.64%`
- `FLF-LSTM`: `MAE avg 33.2964`, `corr2 0.6436`, `DA 51.74%`
- `FLF-BiLSTM`: `MAE avg 28.5463`, `corr2 0.6919`, `DA 46.36%`

## Prinsip integrasi

- `v15` tidak diubah.
- `v16` diposisikan sebagai ekstensi terkontrol dari `v15`.
- Pembahasan `4H` tetap menjadi jalur utama.
- Hasil `1D` dimasukkan sebagai validasi lintas-timeframe, bukan pengganti skenario utama.
