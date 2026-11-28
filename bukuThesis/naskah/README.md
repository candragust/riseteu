# Struktur Naskah Buku Progres

Folder ini dipakai sebagai sumber kerja modular untuk buku progres tesis.

Urutan edit utama:

1. `00_cover.md`
2. `01_bab_awal.md`
3. `02_metodologi.md`
4. `03_implementasi_hasil.md`
5. `04_progress_skenario.md`
6. `05_bagian_akhir.md`
7. `06_daftar_pustaka.md`
8. `07_lampiran.md`

Sumber isi saat ini:

- Cover dan bab awal diambil dari proposal tesis yang sudah ada.
- Bab metodologi diambil dan diselaraskan dari `bukuThesis/bahan/progress_bab-metodologiPenelitian_updated.docx`.
- Bab implementasi dan hasil diambil dan diselaraskan dari `bukuThesis/bahan/progress_bab-implementasi_dan_hasil_pembahasan_updated.docx`.
- Progress penelitian dan skenario pengujian diambil dan diselaraskan dari `bukuThesis/bahan/progres_BAba Progress PEnelitian dan Skenario pengujian_updated.docx`.
- Daftar pustaka dan lampiran disimpan terpisah agar lebih mudah dirapikan.

Catatan kerja:

- NRP yang benar adalah `1225800007`.
- File `bukuThesis/buku_progres_tesis_forex.md` diperlakukan sebagai hasil gabungan, bukan file edit utama.
- Untuk menggabungkan ulang seluruh bagian, jalankan:

`python bukuThesis/assemble_progress_book.py`

- Setelah itu file gabungan dapat dibentuk menjadi `.docx` dengan:

`python bukuThesis/build_progress_book_docx.py`
