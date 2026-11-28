# Rencana Migrasi Folder Bersih TVT v02

Tanggal inventaris: 2026-07-04

Dokumen ini menyiapkan opsi migrasi dari repo kerja lama ke folder bersih yang hanya membawa eksperimen `tvt_v02`/`tvtv02` dan artefak terkait, termasuk `bukuThesis`. Belum ada file yang dihapus atau dipindahkan.

## Rekomendasi

Lebih aman membuat folder kerja baru, bukan menghapus folder lama satu per satu.

Target yang disarankan:

`D:\coding3\riseteu_tvt02`

Alasan:

- Repo lama tetap menjadi arsip penuh.
- Folder baru hanya berisi artefak TVT v02 yang aktif.
- Risiko salah hapus folder eksperimen lama menjadi jauh lebih kecil.
- Setelah folder baru terbukti lengkap, folder lama baru bisa diarsipkan atau dibersihkan.

## Paket Wajib Dibawa

### Indeks dan data utama

| Path | Keterangan |
| --- | --- |
| `tvt02.md` | Indeks eksperimen TVT v02 terbaru. |
| `EURUSD_H4_25Oct17.csv` | Data mentah EUR/USD H4. |
| `EURUSD_D1_25Oct17.csv` | Data mentah EUR/USD D1. |
| `results/EURUSD_H4_clean.csv` | Data bersih H4 untuk pipeline dan ARIMA. |
| `results/EURUSD_D1_clean.csv` | Data bersih D1 untuk pipeline dan ARIMA. |

### Data preparation dan EDA

Bagian ini wajib dibawa agar jejak penyiapan data, pemeriksaan awal data, dan dasar kelayakan data tidak terputus dari eksperimen TVT v02.

| Path | Files | Size | Keterangan |
| --- | ---: | ---: | --- |
| `data_prep_eurusd.py` | 1 | <0.01 MB | Script penyiapan data EUR/USD. |
| `data_prep_report.py` | 1 | <0.01 MB | Script/report pendukung data preparation. |
| `results/data_prep_report.html` | 1 | kecil | Report HTML data preparation, jika tersedia saat copy. |
| `EDA` | 27 | 1.90 MB | EDA H4 dan D1, termasuk ringkasan stationarity, draft DOCX, dan aset gambar. |
| `bukuThesis/bahan/laporan_penyiapan_dataset_dan_split_data_tvt_v02.md` | 1 | 0.01 MB | Narasi penyiapan dataset dan split TVT v02. |
| `bukuThesis/bahan/laporan_penyiapan_dataset_dan_split_data_tvt_v02.docx` | 1 | ada di `bukuThesis/bahan` | Versi DOCX laporan penyiapan dataset. |

### Source code dan runner yang terkait TVT v02

| Path | Keterangan |
| --- | --- |
| `split_fold_data_tvt_v02.py` | Pembentukan split fold TVT v02. |
| `build_tvt_v02_mae_atr_combined_reports.py` | Report MAE/ATR dan metrik gabungan. |
| `mae_atr_report.py` | Helper report MAE/ATR. |
| `compare_models_h4_tvt_v02_last3_v01.py` | Perbandingan ARIMA, FLF-LSTM, dan FLF-BiLSTM untuk H4/D1. |
| `scripts/run_tvt_v02.sh` | Wrapper run TVT v02. |
| `scripts/run_d1_tvt_v02_end_to_end.sh` | Workflow D1 end-to-end. |
| `scripts/finalize_tvt_v02.py` | Finalisasi konfigurasi dan evaluasi final fold 19-21. |
| `scripts/generate_d1_tvt_v02_reports.sh` | Report D1. |
| `scripts/audit_d1_tvt_v02_readiness.py` | Audit kesiapan D1. |
| `scripts/convert_tvt_v02_html_to_pdf.py` | Konversi HTML TVT v02 ke PDF. |
| `scripts/run_tvt_v02_html_pdf_conversion.sh` | Wrapper konversi HTML ke PDF. |
| `scripts/status_tvt_v02.sh` | Pemeriksaan status run TVT v02. |

### Hyperparameter optimization

Bagian optimasi hyperparameter juga wajib dibawa karena menjelaskan asal konfigurasi final yang dipakai pada evaluasi fold 19-21.

| Path | Keterangan |
| --- | --- |
| `hp_report.py` | Generator report hyperparameter lama/pendukung. |
| `hp_summary_generator.py` | Generator ringkasan hyperparameter. |
| `pipeline_summary_generator.py` | Generator ringkasan pipeline tuning. |
| `bukuThesis/bahan/laporan_desain_grid_optimasi_hyperparameter_tvt_v02.md` | Narasi desain grid optimasi hyperparameter TVT v02. |
| `bukuThesis/bahan/laporan_desain_grid_optimasi_hyperparameter_tvt_v02.docx` | Versi DOCX laporan desain grid optimasi hyperparameter. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/01_bahan_tvt_v02/laporan_desain_grid_optimasi_hyperparameter_tvt_v02.md` | Salinan bahan TVT v02 di struktur penyusunan tesis. |
| `FLF_LSTM/results/tvt_v02/lstm_pipeline_h4_tuning_last6` | Hasil tuning H4 FLF-LSTM fold 13-18. |
| `FLF_LSTM/results/tvt_v02/d1_ohlc/lstm_pipeline_d1_tuning_last6` | Hasil tuning D1 FLF-LSTM fold 13-18. |
| `FLF_BILSTM/results/tvt_v02/bilstm_pipeline_h4_tuning_last6` | Hasil tuning H4 FLF-BiLSTM fold 13-18. |
| `FLF_BILSTM/results/tvt_v02/d1_ohlc/bilstm_pipeline_d1_tuning_last6` | Hasil tuning D1 FLF-BiLSTM fold 13-18. |

### Model dan konfigurasi

| Path | Catatan migrasi |
| --- | --- |
| `FLF_LSTM` | Bawa source code dan config; untuk hasil, hanya bawa `FLF_LSTM/results/tvt_v02`. |
| `FLF_BILSTM` | Bawa source code dan config; untuk hasil, hanya bawa `FLF_BILSTM/results/tvt_v02`. |
| `Arima` | Bawa source code dan config; untuk hasil, hanya bawa `Arima/result/tvt_v02`. |

Config final yang wajib ikut:

| Path |
| --- |
| `FLF_LSTM/lstm_flf_config_h4_tvt_v02_best.json` |
| `FLF_LSTM/lstm_flf_config_h4_tvt_v02_base.json` |
| `FLF_LSTM/configs/d1_ohlc/lstm_flf_config_d1_tvt_v02_best.json` |
| `FLF_LSTM/configs/d1_ohlc/lstm_flf_config_d1_tvt_v02_base.json` |
| `FLF_BILSTM/bilstm_flf_config_h4_tvt_v02_best.json` |
| `FLF_BILSTM/bilstm_flf_config_h4_tvt_v02_base.json` |
| `FLF_BILSTM/configs/d1_ohlc/bilstm_flf_config_d1_tvt_v02_best.json` |
| `FLF_BILSTM/configs/d1_ohlc/bilstm_flf_config_d1_tvt_v02_base.json` |
| `Arima/arima_baseline_config.json` |
| `Arima/arima_baseline_config_d1_ohlc_v01.json` |

### Hasil aktif TVT v02

| Path | Files | Size |
| --- | ---: | ---: |
| `FLF_LSTM/results/tvt_v02` | 700 | 2.32 MB |
| `FLF_BILSTM/results/tvt_v02` | 716 | 2.40 MB |
| `Arima/result/tvt_v02` | 44 | 2.80 MB |
| `comparison/tvt_v02` | 18 | 0.22 MB |
| `results/splits/tvt_v02` | 224 | 25.14 MB |
| `results/d1_ohlc/tvt_v02` | 6 | 0.02 MB |

### Tesis, presentasi, dan aset laporan

Karena user meminta `bukuThesis` ikut dibawa, opsi paling aman adalah membawa seluruh folder `bukuThesis`.

Minimal yang wajib ikut jika ingin tetap ramping:

| Path | Files | Size | Keterangan |
| --- | ---: | ---: | --- |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02` | 180 | 418.89 MB | Draft DOCX/PDF, PPT, aset gambar, lampiran, Bab I, Bab J, jadwal, dan artefak tesis aktif. |
| `bukuThesis/bahan` | 35 | 2.49 MB | Bahan pendukung TVT v02 lama dan ringkasan workflow. |
| `bukuThesis/metodologi` | 6 | 0.10 MB | Gambar dan generator metodologi TVT v02. |
| `Presentation/generated_assets_tvtv02_visuals` | 14 | 2.42 MB | Aset visual presentasi TVT v02. |

File laporan yang dikerjakan dan sebagian diedit manual pada 30 Juni sampai 1 Juli 2026 wajib ikut. Walaupun seluruh folder `bukuThesis/penyusunan_buku_tesis_tvt_v02` sudah masuk paket wajib, daftar berikut perlu dipakai sebagai checklist khusus sebelum repo lama ditinggalkan.

| Path | Keterangan |
| --- | --- |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/bagian_i_implementasi_pembahasan_hasil_tvt_v02_draft_v01_revisi_uraian_mae_atr.docx` | Bab I aktif; ada edit manual gambar, tabel, spasi, dan uraian. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/bagian_i_implementasi_pembahasan_hasil_tvt_v02_draft_v01.md` | Sumber teks Bab I yang sudah diselaraskan. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/Progres1_bab_progress_J__skenario_pengujian_v05_equation_revisi.docx` | Bab J aktif. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/4 jadwal sd daftar pustaka.docx` | Jadwal sampai daftar pustaka aktif. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/Draft_Present_ProgressTesis1_candra_S2_TIK_LSTM.pptx` | PPTX aktif; ada edit manual ukuran objek, font, dan frame. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/Lampiran_Bagian_I_Gambar_Ringkasan_Model_TVT_v02_landscape.docx` | Lampiran Bagian I aktif; sudah menggunakan versi terbaru dengan tabel stage tuning. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/skema_alur_analisis_bagian_i.pptx` | Sumber editable gambar alur analisis Bagian I. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/skema_alur_analisis_bagian_i.md` | Catatan gambar alur analisis Bagian I. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/diagram_alur_analisis_bagian_i.png` | Export gambar alur analisis Bagian I. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/diagram_alur_analisis_bagian_i.svg` | Export SVG gambar alur analisis Bagian I. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/terminologi_laporan_tesis.md` | Catatan terminologi ilmiah laporan. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/featureset.xlsx` | Catatan/daftar fitur. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/metodologi.png` | Aset metodologi. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/methos_english.png` | Aset metodologi/presentasi bahasa Inggris. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/potongan presentasi.pptx` | Potongan presentasi yang muncul dalam kerja 30 Juni. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/PPTX/Draft_Present_ProgressTesis1_candra_S2_TIK_LSTM_revisi_tahap_selanjutnya.pptx` | Versi PPTX antara yang dibuat 30 Juni. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/_backup_docx` | Backup DOCX saat revisi manual/generator; wajib dibawa pada tahap copy awal. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/_backup_pptx` | Backup PPTX saat revisi manual/generator; wajib dibawa pada tahap copy awal. |
| `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab/_backup_images` | Backup gambar Bab I; wajib dibawa pada tahap copy awal. |

Catatan setelah cleanup lokal: subfolder `LapPdfV1`, `LapPdfV2`, `LapPdfV3`, dan PDF hasil export tidak dipertahankan di folder bersih. PDF akan dibuat ulang secara manual dari DOCX/PPTX aktif bila diperlukan.

Paket aktif ini berukuran sekitar 470.84 MB setelah `EDA` ikut dibawa, belum termasuk source code non-result dan seluruh folder `bukuThesis` jika dibawa penuh.

## Paket Opsional

| Path | Alasan opsional |
| --- | --- |
| `Presentation/*.pptx` | Ada presentasi lama TVT v02 di luar folder tesis; presentasi aktif saat ini sudah berada di `bukuThesis/penyusunan_buku_tesis_tvt_v02/02_draft_bab`. |
| `propos thesis` | Berguna jika kutipan proposal masih akan dirujuk, tetapi bukan bagian eksperimen TVT v02. |
| `migration_inventory_2026-06-26` | Berguna sebagai catatan migrasi lingkungan dan inventaris. |
| `logs/detached` | Berguna untuk audit proses lama; bukan wajib untuk reproduksi laporan. |

## Folder Lama yang Tidak Perlu Ikut Folder Bersih

Folder berikut berisi hasil eksperimen sebelum TVT v02 atau artefak lama. Ini kandidat untuk tidak disalin ke folder bersih.

| Path | Files | Size |
| --- | ---: | ---: |
| `FLF_LSTM/results/tvt_v01` | 475 | 2.23 MB |
| `FLF_BILSTM/results/tvt_v01` | 484 | 2.21 MB |
| `results/splits/tvt_v01` | 224 | 25.14 MB |
| `FLF_LSTM/results/wf72_test1_lstm` | 18 | 1.91 MB |
| `FLF_LSTM/results/wf72_test1_lstm_last5` | 19 | 1.66 MB |
| `FLF_LSTM/results/lstm_pipeline_wf72_test1` | 40 | 0.20 MB |
| `FLF_LSTM/results/d1_ohlc/tuning_v01` | 57 | 0.09 MB |
| `FLF_LSTM/results/d1_ohlc/wf72_test1_last5_v01` | 16 | 0.26 MB |
| `FLF_LSTM/results/d1_ohlc/smoke` | 3 | 0.81 MB |
| `FLF_LSTM/results/screenshots` | 5 | 0.81 MB |
| `FLF_BILSTM/results/rolling_*` | banyak | sekitar 47 MB |
| `FLF_BILSTM/results/d1_ohlc/tuning_v01` | 53 | 0.10 MB |
| `FLF_BILSTM/results/d1_ohlc/wf72_test1_last5_v01` | 16 | 0.26 MB |
| `FLF_BILSTM/results/d1_ohlc/rolling_train72_test1*` | 28 | 1.28 MB |
| `FLF_BILSTM/results/eurusd_pipeline` | 60 | 6.56 MB |
| `Arima/result/arima_wf72_test1_last5` | 16 | 1.58 MB |
| `Arima/result/arima_wf72_test1_smoke` | 4 | 0.30 MB |
| `Arima/result/d1_ohlc/arima_wf72_test1_last5_v01` | 16 | 0.28 MB |
| `comparison/d1_ohlc` | 6 | 0.02 MB |
| `results_rollout` | 2 | 6.43 MB |

Estimasi kandidat lama yang relatif aman untuk tidak dibawa: 2,077 file, sekitar 95.47 MB.

## Folder yang Perlu Review Sebelum Ditinggalkan

Folder berikut bukan paket aktif TVT v02, tetapi bisa berisi kode lama, dataset, atau referensi yang masih berguna.

| Path | Catatan |
| --- | --- |
| `CodeLstm` | Kode lama LSTM; jangan dihapus sebelum yakin tidak ada referensi penting. |
| `Bilstm2candle` | Eksperimen BiLSTM/candle lama; perlu review. |
| `risetBiLstmPy` | Kode/prototipe lama; perlu review. |
| `EU5` | Kemungkinan data/eksperimen lama; perlu review. |
| `experiments` | Saat dicek mayoritas kecil/pycache, tetapi tetap review sebelum dihapus. |

## Skema Eksekusi yang Disarankan

Tahap 1: buat folder baru.

```powershell
New-Item -ItemType Directory -Path "D:\coding3\riseteu_tvt02"
```

Tahap 2: salin paket wajib ke folder baru. Gunakan `robocopy` agar struktur folder tetap rapi.

Tahap 3: buka `tvt02.md`, DOCX tesis, dan PPTX dari folder baru untuk memastikan link dan artefak utama masih lengkap.

Tahap 4: jalankan audit ringan:

```powershell
git status --short
rg --files | rg -i "tvt_v02|tvtv02|tvt02"
```

Tahap 5: setelah folder baru tervalidasi, baru putuskan apakah repo lama akan diarsipkan atau dibersihkan.

## Catatan Penting

- Jangan jalankan penghapusan dulu.
- Jangan pindahkan langsung dengan `Move-Item` sebelum folder bersih terbukti lengkap.
- Untuk tahap awal, gunakan copy; repo lama tetap menjadi backup.
- Jika nanti ingin repo baru di GitHub, lebih aman inisialisasi Git dari folder bersih setelah struktur final disetujui.
