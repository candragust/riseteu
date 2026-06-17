# Audit Sumber Bagian I TVT v02

Tanggal audit: 2026-04-25

## Scope

Audit ini memeriksa apakah angka pada `02_draft_bab/bagian_i_implementasi_pembahasan_hasil_tvt_v02_draft_v01.md` dan DOCX turunannya mengambil data dari artefak `TVT v02 last3` yang benar.

## Sumber Primer

| Kategori | H4 | D1 |
| --- | --- | --- |
| Split evaluation | `results/splits/tvt_v02/h4/fold_schedule_evaluation.csv` | `results/splits/tvt_v02/d1/fold_schedule_evaluation.csv` |
| Comparison summary | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_summary.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_summary.csv` |
| Per-fold comparison | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_pairwise.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_pairwise.csv` |
| ATR relation | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_atr_relation.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_atr_relation.csv` |
| ARIMA candle audit | `comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01_arima_candle_audit.csv` | `comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01_arima_candle_audit.csv` |
| ARIMA residual diagnostics | `Arima/result/tvt_v02/h4_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3_summary.csv` | `Arima/result/tvt_v02/d1_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3_summary.csv` |

## Temuan Koreksi

1. Path sumber ARIMA sudah berada di folder `tvt_v02`, tetapi runner ARIMA lama memakai `split_ratio` float dan `int(len * split)`. Pada beberapa fold, pembulatan ini membuat satu baris validation ikut masuk ke prediksi ARIMA.
2. Runner ARIMA dikoreksi agar menerima `--train-samples` eksak dari metadata fold. Setelah koreksi, jumlah prediksi ARIMA sesuai `test_samples`:
   - H4 fold 19-21: `138, 126, 132`
   - D1 fold 19-21: `23, 21, 22`
3. Script finalisasi TVT v02 lama hanya membekukan parameter utama dan belum menyalin parameter opsional `dropout`, `recurrent_dropout`, dan `l2_reg`. Ini berdampak pada D1 FLF-LSTM karena konfigurasi tuning terpilih memakai `l2_reg=1e-5`.
4. Script finalisasi dikoreksi, D1 FLF-LSTM dievaluasi ulang dengan `l2_reg=1e-5`, lalu report D1 dan comparison dibangun ulang.

## Angka Final Setelah Koreksi

| Timeframe | Model | Mean MAE AVG | Mean MAE AVG HLC | Mean corr2 AVG HLC | DA | Samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| H4 | ARIMA | 14.1898 | 13.8948 | 0.8821 | 50.25% | 396 |
| H4 | FLF-LSTM | 10.5792 | 12.6981 | 0.9120 | 50.00% | 396 |
| H4 | FLF-BiLSTM | 11.3987 | 13.3796 | 0.8931 | 52.21% | 396 |
| D1 | ARIMA | 37.6320 | 36.0114 | 0.4923 | 40.69% | 66 |
| D1 | FLF-LSTM | 32.3139 | 37.1877 | 0.5531 | 51.66% | 66 |
| D1 | FLF-BiLSTM | 26.2271 | 32.3518 | 0.5963 | 51.66% | 66 |

## Status

Status akhir: valid setelah koreksi.

Draft Markdown dan DOCX sudah diperbarui dari artefak `TVT v02 last3` yang sudah diregenerate. Angka lama yang dicek dan sudah tidak muncul lagi pada draft aktif antara lain `14.2175`, `38.3932`, `31.7767`, `91/397`, `13/68`, dan `58.4982`.
