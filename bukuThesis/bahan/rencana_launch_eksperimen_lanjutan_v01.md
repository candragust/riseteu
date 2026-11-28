# Rencana Launch Eksperimen Lanjutan v01

Tanggal: `24 April 2026`

## 1. Status Run Aktif Saat Ini

Eksperimen yang sedang berjalan:

- `EUR/USD 4H FLF-LSTM TVT v01`
- mode: tuning `10 fold terakhir` (`fold 12-21`)
- runner: `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v01.py`
- session aktif: `tvt_h4_lstm_20260424_093409`
- log aktif: `logs/detached/tvt_h4_lstm_20260424_093409.log`

Eksperimen ini tidak boleh ditimpa.

## 2. Eksperimen Berikut Yang Sudah Siap Disiapkan

### 2.1 4H FLF-BiLSTM

Tujuan:

- menjalankan tuning `TVT v01` pada `10 fold terakhir`
- skenario sejajar dengan `4H FLF-LSTM`

Command launch:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_h4_detached.sh bilstm 6
```

Runner:

- `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v01.py`

Output target:

- `FLF_BILSTM/results/tvt_v01/bilstm_pipeline_h4_tuning_last10`

Catatan:

- saat audit ini, folder tuning `last10` untuk `BiLSTM` belum ada
- artinya eksperimen ini siap dijalankan sebagai next run resmi untuk `4H`

### 2.2 1D FLF-LSTM

Tujuan:

- menyiapkan rerun tuning `EUR/USD 1D OHLC`
- tetap menjaga `tuning_v01` lama agar tidak tertimpa

Command launch:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/run_d1_lstm_tuning_detached.sh 1 7
```

Runner:

- `FLF_LSTM/eurusd_lstm_d1_pipeline_runner_v01.py`

Base config:

- `FLF_LSTM/configs/d1_ohlc/lstm_flf_config_d1_ohlc_base_v01.json`

Output target baru:

- `FLF_LSTM/results/d1_ohlc/tuning_v02`

Catatan:

- `tuning_v01` dan `wf72_test1_last5_v01` sudah ada
- karena itu rerun `1D LSTM` sebaiknya masuk ke `tuning_v02`, bukan ke folder lama

## 3. Prioritas Yang Disarankan

Urutan paling rapi:

1. selesaikan `4H FLF-LSTM` yang sedang aktif;
2. lanjutkan `4H FLF-BiLSTM` agar perbandingan `4H` lengkap;
3. setelah itu baru jalankan `1D FLF-LSTM` bila memang ingin refresh atau audit ulang hasil `1D`.

Alasan urutan ini:

- `4H FLF-BiLSTM` adalah pasangan paling langsung dari eksperimen aktif `4H FLF-LSTM`
- hasil komparasi `4H` akan lebih lengkap dan lebih bersih secara metodologis
- `1D LSTM` sebenarnya sudah punya hasil `v01`, jadi sifatnya lebih ke rerun atau validasi ulang

## 4. Monitoring

Untuk cek semua eksperimen detached:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/status_tvt_detached.sh
```

Untuk lihat session screen:

```bash
screen -ls
```

Untuk membaca log satu eksperimen:

```bash
tail -f /home/hduser/jupyter/gust/RisetEU/logs/detached/<nama_log>.log
```
