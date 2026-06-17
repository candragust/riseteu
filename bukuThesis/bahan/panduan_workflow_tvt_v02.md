# Panduan Workflow TVT v02

## 0. Command utama yang dipakai

Kalau tujuan Anda hanya menjalankan eksperimen, gunakan launcher umum ini:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_v02.sh <timeframe> <model> [max_stage] [min_stage] [mode]
```

Contoh:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_v02.sh h4 lstm
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_v02.sh h4 bilstm 6 1 full
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_v02.sh d1 lstm
/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_v02.sh d1 bilstm
```

Untuk melihat status detached run:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/status_tvt_v02.sh
```

## 1. Istilah

Dalam workflow eksperimen ini ada dua istilah yang berbeda:

| Istilah | Fungsi |
|---|---|
| `runner` | script Python yang menjalankan logika tuning atau evaluasi fold |
| `launcher` | script shell yang memanggil runner secara detached di server |

Aturan praktisnya:

- untuk menjalankan eksperimen normal, **pakai launcher umum `run_tvt_v02.sh`**
- launcher per-timeframe hanya dipakai kalau memang ingin akses lebih teknis
- runner dipakai hanya jika perlu audit, debug, atau menjalankan mode khusus secara manual

## 2. Workflow 4H TVT v02

### 2.1 Launcher tuning

| Model | Command |
|---|---|
| `FLF-LSTM 4H` | `/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_h4_detached_v02.sh lstm` |
| `FLF-BiLSTM 4H` | `/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_h4_detached_v02.sh bilstm` |

### 2.2 Runner tuning

| Model | Runner |
|---|---|
| `FLF-LSTM 4H` | `FLF_LSTM/eurusd_lstm_pipeline_runner_tvt_v02.py` |
| `FLF-BiLSTM 4H` | `FLF_BILSTM/eurusd_bilstm_pipeline_runner_tvt_v02.py` |

### 2.3 Output tuning

| Model | Folder hasil |
|---|---|
| `FLF-LSTM 4H` | `FLF_LSTM/results/tvt_v02/lstm_pipeline_h4_tuning_last6` |
| `FLF-BiLSTM 4H` | `FLF_BILSTM/results/tvt_v02/bilstm_pipeline_h4_tuning_last6` |

## 3. Workflow 1D TVT v02

### 3.1 Launcher tuning

| Model | Command |
|---|---|
| `FLF-LSTM 1D` | `/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_d1_detached_v02.sh lstm` |
| `FLF-BiLSTM 1D` | `/home/hduser/jupyter/gust/RisetEU/scripts/run_tvt_d1_detached_v02.sh bilstm` |

### 3.2 Runner tuning

| Model | Runner |
|---|---|
| `FLF-LSTM 1D` | `FLF_LSTM/eurusd_lstm_d1_pipeline_runner_tvt_v02.py` |
| `FLF-BiLSTM 1D` | `FLF_BILSTM/eurusd_bilstm_d1_pipeline_runner_tvt_v02.py` |

### 3.3 Output tuning

| Model | Folder hasil |
|---|---|
| `FLF-LSTM 1D` | `FLF_LSTM/results/tvt_v02/d1_ohlc/lstm_pipeline_d1_tuning_last6` |
| `FLF-BiLSTM 1D` | `FLF_BILSTM/results/tvt_v02/d1_ohlc/bilstm_pipeline_d1_tuning_last6` |

## 4. Runner Evaluasi Fold

Runner evaluasi dipakai setelah konfigurasi final dibekukan.

| Model | Runner evaluasi |
|---|---|
| `FLF-LSTM 4H` | `FLF_LSTM/rolling_tvt_lstm_runner_v02.py` |
| `FLF-BiLSTM 4H` | `FLF_BILSTM/rolling_tvt_bilstm_runner_v02.py` |
| `FLF-LSTM 1D` | `FLF_LSTM/rolling_tvt_lstm_d1_runner_v02.py` |
| `FLF-BiLSTM 1D` | `FLF_BILSTM/rolling_tvt_bilstm_d1_runner_v02.py` |

Subset evaluasi akhir yang dipakai:

- `4H`: `fold 19-21`
- `1D`: `fold 19-21`

## 5. Monitoring Detached Run

Untuk melihat session detached:

```bash
/home/hduser/jupyter/gust/RisetEU/scripts/status_tvt_v02.sh
```

Untuk membaca log eksperimen:

```bash
tail -f /home/hduser/jupyter/gust/RisetEU/logs/detached/<nama_log>.log
```

## 6. Rekomendasi Operasional

Urutan yang paling aman:

1. jalankan tuning dengan launcher
2. audit `best_progression.csv`
3. bekukan config final
4. baru jalankan runner evaluasi fold pada subset evaluasi akhir

Jadi, pada penggunaan normal, file yang perlu Anda ingat sebenarnya hanya:

- `run_tvt_v02.sh`
- `status_tvt_v02.sh`
