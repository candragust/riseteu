# Commands EUR/USD 1D OHLC v01

## Setup

```bash
python experiments/setup_d1_ohlc_v01.py
```

## Smoke Test FLF-LSTM

```bash
/home/hduser/miniconda3/envs/test/bin/python FLF_LSTM/lstm_flf_experiment.py \
  --config FLF_LSTM/configs/d1_ohlc/lstm_flf_config_d1_ohlc_base_v01.json
```

## Smoke Test FLF-BiLSTM

```bash
/home/hduser/miniconda3/envs/test/bin/python FLF_BILSTM/bilstm_flf_experiment.py \
  --config FLF_BILSTM/configs/d1_ohlc/bilstm_flf_config_d1_ohlc_base_v01.json
```

## Tuning FLF-LSTM 1D

```bash
/home/hduser/miniconda3/envs/test/bin/python FLF_LSTM/eurusd_lstm_d1_pipeline_runner_v01.py
```

## Tuning FLF-BiLSTM 1D

```bash
/home/hduser/miniconda3/envs/test/bin/python FLF_BILSTM/eurusd_d1_pipeline_runner_v01.py
```

## Notes

- Jalankan `setup` terlebih dahulu.
- Smoke test dipakai untuk memastikan config dasar `1D` dan fold `21` sudah terbaca benar.
- Tuning pipeline `1D` akan menulis hasil ke folder `results/d1_ohlc/tuning_v01` pada masing-masing model.
