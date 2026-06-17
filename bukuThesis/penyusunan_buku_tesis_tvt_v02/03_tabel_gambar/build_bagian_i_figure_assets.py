#!/usr/bin/env python3
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "bukuThesis" / "penyusunan_buku_tesis_tvt_v02"
PDF_ROOT = WORK / "04_lampiran_artefak" / "pdf_tvt_v02"
OUT = WORK / "03_tabel_gambar" / "assets_bagian_i_tvt_v02"


@dataclass(frozen=True)
class FigureSpec:
    key: str
    title: str
    pdf_rel: str
    page: int = 1


FIGURES = [
    FigureSpec(
        "h4_comparison_summary",
        "Ringkasan perbandingan model H4 TVT v02",
        "comparison/tvt_v02/h4/comparison_models_h4_tvt_v02_last3_v01.pdf",
    ),
    FigureSpec(
        "h4_lstm_loss",
        "Kurva loss FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3/loss_h4_tvt_v02_lstm_last3.pdf",
    ),
    FigureSpec(
        "h4_bilstm_loss",
        "Kurva loss FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/loss_h4_tvt_v02_bilstm_last3.pdf",
    ),
    FigureSpec(
        "h4_lstm_ohlc",
        "Actual vs predicted OHLC FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3/ohlc_dot_h4_tvt_v02_lstm_last3_all.pdf",
    ),
    FigureSpec(
        "h4_bilstm_ohlc",
        "Actual vs predicted OHLC FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/ohlc_dot_h4_tvt_v02_bilstm_last3_all.pdf",
    ),
    FigureSpec(
        "h4_arima_report",
        "Report visual ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3/index.pdf",
    ),
    FigureSpec(
        "h4_lstm_mae_atr",
        "MAE/ATR FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "h4_lstm_candle_overlay",
        "Overlay candle true vs predicted FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "h4_lstm_error_avg_atr",
        "Error AVG per candle vs ATR FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "h4_bilstm_mae_atr",
        "MAE/ATR FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "h4_bilstm_candle_overlay",
        "Overlay candle true vs predicted FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "h4_bilstm_error_avg_atr",
        "Error AVG per candle vs ATR FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "h4_arima_mae_atr",
        "MAE/ATR ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "h4_arima_candle_overlay",
        "Overlay candle true vs predicted ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "h4_arima_error_avg_atr",
        "Error AVG per candle vs ATR ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "h4_arima_residual",
        "Diagnostik residual ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.pdf",
    ),
    FigureSpec(
        "d1_comparison_summary",
        "Ringkasan perbandingan model D1 TVT v02",
        "comparison/tvt_v02/d1/comparison_models_d1_tvt_v02_last3_v01.pdf",
    ),
    FigureSpec(
        "d1_lstm_loss",
        "Kurva loss FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/loss_d1_tvt_v02_lstm_last3.pdf",
    ),
    FigureSpec(
        "d1_bilstm_loss",
        "Kurva loss FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/loss_d1_tvt_v02_bilstm_last3.pdf",
    ),
    FigureSpec(
        "d1_lstm_ohlc",
        "Actual vs predicted OHLC FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/ohlc_dot_d1_tvt_v02_lstm_last3_all.pdf",
    ),
    FigureSpec(
        "d1_bilstm_ohlc",
        "Actual vs predicted OHLC FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/ohlc_dot_d1_tvt_v02_bilstm_last3_all.pdf",
    ),
    FigureSpec(
        "d1_arima_report",
        "Report visual ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3/index.pdf",
    ),
    FigureSpec(
        "d1_lstm_mae_atr",
        "MAE/ATR FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "d1_lstm_candle_overlay",
        "Overlay candle true vs predicted FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "d1_lstm_error_avg_atr",
        "Error AVG per candle vs ATR FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "d1_bilstm_mae_atr",
        "MAE/ATR FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "d1_bilstm_candle_overlay",
        "Overlay candle true vs predicted FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "d1_bilstm_error_avg_atr",
        "Error AVG per candle vs ATR FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "d1_arima_mae_atr",
        "MAE/ATR ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
    ),
    FigureSpec(
        "d1_arima_candle_overlay",
        "Overlay candle true vs predicted ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=2,
    ),
    FigureSpec(
        "d1_arima_error_avg_atr",
        "Error AVG per candle vs ATR ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3/mae_atr_fold_allfull.pdf",
        page=4,
    ),
    FigureSpec(
        "d1_arima_residual",
        "Diagnostik residual ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3/arima_residual_diagnostics_tvt_v02_last3.pdf",
    ),
]


def convert(spec: FigureSpec) -> Path:
    pdf = PDF_ROOT / spec.pdf_rel
    if not pdf.exists():
        raise FileNotFoundError(pdf)
    OUT.mkdir(parents=True, exist_ok=True)
    prefix = OUT / spec.key
    png = OUT / f"{spec.key}.png"
    cmd = [
        "pdftoppm",
        "-png",
        "-r",
        "180",
        "-f",
        str(spec.page),
        "-l",
        str(spec.page),
        "-singlefile",
        str(pdf),
        str(prefix),
    ]
    subprocess.run(cmd, check=True)
    if not png.exists():
        raise RuntimeError(f"expected output not found: {png}")
    return png


def main() -> int:
    manifest_rows = ["key,title,page,pdf,png"]
    for spec in FIGURES:
        png = convert(spec)
        manifest_rows.append(
            f"{spec.key},{spec.title},{spec.page},{spec.pdf_rel},{png.relative_to(WORK)}"
        )
        print(f"{spec.key}: {png.relative_to(ROOT)}")
    (OUT / "figure_manifest.csv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
