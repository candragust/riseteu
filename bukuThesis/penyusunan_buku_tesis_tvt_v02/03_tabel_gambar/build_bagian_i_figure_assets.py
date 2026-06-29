#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


@dataclass(frozen=True)
class OhlcCsvSpec:
    key: str
    title: str
    csv_dir_rel: str
    folds: tuple[int, ...] = (19, 20, 21)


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
        page=2,
    ),
    FigureSpec(
        "h4_bilstm_ohlc",
        "Actual vs predicted OHLC FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3/ohlc_dot_h4_tvt_v02_bilstm_last3_all.pdf",
        page=2,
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
        page=2,
    ),
    FigureSpec(
        "d1_bilstm_ohlc",
        "Actual vs predicted OHLC FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3/ohlc_dot_d1_tvt_v02_bilstm_last3_all.pdf",
        page=2,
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

OHLC_CSV_FIGURES = [
    OhlcCsvSpec(
        "h4_lstm_ohlc",
        "Aktual vs prediksi OHLC FLF-LSTM H4",
        "FLF_LSTM/results/tvt_v02/h4_evaluation_last3",
    ),
    OhlcCsvSpec(
        "h4_bilstm_ohlc",
        "Aktual vs prediksi OHLC FLF-BiLSTM H4",
        "FLF_BILSTM/results/tvt_v02/h4_evaluation_last3",
    ),
    OhlcCsvSpec(
        "h4_arima_ohlc_actual_pred",
        "Aktual vs prediksi OHLC ARIMA H4",
        "Arima/result/tvt_v02/h4_evaluation_last3",
    ),
    OhlcCsvSpec(
        "d1_lstm_ohlc",
        "Aktual vs prediksi OHLC FLF-LSTM D1",
        "FLF_LSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3",
    ),
    OhlcCsvSpec(
        "d1_bilstm_ohlc",
        "Aktual vs prediksi OHLC FLF-BiLSTM D1",
        "FLF_BILSTM/results/tvt_v02/d1_ohlc/d1_evaluation_last3",
    ),
    OhlcCsvSpec(
        "d1_arima_ohlc_actual_pred",
        "Aktual vs prediksi OHLC ARIMA D1",
        "Arima/result/tvt_v02/d1_evaluation_last3",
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


def read_ohlc_predictions(spec: OhlcCsvSpec) -> tuple[dict[str, dict[str, list[float]]], list[int]]:
    components = ("open", "high", "low", "close")
    data = {name: {"true": [], "pred": []} for name in components}
    fold_boundaries: list[int] = []
    row_count = 0
    csv_dir = ROOT / spec.csv_dir_rel

    for index, fold in enumerate(spec.folds):
        csv_path = csv_dir / f"fold{fold}_preds.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                for name in components:
                    data[name]["true"].append(float(row[f"true_{name}"]))
                    data[name]["pred"].append(float(row[f"pred_{name}"]))
                row_count += 1

        if index < len(spec.folds) - 1:
            fold_boundaries.append(row_count)

    return data, fold_boundaries


def generate_ohlc_csv_figure(spec: OhlcCsvSpec) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    data, fold_boundaries = read_ohlc_predictions(spec)
    components = [
        ("open", "Open"),
        ("high", "High"),
        ("low", "Low"),
        ("close", "Close"),
    ]
    count = len(data["open"]["true"])
    x_values = list(range(count))
    marker_size = 9 if count > 120 else 18

    fig, axes = plt.subplots(
        nrows=4,
        ncols=1,
        sharex=True,
        figsize=(12.0, 8.2),
        dpi=220,
    )

    actual_handle = pred_handle = None
    for ax, (name, label) in zip(axes, components):
        actual_handle = ax.plot(
            x_values,
            data[name]["true"],
            color="#d62728",
            linewidth=1.25,
            label="Aktual",
            zorder=2,
        )[0]
        pred_handle = ax.scatter(
            x_values,
            data[name]["pred"],
            color="#1f77b4",
            s=marker_size,
            alpha=0.9,
            edgecolors="none",
            label="Prediksi",
            zorder=3,
        )
        for boundary in fold_boundaries:
            ax.axvline(
                boundary - 0.5,
                color="#8fa3b8",
                linestyle="--",
                linewidth=0.8,
                alpha=0.7,
                zorder=1,
            )
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold", pad=5)
        ax.grid(True, color="#d9dee7", linewidth=0.6, alpha=0.65)
        ax.tick_params(axis="both", labelsize=8)
        ax.margins(x=0.01)

    axes[-1].set_xlabel("Indeks candle uji gabungan", fontsize=9)
    fig.text(0.012, 0.50, "Harga", va="center", rotation="vertical", fontsize=9)
    fig.legend(
        [actual_handle, pred_handle],
        ["Aktual", "Prediksi"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=2.8,
        columnspacing=2.0,
    )
    fig.subplots_adjust(left=0.065, right=0.992, top=0.94, bottom=0.075, hspace=0.38)

    png = OUT / f"{spec.key}.png"
    fig.savefig(png, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    return png


def main() -> int:
    manifest_rows = ["key,title,page,pdf,png"]
    for spec in FIGURES:
        png = convert(spec)
        png_rel = png.relative_to(WORK).as_posix()
        manifest_rows.append(
            f"{spec.key},{spec.title},{spec.page},{spec.pdf_rel},{png_rel}"
        )
        print(f"{spec.key}: {png.relative_to(ROOT)}")

    for spec in OHLC_CSV_FIGURES:
        png = generate_ohlc_csv_figure(spec)
        png_rel = png.relative_to(WORK).as_posix()
        manifest_rows.append(
            f"{spec.key},{spec.title},csv,{spec.csv_dir_rel},{png_rel}"
        )
        print(f"{spec.key}: {png.relative_to(ROOT)}")

    (OUT / "figure_manifest.csv").write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
