#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "bahan" / "progress_bab-implementasi_dan_hasil_pembahasan_updated.docx"
DEFAULT_OUTPUT = ROOT / "Progres_bab_implementasi_hasil.docx"


def normalize(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\t", " ").split())


def find_first(doc: Document, target: str) -> Paragraph:
    needle = normalize(target)
    for p in doc.paragraphs:
        if normalize(p.text) == needle:
            return p
    raise ValueError(f"Tidak menemukan paragraf: {target}")


def find_contains(doc: Document, snippet: str) -> Paragraph:
    needle = normalize(snippet)
    for p in doc.paragraphs:
        if needle in normalize(p.text):
            return p
    raise ValueError(f"Tidak menemukan potongan paragraf: {snippet}")


def insert_paragraph_before(paragraph: Paragraph, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addprevious(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def set_text_style(paragraph: Paragraph, text: str, style: str) -> None:
    paragraph.text = text
    paragraph.style = style
    paragraph.alignment = None


def replace_paragraph_text(paragraph: Paragraph, text: str, style: str | None = None) -> None:
    paragraph.text = text
    if style:
        paragraph.style = style


def normalize_body_styles(doc: Document) -> None:
    for p in doc.paragraphs:
        if p.style.name == "Normal (Web)":
            p.style = "Normal"


def set_run_font(run, font_name: str, size_pt: float | None = None) -> None:
    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set(qn(f"w:{attr}"), font_name)
    for attr in ("asciiTheme", "hAnsiTheme", "cstheme", "eastAsiaTheme"):
        key = qn(f"w:{attr}")
        if key in rfonts.attrib:
            del rfonts.attrib[key]
    if size_pt is not None:
        run.font.size = Pt(size_pt)


def set_style_font(style, font_name: str, size_pt: float, *, bold: bool | None = None) -> None:
    style.font.name = font_name
    style._element.rPr.rFonts.set(qn("w:ascii"), font_name)
    style._element.rPr.rFonts.set(qn("w:hAnsi"), font_name)
    style._element.rPr.rFonts.set(qn("w:cs"), font_name)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    for attr in ("asciiTheme", "hAnsiTheme", "cstheme", "eastAsiaTheme"):
        key = qn(f"w:{attr}")
        if key in style._element.rPr.rFonts.attrib:
            del style._element.rPr.rFonts.attrib[key]
    style.font.size = Pt(size_pt)
    if bold is not None:
        style.font.bold = bold


def standardize_fonts(doc: Document, font_name: str = "Times New Roman") -> None:
    style_specs = {
        "Normal": (12, None),
        "Heading 1": (14, True),
        "Heading 2": (13, True),
        "Heading 3": (12, True),
        "Heading 1 Char": (14, True),
        "Heading 2 Char": (13, True),
        "Heading 3 Char": (12, True),
        "List Number": (12, None),
        "List Paragraph": (12, None),
        "Caption": (12, None),
        "Title": (14, True),
        "Subtitle": (12, None),
    }
    for style_name, (size_pt, bold) in style_specs.items():
        if style_name in doc.styles:
            set_style_font(doc.styles[style_name], font_name, size_pt, bold=bold)

    def paragraph_font_size(paragraph: Paragraph) -> float:
        if paragraph.style.name == "Heading 1":
            return 14
        if paragraph.style.name == "Heading 2":
            return 13
        return 12

    for para in doc.paragraphs:
        size_pt = paragraph_font_size(para)
        for run in para.runs:
            set_run_font(run, font_name, size_pt)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    size_pt = 10
                    for run in para.runs:
                        set_run_font(run, font_name, size_pt)


def insert_numbered_points_before(anchor: Paragraph, items: list[str]) -> None:
    for item in items:
        p = insert_paragraph_before(anchor, item, "List Number")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def insert_df_table_before(doc: Document, anchor: Paragraph, df: pd.DataFrame, title: str) -> None:
    title_para = insert_paragraph_before(anchor, title, "Normal")
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if title_para.runs:
        title_para.runs[0].bold = True

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    anchor._p.addprevious(table._tbl)

    header_cells = table.rows[0].cells
    for idx, column in enumerate(df.columns):
        header_cells[idx].text = str(column)
        header_cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for para in header_cells[idx].paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.bold = True

    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cells[idx].paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def load_comparison_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = pd.read_html(str(ROOT.parent / "comparison" / "comparison_models_wf72_test1_last5.html"))
    summary_raw = tables[0].copy()
    fold_raw = tables[1].copy()

    summary_df = pd.DataFrame(
        {
            "Model": summary_raw["model"],
            "Mean MAE Avg\n(pips)": summary_raw["mean_mae_avg_pips"].map(lambda x: f"{x:.4f}"),
            "Mean Corr2\nAvg HLC": summary_raw["mean_corr2_avg_hlc"].map(lambda x: f"{x:.4f}"),
            "Mean DA Body\n(%)": summary_raw["mean_da_body_pct"].map(lambda x: f"{x:.2f}"),
            "Best Fold": summary_raw["best_fold"].astype(int).astype(str),
            "Best Fold MAE\n(pips)": summary_raw["best_fold_mae_avg_pips"].map(lambda x: f"{x:.4f}"),
        }
    )

    fold_df = pd.DataFrame(
        {
            "Fold": fold_raw["fold"].astype(int).astype(str),
            "ARIMA MAE Avg\n(pips)": fold_raw["arima_mae_avg_pips"].map(lambda x: f"{x:.4f}"),
            "FLF-LSTM MAE Avg\n(pips)": fold_raw["lstm_mae_avg_pips"].map(lambda x: f"{x:.4f}"),
            "FLF-BiLSTM MAE Avg\n(pips)": fold_raw["bilstm_mae_avg_pips"].map(lambda x: f"{x:.4f}"),
            "Pemenang Fold": fold_raw["winner"],
            "Margin ke Runner-up\n(pips)": fold_raw["margin_to_runner_up_pips"].map(lambda x: f"{x:.4f}"),
        }
    )
    return summary_df, fold_df


def load_component_frame(comparison_tables: list[pd.DataFrame]) -> pd.DataFrame:
    arima_df, lstm_df, bilstm_df = comparison_tables[2], comparison_tables[3], comparison_tables[4]

    def metric_mean(df: pd.DataFrame, col: str) -> float:
        return float(df[col].mean())

    rows = []
    for part in ["open", "high", "low", "close"]:
        mae_map = {
            "ARIMA": metric_mean(arima_df, f"mae_{part}_pips"),
            "FLF-LSTM": metric_mean(lstm_df, f"mae_{part}_pips"),
            "FLF-BiLSTM": metric_mean(bilstm_df, f"mae_{part}_pips"),
        }
        rows.append(
            {
                "Komponen": part.capitalize(),
                "ARIMA MAE\n(pips)": f"{mae_map['ARIMA']:.4f}",
                "FLF-LSTM MAE\n(pips)": f"{mae_map['FLF-LSTM']:.4f}",
                "FLF-BiLSTM MAE\n(pips)": f"{mae_map['FLF-BiLSTM']:.4f}",
                "Model Terbaik": min(mae_map, key=mae_map.get),
            }
        )
    return pd.DataFrame(rows)


def compute_inferential_checks(fold_raw: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    from scipy.stats import binomtest, wilcoxon

    def compare(first: pd.Series, second: pd.Series) -> dict[str, float | int]:
        diff = second - first
        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())
        ties = int((diff == 0).sum())

        result: dict[str, float | int] = {
            "mean_diff": float(diff.mean()),
            "median_diff": float(diff.median()),
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
        if wins + losses > 0:
            result["sign_p"] = float(binomtest(wins, wins + losses, 0.5, alternative="greater").pvalue)
        if ties < len(diff):
            result["wilcoxon_p"] = float(wilcoxon(diff).pvalue)
        return result

    return {
        "lstm_vs_arima": compare(fold_raw["lstm_mae_avg_pips"], fold_raw["arima_mae_avg_pips"]),
        "bilstm_vs_arima": compare(fold_raw["bilstm_mae_avg_pips"], fold_raw["arima_mae_avg_pips"]),
        "lstm_vs_bilstm": compare(fold_raw["lstm_mae_avg_pips"], fold_raw["bilstm_mae_avg_pips"]),
    }


def load_arima_residual_diagnostics() -> dict[str, dict] | None:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    preds_dir = ROOT.parent / "Arima" / "result" / "arima_wf72_test1_last5"
    pred_files = sorted(preds_dir.glob("fold*_preds.csv"))
    summary_files = sorted(preds_dir.glob("fold*_summary.json"))
    if not pred_files or not summary_files:
        return None

    components = ["open", "high", "low", "close"]
    combined_residuals: dict[str, list[float]] = {component: [] for component in components}
    for pred_file in pred_files:
        df = pd.read_csv(pred_file)
        for component in components:
            residual = df[f"true_{component}"] - df[f"pred_{component}"]
            combined_residuals[component].extend(residual.tolist())

    component_stats: dict[str, dict[str, float]] = {}
    for component, values in combined_residuals.items():
        series = pd.Series(values)
        ljung = acorr_ljungbox(series, lags=[10, 20], return_df=True)
        component_stats[component] = {
            "bias_pips": float(series.mean() * 10000),
            "std_pips": float(series.std(ddof=1) * 10000),
            "lag1_acf": float(series.autocorr(lag=1)),
            "lb_p10": float(ljung.loc[10, "lb_pvalue"]),
            "lb_p20": float(ljung.loc[20, "lb_pvalue"]),
        }

    order_counts: dict[str, dict[tuple[int, int, int], int]] = {component: {} for component in components}
    for summary_file in summary_files:
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        for component, target_meta in data["targets"].items():
            order = tuple(target_meta["selected_order"])
            order_counts[component][order] = order_counts[component].get(order, 0) + 1

    return {
        "component_stats": component_stats,
        "order_counts": order_counts,
    }


def load_nn_plateau_summary(base_dir: Path) -> dict[str, float]:
    folds = [17, 18, 19, 20, 21]
    rows: list[dict[str, float]] = []

    def plateau_epoch(series: pd.Series) -> float | None:
        series = series.reset_index(drop=True)
        diff = series.diff().dropna().reset_index(drop=True)
        early_mean = max(float(diff.head(5).abs().mean()), 1e-12)
        n = len(series)
        for start in range(max(5, int(0.4 * n)), len(series) - 5):
            window = float(series.iloc[start : start + 5].diff().dropna().abs().mean())
            if window <= 0.15 * early_mean:
                return float(start + 1)
        return None

    for fold in folds:
        hist = pd.read_csv(base_dir / f"fold{fold:02d}_history.csv")
        loss = hist["loss"].reset_index(drop=True)
        val = hist["val_loss"].reset_index(drop=True)
        dloss = loss.diff().dropna().reset_index(drop=True)
        rows.append(
            {
                "epochs_run": float(len(hist)),
                "val_min_epoch": float(int(val.idxmin()) + 1),
                "loss_plateau_epoch": plateau_epoch(loss),
                "val_plateau_epoch": plateau_epoch(val),
                "early5_abs_mean_dloss": float(dloss.head(5).abs().mean()),
                "last5_abs_mean_dloss": float(dloss.tail(5).abs().mean()),
            }
        )

    df = pd.DataFrame(rows)
    return {
        "mean_epochs_run": float(df["epochs_run"].mean()),
        "mean_val_min_epoch": float(df["val_min_epoch"].mean()),
        "mean_loss_plateau_epoch": float(df["loss_plateau_epoch"].dropna().mean()),
        "mean_val_plateau_epoch": float(df["val_plateau_epoch"].dropna().mean()),
        "mean_early5_abs_mean_dloss": float(df["early5_abs_mean_dloss"].mean()),
        "mean_last5_abs_mean_dloss": float(df["last5_abs_mean_dloss"].mean()),
    }


def load_tuning_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    bilstm_rows = [
        {"Stage": "1", "Fokus": "Window sweep", "Best MAE Avg (pips)": 9.3712},
        {"Stage": "2", "Fokus": "Units sweep", "Best MAE Avg (pips)": 9.3378},
        {"Stage": "3", "Fokus": "Activation + learning rate", "Best MAE Avg (pips)": 9.2032},
        {"Stage": "4", "Fokus": "Lambda + sigma", "Best MAE Avg (pips)": 9.0975},
        {"Stage": "5", "Fokus": "Batch size", "Best MAE Avg (pips)": 9.0889},
        {"Stage": "6", "Fokus": "Epoch sweep", "Best MAE Avg (pips)": 9.1196},
    ]
    lstm_rows = [
        {"Stage": "1", "Fokus": "Window sweep", "Best MAE Avg (pips)": 9.1917},
        {"Stage": "2", "Fokus": "Units sweep", "Best MAE Avg (pips)": 9.1917},
        {"Stage": "3", "Fokus": "Learning rate sweep", "Best MAE Avg (pips)": 9.0669},
        {"Stage": "4", "Fokus": "Lambda + sigma", "Best MAE Avg (pips)": 9.0514},
        {"Stage": "5", "Fokus": "Batch size", "Best MAE Avg (pips)": 9.0514},
        {"Stage": "6", "Fokus": "Epoch sweep", "Best MAE Avg (pips)": 8.9525},
    ]

    def with_delta(rows: list[dict[str, float | str]]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        prev = df["Best MAE Avg (pips)"].shift(1)
        delta = (prev - df["Best MAE Avg (pips)"]).fillna(0.0)
        df["Delta vs stage sebelumnya\n(pips)"] = delta.map(lambda x: f"{x:.4f}")
        df["Best MAE Avg\n(pips)"] = df["Best MAE Avg (pips)"].map(lambda x: f"{x:.4f}")
        return df[["Stage", "Fokus", "Best MAE Avg\n(pips)", "Delta vs stage sebelumnya\n(pips)"]]

    bilstm_df = with_delta(bilstm_rows)
    lstm_df = with_delta(lstm_rows)
    config_df = pd.DataFrame(
        [
            {
                "Model": "FLF-BiLSTM",
                "Window": "12",
                "Units": "256",
                "Activation": "relu",
                "LR": "0.0007",
                "Lambda": "0.8",
                "Sigma": "0.15",
                "Batch": "128",
                "Epochs": "50",
                "Best MAE\n(pips)": "9.0889",
            },
            {
                "Model": "FLF-LSTM",
                "Window": "12",
                "Units": "256",
                "Activation": "relu",
                "LR": "0.0009",
                "Lambda": "0.8",
                "Sigma": "0.1",
                "Batch": "128",
                "Epochs": "60",
                "Best MAE\n(pips)": "8.9525",
            },
        ]
    )

    bilstm_start = float(bilstm_rows[0]["Best MAE Avg (pips)"])
    bilstm_best = min(float(row["Best MAE Avg (pips)"]) for row in bilstm_rows)
    lstm_start = float(lstm_rows[0]["Best MAE Avg (pips)"])
    lstm_best = min(float(row["Best MAE Avg (pips)"]) for row in lstm_rows)
    summary = {
        "bilstm_start": bilstm_start,
        "bilstm_best": bilstm_best,
        "bilstm_gain": bilstm_start - bilstm_best,
        "bilstm_gain_pct": ((bilstm_start - bilstm_best) / bilstm_start) * 100,
        "lstm_start": lstm_start,
        "lstm_best": lstm_best,
        "lstm_gain": lstm_start - lstm_best,
        "lstm_gain_pct": ((lstm_start - lstm_best) / lstm_start) * 100,
    }
    return bilstm_df, lstm_df, config_df, summary


def insert_image_block_before(
    anchor: Paragraph,
    image_path: Path,
    caption: str,
    *,
    width_inches: float = 6.0,
) -> None:
    picture_para = insert_paragraph_before(anchor, style="Normal")
    picture_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = picture_para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))

    caption_para = insert_paragraph_before(anchor, caption, "Normal")
    caption_para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def count_direction_collapse(folder: Path, folds: list[int]) -> tuple[int, int]:
    total = 0
    collapsed = 0
    for fold in folds:
        path = folder / f"fold{fold}_preds.csv"
        if not path.exists():
            continue
        total += 1
        df = pd.read_csv(path)
        bull = int((df["pred_close"] > df["pred_open"]).sum())
        bear = int((df["pred_close"] < df["pred_open"]).sum())
        if bull == len(df) or bear == len(df):
            collapsed += 1
    return collapsed, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Siapkan format bab implementasi/hasil dalam DOCX terpisah.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    doc = Document(args.input)
    normalize_body_styles(doc)

    chapter_heading = find_first(doc, "I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN")
    env_heading = find_first(doc, "1. Spesifikasi / Lingkungan Penelitian")
    arima_heading = find_first(doc, "2. Implementasi Modul 1")
    flf_heading = find_first(doc, "3. Implementasi Modul 2")
    old_tuning_heading = find_first(doc, "3.1 Optimasi Hyperparameter Model FLF")
    analysis_block_heading = find_first(doc, "4. Pengujian dan Analisis")
    analysis_heading = find_first(doc, "4.1 Analisis Konvergensi, Overfitting, dan Diagnostik Residual Model")
    discussion_heading = find_first(doc, "5. Pembahasan Hasil")
    set_text_style(chapter_heading, "I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN", "Heading 1")
    set_text_style(env_heading, "1. Spesifikasi / Lingkungan Penelitian", "Heading 2")
    set_text_style(arima_heading, "3.1 Implementasi Baseline ARIMA", "Heading 3")
    set_text_style(flf_heading, "3.2 Implementasi Model FLF-LSTM dan FLF-BiLSTM", "Heading 3")
    set_text_style(old_tuning_heading, "3.3 Kesiapan Artefak dan Reproducibility Pipeline", "Heading 3")
    set_text_style(analysis_block_heading, "4. Pengujian dan Analisis", "Heading 2")
    set_text_style(analysis_heading, "4.1 Analisis Konvergensi, Overfitting, dan Diagnostik Residual Model", "Heading 3")
    set_text_style(discussion_heading, "5. Pembahasan Hasil", "Heading 2")
    try:
        catatan_heading = find_first(doc, "Catatan Pemakaian")
        set_text_style(catatan_heading, "Catatan Pemakaian", "Heading 3")
    except ValueError:
        pass

    replace_paragraph_text(
        find_contains(doc, "Implementasi penelitian dilakukan pada lingkungan komputasi berbasis Python"),
        "Implementasi penelitian dilakukan pada lingkungan komputasi berbasis Python dengan fokus pada prediksi satu langkah ke depan (1-step ahead) untuk nilai Open, High, Low, dan Close (OHLC) pasangan mata uang EURUSD timeframe 4 jam. Pada tahap ini, eksperimen utama masih menggunakan baseline OHLC-only, sehingga masukan model dibatasi pada informasi candlestick historis tanpa penambahan feature engineering RSI, MACD, dan ATR. Pembatasan tersebut dilakukan agar kemampuan dasar masing-masing model dapat diamati terlebih dahulu sebelum tahap pengayaan fitur dilakukan. Dengan demikian, hasil pada bab ini harus dibaca sebagai hasil implementasi komparatif utama pada timeframe 4H, sedangkan pengolahan timeframe 1D masih diposisikan sebagai tahap lanjutan yang akan dimulai terlebih dahulu dengan baseline OHLC-only yang sama.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Seluruh model diuji dengan pendekatan temporal agar urutan waktu tetap terjaga."),
        "Seluruh model diuji dengan pendekatan temporal agar urutan waktu tetap terjaga. Untuk pembahasan hasil utama pada bagian ini, skenario yang dipakai adalah walk-forward fixed 72 bulan data latih dan 1 bulan data uji pada lima fold terakhir, yaitu fold 17 sampai fold 21. Pemilihan skenario ini dimaksudkan agar perbandingan antar model dilakukan pada horizon historis dan horizon pengujian yang sama. Protokol yang sama juga dipertahankan sebagai acuan metodologis ketika tahap lanjutan pengolahan timeframe 1D dengan baseline OHLC-only dijalankan nanti.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Modul pertama yang diimplementasikan adalah baseline statistik ARIMA"),
        "Pada implementasi akhir penelitian ini, ARIMA diposisikan sebagai baseline statistik yang sengaja dipertahankan sederhana namun tetap fair untuk komparasi dengan model deep learning. Karena ARIMA bersifat univariat, prediksi OHLC dibangun melalui empat model terpisah untuk komponen Open, High, Low, dan Close. Pendekatan ini memang berbeda secara struktural dari model FLF yang multivariat, tetapi justru penting sebagai pembanding untuk menilai sejauh mana dinamika linear masing-masing seri harga masih mampu menjelaskan candle berikutnya.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Pada baseline ini, pemilihan orde ARIMA tidak ditetapkan secara tetap"),
        "Seleksi orde ARIMA tidak ditetapkan secara apriori, tetapi dioptimasi pada data latih tiap fold melalui pencarian grid terbatas berbasis AIC dengan ruang kandidat p = {0,1,2}, d = {0,1}, dan q = {0,1,2}. Prosedur ini penting untuk menjaga fairness evaluasi, karena struktur model dipilih hanya dari segmen data latih, sementara data uji 1 bulan tetap diperlakukan sebagai observasi yang belum terlihat pada saat seleksi spesifikasi.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Hasil implementasi menunjukkan bahwa orde terbaik yang terpilih cukup stabil"),
        "Hasil implementasi menunjukkan bahwa orde terbaik yang terpilih relatif stabil di berbagai fold, yaitu ARIMA(1,0,0) untuk seri Open dan Close, serta ARIMA(2,1,2) untuk seri High dan Low. Stabilitas ini menandakan bahwa baseline yang dipakai bukan baseline arbitrer, melainkan baseline yang memiliki spesifikasi cukup konsisten terhadap struktur data yang diuji. Pada lima fold terakhir skema 72 bulan/1 bulan, ARIMA menghasilkan rata-rata MAE(pips) = 15.3941, dengan performa terbaik pada fold 21 sebesar 12.4482 pips. Nilai tersebut kemudian berfungsi sebagai acuan minimum untuk menilai apakah model berbasis Forex Loss Function benar-benar memberi peningkatan kinerja yang substantif, sekaligus sebagai pembanding interpretatif terutama pada komponen Close yang masih kompetitif.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Modul kedua adalah implementasi model deep learning berbasis Forex Loss Function"),
        "Setelah konfigurasi final diperoleh melalui tahap tuning, implementasi model utama diarahkan pada dua arsitektur recurrent berbasis Forex Loss Function, yaitu FLF-LSTM dan FLF-BiLSTM. Kedua model dirancang untuk memprediksi empat komponen OHLC secara simultan dari urutan candle historis, sehingga mampu memanfaatkan dependensi antarkomponen harga yang tidak dapat ditangkap secara langsung oleh baseline ARIMA yang univariat.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Pada jalur FLF-LSTM, konfigurasi terbaik yang digunakan dalam evaluasi walk-forward 72 bulan/1 bulan"),
        "Konfigurasi final kedua model menunjukkan pola yang menarik. FLF-LSTM dan FLF-BiLSTM sama-sama berangkat dari window 12 dan units 256, tetapi berbeda pada learning rate, sigma, dan jumlah epoch. FLF-LSTM dijalankan dengan learning rate 0.0009, sigma 0.1, dan epochs 60, sedangkan FLF-BiLSTM menggunakan learning rate 0.0007, sigma 0.15, dan epochs 50. Perbedaan ini mencerminkan bahwa dua arsitektur tersebut mencapai titik kerja terbaik melalui dinamika optimisasi yang tidak sepenuhnya sama. Dari sisi kapasitas model, FLF-LSTM memiliki 268,292 parameter, sedangkan FLF-BiLSTM memiliki 536,580 parameter, sehingga BiLSTM membawa representasi yang lebih kaya tetapi juga kompleksitas yang lebih tinggi.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Dari sisi implementasi, FLF-BiLSTM sudah memiliki pipeline eksperimen yang paling matang"),
        "Dari sisi engineering eksperimen, kedua jalur FLF telah mencapai tingkat kesiapan yang memadai untuk dijadikan model utama penelitian. FLF-BiLSTM memiliki pipeline yang paling lengkap sejak tahap persiapan data, pembentukan sekuens, training, tuning, evaluasi walk-forward, hingga pelaporan visual. Jalur FLF-LSTM sedikit lebih ringkas, tetapi sudah cukup stabil untuk berfungsi sebagai pembanding arsitektural yang setara pada protokol 72 bulan/1 bulan. Dengan demikian, subbagian ini menempatkan FLF-LSTM dan FLF-BiLSTM bukan sebagai eksperimen pendahuluan, melainkan sebagai dua model utama yang memang siap diuji secara komparatif terhadap baseline ARIMA.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Implementasi tuning hyperparameter dilakukan melalui runner pipeline terpisah"),
        "Setelah konfigurasi final ditetapkan melalui tahap tuning, eksekusi eksperimen dilakukan melalui runner yang berbeda tetapi saling terhubung secara metodologis, yaitu FLF_BILSTM/eurusd_pipeline_runner.py dan FLF_BILSTM/rolling_fixed_runner.py untuk FLF-BiLSTM, FLF_LSTM/eurusd_lstm_pipeline_runner.py untuk FLF-LSTM, serta arima_rolling_runner.py untuk baseline statistik. Pemisahan ini penting karena membuat setiap jalur eksperimen tetap dapat direproduksi dan diaudit secara mandiri, sambil tetap menjaga keterkaitan yang jelas antara tahap optimasi, pelatihan, dan evaluasi akhir.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Pada FLF-BiLSTM, stage tuning meliputi window sweep"),
        "Karena konfigurasi final masing-masing model telah diringkas pada Tabel C, subbagian ini tidak lagi mengulang daftar hyperparameter satu per satu, melainkan menegaskan bahwa konfigurasi tersebut benar-benar diturunkan ke eksperimen walk-forward utama tanpa perubahan ad hoc. Dengan demikian, seluruh hasil komparatif pada bagian pengujian dapat ditelusuri kembali ke konfigurasi yang memiliki jejak tuning, artefak runner, dan histori pelatihan yang konsisten.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Hasil tersebut menunjukkan bahwa kontribusi tuning tidak hanya berasal"),
        "Kesiapan artefak pada tahap ini penting secara akademik karena menunjukkan bahwa eksperimen akhir sudah memiliki rantai bukti yang utuh: data bersih, runner training, ringkasan tuning, histori loss per fold, prediksi out-of-sample, dan laporan komparatif. Oleh karena itu, bagian pengujian dan analisis setelah subbagian ini dapat dibaca sebagai evaluasi terhadap pipeline yang sudah matang dan reproducible, bukan eksperimen awal yang masih bersifat eksplorasi kasar.",
        "Normal",
    )

    comparison_tables = pd.read_html(str(ROOT.parent / "comparison" / "comparison_models_wf72_test1_last5.html"))
    summary_frame, fold_frame = load_comparison_frames()
    component_frame = load_component_frame(comparison_tables)
    bilstm_tuning_frame, lstm_tuning_frame, tuning_config_frame, tuning_summary = load_tuning_frames()
    inferential_checks = compute_inferential_checks(comparison_tables[1])
    arima_diag_summary = load_arima_residual_diagnostics()
    lstm_plateau = load_nn_plateau_summary(ROOT.parent / "FLF_LSTM" / "results" / "wf72_test1_lstm_last5")
    bilstm_plateau = load_nn_plateau_summary(ROOT.parent / "FLF_BILSTM" / "results" / "rolling_train72_test1_last5")
    summary_raw = comparison_tables[0]
    fold_raw = comparison_tables[1]
    arima_component_raw = comparison_tables[2]
    lstm_component_raw = comparison_tables[3]
    bilstm_component_raw = comparison_tables[4]
    arima_mae = float(summary_raw.loc[summary_raw["model"] == "ARIMA", "mean_mae_avg_pips"].iloc[0])
    lstm_mae = float(summary_raw.loc[summary_raw["model"] == "FLF-LSTM", "mean_mae_avg_pips"].iloc[0])
    bilstm_mae = float(summary_raw.loc[summary_raw["model"] == "FLF-BiLSTM", "mean_mae_avg_pips"].iloc[0])
    lstm_gain_vs_arima = arima_mae - lstm_mae
    bilstm_gain_vs_arima = arima_mae - bilstm_mae
    lstm_gain_pct = (lstm_gain_vs_arima / arima_mae) * 100
    bilstm_gain_pct = (bilstm_gain_vs_arima / arima_mae) * 100
    lstm_vs_bilstm_gap = bilstm_mae - lstm_mae
    lstm_vs_bilstm_pct = (lstm_vs_bilstm_gap / bilstm_mae) * 100
    lstm_wins = int((fold_raw["winner"] == "FLF-LSTM").sum())
    bilstm_wins = int((fold_raw["winner"] == "FLF-BiLSTM").sum())
    bilstm_da = float(summary_raw.loc[summary_raw["model"] == "FLF-BiLSTM", "mean_da_body_pct"].iloc[0])
    lstm_da = float(summary_raw.loc[summary_raw["model"] == "FLF-LSTM", "mean_da_body_pct"].iloc[0])
    open_arima_mae = float(arima_component_raw["mae_open_pips"].mean())
    open_lstm_mae = float(lstm_component_raw["mae_open_pips"].mean())
    open_bilstm_mae = float(bilstm_component_raw["mae_open_pips"].mean())
    close_arima_mae = float(arima_component_raw["mae_close_pips"].mean())
    close_lstm_mae = float(lstm_component_raw["mae_close_pips"].mean())
    close_bilstm_mae = float(bilstm_component_raw["mae_close_pips"].mean())
    close_arima_corr = float(arima_component_raw["corr2_close"].mean())
    close_lstm_corr = float(lstm_component_raw["corr2_close"].mean())
    close_bilstm_corr = float(bilstm_component_raw["corr2_close"].mean())
    lstm_fold21_preds = pd.read_csv(ROOT.parent / "FLF_LSTM" / "results" / "wf72_test1_lstm" / "fold21_preds.csv")
    lstm_fold21_atr = pd.read_csv(ROOT.parent / "FLF_LSTM" / "results" / "wf72_test1_lstm" / "fold21_clean_with_atr.csv").tail(len(lstm_fold21_preds)).reset_index(drop=True)
    pip_factor = 10000.0
    lstm_fold21_err = pd.DataFrame(
        {
            "open": (lstm_fold21_preds["pred_open"] - lstm_fold21_preds["true_open"]).abs() * pip_factor,
            "high": (lstm_fold21_preds["pred_high"] - lstm_fold21_preds["true_high"]).abs() * pip_factor,
            "low": (lstm_fold21_preds["pred_low"] - lstm_fold21_preds["true_low"]).abs() * pip_factor,
            "close": (lstm_fold21_preds["pred_close"] - lstm_fold21_preds["true_close"]).abs() * pip_factor,
        }
    )
    lstm_fold21_err["avg"] = lstm_fold21_err.mean(axis=1)
    lstm_fold21_atr6 = lstm_fold21_atr["atr6"] * pip_factor
    lstm_fold21_atr12 = lstm_fold21_atr["atr12"] * pip_factor
    lstm_fold21_mae_avg = float(lstm_fold21_err["avg"].mean())
    lstm_fold21_atr6_mean = float(lstm_fold21_atr6.mean())
    lstm_fold21_atr12_mean = float(lstm_fold21_atr12.mean())
    lstm_fold21_mae_vs_atr6_pct = float((lstm_fold21_mae_avg / lstm_fold21_atr6_mean) * 100)
    lstm_fold21_mae_vs_atr12_pct = float((lstm_fold21_mae_avg / lstm_fold21_atr12_mean) * 100)
    lstm_fold21_avg_le_atr6_pct = float((lstm_fold21_err["avg"] <= lstm_fold21_atr6).mean() * 100)
    lstm_fold21_avg_le_atr12_pct = float((lstm_fold21_err["avg"] <= lstm_fold21_atr12).mean() * 100)
    bilstm_fold21_preds = pd.read_csv(ROOT.parent / "FLF_BILSTM" / "results" / "rolling_train72_test1_last5" / "fold21_preds.csv")
    bilstm_fold21_atr = pd.read_csv(ROOT.parent / "FLF_BILSTM" / "results" / "rolling_train72_test1" / "fold21_clean_with_atr.csv").tail(len(bilstm_fold21_preds)).reset_index(drop=True)
    bilstm_fold21_err = pd.DataFrame(
        {
            "open": (bilstm_fold21_preds["pred_open"] - bilstm_fold21_preds["true_open"]).abs() * pip_factor,
            "high": (bilstm_fold21_preds["pred_high"] - bilstm_fold21_preds["true_high"]).abs() * pip_factor,
            "low": (bilstm_fold21_preds["pred_low"] - bilstm_fold21_preds["true_low"]).abs() * pip_factor,
            "close": (bilstm_fold21_preds["pred_close"] - bilstm_fold21_preds["true_close"]).abs() * pip_factor,
        }
    )
    bilstm_fold21_err["avg"] = bilstm_fold21_err.mean(axis=1)
    bilstm_fold21_atr6 = bilstm_fold21_atr["atr6"] * pip_factor
    bilstm_fold21_atr12 = bilstm_fold21_atr["atr12"] * pip_factor
    bilstm_fold21_mae_avg = float(bilstm_fold21_err["avg"].mean())
    bilstm_fold21_atr6_mean = float(bilstm_fold21_atr6.mean())
    bilstm_fold21_atr12_mean = float(bilstm_fold21_atr12.mean())
    bilstm_fold21_mae_vs_atr6_pct = float((bilstm_fold21_mae_avg / bilstm_fold21_atr6_mean) * 100)
    bilstm_fold21_mae_vs_atr12_pct = float((bilstm_fold21_mae_avg / bilstm_fold21_atr12_mean) * 100)
    bilstm_fold21_avg_le_atr6_pct = float((bilstm_fold21_err["avg"] <= bilstm_fold21_atr6).mean() * 100)
    bilstm_fold21_avg_le_atr12_pct = float((bilstm_fold21_err["avg"] <= bilstm_fold21_atr12).mean() * 100)
    lstm_fold21_pred_bull = int((lstm_fold21_preds["pred_close"] > lstm_fold21_preds["pred_open"]).sum())
    lstm_fold21_pred_bear = int((lstm_fold21_preds["pred_close"] < lstm_fold21_preds["pred_open"]).sum())
    lstm_fold21_true_bull = int((lstm_fold21_preds["true_close"] > lstm_fold21_preds["true_open"]).sum())
    lstm_fold21_true_bear = int((lstm_fold21_preds["true_close"] < lstm_fold21_preds["true_open"]).sum())
    lstm_fold21_true_doji = int((lstm_fold21_preds["true_close"] == lstm_fold21_preds["true_open"]).sum())
    bilstm_fold21_pred_bull = int((bilstm_fold21_preds["pred_close"] > bilstm_fold21_preds["pred_open"]).sum())
    bilstm_fold21_pred_bear = int((bilstm_fold21_preds["pred_close"] < bilstm_fold21_preds["pred_open"]).sum())
    bilstm_fold21_true_bull = int((bilstm_fold21_preds["true_close"] > bilstm_fold21_preds["true_open"]).sum())
    bilstm_fold21_true_bear = int((bilstm_fold21_preds["true_close"] < bilstm_fold21_preds["true_open"]).sum())
    bilstm_fold21_true_doji = int((bilstm_fold21_preds["true_close"] == bilstm_fold21_preds["true_open"]).sum())
    fold21_actual_bull_pct = float((lstm_fold21_true_bull / len(lstm_fold21_preds)) * 100.0)
    lstm_collapsed_folds, lstm_total_folds = count_direction_collapse(
        ROOT.parent / "FLF_LSTM" / "results" / "wf72_test1_lstm_last5",
        [17, 18, 19, 20, 21],
    )
    bilstm_collapsed_folds, bilstm_total_folds = count_direction_collapse(
        ROOT.parent / "FLF_BILSTM" / "results" / "rolling_train72_test1_last5",
        [17, 18, 19, 20, 21],
    )
    set_text_style(analysis_heading, "4.2 Analisis Konvergensi, Overfitting, dan Diagnostik Residual Model", "Heading 3")

    tuning_heading = insert_paragraph_before(arima_heading, "2. Optimasi Hyperparameter Model FLF", "Heading 2")
    tuning_heading.alignment = None
    tuning_intro = insert_paragraph_before(
        arima_heading,
        "Sebelum implementasi akhir model dibahas, bagian ini terlebih dahulu memaparkan proses optimasi hyperparameter karena konfigurasi eksperimen final pada FLF-LSTM dan FLF-BiLSTM tidak dipilih secara arbitrer. Seluruh konfigurasi akhir diperoleh melalui prosedur tuning yang terstruktur, sehingga alur implementasi yang lebih wajar adalah lingkungan eksperimen, optimasi hyperparameter, implementasi model akhir, lalu pengujian komparatif.",
        "Normal",
    )
    tuning_intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    tuning_method_heading = insert_paragraph_before(arima_heading, "2.1 Rasionalitas dan Prosedur Tuning", "Heading 3")
    tuning_method_heading.alignment = None
    tuning_method_para1 = insert_paragraph_before(
        arima_heading,
        "Penelitian ini menggunakan prosedur optimasi hyperparameter berbasis grid search bertahap pada model deep learning dengan evaluasi temporal pada data time series. Pada setiap stage, hanya satu kelompok hyperparameter yang divariasikan, sedangkan konfigurasi terbaik dari stage sebelumnya dipertahankan sebagai baseline untuk stage berikutnya. Dengan rancangan ini, ruang pencarian tetap terkontrol, kontribusi setiap kelompok hyperparameter dapat diamati secara eksplisit, dan proses optimasi tetap aman terhadap kebocoran informasi temporal.",
        "Normal",
    )
    tuning_method_para1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    tuning_method_para2 = insert_paragraph_before(
        arima_heading,
        "Dari sudut metodologis, posisi tuning ini bukan sekadar pelengkap teknis, melainkan bagian inti dari implementasi model FLF. Hyperparameter seperti window, units, learning rate, lambda, sigma, batch size, dan epochs secara langsung memengaruhi kapasitas representasi jaringan, dinamika optimisasi, kekuatan regularisasi Forex Loss Function, dan stabilitas generalisasi model. Karena itu, pembahasan implementasi pada level tesis lebih tepat dimulai dari bagaimana konfigurasi akhir tersebut dipilih.",
        "Normal",
    )
    tuning_method_para2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    tuning_method_para3 = insert_paragraph_before(
        arima_heading,
        "Secara terminologis, apabila frasa stage-wise sequential grid search digunakan dalam naskah ini, frasa tersebut harus dibaca hanya sebagai label deskriptif untuk alur prosedur yang dipakai, bukan sebagai nama algoritma baku tunggal yang dapat diatribusikan kepada satu paper pencetus tertentu. Oleh karena itu, istilah formal yang dipertahankan pada penulisan tesis ini adalah prosedur optimasi hyperparameter berbasis grid search bertahap.",
        "Normal",
    )
    tuning_method_para3.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    bilstm_tuning_heading = insert_paragraph_before(arima_heading, "2.2 Hasil Tuning FLF-BiLSTM", "Heading 3")
    bilstm_tuning_heading.alignment = None
    bilstm_tuning_para = insert_paragraph_before(
        arima_heading,
        "Pada jalur FLF-BiLSTM, tuning dilakukan melalui temporal holdout 70:30 dengan enam stage, yaitu window sweep, units sweep, activation dan learning rate, lambda dan sigma, batch size, serta epoch sweep. Prosedur ini menghasilkan penurunan best MAE avg dari 9.3712 pips pada stage awal menjadi 9.0889 pips pada konfigurasi praktis terbaik, atau membaik 0.2823 pips setara sekitar 3.01%. Perbaikan terbesar muncul pada stage activation + learning rate serta stage lambda + sigma, sehingga dapat disimpulkan bahwa kualitas prediksi BiLSTM sangat dipengaruhi oleh dinamika optimisasi dan pengaturan bobot FLF, bukan hanya oleh kapasitas arsitektur.",
        "Normal",
    )
    bilstm_tuning_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    insert_df_table_before(
        doc,
        arima_heading,
        bilstm_tuning_frame,
        "Tabel A. Progres tuning hyperparameter FLF-BiLSTM per stage.",
    )
    lstm_tuning_heading = insert_paragraph_before(arima_heading, "2.3 Hasil Tuning FLF-LSTM", "Heading 3")
    lstm_tuning_heading.alignment = None
    lstm_tuning_para = insert_paragraph_before(
        arima_heading,
        "Pada jalur FLF-LSTM, tuning disusun lebih dekat ke skenario operasional utama, yaitu latest-fold temporal holdout 72 bulan data latih dan 1 bulan data uji. Stage yang dijalankan mencakup window, units, learning rate, lambda dan sigma, batch size, serta epoch sweep, dengan activation dikunci pada relu. Hasilnya, best MAE avg menurun dari 9.1917 pips menjadi 8.9525 pips, atau membaik 0.2392 pips setara sekitar 2.60%. Pada model ini, kontribusi tuning paling nyata muncul pada learning rate, regularisasi FLF, dan epoch sweep, yang menunjukkan bahwa stabilitas proses belajar lebih menentukan daripada penambahan kompleksitas arsitektur.",
        "Normal",
    )
    lstm_tuning_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    insert_df_table_before(
        doc,
        arima_heading,
        lstm_tuning_frame,
        "Tabel B. Progres tuning hyperparameter FLF-LSTM per stage.",
    )
    tuning_final_heading = insert_paragraph_before(arima_heading, "2.4 Implikasi Tuning terhadap Eksperimen Final", "Heading 3")
    tuning_final_heading.alignment = None
    insert_df_table_before(
        doc,
        arima_heading,
        tuning_config_frame,
        "Tabel C. Ringkasan konfigurasi akhir hasil tuning yang digunakan pada eksperimen final.",
    )
    tuning_final_para = insert_paragraph_before(
        arima_heading,
        f"Tabel C menunjukkan bahwa kedua model akhirnya berangkat dari window yang sama, yaitu 12 candle, tetapi berbeda pada learning rate, sigma, dan jumlah epoch. Dengan demikian, eksperimen final pada bagian pengujian bukan membandingkan dua model yang diatur secara sembarang, melainkan dua konfigurasi hasil tuning yang sudah melalui proses seleksi terstruktur. Dari sudut penulisan bab implementasi, temuan ini menegaskan bahwa hyperparameter tuning memang layak ditempatkan di awal pembahasan implementasi karena bagian inilah yang menjembatani desain metodologis dengan konfigurasi model yang benar-benar dijalankan.",
        "Normal",
    )
    tuning_final_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    tuning_limit_para = insert_paragraph_before(
        arima_heading,
        "Meskipun demikian, prosedur ini tidak dimaksudkan untuk membuktikan bahwa konfigurasi akhir merupakan optimum global dari seluruh ruang hyperparameter yang mungkin. Klaim yang dipertahankan dalam penelitian ini lebih terbatas dan lebih defensif, yaitu bahwa penelitian berhasil memperoleh konfigurasi yang lebih baik secara sistematis di dalam ruang kandidat yang telah didefinisikan. Batas klaim ini penting karena hasil tuning tetap sensitif terhadap baseline awal, urutan stage, dan rancangan grid yang dipilih peneliti.",
        "Normal",
    )
    tuning_limit_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    implementation_section_heading = insert_paragraph_before(arima_heading, "3. Implementasi Model dan Pipeline Eksperimen", "Heading 2")
    implementation_section_heading.alignment = None

    summary_intro = find_first(doc, "Tabel berikut merangkum hasil pengujian utama ketiga model.")
    summary_heading = insert_paragraph_before(summary_intro, "4.1 Ringkasan Hasil Kuantitatif Pengujian", "Heading 3")
    summary_heading.alignment = None
    replace_paragraph_text(
        summary_intro,
        "Ringkasan kuantitatif pengujian utama disajikan pada Tabel 1, Tabel 2, dan Tabel 3. Tabel 1 merangkum performa agregat tiga model pada lima fold terakhir skema walk-forward 72 bulan data latih dan 1 bulan data uji, Tabel 2 menampilkan performa per fold untuk mengevaluasi konsistensi kemenangan model, sedangkan Tabel 3 memperlihatkan pola error rata-rata per komponen OHLC agar trade-off antar target dapat dibaca secara eksplisit.",
        "Normal",
    )
    summary_intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    summary_anchor = find_contains(doc, "Berdasarkan tabel tersebut, model FLF-LSTM memberikan performa agregat terbaik")
    metric_hierarchy = insert_paragraph_before(
        summary_anchor,
        "Dalam penelitian ini, MAE(pips) ditempatkan sebagai metrik utama karena secara langsung menyatakan besarnya deviasi numerik prediksi dalam satuan yang paling relevan bagi konteks forex. Nilai corr2 avg HLC dan directional accuracy body candle dipakai sebagai metrik pendukung untuk membaca kesesuaian pola dan ketepatan arah, sehingga model terbaik ditentukan terutama oleh kualitas error agregat, bukan oleh satu metrik sekunder secara terpisah.",
        "Normal",
    )
    metric_hierarchy.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    metric_meaning = insert_paragraph_before(
        summary_anchor,
        "Secara interpretatif, corr2 avg HLC menjelaskan tingkat kesesuaian pola antara prediksi dan data aktual pada komponen High, Low, dan Close. Nilai ini dihitung dari Pearson corr kuadrat per komponen lalu dirata-ratakan, sehingga semakin tinggi nilainya semakin baik model menangkap bentuk naik-turun dan ko-movement harga, walaupun belum tentu memiliki error absolut paling kecil. Dengan kata lain, corr2 membantu menjawab apakah pola prediksi sudah selaras dengan pola pasar yang aktual, bukan hanya apakah selisih angkanya kecil.",
        "Normal",
    )
    metric_meaning.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    da_meaning = insert_paragraph_before(
        summary_anchor,
        "Directional accuracy body candle menjelaskan seberapa sering model menebak arah body candle dengan benar, yaitu apakah candle diprediksi bullish atau bearish sesuai data aktual berdasarkan tanda sign(pred_close - pred_open) terhadap sign(true_close - true_open). Metrik ini relevan karena pada konteks trading arah gerak candle sering sama pentingnya dengan besar error numerik. Namun directional accuracy tidak membaca besarnya deviasi harga, sehingga model dapat saja lebih sering benar arah tetapi tetap memiliki MAE yang lebih tinggi. Lebih jauh lagi, metrik ini menjadi rawan bias apabila keluaran model collapse ke satu arah dominan, karena pada kondisi tersebut nilainya dapat sekadar mengikuti proporsi bullish-bearish data aktual pada fold yang diuji.",
        "Normal",
    )
    da_meaning.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    da_analysis_scope = insert_paragraph_before(
        summary_anchor,
        f"Dalam konteks penelitian ini, directional accuracy lebih tepat dibaca sebagai indikator analitis tentang sensitivitas model terhadap arah gerak candle, bukan sebagai bukti langsung bahwa model siap dipakai sebagai strategi trading. Bahkan pada fold 21, karena model menghasilkan seluruh prediksi body bullish, directional accuracy otomatis turun menjadi sangat dekat dengan proporsi candle bullish aktual, yaitu sekitar {fold21_actual_bull_pct:.2f}%. Artinya, nilai directional accuracy yang terlihat cukup baik pada fold seperti ini belum tentu mencerminkan kemampuan diskriminatif model dalam membedakan bullish dan bearish. Implikasi praktisnya bersifat halus: metrik ini masih dapat dipakai sebagai penanda tambahan, tetapi belum cukup untuk mengklaim kelayakan keputusan trading karena biaya transaksi, aturan entry-exit, ukuran posisi, manajemen risiko, dan problem collapse arah body belum terselesaikan pada penelitian ini.",
        "Normal",
    )
    da_analysis_scope.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    inferential_scope = insert_paragraph_before(
        summary_anchor,
        "Karena evaluasi utama pada bagian ini hanya mencakup lima fold terakhir, seluruh pembacaan inferensial diposisikan sebagai pemeriksaan eksploratif untuk memperkuat interpretasi deskriptif, bukan sebagai dasar klaim universal untuk seluruh rezim pasar. Dengan kata lain, hasil pada subbagian ini paling tepat dibaca sebagai temuan komparatif pada skenario walk-forward 72 bulan / 1 bulan untuk fold 17-21.",
        "Normal",
    )
    inferential_scope.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    insert_df_table_before(
        doc,
        summary_anchor,
        summary_frame,
        "Tabel 1. Ringkasan performa agregat ARIMA, FLF-LSTM, dan FLF-BiLSTM pada skenario pengujian utama.",
    )
    table_note = insert_paragraph_before(
        summary_anchor,
        "Catatan pembacaan Tabel 1: semakin kecil nilai MAE semakin baik, sedangkan semakin besar nilai corr2 menunjukkan kesesuaian pola yang lebih baik. Untuk directional accuracy, nilai yang lebih besar baru bermakna sebagai pembacaan arah yang lebih baik jika keluaran model tidak collapse ke satu arah dominan.",
        "Normal",
    )
    table_note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    insert_df_table_before(
        doc,
        summary_anchor,
        fold_frame,
        "Tabel 2. Hasil per fold pada lima fold terakhir skema walk-forward 72 bulan / 1 bulan.",
    )
    insert_df_table_before(
        doc,
        summary_anchor,
        component_frame,
        "Tabel 3. Ringkasan MAE rata-rata per komponen OHLC pada skenario pengujian utama.",
    )
    component_note = insert_paragraph_before(
        summary_anchor,
        "Catatan pembacaan Tabel 3: tabel ini penting karena performa agregat tidak selalu identik dengan performa terbaik pada setiap target. Analisis level komponen dibutuhkan untuk memastikan apakah model yang unggul secara rata-rata juga dominan pada Open, High, Low, dan Close secara individual.",
        "Normal",
    )
    component_note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    replace_paragraph_text(
        summary_anchor,
        "Temuan utama dari Tabel 1, Tabel 2, dan Tabel 3 dapat diringkas sebagai berikut:",
        "Normal",
    )
    summary_anchor.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    fold_summary_para = find_contains(doc, "Jika FLF-LSTM dibandingkan langsung dengan FLF-BiLSTM")
    insert_numbered_points_before(
        fold_summary_para,
        [
            "Seluruh model mencapai best fold pada fold 21, tetapi FLF-LSTM tetap memberikan best fold MAE avg terendah, sehingga keunggulannya tidak hanya bersifat rata-rata, tetapi juga muncul pada kondisi terbaik yang terukur.",
            f"Pada evaluasi per fold, FLF-LSTM memenangkan {lstm_wins} dari 5 fold, FLF-BiLSTM memenangkan {bilstm_wins} fold, dan ARIMA tidak memenangkan fold mana pun.",
            f"Pada level metrik sekunder, FLF-BiLSTM tercatat memiliki directional accuracy body candle tertinggi, yaitu {bilstm_da:.2f}%, sedikit di atas FLF-LSTM sebesar {lstm_da:.2f}%. Namun angka ini harus dibaca dengan sangat hati-hati karena audit overlay menunjukkan adanya collapse arah body pada sebagian fold, sehingga directional accuracy di sini belum sepenuhnya merepresentasikan kemampuan diskriminatif bullish-bearish.",
            f"Pada level komponen OHLC, FLF-LSTM sangat unggul pada Open dengan mean MAE {open_lstm_mae:.4f} pips dibandingkan ARIMA {open_arima_mae:.4f} pips, tetapi pada Close justru ARIMA masih lebih baik ({close_arima_mae:.4f} pips) dibanding FLF-LSTM ({close_lstm_mae:.4f} pips) maupun FLF-BiLSTM ({close_bilstm_mae:.4f} pips).",
            f"FLF-BiLSTM juga mengungguli ARIMA dengan mean MAE avg {bilstm_mae:.4f} pips, setara peningkatan {bilstm_gain_vs_arima:.4f} pips ({bilstm_gain_pct:.2f}%), tetapi masih berada {lstm_vs_bilstm_gap:.4f} pips di atas FLF-LSTM.",
            f"FLF-LSTM menghasilkan mean MAE avg terendah, yaitu {lstm_mae:.4f} pips, atau lebih baik {lstm_gain_vs_arima:.4f} pips ({lstm_gain_pct:.2f}%) dibandingkan baseline ARIMA.",
        ],
    )
    inferential_para = insert_paragraph_before(
        fold_summary_para,
        f"Sebagai pemeriksaan eksploratif, perbandingan paired antar fold menunjukkan bahwa FLF-LSTM mengungguli ARIMA pada seluruh 5 fold dengan exact sign-test p = {inferential_checks['lstm_vs_arima']['sign_p']:.4f} dan Wilcoxon p = {inferential_checks['lstm_vs_arima']['wilcoxon_p']:.4f}. Sebaliknya, perbandingan FLF-LSTM vs FLF-BiLSTM dan FLF-BiLSTM vs ARIMA sama-sama hanya menunjukkan 4 kemenangan dari 5 fold, dengan sign-test p = {inferential_checks['lstm_vs_bilstm']['sign_p']:.4f} dan {inferential_checks['bilstm_vs_arima']['sign_p']:.4f}; karena itu kedua relasi terakhir lebih tepat dibaca sebagai kecenderungan yang mendukung, bukan bukti inferensial yang kuat.",
        "Normal",
    )
    inferential_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    secondary_metric_tradeoff = insert_paragraph_before(
        fold_summary_para,
        f"Dari sudut pembacaan metrik sekunder, hasil penelitian ini menunjukkan dua pesan yang berbeda tetapi tidak lagi dapat diperlakukan simetris. FLF-LSTM memiliki corr2 avg HLC tertinggi, yaitu {float(summary_raw.loc[summary_raw['model'] == 'FLF-LSTM', 'mean_corr2_avg_hlc'].iloc[0]):.4f}, yang berarti kesesuaian pola prediksi High-Low-Close terhadap data aktual adalah yang paling baik. Sementara itu, FLF-BiLSTM memang memiliki directional accuracy tertinggi, yaitu {bilstm_da:.2f}%, tetapi makna keunggulan ini harus dibatasi karena audit overlay menunjukkan adanya collapse arah body pada beberapa fold. Dengan demikian, trade-off yang benar pada tahap ini bukan antara akurasi numerik versus arah candle yang sama-sama mapan, melainkan antara akurasi numerik yang relatif sudah stabil versus metrik arah yang masih terkontaminasi problem polaritas body.",
        "Normal",
    )
    secondary_metric_tradeoff.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    replace_paragraph_text(
        fold_summary_para,
        "Temuan tersebut menunjukkan bahwa keunggulan FLF-LSTM terutama terletak pada kualitas error agregat dan konsistensi temporal pada skenario evaluasi utama. Namun keunggulan ini harus dibaca sebagai superioritas agregat, bukan dominasi mutlak pada setiap target, karena ARIMA masih lebih baik pada komponen Close. Sementara itu, keunggulan tipis FLF-BiLSTM pada directional accuracy belum dapat diperlakukan sebagai keunggulan arah yang kokoh sebelum problem collapse polaritas body berhasil dijelaskan dan diperbaiki.",
        "Normal",
    )
    fold_summary_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    analysis_intro = find_contains(doc, "Analisis tambahan dilakukan untuk memastikan")
    replace_paragraph_text(
        analysis_intro,
        "Analisis lanjutan pada subbagian ini bertujuan memastikan bahwa perbedaan performa antar model tidak hanya dibaca dari MAE, tetapi juga dari kualitas proses pelatihan dan perilaku residual forecast. Dengan pendekatan ini, model terbaik tidak hanya dinilai dari error yang kecil, tetapi juga dari stabilitas generalisasi dan kewajaran diagnostik statistiknya. Dalam membaca kurva loss dan validation loss, fase penurunan yang sangat curam pada awal training kemudian diikuti fase landai diperlakukan sebagai tanda konvergensi yang wajar. Fase landai ini tidak berarti epoch tambahan sepenuhnya tidak berguna, melainkan menunjukkan bahwa laju perbaikan telah mengecil sehingga manfaat epoch lanjutan perlu dibaca dari apakah validation loss masih membaik secara marginal atau justru mulai jenuh.",
        "Normal",
    )
    analysis_intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    lstm_diag = find_contains(doc, "Pada FLF-LSTM, rata-rata epoch berjalan selama lima fold terakhir adalah 53.8")
    replace_paragraph_text(
        lstm_diag,
        f"Pada FLF-LSTM, rata-rata epoch berjalan selama lima fold terakhir adalah {lstm_plateau['mean_epochs_run']:.1f}, dengan rata-rata loss_end 0.000485, val_end 0.000547, dan gap akhir 0.000062. Titik minimum validation loss umumnya muncul mendekati akhir training, yaitu sekitar 95.89% dari total epoch atau rata-rata pada epoch {lstm_plateau['mean_val_min_epoch']:.1f}. Di sisi lain, kurva loss mulai memasuki fase landai sekitar epoch {lstm_plateau['mean_loss_plateau_epoch']:.1f}, sedangkan validation loss mulai menunjukkan perubahan yang jauh lebih kecil sekitar epoch {lstm_plateau['mean_val_plateau_epoch']:.1f}. Besaran ini konsisten dengan rata-rata perubahan absolut loss lima epoch terakhir yang hanya sekitar {lstm_plateau['mean_last5_abs_mean_dloss']:.7f}, jauh lebih kecil daripada sekitar {lstm_plateau['mean_early5_abs_mean_dloss']:.5f} pada lima epoch awal. Dengan demikian, setelah fase landai tercapai, tambahan epoch tidak lagi memberi perbaikan besar, tetapi masih memberikan manfaat marginal bagi generalisasi karena validation loss terbaik tetap dicapai mendekati akhir training. Pola ini mendukung pembacaan bahwa FLF-LSTM konvergen secara stabil dengan indikasi overfitting yang relatif ringan.",
        "Normal",
    )
    lstm_diag.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    bilstm_diag = find_contains(doc, "Pada FLF-BiLSTM, rata-rata epoch berjalan adalah 37.6")
    replace_paragraph_text(
        bilstm_diag,
        f"Pada FLF-BiLSTM, rata-rata epoch berjalan adalah {bilstm_plateau['mean_epochs_run']:.1f}, dengan loss_end 0.000498, val_end 0.000597, dan gap akhir 0.000099. Validation loss cenderung mencapai titik minimum lebih awal, yaitu sekitar 89.30% dari total epoch atau rata-rata pada epoch {bilstm_plateau['mean_val_min_epoch']:.1f}. Kurva loss mulai memasuki fase landai sekitar epoch {bilstm_plateau['mean_loss_plateau_epoch']:.1f}, sedangkan validation loss mulai menunjukkan perubahan yang jauh lebih kecil sekitar epoch {bilstm_plateau['mean_val_plateau_epoch']:.1f}. Hal ini sejalan dengan rata-rata perubahan absolut loss lima epoch terakhir yang hanya sekitar {bilstm_plateau['mean_last5_abs_mean_dloss']:.8f}, jauh lebih kecil daripada sekitar {bilstm_plateau['mean_early5_abs_mean_dloss']:.5f} pada lima epoch awal. Dengan demikian, epoch tambahan setelah fase landai masih dapat memberi penyempurnaan kecil, tetapi nilai tambahnya lebih terbatas dibanding FLF-LSTM karena kejenuhan generalisasi muncul lebih cepat. Oleh karena itu, FLF-BiLSTM tetap dapat dinyatakan konvergen, tetapi menunjukkan kecenderungan kejenuhan validation loss dan kerentanan overfitting yang lebih nyata dibanding FLF-LSTM.",
        "Normal",
    )
    bilstm_diag.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    arima_diag = find_contains(doc, "Untuk baseline ARIMA, analisis tidak dilakukan")
    replace_paragraph_text(
        arima_diag,
        "Untuk baseline ARIMA, analisis yang relevan bukan kurva loss berbasis epoch, melainkan diagnostik residual forecast. Secara gabungan pada lima fold terakhir, bias residual untuk Open, High, Low, dan Close berada pada kisaran 0.5878 hingga 0.7157 pips, dengan lag-1 autocorrelation antara -0.0707 dan -0.0018, sehingga secara umum residual tidak menunjukkan drift arah yang besar. Namun uji Ljung-Box memperlihatkan bahwa Open masih relatif aman pada lag 10 (p = 0.2043) tetapi menjadi borderline pada lag 20 (p = 0.0404), sedangkan High dan Low masih menyimpan autokorelasi residual yang lebih jelas (masing-masing p = 0.0042 dan 0.0031 pada lag 10). Close berada di area borderline dengan p = 0.0566 pada lag 10 dan 0.0500 pada lag 20.",
        "Normal",
    )
    arima_diag.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    if arima_diag_summary is not None:
        arima_order_para = insert_paragraph_before(
            analysis_synth := find_contains(doc, "Secara komparatif, analisis ini mendukung hasil MAE"),
            "Di sisi struktur model, baseline ARIMA juga menunjukkan kestabilan bentuk yang tinggi di seluruh fold evaluasi: orde ARIMA(1,0,0) selalu terpilih untuk Open dan Close, sedangkan ARIMA(2,1,2) selalu terpilih untuk High dan Low. Konsistensi ini menunjukkan bahwa baseline statistik yang dipakai pada penelitian ini bukan baseline yang arbitrer, melainkan baseline yang sudah relatif stabil secara spesifikasi.",
            "Normal",
        )
        arima_order_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    else:
        analysis_synth = find_contains(doc, "Secara komparatif, analisis ini mendukung hasil MAE")

    replace_paragraph_text(
        analysis_synth,
        "Secara komparatif, analisis ini memperkuat hasil kuantitatif sebelumnya: FLF-LSTM bukan hanya memberikan error agregat terendah, tetapi juga menunjukkan dinamika pelatihan yang paling sehat dan stabil. FLF-BiLSTM tetap kompetitif dan masih lebih baik dari ARIMA pada ukuran agregat, namun generalisasinya sedikit lebih lemah. ARIMA sendiri tetap penting sebagai baseline yang interpretatif dan bahkan masih unggul pada target Close, tetapi secara keseluruhan tertinggal pada performa multivariat OHLC dan fleksibilitas adaptasi pola non-linear.",
        "Normal",
    )
    analysis_synth.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    pembahasan = find_first(doc, "5. Pembahasan Hasil")

    heading_43 = insert_paragraph_before(pembahasan, "4.3 Visualisasi Hasil Kalkulasi", "Heading 3")
    heading_43.alignment = None

    intro = insert_paragraph_before(
        pembahasan,
        "Subbagian ini menyajikan visualisasi yang paling relevan untuk pembacaan hasil utama, yaitu kurva loss untuk analisis konvergensi dan grafik actual vs predicted untuk memeriksa pola deviasi prediksi pada komponen OHLC. Tabel komparasi yang sebelumnya berpotensi terpotong tidak lagi disajikan sebagai screenshot lebar, tetapi telah dipindahkan ke bentuk tabel Word pada subbagian 4.1 agar tetap terbaca secara utuh.",
        "Normal",
    )
    intro.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    overview = insert_paragraph_before(
        pembahasan,
        "Urutan visualisasi disusun dari kurva loss FLF-BiLSTM dan FLF-LSTM, kemudian dilanjutkan dengan grafik actual vs predicted OHLC gabungan lima fold terakhir untuk masing-masing model. Setelah itu, disertakan cuplikan report detail FLF-LSTM dan FLF-BiLSTM pada fold 21 berupa overlay candle dan perbandingan error terhadap ATR. Susunan ini dipilih agar pembacaan gambar mengikuti alur analisis: dari perilaku pelatihan menuju kualitas prediksi akhir pada skenario evaluasi utama, lalu ke inspeksi visual detail pada satu fold representatif.",
        "Normal",
    )
    overview.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_scope = insert_paragraph_before(
        pembahasan,
        "Perlu dicatat bahwa Gambar 8 dan Gambar 9 bukan lagi artefak validation segment lama, melainkan screenshot dari report ohlc_dot aktif pada skenario walk-forward 72 bulan data latih dan 1 bulan data uji untuk lima fold terakhir. Gambar 10 sampai Gambar 13 diambil dari report mae_atr detail FLF-LSTM dan FLF-BiLSTM pada fold 21 full test. Dengan demikian, visualisasi yang ditampilkan di dokumen ini sudah selaras dengan skenario evaluasi utama penelitian dan tidak lagi memakai layout dua kolom dari screenshot lama. Pembacaan komparatif utama antar ARIMA, FLF-LSTM, dan FLF-BiLSTM tetap bertumpu pada Tabel 1 sampai Tabel 3 serta analisis fold 17-21, sedangkan report detail fold 21 berfungsi sebagai ilustrasi visual yang memperjelas bentuk output prediksi candle dan posisi error terhadap volatilitas pasar.",
        "Normal",
    )
    visual_scope.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_1 = insert_paragraph_before(
        pembahasan,
        f"Secara visual, garis actual dan predicted pada komponen Open, High, dan Low saling bertumpang tindih dengan rapat pada sebagian besar segmen, terutama pada Open. Temuan ini konsisten dengan hasil kuantitatif Tabel 3, di mana mean MAE Open FLF-LSTM hanya {open_lstm_mae:.4f} pips dan FLF-BiLSTM {open_bilstm_mae:.4f} pips, jauh lebih rendah daripada ARIMA {open_arima_mae:.4f} pips. Dengan kata lain, keunggulan model berbasis FLF terutama tampak pada kemampuannya menjaga struktur multivariat candle pada sisi pembukaan dan rentang intraperiode.",
        "Normal",
    )
    visual_interp_1.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_2 = insert_paragraph_before(
        pembahasan,
        f"Trade-off penting justru muncul pada komponen Close. Walaupun secara visual kurva prediksi kedua model FLF tetap mengikuti arah umum data aktual, metrik menunjukkan bahwa ARIMA masih lebih baik pada Close dengan mean MAE {close_arima_mae:.4f} pips dan corr2 {close_arima_corr:.4f}, dibanding FLF-LSTM ({close_lstm_mae:.4f}; corr2 {close_lstm_corr:.4f}) maupun FLF-BiLSTM ({close_bilstm_mae:.4f}; corr2 {close_bilstm_corr:.4f}). Ini berarti pada komponen Close, kesesuaian pola prediksi ARIMA terhadap data aktual masih sedikit lebih baik. Karena itu, visualisasi mendukung kesimpulan bahwa superioritas model deep learning pada penelitian ini terutama bersifat agregat pada struktur OHLC, bukan dominasi absolut pada setiap target individual.",
        "Normal",
    )
    visual_interp_2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_3 = insert_paragraph_before(
        pembahasan,
        f"Cuplikan overlay candle pada Gambar 10 tetap memberi pandangan konkret terhadap bentuk output model, tetapi pada tahap ini ada masalah yang harus diakui secara eksplisit. Pada fold 21, seluruh candle prediksi FLF-LSTM bersifat bullish, yaitu {lstm_fold21_pred_bull} dari {len(lstm_fold21_preds)} sampel memiliki pred_close > pred_open dan tidak ada candle bearish terprediksi, sedangkan data aktual pada fold yang sama terdiri dari {lstm_fold21_true_bull} candle bullish, {lstm_fold21_true_bear} candle bearish, dan {lstm_fold21_true_doji} doji. Ini berarti visualisasi overlay masih berguna untuk melihat kedekatan level harga dan rentang candle, tetapi belum dapat dibaca sebagai bukti bahwa model sudah mempelajari polaritas body candle dengan benar pada fold tersebut.",
        "Normal",
    )
    visual_interp_3.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_4 = insert_paragraph_before(
        pembahasan,
        f"Gambar 11 membandingkan error avg per candle FLF-LSTM terhadap ATR6 dan ATR12 pada fold 21. Pada fold ini, mean MAE avg tercatat {lstm_fold21_mae_avg:.4f} pips, sedangkan rata-rata ATR6 dan ATR12 masing-masing sekitar {lstm_fold21_atr6_mean:.4f} pips dan {lstm_fold21_atr12_mean:.4f} pips. Artinya, error rata-rata model hanya sekitar {lstm_fold21_mae_vs_atr6_pct:.2f}% dari ATR6 dan {lstm_fold21_mae_vs_atr12_pct:.2f}% dari ATR12. Secara titik-per-titik, sekitar {lstm_fold21_avg_le_atr6_pct:.2f}% error avg berada di bawah ATR6 dan {lstm_fold21_avg_le_atr12_pct:.2f}% berada di bawah ATR12. Pembacaan ini tetap penting karena menunjukkan bahwa deviasi level/range prediksi masih relatif kecil dibanding volatilitas acuan pasar. Namun batas klaimnya harus dijaga lebih ketat: hubungan MAE terhadap ATR di sini hanya mendukung interpretasi akurasi level harga, bukan pembuktian bahwa arah bullish-bearish candle sudah terwakili dengan benar ataupun bahwa model telah tervalidasi sebagai sistem trading lengkap.",
        "Normal",
    )
    visual_interp_4.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_5 = insert_paragraph_before(
        pembahasan,
        f"Cuplikan overlay candle FLF-BiLSTM pada Gambar 12 juga memperlihatkan problem serupa. Pada fold 21, seluruh candle prediksi BiLSTM juga bersifat bullish, yaitu {bilstm_fold21_pred_bull} dari {len(bilstm_fold21_preds)} sampel memiliki pred_close > pred_open dan tidak ada candle bearish terprediksi, sedangkan data aktual tetap terdiri dari {bilstm_fold21_true_bull} candle bullish, {bilstm_fold21_true_bear} candle bearish, dan {bilstm_fold21_true_doji} doji. Karena itu, overlay BiLSTM pada fold ini juga harus dibaca secara hati-hati: visualisasi masih menunjukkan kedekatan level dan range harga, tetapi belum memadai untuk mengklaim bahwa struktur arah body candle sudah direpresentasikan dengan benar.",
        "Normal",
    )
    visual_interp_5.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_6 = insert_paragraph_before(
        pembahasan,
        f"Gambar 13 memperlihatkan error avg per candle FLF-BiLSTM terhadap ATR6 dan ATR12 pada fold 21. Mean MAE avg model ini sebesar {bilstm_fold21_mae_avg:.4f} pips, sedangkan ATR6 dan ATR12 rata-ratanya sekitar {bilstm_fold21_atr6_mean:.4f} pips dan {bilstm_fold21_atr12_mean:.4f} pips. Dengan demikian, error rata-rata BiLSTM masih hanya sekitar {bilstm_fold21_mae_vs_atr6_pct:.2f}% dari ATR6 dan {bilstm_fold21_mae_vs_atr12_pct:.2f}% dari ATR12, dengan sekitar {bilstm_fold21_avg_le_atr6_pct:.2f}% error avg berada di bawah ATR6 dan {bilstm_fold21_avg_le_atr12_pct:.2f}% berada di bawah ATR12. Ini menunjukkan bahwa prediksi BiLSTM juga masih cukup dekat terhadap volatilitas acuan pasar pada level harga. Namun dibanding FLF-LSTM, margin error BiLSTM memang sedikit lebih besar, dan sama seperti pada LSTM, pembacaan MAE terhadap ATR tidak boleh langsung disetarakan dengan validitas arah candle karena problem polaritas body masih tampak jelas pada visual overlay.",
        "Normal",
    )
    visual_interp_6.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    visual_interp_7 = insert_paragraph_before(
        pembahasan,
        f"Catatan metodologis yang perlu ditegaskan adalah bahwa problem ini tampaknya bukan insiden tunggal pada satu gambar. Audit cepat terhadap file prediksi lima fold terakhir menunjukkan pola collapse arah body per fold: pada jalur FLF-LSTM, {lstm_collapsed_folds} dari {lstm_total_folds} fold terakhir menghasilkan seluruh candle prediksi dalam satu arah saja, sedangkan pada FLF-BiLSTM pola serupa muncul pada {bilstm_collapsed_folds} dari {bilstm_total_folds} fold terakhir. Penyebab teknisnya belum dapat dipastikan pada tahap penelitian ini. Kemungkinan sumber masalah dapat berasal dari kalibrasi relasi open-close, karakter objective function yang lebih dominan menjaga level harga daripada polaritas body, atau tahap pascaproses prediksi yang belum cukup mengontrol konsistensi arah candle. Karena itu, sampai langkah ini laporan harus mengakui bahwa kemampuan model dalam mereproduksi bentuk level OHLC lebih kuat daripada kemampuannya dalam mereproduksi arah bullish-bearish body candle.",
        "Normal",
    )
    visual_interp_7.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    image_specs = [
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "screenshots" / "loss_wf72_test1_last5_bilstm.png",
            "Gambar 6. Kurva loss dan validation loss FLF-BiLSTM pada lima fold terakhir skenario pengujian utama.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "screenshots" / "loss_wf72_test1_lstm.png",
            "Gambar 7. Kurva loss dan validation loss FLF-LSTM pada lima fold terakhir skenario pengujian utama.",
        ),
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "screenshots" / "ohlc_dot_wf72_test1_last5_bilstm.png",
            "Gambar 8. Visualisasi actual vs predicted OHLC FLF-BiLSTM pada skenario walk-forward 72 bulan / 1 bulan untuk lima fold terakhir.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "screenshots" / "ohlc_dot_wf72_test1_last5_lstm.png",
            "Gambar 9. Visualisasi actual vs predicted OHLC FLF-LSTM pada skenario walk-forward 72 bulan / 1 bulan untuk lima fold terakhir.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "screenshots" / "mae_atr_fold21_overlay_lstm.png",
            "Gambar 10. Cuplikan overlay true vs predicted candle FLF-LSTM pada fold 21 skenario walk-forward 72 bulan / 1 bulan.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "screenshots" / "mae_atr_fold21_error_avg_atr_lstm.png",
            "Gambar 11. Perbandingan error avg per candle FLF-LSTM terhadap ATR6 dan ATR12 pada fold 21.",
        ),
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "screenshots" / "mae_atr_fold21_overlay_bilstm.png",
            "Gambar 12. Cuplikan overlay true vs predicted candle FLF-BiLSTM pada fold 21 skenario walk-forward 72 bulan / 1 bulan.",
        ),
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "screenshots" / "mae_atr_fold21_error_avg_atr_bilstm.png",
            "Gambar 13. Perbandingan error avg per candle FLF-BiLSTM terhadap ATR6 dan ATR12 pada fold 21.",
        ),
    ]

    for image_path, caption in image_specs:
        if image_path.exists():
            insert_image_block_before(pembahasan, image_path, caption)

    note = insert_paragraph_before(
        pembahasan,
        "Catatan: artefak HTML asli tetap dipertahankan pada repo untuk kebutuhan inspeksi interaktif, sedangkan versi gambar statis pada subbagian ini digunakan agar hasil utama dapat langsung dibaca di dokumen progres tanpa membuka file terpisah.",
        "Normal",
    )
    note.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    pembanding_arima = find_contains(doc, "Hasil implementasi menunjukkan bahwa penggunaan model berbasis Forex Loss Function")
    sub_51 = insert_paragraph_before(pembanding_arima, "5.1 Perbandingan terhadap Baseline ARIMA", "Heading 3")
    sub_51.alignment = None
    replace_paragraph_text(
        pembanding_arima,
        f"Dibandingkan baseline statistik ARIMA, kedua model berbasis Forex Loss Function menunjukkan peningkatan akurasi yang nyata pada level agregat OHLC. FLF-LSTM menurunkan mean MAE avg dari {arima_mae:.4f} pips menjadi {lstm_mae:.4f} pips, setara perbaikan {lstm_gain_vs_arima:.4f} pips atau {lstm_gain_pct:.2f}%, sedangkan FLF-BiLSTM memperbaiki baseline menjadi {bilstm_mae:.4f} pips, setara peningkatan {bilstm_gain_vs_arima:.4f} pips atau {bilstm_gain_pct:.2f}%. Namun peningkatan ini tidak identik dengan dominasi pada semua target, karena ARIMA masih lebih baik pada komponen Close. Dengan demikian, kontribusi utama FLF lebih tepat dibaca sebagai penguatan kualitas prediksi multivariat candle secara keseluruhan, bukan kemenangan mutlak pada setiap komponen.",
        "Normal",
    )
    pembanding_arima.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    banding_dua_flf = find_contains(doc, "Di antara dua model utama penelitian, FLF-LSTM menunjukkan kompromi terbaik")
    sub_52 = insert_paragraph_before(banding_dua_flf, "5.2 Perbandingan FLF-LSTM dan FLF-BiLSTM", "Heading 3")
    sub_52.alignment = None
    replace_paragraph_text(
        banding_dua_flf,
        f"Jika dibandingkan langsung, FLF-LSTM masih unggul atas FLF-BiLSTM dengan selisih mean MAE avg {lstm_vs_bilstm_gap:.4f} pips atau sekitar {lstm_vs_bilstm_pct:.2f}%. Keunggulan ini juga tampak pada distribusi kemenangan fold, di mana FLF-LSTM menang pada {lstm_wins} fold sedangkan FLF-BiLSTM hanya menang pada {bilstm_wins} fold. Pada saat yang sama, FLF-LSTM juga memiliki corr2 avg HLC yang sedikit lebih tinggi, sehingga secara umum memiliki kesesuaian pola HLC yang lebih baik terhadap data aktual. FLF-BiLSTM memang tetap mencatat directional accuracy body candle yang lebih tinggi, tetapi pada tahap ini angka tersebut tidak boleh dibaca terlalu jauh sebagai bukti keunggulan pembacaan arah body, karena inspeksi overlay menunjukkan adanya collapse arah body pada sebagian fold. Dengan demikian, FLF-BiLSTM masih menarik sebagai model yang relatif kompetitif pada level OHLC, tetapi FLF-LSTM tetap lebih kuat bila prioritas utamanya adalah akurasi numerik agregat dan kestabilan generalisasi. Meski demikian, bukti inferensialnya masih bersifat eksploratif karena pemeriksaan paired pada 5 fold belum cukup kuat untuk mendukung klaim universal. Artinya, arah hasil sudah jelas menguntungkan FLF-LSTM, tetapi kesimpulan yang paling aman tetap dibatasi pada skenario evaluasi utama penelitian ini.",
        "Normal",
    )
    banding_dua_flf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    nilai_metodologis = find_contains(doc, "Namun demikian, FLF-BiLSTM tetap memiliki nilai metodologis penting")
    sub_53 = insert_paragraph_before(nilai_metodologis, "5.3 Makna Metodologis Hasil", "Heading 3")
    sub_53.alignment = None
    replace_paragraph_text(
        nilai_metodologis,
        "Secara metodologis, hasil penelitian ini menegaskan bahwa peningkatan performa tidak hanya ditentukan oleh kompleksitas arsitektur, tetapi oleh kecocokan antara fungsi objektif, prosedur tuning, dan skenario evaluasi temporal. Temuan ini selaras dengan landasan teori pada bab awal: LSTM dirancang untuk menjaga dependensi temporal jangka panjang, sedangkan BiLSTM memang membawa konteks dua arah tetapi juga menambah kompleksitas parameter. Dalam konteks prediksi kausal satu langkah ke depan pada EURUSD H4, konteks dua arah itu tidak otomatis menghasilkan generalisasi yang lebih baik. Di sisi lain, hasil ini juga menguatkan kontribusi tesis terhadap gap penelitian yang telah diidentifikasi, yaitu pembandingan empiris FLF-LSTM dan FLF-BiLSTM serta evaluasi penerapan Forex Loss Function pada arsitektur BiLSTM yang sebelumnya belum banyak dibahas.",
        "Normal",
    )
    nilai_metodologis.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    baseline_arima = find_contains(doc, "Sementara itu, baseline ARIMA tetap penting sebagai pembanding")
    sub_54 = insert_paragraph_before(baseline_arima, "5.4 Implikasi Praktis, Keterbatasan, dan Tindak Lanjut", "Heading 3")
    sub_54.alignment = None
    replace_paragraph_text(
        baseline_arima,
        "Dari sisi praktis, ARIMA tetap berguna sebagai baseline yang mudah diinterpretasikan, dan fakta bahwa ia masih unggul pada komponen Close menunjukkan bahwa baseline statistik tidak boleh diposisikan sekadar sebagai pembanding lemah. Penelitian ini juga memiliki keterbatasan yang harus dinyatakan eksplisit, terutama karena pembahasan utama difokuskan pada lima fold terakhir skema walk-forward 72 bulan / 1 bulan, pada konfigurasi input OHLC-only, dan pada uji inferensial yang masih bersifat eksploratif akibat ukuran sampel fold yang kecil. Di samping itu, inspeksi overlay candle menunjukkan adanya problem collapse arah body pada sebagian keluaran prediksi, sehingga pada tahap ini model lebih aman dibaca sebagai alat bantu estimasi level/range harga daripada sebagai generator sinyal bullish-bearish candle yang sudah mapan. Oleh karena itu, tindak lanjut yang paling relevan adalah memproses timeframe 1D terlebih dahulu dengan baseline OHLC-only menggunakan protokol evaluasi yang sama, lalu melakukan audit khusus terhadap hubungan open-close, desain loss, dan langkah pascaproses prediksi sebelum memperluas pengujian signifikansi statistik, horizon evaluasi, atau integrasi fitur teknikal yang lebih kaya.",
        "Normal",
    )
    baseline_arima.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    closing_summary = find_contains(doc, "Secara keseluruhan, hasil implementasi dan pengujian pada bagian ini mendukung kesimpulan")
    replace_paragraph_text(
        closing_summary,
        "Secara keseluruhan, hasil implementasi, pengujian, dan pembahasan pada bab ini mendukung kesimpulan bahwa penelitian berhasil membangun tiga jalur eksperimen yang saling melengkapi: baseline statistik ARIMA, FLF-BiLSTM, dan FLF-LSTM. Pada skenario evaluasi utama, FLF-LSTM tampil sebagai model paling kuat pada level agregat karena unggul secara akurasi, lebih konsisten antar fold, dan menunjukkan dinamika pelatihan yang paling sehat. Akan tetapi, kesimpulan ini harus dibaca secara proporsional: FLF-BiLSTM masih kompetitif pada level OHLC agregat, sedangkan metrik directional accuracy pada kedua model FLF masih perlu diperlakukan hati-hati karena problem collapse arah body belum terselesaikan. ARIMA sendiri tetap relevan karena unggul pada komponen Close dan menyediakan baseline yang interpretatif.",
        "Normal",
    )
    closing_summary.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    standardize_fonts(doc)
    doc.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
