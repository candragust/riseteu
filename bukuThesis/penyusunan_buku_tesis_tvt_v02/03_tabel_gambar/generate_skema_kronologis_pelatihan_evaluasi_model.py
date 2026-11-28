from __future__ import annotations

import csv
from datetime import datetime, timedelta
from pathlib import Path
import textwrap

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


BASE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = Path(__file__).resolve().parents[3]
DRAFT_DIR = BASE_DIR / "02_draft_bab"
ASSET_DIR = BASE_DIR / "03_tabel_gambar" / "assets_skema_kronologis_pelatihan_evaluasi"
OUT_DOCX = DRAFT_DIR / "skema_kronologis_pelatihan_evaluasi_model.docx"


COLORS = {
    "train": "#DCEBFF",
    "val": "#FFF1C8",
    "test": "#FAD4D8",
    "lstm": "#E8DCF8",
    "dark": "#17324D",
    "line": "#39546B",
    "green": "#3D8B5C",
    "red": "#B85050",
}


def wrap(text: str, width: int = 84) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def save_fig(fig: plt.Figure, name: str) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def add_rect(ax, x, y, w, h, color, label, edge="#39546B", fs=9, weight="regular"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, weight=weight)


def add_arrow(ax, start, end, color="#39546B", lw=1.5):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            color=color,
        )
    )


def parse_dt(value: str) -> datetime:
    value = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H:%M"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported datetime: {value}")


def read_h4_close():
    path = REPO_DIR / "EURUSD_H4_25Oct17.csv"
    dates, closes = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            dates.append(parse_dt(row["datetime"]))
            closes.append(float(row["Close"]))
    return dates, closes


def read_h4_fold(fold: int = 21):
    path = REPO_DIR / "results" / "splits" / "tvt_v02" / "h4" / "fold_schedule.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["fold"]) == fold:
                return {
                    "train_start": parse_dt(row["train_core_start"]),
                    "train_end": parse_dt(row["train_core_end"]),
                    "val_start": parse_dt(row["validation_start"]),
                    "val_end": parse_dt(row["validation_end"]),
                    "test_start": parse_dt(row["test_start"]),
                    "test_end": parse_dt(row["test_end"]),
                }
    raise ValueError(f"Fold {fold} not found")


def build_timeline_linechart():
    dates, closes = read_h4_close()
    fold = read_h4_fold(21)
    step = max(1, len(dates) // 1400)
    dates_s = dates[::step]
    closes_s = closes[::step]

    fig, ax = plt.subplots(figsize=(11.7, 6.6))
    fig.subplots_adjust(top=0.78)
    ax.plot(dates_s, closes_s, color=COLORS["line"], linewidth=1.1, label="EUR/USD close price")
    ax.axvspan(fold["train_start"], fold["train_end"], color=COLORS["train"], alpha=0.42, label="Training")
    ax.axvspan(fold["val_start"], fold["val_end"], color=COLORS["val"], alpha=0.75, label="Validation")
    ax.axvspan(fold["test_start"], fold["test_end"], color=COLORS["test"], alpha=0.78, label="Testing")
    ax.set_xlim(dates_s[0] - timedelta(days=140), fold["test_end"] + timedelta(days=28))

    fig.text(
        0.08,
        0.965,
        "Timeline Kronologis TVT\npada Walk-Forward Fold",
        fontsize=15,
        weight="bold",
        color=COLORS["dark"],
        ha="left",
        va="top",
    )
    fig.text(
        0.08,
        0.885,
        "Contoh LSTM pada EUR/USD H4.\nTotal fold = 21; fold 13-18 untuk tuning; fold 19-21 untuk evaluasi akhir.",
        fontsize=9.4,
        color="#263746",
        ha="left",
        va="top",
    )
    ax.set_ylabel("Harga close EUR/USD", fontsize=9)
    ax.set_xlabel("Timeline data", fontsize=9)
    ax.grid(True, axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=4, fontsize=8.6, frameon=False)

    y_min, y_max = ax.get_ylim()
    y_low = y_min + (y_max - y_min) * 0.06
    y_high = y_min + (y_max - y_min) * 0.89
    y_label_high = y_min + (y_max - y_min) * 0.95
    y_label_mid = y_min + (y_max - y_min) * 0.85
    y_train_arrow = y_min + (y_max - y_min) * 0.11
    train_mid = fold["train_start"] + (fold["train_end"] - fold["train_start"]) / 2
    val_mid = fold["val_start"] + (fold["val_end"] - fold["val_start"]) / 2
    test_mid = fold["test_start"] + (fold["test_end"] - fold["test_start"]) / 2
    ax.annotate(
        "",
        xy=(fold["train_end"], y_train_arrow),
        xytext=(fold["train_start"], y_train_arrow),
        arrowprops={"arrowstyle": "<->", "color": COLORS["dark"], "linewidth": 1.0},
    )
    ax.text(
        train_mid,
        y_low,
        "Training 71 bulan",
        fontsize=8.5,
        color=COLORS["dark"],
        ha="center",
        va="top",
    )
    ax.annotate(
        "Validation\n1 bulan",
        xy=(val_mid, y_high),
        xytext=(fold["val_start"] - timedelta(days=300), y_label_mid),
        arrowprops={"arrowstyle": "->", "color": COLORS["line"], "linewidth": 1},
        fontsize=8.5,
        color=COLORS["dark"],
        ha="center",
    )
    ax.annotate(
        "Testing\n1 bulan\nmetrik dihitung",
        xy=(test_mid, y_high),
        xytext=(fold["test_start"] - timedelta(days=360), y_label_high),
        arrowprops={"arrowstyle": "->", "color": "#8A2730", "linewidth": 1},
        fontsize=8.5,
        color="#8A2730",
        weight="bold",
        ha="center",
    )

    return save_fig(fig, "skema_01_timeline_train_validation_test.png")


def draw_candle(ax, x, open_, high, low, close, width=2.8, label=None, predicted=False, label_y=9):
    color = COLORS["green"] if close >= open_ else COLORS["red"]
    if predicted:
        color = "#7A5EB8"
    ax.plot([x, x], [low, high], color=color, linewidth=1.8)
    bottom = min(open_, close)
    height = max(abs(close - open_), 0.8)
    ax.add_patch(Rectangle((x - width / 2, bottom), width, height, facecolor=color, edgecolor=color, alpha=0.86))
    if label:
        ax.text(x, label_y, label, ha="center", va="center", fontsize=7.6, color="#263746")


def build_candlestick_window():
    fig, ax = plt.subplots(figsize=(11.7, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2,
        98,
        "Mekanisme Sliding Window LSTM\nPrediksi Berurutan sampai t+2",
        fontsize=12.6,
        weight="bold",
        color=COLORS["dark"],
        va="top",
        linespacing=0.98,
    )
    ax.text(
        2,
        87,
        "Contoh window = 8 candle. Pada setiap titik evaluasi, window bergeser satu candle\nuntuk menghasilkan target berikutnya.",
        fontsize=8.4,
        color="#263746",
        linespacing=1.1,
    )

    xs = [8 + i * 6 for i in range(8)]
    tier1 = [
        (55, 68, 51, 64),
        (64, 71, 60, 62),
        (62, 70, 58, 66),
        (66, 74, 63, 69),
        (69, 73, 58, 62),
        (62, 69, 57, 65),
        (65, 76, 63, 72),
        (72, 79, 68, 70),
    ]
    tier2 = [
        (31, 38, 27, 29),
        (29, 37, 25, 33),
        (33, 41, 30, 36),
        (36, 40, 25, 29),
        (29, 36, 24, 32),
        (32, 43, 30, 39),
        (39, 46, 35, 37),
        (37, 48, 34, 44),
    ]
    labels1 = ["t-7", "t-6", "t-5", "t-4", "t-3", "t-2", "t-1", "t"]
    labels2 = ["t-6", "t-5", "t-4", "t-3", "t-2", "t-1", "t", "t+1"]

    ax.text(5, 78, "Tingkat 1: window t-7 sampai t", fontsize=8.4, weight="bold", color=COLORS["dark"])
    ax.plot([5, 52], [75, 75], color=COLORS["line"], linewidth=1.1)
    for x, candle, label in zip(xs, tier1, labels1):
        draw_candle(ax, x, *candle, width=2.3, label=label, label_y=50)

    add_arrow(ax, (55, 64), (64, 64))
    add_rect(ax, 64, 56, 10, 16, COLORS["lstm"], "LSTM", fs=9.5, weight="bold")
    add_arrow(ax, (74, 64), (84, 64))
    draw_candle(ax, 91, 57, 76, 53, 70, width=2.8, predicted=True)
    ax.text(91, 78, "Prediksi\nt+1", ha="center", fontsize=8.0, color=COLORS["dark"], weight="bold", linespacing=1.0)

    ax.text(5, 45, "Tingkat 2: window bergeser satu candle", fontsize=8.4, weight="bold", color=COLORS["dark"])
    ax.plot([5, 52], [42, 42], color=COLORS["line"], linewidth=1.1)
    for x, candle, label in zip(xs, tier2, labels2):
        predicted_input = label == "t+1"
        draw_candle(ax, x, *candle, width=2.3, label=label, predicted=predicted_input, label_y=17)

    add_arrow(ax, (55, 31), (64, 31))
    add_rect(ax, 64, 23, 10, 16, COLORS["lstm"], "LSTM", fs=9.5, weight="bold")
    add_arrow(ax, (74, 31), (84, 31))
    draw_candle(ax, 91, 25, 44, 21, 38, width=2.8, predicted=True)
    ax.text(91, 45, "Prediksi\nt+2", ha="center", fontsize=8.0, color=COLORS["dark"], weight="bold", linespacing=1.0)

    ax.text(
        5,
        5,
        "Setiap prediksi tetap one-candle-ahead. Target t+2 muncul setelah window bergeser satu langkah.\nKonfigurasi final LSTM: H4 = 10 candle; D1 = 4 candle.",
        fontsize=8.1,
        color="#263746",
        linespacing=1.08,
    )
    return save_fig(fig, "skema_02_sliding_window_candlestick_lstm.png")


def build_metric_origin():
    fig, ax = plt.subplots(figsize=(11.7, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2,
        98,
        "Area Perhitungan Error\ndan Agregasi Metrik",
        fontsize=13.2,
        weight="bold",
        color=COLORS["dark"],
        va="top",
        linespacing=1.0,
    )
    ax.text(
        2,
        83,
        "Training membentuk parameter LSTM.\nValidation memilih konfigurasi. Testing menjadi sumber error dan metrik laporan.",
        fontsize=8.8,
        color="#263746",
        linespacing=1.12,
    )

    add_rect(ax, 7, 60, 24, 11, COLORS["train"], "Training\nbelajar parameter", fs=8.6)
    add_rect(ax, 34, 60, 24, 11, COLORS["val"], "Validation\nseleksi konfigurasi", fs=8.6)
    add_rect(ax, 61, 60, 28, 11, COLORS["test"], "Testing\nhitung error dan metrik", fs=8.6, weight="bold")
    add_arrow(ax, (31, 65.5), (34, 65.5))
    add_arrow(ax, (58, 65.5), (61, 65.5))
    ax.text(75, 76, "Metric calculation\narea", fontsize=9.3, color="#9D2632", weight="bold", ha="center", linespacing=1.0)
    ax.plot([61, 89], [57, 57], color="#9D2632", linewidth=2)

    add_rect(ax, 8, 42, 22, 12, "#F7F7F7", "Actual OHLC\nt+1", fs=9)
    add_rect(ax, 8, 24, 22, 12, "#F7F7F7", "Predicted OHLC\nt+1", fs=9)
    add_rect(ax, 43, 32, 17, 14, "#FFF1C8", "Absolute\nerror", fs=9, weight="bold")
    add_arrow(ax, (30, 48), (43, 42))
    add_arrow(ax, (30, 30), (43, 36))
    add_rect(ax, 73, 24, 17, 31, COLORS["lstm"], "Agregasi\nfold 19-21\n\nMAE OHLC\nMAE pips\nR\u00b2_corr\nR\u00b2_det\nDA", fs=8.6)
    add_arrow(ax, (60, 39), (73, 39))

    ax.text(
        8,
        12,
        wrap("Metrik akhir tidak dihitung dari training atau validation. Pada testing, prediksi OHLC dibandingkan dengan OHLC aktual, lalu error dirata-ratakan pada fold evaluasi akhir.", 92),
        fontsize=9,
        color="#263746",
    )
    return save_fig(fig, "skema_03_area_perhitungan_error_metrik.png")


def build_flf_loss_diagram():
    fig, ax = plt.subplots(figsize=(11.7, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2,
        98,
        "Skema Forex Loss Function (FLF)\npada Fase Training",
        fontsize=12.8,
        weight="bold",
        color=COLORS["dark"],
        va="top",
        linespacing=0.98,
    )
    ax.text(
        2,
        86,
        "FLF membandingkan OHLC aktual dan prediksi, lalu menghasilkan nilai loss\nuntuk pembaruan bobot model.",
        fontsize=8.4,
        color="#263746",
        linespacing=1.1,
    )

    add_rect(ax, 5, 64, 18, 12, "#F7F7F7", "Actual OHLC\nO, H, L, C", fs=8.5)
    add_rect(ax, 5, 43, 18, 12, "#F7F7F7", "Predicted OHLC\nO_hat, H_hat,\nL_hat, C_hat", fs=7.8)

    add_arrow(ax, (23, 70), (32, 70))
    add_arrow(ax, (23, 49), (32, 49))
    add_rect(
        ax,
        32,
        57,
        22,
        22,
        COLORS["train"],
        "Selisih komponen\nOHLC\n\nalpha = lambda\nx (actual - pred)",
        fs=7.8,
    )
    add_rect(
        ax,
        32,
        31,
        22,
        20,
        COLORS["val"],
        "Selisih struktur\ncandle\n\nbeta: pusat H-L\ngamma: pusat O-C",
        fs=7.8,
    )

    add_arrow(ax, (54, 68), (63, 61))
    add_arrow(ax, (54, 41), (63, 53))
    add_rect(
        ax,
        63,
        43,
        24,
        27,
        "#E8DCF8",
        "FLF loss\n\nOpen/Close\ndikoreksi gamma\n\nHigh/Low\ndikoreksi beta",
        fs=7.7,
        weight="bold",
    )
    ax.text(
        75,
        38,
        "loss = rata-rata\nsquared adjusted error",
        fontsize=7.9,
        color="#263746",
        ha="center",
        linespacing=1.05,
    )

    add_arrow(ax, (75, 43), (75, 30), color="#9D2632")
    add_rect(ax, 63, 17, 24, 12, COLORS["test"], "Nadam optimizer\nlearning rate", fs=8.0, weight="bold")
    add_arrow(ax, (63, 23), (49, 23), color="#9D2632")
    add_rect(ax, 27, 17, 22, 12, "#DCEBFF", "Update bobot\nLSTM", fs=8.1, weight="bold")
    add_arrow(ax, (27, 23), (17, 43), color="#9D2632")

    ax.text(
        5,
        9,
        "Catatan: FLF adalah objective training. Metrik laporan tetap dihitung pada testing: MAE OHLC, MAE pips, R²_corr, R²_det, dan DA.",
        fontsize=8.0,
        color="#263746",
    )
    ax.text(
        90,
        75,
        "Parameter loss:\nlambda\nsigma",
        fontsize=8.0,
        color=COLORS["dark"],
        weight="bold",
        ha="center",
        linespacing=1.05,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#9D2632", "linewidth": 1.1},
    )
    add_arrow(ax, (88, 71), (84, 64), color="#9D2632", lw=1.2)
    add_arrow(ax, (88, 68), (84, 51), color="#9D2632", lw=1.2)

    return save_fig(fig, "skema_04_flf_loss_training.png")


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_doc_style(doc: Document):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)
    for name, size in [("Title", 14), ("Heading 1", 13), ("Heading 2", 12)]:
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = True


def add_body(doc: Document, text: str):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    return p


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)


def build_docx(fig1: Path, fig2: Path, fig3: Path, fig4: Path):
    doc = Document()
    set_doc_style(doc)
    section = doc.sections[0]
    section.page_width = Cm(21)
    section.page_height = Cm(29.7)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Skema Kronologis Pelatihan, Validasi, Pengujian, dan Perhitungan Metrik")
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)

    add_body(
        doc,
        "Train-Validation-Test (TVT) adalah skema pembagian data menjadi tiga segmen utama, yaitu training, validation, dan testing. Pada penelitian ini, pembagian tersebut dilakukan secara kronologis karena data EUR/USD merupakan data time series. Dengan demikian, data masa depan tidak digunakan untuk melatih model pada periode sebelumnya.",
    )
    add_body(
        doc,
        "Walk-forward adalah prosedur evaluasi yang menggeser jendela data secara bertahap mengikuti urutan waktu. Setiap jendela evaluasi disebut fold, yaitu satu unit pembagian kronologis yang terdiri atas segmen training, validation, dan testing. Total fold yang dibentuk adalah 21 fold; fold 13-18 digunakan untuk tuning, sedangkan fold 19-21 digunakan untuk evaluasi akhir setelah konfigurasi model dibekukan.",
    )

    doc.add_heading("1. Timeline Kronologis Training, Validation, dan Testing", level=1)
    add_body(
        doc,
        "Gambar 1 menampilkan ilustrasi timeline pada satu contoh metode, yaitu LSTM. Line chart digunakan untuk memperlihatkan bahwa data bergerak mengikuti urutan waktu. Pada contoh fold evaluasi akhir, training menggunakan data historis, validation digunakan untuk seleksi konfigurasi, dan testing menjadi periode yang tidak digunakan pada proses pelatihan.",
    )
    doc.add_picture(str(fig1), width=Inches(6.75))
    add_caption(doc, "Gambar 1. Timeline kronologis Train-Validation-Test pada walk-forward fold")

    doc.add_heading("2. Mekanisme Sliding Window LSTM", level=1)
    add_body(
        doc,
        "LSTM menerima deret candle historis sebagai input. Jika window bernilai w, model membaca w candle sebelum titik prediksi untuk menghasilkan satu candle OHLC berikutnya. Gambar 2 menggunakan window = 8 candle sebagai ilustrasi dua tingkat: window pertama memprediksi t+1, lalu window bergeser satu candle untuk memprediksi t+2. Dengan demikian, setiap keluaran tetap bersifat one-candle-ahead.",
    )
    doc.add_picture(str(fig2), width=Inches(6.75))
    add_caption(doc, "Gambar 2. Mekanisme sliding window LSTM untuk prediksi berurutan sampai t+2")

    doc.add_heading("3. Perhitungan Error dan Metrik Evaluasi", level=1)
    add_body(
        doc,
        "Error dan metrik evaluasi dihitung pada segmen testing. Untuk setiap candle testing, prediksi OHLC dibandingkan dengan OHLC aktual pada periode yang sama. Selisih absolut per komponen dirata-ratakan menjadi MAE Open, MAE High, MAE Low, MAE Close, dan MAE OHLC. Evaluasi akhir juga dilengkapi dengan MAE pips, R\u00b2_corr, R\u00b2_det, dan directional accuracy.",
    )
    doc.add_picture(str(fig3), width=Inches(6.75))
    add_caption(doc, "Gambar 3. Area perhitungan error dan agregasi metrik pada testing")

    doc.add_heading("4. Skema FLF Loss pada Fase Training", level=1)
    add_body(
        doc,
        "Forex Loss Function (FLF) digunakan sebagai fungsi objektif pada fase training. FLF menghitung selisih antara OHLC aktual dan OHLC prediksi, kemudian menambahkan penyesuaian berbasis struktur candle melalui parameter lambda dan sigma. Nilai loss tersebut digunakan oleh optimizer untuk memperbarui bobot model. Berbeda dari metrik pelaporan, FLF tidak menjadi angka evaluasi akhir; evaluasi akhir tetap dihitung pada segmen testing.",
    )
    doc.add_picture(str(fig4), width=Inches(6.75))
    add_caption(doc, "Gambar 4. Skema FLF loss sebagai fungsi objektif pada training")

    doc.add_heading("5. Parameter Ilustratif LSTM", level=1)
    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    headers = ["Metode", "Kerangka waktu", "Window final", "Output", "Keterangan"]
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
        set_cell_shading(table.rows[0].cells[i], "D9EAF7")
    rows = [
        ["FLF-LSTM", "H4", "10 candle", "1 candle OHLC", "Satu candle merepresentasikan empat jam."],
        ["FLF-LSTM", "D1", "4 candle", "1 candle OHLC", "Satu candle merepresentasikan satu hari."],
    ]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value

    add_body(
        doc,
        "Dengan rancangan ini, training, validation, dan testing memiliki fungsi yang terpisah. Training membentuk bobot model, validation membantu memilih konfigurasi, dan testing menjadi satu-satunya segmen yang digunakan untuk menghitung error serta metrik yang dilaporkan.",
    )
    doc.save(OUT_DOCX)


def main():
    fig1 = build_timeline_linechart()
    fig2 = build_candlestick_window()
    fig3 = build_metric_origin()
    fig4 = build_flf_loss_diagram()
    build_docx(fig1, fig2, fig3, fig4)
    print(f"Generated: {OUT_DOCX}")
    print(f"Assets: {ASSET_DIR}")


if __name__ == "__main__":
    main()
