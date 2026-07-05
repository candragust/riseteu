from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


BASE_DIR = Path(__file__).resolve().parents[1]
DRAFT_DIR = BASE_DIR / "02_draft_bab"
ASSET_DIR = BASE_DIR / "03_tabel_gambar" / "assets_skema_arima"
OUT_DOCX = DRAFT_DIR / "penjelasan_arima_dalam_eksperimen.docx"

COLORS = {
    "dark": "#17324D",
    "line": "#39546B",
    "historical": "#DCEBFF",
    "test": "#FAD4D8",
    "aic": "#FFF1C8",
    "model": "#E8DCF8",
    "state": "#DDF1E3",
    "red": "#9D2632",
}


def add_rect(ax, x, y, w, h, color, label, fs=8.5, weight="regular", edge="#39546B"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, linewidth=1.15))
    ax.text(
        x + w / 2,
        y + h / 2,
        label,
        ha="center",
        va="center",
        fontsize=fs,
        weight=weight,
        color=COLORS["dark"],
        linespacing=1.05,
    )


def add_arrow(ax, start, end, color="#39546B", lw=1.4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=color,
        )
    )


def save_fig(fig: plt.Figure, name: str) -> Path:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def build_arima_fitting_scheme() -> Path:
    fig, ax = plt.subplots(figsize=(11.7, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2,
        98,
        "Skema Fitting dan Seleksi Orde ARIMA",
        fontsize=12.8,
        weight="bold",
        color=COLORS["dark"],
        va="top",
    )
    ax.text(
        2,
        86,
        "Segmen historis sebelum testing digunakan untuk fitting dan seleksi orde berbasis AIC.\n"
        "Data testing tetap ditahan untuk evaluasi, sehingga tidak digunakan dalam pemilihan parameter.",
        fontsize=8.2,
        color="#263746",
        linespacing=1.12,
    )

    add_rect(
        ax,
        5,
        76,
        62,
        9,
        COLORS["historical"],
        "Segmen historis sebelum testing\ntrain core + validation",
        fs=8.2,
        weight="bold",
    )
    add_rect(ax, 67, 76, 27, 9, COLORS["test"], "Segmen testing\nditahan untuk evaluasi", fs=8.2, weight="bold")
    add_arrow(ax, (5, 74), (94, 74), lw=1.2)
    ax.text(49.5, 71.0, "urutan waktu", fontsize=7.8, color="#263746", ha="center")

    add_rect(ax, 6, 53, 17, 12, "#F7F7F7", "Deret historis\nper komponen\nO / H / L / C", fs=8.0)
    add_arrow(ax, (23, 59), (29, 59))
    add_rect(ax, 29, 53, 23, 12, COLORS["aic"], "Grid search\n18 kandidat\nARIMA(p,d,q)", fs=7.6, weight="bold")
    ax.text(
        40.5,
        46.6,
        "p = 0,1,2\n"
        "d = 0,1\n"
        "q = 0,1,2",
        fontsize=7.2,
        color="#263746",
        ha="center",
        linespacing=1.05,
    )
    add_arrow(ax, (52, 59), (58, 59))
    add_rect(ax, 58, 53, 16, 12, COLORS["model"], "Pilih orde\nAIC minimum", fs=8.0, weight="bold")
    add_arrow(ax, (74, 59), (80, 59))
    add_rect(ax, 80, 53, 14, 12, COLORS["state"], "Model ARIMA\nterpilih", fs=8.0, weight="bold")

    components = [
        ("Open", "ARIMA_O"),
        ("High", "ARIMA_H"),
        ("Low", "ARIMA_L"),
        ("Close", "ARIMA_C"),
    ]
    ax.text(31, 39.5, "Empat model univariat", fontsize=7.8, color=COLORS["dark"], ha="center", weight="bold")
    y0 = 32.5
    for i, (name, model) in enumerate(components):
        y = y0 - i * 5.9
        add_rect(ax, 8, y, 12, 4.8, "#F7F7F7", name, fs=7.4)
        add_arrow(ax, (20, y + 2.4), (26, y + 2.4), lw=1.0)
        add_rect(ax, 26, y, 16, 4.8, COLORS["model"], model, fs=7.2)
        add_arrow(ax, (42, y + 2.4), (50, y + 2.4), lw=1.0)

    add_rect(
        ax,
        50,
        19,
        18,
        17,
        "#FFFFFF",
        "Orde terbaik\nper komponen\n\nOpen, High,\nLow, Close",
        fs=7.2,
    )
    add_arrow(ax, (68, 27.5), (78, 27.5), lw=1.1)
    add_rect(ax, 78, 20, 16, 15, COLORS["state"], "Siap untuk\nprediksi testing", fs=7.6, weight="bold")

    ax.text(
        5,
        6,
        "Catatan: validation pada ARIMA menjadi bagian dari segmen historis sebelum testing, bukan val_loss seperti pada LSTM.",
        fontsize=7.7,
        color="#263746",
    )

    return save_fig(fig, "skema_01_fitting_seleksi_orde_arima.png")


def build_arima_prediction_scheme() -> Path:
    fig, ax = plt.subplots(figsize=(11.7, 5.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        2,
        98,
        "Skema Prediksi One-Step-Ahead ARIMA",
        fontsize=12.8,
        weight="bold",
        color=COLORS["dark"],
        va="top",
    )
    ax.text(
        2,
        86,
        "Setelah fitting, ARIMA menghasilkan prediksi berurutan pada segmen testing.\n"
        "Nilai aktual yang sudah terjadi ditambahkan ke state model untuk langkah berikutnya.",
        fontsize=8.2,
        color="#263746",
        linespacing=1.12,
    )

    add_rect(ax, 6, 74, 27, 9, COLORS["state"], "State model ARIMA\nhasil fitting historis", fs=8.2, weight="bold")
    add_arrow(ax, (33, 78.5), (45, 78.5), color=COLORS["red"], lw=1.25)
    add_rect(ax, 45, 74, 15, 9, "#FFFFFF", "forecast\nt+1", fs=8.0, edge=COLORS["red"])
    add_arrow(ax, (60, 78.5), (70, 78.5), color=COLORS["red"], lw=1.1)
    add_rect(ax, 70, 74, 15, 9, "#FFFFFF", "actual\nt+1", fs=8.0)
    ax.text(65, 82.2, "bandingkan", fontsize=7.3, color=COLORS["red"], ha="center")

    add_arrow(ax, (77.5, 74), (77.5, 61), color=COLORS["line"], lw=1.1)
    ax.text(86, 67.5, "append actual\nrefit = false", fontsize=7.1, color="#263746", ha="center", linespacing=1.0)

    add_rect(ax, 6, 54, 27, 9, COLORS["state"], "State model diperbarui\ndengan actual t+1", fs=8.2, weight="bold")
    add_arrow(ax, (33, 58.5), (45, 58.5), color=COLORS["red"], lw=1.25)
    add_rect(ax, 45, 54, 15, 9, "#FFFFFF", "forecast\nt+2", fs=8.0, edge=COLORS["red"])
    add_arrow(ax, (60, 58.5), (70, 58.5), color=COLORS["red"], lw=1.1)
    add_rect(ax, 70, 54, 15, 9, "#FFFFFF", "actual\nt+2", fs=8.0)

    add_arrow(ax, (77.5, 54), (77.5, 41), color=COLORS["line"], lw=1.1)
    add_rect(ax, 30, 35, 40, 8, "#FFFFFF", "proses diulang sampai akhir segmen testing", fs=8.0, edge=COLORS["line"])

    add_rect(ax, 7, 20, 22, 9, COLORS["model"], "ARIMA_Open\nARIMA_High", fs=7.7)
    add_rect(ax, 31, 20, 22, 9, COLORS["model"], "ARIMA_Low\nARIMA_Close", fs=7.7)
    add_arrow(ax, (53, 24.5), (62, 24.5), color=COLORS["line"], lw=1.1)
    add_rect(ax, 62, 17, 28, 15, "#FFFFFF", "Output setiap langkah:\npred_open, pred_high,\npred_low, pred_close", fs=7.7)

    ax.text(
        5,
        6,
        "Catatan: prediksi tetap satu langkah ke depan. ARIMA memakai lag order, bukan sliding window eksplisit.",
        fontsize=7.7,
        color="#263746",
    )

    return save_fig(fig, "skema_02_prediksi_one_step_ahead_arima.png")


def set_run_font(run, size=12, bold=False):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold


def add_body(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.3)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    set_run_font(run, 12)
    return p


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, 10, True)
    return p


def append_to_docx(fig1: Path, fig2: Path) -> Path:
    if not OUT_DOCX.exists():
        raise FileNotFoundError(OUT_DOCX)

    backup_dir = DRAFT_DIR / "_backup_docx"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"penjelasan_arima_dalam_eksperimen_before_skema_arima_{stamp}.docx"
    shutil.copy2(OUT_DOCX, backup)

    doc = Document(OUT_DOCX)
    doc.add_page_break()

    heading = doc.add_heading("9. Skema Fitting dan Prediksi ARIMA", level=1)
    for run in heading.runs:
        set_run_font(run, 13, True)

    add_body(
        doc,
        "Alur ARIMA dalam eksperimen ini dipisahkan menjadi dua tahap. Tahap pertama adalah fitting dan seleksi orde pada segmen historis sebelum testing. Tahap kedua adalah prediksi one-step-ahead pada segmen testing. Pemisahan ini penting agar validation pada ARIMA tidak disamakan dengan val_loss pada LSTM.",
    )
    doc.add_picture(str(fig1), width=Inches(6.75))
    add_caption(doc, "Gambar 1. Skema fitting dan seleksi orde ARIMA pada segmen historis")

    add_body(
        doc,
        "Setelah model dan orde terbaik diperoleh, ARIMA digunakan untuk menghasilkan prediksi berurutan pada segmen testing. Nilai aktual yang sudah tersedia pada langkah berjalan ditambahkan ke state model, lalu digunakan untuk memprediksi langkah berikutnya.",
    )
    doc.add_picture(str(fig2), width=Inches(6.75))
    add_caption(doc, "Gambar 2. Skema prediksi one-step-ahead ARIMA pada segmen testing")

    add_body(
        doc,
        "Dua skema tersebut menegaskan bahwa ARIMA memanfaatkan struktur lag, bukan sliding window eksplisit. Prediksi Open, High, Low, dan Close dihasilkan secara terpisah, kemudian digabung sebagai candle OHLC prediksi untuk evaluasi akhir.",
    )
    doc.save(OUT_DOCX)
    return backup


def main():
    fig1 = build_arima_fitting_scheme()
    fig2 = build_arima_prediction_scheme()
    backup = append_to_docx(fig1, fig2)
    print(f"Generated figure: {fig1}")
    print(f"Generated figure: {fig2}")
    print(f"Updated document: {OUT_DOCX}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
