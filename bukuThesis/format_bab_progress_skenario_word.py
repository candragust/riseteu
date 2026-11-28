#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


ROOT = Path(__file__).resolve().parent
SOURCE_DOC = ROOT / "bahan" / "progres_BAba Progress PEnelitian dan Skenario pengujian_updated.docx"
OUTPUT_J = ROOT / "Progres_bab_progress_penelitian.docx"
OUTPUT_K = ROOT / "Progres_bab_skenario_pengujian.docx"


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


def set_run_font(run, font_name: str, size_pt: float) -> None:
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
    run.font.size = Pt(size_pt)


def normalize_document_fonts(doc: Document, font_name: str = "Times New Roman") -> None:
    style_specs = {
        "Normal": (12, None),
        "Heading 1": (14, True),
        "Heading 2": (12, True),
        "Heading 3": (12, True),
        "List Number": (12, None),
        "List Paragraph": (12, None),
        "Caption": (11, None),
    }
    for style_name, (size_pt, bold) in style_specs.items():
        if style_name in doc.styles:
            set_style_font(doc.styles[style_name], font_name, size_pt, bold=bold)

    for para in doc.paragraphs:
        if para.style.name == "Heading 1":
            size_pt = 14
        else:
            size_pt = 12
        for run in para.runs:
            set_run_font(run, font_name, size_pt)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        set_run_font(run, font_name, 10)


def add_paragraph(
    doc: Document,
    text: str,
    *,
    style: str = "Normal",
    align: WD_ALIGN_PARAGRAPH | None = WD_ALIGN_PARAGRAPH.JUSTIFY,
    bold: bool = False,
) -> None:
    para = doc.add_paragraph(style=style)
    run = para.add_run(text)
    run.bold = bold
    if align is not None:
        para.alignment = align


def add_table(doc: Document, rows: list[list[str]], caption: str) -> None:
    add_paragraph(doc, caption, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True)
    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    header = table.rows[0].cells
    for idx, value in enumerate(rows[0]):
        header[idx].text = value
        header[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for para in header[idx].paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.bold = True

    for row in rows[1:]:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value
            cells[idx].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cells[idx].paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER


def source_tables() -> tuple[list[list[str]], list[list[str]]]:
    source = Document(SOURCE_DOC)

    def extract(table) -> list[list[str]]:
        return [[cell.text.replace("\n", " ").strip() for cell in row.cells] for row in table.rows]

    progress_rows = extract(source.tables[0])
    scenario_rows = extract(source.tables[1])

    for row in progress_rows[1:]:
        if row[0] == "Data dan EDA":
            row[2] = (
                "Pada tahap progress ini, implementasi komparatif yang lengkap baru difokuskan pada timeframe 4H. "
                "Tahap berikutnya adalah mengolah timeframe 1D terlebih dahulu dengan baseline OHLC-only agar protokolnya konsisten dengan 4H, "
                "sebelum integrasi fitur tambahan diposisikan sebagai pengembangan lanjutan."
            )

    for row in scenario_rows[1:]:
        if row[0] == "Feature Engineering Lanjutan":
            row[1] = (
                "RSI, MACD, dan ATR direncanakan sebagai tahap eksperimen lanjutan setelah baseline OHLC-only mapan, "
                "termasuk setelah pengujian awal pada timeframe 1D dengan input OHLC-only selesai dikonsolidasikan."
            )
        if row[0] == "Timeframe Utama":
            row[1] = (
                "4H sebagai fokus implementasi komparatif saat ini; 1D dipertahankan sebagai tahap lanjutan yang akan "
                "diproses terlebih dahulu dengan baseline OHLC-only sebelum perluasan fitur."
            )

    return progress_rows, scenario_rows


def build_progress_doc(progress_rows: list[list[str]]) -> Document:
    doc = Document()

    add_paragraph(doc, "J. PROGRESS PENELITIAN / CAPAIAN PENELITIAN", style="Heading 1", align=None)
    add_paragraph(
        doc,
        "Bab ini merangkum capaian penelitian yang benar-benar telah terealisasi pada workspace aktif penelitian. Fokus progress saat ini tidak lagi berada pada tahap perumusan konsep, melainkan pada implementasi baseline statistik ARIMA, pengembangan model FLF-LSTM dan FLF-BiLSTM, optimasi hyperparameter, serta evaluasi komparatif pada skenario utama yang sudah memiliki artefak hasil lengkap.",
    )
    add_paragraph(
        doc,
        "Dengan posisi tersebut, progress penelitian dapat dikatakan telah melewati tahap desain awal dan masuk ke tahap implementasi-komparatif. Hal yang masih tersisa terutama berkaitan dengan konsolidasi dokumen tesis, perluasan eksperimen pada timeframe 1D dengan baseline data OHLC-only, serta finalisasi feature engineering indikator teknikal agar seluruh ruang lingkup tesis selaras dengan hasil implementasi aktual.",
    )

    add_paragraph(doc, "a. Ringkasan Capaian Penelitian", style="Heading 2", align=None)
    add_table(doc, progress_rows, "Tabel 1. Ringkasan capaian penelitian pada tahap progress.")
    add_paragraph(
        doc,
        "Tabel 1 menunjukkan bahwa komponen inti penelitian sudah tersedia secara substansial. Proposal, EDA, uji stasioneritas, baseline ARIMA, pipeline FLF-BiLSTM, pipeline FLF-LSTM, tuning hyperparameter, dan report komparatif utama semuanya telah sampai pada status selesai. Dengan demikian, penelitian ini sudah memiliki dasar empiris yang cukup untuk membangun pembahasan hasil secara akademik.",
    )

    add_paragraph(doc, "b. Capaian Utama dan Interpretasi", style="Heading 2", align=None)
    numbered_points = [
        "Baseline statistik ARIMA sudah terimplementasi sebagai empat model univariat untuk Open, High, Low, dan Close, lengkap dengan seleksi orde berbasis AIC pada data latih tiap fold.",
        "Pipeline FLF-BiLSTM telah berjalan lengkap, mulai dari persiapan data, tuning hyperparameter bertahap, evaluasi walk-forward, sampai pelaporan hasil komparatif.",
        "Pipeline FLF-LSTM sebagai pembanding utama juga telah mencapai konfigurasi operasional yang stabil dan menghasilkan performa agregat terbaik pada skenario komparatif utama.",
        "Report perbandingan tiga model pada skema walk-forward 72 bulan train dan 1 bulan test untuk fold 17-21 telah tersedia, sehingga status penelitian saat ini bukan lagi hipotesis desain, tetapi sudah berupa hasil eksperimen yang dapat dipertanggungjawabkan.",
    ]
    for point in numbered_points:
        add_paragraph(doc, point, style="List Number")

    add_paragraph(
        doc,
        "Secara interpretatif, capaian tersebut menunjukkan bahwa penelitian telah berhasil membangun tiga jalur eksperimen yang saling melengkapi: baseline statistik yang interpretatif, model deep learning satu arah berbasis FLF, dan model deep learning dua arah berbasis FLF. Ini merupakan capaian penting untuk level progres tesis karena memungkinkan evaluasi komparatif yang adil antar keluarga metode yang berbeda.",
    )

    add_paragraph(doc, "c. Pekerjaan Tersisa dan Arah Lanjut", style="Heading 2", align=None)
    add_paragraph(
        doc,
        "Walaupun progress implementasi utama sudah kuat, masih ada beberapa pekerjaan yang perlu diselesaikan agar tesis mencapai bentuk final yang lebih utuh. Pertama, harmonisasi seluruh dokumen bab perlu disesuaikan dengan hasil eksperimen aktual, terutama agar klaim di proposal tidak melampaui artefak yang benar-benar telah selesai dijalankan. Kedua, perluasan skenario 1D masih harus dikonsolidasikan bila ingin tetap dipertahankan sebagai bagian hasil utama, dan arah terdekatnya adalah memproses timeframe 1D terlebih dahulu dengan baseline OHLC-only agar pembanding antar timeframe tetap konsisten. Ketiga, integrasi indikator RSI, MACD, dan ATR masih lebih tepat diposisikan sebagai penguatan lanjutan atau keterbatasan penelitian pada tahap progres ini.",
    )
    add_paragraph(
        doc,
        "Dengan demikian, status progress penelitian saat ini paling tepat dinyatakan sebagai: fase implementasi inti dan evaluasi komparatif utama telah selesai, sedangkan fase finalisasi, perluasan eksperimen, dan harmonisasi narasi tesis masih berlangsung.",
    )

    normalize_document_fonts(doc)
    return doc


def build_scenario_doc(scenario_rows: list[list[str]]) -> Document:
    doc = Document()

    add_paragraph(doc, "K. SKENARIO PENGUJIAN", style="Heading 1", align=None)
    add_paragraph(
        doc,
        "Bab ini menjelaskan skenario pengujian yang telah digunakan pada tahap progres penelitian. Penekanan utama diberikan pada fairness antar model, keterlacakan protokol evaluasi temporal, serta relevansi skenario terhadap kondisi pasar terbaru. Karena penelitian ini membandingkan ARIMA, FLF-LSTM, dan FLF-BiLSTM, maka skenario pengujian harus dibaca bukan sekadar sebagai variasi eksperimen, tetapi sebagai kerangka evaluasi yang menentukan kekuatan klaim komparatif penelitian.",
    )

    add_paragraph(doc, "a. Prinsip Umum Skenario Pengujian", style="Heading 2", align=None)
    add_paragraph(
        doc,
        "Skenario pengujian utama pada tahap progress ini dipilih berdasarkan tiga prinsip. Pertama, seluruh model dibandingkan pada horizon train-test yang sama agar hasilnya fair. Kedua, skenario harus merepresentasikan kondisi pasar terbaru yang masih relevan bagi penggunaan operasional. Ketiga, skenario harus memiliki artefak hasil yang lengkap sehingga dapat dipertanggungjawabkan dalam pembahasan tesis.",
    )
    add_paragraph(
        doc,
        "Dalam konteks tersebut, skema walk-forward fixed 72 bulan data latih dan 1 bulan data uji dipakai sebagai skenario utama. Pilihan 72 bulan tidak diklaim sebagai horizon train yang terbukti paling optimal secara universal, tetapi sebagai keputusan desain evaluasi yang rasional karena menyediakan konteks historis yang cukup panjang bagi model deep learning dan tetap menjaga kesetaraan protokol antar model. Horizon uji 1 bulan juga dipilih sebagai kompromi yang lebih stabil dibanding horizon yang terlalu pendek, sekaligus masih cukup dekat dengan rezim pasar terbaru.",
    )
    add_paragraph(
        doc,
        "Untuk tahap lanjutan pada timeframe 1D, arah pengujiannya juga direncanakan mengikuti prinsip yang sama, yaitu memulai dari baseline OHLC-only terlebih dahulu. Strategi ini penting agar perbandingan 4H dan 1D nanti tidak langsung tercampur oleh efek feature engineering, sehingga kontribusi perbedaan timeframe dapat dibaca secara lebih bersih.",
    )
    add_paragraph(
        doc,
        "Fokus pembahasan hasil kemudian diletakkan pada fold 17-21 agar evaluasi merepresentasikan rezim pasar terbaru. Batas interpretasi ini penting: hasil utama paling tepat dibaca sebagai evaluasi komparatif pada lima fold terakhir skenario walk-forward 72 bulan / 1 bulan, bukan sebagai klaim tunggal untuk seluruh histori pasar.",
    )

    add_paragraph(doc, "b. Variasi Skenario yang Sudah Digunakan", style="Heading 2", align=None)
    add_table(doc, scenario_rows, "Tabel 1. Variasi skenario pengujian yang telah digunakan pada tahap progress.")
    add_paragraph(
        doc,
        "Dari seluruh variasi pada Tabel 1, skenario S3 diposisikan sebagai skenario utama karena menjadi titik temu terbaik antara fairness protokol, kelengkapan artefak, dan relevansi operasional. Skenario S1 dan S2 berfungsi sebagai pendukung metodologi untuk proses tuning, sedangkan S4 dan S5 lebih tepat dibaca sebagai perluasan penelitian yang sudah dimulai namun belum difinalkan sebagai hasil utama tesis. Secara khusus, S4 bukan sekadar kesiapan data 1D, tetapi juga menjadi landasan untuk pengolahan lanjutan timeframe 1D menggunakan input OHLC-only sebelum penelitian diperluas ke fitur tambahan.",
    )

    add_paragraph(doc, "c. Metrik Evaluasi", style="Heading 2", align=None)
    add_paragraph(
        doc,
        "Model dievaluasi menggunakan MAE dan MAE(pips) sebagai metrik utama. Dalam konteks forex, MAE(pips) diprioritaskan karena mempertahankan proporsi error asli sekaligus membuat besarnya deviasi lebih mudah dipahami dalam satuan yang lazim digunakan pada pasar valuta asing. Dengan demikian, model terbaik pada penelitian ini ditentukan terutama oleh kualitas error agregat dalam pips.",
    )
    add_paragraph(
        doc,
        "Untuk FLF-LSTM dan FLF-BiLSTM, evaluasi dilengkapi dengan squared correlation (corr2) dan directional accuracy body candle. Corr2 digunakan untuk membaca tingkat kesesuaian pola antara prediksi dan data aktual, sedangkan directional accuracy digunakan untuk membaca ketepatan arah perubahan body candle. Keduanya berfungsi sebagai metrik pendukung, bukan pengganti MAE(pips) sebagai metrik utama.",
    )
    add_paragraph(
        doc,
        "Pada baseline ARIMA, evaluasi model selection dilakukan dengan order search berbasis AIC pada data latih, dengan BIC dicatat sebagai ukuran pendukung kompleksitas model. Di luar metrik inti tersebut, skenario pengujian pada tahap progress ini juga dilengkapi analisis konvergensi, overfitting, dan diagnostik residual untuk memperkaya interpretasi hasil.",
    )

    add_paragraph(doc, "d. Catatan Metodologis dan Batas Interpretasi", style="Heading 2", align=None)
    add_paragraph(
        doc,
        "Perlu dicatat bahwa hasil pada tahap progress ini lebih tepat diposisikan sebagai evaluasi komparatif operasional dengan protokol yang sama antar model. Meskipun pendekatan ini cukup kuat untuk menunjukkan arah keunggulan model, penguatan lanjutan tetap dapat dilakukan pada tesis final, misalnya dengan memperluas jumlah fold evaluasi, menambah uji signifikansi statistik, atau memisahkan validation dan test secara lebih ketat pada pipeline deep learning.",
    )
    add_paragraph(
        doc,
        "Dengan batas interpretasi tersebut, skenario pengujian penelitian ini sudah memadai untuk mendukung klaim utama bahwa model berbasis Forex Loss Function layak dibandingkan secara adil dengan baseline ARIMA, dan bahwa skenario walk-forward 72 bulan / 1 bulan pada fold 17-21 merupakan basis evaluasi utama yang paling siap dipertanggungjawabkan pada tahap progres ini.",
    )

    normalize_document_fonts(doc)
    return doc


def main() -> None:
    progress_rows, scenario_rows = source_tables()

    progress_doc = build_progress_doc(progress_rows)
    progress_doc.save(OUTPUT_J)

    scenario_doc = build_scenario_doc(scenario_rows)
    scenario_doc.save(OUTPUT_K)

    print(OUTPUT_J.resolve())
    print(OUTPUT_K.resolve())


if __name__ == "__main__":
    main()
