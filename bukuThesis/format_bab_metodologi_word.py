#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "bahan" / "progress_bab-metodologiPenelitian_updated.docx"
DEFAULT_OUTPUT = ROOT / "Progres_bab_metodologi.docx"


def normalize(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\t", " ").split())


def paragraph_index(doc: Document, paragraph: Paragraph) -> int:
    for i, p in enumerate(doc.paragraphs):
        if p._p is paragraph._p:
            return i
    raise ValueError("Paragraph tidak ditemukan.")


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


def set_text_style(paragraph: Paragraph, text: str, style: str) -> None:
    paragraph.text = text
    paragraph.style = style
    paragraph.alignment = None


def insert_paragraph_before(paragraph: Paragraph, text: str, style: str) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addprevious(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    new_para.text = text
    new_para.style = style
    new_para.alignment = None
    return new_para


def remove_paragraph(paragraph: Paragraph) -> None:
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def replace_paragraph_text(paragraph: Paragraph, text: str, style: str | None = None) -> None:
    paragraph.text = text
    if style:
        paragraph.style = style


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


def trim_before_metodologi(doc: Document) -> None:
    heading = find_first(doc, "METODOLOGI PENELITIAN")
    idx = paragraph_index(doc, heading)
    for p in list(doc.paragraphs[:idx]):
        remove_paragraph(p)


def normalize_body_styles(doc: Document) -> None:
    for p in doc.paragraphs:
        if p.style.name == "Normal (Web)":
            p.style = "Normal"
        if p.style.name == "List Paragraph" and normalize(p.text):
            p.style = "Normal"


def normalize_document_fonts(doc: Document, font_name: str = "Times New Roman") -> None:
    style_specs = {
        "Normal": (12, None),
        "Heading 1": (14, True),
        "Heading 2": (12, True),
        "Heading 3": (12, True),
        "Heading 1 Char": (14, True),
        "Heading 2 Char": (12, True),
        "Heading 3 Char": (12, True),
        "List Number": (12, None),
        "List Paragraph": (12, None),
        "Caption": (11, None),
        "Title": (14, True),
        "Subtitle": (12, None),
    }
    for style_name, (size_pt, bold) in style_specs.items():
        if style_name in doc.styles:
            set_style_font(doc.styles[style_name], font_name, size_pt, bold=bold)

    def paragraph_font_size(paragraph: Paragraph) -> float:
        if paragraph.style.name == "Heading 1":
            return 14
        return 12

    for para in doc.paragraphs:
        if para.style.name == "Normal" and normalize(para.text):
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for run in para.runs:
            set_run_font(run, font_name, paragraph_font_size(para))

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    if para.text.strip():
                        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in para.runs:
                        set_run_font(run, font_name, 10)


def sanitize_docx_font_tokens(path: Path, old_font: str = "Calibri", new_font: str = "Times New Roman") -> None:
    with ZipFile(path, "r") as zin:
        blobs = {item.filename: zin.read(item.filename) for item in zin.infolist()}

    for name in ("word/document.xml", "word/styles.xml"):
        if name in blobs:
            text = blobs[name].decode("utf-8")
            text = text.replace(f'"{old_font}"', f'"{new_font}"')
            blobs[name] = text.encode("utf-8")

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zout:
        for name, data in blobs.items():
            zout.writestr(name, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Siapkan format bab metodologi dalam DOCX terpisah.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    shutil.copy2(args.input, args.output)
    doc = Document(args.output)

    trim_before_metodologi(doc)
    normalize_body_styles(doc)

    metodologi = find_first(doc, "METODOLOGI PENELITIAN")
    set_text_style(metodologi, "H. METODOLOGI PENELITIAN / DESAIN SISTEM", "Heading 1")

    intro_anchor = doc.paragraphs[1]
    insert_paragraph_before(intro_anchor, "a. Objek Penelitian", "Heading 2")

    data_heading = find_first(doc, "Data dan Sumber Data")
    set_text_style(data_heading, "b. Data dan Sumber Data", "Heading 2")

    eda_heading = find_first(doc, "Eksploratory Data Analysis")
    insert_paragraph_before(eda_heading, "c. Tahapan Penelitian / Alur Sistem", "Heading 2")
    set_text_style(eda_heading, "Eksploratory Data Analysis", "Heading 3")

    station_heading = find_first(doc, "Uji Stasioneritas")
    station_heading.style = "Heading 3"
    station_heading.alignment = None

    tahapan_heading = find_first(doc, "Tahapan Penelitian")
    set_text_style(tahapan_heading, "Tahapan Penelitian", "Heading 3")

    optimasi_heading = find_first(doc, "Optimasi Hyperparameter")
    insert_paragraph_before(optimasi_heading, "d. Metode / Algoritma / Instrumen", "Heading 2")
    set_text_style(optimasi_heading, "Optimasi Hyperparameter", "Heading 3")

    arsitektur_heading = find_first(doc, "Arsitektur Model")
    set_text_style(arsitektur_heading, "Arsitektur Model", "Heading 3")

    diagram_heading = find_first(doc, "Diagram kerangka kerja")
    set_text_style(diagram_heading, "Diagram Kerangka Kerja", "Heading 3")

    eval_anchor = find_first(
        doc,
        "Pada P5 – Output & Evaluation, sistem menghasilkan prediksi OHLC satu langkah ke depan dan mengevaluasi kinerja menggunakan MAE dan MAE(pips) sebagai metrik utama untuk seluruh model. Untuk model FLF, evaluasi dilengkapi dengan squared correlation (corr²) dan directional accuracy (DA) sebagai analisis tambahan. Skenario evaluasi komparatif utama menggunakan walk-forward fixed dengan 72 bulan data latih dan 1 bulan data uji, dan ringkasan hasil difokuskan pada lima fold terakhir agar mencerminkan rezim pasar terbaru yang lebih relevan secara operasional.",
    )
    insert_paragraph_before(eval_anchor, "e. Analisis / Evaluasi", "Heading 2")

    # Paragraph 81 in the source was accidentally styled as Heading 2 although it is body text.
    fairness_para = find_first(
        doc,
        "Untuk menjaga fairness antar model, skenario evaluasi komparatif utama menggunakan walk-forward fixed dengan 72 bulan data latih dan 1 bulan data uji. Ringkasan hasil perbandingan difokuskan pada lima fold terakhir, yaitu fold 17 sampai fold 21, agar mencerminkan rezim pasar terbaru yang lebih relevan secara operasional. Oleh karena itu, hasil pada skema ini ditafsirkan sebagai kinerja model pada periode pasar terbaru, bukan sebagai satu-satunya estimasi performa pada seluruh horizon historis.",
    )
    fairness_para.style = "Normal"
    fairness_para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    replace_paragraph_text(
        find_contains(doc, "Penelitian ini bersifat eksperimental dengan pendekatan quantitative and comparative modeling."),
        "Penelitian ini bersifat eksperimental dengan pendekatan quantitative and comparative modeling. Tiga jalur model digunakan, yaitu ARIMA sebagai baseline statistik, FLF-LSTM (unidirectional), dan FLF-BiLSTM (bidirectional), dengan FLF-LSTM dan FLF-BiLSTM dilatih menggunakan Forex Loss Function (FLF). Rancangan penelitian mencakup analisis pada multi-timeframe 4H dan 1D, namun eksperimen komparatif utama yang telah selesai dan siap dipertanggungjawabkan pada tahap progres ini dipusatkan pada timeframe 4H.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Tahapan utama penelitian mencakup pengumpulan data, preprocessing dan exploratory data analysis"),
        "Tahapan utama penelitian mencakup pengumpulan data, preprocessing dan exploratory data analysis, uji stasioneritas, pembentukan baseline OHLC-only, optimasi hyperparameter dan regularisasi, seleksi orde ARIMA, pelatihan model, serta evaluasi performa berbasis walk-forward. Setelah baseline komparatif 4H selesai, urutan pengembangan berikutnya diarahkan terlebih dahulu pada pengolahan timeframe 1D dengan input OHLC-only agar perbandingan lintas timeframe tetap bersih sebelum feature engineering lanjutan dimasukkan.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Pada tahap eksperimen saat ini, pembandingan utama dilakukan terlebih dahulu pada baseline OHLC-only"),
        "Pada tahap eksperimen saat ini, pembandingan utama dilakukan terlebih dahulu pada baseline OHLC-only agar kemampuan dasar masing-masing model dapat diamati secara adil tanpa tercampur pengaruh fitur turunan. Setelah baseline 4H ini mapan, tahap lanjutan yang paling dekat adalah memproses timeframe 1D terlebih dahulu dengan baseline OHLC-only yang sama. Baru setelah protokol lintas timeframe tersebut konsisten, penambahan RSI(14), MACD(12,26,9), dan ATR(14) diposisikan sebagai feature engineering lanjutan. Pada model FLF, parameter lambda dan sigma diperlakukan sebagai hyperparameter fungsi loss yang dioptimasi bersama hyperparameter training lainnya.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Walaupun data tersedia pada timeframe 4H dan 1D, evaluasi komparatif yang telah berjalan penuh"),
        "Walaupun data tersedia pada timeframe 4H dan 1D, evaluasi komparatif yang telah berjalan penuh untuk ARIMA, FLF-LSTM, dan FLF-BiLSTM pada saat penulisan ini berfokus pada timeframe 4H. Timeframe 1D tetap dipertahankan sebagai tahap lanjutan, dan arahnya sudah ditetapkan secara eksplisit: pengolahan dimulai terlebih dahulu dengan baseline OHLC-only agar hasil 1D nantinya dapat dibandingkan secara metodologis dengan hasil 4H tanpa bias tambahan dari feature engineering.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Gambar 5 menunjukkan kerangka sistem penelitian untuk peramalan candlestick EUR/USD berbasis ARIMA, FLF-LSTM, dan FLF-BiLSTM."),
        "Gambar 5 menunjukkan kerangka sistem penelitian untuk peramalan candlestick EUR/USD berbasis ARIMA, FLF-LSTM, dan FLF-BiLSTM. Pada tahap Input, sistem menerima deret waktu harga EUR/USD dalam bentuk OHLC. Walaupun rancangan penelitian mencakup timeframe 4H dan 1D, implementasi komparatif utama pada tahap progres ini difokuskan pada timeframe 4H. Tahap P1 melakukan EDA dan preprocessing untuk audit integritas data, penyelarasan waktu, dan normalisasi yang diperlukan agar deret harga konsisten secara kronologis. Tahap P2 menerapkan strategi bertahap, yaitu baseline OHLC-only terlebih dahulu, kemudian pengolahan 1D dengan baseline OHLC-only yang sama sebagai perluasan terdekat, dan setelah itu barulah penambahan RSI, MACD, dan ATR sebagai skenario feature engineering lanjutan. Tahap P3 membentuk pasangan input-target menggunakan mekanisme sliding window dengan panjang jendela W sehingga setiap sampel masukan berupa urutan beberapa candlestick historis yang digunakan untuk memprediksi candlestick berikutnya.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Strategi yang digunakan adalah prosedur grid search bertahap atau stage-wise sequential grid search."),
        "Strategi yang digunakan adalah prosedur grid search bertahap. Jika frasa stage-wise sequential grid search tetap dipakai pada naskah, frasa tersebut harus dipahami hanya sebagai label deskriptif prosedur, bukan sebagai nama algoritma baku tunggal yang memiliki satu paper pencetus tertentu. Pada setiap tahap, satu kelompok hyperparameter diuji dengan kelompok hyperparameter lain dipertahankan pada konfigurasi terbaik sementara dari tahap sebelumnya. Rancangan ini dipilih untuk menjaga transparansi proses seleksi dan mengendalikan beban komputasi, karena pencarian grid penuh atas seluruh kombinasi akan menghasilkan ruang eksperimen yang terlalu besar. Oleh karena itu, hasil tuning pada penelitian ini diinterpretasikan sebagai konfigurasi yang lebih baik dalam ruang kandidat yang didefinisikan, bukan sebagai bukti bahwa konfigurasi tersebut merupakan optimum global.",
        "Normal",
    )
    replace_paragraph_text(
        find_contains(doc, "Pada P5"),
        "Pada P5 - Output & Evaluation, sistem menghasilkan prediksi OHLC satu langkah ke depan dan mengevaluasi kinerja menggunakan MAE dan MAE(pips) sebagai metrik utama untuk seluruh model. MAE dipakai untuk membaca besarnya error absolut rata-rata, sedangkan MAE(pips) dipertahankan sebagai metrik utama karena lebih mudah diinterpretasikan pada domain forex. Untuk model FLF, evaluasi dilengkapi dengan squared correlation (corr2) dan directional accuracy (DA) sebagai analisis tambahan. Corr2 dipakai untuk membaca tingkat kesesuaian pola antara prediksi dan data aktual, sedangkan directional accuracy dipakai untuk membaca ketepatan arah body candle. Dengan demikian, evaluasi pada penelitian ini tidak hanya menilai kedekatan angka prediksi, tetapi juga menilai kualitas pola dan pembacaan arah candle. Skenario evaluasi komparatif utama menggunakan walk-forward fixed dengan 72 bulan data latih dan 1 bulan data uji, dan ringkasan hasil difokuskan pada lima fold terakhir agar mencerminkan rezim pasar terbaru yang lebih relevan secara operasional. Ketika pengolahan 1D dijalankan pada tahap berikutnya, prinsip evaluasi yang sama dipertahankan dengan memulai dari baseline OHLC-only terlebih dahulu.",
        "Normal",
    )

    normalize_document_fonts(doc)

    doc.save(args.output)
    sanitize_docx_font_tokens(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
