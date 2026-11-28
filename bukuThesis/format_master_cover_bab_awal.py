#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parent
DEFAULT_DOC = ROOT / "master_buku_progres_tesis.docx"


def normalize(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\t", " ").split())


def find_first(doc: Document, target: str) -> Paragraph:
    needle = normalize(target)
    for p in doc.paragraphs:
        if normalize(p.text) == needle:
            return p
    raise ValueError(f"Tidak menemukan paragraf: {target}")


def find_first_any(doc: Document, targets: list[str]) -> Paragraph:
    for target in targets:
        try:
            return find_first(doc, target)
        except ValueError:
            continue
    raise ValueError(f"Tidak menemukan salah satu paragraf: {targets}")


def paragraph_index(doc: Document, paragraph: Paragraph) -> int:
    for i, p in enumerate(doc.paragraphs):
        if p._p is paragraph._p:
            return i
    raise ValueError("Paragraph tidak ditemukan di dokumen.")


def find_blank_after(doc: Document, anchor: Paragraph, max_scan: int = 5) -> Paragraph | None:
    paragraphs = doc.paragraphs
    idx = paragraph_index(doc, anchor)
    for p in paragraphs[idx + 1 : idx + 1 + max_scan]:
        if not normalize(p.text):
            return p
    return None


def insert_paragraph_after(paragraph: Paragraph, text: str = "", style: str | None = None) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        new_para.style = style
    if text:
        new_para.add_run(text)
    return new_para


def set_paragraph(paragraph: Paragraph, text: str | None = None, style: str | None = None) -> None:
    if text is not None:
        paragraph.text = text
    if style:
        paragraph.style = style


def format_cover(doc: Document) -> None:
    cover_label = find_first_any(doc, ["PROPOSAL TESIS", "PROGRES TESIS"])
    set_paragraph(cover_label, "PROGRES TESIS", "Normal")
    cover_label.alignment = WD_ALIGN_PARAGRAPH.CENTER

    name_para = find_first_any(doc, ["CANDRA E AGUSTINUS NRP. 1225800007", "CANDRA E AGUSTINUS"])
    set_paragraph(name_para, "CANDRA E AGUSTINUS", "Normal")
    name_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    try:
        nrp_para = find_first(doc, "NRP. 1225800007")
    except ValueError:
        nrp_para = find_blank_after(doc, name_para)
        if nrp_para is None:
            nrp_para = insert_paragraph_after(name_para)
    set_paragraph(nrp_para, "NRP. 1225800007", "Normal")
    nrp_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    advisors_label = find_first(doc, "DOSEN PEMBIMBING:")
    advisors_label.alignment = WD_ALIGN_PARAGRAPH.CENTER

    advisors_para = find_first_any(
        doc,
        [
            "Dr. Ferry Astika Saputra, S.T., MSc. Prof. Iwan Syarif ,S.Kom., M.Kom., MSc., Ph.D",
            "Dr. Ferry Astika Saputra, S.T., MSc. Prof. Iwan Syarif, S.Kom., M.Kom., MSc., Ph.D.",
        ],
    )
    set_paragraph(
        advisors_para,
        "Dr. Ferry Astika Saputra, S.T., MSc.\nProf. Iwan Syarif, S.Kom., M.Kom., MSc., Ph.D.",
        "Normal",
    )
    advisors_para.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for text in [
        "PROGRAM STUDI MAGISTER TERAPAN",
        "TEKNIK INFORMATIKA DAN KOMPUTER",
        "PROGRAM PASCASARJANA TEKNOLOGI REKAYASA POLITEKNIK ELEKTRONIKA NEGERI SURABAYA",
        "2025",
    ]:
        p = find_first(doc, text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def format_bab_awal(doc: Document) -> None:
    heading_updates = [
        ("JUDUL TESIS", "A. JUDUL TESIS", "Heading 1"),
        ("LATAR BELAKANG", "B. LATAR BELAKANG", "Heading 1"),
        ("PERMASALAHAN", "C. RUMUSAN MASALAH / PERMASALAHAN", "Heading 1"),
        ("Tujuan Penelitian", "D. TUJUAN PENELITIAN / TUJUAN TESIS", "Heading 1"),
        ("Manfaat Penelitian", "E. MANFAAT / KONTRIBUSI PENELITIAN", "Heading 1"),
        ("BATASAN MASALAH", "Batasan Masalah", "Heading 2"),
        ("KONTRIBUSI TESIS", "Kontribusi Penelitian", "Heading 2"),
        ("PENELITIAN SEBELUMNYA", "F. PENELITIAN TERKAIT", "Heading 1"),
        ("TEORI PENDUKUNG", "G. TEORI PENUNJANG / LANDASAN TEORI", "Heading 1"),
    ]
    for old_text, new_text, style in heading_updates:
        p = find_first_any(doc, [old_text, new_text])
        set_paragraph(p, new_text, style)
        p.alignment = None

    for text in [
        "Kontribusi Akademik",
        "Kontribusi Metodologis",
        "Kontribusi Praktis",
        "Sintesis dan Celah Penelitian",
    ]:
        p = find_first(doc, text)
        p.style = "Heading 3"
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    normal_targets = [
        "Forex Time-Series Forecasting Using Deep Learning Models: FLF-LSTM and FLF-BiLSTM",
        "Bagaimana perbandingan performa antar model ARIMA, FLF-LSTM BiDirectional LSTM dalam memprediksi harga EUR/USD berdasarkan candle OHLC?",
        "Bagaimana perbandingan kinerja ARIMA, FLF-LSTM dan FLF-BiLSTM pada dua timeframe (H4 dan 1D)?",
        "Bagaimana konfigurasi hiperparameter dan regularisasi yang optimal untuk meningkatkan performa model FLF-LSTM dan FLF-BiLSTM?",
        "Bagaimana pengaruh penambahan indikator teknikal (RSI, MACD, ATR) terhadap akurasi prediksi model?",
        "Mengembangkan model ARIMA, FLF-LSTM dan FLF-BiLSTM untuk memprediksi candle OHLC pasangan EUR/USD.",
        "Menyusun konfigurasi hiperparameter dan skema regularisasi yang optimal untuk model FLF-LSTM dan FLF-BiLSTM.",
        "Mengevaluasi performa ARIMA,FLF-LSTM dan FLF-BiLSTM pada dua timeframe, yaitu 4H dan 1D.",
        "Membandingkan kinerja ARIMA, FLF-LSTM dan FLF-BiLSTM berdasarkan metrik MAE, MAE (pips), dan squared correlation.",
        "Menganalisis pengaruh penambahan indikator teknikal (RSI dan MACD) terhadap akurasi dan directional accuracy prediksi.",
    ]
    for text in normal_targets:
        p = find_first(doc, text)
        p.style = "Normal"

    # Background paragraphs should read as normal prose, not as a list.
    for text in [
        "Peramalan harga valuta asing (foreign exchange/forex) dalam format candlestick OHLC (Open, High, Low, Close) merupakan tantangan karena deret waktunya volatil dan berdinamika kompleks, sehingga prediksi membutuhkan model yang mampu menangkap pola temporal sekaligus menjaga realisme struktur candlestick[1]. Dalam studi prediksi forex, model statistik klasik masih digunakan sebagai baseline pembanding untuk mengukur peningkatan kinerja pendekatan baru. Ahmed et al. (2020) melaporkan bahwa FLF-LSTM menghasilkan error lebih rendah dibanding ARIMA dan FB Prophet pada prediksi OHLC EUR/USD; ARIMA merupakan baseline terdekat, sedangkan FB Prophet berkinerja lebih rendah[1]. Temuan ini mengindikasikan bahwa pendekatan deep learning dapat memberikan kinerja yang lebih baik dibanding baseline statistik pada konteks prediksi OHLC.",
        "Meskipun model deep learning seperti LSTM banyak diadopsi pada prediksi pasar finansial untuk memodelkan ketergantungan temporal dan pola non-linear, pengembangan performa tidak hanya ditentukan oleh arsitektur, tetapi juga oleh strategi hibrida dan rekayasa metode pada berbagai instrumen finansial [2], [3], [4], [5]. Tantangan spesifik pada prediksi OHLC adalah menjaga konsistensi struktur candlestick: optimasi dengan loss function standar seperti Mean Squared Error (MSE) cenderung memperlakukan komponen OHLC secara terpisah sehingga prediksi candlestick yang kurang valid. Untuk menjawab keterbatasan ini, Forex Loss Function (FLF) diusulkan sebagai modifikasi terhadap MSE dengan memasukkan karakteristik struktural candlestick dan relasi OHLC, sehingga pelatihan tidak hanya menekan error numerik tetapi juga mendorong validitas struktur prediksi [1].",
        "Namun, pengujian FLF masih membuka peluang pengembangan pada arsitektur sekuens yang lebih kaya konteks, khususnya Bidirectional LSTM (BiLSTM), yang berpotensi menghasilkan representasi sekuens lebih komprehensif dibanding LSTM satu arah. Oleh karena itu, penelitian ini berfokus pada evaluasi komparatif FLF-LSTM dan FLF-BiLSTM untuk prediksi candlestick OHLC pasangan EUR/USD pada dua timeframe (4H dan 1D), serta menganalisis dampak penambahan indikator teknikal (RSI dan MACD). Dengan demikian, penelitian ini diharapkan memperkuat bukti empiris terkait efektivitas structure-aware loss dan kontribusi arsitektur bidirectional dalam meningkatkan akurasi sekaligus konsistensi prediksi OHLC pada data forex [1], [5].",
    ]:
        p = find_first(doc, text)
        p.style = "Normal"


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapikan cover dan bab awal dokumen master progres tesis.")
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--backup", action="store_true")
    args = parser.parse_args()

    if args.backup:
        backup_path = args.doc.with_suffix(".before_cover_format.docx")
        if not backup_path.exists():
            shutil.copy2(args.doc, backup_path)

    doc = Document(args.doc)
    format_cover(doc)
    format_bab_awal(doc)
    doc.save(args.doc)
    print(args.doc.resolve())


if __name__ == "__main__":
    main()
