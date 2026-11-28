#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docx.text.paragraph import Paragraph

from merge_progress_master import normalize_document_fonts, sanitize_docx_font_tokens


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "master_buku_progres_tesis_v15.docx"
OUTPUT = ROOT / "master_buku_progres_tesis_v16.docx"


def normalize(text: str) -> str:
    return " ".join(text.replace("\n", " ").replace("\t", " ").split())


def find_exact(doc: Document, target: str) -> Paragraph:
    needle = normalize(target)
    for paragraph in doc.paragraphs:
        if normalize(paragraph.text) == needle:
            return paragraph
    raise ValueError(f"Tidak menemukan paragraf exact: {target}")


def find_contains(doc: Document, snippet: str) -> Paragraph:
    needle = normalize(snippet)
    for paragraph in doc.paragraphs:
        if needle in normalize(paragraph.text):
            return paragraph
    raise ValueError(f"Tidak menemukan paragraf snippet: {snippet}")


def set_run_font(run, font_name: str = "Times New Roman", size_pt: float | None = None) -> None:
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


def stylize_paragraph(paragraph: Paragraph, *, align: WD_ALIGN_PARAGRAPH | None = None, size_pt: float = 12) -> None:
    if align is not None:
        paragraph.alignment = align
    for run in paragraph.runs:
        set_run_font(run, "Times New Roman", size_pt)


def insert_paragraph_before(anchor: Paragraph, text: str, style: str = "Normal", *, align: WD_ALIGN_PARAGRAPH | None = WD_ALIGN_PARAGRAPH.JUSTIFY) -> Paragraph:
    new_p = OxmlElement("w:p")
    anchor._p.addprevious(new_p)
    new_para = Paragraph(new_p, anchor._parent)
    new_para.style = style
    if text:
        new_para.add_run(text)
    size_pt = 12
    if style == "Heading 3":
        size_pt = 12
        align = None
    elif style == "Heading 2":
        size_pt = 13
        align = None
    stylize_paragraph(new_para, align=align, size_pt=size_pt)
    return new_para


def add_table_before(doc: Document, anchor: Paragraph, title: str, headers: list[str], rows: list[list[str]]) -> None:
    title_para = insert_paragraph_before(anchor, title, "Normal", align=WD_ALIGN_PARAGRAPH.CENTER)
    for run in title_para.runs:
        run.bold = True
        set_run_font(run, "Times New Roman", 12)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    anchor._p.addprevious(table._tbl)

    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        cell = header_cells[idx]
        cell.text = header
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for para in cell.paragraphs:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.bold = True
                set_run_font(run, "Times New Roman", 10)

    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cell = cells[idx]
            cell.text = value
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cell.paragraphs:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in para.runs:
                    set_run_font(run, "Times New Roman", 10)


def replace_text(paragraph: Paragraph, text: str, *, align: WD_ALIGN_PARAGRAPH | None = WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    paragraph.text = text
    size_pt = 12 if not paragraph.style.name.startswith("Heading") else 12
    stylize_paragraph(paragraph, align=align if paragraph.style.name == "Normal" else None, size_pt=size_pt)


def insert_d1_sections(doc: Document) -> None:
    anchor_5 = find_exact(doc, "5. Pembahasan Hasil")

    insert_paragraph_before(anchor_5, "4.4 Hasil Pengujian pada Timeframe 1D OHLC", "Heading 3", align=None)
    insert_paragraph_before(
        anchor_5,
        (
            "Untuk menguji konsistensi temuan pada timeframe yang lebih kasar, protokol evaluasi yang sama kemudian "
            "diterapkan pada data EUR/USD 1D dengan input OHLC-only. Skema yang digunakan tetap walk-forward fixed 72 "
            "bulan data latih dan 1 bulan data uji, dengan fokus pelaporan pada lima fold terakhir (fold 17-21) agar "
            "pembacaan hasil tetap sejajar dengan eksperimen utama 4H. Pada tahap ini, konfigurasi final 1D diperoleh "
            "dari tuning bertahap yang tetap mengikuti desain metodologis penelitian: FLF-LSTM menggunakan window 4, "
            "units 128, learning rate 0.0009, lambda 0.9, sigma 0.1, batch 64, dan batas epoch 60, sedangkan "
            "FLF-BiLSTM menggunakan window 6, units 256, learning rate 0.0005, lambda 1.0, sigma 0.05, batch 32, "
            "dan batas epoch 50."
        ),
        "Normal",
    )
    add_table_before(
        doc,
        anchor_5,
        "Tabel 4. Ringkasan hasil pengujian EUR/USD 1D OHLC pada lima fold terakhir.",
        [
            "Model",
            "Mean MAE Avg\n(pips)",
            "Mean Corr2 Avg\nHLC",
            "Mean DA Body\n(%)",
            "Best Fold",
            "Best Fold MAE Avg\n(pips)",
        ],
        [
            ["ARIMA", "40.2983", "0.6019", "43.64", "21", "36.0492"],
            ["FLF-LSTM", "33.2964", "0.6436", "51.74", "19", "30.6734"],
            ["FLF-BiLSTM", "28.5463", "0.6919", "46.36", "21", "24.2658"],
        ],
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Hasil pada Tabel 4 menunjukkan bahwa pada timeframe 1D, FLF-BiLSTM memberikan performa terbaik untuk dua "
            "metrik yang menjadi dasar pembacaan utama, yaitu mean MAE avg 28.5463 pips dan mean corr2 avg HLC 0.6919. "
            "FLF-LSTM berada di posisi kedua dengan mean MAE avg 33.2964 pips dan mean corr2 avg HLC 0.6436, sedangkan "
            "ARIMA tertinggal dengan mean MAE avg 40.2983 pips dan mean corr2 avg HLC 0.6019. Dengan demikian, dua model "
            "berbasis Forex Loss Function tetap mengungguli baseline statistik pada skenario 1D, tetapi arsitektur yang "
            "paling kuat bergeser dari FLF-LSTM pada 4H menjadi FLF-BiLSTM pada 1D."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Directional Accuracy pada 1D menunjukkan pola trade-off yang berbeda, di mana FLF-LSTM mencatat nilai "
            "rata-rata 51.74%, sedikit lebih tinggi dibanding FLF-BiLSTM 46.36% dan ARIMA 43.64%. Namun, sejalan dengan "
            "kehati-hatian interpretasi pada pembahasan 4H, metrik arah pada penelitian ini tetap diposisikan sebagai "
            "metrik pendukung. Oleh karena itu, klaim utama pada 1D tetap bertumpu pada akurasi level/range harga dan "
            "kesesuaian pola HLC, bukan pada kemampuan menghasilkan representasi arah bullish-bearish candle yang sudah "
            "mapan. Artefak report lengkap untuk 1D tetap disimpan pada repo agar dapat diaudit lebih rinci di luar badan "
            "utama dokumen."
        ),
        "Normal",
    )

    anchor_notes = find_exact(doc, "Catatan Pemakaian")
    insert_paragraph_before(anchor_notes, "5.5 Sintesis Hasil 4H dan 1D", "Heading 3", align=None)
    insert_paragraph_before(
        anchor_notes,
        (
            "Jika dibaca lintas timeframe, penelitian ini menunjukkan pola yang lebih bernuansa daripada sekadar memilih "
            "satu arsitektur untuk semua kondisi. Pada skenario utama EUR/USD 4H, FLF-LSTM tetap menjadi model paling "
            "kuat pada level agregat karena unggul pada MAE, lebih konsisten antar fold, dan menunjukkan dinamika "
            "pelatihan yang lebih sehat. Sebaliknya, pada skenario EUR/USD 1D dengan protokol evaluasi yang sama, "
            "FLF-BiLSTM menjadi model terbaik untuk MAE dan corr2. Temuan ini menunjukkan bahwa keunggulan arsitektur "
            "ternyata bersifat kontekstual terhadap granularitas waktu dan karakter data yang diuji, bukan mutlak seragam "
            "pada semua timeframe."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_notes,
        (
            "Walaupun demikian, ada satu pola yang konsisten di kedua timeframe: keluarga model berbasis Forex Loss "
            "Function tetap berada di atas baseline ARIMA untuk pembacaan agregat OHLC. Hal ini memperkuat kontribusi "
            "utama penelitian, yaitu bahwa integrasi FLF pada arsitektur recurrent network layak dipertimbangkan sebagai "
            "pendekatan prediksi multivariat EUR/USD yang lebih adaptif dibanding baseline statistik univariat. Pada saat "
            "yang sama, hasil lintas-timeframe ini juga menegaskan bahwa pengembangan berikutnya tidak cukup berhenti pada "
            "pemilihan arsitektur, tetapi perlu diarahkan pada audit hubungan open-close, penguatan validitas metrik arah, "
            "dan evaluasi feature engineering secara bertahap agar peningkatan performa tidak bercampur dengan terlalu "
            "banyak perubahan desain sekaligus."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_notes,
        (
            "Dengan posisi tersebut, hasil 1D pada buku progres ini lebih tepat dibaca sebagai validasi lintas-timeframe "
            "yang memperkaya kesimpulan 4H, bukan sebagai pengganti skenario utama. Karena itu, pembahasan 4H tetap "
            "menjadi jalur utama argumentasi tesis, sedangkan 1D berfungsi untuk menunjukkan bahwa arah keunggulan model "
            "FLF terhadap baseline statistik tidak hanya terjadi pada satu granularitas waktu."
        ),
        "Normal",
    )


def update_existing_paragraphs(doc: Document) -> None:
    replace_text(
        find_contains(doc, "Oleh karena itu, tindak lanjut yang paling relevan adalah memproses timeframe 1D terlebih dahulu"),
        (
            "Dari sisi praktis, ARIMA tetap berguna sebagai baseline yang mudah diinterpretasikan, dan fakta bahwa ia "
            "masih unggul pada komponen Close menunjukkan bahwa baseline statistik tidak boleh diposisikan sekadar sebagai "
            "pembanding lemah. Penelitian ini juga memiliki keterbatasan yang harus dinyatakan eksplisit, terutama karena "
            "pembahasan utama difokuskan pada lima fold terakhir skema walk-forward 72 bulan / 1 bulan, pada konfigurasi "
            "input OHLC-only, dan pada uji inferensial yang masih bersifat eksploratif akibat ukuran sampel fold yang "
            "kecil. Di samping itu, inspeksi overlay candle menunjukkan adanya problem collapse arah body pada sebagian "
            "keluaran prediksi, sehingga pada tahap ini model lebih aman dibaca sebagai alat bantu estimasi level/range "
            "harga daripada sebagai generator sinyal bullish-bearish candle yang sudah mapan. Oleh karena itu, tindak "
            "lanjut yang paling relevan setelah tahap ini bukan lagi sekadar membuka baseline 1D, melainkan "
            "menyintesiskan temuan 4H dan 1D, melakukan audit khusus terhadap relasi open-close, desain loss, dan langkah "
            "pascaproses prediksi, lalu memperluas pengujian secara bertahap ke feature engineering, uji signifikansi "
            "statistik yang lebih kuat, atau horizon evaluasi yang lebih beragam."
        ),
    )
    replace_text(
        find_contains(doc, "Secara keseluruhan, hasil implementasi, pengujian, dan pembahasan pada bab ini mendukung"),
        (
            "Secara keseluruhan, hasil implementasi, pengujian, dan pembahasan pada skenario utama 4H mendukung "
            "kesimpulan bahwa penelitian berhasil membangun tiga jalur eksperimen yang saling melengkapi: baseline "
            "statistik ARIMA, FLF-BiLSTM, dan FLF-LSTM. Pada skenario evaluasi utama 4H, FLF-LSTM tampil sebagai model "
            "paling kuat pada level agregat karena unggul secara akurasi, lebih konsisten antar fold, dan menunjukkan "
            "dinamika pelatihan yang paling sehat. Akan tetapi, kesimpulan ini harus dibaca secara proporsional: "
            "FLF-BiLSTM masih kompetitif pada level OHLC agregat, sedangkan metrik directional accuracy pada kedua model "
            "FLF masih perlu diperlakukan hati-hati karena problem collapse arah body belum terselesaikan. ARIMA sendiri "
            "tetap relevan karena unggul pada komponen Close dan menyediakan baseline yang interpretatif."
        ),
    )
    replace_text(
        find_contains(doc, "Dengan posisi tersebut, progress penelitian dapat dikatakan telah melewati tahap desain awal"),
        (
            "Dengan posisi tersebut, progress penelitian dapat dikatakan telah melewati tahap desain awal dan masuk ke "
            "tahap implementasi-komparatif lintas-timeframe. Hal yang masih tersisa terutama berkaitan dengan konsolidasi "
            "dokumen tesis, sintesis hasil 4H dan 1D, serta finalisasi feature engineering indikator teknikal agar seluruh "
            "ruang lingkup tesis selaras dengan hasil implementasi aktual."
        ),
    )
    replace_text(
        find_contains(doc, "Report perbandingan tiga model pada skema walk-forward 72 bulan train dan 1 bulan test untuk fold 17-21 telah tersedia"),
        (
            "Report perbandingan tiga model pada skema walk-forward 72 bulan train dan 1 bulan test untuk fold 17-21 "
            "telah tersedia untuk skenario 4H dan sudah diperluas pula ke baseline 1D OHLC-only, sehingga status "
            "penelitian saat ini bukan lagi hipotesis desain, tetapi sudah berupa hasil eksperimen multi-skenario yang "
            "dapat dipertanggungjawabkan."
        ),
    )
    replace_text(
        find_contains(doc, "Pipeline FLF-LSTM sebagai pembanding utama juga telah mencapai konfigurasi operasional yang stabil"),
        (
            "Pipeline FLF-LSTM sebagai pembanding utama juga telah mencapai konfigurasi operasional yang stabil dan "
            "menghasilkan performa agregat terbaik pada skenario komparatif utama 4H."
        ),
    )
    replace_text(
        find_contains(doc, "Walaupun progress implementasi utama sudah kuat"),
        (
            "Walaupun progress implementasi inti sudah kuat, masih ada beberapa pekerjaan yang perlu diselesaikan agar "
            "tesis mencapai bentuk final yang lebih utuh. Pertama, harmonisasi seluruh dokumen bab perlu disesuaikan "
            "dengan hasil eksperimen aktual, terutama agar klaim di proposal tidak melampaui artefak yang benar-benar "
            "telah selesai dijalankan. Kedua, hasil 1D yang sekarang sudah tersedia perlu disintesiskan secara rapi "
            "terhadap pembahasan utama 4H agar posisi masing-masing timeframe tidak tumpang tindih. Ketiga, integrasi "
            "indikator RSI, MACD, dan ATR masih lebih tepat diposisikan sebagai perluasan lanjutan setelah baseline "
            "lintas-timeframe ini stabil."
        ),
    )
    replace_text(
        find_contains(doc, "Dengan demikian, status progress penelitian saat ini paling tepat dinyatakan sebagai"),
        (
            "Dengan demikian, status progress penelitian saat ini paling tepat dinyatakan sebagai: fase implementasi inti, "
            "evaluasi komparatif utama 4H, dan baseline validasi 1D OHLC telah selesai, sedangkan fase finalisasi naskah, "
            "sintesis lintas-timeframe, dan perluasan feature engineering masih berlangsung."
        ),
    )
    replace_text(
        find_contains(doc, "Untuk tahap lanjutan pada timeframe 1D, arah pengujiannya juga direncanakan mengikuti prinsip yang sama"),
        (
            "Selain skenario utama 4H, prinsip yang sama telah diterapkan pada timeframe 1D dengan baseline OHLC-only. "
            "Langkah ini penting karena memungkinkan pembandingan lintas-timeframe tanpa langsung mencampurkan efek "
            "feature engineering, sehingga kontribusi perbedaan granularitas waktu dapat dibaca lebih bersih."
        ),
    )
    replace_text(
        find_contains(doc, "Dari seluruh variasi pada Tabel 1, skenario S3 diposisikan sebagai skenario utama"),
        (
            "Dari seluruh variasi pada Tabel 1, skenario S3 tetap diposisikan sebagai skenario utama 4H karena menjadi "
            "titik temu terbaik antara fairness protokol, kelengkapan artefak, dan relevansi operasional. Skenario S4 "
            "kini telah berkembang dari sekadar kesiapan data menjadi baseline 1D OHLC-only yang sudah selesai "
            "dijalankan, sehingga berfungsi sebagai validasi lintas-timeframe terhadap temuan utama 4H. Adapun skenario "
            "dengan feature engineering tetap lebih tepat dibaca sebagai perluasan penelitian berikutnya, bukan inti "
            "hasil utama pada tahap progres ini."
        ),
    )
    replace_text(
        find_contains(doc, "Seluruh proses preprocessing data, optimasi hyperparameter, pelatihan model"),
        (
            "Seluruh proses preprocessing data, optimasi hyperparameter, pelatihan model, evaluasi walk-forward, serta "
            "penyusunan artefak hasil dilakukan pada workspace penelitian RisetEU berbasis Python. Secara akademik, "
            "penelitian ini dilaksanakan dalam konteks Program Pascasarjana Teknologi Rekayasa, Politeknik Elektronika "
            "Negeri Surabaya, dengan objek uji berupa data historis pasangan mata uang EUR/USD pada timeframe 4H sebagai "
            "skenario utama dan timeframe 1D sebagai validasi lintas-timeframe berbasis OHLC-only."
        ),
    )


def extend_usage_notes(doc: Document) -> None:
    anchor = find_contains(doc, "Jika bagian ini akan dimasukkan ke dokumen tesis final")
    insert_paragraph_before(
        anchor,
        "5. hasil perbandingan tiga model pada skenario 1D OHLC di comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01.html,",
        "List Number",
    )
    insert_paragraph_before(
        anchor,
        "6. runbook eksperimen 1D OHLC pada results/d1_ohlc/runbook_1d_ohlc_v01.md, dan",
        "List Number",
    )
    insert_paragraph_before(
        anchor,
        "7. indeks report 1D OHLC pada results/d1_ohlc/index_d1_reports_v01.html.",
        "List Number",
    )


def extend_appendix_list(doc: Document) -> None:
    anchor = find_contains(doc, "Catatan akhir: dokumen ini sudah mengikuti struktur format progres tesis")
    insert_paragraph_before(
        anchor,
        "11. Indeks report eksperimen 1D OHLC: results/d1_ohlc/index_d1_reports_v01.html",
        "List Paragraph",
    )
    insert_paragraph_before(
        anchor,
        "12. Report komparatif 1D OHLC: comparison/d1_ohlc/comparison_models_d1_wf72_test1_last5_v01.html",
        "List Paragraph",
    )
    insert_paragraph_before(
        anchor,
        "13. Runbook eksperimen 1D OHLC: results/d1_ohlc/runbook_1d_ohlc_v01.md",
        "List Paragraph",
    )


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source master tidak ditemukan: {SOURCE}")

    shutil.copy2(SOURCE, OUTPUT)
    doc = Document(OUTPUT)

    insert_d1_sections(doc)
    update_existing_paragraphs(doc)
    extend_usage_notes(doc)
    extend_appendix_list(doc)

    doc.save(OUTPUT)
    normalize_document_fonts(OUTPUT)
    sanitize_docx_font_tokens(OUTPUT, ["Aptos", "Calibri"])
    print(OUTPUT.resolve())


if __name__ == "__main__":
    main()
