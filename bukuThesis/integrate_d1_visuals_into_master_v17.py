#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from docx.text.paragraph import Paragraph

from integrate_d1_results_into_master_v16 import (
    find_contains,
    find_exact,
    insert_paragraph_before,
    normalize_document_fonts,
    sanitize_docx_font_tokens,
    stylize_paragraph,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "master_buku_progres_tesis_v16.docx"
OUTPUT = ROOT / "master_buku_progres_tesis_v17.docx"


def insert_picture_before(anchor: Paragraph, image_path: Path, width_inches: float = 6.1) -> Paragraph:
    paragraph = insert_paragraph_before(anchor, "", "Normal", align=WD_ALIGN_PARAGRAPH.CENTER)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    stylize_paragraph(paragraph, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=12)
    return paragraph


def insert_d1_visual_section(doc: Document) -> None:
    anchor_5 = find_exact(doc, "5. Pembahasan Hasil")

    insert_paragraph_before(anchor_5, "4.5 Visualisasi Hasil Kalkulasi 1D", "Heading 3", align=None)
    insert_paragraph_before(
        anchor_5,
        (
            "Subbagian ini menambahkan inspeksi visual untuk eksperimen 1D agar pembacaan hasil tidak berhenti pada tabel "
            "ringkasan. Seperti pada 4H, visual yang dipilih difokuskan pada dua lapis informasi: pertama, kedekatan level "
            "prediksi terhadap data aktual pada gabungan lima fold terakhir; kedua, perilaku detail prediksi pada fold 21 "
            "melalui overlay candle dan hubungan error avg terhadap ATR6 serta ATR12."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Pada Gambar 14 dan Gambar 15, visualisasi actual vs predicted OHLC untuk lima fold terakhir menunjukkan bahwa "
            "kedua model FLF masih mampu mengikuti struktur umum pergerakan 1D, tetapi FLF-BiLSTM terlihat lebih rapat "
            "terhadap data aktual pada komponen HLC. Pembacaan ini konsisten dengan hasil kuantitatif Tabel 4, di mana "
            "FLF-BiLSTM mencapai mean MAE avg 28.5463 pips dan corr2 avg HLC 0.6919, lebih baik daripada FLF-LSTM yang "
            "mencatat 33.2964 pips dan 0.6436. Dengan demikian, visual agregat 1D memperkuat kesimpulan bahwa pada timeframe "
            "harian, BiLSTM lebih efektif menjaga akurasi level/range harga."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Detail fold 21 pada Gambar 16 dan Gambar 17 memperlihatkan karakter FLF-LSTM pada 1D secara lebih spesifik. "
            "Prediksi FLF-LSTM pada fold ini menghasilkan 20 candle bullish dan 2 candle bearish, sedangkan data aktual "
            "terdiri dari 11 candle bullish dan 11 candle bearish. Artinya, berbeda dari collapse penuh pada contoh 4H, "
            "hasil 1D masih menunjukkan variasi arah, tetapi bias polaritas body tetap kuat. Dari sisi deviasi level/range, "
            "mean MAE avg fold 21 sebesar 31.8096 pips masih lebih kecil daripada ATR6 rata-rata 74.6227 pips dan ATR12 "
            "rata-rata 76.3758 pips. Secara proporsional, error rata-rata ini hanya sekitar 42.63% dari ATR6 dan 41.65% "
            "dari ATR12, dengan sekitar 95.45% titik error avg berada di bawah kedua acuan volatilitas tersebut."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Gambar 18 dan Gambar 19 menunjukkan bahwa FLF-BiLSTM pada fold 21 justru memiliki bias arah yang berlawanan: "
            "hanya 2 candle bullish dan 20 candle bearish, sementara data aktual tetap seimbang 11 bullish dan 11 bearish. "
            "Jadi, keunggulan BiLSTM pada 1D tidak boleh dibaca sebagai perbaikan total pada polaritas body candle, "
            "melainkan terutama pada ketelitian level/range. Hal ini tercermin pada error avg fold 21 yang turun menjadi "
            "24.2658 pips, atau sekitar 32.52% dari ATR6 dan 31.77% dari ATR12, dengan seluruh titik error avg berada di "
            "bawah ATR6 maupun ATR12. Dengan kata lain, BiLSTM 1D lebih ketat terhadap volatilitas pasar dibanding LSTM, "
            "tetapi masalah bias arah candle masih belum sepenuhnya terselesaikan."
        ),
        "Normal",
    )
    insert_paragraph_before(
        anchor_5,
        (
            "Audit cepat lima fold terakhir juga menunjukkan bahwa problem arah pada 1D masih perlu dibaca hati-hati. Pada "
            "FLF-LSTM, tiga fold bersifat sepenuhnya satu arah dan dua fold sisanya masih sangat didominasi satu polaritas. "
            "Pada FLF-BiLSTM, dua fold sepenuhnya satu arah, sedangkan beberapa fold lain masih memperlihatkan bias yang kuat "
            "meskipun tidak total. Karena itu, eksperimen 1D mendukung pembacaan yang sama seperti 4H: model FLF pada tahap "
            "ini lebih kuat untuk estimasi level/range OHLC daripada untuk reproduksi arah bullish-bearish body candle yang "
            "benar-benar stabil."
        ),
        "Normal",
    )

    images = [
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "d1_ohlc" / "screenshots" / "ohlc_dot_wf72_test1_last5_bilstm_d1_v01.png",
            "Gambar 14. Visualisasi actual vs predicted OHLC FLF-BiLSTM pada timeframe 1D untuk lima fold terakhir.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "d1_ohlc" / "screenshots" / "ohlc_dot_wf72_test1_last5_lstm_d1_v01.png",
            "Gambar 15. Visualisasi actual vs predicted OHLC FLF-LSTM pada timeframe 1D untuk lima fold terakhir.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_overlay_lstm_d1_v01.png",
            "Gambar 16. Cuplikan overlay true vs predicted candle FLF-LSTM pada fold 21 timeframe 1D.",
        ),
        (
            ROOT.parent / "FLF_LSTM" / "results" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_error_avg_atr_lstm_d1_v01.png",
            "Gambar 17. Perbandingan error avg per candle FLF-LSTM terhadap ATR6 dan ATR12 pada fold 21 timeframe 1D.",
        ),
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_overlay_bilstm_d1_v01.png",
            "Gambar 18. Cuplikan overlay true vs predicted candle FLF-BiLSTM pada fold 21 timeframe 1D.",
        ),
        (
            ROOT.parent / "FLF_BILSTM" / "results" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_error_avg_atr_bilstm_d1_v01.png",
            "Gambar 19. Perbandingan error avg per candle FLF-BiLSTM terhadap ATR6 dan ATR12 pada fold 21 timeframe 1D.",
        ),
    ]
    for image_path, caption in images:
        insert_picture_before(anchor_5, image_path)
        insert_paragraph_before(anchor_5, caption, "Normal", align=WD_ALIGN_PARAGRAPH.CENTER)

    insert_paragraph_before(
        anchor_5,
        (
            "Catatan: artefak HTML detail 1D tetap dipertahankan pada repo, khususnya report detail MAE vs ATR dan indeks "
            "report D1, sedangkan versi gambar statis pada subbagian ini digunakan agar pembacaan hasil 1D dapat langsung "
            "dilakukan di dokumen progres tanpa membuka file terpisah."
        ),
        "Normal",
    )


def extend_synthesis_and_references(doc: Document) -> None:
    anchor_usage = find_exact(doc, "Catatan Pemakaian")
    insert_paragraph_before(
        anchor_usage,
        (
            "Pembacaan visual 1D pada fold 21 juga memberi nuansa tambahan terhadap sintesis lintas-timeframe. Pada sisi "
            "akurasi level/range, FLF-BiLSTM tampak lebih rapat dan lebih hemat error terhadap volatilitas acuan pasar "
            "daripada FLF-LSTM. Namun pada sisi struktur arah body candle, kedua model masih memperlihatkan bias polaritas "
            "yang kuat. Dengan demikian, hasil 1D memperluas kesimpulan penelitian: pergantian model terbaik dari LSTM ke "
            "BiLSTM memang terjadi pada timeframe harian, tetapi problem reliabilitas arah candle tetap muncul sebagai isu "
            "metodologis bersama yang belum tuntas."
        ),
        "Normal",
    )

    anchor_note = find_contains(doc, "Jika bagian ini akan dimasukkan ke dokumen tesis final")
    insert_paragraph_before(
        anchor_note,
        "8. report detail MAE vs ATR 1D FLF-LSTM pada FLF_LSTM/results/d1_ohlc/mae_atr_wf72_test1_lstm_d1_last5_v02.html,",
        "List Number",
    )
    insert_paragraph_before(
        anchor_note,
        "9. report detail MAE vs ATR 1D FLF-BiLSTM pada FLF_BILSTM/results/d1_ohlc/mae_atr_wf72_test1_bilstm_d1_last5_v02.html, dan",
        "List Number",
    )
    insert_paragraph_before(
        anchor_note,
        "10. indeks report 1D OHLC terbaru pada results/d1_ohlc/index_d1_reports_v02.html.",
        "List Number",
    )

    appendix_anchor = find_contains(doc, "Catatan akhir: dokumen ini sudah mengikuti struktur format progres tesis")
    insert_paragraph_before(
        appendix_anchor,
        "14. Report detail MAE vs ATR 1D FLF-LSTM: FLF_LSTM/results/d1_ohlc/mae_atr_wf72_test1_lstm_d1_last5_v02.html",
        "List Paragraph",
    )
    insert_paragraph_before(
        appendix_anchor,
        "15. Report detail MAE vs ATR 1D FLF-BiLSTM: FLF_BILSTM/results/d1_ohlc/mae_atr_wf72_test1_bilstm_d1_last5_v02.html",
        "List Paragraph",
    )
    insert_paragraph_before(
        appendix_anchor,
        "16. Indeks report 1D OHLC terbaru: results/d1_ohlc/index_d1_reports_v02.html",
        "List Paragraph",
    )


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source master tidak ditemukan: {SOURCE}")
    shutil.copy2(SOURCE, OUTPUT)
    doc = Document(OUTPUT)
    insert_d1_visual_section(doc)
    extend_synthesis_and_references(doc)
    doc.save(OUTPUT)
    normalize_document_fonts(OUTPUT)
    sanitize_docx_font_tokens(OUTPUT, ["Aptos", "Calibri"])
    print(OUTPUT.resolve())


if __name__ == "__main__":
    main()
