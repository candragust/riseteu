#!/usr/bin/env python3
from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

from integrate_d1_results_into_master_v16 import (
    find_contains,
    find_exact,
    insert_paragraph_before,
    normalize_document_fonts,
    replace_text,
    sanitize_docx_font_tokens,
)
from integrate_d1_visuals_into_master_v17 import insert_picture_before


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "master_buku_progres_tesis_v17.docx"
OUTPUT = ROOT / "master_buku_progres_tesis_v18.docx"


def extend_d1_visual_section(doc: Document) -> None:
    note_anchor = find_contains(
        doc,
        "Catatan: artefak HTML detail 1D tetap dipertahankan pada repo",
    )

    insert_paragraph_before(
        note_anchor,
        (
            "Sebagai pembanding baseline, Gambar 20 sampai Gambar 22 memperlihatkan visualisasi ARIMA pada skenario "
            "1D yang sama. Dibanding dua model FLF, distribusi arah body candle ARIMA pada fold 21 tampak lebih "
            "seimbang, yaitu 12 candle bullish dan 10 candle bearish, sangat dekat dengan data aktual yang terdiri "
            "dari 11 candle bullish dan 11 candle bearish. Namun keseimbangan arah ini tidak diikuti akurasi "
            "level/range yang lebih baik. Mean MAE avg ARIMA pada fold 21 mencapai 36.0492 pips, lebih tinggi "
            "daripada FLF-LSTM 31.8096 pips maupun FLF-BiLSTM 24.2658 pips. Secara proporsional, error rata-rata "
            "ARIMA masih berada di kisaran 48.31% dari ATR6 dan 47.20% dari ATR12, sehingga baseline ini tetap "
            "lebih longgar terhadap volatilitas acuan pasar dibanding kedua model FLF."
        ),
        "Normal",
    )
    insert_paragraph_before(
        note_anchor,
        (
            "Halaman residual diagnostics ARIMA 1D juga memberi konteks tambahan terhadap posisi baseline ini. Pada "
            "gabungan lima fold terakhir, p-value Ljung-Box residual close berada pada 0.4610 untuk lag 10 dan "
            "0.8580 untuk lag 20, sehingga tidak ada bukti kuat autokorelasi serial residual close pada horizon "
            "gabungan tersebut. Dengan kata lain, struktur error ARIMA relatif stabil dan interpretatif. Akan tetapi, "
            "mean MAE avg agregat ARIMA tetap sebesar 40.2983 pips dengan combined close bias 5.1585 pips, sehingga "
            "secara keseluruhan ARIMA lebih tepat dipertahankan sebagai baseline statistik yang transparan daripada "
            "sebagai model prediktif utama untuk skenario 1D OHLC."
        ),
        "Normal",
    )

    images = [
        (
            ROOT.parent / "Arima" / "result" / "d1_ohlc" / "screenshots" / "ohlc_dot_wf72_test1_last5_arima_d1_v01.png",
            "Gambar 20. Visualisasi actual vs predicted OHLC ARIMA pada timeframe 1D untuk lima fold terakhir.",
        ),
        (
            ROOT.parent / "Arima" / "result" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_overlay_arima_d1_v01.png",
            "Gambar 21. Cuplikan overlay true vs predicted candle ARIMA pada fold 21 timeframe 1D.",
        ),
        (
            ROOT.parent / "Arima" / "result" / "d1_ohlc" / "screenshots" / "mae_atr_fold21_error_avg_atr_arima_d1_v01.png",
            "Gambar 22. Perbandingan error avg per candle ARIMA terhadap ATR6 dan ATR12 pada fold 21 timeframe 1D.",
        ),
    ]
    for image_path, caption in images:
        insert_picture_before(note_anchor, image_path)
        insert_paragraph_before(note_anchor, caption, "Normal", align=WD_ALIGN_PARAGRAPH.CENTER)

    replace_text(
        note_anchor,
        (
            "Catatan: artefak HTML detail 1D tetap dipertahankan pada repo, khususnya report detail MAE vs ATR "
            "FLF-LSTM, FLF-BiLSTM, dan ARIMA, report residual diagnostics ARIMA 1D, serta indeks report D1 terbaru, "
            "sedangkan versi gambar statis pada subbagian ini digunakan agar pembacaan hasil 1D dapat langsung "
            "dilakukan di dokumen progres tanpa membuka file terpisah."
        ),
    )


def extend_synthesis(doc: Document) -> None:
    usage_anchor = find_exact(doc, "Catatan Pemakaian")
    insert_paragraph_before(
        usage_anchor,
        (
            "Temuan ARIMA 1D juga menambahkan nuansa penting pada sintesis lintas-timeframe. Pada satu sisi, baseline "
            "statistik ini menunjukkan distribusi arah candle yang lebih seimbang serta residual close gabungan yang "
            "tidak lagi menyimpan bukti kuat autokorelasi serial. Namun pada sisi lain, akurasi level/range-nya tetap "
            "tertinggal dari dua model FLF. Ini berarti keunggulan keluarga FLF atas ARIMA pada penelitian ini tidak "
            "hanya muncul dalam bentuk error yang lebih kecil, tetapi juga dalam kemampuan menjaga kualitas prediksi "
            "multivariat OHLC pada dua timeframe yang berbeda, sementara ARIMA tetap berfungsi sebagai baseline yang "
            "lebih mudah diinterpretasikan."
        ),
        "Normal",
    )


def update_reference_lists(doc: Document) -> None:
    note_index_latest = find_exact(
        doc,
        "10. indeks report 1D OHLC terbaru pada results/d1_ohlc/index_d1_reports_v02.html.",
    )
    replace_text(
        note_index_latest,
        "10. indeks report 1D OHLC terbaru pada results/d1_ohlc/index_d1_reports_v03.html.",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    note_anchor = find_contains(doc, "Jika bagian ini akan dimasukkan ke dokumen tesis final")
    insert_paragraph_before(
        note_anchor,
        "11. report detail MAE vs ATR 1D ARIMA pada Arima/result/d1_ohlc/mae_atr_wf72_test1_arima_d1_last5_v02.html,",
        "List Number",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    insert_paragraph_before(
        note_anchor,
        "12. report residual diagnostics ARIMA 1D pada Arima/result/d1_ohlc/arima_residual_diagnostics_wf72_test1_last5_d1_v01.html.",
        "List Number",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    appendix_index = find_exact(
        doc,
        "11. Indeks report eksperimen 1D OHLC: results/d1_ohlc/index_d1_reports_v01.html",
    )
    replace_text(
        appendix_index,
        "11. Indeks report eksperimen 1D OHLC: results/d1_ohlc/index_d1_reports_v03.html",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    appendix_latest = find_exact(
        doc,
        "16. Indeks report 1D OHLC terbaru: results/d1_ohlc/index_d1_reports_v02.html",
    )
    replace_text(
        appendix_latest,
        "16. Indeks report 1D OHLC terbaru: results/d1_ohlc/index_d1_reports_v03.html",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )

    appendix_anchor = find_contains(
        doc,
        "Catatan akhir: dokumen ini sudah mengikuti struktur format progres tesis",
    )
    insert_paragraph_before(
        appendix_anchor,
        "17. Report detail MAE vs ATR 1D ARIMA: Arima/result/d1_ohlc/mae_atr_wf72_test1_arima_d1_last5_v02.html",
        "List Paragraph",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    insert_paragraph_before(
        appendix_anchor,
        "18. Report residual diagnostics ARIMA 1D: Arima/result/d1_ohlc/arima_residual_diagnostics_wf72_test1_last5_d1_v01.html",
        "List Paragraph",
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source master tidak ditemukan: {SOURCE}")
    shutil.copy2(SOURCE, OUTPUT)
    doc = Document(OUTPUT)
    extend_d1_visual_section(doc)
    extend_synthesis(doc)
    update_reference_lists(doc)
    doc.save(OUTPUT)
    normalize_document_fonts(OUTPUT)
    sanitize_docx_font_tokens(OUTPUT, ["Aptos", "Calibri"])
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
