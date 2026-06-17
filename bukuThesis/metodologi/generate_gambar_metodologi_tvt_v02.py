#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUT_DIR = Path(__file__).resolve().parent
PPTX_OUT = OUT_DIR / "gambar_metodologi_tvt_v02_editable.pptx"
MANIFEST_OUT = OUT_DIR / "gambar_metodologi_tvt_v02_manifest.md"

SLIDE_W = 13.333
SLIDE_H = 7.5

COLOR = {
    "navy": "0B2E59",
    "text": "0F172A",
    "muted": "475569",
    "line": "64748B",
    "sky_fill": "E0F2FE",
    "sky_line": "38BDF8",
    "blue_fill": "DBEAFE",
    "blue_line": "2563EB",
    "green_fill": "DCFCE7",
    "green_line": "16A34A",
    "amber_fill": "FEF3C7",
    "amber_line": "F59E0B",
    "violet_fill": "EDE9FE",
    "violet_line": "8B5CF6",
    "pink_fill": "FCE7F3",
    "pink_line": "F472B6",
    "orange_fill": "FFEDD5",
    "orange_line": "FB923C",
    "red_fill": "FEE2E2",
    "red_line": "EF4444",
    "slate_fill": "F8FAFC",
    "slate_line": "94A3B8",
    "teal_fill": "F0FDFA",
    "teal_line": "14B8A6",
}


@dataclass(frozen=True)
class BoxSpec:
    key: str
    title: str
    body: str
    x: float
    y: float
    w: float
    h: float
    fill: str
    line: str
    title_size: int = 12
    body_size: int = 8


@dataclass(frozen=True)
class ArrowSpec:
    x1: float
    y1: float
    x2: float
    y2: float
    color: str = "line"
    width: float = 1.4


@dataclass(frozen=True)
class SlideSpec:
    title: str
    subtitle: str
    boxes: list[BoxSpec]
    arrows: list[ArrowSpec]
    notes: list[str]


def rgb(name_or_hex: str) -> RGBColor:
    value = COLOR.get(name_or_hex, name_or_hex).strip("#")
    return RGBColor(int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))


def inches(value: float):
    return Inches(value)


def set_run(run, size: int, color: str, bold: bool = False) -> None:
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(color)


def add_title(slide, title: str, subtitle: str) -> None:
    shape = slide.shapes.add_textbox(inches(0.35), inches(0.18), inches(12.6), inches(0.65))
    tf = shape.text_frame
    tf.clear()
    tf.margin_left = inches(0.02)
    tf.margin_right = inches(0.02)
    tf.margin_top = inches(0.02)
    tf.margin_bottom = inches(0.02)

    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    set_run(r, 19, "navy", True)

    if subtitle:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run()
        r2.text = subtitle
        set_run(r2, 9, "muted", False)


def add_box(slide, spec: BoxSpec) -> None:
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        inches(spec.x),
        inches(spec.y),
        inches(spec.w),
        inches(spec.h),
    )
    shape.name = spec.key
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(spec.fill)
    shape.line.color.rgb = rgb(spec.line)
    shape.line.width = Pt(1.2)

    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = inches(0.08)
    tf.margin_right = inches(0.08)
    tf.margin_top = inches(0.04)
    tf.margin_bottom = inches(0.04)

    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = spec.title
    set_run(r, spec.title_size, "text", True)

    for line in spec.body.splitlines():
        if not line.strip():
            continue
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(1)
        p2.space_after = Pt(0)
        r2 = p2.add_run()
        r2.text = line.strip()
        set_run(r2, spec.body_size, "text", False)


def add_arrow_head(connector) -> None:
    ln = connector._element.spPr.get_or_add_ln()
    tail_end = OxmlElement("a:tailEnd")
    tail_end.set("type", "triangle")
    tail_end.set("w", "med")
    tail_end.set("len", "med")
    ln.append(tail_end)


def add_arrow(slide, spec: ArrowSpec) -> None:
    connector = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        inches(spec.x1),
        inches(spec.y1),
        inches(spec.x2),
        inches(spec.y2),
    )
    connector.name = "arrow"
    connector.line.color.rgb = rgb(spec.color)
    connector.line.width = Pt(spec.width)
    add_arrow_head(connector)


def b(key: str, title: str, body: str, x: float, y: float, w: float, h: float, fill: str, line: str, title_size: int = 12, body_size: int = 8) -> BoxSpec:
    return BoxSpec(key, title, body, x, y, w, h, fill, line, title_size, body_size)


def a(x1: float, y1: float, x2: float, y2: float, color: str = "line", width: float = 1.4) -> ArrowSpec:
    return ArrowSpec(x1, y1, x2, y2, color, width)


def build_slide_specs() -> list[SlideSpec]:
    return [
        SlideSpec(
            "Kerangka Metodologi Penelitian TVT v02",
            "Baseline final: OHLC-only, 3 model, 2 timeframe, evaluasi fold 19-21",
            boxes=[
                b("data", "Data EUR/USD", "H4 dan D1\nOHLC 25Oct17", 0.35, 1.05, 1.85, 0.85, "sky_fill", "sky_line"),
                b("prep", "Prapemrosesan", "Normalisasi kolom\nopen high low close\nOHLC-only baseline", 2.55, 1.05, 2.0, 0.85, "green_fill", "green_line"),
                b("split", "Split TVT v02", "train_core-validation-test\nTuning 13-18\nEvaluasi 19-21", 4.9, 1.05, 2.25, 0.85, "amber_fill", "amber_line"),
                b("models", "Tiga Model", "ARIMA\nFLF-LSTM\nFLF-BiLSTM", 7.55, 1.05, 1.95, 0.85, "violet_fill", "violet_line"),
                b("eval", "Evaluasi Final", "MAE AVG, corr2 HLC\nDA pendukung\nMAE/ATR, overlay, residual", 9.85, 1.05, 2.95, 0.85, "pink_fill", "pink_line"),
                b("h4", "Keputusan H4", "Model utama\nFLF-LSTM\nMAE 10.5792", 1.05, 2.55, 2.35, 1.0, "blue_fill", "blue_line"),
                b("d1", "Keputusan D1", "Model utama\nFLF-BiLSTM\nMAE 26.2271", 4.0, 2.55, 2.35, 1.0, "green_fill", "green_line"),
                b("baseline", "Baseline Tahap Lanjut", "TVT v02 menjadi pembanding\nketika fitur atau arsitektur\nneural network diubah", 6.95, 2.55, 2.75, 1.0, "orange_fill", "orange_line"),
                b("next", "Rencana Optimasi", "Tambah fitur volatilitas\nUbah struktur NN\nAudit ulang fold 19-21", 10.25, 2.55, 2.45, 1.0, "red_fill", "red_line"),
                b("guard", "Kontrol Anti-Leakage", "Data test tidak dipakai tuning\nTidak memakai WF72 last5\nSemua klaim final dari TVT v02", 1.1, 4.25, 11.2, 1.05, "slate_fill", "slate_line", 13, 9),
            ],
            arrows=[
                a(2.2, 1.48, 2.55, 1.48),
                a(4.55, 1.48, 4.9, 1.48),
                a(7.15, 1.48, 7.55, 1.48),
                a(9.5, 1.48, 9.85, 1.48),
                a(8.6, 1.9, 2.2, 2.55, "slate_line", 1.0),
                a(8.6, 1.9, 5.15, 2.55, "slate_line", 1.0),
                a(8.6, 1.9, 8.2, 2.55, "slate_line", 1.0),
                a(9.7, 3.05, 10.25, 3.05, "red_line", 1.2),
            ],
            notes=[
                "Kerangka ini mengikuti Bab I Implementasi dan Pembahasan Hasil TVT v02.",
                "Semua objek pada slide adalah shape PowerPoint editable.",
            ],
        ),
        SlideSpec(
            "Desain Split Kronologis dan Anti-Leakage",
            "TVT v02 memisahkan train_core, validation, dan test secara eksplisit",
            boxes=[
                b("fold-policy", "Kebijakan Fold", "Tuning 13-18\nEvaluasi akhir 19-21\nTidak ada overlap", 0.45, 1.0, 2.45, 1.0, "amber_fill", "amber_line"),
                b("h4-train", "H4 train_core", "71 bulan\nmelatih model", 3.25, 1.05, 2.2, 0.8, "blue_fill", "blue_line"),
                b("h4-val", "H4 validation", "1 bulan\nmonitoring/tuning", 5.65, 1.05, 1.65, 0.8, "violet_fill", "violet_line"),
                b("h4-test", "H4 test", "1 bulan\nevaluasi fold", 7.5, 1.05, 1.65, 0.8, "green_fill", "green_line"),
                b("d1-train", "D1 train_core", "69 bulan\nmelatih model", 3.25, 2.35, 2.2, 0.8, "blue_fill", "blue_line"),
                b("d1-val", "D1 validation", "3 bulan\nlebih panjang", 5.65, 2.35, 1.65, 0.8, "violet_fill", "violet_line"),
                b("d1-test", "D1 test", "1 bulan\n21-23 candle/fold", 7.5, 2.35, 1.65, 0.8, "green_fill", "green_line"),
                b("chronology", "Urutan Waktu Dijaga", "Setiap fold bergerak maju.\nData test fold tidak dipakai\nmemilih hyperparameter.", 9.65, 1.0, 3.1, 1.1, "slate_fill", "slate_line"),
                b("audit", "Implikasi", "Evaluasi fold 19-21 lebih bersih\nuntuk dibandingkan dengan\nfitur/arsitektur baru.", 9.65, 2.4, 3.1, 1.0, "teal_fill", "teal_line"),
                b("warning", "Yang Dihindari", "Tidak memakai fold 17-21 sebagai klaim final.\nTidak memakai angka WF72 last5.\nTidak menulis 72 bulan train tanpa validation.", 1.0, 4.35, 11.4, 1.05, "red_fill", "red_line", 13, 9),
            ],
            arrows=[a(5.45, 1.45, 5.65, 1.45), a(7.3, 1.45, 7.5, 1.45), a(5.45, 2.75, 5.65, 2.75), a(7.3, 2.75, 7.5, 2.75), a(2.9, 1.5, 3.25, 1.45), a(2.9, 1.5, 3.25, 2.75)],
            notes=["Slide ini menjelaskan alasan metodologis TVT v02.", "Durasi split dan fold bisa diedit langsung pada kotak."],
        ),
        SlideSpec(
            "Pipeline Tiga Model yang Dibandingkan",
            "ARIMA baseline klasik; FLF-LSTM dan FLF-BiLSTM model multivariat OHLC",
            boxes=[
                b("input", "Input Window OHLC", "Sequence historis\nOpen High Low Close", 0.45, 1.05, 2.15, 0.9, "sky_fill", "sky_line"),
                b("arima", "ARIMA", "Univariat per komponen\n4 model terpisah:\nOpen High Low Close", 3.25, 0.9, 2.45, 1.1, "slate_fill", "slate_line"),
                b("lstm", "FLF-LSTM", "InputLayer\nLSTM\nDense(4)\nForex Loss Function", 3.25, 2.35, 2.45, 1.25, "blue_fill", "blue_line"),
                b("bilstm", "FLF-BiLSTM", "InputLayer\nBidirectional LSTM\nDense(4)\nForex Loss Function", 3.25, 4.05, 2.45, 1.25, "green_fill", "green_line"),
                b("arima-out", "Output ARIMA", "Prediksi OHLC independen\nPerlu audit candle coherence", 6.55, 0.95, 2.55, 0.95, "slate_fill", "slate_line"),
                b("flf-out", "Output FLF", "Prediksi OHLC simultan\nRelasi komponen dipelajari\ndalam satu model", 6.55, 2.75, 2.55, 1.1, "violet_fill", "violet_line"),
                b("metrics", "Evaluasi", "MAE AVG utama\ncorr2 AVG HLC pendukung\nDA tidak jadi dasar tunggal", 9.85, 1.5, 2.75, 1.1, "pink_fill", "pink_line"),
                b("diagnostics", "Diagnostik Visual", "Overlay candle\nError AVG vs ATR\nResidual ARIMA\nCandle coherence", 9.85, 3.25, 2.75, 1.25, "orange_fill", "orange_line"),
            ],
            arrows=[a(2.6, 1.5, 3.25, 1.45), a(2.6, 1.5, 3.25, 2.95), a(2.6, 1.5, 3.25, 4.65), a(5.7, 1.45, 6.55, 1.42), a(5.7, 2.95, 6.55, 3.25), a(5.7, 4.65, 6.55, 3.25), a(9.1, 1.42, 9.85, 2.05), a(9.1, 3.25, 9.85, 2.05), a(9.1, 3.25, 9.85, 3.85)],
            notes=["Slide ini memisahkan baseline ARIMA dan model FLF.", "Bagian output dipisah agar mudah diedit saat metodologi berubah."],
        ),
        SlideSpec(
            "Baseline Neural Network dan Ruang Optimasi Berikutnya",
            "Perubahan fitur/struktur harus dibandingkan terhadap baseline TVT v02 OHLC-only",
            boxes=[
                b("current", "Baseline Saat Ini", "OHLC-only\n1-step ahead\nDense(4) output OHLC\nFLF loss", 0.45, 1.05, 2.2, 1.0, "slate_fill", "slate_line"),
                b("h4-lstm", "H4 FLF-LSTM", "window=10\nunits=256\nrelu, lr=0.0009\nepochs=60", 3.1, 0.95, 2.0, 1.2, "blue_fill", "blue_line"),
                b("h4-bilstm", "H4 FLF-BiLSTM", "window=12\nunits=256\ntanh, lr=0.0003\nepochs=50", 5.35, 0.95, 2.0, 1.2, "blue_fill", "blue_line"),
                b("d1-lstm", "D1 FLF-LSTM", "window=4\nunits=128\nrelu, lr=0.0009\nepochs=60", 3.1, 2.55, 2.0, 1.2, "green_fill", "green_line"),
                b("d1-bilstm", "D1 FLF-BiLSTM", "window=4\nunits=256\nrelu, lr=0.0007\nepochs=50", 5.35, 2.55, 2.0, 1.2, "green_fill", "green_line"),
                b("feature", "Ruang Fitur Baru", "ATR/volatility\nRSI, MACD, returns\nbody/range candle\nsession/time features", 8.0, 0.95, 2.2, 1.35, "amber_fill", "amber_line"),
                b("architecture", "Ruang Struktur NN", "Stacked LSTM/BiLSTM\nattention/gating\nCNN-LSTM\nresidual/skip/dropout", 10.45, 0.95, 2.25, 1.35, "violet_fill", "violet_line"),
                b("loss", "Ruang Loss/Constraint", "Candle coherence penalty\nATR-aware weighting\nshock candle handling\nmulti-objective scoring", 8.0, 2.95, 2.2, 1.35, "red_fill", "red_line"),
                b("compare", "Aturan Pembanding", "Semua eksperimen baru\ndiuji pada TVT v02\nfold 19-21.", 10.45, 2.95, 2.25, 1.35, "teal_fill", "teal_line"),
                b("reason", "Motivasi dari Bab I", "Outlier shock candle menunjukkan model FLF masih underreact.\nKarena itu fitur volatilitas dan struktur NN baru layak diuji.", 1.0, 5.05, 11.4, 0.95, "orange_fill", "orange_line", 13, 9),
            ],
            arrows=[a(2.65, 1.55, 3.1, 1.55), a(2.65, 1.55, 3.1, 3.15), a(7.35, 1.55, 8.0, 1.55, "orange_line", 1.3), a(7.35, 1.55, 10.45, 1.55, "violet_line", 1.3), a(7.35, 3.15, 8.0, 3.65, "red_line", 1.3), a(10.2, 3.65, 10.45, 3.65, "teal_line", 1.3)],
            notes=["Slide ini disiapkan untuk tahap penelitian berikutnya.", "Kotak fitur, arsitektur, dan loss/constraint sengaja dipisah agar mudah diedit."],
        ),
        SlideSpec(
            "Evaluasi, Diagnostik, dan Keputusan Model",
            "Metodologi tidak berhenti di MAE; visual dan audit struktural dipakai untuk membaca batas model",
            boxes=[
                b("metrics-main", "Metrik Utama", "MAE AVG\nMAE AVG HLC\ncorr2 AVG HLC", 0.6, 1.0, 2.2, 1.0, "blue_fill", "blue_line"),
                b("metrics-support", "Metrik Pendukung", "Directional Accuracy\nMAE/ATR12\nfold wins", 0.6, 2.55, 2.2, 1.0, "violet_fill", "violet_line"),
                b("visual", "Visual Diagnostik", "Overlay candle true-vs-predicted\nError AVG vs ATR\nClose line comparison", 3.45, 1.15, 2.75, 1.25, "amber_fill", "amber_line"),
                b("arima-audit", "Audit ARIMA", "Residual diagnostics\nLjung-Box\nCandle coherence\ninvalid candle count", 3.45, 3.05, 2.75, 1.25, "slate_fill", "slate_line"),
                b("h4-win", "H4 TVT v02", "Pemenang utama\nFLF-LSTM\nMAE 10.5792\nMAE/ATR12 35.91%", 7.0, 1.0, 2.25, 1.45, "blue_fill", "blue_line"),
                b("d1-win", "D1 TVT v02", "Pemenang utama\nFLF-BiLSTM\nMAE 26.2271\nMAE/ATR12 32.26%", 7.0, 3.0, 2.25, 1.45, "green_fill", "green_line"),
                b("interpret", "Interpretasi Akhir", "FLF > ARIMA secara agregat.\nHasil aman dibaca sebagai estimasi level dan range OHLC,\nbukan sinyal trading live.", 9.85, 1.75, 2.9, 1.45, "pink_fill", "pink_line"),
                b("next", "Siklus Berikutnya", "Eksperimen fitur/arsitektur baru\nharus menjaga split TVT v02 dan dibandingkan\nterhadap baseline OHLC-only.", 9.85, 4.25, 2.9, 1.1, "teal_fill", "teal_line"),
            ],
            arrows=[a(2.8, 1.5, 3.45, 1.75), a(2.8, 3.05, 3.45, 3.65), a(6.2, 1.75, 7.0, 1.72), a(6.2, 3.65, 7.0, 3.72), a(9.25, 1.72, 9.85, 2.35), a(9.25, 3.72, 9.85, 2.85), a(11.3, 3.2, 11.3, 4.25, "teal_line", 1.3)],
            notes=["Slide ini cocok untuk penutup metodologi atau transisi ke eksperimen lanjutan.", "Angka pemenang mengikuti Bab I TVT v02."],
        ),
    ]


def apply_deck_style(prs: Presentation) -> None:
    prs.slide_width = inches(SLIDE_W)
    prs.slide_height = inches(SLIDE_H)
    prs.core_properties.title = "Gambar Metodologi TVT v02 Editable"
    prs.core_properties.subject = "Metodologi tesis EUR/USD OHLC TVT v02"
    prs.core_properties.author = "Codex"
    prs.core_properties.last_modified_by = "Codex"


def build_pptx(slides: list[SlideSpec], output: Path) -> None:
    prs = Presentation()
    apply_deck_style(prs)
    blank = prs.slide_layouts[6]

    for spec in slides:
        slide = prs.slides.add_slide(blank)
        add_title(slide, spec.title, spec.subtitle)
        for arrow in spec.arrows:
            add_arrow(slide, arrow)
        for box in spec.boxes:
            add_box(slide, box)

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output)


def write_manifest(slides: list[SlideSpec], output: Path) -> None:
    lines = [
        "# Manifest Gambar Metodologi TVT v02",
        "",
        f"Dibuat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Output utama:",
        "",
        f"- `{PPTX_OUT.name}`",
        "",
        "Karakter output:",
        "",
        "- Dibuat dengan `python-pptx`.",
        "- Berisi shape PowerPoint editable, bukan raster tunggal.",
        "- Kotak, teks, dan panah dapat diedit langsung di PowerPoint.",
        "",
        "Basis metodologi:",
        "",
        "- TVT v02 last3.",
        "- Model: ARIMA, FLF-LSTM, FLF-BiLSTM.",
        "- Timeframe: H4 dan D1.",
        "- Fold tuning: 13-18.",
        "- Fold evaluasi akhir: 19-21.",
        "- Split H4: 71 bulan train_core, 1 bulan validation, 1 bulan test.",
        "- Split D1: 69 bulan train_core, 3 bulan validation, 1 bulan test.",
        "- Pemenang H4: FLF-LSTM.",
        "- Pemenang D1: FLF-BiLSTM.",
        "",
        "Slide:",
    ]
    for idx, slide in enumerate(slides, 1):
        lines.append(f"{idx}. {slide.title}")
        for note in slide.notes:
            lines.append(f"   - {note}")
    lines.extend(
        [
            "",
            "Catatan edit:",
            "",
            "- Untuk menambah fitur baru, edit slide 4 bagian `Ruang Fitur Baru`.",
            "- Untuk mengubah struktur neural network, edit slide 4 bagian `Ruang Struktur NN`.",
            "- Untuk mengubah loss atau constraint, edit slide 4 bagian `Ruang Loss/Constraint`.",
            "- Untuk menjaga konsistensi metodologi, jangan memakai angka/fold WF72 last5 sebagai hasil final.",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    slides = build_slide_specs()
    build_pptx(slides, PPTX_OUT)
    write_manifest(slides, MANIFEST_OUT)
    print(f"wrote {PPTX_OUT}")
    print(f"wrote {MANIFEST_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
