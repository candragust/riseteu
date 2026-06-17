#!/usr/bin/env python3
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUT_DIR = Path(__file__).resolve().parent
PPTX_OUT = OUT_DIR / "gambar_metodologi_tvt_v02_1halaman_editable.pptx"
MANIFEST_OUT = OUT_DIR / "gambar_metodologi_tvt_v02_1halaman_manifest.md"

SLIDE_W = 13.333
SLIDE_H = 7.5

COLORS = {
    "navy": "0B2E59",
    "ink": "0F172A",
    "muted": "475569",
    "line": "64748B",
    "bg": "F8FAFC",
    "white": "FFFFFF",
    "sky_fill": "E0F2FE",
    "sky": "0284C7",
    "blue_fill": "DBEAFE",
    "blue": "2563EB",
    "green_fill": "DCFCE7",
    "green": "16A34A",
    "amber_fill": "FEF3C7",
    "amber": "D97706",
    "violet_fill": "EDE9FE",
    "violet": "7C3AED",
    "pink_fill": "FCE7F3",
    "pink": "DB2777",
    "orange_fill": "FFEDD5",
    "orange": "EA580C",
    "red_fill": "FEE2E2",
    "red": "DC2626",
    "teal_fill": "CCFBF1",
    "teal": "0F766E",
    "slate_fill": "F1F5F9",
    "slate_line": "94A3B8",
    "slate": "334155",
}


def rgb(name: str) -> RGBColor:
    value = COLORS.get(name, name).strip("#")
    return RGBColor(int(value[:2], 16), int(value[2:4], 16), int(value[4:], 16))


def inch(value: float):
    return Inches(value)


def set_line(shape, color: str = "line", width: float = 1.0) -> None:
    shape.line.color.rgb = rgb(color)
    shape.line.width = Pt(width)


def fill(shape, color: str) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)


def add_text(slide, text: str, x: float, y: float, w: float, h: float, size: int, color: str = "ink", bold: bool = False, align=PP_ALIGN.LEFT) -> None:
    box = slide.shapes.add_textbox(inch(x), inch(y), inch(w), inch(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = inch(0.02)
    tf.margin_right = inch(0.02)
    tf.margin_top = inch(0.01)
    tf.margin_bottom = inch(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Aptos"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(color)


def add_multiline_text(slide, lines: list[str], x: float, y: float, w: float, h: float, size: int, color: str = "ink", align=PP_ALIGN.LEFT) -> None:
    box = slide.shapes.add_textbox(inch(x), inch(y), inch(w), inch(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = inch(0.02)
    tf.margin_right = inch(0.02)
    tf.margin_top = inch(0.01)
    tf.margin_bottom = inch(0.01)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        r = p.add_run()
        r.text = line
        r.font.name = "Aptos"
        r.font.size = Pt(size)
        r.font.color.rgb = rgb(color)


def add_arrow_head(connector) -> None:
    ln = connector._element.spPr.get_or_add_ln()
    tail_end = OxmlElement("a:tailEnd")
    tail_end.set("type", "triangle")
    tail_end.set("w", "med")
    tail_end.set("len", "med")
    ln.append(tail_end)


def add_arrow(slide, x1: float, y1: float, x2: float, y2: float, color: str = "line", width: float = 1.2) -> None:
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, inch(x1), inch(y1), inch(x2), inch(y2))
    c.name = "editable-arrow"
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    add_arrow_head(c)


def add_line(slide, x1: float, y1: float, x2: float, y2: float, color: str = "line", width: float = 1.0) -> None:
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, inch(x1), inch(y1), inch(x2), inch(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)


def add_circle(slide, x: float, y: float, size: float, fill_color: str, line_color: str) -> None:
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, inch(x), inch(y), inch(size), inch(size))
    fill(s, fill_color)
    set_line(s, line_color, 1.0)


def add_rect(slide, x: float, y: float, w: float, h: float, fill_color: str, line_color: str, radius: bool = True):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        inch(x),
        inch(y),
        inch(w),
        inch(h),
    )
    fill(shape, fill_color)
    set_line(shape, line_color, 1.0)
    return shape


def add_single_shape_icon(
    slide,
    x: float,
    y: float,
    scale: float,
    color: str,
    shape_type,
    label: str = "",
    w_factor: float = 0.62,
    h_factor: float = 0.62,
) -> None:
    shape = slide.shapes.add_shape(
        shape_type,
        inch(x),
        inch(y),
        inch(scale * w_factor),
        inch(scale * h_factor),
    )
    shape.name = f"single-object-icon-{label or shape_type}"
    fill(shape, "white")
    set_line(shape, color, 1.25)
    if label:
        tf = shape.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = inch(0.01)
        tf.margin_right = inch(0.01)
        tf.margin_top = inch(0.01)
        tf.margin_bottom = inch(0.01)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.name = "Aptos"
        r.font.size = Pt(7)
        r.font.bold = True
        r.font.color.rgb = rgb(color)


def add_database_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.CAN, "", 0.58, 0.64)


def add_candle_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.FLOWCHART_DATA, "OHLC", 0.68, 0.54)


def add_split_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.LEFT_RIGHT_ARROW_CALLOUT, "TVT", 0.74, 0.54)


def add_neural_icon(slide, x: float, y: float, scale: float, color: str, bidirectional: bool = False) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.HEXAGON, "BiNN" if bidirectional else "NN", 0.62, 0.62)


def add_arima_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.CHART_STAR, "AR", 0.62, 0.62)


def add_metrics_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.CHART_PLUS, "MAE", 0.62, 0.62)


def add_diagnostic_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.OVAL_CALLOUT, "QC", 0.62, 0.62)


def add_gear_icon(slide, x: float, y: float, scale: float, color: str) -> None:
    add_single_shape_icon(slide, x, y, scale, color, MSO_SHAPE.GEAR_6, "", 0.62, 0.62)


def add_card(slide, x: float, y: float, w: float, h: float, title: str, body: list[str], fill_color: str, line_color: str, icon_fn) -> None:
    card = add_rect(slide, x, y, w, h, fill_color, line_color, True)
    card.name = f"card-{title}"
    icon_fn(slide, x + 0.15, y + 0.18, 0.78, line_color)
    add_text(slide, title, x + 0.85, y + 0.16, w - 1.0, 0.25, 10, "ink", True)
    add_multiline_text(slide, body, x + 0.85, y + 0.48, w - 1.0, h - 0.55, 7, "muted")


def add_model_card(slide, x: float, y: float, w: float, h: float, title: str, body: list[str], fill_color: str, line_color: str, kind: str) -> None:
    add_rect(slide, x, y, w, h, fill_color, line_color, True)
    if kind == "arima":
        add_arima_icon(slide, x + 0.15, y + 0.22, 0.82, line_color)
    elif kind == "bilstm":
        add_neural_icon(slide, x + 0.12, y + 0.18, 0.86, line_color, bidirectional=True)
    else:
        add_neural_icon(slide, x + 0.12, y + 0.23, 0.86, line_color, bidirectional=False)
    add_text(slide, title, x + 1.05, y + 0.16, w - 1.18, 0.25, 10, "ink", True)
    add_multiline_text(slide, body, x + 1.05, y + 0.48, w - 1.18, h - 0.55, 7, "muted")


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = inch(SLIDE_W)
    prs.slide_height = inch(SLIDE_H)
    prs.core_properties.title = "Gambar Metodologi TVT v02 Satu Halaman"
    prs.core_properties.subject = "Metodologi tesis EUR/USD OHLC TVT v02"
    prs.core_properties.author = "Codex"
    prs.core_properties.last_modified_by = "Codex"

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb("white")

    add_text(slide, "Metodologi Penelitian TVT v02: Prediksi OHLC EUR/USD", 0.35, 0.18, 9.8, 0.32, 19, "navy", True)
    add_text(slide, "Satu halaman editable untuk PowerPoint: split kronologis, tiga model, evaluasi, diagnostik, dan rencana optimasi", 0.36, 0.54, 10.2, 0.24, 8, "muted")
    add_rect(slide, 10.85, 0.22, 2.1, 0.42, "slate_fill", "slate")
    add_text(slide, "Final baseline: TVT v02 last3", 10.98, 0.32, 1.85, 0.14, 7, "slate", True, PP_ALIGN.CENTER)

    # Top methodology flow
    cards = [
        (0.35, "Data", ["EUR/USD H4 & D1", "OHLC 25Oct17"], "sky_fill", "sky", add_database_icon),
        (2.45, "Prapemrosesan", ["normalisasi kolom", "OHLC-only baseline"], "green_fill", "green", add_candle_icon),
        (4.55, "Split TVT v02", ["train_core-val-test", "tuning 13-18", "evaluasi 19-21"], "amber_fill", "amber", add_split_icon),
        (6.65, "Modeling", ["ARIMA", "FLF-LSTM", "FLF-BiLSTM"], "violet_fill", "violet", add_neural_icon),
        (8.75, "Evaluasi", ["MAE AVG utama", "corr2 HLC, DA", "MAE/ATR"], "pink_fill", "pink", add_metrics_icon),
        (10.85, "Diagnostik", ["overlay candle", "error vs ATR", "residual & coherence"], "orange_fill", "orange", add_diagnostic_icon),
    ]
    for x, title, body, fill_color, line_color, icon_fn in cards:
        add_card(slide, x, 1.05, 1.78, 1.22, title, body, fill_color, line_color, icon_fn)
    for x in [2.13, 4.23, 6.33, 8.43, 10.53]:
        add_arrow(slide, x, 1.66, x + 0.27, 1.66, "line", 1.1)

    # Split detail band
    add_rect(slide, 0.35, 2.55, 12.28, 0.72, "slate_fill", "slate_line")
    add_text(slide, "Desain split anti-leakage", 0.55, 2.72, 1.8, 0.18, 9, "ink", True)
    add_multiline_text(slide, ["H4: 71 bulan train_core + 1 bulan validation + 1 bulan test", "D1: 69 bulan train_core + 3 bulan validation + 1 bulan test"], 2.35, 2.68, 4.2, 0.32, 7, "muted")
    add_multiline_text(slide, ["Fold tuning 13-18 dipisah dari fold evaluasi 19-21", "Data test tidak digunakan untuk memilih hyperparameter"], 6.85, 2.68, 5.1, 0.32, 7, "muted")

    # Model branch cards
    add_model_card(slide, 0.65, 3.55, 3.05, 1.2, "ARIMA baseline", ["univariat per komponen", "Open/High/Low/Close terpisah", "perlu audit coherence"], "slate_fill", "slate", "arima")
    add_model_card(slide, 4.0, 3.55, 3.05, 1.2, "FLF-LSTM", ["window OHLC -> LSTM", "Dense(4) output OHLC", "model utama H4"], "blue_fill", "blue", "lstm")
    add_model_card(slide, 7.35, 3.55, 3.05, 1.2, "FLF-BiLSTM", ["bidirectional LSTM", "Dense(4) output OHLC", "model utama D1"], "green_fill", "green", "bilstm")
    add_rect(slide, 10.72, 3.55, 2.05, 1.2, "teal_fill", "teal")
    add_gear_icon(slide, 10.9, 3.8, 0.78, "teal")
    add_text(slide, "Optimasi lanjut", 11.55, 3.73, 1.05, 0.18, 9, "ink", True)
    add_multiline_text(slide, ["fitur volatilitas/teknikal", "struktur NN baru", "loss/constraint candle"], 11.55, 4.0, 1.0, 0.55, 6, "muted")
    for x in [3.7, 7.05, 10.4]:
        add_arrow(slide, x, 4.15, x + 0.25, 4.15, "line", 1.0)

    # Decision and interpretation row
    add_rect(slide, 0.65, 5.15, 3.85, 0.85, "blue_fill", "blue")
    add_metrics_icon(slide, 0.88, 5.32, 0.72, "blue")
    add_text(slide, "H4 final", 1.65, 5.28, 0.9, 0.18, 10, "ink", True)
    add_multiline_text(slide, ["FLF-LSTM terbaik", "MAE 10.5792 | MAE/ATR12 35.91%"], 1.65, 5.55, 2.55, 0.28, 7, "muted")

    add_rect(slide, 4.75, 5.15, 3.85, 0.85, "green_fill", "green")
    add_metrics_icon(slide, 4.98, 5.32, 0.72, "green")
    add_text(slide, "D1 final", 5.75, 5.28, 0.9, 0.18, 10, "ink", True)
    add_multiline_text(slide, ["FLF-BiLSTM terbaik", "MAE 26.2271 | MAE/ATR12 32.26%"], 5.75, 5.55, 2.55, 0.28, 7, "muted")

    add_rect(slide, 8.85, 5.15, 3.78, 0.85, "red_fill", "red")
    add_diagnostic_icon(slide, 9.08, 5.32, 0.72, "red")
    add_text(slide, "Temuan kunci", 9.82, 5.28, 1.1, 0.18, 10, "ink", True)
    add_multiline_text(slide, ["FLF > ARIMA agregat", "shock candle masih underreact"], 9.82, 5.55, 2.25, 0.28, 7, "muted")

    # Footer guardrail
    add_rect(slide, 0.35, 6.45, 12.28, 0.58, "white", "slate_line")
    add_text(slide, "Kontrol metodologis:", 0.55, 6.62, 1.4, 0.16, 8, "ink", True)
    add_text(slide, "Jangan campur WF72 last5 | Jangan pakai fold 17-21 sebagai final | Semua eksperimen baru dibandingkan terhadap baseline TVT v02 fold 19-21", 1.9, 6.62, 10.3, 0.16, 7, "muted")

    PPTX_OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_OUT)


def write_manifest() -> None:
    text = f"""# Manifest Gambar Metodologi TVT v02 Satu Halaman

Dibuat: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Output:

- `{PPTX_OUT.name}`

Karakter:

- 1 slide widescreen.
- Dibuat dengan `python-pptx`.
- Semua komponen diagram berupa shape/line/text PowerPoint editable.
- Tidak memakai gambar raster.

Ikon editable yang dibuat dari shape:

- database data EUR/USD
- candlestick OHLC
- timeline split train_core-validation-test
- neural network LSTM/BiLSTM
- chart ARIMA
- metrik/bar chart
- diagnostik/magnifier
- gear optimasi

Isi metodologi:

- TVT v02 last3.
- H4 dan D1.
- ARIMA, FLF-LSTM, FLF-BiLSTM.
- Tuning fold 13-18.
- Evaluasi fold 19-21.
- H4: 71 bulan train_core, 1 bulan validation, 1 bulan test.
- D1: 69 bulan train_core, 3 bulan validation, 1 bulan test.
- H4 final: FLF-LSTM.
- D1 final: FLF-BiLSTM.
- Ruang optimasi lanjutan: fitur volatilitas/teknikal, struktur neural network baru, dan loss/constraint candle.
"""
    MANIFEST_OUT.write_text(text, encoding="utf-8")


def main() -> int:
    build_deck()
    write_manifest()
    print(f"wrote {PPTX_OUT}")
    print(f"wrote {MANIFEST_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
