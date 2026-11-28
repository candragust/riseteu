#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.shared import Pt
from docx.shared import RGBColor

try:
    from PIL import Image, ImageChops
except ImportError:  # pragma: no cover - generator still works without Pillow.
    Image = None
    ImageChops = None


IMAGE_TRIM_PADDING_PX = 12
IMAGE_TRIM_TOLERANCE = 8


def strip_inline_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"(?<!\w)__([^_\n]+)__(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", text)
    return text.strip()


def set_font(run, name: str = "Times New Roman", size: int = 12, bold: bool = False) -> None:
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def style_paragraph(paragraph, *, size: int = 12, bold: bool = False, center: bool = False) -> None:
    paragraph.paragraph_format.line_spacing = 1.5
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    if center:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for run in paragraph.runs:
        set_font(run, size=size, bold=bold)


def set_heading_styles(doc: Document) -> None:
    for style_name in ("Heading 1", "Heading 2", "Heading 3", "Heading 4"):
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        style.font.color.rgb = RGBColor(0, 0, 0)


def add_page_number_field(paragraph, start_value: int) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    paragraph.add_run()._r.append(begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    paragraph.add_run()._r.append(instr)

    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    paragraph.add_run()._r.append(separate)

    paragraph.add_run(str(start_value))

    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    paragraph.add_run()._r.append(end)

    for run in paragraph.runs:
        set_font(run, size=12)


def configure_page_numbering(doc: Document, start_value: int = 31) -> None:
    section = doc.sections[0]
    footer = section.footer
    paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    paragraph.clear()
    add_page_number_field(paragraph, start_value)

    sect_pr = section._sectPr
    pg_num_type = sect_pr.find(qn("w:pgNumType"))
    if pg_num_type is None:
        pg_num_type = OxmlElement("w:pgNumType")
        sect_pr.append(pg_num_type)
    pg_num_type.set(qn("w:start"), str(start_value))
    pg_num_type.set(qn("w:fmt"), "decimal")


def full_bold_markdown(text: str) -> tuple[str, bool]:
    match = re.fullmatch(r"\*\*(.+)\*\*", text)
    if not match:
        return text, False
    return match.group(1).strip(), True


def add_heading(doc: Document, text: str, level: int) -> None:
    p = doc.add_paragraph()
    if level == 1:
        p.style = "Heading 1"
    elif level == 2:
        p.style = "Heading 2"
    elif level == 3:
        p.style = "Heading 3"
    elif level >= 4:
        p.style = "Heading 4"
    run = p.add_run(strip_inline_markdown(text))
    if level == 1:
        size = 16
    elif level == 2:
        size = 14
    elif level == 3:
        size = 12
    elif level == 4:
        size = 12
    else:
        size = 12
    set_font(run, size=size, bold=True)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)


def add_image(doc: Document, image_path: Path, caption: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    picture_path = prepare_docx_image(image_path)
    try:
        run.add_picture(str(picture_path), width=Inches(6.2))
    finally:
        if picture_path != image_path:
            picture_path.unlink(missing_ok=True)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)

    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cp.add_run(strip_inline_markdown(caption))
        set_font(run, size=11, bold=False)
        cp.paragraph_format.line_spacing = 1.5
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.space_before = Pt(0)


def prepare_docx_image(image_path: Path) -> Path:
    """Return a temporary copy with outer white margins trimmed, if useful."""
    if Image is None or ImageChops is None:
        return image_path

    try:
        with Image.open(image_path) as img:
            rgb = img.convert("RGBA")
            white_bg = Image.new("RGBA", rgb.size, (255, 255, 255, 255))
            flattened = Image.alpha_composite(white_bg, rgb).convert("RGB")
            background = Image.new("RGB", flattened.size, "white")
            diff = ImageChops.difference(flattened, background).convert("L")
            mask = diff.point(lambda px: 255 if px > IMAGE_TRIM_TOLERANCE else 0)
            bbox = mask.getbbox()
            if bbox is None:
                return image_path

            left, top, right, bottom = bbox
            left = max(0, left - IMAGE_TRIM_PADDING_PX)
            top = max(0, top - IMAGE_TRIM_PADDING_PX)
            right = min(flattened.width, right + IMAGE_TRIM_PADDING_PX)
            bottom = min(flattened.height, bottom + IMAGE_TRIM_PADDING_PX)

            if (left, top, right, bottom) == (0, 0, flattened.width, flattened.height):
                return image_path

            cropped = flattened.crop((left, top, right, bottom))
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
            tmp_path = Path(tmp.name)
            tmp.close()
            cropped.save(tmp_path)
            return tmp_path
    except Exception:
        return image_path


def set_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        elem = OxmlElement(f"w:{edge}")
        elem.set(qn("w:val"), "single")
        elem.set(qn("w:sz"), "8" if edge in {"top", "left", "bottom", "right"} else "6")
        elem.set(qn("w:space"), "0")
        elem.set(qn("w:color"), "auto")
        borders.append(elem)
    tbl_pr.append(borders)


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    col_count = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=col_count)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    for r_idx, row in enumerate(rows):
        for c_idx in range(col_count):
            text = strip_inline_markdown(row[c_idx]) if c_idx < len(row) else ""
            cell = table.cell(r_idx, c_idx)
            cell.text = text
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.space_before = Pt(0)
                if r_idx == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for run in p.runs:
                    set_font(run, size=12, bold=(r_idx == 0))


def build_doc(markdown_path: Path, output_path: Path) -> None:
    text = markdown_path.read_text(encoding="utf-8-sig")
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    set_heading_styles(doc)
    configure_page_numbering(doc, start_value=31)

    table_rows: list[list[str]] = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            add_table(doc, table_rows)
            table_rows = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            flush_table()
            doc.add_paragraph("")
            continue

        heading_match = re.match(r"^(#{1,5})\s+(.+)$", stripped)
        if heading_match:
            flush_table()
            level = len(heading_match.group(1))
            add_heading(doc, heading_match.group(2), level)
            continue

        image_match = re.match(r"^!\[(.*)\]\((.+)\)$", stripped)
        if image_match:
            flush_table()
            caption = image_match.group(1).strip()
            raw_path = image_match.group(2).strip()
            image_path = (markdown_path.parent / raw_path).resolve()
            if image_path.exists():
                add_image(doc, image_path, caption or None)
            else:
                p = doc.add_paragraph()
                run = p.add_run(f"[Gambar tidak ditemukan: {raw_path}]")
                set_font(run, size=11)
                style_paragraph(p, size=11)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            is_separator = all(re.fullmatch(r"[: -]+", c or "-") for c in cells)
            if not is_separator:
                table_rows.append(cells)
            continue

        flush_table()
        p = doc.add_paragraph()
        paragraph_text, is_bold = full_bold_markdown(stripped)
        run = p.add_run(strip_inline_markdown(paragraph_text))
        set_font(run, size=12, bold=is_bold)
        is_table_caption = is_bold
        style_paragraph(p, bold=is_bold, center=is_table_caption)

    flush_table()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: build_chapter_docx.py <input.md> <output.docx>")
        return 1
    build_doc(Path(sys.argv[1]), Path(sys.argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
