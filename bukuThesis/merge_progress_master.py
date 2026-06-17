#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt
from docxcompose.composer import Composer


ROOT = Path(__file__).resolve().parent
DEFAULT_MASTER = ROOT / "master_buku_progres_tesis.docx"
DEFAULT_OUTPUT = ROOT / "master_buku_progres_tesis.docx"
DEFAULT_BACKUP = ROOT / "master_buku_progres_tesis.before_merge_hijk.docx"
DEFAULT_CHAPTERS = [
    ROOT / "Progres_bab_metodologi.docx",
    ROOT / "Progres_bab_implementasi_hasil.docx",
    ROOT / "Progres_bab_progress_penelitian.docx",
    ROOT / "Progres_bab_skenario_pengujian.docx",
]


def contains_heading(doc: Document, needle: str) -> bool:
    return any(needle in p.text for p in doc.paragraphs)


def count_cover_markers(doc: Document) -> int:
    markers = {"PROPOSAL TESIS", "PROGRES TESIS", "BUKU PROGRES TESIS"}
    count = 0
    for p in doc.paragraphs:
        text = " ".join(p.text.split())
        if text in markers:
            count += 1
    return count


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


def normalize_document_fonts(path: Path, font_name: str = "Times New Roman") -> None:
    doc = Document(path)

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

    def para_size(name: str) -> float:
        if name in {"Heading 1", "Title"}:
            return 14
        return 12

    for para in doc.paragraphs:
        for run in para.runs:
            set_run_font(run, font_name, para_size(para.style.name))

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    for run in para.runs:
                        set_run_font(run, font_name, 10)

    doc.save(path)


def sanitize_docx_font_tokens(path: Path, font_names: list[str]) -> None:
    with ZipFile(path, "r") as zin:
        blobs = {item.filename: zin.read(item.filename) for item in zin.infolist()}

    for name in ("word/document.xml", "word/styles.xml"):
        if name in blobs:
            text = blobs[name].decode("utf-8")
            for old_font in font_names:
                text = text.replace(f'"{old_font}"', '"Times New Roman"')
            blobs[name] = text.encode("utf-8")

    with ZipFile(path, "w", compression=ZIP_DEFLATED) as zout:
        for name, data in blobs.items():
            zout.writestr(name, data)


def merge_master(master_path: Path, output_path: Path, backup_path: Path, chapters: list[Path]) -> None:
    for chapter in chapters:
        if not chapter.exists():
            raise FileNotFoundError(f"Chapter tidak ditemukan: {chapter}")

    if not master_path.exists():
        raise FileNotFoundError(f"Master tidak ditemukan: {master_path}")

    if output_path.resolve() == master_path.resolve():
        shutil.copy2(master_path, backup_path)

    master_doc = Document(master_path)
    if count_cover_markers(master_doc) > 1:
        raise RuntimeError(
            "Dokumen master mengandung cover lebih dari satu. Gunakan master yang bersih sebelum merge."
        )
    if contains_heading(master_doc, "H. METODOLOGI PENELITIAN / DESAIN SISTEM"):
        raise RuntimeError(
            "Dokumen master sudah mengandung bab H. Gunakan dokumen dasar cover+bab awal atau backup sebelum merge."
        )
    for heading in [
        "I. IMPLEMENTASI DAN PERCOBAAN / HASIL DAN PEMBAHASAN",
        "J. PROGRESS PENELITIAN",
        "K. SKENARIO PENGUJIAN",
    ]:
        if contains_heading(master_doc, heading):
            raise RuntimeError(
                f"Dokumen master sudah mengandung '{heading}'. Gunakan dokumen dasar cover+bab awal atau backup sebelum merge."
            )

    composer = Composer(master_doc)
    for chapter_path in chapters:
        master_doc.add_page_break()
        composer.append(Document(chapter_path))

    composer.save(output_path)
    normalize_document_fonts(output_path)
    sanitize_docx_font_tokens(output_path, ["Aptos", "Calibri"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Gabungkan bab H-K ke master progres tesis.")
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP)
    parser.add_argument("--chapters", nargs="+", type=Path, default=DEFAULT_CHAPTERS)
    args = parser.parse_args()

    merge_master(args.master, args.output, args.backup, args.chapters)
    print(args.output.resolve())
    print(args.backup.resolve())


if __name__ == "__main__":
    main()
