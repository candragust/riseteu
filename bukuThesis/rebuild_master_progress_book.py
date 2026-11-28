#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from docx import Document
from docxcompose.composer import Composer

from markdown_docx_builder import build_docx
from merge_progress_master import normalize_document_fonts, sanitize_docx_font_tokens


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE_MASTER = ROOT / "master_buku_progres_tesis_v09.docx"
DEFAULT_TEMPLATE = ROOT / "progress_book_style_template.docx"
DEFAULT_OUTPUT = ROOT / "master_buku_progres_tesis_v10.docx"
DEFAULT_CHAPTERS = [
    ROOT / "Progres_bab_metodologi.docx",
    ROOT / "Progres_bab_implementasi_hasil.docx",
    ROOT / "Progres_bab_progress_penelitian.docx",
    ROOT / "Progres_bab_skenario_pengujian.docx",
    ROOT / "Progres_bagian_akhir_v01.docx",
]
DEFAULT_MD_APPENDICES = [
    (ROOT / "naskah" / "06_daftar_pustaka.md", ROOT / "Progres_daftar_pustaka.docx"),
    (ROOT / "naskah" / "07_lampiran.md", ROOT / "Progres_lampiran.docx"),
]


def trim_after_heading(source_docx: Path, output_docx: Path, stop_heading: str) -> None:
    shutil.copy2(source_docx, output_docx)
    doc = Document(output_docx)
    target_paragraph = None
    for paragraph in doc.paragraphs:
        if " ".join(paragraph.text.split()) == stop_heading:
            target_paragraph = paragraph
            break
    if target_paragraph is None:
        raise ValueError(f"Tidak menemukan heading pemotong: {stop_heading}")

    body = doc._body._body
    start = target_paragraph._p
    remove = False
    for element in list(body):
        if element is start:
            remove = True
        if remove and not element.tag.endswith("sectPr"):
            body.remove(element)

    doc.save(output_docx)


def build_markdown_sections(template_docx: Path) -> list[Path]:
    outputs: list[Path] = []
    for input_md, output_docx in DEFAULT_MD_APPENDICES:
        build_docx(
            input_md,
            output_docx,
            template_docx,
            title=input_md.stem,
            keep_header_footer=False,
        )
        outputs.append(output_docx)
    return outputs


def merge_documents(base_docx: Path, chapter_docxs: list[Path], output_docx: Path) -> None:
    base_doc = Document(base_docx)
    composer = Composer(base_doc)
    for chapter_path in chapter_docxs:
        if not chapter_path.exists():
            raise FileNotFoundError(f"Dokumen chapter tidak ditemukan: {chapter_path}")
        base_doc.add_page_break()
        composer.append(Document(chapter_path))

    composer.save(output_docx)
    normalize_document_fonts(output_docx)
    sanitize_docx_font_tokens(output_docx, ["Aptos", "Calibri"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild master buku progres tesis dari dokumen chapter terbaru.")
    parser.add_argument("--source-master", type=Path, default=DEFAULT_SOURCE_MASTER)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--stop-heading",
        default="H. METODOLOGI PENELITIAN / DESAIN SISTEM",
        help="Heading pertama yang akan dipotong dari source master untuk membentuk base cover+bab awal.",
    )
    args = parser.parse_args()

    for chapter in DEFAULT_CHAPTERS:
        if not chapter.exists():
            raise FileNotFoundError(f"Chapter tidak ditemukan: {chapter}")
    if not args.source_master.exists():
        raise FileNotFoundError(f"Source master tidak ditemukan: {args.source_master}")
    if not args.template.exists():
        raise FileNotFoundError(f"Template style tidak ditemukan: {args.template}")

    with tempfile.TemporaryDirectory(prefix="rebuild_master_progress_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        base_docx = tmpdir_path / "base_cover_bab_awal.docx"
        trim_after_heading(args.source_master, base_docx, args.stop_heading)
        appendix_docxs = build_markdown_sections(args.template)
        merge_documents(base_docx, DEFAULT_CHAPTERS + appendix_docxs, args.output)

    print(args.output.resolve())


if __name__ == "__main__":
    main()
