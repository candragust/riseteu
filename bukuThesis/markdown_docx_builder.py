#!/usr/bin/env python3
from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


HEADING_STYLES = {
    1: "Title",
    2: "Heading1",
    3: "Heading2",
    4: "Heading3",
    5: "Heading4",
}

BODY_SPACING = '<w:spacing w:after="0" w:line="360" w:lineRule="auto"/>'
SINGLE_SPACING = '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'


def strip_inline_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    return text.strip()


def make_run(text: str) -> str:
    escaped = html.escape(text)
    return f'<w:r><w:t xml:space="preserve">{escaped}</w:t></w:r>'


def make_paragraph(
    text: str,
    style: str | None = None,
    *,
    align: str | None = None,
    spacing_xml: str | None = None,
) -> str:
    text = strip_inline_markdown(text)
    ppr_parts: list[str] = []
    if style:
        ppr_parts.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr_parts.append(f'<w:jc w:val="{align}"/>')
    if spacing_xml:
        ppr_parts.append(spacing_xml)
    ppr = f"<w:pPr>{''.join(ppr_parts)}</w:pPr>" if ppr_parts else ""
    if not text:
        return f"<w:p>{ppr}</w:p>" if ppr else "<w:p/>"
    return f"<w:p>{ppr}{make_run(text)}</w:p>"


def make_page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def make_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(row) for row in rows)
    col_width = 2200
    grid = "".join(f'<w:gridCol w:w="{col_width}"/>' for _ in range(col_count))

    def cell_xml(text: str, header: bool = False) -> str:
        text = strip_inline_markdown(text)
        p_style = (
            f'<w:pPr><w:jc w:val="center"/>{SINGLE_SPACING}</w:pPr>'
            if header
            else f"<w:pPr>{SINGLE_SPACING}</w:pPr>"
        )
        run = make_run(text)
        shd = '<w:shd w:val="clear" w:fill="EDEDED"/>' if header else ""
        return (
            f'<w:tc><w:tcPr><w:tcW w:w="{col_width}" w:type="dxa"/>{shd}</w:tcPr>'
            f'<w:p>{p_style}{run}</w:p></w:tc>'
        )

    row_xml = []
    for i, row in enumerate(rows):
        padded = row + [""] * (col_count - len(row))
        cells = "".join(cell_xml(cell, header=(i == 0)) for cell in padded)
        row_xml.append(f"<w:tr>{cells}</w:tr>")

    return (
        '<w:tbl>'
        '<w:tblPr>'
        '<w:tblW w:w="0" w:type="auto"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
        '<w:left w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
        '<w:right w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
        '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="auto"/>'
        '<w:insideV w:val="single" w:sz="6" w:space="0" w:color="auto"/>'
        '</w:tblBorders>'
        '</w:tblPr>'
        f'<w:tblGrid>{grid}</w:tblGrid>'
        + "".join(row_xml)
        + '</w:tbl>'
    )


def markdown_to_paragraphs(markdown_text: str) -> list[str]:
    paragraphs: list[str] = []
    table_rows: list[list[str]] = []
    pagebreak_count = 0

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            paragraphs.append(make_table(table_rows))
            paragraphs.append(make_paragraph("", spacing_xml=BODY_SPACING))
            table_rows = []

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if stripped in {"::: pagebreak", "<!-- PAGEBREAK -->"}:
            flush_table()
            paragraphs.append(make_page_break())
            pagebreak_count += 1
            continue

        in_cover = pagebreak_count == 0
        in_toc = pagebreak_count == 1

        if not stripped:
            flush_table()
            spacing_xml = SINGLE_SPACING if in_cover else BODY_SPACING
            paragraphs.append(make_paragraph("", spacing_xml=spacing_xml))
            continue

        heading_match = re.match(r"^(#{1,5})\s+(.+)$", stripped)
        if heading_match:
            flush_table()
            level = len(heading_match.group(1))
            style = HEADING_STYLES.get(level)
            heading_text = heading_match.group(2)
            align = "center" if in_cover or (in_toc and heading_text.upper() == "DAFTAR ISI") else None
            spacing_xml = SINGLE_SPACING if in_cover else None
            paragraphs.append(make_paragraph(heading_text, style, align=align, spacing_xml=spacing_xml))
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [strip_inline_markdown(cell.strip()) for cell in stripped.strip("|").split("|")]
            is_separator = all(re.fullmatch(r"[:\- ]+", cell or "-") for cell in cells)
            if is_separator:
                continue
            table_rows.append(cells)
            continue

        if stripped.startswith("- "):
            flush_table()
            paragraphs.append(make_paragraph(f"- {stripped[2:]}", "ListParagraph", spacing_xml=BODY_SPACING))
            continue

        if re.match(r"^\d+\.\s+", stripped):
            flush_table()
            paragraphs.append(make_paragraph(stripped, "ListParagraph", spacing_xml=BODY_SPACING))
            continue

        flush_table()
        if in_cover:
            paragraphs.append(make_paragraph(stripped, "Normal", align="center", spacing_xml=SINGLE_SPACING))
        else:
            paragraphs.append(make_paragraph(stripped, "Normal", spacing_xml=BODY_SPACING))

    flush_table()
    return paragraphs


def build_core_properties(title: str, subject: str = "Draft buku progres tesis") -> str:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>{html.escape(title)}</dc:title>
  <dc:subject>{html.escape(subject)}</dc:subject>
  <dc:creator>Candra Eko Agustinus</dc:creator>
  <cp:keywords>EURUSD, FLF, LSTM, BiLSTM, Tesis</cp:keywords>
  <dc:description>{html.escape(title)}</dc:description>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>
"""


def build_document_xml(
    template_document_xml: str,
    paragraphs: list[str],
    *,
    keep_header_footer: bool = False,
) -> str:
    body_start = template_document_xml.index("<w:body>") + len("<w:body>")
    body_end = template_document_xml.rindex("</w:body>")
    header = template_document_xml[:body_start]
    body = template_document_xml[body_start:body_end]

    sect_match = re.search(r"(<w:sectPr[\s\S]*?</w:sectPr>)\s*$", body)
    if not sect_match:
        raise RuntimeError("Tidak menemukan sectPr pada template DOCX.")

    sect_pr = sect_match.group(1)
    if not keep_header_footer:
        sect_pr = re.sub(r"<w:headerReference[^>]*/>", "", sect_pr)
        sect_pr = re.sub(r"<w:footerReference[^>]*/>", "", sect_pr)

    content = "".join(paragraphs) + sect_pr
    return header + content + "</w:body></w:document>"


def extract_title(markdown_text: str, fallback: str = "Draft Buku Progres Tesis") -> str:
    for raw in markdown_text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("# "):
            return strip_inline_markdown(stripped[2:])
    return fallback


def build_docx(
    input_md: Path,
    output_docx: Path,
    template_docx: Path,
    title: str,
    *,
    keep_header_footer: bool = False,
) -> None:
    markdown_text = input_md.read_text(encoding="utf-8")
    paragraphs = markdown_to_paragraphs(markdown_text)

    with ZipFile(template_docx, "r") as zin:
        template_document_xml = zin.read("word/document.xml").decode("utf-8")
        output_docx.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(output_docx, "w", compression=ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename in {"word/document.xml", "docProps/core.xml"}:
                    continue
                zout.writestr(item, zin.read(item.filename))

            zout.writestr(
                "word/document.xml",
                build_document_xml(
                    template_document_xml,
                    paragraphs,
                    keep_header_footer=keep_header_footer,
                ),
            )
            zout.writestr("docProps/core.xml", build_core_properties(title))
