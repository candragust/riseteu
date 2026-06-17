#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from markdown_docx_builder import build_docx, extract_title


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "buku_progres_tesis_forex.md"
DEFAULT_OUTPUT = ROOT / "buku_progres_tesis_forex.docx"
DEFAULT_TEMPLATE = ROOT / "progress_book_style_template.docx"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build progress-book DOCX from markdown.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--keep-header-footer", action="store_true")
    args = parser.parse_args()

    markdown_text = args.input.read_text(encoding="utf-8")
    title = args.title or extract_title(markdown_text)
    build_docx(
        args.input,
        args.output,
        args.template,
        title,
        keep_header_footer=args.keep_header_footer,
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
