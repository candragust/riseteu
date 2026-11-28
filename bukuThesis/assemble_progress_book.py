#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PARTS_DIR = ROOT / "naskah"
DEFAULT_OUTPUT = ROOT / "buku_progres_tesis_forex.md"
PART_FILES = [
    "00_cover.md",
    "01_bab_awal.md",
    "02_metodologi.md",
    "03_implementasi_hasil.md",
    "04_progress_skenario.md",
    "05_bagian_akhir.md",
    "06_daftar_pustaka.md",
    "07_lampiran.md",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Gabungkan file modular buku progres tesis.")
    parser.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    chunks: list[str] = []
    for filename in PART_FILES:
        path = args.parts_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Bagian tidak ditemukan: {path}")
        chunks.append(path.read_text(encoding="utf-8").strip())

    content = "\n\n".join(chunks).rstrip() + "\n"
    args.output.write_text(content, encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
