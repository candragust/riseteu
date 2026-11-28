# Lampiran Artefak

Folder ini disiapkan untuk daftar artefak eksperimen yang akan dirujuk di lampiran tesis.

Artefak utama tetap berada di folder eksperimen aslinya. Folder ini cukup menyimpan indeks, caption, dan catatan pemakaian agar naskah tidak bergantung pada salinan file yang terpisah.

## Konversi HTML TVT v02 ke PDF

Runner:

- `scripts/run_tvt_v02_html_pdf_conversion.sh`

Detached launcher:

- `scripts/launch_tvt_v02_html_pdf_detached.sh`

Output default:

- `pdf_tvt_v02/`

Contoh:

```bash
scripts/run_tvt_v02_html_pdf_conversion.sh --dry-run
scripts/launch_tvt_v02_html_pdf_detached.sh --overwrite
```

Catatan print:

- default memakai `A3 landscape`;
- runner menyuntik CSS/JS print sementara agar grafik Plotly dan tabel lebar tidak mudah terpotong;
- HTML sumber tidak diubah.
