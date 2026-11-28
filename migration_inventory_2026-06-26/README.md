# Migration inventory - 2026-06-26

Folder ini berisi inventaris untuk pindah komputer dari mesin `DESKTOP-06NL8CJ`.

## Ringkasan mesin

- OS: Windows 10 Pro 64-bit, version 10.0.19045.
- CPU/RAM: Intel Core i7-8665U, RAM sekitar 16 GB.
- GPU: Intel UHD Graphics 620. Tidak ada `nvidia-smi`, jadi setup TensorFlow saat ini CPU-only.
- Repo aktif: `D:\coding3\riseteu`, remote `https://github.com/candragust/riseteu.git`.

## Tool utama yang terpasang

- Git 2.52.0.windows.1 dan Git LFS 3.7.1.
- Node.js 24.13.0 dan npm 11.6.2.
- Python/Conda:
  - Conda base di `C:\CONDA`, Python 3.12.7.
  - Python launcher mengenali Python 3.13 dan 3.12.
  - Conda env: `base`, `my-conda-env`, `py312`, `python-3.6`.
- VS Code 1.125.1 lewat command `code`.
- WSL2: `Ubuntu-24.04` dan `Ubuntu`.
- Package manager Windows: `winget` 1.28.240.

Tidak ditemukan di PATH: `pnpm`, `yarn`, `bun`, `pipx`, `java`, `dotnet`, `php`, `composer`, `go`, `rustc`, `cargo`, `docker`, `choco`, `scoop`.

## File inventaris

- `vscode-extensions-with-versions.txt`: 36 extension VS Code dengan versi.
- `vscode-install-extensions.ps1`: script install ulang extension VS Code.
- `vscode-user-settings.json`: setting user VS Code dari `AppData\Roaming\Code\User`.
- `workspace-vscode-settings.json`: setting workspace `.vscode/settings.json`.
- `conda-env-list.txt`: daftar environment Conda.
- `conda-base.yml`, `conda-my-conda-env.yml`, `conda-py312.yml`, `conda-python-3.6.yml`: export Conda untuk rebuild environment.
- `pip-freeze-conda-base.txt`: 424 paket dari Python/Conda base.
- `requirements-project-minimal.txt`: dependency minimum yang paling relevan untuk repo ini.
- `npm-global.txt`: npm global package.
- `winget-export.json`: daftar aplikasi winget yang bisa diimport ulang.
- `winget-list.txt`: daftar aplikasi Windows lengkap dari `winget list`.
- `project-python-imports.txt`: modul Python yang terdeteksi dari script project.

## Restore cepat di komputer baru

1. Install Git, Git LFS, Anaconda/Miniconda, VS Code, Node.js, dan winget/App Installer.
2. Clone repo:

```powershell
git clone https://github.com/candragust/riseteu.git
cd riseteu
git lfs install
```

3. Restore VS Code extension:

```powershell
powershell -ExecutionPolicy Bypass -File .\migration_inventory_2026-06-26\vscode-install-extensions.ps1
```

4. Restore Conda environment utama:

```powershell
conda env create -f .\migration_inventory_2026-06-26\conda-base.yml -n riseteu-base
conda activate riseteu-base
pip install -r .\migration_inventory_2026-06-26\requirements-project-minimal.txt
```

5. Restore npm global bila dibutuhkan:

```powershell
npm install -g @openai/codex@0.128.0 opencode-ai@1.15.0 playwright@1.59.1
```

6. Restore aplikasi winget bila ingin mengikuti daftar aplikasi:

```powershell
winget import -i .\migration_inventory_2026-06-26\winget-export.json
```

## Catatan penting

- Folder `.venv_eda` di repo berbentuk virtualenv Linux (`bin/lib/share`), bukan virtualenv Windows (`Scripts`). Lebih aman rebuild environment daripada menyalin virtualenv itu apa adanya.
- Project ini tidak punya `requirements.txt`/`pyproject.toml` utama. Dependency saya infer dari import script dan environment Conda.
- `docxcompose` dipakai oleh script project tetapi tidak terpasang di Conda base saat dicek. Sudah dimasukkan ke `requirements-project-minimal.txt`.
- VS Code user setting menunjuk interpreter lama `c:\Users\Admin\AppData\Local\Programs\Python\Python313\python.exe`. Di komputer baru, ubah `python.defaultInterpreterPath` ke interpreter Conda/env yang baru.
- SSH ada di `C:\Users\Admin\.ssh` termasuk private key `id_ed25519`. Pindahkan secara aman manual, jangan commit ke git dan jangan taruh di folder project.
- Git global config:
  - name: `candragust`
  - email: `candramql@gmail.com`
