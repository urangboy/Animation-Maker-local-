"""Builds Anim Maker Portable ZIP release and (when makensis is installed) Windows .exe installer."""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = Path(__file__).resolve().parent / "dist"
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

TOP_FILES = [
    "Install-and-Run.bat",
    "setup-and-start.bat",
    "Uninstall.bat",
    "README.md",
    "LICENSE",
    "VERSION",
    "CHANGELOG.md",
    "requirements.txt",
]

EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", "uploads", "library"}
EXCLUDED_FILES = {"bone_mappings.json", ".DS_Store", "Thumbs.db"}


def build_portable_zip() -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DIST_DIR / f"AnimMaker-Portable-v{VERSION}.zip"
    root_prefix = Path(f"AnimMaker-v{VERSION}")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in TOP_FILES:
            src = ROOT / fname
            if src.is_file():
                zf.write(src, str(root_prefix / fname))

        for folder in ("app", "docs"):
            base = ROOT / folder
            for path in sorted(base.rglob("*")):
                if path.is_dir():
                    continue
                if any(part in EXCLUDED_DIRS for part in path.parts):
                    continue
                if path.name in EXCLUDED_FILES:
                    continue
                rel = path.relative_to(ROOT)
                zf.write(path, str(root_prefix / rel))

        # Include empty models/ and output/ folders with .gitkeep + models/README.md
        for rel in ("models/.gitkeep", "models/README.md", "output/.gitkeep"):
            src = ROOT / rel
            if src.is_file():
                zf.write(src, str(root_prefix / rel))

    print(f"Built Portable ZIP: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")
    return zip_path


def build_nsis_installer() -> Path | None:
    makensis = shutil.which("makensis")
    if not makensis:
        print("makensis not found on PATH; skipping .exe compilation.")
        return None
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    nsi_path = Path(__file__).resolve().parent / "anim_maker.nsi"
    subprocess.run([makensis, str(nsi_path)], cwd=str(nsi_path.parent), check=True)
    exe_path = DIST_DIR / f"AnimMaker-Setup-v{VERSION}.exe"
    if exe_path.is_file():
        print(f"Built Windows Installer: {exe_path} ({exe_path.stat().st_size / (1024*1024):.2f} MB)")
        return exe_path
    return None


if __name__ == "__main__":
    build_portable_zip()
    build_nsis_installer()
