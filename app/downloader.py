"""Resumable offline-ready downloader for MoMask and CLIP pretrained weights."""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from app.config import (
    CLIP_DIR,
    CLIP_MODEL_PATH,
    CLIP_MODEL_SHA256,
    CLIP_MODEL_URL,
    CLIP_SIZE_BYTES,
    MOMASK_GDRIVE_FILE_ID,
    MOMASK_T2M_DIR,
    MOMASK_ZIP_SIZE_BYTES,
    REQUIRED_MOMASK_FILES,
    TOTAL_MODEL_DOWNLOAD_BYTES,
    ensure_dirs,
)


@dataclass
class DownloadState:
    active: bool = False
    completed: bool = False
    stage: str = "idle"
    message: str = "Ready to download AI models (~518 MB total)."
    downloaded_bytes: int = 0
    total_bytes: int = TOTAL_MODEL_DOWNLOAD_BYTES
    percent: float = 0.0
    error: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "active": self.active,
                "completed": self.completed,
                "stage": self.stage,
                "message": self.message,
                "downloaded_bytes": self.downloaded_bytes,
                "total_bytes": self.total_bytes,
                "percent": round(self.percent, 1),
                "error": self.error,
                "models_ready": are_models_ready(),
            }


_STATE = DownloadState()


def are_models_ready() -> bool:
    return all(p.is_file() and p.stat().st_size > 0 for p in REQUIRED_MOMASK_FILES) and (
        CLIP_MODEL_PATH.is_file() and CLIP_MODEL_PATH.stat().st_size > 300_000_000
    )


def get_download_status() -> dict:
    ready = are_models_ready()
    data = _STATE.to_dict()
    if ready and not data["active"]:
        data["completed"] = True
        data["percent"] = 100.0
        data["stage"] = "ready"
        data["message"] = "All AI models are downloaded and ready for offline use."
    return data


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_with_resume(
    url: str,
    dest: Path,
    expected_total: int,
    base_offset: int,
    overall_total: int,
    expected_sha256: Optional[str] = None,
    cli_progress: bool = False,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # If final file already exists and passes checksum (if provided), skip
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is None or _sha256_file(dest) == expected_sha256:
            return
        dest.unlink()

    existing = part.stat().st_size if part.is_file() else 0
    headers = {"User-Agent": "AnimMaker/1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if existing > 0 and status != 206:
            existing = 0
            part.unlink(missing_ok=True)

        content_len = resp.headers.get("Content-Length")
        total_for_file = (int(content_len) + existing) if content_len else expected_total

        mode = "ab" if existing > 0 else "wb"
        downloaded = existing
        last_cli_pct = -1
        with open(part, mode) as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                overall_done = min(base_offset + downloaded, overall_total)
                pct = min(99.5, 100.0 * overall_done / max(overall_total, 1))
                with _STATE._lock:
                    _STATE.downloaded_bytes = overall_done
                    _STATE.percent = pct
                if cli_progress:
                    int_pct = int(pct)
                    if int_pct != last_cli_pct and int_pct % 5 == 0:
                        last_cli_pct = int_pct
                        print(f"  Progress: {int_pct}% ({overall_done / (1024*1024):.1f} / {overall_total / (1024*1024):.1f} MB)", flush=True)

    if expected_sha256 and _sha256_file(part) != expected_sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file failed integrity check: {dest.name}")

    part.replace(dest)


def _download_momask_zip(zip_path: Path, cli_progress: bool = False) -> None:
    if all(p.is_file() and p.stat().st_size > 0 for p in REQUIRED_MOMASK_FILES):
        return

    ensure_dirs()
    import gdown

    part_zip = zip_path.with_suffix(".zip.part")
    with _STATE._lock:
        _STATE.stage = "momask"
        _STATE.message = "Downloading MoMask motion model (~180 MB)..."

    if cli_progress:
        print("Downloading MoMask HumanML3D weights (~180 MB) from official authors' link...", flush=True)

    # gdown handles Google Drive confirmation tokens & resume cleanly
    if not zip_path.is_file() or zip_path.stat().st_size < 100_000_000:
        downloaded_path = gdown.download(
            id=MOMASK_GDRIVE_FILE_ID,
            output=str(part_zip),
            quiet=not cli_progress,
            resume=True,
        )
        if not downloaded_path or not Path(downloaded_path).is_file():
            raise RuntimeError(
                "Could not download MoMask weights from Google Drive. "
                "Please check your internet connection and click Download again (resume is supported)."
            )
        Path(downloaded_path).replace(zip_path)

    with _STATE._lock:
        _STATE.downloaded_bytes = MOMASK_ZIP_SIZE_BYTES
        _STATE.percent = 100.0 * MOMASK_ZIP_SIZE_BYTES / TOTAL_MODEL_DOWNLOAD_BYTES
        _STATE.stage = "extracting"
        _STATE.message = "Unpacking MoMask model files..."

    if cli_progress:
        print("Extracting MoMask weights...", flush=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(MOMASK_T2M_DIR)

    zip_path.unlink(missing_ok=True)

    if not all(p.is_file() and p.stat().st_size > 0 for p in REQUIRED_MOMASK_FILES):
        raise RuntimeError("MoMask archive unpacked, but some checkpoint files are missing.")


def download_all_models(cli_progress: bool = False) -> None:
    ensure_dirs()
    if are_models_ready():
        with _STATE._lock:
            _STATE.active = False
            _STATE.completed = True
            _STATE.stage = "ready"
            _STATE.percent = 100.0
            _STATE.downloaded_bytes = TOTAL_MODEL_DOWNLOAD_BYTES
            _STATE.message = "All AI models are downloaded and ready for offline use."
            _STATE.error = None
        return

    with _STATE._lock:
        if _STATE.active:
            return
        _STATE.active = True
        _STATE.completed = False
        _STATE.error = None
        _STATE.downloaded_bytes = 0
        _STATE.total_bytes = TOTAL_MODEL_DOWNLOAD_BYTES
        _STATE.percent = 0.0

    try:
        zip_path = MOMASK_T2M_DIR / "humanml3d_models.zip"
        _download_momask_zip(zip_path, cli_progress=cli_progress)

        with _STATE._lock:
            _STATE.stage = "clip"
            _STATE.message = "Downloading CLIP text encoder (~338 MB)..."
        if cli_progress:
            print("Downloading OpenAI CLIP ViT-B/32 (~338 MB)...", flush=True)

        _download_with_resume(
            url=CLIP_MODEL_URL,
            dest=CLIP_MODEL_PATH,
            expected_total=CLIP_SIZE_BYTES,
            base_offset=MOMASK_ZIP_SIZE_BYTES,
            overall_total=TOTAL_MODEL_DOWNLOAD_BYTES,
            expected_sha256=CLIP_MODEL_SHA256,
            cli_progress=cli_progress,
        )

        with _STATE._lock:
            _STATE.active = False
            _STATE.completed = True
            _STATE.stage = "ready"
            _STATE.downloaded_bytes = TOTAL_MODEL_DOWNLOAD_BYTES
            _STATE.percent = 100.0
            _STATE.message = "All AI models downloaded! Anim Maker now works 100% offline."
            _STATE.error = None
        if cli_progress:
            print("All AI models ready!", flush=True)
    except Exception as exc:
        with _STATE._lock:
            _STATE.active = False
            _STATE.completed = False
            _STATE.stage = "error"
            _STATE.error = str(exc)
            _STATE.message = f"Download paused or failed: {exc}"
        if cli_progress:
            print(f"ERROR: {exc}", flush=True)
            raise


def start_background_download() -> dict:
    if not _STATE.active and not are_models_ready():
        t = threading.Thread(target=download_all_models, kwargs={"cli_progress": False}, daemon=True)
        t.start()
    return get_download_status()


if __name__ == "__main__":
    download_all_models(cli_progress=True)
