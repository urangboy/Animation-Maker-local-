"""Desktop & local launcher entrypoint for Anim Maker."""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from app.config import APP_NAME, ensure_dirs
from app.server import app


def _find_free_port(preferred: int = 8765) -> int:
    for port in [preferred] + list(range(8766, 8799)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 15.0) -> None:
    import urllib.request

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)


def _open_ui(url: str, no_browser: bool = False) -> None:
    if no_browser:
        return

    _wait_for_server(url)

    # Prefer native Edge WebView2 desktop window on Windows if pywebview is installed
    try:
        import webview  # type: ignore

        webview.create_window(APP_NAME, url, width=1480, height=920, min_size=(1100, 720))
        webview.start()
        return
    except Exception:
        pass

    # Fallback: open user's browser cleanly
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Anim Maker local studio.")
    parser.add_argument("--port", type=int, default=8765, help="Local port to bind")
    parser.add_argument("--no-browser", action="store_true", help="Do not launch browser/window")
    parser.add_argument("--download-only", action="store_true", help="Download models and exit")
    args = parser.parse_args()

    ensure_dirs()

    if args.download_only:
        from app.downloader import download_all_models

        download_all_models(cli_progress=True)
        return

    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    print(f"\n  {APP_NAME} is running locally at: {url}\n  Keep this window open while using the app.\n", flush=True)

    # If pywebview is available and not headless, run uvicorn in background thread and webview on main thread
    use_webview = False
    if not args.no_browser and sys.platform == "win32":
        try:
            import webview  # type: ignore  # noqa: F401

            use_webview = True
        except Exception:
            use_webview = False

    if use_webview:
        import webview  # type: ignore

        srv_thread = threading.Thread(
            target=uvicorn.run,
            args=(app,),
            kwargs={"host": "127.0.0.1", "port": port, "log_level": "warning"},
            daemon=True,
        )
        srv_thread.start()
        _wait_for_server(url)
        webview.create_window(APP_NAME, url, width=1480, height=920, min_size=(1100, 720))
        webview.start()
        return

    if not args.no_browser:
        threading.Thread(target=_open_ui, args=(url, False), daemon=True).start()

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
