"""Starts the work screen: `python -m webapp [--no-browser] [--port N]`."""
import argparse
import signal
import socket
import sys
import threading
import time
import webbrowser

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import requests

DEFAULT_PORT = 8765


def _is_ours(port: int) -> bool:
    from webapp.server import APP_ID

    try:
        return requests.get(f"http://127.0.0.1:{port}/api/ping", timeout=2).json().get("app") == APP_ID
    except (requests.RequestException, ValueError, AttributeError):
        return False


def _is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def main() -> None:
    parser = argparse.ArgumentParser(description="로컬 자막 작업 화면")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    port = args.port
    while not _is_free(port):
        if _is_ours(port):  # started twice: show the running one, so two never share the GPU
            print(f"이미 실행 중입니다: http://localhost:{port}")
            if not args.no_browser:
                webbrowser.open(f"http://localhost:{port}")
            return
        port += 1
        if port >= args.port + 20:
            sys.exit("사용할 수 있는 포트를 찾지 못했습니다.")

    import uvicorn

    from webapp.server import create_app

    server = uvicorn.Server(
        uvicorn.Config(create_app(port), host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=2)
    )

    def announce():
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        print(f"\n작업 화면: http://localhost:{port}\n이 창을 닫으면 프로그램이 끝납니다. 브라우저만 닫으면 작업은 계속됩니다.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://localhost:{port}")

    threading.Thread(target=announce, daemon=True).start()
    if hasattr(signal, "SIGBREAK"):  # Ctrl+Break and closing the console window: exit like Ctrl+C
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        server.run()  # shuts down cleanly first, then raises the signal again
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
