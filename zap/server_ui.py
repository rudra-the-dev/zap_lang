from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from .runtime import ZapError, unwrap, wrap

HTML_EXPR_RE = re.compile(r"\{([^{}\n]+)\}")
ROUTE_PARAM_RE = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)")


def zap_render_html(template: str, context: dict[str, Any]) -> str:
    def _replace(match: re.Match[str]) -> str:
        expr = match.group(1).strip()
        if not expr:
            return match.group(0)
        try:
            value = eval(expr, context, context)
            return str(value)
        except Exception:
            return match.group(0)

    return HTML_EXPR_RE.sub(_replace, template)


def _compile_route_pattern(route_path: str) -> re.Pattern[str]:
    escaped = re.escape(route_path)
    pattern = re.sub(r"\\:([A-Za-z_][A-Za-z0-9_]*)", r"(?P<\1>[^/]+)", escaped)
    return re.compile(f"^{pattern}$")


def _start_public_tunnel(port: int) -> subprocess.Popen[str] | None:
    if shutil.which("cloudflared"):
        cmd = ["cloudflared", "tunnel", "--url", f"http://localhost:{port}"]
    elif shutil.which("ssh"):
        cmd = [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-R",
            f"80:localhost:{port}",
            "nokey@localhost.run",
        ]
    else:
        print("[Zap] Public tunnel unavailable: install 'cloudflared' or 'ssh'.")
        return None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _watch_output() -> None:
        url_re = re.compile(r"https://[A-Za-z0-9.-]+\.(?:trycloudflare\.com|lhr\.life|localhost\.run)")
        if proc.stdout is None:
            return
        for line in proc.stdout:
            found = url_re.search(line)
            if found:
                print(f"[Zap] Public URL: {found.group(0)}")
                break

    threading.Thread(target=_watch_output, daemon=True).start()
    return proc


def zap_serve(
    port: int,
    routes: list[tuple[str, Callable[..., Any]]],
    is_public: bool = False,
) -> None:
    compiled_routes = [(_compile_route_pattern(path), handler) for path, handler in routes]

    class ZapHTTPHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            parsed = urlparse(self.path)
            req_path = parsed.path
            query_params = {
                k: (v[0] if len(v) == 1 else v)
                for k, v in parse_qs(parsed.query).items()
            }

            for pattern, handler in compiled_routes:
                match = pattern.match(req_path)
                if match:
                    params = {**query_params, **match.groupdict()}
                    try:
                        result = handler(**params)
                    except Exception as exc:
                        self._send_response(500, f"Internal Server Error: {exc}", "text/plain")
                        return

                    if isinstance(result, (dict, list)):
                        body = json.dumps(unwrap(result), ensure_ascii=False)
                        self._send_response(200, body, "application/json")
                    else:
                        self._send_response(200, str(result), "text/html")
                    return

            self._send_response(404, "404 Not Found", "text/plain")

        def _send_response(self, status: int, body: str, content_type: str) -> None:
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[Zap Server] {self.address_string()} - {format % args}")

    server = ThreadingHTTPServer(("0.0.0.0", int(port)), ZapHTTPHandler)
    print(f"[Zap] Serving on http://localhost:{int(port)}")

    tunnel_proc = _start_public_tunnel(int(port)) if is_public else None
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Zap] Server stopped.")
    finally:
        server.server_close()
        if tunnel_proc is not None:
            tunnel_proc.terminate()


def zap_ui(
    title: str,
    inputs: list[tuple[str, str]],
    buttons: list[tuple[str, Callable[[dict[str, str]], Any]]],
) -> None:
    try:
        import tkinter as tk
        from tkinter import scrolledtext
    except ImportError as exc:
        raise ZapError("UI blocks require Tkinter, which is not available in this Python build.") from exc

    root = tk.Tk()
    root.title(str(title))
    root.geometry("540x440")
    root.configure(padx=16, pady=16)

    entries: dict[str, tk.Entry] = {}

    for field_name, label_text in inputs:
        lbl = tk.Label(root, text=str(label_text), anchor="w")
        lbl.pack(fill="x", pady=(6, 2))
        entry = tk.Entry(root)
        entry.pack(fill="x", pady=(0, 6))
        entries[field_name] = entry

    output_box = scrolledtext.ScrolledText(root, height=12, state="disabled")

    def _append_output(text: str) -> None:
        output_box.configure(state="normal")
        output_box.insert("end", text)
        output_box.see("end")
        output_box.configure(state="disabled")

    btn_frame = tk.Frame(root)
    btn_frame.pack(fill="x", pady=10)

    for btn_label, action in buttons:
        def _make_handler(fn: Callable[[dict[str, str]], Any]) -> Callable[[], None]:
            def _run() -> None:
                values = {name: ent.get() for name, ent in entries.items()}

                def _worker() -> None:
                    buf = io.StringIO()
                    old_stdout = sys.stdout
                    sys.stdout = buf
                    try:
                        fn(wrap(values))
                    except Exception as exc:
                        print(f"[ZapError] {exc}")
                    finally:
                        sys.stdout = old_stdout
                    captured = buf.getvalue()
                    if captured:
                        root.after(0, _append_output, captured)

                threading.Thread(target=_worker, daemon=True).start()

            return _run

        btn = tk.Button(btn_frame, text=str(btn_label), command=_make_handler(action))
        btn.pack(side="left", padx=(0, 8))

    output_box.pack(fill="both", expand=True, pady=(6, 0))
    root.mainloop()


def zap_every(interval_seconds: float, fn: Callable[[], Any]) -> None:
    def _loop() -> None:
        while True:
            try:
                fn()
            except Exception as exc:
                print(f"[ZapError] {exc}")
            time.sleep(float(interval_seconds))

    threading.Thread(target=_loop, daemon=False).start()


def zap_when_file(folder: str, callback: Callable[[str], Any]) -> None:
    target_dir = Path(folder)
    target_dir.mkdir(parents=True, exist_ok=True)
    seen = {p.name for p in target_dir.iterdir()}

    def _watch() -> None:
        nonlocal seen
        while True:
            time.sleep(1.0)
            current = {p.name for p in target_dir.iterdir()}
            added = sorted(current - seen)
            seen = current
            for filename in added:
                try:
                    callback(str(target_dir / filename))
                except Exception as exc:
                    print(f"[ZapError] {exc}")

    threading.Thread(target=_watch, daemon=False).start()


def zap_when_key(hotkey: str, callback: Callable[[], Any]) -> None:
    try:
        import keyboard
    except ImportError as exc:
        raise ZapError(
            "Hotkey triggers require 'keyboard'. Install it with: pip install keyboard"
        ) from exc

    keyboard.add_hotkey(str(hotkey), callback)

    def _keep_alive() -> None:
        keyboard.wait()

    threading.Thread(target=_keep_alive, daemon=False).start()
