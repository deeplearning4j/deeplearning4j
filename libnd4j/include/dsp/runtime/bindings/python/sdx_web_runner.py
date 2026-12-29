#!/usr/bin/env python3
"""Self-contained zero-dependency browser WebGPU + WebAssembly runner for SDX models.

Uses only the Python standard library (``http.server``, ``zipfile`` with
``ZIP_STORED``) and the auto-bundled ``share/sdx-web/`` WASM + JS + HTML assets
shipped alongside the SDX runtime SDK.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import threading
import webbrowser
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
from urllib.parse import urlsplit


_STATIC_ROUTES: Dict[str, Tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/sdx-web-host.js": ("sdx-web-host.js", "application/javascript; charset=utf-8"),
    "/pkg/sdx_web_runtime.js": ("pkg/sdx_web_runtime.js", "application/javascript; charset=utf-8"),
    "/pkg/sdx_web_runtime_bg.wasm": ("pkg/sdx_web_runtime_bg.wasm", "application/wasm"),
}


def discover_web_assets_dir(explicit: Optional[Union[str, os.PathLike]] = None) -> Path:
    """Locate the bundled browser runner assets (index.html, sdx-web-host.js, pkg/*)."""
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_dir = os.environ.get("SDX_WEB_ASSETS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    sdk_home = os.environ.get("SDX_RUNTIME_HOME", "").strip()
    if sdk_home:
        candidates.append(Path(sdk_home) / "share" / "sdx-web")

    here = Path(__file__).resolve().parent
    # SDK layout: <sdk>/wrappers/python/sdx_web_runner.py -> <sdk>/share/sdx-web
    candidates.append(here.parent.parent / "share" / "sdx-web")
    # Repo layout: libnd4j/include/dsp/runtime/bindings/python/ -> ../../web/www
    candidates.append(here.parent.parent / "web" / "www")
    # Bundled right alongside the python package
    candidates.append(here / "sdx-web")

    for candidate in candidates:
        if (candidate / "index.html").is_file() and (candidate / "pkg" / "sdx_web_runtime_bg.wasm").is_file():
            return candidate.resolve()

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Bundled SDX browser WASM assets not found (set SDX_WEB_ASSETS_DIR or build the web bundle). Tried: {tried}"
    )


def package_web_sdz(
    export_dir: Union[str, os.PathLike],
    output_sdz: Union[str, os.PathLike],
    *,
    source_sdz: Optional[Union[str, os.PathLike]] = None,
) -> Path:
    """Package a raw ``sdxExportWebPlan`` directory (+ optional source ``.sdz``) into a browser-ready ``.sdz``.

    All entries are stored uncompressed (``ZIP_STORED``) so ``.sdnb`` weight shards remain
    directly range-streamable without decompression overhead. Raw ``.spv`` shaders are
    translated to validated WGSL on the fly by the bundled browser WASM runtime.
    """
    export_path = Path(export_dir)
    if not (export_path / "plan.bin").is_file():
        raise FileNotFoundError(f"Export directory does not contain plan.bin: {export_path}")
    out_path = Path(output_sdz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = set()
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
        if source_sdz is not None and Path(source_sdz).is_file():
            with zipfile.ZipFile(source_sdz, "r") as zin:
                for info in zin.infolist():
                    if info.is_dir():
                        continue
                    if info.filename.endswith(".sdnb") and info.filename not in written:
                        written.add(info.filename)
                        zout.writestr(info.filename, zin.read(info.filename), compress_type=zipfile.ZIP_STORED)

        for file_path in sorted(p for p in export_path.rglob("*") if p.is_file()):
            rel = file_path.relative_to(export_path).as_posix()
            if rel not in written:
                written.add(rel)
                zout.write(file_path, arcname=rel, compress_type=zipfile.ZIP_STORED)

        if "manifest.json" not in written:
            zout.writestr(
                "manifest.json",
                '{\n  "target": "web-wasm-webgpu",\n  "plan": "plan.bin"\n}\n',
                compress_type=zipfile.ZIP_STORED,
            )

    return out_path.resolve()


class SdxWebRunner:
    """Self-contained HTTP server serving the bundled WebGPU runner UI, WASM runtime, and ``/model.sdz``."""

    def __init__(
        self,
        model_sdz: Union[str, os.PathLike],
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        assets_dir: Optional[Union[str, os.PathLike]] = None,
        _temp_owned_dir: Optional[Path] = None,
    ) -> None:
        model_path = Path(model_sdz).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model .sdz not found: {model_path}")
        resolved_assets = discover_web_assets_dir(assets_dir)

        self._model_path = model_path
        self._assets_dir = resolved_assets
        self._temp_owned_dir = _temp_owned_dir
        self._host = host or "127.0.0.1"

        runner_self = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _write_security_headers(self) -> None:
                self.send_header("Cache-Control", "no-store")
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")

            def _send_bytes(self, status: int, content_type: str, body: bytes, head_only: bool) -> None:
                self.send_response(status)
                self._write_security_headers()
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)

            def _serve_model(self, head_only: bool) -> None:
                total = runner_self._model_path.stat().st_size
                range_hdr = self.headers.get("Range")
                start = 0
                end = total - 1
                status = HTTPStatus.OK

                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[len("bytes="):].strip()
                    if "-" in spec:
                        s_part, e_part = spec.split("-", 1)
                        try:
                            p_start = int(s_part) if s_part.strip() else 0
                            p_end = min(int(e_part), total - 1) if e_part.strip() else total - 1
                            if 0 <= p_start <= p_end < total:
                                start, end = p_start, p_end
                                status = HTTPStatus.PARTIAL_CONTENT
                        except ValueError:
                            pass

                length = 0 if total == 0 else (end - start + 1)
                self.send_response(status)
                self._write_security_headers()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                if status == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                if head_only or length == 0:
                    return
                with runner_self._model_path.open("rb") as fp:
                    fp.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fp.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

            def _handle(self, head_only: bool) -> None:
                path = urlsplit(self.path).path or "/"
                if path == "/health":
                    self._send_bytes(HTTPStatus.OK, "application/json", b'{"status":"ok"}', head_only)
                    return
                if path == "/model.sdz":
                    self._serve_model(head_only)
                    return
                spec = _STATIC_ROUTES.get(path)
                if spec is None:
                    self._send_bytes(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"Not Found", head_only)
                    return
                rel, mime = spec
                asset_file = runner_self._assets_dir / rel
                if not asset_file.is_file():
                    self._send_bytes(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "text/plain; charset=utf-8",
                        f"Missing bundled asset: {rel}".encode("utf-8"),
                        head_only,
                    )
                    return
                self._send_bytes(HTTPStatus.OK, mime, asset_file.read_bytes(), head_only)

            def do_GET(self) -> None:  # noqa: N802
                self._handle(head_only=False)

            def do_HEAD(self) -> None:  # noqa: N802
                self._handle(head_only=True)

        self._server = ThreadingHTTPServer((self._host, int(port)), _Handler)
        self._port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True, name="sdx-web-http")
        self._thread.start()

    @classmethod
    def serve_export(
        cls,
        export_dir: Union[str, os.PathLike],
        *,
        source_sdz: Optional[Union[str, os.PathLike]] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        assets_dir: Optional[Union[str, os.PathLike]] = None,
    ) -> "SdxWebRunner":
        tmp = Path(tempfile.mkdtemp(prefix="sdx-web-runner-"))
        packaged = package_web_sdz(export_dir, tmp / "model-web.sdz", source_sdz=source_sdz)
        return cls(packaged, host=host, port=port, assets_dir=assets_dir, _temp_owned_dir=tmp)

    @classmethod
    def serve_context(
        cls,
        context,
        *,
        source_sdz: Optional[Union[str, os.PathLike]] = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        allow_f16: bool = False,
        allow_subgroups: bool = False,
        assets_dir: Optional[Union[str, os.PathLike]] = None,
    ) -> "SdxWebRunner":
        tmp = Path(tempfile.mkdtemp(prefix="sdx-web-runner-"))
        export_dir = tmp / "export"
        context.export_web_plan(export_dir, allow_f16=allow_f16, allow_subgroups=allow_subgroups)
        packaged = package_web_sdz(export_dir, tmp / "model-web.sdz", source_sdz=source_sdz)
        return cls(packaged, host=host, port=port, assets_dir=assets_dir, _temp_owned_dir=tmp)

    @property
    def url(self) -> str:
        return f"http://{self._host}:{self._port}/"

    @property
    def port(self) -> int:
        return self._port

    @property
    def model_path(self) -> Path:
        return self._model_path

    def open_in_browser(self) -> bool:
        return bool(webbrowser.open(self.url))

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._temp_owned_dir is not None:
            shutil.rmtree(self._temp_owned_dir, ignore_errors=True)
            self._temp_owned_dir = None

    def __enter__(self) -> "SdxWebRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Self-contained SDX WebGPU + WebAssembly browser runner")
    parser.add_argument("--model", help="Path to a packaged or raw-exported WebGPU .sdz model")
    parser.add_argument("--export-dir", help="Path to a raw sdxExportWebPlan output directory")
    parser.add_argument("--source-sdz", help="Optional source .sdz containing .sdnb weights (with --export-dir)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080; 0 for ephemeral)")
    parser.add_argument("--assets-dir", help="Override path to bundled sdx-web static assets")
    parser.add_argument("--open", action="store_true", help="Open the runner URL in the default browser")
    args = parser.parse_args(argv)

    if args.export_dir:
        runner = SdxWebRunner.serve_export(
            args.export_dir,
            source_sdz=args.source_sdz,
            host=args.host,
            port=args.port,
            assets_dir=args.assets_dir,
        )
    elif args.model:
        runner = SdxWebRunner(
            args.model,
            host=args.host,
            port=args.port,
            assets_dir=args.assets_dir,
        )
    else:
        parser.error("either --model or --export-dir is required")
        return 2

    try:
        print(f"SDX WebGPU runner serving '{runner.model_path}' at {runner.url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        if args.open:
            runner.open_in_browser()
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
