"""Tests for the self-contained zero-dependency Python SdxWebRunner."""

from __future__ import annotations

import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path
import sys

BINDING_DIR = Path(__file__).resolve().parent.parent
if str(BINDING_DIR) not in sys.path:
    sys.path.insert(0, str(BINDING_DIR))

from sdx_web_runner import SdxWebRunner, discover_web_assets_dir, package_web_sdz


class SdxWebRunnerTest(unittest.TestCase):
    def test_discover_bundled_web_assets(self) -> None:
        assets_dir = discover_web_assets_dir()
        self.assertTrue((assets_dir / "index.html").is_file())
        self.assertTrue((assets_dir / "sdx-web-host.js").is_file())
        self.assertTrue((assets_dir / "pkg" / "sdx_web_runtime.js").is_file())
        wasm_file = assets_dir / "pkg" / "sdx_web_runtime_bg.wasm"
        self.assertTrue(wasm_file.is_file())
        self.assertEqual(wasm_file.read_bytes()[:4], b"\x00asm")

    def test_package_stored_and_serve_with_headers_and_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            source_sdz = tmp_path / "source.sdz"
            with zipfile.ZipFile(source_sdz, "w", compression=zipfile.ZIP_STORED) as zf:
                zf.writestr("weights.sdnb", b"SDNB" + b"\x01" * 128)

            export_dir = tmp_path / "export"
            (export_dir / "artifacts" / "webgpu").mkdir(parents=True)
            (export_dir / "plan.bin").write_bytes(b"SDWP_TEST_PLAN_BYTES")
            (export_dir / "artifacts" / "webgpu" / "kernel_0.spv").write_bytes(b"\x03\x02\x23\x07" * 8)

            out_sdz = package_web_sdz(export_dir, tmp_path / "model-web.sdz", source_sdz=source_sdz)
            with zipfile.ZipFile(out_sdz, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("plan.bin", names)
                self.assertIn("weights.sdnb", names)
                self.assertIn("artifacts/webgpu/kernel_0.spv", names)
                self.assertIn("manifest.json", names)
                for info in zf.infolist():
                    self.assertEqual(info.compress_type, zipfile.ZIP_STORED)

            with SdxWebRunner(out_sdz, port=0) as runner:
                with urllib.request.urlopen(runner.url) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Cross-Origin-Opener-Policy"), "same-origin")
                    self.assertEqual(resp.headers.get("Cross-Origin-Embedder-Policy"), "require-corp")
                    html = resp.read().decode("utf-8")
                    self.assertIn("sdx-web-host.js", html)

                with urllib.request.urlopen(runner.url + "pkg/sdx_web_runtime_bg.wasm") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Content-Type"), "application/wasm")
                    wasm_bytes = resp.read()
                    self.assertEqual(wasm_bytes[:4], b"\x00asm")
                    self.assertGreater(len(wasm_bytes), 100_000)

                head_req = urllib.request.Request(runner.url + "model.sdz", method="HEAD")
                with urllib.request.urlopen(head_req) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers.get("Accept-Ranges"), "bytes")
                    self.assertEqual(int(resp.headers.get("Content-Length")), out_sdz.stat().st_size)

                range_req = urllib.request.Request(
                    runner.url + "model.sdz", headers={"Range": "bytes=0-31"}
                )
                with urllib.request.urlopen(range_req) as resp:
                    self.assertEqual(resp.status, 206)
                    chunk = resp.read()
                    self.assertEqual(len(chunk), 32)
                    self.assertEqual(chunk, out_sdz.read_bytes()[:32])


if __name__ == "__main__":
    unittest.main()
