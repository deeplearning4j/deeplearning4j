# ******************************************************************************
#
# This program and the accompanying materials are made available under the
# terms of the Apache License, Version 2.0 which is available at
# https://www.apache.org/licenses/LICENSE-2.0.
#
# SPDX-License-Identifier: Apache-2.0
# ******************************************************************************

import pathlib
import sys
import tempfile
import unittest

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_PARENT = _THIS_DIR.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from sdx_runtime import (
    _backend_priority,
    _build_library_search_plan,
    _runtime_library_filenames,
    detect_host_platform_id,
)


class SdxRuntimeLoaderTests(unittest.TestCase):
    def test_detect_host_platform_id_normalization(self):
        self.assertEqual(
            detect_host_platform_id(sys_platform="linux", machine="x86_64", os_name="posix", environ={}),
            "linux-x86_64",
        )
        self.assertEqual(
            detect_host_platform_id(sys_platform="win32", machine="AMD64", os_name="nt", environ={}),
            "windows-x86_64",
        )
        self.assertEqual(
            detect_host_platform_id(sys_platform="darwin", machine="arm64", os_name="posix", environ={}),
            "macos-arm64",
        )
        self.assertEqual(
            detect_host_platform_id(
                sys_platform="linux",
                machine="aarch64",
                os_name="posix",
                environ={"ANDROID_ROOT": "/system", "ANDROID_DATA": "/data"},
            ),
            "android-arm64",
        )

    def test_runtime_library_filenames_by_platform(self):
        # Standalone (libsdx_*) names are preferred, monolithic names are the fallback.
        self.assertEqual(
            _runtime_library_filenames("linux-x86_64", "cpu"),
            ["libsdx_cpu.so", "libnd4jcpu.so"],
        )
        self.assertEqual(
            _runtime_library_filenames("macos-arm64", "cuda"),
            ["libsdx_cuda.dylib", "libnd4jcuda.dylib"],
        )
        self.assertEqual(
            _runtime_library_filenames("windows-x86_64", "amd"),
            ["sdx_cuda.dll", "nd4jamd.dll"],
        )

    def test_backend_priority_validation(self):
        self.assertEqual(_backend_priority("cuda"), ["cuda", "vulkan", "metal", "cpu", "amd"])
        self.assertEqual(_backend_priority("vulkan"), ["vulkan", "metal", "cpu", "cuda", "amd"])
        self.assertEqual(_backend_priority("metal"), ["metal", "vulkan", "cpu", "cuda", "amd"])
        with self.assertRaisesRegex(ValueError, "Invalid backend preference"):
            _backend_priority("bogus")

    def test_build_plan_prefers_library_dir_and_backend(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            lib_dir = tmp_path / "runtime-lib"
            lib_dir.mkdir(parents=True, exist_ok=True)
            (lib_dir / "libnd4jcuda.so").write_bytes(b"x")
            (lib_dir / "libnd4jcpu.so").write_bytes(b"x")

            plan = _build_library_search_plan(
                explicit_library=None,
                platform_id="linux-x86_64",
                preferred_backend="cuda",
                module_dir=tmp_path / "module",
                environ={"SDX_RUNTIME_LIBRARY_DIR": str(lib_dir)},
            )

            self.assertGreaterEqual(len(plan), 3)
            self.assertEqual(plan[0], str(lib_dir / "libnd4jcuda.so"))
            self.assertIn(str(lib_dir / "libnd4jcpu.so"), plan)
            self.assertIn("nd4jcuda", plan)

    def test_build_plan_uses_sdx_runtime_home_bindings_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            lib_path = tmp_path / "bindings" / "linux-x86_64" / "amd" / "lib"
            lib_path.mkdir(parents=True, exist_ok=True)
            expected = lib_path / "libnd4jamd.so"
            expected.write_bytes(b"x")

            plan = _build_library_search_plan(
                explicit_library=None,
                platform_id="linux-x86_64",
                preferred_backend="amd",
                module_dir=tmp_path / "module",
                environ={"SDX_RUNTIME_HOME": str(tmp_path)},
            )

            self.assertIn(str(expected), plan)
            self.assertLess(plan.index(str(expected)), plan.index("nd4jamd"))

    def test_standalone_library_preferred_over_monolithic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            lib_dir = tmp_path / "lib"
            lib_dir.mkdir(parents=True, exist_ok=True)
            (lib_dir / "libsdx_cpu.so").write_bytes(b"x")
            (lib_dir / "libnd4jcpu.so").write_bytes(b"x")

            plan = _build_library_search_plan(
                explicit_library=None,
                platform_id="linux-x86_64",
                preferred_backend="cpu",
                module_dir=tmp_path / "module",
                environ={"SDX_RUNTIME_LIBRARY_DIR": str(lib_dir)},
            )

            standalone = str(lib_dir / "libsdx_cpu.so")
            monolithic = str(lib_dir / "libnd4jcpu.so")
            self.assertIn(standalone, plan)
            self.assertIn(monolithic, plan)
            self.assertLess(plan.index(standalone), plan.index(monolithic))

    def test_explicit_library_is_first(self):
        plan = _build_library_search_plan(
            explicit_library="/opt/custom/libnd4jcpu.so",
            platform_id="linux-x86_64",
            preferred_backend=None,
            module_dir=pathlib.Path("/tmp/module"),
            environ={},
        )
        self.assertEqual(plan[0], "/opt/custom/libnd4jcpu.so")


if __name__ == "__main__":
    unittest.main()
