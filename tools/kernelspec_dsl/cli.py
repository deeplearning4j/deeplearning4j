# Copyright (c) Eclipse Deeplearning4j
# SPDX-License-Identifier: Apache-2.0
"""CLI to compile a Python module exporting KernelSpec DSL ops/bundles into JSON."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import List

from .builder import Bundle
from .tester import generate_bundle_tests


def _load_module(path: Path) -> object:
    spec = importlib.util.spec_from_file_location("kernelspec_user_module", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Python module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile Python/NumPy KernelSpec DSL specs into JSON v1 bundles.")
    parser.add_argument("input", type=Path, help="Python file defining BUNDLE (a Bundle) or OPS (list of op dicts)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output JSON bundle path")
    parser.add_argument("--bundle-id", type=str, default=None, help="Override bundleId when using OPS list")
    parser.add_argument(
        "--with-tests",
        action="store_true",
        help="Verify ops against Python/NumPy oracles and embed golden test vectors in the output JSON",
    )
    parser.add_argument(
        "--tests-out",
        type=Path,
        default=None,
        help="Write generated golden test vectors to a separate JSON file instead of embedding",
    )
    args = parser.parse_args(argv)

    mod = _load_module(args.input)
    if hasattr(mod, "BUNDLE") and isinstance(mod.BUNDLE, Bundle):
        bundle = mod.BUNDLE
    elif hasattr(mod, "OPS"):
        bid = args.bundle_id or args.input.stem
        bundle = Bundle(bid, list(mod.OPS))
    else:
        print("Error: input module must define BUNDLE (a Bundle) or OPS (a list of op specs)", file=sys.stderr)
        return 2

    refs = getattr(mod, "REFERENCES", None)
    if args.with_tests or args.tests_out is not None:
        cases = generate_bundle_tests(
            bundle,
            references=refs,
            attach_to_bundle=args.with_tests,
        )
        if args.tests_out is not None:
            args.tests_out.parent.mkdir(parents=True, exist_ok=True)
            args.tests_out.write_text(
                json.dumps({"schemaVersion": 1, "bundleId": bundle.bundle_id, "tests": cases}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {len(cases)} golden test case(s) to {args.tests_out}")

    out_path = bundle.save(args.output)
    print(f"Wrote {len(bundle.ops)} KernelSpec op(s) ({len(bundle.tests)} embedded test case(s)) to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
