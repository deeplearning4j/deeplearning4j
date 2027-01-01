#!/usr/bin/env -S node --experimental-strip-types
// Copyright (c) Eclipse Deeplearning4j
// SPDX-License-Identifier: Apache-2.0
// CLI to compile a TypeScript / JavaScript module exporting BUNDLE or OPS
// into a libnd4j KernelSpec SideLoader JSON v1 bundle.

import { mkdirSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { Bundle } from "./builder.ts";
import { generateBundleTests } from "./tester.ts";
import type { KernelOpSpec } from "./types.ts";

interface CliArgs {
  input: string;
  output: string;
  bundleId?: string;
  withTests: boolean;
  testsOut?: string;
}

function parseArgs(argv: readonly string[]): CliArgs {
  let input: string | undefined;
  let output: string | undefined;
  let bundleId: string | undefined;
  let withTests = false;
  let testsOut: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-o" || a === "--output") {
      output = argv[++i];
    } else if (a === "--bundle-id") {
      bundleId = argv[++i];
    } else if (a === "--with-tests") {
      withTests = true;
    } else if (a === "--tests-out") {
      testsOut = argv[++i];
    } else if (a === "-h" || a === "--help") {
      console.log(
        "Usage: kernelspec-dsl <input.ts> -o <output.json> [--bundle-id <id>] [--with-tests] [--tests-out <tests.json>]",
      );
      process.exit(0);
    } else if (!a.startsWith("-") && !input) {
      input = a;
    } else {
      throw new Error(`Unknown CLI argument: ${a}`);
    }
  }

  if (!input || !output) {
    throw new Error("Both <input.ts> and -o <output.json> are required");
  }
  return { input, output, bundleId, withTests, testsOut };
}

export async function runCli(argv: readonly string[]): Promise<number> {
  const args = parseArgs(argv);
  const inputAbs = resolve(args.input);
  const mod = (await import(pathToFileURL(inputAbs).href)) as {
    BUNDLE?: Bundle;
    OPS?: KernelOpSpec[];
    default?: Bundle | KernelOpSpec[];
  };

  let bundle: Bundle;
  if (mod.BUNDLE instanceof Bundle) {
    bundle = mod.BUNDLE;
  } else if (mod.default instanceof Bundle) {
    bundle = mod.default;
  } else if (Array.isArray(mod.OPS)) {
    const stem = basename(inputAbs, extname(inputAbs));
    bundle = new Bundle(args.bundleId ?? stem, mod.OPS);
  } else if (Array.isArray(mod.default)) {
    const stem = basename(inputAbs, extname(inputAbs));
    bundle = new Bundle(args.bundleId ?? stem, mod.default);
  } else {
    console.error("Error: input module must export BUNDLE (a Bundle) or OPS (KernelOpSpec[])");
    return 2;
  }

  if (args.withTests || args.testsOut) {
    const cases = generateBundleTests(bundle, { attachToBundle: args.withTests });
    if (args.testsOut) {
      const testsAbs = resolve(args.testsOut);
      mkdirSync(dirname(testsAbs), { recursive: true });
      writeFileSync(
        testsAbs,
        `${JSON.stringify({ schemaVersion: 1, bundleId: bundle.bundleId, tests: cases }, null, 2)}\n`,
        "utf-8",
      );
      console.log(`Wrote ${cases.length} golden test case(s) to ${testsAbs}`);
    }
  }

  const outPath = bundle.save(args.output);
  console.log(
    `Wrote ${bundle.ops.length} KernelSpec op(s) (${bundle.tests.length} embedded test case(s)) to ${outPath}`,
  );
  return 0;
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname)) {
  runCli(process.argv.slice(2))
    .then((code) => process.exit(code))
    .catch((err) => {
      console.error(err instanceof Error ? err.message : String(err));
      process.exit(1);
    });
}
