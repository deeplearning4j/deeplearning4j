#!/usr/bin/env python3
"""Verify and build the vendored CORE-MATH test-only oracle (see README.md in this directory).

--verify      recompute each vendored file's git blob SHA-1 and compare it with the pinned upstream blob id, and
              check that every source still carries its MIT permission notice. Exit 1 on any mismatch.
--build OUT   verify, then compile the binary32 sources into OUT/libcoremath_oracle.so (test-only; OUT must be
              under platform-tests/target). Records the command and compiler version in OUT/build.log.

Never invokes Maven, CMake or make, never touches a product library or the compiler cache.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLATFORM_TESTS = HERE.parents[2]
PIN_COMMIT = 'f83ac5e3483a8fcb82a051f0efdf7f1f408dd617'
# vendored path -> upstream git blob id at PIN_COMMIT (README.md "Files pulled")
PINNED_FILES = {
    'LICENSE': '62c22f7a59ee16fdab81e892ce572ef275d782b6',
    'binary32/logf.c': '9ab98f14e7c41662e25a86891b59331761eb1390',
    'binary32/log2f.c': '250225e9acd2f22efed67c7c0cc5847d5cddc479',
    'binary32/log10f.c': 'cd254163d492985564a530cbe433dfd5583572af',
    'binary32/tanhf.c': '299edcc19a9beda4ed017b193b4153e048aa0d6b',
}
SOURCES = ['binary32/logf.c', 'binary32/log2f.c', 'binary32/log10f.c', 'binary32/tanhf.c']
MIT_NOTICE = 'Permission is hereby granted, free of charge, to any person obtaining a copy'
FLAGS = ['-O2', '-std=gnu11', '-fPIC', '-shared', '-fno-fast-math', '-ffp-contract=off']


def git_blob_id(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def verify():
    failures = []
    for name, pinned in PINNED_FILES.items():
        path = HERE / name
        if not path.is_file():
            failures.append('missing ' + name)
            continue
        data = path.read_bytes()
        actual = git_blob_id(data)
        if actual != pinned:
            failures.append('%s: blob %s, pinned %s (not the upstream file at %s)' % (name, actual, pinned, PIN_COMMIT))
        if name in SOURCES and MIT_NOTICE not in data.decode('utf-8'):
            failures.append(name + ': MIT permission notice missing')
    if failures:
        print('CORE-MATH oracle verification FAILED:\n  ' + '\n  '.join(failures))
        return False
    print('CORE-MATH oracle verified: %d files match pin %s' % (len(PINNED_FILES), PIN_COMMIT))
    return True


def build(out):
    out = Path(out).resolve()
    target = (PLATFORM_TESTS / 'target').resolve()
    if target != out and target not in out.parents:
        raise SystemExit('The oracle is test-only: OUT must be under ' + str(target))
    if not verify():
        raise SystemExit(1)
    out.mkdir(parents=True, exist_ok=True)
    library = out / 'libcoremath_oracle.so'
    cc = os.environ.get('CC', 'cc')
    command = [cc] + FLAGS + [str(HERE / s) for s in SOURCES] + ['-o', str(library), '-lm']
    version = subprocess.run([cc, '--version'], capture_output=True, text=True)
    result = subprocess.run(command, capture_output=True, text=True)
    (out / 'build.log').write_text('pin ' + PIN_COMMIT + '\n' + version.stdout + shlex.join(command) + '\n'
                                   + result.stdout + result.stderr)
    if result.returncode:
        print(result.stdout + result.stderr)
        raise SystemExit(result.returncode)
    print('Built test-only CORE-MATH oracle ' + str(library))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify', action='store_true')
    group.add_argument('--build', metavar='OUT')
    args = parser.parse_args()
    if args.verify:
        sys.exit(0 if verify() else 1)
    build(args.build)


if __name__ == '__main__':
    main()
