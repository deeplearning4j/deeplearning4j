#!/usr/bin/env python3
"""Compile/run the iArg variant concurrency fixture only when explicitly called by JUnit.
Uses the backend's exact host control-plane compile flags; bypasses ccache.
Never invokes Maven/CMake/make, never changes backend build output or cache.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--backend', required=True, choices=('cpu', 'cuda', 'vulkan'))
parser.add_argument('--prepare', action='store_true')
parser.add_argument('--phase', choices=('catalog', 'malformed', 'declarations'))
args = parser.parse_args()
root = Path(__file__).resolve().parents[5]
fixture = Path(__file__).with_name('iarg_variant_concurrency.cpp')
build = root / ('libnd4j/blasbuild/vulkan/linux-x86_64' if args.backend == 'vulkan'
                else 'libnd4j/blasbuild/' + args.backend)
entries = json.loads((build / 'compile_commands.json').read_text())
entry = next(e for e in entries if e['file'].endswith('/impl/NativeDynamicShapePlan.cpp'))
output = root / 'platform-tests/target/iarg-variant-native' / args.backend
binary = output / 'iarg-variant-concurrency'

def find_jvm_dir():
    cache = build / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text(errors='ignore').splitlines():
            if line.startswith('JVM_LIBRARY:FILEPATH='):
                p = Path(line.split('=', 1)[1].strip()).resolve()
                if p.parent.is_dir():
                    return p.parent
    java_home = os.environ.get('JAVA_HOME')
    if not java_home:
        java_bin = shutil.which('java')
        if java_bin:
            java_home = str(Path(java_bin).resolve().parents[1])
    if java_home:
        d = Path(java_home) / 'lib' / 'server'
        if d.is_dir():
            return d
    return None

if args.prepare:
    libraries = sorted(build.rglob('libnd4j' + args.backend + '.so'))
    if not libraries:
        raise SystemExit('Fresh backend library required under ' + str(build))
    library = libraries[0].resolve()
    command = list(entry.get('arguments') or shlex.split(entry['command']))
    while command and (Path(command[0]).name in ('ccache', 'sccache', 'smart_ccache.sh')
                       or command[0].endswith('smart_ccache.sh')):
        command.pop(0)
    filtered = []
    skip = False
    for arg in command:
        if skip:
            skip = False
            continue
        if arg in ('-o', '-MF', '-MT', '-MQ'):
            skip = True
            continue
        if arg in ('-c', '-MD', '-MMD', '-fsyntax-only'):
            continue
        filtered.append(str(fixture) if arg == entry['file'] else arg)
    extra_rpaths = ['-Wl,-rpath,' + str(library.parent)]
    jvm_dir = find_jvm_dir()
    if jvm_dir is not None:
        extra_rpaths += ['-L' + str(jvm_dir), '-Wl,-rpath,' + str(jvm_dir)]
    filtered += [str(library)] + extra_rpaths + ['-pthread', '-o', str(binary)]
    output.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(filtered, cwd=entry['directory'], capture_output=True, text=True)
    (output / 'prepare.log').write_text(shlex.join(filtered) + '\n' + result.stdout + result.stderr)
    if result.returncode:
        print(result.stdout + result.stderr)
        raise SystemExit(result.returncode)
    print('Prepared iArg variant concurrency fixture for ' + args.backend)
elif args.phase:
    if not binary.is_file():
        raise SystemExit('Run --prepare first')
    env = dict(os.environ)
    jvm_dir = find_jvm_dir()
    if jvm_dir is not None:
        prev = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = str(jvm_dir) + (':' + prev if prev else '')
    result = subprocess.run([str(binary), args.phase], capture_output=True, text=True, env=env)
    print(result.stdout + result.stderr)
    raise SystemExit(result.returncode)
else:
    parser.error('--prepare or --phase required')
