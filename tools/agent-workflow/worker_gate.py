#!/usr/bin/env python3
"""Pre-report gate for worker agents: mechanical checks a report must pass.

A worker runs this over every file it touched before it reports, and keeps
working until it exits 0. The coordinator re-runs it on review; a report whose
files fail the gate is sent back without further reading.

  IMPORT    a Java import (plain or static) names a class in a package this
            repository owns, and no source file declares that class
  FQN       a fully qualified class name used in Java code outside an
            import/package statement (string literals and comments excepted),
            unless an import binds its simple name to a different class
  STUB      an added line that throws an unsupported-operation exception (it
            constructs one; a catch clause or a sentence naming the type
            throws nothing), says an operation is unimplemented, or carries an
            open-work marker word or a placeholder-body marker (the STUB
            pattern below spells them)
  DEFERRAL  an added line whose text postpones work to later or to someone
            else (the DEFERRAL pattern below spells the phrases)
  TASK_TAG  an added line naming a worker task id (a short w-number tag with a
            hyphenated name) or a round number; history belongs in reports
            and commit messages, not source
  HISTORY   an added source comment line (not .md) carrying a change date,
            "this revision", a worker name (foo-worker) or an UNVERIFIED-ON-HOST
            note; comments describe the code as it is ("this pass"/"this session"
            are not flagged: compiler passes and inference sessions are domain terms)

Added lines come from `git diff -U0 <base>` for tracked files; an untracked
file counts every line as added. IMPORT and FQN check the whole Java file.

usage: python3 tools/agent-workflow/worker_gate.py [--base REV] FILE...
exit:  0 clean, 1 findings, 2 usage error
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PRUNE = {".git", "blasbuild", "node_modules", ".kompile", ".gradle", ".idea", "build", "__pycache__"}
SOURCE_ROOTS = ("java", "kotlin")

# The throw sites of an unsupported-operation stub: the Java construction of that exception class (also
# inside a supplier, or as a constructor reference) and the Kotlin throw of it. A catch clause, an
# `@throws` tag or a sentence that only names the type throws nothing, so it is not a stub.
STUB = re.compile(
    r"(?:\bnew|\bthrow)\s+(?:[\w.]+\.)?UnsupportedOperationException\b|"
    r"\bUnsupportedOperationException\s*::\s*new\b|"
    r"not\s+(yet\s+)?implemented|\bTODO\b|\bFIXME\b|\bXXX\b|"
    r"placeholder (body|implementation)|\bstub (body|implementation)\b",
    re.IGNORECASE)
# Phrases that defer work. Bare "out of scope" / "not yet" also describe variable scope and
# runtime state ("SSA value is out of scope", "not yet captured"), so only the work senses match.
DEFERRAL = re.compile(
    r"follow[- ]?up|future[ ]work|\bfor now\b|\bworkaround\b|"
    r"\bnot yet (implemented|supported|wired|handled|covered|done|ported)\b|"
    r"\bout of scope (for|of) (this|the) (task|change|round|pr|patch|work|fix)\b|\bout of scope here;|"
    r"\b(left|deferred) (for|to) (a )?(later|future|follow|separate)\b|"
    r"\blater (pass|round|task|change)\b|\buntil that backend gets\b|\buntil one does\b|"
    r"\bdoes(n't| not) exist yet\b|\b(a|any|if a) future (pass|change|task|round|fusion|implementation|caller)\b|"
    r"\bstays? (unreachable|dorman[t])\b|\bdormant\b",
    re.IGNORECASE)
TASK_TAG = re.compile(r"\bw\d{1,2}-[a-z][a-z0-9-]*|\bround[- ]\d+\b|\bround \d+\)", re.IGNORECASE)
HISTORY = re.compile(
    r"\b20\d\d-\d\d-\d\d\b|\bthis revision\b|\b[a-z][a-z0-9-]*-worker\b|UNVERIFIED-ON-HOST",
    re.IGNORECASE)
# A comment line in C/C++/CUDA/Java/Kotlin/Python/CMake/shell source.
COMMENT_LINE = re.compile(r"^\s*(//|/\*|\*|#)")
FQN = re.compile(r"(?<![\w.])(?:org|com|java|javax|lombok|ai)\.(?:[a-z_][a-z0-9_]*\.)+[A-Z]\w*")
KOTLIN_DECL = re.compile(
    r"^\s*(?:(?:public|private|internal|protected|data|sealed|abstract|open|enum|annotation|inner|value)\s+)*"
    r"(?:class|object|interface)\s+(\w+)", re.MULTILINE)
KOTLIN_PACKAGE = re.compile(r"^\s*package\s+([\w.]+)", re.MULTILINE)
JAVA_IMPORT = re.compile(r"^[ \t]*import[ \t]+(static[ \t]+)?([\w.]+?)(\.\*)?[ \t]*;", re.MULTILINE)


def build_index():
    """package -> simple class names declared by repository sources (incl. generated sources)."""
    index = {}
    for dirpath, dirnames, filenames in os.walk(REPO):
        rel = Path(dirpath).relative_to(REPO).parts
        if "target" in rel:
            # Inside a Maven target/ only generated sources declare classes.
            t = rel.index("target")
            if len(rel) > t + 1 and rel[t + 1] not in ("generated-sources", "generated-test-sources"):
                dirnames[:] = []
                continue
        dirnames[:] = [d for d in dirnames if d not in PRUNE]
        for name in filenames:
            if name.endswith(".java"):
                parts = rel
                for root in SOURCE_ROOTS:
                    if root in parts:
                        pkg = ".".join(parts[len(parts) - parts[::-1].index(root):])
                        index.setdefault(pkg, set()).add(name[:-5])
                        break
            elif name.endswith(".kt"):
                try:
                    text = (Path(dirpath) / name).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                m = KOTLIN_PACKAGE.search(text)
                pkg = m.group(1) if m else ""
                names = index.setdefault(pkg, set())
                names.add(name[:-3])
                names.update(KOTLIN_DECL.findall(text))
    return index


def strip_java(text):
    """Blank comments and string/char literals, keeping line structure."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif text.startswith('"""', i):
            j = text.find('"""', i + 3)
            j = n if j < 0 else j + 3
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(" " * (j - i))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def resolve(dotted, index):
    """True/False when the name falls in a repository package; None when it is external."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        pkg = ".".join(parts[:cut])
        if pkg in index:
            # A lowercase segment is a subpackage the repository does not declare: external.
            return parts[cut] in index[pkg] if parts[cut][:1].isupper() else None
    return None


def check_java(path, text, index, findings):
    code = strip_java(text)
    imported = {}  # simple name -> fully qualified name, single-type imports only
    for m in JAVA_IMPORT.finditer(code):
        is_static, name, wildcard = m.group(1), m.group(2), m.group(3)
        target = name.rsplit(".", 1)[0] if is_static and not wildcard else name
        line = code.count("\n", 0, m.start()) + 1
        if wildcard and not is_static:
            continue  # a package import names no class
        if not is_static:
            imported[name.rsplit(".", 1)[-1]] = name
        if resolve(target, index) is False:
            findings.append(("IMPORT", path, line, f"no source declares {target}"))
    for lineno, line in enumerate(code.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("import ", "package ")):
            continue
        for m in FQN.finditer(line):
            fqn = m.group(0)
            simple = fqn.rsplit(".", 1)[-1]
            # Java cannot import two classes with one simple name; when an import already
            # binds the name to a different class, the qualified spelling is required.
            if simple in imported and imported[simple] != fqn:
                continue
            findings.append(("FQN", path, lineno, fqn))


def added_lines(path, base):
    rel = os.path.relpath(path, REPO)
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", rel],
                             capture_output=True, text=True).returncode == 0
    if not tracked:
        return list(enumerate(Path(path).read_text(encoding="utf-8", errors="replace").splitlines(), 1))
    diff = subprocess.run(["git", "-C", str(REPO), "diff", "-U0", base, "--", rel],
                          capture_output=True, text=True, check=True).stdout
    lines, current = [], 0
    for line in diff.splitlines():
        if line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            current = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++"):
            lines.append((current, line[1:]))
            current += 1
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="HEAD", help="revision added lines are measured against (default HEAD)")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args(argv)
    files = []
    for f in args.files:
        p = Path(f) if os.path.isabs(f) else REPO / f
        if not p.is_file():
            print(f"GATE usage: not a file: {f}", file=sys.stderr)
            return 2
        files.append(p)

    findings = []
    index = build_index() if any(p.suffix == ".java" for p in files) else {}
    for p in files:
        rel = os.path.relpath(p, REPO)
        if p.suffix == ".java":
            check_java(rel, p.read_text(encoding="utf-8", errors="replace"), index, findings)
        for lineno, text in added_lines(p, args.base):
            for rule, pattern in (("STUB", STUB), ("DEFERRAL", DEFERRAL), ("TASK_TAG", TASK_TAG)):
                m = pattern.search(text)
                if m:
                    findings.append((rule, rel, lineno, text.strip()[:160]))
            if p.suffix != ".md" and (COMMENT_LINE.match(text) or "//" in text) and HISTORY.search(text):
                findings.append(("HISTORY", rel, lineno, text.strip()[:160]))

    for rule, rel, lineno, detail in findings:
        print(f"GATE {rule} {rel}:{lineno}: {detail}")
    if findings:
        print(f"GATE RESULT: FAIL ({len(findings)} findings in {len(files)} files)")
        return 1
    print(f"GATE RESULT: PASS ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
