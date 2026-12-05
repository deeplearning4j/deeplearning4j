#!/usr/bin/env python3
"""Source-only backend lane coverage reader (the LANE half).

A KernelSpec row lowers to PRIMITIVES (ExprOp + TensorOp, plus reduce
monoids).  A backend lane that implements every primitive of a row supports
it.  This module derives, from SOURCE TEXT ALONE (no build, no JVM, no census,
no repository code executed), what each of the engines named in
kernelspec/KernelExprEmitter.h does with each primitive.

Python 3 standard library only.  Reads text files only.  Never writes bytecode.  v7: the lane-facts / admission results are
memoised on disk by CONTENT (see "v7: CONTENT-KEYED RESULT CACHE"); the cache lives under $DL4J_COVERAGE_SOURCE_CACHE (default
$HOME/.cache/dl4j-coverage-source), never in the repository; --no-cache / DL4J_COVERAGE_SOURCE_NO_CACHE=1 turns it off.
v8: a lane type spelled as a vendor type ('dg::logical_tensor', 'ov::Output<ov::Node>') is proven NOT to be an arithmetic scalar from
the text (it qualifies a name, or a variable of that type has its members accessed; see _NonScalarProof), so LANE_INDEX_BRIDGE is
decided ABSENT where v7 said UNDECIDABLE.  The proofs only ever yield "different types"; the cache-key input set is unchanged.
v9: an ALIAS spelling (a type alias, a namespace alias) names its target only in the alias's own file, after its single definition, in a
file that declares no other entity of that name; a fully qualified spelling counts in any file.  Rule (b) refuses a region in which the
variable's name appears inside the argument list of a function-like macro invocation (see _NonScalarProof).
v9 fix 3: the result-cache key's reader digest is taken when the module is LOADED, together with the file's (st_ino, st_size, st_mtime_ns);
every cache read and write re-stats the file, and a process whose file was replaced since it loaded neither reads nor writes the cache
(an "off" CACHE_EVENTS entry with the reason).

Public API
  read_universe(repo)          -> {"expr": [...], "tensor": [...], "monoid": [...]}
  read_lane(repo, engine)      -> dict (see read_lane docstring)
  read_all_lanes(repo)         -> {engine: dict} in kernelspec/KernelExprEmitter.h order
  render(repo)                 -> markdown text
  compare_decl(repo, decl_text)-> text report
  read_reduce_rules(repo)      -> the reduce-kind legality rules read from KernelTemplates.h / ReduceContract.cpp
  (read_lane()["monoids"]       -> per lane, per ReduceMonoid, per accumulator dtype verdict with file:line)
  read_lane_facts(repo, engine)-> {lane: {fact: (verdict, detail, "file:line")}}: ten LANE FACTS read from the lane's C++ type
  read_all_lane_facts(repo)    -> {engine: read_lane_facts(repo, engine)}
  render_lane_facts(repo)      -> text: fact vocabulary, lanes x facts table, twin drift, then one line per UNDECIDABLE /
                                  CONDITIONAL / PER_DEVICE / PER_* cell
  read_twin_drift(repo)        -> [{engine, fact, role, admission_lane, admission_verdict, other_lane, other_verdict, ...}]
  read_lane_vocabulary(repo)   -> ({fact: {scope, group, source, enumerator}}, ProgramCondition enumerator count)
  (eighteen lane facts: the v2 fourteen, IDIOM_MAX / IDIOM_MIN / IDIOM_MAX_SWAPPED, DEVICE_COMPARISONS_FLUSH)
CLI
  coverage_source.py lanes --out PATH [--json PATH] [--repo REPO]
  coverage_source.py compare --decl FILE [--repo REPO]
  coverage_source.py lane-facts [--out PATH] [--json PATH] [--admission-json PATH] [--check-twins] [--repo REPO]

Every verdict comes from text the reader located and carries its file:line.
There are no per-lane hard-coded op lists: the only per-engine configuration is
WHERE the tables live (LOCATORS), and each locator is verified against the file
(a locator that no longer matches raises LocatorError naming engine and file).
A table declares its operations through literal calls, range-for loops over a braced list, a named op array / std::vector /
std::array, or a table of rows (`for (const Row& entry : kRows) lane.map(entry.op, ...)`, one declaration per row), and X-macros.
A call whose operation the reader cannot name is never read as "the lane leaves it unassigned": read_lane raises LocatorError
for the lane (the join reports it as not read) with the file:line of every such declaration.
"""
import sys

sys.dont_write_bytecode = True

import argparse
import bisect
import itertools
import json
import os
import re
import tempfile
import io as _io
import hashlib


# ---------------------------------------------------------------------------
# v9 fix 3: THIS READER'S OWN IDENTITY, taken when the module is LOADED
# ---------------------------------------------------------------------------
# The result-cache key (see "v7: CONTENT-KEYED RESULT CACHE") names the code that computed the answer by the sha256 of this file.
# That is only true if the digest describes the code that is RUNNING.  Hashing the file lazily, at the first cached call, does not
# guarantee it: a process that loaded the old file, and made its first cached call after a deploy replaced it, hashed the NEW bytes
# and stored the OLD code's answers under the new key.  So the digest is taken here, at module level, from one open file together
# with that file's (st_ino, st_size, st_mtime_ns); every cache read and every cache write re-stats the file (_self_identity_problem)
# and a process whose file is no longer the one it loaded neither reads nor writes the cache.
def _take_self_identity():
    """(sha256 hex of this file's bytes, (st_ino, st_size, st_mtime_ns) of the file those bytes were read from, absolute path, None),
    or (None, None, path-or-None, why) when it cannot be established.  The digest and the stat come from ONE open descriptor, and
    the path must still name that same file (and the whole file must have been read) once the read is done."""
    path = globals().get("__file__")
    if not path:
        return None, None, None, "the module has no __file__"
    path = os.path.abspath(path)      # a relative __file__ must not follow a later chdir
    try:
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            data = f.read()
        now = os.stat(path)
    except OSError as e:
        return None, None, path, "the reader's own source cannot be read at load (%s)" % e
    ident = (st.st_ino, st.st_size, st.st_mtime_ns)
    if (now.st_ino, now.st_size, now.st_mtime_ns) != ident or len(data) != st.st_size:
        return None, None, path, "the reader's own file changed while it was being read at load"
    return hashlib.sha256(data).hexdigest(), ident, path, None


_SELF_DIGEST, _SELF_STAT, _SELF_FILE, _SELF_WHY = _take_self_identity()

GRAPH_REL = os.path.join("libnd4j", "include", "graph")

# ---------------------------------------------------------------------------
# verdict vocabulary
# ---------------------------------------------------------------------------
TRANSLATED = "TRANSLATED"
COMPOSED = "COMPOSED"
SUPPLIED = "SUPPLIED"
TRANSLATED_OR_SUPPLIED = "TRANSLATED_OR_SUPPLIED"
LIBM = "LIBM"
CENTRAL = "CENTRAL"
DERIVED_BY_SEAL = "DERIVED_BY_SEAL"
UNASSIGNED = "UNASSIGNED"
REJECTED = "REJECTED"
NOT_READ = "NOT_READ"
CONDITIONAL = "CONDITIONAL"  # the answer depends on a condition the text cannot decide (a runtime device)
UNDECIDABLE = "UNDECIDABLE"  # the text names the fact but cannot decide it; the blocking line is in the cell

VERDICT_LETTER = {
    TRANSLATED: "T",
    COMPOSED: "C",
    SUPPLIED: "S",
    TRANSLATED_OR_SUPPLIED: "t",
    LIBM: "L",
    CENTRAL: "c",
    DERIVED_BY_SEAL: "d",
    CONDITIONAL: "~",
    UNDECIDABLE: "u",
    REJECTED: "R",
    UNASSIGNED: " ",
    NOT_READ: "?",
}
VERDICT_ORDER = [TRANSLATED, COMPOSED, SUPPLIED, TRANSLATED_OR_SUPPLIED, LIBM, CENTRAL, DERIVED_BY_SEAL,
                 CONDITIONAL, UNDECIDABLE, REJECTED, UNASSIGNED, NOT_READ]


class LocatorError(RuntimeError):
    """A table locator no longer matches the file it points at."""


# ---------------------------------------------------------------------------
# text utilities
# ---------------------------------------------------------------------------
_TOKEN = re.compile(
    r"""
      (?P<lc>//(?:[^\n\\]|\\[\s\S])*)
    | (?P<bc>/\*[\s\S]*?\*/)
    | (?P<raw>R"(?P<d>[^()\\\s]{0,16})\((?P<rawbody>[\s\S]*?)\)(?P=d)")
    | (?P<str>"(?:[^"\\\n]|\\[\s\S])*")
    | (?P<chr>(?<![0-9A-Za-z_])'(?:[^'\\\n]|\\[\s\S])+')
    """,
    re.VERBOSE,
)


_NON_NL_RE = re.compile(r"[^\n]")
_WS_RE = re.compile(r"\s+")
_TOKEN_START = re.compile(r"""[/"'R]""")


def _blank(s):
    """Replace every non-newline character by a space (offsets/lines preserved)."""
    if "\n" not in s:
        return " " * len(s)
    return _NON_NL_RE.sub(" ", s)


def strip_comments(text):
    """Remove C and C++ comments; blank raw-string bodies.

    Offsets and line numbers are preserved exactly (every removed character
    becomes a space, newlines are kept).  String and character literals are
    skipped so that '//' inside a string is not a comment.  A raw string
    R"d(...)d" keeps its quotes but its body is blanked, so shader/CUDA source
    embedded in a lane file cannot be mistaken for table code or directives.
    """
    out = []
    last = 0
    pos = 0
    start = _TOKEN_START.search
    match = _TOKEN.match
    while True:
        sm = start(text, pos)
        if sm is None:
            break
        m = match(text, sm.start())
        if m is None:
            pos = sm.start() + 1
            continue
        out.append(text[last:m.start()])
        if m.group("lc") is not None or m.group("bc") is not None:
            out.append(_blank(m.group(0)))
        elif m.group("raw") is not None:
            whole = m.group(0)
            # R"d( ... )d"  ->  ' "' + blank + '"'
            out.append(" " + '"' + _blank(whole[2:-1]) + '"')
        else:
            out.append(m.group(0))
        last = m.end()
        pos = last
    out.append(text[last:])
    return "".join(out)


_IDENT = re.compile(r"[A-Za-z_]\w*")


_WS_RUN = re.compile(r"\s*")


def skip_ws(code, i, hi):
    if i >= hi:
        return i
    return _WS_RUN.match(code, i, hi).end()


def read_ident(code, i):
    m = _IDENT.match(code, i)
    return m.group(0) if m else ""


_LIT_STOP = {'"': re.compile(r'[\\\n"]'), "'": re.compile(r"[\\\n']")}


def _skip_literal(code, i):
    q = code[i]
    stop = _LIT_STOP.get(q)
    n = len(code)
    if stop is None:
        j = i + 1
        while j < n:
            c = code[j]
            if c == "\\":
                j += 2
                continue
            if c == q:
                return j + 1
            if c == "\n":
                return i + 1
            j += 1
        return n
    j = i + 1
    while j < n:
        m = stop.search(code, j)
        if m is None:
            return n
        k = m.start()
        c = code[k]
        if c == "\\":
            j = k + 2
            continue
        if c == q:
            return k + 1
        return i + 1  # a newline ends an unterminated literal
    return n


_BAL_STOP = re.compile(r"[\"'(){}\[\]]")


def skip_balanced(code, i):
    """code[i] opens ( { [ ; return the index just after the matching closer."""
    depth = 0
    j = i
    n = len(code)
    stop = _BAL_STOP.search
    while j < n:
        m = stop(code, j)
        if m is None:
            return n
        j = m.start()
        c = code[j]
        if c == '"':
            j = _skip_literal(code, j)
            continue
        if c == "'":
            prev = code[j - 1] if j > 0 else ""
            if prev.isalnum() or prev == "_":
                j += 1
                continue
            j = _skip_literal(code, j)
            continue
        if c in "({[":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return n


def find_statement_end(code, i, hi):
    """Index just after the ';' that ends the simple statement starting at i."""
    j = i
    while j < hi:
        c = code[j]
        if c == '"':
            j = _skip_literal(code, j)
            continue
        if c == "'":
            prev = code[j - 1] if j > 0 else ""
            if prev.isalnum() or prev == "_":
                j += 1
                continue
            j = _skip_literal(code, j)
            continue
        if c in "({[":
            j = skip_balanced(code, j)
            continue
        if c == ";":
            return j + 1
        j += 1
    return hi


def split_args(code, lo, hi):
    """Split code[lo:hi] on top-level commas (parens, braces, brackets, <> aware)."""
    args = []
    depth = 0
    angle = 0
    start = lo
    j = lo
    while j < hi:
        c = code[j]
        if c == '"':
            j = _skip_literal(code, j)
            continue
        if c == "'":
            prev = code[j - 1] if j > 0 else ""
            if prev.isalnum() or prev == "_":
                j += 1
                continue
            j = _skip_literal(code, j)
            continue
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == "<" and depth == 0:
            prev = code[j - 1] if j > 0 else ""
            nxt = code[j + 1] if j + 1 < hi else ""
            if (prev.isalnum() or prev in "_:") and nxt not in " =<\n\t":
                angle += 1
        elif c == ">" and depth == 0 and angle > 0:
            prev = code[j - 1] if j > 0 else ""
            if prev != "-":
                angle -= 1
        elif c == "," and depth == 0 and angle == 0:
            args.append(code[start:j].strip())
            start = j + 1
        j += 1
    tail = code[start:hi].strip()
    if tail or args:
        args.append(tail)
    return args


def parse_call(code, open_idx):
    """code[open_idx] == '(' -> (index after ')', [argument texts])."""
    end = skip_balanced(code, open_idx)
    return end, split_args(code, open_idx + 1, end - 1)


def collapse(s):
    return _WS_RE.sub(" ", s).strip()


class Macro(object):
    __slots__ = ("name", "params", "body", "body_off", "src", "undef", "offset", "line")

    def __init__(self, name, params, body, body_off, src, undef, offset, line):
        self.name = name
        self.params = params
        self.body = body
        self.body_off = body_off
        self.src = src
        self.undef = undef
        self.offset = offset
        self.line = line


_NL_RE = re.compile("\n")


class SourceFile(object):
    """One text file: comment-stripped code, directives, macros and #if guards."""

    def __init__(self, rel, raw):
        self.rel = rel.replace(os.sep, "/")
        self.raw = raw
        c0 = strip_comments(raw)
        # a backslash-newline becomes space-newline: same length, same lines
        self.c1 = re.sub(r"\\(\r?\n)", r" \1", c0)
        self._nl = [m.start() for m in _NL_RE.finditer(raw)]
        self.macros = []
        self._guard_offsets = []
        self._guard_states = []
        self.code = self._preprocess(c0)

    @classmethod
    def load(cls, repo, rel):
        path = os.path.join(repo, rel)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        _note_read(path)
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            return cls(rel, f.read())

    def line(self, off):
        return bisect.bisect_left(self._nl, off) + 1

    def line_span(self, line):
        """(offset of the first character, offset of the terminating newline -- or the end of the file) of 1-based `line`."""
        lo = 0 if line <= 1 else (self._nl[line - 2] + 1 if line - 2 < len(self._nl) else len(self.raw))
        hi = self._nl[line - 1] if 0 <= line - 1 < len(self._nl) else len(self.raw)
        return lo, max(lo, hi)

    def where(self, off):
        return "%s:%d" % (self.rel, self.line(off))

    def guard_at(self, off):
        k = bisect.bisect_right(self._guard_offsets, off) - 1
        if k < 0:
            return ()
        return self._guard_states[k]

    def _preprocess(self, c0):
        c1 = self.c1
        code = list(c1)
        n = len(c0)
        pos = 0
        directives = []
        while pos < n:
            e = c0.find("\n", pos)
            if e < 0:
                e = n
            if c0[pos:e].lstrip().startswith("#"):
                start, end = pos, e
                # A directive continues over a line whose RAW text ends in a backslash: line splicing (translation phase 2)
                # precedes comment removal (phase 3), so a backslash inside a block comment that spans the lines of a
                # #define still continues the definition (VulkanLaneMetadata.h's SD_VULKAN_TENSOR_TRANSLATIONS carries a
                # three-line `/* ... \` comment before its REQUIRE entry).  c0 has blanked every such backslash.
                while self.raw[start:end].rstrip(" \t\r").endswith("\\") and end < n:
                    e2 = c0.find("\n", end + 1)
                    if e2 < 0:
                        e2 = n
                    end = e2
                directives.append((start, end))
                for k in range(start, end):
                    if code[k] not in "\r\n":
                        code[k] = " "
                pos = end + 1
            else:
                pos = e + 1
        stack = []
        first = True
        for idx, (start, end) in enumerate(directives):
            text = c1[start:end]
            m = re.match(r"\s*#\s*(\w+)\s*(.*)", text, re.S)
            if not m:
                continue
            name, rest = m.group(1), m.group(2)
            if name in ("if", "ifdef", "ifndef"):
                cond = collapse(rest)
                if name == "ifdef":
                    cond = "defined(%s)" % cond
                elif name == "ifndef":
                    cond = "!defined(%s)" % cond
                include_guard = False
                if first and name == "ifndef" and idx + 1 < len(directives):
                    nxt = c1[directives[idx + 1][0]:directives[idx + 1][1]]
                    nm = re.match(r"\s*#\s*define\s+(\w+)", nxt)
                    if nm and nm.group(1) == collapse(rest):
                        include_guard = True
                stack.append([cond, include_guard])
            elif name == "elif" and stack:
                stack[-1][0] = "!(%s) && (%s)" % (stack[-1][0], collapse(rest))
            elif name == "else" and stack:
                stack[-1][0] = "!(%s)" % stack[-1][0]
            elif name == "endif" and stack:
                stack.pop()
            elif name in ("define", "undef"):
                dm = re.match(r"\s*#\s*(?:define|undef)\s+(\w+)", text)
                if dm:
                    if name == "undef":
                        self.macros.append(Macro(dm.group(1), None, "", start, self, True, start, self.line(start)))
                    else:
                        params = None
                        tail_at = dm.end()
                        if tail_at < len(text) and text[tail_at] == "(":
                            close = text.index(")", tail_at)
                            params = [p.strip() for p in text[tail_at + 1:close].split(",") if p.strip()]
                            tail_at = close + 1
                        body = text[tail_at:]
                        self.macros.append(Macro(dm.group(1), params, body, start + tail_at, self, False, start,
                                                 self.line(start)))
            if name in ("if", "ifdef", "ifndef", "elif", "else", "endif"):
                self._guard_offsets.append(start)
                self._guard_states.append(tuple(c[0] for c in stack if not c[1]))
            first = False
        return "".join(code)


class Macros(object):
    """Function-like macros visible to a set of source files."""

    def __init__(self, sources):
        self.defs = {}
        for src in sources:
            for m in src.macros:
                self.defs.setdefault(m.name, []).append(m)

    def lookup(self, name, src, off):
        defs = self.defs.get(name)
        if not defs:
            return None
        same = [d for d in defs if d.src is src and d.offset < off]
        if same:
            d = same[-1]
            return None if d.undef else d
        others = [d for d in defs if d.src is not src and not d.undef]
        return others[-1] if others else None


_IDENT_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _substitute(text, mapping):
    if not mapping:
        return text
    return re.sub(r"\b[A-Za-z_]\w*\b", lambda m: mapping.get(m.group(0), m.group(0)), text)


def _preceded_by_member(text, idx):
    k = idx - 1
    while k >= 0 and text[k].isspace():
        k -= 1
    if k < 0:
        return False
    if text[k] == ".":
        return True
    if text[k] == ":" and k > 0 and text[k - 1] == ":":
        return True
    if text[k] == ">" and k > 0 and text[k - 1] == "-":
        return True
    return False


class Chunk(object):
    __slots__ = ("text", "file", "line", "origin")

    def __init__(self, text, file, line, origin):
        self.text = text
        self.file = file
        self.line = line
        self.origin = origin


def expand_text(macros, text, site, depth=0):
    """Expand every visible function-like macro invocation inside text."""
    if depth > 8:
        return text
    out = []
    pos = 0
    while True:
        m = _IDENT_CALL.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        if _preceded_by_member(text, m.start()):
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        mac = macros.lookup(m.group(1), site[0], site[1])
        if mac is None or mac.params is None:
            out.append(text[pos:m.end()])
            pos = m.end()
            continue
        end, args = parse_call(text, m.end() - 1)
        out.append(text[pos:m.start()])
        body = _substitute(mac.body, dict(zip(mac.params, args)))
        out.append(" " + expand_text(macros, body, site, depth + 1) + " ")
        pos = end
    return "".join(out)


def expand_invocation(macros, name, args, site):
    """Expand a statement-level macro invocation into per-entry chunks.

    Entries are the top-level PARAM(...) / MACRO(...) calls of the macro body;
    each chunk carries the file:line of that entry in the macro's own file, so
    an X-macro table reports the header line of the entry it came from.
    """
    mac = macros.lookup(name, site[0], site[1])
    if mac is None or mac.params is None:
        return None
    mapping = dict(zip(mac.params, args))
    body = mac.body
    chunks = []

    def flush(seg_text, seg_off, ident):
        if not seg_text.strip():
            return
        text = expand_text(macros, _substitute(seg_text, mapping), site, 1)
        origin = None
        if ident is not None and ident in mac.params:
            origin = "%s entry of %s" % (ident, mac.name)
        elif ident is not None:
            origin = "%s entry of %s" % (ident, mac.name)
        else:
            origin = "plain text of %s" % mac.name
        lead = len(seg_text) - len(seg_text.lstrip())
        chunks.append(Chunk(text, mac.src.rel, mac.src.line(mac.body_off + seg_off + lead), origin))

    plain_start = 0
    cursor = 0
    while True:
        m = _IDENT_CALL.search(body, cursor)
        if not m:
            break
        ident = m.group(1)
        is_entry = (ident in mac.params or macros.lookup(ident, site[0], site[1]) is not None) and not \
            _preceded_by_member(body, m.start())
        if not is_entry:
            cursor = m.end()
            continue
        end = skip_balanced(body, m.end() - 1)
        flush(body[plain_start:m.start()], plain_start, None)
        flush(body[m.start():end], m.start(), ident)
        plain_start = end
        cursor = end
    flush(body[plain_start:], plain_start, None)
    return chunks


# ---------------------------------------------------------------------------
# enum / switch readers
# ---------------------------------------------------------------------------
def read_enum(src, name):
    m = re.search(r"\benum\s+class\s+" + name + r"\b[^{;]*\{", src.code)
    if not m:
        raise ValueError("%s: no 'enum class %s' found" % (src.rel, name))
    end = skip_balanced(src.code, m.end() - 1)
    body = src.code[m.end():end - 1]
    items = []
    for part in body.split(","):
        t = part.strip()
        if not t:
            continue
        mm = re.match(r"([A-Za-z_]\w*)\s*(?:=.*)?$", t, re.S)
        if mm:
            items.append(mm.group(1))
    return items


def read_switch_cases(src, func):
    """{ENUMERATOR: (return expression text, line)} for a switch(op) function."""
    pat = re.compile(r"\b" + func + r"\s*\(\s*(?:const\s+)?(?:\w+::)*ExprOp\s+\w+\s*\)\s*(?:const\s*)?\{")
    for m in pat.finditer(src.code):
        end = skip_balanced(src.code, m.end() - 1)
        body = src.code[m.end():end - 1]
        if "switch" not in body:
            continue
        base = m.end()
        res = {}
        labels = []
        tok = re.compile(r"case\s+(?:\w+::)*ExprOp::(\w+)\s*:|default\s*:|\breturn\b")
        pos = 0
        while True:
            t = tok.search(body, pos)
            if not t:
                break
            if t.group(1):
                labels.append((t.group(1), src.line(base + t.start())))
                pos = t.end()
            elif t.group(0).startswith("default"):
                labels.append(("default", src.line(base + t.start())))
                pos = t.end()
            else:
                semi = find_statement_end(body, t.end(), len(body))
                expr = body[t.end():semi - 1].strip()
                for lab, ln in labels:
                    res[lab] = (expr, ln)
                labels = []
                pos = semi
        return res
    raise LocatorError("%s: no switch-bodied definition of %s found" % (src.rel, func))


def read_function_body(src, func_regex):
    m = re.search(func_regex + r"\s*\{", src.code)
    if not m:
        raise LocatorError("%s: function matching %r not found" % (src.rel, func_regex))
    end = skip_balanced(src.code, m.end() - 1)
    return src.code[m.end():end - 1], m.end()


# ---------------------------------------------------------------------------
# repository-wide facts (read once per repo)
# ---------------------------------------------------------------------------
def graph_path(rel):
    rel = rel.replace("\\", "/")
    if rel.startswith("graph/"):
        rel = rel[len("graph/"):]
    return os.path.join(GRAPH_REL, rel)


class Facts(object):
    """Everything lane reading needs that is not lane-specific."""

    def __init__(self):
        self.expr = []
        self.tensor = []
        self.monoid = []
        self.expr_names = {}  # enumerator -> exprOpName() string
        self.libm = {}  # op -> line string
        self.libm_where = ""
        self.composite = {}  # op -> "file:line" of its exprComposition declaration (seal() derivation cases)
        self.integral_only_composition = {}  # op -> "file:line" of its exprIntegralComposition (not a seal() case)
        self.central = {}  # op -> "file:line"
        self.presentation = {}  # TensorLaneTable method -> ([TensorOp], "file:line"): classifyPresentation lists
        self.presentation_helpers = {}  # free function name -> the presentation method it forwards to
        self.tensor_optional = {}  # TensorOp -> "file:line": seal() turns an unassigned optional token into a reject
        self.engine_consts = {}  # kEngineX -> engine string
        self.engines = []  # engine strings in header order
        self.kinds = {}  # engine -> LOWERING / DELEGATION
        self.kinds_where = ""


_FACTS_CACHE = {}


class SourceCache(object):
    def __init__(self, repo):
        self.repo = repo
        self.files = _LoadedFiles()
        self._quiet = {}

    def get(self, rel):
        rel = graph_path(rel).replace(os.sep, "/")
        if rel not in self.files:
            q = self._quiet.pop(rel, None)
            self.files[rel] = q if q is not None else SourceFile.load(self.repo, rel)
        return self.files[rel]

    def get_quiet(self, rel):
        """The SourceFile of `rel`, loaded without being LISTED as a loaded source (the one-pass scans of v7 read files v6's
        per-name scans never opened; the listing -- the join's `inputs` -- stays what v6 printed).  A later get() lists it."""
        rel = graph_path(rel).replace(os.sep, "/")
        if rel in self.files:
            return self.files[rel]
        if rel not in self._quiet:
            self._quiet[rel] = SourceFile.load(self.repo, rel)
        return self._quiet[rel]


_CACHES = {}


def _cache(repo):
    key = os.path.abspath(repo)
    if key not in _CACHES:
        _CACHES[key] = SourceCache(key)
    return _CACHES[key]


def read_universe(repo):
    """{"expr": [...], "tensor": [...], "monoid": [...]} in enum order."""
    cache = _cache(repo)
    uni = {
        "expr": read_enum(cache.get("kernelspec/KernelExpr.h"), "ExprOp"),
        "tensor": read_enum(kt_source(cache.get, r"\benum\s+class\s+TensorOp\b[^{;]*\{", "enum class TensorOp"), "TensorOp"),
        "monoid": read_enum(cache.get("kernelspec/ReduceContract.h"), "ReduceMonoid"),
    }
    for k, v in uni.items():
        if not v:
            raise ValueError("universe '%s' read as 0 enumerators" % k)
    return uni


def read_facts(repo):
    key = os.path.abspath(repo)
    if key in _FACTS_CACHE:
        return _FACTS_CACHE[key]
    cache = _cache(repo)
    f = Facts()
    uni = read_universe(repo)
    f.expr, f.tensor, f.monoid = uni["expr"], uni["tensor"], uni["monoid"]
    exprset = set(f.expr)

    # exprOpName switch -> enumerator <-> name map
    names = read_switch_cases(cache.get("kernelspec/impl/KernelExpr.cpp"), "exprOpName")
    for op, (expr, _ln) in names.items():
        m = re.fullmatch(r'"([^"]*)"', expr)
        if op != "default" and m:
            f.expr_names[op] = m.group(1)

    # libm op set: exprMathFunction() reads buildMathTable()'s put(ExprOp::X, ...) calls
    mathsrc = cache.get("kernelspec/impl/KernelExprMath.cpp")
    fn_body, fn_off = read_function_body(mathsrc, r"const\s+ExprMathFunction&\s+exprMathFunction\s*\(\s*ExprOp\s+\w+\s*\)")
    mm = re.search(r"\b(\w+)\s*\(\s*\)", fn_body)
    if "buildMathTable" not in fn_body:
        raise LocatorError("%s: exprMathFunction no longer reads buildMathTable()" % mathsrc.rel)
    tbl_body, tbl_off = read_function_body(mathsrc, r"std::vector<ExprMathFunction>\s+buildMathTable\s*\(\s*\)")
    for m in re.finditer(r"\bput\s*\(\s*(?:\w+::)*ExprOp::(\w+)\s*,", tbl_body):
        f.libm[m.group(1)] = mathsrc.where(tbl_off + m.start())
    f.libm_where = mathsrc.where(tbl_off)
    if not f.libm:
        raise LocatorError("%s: buildMathTable() has no put(ExprOp::X, ...) entries" % mathsrc.rel)

    # composite ops: exprComposition (the table entry) and exprIntegralComposition
    comp_entry = read_switch_cases(mathsrc, "exprCompositionEntry")
    for op, (expr, ln) in comp_entry.items():
        if op == "default":
            continue
        first = re.match(r"\{\s*([^,}]*)", expr)
        head = first.group(1).strip() if first else expr.strip()
        if head and head != "nullptr":
            f.composite[op] = "%s:%d (exprComposition)" % (mathsrc.rel, ln)
            # ExprCompositionEntry{fn, approximateUlpBound}: the bound is a test tolerance, never a derivation gate
    # KernelExprEmitter.h seal() (the "exprComposition(exprOp) == nullptr" checks) derives an outcome only for ops
    # whose exprComposition is non-null.  exprIntegralComposition is the INTEGRAL-walk expansion; it is read
    # separately (it decides which integral-only ops are resolved centrally) and is NOT a seal() derivation case.
    integral = read_switch_cases(mathsrc, "exprIntegralComposition")
    integral_nonnull = {}
    for op, (expr, ln) in integral.items():
        if op != "default" and expr.strip() != "nullptr":
            integral_nonnull[op] = ln
            f.integral_only_composition[op] = "%s:%d (exprIntegralComposition)" % (mathsrc.rel, ln)
    if not f.composite:
        raise LocatorError("%s: no composite ops read" % mathsrc.rel)

    # central resolution: resolvedCentrally = expandedBeforeWalk || frameworkHandled
    emit = cache.get("kernelspec/KernelExprEmitter.h")
    rc_body, _ = read_function_body(emit, r"static\s+bool\s+resolvedCentrally\s*\(\s*ExprOp\s+\w+\s*\)")
    if "expandedBeforeWalk" not in rc_body or "frameworkHandled" not in rc_body:
        raise LocatorError("%s: resolvedCentrally no longer = expandedBeforeWalk || frameworkHandled" % emit.rel)
    ebw_body, _ = read_function_body(emit, r"static\s+bool\s+expandedBeforeWalk\s*\(\s*ExprOp\s+\w+\s*\)")
    if "exprOpIsIntegralOnly" not in ebw_body or "exprIntegralComposition" not in ebw_body:
        raise LocatorError("%s: expandedBeforeWalk no longer reads exprOpIsIntegralOnly && exprIntegralComposition" %
                           emit.rel)
    exprsrc = cache.get("kernelspec/impl/KernelExpr.cpp")
    integral_only = read_switch_cases(exprsrc, "exprOpIsIntegralOnly")
    for op, (expr, ln) in integral_only.items():
        if op != "default" and expr.strip() == "true" and op in integral_nonnull:
            f.central[op] = "%s:%d (expandedBeforeWalk: integral-only op with an integral composition at %s:%d)" % (
                exprsrc.rel, ln, mathsrc.rel, integral_nonnull[op])
    fh_body, fh_off = read_function_body(emit, r"static\s+bool\s+frameworkHandled\s*\(\s*ExprOp\s+\w+\s*\)")
    for m in re.finditer(r"\b\w+\s*==\s*(?:\w+::)*ExprOp::(\w+)", fh_body):
        f.central[m.group(1)] = "%s (frameworkHandled)" % emit.where(fh_off + m.start())
    if not f.central:
        raise LocatorError("%s: no centrally resolved ops read" % emit.rel)

    # tensor presentation classes: presentsPositions()/presentsWholeTensors() bind listed tokens (mode REJECT with
    # presentation=true); erasedTensorPrimitive counts a presentation-bound token as COMPOSED.
    kt = kt_source(cache.get, r"\bclass\s+TensorLaneTable\s*\{", "class TensorLaneTable")
    for m in re.finditer(r"TensorLaneTable&\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+classifyPresentation\s*\(\s*\{([^}]*)\}",
                         kt.code):
        ops = re.findall(r"(?:\w+::)*TensorOp::(\w+)", m.group(2))
        f.presentation[m.group(1)] = (ops, kt.where(m.start()))
    if not f.presentation:
        raise LocatorError("%s: no 'TensorLaneTable& X() { return classifyPresentation({...}' definitions found" %
                           kt.rel)
    # a free presentation helper may sit beside the table or with the admission templates: both headers are read
    for rel in KT_RELS:
        try:
            helper_src = cache.get(rel)
        except FileNotFoundError:
            continue
        for m in re.finditer(r"\b(\w+)\s*\([^)]*TensorLaneTable<\w+>&\s*\w+[^)]*\)\s*\{\s*return\s+\w+\.(\w+)\s*\(\s*\)\s*;\s*\}",
                             helper_src.code):
            if m.group(2) in f.presentation:
                f.presentation_helpers[m.group(1)] = m.group(2)
    for m in re.finditer(r"Entry&\s+(\w+)\s*=\s*entries_\[static_cast<int>\((?:\w+::)*TensorOp::(\w+)\)\]\s*;\s*"
                         r"if\s*\(\s*\1\.mode\s*==\s*TensorTokenMode::UNASSIGNED\s*\)\s*\{[^}]*?\1\.optional\s*=\s*true",
                         kt.code, re.S):
        f.tensor_optional[m.group(2)] = kt.where(m.start())

    # engines: kEngine* string constants in declaration order
    for m in re.finditer(r"\b(kEngine\w+)\s*=\s*\"([^\"]+)\"", emit.code):
        f.engine_consts[m.group(1)] = m.group(2)
        f.engines.append(m.group(2))
    if not f.engines:
        raise LocatorError("%s: no kEngine* constants found" % emit.rel)

    # lane kinds: LaneKind.cpp expectedEngineLaneKind
    kind_src = cache.get("kernelspec/impl/LaneKind.cpp")
    for m in re.finditer(r"\{\s*(kEngine\w+)\s*,\s*LaneKind::(\w+)\s*\}", kind_src.code):
        eng = f.engine_consts.get(m.group(1))
        if eng:
            f.kinds[eng] = m.group(2)
    f.kinds_where = kind_src.rel
    if not f.kinds:
        raise LocatorError("%s: no {kEngineX, LaneKind::K} pairs found" % kind_src.rel)

    unknown = [o for o in list(f.libm) + list(f.composite) + list(f.central) if o not in exprset]
    if unknown:
        raise LocatorError("facts name ops outside the ExprOp enum: %s" % sorted(set(unknown)))
    _FACTS_CACHE[key] = f
    return f


# ---------------------------------------------------------------------------
# condition evaluation (for loops with `continue` filters and `if` guards)
# ---------------------------------------------------------------------------
class Cond(object):
    __slots__ = ("text", "negate")

    def __init__(self, text, negate=False):
        self.text = collapse(text)
        self.negate = negate

    def display(self):
        return ("!(%s)" % self.text) if self.negate else self.text


_FIND = re.compile(
    r"std::find\(\s*std::begin\(\s*(\w+)\s*\)\s*,\s*std::end\(\s*\1\s*\)\s*,\s*(\w+)\s*\)\s*(!=|==)\s*"
    r"std::end\(\s*\1\s*\)")
_COMP = re.compile(r"(?:\w+::)*exprComposition\(\s*(\w+)\s*\)\s*(!=|==)\s*nullptr")
_EQ = re.compile(r"\b(\w+)\s*(==|!=)\s*(?:\w+::)*(?:ExprOp|TensorOp)::(\w+)")
_LIBM = re.compile(r"(?:\w+::)*exprMathFunction\(\s*(?:static_cast<(?:\w+::)*ExprOp>\(\s*(\w+)\s*\)|(\w+))\s*\)")


def eval_condition(text, bind, arrays, libm, composite):
    """True / False / None (None = not decidable from text)."""
    t = text

    def r_find(m):
        arr, var, cmp_ = m.group(1), m.group(2), m.group(3)
        if var not in bind or arr not in arrays:
            return m.group(0)
        member = bind[var] in arrays[arr]
        return "True" if (member if cmp_ == "!=" else not member) else "False"

    def r_comp(m):
        var, cmp_ = m.group(1), m.group(2)
        if var not in bind:
            return m.group(0)
        nonnull = bind[var] in composite
        return "True" if (nonnull if cmp_ == "!=" else not nonnull) else "False"

    def r_eq(m):
        var, cmp_, op = m.group(1), m.group(2), m.group(3)
        if var not in bind:
            return m.group(0)
        same = bind[var] == op
        return "True" if (same if cmp_ == "==" else not same) else "False"

    def r_libm(m):
        var = m.group(1) or m.group(2)
        if var not in bind:
            return m.group(0)
        return "True" if bind[var] in libm else "False"

    t = _FIND.sub(r_find, t)
    t = _COMP.sub(r_comp, t)
    t = _EQ.sub(r_eq, t)
    t = _LIBM.sub(r_libm, t)
    t = t.replace("&&", " and ").replace("||", " or ")
    t = re.sub(r"!(?!=)", " not ", t)
    if not re.fullmatch(r"(?:\s|True|False|and|or|not|\(|\))*", t):
        return None
    try:
        return bool(eval(t, {"__builtins__": {}}, {}))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# the table scanner
# ---------------------------------------------------------------------------
EXPR_VERBS = ("map", "compose", "supply", "supplyOnAdmissionDecline", "nativeWholeSlotRow", "reject", "require",
               "supplyType")
TENSOR_VERBS = ("emit", "expand", "supply", "reject", "require", "supplyMonoid", "coversMonoid",
                "supplyAssociationSensitiveFolds", "foldsThrough", "monoidSemantics", "covers",
                "foldsInAccumulator", "foldsInNativeOrder", "comparesFloatFoldsOnBits")
# per-monoid fold-order declarations (ADR-0180, KernelLaneTables.h foldsInAccumulator / foldsInNativeOrder): they
# name a monoid, never supply or cover it; they only lift the fold-carrier bound / the association supply for it
MONOID_FOLD_VERBS = ("foldsInAccumulator", "foldsInNativeOrder")
# lane-level declarations that name no operation: they change what REDUCE legality answers for every monoid
LANE_LEVEL_TENSOR_VERBS = ("supplyAssociationSensitiveFolds", "foldsThrough", "monoidSemantics")
# lane-level declarations that take NO argument -- the call is the whole fact (KernelLaneTables.h comparesFloatFoldsOnBits():
# the lane's emitted MAX / MIN / ARGMAX / ARGMIN over a float decides its comparisons on bit patterns, so legality(REDUCE,
# monoid, accumulator) does not decline the fold for the device's float-comparison flush)
LANE_LEVEL_FLAG_VERBS = ("comparesFloatFoldsOnBits",)
# The table declarations ExprLaneTable::seal()'s composite-outcome derivation depends on (KernelExprEmitter.h
# ensureCompositeOutcome / seal): hostsNativeRegions(bool) lets a derived outcome be SUPPLY, delegatingVendorOps() lets a
# derived REJECT stand.  The second is named here too so a vendor op list is never read as a lane that must derive COMPOSE.
SEAL_DERIVATION_VERBS = ("hostsNativeRegions", "delegatingVendorOps")
SEAL_DERIVATION_ONLY_VERBS = ("delegatingVendorOps",)


class Event(object):
    __slots__ = ("verb", "op", "args", "where", "unknown", "libm", "origin", "in_loop", "enum")

    def __init__(self, verb, op, args, where, unknown, libm, origin, in_loop, enum):
        self.verb = verb
        self.op = op
        self.args = args
        self.where = where
        self.unknown = unknown
        self.libm = libm
        self.origin = origin
        self.in_loop = in_loop
        self.enum = enum


class Unit(object):
    """Text being scanned, with a way to report file:line for an offset.

    site_off is None for a real file (macros are visible at the statement's own
    offset) and a fixed offset for an expanded macro chunk (macros are visible
    at the statement that was expanded)."""

    def __init__(self, code, file, line_fn, origin, site_src, site_off=None):
        self.code = code
        self.file = file
        self.line_fn = line_fn
        self.origin = origin
        self.site_src = site_src
        self.site_off = site_off

    def site(self, i):
        return (self.site_src, i if self.site_off is None else self.site_off)

    def where(self, off):
        return "%s:%d" % (self.file, self.line_fn(off))


_ORD = ("ORD",)
_ALL = ("ALL",)

# A named list of operations: a C array (`const ExprOp kOps[] = {...}`) or a standard container
# (`const std::vector<ExprOp> direct = {...}`, `std::array<ExprOp, N>`); group 1 / 2 is the name, group 3 the elements.
_ARRAY_DEF = re.compile(
    r"^(?:static\s+)?(?:"
    r"(?:constexpr\s+|const\s+)+(?:\w+::)*(?:ExprOp|TensorOp)\s+(\w+)\s*\[\s*\w*\s*\]"
    r"|(?:constexpr\s+|const\s+)*std::(?:vector|array)\s*<\s*(?:\w+::)*(?:ExprOp|TensorOp)\s*(?:,\s*\w+\s*)?>\s+(\w+)"
    r")\s*=\s*\{(.*)\}\s*;?$", re.S)
# A table of rows a lane declares its operations from (a vendor op list): `struct Row { ExprOp op; const char* vendor; };`
# then `static const Row kRows[] = {{ExprOp::NEG, "..."}, ...};` then `for (const Row& entry : kRows) lane.map(entry.op, ...)`.
_STRUCT_DEF = re.compile(r"^struct\s+(\w+)\s*\{(.*)\}\s*;?$", re.S)
_ROW_ARRAY_DEF = re.compile(
    r"^(?:static\s+)?(?:constexpr\s+|const\s+)+(?:\w+::)*(\w+)\s+(\w+)\s*\[\s*\w*\s*\]\s*=\s*\{(.*)\}\s*;?$", re.S)
_ROW_FOR = re.compile(r"^(?:const\s+)?(?:auto|(?:\w+::)*\w+)\s*&?\s*(\w+)\s*:\s*(\w+)\s*$")
_ROW_MEMBER = re.compile(r"^(\w+)\s*\.\s*(\w+)$")
_ALIAS_DEF = re.compile(
    r"^(?:const\s+)?(?:auto|(?:\w+::)*ExprOp|(?:\w+::)*TensorOp)\s+(\w+)\s*=\s*static_cast<(?:\w+::)*(?:ExprOp|TensorOp)>"
    r"\(\s*(\w+)\s*\)\s*;?$", re.S)
_RANGE_FOR = re.compile(r"^(?:const\s+)?(?:auto|(?:\w+::)*ExprOp|(?:\w+::)*TensorOp)\s*&?\s*(\w+)\s*:\s*(.+)$", re.S)
_INDEX_FOR = re.compile(
    r"^(?:int|size_t|unsigned|auto|int32_t|uint32_t|std::size_t)\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*"
    r"(?:\w+::)*(?:kExprOpCount|kTensorOpCount)\b", re.S)
_OP_LITERAL = re.compile(r"^(?:\w+::)*(ExprOp|TensorOp)::(\w+)$")
_MONOID_LITERAL = re.compile(r"^(?:\w+::)*ReduceMonoid::(\w+)$")
_TYPE_LITERAL = re.compile(r"^(?:\w+::)*DataType::(\w+)$")
_CAST = re.compile(r"^static_cast<(?:\w+::)*(ExprOp|TensorOp)>\(\s*(\w+)\s*\)$")


def struct_members(body):
    """The data member names of a struct body, in declaration order (a member function or constructor is no member)."""
    names = []
    for decl in body.split(";"):
        decl = decl.strip()
        if not decl or "(" in decl:
            continue
        parts = split_args(decl, 0, len(decl))
        head = re.split(r"[={]", parts[0], 1)[0].strip()
        m = re.fullmatch(r".*\W(\w+)", head, re.S)
        if m is None:
            continue
        names.append(m.group(1))
        for extra in parts[1:]:
            tail = re.search(r"(\w+)\s*$", re.split(r"[={]", extra, 1)[0])
            if tail:
                names.append(tail.group(1))
    return names


def read_rows(members, text):
    """The brace-initialized rows of `{a, b}, {c, d}` as [{member: initializer text}] by the struct's `members` (a row
    that initializes fewer leaves the rest out); None when an element is not a braced row."""
    rows = []
    for item in split_args(text, 0, len(text)):
        item = item.strip()
        if not item:
            continue  # the trailing comma of the list
        if not (item.startswith("{") and item.endswith("}")):
            return None
        rows.append(dict(zip(members, [cell.strip() for cell in split_args(item, 1, len(item) - 1)])))
    return rows


def row_arguments(args, var, row):
    """`args` with every `var.member` replaced by that member's initializer text in `row` (the call one row of a loop
    over a table makes); a member the row does not initialize stays as written."""
    pattern = re.compile(r"\b" + re.escape(var) + r"\s*\.\s*(\w+)")
    return [pattern.sub(lambda m: row.get(m.group(1), m.group(0)), arg) for arg in args]


class Scanner(object):
    def __init__(self, macros, facts, kind, table_var=None):
        self.macros = macros
        self.facts = facts
        self.table_var = table_var
        self.kind = kind  # 'expr' | 'tensor'
        self.universe = facts.expr if kind == "expr" else facts.tensor
        self.enum_name = "ExprOp" if kind == "expr" else "TensorOp"
        self.verbs = EXPR_VERBS if kind == "expr" else TENSOR_VERBS
        self.libm = set(facts.libm)
        self.composite = set(facts.composite)
        self.arrays = {}
        self.structs = {}  # struct name -> its member names, in declaration order (a row array's columns)
        self.row_arrays = {}  # array name -> [{member name: initializer text}] (a table of rows a loop declares from)
        self.events = []
        self.supplied_types = []
        self.unresolved = []
        # The declarations whose operation the reader could not name (a loop over a list or table it cannot read, a call
        # whose operation argument is not a literal or a loop variable): their verdicts are NOT in the table, so a lane
        # that has any is not read (read_lane raises LocatorError) instead of reporting those operations as unassigned.
        self.unread = []
        self.flags = []  # (text, where) lane-level declarations we saw but do not turn into verdicts
        # {"verb", "args", "where", "under"}: the declarations seal()'s composite-outcome derivation depends on
        # (SEAL_DERIVATION_VERBS), structured so a reader never re-parses the flag text
        self.declarations = []
        self.macro_sites = {}  # macro name -> expansion count

    # ---- statement structure -------------------------------------------------
    def stmt_end(self, u, i, hi):
        code = u.code
        i = skip_ws(code, i, hi)
        if i >= hi:
            return hi
        c = code[i]
        if c == "{":
            return skip_balanced(code, i)
        if c == ";":
            return i + 1
        w = read_ident(code, i)
        if w in ("for", "while", "switch"):
            j = skip_ws(code, i + len(w), hi)
            if j < hi and code[j] == "(":
                return self.stmt_end(u, skip_balanced(code, j), hi)
        if w == "if":
            j = skip_ws(code, i + 2, hi)
            if code.startswith("constexpr", j):
                j = skip_ws(code, j + 9, hi)
            if j < hi and code[j] == "(":
                e = self.stmt_end(u, skip_balanced(code, j), hi)
                k = skip_ws(code, e, hi)
                if code.startswith("else", k) and not (k + 4 < len(code) and (code[k + 4].isalnum() or code[k + 4] == "_")):
                    return self.stmt_end(u, k + 4, hi)
                return e
        if w and self.macros.lookup(w, *u.site(i)) is not None:
            j = skip_ws(code, i + len(w), hi)
            if j < hi and code[j] == "(":
                e = skip_balanced(code, j)
                k = skip_ws(code, e, hi)
                if k < hi and code[k] == ";":
                    return k + 1
                return e
        return find_statement_end(code, i, hi)

    def scan(self, u, lo, hi, env, conds, in_loop=False):
        code = u.code
        conds = list(conds)
        i = lo
        while True:
            i = skip_ws(code, i, hi)
            if i >= hi:
                break
            e = self.stmt_end(u, i, hi)
            if e <= i:
                e = i + 1
            self.handle(u, i, min(e, hi), env, conds, in_loop)
            i = e

    # ---- one statement -------------------------------------------------------
    def handle(self, u, i, e, env, conds, in_loop):
        code = u.code
        if code[i] == "{":
            self.scan(u, i + 1, e - 1, dict(env), conds, in_loop)
            return
        w = read_ident(code, i)
        if w == "for":
            self.handle_for(u, i, e, env, conds, in_loop)
        elif w == "if":
            self.handle_if(u, i, e, env, conds, in_loop)
        elif w in ("continue", "break", "return", "throw", "while", "switch", "do", "using", "namespace"):
            return
        elif w and self.macros.lookup(w, *u.site(i)) is not None and code[skip_ws(code, i + len(w), e):][:1] == "(":
            self.handle_macro(u, i, e, w, env, conds, in_loop)
        else:
            self.handle_simple(u, i, e, env, conds, in_loop)

    def handle_macro(self, u, i, e, name, env, conds, in_loop):
        code = u.code
        j = skip_ws(code, i + len(name), e)
        end, args = parse_call(code, j)
        site = u.site(i)
        chunks = expand_invocation(self.macros, name, args, site)
        self.macro_sites[name] = self.macro_sites.get(name, 0) + 1
        for ch in chunks or []:
            sub = Unit(ch.text, ch.file, (lambda off, _l=ch.line: _l), ch.origin, site[0], site[1])
            self.scan(sub, 0, len(ch.text), dict(env), conds, in_loop)

    def handle_for(self, u, i, e, env, conds, in_loop):
        code = u.code
        j = skip_ws(code, i + 3, e)
        if j >= e or code[j] != "(":
            return
        hend = skip_balanced(code, j)
        header = code[j + 1:hend - 1].strip()
        body_lo = skip_ws(code, hend, e)
        local = dict(env)
        m = _INDEX_FOR.match(header)
        rows = _ROW_FOR.match(header)
        if m:
            local[m.group(1)] = _ORD
        elif rows and rows.group(2) in self.row_arrays:
            # `for (const Row& entry : kRows)`: the loop variable is one row of a table this scan read; a call naming
            # `entry.op` is one declaration per row (resolve_rows)
            local[rows.group(1)] = ("ROWS", rows.group(2))
        else:
            m = _RANGE_FOR.match(header)
            if m:
                var, rng = m.group(1), m.group(2).strip()
                ops = self.read_op_list(rng)
                if ops is None:
                    local[var] = ("UNK", collapse(rng))
                    where, why = u.where(i), "range-for over unreadable list: " + collapse(rng)
                    self.unresolved.append((where, why))
                    self.unread.append((where, why))
                else:
                    local[var] = ("LIST", ops)
            # any other for-loop (e.g. over DataType values) binds no operation; a body call that names an
            # unbound variable as its operation is reported by record() as unresolved
        self.scan(u, body_lo, e, local, conds, True)

    def read_op_list(self, rng):
        rng = rng.strip()
        if rng.startswith("{") and rng.endswith("}"):
            items = split_args(rng, 1, len(rng) - 1)
            ops = []
            for it in items:
                lm = _OP_LITERAL.match(it.strip())
                if not lm or lm.group(1) != self.enum_name:
                    return None
                ops.append(lm.group(2))
            return ops
        if re.fullmatch(r"\w+", rng) and rng in self.arrays:
            return list(self.arrays[rng])
        return None

    def handle_if(self, u, i, e, env, conds, in_loop):
        code = u.code
        j = skip_ws(code, i + 2, e)
        if code.startswith("constexpr", j):
            j = skip_ws(code, j + 9, e)
        if j >= e or code[j] != "(":
            return
        cend = skip_balanced(code, j)
        cond_text = code[j + 1:cend - 1]
        then_lo = skip_ws(code, cend, e)
        then_hi = self.stmt_end(u, then_lo, e)
        k = skip_ws(code, then_hi, e)
        has_else = code.startswith("else", k) and not (k + 4 < len(code) and (code[k + 4].isalnum() or code[k + 4] == "_"))
        then_text = code[then_lo:then_hi].strip()
        if not has_else and re.fullmatch(r"(?:\{\s*)?continue\s*;\s*(?:\}\s*)?", then_text):
            conds.append(Cond(cond_text, negate=True))  # filters the rest of this block
            return
        self.scan(u, then_lo, then_hi, dict(env), conds + [Cond(cond_text)], in_loop)
        if has_else:
            else_lo = skip_ws(code, k + 4, e)
            self.scan(u, else_lo, e, dict(env), conds + [Cond(cond_text, negate=True)], in_loop)

    def handle_simple(self, u, i, e, env, conds, in_loop):
        code = u.code
        stmt = code[i:e].strip()
        m = _ARRAY_DEF.match(stmt)
        if m:
            ops = self.read_op_list("{" + m.group(3) + "}")
            if ops is not None:
                self.arrays[m.group(1) or m.group(2)] = ops
            return
        m = _STRUCT_DEF.match(stmt)
        if m:
            self.structs[m.group(1)] = struct_members(m.group(2))
            return
        m = _ROW_ARRAY_DEF.match(stmt)
        if m and m.group(1) in self.structs:
            rows = read_rows(self.structs[m.group(1)], m.group(3))
            if rows is not None:
                self.row_arrays[m.group(2)] = rows
            return
        m = _ALIAS_DEF.match(stmt)
        if m and env.get(m.group(2)) == _ORD:
            env[m.group(1)] = _ALL
            return
        pos = i
        while True:
            cm = re.compile(r"\.\s*(\w+)\s*\(").search(code, pos, e)
            if not cm:
                break
            verb = cm.group(1)
            oidx = cm.end() - 1
            end, args = parse_call(code, oidx)
            pos = end
            if verb in self.verbs:
                self.record(u, cm.start(), verb, args, env, conds, in_loop)
            elif verb in self.facts.presentation:
                self.record_presentation(u, cm.start(), verb, conds)
            elif verb in ("hostsNativeRegions", "wholePrefixOnly", "supplyUncomputableConversion",
                          "supplyUncomputablePrecision") + SEAL_DERIVATION_ONLY_VERBS:
                self.flags.append((u.where(cm.start()), "%s(%s)" % (verb, collapse(", ".join(args)))
                                  + ("  [under: %s]" % " && ".join(c.display() for c in conds) if conds else "")))
                if verb in SEAL_DERIVATION_VERBS:
                    self.declarations.append({"verb": verb, "args": [collapse(a) for a in args],
                                              "where": u.where(cm.start()), "under": [c.display() for c in conds]})
        # free helper applied to the table: a presentation helper is read from KernelTemplates.h; anything else is
        # reported (its effect is not a primitive verdict, or not decidable from text)
        if self.table_var:
            for fm in re.finditer(r"\b(\w+)\s*(?:<[^<>()]*>)?\s*\(\s*" + re.escape(self.table_var) + r"\s*[,)]",
                                  code[i:e]):
                k = i + fm.start() - 1
                while k >= 0 and code[k].isspace():
                    k -= 1
                if k >= 0 and (code[k] == "." or (code[k] == ">" and k > 0 and code[k - 1] == "-")):
                    continue  # a member call, not a free helper (a `ns::` qualifier is fine)
                name = fm.group(1)
                if name in self.facts.presentation_helpers:
                    self.record_presentation(u, i + fm.start(), self.facts.presentation_helpers[name], conds,
                                             via_helper=name)
                elif name not in ("if", "for", "while"):
                    self.flags.append((u.where(i + fm.start()),
                                       "helper %s(%s, ...) applied to the table: effect not a primitive verdict "
                                       "or not decidable from text" % (name, self.table_var)))

    def record_presentation(self, u, off, method, conds, via_helper=None):
        if self.kind != "tensor":
            return
        ops, decl = self.facts.presentation[method]
        unknown = [c.display() for c in conds]
        for op in ops:
            self.events.append(Event("presentation", op, [method, decl, via_helper or ""], u.where(off), unknown,
                                     False, u.origin, False, "tensor"))

    # ---- recording an event --------------------------------------------------
    def eval_conds(self, conds, bind):
        """(keep, unknown condition texts, libm) for an operation-less declaration under `conds`."""
        unknown = []
        libm = False
        for c in conds:
            r = eval_condition(c.text, bind, self.arrays, self.libm, self.composite)
            if r is None:
                unknown.append(c.display())
                continue
            if c.negate:
                r = not r
            if not r:
                return False, unknown, libm
            if "exprMathFunction" in c.text:
                libm = True
        return True, unknown, libm

    def resolve_rows(self, arg, env):
        """`entry.op` for a loop variable `entry` over a table of rows -> [(enumerator, that row's {member: text})], or
        None when `arg` is not a member of such a variable or a row's member is not an operation of this table's enum."""
        m = _ROW_MEMBER.match(arg.strip())
        if m is None or m.group(1) not in env or env[m.group(1)][0] != "ROWS":
            return None
        pairs = []
        for row in self.row_arrays[env[m.group(1)][1]]:
            lit = _OP_LITERAL.match(row.get(m.group(2), ""))
            if lit is None or lit.group(1) != self.enum_name:
                return None
            pairs.append((lit.group(2), row))
        return pairs

    def resolve(self, arg, env):
        """arg text -> (list of enumerators, bound variable or None) or None."""
        a = arg.strip()
        m = _OP_LITERAL.match(a)
        if m:
            if m.group(1) != self.enum_name:
                return None
            return [m.group(2)], None
        m = _CAST.match(a)
        if m and m.group(1) == self.enum_name and env.get(m.group(2)) == _ORD:
            return list(self.universe), m.group(2)
        if re.fullmatch(r"\w+", a) and a in env:
            val = env[a]
            if val == _ALL:
                return list(self.universe), a
            if val[0] == "LIST":
                return list(val[1]), a
        return None

    def record(self, u, off, verb, args, env, conds, in_loop):
        where = u.where(off)
        if verb in LANE_LEVEL_FLAG_VERBS:
            keep, unknown, _libm = self.eval_conds(conds, {})
            if keep:
                self.events.append(Event(verb, "*", list(args), where, unknown, False, u.origin, in_loop, "lane"))
            return
        if not args:
            return
        if verb == "supplyType":
            tm = _TYPE_LITERAL.match(args[0].strip())
            if tm:
                self.supplied_types.append(tm.group(1))
            else:
                self.unresolved.append((where, "supplyType argument not a DataType literal: " + args[0]))
            return
        if verb in LANE_LEVEL_TENSOR_VERBS:
            keep, unknown, _libm = self.eval_conds(conds, {})
            if keep:
                self.events.append(Event(verb, "*", list(args), where, unknown, False, u.origin, in_loop, "lane"))
            return
        if verb == "covers":
            # only covers(REDUCE, ...) is read here (it is a lane-table fact legality() does not consult)
            cm = _OP_LITERAL.match(args[0].strip())
            if not (cm and cm.group(1) == "TensorOp" and cm.group(2) == "REDUCE"):
                return
        monoid_verb = verb in ("supplyMonoid", "coversMonoid") + MONOID_FOLD_VERBS
        rows, row_var = None, None
        if monoid_verb:
            mm = _MONOID_LITERAL.match(args[0].strip())
            if not mm:
                self.unresolved.append((where, "%s argument not a ReduceMonoid literal: %s" % (verb, args[0])))
                return
            cands, var = [mm.group(1)], None
            enum = "monoid"
        else:
            pairs = self.resolve_rows(args[0], env)
            if pairs is not None:
                # one declaration per row of the table the loop walks; its other arguments name the row's members
                cands, var = [op for op, _row in pairs], None
                rows, row_var = [row for _op, row in pairs], _ROW_MEMBER.match(args[0].strip()).group(1)
            else:
                res = self.resolve(args[0], env)
                if res is None:
                    why = "%s(%s, ...): operation argument not resolvable" % (verb, args[0])
                    self.unresolved.append((where, why))
                    self.unread.append((where, why))
                    return
                cands, var = res
            enum = self.kind
        for index, op in enumerate(cands):
            bind = {var: op} if var else {}
            unknown = []
            keep = True
            libm = False
            for c in conds:
                r = eval_condition(c.text, bind, self.arrays, self.libm, self.composite)
                if r is None:
                    unknown.append(c.display())
                    continue
                if c.negate:
                    r = not r
                if not r:
                    keep = False
                    break
                if "exprMathFunction" in c.text:
                    libm = True
            if not keep:
                continue
            ev_args = row_arguments(args, row_var, rows[index]) if rows is not None else list(args)
            self.events.append(Event(verb, op, ev_args, where, unknown, libm and var is not None, u.origin, in_loop, enum))


# ---------------------------------------------------------------------------
# region location + folding events into cells
# ---------------------------------------------------------------------------
_DECL = re.compile(r"\b(?:\w+::)*(Expr|Tensor)LaneTable\s*<[^;(){}]*>\s+(\w+)\s*;")


class Region(object):
    def __init__(self, src, lo, hi, decl_off, engine, engine_arg, var=None):
        self.src = src
        self.lo = lo
        self.hi = hi
        self.decl_off = decl_off
        self.engine = engine
        self.engine_arg = engine_arg
        self.var = var
        self.guard = src.guard_at(decl_off)
        self.where = src.where(decl_off)

    def guard_atoms(self):
        """Conjuncts of the enclosing #if conditions (a twin has strictly fewer)."""
        atoms = set()
        for cond in self.guard:
            depth = 0
            cur = []
            i = 0
            while i < len(cond):
                ch = cond[i]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                if depth == 0 and cond.startswith("&&", i):
                    atoms.add("".join(cur).strip())
                    cur = []
                    i += 2
                    continue
                cur.append(ch)
                i += 1
            atoms.add("".join(cur).strip())
        atoms.discard("")
        return atoms


def resolve_engine_arg(arg, consts):
    a = arg.strip()
    m = re.fullmatch(r"(?:\w+::)*(kEngine\w+)", a)
    if m:
        return consts.get(m.group(1))
    m = re.fullmatch(r'"([^"]*)"', a)
    if m:
        return m.group(1)
    return None


def find_regions(src, kind, consts):
    want = "Expr" if kind == "expr" else "Tensor"
    out = []
    for m in _DECL.finditer(src.code):
        if m.group(1) != want:
            continue
        var = m.group(2)
        s = re.compile(r"\b" + re.escape(var) + r"\s*\.\s*seal\s*\(").search(src.code, m.end())
        if not s:
            continue
        _end, args = parse_call(src.code, s.end() - 1)
        arg = args[0] if args else ""
        out.append(Region(src, m.end(), s.start(), m.start(), resolve_engine_arg(arg, consts), arg, var))
    return out


def scan_region(region, macros, facts, kind):
    sc = Scanner(macros, facts, kind, region.var)
    src = region.src
    u = Unit(src.code, src.rel, src.line, None, src, None)
    sc.scan(u, region.lo, region.hi, {}, [])
    return sc


def _event_cell(events, enumname, facts, op=None):
    """Fold the events of ONE op into a cell."""
    prims = [e for e in events if e.verb in ("map", "compose", "supply", "nativeWholeSlotRow", "reject", "emit",
                                              "expand")]
    declines = [e for e in events if e.verb == "supplyOnAdmissionDecline"]
    reqs = [e for e in events if e.verb == "require"]
    if not prims:
        return None
    main = prims[0]

    def verdict_of(e):
        if e.verb in ("map", "emit"):
            return LIBM if (e.verb == "map" and e.libm) else TRANSLATED
        if e.verb in ("compose", "expand"):
            return COMPOSED
        if e.verb in ("supply", "nativeWholeSlotRow"):
            return SUPPLIED
        return REJECTED

    def sig(e):
        return tuple(e.unknown)

    def via_of(e):
        if e.unknown:
            return "conditional: " + " && ".join(e.unknown)
        if e.libm:
            return "libm loop" + (" [%s]" % e.origin if e.origin else "")
        if e.verb == "nativeWholeSlotRow":
            return "nativeWholeSlotRow: top-level occurrence native, nested occurrence composed"
        if e.origin:
            return e.origin
        if e.in_loop:
            return "for-loop: lane.%s" % e.verb
        return "lane.%s" % e.verb

    verdict = verdict_of(main)
    if main.verb == "map" and any((not d.unknown) or sig(d) == sig(main) for d in declines):
        verdict = TRANSLATED_OR_SUPPLIED
    cell = {
        "verdict": verdict,
        "via": via_of(main),
        "statement": None,
        "admission": None,
        "line": main.where,
        "conditional": bool(main.unknown),
        "libm": bool(main.libm),
        "verb": main.verb,
        "conds": list(main.unknown),
        "requires": [a for r in reqs for a in [collapse(r.args[1])] if len(r.args) > 1],
        # the file:line of each require() event, parallel to `requires` (the capability's own statement: for the Vulkan
        # tensor table the REQUIRE(POSITIONS, INT64) entry of SD_VULKAN_TENSOR_TRANSLATIONS, not the EMIT entry of the cell)
        "requiresAt": [r.where for r in reqs if len(r.args) > 1],
        # and the run-time conditions each require() sits under ([] = registered unconditionally)
        "requiresWhen": [list(r.unknown) for r in reqs if len(r.args) > 1],
        "alternatives": [],
        "notes": [],
    }
    if main.verb in ("map", "emit") and len(main.args) >= 2:
        cell["statement"] = collapse(main.args[1])
        if len(main.args) >= 3 and collapse(main.args[2]) != "nullptr":
            cell["admission"] = collapse(main.args[2])
    if main.verb == "supply" and enumname == "tensor" and len(main.args) >= 2:
        cell["notes"].append("reason: " + collapse(main.args[1])[:160])
    if main.verb == "reject" and len(main.args) >= 2:
        cell["notes"].append("reason: " + collapse(main.args[1])[:160])
    seen = {(verdict_of(main), sig(main))}
    for e in prims[1:]:
        key = (verdict_of(e), sig(e))
        if sig(e) == sig(main) and not e.unknown:
            cell["notes"].append("registered more than once: %s at %s" % (e.verb, e.where))
            continue
        if key in seen:
            continue
        seen.add(key)
        cell["alternatives"].append({"verdict": verdict_of(e), "via": via_of(e), "line": e.where,
                                     "statement": collapse(e.args[1]) if e.verb == "map" and len(e.args) >= 2 else None,
                                     "conds": list(e.unknown)})
    if cell["alternatives"]:
        cell["conditional"] = True
    if declines:
        cell["notes"].append("supplyOnAdmissionDecline at " + ", ".join(d.where for d in declines))
    _resolve_conditional(cell, op, facts)
    return cell


def build_table(scanner, kind, facts):
    """Per-op cells for the whole universe from one scanned region."""
    universe = facts.expr if kind == "expr" else facts.tensor
    by_op = {}
    for e in scanner.events:
        if e.enum == kind:
            by_op.setdefault(e.op, []).append(e)
    table = {}
    unnamed = []
    for op in universe:
        evs = by_op.get(op, [])
        cell = _event_cell(evs, kind, facts, op) if evs else None
        central = kind == "expr" and op in facts.central
        if cell is not None:
            if central:
                cell["table_verdict"] = cell["verdict"]
                cell["table_line"] = cell["line"]
                cell["verdict"] = CENTRAL
                cell["line"] = facts.central[op]
                cell["via"] = "resolvedCentrally; the table also names it (%s at %s)" % (cell["via"],
                                                                                          cell["table_line"])
            table[op] = cell
            continue
        unnamed.append(op)
        pres = [e for e in evs if e.verb == "presentation"]
        if kind == "tensor" and pres:
            e = pres[0]
            method, decl, helper = e.args
            table[op] = {"verdict": COMPOSED,
                         "via": "presentation-bound: %s()%s classifies %s (%s); the lane realizes it through other "
                                "tokens" % (method, " via " + helper if helper else "", op, decl),
                         "statement": None, "admission": None, "line": e.where, "conditional": bool(e.unknown),
                         "libm": False, "requires": [], "alternatives": [], "notes": []}
            if e.unknown:
                table[op]["via"] = "conditional: " + " && ".join(e.unknown) + "; " + table[op]["via"]
        elif kind == "tensor" and op in facts.tensor_optional:
            table[op] = {"verdict": REJECTED,
                         "via": "optional token the lane assigns nothing for: seal() declares it rejected",
                         "statement": None, "admission": None, "line": facts.tensor_optional[op],
                         "conditional": False, "libm": False, "requires": [], "alternatives": [], "notes": []}
        elif central:
            table[op] = {"verdict": CENTRAL, "via": "resolvedCentrally(op)", "statement": None, "admission": None,
                         "line": facts.central[op], "conditional": False, "libm": False, "requires": [],
                         "alternatives": [], "notes": []}
        elif kind == "expr" and op in facts.composite:
            table[op] = {"verdict": DERIVED_BY_SEAL,
                         "via": "composite op the table leaves unassigned: seal() derives COMPOSE or SUPPLY from "
                                "the composition's reach",
                         "statement": None, "admission": None, "line": facts.composite[op], "conditional": False,
                         "libm": False, "requires": [], "alternatives": [], "notes": []}
        else:
            notes = []
            if kind == "expr" and op in facts.integral_only_composition:
                notes.append("has only an integral-walk composition (%s); seal() derives only for exprComposition "
                             "ops, so an unassigned op like this makes seal() throw" %
                             facts.integral_only_composition[op])
            table[op] = {"verdict": UNASSIGNED, "via": "not named, not libm, not central, not composite",
                         "statement": None, "admission": None, "line": None, "conditional": False, "libm": False,
                         "requires": [], "alternatives": [], "notes": notes}
    return table, unnamed


def build_monoids(scanner, facts):
    by = {}
    for e in scanner.events:
        # a fold-order declaration neither supplies nor covers its monoid (MONOID_FOLD_VERBS)
        if e.enum == "monoid" and e.verb not in MONOID_FOLD_VERBS:
            by.setdefault(e.op, []).append(e)
    out = {}
    for mon in facts.monoid:
        evs = by.get(mon)
        if not evs:
            continue
        e = evs[0]
        out[mon] = {"verdict": SUPPLIED if e.verb == "supplyMonoid" else "COVERED",
                    "via": ("conditional: " + " && ".join(e.unknown)) if e.unknown else "lane.%s" % e.verb,
                    "line": e.where, "reason": collapse(e.args[1])[:160] if len(e.args) > 1 else None}
    return out


# ---------------------------------------------------------------------------
# engine locators (WHERE tables live; never WHICH ops they hold)
# ---------------------------------------------------------------------------
LOCATORS = {
    "cpu_mlir": {
        "expr": ["cpu/CpuKernelExprLane.cpp"], "tensor": ["cpu/CpuKernelExprLane.cpp"],
        "macros": ["cpu/CpuKernelExprMetadata.h"],
        "xmacros": {"expr": "SD_CPU_EXPR_TRANSLATIONS", "tensor": "SD_CPU_TENSOR_TRANSLATIONS"},
    },
    "hexagon": {"reregister": ("hexagon/HexagonLaneTables.cpp", "cpu_mlir")},
    "triton": {"expr": ["gpu/TritonKernelExprLane.cpp"], "tensor": ["gpu/TritonKernelExprLane.cpp"]},
    # nvrtc / ptx: the lane's own expr table is the LIFT of the inner scalar table (liftExprLaneEntries called from
    # JitSimtLane::exprTable); the inner table (the file listed under "expr") is read first, then the lift is applied
    "nvrtc": {"expr": ["gpu/NvrtcKernelExprLane.h"], "tensor": [("gpu/JitSimtLane.h", "any")],
              "lift": {"file": "gpu/JitSimtLane.h", "rules": "kernelspec/SimtTokens.h"}},
    "ptx": {"expr": ["gpu/PtxKernelExprLane.h"], "tensor": [("gpu/JitSimtLane.h", "any")],
            "lift": {"file": "gpu/JitSimtLane.h", "rules": "kernelspec/SimtTokens.h"}},
    "vulkan": {
        "expr": ["vulkan/VulkanOpLowerings.cpp"], "tensor": ["vulkan/VulkanOpLowerings.cpp"],
        "macros": ["vulkan/VulkanLaneMetadata.h"],
        "xmacros": {"expr": "SD_VULKAN_EXPR_TRANSLATIONS", "tensor": "SD_VULKAN_TENSOR_TRANSLATIONS"},
    },
    "levelzero": {
        "expr": ["levelzero/LevelZeroOpLowerings.cpp"], "tensor": ["levelzero/LevelZeroOpLowerings.cpp"],
        "macros": ["vulkan/VulkanLaneMetadata.h"],
        "xmacros": {"expr": "SD_VULKAN_EXPR_TRANSLATIONS", "tensor": "SD_VULKAN_TENSOR_TRANSLATIONS"},
    },
    "stablehlo": {"expr": ["tpu/StableHloKernelExprEmitter.cpp"], "tensor": ["tpu/StableHloKernelExprEmitter.cpp"]},
    "mlx": {"expr": ["cpu/MlxKernelExprLane.cpp"], "tensor": ["cpu/MlxKernelExprLane.cpp"]},
    "openvino": {"expr": ["cpu/OpenVinoKernelExprLane.cpp"], "tensor": ["cpu/OpenVinoKernelExprLane.cpp"]},
    "onednn_graph": {"expr": ["cpu/OneDnnGraphKernelExprLane.cpp"], "tensor": ["cpu/OneDnnGraphKernelExprLane.cpp"]},
    "acl": {
        "expr": ["cpu/AclKernelExprLane.cpp", "kernelspec/impl/AclLaneMetadata.cpp"],
        "tensor": ["cpu/AclKernelExprLane.cpp", "kernelspec/impl/AclLaneMetadata.cpp"],
        "macros": ["kernelspec/AclLaneMetadata.h"],
        "xmacros": {"expr": "SD_ACL_EXPR_TRANSLATIONS"},
    },
    "nnapi": {
        "expr": ["cpu/NnapiKernelExprLane.cpp", "kernelspec/impl/NnapiLaneMetadata.cpp"],
        "tensor": ["cpu/NnapiKernelExprLane.cpp", "kernelspec/impl/NnapiLaneMetadata.cpp"],
        "macros": ["kernelspec/NnapiLaneMetadata.h"],
        "xmacros": {"expr": "SD_NNAPI_EXPR_TRANSLATIONS"},
    },
}


def _entry(e):
    return (e, None) if isinstance(e, str) else e


def _guard_text(guard):
    return " && ".join(guard)


def _kind_of(facts, engine):
    return facts.kinds.get(engine, "UNDECLARED")


def _empty_lane(facts, engine, status):
    cells = {op: {"verdict": NOT_READ, "via": "no locator", "statement": None, "admission": None, "line": None,
                  "conditional": False, "libm": False, "requires": [], "alternatives": [], "notes": []}
             for op in facts.expr}
    tcells = {op: dict(cells[next(iter(cells))]) for op in facts.tensor}
    return {"engine": engine, "kind": _kind_of(facts, engine), "status": status, "sources": [], "guard": "",
            "sdk_free_twin": False, "expr": cells, "tensor": tcells, "monoids": {}, "monoid_declarations": {},
            "supplied_types": [],
            "unassigned_expr": [], "notes": ["no table locator for engine '%s' in coverage_source.LOCATORS" % engine],
            "unresolved": [], "flags": []}


def read_lane(repo, engine):
    """Read one engine's lane tables from source text.

    Returns {"engine", "kind", "status" ("READ"|"NOT_READ"), "sources", "guard",
    "sdk_free_twin", "expr": {OP: cell}, "tensor": {OP: cell}, "monoids": {M: ...},
    "supplied_types", "unassigned_expr", "notes", "unresolved", "flags"} where a cell is
    {"verdict", "via", "statement", "admission", "line", "conditional", "libm",
     "requires", "alternatives", "notes"}.
    Raises LocatorError when a locator no longer matches its file.
    """
    facts = read_facts(repo)
    loc = LOCATORS.get(engine)
    if loc is None:
        return _empty_lane(facts, engine, NOT_READ)
    cache = _cache(repo)

    if "reregister" in loc:
        rel, base_engine = loc["reregister"]
        src = cache.get(rel)
        pat = re.compile(r"reRegisterLaneTablesAs\s*\(\s*(?:\w+::)*(kEngine\w+)\s*,\s*(?:\w+::)*(kEngine\w+)")
        found = None
        for m in pat.finditer(src.code):
            if facts.engine_consts.get(m.group(1)) == base_engine and facts.engine_consts.get(m.group(2)) == engine:
                found = m
        if found is None:
            raise LocatorError("%s: %s: no reRegisterLaneTablesAs(%s -> %s) call found" % (engine, src.rel,
                                                                                         base_engine, engine))
        lane = json.loads(json.dumps(read_lane(repo, base_engine)))
        lane["engine"] = engine
        lane["kind"] = _kind_of(facts, engine)
        lane["same_as"] = base_engine
        lane["sources"] = [src.rel] + lane["sources"]
        lane["guard"] = _guard_text(src.guard_at(found.start()))
        lane["sdk_free_twin"] = False
        lane["notes"] = ["same tables as %s: %s re-registers %s's sealed tables under %s" % (
            base_engine, src.where(found.start()), base_engine, engine)] + lane["notes"]
        return lane

    files = []
    for kind in ("expr", "tensor"):
        for e in loc.get(kind, []):
            rel = _entry(e)[0]
            if rel not in files:
                files.append(rel)
    macro_files = list(loc.get("macros", []))
    sources = {}
    for rel in files + macro_files:
        try:
            sources[rel] = cache.get(rel)
        except FileNotFoundError:
            raise LocatorError("%s: %s: file not found" % (engine, graph_path(rel)))
    macros = Macros(list(sources.values()))
    lane = {"engine": engine, "kind": _kind_of(facts, engine), "status": "READ",
            "sources": [sources[r].rel for r in files + macro_files], "guard": "", "sdk_free_twin": False,
            "expr": {}, "tensor": {}, "monoids": {}, "monoid_declarations": {}, "supplied_types": [],
            "unassigned_expr": [], "notes": [],
            "unresolved": [], "flags": []}

    primary = {}
    for kind in ("expr", "tensor"):
        regions = []
        for e in loc.get(kind, []):
            rel, mode = _entry(e)
            for r in find_regions(sources[rel], kind, facts.engine_consts):
                if mode == "any" or r.engine == engine:
                    regions.append(r)
        if not regions:
            raise LocatorError("%s: %s: no %sLaneTable declaration sealed for engine '%s' in %s" % (
                engine, ", ".join(sources[_entry(e)[0]].rel for e in loc.get(kind, [])), kind.capitalize(), engine,
                ", ".join(_entry(e)[0] for e in loc.get(kind, []))))
        scans = []
        for r in regions:
            sc = scan_region(r, macros, facts, kind)
            scans.append((r, sc))
        # the real table = deepest preprocessor guard (the SDK-free twin has a weaker guard)
        scans.sort(key=lambda rs: -len(rs[0].guard_atoms()))
        pr, psc = scans[0]
        xm = loc.get("xmacros", {}).get(kind)
        if xm:
            defined = [m for m in macros.defs.get(xm, []) if not m.undef]
            if not defined:
                raise LocatorError("%s: %s: X-macro %s is not defined in the listed files" % (
                    engine, ", ".join(sources[r].rel for r in macro_files), xm))
            if not any(sc_.macro_sites.get(xm) for _r, sc_ in scans):
                raise LocatorError("%s: %s: no expansion site of %s in the %s table" % (engine, pr.src.rel, xm, kind))
            lane["notes"].append("%s table expands X-macro %s (defined at %s) %d time(s) across its table region(s)" % (
                kind, xm, ", ".join("%s:%d" % (m.src.rel, m.line) for m in defined),
                sum(sc_.macro_sites.get(xm, 0) for _r, sc_ in scans)))
        table, unnamed = build_table(psc, kind, facts)
        if not psc.events:
            raise LocatorError("%s: %s: %s table region at line %d produced no events" % (
                engine, pr.src.rel, kind, pr.src.line(pr.decl_off)))
        if psc.unread:
            # a statement whose operations the reader cannot name has no verdicts here: reporting them as unassigned
            # would read as "the lane does not implement them" (openvino's table-driven map() loops did exactly that)
            raise LocatorError("%s: %s: the %s table declares operations through a form the reader cannot resolve, so "
                               "its verdicts cannot be read: %s" % (
                                   engine, pr.src.rel, kind, "; ".join("%s: %s" % w for w in psc.unread)))
        if kind == "expr" and loc.get("lift"):
            unnamed = apply_lift(cache, facts, lane, loc["lift"], table, unnamed, sources)
        if kind == "expr":
            resolve_seal_derivations(cache, facts, lane, table, psc, sources)
        lane[kind] = table
        primary[kind] = (pr, psc, unnamed)
        lane["notes"].append("%s table: %s (guard: %s)%s" % (kind, pr.where, _guard_text(pr.guard) or "none",
                                                           "; sealed with %s" % pr.engine_arg if pr.engine_arg else ""))
        # twins
        for tr, tsc in scans[1:]:
            weaker = tr.guard_atoms() < pr.guard_atoms()
            if weaker:
                lane["sdk_free_twin"] = True
            ttable, _u = build_table(tsc, kind, facts)
            if kind == "expr":
                # the twin's derived outcomes resolve by its own declarations, so the comparison below is like for like
                resolve_seal_derivations(cache, facts, {"notes": [], "unresolved": [], "lifted": lane.get("lifted")},
                                         ttable, tsc, sources)
            diffs = []
            for op in (facts.expr if kind == "expr" else facts.tensor):
                a, b = table[op]["verdict"], ttable[op]["verdict"]
                if a != b:
                    diffs.append("%s: %s vs twin %s" % (op, a, b))
            lane["notes"].append("%s twin table: %s (guard: %s)%s%s" % (
                kind, tr.where, _guard_text(tr.guard) or "none", " SDK-free" if weaker else "",
                "; verdicts differ from the real table: " + "; ".join(diffs) if diffs else "; verdicts equal the real table"))
        if kind == "expr":
            lane["guard"] = _guard_text(pr.guard)
            lane["supplied_types"] = sorted(set(psc.supplied_types))
            lane["unassigned_expr"] = unnamed
        lane["unresolved"] += ["%s: %s" % w for w in psc.unresolved]
        lane["flags"] += ["%s: %s" % w for w in psc.flags]
        if kind == "tensor":
            lane["monoid_declarations"] = build_monoids(psc, facts)
            lane["monoids"] = derive_monoids(repo, facts, lane, psc, pr, list(sources.values()))
            sig = declaration_signature(psc)
            for tr, tsc in scans[1:]:
                tsig = declaration_signature(tsc)
                lane["monoids"]["notes"].append(
                    "twin tensor table %s: REDUCE-related declarations %s the real table's" % (
                        tr.where, "equal" if tsig == sig else "DIFFER from (twin: %s; real: %s)" % (tsig, sig)))
    return lane


def read_all_lanes(repo):
    facts = read_facts(repo)
    lanes = {}
    for engine in facts.engines:
        lanes[engine] = read_lane(repo, engine)
    return lanes


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------
DELEGATION = "DELEGATION"


def _counts(table):
    c = {}
    for cell in table.values():
        c[cell["verdict"]] = c.get(cell["verdict"], 0) + 1
    return c


def _count_str(c):
    return " ".join("%s%d" % (VERDICT_LETTER[v].strip() or "-", c[v]) for v in VERDICT_ORDER if c.get(v))


def render(repo):
    facts = read_facts(repo)
    lanes = read_all_lanes(repo)
    return render_lanes(facts, lanes)


def render_lanes(facts, lanes):
    engines = list(lanes.keys())
    out = []
    w = out.append
    w("# Lane primitives, read from source text only")
    w("")
    w("Derived by `tools/agent-workflow/coverage_source.py` from the text of `libnd4j/include/graph/**`. "
      "No build, JVM, census or repository code was executed. A KernelSpec row lowers to primitives; a lane that "
      "implements every primitive of a row supports it; type lists are the only other input. "
      "This is the LANE half: what each engine does with each primitive.")
    w("")
    w("Universe: %d ExprOp, %d TensorOp, %d ReduceMonoid; %d engines (`kEngine*` in kernelspec/KernelExprEmitter.h)." % (
        len(facts.expr), len(facts.tensor), len(facts.monoid), len(engines)))
    w("")
    w("## Legend")
    w("")
    w("| letter | verdict | meaning |")
    w("|---|---|---|")
    legend = [
        (TRANSLATED, "map / MAP / ADMIT / DIRECT / emit / EMIT: the lane's own statement implements it"),
        (COMPOSED, "compose / COMPOSE / expand / EXPAND: a shared composition or template expansion"),
        (SUPPLIED, "supply / SUPPLY / supplyMonoid / nativeWholeSlotRow: handed back to native"),
        (TRANSLATED_OR_SUPPLIED, "a map that also has supplyOnAdmissionDecline: admission decides per call"),
        (LIBM, "registered by the lane's libm loop (every ExprOp with a non-null exprMathFunction); implements TRANSLATED"),
        (CENTRAL, "ExprLaneTable::resolvedCentrally(op): expanded or resolved before any lane walks it"),
        (DERIVED_BY_SEAL, "composite op the table leaves unassigned; seal() derives COMPOSE or SUPPLY from its reach "
                          "(not decidable from text)"),
        (CONDITIONAL, "registered under a condition the text cannot decide (mlx: the one fixed device); the branches "
                      "are listed in the cell and the answer is neither agreement nor disagreement in compare"),
        (UNDECIDABLE, "the text names the fact but cannot decide it; the blocking line is in the cell"),
        (REJECTED, "explicit reject"),
        (UNASSIGNED, "blank: not named, not libm, not central, not composite (seal() would throw: a finding)"),
        (NOT_READ, "engine has no locator in coverage_source.LOCATORS"),
    ]
    for v, text in legend:
        w("| `%s` | %s | %s |" % (VERDICT_LETTER[v] if VERDICT_LETTER[v].strip() else "(blank)", v, text))
    w("")
    w("A cell is `conditional` when its registration sits under a condition the text cannot decide "
      "(for example MLX's `mx::default_device().type == mx::Device::cpu`); those are listed at the end.")
    w("")

    # summary
    w("## Per-engine summary")
    w("")
    w("Counts use the matrix letters (`-` = unassigned). ExprOp universe = %d, TensorOp universe = %d." % (
        len(facts.expr), len(facts.tensor)))
    w("")
    w("| engine | kind | guard | SDK-free twin | EXPR counts | TENSOR counts | monoids declared | supplied types | "
      "unnamed by table | derived by seal | unassigned |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for eng in engines:
        L = lanes[eng]
        ec, tc = _counts(L["expr"]), _counts(L["tensor"])
        # the composite ops seal() derives: resolve_seal_derivations replaced their DERIVED_BY_SEAL verdicts (a lane read
        # without it still counts the verdict)
        derived = (L.get("seal_derivation") or {}).get("derived") or [
            op for op, c in L["expr"].items() if c["verdict"] == DERIVED_BY_SEAL]
        unas = [op for op, c in L["expr"].items() if c["verdict"] == UNASSIGNED]
        mons = ", ".join("%s=%s" % (m, d["verdict"]) for m, d in L.get("monoid_declarations", {}).items()) or "-"
        w("| %s | %s | %s | %s | %s | %s | %s | %s | %d | %d | %d |" % (
            eng, L["kind"], ("`%s`" % L["guard"]) if L["guard"] else "none",
            "yes" if L["sdk_free_twin"] else ("same as " + L["same_as"] if L.get("same_as") else "no"),
            _count_str(ec) or "-", _count_str(tc) or "-", mons, ", ".join(L["supplied_types"]) or "-",
            len(L["unassigned_expr"]), len(derived), len(unas)))
    w("")

    def matrix(title, universe, key):
        w("## " + title)
        w("")
        w("| " + " | ".join(["op"] + engines) + " |")
        w("|" + "|".join(["---"] + [":-:"] * len(engines)) + "|")
        for op in universe:
            cells = []
            for eng in engines:
                cell = lanes[eng][key].get(op)
                letter = VERDICT_LETTER[cell["verdict"]] if cell else "?"
                cells.append(letter if letter.strip() else " ")
            w("| `%s` | %s |" % (op, " | ".join(cells)))
        w("")

    matrix("ExprOp x engine (%d primitives)" % len(facts.expr), facts.expr, "expr")
    matrix("TensorOp x engine (%d primitives)" % len(facts.tensor), facts.tensor, "tensor")
    render_monoid_section(w, facts, lanes, engines)

    # delegation tables
    deleg = [e for e in engines if lanes[e]["kind"] == DELEGATION]
    w("## Primitive -> vendor statement (DELEGATION engines)")
    w("")
    w("The statement symbol and admission symbol the table text names for each TRANSLATED primitive: "
      "\"we translate this primitive to this vendor call\", gated by this admission predicate.")
    w("")
    for eng in deleg:
        L = lanes[eng]
        w("### %s (%s)" % (eng, L["kind"]))
        w("")
        for key, title in (("expr", "ExprOp"), ("tensor", "TensorOp")):
            rows = [(op, c) for op, c in L[key].items() if c["verdict"] in (TRANSLATED, TRANSLATED_OR_SUPPLIED, LIBM)]
            w("%s: %d translated primitive(s)" % (title, len(rows)))
            w("")
            w("| primitive | verdict | statement | admission | at |")
            w("|---|---|---|---|---|")
            for op, c in rows:
                w("| `%s` | %s | `%s` | %s | %s |" % (op, c["verdict"], c["statement"] or "-",
                                                     ("`%s`" % c["admission"]) if c["admission"] else "-",
                                                     c["line"] or "-"))
            w("")

    # not decidable
    w("## Not decidable from text")
    w("")
    w("### Engines not read")
    nr = [e for e in engines if lanes[e].get("status") == NOT_READ]
    w("")
    w("\n".join("- %s" % e for e in nr) if nr else "none: every engine named in kernelspec/KernelExprEmitter.h has a locator.")
    w("")
    w("### Composite ops seal() derives (the table leaves them unassigned; resolve_seal_derivations)")
    w("")
    w("On a table that declares neither `hostsNativeRegions()` nor `delegatingVendorOps()` a derived SUPPLY is unavailable "
      "and a derived REJECT throws in `seal()`, so the derived outcome is COMPOSE (the cell reads COMPOSED, citing the "
      "verified `KernelExprEmitter.h` statements).  Where the table may derive SUPPLY or a REJECT, the outcome depends on the "
      "composition's reach, which `laneReachOf` computes by running the composition: those cells are CONDITIONAL on "
      "`%s`." % SEAL_DERIVATION_ATOM)
    w("")
    w("| engine | hosting declaration | derived ops | derive COMPOSE | CONDITIONAL on %s |" % SEAL_DERIVATION_ATOM)
    w("|---|---|---|---|---|")
    for eng in engines:
        sd = lanes[eng].get("seal_derivation") or {}
        if sd.get("derived"):
            w("| %s | %s | %s | %s | %s |" % (eng, sd.get("hosting") or "-", ", ".join(sd["derived"]),
                                             ", ".join(sd["proved"]) or "-", ", ".join(sd["conditional"]) or "-"))
    w("")
    w("### DERIVED_BY_SEAL cells left unresolved (a lane read without resolve_seal_derivations)")
    w("")
    w("| engine | op | composition declared at |")
    w("|---|---|---|")
    for eng in engines:
        for op, c in lanes[eng]["expr"].items():
            if c["verdict"] == DERIVED_BY_SEAL:
                w("| %s | `%s` | %s |" % (eng, op, c["line"]))
    w("")
    w("### Conditional cells (registered under a condition the text cannot decide)")
    w("")
    w("| engine | kind | op | verdict | condition | at | alternatives |")
    w("|---|---|---|---|---|---|---|")
    for eng in engines:
        for key in ("expr", "tensor"):
            for op, c in lanes[eng][key].items():
                if c["conditional"]:
                    if c.get("branches"):
                        alts = "; ".join("when %s: %s at %s" % (b["when"], b["verdict"], b["line"] or "(no registration)")
                                         for b in c["branches"])
                    else:
                        alts = "; ".join("%s (%s) at %s" % (a["verdict"], a["via"], a["line"])
                                         for a in c["alternatives"]) or "-"
                    w("| %s | %s | `%s` | %s | %s | %s | %s |" % (eng, key, op, c["verdict"], c["via"], c["line"], alts))
    w("")
    w("### UNASSIGNED cells (findings: seal() would throw for an ExprOp the table never names)")
    w("")
    any_unassigned = False
    for eng in engines:
        for key in ("expr", "tensor"):
            ops = [op for op, c in lanes[eng][key].items() if c["verdict"] == UNASSIGNED]
            if ops:
                any_unassigned = True
                w("- %s %s: %s" % (eng, key, ", ".join(ops)))
    if not any_unassigned:
        w("none")
    w("")
    w("### Idioms the reader could not resolve")
    w("")
    any_unres = False
    for eng in engines:
        for item in lanes[eng].get("unresolved", []):
            any_unres = True
            w("- %s: %s" % (eng, item))
    if not any_unres:
        w("none")
    w("")
    w("### Lane declarations seen but not turned into verdicts")
    w("")
    for eng in engines:
        for item in lanes[eng].get("flags", []):
            w("- %s: %s" % (eng, item))
    w("")
    w("### Notes per engine")
    w("")
    for eng in engines:
        for item in lanes[eng].get("notes", []):
            w("- %s: %s" % (eng, item))
    w("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# compare against native PRIMITIVE_DECL lines
# ---------------------------------------------------------------------------
_DECL_LINE = re.compile(r"PRIMITIVE_DECL\s+(\S+)\s+(EXPR|TENSOR)\s+(\S+)\s+(\S+)")

TRANSLATED_CLASS = {TRANSLATED, LIBM, TRANSLATED_OR_SUPPLIED}
COMPOSED_CLASS = {COMPOSED, CENTRAL}


def _extract_decl_text(text):
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(text)
        found = []

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "primitiveDeclarationReport":
                        found.append(v if isinstance(v, str) else "\n".join(map(str, v)))
                    else:
                        walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(data)
        if not found:
            raise ValueError("census JSON has no 'primitiveDeclarationReport' field")
        return "\n".join(found)
    return text


def parse_decl_lines(text):
    out = {}
    for m in _DECL_LINE.finditer(_extract_decl_text(text)):
        engine, kind, name, verdict = m.groups()
        out.setdefault(engine, {}).setdefault(kind, {})[name] = verdict
    return out


def _agrees(text_cell, native):
    v = text_cell["verdict"]
    verdicts = [v] + [a["verdict"] for a in text_cell.get("alternatives", [])]
    for tv in verdicts:
        if tv in TRANSLATED_CLASS and native == "TRANSLATED":
            return True
        if tv == TRANSLATED_OR_SUPPLIED and native == "SUPPLIED":
            return True
        if tv in COMPOSED_CLASS and native == "COMPOSED":
            return True
        if tv == SUPPLIED and native == "SUPPLIED":
            return True
        if tv in (UNASSIGNED, REJECTED) and native == "NOT_TRANSLATED":
            return True
    return False


def compare_lanes(facts, lanes, decl):
    name_to_enum = {v: k for k, v in facts.expr_names.items()}
    lines = []
    w = lines.append
    w("# coverage_source compare: text verdicts vs native PRIMITIVE_DECL")
    w("")
    both = [e for e in lanes if e in decl]
    only_decl = [e for e in decl if e not in lanes]
    only_text = [e for e in lanes if e not in decl]
    w("engines in both: %s" % (", ".join(both) or "none"))
    if only_decl:
        w("engines only in the native report: %s" % ", ".join(only_decl))
    if only_text:
        w("engines only in the text reader: %s" % ", ".join(only_text))
    w("")
    total_agree = total_dis = total_derived = total_cond = total_undec = 0
    for eng in both:
        L = lanes[eng]
        if L.get("status") == NOT_READ:
            w("## %s: NOT_READ by the text reader; skipped" % eng)
            continue
        agree = dis = 0
        decl_dis = []
        derived = []
        cond = []
        undec = []
        missing = []
        for kind, key in (("EXPR", "expr"), ("TENSOR", "tensor")):
            for name, native in decl[eng].get(kind, {}).items():
                op = name_to_enum.get(name) if kind == "EXPR" else name
                if op is None or op not in L[key]:
                    missing.append((kind, name))
                    continue
                cell = L[key][op]
                if cell["verdict"] == DERIVED_BY_SEAL:
                    derived.append((kind, name, op, native))
                    continue
                if cell["verdict"] == CONDITIONAL:
                    cond.append((kind, name, op, native, cell))
                    continue
                if cell["verdict"] == UNDECIDABLE:
                    undec.append((kind, name, op, native, cell))
                    continue
                if _agrees(cell, native):
                    agree += 1
                else:
                    dis += 1
                    decl_dis.append((kind, name, op, cell["verdict"], native, cell["line"]))
        total_agree += agree
        total_dis += dis
        total_derived += len(derived)
        total_cond += len(cond)
        total_undec += len(derived) + len(undec)
        w("## %s" % eng)
        w("agree: %d   disagree: %d   conditional: %d   undecidable: %d (derived-by-seal %d, other %d)   "
          "unmapped primitive names: %d" % (agree, dis, len(cond), len(derived) + len(undec), len(derived), len(undec),
                                           len(missing)))
        if decl_dis:
            w("")
            w("| engine | primitive | text verdict | native verdict | text at |")
            w("|---|---|---|---|---|")
            for kind, name, op, tv, nv, at in decl_dis:
                w("| %s | %s %s | %s | %s | %s |" % (eng, kind, name, tv, nv, at))
        if derived:
            w("")
            w("derived by seal (text cannot decide):")
            for kind, name, op, nv in derived:
                w("- %s %s (%s): native says %s" % (kind, name, op, nv))
        if cond:
            w("")
            w("conditional (text answer depends on a condition; neither agreement nor disagreement):")
            for kind, name, op, nv, cell in cond:
                w("- %s %s (%s): native says %s; text: %s" % (kind, name, op, nv, cell["via"]))
        if undec:
            w("")
            w("undecidable (text names the fact but cannot decide it):")
            for kind, name, op, nv, cell in undec:
                w("- %s %s (%s): native says %s; text: %s at %s" % (kind, name, op, nv, cell["via"], cell["line"]))
        if missing:
            w("")
            w("native names with no text counterpart: " + ", ".join("%s %s" % m for m in missing))
        w("")
    w("TOTAL agree %d, disagree %d, conditional %d, undecidable %d (derived-by-seal %d, other undecidable %d)" % (
        total_agree, total_dis, total_cond, total_undec, total_derived, total_undec - total_derived))
    return "\n".join(lines)


def compare_decl(repo, decl_text):
    facts = read_facts(repo)
    lanes = read_all_lanes(repo)
    return compare_lanes(facts, lanes, parse_decl_lines(decl_text))


# ---------------------------------------------------------------------------
# conditional cells: a registration under a condition the text cannot decide
# ---------------------------------------------------------------------------
_CLASS_OF = {TRANSLATED: TRANSLATED, LIBM: TRANSLATED, TRANSLATED_OR_SUPPLIED: TRANSLATED}


def _verdict_class(v):
    return _CLASS_OF.get(v, v)


def _complement(display):
    if display.startswith("!(") and display.endswith(")"):
        return display[2:-1]
    return "!(%s)" % display


def _resolve_conditional(cell, op, facts):
    """Turn a cell whose registrations sit under an undecidable condition into a CONDITIONAL cell.

    The branches are the registrations under each condition; when a single condition has a registration under it
    and none under its complement, the complement branch is "nothing registered": for a composite op that is
    DERIVED_BY_SEAL (seal() derives it), otherwise UNASSIGNED.  Branches that all land in one verdict class (for
    example SIN: TRANSLATED under both device branches) keep that verdict; the cell is CONDITIONAL only when the
    classes differ, so a cell is never counted as agreement merely because one branch matches the observed device.
    """
    if not cell.get("conditional"):
        return
    branches = [{"when": " && ".join(cell["conds"]) or None, "verdict": cell["verdict"], "via": cell["via"],
                 "line": cell["line"]}]
    for a in cell["alternatives"]:
        branches.append({"when": " && ".join(a.get("conds", [])) or None, "verdict": a["verdict"], "via": a["via"],
                         "line": a["line"]})
    whens = [b["when"] for b in branches]
    if all(w_ is not None for w_ in whens):
        have = set(whens)
        for w_ in list(whens):
            if " && " in w_:
                continue
            comp = _complement(w_)
            if comp in have:
                continue
            have.add(comp)
            composite = op is not None and op in facts.composite
            branches.append({"when": comp,
                             "verdict": DERIVED_BY_SEAL if composite else UNASSIGNED,
                             "via": ("the table registers nothing for this op when %s: %s" % (
                                 comp, "seal() derives a composite op's outcome" if composite else
                                 "an op no table entry names")),
                             "line": None, "synthetic": True})
    cell["branches"] = branches
    classes = set(_verdict_class(b["verdict"]) for b in branches)
    if len(classes) <= 1:
        return
    positive = sorted(set(b["when"] for b in branches if b["when"] and not b["when"].startswith("!(")))
    cond = positive[0] if positive else (branches[0]["when"] or "?")
    cell["main_verdict"] = cell["verdict"]
    cell["verdict"] = CONDITIONAL
    cell["condition"] = cond
    cell["via"] = "conditional: " + cond + " -- " + "; ".join(
        "when %s: %s" % (b["when"], b["verdict"]) for b in branches)


# ---------------------------------------------------------------------------
# lifted lanes (nvrtc / ptx): the lane's expr table is the lift of the inner scalar table
# ---------------------------------------------------------------------------
def apply_lift(cache, facts, lane, spec, table, unnamed, sources):
    """Rewrite the inner table's expr cells into what the LIFTED table holds (JitSimtLane::exprTable).

    The lane calls liftExprLaneEntries(t, Text::exprs(), ..., laneRejection, ...) (kernelspec/SimtTokens.h).  Its
    per-op rule is read from SimtTokens.h and verified structurally; the call site's laneRejection is verified to be
    the constant-nullptr lambda (otherwise LocatorError: the reader would have to follow a per-op rejection).
      composite op (exprComposition(op) != nullptr): mapped iff the inner table maps it, else LEFT UNASSIGNED and
        seal() derives compose-or-reject from the reach -- so an inner compose() of a composite op is NOT what the
        lifted table holds (DERIVED_BY_SEAL);
      other op: inner map -> map, inner compose -> compose, inner supply / reject -> the lift throws.
    """
    jit = cache.get(spec["file"])
    rules = cache.get(spec["rules"])
    cm = re.search(r"\bliftExprLaneEntries\s*\(", jit.code)
    if not cm:
        raise LocatorError("%s: no liftExprLaneEntries(...) call found" % jit.rel)
    _end, args = parse_call(jit.code, cm.end() - 1)
    if len(args) != 6:
        raise LocatorError("%s: liftExprLaneEntries call has %d arguments, expected 6" % (jit.rel, len(args)))
    rej = re.sub(r"\s+", "", args[4])
    if not re.fullmatch(r"\[\]\((?:\w+::)*ExprOp\)->constchar\*\{returnnullptr;\}", rej):
        raise LocatorError("%s: liftExprLaneEntries laneRejection is no longer a constant-nullptr lambda (%s); the "
                           "reader would have to follow a per-op rejection" % (jit.rel, collapse(args[4])))
    call_where = jit.where(cm.start())
    body, base = read_function_body(rules, r"void\s+liftExprLaneEntries\s*\([^)]*\)")
    ls = _find_seq(rules, body, base, [
        "if (exprComposition(op) != nullptr) {",
        "if (laneRejection(op) == nullptr && inner.statement(op) != nullptr)",
        "table.map(op, statementFor(op), admission);",
        "continue;",
        "if (const char* why = laneRejection(op)) {",
        "inner.statement(op) != nullptr",
        "table.map(op, statementFor(op), admission);",
        "inner.composed(op)",
        "table.compose(op);",
        "inner.supplied(op)",
        "unimplemented(suppliedReason);",
        "inner.rejectionReason(op)",
        "inner.ablated()",
        "table.ablate(op, why);"], "liftExprLaneEntries")
    composite_rule = "%s:%d-%d" % (rules.rel, ls[0], ls[3])
    plain_rule = "%s:%d-%d" % (rules.rel, ls[4], ls[13])
    throw_line = "%s:%d" % (rules.rel, ls[10])
    mapped = (TRANSLATED, LIBM, TRANSLATED_OR_SUPPLIED)
    unnamed = list(unnamed)
    changed = []
    for op, cell in table.items():
        v = cell["verdict"]
        if v == CONDITIONAL:
            cell["notes"].append("conditional inner cell: the lift's per-op rule (%s / %s) was not applied" % (
                composite_rule, plain_rule))
            continue
        if op in facts.composite:
            if v in mapped:
                cell["notes"].append("lifted: the inner table maps this composite op, so the lift maps it (%s); the "
                                     "lift's own admission replaces the inner admission" % composite_rule)
                continue
            if v in (DERIVED_BY_SEAL, CENTRAL):
                continue
            cell["inner"] = {"verdict": v, "line": cell["line"], "via": cell["via"]}
            cell["verdict"] = DERIVED_BY_SEAL
            cell["via"] = ("lifted: the inner table has %s for this composite op at %s, but liftExprLaneEntries maps "
                           "only a composite op the inner table maps and leaves the rest unassigned (%s, called at "
                           "%s); the lifted table's own seal() derives compose or reject" % (
                               v, cell["line"], composite_rule, call_where))
            cell["line"] = facts.composite[op]
            cell["conditional"] = False
            cell["alternatives"] = []
            cell["libm"] = False
            changed.append(op)
            if op not in unnamed:
                unnamed.append(op)
            continue
        if v in (SUPPLIED, REJECTED):
            cell["inner"] = {"verdict": v, "line": cell["line"], "via": cell["via"]}
            cell["verdict"] = UNDECIDABLE
            cell["via"] = ("the lift throws for an inner %s of a non-composite op (%s), so the lifted lane cannot be "
                           "built from this inner table" % (v.lower(), plain_rule))
            cell["line"] = throw_line
            changed.append(op)
    hosts = re.search(r"hostsNativeRegions\s*\(", jit.code)
    # the lift rule's own body: liftExprLaneEntries applies the table's composite rule and could in principle declare
    # hosting itself, which would change what seal() derives for the ops it leaves unassigned (seal_hosting reads this)
    rule_hosts = any(re.search(r"\b%s\b" % v, body) for v in SEAL_DERIVATION_VERBS)
    lane["lifted"] = {"call": call_where, "composite_rule": composite_rule, "plain_rule": plain_rule,
                      "laneRejection": "constant nullptr lambda", "rewritten_ops": changed,
                      "declares_hostsNativeRegions": bool(hosts), "rule_declares_hosting": rule_hosts}
    lane["notes"].append(
        "expr table is LIFTED: %s calls liftExprLaneEntries over the inner table above (laneRejection = constant "
        "nullptr); composite ops the inner table does not map are left unassigned and derived by the lifted table's "
        "seal(); %d cell(s) rewritten: %s%s" % (
            call_where, len(changed), ", ".join(changed) or "none",
            "" if hosts else "; %s declares no hostsNativeRegions, so a derivation that is not COMPOSE would throw at "
                             "seal() (KernelExprEmitter.h seal(), 'does not implement')" % jit.rel))
    return unnamed


# ---------------------------------------------------------------------------
# seal(): the outcome of a composite op a lane table leaves entirely unassigned
#
# A composite op (exprComposition(op) != nullptr) that a lane's ExprLaneTable names with no map / compose / supply / reject
# call gets its outcome DERIVED by ExprLaneTable::seal() (KernelExprEmitter.h ensureCompositeOutcome).  The derivation is a
# fact of the sealed table, not a gap of the lane: COMPOSE when every op of the composition's reach is mapped, composed or
# resolved centrally; otherwise SUPPLY when the table declares hostsNativeRegions(); otherwise a REJECT, which seal() then
# turns into a throw ('does not implement') unless the table is an ablation probe or a vendor op list.  Reading such a cell
# as a missing op (the DERIVED_BY_SEAL verdict of build_table / apply_lift) makes the join count a lane that DOES run the
# op among the lanes that lack it.  resolve_seal_derivations replaces the verdict by the outcome the C++ rules force, citing the verified
# statements; where the outcome depends on the composition's reach (laneReachOf runs the composition over an ExprGraph, which
# source text cannot evaluate) the cell is CONDITIONAL on the named condition SEAL_DERIVATION, never a guess either way.
# ---------------------------------------------------------------------------
EMIT_REL = "kernelspec/KernelExprEmitter.h"
SEAL_DERIVATION_ATOM = "SEAL_DERIVATION"
# where a free helper applied to a table may be defined besides the lane's own files; a helper whose body is in none of them
# leaves the lane's hosting declaration undecided
HOSTING_HELPER_FILES = ("kernelspec/NodePolicyTemplates.h", "kernelspec/KernelLaneTables.h", "kernelspec/KernelTemplates.h",
                        "kernelspec/KernelExprEmitter.h", "kernelspec/SimtTokens.h")
NO_HOSTING = "NO_HOSTING"
HOSTS_NATIVE_REGIONS = "HOSTS_NATIVE_REGIONS"
VENDOR_OP_LIST = "VENDOR_OP_LIST"
HOSTING_UNDECIDABLE = "HOSTING_UNDECIDABLE"
_SEAL_RULES = {}


def read_seal_rules(cache):
    """The composite-outcome rules of ExprLaneTable::seal(), READ from KernelExprEmitter.h: each statement the reader relies
    on is located and verified in order inside ensureCompositeOutcome and seal(), with its absolute line (a statement that
    moves or changes raises LocatorError).  Returns {"lines": {rule: "file:line"}}:
      compose  `assign(op).composed = true` under `if (emittable)`;
      supply   `assign(op).supplied = true` under `else if (hostsNativeRegions_)`;
      reject   the derived `.rejection = derivedRejectReasons_` of the final `else`;
      throw    seal()'s 'does not implement' throw for a rejection that is no supply / compose, skipped only when the table is
               ablated or delegatingVendorOps()."""
    key = (cache.repo, EMIT_REL)
    if key in _SEAL_RULES:
        return _SEAL_RULES[key]
    emit = cache.get(EMIT_REL)
    eb, ebase = read_function_body(emit, r"void\s+ensureCompositeOutcome\s*\([^)]*\)")
    el = _find_seq(emit, eb, ebase, [
        "if (emittable) {",
        "assign(op).composed = true;",
        "else if (hostsNativeRegions_) {",
        "assign(op).supplied = true;",
        "entries_[static_cast<size_t>(ordinal)].rejection = derivedRejectReasons_"], "ensureCompositeOutcome")
    sb, sbase = read_function_body(emit, r"ExprLaneTable&\s+seal\s*\(\s*const\s+char\s*\*\s*laneName\s*\)")
    sl = _find_seq(emit, sb, sbase, [
        "ensureCompositeOutcome(static_cast<ExprOp>(op), visiting);",
        "ablated_ || delegatingVendorOps_ || entries_[op].rejection == nullptr || entries_[op].supplied || "
        "entries_[op].composed) continue;",
        "does not implement:",
        "THROW_EXCEPTION(message.c_str());"], "seal")
    where = lambda n: "%s:%d" % (emit.rel, n)  # noqa: E731
    rules = {"lines": {"compose": where(el[1]), "supply": where(el[3]), "reject": where(el[4]),
                       "derive": where(sl[0]), "throw": where(sl[1]) + "-" + str(sl[3])}}
    _SEAL_RULES[key] = rules
    return rules


_PROJECT_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"](graph/[^>"\n]+)[>"]', re.M)
# the most headers the include walk of _helper_definition_declares opens before it reports the definition as not found
HELPER_SEARCH_LIMIT = 96


def _helper_definition_declares(cache, sources, name):
    """True / False / None: whether the body of the function `name` mentions a SEAL_DERIVATION_VERBS declaration (None: its
    definition is in none of the lane's files, none of HOSTING_HELPER_FILES and none of the graph/ headers the lane's files
    include, nearest first -- the files the compiler reads to resolve the call)."""
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{")
    seen = []

    def visit(src):
        """None when `src` was visited before or holds no definition of `name`; else whether the body declares hosting."""
        if any(src is s for s in seen):
            return None
        seen.append(src)
        m = pat.search(src.code)
        if m is None:
            return None
        end = skip_balanced(src.code, m.end() - 1)
        body = src.code[m.end():end - 1]
        return any(re.search(r"\b%s\b" % v, body) for v in SEAL_DERIVATION_VERBS)

    for src in sources.values():
        found = visit(src)
        if found is not None:
            return found
    for rel in HOSTING_HELPER_FILES:
        try:
            found = visit(cache.get(rel))
        except FileNotFoundError:
            continue
        if found is not None:
            return found
    frontier = list(sources.values())
    while frontier and len(seen) < HELPER_SEARCH_LIMIT:
        reached = []
        for src in frontier:
            for m in _PROJECT_INCLUDE.finditer(src.c1):
                try:
                    inc = cache.get(m.group(1))
                except FileNotFoundError:
                    continue
                if any(inc is s for s in seen):
                    continue
                found = visit(inc)
                if found is not None:
                    return found
                reached.append(inc)
        frontier = reached
    return None


def seal_hosting(cache, lane, psc, sources):
    """(state, [where], why): what the lane's ExprLaneTable declares that decides which outcomes seal() may derive.
      NO_HOSTING           neither hostsNativeRegions(true) nor delegatingVendorOps() is declared in the table region, in a
                           free helper applied to the table, or in the lift rule of a lifted table: a derived SUPPLY is not
                           available and a derived REJECT throws, so every composite op the table leaves unassigned derives
                           COMPOSE;
      HOSTS_NATIVE_REGIONS the table declares hostsNativeRegions(true) (possibly under a condition): COMPOSE or SUPPLY;
      VENDOR_OP_LIST       the table is sealed with delegatingVendorOps(): COMPOSE or a legal REJECT;
      HOSTING_UNDECIDABLE  a declaration whose argument is a run-time value, or a helper whose body the reader cannot read."""
    def at(ds):
        return [d["where"] + ("  [under: %s]" % " && ".join(d["under"]) if d["under"] else "") for d in ds]

    decls = list(getattr(psc, "declarations", []))
    runtime = [d for d in decls if d["verb"] == "hostsNativeRegions" and d["args"] and d["args"][0] not in ("true", "false")]
    hosts = [d for d in decls if d["verb"] == "hostsNativeRegions" and (not d["args"] or d["args"][0] == "true")]
    vendor = [d for d in decls if d["verb"] == "delegatingVendorOps"]
    if runtime:
        return HOSTING_UNDECIDABLE, at(runtime), "hostsNativeRegions(%s) takes a run-time argument" % runtime[0]["args"][0]
    if hosts:
        return HOSTS_NATIVE_REGIONS, at(hosts), "the table declares hostsNativeRegions(true)"
    if vendor:
        return VENDOR_OP_LIST, at(vendor), "the table is sealed as a vendor op list (delegatingVendorOps())"
    for where, text in psc.flags:
        m = re.match(r"helper (\w+)\(", text)
        if not m:
            continue
        declares = _helper_definition_declares(cache, sources, m.group(1))
        if declares is None:
            return HOSTING_UNDECIDABLE, [where], ("the body of %s, applied to the table at %s, is in none of the lane's files, "
                                                  "the graph/ headers they include or %s" % (
                                                      m.group(1), where, ", ".join(HOSTING_HELPER_FILES)))
        if declares:
            return HOSTING_UNDECIDABLE, [where], ("%s, applied to the table at %s, declares hosting itself: the reader does "
                                                  "not follow the call's argument" % (m.group(1), where))
    lift = lane.get("lifted")
    if lift and (lift.get("declares_hostsNativeRegions") or lift.get("rule_declares_hosting")):
        return HOSTING_UNDECIDABLE, [lift["call"]], ("the lifted lane's file or the lift rule mentions a hosting declaration "
                                                     "the table scan did not see as a call")
    return NO_HOSTING, [], ("neither hostsNativeRegions(true) nor delegatingVendorOps() is declared in the table region, in a "
                            "helper applied to it, or in the lift rule")


def _derivation_outcomes(state, rules):
    """[(atoms, verdict, via)]: the outcomes seal() can derive for one composite op under `state` (seal_hosting), each valid
    when every atom of `atoms` holds (an atom is a condition text or its `!(...)` complement; [] is unconditional)."""
    ln = rules["lines"]
    undecided = _complement(SEAL_DERIVATION_ATOM)
    if state == NO_HOSTING:
        proof = ("the table declares neither hostsNativeRegions() nor delegatingVendorOps(), so ensureCompositeOutcome can "
                 "derive only COMPOSE (%s) or a REJECT (%s) and seal() throws 'does not implement' for a derived REJECT (%s)"
                 % (ln["compose"], ln["reject"], ln["throw"]))
        return [([], COMPOSED, "seal() derives COMPOSE: %s" % proof)]
    other = {HOSTS_NATIVE_REGIONS: "SUPPLY: the op becomes one more native-region node (%s)" % ln["supply"],
             VENDOR_OP_LIST: "a REJECT the vendor op list states (%s)" % ln["throw"],
             HOSTING_UNDECIDABLE: "SUPPLY or REJECT (the table's hosting declaration is undecided)"}[state]
    decided = ("which of COMPOSE (%s) and %s seal() derives depends on whether every op of the composition's reach (laneReachOf "
               "runs the composition over an ExprGraph) is mapped or composed on this lane, which source text cannot evaluate"
               % (ln["compose"], other))
    return [([SEAL_DERIVATION_ATOM], COMPOSED, "seal() derives COMPOSE: %s" % decided),
            ([undecided], DERIVED_BY_SEAL, "seal() derives %s; %s" % (other, decided))]


def resolve_seal_derivations(cache, facts, lane, table, psc, sources):
    """Replace every DERIVED_BY_SEAL verdict of `table` (plain cells and the branches of CONDITIONAL cells) by the outcome
    the verified seal() rules force for the lane's hosting declaration (see the section comment).  Records
    lane["seal_derivation"] = {hosting, hostingWhere, hostingWhy, derived, proved, conditional, rules} and one lane note."""
    derived = []
    for op, c in table.items():
        if c["verdict"] == DERIVED_BY_SEAL or (c["verdict"] == CONDITIONAL and any(
                b["verdict"] == DERIVED_BY_SEAL for b in c.get("branches") or [])):
            derived.append(op)
    info = {"hosting": None, "hostingWhere": [], "hostingWhy": "", "derived": list(derived), "proved": [],
            "conditional": []}
    lane["seal_derivation"] = info
    if not derived:
        return
    state, where, why = seal_hosting(cache, lane, psc, sources)
    info.update({"hosting": state, "hostingWhere": where, "hostingWhy": why})
    if state == HOSTING_UNDECIDABLE:
        lane["unresolved"].append("seal derivation: %s" % why)
    rules = read_seal_rules(cache)
    info["rules"] = dict(rules["lines"])
    for op in derived:
        cell = table[op]
        outcomes = _derivation_outcomes(state, rules)
        if cell["verdict"] == DERIVED_BY_SEAL:
            cell.setdefault("notes", []).append("derived outcome replaces DERIVED_BY_SEAL: %s" % cell["via"])
            if len(outcomes) == 1 and not outcomes[0][0]:
                cell["verdict"], cell["via"] = outcomes[0][1], outcomes[0][2]
                info["proved"].append(op)
            else:
                cell["branches"] = [{"when": " && ".join(a) or None, "verdict": v, "via": via, "line": cell["line"],
                                     "synthetic": True} for a, v, via in outcomes]
                cell["main_verdict"] = DERIVED_BY_SEAL
                cell["verdict"] = CONDITIONAL
                cell["condition"] = outcomes[0][0][0] if outcomes[0][0] else "always"
                cell["via"] = "conditional: %s -- %s" % (cell["condition"], "; ".join(
                    "when %s: %s" % (b["when"], b["verdict"]) for b in cell["branches"]))
                info["conditional"].append(op)
            continue
        expanded = []
        for b in cell["branches"]:
            if b["verdict"] != DERIVED_BY_SEAL:
                expanded.append(b)
                continue
            for atoms, v, via in outcomes:
                when = " && ".join([w for w in [b["when"]] if w] + list(atoms)) or None
                expanded.append({"when": when, "verdict": v, "via": via, "line": b.get("line"), "synthetic": True})
        cell["branches"] = expanded
        if len(set(_verdict_class(b["verdict"]) for b in expanded)) <= 1:
            cell["verdict"] = expanded[0]["verdict"]
            cell["via"] = expanded[0]["via"]
            cell.pop("main_verdict", None)
            cell.pop("condition", None)
            info["proved"].append(op)
        else:
            cell["via"] = "conditional: %s -- %s" % (cell.get("condition", "?"), "; ".join(
                "when %s: %s" % (b["when"], b["verdict"]) for b in expanded))
            info["conditional"].append(op)
    lane["notes"].append(
        "seal derivation (%s: %s): %d composite op(s) the table leaves unassigned: %d derive COMPOSE by the seal() rules "
        "(%s, %s), %d are CONDITIONAL on %s (%s)" % (
            state, why, len(derived), len(info["proved"]), rules["lines"]["compose"], rules["lines"]["throw"],
            len(info["conditional"]), SEAL_DERIVATION_ATOM, ", ".join(info["conditional"]) or "none"))


def declaration_signature(sc):
    """The REDUCE-related declarations of one scanned tensor region, comparable between a table and its twin."""
    sig = []
    for e in sc.events:
        if e.enum == "tensor" and e.op == "REDUCE" and e.verb in ("emit", "expand", "supply", "reject", "require",
                                                                   "covers"):
            sig.append("%s%s" % (e.verb, "".join(" [%s]" % c for c in e.unknown)))
        elif e.enum in ("monoid", "lane"):
            sig.append("%s(%s)%s" % (e.verb, e.op if e.enum == "monoid" else "", "".join(" [%s]" % c for c in e.unknown)))
    return sorted(sig)


# ---------------------------------------------------------------------------
# reduce-kind (monoid) legality: TensorLaneTable::legality(REDUCE, monoid, accumulator)
#
# The rules are READ from KernelTemplates.h / ReduceContract.cpp / ElementTypeTable.cpp / DataTypeUtils.h: each
# function the decision is made of is located, its statements are verified in order with their line numbers (a
# statement that moves or changes raises LocatorError), and the enum/switch/list data it uses (the ReduceMonoid
# enum, the dtype table, the float/unsigned/isR type sets, mantissa and storage widths, the coupled and compared
# monoid lists) is parsed from the same text.  Only the control flow between those verified statements is mirrored.
# ---------------------------------------------------------------------------
KT_REL = "kernelspec/KernelTemplates.h"
# The lane tables (TensorOp, TensorLaneTable, LaneTableTraits, KernelLane, LaneChunkedFold, LaneFoldOrder) live in
# KernelLaneTables.h, which KernelTemplates.h includes; the admission templates stay in KernelTemplates.h.  A reader looks a
# definition up in both (kt_source) and requires exactly one to hold it, so a definition moving between them is followed
# and one defined twice is an error.  A tree from before the split holds only KernelTemplates.h.
KLT_REL = "kernelspec/KernelLaneTables.h"
KT_RELS = (KLT_REL, KT_REL)


def kt_source(get, pattern, what, flags=0):
    """The SourceFile, of KT_RELS, whose code matches `pattern`; `get` loads a graph-relative path (SourceCache.get or
    an index's source()).  A header that does not exist is skipped; none or two matching is a LocatorError naming `what`."""
    hits = []
    for rel in KT_RELS:
        try:
            src = get(rel)
        except FileNotFoundError:
            continue
        if re.search(pattern, src.code, flags):
            hits.append(src)
    if len(hits) != 1:
        raise LocatorError("%s is defined in %d of %s (exactly one expected)" % (what, len(hits), ", ".join(KT_RELS)))
    return hits[0]
IWH_REL = "kernelspec/IndexedWriteStageHooks.h"
IWH_CPP_REL = "kernelspec/impl/IndexedWriteStageHooks.cpp"
RC_H_REL = "kernelspec/ReduceContract.h"
RC_CPP_REL = "kernelspec/impl/ReduceContract.cpp"
ETT_CPP_REL = "kernelspec/impl/ElementTypeTable.cpp"
DP_CPP_REL = "kernelspec/impl/DeviceProfile.cpp"
DTU_REPO_REL = "libnd4j/include/array/DataTypeUtils.h"
UNKNOWN_ACC = "UNKNOWN"
# The key of the accumulator-free question legality(REDUCE, monoid) in a lane's monoid verdicts (evaluate_monoid_alone);
# coverage_join.ANY_ACCUMULATOR reads it.  It is not an accumulator dtype, so it stays out of `accumulators` and the summary.
ANY_ACC = "ANY"


def _flex(snippet):
    toks = re.findall(r"\w+|[^\w\s]", snippet)
    return r"\s*".join((r"\b" + re.escape(t) + r"\b") if re.fullmatch(r"\w+", t) else re.escape(t) for t in toks)


def _find_seq(src, body, base, snippets, what):
    """Locate each snippet in order inside body; the absolute line of each; LocatorError when absent / out of order."""
    pos = 0
    lines = []
    for sn in snippets:
        m = re.compile(_flex(sn)).search(body, pos)
        if not m:
            raise LocatorError("%s: %s no longer contains (in this order): %s" % (src.rel, what, sn))
        lines.append(src.line(base + m.start()))
        pos = m.end()
    return lines


def _load_repo_file(cache, rel):
    if rel not in cache.files:
        try:
            cache.files[rel] = SourceFile.load(cache.repo, rel)
        except FileNotFoundError:
            raise LocatorError("%s: file not found" % rel)
    return cache.files[rel]


def _read_case_table(src, body, base, label_re):
    """{label: (return expression, absolute line)} for a switch body; stacked labels share the next return."""
    res = {}
    labels = []
    tok = re.compile(label_re + r"|default\s*:|\breturn\b")
    pos = 0
    while True:
        t = tok.search(body, pos)
        if not t:
            break
        if t.groupdict().get("lab"):
            labels.append((t.group("lab"), src.line(base + t.start())))
            pos = t.end()
        elif t.group(0).startswith("default"):
            labels.append(("default", src.line(base + t.start())))
            pos = t.end()
        else:
            semi = find_statement_end(body, t.end(), len(body))
            expr = body[t.end():semi - 1].strip()
            for lab, ln in labels:
                res[lab] = (expr, ln)
            labels = []
            pos = semi
    return res


def _switch_of(body, var):
    sw = re.search(r"switch\s*\(\s*" + var + r"\s*\)\s*\{", body)
    if not sw:
        return None, 0
    end = skip_balanced(body, sw.end() - 1)
    return body[sw.end():end - 1], sw.end()


class ReduceRules(object):
    """Everything the reduce-kind legality decision reads, with provenance."""

    def __init__(self):
        self.types = []            # DataType names that have an element kind, in kRows order
        self.cls = {}              # type -> FLOAT | SIGNED | UNSIGNED | BOOL
        self.isr = set()           # DataTypeUtils::isR
        self.mantissa = {}
        self.storage = {}
        self.assoc = {}            # monoid -> ("false" | "isR" | "other", expression)
        self.coupled = []          # monoids monoidTypeRejection declines without per-monoid coverage
        self.compare_monoids = []  # monoids the float-comparison rule applies to
        self.accumulates = []      # monoids foldCarrierInexactness folds as an accumulation (count-dependent)
        self.lines = {}            # rule name -> "file:line"
        self.semantics_fields = []
        self.lib_groups = {}       # monoid -> [(kind, condition, return text)] of reduceMonoidLegality
        self.lib_known_check = False
        self.flush_text = ""


_RULES_CACHE = {}


def read_reduce_rules(repo):
    key = os.path.abspath(repo)
    if key in _RULES_CACHE:
        return _RULES_CACHE[key]
    cache = _cache(repo)
    facts = read_facts(repo)
    R = ReduceRules()
    # every rule below is a TensorLaneTable member
    kt = kt_source(cache.get, r"\bclass\s+TensorLaneTable\s*\{", "class TensorLaneTable")

    def at(src, line):
        return "%s:%d" % (src.rel, line)

    # ---- legality(TensorOp): SUPPLY, REJECT, UNASSIGNED, device requirements, structural expansion ----
    body, base = read_function_body(kt, r"RouteVerdict\s+legality\s*\(\s*TensorOp\s+op\s*\)\s*const")
    ls = _find_seq(kt, body, base, [
        "entry.mode == TensorTokenMode::SUPPLY) return supplyReason(op)",
        "entry.mode == TensorTokenMode::REJECT)",
        "entry.mode == TensorTokenMode::UNASSIGNED)",
        "entry.requirements != 0",
        "entry.mode == TensorTokenMode::EXPAND && tensorOpExpandsStructurally(op)"], "legality(TensorOp)")
    R.lines["op.supply"], R.lines["op.reject"], R.lines["op.unassigned"], R.lines["op.requirements"] = (
        at(kt, ls[0]), at(kt, ls[1]), at(kt, ls[2]), at(kt, ls[3]))

    # ---- legality(TensorOp, ReduceMonoid): supplyMonoid ----
    body, base = read_function_body(kt, r"RouteVerdict\s+legality\s*\(\s*TensorOp\s+op\s*,\s*ReduceMonoid\s+monoid\s*\)\s*const")
    ls = _find_seq(kt, body, base, [
        "RouteVerdict illegal = legality(op)",
        "op == TensorOp::REDUCE && suppliesMonoid(monoid)",
        "illegal = supplyReason(monoid)"], "legality(TensorOp, ReduceMonoid)")
    R.lines["supplyMonoid"] = at(kt, ls[1])

    # ---- legality(TensorOp, ReduceMonoid, DataType): association, per-monoid coverage/semantics, device compare ----
    # The trailing `bool nanFirst = false` (ADR-0182, ReducePass::nanFirst) and `bool mapDropsNaN = false`
    # (reduceMapDropsNaN of the pass's map) are optional in the match; the census evaluates the default call
    # (nanFirst == false, mapDropsNaN == false) -- library_legality's nan_first / map_drops_nan.
    body, base = read_function_body(
        kt, r"RouteVerdict\s+legality\s*\(\s*TensorOp\s+op\s*,\s*ReduceMonoid\s+monoid\s*,\s*DataType\s+accumulator\s*"
            r"(?:,\s*bool\s+nanFirst\s*(?:=\s*false\s*)?)?(?:,\s*bool\s+mapDropsNaN\s*(?:=\s*false\s*)?)?\)\s*const")
    # ADR-0180: no fold is supplied for its order any more. A library-order floating SUM / PROD declines inside
    # monoidTypeRejection (reduceMonoidLegality, permission off) or, permitted, is admitted tagged REASSOCIATED (the
    # last clause, R.lines["association"]).
    ls = _find_seq(kt, body, base, [
        "RouteVerdict illegal = legality(op, monoid)",
        "illegal = monoidTypeRejection(monoid, accumulator, nanFirst, mapDropsNaN)",
        "comparesFloats = accumulator == DataType::UNKNOWN || elementTypeInfo(accumulator).isFloat()",
        "mode(TensorOp::REDUCE) == TensorTokenMode::EMIT",
        "comparesFloats && !foldComparesOnBits_ && activeDeviceComparisonsFlush()",
        "librarySemantics_ && !semantics_.nativeFoldOrder && reduceMonoidAssociationSensitive(monoid, accumulator)",
        "return RouteVerdict::admitReassociated()"], "legality(TensorOp, ReduceMonoid, DataType)")
    R.lines["association"], R.lines["monoidTypeRejection.call"], R.lines["flush"] = (
        at(kt, ls[5]), at(kt, ls[1]), at(kt, ls[3]))
    # the `!foldComparesOnBits_` operand is the table's comparesFloatFoldsOnBits() declaration (a lane whose fold decides its
    # float comparisons on bit patterns is not declined for the device's comparison flush)
    R.lines["foldComparesOnBits"] = at(kt, ls[4])
    cm = re.search(r"mode\s*\(\s*TensorOp::REDUCE\s*\)\s*==\s*TensorTokenMode::EMIT\s*&&\s*\((.*?)\)\s*&&\s*comparesFloats",
                   body, re.S)
    if not cm:
        raise LocatorError("%s: the float-comparison rule's monoid list is no longer a parenthesised ||-list" % kt.rel)
    R.compare_monoids = re.findall(r"ReduceMonoid::(\w+)", cm.group(1))

    # ---- monoidTypeRejection: unbound accumulator, coupled state, per-monoid coverage, library semantics ----
    body, base = read_function_body(kt, r"std::string\s+monoidTypeRejection\s*\(\s*ReduceMonoid\s+monoid\s*,\s*DataType\s+accumulator\s*"
                                        r"(?:,\s*bool\s+nanFirst\s*(?:=\s*false\s*)?)?"
                                        r"(?:,\s*bool\s+mapDropsNaN\s*(?:=\s*false\s*)?)?\)\s*const")
    ls = _find_seq(kt, body, base, [
        'mode(TensorOp::REDUCE) != TensorTokenMode::EMIT) return ""',
        "!types.empty() || librarySemantics_",
        "accumulator == DataType::UNKNOWN) return which",
        "types.empty() && (monoid == ",
        "!types.empty() && std::find(types.begin(), types.end(), accumulator) == types.end()",
        "if (librarySemantics_) {",
        "reduceMonoidLegality(monoid, accumulator, semantics_, nanFirst, mapDropsNaN)"], "monoidTypeRejection")
    R.lines["mtr.emit_only"], R.lines["mtr.unbound"], R.lines["mtr.coupled"], R.lines["mtr.covers"], R.lines["mtr.semantics"] = (
        at(kt, ls[0]), at(kt, ls[2]), at(kt, ls[3]), at(kt, ls[4]), at(kt, ls[6]))
    cm = re.search(r"types\s*\.\s*empty\s*\(\s*\)\s*&&\s*\(([^()]*)\)", body)
    if not cm:
        raise LocatorError("%s: monoidTypeRejection's coupled-monoid list is no longer a parenthesised ||-list" % kt.rel)
    R.coupled = re.findall(r"ReduceMonoid::(\w+)", cm.group(1))

    # ---- foldCarrierRejection / foldCarrierInexactness ----
    body, base = read_function_body(kt, r"RouteVerdict\s+foldCarrierRejection\s*\([^)]*\)\s*const")
    # ADR-0180: an inexact carrier always declines; there is no precision supply.
    ls = _find_seq(kt, body, base, [
        "return foldCarrierInexactness(monoid, accumulator, count, element)"], "foldCarrierRejection")
    R.lines["foldCarrierRejection"] = at(kt, ls[0])
    body, base = read_function_body(kt, r"std::string\s+foldCarrierInexactness\s*\([^)]*\)\s*const")
    ls = _find_seq(kt, body, base, [
        'foldCarrier_ == DataType::UNKNOWN || mode(TensorOp::REDUCE) != TensorTokenMode::EMIT) return ""',
        'if (foldsInAccumulator_[static_cast<int>(monoid)]) return ""',
        'if (!info.isInteger()) return ""',
        "held.isInteger() && held.elementClass == info.elementClass && held.valueBits <= info.valueBits ? held : info",
        "exactBits = carrier.mantissaBits + 1",
        "magnitude = range.elementClass == ElementClass::SIGNED_INTEGER ? std::ldexp(1.0L, range.valueBits - 1) : "
        "std::ldexp(1.0L, range.valueBits) - 1.0L",
        "accumulates = monoid == ReduceMonoid::SUM || monoid == ReduceMonoid::PROD",
        "if (accumulates && count < 0)",
        "long double reach = magnitude",
        "if (monoid == ReduceMonoid::SUM)",
        "reach = magnitude * static_cast<long double>(count)",
        "else if (monoid == ReduceMonoid::PROD)",
        "reach = 1.0L",
        "reach *= magnitude",
        'if (reach <= exact) return ""'], "foldCarrierInexactness")
    R.lines["foldCarrierInexactness"] = at(kt, ls[0])
    R.lines["foldsInAccumulator"] = at(kt, ls[1])
    R.lines["foldCarrier.count_unknown"] = at(kt, ls[7])
    am = re.search(r"accumulates\s*=\s*([^;]*);", body)
    R.accumulates = re.findall(r"ReduceMonoid::(\w+)", am.group(1)) if am else []
    if sorted(R.accumulates) != ["PROD", "SUM"]:
        raise LocatorError("%s: foldCarrierInexactness accumulates over %s, the reader mirrors only SUM and PROD" % (
            kt.rel, R.accumulates))

    # ---- reduceMonoidAssociationSensitive ----
    rc = cache.get(RC_CPP_REL)
    body, base = read_function_body(rc, r"bool\s+reduceMonoidAssociationSensitive\s*\(\s*ReduceMonoid\s+monoid\s*,\s*DataType\s+accumulatorType\s*\)")
    sbody, soff = _switch_of(body, "monoid")
    if sbody is None:
        raise LocatorError("%s: reduceMonoidAssociationSensitive no longer switches on the monoid" % rc.rel)
    table = _read_case_table(rc, sbody, base + soff, r"case\s+(?:\w+::)*ReduceMonoid::(?P<lab>\w+)\s*:")
    for mon, (expr, ln) in table.items():
        e = collapse(expr)
        if e == "false":
            R.assoc[mon] = ("false", at(rc, ln))
        elif re.fullmatch(r"(?:\w+::)*DataTypeUtils::isR\s*\(\s*accumulatorType\s*\)", e):
            R.assoc[mon] = ("isR", at(rc, ln))
        else:
            R.assoc[mon] = ("other: " + e, at(rc, ln))

    # ---- the dtype universe: kRows, the class rule, valueBits ----
    ett = cache.get(ETT_CPP_REL)
    km = re.search(r"kRows\s*\[\s*kElementKindCount\s*\]\s*=\s*\{", ett.code)
    if not km:
        raise LocatorError("%s: kRows table not found" % ett.rel)
    kend = skip_balanced(ett.code, km.end() - 1)
    rows = re.findall(r"\{\s*DataType::(\w+)\s*,\s*K::(\w+)\s*,", ett.code[km.end():kend])
    R.types = [t for t, k in rows if k != "NONE"]
    R.lines["dtypes"] = at(ett, ett.line(km.start()))
    body, base = read_function_body(ett, r"constexpr\s+ElementClass\s+elementClassOf\s*\(\s*DataType\s+type\s*\)")
    _find_seq(ett, body, base, ["type == DataType::BOOL) return ElementClass::BOOLEAN",
                                "DataTypeUtils::isFloatType(type)) return ElementClass::FLOAT",
                                "DataTypeUtils::isUnsignedIntType(type) ? ElementClass::UNSIGNED_INTEGER : "
                                "ElementClass::SIGNED_INTEGER"], "elementClassOf")
    body, base = read_function_body(ett, r"constexpr\s+uint8_t\s+valueBitsOf\s*\(\s*DataType\s+type\s*\)")
    _find_seq(ett, body, base, ["type == DataType::BOOL ? 1 : storageBitsOf(type)"], "valueBitsOf")
    body, base = read_function_body(ett, r"constexpr\s+uint8_t\s+storageBitsOf\s*\(\s*DataType\s+type\s*\)")
    _find_seq(ett, body, base, ["DataTypeUtils::storageBits(type)"], "storageBitsOf")

    dtu = _load_repo_file(cache, DTU_REPO_REL)

    def type_set(func):
        b, bb = read_function_body(dtu, r"constexpr\s+bool\s+DataTypeUtils::" + func + r"\s*\(\s*DataType\s+dataType\s*\)")
        sb, so = _switch_of(b, "dataType")
        if sb is None:
            raise LocatorError("%s: %s no longer switches on the type" % (dtu.rel, func))
        tab = _read_case_table(dtu, sb, bb + so, r"case\s+(?P<lab>\w+)\s*:")
        return set(k for k, (e, _l) in tab.items() if k != "default" and collapse(e) == "true")

    floats = type_set("isFloatType")
    unsigned = type_set("isUnsignedIntType")

    def type_ints(func):
        b, bb = read_function_body(dtu, r"constexpr\s+int\s+DataTypeUtils::" + func + r"\s*\(\s*DataType\s+dataType\s*\)")
        sb, so = _switch_of(b, "dataType")
        tab = _read_case_table(dtu, sb, bb + so, r"case\s+(?P<lab>\w+)\s*:")
        return dict((k, int(collapse(e))) for k, (e, _l) in tab.items() if k != "default" and re.fullmatch(r"\d+", collapse(e)))

    R.mantissa = type_ints("mantissaBits")
    R.storage = type_ints("storageBits")
    for t in R.types:
        R.cls[t] = "BOOL" if t == "BOOL" else "FLOAT" if t in floats else "UNSIGNED" if t in unsigned else "SIGNED"
    b, bb = read_function_body(dtu, r"(?:SD_INLINE\s+)?bool\s+DataTypeUtils::isR\s*\(\s*DataType\s+dataType\s*\)")
    R.isr = set(re.findall(r"dataType\s*==\s*(\w+)", b))
    R.lines["isR"] = at(dtu, dtu.line(bb))

    # ---- activeDeviceComparisonsFlush ----
    dp = cache.get(DP_CPP_REL)
    body, base = read_function_body(dp, r"bool\s+activeDeviceComparisonsFlush\s*\(\s*\)")
    R.flush_text = collapse(body)
    R.lines["activeDeviceComparisonsFlush"] = at(dp, dp.line(base))

    # ---- LibraryReduceSemantics and reduceMonoidLegality (declared per lane through monoidSemantics) ----
    rh = cache.get(RC_H_REL)
    sm = re.search(r"struct\s+LibraryReduceSemantics\s*\{", rh.code)
    if not sm:
        raise LocatorError("%s: struct LibraryReduceSemantics not found" % rh.rel)
    send = skip_balanced(rh.code, sm.end() - 1)
    R.semantics_fields = re.findall(r"(\w+)\s+(\w+)\s*=\s*([^;]+);", rh.code[sm.end():send - 1])
    body, base = read_function_body(
        rc, r"std::string\s+reduceMonoidLegality\s*\(\s*ReduceMonoid\s+m\s*,\s*DataType\s+accumulatorType\s*,\s*"
            r"const\s+LibraryReduceSemantics\s*&\s*semantics\s*(?:,\s*bool\s+nanFirst\s*)?(?:,\s*bool\s+mapDropsNaN\s*)?\)")
    R.lines["reduceMonoidLegality"] = at(rc, rc.line(base))
    R.lib_known_check = bool(re.search(r"if\s*\(\s*!\s*info\.known\(\)\s*\)\s*return", body))
    sbody, soff = _switch_of(body, "m")
    if sbody is None:
        raise LocatorError("%s: reduceMonoidLegality no longer switches on the monoid" % rc.rel)
    groups = []
    labels = []
    stmts = []
    closed = True
    tok = re.compile(r"case\s+(?:\w+::)*ReduceMonoid::(?P<lab>\w+)\s*:|\bif\s*\(|\breturn\b")
    pos = 0
    while True:
        t = tok.search(sbody, pos)
        if not t:
            break
        if t.groupdict().get("lab"):
            if closed and labels:
                groups.append((labels, stmts))
                labels, stmts = [], []
            closed = False
            labels.append(t.group("lab"))
            pos = t.end()
        elif t.group(0).startswith("if"):
            cend = skip_balanced(sbody, t.end() - 1)
            cond = sbody[t.end():cend - 1]
            semi = find_statement_end(sbody, cend, len(sbody))
            ret = re.sub(r"^\s*\{?\s*return\b", "", sbody[cend:semi]).rstrip("; \n}").strip()
            stmts.append(("if", collapse(cond), collapse(ret)))
            pos = semi
        else:
            semi = find_statement_end(sbody, t.end(), len(sbody))
            stmts.append(("return", None, collapse(sbody[t.end():semi - 1])))
            closed = True
            pos = semi
    if labels:
        groups.append((labels, stmts))
    for labs, st in groups:
        for lab in labs:
            R.lib_groups[lab] = st
    _RULES_CACHE[key] = R
    return R


def _is_float(R, a):
    return R.cls.get(a) == "FLOAT"


def _is_int(R, a):
    return R.cls.get(a) in ("SIGNED", "UNSIGNED")


def eval_sem_cond(cond, a_cls, sem, nan_first=False):
    """Evaluate one reduceMonoidLegality condition over the accumulator class and a LibraryReduceSemantics value.

    `nan_first` is the pass's ADR-0182 NaN rule (reduceMonoidLegality's `nanFirst`, default false -- the value every
    default-argument caller, and so the census, asks with).

    A field holding a MeasuredFact has no source value: each `semantics.field` atom (with its `== / != Enumerator` comparison)
    becomes a free boolean, and the condition is decided only when every assignment of those atoms gives the same answer.
    Returns None when it does not -- the answer hangs on the run-time measurement."""
    t = cond
    atoms = {}
    for field, value in sem.items():
        if isinstance(value, MeasuredFact):
            t = re.sub(r"semantics\s*\.\s*%s\b(?:\s*(?:==|!=)\s*(?:\w+::)*\w+::\w+)?" % re.escape(field),
                       lambda m: atoms.setdefault(collapse(m.group(0)), "__m%d" % len(atoms)), t)
    t = re.sub(r"\bnanFirst\b", str(bool(nan_first)), t)
    # reduceMonoidLegality's `mapDropsNaN` (reduceMapDropsNaN of the pass's map) at its default, false: the census
    # asks every default-argument call, like nanFirst above.
    t = re.sub(r"\bmapDropsNaN\b", "False", t)
    t = re.sub(r"info\s*\.\s*isFloat\s*\(\s*\)", str(a_cls == "FLOAT"), t)
    t = re.sub(r"info\s*\.\s*isInteger\s*\(\s*\)", str(a_cls in ("SIGNED", "UNSIGNED")), t)
    t = re.sub(r"semantics\s*\.\s*nativeFoldOrder", str(bool(sem.get("nativeFoldOrder"))), t)
    # ADR-0180's reassociated-folds permission at its source default, OFF (CoreConfig.h _reassociatedFolds{false}): the
    # census states the default configuration. The device-flush operand follows it and is reached only with the
    # permission on, so it reads False here.
    t = re.sub(r"reassociatedFoldsPermitted\s*\(\s*\)", "False", t)
    t = re.sub(r"activeDeviceArithmeticFlushes\s*\(\s*\)", "False", t)
    t = re.sub(r"semantics\s*\.\s*integerWraps", str(bool(sem.get("integerWraps"))), t)
    t = re.sub(r"semantics\s*\.\s*(nan|tie)\s*(==|!=)\s*(?:\w+::)*\w+::(\w+)",
               lambda m: str((sem.get(m.group(1)) == m.group(3)) == (m.group(2) == "==")), t)
    t = t.replace("&&", " and ").replace("||", " or ")
    t = re.sub(r"!(?!=)", " not ", t)
    if not re.fullmatch(r"(?:\s|True|False|and|or|not|__m\d+|\(|\))*", t):
        raise LocatorError("reduceMonoidLegality condition not understood by the reader: %s" % cond)
    names = sorted(set(atoms.values()))
    answers = set()
    for combo in itertools.product((False, True), repeat=len(names)):
        answers.add(bool(eval(t, {"__builtins__": {}}, dict(zip(names, combo)))))
    return answers.pop() if len(answers) == 1 else None


def library_legality(R, m, a, sem, nan_first=False):
    """reduceMonoidLegality(m, a, sem, nan_first): "" when legal, else the reason text (read from ReduceContract.cpp); None when
    the answer depends on a MeasuredFact field (eval_sem_cond)."""
    if not R.lib_known_check or a not in R.types:
        return "REDUCE %s over %s: the accumulator type has no element kind" % (m, a)
    group = R.lib_groups.get(m)
    if group is None:
        return "REDUCE %s: unknown monoid" % m
    for kind, cond, ret in group:
        if kind == "if":
            hit = eval_sem_cond(cond, R.cls[a], sem, nan_first)
            if hit is None:
                return None
            if hit:
                return ret
        else:
            return "" if ret == '""' else ret
    return "REDUCE %s: unknown monoid" % m


def _semantics_defaults(R):
    """{field: default} of struct LibraryReduceSemantics, read from its declaration (a bool, or an enumerator name)."""
    values = {}
    for typ, name, default in R.semantics_fields:
        values[name] = (default.strip() == "true") if typ == "bool" else default.strip().split("::")[-1]
    return values


def _semantics_literal(R, field, text):
    """The value of one field written as `text` (True / False, or an enumerator name); None when `field` is not a field of the
    struct or `text` is not a literal of its type."""
    for typ, name, _d in R.semantics_fields:
        if name != field:
            continue
        p = text.strip()
        if typ == "bool":
            return (p == "true") if p in ("true", "false") else None
        lm = re.fullmatch(r"(?:\w+::)*\w+::(\w+)", p)
        return lm.group(1) if lm else None
    return None


class MeasuredFact(str):
    """A LibraryReduceSemantics field a lane assigns from a run-time measurement -- the facts-struct form
    `s.nan = probeFacts().nan;` (a call_once library probe).  No lane assigns one today: the oneDNN Graph lane's former
    probe (oneDnnReduceMaxMinFacts) was removed by ADR-0201 DWU-1.3, and every lane now declares a literal.  The form stays
    recognised so a reintroduced measurement is reported as one, never read as a value.  The source states no value for
    it, so a legality condition that reads the field is undecidable from source; a condition that does not read it is
    decided as usual.  A str (the measuring expression) so it compares unequal to every enumerator and serialises."""


def _semantics_measured(R, field, text):
    """A MeasuredFact when `text` reads `field` off a helper's result (`helper().field`, the facts-struct form), else None.
    Any other non-literal (`pickRule()`, a flag) stays unread."""
    if not any(name == field for _t, name, _d in R.semantics_fields):
        return None
    mm = re.fullmatch(r"((?:\w+::)*\w+)\s*\(\s*\)\s*\.\s*(\w+)", text.strip())
    if mm and mm.group(2) == field:
        return MeasuredFact("%s().%s" % (mm.group(1), field))
    return None


def _semantics_positional(R, inner):
    """The fields of a brace-init `{a, b, ...}` (positional over the struct's fields, the rest defaulted) or None."""
    values = _semantics_defaults(R)
    for i, part in enumerate(split_args(inner, 0, len(inner))):
        if i >= len(R.semantics_fields):
            return None
        name = R.semantics_fields[i][1]
        v = _semantics_literal(R, name, part)
        if v is None:
            return None
        values[name] = v
    return values


def _semantics_call_site(sources, where):
    """(source, offset of the `.monoidSemantics(` call) of an event's `file:line`, or (None, None)."""
    rel, _, line = (where or "").rpartition(":")
    if not line.isdigit():
        return None, None
    for src in sources:
        if src.rel == rel:
            lo, hi = src.line_span(int(line))
            cm = re.compile(r"\.\s*monoidSemantics\s*\(").search(src.code, lo, hi)
            return src, (cm.start() if cm else hi)
    return None, None


def _semantics_object(R, src, name, call_off):
    """The LibraryReduceSemantics object `name` as the call at `call_off` sees it: the nearest definition in an enclosing scope
    (default-constructed `T name;`, brace-initialised `T name{...};` or `T name = {...};`), then every `name.field = literal;`
    statement written at the definition's own block level between the definition and the call (`name.field = helper().field;`
    reads as a MeasuredFact).  None when the definition, a
    field or a value is not a literal this reads, or when an assignment is not an unconditional statement of that block
    (a statement that does not begin at a statement boundary -- an `if (...) name.f = v;` -- or one inside a nested block)."""
    code = src.code
    chosen = None
    for dm in re.finditer(r"\b(?:const\s+)?(?:\w+::)*LibraryReduceSemantics\s+" + re.escape(name) + r"\s*(?=[;{=])", code):
        if dm.start() >= call_off:
            break
        depth = 0
        for ch in code[dm.end():call_off]:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    break
        if depth >= 0:
            chosen = dm
    if chosen is None:
        return None
    k = chosen.end()
    values = _semantics_defaults(R)
    if code[k:k + 1] == "=":
        k = skip_ws(code, k + 1, call_off)
        tm = re.compile(r"(?:\w+::)*LibraryReduceSemantics\s*(?=\{)").match(code, k)
        if tm:
            k = tm.end()
    if code[k:k + 1] == "{":
        end = skip_balanced(code, k)
        values = _semantics_positional(R, code[k + 1:end - 1])
        if values is None:
            return None
        k = end
    elif code[k:k + 1] != ";":
        return None
    k = skip_ws(code, k, call_off)
    if code[k:k + 1] == ";" and k < call_off:
        k += 1
    assign = re.compile(r"\b" + re.escape(name) + r"\s*\.\s*(\w+)\s*=(?!=)\s*([^;]*);")
    for am in assign.finditer(code, k, call_off):
        j = am.start() - 1
        while j >= 0 and code[j].isspace():
            j -= 1
        depth = 0
        for ch in code[k:am.start()]:
            depth += (ch == "{") - (ch == "}")
        if j < 0 or code[j] not in ";{}" or depth != 0:
            return None
        v = _semantics_literal(R, am.group(1), am.group(2))
        if v is None:
            v = _semantics_measured(R, am.group(1), am.group(2))
        if v is None:
            return None
        values[am.group(1)] = v
    return values


def parse_semantics(R, arg, sources, where=None):
    """The argument of a lane's monoidSemantics(...) -> {field: value}, or None when it is not a literal this reads.

    Read forms: a LibraryReduceSemantics brace-init written in place, and a named object -- brace-initialised, or default-
    constructed and filled by `name.field = literal;` statements (the oneDNN, ACL and NNAPI lanes) -- found in the source file
    of the call at `where` (the event's `file:line`), or, failing that, a brace-initialised named constant defined in any of the
    lane's source files."""
    a = collapse(arg)
    m = re.fullmatch(r"(?:\w+::)*LibraryReduceSemantics\s*\{(.*)\}", a)
    if m:
        return _semantics_positional(R, m.group(1))
    if not re.fullmatch(r"\w+", a):
        return None
    src, call_off = _semantics_call_site(sources, where)
    if src is not None:
        got = _semantics_object(R, src, a, call_off)
        if got is not None:
            return got
    for src in sources:
        dm = re.search(r"\b(?:const\s+)?(?:\w+::)*LibraryReduceSemantics\s+" + re.escape(a) + r"\s*\{", src.code)
        if dm:
            end = skip_balanced(src.code, dm.end() - 1)
            return _semantics_positional(R, src.code[dm.end():end - 1])
    return None


# ---------------------------------------------------------------------------
# repository scan: lane traits, monoid construction sites, device profile writers
# ---------------------------------------------------------------------------
_GRAPH_SCAN_CACHE = {}


def _enclosing_struct(code, off):
    best = None
    for m in re.finditer(r"\b(?:struct|class)\s+(\w+)\b[^;{()]*\{", code):
        if m.start() >= off:
            break
        if skip_balanced(code, m.end() - 1) > off:
            best = m.group(1)
    return best


def scan_graph_facts(repo):
    key = os.path.abspath(repo)
    if key in _GRAPH_SCAN_CACHE:
        return _GRAPH_SCAN_CACHE[key]
    facts = read_facts(repo)
    root = os.path.join(key, GRAPH_REL)
    traits = []
    uses = dict((m, {"label": 0, "compare": 0, "declaration": 0, "other": []}) for m in facts.monoid)
    writers = []
    needles = ("ReduceMonoid::", "kExpandsOrderedReduce", "comparisonsPreserveSubnormals", "preservesInfNan")
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if not fn.endswith((".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh")):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, key).replace(os.sep, "/")
            _note_read(path)
            try:
                with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                    raw = f.read()
            except OSError:
                continue
            if not any(n in raw for n in needles):
                continue
            src = SourceFile(rel, raw)
            code = src.code
            for m in re.finditer(r"\bkExpandsOrderedReduce\s*=\s*(true|false)", code):
                traits.append({"struct": _enclosing_struct(code, m.start()), "value": m.group(1) == "true",
                               "where": src.where(m.start())})
            for m in re.finditer(r"\bReduceMonoid::(\w+)", code):
                name = m.group(1)
                if name not in uses:
                    continue
                before = code[max(0, m.start() - 48):m.start()].rstrip()
                if re.search(r"\bcase$", before):
                    uses[name]["label"] += 1
                elif before.endswith("==") or before.endswith("!="):
                    uses[name]["compare"] += 1
                elif re.search(r"(supplyMonoid|coversMonoid|reduceMonoidName)\s*\($", before):
                    uses[name]["declaration"] += 1
                else:
                    uses[name]["other"].append(src.where(m.start()))
            for m in re.finditer(r"floatEnvironment\s*\.\s*(comparisonsPreserveSubnormals|preservesInfNan)\s*=\s*([^;]+);", code):
                writers.append({"field": m.group(1), "expr": collapse(m.group(2)), "where": src.where(m.start())})
    out = {"traits": traits, "uses": uses, "writers": writers}
    _GRAPH_SCAN_CACHE[key] = out
    return out


_LANE_TYPE_RE = re.compile(r"\b(?:\w+::)*TensorLaneTable\s*<\s*([^;(){}]*?)\s*>\s+\w+\s*;")


def region_lane_type(region):
    m = _LANE_TYPE_RE.match(region.src.code, region.decl_off)
    if not m:
        return None
    ids = re.findall(r"[A-Za-z_]\w*", m.group(1))
    return ids[-1] if ids else None


def lane_reports_accumulator(lane_type, src_list):
    """(True/False/None, where): does the lane struct declare `DataType accumulatorType() const` in its own body."""
    for src in src_list:
        for m in re.finditer(r"\b(?:struct|class)\s+" + re.escape(lane_type) + r"\b[^;{()]*\{", src.code):
            end = skip_balanced(src.code, m.end() - 1)
            body = src.code[m.end():end - 1]
            am = re.search(r"\baccumulatorType\s*\(\s*\)\s*const", body)
            if am:
                return True, src.where(m.end() + am.start())
            return None, "%s (struct %s body has no accumulatorType(); its bases are not followed)" % (
                src.where(m.start()), lane_type)
    return None, "struct %s not found in the lane's source files" % lane_type


# ---------------------------------------------------------------------------
# per-lane declarations -> worlds -> verdicts
# ---------------------------------------------------------------------------
def lane_declarations(sc):
    D = {"reduce": [], "requires": [], "supplyMonoid": [], "coversMonoid": [], "assoc": [], "folds": [],
         "semantics": [], "coversReduce": [], "foldsInAccumulator": [], "foldsInNativeOrder": [], "foldsOnBits": []}
    for e in sc.events:
        if e.enum == "tensor" and e.op == "REDUCE":
            if e.verb in ("emit", "expand", "supply", "reject"):
                D["reduce"].append(e)
            elif e.verb == "require":
                D["requires"].append(e)
            elif e.verb == "covers":
                D["coversReduce"].append(e)
        elif e.enum == "monoid":
            D[e.verb].append(e)
        elif e.enum == "lane":
            D[{"supplyAssociationSensitiveFolds": "assoc", "foldsThrough": "folds",
               "monoidSemantics": "semantics", "comparesFloatFoldsOnBits": "foldsOnBits"}[e.verb]].append(e)
    return D


def _literal(u):
    if u.startswith("!(") and u.endswith(")"):
        return u[2:-1], True
    return u, False


def _holds(unknown, assign):
    for u in unknown:
        atom, neg = _literal(u)
        if assign[atom] == neg:
            return False
    return True


def _type_list(arg):
    a = arg.strip()
    if not (a.startswith("{") and a.endswith("}")):
        return None
    items = split_args(a, 1, len(a) - 1)
    out = []
    for it in items:
        tm = _TYPE_LITERAL.match(it.strip())
        if not tm:
            return None
        out.append(tm.group(1))
    return out


def make_world(R, D, assign, sources):
    W = {"mode": None, "mode_where": None, "mode_reason": None, "requires": [], "supply": {}, "covers": {},
         "assoc": None, "folds": None, "semantics": None, "unparsed": [], "in_accumulator": {}, "native_order": {},
         "folds_on_bits": None}
    for e in D["foldsOnBits"]:
        if _holds(e.unknown, assign):
            W["folds_on_bits"] = e.where
            break
    for key, verb in (("in_accumulator", "foldsInAccumulator"), ("native_order", "foldsInNativeOrder")):
        for e in D[verb]:
            if _holds(e.unknown, assign) and e.op not in W[key]:
                W[key][e.op] = e.where
    for e in D["reduce"]:
        if W["mode"] is None and _holds(e.unknown, assign):
            W["mode"] = {"emit": "emit", "expand": "expand", "supply": "supply", "reject": "reject"}[e.verb]
            W["mode_where"] = e.where
            W["mode_reason"] = collapse(e.args[1])[:160] if len(e.args) > 1 else ""
    for e in D["requires"]:
        if _holds(e.unknown, assign):
            W["requires"].append((collapse(e.args[1]) if len(e.args) > 1 else "?", e.where))
    for e in D["supplyMonoid"]:
        if _holds(e.unknown, assign) and e.op not in W["supply"]:
            W["supply"][e.op] = (collapse(e.args[1])[:200] if len(e.args) > 1 else "", e.where)
    for e in D["coversMonoid"]:
        if _holds(e.unknown, assign):
            types = _type_list(e.args[1]) if len(e.args) > 1 else None
            rec = W["covers"].setdefault(e.op, {"types": [], "wheres": []})
            rec["wheres"].append(e.where)
            if types is None:
                W["unparsed"].append(("coversMonoid(%s)" % e.op, e.where))
            else:
                rec["types"].extend(types)
    for e in D["assoc"]:
        if _holds(e.unknown, assign):
            W["assoc"] = (collapse(e.args[0])[:200], e.where)
    for e in D["folds"]:
        if _holds(e.unknown, assign):
            tm = _TYPE_LITERAL.match(e.args[0].strip())
            if tm:
                W["folds"] = (tm.group(1), e.where)
            else:
                W["unparsed"].append(("foldsThrough", e.where))
    for e in D["semantics"]:
        if _holds(e.unknown, assign):
            sem = parse_semantics(R, e.args[0], sources, e.where)
            if sem is None:
                W["unparsed"].append(("monoidSemantics", e.where))
            else:
                W["semantics"] = (sem, e.where)
    return W


def _res(verdict, detail, facts, short=None):
    return {"verdict": verdict, "detail": detail, "facts": [f for f in facts if f], "short": short}


def fold_carrier_assessment(R, m, a, carrier):
    """None when the fold is exact for every count and element type; else (short, detail)."""
    if R.cls.get(a) not in ("SIGNED", "UNSIGNED"):
        return None
    mant = R.mantissa.get(carrier)
    if mant is None:
        return ("?", "carrier %s has no mantissa width in DataTypeUtils::mantissaBits" % carrier)
    exact = 2 ** (mant + 1)
    vbits = R.storage[a]
    magnitude = 2 ** (vbits - 1) if R.cls[a] == "SIGNED" else 2 ** vbits - 1
    if m not in R.accumulates:
        if magnitude <= exact:
            return None
        return ("element-range",
                "a single %s value can exceed 2^%d: exact only when the folded elements are of the accumulator's "
                "own class and narrower (an unmapped narrower storage element)" % (a, mant + 1))
    if m == "SUM":
        maxn = exact // magnitude
    else:
        maxn, reach = 0, 1
        while reach * magnitude <= exact:
            reach *= magnitude
            maxn += 1
    if maxn < 1:
        return ("element-range", "one %s element already reaches 2^%d: exact only for narrower elements" % (a, mant + 1))
    return ("count<=%d" % maxn,
            "exact only while the per-result element count is <= %d with accumulator-range elements (narrower "
            "elements raise the bound); an unknown count declines (%s)" % (maxn, R.lines.get("foldCarrier.count_unknown")))


def evaluate_pair(R, W, m, a, traits):
    """The decision of TensorLaneTable::legality(REDUCE, m, a) (+ the fold-carrier exactness) for one world."""
    mode = W["mode"]
    if mode is None:
        return _res("NOT_APPLICABLE", "no emit/expand/supply/reject registration of REDUCE in this table", [])
    mw = W["mode_where"]
    if mode == "supply":
        return _res("NOT_APPLICABLE", "REDUCE itself is supplied (%s); reason: %s" % (R.lines["op.supply"], W["mode_reason"]),
                    [mw, R.lines["op.supply"]])
    if mode == "reject":
        return _res("NOT_APPLICABLE", "REDUCE itself is rejected (%s); reason: %s" % (R.lines["op.reject"], W["mode_reason"]),
                    [mw, R.lines["op.reject"]])
    if W["requires"]:
        return _res("CONDITIONAL:device capability", "REDUCE requires %s; admission declines it on a device lacking them "
                    "(%s)" % ("; ".join(c for c, _w in W["requires"]), R.lines["op.requirements"]),
                    [mw] + [w for _c, w in W["requires"]] + [R.lines["op.requirements"]])
    if W["unparsed"]:
        what, where = W["unparsed"][0]
        return _res("UNDECIDABLE:declaration not literal", "%s argument is not a literal the reader parses" % what, [where])
    if m in W["supply"]:
        reason, where = W["supply"][m]
        return _res("SUPPLIED:MONOID", "supplyMonoid(%s): %s" % (m, reason), [where, R.lines["supplyMonoid"]])
    # foldsInNativeOrder(m): legality(REDUCE, m, a) skips the association supply for m (KernelLaneTables.h, the
    # !foldsInNativeOrder_[monoid] clause); every other association-sensitive monoid keeps it
    if W["assoc"] and m not in W["native_order"]:
        kind, aline = R.assoc.get(m, (None, None))
        if kind is None or kind.startswith("other"):
            return _res("UNDECIDABLE:association rule", "reduceMonoidAssociationSensitive(%s) is %s" % (m, kind), [aline])
        if (kind == "isR" and a in R.isr) or (kind == "true"):
            return _res("SUPPLIED:ASSOCIATION", "supplyAssociationSensitiveFolds: %s" % W["assoc"][0],
                        [W["assoc"][1], R.lines["association"], aline, R.lines["isR"]])
    if mode == "expand":
        return _res("COMPOSED", "REDUCE is EXPANDed (%s) and the pair is not supplied; monoidTypeRejection answers \"\" "
                    "for an expanded REDUCE (%s)" % (mw, R.lines["mtr.emit_only"]), [mw, R.lines["mtr.emit_only"]])
    # mode == emit
    cov = W["covers"].get(m)
    types = cov["types"] if cov else []
    sem = W["semantics"]
    if (types or sem is not None) and a == UNKNOWN_ACC:
        return _res("DECLINED:UNBOUND_ACCUMULATOR", "per-monoid coverage / library semantics are declared and the lane "
                    "bound no accumulator type", [mw, R.lines["mtr.unbound"]] + (cov["wheres"] if cov else []))
    if not types and m in R.coupled:
        return _res("DECLINED:COUPLED_STATE", "%s folds a coupled multi-value state and the lane declares no coverage "
                    "for it" % m, [mw, R.lines["mtr.coupled"]])
    if types and a not in types:
        return _res("DECLINED:ACCUMULATOR_NOT_COVERED", "coversMonoid(%s) lists %s, not %s" % (m, ",".join(types), a),
                    cov["wheres"] + [R.lines["mtr.covers"]])
    if sem is not None:
        why = library_legality(R, m, a, sem[0])
        if why is None:
            measured = sorted(v for v in sem[0].values() if isinstance(v, MeasuredFact))
            return _res("UNDECIDABLE:measured at runtime", "reduceMonoidLegality(%s, %s) reads a library fact the lane measures "
                        "at run time (%s); the source states no value for it" % (m, a, ", ".join(measured)),
                        [sem[1], R.lines["mtr.semantics"], R.lines["reduceMonoidLegality"]])
        if why:
            return _res("DECLINED:LIBRARY_SEMANTICS", why, [sem[1], R.lines["mtr.semantics"], R.lines["reduceMonoidLegality"]])
    compares_floats = m in R.compare_monoids and (a == UNKNOWN_ACC or _is_float(R, a))
    # comparesFloatFoldsOnBits() is legality's `!foldComparesOnBits_` operand: a lane whose emitted fold decides its float
    # comparisons on bit patterns is not declined for the device's float-comparison flush
    if compares_floats and not W["folds_on_bits"]:
        return _res("CONDITIONAL:activeDeviceComparisonsFlush",
                    "REDUCE %s is emitted and the pair is legal in the table; admission then declines it on an active "
                    "device whose float comparisons are not IEEE-exact -- %s" % (m, R.flush_text),
                    [mw, R.lines["flush"], R.lines["activeDeviceComparisonsFlush"]], "device")
    # foldsInAccumulator(m): foldCarrierInexactness states no carrier bound for m (its early `return ""`)
    if W["folds"] and m not in W["in_accumulator"]:
        ass = fold_carrier_assessment(R, m, a, W["folds"][0])
        if ass is not None:
            otherwise = "SUPPLIED:PRECISION" if W["assoc"] else "DECLINED"
            return _res("CONDITIONAL:foldsThrough(%s)" % W["folds"][0],
                        "REDUCE %s over %s is emitted; %s; otherwise %s (%s)" % (m, a, ass[1], otherwise,
                                                                                   R.lines["foldCarrierRejection"]),
                        [W["folds"][1], mw, R.lines["foldCarrierInexactness"], R.lines["foldCarrierRejection"]], ass[0])
    res = _res("TRANSLATED", "REDUCE is EMITted (%s) and the pair is legal" % mw, [mw])
    if compares_floats:
        res["detail"] += ("; the lane declares comparesFloatFoldsOnBits (%s), so its fold decides the float comparisons on bit "
                          "patterns and the device's float-comparison flush does not decline it (%s)" % (
                              W["folds_on_bits"], R.lines["foldComparesOnBits"]))
        res["facts"] += [f for f in (W["folds_on_bits"], R.lines["foldComparesOnBits"]) if f]
    if traits.get("expands_ordered_reduce", {}).get("value"):
        res["order_dependent"] = True
        res["detail"] += "; the lane runs the central expanded fold instead whenever the dispatched ReduceOrder is not " \
                         "trivial (%s)" % traits["expands_ordered_reduce"]["where"]
        res["facts"].append(traits["expands_ordered_reduce"]["where"])
    return res


def evaluate_monoid_alone(R, W, m):
    """The decision of TensorLaneTable::legality(REDUCE, m), the two-argument form (KernelLaneTables.h, "legality(REDUCE),
    then whether the lane supplies REDUCE by `monoid`") for one world: the question admission asks a call whose own REDUCE
    EXPANDs (ProgramFold::accumulatorAsked false, ProgramPrimitives.h).  legality(REDUCE) and supplyMonoid are asked; the
    accumulator-keyed clauses of the three-argument form (association supply, monoidTypeRejection, the float-comparison
    flush) and the fold-carrier exactness are not."""
    mode = W["mode"]
    if mode is None:
        return _res("NOT_APPLICABLE", "no emit/expand/supply/reject registration of REDUCE in this table", [])
    mw = W["mode_where"]
    if mode == "supply":
        return _res("NOT_APPLICABLE", "REDUCE itself is supplied (%s); reason: %s" % (R.lines["op.supply"], W["mode_reason"]),
                    [mw, R.lines["op.supply"]])
    if mode == "reject":
        return _res("NOT_APPLICABLE", "REDUCE itself is rejected (%s); reason: %s" % (R.lines["op.reject"], W["mode_reason"]),
                    [mw, R.lines["op.reject"]])
    if W["requires"]:
        return _res("CONDITIONAL:device capability", "REDUCE requires %s; admission declines it on a device lacking them "
                    "(%s)" % ("; ".join(c for c, _w in W["requires"]), R.lines["op.requirements"]),
                    [mw] + [w for _c, w in W["requires"]] + [R.lines["op.requirements"]])
    if W["unparsed"]:
        what, where = W["unparsed"][0]
        return _res("UNDECIDABLE:declaration not literal", "%s argument is not a literal the reader parses" % what, [where])
    if m in W["supply"]:
        reason, where = W["supply"][m]
        return _res("SUPPLIED:MONOID", "supplyMonoid(%s): %s" % (m, reason), [where, R.lines["supplyMonoid"]])
    if mode == "expand":
        return _res("COMPOSED", "REDUCE is EXPANDed (%s) and legality(REDUCE, %s) is empty (%s)" % (
            mw, m, R.lines["supplyMonoid"]), [mw, R.lines["supplyMonoid"]])
    return _res("TRANSLATED", "REDUCE is EMITted (%s) and legality(REDUCE, %s) is empty (%s); the call's own REDUCE expands, "
                "so no accumulator clause is asked" % (mw, m, R.lines["supplyMonoid"]), [mw, R.lines["supplyMonoid"]])


def _combine_worlds(worlds, atoms):
    """worlds: [(condition assignment text, result)] -> one result; CONDITIONAL:<atoms> when the worlds disagree."""
    first = worlds[0][1]
    if len(set(r["verdict"] for _t, r in worlds)) == 1:
        merged = dict(first)
        merged["facts"] = sorted(set(f for _t, r in worlds for f in r["facts"]))
        return merged
    return {"verdict": "CONDITIONAL:" + "; ".join(atoms),
            "detail": "; ".join("when %s: %s" % (t, r["verdict"]) for t, r in worlds),
            "facts": sorted(set(f for _t, r in worlds for f in r["facts"])),
            "short": None,
            "branches": [{"when": t, "verdict": r["verdict"], "detail": r["detail"]} for t, r in worlds]}


def derive_monoids(repo, facts, lane, psc, pr, src_list):
    R = read_reduce_rules(repo)
    G = scan_graph_facts(repo)
    D = lane_declarations(psc)
    lane_type = region_lane_type(pr)
    notes = []
    # traits
    trait_hits = [t for t in G["traits"] if lane_type and t["struct"] == lane_type]
    traits = {}
    if trait_hits:
        traits["expands_ordered_reduce"] = {"value": trait_hits[0]["value"], "where": trait_hits[0]["where"]}
    else:
        traits["expands_ordered_reduce"] = {
            "value": False,
            "where": "no kExpandsOrderedReduce in struct %s (repository scan: %s)" % (
                lane_type, "; ".join("%s in %s" % (t["where"], t["struct"]) for t in G["traits"]) or "none")}
    reported, rwhere = lane_reports_accumulator(lane_type, src_list) if lane_type else (None, "lane type not read")
    traits["reports_accumulator"] = {"value": reported, "where": rwhere}
    # atoms
    atoms = []
    for key in ("reduce", "requires", "supplyMonoid", "coversMonoid", "assoc", "folds", "semantics", "foldsOnBits"):
        for e in D[key]:
            for u in e.unknown:
                atom = _literal(u)[0]
                if atom not in atoms:
                    atoms.append(atom)
    accs = list(R.types) + [UNKNOWN_ACC]
    verdicts = dict((m, {}) for m in facts.monoid)
    if len(atoms) > 3:
        for m in facts.monoid:
            for a in accs:
                verdicts[m][a] = _res("UNDECIDABLE:too many conditions", "REDUCE declarations sit under %d conditions: %s" % (
                    len(atoms), "; ".join(atoms)), [])
            verdicts[m][ANY_ACC] = _res("UNDECIDABLE:too many conditions",
                                        "REDUCE declarations sit under %d conditions: %s" % (len(atoms), "; ".join(atoms)), [])
        worlds_list = []
    else:
        worlds_list = []
        for bits in range(1 << len(atoms)):
            assign = dict((atoms[i], bool((bits >> i) & 1)) for i in range(len(atoms)))
            text = " && ".join(("%s" % atoms[i]) if assign[atoms[i]] else ("!(%s)" % atoms[i]) for i in range(len(atoms))) or "always"
            worlds_list.append((text, assign, make_world(R, D, assign, src_list)))
        for m in facts.monoid:
            for a in accs:
                results = [(t, evaluate_pair(R, W, m, a, traits)) for t, _as, W in worlds_list]
                if len(results) == 1:
                    verdicts[m][a] = results[0][1]
                else:
                    verdicts[m][a] = _combine_worlds(results, atoms)
            alone = [(t, evaluate_monoid_alone(R, W, m)) for t, _as, W in worlds_list]
            verdicts[m][ANY_ACC] = alone[0][1] if len(alone) == 1 else _combine_worlds(alone, atoms)
    # summary: dtypes grouped by identical verdict
    summary = {}
    for m in facts.monoid:
        groups = []
        for a in accs:
            r = verdicts[m][a]
            for g in groups:
                if g["verdict"] == r["verdict"]:
                    g["dtypes"].append(a)
                    if r.get("short"):
                        g["shorts"][a] = r["short"]
                    break
            else:
                groups.append({"verdict": r["verdict"], "dtypes": [a], "detail": r["detail"],
                               "shorts": ({a: r["short"]} if r.get("short") else {}), "facts": r["facts"]})
        summary[m] = groups
    # notes
    reduce_cells = [(t, W["mode"], W["mode_where"]) for t, _as, W in worlds_list]
    for m in facts.monoid:
        u = G["uses"].get(m)
        if u is not None and not u["other"]:
            notes.append("%s: no ReducePass / FoldState construction of ReduceMonoid::%s exists under graph/** (%d case "
                         "labels, %d comparisons, %d lane declarations): the monoid is never a pass's monoid, so its "
                         "cells are table-level only" % (m, m, u["label"], u["compare"], u["declaration"]))
    if D["coversReduce"]:
        notes.append("covers(REDUCE, ...) declared at %s: a lane-table fact read through the type-erased "
                     "coveredTypes(op) accessor (RowDispatchTemplates.h:166-170), not by legality(REDUCE, monoid, "
                     "accumulator); the reader does not trace its dispatcher readers" % ", ".join(e.where for e in D["coversReduce"]))
    if any(W["mode"] == "expand" for _t, _a, W in worlds_list):
        notes.append("COMPOSED is the table-level verdict: passesSuppliedReach (KernelTemplates.h) can still supply a row "
                     "whose pass map/finalize/merge graphs reach an ExprOp the lane supplies -- a dispatch-time fact "
                     "outside (monoid, accumulator)")
    if any(W["mode"] == "emit" for _t, _a, W in worlds_list):
        notes.append("TRANSLATED means REDUCE is emitted and legality(REDUCE, monoid, accumulator) is empty; the lane's own "
                     "tokenReduce statement may still throw on shapes it does not implement (statement-level limits are "
                     "not table facts)")
    if not reported and any(W["covers"] or W["semantics"] for _t, _a, W in worlds_list):
        notes.append("the lane declares per-monoid coverage but the reader found no accumulatorType() in struct %s: %s" % (
            lane_type, rwhere))
    out = {"lane_type": lane_type, "reduce": [{"when": t, "mode": md, "where": wh} for t, md, wh in reduce_cells],
           "declarations": {
               "supplyMonoid": [{"monoid": e.op, "where": e.where, "when": e.unknown, "reason": collapse(e.args[1])[:200] if len(e.args) > 1 else ""}
                                for e in D["supplyMonoid"]],
               "coversMonoid": [{"monoid": e.op, "where": e.where, "when": e.unknown, "types": _type_list(e.args[1]) if len(e.args) > 1 else None}
                                for e in D["coversMonoid"]],
               "supplyAssociationSensitiveFolds": [{"where": e.where, "when": e.unknown, "reason": collapse(e.args[0])[:200]}
                                                   for e in D["assoc"]],
               "foldsThrough": [{"where": e.where, "when": e.unknown, "carrier": collapse(e.args[0])} for e in D["folds"]],
               "monoidSemantics": [{"where": e.where, "when": e.unknown, "arg": collapse(e.args[0])[:200]} for e in D["semantics"]],
               "requires": [{"where": e.where, "when": e.unknown, "capability": collapse(e.args[1]) if len(e.args) > 1 else None}
                            for e in D["requires"]],
               "coversReduce": [{"where": e.where, "when": e.unknown} for e in D["coversReduce"]],
               "foldsInAccumulator": [{"monoid": e.op, "where": e.where, "when": e.unknown} for e in D["foldsInAccumulator"]],
               "foldsInNativeOrder": [{"monoid": e.op, "where": e.where, "when": e.unknown} for e in D["foldsInNativeOrder"]],
               "comparesFloatFoldsOnBits": [{"where": e.where, "when": e.unknown} for e in D["foldsOnBits"]]},
           "traits": traits, "accumulators": accs, "atoms": atoms, "rules": dict(R.lines),
           "verdicts": verdicts, "summary": summary, "notes": notes}
    return out


# ---------------------------------------------------------------------------
# rendering of the monoid section
# ---------------------------------------------------------------------------
def _group_label(g, accs):
    dt = g["dtypes"]
    if len(dt) == len(accs):
        text = "all"
    else:
        text = ",".join((d + ("(" + g["shorts"][d] + ")" if d in g["shorts"] else "")) for d in dt)
    return "%s [%s]" % (g["verdict"], text)


def render_monoid_section(w, facts, lanes, engines):
    w("## Reduce monoids x engine (TensorLaneTable::legality(REDUCE, monoid, accumulator), read from text)")
    w("")
    w("Per lane and ReduceMonoid (read from the enum: %s), the verdict for every accumulator dtype (the kRows dtype table "
      "plus UNKNOWN = a lane that binds no accumulator). Decision order read from KernelTemplates.h: legality(REDUCE) "
      "[SUPPLY / REJECT / device requirements] -> supplyMonoid -> supplyAssociationSensitiveFolds for a floating SUM/PROD "
      "-> monoidTypeRejection [EMIT only: unbound accumulator, coupled state, coversMonoid list, monoidSemantics] -> "
      "device float-comparison rule [EMIT only; not asked of a lane that declares comparesFloatFoldsOnBits] -> "
      "fold-carrier exactness [EMIT only, admission]. "
      "`TRANSLATED` = REDUCE emitted and the pair legal; `COMPOSED` = REDUCE expanded and the pair not supplied. The full "
      "per-dtype table with file:line per fact is the `monoids` object of each lane in the JSON output." % ", ".join(
          facts.monoid))
    w("")
    for eng in engines:
        L = lanes[eng]
        M = L.get("monoids")
        if not M or not M.get("summary"):
            w("### %s: no monoid section (%s)" % (eng, L.get("status")))
            w("")
            continue
        accs = M["accumulators"]
        w("### %s (%s)" % (eng, L["kind"]))
        w("")
        mode_text = "; ".join("%s%s at %s" % (r["mode"], "" if r["when"] == "always" else " when " + r["when"], r["where"])
                              for r in M["reduce"])
        w("- REDUCE: %s" % mode_text)
        for key in ("supplyMonoid", "coversMonoid", "supplyAssociationSensitiveFolds", "foldsThrough", "monoidSemantics",
                    "requires", "coversReduce", "foldsInAccumulator", "foldsInNativeOrder", "comparesFloatFoldsOnBits"):
            items = M["declarations"].get(key, [])
            if items:
                w("- %s: %s" % (key, "; ".join(
                    "%s%s%s at %s%s" % (key, "(" + i["monoid"] + ")" if "monoid" in i else "",
                                        " " + str(i["types"]) if i.get("types") else
                                        (" " + i["carrier"] if i.get("carrier") else ""),
                                        i["where"], (" [when %s]" % " && ".join(i["when"])) if i.get("when") else "")
                    for i in items)))
        t = M["traits"]
        w("- lane struct `%s`: kExpandsOrderedReduce = %s (%s); reports accumulatorType() = %s (%s)" % (
            M["lane_type"], t["expands_ordered_reduce"]["value"], t["expands_ordered_reduce"]["where"],
            t["reports_accumulator"]["value"], t["reports_accumulator"]["where"]))
        w("")
        w("| monoid | verdict [accumulator dtypes] |")
        w("|---|---|")
        for m in facts.monoid:
            w("| `%s` | %s |" % (m, "; ".join(_group_label(g, accs) for g in M["summary"][m])))
        w("")
        for n in M["notes"]:
            w("- note: %s" % n)
        w("")
    w("### Reduce-monoid cells the text cannot decide (CONDITIONAL / UNDECIDABLE), with the blocking facts")
    w("")
    w("| engine | monoid | accumulator dtypes | verdict | why | facts |")
    w("|---|---|---|---|---|---|")
    for eng in engines:
        M = lanes[eng].get("monoids")
        if not M or not M.get("summary"):
            continue
        for m in facts.monoid:
            for g in M["summary"][m]:
                if g["verdict"].startswith(("CONDITIONAL", "UNDECIDABLE")):
                    w("| %s | `%s` | %s | %s | %s | %s |" % (eng, m, ",".join(g["dtypes"]) if len(g["dtypes"]) < len(M["accumulators"]) else "all",
                                                          g["verdict"], g["detail"][:240].replace("|", "/"), ", ".join(g["facts"])))
    w("")


# ---------------------------------------------------------------------------
# LANE FACTS: ten per-lane facts (+ the presentation) read from the lane's C++ type
# ---------------------------------------------------------------------------
# A KernelSpec lane is the C++ type named by `TensorLaneTable<LaneType>`.  Eleven central traits / table
# declarations decide what the dispatcher may do with it; each is a compile-time test over that type
# (std::void_t detection) or a value in the lane's registered LaneTableTraits.  This section reads each
# test's definition from KernelTemplates.h / RowDispatch.h / CarriedStageHooks.h / ScanStageHooks.h and
# applies it to the lane's struct text (its bases, template arguments and aliases followed).  A cell is
# (verdict, detail, "file:line").  Where the text cannot decide the cell is UNDECIDABLE and carries the
# blocking line; nothing is guessed.
HOLDS = "HOLDS"
ABSENT = "ABSENT"
PER_CALL = "PER_CALL"
PER_ARTIFACT = "PER_ARTIFACT"

LF_REDUCE_EXPANDED = "REDUCE_EXPANDED"
LF_CONTRACT_EXPANDED = "CONTRACT_EXPANDED_FOR_CALL"
LF_INDEX_BRIDGE = "LANE_INDEX_BRIDGE"
LF_INPUT_WRITE = "LANE_INPUT_WRITE"
LF_OUTPUT_READ = "LANE_OUTPUT_READ"
LF_TENSORIZED = "LANE_TENSORIZED_CARRIED_REGION"
LF_NATIVE_SCAN = "LANE_NATIVE_SCAN_REGION"
LF_FOLD_HOST = "LANE_FOLD_ORDER_HOST_CHUNKS"
LF_FOLD_DEVICE = "LANE_FOLD_ORDER_DEVICE_BLOCK"
LF_CHUNKED = "LANE_CHUNKED_FOLD"
LF_PRESENTATION = "LANE_PRESENTATION"
LF_DATA_DEP = "LANE_DATA_DEPENDENT_EXTENTS"
LF_WS_COORDS = "LANE_WHOLE_SPACE_COORDINATES_FOR_CALL"
LF_SELECT_OPERANDS = "COMPACTION_SELECT_BY_OPERANDS_FOR_CALL"
LF_SELECT_POSITION = "COMPACTION_SELECT_BY_POSITION_FOR_CALL"
# v3: three SelectCompareIdiom facts of the lane's expression table and one per-engine device fact
LF_IDIOM_MAX = "IDIOM_MAX"
LF_IDIOM_MIN = "IDIOM_MIN"
LF_IDIOM_MAX_SWAPPED = "IDIOM_MAX_SWAPPED"
LF_DEVICE_FLUSH = "DEVICE_COMPARISONS_FLUSH"
# v3 verdict: the answer is read from a run-time device query (CONDITIONAL, already defined above for the op cells, is
# also a lane-fact verdict in v3: mapped / set only under a run-time guard the text cannot decide)
PER_DEVICE = "PER_DEVICE"
# v4: the lane's OFFSET token is EXPAND (ProgramCondition::OFFSET_EXPANDED) and the two LaneTableTraits flags the tree
# declares (ProgramCondition enumerators for the last two are pending: see read_lane_vocabulary)
LF_OFFSET_EXPANDED = "OFFSET_EXPANDED"
# BELOW_EXPANDED (ProgramCondition, ProgramPrimitives.h): the lane's BELOW token is EXPAND, OFFSET_EXPANDED's sibling read from
# the same tensor table (h-join-tooling W11: no reader answered it, so every lane's BELOW_EXPANDED was UNDECIDABLE)
LF_BELOW_EXPANDED = "BELOW_EXPANDED"
LF_FLOAT_ONLY_INDEX = "LANE_FLOAT_ONLY_INDEX_ARITHMETIC"
LF_GUARD_NORM_INT32 = "LANE_GUARD_NORMALIZED_INT32_CONTROLS"
# the integer types of the position region an expanded OFFSET / BELOW enters on the lane (LaneTableTraits::indexRegionTypes,
# KernelLaneTables.h; ProgramCondition LANE_INDEX_REGION_INT32 / _INT64): one fact per member of the declared list
LF_INDEX_REGION_INT32 = "LANE_INDEX_REGION_INT32"
LF_INDEX_REGION_INT64 = "LANE_INDEX_REGION_INT64"
LANE_FACT_NAMES = (LF_REDUCE_EXPANDED, LF_CONTRACT_EXPANDED, LF_INDEX_BRIDGE, LF_INPUT_WRITE, LF_OUTPUT_READ,
                   LF_TENSORIZED, LF_NATIVE_SCAN, LF_FOLD_HOST, LF_FOLD_DEVICE, LF_CHUNKED,
                   LF_DATA_DEP, LF_WS_COORDS, LF_SELECT_OPERANDS, LF_SELECT_POSITION,
                   LF_IDIOM_MAX, LF_IDIOM_MIN, LF_IDIOM_MAX_SWAPPED, LF_DEVICE_FLUSH,
                   LF_OFFSET_EXPANDED, LF_BELOW_EXPANDED, LF_FLOAT_ONLY_INDEX, LF_GUARD_NORM_INT32,
                   LF_INDEX_REGION_INT32, LF_INDEX_REGION_INT64)
# facts the tree is expected to gain as ProgramCondition enumerators: read from the tree when it has them, otherwise
# PENDING_ENUMERATOR (never assumed present)
PENDING_ENUMERATOR_FACTS = (LF_FLOAT_ONLY_INDEX, LF_GUARD_NORM_INT32, LF_INDEX_REGION_INT32, LF_INDEX_REGION_INT64)
LANE_FACT_SHORT = {LF_REDUCE_EXPANDED: "REDUCE_EXP", LF_CONTRACT_EXPANDED: "CONTRACT_CALL", LF_INDEX_BRIDGE: "IDX_BRIDGE",
                   LF_INPUT_WRITE: "INPUT_WRITE", LF_OUTPUT_READ: "OUTPUT_READ", LF_TENSORIZED: "TENSORIZED_CARRY",
                   LF_NATIVE_SCAN: "NATIVE_SCAN", LF_FOLD_HOST: "FOLD_HOST", LF_FOLD_DEVICE: "FOLD_DEVICE",
                   LF_CHUNKED: "CHUNKED_FOLD", LF_PRESENTATION: "PRESENTATION", LF_DATA_DEP: "DATA_DEP_EXT",
                   LF_WS_COORDS: "WS_COORD_CALL", LF_SELECT_OPERANDS: "SELECT_OPERANDS", LF_SELECT_POSITION: "SELECT_POSITION",
                   LF_IDIOM_MAX: "IDIOM_MAX", LF_IDIOM_MIN: "IDIOM_MIN", LF_IDIOM_MAX_SWAPPED: "IDIOM_MAX_SWAP",
                   LF_DEVICE_FLUSH: "DEV_CMP_FLUSH", LF_OFFSET_EXPANDED: "OFFSET_EXP", LF_BELOW_EXPANDED: "BELOW_EXP",
                   LF_FLOAT_ONLY_INDEX: "FLOAT_ONLY_IDX", LF_GUARD_NORM_INT32: "GUARD_NORM_I32",
                   LF_INDEX_REGION_INT32: "IDX_REGION_I32", LF_INDEX_REGION_INT64: "IDX_REGION_I64"}
LANE_FACT_LETTER = {HOLDS: "H", ABSENT: "-", PER_CALL: "C", PER_ARTIFACT: "A", UNDECIDABLE: "u", CONDITIONAL: "?",
                    PER_DEVICE: "D"}

_NS_DROP = ("sd", "graph", "kernelspec", "detail")
_ARITH = frozenset(["int", "unsigned", "unsigned int", "long", "unsigned long", "long long", "unsigned long long",
                    "short", "unsigned short", "char", "signed char", "unsigned char", "bool", "float", "double",
                    "size_t", "std::size_t", "ssize_t", "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t",
                    "uint16_t", "uint32_t", "uint64_t", "std::int32_t", "std::int64_t", "std::uint32_t",
                    "std::uint64_t", "LongType", "Nd4jLong"])
_LF_EXTS = (".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh")
_ACCESS_RE = re.compile(r"(public|private|protected)\s*:(?!:)")
_BUILTIN_WORDS = frozenset(["int", "long", "short", "char", "bool", "float", "double", "unsigned", "signed", "void",
                            "size_t", "wchar_t"])


class _Undecidable(Exception):
    """The text names a fact it cannot decide; `where` is the blocking file:line."""

    def __init__(self, why, where=""):
        Exception.__init__(self, why)
        self.why = why
        self.where = where


def _skip_angle(s, i):
    """s[i] == '<': index just after the matching '>' (parens / literals skipped); len(s) when unbalanced."""
    depth = 0
    j = i
    n = len(s)
    while j < n:
        c = s[j]
        if c == '"' or (c == "'" and not (j > 0 and (s[j - 1].isalnum() or s[j - 1] == "_"))):
            j = _skip_literal(s, j)
            continue
        if c in "([{":
            j = skip_balanced(s, j)
            continue
        if c == "<":
            depth += 1
        elif c == ">":
            if j > 0 and s[j - 1] == "-":
                j += 1
                continue
            depth -= 1
            if depth == 0:
                return j + 1
        elif c == ";":
            return n
        j += 1
    return n


def _norm_leaf(text):
    t = collapse(text)
    t = re.sub(r"\s*(::|<|>|,)\s*", r"\1", t)
    t = t.lstrip(":")
    while True:
        m = re.match(r"(?:sd|graph|kernelspec)::", t)
        if not m:
            return t
        t = t[m.end():]


def _parse_segs(text):
    """'ns::Name<args>::Member' -> ([(name, [arg texts] | None), ...], suffix) or (None, suffix)."""
    t = collapse(text)
    t = re.sub(r"\b(?:typename|struct|class|enum|union|volatile)\s+", "", t)
    t = re.sub(r"^const\s+", "", t)
    suffix = ""
    while True:
        t = t.rstrip()
        if t.endswith("const") and not (len(t) > 5 and (t[-6].isalnum() or t[-6] == "_")):
            t = t[:-5]
            continue
        if t and t[-1] in "&*":
            suffix = t[-1] + suffix
            t = t[:-1]
            continue
        break
    segs = []
    i = 0
    if t.startswith("::"):
        i = 2
    n = len(t)
    while i < n:
        m = _IDENT.match(t, i)
        if not m:
            return None, suffix
        name = m.group(0)
        i = m.end()
        j = skip_ws(t, i, n)
        args = None
        if j < n and t[j] == "<":
            e = _skip_angle(t, j)
            if e > n or t[e - 1] != ">":
                return None, suffix
            args = split_args(t, j + 1, e - 1)
            i = e
        else:
            i = j
        segs.append((name, args))
        if t.startswith("::", i):
            i += 2
            continue
        break
    if i != n or not segs:
        return None, suffix
    return segs, suffix


def _top_level_eq(p):
    angle = 0
    depth = 0
    for k, c in enumerate(p):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "<" and depth == 0:
            angle += 1
        elif c == ">" and depth == 0 and angle > 0:
            angle -= 1
        elif c == "=" and depth == 0 and angle == 0 and p[k + 1:k + 2] != "=" and p[k - 1:k] not in "=!<>":
            return k
    return -1


def _param_type(ptext):
    """The type part of one parameter declaration (default argument and name removed)."""
    p = collapse(ptext)
    eq = _top_level_eq(p)
    if eq >= 0:
        p = p[:eq].strip()
    m = re.match(r"^(.*[&*>\)\]])\s*([A-Za-z_]\w*)$", p)
    if m:
        return m.group(1).strip()
    m = re.match(r"^(.*?\b[\w:]+)\s+([A-Za-z_]\w*)$", p)
    if m and m.group(2) not in _BUILTIN_WORDS and m.group(1).split()[-1] not in (
            "const", "volatile", "struct", "class", "typename", "unsigned", "signed", "long", "short") \
            or (m and m.group(2) not in _BUILTIN_WORDS and len(m.group(1).split()) > 1
                and m.group(1).split()[-1] not in ("const", "volatile", "struct", "class", "typename")):
        return m.group(1).strip()
    return p


def _strip_ref(pt, rvalue_ok=False):
    """(type text without the reference, can the trait's argument bind it).  The traits pass std::declval<const T&>()
    lvalues (or prvalue ints), so a non-const lvalue reference or an rvalue reference parameter never binds."""
    t = collapse(pt)
    if t.endswith("&&"):
        return t[:-2].strip(), rvalue_ok
    if t.endswith("&"):
        core = t[:-1].strip()
        outer = re.sub(r"<.*>", "", core)
        return core, bool(re.search(r"\bconst\b", outer))
    return t, True


def _param_name(ptext):
    p = collapse(ptext)
    eq = _top_level_eq(p)
    if eq >= 0:
        p = p[:eq].strip()
    m = re.search(r"([A-Za-z_]\w*)$", p)
    return m.group(1) if m else ""


def _brace_spans(src):
    """[(open, close, kind, name)] for every brace pair in src.code; kind in namespace / class / other."""
    if getattr(src, "_lf_spans", None) is not None:
        return src._lf_spans
    code = src.code
    n = len(code)
    spans = []
    stack = []
    j = 0
    while j < n:
        c = code[j]
        if c == '"' or (c == "'" and not (j > 0 and (code[j - 1].isalnum() or code[j - 1] == "_"))):
            j = _skip_literal(code, j)
            continue
        if c == "{":
            pre = code[max(0, j - 400):j].rstrip()
            kind, name = "other", ""
            if re.search(r"\bnamespace\s*(?:\w+(?:::\w+)*)?\s*$", pre) or re.search(r'\bextern\s*"[^"]*"\s*$', pre):
                kind = "namespace"
            else:
                cm = re.search(r"\b(?:struct|class|union)\s+(\w+)\b[^;{}()]*$", pre)
                if cm and not re.search(r"\benum\s+(?:class\s+|struct\s+)?\w+\b[^;{}()]*$", pre):
                    kind, name = "class", cm.group(1)
            stack.append((j, kind, name))
        elif c == "}":
            if stack:
                o, kind, name = stack.pop()
                spans.append((o, j, kind, name))
        j += 1
    src._lf_spans = spans
    return spans


def _scope_of(src, off):
    """(kind, name) of the innermost brace pair holding off: ('namespace'|'class'|'other', name) or ('global', '')."""
    best = None
    for o, c, kind, name in _brace_spans(src):
        if o < off < c and (best is None or o > best[0]):
            best = (o, kind, name)
    return ("global", "") if best is None else (best[1], best[2])


class _Decl(object):
    """One struct / class definition (the text between its braces is lo..hi)."""

    def __init__(self, name, src, kw_off, brace, kind, params, spec, bases_text, bases_off):
        self.name = name
        self.src = src
        self.kw_off = kw_off
        self.brace = brace
        self.lo = brace + 1
        self.hi = skip_balanced(src.code, brace) - 1
        self.kind = kind
        self.params = params
        self.spec = spec
        self.bases_text = bases_text
        self.bases_off = bases_off
        self.where = src.where(kw_off)


def _template_params_before(code, off):
    """The parameter list text of a `template <...>` ending just before code[off], else None."""
    k = off
    while k > 0 and code[k - 1].isspace():
        k -= 1
    if k == 0 or code[k - 1] != ">":
        return None
    depth = 0
    j = k - 1
    while j >= 0:
        c = code[j]
        if c == ">" and not (j > 0 and code[j - 1] == "-"):
            depth += 1
        elif c == "<":
            depth -= 1
        elif c in ";{}":
            return None
        if depth == 0:
            break
        j -= 1
    if j < 0 or depth != 0:
        return None
    before = code[:j].rstrip()
    if not before.endswith("template") or (len(before) > 8 and (before[-9].isalnum() or before[-9] == "_")):
        return None
    return code[j + 1:k - 1]


def _parse_tparams(text):
    out = []
    for p in split_args(text, 0, len(text)):
        p = p.strip()
        if not p:
            continue
        default = None
        eq = _top_level_eq(p)
        if eq >= 0:
            default = p[eq + 1:].strip()
            p = p[:eq].strip()
        pack = "..." in p
        ids = re.findall(r"[A-Za-z_]\w*", p)
        kind = "type" if re.match(r"(?:typename|class)\b", p) else "value"
        if p in ("typename", "class") or not ids:
            name = ""
        else:
            name = ids[-1]
        out.append((kind, name, default, pack))
    return out


def _parse_decl(src, m, name):
    code = src.code
    n = len(code)
    pre = code[max(0, m.start() - 16):m.start()].rstrip()
    if re.search(r"\benum$", pre) or re.search(r"\b(?:friend|typename)$", pre):
        return None
    kw = m.group(0).split()[0]
    i = skip_ws(code, m.end(), n)
    spec = False
    if i < n and code[i] == "<":
        spec = True
        i = skip_ws(code, _skip_angle(code, i), n)
    fm = re.compile(r"final\b").match(code, i)
    if fm:
        i = skip_ws(code, fm.end(), n)
    bases_text = None
    bases_off = None
    if i + 1 < n and code[i] == ":" and code[i + 1] != ":":
        j = i + 1
        k = j
        while k < n and code[k] not in "{;":
            if code[k] == "(":
                k = skip_balanced(code, k)
                continue
            if code[k] == "<" and k > 0 and (code[k - 1].isalnum() or code[k - 1] == "_"):
                k = _skip_angle(code, k)
                continue
            k += 1
        if k >= n or code[k] != "{":
            return None
        bases_text = code[j:k]
        bases_off = j
        i = k
    if i >= n or code[i] != "{":
        return None
    tp = _template_params_before(code, m.start())
    return _Decl(name, src, m.start(), i, kw, _parse_tparams(tp) if tp is not None else None, spec, bases_text,
                 bases_off)


class _Entry(object):
    """One member declaration found at a class's own level."""
    __slots__ = ("kind", "name", "off", "src", "public", "extra_guard", "templ", "params", "quals", "tail", "rhs",
                 "init", "specs", "body")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    @property
    def where(self):
        return self.src.where(self.off)


class _Members(object):
    """Own-level members of a class body: statements are split at depth 0 (function bodies and nested type
    bodies are never looked into), then classified."""

    def __init__(self, decl):
        self.decl = decl
        self.funcs = {}
        self.vars = {}
        self.types = {}
        self.usings = []
        self.macros = []
        self.var_order = []
        self._scan()

    def find(self, kind, name):
        return {"func": self.funcs, "var": self.vars, "type": self.types}[kind].get(name, [])

    def _scan(self):
        d = self.decl
        src = d.src
        code = src.code
        lo, hi = d.lo, d.hi
        marks = [(lo, "public" if d.kind == "struct" else "private")]
        self.base_guard = src.guard_at(lo)
        stmts = []
        i = lo
        start = None
        seen_paren = False
        seen_eq = False
        while i < hi:
            c = code[i]
            if start is None:
                if c.isspace():
                    i += 1
                    continue
                ml = _ACCESS_RE.match(code, i)
                if ml and ml.end() <= hi:
                    marks.append((i, ml.group(1)))
                    i = ml.end()
                    continue
                start = i
                seen_paren = seen_eq = False
                if code.startswith("template", i) and not (code[i + 8:i + 9].isalnum() or code[i + 8:i + 9] == "_"):
                    j = skip_ws(code, i + 8, hi)
                    if j < hi and code[j] == "<":
                        i = _skip_angle(code, j)
                        continue
            if c == '"' or (c == "'" and not (code[i - 1].isalnum() or code[i - 1] == "_")):
                i = _skip_literal(code, i)
                continue
            if c == "(" or c == "[":
                if c == "(" and not seen_eq:
                    seen_paren = True
                i = skip_balanced(code, i)
                continue
            if c == "=" and code[i + 1:i + 2] != "=" and code[i - 1:i] not in ("=", "!", "<", ">") \
                    and not code[start:i].rstrip().endswith("operator"):
                seen_eq = True
                i += 1
                continue
            if c == ";":
                stmts.append((start, i + 1, None))
                start = None
                i += 1
                continue
            if c == "{":
                end = skip_balanced(code, i)
                head = code[start:i]
                is_type = re.match(r"(?:template\s*<[\s\S]*?>\s*)?(?:struct|class|union|enum)\b", head)
                if not is_type and ((seen_paren and not seen_eq) or head.rstrip().endswith("}")):
                    stmts.append((start, end, i))
                    start = None
                    i = end
                    continue
                i = end
                continue
            i += 1
        offs = [m[0] for m in marks]

        def access_of(off):
            k = bisect.bisect_right(offs, off) - 1
            return marks[max(k, 0)][1]

        for s, e, body in stmts:
            self._analyze(s, e, body, access_of)

    def _add(self, table, entry):
        table.setdefault(entry.name, []).append(entry)

    def _analyze(self, s, e, body, access_of):
        d = self.decl
        src = d.src
        code = src.code
        head_end = body if body is not None else e
        off = s
        head = code[s:head_end]
        templ = False
        mt = re.match(r"template\s*<", head)
        if mt:
            k = _skip_angle(head, mt.end() - 1)
            off += k
            head = head[k:]
            templ = True
        stripped = head.lstrip()
        off += len(head) - len(stripped)
        head = stripped
        public = access_of(off) == "public"
        extra = src.guard_at(off) != self.base_guard
        common = dict(src=src, public=public, extra_guard=extra, templ=templ)
        mm = re.match(r"([A-Z][A-Z0-9_]{2,})\s*\(", head)
        if mm:
            self.macros.append((mm.group(1), off))
            return
        mu = re.match(r"using\s+(\w+)\s*=\s*", head)
        if mu:
            rhs = collapse(head[mu.end():].rstrip("; \t\r\n"))
            self._add(self.types, _Entry(kind="alias", name=mu.group(1), off=off + mu.start(1), rhs=rhs, **common))
            return
        if re.match(r"using\b", head):
            m2 = re.match(r"using\s+(?:typename\s+)?(.+?)::(\w+)\s*;?\s*$", head, re.S)
            if m2:
                self.usings.append((collapse(m2.group(1)), m2.group(2), off, public, extra))
            return
        mtd = re.match(r"typedef\s+([\s\S]+?)\s+(\w+)\s*;?\s*$", head)
        if mtd:
            self._add(self.types, _Entry(kind="alias", name=mtd.group(2), off=off + mtd.start(2),
                                         rhs=collapse(mtd.group(1)), **common))
            return
        mn = re.match(r"(?:struct|class|union|enum(?:\s+(?:class|struct))?)\s+(\w+)\s*(?=[{:;]|final\b)", head)
        if mn:
            self._add(self.types, _Entry(kind="nested", name=mn.group(1), off=off + mn.start(1), **common))
            return
        if re.match(r"(?:friend|static_assert)\b", head):
            return
        kind, j = self._head_split(head)
        if kind == "func":
            pre = head[:j].rstrip()
            nm = re.search(r"(~?[A-Za-z_]\w*)$", pre)
            if not nm:
                return
            abs_p = off + j
            close = skip_balanced(code, abs_p)
            params = [p for p in split_args(code, abs_p + 1, close - 1)]
            if params == ["void"]:
                params = []
            tail = code[close:head_end]
            pm = re.match(r"((?:\s|const\b|volatile\b|noexcept\b(?:\s*\([^)]*\))?|override\b|final\b|&&|&)*)", tail)
            quals = set(re.findall(r"\b(const|volatile|noexcept|override|final)\b", pm.group(1)))
            tail_kind = None
            tm = re.search(r"=\s*(delete|default|0)\b", tail)
            if tm:
                tail_kind = tm.group(1)
            specs = set(re.findall(r"\b\w+\b", pre[:nm.start()]))
            self._add(self.funcs, _Entry(kind="func", name=nm.group(1), off=off + nm.start(1), params=params,
                                         quals=quals, tail=tail_kind, specs=specs,
                                         body=(body, e) if body is not None else None, **common))
            return
        pre = head[:j]
        nm = re.search(r"([A-Za-z_]\w*)\s*$", pre)
        if not nm:
            return
        specs = set(re.findall(r"\b\w+\b", pre[:nm.start()]))
        init = None
        if j < len(head) and head[j] == "=":
            init = head[j + 1:].rstrip("; \t\r\n")
        elif j < len(head) and head[j] == "{":
            end = skip_balanced(code, off + j)
            init = code[off + j + 1:end - 1]
        ent = _Entry(kind="var", name=nm.group(1), off=off + nm.start(1), init=init, specs=specs, **common)
        self._add(self.vars, ent)
        if "static" not in specs and "typedef" not in specs:
            self.var_order.append(nm.group(1))

    @staticmethod
    def _head_split(head):
        j = 0
        n = len(head)
        while j < n:
            c = head[j]
            if c == "<" and j > 0 and (head[j - 1].isalnum() or head[j - 1] in "_>"):
                e = _skip_angle(head, j)
                if e <= n and head[e - 1:e] == ">":
                    j = e
                    continue
            if c == "(":
                return "func", j
            if c == "=" and head[j + 1:j + 2] != "=":
                return "var", j
            if c in "{;[":
                return "var", j
            j += 1
        return "var", n


class _Ref(object):
    """A resolved type: class (a user struct instantiated with arguments), leaf (an external / builtin type
    spelled as text), value (a non-type template argument) or unk (the text cannot resolve it)."""
    __slots__ = ("kind", "text", "inst", "where", "why", "user")

    def __init__(self, kind, text="", inst=None, where="", why="", user=False):
        self.kind = kind
        self.text = text
        self.inst = inst
        self.where = where
        self.why = why
        self.user = user or kind == "class"

    def key(self):
        if self.kind == "class":
            return self.inst.key()
        if self.kind in ("leaf", "value"):
            return self.text
        return None

    def show(self):
        if self.kind == "class":
            return self.inst.key()
        if self.kind in ("leaf", "value"):
            return self.text
        return "<unresolved: %s>" % self.why


class _Inst(object):
    def __init__(self, decl, binds):
        self.decl = decl
        self.binds = list(binds)
        self.bindings = dict(binds)
        self.name = decl.name
        self.bases_cache = None

    def key(self):
        if not self.binds:
            return self.name
        return "%s<%s>" % (self.name, ",".join(r.show() for _n, r in self.binds))


class _ParamsOnly(object):
    """A class instance seen from its own base clause: template parameter bindings only."""
    params_only = True

    def __init__(self, inst):
        self.bindings = inst.bindings
        self.decl = inst.decl
        self.name = inst.name


class _Look(object):
    """Result of a member lookup: status found / absent / blocked; hits = [(entry, inst, reach_public)]."""

    def __init__(self, status, hits=None, why="", where=""):
        self.status = status
        self.hits = hits or []
        self.why = why
        self.where = where


_WORD_RE = re.compile(r"\w+")
_WORD_FULL_RE = _WORD_RE
_ALIAS_USING_RE = re.compile(r"\busing\s+(\w+)\s*=\s*([^;]+);")
_ALIAS_TYPEDEF_RE = re.compile(r"\btypedef\s+([^;]+?)\s+(\w+)\s*;")
_CONSTEXPR_INT_RE = re.compile(r"\bconstexpr\s+(?:const\s+)?[\w:]+\s+(\w+)\s*=\s*(\d+)[uUlL]*\s*;")


class _DefIndex(object):
    """Every .h/.cpp/.cu text under libnd4j/include/graph, indexed lazily by struct / class / alias name."""

    def __init__(self, repo):
        self.repo = os.path.abspath(repo)
        self.cache = _cache(self.repo)
        self.root = os.path.join(self.repo, GRAPH_REL)
        self.rels = []
        self.raw = {}
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames.sort()
            for fn in sorted(filenames):
                if not fn.endswith(_LF_EXTS):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, self.root).replace(os.sep, "/")
                _note_read(path)
                try:
                    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                        self.raw[rel] = f.read()
                except OSError:
                    continue
                self.rels.append(rel)
        self._decls = {}
        self._aliases = {}
        self._ids = None
        self._cx = None
        self._ad = None
        self._vocab = None

    def rels_with(self, name):
        """The files (in index order) whose text may contain `name` as a whole identifier: exactly the files a substring
        test `name in raw` would have to keep for a pattern that needs `name` as a token.  One pass builds the token sets."""
        if not re.fullmatch(r"\w+", name):
            return [rel for rel in self.rels if name in self.raw[rel]]
        if self._ids is None:
            find = _WORD_RE.findall
            self._ids = dict((rel, frozenset(find(self.raw[rel]))) for rel in self.rels)
        ids = self._ids
        return [rel for rel in self.rels if name in ids[rel]]

    def touch_substring(self, name):
        """v6 opened (and so LISTED, in SourceCache.files -- the join's `inputs`) every file whose text contains `name` as a
        plain substring, to scan it per name; v7 opens only the files that can match.  This lists the files v6 would have opened,
        without opening them: a whole-identifier name can only be a substring inside one identifier, so one string of each
        file's distinct identifiers answers it (a name with other characters falls back to the text)."""
        if not re.fullmatch(r"\w+", name):
            rels = [rel for rel in self.rels if name in self.raw[rel]]
        else:
            if self._vocab is None:
                self.rels_with("_")
                self._vocab = dict((rel, "\n".join(self._ids[rel])) for rel in self.rels)
            vocab = self._vocab
            rels = [rel for rel in self.rels if name in vocab[rel]]
        self.cache.files.replayed.update(graph_path(rel).replace(os.sep, "/") for rel in rels)

    def constexpr_ints(self, name):
        """{values} of every `constexpr [const] <type> NAME = <digits>[uUlL]*;` in the graph sources (one pass over all files)."""
        if self._cx is None:
            cx = {}
            for rel in self.rels:
                if "constexpr" not in self.raw[rel]:
                    continue
                for mm in _CONSTEXPR_INT_RE.finditer(self.cache.get_quiet(rel).code):
                    cx.setdefault(mm.group(1), set()).add(int(mm.group(2)))
            self._cx = cx
        return self._cx.get(name, ())

    def digest(self):
        import hashlib
        h = hashlib.sha256()
        for rel in self.rels:
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(self.raw[rel].encode("utf-8", "replace"))
            h.update(b"\0")
        return h.hexdigest(), len(self.rels)

    def source(self, rel):
        return self.cache.get(rel)

    def decls(self, name):
        if name in self._decls:
            return self._decls[name]
        pat = re.compile(r"\b(?:struct|class)\s+" + re.escape(name) + r"\b")
        out = []
        for rel in self.rels_with(name):
            if not pat.search(self.raw[rel]):
                continue
            src = self.cache.get(rel)
            for m in pat.finditer(src.code):
                d = _parse_decl(src, m, name)
                if d is not None:
                    out.append(d)
        self._decls[name] = out
        return out

    def aliases(self, name):
        """Namespace-scope `using NAME = ...;` / `typedef ... NAME;` definitions: [(src, off, rhs, templ)]."""
        if name in self._aliases:
            return self._aliases[name]
        out = []
        self.touch_substring(name)
        if _WORD_FULL_RE.fullmatch(name):
            for rel, start, rhs in self._alias_defs().get(name, ()):
                src = self.cache.get(rel)
                kind, _nm = _scope_of(src, start)
                if kind not in ("namespace", "global"):
                    continue
                tp = _template_params_before(src.code, start)
                out.append((src, start, collapse(rhs), tp is not None))
        else:
            pat = re.compile(r"\busing\s+" + re.escape(name) + r"\s*=\s*([^;]+);")
            pat2 = re.compile(r"\btypedef\s+([^;]+?)\s+" + re.escape(name) + r"\s*;")
            for rel in self.rels_with(name):
                src = self.cache.get(rel)
                for p in (pat, pat2):
                    for m in p.finditer(src.code):
                        kind, _nm = _scope_of(src, m.start())
                        if kind not in ("namespace", "global"):
                            continue
                        tp = _template_params_before(src.code, m.start())
                        out.append((src, m.start(), collapse(m.group(1)), tp is not None))
        self._aliases[name] = out
        return out

    def _alias_defs(self):
        """{name: [(rel, offset, rhs text)]} of every `using NAME = rhs;` and `typedef rhs NAME;` of every file (per file: the
        usings, then the typedefs, each by position)."""
        if self._ad is None:
            ad = {}
            for rel in self.rels:
                raw = self.raw[rel]
                if "using" not in raw and "typedef" not in raw:
                    continue
                code = self.cache.get_quiet(rel).code
                for p, gname, grhs in ((_ALIAS_USING_RE, 1, 2), (_ALIAS_TYPEDEF_RE, 2, 1)):
                    for m in p.finditer(code):
                        ad.setdefault(m.group(gname), []).append((rel, m.start(), m.group(grhs)))
            self._ad = ad
        return self._ad

    def functions(self, name, ret_regex):
        """Definitions `<ret> [Q::]name(...) [const] {...}`: [(src, off, qualifier, scope kind, scope name, (open, end))]."""
        key = ("fn", name, ret_regex)
        if key in self._aliases:
            return self._aliases[key]
        pat = re.compile(r"\b(?:" + ret_regex + r")\s*&?\s+((?:\w+::)*)" + re.escape(name) + r"\s*\(")
        out = []
        self.touch_substring(name)
        for rel in self.rels_with(name):
            src = self.cache.get(rel)
            for m in pat.finditer(src.code):
                p = m.end() - 1
                close = skip_balanced(src.code, p)
                k = skip_ws(src.code, close, len(src.code))
                while True:
                    qm = re.compile(r"(?:const|noexcept|override|final)\b").match(src.code, k)
                    if not qm:
                        break
                    k = skip_ws(src.code, qm.end(), len(src.code))
                if k >= len(src.code) or src.code[k] != "{":
                    continue
                kind, nm = _scope_of(src, m.start())
                out.append((src, m.start(), m.group(1)[:-2] if m.group(1) else "", kind, nm,
                            (k, skip_balanced(src.code, k)), p, close))
        self._aliases[key] = out
        return out


class _Resolver(object):
    def __init__(self, idx):
        self.idx = idx
        self._members = {}
        self._insts = {}

    def members(self, decl):
        k = id(decl)
        if k not in self._members:
            self._members[k] = _Members(decl)
        return self._members[k]

    @staticmethod
    def unk(why, where=""):
        return _Ref("unk", why=why, where=where)

    def mk(self, decl, binds):
        key = (id(decl), tuple((n, r.key() if r.key() is not None else id(r)) for n, r in binds))
        if key not in self._insts:
            self._insts[key] = _Inst(decl, binds)
        return self._insts[key]

    def resolve_text(self, text, inst, src, depth=0, at=""):
        segs, suffix = _parse_segs(text)
        if segs is None:
            return self.unk("cannot parse type '%s'" % collapse(text)[:80], at)
        # cv-qualifiers, elaborated-type keywords and ref/pointer marks do not change which type is named
        text = re.sub(r"\b(?:typename|struct|class|union|enum)\s+", "", collapse(text))
        text = re.sub(r"^(?:const|volatile)\s+", "", text)
        text = re.sub(r"(?:\s*(?:const|volatile|&|\*))+$", "", text)
        ref = self._resolve_segs(segs, text, inst, src, depth, at)
        if suffix and ref.kind in ("leaf", "class", "value"):
            return _Ref("leaf", ref.show() + suffix, user=False)
        return ref

    def _resolve_segs(self, segs, text, inst, src, depth, at):
        if depth > 30:
            return self.unk("type resolution too deep", at)
        segs = list(segs)
        while len(segs) > 1 and segs[0][0] in _NS_DROP and segs[0][1] is None:
            segs.pop(0)
        name, args = segs[0]
        rest = segs[1:]
        if inst is not None and name in inst.bindings and args is None:
            return self._member_chain(inst.bindings[name], rest, depth, at)
        blocked = None
        if inst is not None and not getattr(inst, "params_only", False):
            look = self.lookup(inst, "type", name)
            if look.status == "found":
                ent, hinst, _reach = look.hits[0]
                ref = self._entry_type(ent, hinst, depth)
                return self._member_chain(ref, rest, depth, at)
            if look.status == "blocked":
                blocked = look
        cands = self.idx.aliases(name)
        if cands:
            pick = [c for c in cands if c[0] is src] or cands
            if len(set(c[2] for c in pick)) > 1:
                return self.unk("alias %s has %d different definitions: %s" % (
                    name, len(set(c[2] for c in pick)), "; ".join(c[0].where(c[1]) for c in pick[:4])),
                    pick[0][0].where(pick[0][1]))
            c = pick[0]
            if c[3] or args is not None:
                return self.unk("alias template %s" % name, c[0].where(c[1]))
            ref = self.resolve_text(c[2], None, c[0], depth + 1, c[0].where(c[1]))
            return self._member_chain(ref, rest, depth, at)
        ds = self.idx.decls(name)
        defs = [d for d in ds if not d.spec]
        specs = [d for d in ds if d.spec]
        if defs:
            if specs:
                return self.unk("%s has explicit/partial specializations (%s)" % (name, specs[0].where), specs[0].where)
            pick = [d for d in defs if d.src is src] or defs
            if len(set(d.where for d in pick)) > 1:
                return self.unk("%s is defined %d times: %s" % (name, len(pick), "; ".join(d.where for d in pick[:4])),
                                pick[0].where)
            ref = self.instantiate(pick[0], args, inst, src, depth, at)
            return self._member_chain(ref, rest, depth, at)
        if blocked is not None:
            return self.unk("member lookup of '%s' is blocked: %s" % (name, blocked.why), blocked.where)
        return _Ref("leaf", _norm_leaf(text))

    def instantiate(self, decl, args, inst, src, depth, at):
        params = decl.params
        arg_texts = args or []
        if params is None:
            if arg_texts:
                return self.unk("non-template class %s given template arguments" % decl.name, decl.where)
            return _Ref("class", inst=self.mk(decl, []))
        binds = []
        if len(arg_texts) > len(params):
            return self.unk("too many template arguments for %s" % decl.name, decl.where)
        for k, (pk, pname, pdefault, pack) in enumerate(params):
            if pack:
                return self.unk("variadic template %s" % decl.name, decl.where)
            if k < len(arg_texts):
                a = arg_texts[k]
                if pk == "type":
                    ref = self.resolve_text(a, inst, src, depth + 1, at)
                elif inst is not None and a.strip() in inst.bindings:
                    ref = inst.bindings[a.strip()]
                else:
                    ref = _Ref("value", _norm_leaf(a))
            elif pdefault is not None:
                tmp = self.mk(decl, binds)
                ref = self.resolve_text(pdefault, tmp, decl.src, depth + 1, decl.where) if pk == "type" \
                    else _Ref("value", _norm_leaf(pdefault))
            else:
                return self.unk("missing template argument '%s' for %s" % (pname, decl.name), decl.where)
            binds.append((pname, ref))
        return _Ref("class", inst=self.mk(decl, binds))

    def _entry_type(self, ent, hinst, depth):
        at = ent.where
        if ent.kind == "alias":
            return self.resolve_text(ent.rhs, hinst, hinst.decl.src, depth + 1, at)
        return _Ref("leaf", "%s::%s" % (hinst.name, ent.name), user=True)

    def _member_chain(self, ref, rest, depth, at):
        for name, args in rest:
            if ref.kind == "class":
                look = self.lookup(ref.inst, "type", name)
                if look.status == "found":
                    ent, hinst, _r = look.hits[0]
                    ref = self._entry_type(ent, hinst, depth)
                    continue
                return self.unk("no member type %s in %s (%s)" % (name, ref.inst.key(), look.status + (
                    ": " + look.why if look.why else "")), look.where or ref.inst.decl.where)
            if ref.kind == "leaf":
                ref = _Ref("leaf", ref.text + "::" + name)
                continue
            return self.unk("member %s of an unresolved type" % name, ref.where or at)
        return ref

    def bases(self, inst):
        """[(Ref, public_inheritance, base text, where)] for the class's base clause."""
        if inst.bases_cache is not None:
            return inst.bases_cache
        d = inst.decl
        out = []
        if d.bases_text:
            code = d.src.code
            for b in split_args(d.bases_text, 0, len(d.bases_text)):
                t = collapse(b)
                if not t:
                    continue
                access = "public" if d.kind == "struct" else "private"
                m = re.match(r"((?:(?:public|protected|private|virtual)\s+)+)", t)
                if m:
                    words = m.group(1).split()
                    for w_ in words:
                        if w_ in ("public", "protected", "private"):
                            access = w_
                    t = t[m.end():]
                at = d.src.where(d.bases_off)
                # a base specifier names types in the enclosing scope; only the class's template parameters are
                # visible there, never its own (or its bases') members
                out.append((self.resolve_text(t, _ParamsOnly(inst), d.src, 0, at), access == "public", t, at))
        inst.bases_cache = out
        return out

    def lookup(self, inst, kind, name, reach=True, depth=0):
        if depth > 30:
            return _Look("blocked", why="base chain too deep", where=inst.decl.where)
        mem = self.members(inst.decl)
        hits = [(e, inst, reach) for e in mem.find(kind, name)]
        usings = [u for u in mem.usings if u[1] == name]
        blocked = None
        for qual, _un, uoff, upub, uextra in usings:
            matched = False
            for ref, pub, text, at in self.bases(inst):
                if ref.kind == "class" and (ref.inst.name == qual.split("::")[-1].split("<")[0].strip()):
                    sub = self.lookup(ref.inst, kind, name, reach and pub and upub, depth + 1)
                    matched = True
                    if sub.status == "found":
                        hits.extend(sub.hits)
                    elif sub.status == "blocked":
                        blocked = sub
            if not matched:
                blocked = _Look("blocked", why="using-declaration of %s::%s names a type that is not a resolved base" % (
                    qual, name), where=inst.decl.src.where(uoff))
        if blocked is not None:
            return blocked
        if hits:
            return _Look("found", hits)
        if mem.macros:
            return _Look("blocked", why="class body invokes macro %s(...) which may declare members" % mem.macros[0][0],
                         where=inst.decl.src.where(mem.macros[0][1]))
        found = []
        for ref, pub, text, at in self.bases(inst):
            if ref.kind != "class":
                return _Look("blocked", why="base '%s' of %s does not resolve (%s)" % (text, inst.name, ref.why), where=at)
            sub = self.lookup(ref.inst, kind, name, reach and pub, depth + 1)
            if sub.status == "blocked":
                return sub
            if sub.status == "found":
                found.append(sub)
        if len(found) > 1:
            ids = set((id(h[0]), id(h[1])) for s in found for h in s.hits)
            if len(ids) > len(found[0].hits):
                return _Look("blocked", why="member '%s' found in several bases of %s (ambiguous)" % (name, inst.name),
                             where=inst.decl.where)
        if found:
            return found[0]
        return _Look("absent")


# --- reading the facts ----------------------------------------------------
def _cell(verdict, detail, where=""):
    return (verdict, detail, where)


class _Tri(object):
    """Three-valued result: value True / False / None (undecidable, with why / where)."""

    def __init__(self, value, detail="", where="", why=""):
        self.value = value
        self.detail = detail
        self.where = where
        self.why = why


def _tri_or(*parts):
    if any(p.value is True for p in parts):
        win = [p for p in parts if p.value is True][0]
        return _Tri(True, win.detail, win.where)
    if all(p.value is False for p in parts):
        return _Tri(False, "; ".join(p.detail for p in parts if p.detail), "")
    bad = [p for p in parts if p.value is None][0]
    return _Tri(None, why=bad.why, where=bad.where)


def _tri_and(*parts):
    if any(p.value is False for p in parts):
        lose = [p for p in parts if p.value is False][0]
        return _Tri(False, lose.detail, lose.where)
    if all(p.value is True for p in parts):
        return _Tri(True, " and ".join(p.detail for p in parts if p.detail), parts[0].where)
    bad = [p for p in parts if p.value is None][0]
    return _Tri(None, why=bad.why, where=bad.where)


# ---- v8: one-way proofs that a spelled vendor type is NOT an arithmetic scalar ---------------------------------------------------
# v7 answered UNDECIDABLE for a lane whose Value spells a vendor type ('dg::logical_tensor', 'ov::Output<ov::Node>') against an
# arithmetic Index: two different spellings, and the vendor definition is not in the tree.  v8 proves "different types" from two
# facts about the SPELLING that the scanned sources show, each cited by file:line in the cell's detail:
#   (a) NESTED-NAME-SPECIFIER: the spelling X is written `X::member` somewhere.  An arithmetic type can never qualify a name.
#       X is compared after the reader's own alias resolution and after namespace-alias expansion (`namespace dg = dnnl::graph;`).
#       Refused when X's last segment is also declared as a namespace, or X's first segment is a template parameter name.
#   (b) MEMBER ACCESS: a variable declared `[const] X [&|*] name` (X also under an unambiguous namespace-scope alias of X) is used
#       as `name.m` / `name->m` in the same function body, and no other declaration of `name` is in that body.
# v9 (two soundness fixes from the peer join's review of v8):
#   * ALIAS SCOPE.  v8 let an alias (`using OvValue = ...;`, `namespace dg = ...;`) name its target in EVERY scanned file once the
#     tree held one definition.  An alias in a .cpp or an anonymous namespace is invisible elsewhere, and a same-spelled `X::member` in
#     another file can name an SDK entity the scan cannot see.  Now an alias spelling counts only at a site that is (1) in the alias's
#     own file, (2) AFTER its single definition (the only definition of that name in the scanned tree, a type alias being a
#     namespace-scope non-template one), and (3) in a file that declares no other entity of that name.  The fully qualified spelling
#     (`dnnl::graph::logical_tensor`, `ov::Output<ov::Node>`) needs no alias and counts in any file.  An alias whose own right-hand
#     side needs an alias that is not visible at the definition names nothing (a chain is followed only through visible links).  What
#     the LANE's spelled type means (the canonical form of the key, `_canon`) is unchanged: it is about the type, not about a use site.
#   * MACROS (rule (b) only).  A region is refused when the variable's name appears anywhere inside the argument list of a function-like
#     macro invocation, bare or not: an identifier the scanned tree `#define`s as a function-like macro, or any all-caps `IDENT(` (SDK
#     macros are not in the tree).  A macro can declare, shadow or hide the name; the text cannot tell.
# A proof can only yield "different types" (False).  It never yields True or HOLDS, and a spelling nothing proves stays UNDECIDABLE.
# (c) there is no template-id proof: a class template declared in the sources is already a user class to _Resolver
# (instantiate -> _Ref.user), which _ref_cmp decides today; an alias template or a vendor template stays unresolved, because an alias
# template may expand to LongType.  The scan stays inside _DefIndex (libnd4j/include/graph/**, the v7 cache-key input set); the
# evidence is indexed once per run (token sets per file, one alias table, one namespace-alias table) and memoised per spelling.
_NS_ALIAS_RAW = re.compile(r"namespace\s+\w+\s*=")
_NS_ALIAS_RE = re.compile(r"\bnamespace\s+(\w+)\s*=\s*([^;{}]+);")
_SPELL_TOK_RE = re.compile(r"[A-Za-z_]\w*|::|[<>,]")
_LIT_RE = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|(?<![\w])'(?:\\.|[^'\\\n])+'")
_NOT_NL_RE = re.compile(r"[^\n]")
_V8_DROP_RE = re.compile(r"(?:sd|graph|kernelspec)::")
_V8_CTRL = frozenset(("for", "if", "while", "switch", "catch"))
_V8_NONDECL = frozenset(("return", "else", "case", "delete", "throw", "new", "co_return", "co_yield", "co_await", "sizeof",
                         "goto", "do", "typeid", "alignof", "noexcept", "decltype", "default", "not", "and", "or"))
_V8_NOT_A_NAME = _V8_NONDECL | frozenset(("const", "volatile", "override", "final", "mutable", "operator", "constexpr",
                                          "static", "auto", "typename", "template", "struct", "class", "enum", "union"))
_V8_QUAL_RE = re.compile(r"(?:const|volatile|noexcept(?:\s*\([^()]*\))?|override|final|mutable|&&|&)(?![A-Za-z_0-9])\s*")
_V8_INIT_ELEM_RE = re.compile(r"(?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*(?:\s*<[^;{}()]*>)?(?:\s*::\s*[A-Za-z_]\w*)*\s*")
_V8_TRAIL_RE = re.compile(r"[^;{}]*?(?=\{)")


def _v8_compact(text):
    """The reader's own spelling normal form (_norm_leaf without the sd/graph/kernelspec drop): no space around :: < > ,"""
    t = re.sub(r"\s*(::|<|>|,)\s*", r"\1", collapse(text))
    return t.lstrip(":")


def _v8_word(s):
    return s[0].isalpha() or s[0] == "_"


def _v8_spelling_regex(text):
    """A regex matching the spelling `text` with any whitespace around its tokens (a space only between two identifiers)."""
    toks = _SPELL_TOK_RE.findall(text)
    parts = []
    for i, t in enumerate(toks):
        if i:
            parts.append(r"\s+" if _v8_word(toks[i - 1]) and _v8_word(t) else r"\s*")
        parts.append(re.escape(t))
    return "".join(parts)


def _v8_word_before(code, i):
    """The identifier that ends just before code[i] (skipping whitespace), or ''."""
    k = i - 1
    while k >= 0 and code[k] in " \t\r\n":
        k -= 1
    e = k + 1
    while k >= 0 and (code[k].isalnum() or code[k] == "_"):
        k -= 1
    return code[k + 1:e]


def _v8_enclosing_open(code, pos):
    """(opener char, offset) of the innermost bracket that is still open at code[pos]; (None, j) when a statement boundary (`;`, or
    a `}` that closes a sibling block) is reached first; ('?', j) when the search limit is reached."""
    depth = 0
    j = pos - 1
    lim = max(0, pos - 6000)
    while j >= lim:
        c = code[j]
        if c in ")]":
            depth += 1
        elif c == "}":
            if depth == 0:
                return None, j
            depth += 1
        elif c in "([{":
            if depth == 0:
                return c, j
            depth -= 1
        elif c == ";" and depth == 0:
            return None, j
        j -= 1
    return "?", j


def _v8_body_after_params(code, k):
    """(open, end) of the function body that follows a parameter list closed just before code[k] (qualifiers, a trailing return
    type and a constructor initialiser list are skipped), else None (a declaration, `= default`, ...)."""
    n = len(code)
    k = skip_ws(code, k, n)
    while True:
        m = _V8_QUAL_RE.match(code, k)
        if not m:
            break
        k = skip_ws(code, m.end(), n)
    if code.startswith("->", k):
        m = _V8_TRAIL_RE.match(code, k + 2)
        if not m:
            return None
        k = m.end()
    elif code.startswith(":", k) and not code.startswith("::", k):
        k = skip_ws(code, k + 1, n)
        while True:
            m = _V8_INIT_ELEM_RE.match(code, k)
            if not m:
                return None
            k = m.end()
            if k >= n or code[k] not in "({":
                return None
            k = skip_ws(code, skip_balanced(code, k), n)
            if code.startswith("...", k):
                k = skip_ws(code, k + 3, n)
            if k < n and code[k] == ",":
                k = skip_ws(code, k + 1, n)
                continue
            break
    if k < n and code[k] == "{":
        return k, skip_balanced(code, k)
    return None


def _v8_decl_like(code, name, lo, hi):
    """Offsets in code[lo:hi] where `name` may be DECLARED (a type or a declarator comma before it).  Deliberately wide: a `a * name`
    product or an `a && name` is counted too, so the caller refuses a body it cannot read as having ONE declaration of the name."""
    out = []
    n = len(code)
    pat = re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])")
    for m in pat.finditer(code, lo, hi):
        s, e = m.start(), m.end()
        j = s - 1
        while j >= 0 and code[j] in " \t\r\n":
            j -= 1
        if j < 0:
            continue
        k = skip_ws(code, e, n)
        nxt = code[k:k + 2]
        if nxt == "::":
            continue
        c = code[j]
        if c == "." or (c == ">" and j > 0 and code[j - 1] == "-") or (c == ":" and j > 0 and code[j - 1] == ":"):
            continue  # `x.name`, `x->name`, `Q::name`: not the variable
        op, oj = _v8_enclosing_open(code, s)
        if op == "[" and nxt[:1] == "=" and nxt != "==":
            out.append(s)  # an init-capture `[name = ...]`
            continue
        if op == "[" and re.search(r"\bauto\s*(?:&&|&)?\s*$", code[max(0, oj - 40):oj]):
            out.append(s)  # a structured binding `auto [a, name]`
            continue
        if op == "(" and c in "(," and nxt[:1] in (",", ")") and re.fullmatch(r"[A-Z][A-Z0-9_]+", _v8_word_before(code, oj)):
            out.append(s)  # a bare argument of an ALL_CAPS macro call, which may declare it
            continue
        if c.isalnum() or c == "_":
            if _v8_word_before(code, s) not in _V8_NONDECL:
                out.append(s)
        elif c == ">":
            out.append(s)
        elif c in "&*":
            q = j
            while q >= 0 and code[q] in "&* \t\r\n":
                q -= 1
            if q >= 0 and (code[q].isalnum() or code[q] == "_" or code[q] == ">") \
                    and _v8_word_before(code, q + 1) not in _V8_NONDECL:
                out.append(s)
        elif c == ",":
            if op is None or op == "{" or op == "?":
                out.append(s)
    return out


_V9_FN_MACRO_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)\(", re.M)
_V9_CALL_RE = re.compile(r"(?<![\w])([A-Za-z_]\w*)[ \t\r\n]*\(")
_V9_ALLCAPS_RE = re.compile(r"(?=[A-Z0-9_]*[A-Z])[A-Z_][A-Z0-9_]*")
# words that may stand in front of a TYPE name without declaring anything called by the type's name
_V9_SPECIFIERS = frozenset(("const", "volatile", "static", "constexpr", "consteval", "constinit", "inline", "extern", "mutable",
                            "register", "thread_local", "typedef", "friend", "virtual", "explicit", "public", "private",
                            "protected", "typename", "operator"))
_V9_DECL_NEXT = ("=", ";", ",", ")", "[", "(", "{")


def _v9_macro_mention(code, name, lo, hi, macros):
    """(macro, offset) of the first function-like macro invocation in code[lo:hi] whose argument list holds `name` as an identifier
    anywhere (bare or not), else None.  A function-like macro invocation is `IDENT(` where IDENT is in `macros` (the identifiers the
    scanned tree #defines as function-like macros) or is all-caps (SDK macros are not in the tree).  A nested invocation is found
    on its own, since the scan resumes after the opening parenthesis."""
    ident = re.compile(r"(?<![\w])" + re.escape(name) + r"(?![\w])")
    for m in _V9_CALL_RE.finditer(code, lo, hi):
        mac = m.group(1)
        if mac not in macros and not _V9_ALLCAPS_RE.fullmatch(mac):
            continue
        op = m.end() - 1
        if ident.search(code, op, skip_balanced(code, op)):
            return mac, m.start(1)
    return None


class _NonScalarProof(object):
    """Proves, from the graph sources only, that a spelled leaf type is not an arithmetic scalar (see the v8 / v9 notes above)."""

    def __init__(self, idx):
        self.idx = idx
        self._memo = {}
        self._nsa = None      # {namespace alias: [(target text, rel, offset)]}
        self._tab = None      # v9: {alias name: [(kind, rel, offset, rhs)]}, kind 'ns' | 'type': EVERY alias definition of the tree
        self._adc = None      # v9: {type alias name: canonical right-hand side as visible at its definition, or None}
        self._oth = {}        # v9: (rel, name, offset) -> does that file declare another entity of the name
        self._fm = None       # v9: the identifiers the scanned tree #defines as function-like macros

    # -- the tables, each built once per run ------------------------------------------------------------------------------
    def _ns_aliases(self):
        if self._nsa is None:
            nsa = {}
            for rel in self.idx.rels:
                if not _NS_ALIAS_RAW.search(self.idx.raw[rel]):
                    continue
                code = self.idx.cache.get_quiet(rel).code
                for m in _NS_ALIAS_RE.finditer(code):
                    nsa.setdefault(m.group(1), []).append((_v8_compact(m.group(2)), rel, m.start()))
            self._nsa = nsa
        return self._nsa

    def _canon(self, text):
        """(canonical spelling, [notes naming the namespace aliases expanded]) or None when a namespace alias is defined to
        different targets (the spelling then names no single type)."""
        t = _v8_compact(text)
        notes = []
        for _ in range(8):
            m = re.match(r"(\w+)::", t)
            al = self._ns_aliases().get(m.group(1)) if m else None
            if not al:
                break
            targets = sorted(set(a[0] for a in al))
            if len(targets) != 1:
                return None
            notes.append("namespace alias %s = %s at %s" % (m.group(1), targets[0],
                                                           self.idx.cache.get_quiet(al[0][1]).where(al[0][2])))
            t = targets[0] + t[m.end() - 2:]
        while True:
            m = _V8_DROP_RE.match(t)
            if not m:
                break
            t = t[m.end():]
        return t, notes

    # -- v9: where an alias is visible ------------------------------------------------------------------------------------
    def _alias_table(self):
        """{name: [(kind, rel, offset, rhs)]} of every namespace alias (`namespace N = rhs;`) and type alias (`using N = rhs;` /
        `typedef rhs N;`, any scope) of the scanned tree.  An alias is usable only when this list holds ONE definition."""
        if self._tab is None:
            tab = {}
            for al, defs in self._ns_aliases().items():
                for target, rel, off in defs:
                    tab.setdefault(al, []).append(("ns", rel, off, target))
            for name, defs in self.idx._alias_defs().items():
                for rel, off, rhs in defs:
                    tab.setdefault(name, []).append(("type", rel, off, rhs))
            self._tab = tab
        return self._tab

    def _def_end(self, rel, off):
        """The offset just after the `;` that ends the alias definition starting at `off`."""
        code = self.idx.cache.get_quiet(rel).code
        k = code.find(";", off)
        return len(code) if k < 0 else k + 1

    def _declares_other(self, rel, name, defoff):
        """Does file `rel` declare an entity called `name` besides the alias defined at `defoff`?  Deliberately wide (a wider net can
        only refuse a proof): a namespace / struct / class / union / enum / template parameter of that name, a using-declaration or a
        typedef that introduces it, or a variable / parameter / function declared with a type in front of the name."""
        key = (rel, name, defoff)
        if key not in self._oth:
            self._oth[key] = self._declares_other_scan(rel, name, defoff)
        return self._oth[key]

    def _declares_other_scan(self, rel, name, defoff):
        _src, code = self._masked(rel)
        n = len(code)
        defend = self._def_end(rel, defoff)
        esc = re.escape(name)
        for m in re.finditer(r"(?<![\w])" + esc + r"(?![\w])", code):
            s, e = m.start(), m.end()
            if defoff <= s < defend:
                continue  # the alias's own definition
            j = s - 1
            while j >= 0 and code[j] in " \t\r\n":
                j -= 1
            c = code[j] if j >= 0 else ""
            if c == "." or c == ":" or (c == ">" and j > 0 and code[j - 1] == "-"):
                continue  # `x.name`, `x->name`, `Q::name`, a label / conditional: a member or a qualified name, not a new entity
            k = skip_ws(code, e, n)
            nxt = code[k:k + 2]
            pw = _v8_word_before(code, s)
            if pw == "namespace" or pw == "using":
                return True
            if pw in ("struct", "class", "union", "enum") and nxt != "::":
                return True
            if pw == "typename" and nxt[:1] != "<" and nxt != "::":
                return True
            declares = nxt[:1] in _V9_DECL_NEXT and nxt != "=="
            if c == "}" and nxt[:1] in (";", ",", "[", "="):
                return True  # `typedef struct {...} name;` / `struct {...} name;`
            if c and (c.isalnum() or c == "_"):
                if declares and pw not in _V9_SPECIFIERS and pw not in _V8_NONDECL:
                    return True  # `T name;` `T name = ..` `T name(..)`: the name is declared with a type in front of it
            elif c in ("&", "*", ">") and declares:
                q = j
                while q >= 0 and code[q] in "&* \t\r\n":
                    q -= 1
                if q >= 0 and (code[q].isalnum() or code[q] in "_>") and _v8_word_before(code, q + 1) not in _V8_NONDECL:
                    return True
        if re.search(r"\busing\s+(?!namespace\b)(?:typename\s+)?[\w:<>,\s]*?::\s*" + esc + r"\s*;", code):
            return True  # a using-declaration `using Q::name;`
        for m in re.finditer(r"\btypedef\b[^;{}]*?(?<![\w:.])" + esc + r"\s*[;,\[]", code):
            if not (defoff <= m.start() < defend):
                return True  # another typedef that introduces the name
        return False

    def _visible(self, name, rel, off):
        """Is the alias `name` visible at offset `off` of file `rel`?  Only when it has ONE definition in the scanned tree, that
        definition is in `rel` and ends at or before `off`, a type alias is a namespace-scope non-template one, and `rel` declares
        no other entity of that name."""
        defs = self._alias_table().get(name)
        if defs is None or len(defs) != 1:
            return False
        kind, drel, doff, _rhs = defs[0]
        if drel != rel or off < self._def_end(drel, doff):
            return False
        if kind == "type":
            als = self.idx.aliases(name)
            if len(als) != 1 or als[0][3]:
                return False
        return not self._declares_other(drel, name, doff)

    def _canon_at(self, text, rel, off, depth=0):
        """The canonical spelling (namespace aliases and type aliases expanded, sd:: / graph:: / kernelspec:: dropped) of `text` as
        WRITTEN at offset `off` of file `rel`: an alias in the leading name counts only where it is visible there; None when
        it is not (the text then names nothing the scan can resolve)."""
        if depth > 8:
            return None
        t = _v8_compact(text)
        m = re.match(r"([A-Za-z_]\w*)(?=::|<|$)", t)
        if m is not None and m.group(1) in self._alias_table():
            seg = m.group(1)
            if not self._visible(seg, rel, off):
                return None
            _kind, drel, doff, rhs = self._alias_table()[seg][0]
            inner = self._canon_at(rhs, drel, doff, depth + 1)
            if inner is None:
                return None
            t = inner + t[m.end():]
        while True:
            m = _V8_DROP_RE.match(t)
            if not m:
                break
            t = t[m.end():]
        return t

    def _alias_canon(self):
        """{type alias name: canonical right-hand side as visible at its definition (None: not resolvable there)} for every type alias
        that has a single definition in the tree."""
        if self._adc is None:
            adc = {}
            for name, defs in self._alias_table().items():
                if len(defs) == 1 and defs[0][0] == "type":
                    adc[name] = self._canon_at(defs[0][3], defs[0][1], defs[0][2])
            self._adc = adc
        return self._adc

    def _variants(self, canon):
        """The ALIAS spellings of `canon`: [(spelling, name, kind, rel, offset, rhs)].  A namespace alias whose target is `canon` or a
        namespace that holds it gives `alias::rest`; a type alias whose right-hand side canonicalises (where it is written) to `canon` gives
        its name.  Each has ONE definition in the tree; each counts only in its own file after its definition (see _visible)."""
        out = []
        for al in sorted(self._ns_aliases()):
            defs = self._alias_table().get(al, ())
            if len(defs) != 1 or defs[0][0] != "ns":
                continue
            _kind, rel, off, rhs = defs[0]
            tc = self._canon_at(rhs, rel, off)
            if tc is not None and (canon == tc or canon.startswith(tc + "::")):
                out.append((al + canon[len(tc):], al, "ns", rel, off, rhs))
        adc = self._alias_canon()
        for name in sorted(adc):
            if adc[name] != canon:
                continue
            als = self.idx.aliases(name)
            if len(als) != 1 or als[0][3]:
                continue
            _kind, rel, off, rhs = self._alias_table()[name][0]
            out.append((name, name, "type", rel, off, rhs))
        return out

    # -- spelling guards --------------------------------------------------------------------------------------------------
    def _is_template_param(self, name):
        pat = re.compile(r"\b(?:typename|class)\s*(?:\.\.\.)?\s*" + re.escape(name) + r"\s*(?:[,>=]|\.\.\.)")
        return any(pat.search(self.idx.raw[rel]) for rel in self.idx.rels_with(name))

    def _is_namespace(self, name):
        pat = re.compile(r"\bnamespace\s+(?:\w+\s*::\s*)*" + re.escape(name) + r"\b")
        return any(pat.search(self.idx.raw[rel]) for rel in self.idx.rels_with(name))

    def _candidates(self, canon, avars):
        """The files (index order) that can hold a site: the files holding the rarest identifier of the fully qualified spelling,
        plus the own file of each alias spelling (an alias counts nowhere else)."""
        want = set(av[3] for av in avars)
        toks = [t for t in _SPELL_TOK_RE.findall(canon) if _v8_word(t)]
        if toks:
            best = min(toks, key=lambda t: (len(self.idx.rels_with(t)), t))
            want.update(self.idx.rels_with(best))
        return [rel for rel in self.idx.rels if rel in want]

    def _file_alts(self, rel, canon, avars):
        """(alternation text, [(group name, alias variant, end of its definition)]) of the spellings that count in file `rel`: the fully
        qualified one anywhere, and each alias spelling whose own file is `rel` and which `rel` declares no other entity of (a site
        must still lie after the definition: the caller compares the group's start with the definition end)."""
        parts = [_v8_spelling_regex(canon)]
        groups = []
        for i, av in enumerate(avars):
            if av[3] != rel or self._declares_other(rel, av[1], av[4]):
                continue
            self.idx.cache.get(rel)  # the alias's file decides the answer: list it (the join's `inputs`)
            g = "al%d" % i
            parts.append("(?P<%s>%s)" % (g, _v8_spelling_regex(av[0])))
            groups.append((g, av, self._def_end(rel, av[4])))
        return "|".join(sorted(parts, key=len, reverse=True)), groups

    @staticmethod
    def _alias_hit(m, groups):
        """[] for a match of the fully qualified spelling, [alias variant] for a match of an alias spelling after its definition,
        None for a match of an alias spelling before its definition end (it names nothing yet)."""
        for g, av, dend in groups:
            if m.group(g) is not None:
                return [av] if m.start(g) >= dend else None
        return []

    def _fn_macros(self):
        """The identifiers the scanned tree #defines as function-like macros (`#define NAME(`), any case, any file."""
        if self._fm is None:
            fm = set()
            for rel in self.idx.rels:
                raw = self.idx.raw[rel]
                if "define" in raw:
                    fm.update(m.group(1) for m in _V9_FN_MACRO_RE.finditer(raw))
            self._fm = fm
        return self._fm

    def _masked(self, rel):
        src = self.idx.cache.get_quiet(rel)
        m = getattr(src, "_v8_masked", None)
        if m is None:
            m = _LIT_RE.sub(lambda mo: _NOT_NL_RE.sub(" ", mo.group(0)), src.code)
            src._v8_masked = m
        return src, m

    # -- the proofs -------------------------------------------------------------------------------------------------------
    def not_scalar(self, ref):
        """(detail citing file:line, "file:line") when the leaf `ref` is proven not to be an arithmetic scalar, else None."""
        key = ref.key()
        if key not in self._memo:
            self._memo[key] = self._prove(key)
        return self._memo[key]

    def _prove(self, key):
        toks = _SPELL_TOK_RE.findall(key or "")
        if not toks or re.sub(r"\s+", "", key) != "".join(toks):
            return None  # `Foo*`, `Foo&`, a literal template argument, ...: not a plain spelled type
        if any(t in _BUILTIN_WORDS or t in _ARITH for t in toks):
            return None
        c = self._canon(key)
        if c is None:
            return None
        canon, notes = c
        first = re.match(r"[A-Za-z_]\w*", canon)
        if first is None or self._is_template_param(first.group(0)):
            return None
        last = canon.rpartition("::")[2]
        if re.fullmatch(r"[A-Za-z_]\w*", last) and self._is_namespace(last):
            return None
        avars = self._variants(canon)
        cands = self._candidates(canon, avars)
        hit = self._nns(canon, avars, cands)
        if hit is not None:
            rel, src, off, text, used = hit
            self.idx.cache.get(rel)  # list the cited file in SourceCache.files (the join's `inputs`)
            where = src.where(off)
            return self._finish("'%s' is not an arithmetic type: `%s` at %s uses it as a nested-name-specifier, which an "
                                "arithmetic type cannot be" % (key, text, where), where, notes, used)
        hit = self._member_access(canon, avars, cands)
        if hit is not None:
            rel, src, off, decl, name, urel, usrc, uoff, use, used = hit
            self.idx.cache.get(rel)
            self.idx.cache.get(urel)
            why = "'%s' is not an arithmetic type: `%s` is declared `%s` at %s and used as `%s` at %s in the same function " \
                  "body, with no other declaration of `%s` in it (an arithmetic type has no members)" % (
                      key, name, decl, src.where(off), use, usrc.where(uoff), name)
            return self._finish(why, usrc.where(uoff), notes, used)
        return None

    def _finish(self, why, where, notes, used):
        """`notes` say how the lane's spelling canonicalised (a namespace alias); `used` are the alias spellings the cited site is
        written with (each visible there, see _visible)."""
        extra = list(notes)
        for _spelling, name, kind, rel, off, rhs in used:
            where_def = self.idx.cache.get_quiet(rel).where(off)
            note = ("namespace alias %s = %s at %s" % (name, _v8_compact(rhs), where_def)) if kind == "ns" else \
                   ("type alias %s = %s at %s" % (name, collapse(rhs), where_def))
            if note not in extra:
                extra.append(note)
        if extra:
            why += " (" + "; ".join(extra) + ")"
        return why, where

    def _nns(self, canon, avars, cands):
        """The first `X::member` site (index order) written with the fully qualified spelling, or with an alias spelling that is
        visible there."""
        for rel in cands:
            alts, groups = self._file_alts(rel, canon, avars)
            if not re.search(r"(?:%s)\s*::\s*[A-Za-z_~]" % alts, self.idx.raw[rel]):
                continue
            src, code = self._masked(rel)
            pat = re.compile(r"(?<![\w:.])(?:::\s*)?(?:(?:sd|graph|kernelspec)\s*::\s*)*(?:%s)\s*::\s*(?=[A-Za-z_~])" % alts)
            for m in pat.finditer(code):
                used = self._alias_hit(m, groups)
                if used is None:
                    continue
                mm = re.compile(r"[A-Za-z_~]\w*").match(code, m.end())
                return rel, src, m.start(), collapse(code[m.start():mm.end()]), used
        return None

    def _member_access(self, canon, avars, cands):
        """The first declaration `[const] X [&|*] name` (index order) of a variable whose members are used in the same function body,
        X written with the fully qualified spelling or with an alias spelling visible there; refused for a body in which `name`
        has a second declaration, or appears in the argument list of a function-like macro invocation."""
        for rel in cands:
            alts, groups = self._file_alts(rel, canon, avars)
            if not re.search(r"(?:%s)" % alts, self.idx.raw[rel]):
                continue
            src, code = self._masked(rel)
            pat = re.compile(r"(?<![\w:.])(?:(?:const|volatile)\s+)*(?:::\s*)?(?:(?:sd|graph|kernelspec)\s*::\s*)*(?:%s)\s*"
                             r"(?:(?:const|volatile)\b\s*)*(?:&&|&|\*)?\s*(?:(?:const|volatile)\b\s*)*(?P<nm>[A-Za-z_]\w*)\s*"
                             r"(?=[=;,){(]|:(?!:))" % alts)
            for m in pat.finditer(code):
                used = self._alias_hit(m, groups)
                if used is None:
                    continue
                name = m.group("nm")
                if name in _V8_NOT_A_NAME:
                    continue
                off = m.start("nm")
                reg = self._regions(src, code, off)
                if reg is None:
                    continue
                cl, ch, uh = reg
                if _v8_decl_like(code, name, cl, ch) != [off]:
                    continue
                if _v9_macro_mention(code, name, cl, ch, self._fn_macros()) is not None:
                    continue
                um = re.compile(r"(?<![\w.>:])" + re.escape(name) + r"\s*(?:\.|->)\s*([A-Za-z_]\w*)").search(
                    code, off + len(name), uh)
                if um is None:
                    continue
                return (rel, src, off, collapse(code[m.start():m.end()]), name, rel, src, um.start(),
                        collapse(code[um.start():um.end()]), used)
        return None

    def _regions(self, src, code, off):
        """(check lo, check hi, use hi) for the declaration whose name starts at `off`: the range that must hold ONE declaration of
        the name, and the end of the range in which the name is in scope; None when the declaration is neither a function parameter
        nor a block-local variable of a function body that the text lets us read."""
        op, oj = _v8_enclosing_open(code, off)
        n = len(code)
        if op == "(":
            close = skip_balanced(code, oj)
            if _v8_word_before(code, oj) in _V8_CTRL:
                k = skip_ws(code, close, n)
                hi = skip_balanced(code, k) if k < n and code[k] == "{" else find_statement_end(code, k, n)
                return oj, hi, hi
            body = _v8_body_after_params(code, close)
            if body is None:
                return None
            return oj, body[1], body[1]
        if op is None or op == "{":
            inner = None
            outer = None
            for o, c, kind, _nm in _brace_spans(src):
                if o < off < c:
                    if inner is None or o > inner[0]:
                        inner = (o, c, kind)
                    if kind == "other" and (outer is None or o < outer[0]):
                        outer = (o, c)
            if inner is None or inner[2] != "other" or outer is None:
                return None
            return outer[0], outer[1], inner[1]
        return None


# ---------------------------------------------------------------------------
# nativeArtifactFoldOrder(): the value each chip's native artifact takes (v10, T2)
#
# KernelLaneTables.h selects the artifact fold order with a preprocessor condition over the macros an artifact's build stamps
# (`defined(SD_CUDA) || (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)`).  Which chip's artifact takes
# which arm is a fact of those build files, so it is READ there, never listed here.  libnd4j/CMakeLists.txt chooses the chip by one
# option in two chains: the identity chain (`if(SD_TPU) ... add_compile_definitions(SD_TPU=1) elseif(SD_VULKAN) ... else()`) and the
# chain that calls the chip's `setup_<chip>_build()`, whose body stamps the chip's own compile definitions (`add_compile_definitions`,
# `target_compile_definitions`); the `else()` of the identity chain is the cpu artifact.  A guard macro the chip's build stamps
# unconditionally is defined (with its value); one no stamp of any chip applies to is undefined; one only a conditional stamp or an
# unattributed stamp (a definition in a function the chains do not call by name) could define is undecided.  A guard the three-valued
# evaluation cannot decide leaves that chip's value None (a named condition downstream): never a guess.
# ---------------------------------------------------------------------------
ARTIFACT_CHIPS = ("cpu", "cuda", "tpu", "hexagon", "vulkan", "levelzero")
CMAKE_TOP_REL = "libnd4j/CMakeLists.txt"
CMAKE_MODULES_REL = "libnd4j/cmake"
# the CMake option that selects each chip's native artifact (the chip names are coverage_join.CHIPS)
CHIP_OPTION = {"cuda": "SD_CUDA", "tpu": "SD_TPU", "hexagon": "SD_HEXAGON", "vulkan": "SD_VULKAN",
               "levelzero": "SD_LEVEL_ZERO"}
_CMAKE_CMD = re.compile(r"(?m)^[ \t]*([A-Za-z_]\w*)[ \t]*\(")
_CMAKE_STAMPS = ("add_compile_definitions", "target_compile_definitions", "add_definitions")
_CMAKE_VISIBILITY = frozenset(("PUBLIC", "PRIVATE", "INTERFACE"))
_CMAKE_DEFINITION = re.compile(r"^(?:-D)?([A-Za-z_]\w*)(?:=(.*))?$")
_CMAKE_BUILD_CALL = re.compile(r"setup_\w+_build")
_CHIP_STAMPS = {}


def _cmake_code(raw):
    """CMake text with every `#` comment blanked (offsets and lines kept); a `#` inside a quoted argument is not a comment."""
    out = []
    for line in raw.split("\n"):
        quoted = False
        cut = len(line)
        for i, ch in enumerate(line):
            if ch == '"':
                quoted = not quoted
            elif ch == "#" and not quoted:
                cut = i
                break
        out.append(line[:cut] + " " * (len(line) - cut))
    return "\n".join(out)


def _cmake_commands(code):
    """[(lower-case command name, argument text, offset)] of every command that starts a line (comment-stripped `code`)."""
    out = []
    pos = 0
    while True:
        m = _CMAKE_CMD.search(code, pos)
        if m is None:
            return out
        end = skip_balanced(code, m.end() - 1)
        out.append((m.group(1).lower(), code[m.end():end - 1], m.start()))
        pos = end


def read_chip_stamps(repo):
    """The compile definitions each chip's build stamps, READ from libnd4j/CMakeLists.txt and libnd4j/cmake/*.cmake (see the
    section comment).  {"chips": {chip: {macro: {"value": text or None, "where": "file:line", "unconditional": bool}}},
    "global": {macro: {"value", "where"}} (an unconditional top-level definition of CMakeLists.txt: every chip),
    "unattributed": {macro: ["file:line"]}, "buildFunctions": {function: chip}, "files": [rel]}.  A tree without CMakeLists.txt is
    a LocatorError."""
    repo = os.path.abspath(repo)
    if repo in _CHIP_STAMPS:
        return _CHIP_STAMPS[repo]
    files = [CMAKE_TOP_REL]
    base = os.path.join(repo, CMAKE_MODULES_REL)
    if os.path.isdir(base):
        files += ["%s/%s" % (CMAKE_MODULES_REL, n) for n in sorted(os.listdir(base)) if n.endswith(".cmake")]
    option_chip = dict((v, k) for k, v in CHIP_OPTION.items())
    stamps = []
    calls = []
    read = []
    for rel in files:
        path = os.path.join(repo, rel)
        if not os.path.isfile(path):
            if rel == CMAKE_TOP_REL:
                raise LocatorError("%s: file not found" % rel)
            continue
        _note_read(path)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        read.append(rel)
        stack = []
        for name, args, off in _cmake_commands(_cmake_code(raw)):
            where = "%s:%d" % (rel, raw.count("\n", 0, off) + 1)
            cond = " ".join(args.split())
            if name == "if":
                stack.append({"kind": "if", "branch": cond, "seen": [cond]})
            elif name == "elseif" and stack and stack[-1]["kind"] == "if":
                stack[-1]["branch"] = cond
                stack[-1]["seen"].append(cond)
            elif name == "else" and stack and stack[-1]["kind"] == "if":
                stack[-1]["branch"] = "<else>"
            elif name in ("foreach", "while", "macro"):
                stack.append({"kind": "other"})
            elif name == "function":
                stack.append({"kind": "function", "name": (cond.split() or [""])[0]})
            elif name in ("endif", "endfunction", "endforeach", "endwhile", "endmacro") and stack:
                want = {"endif": "if", "endfunction": "function"}.get(name, "other")
                if stack[-1]["kind"] == want:
                    stack.pop()
            elif name in _CMAKE_STAMPS or _CMAKE_BUILD_CALL.fullmatch(name):
                fn_at = max([i for i, fr in enumerate(stack) if fr["kind"] == "function"], default=-1)
                scope = [fr for fr in stack[fn_at + 1:] if fr["kind"] == "if"]
                function = stack[fn_at]["name"] if fn_at >= 0 else None
                if name in _CMAKE_STAMPS:
                    toks = [t.strip('"') for t in args.split()]
                    if name == "target_compile_definitions":
                        toks = toks[1:]
                    for t in toks:
                        m = None if t in _CMAKE_VISIBILITY else _CMAKE_DEFINITION.match(t)
                        if m:
                            stamps.append({"macro": m.group(1), "value": m.group(2), "where": where, "file": rel,
                                           "function": function, "ifs": [fr["branch"] for fr in scope],
                                           "seen": [fr["seen"] for fr in scope]})
                else:
                    calls.append({"function": name, "caller": function, "ifs": [fr["branch"] for fr in scope]})
    # the chain that calls the chip's build function names the chip by its option
    build_functions = {}
    for c in calls:
        if c["caller"] is None and len(c["ifs"]) == 1 and c["ifs"][0] in option_chip:
            build_functions[c["function"]] = option_chip[c["ifs"][0]]
    chips = dict((chip, {}) for chip in ARTIFACT_CHIPS)
    glob = {}
    unattributed = {}
    for s in stamps:
        chip = None
        unconditional = True
        if s["function"] is None and s["file"] == CMAKE_TOP_REL and not s["ifs"]:
            glob.setdefault(s["macro"], {"value": s["value"], "where": s["where"]})
            continue
        if s["function"] is None and s["file"] == CMAKE_TOP_REL and len(s["ifs"]) == 1:
            if s["ifs"][0] in option_chip:
                chip = option_chip[s["ifs"][0]]
            elif s["ifs"][0] == "<else>" and all(b in option_chip for b in s["seen"][0]):
                chip = "cpu"
        elif s["function"] in build_functions:
            chip = build_functions[s["function"]]
            unconditional = not s["ifs"]
        if chip is None:
            unattributed.setdefault(s["macro"], []).append(s["where"])
            continue
        cur = chips[chip].get(s["macro"])
        if cur is None or (unconditional and not cur["unconditional"]):
            chips[chip][s["macro"]] = {"value": s["value"], "where": s["where"], "unconditional": unconditional}
    out = {"chips": chips, "global": glob, "unattributed": unattributed, "buildFunctions": build_functions, "files": read}
    _CHIP_STAMPS[repo] = out
    return out


def _stamp_value(text):
    """The integer a compile definition's value is in an `#if` (`-DX` is 1, true / false are 1 / 0), or None."""
    if text is None:
        return 1
    text = text.strip()
    if text in ("true", "ON", "TRUE"):
        return 1
    if text in ("false", "OFF", "FALSE"):
        return 0
    return int(text) if re.fullmatch(r"-?\d+", text) else None


def chip_macro_state(stamps, chip, macro):
    """(defined, value): whether the native artifact of `chip` defines `macro` -- True (an unconditional stamp of the chip's build or
    a global one), False (no stamp can apply: only other chips' stamps name it), None (only a conditional stamp of the chip, or an
    unattributed stamp, could define it) -- and its integer value (None when unknown)."""
    own = stamps["chips"][chip].get(macro)
    if own is not None:
        return (True, _stamp_value(own["value"])) if own["unconditional"] else (None, None)
    if macro in stamps["global"]:
        return True, _stamp_value(stamps["global"][macro]["value"])
    if macro in stamps["unattributed"]:
        return None, None
    return False, None


_GUARD_TOKEN = re.compile(r"\s*(\|\||&&|[()!]|defined\b|[A-Za-z_]\w*|\d+)")


def _guard_and(values):
    return False if any(v is False for v in values) else (None if any(v is None for v in values) else True)


def _guard_or(values):
    return True if any(v is True for v in values) else (None if any(v is None for v in values) else False)


def eval_artifact_guard(expr, state):
    """True / False / None of one `#if` condition built from defined(X) / defined X / X / integer literals joined by `!`, `&&`,
    `||` and parentheses (three-valued: `False && None` is False, `True || None` is True).  state(name) -> (defined True | False |
    None, integer value | None).  A token outside that grammar raises _Undecidable: the guard is not read, never guessed."""
    text = expr.strip()
    toks = []
    pos = 0
    while pos < len(text):
        m = _GUARD_TOKEN.match(text, pos)
        if m is None:
            raise _Undecidable("the artifact condition `%s` holds a token outside defined / identifiers / ! && || () at: %s" % (
                expr, text[pos:pos + 24]))
        toks.append(m.group(1))
        pos = m.end()
    at = [0]

    def peek():
        return toks[at[0]] if at[0] < len(toks) else None

    def take():
        if at[0] >= len(toks):
            raise _Undecidable("the artifact condition `%s` ends inside an expression" % expr)
        at[0] += 1
        return toks[at[0] - 1]

    def expect(tok):
        if take() != tok:
            raise _Undecidable("the artifact condition `%s` is malformed (expected %s)" % (expr, tok))

    def parse_or():
        vals = [parse_and()]
        while peek() == "||":
            take()
            vals.append(parse_and())
        return _guard_or(vals)

    def parse_and():
        vals = [parse_not()]
        while peek() == "&&":
            take()
            vals.append(parse_not())
        return _guard_and(vals)

    def parse_not():
        if peek() == "!":
            take()
            v = parse_not()
            return None if v is None else not v
        return parse_primary()

    def parse_primary():
        t = take()
        if t == "(":
            v = parse_or()
            expect(")")
            return v
        if t == "defined":
            if peek() == "(":
                take()
                name = take()
                expect(")")
            else:
                name = take()
            return state(name)[0]
        if t.isdigit():
            return int(t) != 0
        if t in ("&&", "||", ")", "!"):
            raise _Undecidable("the artifact condition `%s` is malformed at %s" % (expr, t))
        defined, value = state(t)
        if defined is False:
            return False
        if defined is True and value is not None:
            return value != 0
        return None

    result = parse_or()
    if at[0] != len(toks):
        raise _Undecidable("the artifact condition `%s` has trailing tokens: %s" % (expr, " ".join(toks[at[0]:])))
    return result


def artifact_fold_by_chip(repo, guard, if_value, else_value):
    """({chip: if_value | else_value | None}, {chip: why None}): the value of nativeArtifactFoldOrder() in each chip's native
    artifact, `guard` evaluated over the macros the chip's build stamps (read_chip_stamps)."""
    stamps = read_chip_stamps(repo)
    table = {}
    undecided = {}
    for chip in ARTIFACT_CHIPS:
        value = eval_artifact_guard(guard, lambda name, _c=chip: chip_macro_state(stamps, _c, name))
        table[chip] = if_value if value is True else (else_value if value is False else None)
        if value is None:
            reads = sorted(set(n for n in re.findall(r"[A-Za-z_]\w*", guard) if n != "defined" and
                               chip_macro_state(stamps, chip, n)[0] is None))
            undecided[chip] = ("%s is stamped only conditionally or by a definition the build chains do not attribute to a chip" %
                               ", ".join(reads or ["a guard macro"]))
    return table, undecided


def read_artifact_fold(repo):
    """The value of nativeArtifactFoldOrder() in each chip's native artifact, as the lane-facts reader decides it (_LaneReader
    .artifact_fold) for a reader that has only the repository: {"guard", "ifValue", "elseValue", "where", "chips": {chip: value |
    None}, "undecided": {chip: why}}.  _Undecidable when the function, its condition or the chip build files cannot be read."""
    tag, if_value, else_value, where, guard, chips, undecided = _LaneReader(repo).artifact_fold()
    return {"guard": guard, "ifValue": if_value, "elseValue": else_value, "where": where, "chips": dict(chips),
            "undecided": dict(undecided)}


class _LaneReader(object):
    def __init__(self, repo):
        self.repo = os.path.abspath(repo)
        self.idx = _DefIndex(self.repo)
        self.res = _Resolver(self.idx)
        self._nsp = None  # v8: the non-scalar proofs (built on first use)
        self._folds = {}
        self._cur = "foldOrder"  # the LaneTableTraits member the traits evaluator currently tracks
        self._pvals = {}  # v4: integer values of the parameters of the traits function being evaluated (from its call)
        self._runtime = False  # v5: a non-literal member value is a RUNTIME value (TRAIT_ facts), not an UNDECIDABLE one
        self._art = None
        self._chunk = None
        self._ihw = None
        self._regs = None

    # ---- member tests, one per central trait --------------------------------
    def _guard_msg(self, ent):
        cur = ent.src.guard_at(ent.off)
        return " && ".join(cur) if cur else "?"

    def bool_member(self, inst, name):
        """Lane::NAME as the traits use it: ('true'|'false', where, detail) / ('absent', '', detail) / raises."""
        look = self.res.lookup(inst, "var", name)
        if look.status == "blocked":
            raise _Undecidable("lookup of member '%s' in %s is blocked: %s" % (name, inst.name, look.why), look.where)
        if look.status == "absent":
            return ("absent", "", "no member %s in %s or its bases" % (name, inst.key()))
        if len(look.hits) != 1:
            raise _Undecidable("member '%s' of %s is declared %d times" % (name, inst.name, len(look.hits)),
                               look.hits[1][0].where)
        ent, hinst, reach = look.hits[0]
        if ent.extra_guard:
            raise _Undecidable("member '%s' is declared under preprocessor condition(s) %s" % (name, self._guard_msg(ent)),
                               ent.where)
        if not (ent.public and reach):
            return ("absent", ent.where, "member %s is declared but not public (SFINAE detection fails)" % name)
        if "static" not in ent.specs or not ({"constexpr", "const"} & ent.specs):
            raise _Undecidable("member '%s' is not a static constexpr data member; Lane::%s in a constant expression is "
                               "ill-formed" % (name, name), ent.where)
        val = collapse(ent.init or "")
        if val in ("true", "1"):
            return ("true", ent.where, "static constexpr %s = %s in %s" % (name, val, hinst.key()))
        if val in ("false", "0"):
            return ("false", ent.where, "static constexpr %s = %s in %s" % (name, val, hinst.key()))
        raise _Undecidable("static constexpr %s is initialised with '%s', not a bool literal" % (name, val[:60]),
                           ent.where)

    def nested_type(self, inst, name):
        look = self.res.lookup(inst, "type", name)
        if look.status == "blocked":
            raise _Undecidable("lookup of type '%s' in %s is blocked: %s" % (name, inst.name, look.why), look.where)
        if look.status == "absent":
            return ("absent", "", "no member type %s in %s or its bases" % (name, inst.key()))
        ent, hinst, reach = look.hits[0]
        if ent.extra_guard:
            raise _Undecidable("member type '%s' is declared under preprocessor condition(s) %s" % (name,
                               self._guard_msg(ent)), ent.where)
        if not (ent.public and reach):
            return ("absent", ent.where, "member type %s is declared but not public" % name)
        return ("present", ent.where, "%s %s declared in %s" % ("struct" if ent.kind == "nested" else "alias",
                                                              name, hinst.key()))

    def lane_type(self, inst, name):
        look = self.res.lookup(inst, "type", name)
        if look.status == "blocked":
            return _Ref("unk", why="lookup of type '%s' blocked: %s" % (name, look.why), where=look.where)
        if look.status == "absent":
            return _Ref("unk", why="no member type '%s' in %s" % (name, inst.key()), where=inst.decl.where)
        ent, hinst, _r = look.hits[0]
        if ent.extra_guard:
            return _Ref("unk", why="type '%s' is declared under a preprocessor condition" % name, where=ent.where)
        return self.res._entry_type(ent, hinst, 0)

    def _ref_cmp(self, a, b):
        ka, kb = a.key(), b.key()
        if ka is None:
            return None, a.why, a.where
        if kb is None:
            return None, b.why, b.where
        if ka == kb:
            return True, "", ""
        if a.user or b.user:
            return False, "", ""
        # a standard-library class (std::string, std::vector<...>) is never an arithmetic scalar type
        for p, q in ((ka, kb), (kb, ka)):
            if p in _ARITH and q.startswith("std::") and q not in _ARITH:
                return False, "", ""
        # v8: a spelled vendor type that the sources use as a nested-name-specifier, or as the declared type of a variable
        # whose members are accessed, is not an arithmetic scalar (see _NonScalarProof; it only ever proves "different")
        for p, q, qref in ((ka, kb, b), (kb, ka, a)):
            if p in _ARITH and q not in _ARITH and qref.kind == "leaf" and not qref.user:
                if self._nsp is None:
                    self._nsp = _NonScalarProof(self.idx)
                proof = self._nsp.not_scalar(qref)
                if proof is not None:
                    return False, proof[0], proof[1]
        return None, "'%s' and '%s' are different spellings that the text cannot prove to be different types" % (ka, kb), \
            a.where or b.where

    def _param_ok(self, ptext, spec, ent, hinst, lane):
        """'yes' / 'no' / ('unk', why)."""
        at = ent.where
        if ent.templ:
            return ("unk", "a member template: its parameter types are deduced, the text does not decide the call")
        pt = _param_type(ptext)
        if re.search(r"\bauto\b", pt):
            return ("unk", "parameter type '%s' is deduced" % pt)
        pt, binds = _strip_ref(pt, rvalue_ok=(spec[0] == "int"))
        if not binds:
            return "no"
        segs, suffix = _parse_segs(pt)
        if segs is None:
            return ("unk", "parameter type '%s' cannot be parsed" % pt)
        kind = spec[0]
        src = hinst.decl.src
        if kind in ("int", "enum", "value"):
            if suffix == "*":
                return "no"
            ref = self.res.resolve_text(pt, hinst, src, 0, at)
            if kind == "int":
                if ref.kind == "leaf" and ref.text in _ARITH and not suffix.replace("&", ""):
                    return "yes"
                if ref.user:
                    return "no"
                if ref.kind == "unk":
                    return ("unk", ref.why)
                return ("unk", "parameter type '%s' is not a known arithmetic type" % ref.show())
            if kind == "enum":
                if ref.kind == "unk":
                    return ("unk", ref.why)
                if ref.show() == spec[1] or ref.show().endswith("::" + spec[1]):
                    return "yes"
                if ref.user or ref.text in _ARITH:
                    return "no"
                return ("unk", "parameter type '%s' vs %s" % (ref.show(), spec[1]))
            r, why, w = self._ref_cmp(ref, lane["Value"])
            return "yes" if r is True else ("no" if r is False else ("unk", why))
        if kind in ("vec",):
            if not (len(segs) >= 1 and segs[-1][0] == "vector" and segs[-1][1] and len(segs[-1][1]) == 1):
                return "no" if segs[-1][0] != "vector" else ("unk", "std::vector with an allocator")
            elem = self.res.resolve_text(segs[-1][1][0], hinst, src, 0, at)
            r, why, w = self._ref_cmp(elem, lane[spec[1]])
            return "yes" if r is True else ("no" if r is False else ("unk", why))
        if kind == "fn":
            if not (segs[-1][0] == "function" and segs[-1][1] and len(segs[-1][1]) == 1):
                return "no"
            sig = collapse(segs[-1][1][0])
            m = re.match(r"(.+?)\s*\((.*)\)$", sig)
            if not m:
                return ("unk", "std::function signature '%s' is not R(Args)" % sig)
            retsegs, retsfx = _parse_segs(m.group(1))
            if retsegs is None or not (retsegs[-1][0] == "vector" and retsegs[-1][1] and len(retsegs[-1][1]) == 1):
                return "no"
            elem = self.res.resolve_text(retsegs[-1][1][0], hinst, src, 0, at)
            r, why, w = self._ref_cmp(elem, lane["Value"])
            if r is None:
                return ("unk", why)
            if r is False:
                return "no"
            ps = split_args(m.group(2), 0, len(m.group(2)))
            if len(ps) != 1:
                return "no"
            pref = self.res.resolve_text(ps[0], hinst, src, 0, at)
            if pref.kind == "leaf" and pref.text in _ARITH:
                return "yes"
            if pref.kind == "unk":
                return ("unk", pref.why)
            return "no"
        return ("unk", "unknown parameter spec")

    def callable_member(self, inst, name, specs, lane, const_object=False):
        """Does `lane.NAME(<specs>)` compile as the SFINAE trait states it?  -> _Tri."""
        look = self.res.lookup(inst, "func", name)
        if look.status == "blocked":
            return _Tri(None, why="lookup of member function '%s' in %s is blocked: %s" % (name, inst.name, look.why),
                        where=look.where)
        if look.status == "absent":
            return _Tri(False, "no member function %s in %s or its bases" % (name, inst.key()))
        verdicts = []
        sigs = []
        for ent, hinst, reach in look.hits:
            sig = "%s(%s)%s [%s]" % (ent.name, ", ".join(collapse(p) for p in ent.params),
                                     " const" if "const" in ent.quals else "", ent.where)
            sigs.append(sig)
            n = len(specs)
            total = len(ent.params)
            required = len([p for p in ent.params if _top_level_eq(collapse(p)) < 0])
            if ent.tail == "delete":
                verdicts.append(("no", "deleted"))
                continue
            if not (required <= n <= total):
                verdicts.append(("no", "takes %d..%d parameters, the trait passes %d" % (required, total, n)))
                continue
            if const_object and "const" not in ent.quals and "static" not in (ent.specs or ()):
                verdicts.append(("no", "non-const member, the trait calls it on a const Lane&"))
                continue
            bad = None
            unk = None
            for k, sp in enumerate(specs):
                r = self._param_ok(ent.params[k], sp, ent, hinst, lane)
                if r == "no":
                    bad = "parameter %d '%s' does not accept %s" % (k + 1, collapse(ent.params[k]), "/".join(sp))
                    break
                if r != "yes":
                    unk = r[1]
            if bad:
                verdicts.append(("no", bad))
            elif unk:
                verdicts.append(("unk", unk))
            elif ent.extra_guard:
                verdicts.append(("unk", "declared under preprocessor condition(s) %s" % self._guard_msg(ent)))
            elif not (ent.public and reach):
                verdicts.append(("no", "declared but not public (access fails inside the detection)"))
            else:
                verdicts.append(("yes", ""))
        ok = [i for i, v in enumerate(verdicts) if v[0] == "yes"]
        if ok:
            e = look.hits[ok[0]][0]
            return _Tri(True, sigs[ok[0]].split(" [")[0], e.where)
        unk = [i for i, v in enumerate(verdicts) if v[0] == "unk"]
        if unk:
            e = look.hits[unk[0]][0]
            return _Tri(None, why="%s: %s" % (sigs[unk[0]].split(" [")[0], verdicts[unk[0]][1]), where=e.where)
        return _Tri(False, "declared %s; none matches the trait's call (%s)" % (
            ", ".join(s.split(" [")[0] for s in sigs), "; ".join(v[1] for v in verdicts)), look.hits[0][0].where)

    def bool_tri(self, inst, name):
        try:
            st, where, detail = self.bool_member(inst, name)
        except _Undecidable as u:
            return _Tri(None, why=u.why, where=u.where)
        if st == "true":
            return _Tri(True, detail, where)
        return _Tri(False, detail, where)

    # ---- the ten facts -------------------------------------------------------
    def facts_for(self, ctx):
        """ctx: dict(inst, REDUCE cell, CONTRACT cell, traits expression result) -> {fact: cell}."""
        inst = ctx["inst"]
        out = {}
        lane = {"Value": self.lane_type(inst, "Value"), "Index": self.lane_type(inst, "Index")}
        out[LF_REDUCE_EXPANDED] = self._f_reduce(inst, ctx["reduce"])
        out[LF_CONTRACT_EXPANDED] = self._f_contract(ctx["contract"])
        out[LF_INDEX_BRIDGE] = self._f_bridge(inst, lane)
        out[LF_INPUT_WRITE] = self._f_input_write(inst, lane)
        out[LF_OUTPUT_READ] = self._f_output_read(inst, lane)
        out[LF_TENSORIZED] = self._f_tensorized(inst)
        out[LF_NATIVE_SCAN] = self._f_native_scan(inst, lane)
        out[LF_FOLD_HOST], out[LF_FOLD_DEVICE] = self._f_fold(ctx["fold"])
        out[LF_CHUNKED] = self._f_chunked(inst, lane)
        out[LF_PRESENTATION] = self._f_presentation(inst)
        out[LF_DATA_DEP] = self._f_dde(ctx["dde"])
        central = self.central_indexed_write()
        out[LF_WS_COORDS] = self._f_ws_coords(inst, lane, out[LF_PRESENTATION], out[LF_DATA_DEP], central)
        out[LF_SELECT_OPERANDS], out[LF_SELECT_POSITION] = self._f_select(out[LF_PRESENTATION], ctx.get("table"), central)
        # an ABSENT cell names the struct that was searched when no member line exists to point at
        for k, v in list(out.items()):
            if not v[2] and v[0] in (ABSENT, HOLDS, UNDECIDABLE):
                out[k] = (v[0], v[1], inst.decl.where)
        return out

    @staticmethod
    def _tri_cell(t, holds_detail=None):
        if t.value is None:
            return _cell(UNDECIDABLE, t.why, t.where)
        if t.value:
            return _cell(HOLDS, holds_detail or t.detail, t.where)
        return _cell(ABSENT, t.detail, t.where)

    def _f_reduce(self, inst, cell):
        if cell is None:
            return _cell(UNDECIDABLE, "the lane's TensorOp table has no REDUCE cell", "")
        verdict, via, line = cell["verdict"], cell["via"], cell["line"] or ""
        hook = self.bool_tri(inst, "kExpandsOrderedReduce")
        if cell.get("conditional") or verdict in (CONDITIONAL, UNDECIDABLE):
            return _cell(UNDECIDABLE, "REDUCE registration is conditional: %s" % via, line)
        if verdict == COMPOSED:
            return _cell(HOLDS, "TensorLaneTable declares REDUCE as expand (%s)" % via, line)
        if verdict == TRANSLATED:
            if hook.value is None:
                return _cell(UNDECIDABLE, "REDUCE is emitted; kExpandsOrderedReduce cannot be decided: %s" % hook.why,
                             hook.where)
            if hook.value:
                return _cell(PER_CALL, "REDUCE is emitted (%s) but the lane declares kExpandsOrderedReduce=true: "
                                       "reduceExpands() (KernelTemplates.h) expands it whenever the dispatcher "
                                       "resolves a non-trivial ReduceOrder" % via, hook.where)
            return _cell(ABSENT, "REDUCE is emitted by the lane's own primitive (%s); kExpandsOrderedReduce is %s" % (
                via, "false" if hook.where else "not declared"), line)
        return _cell(ABSENT, "REDUCE is %s (%s), not expand" % (verdict, via), line)

    def _f_contract(self, cell):
        if cell is None:
            return _cell(PER_CALL, "decided per dispatch (RowDispatchTemplates.h contractExpandsFor); the lane's "
                                   "TensorOp table has no CONTRACT cell", "")
        extra = ""
        if cell.get("alternatives"):
            extra = "; alternatives " + ", ".join("%s (%s)" % (a["verdict"], a["via"]) for a in cell["alternatives"])
        if cell.get("notes"):
            extra += "; " + "; ".join(cell["notes"])
        return _cell(PER_CALL, "decided per dispatch (RowDispatchTemplates.h contractExpandsFor); lane CONTRACT cell: "
                               "%s (%s)%s" % (cell["verdict"], cell["via"], extra), cell["line"] or "")

    def _f_bridge(self, inst, lane):
        same_t = None
        r, why, w = self._ref_cmp(lane["Value"], lane["Index"])
        if r is True:
            same_t = _Tri(True, "Lane::Value and Lane::Index are the same type (%s)" % lane["Value"].show(),
                          lane["Index"].where or self._where_of_type(inst, "Index"))
        elif r is False:
            same_t = _Tri(False, "Value is %s, Index is %s%s" % (lane["Value"].show(), lane["Index"].show(),
                                                                  "; " + why if why else ""))
        else:
            vw = self._type_chain(inst, "Value")
            iw = self._type_chain(inst, "Index")
            same_t = _Tri(None, why="%s; Value is declared at %s, Index at %s; the definition of the vendor type is not "
                                    "in the source tree, so the text cannot refute that they are one type" % (
                                        why, " -> ".join(vw) or "?", " -> ".join(iw) or "?"),
                          where=(iw or vw or [w])[0].split(" ")[0])
        a = self._single_arg(inst, "valueFromIndex", "Index", lane)
        b = self._single_arg(inst, "indexFromValue", "Value", lane)
        split = _tri_and(a, b)
        if split.value:
            split = _Tri(True, "split bridge: %s and %s" % (a.detail, b.detail), a.where)
        elif split.value is False:
            split = _Tri(False, "valueFromIndex: %s; indexFromValue: %s" % (a.detail or "absent", b.detail or "absent"))
        res = _tri_or(same_t, split)
        if res.value is False:
            res = _Tri(False, "%s; split bridge: %s" % (same_t.detail, split.detail))
        return self._tri_cell(res)

    def _single_arg(self, inst, name, laneref, lane):
        """`lane.NAME(std::declval<const Lane::laneref&>())` as HasSplitIndexBridge states it."""
        look = self.res.lookup(inst, "func", name)
        if look.status == "blocked":
            return _Tri(None, why="lookup of member function '%s' in %s is blocked: %s" % (name, inst.name, look.why),
                        where=look.where)
        if look.status == "absent":
            return _Tri(False, "no member function %s in %s or its bases" % (name, inst.key()))
        verdicts = []
        sigs = []
        for ent, hinst, reach in look.hits:
            sigs.append("%s(%s)%s" % (ent.name, ", ".join(collapse(p) for p in ent.params),
                                      " const" if "const" in ent.quals else ""))
            total = len(ent.params)
            required = len([p for p in ent.params if _top_level_eq(collapse(p)) < 0])
            if ent.tail == "delete" or not (required <= 1 <= total):
                verdicts.append(("no", "takes %d..%d parameters, the trait passes 1" % (required, total)))
                continue
            if ent.templ:
                verdicts.append(("unk", "a member template"))
                continue
            pt = _param_type(ent.params[0])
            if re.search(r"\bauto\b", pt):
                verdicts.append(("unk", "parameter type '%s' is deduced" % pt))
                continue
            pt, binds = _strip_ref(pt)
            if not binds:
                verdicts.append(("no", "parameter '%s' cannot bind the trait's const-lvalue argument" %
                                 collapse(ent.params[0])))
                continue
            segs, suffix = _parse_segs(pt)
            if segs is None:
                verdicts.append(("unk", "parameter type '%s' is not decidable" % pt))
                continue
            ref = self.res.resolve_text(pt, hinst, hinst.decl.src, 0, ent.where)
            r, why, w = self._ref_cmp(ref, lane[laneref])
            if r is True:
                if ent.extra_guard:
                    verdicts.append(("unk", "declared under preprocessor condition(s) %s" % self._guard_msg(ent)))
                elif not (ent.public and reach):
                    verdicts.append(("no", "declared but not public"))
                else:
                    verdicts.append(("yes", ""))
            elif r is False:
                verdicts.append(("no", "parameter '%s' is not %s" % (collapse(ent.params[0]), laneref)))
            else:
                verdicts.append(("unk", why))
        ok = [i for i, v in enumerate(verdicts) if v[0] == "yes"]
        if ok:
            return _Tri(True, sigs[ok[0]], look.hits[ok[0]][0].where)
        unk = [i for i, v in enumerate(verdicts) if v[0] == "unk"]
        if unk:
            return _Tri(None, why="%s: %s" % (sigs[unk[0]], verdicts[unk[0]][1]), where=look.hits[unk[0]][0].where)
        return _Tri(False, "declared %s; none matches the trait's call (%s)" % (", ".join(sigs),
                    "; ".join(v[1] for v in verdicts)), look.hits[0][0].where)

    def _type_chain(self, inst, name):
        """The file:line of `using NAME = X;` in the class closure, then of each namespace-scope alias X names."""
        look = self.res.lookup(inst, "type", name)
        if look.status != "found" or not look.hits:
            return []
        ent = look.hits[0][0]
        out = ["%s (%s = %s)" % (ent.where, name, ent.rhs if ent.kind == "alias" else "nested type")]
        rhs = ent.rhs if ent.kind == "alias" else None
        for _ in range(4):
            if not rhs or not re.fullmatch(r"[A-Za-z_]\w*", rhs):
                break
            als = self.idx.aliases(rhs)
            if len(als) != 1:
                break
            src, off, nxt, _t = als[0]
            out.append("%s (%s = %s)" % (src.where(off), rhs, nxt))
            rhs = nxt
        return out

    def _where_of_type(self, inst, name):
        look = self.res.lookup(inst, "type", name)
        return look.hits[0][0].where if look.status == "found" and look.hits else ""

    def _has_input_write(self, inst, lane):
        return self.callable_member(inst, "storeInputTensor", [("int",), ("vec", "Index"), ("value",)], lane)

    def _has_output_read(self, inst, lane):
        return self.callable_member(inst, "loadOutputTensor", [("int",), ("vec", "Index")], lane)

    def _f_input_write(self, inst, lane):
        mut = self.bool_tri(inst, "mutableTensorArguments")
        if mut.value is False and "not public" not in mut.detail and not mut.where:
            mut = _Tri(False, "no mutableTensorArguments member", "")
        sio = self._has_input_write(inst, lane)
        hor = self._has_output_read(inst, lane)
        pair = _tri_and(sio, hor)
        if pair.value:
            pair = _Tri(True, "%s and %s" % (sio.detail, hor.detail), sio.where)
        res = _tri_or(mut, pair)
        if res.value is False:
            res = _Tri(False, "mutableTensorArguments: %s; storeInputTensor: %s; loadOutputTensor: %s" % (
                mut.detail or "absent", sio.detail or "absent", hor.detail or "absent"), "")
        return self._tri_cell(res)

    def _f_output_read(self, inst, lane):
        return self._tri_cell(self._has_output_read(inst, lane))

    def _f_tensorized(self, inst):
        try:
            st, where, detail = self.nested_type(inst, "TensorizedCarriedRegionProvider")
        except _Undecidable as u:
            return _cell(UNDECIDABLE, u.why, u.where)
        return _cell(HOLDS if st == "present" else ABSENT, detail, where)

    def _f_native_scan(self, inst, lane):
        adm = self.callable_member(inst, "admitNativeScan", [("enum", "ScanMonoid"), ("int",), ("int",)], lane,
                                   const_object=True)
        emi = self.callable_member(inst, "emitNativeScan", [("value",), ("int",), ("enum", "ScanMonoid"), ("int",),
                                                            ("int",)], lane)
        res = _tri_and(adm, emi)
        if res.value:
            res = _Tri(True, "%s and %s" % (adm.detail, emi.detail), adm.where)
        elif res.value is False:
            res = _Tri(False, "admitNativeScan: %s; emitNativeScan: %s" % (adm.detail or "absent", emi.detail or "absent"),
                       "")
        return self._tri_cell(res)

    # ---- LANE_CHUNKED_FOLD: kernel_templates::LaneChunkedFold<Lane> -----------------
    def chunk_def(self):
        """The definition of `struct LaneChunkedFold` (KernelTemplates.h): (op, [(negated, trait)], where, expr) -- the
        bool_constant expression, read from the text -- or an _Undecidable."""
        if self._chunk is not None:
            return self._chunk
        try:
            chunk_re = r"\bstruct\s+LaneChunkedFold\s*:\s*(?:\w+::)*bool_constant\s*<"
            try:
                src = kt_source(self.idx.source, chunk_re, "struct LaneChunkedFold (as `: std::bool_constant<...>`)")
            except LocatorError as e:
                raise _Undecidable(str(e), ", ".join(KT_RELS))
            hits = list(re.finditer(chunk_re, src.code))
            if len(hits) != 1:
                raise _Undecidable("struct LaneChunkedFold is defined %d times (as `: std::bool_constant<...>`) in %s" % (
                    len(hits), src.rel), src.rel)
            lt = hits[0].end() - 1
            end = _skip_angle(src.code, lt)
            where = src.where(hits[0].start())
            if end >= len(src.code) or src.code[end - 1] != ">":
                raise _Undecidable("the bool_constant argument of LaneChunkedFold is not balanced", where)
            expr = collapse(src.code[lt + 1:end - 1])
            ops = set(re.findall(r"\|\||&&", expr))
            if len(ops) > 1:
                raise _Undecidable("LaneChunkedFold mixes || and && in '%s'" % expr[:120], where)
            op = list(ops)[0] if ops else "||"
            operands = []
            for part in re.split(r"\s*(?:\|\||&&)\s*", expr):
                m = re.fullmatch(r"(!?)\s*(?:\w+::)*(\w+)\s*<\s*Lane\s*>\s*::\s*value", part.strip())
                if not m:
                    raise _Undecidable("operand '%s' of LaneChunkedFold is not `Trait<Lane>::value`" % part[:80], where)
                operands.append((m.group(1) == "!", m.group(2)))
            self._chunk = (op, operands, where, expr)
            _CHUNK_EXPR[self.repo] = expr
        except _Undecidable as u:
            self._chunk = u
        return self._chunk

    _CHUNK_MEMBER = {"LaneHasParallelChunks": "parallelChunks", "LaneFoldsChunksInProgram": "kFoldsChunksInProgram"}

    def _chunk_operand(self, name, inst, lane, where):
        if name == "LaneHasParallelChunks":
            return self.callable_member(inst, "parallelChunks", [("int",), ("int",), ("fn",)], lane)
        if name == "LaneFoldsChunksInProgram":
            return self.bool_tri(inst, "kFoldsChunksInProgram")
        return _Tri(None, why="LaneChunkedFold names the trait %s, which this reader has no reading of" % name, where=where)

    def _f_chunked(self, inst, lane):
        cd = self.chunk_def()
        if isinstance(cd, _Undecidable):
            return _cell(UNDECIDABLE, cd.why, cd.where)
        op, operands, where, _expr = cd
        parts = []
        for neg, name in operands:
            t = self._chunk_operand(name, inst, lane, where)
            if neg and t.value is not None:
                t = _Tri(not t.value, t.detail, t.where)
            parts.append(t)
        res = _tri_or(*parts) if op == "||" else _tri_and(*parts)
        if res.value is False and op == "||":
            res = _Tri(False, "; ".join("%s: %s" % (self._CHUNK_MEMBER.get(name, name), p.detail or "absent")
                                        for (neg, name), p in zip(operands, parts)), "")
        return self._tri_cell(res)

    # ---- LANE_DATA_DEPENDENT_EXTENTS --------------------------------------------
    def _f_dde(self, state):
        if isinstance(state, _Undecidable):
            return _cell(UNDECIDABLE, state.why, state.where)
        value, where, detail = state
        return _cell(HOLDS if value else ABSENT, "dataDependentExtents = %s (%s)" % ("true" if value else "false", detail),
                     where)

    # ---- the central COMPACTION whole-space code (IndexedWriteStageHooks.h / .cpp) ---------
    def central_indexed_write(self):
        """Read the central code that consults a lane for a whole-space COMPACTION dispatch: the
        HasWholeSpaceCoordinates trait, admitFamilyStage(COMPACTION), wholeOperandSelection and its token lists, and
        compactionStageTokens.  -> dict, or an _Undecidable naming the line that no longer has the expected shape."""
        if self._ihw is not None:
            return self._ihw
        try:
            self._ihw = self._read_central_indexed_write()
        except _Undecidable as u:
            self._ihw = u
        return self._ihw

    @staticmethod
    def _tokens_in(text):
        return re.findall(r"TensorOp::(\w+)", text)

    def _body_of(self, src, head_regex, what):
        m = re.search(head_regex, src.code)
        if not m:
            raise _Undecidable("%s is not defined in %s" % (what, src.rel), src.rel)
        if len(re.findall(head_regex, src.code)) != 1:
            raise _Undecidable("%s is defined more than once in %s" % (what, src.rel), src.where(m.start()))
        p = src.code.find("(", m.start())
        close = skip_balanced(src.code, p)
        k = skip_ws(src.code, close, len(src.code))
        while True:
            qm = re.compile(r"(?:const|noexcept|override|final)\b").match(src.code, k)
            if not qm:
                break
            k = skip_ws(src.code, qm.end(), len(src.code))
        if k >= len(src.code) or src.code[k] != "{":
            raise _Undecidable("%s has no body at %s" % (what, src.where(m.start())), src.where(m.start()))
        return m.start(), k, skip_balanced(src.code, k)

    def _read_central_indexed_write(self):
        iwh = self.idx.source(IWH_REL)
        code = iwh.code
        out = {}
        # 1. HasWholeSpaceCoordinates<Lane>: the members it detects
        hits = list(re.finditer(r"\bstruct\s+HasWholeSpaceCoordinates\s*<", code))
        if len(hits) != 1:
            raise _Undecidable("HasWholeSpaceCoordinates has %d partial specializations in %s" % (len(hits), IWH_REL), IWH_REL)
        lt = hits[0].end() - 1
        end = _skip_angle(code, lt)
        inner = code[lt + 1:end - 1]
        out["trait_where"] = iwh.where(hits[0].start())
        if not re.match(r"\s*:\s*(?:\w+::)*true_type", code[end:]):
            raise _Undecidable("HasWholeSpaceCoordinates specialization is not `: std::true_type`", out["trait_where"])
        members = []
        for mm in re.finditer(r"declval\s*<\s*Lane\s*&\s*>\s*\(\s*\)\s*\.\s*(\w+)\s*\(", inner):
            _e, args = parse_call(inner, mm.end() - 1)
            specs = []
            for a in args:
                am = re.fullmatch(r"(?:\w+::)*declval\s*<(.*)>\s*\(\s*\)", collapse(a))
                if not am:
                    raise _Undecidable("HasWholeSpaceCoordinates detects %s with argument '%s', not std::declval<T>()" % (
                        mm.group(1), a[:60]), out["trait_where"])
                t = am.group(1)
                if re.search(r"\bLane\s*::\s*Value\b", t):
                    specs.append(("value",))
                else:
                    cm = re.fullmatch(r"const\s+(?:\w+::)*(\w+)\s*&", collapse(t))
                    if not cm:
                        raise _Undecidable("HasWholeSpaceCoordinates detects %s with an argument type '%s' the reader does "
                                           "not map" % (mm.group(1), t[:60]), out["trait_where"])
                    specs.append(("enum", cm.group(1)))
            members.append((mm.group(1), specs))
        if not members:
            raise _Undecidable("HasWholeSpaceCoordinates detects no member call", out["trait_where"])
        out["hook_members"] = members
        # 2. admitFamilyStage(COMPACTION)
        fo, bo, be = self._body_of(iwh, r"RouteVerdict\s+admitFamilyStage\s*\(\s*FamilyTag\s*<\s*RowProgramKind::COMPACTION\s*>",
                                   "admitFamilyStage(FamilyTag<RowProgramKind::COMPACTION>)")
        out["admit_where"] = iwh.where(fo)
        body = code[bo:be]

        def find_in(rx, lo, hi, what):
            mm = re.compile(rx).search(code, lo, hi)
            if not mm:
                raise _Undecidable("admitFamilyStage(COMPACTION) has no %s" % what, out["admit_where"])
            return mm.start()
        ws = find_in(r"if\s+constexpr\s*\(\s*LaneWholeSpace\s*<\s*Lane\s*>\s*::\s*value\s*\)\s*\{", bo, be,
                     "`if constexpr (LaneWholeSpace<Lane>::value)` branch")
        wsb = code.index("{", ws)
        wse = skip_balanced(code, wsb)
        out["ws_branch"] = iwh.where(ws)
        has = find_in(r"if\s+constexpr\s*\(\s*HasWholeSpaceCoordinates\s*<\s*Lane\s*>\s*::\s*value\s*\)", wsb, wse,
                      "HasWholeSpaceCoordinates<Lane> branch inside the whole-space branch")
        out["has_branch"] = iwh.where(has)
        consult = find_in(r"lane\s*\.\s*wholeSpaceCoordinatesReason\s*\(", has, wse, "lane.wholeSpaceCoordinatesReason(...) call")
        out["consult"] = iwh.where(consult)
        decline = find_in(r"if\s*\(\s*part\s*!=\s*CompactionPart::SELECT\s*\)\s*return\s+(?:\w+::)*wholeSpaceReason\s*\(",
                          wsb, wse, "`part != SELECT` decline through wholeSpaceReason")
        out["decline"] = iwh.where(decline)
        opsel = find_in(r"if\s*\(\s*(?:\w+::)*wholeOperandSelection\s*\(", wsb, wse, "wholeOperandSelection(...) branch")
        out["operands"] = iwh.where(opsel)
        find_in(r"admitWholeOperandSelection\s*\(", opsel, wse, "admitWholeOperandSelection(...) return")
        use = find_in(r"(?:\w+::)*admitUse\s*\(", wse, be, "admitUse(...) after the whole-space branch")
        out["position"] = iwh.where(use)
        find_in(r"(?:\w+::)*admitPosition\s*\(", use, be, "admitPosition(...) after the whole-space branch")
        # 3. wholeOperandSelection and the tokens it asks
        wo, wbo, wbe = self._body_of(iwh, r"bool\s+wholeOperandSelection\s*\(", "wholeOperandSelection")
        out["whole_operand_where"] = iwh.where(wo)
        wbody = code[wbo:wbe]
        if not re.search(r"requireTokens\s*\(\s*tables\s*\.\s*tensors\s*,\s*\{\s*op\s*\}\s*\)", wbody) or \
                "wholeOperandSelectionTokens" not in wbody:
            raise _Undecidable("wholeOperandSelection does not test each wholeOperandSelectionTokens(c) token through "
                               "requireTokens(tables.tensors, {op})", out["whole_operand_where"])
        out["require_where"] = iwh.where(wbo + wbody.index("requireTokens"))
        to, tbo, tbe = self._body_of(iwh, r"std::vector\s*<\s*TensorOp\s*>\s+wholeOperandSelectionTokens\s*\(",
                                     "wholeOperandSelectionTokens")
        tbody = code[tbo:tbe]
        conds = []
        for im in re.finditer(r"\bif\s*\(", tbody):
            cend = skip_balanced(tbody, im.end() - 1)
            pm = re.compile(r"\s*tokens\s*\.\s*push_back\s*\(\s*(?:\w+::)*TensorOp::(\w+)\s*\)").match(tbody, cend)
            if pm:
                conds.append((pm.group(1), collapse(tbody[im.end():cend - 1]), iwh.where(tbo + im.start())))
        if not conds:
            raise _Undecidable("wholeOperandSelectionTokens pushes no conditional token", iwh.where(to))
        out["operand_tokens"] = conds
        ao, abo, abe = self._body_of(iwh, r"RouteVerdict\s+admitWholeOperandSelection\s*\(", "admitWholeOperandSelection")
        am = re.search(r"std::vector\s*<\s*TensorOp\s*>\s+tokens\s*\{([^}]*)\}", code[abo:abe])
        if not am:
            raise _Undecidable("admitWholeOperandSelection has no `std::vector<TensorOp> tokens{...}`", iwh.where(ao))
        out["operand_base_tokens"] = self._tokens_in(am.group(1))
        out["operand_admit_where"] = iwh.where(abo + am.start())
        # 4. the position form's tokens: compactionStageTokens(SELECT) in IndexedWriteStageHooks.cpp
        cpp = self.idx.source(IWH_CPP_REL)
        co, cbo, cbe = self._body_of(cpp, r"std::vector\s*<\s*TensorOp\s*>\s+compactionStageTokens\s*\(", "compactionStageTokens")
        cbody = cpp.code[cbo:cbe]
        bm = re.search(r"std::vector\s*<\s*TensorOp\s*>\s+tokens\s*\{([^}]*)\}", cbody)
        sm = re.search(r"case\s+CompactionPart::SELECT\s*:(?:\s*case\s+CompactionPart::\w+\s*:)*\s*add\s*\(\s*\{([^}]*)\}\s*\)", cbody)
        if not bm or not sm:
            raise _Undecidable("compactionStageTokens has no base token list or no `case SELECT: add({...})`", cpp.where(co))
        out["position_tokens"] = self._tokens_in(bm.group(1)) + self._tokens_in(sm.group(1))
        out["position_tokens_where"] = cpp.where(cbo + sm.start())
        # 5. familyStages(COMPACTION): the dataDependentExtents gate of the coordinate stage
        fo, fbo, fbe = self._body_of(cpp, r"KernelStages\s+familyStages\s*\(\s*FamilyTag\s*<\s*RowProgramKind::COMPACTION\s*>",
                                     "familyStages(FamilyTag<RowProgramKind::COMPACTION>)")
        fm = re.search(r"!\s*traits\s*\.\s*dataDependentExtents", cpp.code[fbo:fbe])
        if not fm:
            raise _Undecidable("familyStages(COMPACTION) no longer gates the coordinate stage on traits.dataDependentExtents",
                               cpp.where(fo))
        out["dde_gate"] = cpp.where(fbo + fm.start())
        return out

    def _tok_state(self, table, op):
        cell = table.get(op) if table else None
        if cell is None:
            return "%s: no cell in the lane's TensorOp table" % op
        return "%s: %s (%s)%s" % (op, cell["verdict"], cell["via"], (" [%s]" % cell["line"]) if cell.get("line") else "")

    def _f_ws_coords(self, inst, lane, pres, dde, central):
        if isinstance(central, _Undecidable):
            return _cell(UNDECIDABLE, central.why, central.where)
        if pres[0] == UNDECIDABLE:
            return _cell(UNDECIDABLE, "the lane's presentation (wholeSpace) is undecidable: %s" % pres[1], pres[2])
        parts = [self.callable_member(inst, name, specs, lane) for name, specs in central["hook_members"]]
        res = _tri_and(*parts)
        names = " and ".join(n for n, _s in central["hook_members"])
        if res.value is None:
            return _cell(UNDECIDABLE, res.why, res.where)
        if pres[0] == ABSENT:
            note = "; the lane declares the hook but it is never consulted" if res.value else ""
            return _cell(ABSENT, "POSITION lane: admitFamilyStage(COMPACTION) tests HasWholeSpaceCoordinates only inside "
                                 "`if constexpr (LaneWholeSpace<Lane>::value)` (%s), so the coordinate form runs as "
                                 "per-position stages and no hook is read%s" % (central["ws_branch"], note), central["ws_branch"])
        if not res.value:
            return _cell(ABSENT, "WHOLE lane without %s (HasWholeSpaceCoordinates, %s: %s): admitFamilyStage(COMPACTION) "
                                 "declines the coordinate stage through wholeSpaceReason (%s)" % (
                                     names, central["trait_where"], res.detail, central["decline"]), central["decline"])
        dd = {HOLDS: "true", ABSENT: "false"}.get(dde[0], "undecidable")
        return _cell(PER_CALL, "WHOLE lane declaring %s (%s): admitFamilyStage(COMPACTION) asks "
                               "lane.wholeSpaceCoordinatesReason(program.c) for every coordinate-stage dispatch (%s); the stage "
                               "is planned only when LaneTableTraits::dataDependentExtents (familyStages, %s) -- this lane: %s"
                     % (names, res.detail, central["consult"], central["dde_gate"], dd), res.where)

    def _f_select(self, pres, table, central):
        if isinstance(central, _Undecidable):
            c = _cell(UNDECIDABLE, central.why, central.where)
            return c, c
        if pres[0] == UNDECIDABLE:
            c = _cell(UNDECIDABLE, "the lane's presentation (wholeSpace) is undecidable: %s" % pres[1], pres[2])
            return c, c
        pos_tokens = ", ".join(central["position_tokens"])
        if pres[0] == ABSENT:
            ops = _cell(ABSENT, "POSITION lane: wholeOperandSelection / admitWholeOperandSelection sit inside "
                                "`if constexpr (LaneWholeSpace<Lane>::value)` of admitFamilyStage(COMPACTION) (%s) and are "
                                "never taken" % central["ws_branch"], central["ws_branch"])
            pos = _cell(HOLDS, "POSITION lane: the SELECT stage always runs per position -- admitUse over {%s} "
                               "(compactionStageTokens, %s) then admitPosition(INT64) -- with no lane-dependent branch" % (
                                   pos_tokens, central["position_tokens_where"]), central["position"])
            return ops, pos
        ask = "; ".join("%s%s" % (t, (" if %s" % c) if c else "") for t, c, _w in central["operand_tokens"])
        base = ", ".join(central["operand_base_tokens"])
        lane_has_ops = "; ".join(self._tok_state(table, t) for t in
                                 list(central["operand_base_tokens"]) + [t for t, _c, _w in central["operand_tokens"]])
        ops = _cell(PER_CALL, "WHOLE lane: indexed_write::wholeOperandSelection (%s) decides per dispatch -- false for a "
                              "row mask whose length is not the output's dim 0 (a dispatch fact); otherwise it tests "
                              "this lane's tables.tensors through requireTokens (%s; legality AND mode EMIT) for the "
                              "tokens the contract needs: %s. When it holds, admitWholeOperandSelection asks {%s} too "
                              "(%s). Lane members read -- this lane's cells: %s" % (
                                  central["whole_operand_where"], central["require_where"], ask, base,
                                  central["operand_admit_where"], lane_has_ops), central["operands"])
        lane_has_pos = "; ".join(self._tok_state(table, t) for t in central["position_tokens"])
        pos = _cell(PER_CALL, "WHOLE lane: the fall-through taken when wholeOperandSelection is false (%s) -- admitUse over "
                              "{%s} (compactionStageTokens, %s) then admitPosition(INT64). Lane members read -- this lane's "
                              "cells: %s" % (central["operands"], pos_tokens, central["position_tokens_where"], lane_has_pos),
                    central["position"])
        return ops, pos

    def _f_presentation(self, inst):
        try:
            st, where, detail = self.bool_member(inst, "wholeSpace")
        except _Undecidable as u:
            return _cell(UNDECIDABLE, u.why, u.where)
        if st == "true":
            return _cell(HOLDS, "WHOLE (%s)" % detail, where)
        if st == "false":
            return _cell(ABSENT, "POSITION (%s)" % detail, where)
        return _cell(ABSENT, "POSITION (%s; LaneWholeSpace defaults to false)" % detail, where)

    def _f_fold(self, fold):
        if isinstance(fold, _Undecidable):
            c = _cell(UNDECIDABLE, fold.why, fold.where)
            return c, c
        value, where, detail = fold
        if isinstance(value, tuple):
            # one `<chip>:<VALUE>` token per chip whose artifact decides the condition (coverage_join.fact_value reads them);
            # a chip left out is undecided, never defaulted
            _tag, if_value, else_value, art_where, guard, chips, undecided = value
            d = "%s (nativeArtifactFoldOrder: %s when `%s`, else %s; %s)%s" % (
                " ".join("%s:%s" % (c, v) for c, v in chips.items() if v), if_value, guard, else_value, art_where,
                "; undecided: %s" % "; ".join("%s (%s)" % kv for kv in sorted(undecided.items())) if undecided else "")
            return _cell(PER_ARTIFACT, d, where), _cell(PER_ARTIFACT, d, where)
        host = HOLDS if value == "HOST_CHUNKS" else ABSENT
        dev = HOLDS if value == "DEVICE_BLOCK" else ABSENT
        d = "foldOrder = %s (%s)" % (value, detail)
        return _cell(host, d, where), _cell(dev, d, where)

    # ---- LaneTableTraits::foldOrder ------------------------------------------
    def fold_struct(self):
        """struct LaneTableTraits read for the member `self._cur` (foldOrder, or a bool member such as
        dataDependentExtents): its positional index, default, the chain methods that set it, and the ones that do not."""
        field = self._cur
        if field in self._folds:
            return self._folds[field]
        ds = [d for d in self.idx.decls("LaneTableTraits") if not d.spec]
        if len(ds) != 1:
            raise _Undecidable("struct LaneTableTraits is defined %d times" % len(ds), ds[0].where if ds else "")
        d = ds[0]
        mem = self.res.members(d)
        if field not in mem.var_order:
            raise _Undecidable("LaneTableTraits has no %s data member" % field, d.where)
        order = mem.var_order.index(field)
        fent = mem.vars[field][0]
        setters = {}
        noops = set()
        for mname, ents in mem.funcs.items():
            for e in ents:
                if e.body is None:
                    continue
                body = d.src.code[e.body[0]:e.body[1]]
                # v5: a whole identifier (`minContractTile` is a substring of the `minContractTileBytes` setter's body)
                if re.search(r"\b" + re.escape(field) + r"\b", body):
                    # a parameter assigned as itself or moved in (`indexRegionTypes = std::move(types);`)
                    ms = re.search(r"\b" + re.escape(field) + r"\s*=\s*(?:(?:std::)?move\s*\(\s*(\w+)\s*\)|(\w+))\s*;", body)
                    rhs = (ms.group(1) or ms.group(2)) if ms else None
                    pnames = [_param_name(p) for p in e.params]
                    if rhs and rhs in pnames:
                        setters[mname] = pnames.index(rhs)
                    elif rhs and field != "foldOrder" and (rhs in ("true", "false") or rhs.isdigit()):
                        # a chain method that sets the member to a literal (sizingDataDependentExtents())
                        setters[mname] = ("lit", rhs)
                    else:
                        setters[mname] = None
                else:
                    noops.add(mname)
        enum_vals = None
        if field == "foldOrder":
            enum_src = kt_source(self.idx.source, r"\benum\s+class\s+LaneFoldOrder\b[^{;]*\{", "enum class LaneFoldOrder")
            enum_vals = read_enum(enum_src, "LaneFoldOrder")
        # a std::vector member (indexRegionTypes) holds a list of enumerators: its value is the sorted set of their names
        is_list = "vector" in (fent.specs or ())
        self._folds[field] = {"decl": d, "index": order, "default": collapse(fent.init or ""),
                              "default_where": fent.where, "setters": setters, "noops": noops, "enum": enum_vals,
                              "list": is_list}
        return self._folds[field]

    def artifact_fold(self):
        if self._art is not None:
            return self._art
        fns = self.idx.functions("nativeArtifactFoldOrder", r"(?:constexpr\s+)?(?:\w+::)*LaneFoldOrder")
        if len(fns) != 1:
            raise _Undecidable("nativeArtifactFoldOrder() is defined %d times" % len(fns))
        src, off, _q, _k, _n, (bo, be), _p, _c = fns[0]
        rets = []
        for m in re.finditer(r"\breturn\s+(?:\w+::)*LaneFoldOrder::(\w+)\s*;", src.code[bo:be]):
            pos = bo + m.start()
            rets.append((m.group(1), src.guard_at(pos), src.where(pos)))
        if len(rets) != 2:
            raise _Undecidable("nativeArtifactFoldOrder() has %d return statements; expected an #if / #else pair" %
                               len(rets), src.where(off))
        (v0, g0, w0), (v1, g1, w1) = rets
        if not g0 or not g1:
            raise _Undecidable("nativeArtifactFoldOrder() returns are not under a preprocessor condition: %s" % ([g0, g1],),
                               src.where(off))
        # one condition X and its #else (`!(X)`): the arm under X is the value of an artifact whose build satisfies X.  The
        # condition is whatever the source says (it was `defined(SD_CUDA)`, then SD_CUDA | SD_VULKAN | SD_TPU); which chip satisfies
        # it is read from the build files (artifact_fold_by_chip)
        if g1[-1] == "!(%s)" % g0[-1]:
            guard, if_value, else_value, where = g0[-1], v0, v1, "%s, %s" % (w0, w1)
        elif g0[-1] == "!(%s)" % g1[-1]:
            guard, if_value, else_value, where = g1[-1], v1, v0, "%s, %s" % (w1, w0)
        else:
            raise _Undecidable("nativeArtifactFoldOrder() returns are not guarded by one #if condition and its #else: %s" % (
                [g0, g1],), src.where(off))
        try:
            chips, undecided = artifact_fold_by_chip(self.repo, guard, if_value, else_value)
        except LocatorError as exc:
            raise _Undecidable("the chip build files that decide `%s` cannot be read (%s)" % (guard, exc), src.where(off))
        if not any(chips.values()):
            raise _Undecidable("no chip's build decides the condition `%s`: %s" % (
                guard, "; ".join("%s (%s)" % kv for kv in sorted(undecided.items()))), src.where(off))
        self._art = ("ARTIFACT", if_value, else_value, where, guard, chips, undecided)
        return self._art

    def fold_arg(self, text, src, off):
        """-> value: 'DEVICE_BLOCK' / 'HOST_CHUNKS' / ('ARTIFACT', cuda, other, where)."""
        t = collapse(text)
        st = self.fold_struct()
        if st.get("list"):
            # a std::vector member: no initializer is the empty list; a braced list of enumerators (optionally spelled
            # std::vector<T>{...}) is the sorted set of their last segments, e.g. "{INT32,INT64}"
            lm = re.fullmatch(r"(?:(?:std::)?vector\s*<[^<>]*>\s*)?\{(.*)\}", t, re.S)
            if t == "" or lm:
                items = [collapse(x) for x in split_args(lm.group(1), 0, len(lm.group(1)))] if lm else []
                items = [x for x in items if x]
                names = []
                for x in items:
                    em = re.fullmatch(r"(?:\w+::)*(\w+)", x)
                    if not em:
                        raise _Undecidable("%s list element '%s' is not an enumerator" % (self._cur, x[:80]), src.where(off))
                    names.append(em.group(1))
                return "{%s}" % ",".join(sorted(set(names)))
            if self._runtime:
                return ("RUNTIME", t[:120], src.where(off))
            raise _Undecidable("%s argument '%s' is not a braced list of enumerators" % (self._cur, t[:80]), src.where(off))
        if self._cur != "foldOrder":
            if t in ("true", "false"):
                return t == "true"
            # v4: a member that is not a bool (an integer, an enumerator, a string or nullptr) is its literal text
            if st["default"] not in ("true", "false"):
                if re.fullmatch(r"\d+[uUlL]*", t):
                    return int(re.sub(r"[uUlL]+$", "", t))
                # v5: a named integral constant (LaneTableTraits::kMaxContractTile) is its value
                iv = self._arg_int(t) if re.fullmatch(r"(?:\w+::)*\w+", t) else None
                if iv is not None:
                    return iv
                if re.fullmatch(r"(?:\w+::)+\w+", t):
                    # an enumerator: the last two segments, so the qualification of a call site does not matter
                    return re.sub(r"^(?:\w+::)*(\w+::\w+)$", r"\1", t)
                if re.fullmatch(r"nullptr|\"[^\"]*\"", t):
                    return t
            if self._runtime:
                # v5: not a literal and not a bound parameter: the member is computed at run time; the expression is the source
                return ("RUNTIME", t[:120], src.where(off))
            if st["default"] in ("true", "false"):
                raise _Undecidable("%s argument '%s' is not a bool literal" % (self._cur, t[:80]), src.where(off))
            raise _Undecidable("%s argument '%s' is not a literal (integer, enumerator, string or nullptr)" % (
                self._cur, t[:80]), src.where(off))
        m = re.fullmatch(r"(?:\w+::)*LaneFoldOrder::(\w+)", t)
        if m and m.group(1) in st["enum"]:
            return m.group(1)
        if re.fullmatch(r"(?:\w+::)*nativeArtifactFoldOrder\s*\(\s*\)", t):
            return self.artifact_fold()
        raise _Undecidable("fold order argument '%s' is not a LaneFoldOrder literal or nativeArtifactFoldOrder()" % t[:80],
                           src.where(off))

    def eval_traits(self, text, src, off, env, depth=0):
        """Evaluate a LaneTableTraits-valued expression to (fold value, where)."""
        if depth > 12:
            raise _Undecidable("traits expression nesting too deep", src.where(off))
        t = text.strip()
        while t.startswith("(") and skip_balanced(t, 0) == len(t):
            t = t[1:-1].strip()
        mv = re.match(r"(?:std::)?move\s*\(", t)
        if mv and skip_balanced(t, mv.end() - 1) == len(t):
            return self.eval_traits(t[mv.end():-1], src, off, env, depth + 1)
        m = re.match(r"((?:[A-Za-z_]\w*::)*)([A-Za-z_]\w*)", t)
        if not m:
            raise _Undecidable("traits expression '%s' is not recognised" % t[:80], src.where(off))
        qual = m.group(1)[:-2] if m.group(1) else ""
        name = m.group(2)
        i = m.end()
        j = skip_ws(t, i, len(t))
        st = self.fold_struct()
        if name == "LaneTableTraits":
            if j < len(t) and t[j] == "{":
                end = skip_balanced(t, j)
                args = split_args(t, j + 1, end - 1)
                if len(args) > st["index"]:
                    state = (self.fold_arg(args[st["index"]], src, off), src.where(off), "LaneTableTraits{...} argument %d" %
                             (st["index"] + 1))
                else:
                    state = (self.fold_arg(st["default"], src, off), st["default_where"],
                             "LaneTableTraits default member initializer")
                i = end
            elif j < len(t) and t[j] == "(":
                end = skip_balanced(t, j)
                args = split_args(t, j + 1, end - 1)
                if len(args) != 1:
                    raise _Undecidable("LaneTableTraits(...) with %d arguments" % len(args), src.where(off))
                state = self.eval_traits(args[0], src, off, env, depth + 1)
                i = end
            else:
                raise _Undecidable("LaneTableTraits without braces", src.where(off))
        elif j < len(t) and t[j] == "(":
            end = skip_balanced(t, j)
            state = self.eval_call(qual, name, src, off, env, depth, split_args(t, j + 1, end - 1))
            i = end
        elif not qual and name in env:
            state = env[name]
        else:
            raise _Undecidable("identifier '%s' in a traits expression has no known value" % (qual + "::" if qual else "") + name,
                               src.where(off))
        while True:
            j = skip_ws(t, i, len(t))
            if j < len(t) and t[j] == ".":
                mm = re.match(r"\.\s*([A-Za-z_]\w*)\s*\(", t[j:])
                if not mm:
                    raise _Undecidable("unparsed member access in '%s'" % t[:80], src.where(off))
                ps = j + mm.end() - 1
                end = skip_balanced(t, ps)
                args = split_args(t, ps + 1, end - 1)
                mname = mm.group(1)
                if mname in st["setters"]:
                    idx = st["setters"][mname]
                    if isinstance(idx, tuple):
                        # the chain method assigns a bool literal: the line of the call itself is the source
                        at = re.compile(r"\.\s*" + re.escape(mname) + r"\s*\(").search(src.code, off)
                        state = (idx[1] == "true" if idx[1] in ("true", "false") else int(idx[1]),
                                 src.where(at.start() if at else off), ".%s()" % mname)
                        i = end
                        continue
                    if idx is None or idx >= len(args):
                        raise _Undecidable("LaneTableTraits::%s sets %s in a way the reader does not follow" % (
                            mname, self._cur), st["decl"].where)
                    state = (self.fold_arg(args[idx], src, off), src.where(off), ".%s(...)" % mname)
                elif mname in st["noops"]:
                    pass
                else:
                    raise _Undecidable("'%s' is not a LaneTableTraits member function" % mname, src.where(off))
                i = end
            else:
                break
        if t[skip_ws(t, i, len(t)):]:
            raise _Undecidable("trailing text in traits expression '%s'" % t[:80], src.where(off))
        return state

    def _arg_int(self, text):
        """The integer a call argument stands for: a literal, a parameter of the traits function being evaluated, or a
        named `constexpr` integral constant defined once in the graph sources; None otherwise."""
        t = collapse(text)
        if re.fullmatch(r"\d+[uUlL]*", t):
            return int(re.sub(r"[uUlL]+$", "", t))
        if t in self._pvals:
            return self._pvals[t]
        m = re.fullmatch(r"(?:\w+::)*(\w+)", t)
        if not m:
            return None
        self.idx.touch_substring(m.group(1))
        vals = self.idx.constexpr_ints(m.group(1))
        return next(iter(vals)) if len(vals) == 1 else None

    def eval_call(self, qual, name, src, off, env, depth, call_args=None):
        fns = self.idx.functions(name, r"(?:\w+::)*LaneTableTraits")
        picks = []
        for f in fns:
            fsrc, foff, fq, kind, scope, body, _p, _c = f
            last = qual.split("::")[-1] if qual else ""
            if last and any(not d.spec for d in self.idx.decls(last)):
                # Class::name -- a static member function of that class
                if (kind == "class" and scope == last) or (fq and fq.split("::")[-1] == last):
                    picks.append(f)
            else:
                # unqualified, or qualified by a namespace: a namespace-scope function
                if kind != "class" and not fq:
                    picks.append(f)
        same = [f for f in picks if f[0] is src]
        picks = same or picks
        if len(set((f[0].rel, f[1]) for f in picks)) != 1:
            raise _Undecidable("function %s%s returning LaneTableTraits has %d definitions" % (
                qual + "::" if qual else "", name, len(set((f[0].rel, f[1]) for f in picks))), src.where(off))
        fsrc, foff, _fq, _k, _s, (bo, be), fp, fclose = picks[0]
        # bool parameters bound to a literal at this call (`/*dataDependentExtents=*/true`): an `if (param)` in the
        # body is then decided, not conditional
        consts = {}
        if call_args is not None:
            params = split_args(fsrc.code, fp + 1, fclose - 1)
            for k, ptext in enumerate(params):
                pname = _param_name(ptext)
                if not pname:
                    continue
                if k < len(call_args):
                    val = collapse(call_args[k])
                else:
                    eq = _top_level_eq(collapse(ptext))
                    val = collapse(ptext)[eq + 1:].strip() if eq >= 0 else ""
                if val in ("true", "false"):
                    consts[pname] = val == "true"
        # v4: an integer parameter bound to a literal or to a named integral constant at this call
        pvals = {}
        if call_args is not None:
            params = split_args(fsrc.code, fp + 1, fclose - 1)
            for k, ptext in enumerate(params):
                pname = _param_name(ptext)
                if pname and k < len(call_args):
                    iv = self._arg_int(call_args[k])
                    if iv is not None:
                        pvals[pname] = iv
        rets = []
        prev_pvals = self._pvals
        self._pvals = pvals
        try:
            self.exec_body(fsrc, bo + 1, be - 1, {}, False, rets, depth + 1, consts)
        finally:
            self._pvals = prev_pvals
        if not rets:
            raise _Undecidable("function %s has no return of a LaneTableTraits value" % name, fsrc.where(foff))
        vals = set(repr(r[0][0]) for r in rets)
        if len(vals) != 1:
            raise _Undecidable("function %s returns different %s on different paths" % (
                name, "fold orders" if self._cur == "foldOrder" else "%s values" % self._cur), fsrc.where(foff))
        return rets[0][0]

    @staticmethod
    def _decide(cond_text, consts):
        """True / False when an `if` condition is a bool literal or a parameter bound to one (optionally negated)."""
        t = collapse(cond_text)
        neg = False
        while t.startswith("!"):
            neg = not neg
            t = t[1:].strip()
        while t.startswith("(") and skip_balanced(t, 0) == len(t):
            t = t[1:-1].strip()
        if t in ("true", "false"):
            v = t == "true"
        elif consts and t in consts:
            v = consts[t]
        else:
            return None
        return (not v) if neg else v

    def _stmt_end(self, code, i, hi):
        """Index just after the whole statement at i, an if / else chain included."""
        i = skip_ws(code, i, hi)
        if i >= hi:
            return hi
        m = re.compile(r"(if|else|for|while|switch|do|try|catch)\b").match(code, i)
        if m:
            j = skip_ws(code, m.end(), hi)
            kw = m.group(1)
            if kw in ("if", "for", "while", "switch", "catch") and j < hi and code[j] == "(":
                j = skip_ws(code, skip_balanced(code, j), hi)
            end = skip_balanced(code, j) if j < hi and code[j] == "{" else self._stmt_end(code, j, hi)
            if kw == "if":
                k = skip_ws(code, end, hi)
                em = re.compile(r"else\b").match(code, k)
                if em:
                    end = self._stmt_end(code, em.end(), hi)
            return end
        if code[i] == "{":
            return skip_balanced(code, i)
        return find_statement_end(code, i, hi)

    def exec_body(self, src, lo, hi, env, cond, rets, depth, consts=None):
        code = src.code
        i = lo
        kwre = re.compile(r"(if|else|for|while|switch|do|try|catch)\b")
        while i < hi:
            i = skip_ws(code, i, hi)
            if i >= hi:
                break
            m = kwre.match(code, i)
            if m:
                j = skip_ws(code, m.end(), hi)
                decided = None
                if m.group(1) in ("if", "for", "while", "switch", "catch") and j < hi and code[j] == "(":
                    cend = skip_balanced(code, j)
                    if m.group(1) == "if":
                        decided = self._decide(code[j + 1:cend - 1], consts)
                    j = skip_ws(code, cend, hi)
                if j < hi and code[j] == "{":
                    end = skip_balanced(code, j)
                else:
                    end = find_statement_end(code, j, hi)
                if decided is None:
                    if j < hi and code[j] == "{":
                        self.exec_body(src, j + 1, end - 1, env, True, rets, depth, consts)
                    else:
                        self.exec_body(src, j, end, env, True, rets, depth, consts)
                    i = end
                    continue
                # a decided `if`: the taken branch runs unconditionally, the other is skipped
                if decided:
                    if j < hi and code[j] == "{":
                        self.exec_body(src, j + 1, end - 1, env, cond, rets, depth, consts)
                    else:
                        self.exec_body(src, j, end, env, cond, rets, depth, consts)
                k = skip_ws(code, end, hi)
                em = re.compile(r"else\b").match(code, k)
                if em:
                    eend = self._stmt_end(code, em.end(), hi)
                    if not decided:
                        self.exec_body(src, em.end(), eend, env, cond, rets, depth, consts)
                    end = eend
                i = end
                continue
            if code[i] == "{":
                end = skip_balanced(code, i)
                self.exec_body(src, i + 1, end - 1, env, cond, rets, depth, consts)
                i = end
                continue
            end = find_statement_end(code, i, hi)
            self.exec_stmt(src, i, end, env, cond, rets, depth)
            i = end

    def exec_stmt(self, src, s, e, env, cond, rets, depth):
        code = src.code
        text = code[s:e].strip().rstrip(";").strip()
        mr = re.match(r"return\b\s*(.*)$", text, re.S)
        if mr:
            if mr.group(1).strip():
                rets.append((self.eval_traits(mr.group(1), src, s, env, depth), cond))
            return
        md = re.match(r"(?:const\s+)?((?:\w+::)*LaneTableTraits|auto)\s*&?\s+(\w+)\s*(=|\{|\()", text)
        if md:
            var = md.group(2)
            rest = text[md.end(3) - 1:] if md.group(3) != "=" else text[md.end():]
            expr = ("LaneTableTraits" + rest) if md.group(3) in ("{", "(") and md.group(1).endswith("LaneTableTraits") \
                else rest
            try:
                env[var] = self.eval_traits(expr, src, s, env, depth)
            except _Undecidable:
                if md.group(1) != "auto":
                    raise
            return
        mf = re.match(r"(\w+)\s*\.\s*" + re.escape(self._cur) + r"\s*=\s*(.+)$", text, re.S)
        if mf:
            rhs = collapse(mf.group(2))
            if rhs in self._pvals:  # v4: a parameter whose value the call bound
                rhs = str(self._pvals[rhs])
            new = (self.fold_arg(rhs, src, s), src.where(s), "%s.%s = ..." % (mf.group(1), self._cur))
            self._assign(src, s, env, mf.group(1), new, cond)
            return
        if re.match(r"\w+\s*\.\s*\w+\s*=[^=]", text):
            return
        ma = re.match(r"(\w+)\s*=(?!=)\s*(.+)$", text, re.S)
        if ma and ma.group(1) in env:
            self._assign(src, s, env, ma.group(1), self.eval_traits(ma.group(2), src, s, env, depth), cond)

    def _assign(self, src, s, env, var, new, cond):
        if var not in env:
            raise _Undecidable("assignment to unknown traits variable '%s'" % var, src.where(s))
        if cond and repr(new[0]) != repr(env[var][0]):
            raise _Undecidable("%s is changed under a condition (if / loop) in '%s'" % (self._cur, var), src.where(s))
        env[var] = new

    def traits_fold(self, lane_name, pref_srcs, override_fn=None):
        """The foldOrder of the KernelLane<LaneName> registration: (value, where, detail) or an _Undecidable."""
        return self.traits_member("foldOrder", lane_name, pref_srcs, override_fn)

    def traits_member(self, field, lane_name, pref_srcs, override_fn=None, runtime=False):
        """The LaneTableTraits member `field` (foldOrder, dataDependentExtents) of the KernelLane<LaneName>
        registration: (value, where, detail) or an _Undecidable.  runtime=True (v5, the TRAIT_ facts): a value the text
        computes at run time is ("RUNTIME", expression, where) instead of an _Undecidable."""
        prev = self._cur
        prev_rt = self._runtime
        self._cur = field
        self._runtime = runtime
        try:
            return self._traits_member(lane_name, pref_srcs, override_fn)
        finally:
            self._cur = prev
            self._runtime = prev_rt

    def _traits_member(self, lane_name, pref_srcs, override_fn=None):
        try:
            pat = re.compile(r"\bKernelLane\s*<\s*(?:\w+::)*" + re.escape(lane_name) + r"\s*>\s+\w+\s*\{")
            pref_rels = set(s.rel for s in pref_srcs)
            self.idx.touch_substring(lane_name)
            groups = [pref_srcs] + [[self.idx.source(r) for r in self.idx.rels_with(lane_name) if r not in pref_rels]]
            found = []
            for grp in groups:
                for src in grp:
                    for m in pat.finditer(src.code):
                        found.append((src, m))
                if found:
                    break
            if not found:
                raise _Undecidable("no KernelLane<%s> registration found in the graph sources" % lane_name)
            exprs = set()
            results = []
            for src, m in found:
                b = m.end() - 1
                end = skip_balanced(src.code, b)
                args = split_args(src.code, b + 1, end - 1)
                if len(args) >= 3:
                    pos = src.code.find(args[2], b)
                    state = self.eval_traits(args[2], src, pos, {})
                else:
                    state = self.eval_traits("LaneTableTraits{}", src, m.start(), {})
                results.append((state, src.where(m.start())))
            if len(set(repr(r[0][0]) for r in results)) != 1:
                raise _Undecidable("KernelLane<%s> is registered with different %ss: %s" % (
                    lane_name, self._cur, "; ".join(r[1] for r in results)), results[0][1])
            (value, vwhere, via), reg_where = results[0]
            if override_fn is not None:
                osrc, ooff, oname = override_fn
                state = self.eval_call("", oname, osrc, ooff, {}, 0)
                value, vwhere, via = state
                return (value, vwhere, "%s (re-registration override %s at %s)" % (via, oname, osrc.where(ooff)))
            return (value, vwhere, "%s; KernelLane<%s> registered at %s" % (via, lane_name, reg_where))
        except _Undecidable as u:
            return u


_CHUNK_EXPR = {}


def _chunk_expr_text(repo):
    """The bool_constant expression of kernel_templates::LaneChunkedFold, read from KernelTemplates.h (None when it
    cannot be read; every LANE_CHUNKED_FOLD cell then carries its own UNDECIDABLE)."""
    repo = os.path.abspath(repo)
    if repo not in _CHUNK_EXPR:
        cd = _LaneReader(repo).chunk_def()
        _CHUNK_EXPR[repo] = None if isinstance(cd, _Undecidable) else cd[3]
    return _CHUNK_EXPR[repo]


def _region_lane_text(region):
    m = _LANE_TYPE_RE.match(region.src.code, region.decl_off)
    return collapse(m.group(1)) if m else None


def _engine_tensor_regions(repo, engine, facts):
    """Every tensor-table region an engine's locator reaches: [(region, scan, table, primary?, weaker?)] + sources."""
    loc = LOCATORS[engine]
    cache = _cache(repo)
    files = []
    for e in loc.get("tensor", []):
        rel = _entry(e)[0]
        if rel not in files:
            files.append(rel)
    for e in loc.get("expr", []):
        rel = _entry(e)[0]
        if rel not in files:
            files.append(rel)
    macro_files = list(loc.get("macros", []))
    sources = {}
    for rel in files + macro_files:
        try:
            sources[rel] = cache.get(rel)
        except FileNotFoundError:
            raise LocatorError("%s: %s: file not found" % (engine, graph_path(rel)))
    macros = Macros(list(sources.values()))
    regions = []
    for e in loc.get("tensor", []):
        rel, mode = _entry(e)
        for r in find_regions(sources[rel], "tensor", facts.engine_consts):
            if mode == "any" or r.engine == engine:
                regions.append(r)
    if not regions:
        raise LocatorError("%s: no TensorLaneTable declaration sealed for engine '%s' in %s" % (
            engine, engine, ", ".join(sources[_entry(e)[0]].rel for e in loc.get("tensor", []))))
    scans = []
    for r in regions:
        sc = scan_region(r, macros, facts, "tensor")
        table, _unnamed = build_table(sc, "tensor", facts)
        scans.append((r, sc, table))
    scans.sort(key=lambda rs: -len(rs[0].guard_atoms()))
    primary = scans[0][0]
    out = []
    for k, (r, sc, table) in enumerate(scans):
        out.append((r, sc, table, k == 0, (not k == 0) and r.guard_atoms() < primary.guard_atoms()))
    return out, list(sources.values())


def _undecidable_row(engine, why, where, role="engine"):
    c = _cell(UNDECIDABLE, why, where)
    f = dict((n, c) for n in LANE_FACT_NAMES)
    f[LF_PRESENTATION] = c
    return {"engine": engine, "lane": "<%s>" % role, "lane_type": None, "role": role, "region": where, "facts": f,
            "notes": [why]}


def _lane_ref(reader, lane_text, region_src, engine_sources):
    """The Ref of a lane type text; a template lane named without arguments is bound through the alias the engine's
    own sources give it (e.g. using NvrtcSimtLane = JitSimtLane<NvrtcSimtText>)."""
    res = reader.res
    segs, _sfx = _parse_segs(lane_text)
    if segs is None:
        return _Ref("unk", why="lane type text '%s' cannot be parsed" % lane_text, where=region_src.rel)
    name, args = segs[-1]
    ds = [d for d in reader.idx.decls(name) if not d.spec]
    note = ""
    if args is None and ds and ds[0].params:
        cands = {}
        for src in engine_sources:
            for m in re.finditer(r"\busing\s+(\w+)\s*=\s*((?:\w+::)*" + re.escape(name) + r"\s*<[^;]*>)\s*;", src.code):
                cands.setdefault(collapse(m.group(2)), []).append(src.where(m.start()))
        if len(cands) != 1:
            return _Ref("unk", why="template lane %s is named without arguments and the engine's sources give %d "
                        "instantiations (%s)" % (name, len(cands), "; ".join(sorted(cands))), where=ds[0].where)
        text = list(cands)[0]
        return res.resolve_text(text, None, region_src, 0, list(cands.values())[0][0])
    return res.resolve_text(lane_text, None, region_src, 0, region_src.rel)


def _rows_for_engine_raw(reader, repo, engine, facts, _stack=()):
    loc = LOCATORS.get(engine)
    if loc is None:
        return [_undecidable_row(engine, "engine has no locator in coverage_source.LOCATORS", "coverage_source.LOCATORS")]
    if "reregister" in loc:
        return _hexagon_rows(reader, repo, engine, loc, facts, _stack)
    try:
        regions, sources = _engine_tensor_regions(repo, engine, facts)
    except LocatorError as e:
        return [_undecidable_row(engine, "locator: %s" % e, graph_path(_entry(loc.get("tensor", [("?", None)])[0])[0]))]
    rows = []
    for region, sc, table, primary, weaker in regions:
        rows.append(_row_for_region(reader, engine, region, table, primary, weaker, sources))
    return rows


def _row_for_region(reader, engine, region, table, primary, weaker, sources, fold_override=None, role_note=""):
    lane_text = _region_lane_text(region)
    role = ("primary" if primary else ("twin (weaker guard)" if weaker else "twin")) + role_note
    if lane_text is None:
        return _undecidable_row(engine, "TensorLaneTable declaration text not parsed", region.where, role)
    ref = _lane_ref(reader, lane_text, region.src, sources)
    label = lane_text
    if ref.kind == "class":
        label = ref.show() if re.findall(r"[A-Za-z_]\w*", lane_text)[-1] == ref.inst.name else "%s = %s" % (
            lane_text, ref.show())
    if ref.kind != "class":
        row = _undecidable_row(engine, "lane type '%s' does not resolve to a struct definition: %s" % (
            lane_text, ref.why), ref.where or region.where, role)
        row["lane"] = lane_text
        row["lane_type"] = lane_text
        row["region"] = region.where
        return row
    inst = ref.inst
    short = _region_lane_text(region)
    traits_name = re.findall(r"[A-Za-z_]\w*", short)[-1] if "<" not in short else None
    if traits_name is None:
        traits_name = re.findall(r"[A-Za-z_]\w*", short.split("<")[0])[-1]
    pref = [region.src] + [s for s in sources if s is not region.src]
    fold = reader.traits_fold(traits_name, pref, fold_override)
    dde = reader.traits_member("dataDependentExtents", traits_name, pref, fold_override)
    ctx = {"inst": inst, "reduce": table.get("REDUCE"), "contract": table.get("CONTRACT"), "fold": fold, "dde": dde,
           "table": table}
    cells = reader.facts_for(ctx)
    cells.update(_v3_row_cells(reader, engine, region, inst, short, sources))
    v4cells, tcells, tfacts = _v4_row_cells(reader, table, traits_name, pref, fold_override, inst)
    cells.update(v4cells)
    return {"engine": engine, "lane": label, "lane_type": lane_text, "role": role, "region": region.where,
            "guard": _guard_text(region.guard), "facts": cells, "traits": tcells, "trait_facts": tfacts, "notes": [],
            "_inst": inst}


def _hexagon_rows(reader, repo, engine, loc, facts, stack):
    rel, base_engine = loc["reregister"]
    cache = _cache(repo)
    src = cache.get(rel)
    pat = re.compile(r"reRegisterLaneTablesAs\s*\(\s*(?:\w+::)*(kEngine\w+)\s*,\s*(?:\w+::)*(kEngine\w+)\s*(?:,\s*&?\s*(\w+))?")
    found = None
    for m in pat.finditer(src.code):
        if facts.engine_consts.get(m.group(1)) == base_engine and facts.engine_consts.get(m.group(2)) == engine:
            found = m
    if found is None:
        return [_undecidable_row(engine, "no reRegisterLaneTablesAs(%s -> %s) call in %s" % (base_engine, engine, src.rel),
                                 src.rel)]
    where = src.where(found.start())
    # the call is preceded by the source engine's own ensure...Metadata() registration; that function registers the
    # KernelLane the re-registration copies
    fn_regs = [f for f in reader.idx.functions("ensureHexagonLaneTables", r"std::string")
               if f[0] is src]
    ensure = None
    if fn_regs:
        bo, be = fn_regs[0][5]
        body = src.code[bo:be]
        em = re.search(r"\b(ensure\w+)\s*\(\s*\)\s*;", body)
        if em:
            ensure = em.group(1)
    if ensure is None:
        return [_undecidable_row(engine, "the re-registration's source registration function is not named before the "
                                 "call", where)]
    efns = reader.idx.functions(ensure, r"void")
    if len(efns) != 1:
        return [_undecidable_row(engine, "%s is defined %d times" % (ensure, len(efns)), where)]
    esrc, eoff, _q, _k, _n, (bo, be), _p, _c = efns[0]
    rm = re.search(r"registerLaneTables\s*\(\s*(?:\w+::)*(kEngine\w+)\s*,\s*&?\s*(\w+)", esrc.code[bo:be])
    if not rm or facts.engine_consts.get(rm.group(1)) != base_engine:
        return [_undecidable_row(engine, "%s does not register %s's lane tables" % (ensure, base_engine), esrc.where(eoff))]
    getter = rm.group(2)
    gm = reader.idx.functions(getter, r"(?:const\s+)?(?:\w+::)*KernelLane\s*<\s*\w+\s*>")
    if not gm:
        return [_undecidable_row(engine, "registered table accessor %s not found" % getter, esrc.where(eoff))]
    gsrc, goff = gm[0][0], gm[0][1]
    lm = re.compile(r"KernelLane\s*<\s*(\w+)\s*>").search(gsrc.code, goff)
    base_lane = lm.group(1) if lm else None
    # the override: third argument of the call, a traits function evaluated like any other traits expression
    override = None
    if found.group(3):
        ofns = reader.idx.functions(found.group(3), r"(?:\w+::)*LaneTableTraits")
        ofns = [f for f in ofns if f[0] is src]
        if len(ofns) == 1:
            override = (src, ofns[0][1], found.group(3))
    try:
        regions, sources = _engine_tensor_regions(repo, base_engine, facts)
    except LocatorError as e:
        return [_undecidable_row(engine, "locator of %s: %s" % (base_engine, e), where)]
    rows = []
    for region, sc, table, primary, weaker in regions:
        lt = re.findall(r"[A-Za-z_]\w*", _region_lane_text(region) or "")
        if lt and lt[-1] == base_lane:
            row = _row_for_region(reader, engine, region, table, True, False, sources, fold_override=override,
                                  role_note=" (re-registered from %s via %s at %s)" % (base_engine, ensure, where))
            rows.append(row)
    if not rows:
        return [_undecidable_row(engine, "lane type %s registered by %s has no tensor region in %s's sources" % (
            base_lane, ensure, base_engine), where)]
    return rows


# ---------------------------------------------------------------------------
# REGISTRATIONS: the lane type each engine REGISTERS (planner / checkable registry)
# ---------------------------------------------------------------------------
# GraphBackend admission reads the PLANNER registry (RowDispatch.h registerLaneTables / reRegisterLaneTablesAs); the
# CHECKABLE registry (registerCheckableLaneTables) is never read by admission.  The registered type is not always the
# emitting type, so every registration call is found by scanning the source text, its lane type is resolved from the
# explicit template argument or else from the accessor's declared `KernelLane<T>` return type, and its enclosing
# preprocessor guard is recorded.  A call whose type cannot be resolved is UNDECIDABLE with the blocking line.
PLANNER = "PLANNER"
CHECKABLE = "CHECKABLE"
_REG_CALL = re.compile(r"\b(registerLaneTables|registerCheckableLaneTables|reRegisterLaneTablesAs)\b")
_REG_REGISTRY = {"registerLaneTables": PLANNER, "registerCheckableLaneTables": CHECKABLE}


def _in_string(code, off):
    ls = code.rfind("\n", 0, off) + 1
    return len(re.findall(r'(?<!\\)"', code[ls:off])) % 2 == 1


def _reg_key(ref, text):
    if ref is not None and ref.kind == "class":
        return ref.key()
    return _norm_leaf(text) if text else None


def _row_key(row):
    inst = row.get("_inst")
    if inst is not None:
        return inst.key()
    return _norm_leaf(row["lane_type"]) if row.get("lane_type") else None


def _accessor_lane(reader, arg, src, off):
    """The `KernelLane<T>` type text of the accessor a registration call passes: (T text, accessor SourceFile, where)."""
    a = collapse(arg).lstrip("&").strip()
    m = re.fullmatch(r"(?:\w+::)*(\w+)", a)
    if not m:
        raise _Undecidable("the accessor argument '%s' is not a function name" % a[:80], src.where(off))
    fname = m.group(1)
    fns = reader.idx.functions(fname, r"(?:const\s+)?(?:\w+::)*KernelLane\s*<[^;(){}]*>")
    found = {}
    for fsrc, foff, _q, _k, _n, _b, p, _c in fns:
        tm = re.search(r"KernelLane\s*<(.*)>\s*&?\s*(?:\w+::)*\w+\s*$", fsrc.code[foff:p], re.S)
        if tm:
            found.setdefault(collapse(tm.group(1)), (fsrc, fsrc.where(foff)))
    if not found:
        raise _Undecidable("no definition of the accessor %s returning KernelLane<T> was found" % fname, src.where(off))
    if len(found) != 1:
        raise _Undecidable("the accessor %s is defined with %d different KernelLane<T> return types (%s)" % (
            fname, len(found), "; ".join("%s at %s" % (t, v[1]) for t, v in sorted(found.items()))), src.where(off))
    text = list(found)[0]
    return text, found[text][0], found[text][1]


def _registrations(reader, facts):
    """{"calls": [record], "skipped": [{where, name, why}]}: every registerLaneTables / registerCheckableLaneTables /
    reRegisterLaneTablesAs call under libnd4j/include/graph, a re-registration resolved to the type its source engine
    registers in the PLANNER registry."""
    if reader._regs is not None:
        return reader._regs
    calls = []
    skipped = []
    for rel in reader.idx.rels:
        if not _REG_CALL.search(reader.idx.raw[rel]):
            continue
        src = reader.idx.source(rel)
        code = src.code
        n = len(code)
        for m in _REG_CALL.finditer(code):
            name = m.group(1)
            k = skip_ws(code, m.end(), n)
            targ = None
            if k < n and code[k] == "<":
                e = _skip_angle(code, k)
                targ = collapse(code[k + 1:e - 1])
                k = skip_ws(code, e, n)
            where = src.where(m.start())
            if k >= n or code[k] != "(" or _in_string(code, m.start()):
                skipped.append({"where": where, "name": name, "why": "the name is not followed by a call"})
                continue
            close = skip_balanced(code, k)
            args = split_args(code, k + 1, close - 1)
            if args and re.match(r"const\s+char\b", args[0]):
                skipped.append({"where": where, "name": name, "why": "declaration or definition (first parameter is a "
                                                                     "const char* engine name)"})
                continue
            rec = {"call": name, "registry": PLANNER if name == "reRegisterLaneTablesAs" else _REG_REGISTRY[name],
                   "where": where, "guard": _guard_text(src.guard_at(m.start())), "src": src, "off": m.start(),
                   "engine": None, "lane_text": None, "ref": None, "via": "", "undecidable": None,
                   "type_key": None, "source_engine": None, "override": None}
            if name == "reRegisterLaneTablesAs":
                s_eng = resolve_engine_arg(args[0], facts.engine_consts) if len(args) > 0 else None
                d_eng = resolve_engine_arg(args[1], facts.engine_consts) if len(args) > 1 else None
                if s_eng is None or d_eng is None:
                    skipped.append({"where": where, "name": name, "why": "an engine argument is not a kEngine constant"})
                    continue
                rec["engine"] = d_eng
                rec["source_engine"] = s_eng
                if len(args) > 2:
                    rec["override"] = collapse(args[2]).lstrip("&")
                rec["via"] = "re-registration of %s's PLANNER registration" % s_eng
                calls.append(rec)
                continue
            eng = resolve_engine_arg(args[0], facts.engine_consts) if args else None
            if eng is None:
                skipped.append({"where": where, "name": name, "why": "the engine argument is not a kEngine constant"})
                continue
            rec["engine"] = eng
            try:
                if targ is not None:
                    rec["lane_text"] = targ
                    rec["via"] = "explicit template argument <%s>" % targ
                    asrc = src
                else:
                    if len(args) < 2:
                        raise _Undecidable("the call names no accessor", where)
                    text, asrc, acc_where = _accessor_lane(reader, args[1], src, m.start())
                    rec["lane_text"] = text
                    rec["via"] = "accessor %s returns KernelLane<%s> (%s)" % (collapse(args[1]).lstrip("&"), text, acc_where)
                rec["ref"] = _lane_ref(reader, rec["lane_text"], asrc, [asrc])
                rec["type_key"] = _reg_key(rec["ref"], rec["lane_text"])
            except _Undecidable as u:
                rec["undecidable"] = (u.why, u.where or where)
            calls.append(rec)
    # a re-registration copies the source engine's PLANNER registration (repeat for a chain of re-registrations)
    for _ in range(4):
        for rec in calls:
            if rec["call"] != "reRegisterLaneTablesAs" or rec["lane_text"] is not None or rec["undecidable"]:
                continue
            base = [c for c in calls if c is not rec and c["registry"] == PLANNER and c["engine"] == rec["source_engine"]
                    and (c["call"] != "reRegisterLaneTablesAs" or c["lane_text"] is not None or c["undecidable"])]
            if any(b["undecidable"] for b in base):
                rec["undecidable"] = ("the source engine %s has a PLANNER registration whose lane type is undecidable: %s" % (
                    rec["source_engine"], [b["undecidable"][0] for b in base if b["undecidable"]][0]), rec["where"])
                continue
            keys = sorted(set(b["type_key"] for b in base if b["type_key"]))
            if not base:
                rec["undecidable"] = ("the source engine %s has no PLANNER registration to copy" % rec["source_engine"],
                                      rec["where"])
            elif len(keys) != 1:
                rec["undecidable"] = ("the source engine %s registers %d different lane types (%s) in the PLANNER registry; "
                                      "which one the call copies is decided at run time" % (
                                          rec["source_engine"], len(keys), ", ".join(keys)), rec["where"])
            else:
                b = [x for x in base if x["type_key"] == keys[0]][0]
                rec["lane_text"] = b["lane_text"]
                rec["ref"] = b["ref"]
                rec["type_key"] = b["type_key"]
                rec["via"] += " (%s: %s)" % (b["where"], b["via"])
    reader._regs = {"calls": calls, "skipped": skipped}
    return reader._regs


def _attach_registries(reader, facts, engine, rows):
    """Every row gains "registries": the registrations whose lane type is the row's lane type; a registration that no row
    carries (or whose type is undecidable) becomes a registered-only row whose facts are UNDECIDABLE."""
    for row in rows:
        row["registries"] = []
    out = list(rows)
    for rec in _registrations(reader, facts)["calls"]:
        if rec["engine"] != engine:
            continue
        entry = {"registry": rec["registry"], "where": rec["where"], "guard": rec["guard"]}
        if rec["undecidable"]:
            why, at = rec["undecidable"]
            extra = _undecidable_row(engine, "registration at %s: %s" % (rec["where"], why), at, "registered-only")
            extra["lane"] = rec["lane_text"] or "<undecidable registration>"
            extra["registries"] = [entry]
            out.append(extra)
            continue
        hit = [r for r in rows if _row_key(r) == rec["type_key"]]
        for r in hit:
            r["registries"].append(dict(entry))
        if not hit:
            why = ("registered lane type %s has no TensorLaneTable region among the engine's locator sources, so its facts "
                   "cannot be read" % (rec["ref"].show() if rec["ref"] is not None and rec["ref"].kind == "class"
                                       else rec["lane_text"]))
            extra = _undecidable_row(engine, "registration at %s: %s" % (rec["where"], why), rec["where"], "registered-only")
            extra["lane"] = rec["ref"].show() if rec["ref"] is not None and rec["ref"].kind == "class" else rec["lane_text"]
            extra["registries"] = [entry]
            out.append(extra)
    return out


def _rows_for_engine(reader, repo, engine, facts, _stack=()):
    return _attach_registries(reader, facts, engine, _rows_for_engine_raw(reader, repo, engine, facts, _stack))


def _row_roles(row):
    """admission / emitting / checkable: which of the three the row's lane type is (registries + the deepest guard)."""
    roles = []
    regs = row.get("registries", [])
    if any(g["registry"] == PLANNER for g in regs):
        roles.append("admission")
    if row["role"].startswith("primary"):
        roles.append("emitting")
    if any(g["registry"] == CHECKABLE for g in regs):
        roles.append("checkable")
    return roles


def _combine_cells(cells, labels):
    """One cell for several admission rows (PLANNER registrations under different guards): the common verdict, else
    UNDECIDABLE naming each type's verdict."""
    if len(set(c[0] for c in cells)) == 1:
        return cells[0]
    return (UNDECIDABLE, "the PLANNER registrations name different lane types and they differ on this fact: %s" % "; ".join(
        "%s: %s" % (l, c[0]) for l, c in zip(labels, cells)), cells[0][2])


def _admission_parts(engine, rows):
    """(summary, aux) for one engine's rows; the summary is the documented admission shape, aux the cells it came from."""
    adm = [r for r in rows if any(g["registry"] == PLANNER for g in r.get("registries", []))]
    emit = [r for r in rows if r["role"].startswith("primary")]
    chk = [r for r in rows if any(g["registry"] == CHECKABLE for g in r.get("registries", []))]
    adm_labels = [r["lane"] for r in adm]
    if not adm:
        adm_type = None
    elif len(set(adm_labels)) == 1:
        adm_type = adm_labels[0]
    else:
        adm_type = []
        for r in adm:
            for g in r["registries"]:
                if g["registry"] == PLANNER:
                    adm_type.append({"lane": r["lane"], "guard": g["guard"], "where": g["where"]})
    emit_row = emit[0] if emit else None
    chk_labels = sorted(set(r["lane"] for r in chk))
    names = list(LANE_FACT_NAMES) + [LF_PRESENTATION]
    adm_cells = {}
    for f in names:
        if adm:
            adm_cells[f] = _combine_cells([r["facts"][f] for r in adm], adm_labels)
        else:
            adm_cells[f] = (UNDECIDABLE, "no registerLaneTables / reRegisterLaneTablesAs call names this engine: it has no "
                                         "admission lane type", "")
    pres = adm_cells[LF_PRESENTATION][0]
    facts_out = {}
    divergent = []
    for f in LANE_FACT_NAMES:
        v, d, w = adm_cells[f]
        cell = {"verdict": v, "detail": d, "source": w}
        if emit_row is not None and emit_row["facts"][f][0] != v:
            cell["emitting_verdict"] = emit_row["facts"][f][0]
            divergent.append(f)
        if chk:
            cvs = sorted(set(r["facts"][f][0] for r in chk))
            cv = "|".join(cvs)
            if cv != v:
                cell["checkable_verdict"] = cv
        facts_out[f] = cell
    # v5: the TRAIT_ facts of the admission type (an ADMISSION trait no v4 fact states), the same cell shape
    tnames = []
    for r in rows:
        for k in r.get("trait_facts", {}):
            if k not in tnames:
                tnames.append(k)
    tmissing = (UNDECIDABLE, "the trait is not read for this row", "")
    trait_out = {}
    trait_div = []
    for f in tnames:
        if adm:
            v, d, w = _combine_cells([r.get("trait_facts", {}).get(f, tmissing) for r in adm], adm_labels)
        else:
            v, d, w = (UNDECIDABLE, "no admission lane type", "")
        cell = {"verdict": v, "detail": d, "source": w}
        if emit_row is not None:
            ev = emit_row.get("trait_facts", {}).get(f, tmissing)[0]
            if ev != v:
                cell["emitting_verdict"] = ev
                trait_div.append(f)
        if chk:
            cv = "|".join(sorted(set(r.get("trait_facts", {}).get(f, tmissing)[0] for r in chk)))
            if cv != v:
                cell["checkable_verdict"] = cv
        trait_out[f] = cell
    summary = {"engine": engine, "admission_type": adm_type, "emitting_type": emit_row["lane"] if emit_row else None,
               "checkable_type": (chk_labels[0] if len(chk_labels) == 1 else (chk_labels or None)),
               "presentation": "WHOLE" if pres == HOLDS else ("POSITION" if pres == ABSENT else "UNDECIDABLE"),
               "facts": facts_out, "divergent": divergent, "trait_facts": trait_out, "trait_divergent": trait_div}
    aux = {"adm": adm_cells, "emit": emit_row["facts"] if emit_row else None}
    return summary, aux


def _admission_summaries(rows):
    by = {}
    order = []
    for r in rows:
        if r["engine"] not in by:
            by[r["engine"]] = []
            order.append(r["engine"])
        by[r["engine"]].append(r)
    return dict((e, _admission_parts(e, by[e])) for e in order)


def read_lane_admission(repo, engine, _reader=None):
    """The admission summary of one engine: which lane type its PLANNER registration names (the type admission runs on),
    which row emits, which type is registered checkable-only, and every lane fact on the admission type."""
    repo = os.path.abspath(repo)
    return _admission_parts(engine, read_lane_fact_rows(repo, engine, _reader))[0]


def read_lane_registrations(repo):
    """Every registration call found under libnd4j/include/graph: {"calls": [...], "skipped": [...]} (no SourceFile /
    Ref objects: file:line text only)."""
    repo = os.path.abspath(repo)
    reader = _LaneReader(repo)
    reg = _registrations(reader, read_facts(repo))
    calls = []
    for c in reg["calls"]:
        calls.append(dict((k, c[k]) for k in ("call", "registry", "engine", "where", "guard", "lane_text", "via",
                                              "undecidable", "source_engine", "override")))
        calls[-1]["type_key"] = c["type_key"]
    return {"calls": calls, "skipped": list(reg["skipped"])}


def read_lane_fact_rows(repo, engine, _reader=None):
    repo = os.path.abspath(repo)
    facts = read_facts(repo)
    reader = _reader or _LaneReader(repo)
    return _rows_for_engine(reader, repo, engine, facts)


def read_lane_facts(repo, engine):
    """{lane label: {fact name: (verdict, detail, "file:line")}} for one engine; see the section comment above."""
    out = {}
    for row in read_lane_fact_rows(repo, engine):
        if row["role"] == "registered-only":  # a registration with no region: reported by the admission API only
            continue
        label = row["lane"]
        k = label
        n = 2
        while k in out:
            k = "%s#%d" % (label, n)
            n += 1
        out[k] = row["facts"]
    return out


def _lane_fact_engines(repo):
    facts = read_facts(repo)
    engines = list(facts.engines)
    for e in LOCATORS:
        if e not in engines:
            engines.append(e)
    return engines


def read_all_lane_fact_rows(repo):
    repo = os.path.abspath(repo)
    reader = _LaneReader(repo)
    facts = read_facts(repo)
    rows = []
    for engine in _lane_fact_engines(repo):
        rows.extend(_rows_for_engine(reader, repo, engine, facts))
    return rows, reader.idx.digest()


def _read_all_lane_facts_uncached(repo):
    repo = os.path.abspath(repo)
    reader = _LaneReader(repo)
    facts = read_facts(repo)
    out = {}
    for engine in _lane_fact_engines(repo):
        d = {}
        for row in _rows_for_engine(reader, repo, engine, facts):
            if row["role"] == "registered-only":
                continue
            k = row["lane"]
            n = 2
            while k in d:
                k = "%s#%d" % (row["lane"], n)
                n += 1
            d[k] = row["facts"]
        out[engine] = d
    return out


def render_lane_facts(repo, rows=None, digest=None, checks=None):
    if rows is None:
        rows, digest = read_all_lane_fact_rows(repo)
    if checks is None:
        checks = read_declaration_checks(repo, rows)
    out = []
    w = out.append
    vocab, n_enum = read_lane_vocabulary(repo, rows)
    w("# Lane fact vocabulary (scope: TYPE = a constant of the lane type, PER_CALL = decided per dispatch, DEVICE = a fact of "
      "the admission device; group: `-` or the group the tree names for the fact; PENDING_ENUMERATOR = a lane fact the "
      "reader states that the tree's ProgramCondition does not name yet; TRAIT_READER_DEFINED = a TRAIT_ fact, an "
      "admission-read trait the reader states, owned by the reader and not a ProgramCondition enumerator)")
    w("")
    for name in LANE_FACT_NAMES:
        v = vocab[name]
        w("VOCAB %s scope=%s group=%s %s%s" % (name, v["scope"], v["group"],
                                               "PENDING_ENUMERATOR " if v.get("status") == "PENDING_ENUMERATOR" else "",
                                               v["source"]))
    trait_vocab = [n for n in vocab if vocab[n].get("status") == "TRAIT_READER_DEFINED"]
    for name in trait_vocab:
        v = vocab[name]
        w("VOCAB %s scope=%s group=%s TRAIT_READER_DEFINED admission_read=%s %s" % (
            name, v["scope"], v["group"], v["admission_read"], v["source"]))
    w("VOCAB_TRAIT_FACTS %d reader-defined TRAIT_ facts (scope TYPE %d, DEVICE %d)" % (
        len(trait_vocab), sum(1 for n in trait_vocab if vocab[n]["scope"] == "TYPE"),
        sum(1 for n in trait_vocab if vocab[n]["scope"] == "DEVICE")))
    n_enum_facts = sum(1 for n in LANE_FACT_NAMES if vocab[n]["enumerator"])
    pending = [n for n in LANE_FACT_NAMES if vocab[n].get("status") == "PENDING_ENUMERATOR"]
    w("VOCAB_ENUMERATORS %d of the %d lane facts are ProgramCondition enumerators (kernelspec/ProgramPrimitives.h declares %s "
      "enumerators in all)%s" % (n_enum_facts, len(LANE_FACT_NAMES), n_enum if n_enum is not None else "UNDECIDABLE",
                                 ("; PENDING_ENUMERATOR %d: %s" % (len(pending), ", ".join(pending))) if pending else ""))
    w("")
    w("# Lane facts, read from lane C++ source text only")
    w("")
    w("Derived by `tools/agent-workflow/coverage_source.py lane-facts` from the text of `libnd4j/include/graph/**`. "
      "Each fact is the central test's own definition (named in the legend) applied to the lane's struct text, bases "
      "and aliases followed. No build, JVM or repository code was executed.")
    if digest:
        w("")
        w("Source fingerprint: %d files under libnd4j/include/graph, sha256 %s." % (digest[1], digest[0]))
    w("")
    w("## Legend")
    w("")
    w("| letter | verdict | meaning |")
    w("|---|---|---|")
    w("| `H` | HOLDS | the fact is true of the lane |")
    w("| `-` | ABSENT | the fact is false of the lane |")
    w("| `C` | PER_CALL | decided per dispatch call (not a lane constant) |")
    w("| `A` | PER_ARTIFACT | decided by the native artifact the library is built for |")
    w("| `u` | UNDECIDABLE | the text cannot decide it; the blocking line is listed below |")
    w("| `?` | CONDITIONAL | holds only under a run-time guard the text names (a function); the reader evaluates the guard both ways |")
    w("| `D` | PER_DEVICE | derived from a run-time device query (the device registering its profile decides) |")
    w("")
    w("Role column: `admission` = the lane type a PLANNER registration (`registerLaneTables` / `reRegisterLaneTablesAs`) "
      "names, the type GraphBackend admission runs on; `emitting` = the deepest-guard lane type (the one that compiles "
      "and emits); `checkable` = the type `registerCheckableLaneTables` names (never read by admission). Several roles "
      "that hold are joined with `+`; `none` = the type is registered nowhere and is not the emitting one.")
    w("")
    chunk_expr = _chunk_expr_text(repo)
    defs = [
        (LF_REDUCE_EXPANDED, "TensorLaneTable declares REDUCE as expand; PER_CALL when an EMIT lane declares "
                             "kExpandsOrderedReduce (KernelTemplates.h reduceExpands)"),
        (LF_CONTRACT_EXPANDED, "contractExpandsFor decides per dispatch (RowDispatchTemplates.h)"),
        (LF_INDEX_BRIDGE, "LaneIndexBridge<Lane>::available (RowDispatch.h): Value == Index, or valueFromIndex + "
                          "indexFromValue"),
        (LF_INPUT_WRITE, "LaneInputWrite<Lane>::available (RowDispatch.h): mutableTensorArguments, or storeInputTensor "
                         "and loadOutputTensor"),
        (LF_OUTPUT_READ, "HasOutputRead<Lane> (KernelTemplates.h): loadOutputTensor(int, const vector<Index>&)"),
        (LF_TENSORIZED, "carried::HasTensorizedCarriedRegion<Lane> (CarriedStageHooks.h): a nested "
                        "TensorizedCarriedRegionProvider type"),
        (LF_NATIVE_SCAN, "scan_stage::native::HasNativeScanRegion<Lane> (ScanStageHooks.h): const admitNativeScan("
                         "ScanMonoid, bool, bool) and emitNativeScan(const Value&, size_t, ScanMonoid, bool, bool)"),
        (LF_FOLD_HOST, "LaneTableTraits::foldOrder == HOST_CHUNKS in the lane's registration"),
        (LF_FOLD_DEVICE, "LaneTableTraits::foldOrder == DEVICE_BLOCK (the default)"),
        (LF_CHUNKED, "kernel_templates::LaneChunkedFold<Lane> (KernelTemplates.h: %s; i.e. a parallelChunks member or "
                     "kFoldsChunksInProgram = true)" % (
                         "`%s`" % chunk_expr if chunk_expr else "definition not read, see the cells")),
        (LF_DATA_DEP, "LaneTableTraits::dataDependentExtents of the lane's registered traits (KernelTemplates.h; default "
                      "false; set by sizingDataDependentExtents())"),
        (LF_WS_COORDS, "HasWholeSpaceCoordinates<Lane> (IndexedWriteStageHooks.h) as admitFamilyStage(COMPACTION) consults "
                       "it: a WHOLE lane declaring the hook is asked wholeSpaceCoordinatesReason per dispatch (PER_CALL); a "
                       "WHOLE lane without it declines the coordinate stage (ABSENT); a POSITION lane never reaches it"),
        (LF_SELECT_OPERANDS, "whole-space COMPACTION SELECT on whole operands: indexed_write::wholeOperandSelection decides "
                             "per dispatch from the lane's RESHAPE / BROADCAST tokens (PER_CALL); ABSENT on a POSITION lane"),
        (LF_SELECT_POSITION, "whole-space COMPACTION SELECT as per-position stages (the fall-through of "
                             "wholeOperandSelection; PER_CALL); HOLDS on a POSITION lane, whose SELECT is always per position"),
        (LF_IDIOM_MAX, "the lane's ExprLaneTable maps kernelspec::SelectCompareIdiom::MAX (`.mapIdiom(SelectCompareIdiom::MAX, "
                       "...)` in the table builder; ExprLaneTable::mapIdiom, KernelExprEmitter.h; enum in KernelExpr.h); "
                       "CONDITIONAL when the call is under a run-time `if` naming a function"),
        (LF_IDIOM_MIN, "the lane's ExprLaneTable maps SelectCompareIdiom::MIN (same reading as IDIOM_MAX)"),
        (LF_IDIOM_MAX_SWAPPED, "the lane's ExprLaneTable maps SelectCompareIdiom::MAX_SWAPPED (same reading as IDIOM_MAX)"),
        (LF_DEVICE_FLUSH, "activeDeviceComparisonsFlush (impl/DeviceProfile.cpp) for the engine's registered device profile: "
                          "FloatEnvironment::comparisonsPreserveSubnormals or preservesInfNan is false (defaults in "
                          "DeviceProfile.h); HOLDS = set to flush by a literal, PER_DEVICE = set from a run-time device query "
                          "or under a run-time condition, ABSENT = no profile of the engine sets either field away from its "
                          "default (or the engine registers no profile); the same cell on every lane row of the engine. v4 "
                          "control-flow rule: HOLDS only for an unconditional top-level literal assignment in the profile "
                          "function; a literal flushing value under #if / #ifdef, an if / else / switch block, a loop, or "
                          "after a conditional return (also through a helper called under one) is PER_DEVICE and the guard "
                          "is named in the detail"),
        (LF_OFFSET_EXPANDED, "TensorLaneTable::mode(TensorOp::OFFSET) == EXPAND: the lane's tensor table declares OFFSET "
                             "with `.expand(TensorOp::OFFSET...)` (read like REDUCE_EXPANDED; ProgramCondition::OFFSET_EXPANDED, "
                             "ProgramPrimitives.h, TYPE scope)"),
        (LF_BELOW_EXPANDED, "TensorLaneTable::mode(TensorOp::BELOW) == EXPAND: the lane's tensor table declares BELOW with "
                            "`.expand(TensorOp::BELOW...)` (read like OFFSET_EXPANDED, from the BELOW cell; "
                            "ProgramCondition::BELOW_EXPANDED, ProgramPrimitives.h, TYPE scope): admitBelow then walks "
                            "belowLessGraph through the lane's expression table"),
        (LF_FLOAT_ONLY_INDEX, "LaneTableTraits::floatOnlyIndexArithmetic of the lane's registered traits (KernelTemplates.h; "
                              "default false; set by withFloatOnlyIndexArithmetic()); read by positionIndexType "
                              "(RowDispatchTemplates.h). PENDING_ENUMERATOR: not a ProgramCondition enumerator in the tree yet"),
        (LF_GUARD_NORM_INT32, "LaneTableTraits::guardNormalizedInt32Controls of the lane's registered traits (KernelTemplates.h; "
                              "default false; set by takingGuardNormalizedInt32Controls()); read by "
                              "RowDispatchTemplates.h. PENDING_ENUMERATOR: not a ProgramCondition enumerator in the tree yet"),
        (LF_INDEX_REGION_INT32, "INT32 is in LaneTableTraits::indexRegionTypes of the lane's registered traits "
                                "(KernelLaneTables.h; default empty; set by withIndexRegionTypes({...})): the lane binds the "
                                "INT32 position region an expanded OFFSET / BELOW enters (choosePositionType step 2). The "
                                "catalog gate proves the declaration equal to the lane's bindTypes "
                                "(LANE_INDEX_REGION_DECLARATION); admission never reads it"),
        (LF_INDEX_REGION_INT64, "INT64 is in LaneTableTraits::indexRegionTypes (as LANE_INDEX_REGION_INT32); when it HOLDS, "
                                "an expanded OFFSET / BELOW decides its span without a per-call condition"),
        (LF_PRESENTATION, "informational: `static constexpr bool wholeSpace` (WHOLE / POSITION)"),
    ]
    w("| column | fact | definition read |")
    w("|---|---|---|")
    for name, text in defs:
        w("| %s | `%s` | %s |" % (LANE_FACT_SHORT[name], name, text))
    w("")
    w("## Lanes x facts")
    w("")
    cols = list(LANE_FACT_NAMES) + [LF_PRESENTATION]
    w("| engine | lane | role | " + " | ".join(LANE_FACT_SHORT[c] for c in cols) + " |")
    w("|---|---|---|" + "|".join([":-:"] * len(cols)) + "|")
    for row in rows:
        cells = []
        for c in cols:
            v = row["facts"][c]
            if c == LF_PRESENTATION:
                if v[0] == UNDECIDABLE:
                    cells.append("u")
                else:
                    cells.append("WHOLE" if v[0] == HOLDS else "POSITION")
            else:
                cells.append(LANE_FACT_LETTER[v[0]])
        roles = "+".join(_row_roles(row)) or "none"
        if "re-registered" in row["role"]:
            roles += row["role"][row["role"].index(" (re-registered"):]
        w("| %s | `%s` | %s | %s |" % (row["engine"], row["lane"], roles, " | ".join(cells)))
    w("")
    w("## Lanes x admission traits (TRAIT_ facts, v5)")
    w("")
    w("Each TRAIT_ fact states an admission-read trait no v4 fact states (the call-graph classification below decides "
      "ADMISSION). Cell: `H` HOLDS, `-` ABSENT, `D` PER_DEVICE (computed at run time, the expression is named in the cell), "
      "`?` CONDITIONAL, `u` UNDECIDABLE, `C` PER_CALL, `A` PER_ARTIFACT, `=v` a VALUE fact carrying the value v.")
    w("")
    tf_names = list(vocab_trait_names(rows))
    if tf_names:
        w("| engine | lane | role | " + " | ".join(tf_names) + " |")
        w("|---|---|---|" + "|".join([":-:"] * len(tf_names)) + "|")
        for row in rows:
            roles = "+".join(_row_roles(row)) or "none"
            tfc = row.get("trait_facts", {})
            w("| %s | `%s` | %s | %s |" % (row["engine"], row["lane"], roles, " | ".join(
                _trait_cell_text(tfc[n]) if n in tfc else "n/a" for n in tf_names)))
    else:
        w("none")
    w("")
    w("## Registrations")
    w("")
    w("| engine | lane type | registry | call | guard |")
    w("|---|---|---|---|---|")
    n_reg = 0
    for row in rows:
        for g in row.get("registries", []):
            n_reg += 1
            w("| %s | `%s` | %s | %s | `%s` |" % (row["engine"], row["lane"], g["registry"], g["where"], g["guard"] or "(none)"))
    if not n_reg:
        w("| none | | | | |")
    w("")
    w("## Admission versus emitting type")
    w("")
    n_div = 0
    for engine, (summary, aux) in _admission_summaries(rows).items():
        if not summary["divergent"]:
            continue
        adm_t = summary["admission_type"]
        if adm_t is None:
            adm_s = "(no PLANNER registration)"
        elif isinstance(adm_t, str):
            adm_s = adm_t
        else:
            adm_s = "; ".join("%s (%s)" % (a["lane"], a["guard"] or "no guard") for a in adm_t)
        for f in summary["divergent"]:
            n_div += 1
            ac, ec = aux["adm"][f], aux["emit"][f]
            w("- %s / %s: admission %s on `%s` [%s] vs emitting %s on `%s` [%s]" % (
                engine, f, ac[0], adm_s, ac[2] or "?", ec[0], summary["emitting_type"], ec[2] or "?"))
    if not n_div:
        w("none")
    w("")
    w("## Twin drift")
    w("")
    w("One line per fact whose cell differs between the admission lane type (PLANNER registration) and the engine's "
      "emitting type, or its checkable type. PER_* / CONDITIONAL cells differ when verdict or detail differ; an "
      "UNDECIDABLE cell on either side is a line. v4: also one line per admission-read trait no fact states "
      "(`TRAIT:<name>`, see the admission-read trait sweep below): a LaneTableTraits member of the two registrations, or "
      "the name-level presence of the members an SFINAE trait detects on the two lane structs.")
    w("")
    notes = []
    drifts = _twin_drift(rows, notes)
    w("`TWIN_DRIFT_LOCATION_ONLY` lines (after the total) are PER_* pairs whose details are identical once the file:line "
      "locations of each lane's own table cells are removed: not drift, listed so a literal comparison can be made.")
    w("")
    for line in _twin_drift_lines(drifts, notes):
        w(line)
    w("")
    w("## Declaration drift (`lane-facts --check-declarations`)")
    w("")
    w("`POLICY_DRIFT`: per engine, LaneTableTraits::dataDependentExtents of the admission lane type (what admission reads, "
      "LANE_DATA_DEPENDENT_EXTENTS) against the backend's planningPolicy().supportsDataDependentExtents (GraphBackend.h: "
      "\"the two must agree\"). `INVARIANT_DRIFT`: implications between the facts of one lane (the INVARIANTS table). "
      "`UNSTATED_TRAIT`: an admission-read trait no fact states.")
    w("")
    for line in _policy_lines(checks["policy"]):
        w(line)
    w("")
    for d in checks["policy_cells"]:
        w("POLICY_CELL %s %s policy=%s %s (%s)" % (d["engine"], d["cls"], d["value"], d["where"], d["detail"]))
    w("")
    for line in _invariant_lines(checks["invariant"]):
        w(line)
    for e, l, n in checks["unchecked"]:
        w("INVARIANT_UNCHECKED %s %s %s (a side is UNDECIDABLE)" % (e, l.replace(" ", ""), n))
    w("")
    sweep = checks["sweep"]
    w("Admission-read traits (files swept: %s)%s:" % (", ".join(sweep["files"]), (" ERROR " + sweep["error"]) if sweep["error"] else ""))
    w("")
    for t in sweep["traits"]:
        w("ADMISSION_TRAIT %s kind=%s class=%s stated_by=%s reads=%d %s" % (
            t["name"], t["kind"], t.get("klass", "?"), ",".join(t["stated_by"]) or "-", len(t["reads"]),
            " ".join(t["reads"][:6]) + (" ..." if len(t["reads"]) > 6 else "")))
    w("")
    w("Admission versus emission (v5): a name-level call graph over libnd4j/include/graph (%s definitions), every read site "
      "classified by its enclosing definition: ADMISSION when it is, or is called (at most %d levels, never through an "
      "emission function) by, an admission function (admit* / require* / legality* / KernelLane::derivedTraits); EMISSION "
      "when it is, or is called by, an emission function (emit* / a member of a ...Emitter struct); else UNDECIDABLE with "
      "the reason. A trait is ADMISSION when some site is, EMISSION_ONLY when every site is EMISSION, GATE when its value is stored in a registry field "
      "whose only non-emission reader is a catalog-gate function (crossCheck*), else UNDECIDABLE." % (
          sweep.get("call_nodes", "?"), _CALL_DEPTH))
    w("")
    for t in sweep["traits"]:
        if t.get("klass") == CLASS_ADMISSION:
            w("TRAIT_CLASS %s ADMISSION %s via %s" % (t["name"], t["adm_site"], t["klass_path"]))
        elif t.get("klass") == CLASS_EMISSION_ONLY:
            w("TRAIT_CLASS %s EMISSION_ONLY %s via %s" % (t["name"], t["reads"][0], t["klass_path"]))
        elif t.get("klass") == CLASS_GATE:
            w("TRAIT_CLASS %s GATE %s via %s" % (t["name"], t["adm_site"], t["klass_path"]))
        else:
            w("TRAIT_CLASS %s UNDECIDABLE %s" % (t["name"], t.get("klass_why", "?")))
    w("")
    for t in _trait_facts_of(sweep):
        w("TRAIT_FACT %s <- %s %s (declared %s) admission read %s" % (t["fact"], t["kind"], t["name"], t["spec"], t["adm_site"]))
    w("")
    for line in _emission_only_lines(sweep):
        w(line)
    w("EMISSION_ONLY_TRAIT_TOTAL %d" % len(_emission_only_traits(sweep)))
    w("")
    for line in _gate_lines(sweep):
        w(line)
    w("GATE_TRAIT_TOTAL %d" % len(_gate_traits(sweep)))
    w("")
    for line in _unstated_lines(sweep):
        w(line)
    w("")
    w("## Mapped calls (v6): the MAPPED_CALL members of every lane, read from the lane's mapping builder (V6-SPEC-mapped-call.md)")
    w("")
    for line in _mapped_call_lines(checks["mapped"]):
        w(line)
    w("")
    w("DECLARATIONS_TOTAL " + " ".join("%s=%d" % kv for kv in sorted(checks["totals"].items())))
    w("")
    w("## UNDECIDABLE, CONDITIONAL, PER_DEVICE and PER_* cells")
    w("")
    n = 0
    for row in rows:
        for c in cols:
            v = row["facts"][c]
            if v[0] in (UNDECIDABLE, PER_CALL, PER_ARTIFACT, CONDITIONAL, PER_DEVICE):
                n += 1
                w("- %s / %s / %s: %s: %s%s" % (row["engine"], row["lane"], c, v[0], v[1], (" [%s]" % v[2]) if v[2] else ""))
        for c, v in row.get("trait_facts", {}).items():
            if v[0] in (UNDECIDABLE, PER_CALL, PER_ARTIFACT, CONDITIONAL, PER_DEVICE):
                n += 1
                w("- %s / %s / %s: %s: %s%s" % (row["engine"], row["lane"], c, v[0], v[1], (" [%s]" % v[2]) if v[2] else ""))
    if not n:
        w("none")
    w("")
    return "\n".join(out)


def _rows_json(rows, digest):
    return {"fingerprint": {"files": digest[1], "sha256": digest[0]} if digest else None,
            "facts": list(LANE_FACT_NAMES) + [LF_PRESENTATION],
            "rows": [{"engine": r["engine"], "lane": r["lane"], "lane_type": r["lane_type"], "role": r["role"],
                      "registries": r.get("registries", []), "roles": _row_roles(r),
                      "region": r["region"], "notes": r.get("notes", []),
                      "facts": dict((k, {"verdict": v[0], "detail": v[1], "where": v[2]}) for k, v in r["facts"].items()),
                      "trait_facts": dict((k, {"verdict": v[0], "detail": v[1], "where": v[2]})
                                          for k, v in r.get("trait_facts", {}).items()),
                      "traits": dict((k, {"verdict": v[0], "detail": v[1], "where": v[2]})
                                     for k, v in r.get("traits", {}).items())}
                     for r in rows]}


# ---------------------------------------------------------------------------
# LANE FACTS v3: SelectCompareIdiom facts, the device comparison-flush fact, twin drift, the fact vocabulary
# ---------------------------------------------------------------------------
# Statement walker.  Only what the three readers below need: which `if` / loop conditions enclose an offset of a
# function or table-builder body (an `if` that ends before the offset with a then-branch that returns or throws makes
# the rest of the body conditional on its complement).
_KW_STMT = re.compile(r"(if|else|for|while|switch|do|try|catch)\b")
_CONSTEXPR = re.compile(r"constexpr\b")
_ELSE = re.compile(r"else\b")
_EXITS = re.compile(r"(?:return|throw)\b")
_WHILE = re.compile(r"while\b")
_LOOP = "<loop>"


def _stmt_extent(code, i, hi):
    """Index just after the statement starting at i (an if / else chain, loop or block included)."""
    i = skip_ws(code, i, hi)
    if i >= hi:
        return hi
    m = _KW_STMT.match(code, i)
    if m:
        kw = m.group(1)
        j = skip_ws(code, m.end(), hi)
        if kw == "if":
            cm = _CONSTEXPR.match(code, j)
            if cm:
                j = skip_ws(code, cm.end(), hi)
        if kw in ("if", "for", "while", "switch", "catch") and j < hi and code[j] == "(":
            j = skip_ws(code, skip_balanced(code, j), hi)
        end = skip_balanced(code, j) if j < hi and code[j] == "{" else _stmt_extent(code, j, hi)
        if kw == "if":
            k = skip_ws(code, end, hi)
            em = _ELSE.match(code, k)
            if em:
                end = _stmt_extent(code, em.end(), hi)
        elif kw == "do":
            k = skip_ws(code, end, hi)
            wm = _WHILE.match(code, k)
            if wm:
                k = skip_ws(code, wm.end(), hi)
                if k < hi and code[k] == "(":
                    end = find_statement_end(code, skip_balanced(code, k), hi)
        elif kw == "try":
            while True:
                k = skip_ws(code, end, hi)
                cm = re.compile(r"catch\b").match(code, k)
                if not cm:
                    break
                end = _stmt_extent(code, k, hi)
        return max(end, i + 1)
    if code[i] == "{":
        return skip_balanced(code, i)
    return max(find_statement_end(code, i, hi), i + 1)


def _block_exits(code, b, e):
    """Does the statement / block code[b:e] return or throw at its own top level?"""
    if b < e and code[b] == "{":
        i, hi = b + 1, e - 1
    else:
        i, hi = b, e
    while i < hi:
        i = skip_ws(code, i, hi)
        if i >= hi:
            break
        if _EXITS.match(code, i):
            return True
        nxt = _stmt_extent(code, i, hi)
        if nxt <= i:
            break
        i = nxt
    return False


def _brace_containing(code, lo, hi, pos):
    """The outermost `{`..`}` inside code[lo:hi] that contains pos: (open, after-close) or None."""
    j = lo
    while j < hi:
        c = code[j]
        if c == '"':
            j = _skip_literal(code, j)
            continue
        if c == "'":
            prev = code[j - 1] if j > 0 else ""
            if prev.isalnum() or prev == "_":
                j += 1
                continue
            j = _skip_literal(code, j)
            continue
        if c == "{":
            e = skip_balanced(code, j)
            if j < pos < e:
                return j, e
            j = e
            continue
        j += 1
    return None


def _walk_conds(code, lo, hi, pos, conds=(), sites=None):
    """(conditions, statement start) for offset `pos` inside code[lo:hi].  A condition is (text, polarity): True = the
    `if` branch, False = its complement (an else branch, or the code after an `if` whose then-branch exits); a loop
    contributes (_LOOP, None).  The statement start is the start of the simple statement that contains pos (None when pos
    is in a condition / header).  v4: when `sites` is a list, one record (kind, condition text or None, start offset, end
    offset) is appended per condition, in the order the conditions are met; kind is 'if' (then branch), 'else' (else
    branch), 'early-return' (the code after an `if` whose then-branch exits), 'early-return-else' (the code after an `if`
    whose else branch exits), 'loop' or 'switch'."""
    conds = list(conds)
    i = lo
    while i < hi:
        i = skip_ws(code, i, hi)
        if i >= hi:
            break
        m = _KW_STMT.match(code, i)
        kw = m.group(1) if m else None
        if kw == "if":
            j = skip_ws(code, m.end(), hi)
            cm = _CONSTEXPR.match(code, j)
            if cm:
                j = skip_ws(code, cm.end(), hi)
            if j < hi and code[j] == "(":
                cend = skip_balanced(code, j)
                cond = collapse(code[j + 1:cend - 1])
                tb = skip_ws(code, cend, hi)
                te = _stmt_extent(code, tb, hi)
                eb = ee = None
                k = skip_ws(code, te, hi)
                em = _ELSE.match(code, k)
                if em:
                    eb = skip_ws(code, em.end(), hi)
                    ee = _stmt_extent(code, eb, hi)
                end = ee if ee is not None else te
                if pos < tb:
                    return conds, None
                if pos < te:
                    ilo, ihi = (tb + 1, te - 1) if code[tb] == "{" else (tb, te)
                    if sites is not None:
                        sites.append(("if", cond, i, te))
                    return _walk_conds(code, ilo, ihi, pos, conds + [(cond, True)], sites)
                if eb is not None and pos < ee:
                    if pos < eb:
                        return conds, None
                    ilo, ihi = (eb + 1, ee - 1) if code[eb] == "{" else (eb, ee)
                    if sites is not None:
                        sites.append(("else", cond, i, ee))
                    return _walk_conds(code, ilo, ihi, pos, conds + [(cond, False)], sites)
                if pos < end:
                    return conds, None
                then_exits = _block_exits(code, tb, te)
                else_exits = eb is not None and _block_exits(code, eb, ee)
                if then_exits and not else_exits:
                    conds.append((cond, False))
                    if sites is not None:
                        sites.append(("early-return", cond, i, te))
                elif else_exits and not then_exits:
                    conds.append((cond, True))
                    if sites is not None:
                        sites.append(("early-return-else", cond, i, end))
                i = end
                continue
        elif kw in ("for", "while", "switch", "do"):
            end = _stmt_extent(code, i, hi)
            if pos < end:
                j = skip_ws(code, m.end(), hi)
                if sites is not None:
                    sites.append(("switch" if kw == "switch" else "loop", None, i, end))
                if kw != "do" and j < hi and code[j] == "(":
                    cend = skip_balanced(code, j)
                    if pos < cend:
                        return conds + [(_LOOP, None)], None
                    j = skip_ws(code, cend, hi)
                be = _stmt_extent(code, j, hi)
                if pos < be:
                    ilo, ihi = (j + 1, be - 1) if code[j] == "{" else (j, be)
                    return _walk_conds(code, ilo, ihi, pos, conds + [(_LOOP, None)], sites)
                return conds + [(_LOOP, None)], None
            i = end
            continue
        elif kw in ("try", "catch"):
            end = _stmt_extent(code, i, hi)
            if pos < end:
                blk = _brace_containing(code, i, end, pos)
                if blk is not None:
                    return _walk_conds(code, blk[0] + 1, blk[1] - 1, pos, conds, sites)
                return conds, None
            i = end
            continue
        if code[i] == "{":
            end = skip_balanced(code, i)
            if pos < end:
                return _walk_conds(code, i + 1, end - 1, pos, conds, sites)
            i = end
            continue
        end = _stmt_extent(code, i, hi)
        if pos < end:
            blk = _brace_containing(code, i, end, pos)
            if blk is not None:
                return _walk_conds(code, blk[0] + 1, blk[1] - 1, pos, conds, sites)
            return conds, i
        i = end
    return conds, None


_SCOPE_HEAD = re.compile(r"\b(?:namespace|class|struct|union|enum)\b|extern\s*\"")
_FN_NAME = re.compile(r"((?:[A-Za-z_]\w*\s*::\s*)*~?[A-Za-z_]\w*)\s*\(")


def _strip_templates(header):
    while True:
        m = re.search(r"\btemplate\s*<", header)
        if not m:
            return header
        e = _skip_angle(header, m.end() - 1)
        header = header[:m.start()] + " " + header[e:]


def _block_record(src, o, c, hb, header):
    code = src.code
    h = _strip_templates(header)
    rec = {"open": o, "close": c, "name": None, "params": [], "param_texts": [], "name_off": o}
    m = _FN_NAME.search(h)
    if m and not re.match(r"(?:if|for|while|switch|catch|return)$", m.group(1)):
        name = re.sub(r"\s+", "", m.group(1))
        rec["name"] = name
        k = code.find(name.split("::")[-1] + "(", hb, o)
        if k < 0:
            k = code.find(name.split("::")[-1], hb, o)
        if k >= 0:
            rec["name_off"] = k
            p = code.find("(", k, o)
            if p >= 0:
                close = skip_balanced(code, p)
                texts = split_args(code, p + 1, close - 1)
                rec["param_texts"] = texts
                rec["params"] = [_param_name(t) or "" for t in texts]
    return rec


def _func_blocks(src):
    """The outermost non-namespace / non-class brace blocks of a file (function bodies, namespace-scope lambdas): dicts
    with open / close offsets, name (None for a non-function block), parameter names and the offset of the name."""
    cached = getattr(src, "_v3_blocks", None)
    if cached is not None:
        return cached
    code = src.code
    n = len(code)
    out = []
    stack = []
    bound = 0
    i = 0
    while i < n:
        c = code[i]
        if c == '"':
            i = _skip_literal(code, i)
            continue
        if c == "'":
            prev = code[i - 1] if i > 0 else ""
            if prev.isalnum() or prev == "_":
                i += 1
                continue
            i = _skip_literal(code, i)
            continue
        if c == "{":
            header = code[bound:i]
            stack.append((i, bool(_SCOPE_HEAD.search(_strip_templates(header))), bound, header))
            bound = i + 1
        elif c == "}":
            if stack:
                o, scope, hb, header = stack.pop()
                if not scope and not any(not s[1] for s in stack):
                    out.append(_block_record(src, o, i, hb, header))
            bound = i + 1
        elif c == ";" and not any(not s[1] for s in stack):
            bound = i + 1
        i += 1
    src._v3_blocks = out
    return out


def _enclosing_function(src, off):
    for b in _func_blocks(src):
        if b["open"] < off < b["close"]:
            return b
    return None


def _fn_where(reader, name):
    """file:line of a function definition named `name` (a leaf name), or None."""
    defs = reader.idx.functions(name.split("::")[-1], r"[A-Za-z_][\w:<>,]*")
    if not defs:
        return None
    where = sorted(set(d[0].where(d[1]) for d in defs))
    return where[0]


# ---- IDIOM_MAX / IDIOM_MIN / IDIOM_MAX_SWAPPED ------------------------------------------------------------------
# kernelspec::SelectCompareIdiom (KernelExpr.h: NONE, MAX, MIN, MAX_SWAPPED) is mapped by a lane through
# ExprLaneTable::mapIdiom(kind, statement) (KernelExprEmitter.h); selectIdiomFold folds a SELECT into the lane's
# statement only for a kind the lane mapped, so the fact is "this lane's expression table maps the kind".  The reader
# reads the table builder of the row's own lane type (the region between `ExprLaneTable<Lane> v;` and `v.seal(`).
_EXPR_LANE_TYPE_RE = re.compile(r"\b(?:\w+::)*ExprLaneTable\s*<\s*([^;(){}]*?)\s*>\s+\w+\s*;")
_IDIOM_KINDS = (("MAX", LF_IDIOM_MAX), ("MIN", LF_IDIOM_MIN), ("MAX_SWAPPED", LF_IDIOM_MAX_SWAPPED))
_MAPIDIOM_CALL = re.compile(r"(?:\.|->)\s*mapIdiom\s*\(")


def _lane_leaf(text):
    ids = re.findall(r"[A-Za-z_]\w*", (text or "").split("<")[0])
    return ids[-1] if ids else None


def _expr_regions(src, consts):
    cached = getattr(src, "_v3_expr_regions", None)
    if cached is None:
        cached = []
        for r in find_regions(src, "expr", consts):
            m = _EXPR_LANE_TYPE_RE.match(src.code, r.decl_off)
            if m:
                text = collapse(m.group(1))
                cached.append((r, text, _lane_leaf(text)))
        src._v3_expr_regions = cached
    return cached


def _idiom_sites(src, region):
    """Every `.mapIdiom(...)` call in the table builder of `region`."""
    code = src.code
    sites = []
    for m in _MAPIDIOM_CALL.finditer(code, region.lo, region.hi):
        end, args = parse_call(code, m.end() - 1)
        conds, start = _walk_conds(code, region.lo, region.hi, m.start())
        recv = start is not None and re.match(re.escape(region.var or "\0") + r"\b", code[start:m.start()].lstrip()) is not None
        km = re.fullmatch(r"(?:\w+::)*SelectCompareIdiom::(\w+)", collapse(args[0])) if args else None
        sites.append({"kind": km.group(1) if km else None, "kind_text": collapse(args[0]) if args else "",
                      "off": m.start(), "where": src.where(m.start()), "conds": conds, "receiver_ok": recv,
                      "guard": src.guard_at(m.start()), "stmt": collapse(code[m.start() + 1:end])[:90]})
    return sites


def _norm_atom(text, pol):
    t = collapse(text)
    while True:
        if t.startswith("!") and not t.startswith("!="):
            pol = not pol
            t = t[1:].strip()
            continue
        if t.startswith("(") and skip_balanced(t, 0) == len(t):
            t = t[1:-1].strip()
            continue
        return t, pol


def _idiom_cell(kind, sites, region, text, lookup):
    """The cell of one SelectCompareIdiom kind for one expression-table region (see the section comment)."""
    name = "SelectCompareIdiom::" + kind
    own = [s for s in sites if s["receiver_ok"]]
    foreign = [s for s in sites if not s["receiver_ok"]]
    if foreign:
        s = foreign[0]
        return (UNDECIDABLE, "a mapIdiom call in the table builder of ExprLaneTable<%s> has a receiver other than the "
                             "table variable `%s`: %s" % (text, region.var, s["stmt"]), s["where"])
    bad = [s for s in own if s["kind"] is None]
    if bad:
        return (UNDECIDABLE, "mapIdiom's kind argument '%s' is not a SelectCompareIdiom literal" % bad[0]["kind_text"],
                bad[0]["where"])
    mine = [s for s in own if s["kind"] == kind]
    if not mine:
        return (ABSENT, "no mapIdiom(%s, ...) in the table builder of ExprLaneTable<%s> (%s up to its seal)" % (
            name, text, region.where), region.where)
    live = []
    for s in mine:
        if s["guard"] != region.guard:
            extra = [g for g in s["guard"] if g not in region.guard] or list(s["guard"])
            return (UNDECIDABLE, "mapIdiom(%s, ...) is under the preprocessor condition(s) %s that the table declaration "
                                 "is not under; which build defines it is not decided by the text" % (name, " && ".join(extra)),
                    s["where"])
        atoms = []
        dead = False
        for ctext, pol in s["conds"]:
            if pol is None:
                return (UNDECIDABLE, "mapIdiom(%s, ...) is inside a loop" % name, s["where"])
            v = _LaneReader._decide(ctext, None)
            if v is not None:
                if v != pol:
                    dead = True
                continue
            atoms.append(_norm_atom(ctext, pol))
        if not dead:
            live.append((s, atoms))
    first = mine[0]
    if not live:
        return (ABSENT, "mapIdiom(%s, ...) at %s is only under a condition that is literally false" % (name, first["where"]),
                first["where"])
    keys = sorted(set(a for _s, atoms in live for a, _p in atoms))
    if len(keys) > 4:
        return (UNDECIDABLE, "mapIdiom(%s, ...) is guarded by %d distinct conditions; the reader enumerates at most 4" % (
            name, len(keys)), first["where"])
    outcomes = {}
    for bits in range(1 << len(keys)):
        assign = dict((k, bool((bits >> n) & 1)) for n, k in enumerate(keys))
        mapped = any(all(assign[a] == p for a, p in atoms) for _s, atoms in live)
        outcomes[bits] = mapped
    vals = set(outcomes.values())
    s0, atoms0 = live[0]
    if vals == {True}:
        return (HOLDS, "the table builder of ExprLaneTable<%s> maps it: `%s`" % (text, s0["stmt"]), s0["where"])
    if vals == {False}:
        return (ABSENT, "mapIdiom(%s, ...) is never mapped under any value of its guard(s)" % name, s0["where"])
    guards = []
    for k in keys:
        fns = [f for f in dict.fromkeys(re.findall(r"\b((?:\w+::)*[A-Za-z_]\w*)\s*\(", k))
               if f.split("::")[-1] not in ("static_cast", "defined", "sizeof")]
        named = [(f, lookup(f)) for f in fns]
        named = [(f, w) for f, w in named if w]
        if not named:
            return (UNDECIDABLE, "mapIdiom(%s, ...) at %s is mapped only under `if (%s)`, which names no function defined "
                                 "in libnd4j/include/graph; the text cannot name the guard" % (name, s0["where"], k), s0["where"])
        guards.append(named[0])
    if len(keys) == 1:
        both = "true -> %s, false -> %s" % tuple(
            HOLDS if outcomes[b] else ABSENT for b in (1, 0))
    else:
        both = "over all %d assignments of the guards" % len(outcomes)
    when = " and ".join((k if p else "!" + k) for k, p in atoms0) or "its guard"
    return (CONDITIONAL, "`%s` (table builder of ExprLaneTable<%s>) is mapped only when %s; guard function %s; the reader "
                         "evaluates the guard both ways: %s" % (s0["stmt"], text, when,
                                                                 ", ".join("%s (%s)" % (f, w) for f, w in guards), both),
                    s0["where"])


def _idiom_unattributed(reader, consts):
    """Every `.mapIdiom(` call under libnd4j/include/graph that lies in no ExprLaneTable table builder: [(rel, file:line)]."""
    cached = getattr(reader, "_v3_idiom_unattr", None)
    if cached is not None:
        return cached
    out = []
    for rel in reader.idx.rels:
        if "mapIdiom" not in reader.idx.raw[rel]:
            continue
        src = reader.idx.source(rel)
        regions = [r for r, _t, _l in _expr_regions(src, consts)]
        for m in _MAPIDIOM_CALL.finditer(src.code):
            if _in_string(src.code, m.start()):
                continue
            if not any(r.lo <= m.start() < r.hi for r in regions):
                out.append((src.rel, src.where(m.start())))
    reader._v3_idiom_unattr = out
    return out


def _idiom_row_cells(reader, consts, region, inst, short, sources):
    leaves = set(x for x in (inst.name, _lane_leaf(short)) if x)
    cands = []
    for src in sources:
        for r, text, leaf in _expr_regions(src, consts):
            if leaf in leaves:
                cands.append((src, r, text))
    rels = set(s.rel for s in sources)
    unattr = [w for rel, w in _idiom_unattributed(reader, consts) if rel in rels]
    out = {}
    if unattr:
        c = (UNDECIDABLE, "a mapIdiom call outside every ExprLaneTable table builder in the engine's sources cannot be "
                          "attributed to a lane", unattr[0])
        return dict((f, c) for _k, f in _IDIOM_KINDS)
    if not cands:
        c = (UNDECIDABLE, "no ExprLaneTable<%s> table with a seal() call among the engine's sources" % "/".join(sorted(leaves)),
             region.where)
        return dict((f, c) for _k, f in _IDIOM_KINDS)
    if len(cands) > 1:
        same = [c for c in cands if c[1].guard == region.guard]
        if len(same) >= 1:
            cands = same
    lookup = lambda n: _fn_where(reader, n)
    for kind, fact in _IDIOM_KINDS:
        cells = []
        for src, r, text in cands:
            cells.append(_idiom_cell(kind, _idiom_sites(src, r), r, text, lookup))
        verdicts = sorted(set(c[0] for c in cells))
        if len(verdicts) == 1:
            out[fact] = cells[0]
        else:
            out[fact] = (UNDECIDABLE, "the lane type has %d expression-table builders under different guards and they differ "
                                      "on this fact: %s" % (len(cells), "; ".join("%s: %s" % (c[2], c[0]) for c in cells)),
                         cells[0][2])
    return out


# ---- DEVICE_COMPARISONS_FLUSH -----------------------------------------------------------------------------------
# activeDeviceComparisonsFlush (impl/DeviceProfile.cpp) answers true when the admission device's FloatEnvironment has
# comparisonsPreserveSubnormals or preservesInfNan false (their defaults are read from struct FloatEnvironment,
# DeviceProfile.h).  Per engine: every registerDeviceProfile(engine, profile) call is found, the profile's construction is
# followed (the builder function, helpers it passes the profile to), and every write to those two fields is classified.
_DEV_SKIP = frozenset(["if", "for", "while", "switch", "return", "sizeof", "catch", "static_cast", "reinterpret_cast",
                       "const_cast", "dynamic_cast", "decltype", "alignof", "defined", "registerDeviceProfile"])


def _dev_flush_def(reader):
    cached = getattr(reader, "_v3_flush", None)
    if cached is not None:
        return cached
    try:
        fns = [f for f in reader.idx.functions("activeDeviceComparisonsFlush", r"bool") if f[0].rel.endswith("DeviceProfile.cpp")]
        if len(fns) != 1:
            raise _Undecidable("activeDeviceComparisonsFlush is defined %d times in DeviceProfile.cpp" % len(fns))
        fsrc, foff, _q, _k, _s, (bo, be), _p, _c = fns[0]
        where = fsrc.where(foff)
        body = collapse(fsrc.code[bo + 1:be - 1])
        m = re.search(r"return\s+(\w+)\s*!=\s*nullptr\s*&&\s*\((.*)\)\s*;", body)
        if not m:
            raise _Undecidable("the return expression of activeDeviceComparisonsFlush is not `device != nullptr && "
                               "(!device->floatEnvironment.X || ...)`", where)
        fields = []
        for t in m.group(2).split("||"):
            tm = re.fullmatch(r"\s*!\s*" + re.escape(m.group(1)) + r"\s*->\s*floatEnvironment\s*\.\s*(\w+)\s*", t)
            if not tm:
                raise _Undecidable("activeDeviceComparisonsFlush term '%s' is not `!device->floatEnvironment.X`" % t.strip(), where)
            fields.append(tm.group(1))
        hsrc = reader.idx.source("kernelspec/DeviceProfile.h")
        sm = re.search(r"\bstruct\s+FloatEnvironment\s*\{", hsrc.code)
        if not sm:
            raise _Undecidable("struct FloatEnvironment not found in DeviceProfile.h", where)
        hbody = hsrc.code[sm.end():skip_balanced(hsrc.code, sm.end() - 1) - 1]
        defaults = {}
        dwhere = {}
        for f in fields:
            dm = re.search(r"\bbool\s+" + re.escape(f) + r"\s*=\s*(true|false)\s*;", hbody)
            if not dm:
                raise _Undecidable("FloatEnvironment::%s has no bool literal default" % f, hsrc.where(sm.end()))
            defaults[f] = dm.group(1) == "true"
            dwhere[f] = hsrc.where(sm.end() + dm.start())
            if not defaults[f]:
                # v10: every later step (a write "away from the default", a reset to the defaults) reads the default as the value
                # that does NOT flush; a struct that declares a flushing default is outside that reasoning
                raise _Undecidable("FloatEnvironment::%s defaults to false (%s): the reader reads a default as the non-flushing "
                                   "value and cannot answer for a struct whose default flushes" % (f, dwhere[f]), dwhere[f])
        res = {"fields": fields, "defaults": defaults, "where": where, "default_where": dwhere,
               "expr": collapse(m.group(2))}
    except _Undecidable as u:
        res = u
    reader._v3_flush = res
    return res


def _callers_engines(reader, consts, fname, index):
    out = set()
    pat = re.compile(r"\b" + re.escape(fname) + r"\s*\(")
    for rel in reader.idx.rels:
        if fname not in reader.idx.raw[rel]:
            continue
        src = reader.idx.source(rel)
        for m in pat.finditer(src.code):
            if _in_string(src.code, m.start()):
                continue
            _e, args = parse_call(src.code, m.end() - 1)
            if index < len(args):
                eng = resolve_engine_arg(args[index], consts)
                if eng:
                    out.add(eng)
    return sorted(out)


def _dev_registrations(reader, consts):
    cached = getattr(reader, "_v3_dev_regs", None)
    if cached is not None:
        return cached
    calls = []
    for rel in reader.idx.rels:
        if "registerDeviceProfile" not in reader.idx.raw[rel]:
            continue
        src = reader.idx.source(rel)
        code = src.code
        for m in re.finditer(r"\bregisterDeviceProfile\s*\(", code):
            if _in_string(code, m.start()):
                continue
            p = m.end() - 1
            close = skip_balanced(code, p)
            args = split_args(code, p + 1, close - 1)
            if len(args) != 2 or re.match(r"const\s+std::string\b", args[0]):
                continue  # the declaration / definition
            eng_arg = collapse(args[0])
            eng = resolve_engine_arg(eng_arg, consts)
            rec = {"src": src, "off": m.start(), "where": src.where(m.start()), "engines": [eng] if eng else [],
                   "via": "", "profile": collapse(args[1]), "writes": [], "unresolved": [], "builders": []}
            if eng is None:
                mm = re.fullmatch(r"(\w+)\s*\.\s*engine", eng_arg)
                fn = _enclosing_function(src, m.start())
                if mm and fn and "engine" in fn["params"]:
                    leaf = (fn["name"] or "").split("::")[-1]
                    rec["engines"] = _callers_engines(reader, consts, leaf, fn["params"].index("engine"))
                    rec["via"] = "engine = the `engine` parameter of %s (%s), taken from its callers" % (
                        leaf, src.where(fn["name_off"]))
            calls.append(rec)
    reader._v3_dev_regs = calls
    return calls


def _dev_builders(reader, name):
    return reader.idx.functions(name.split("::")[-1], r"(?:const\s+)?(?:\w+::)*DeviceProfile")


def _dev_rhs_class(code, body, off, rhs, params, depth=0):
    """'TRUE' / 'FALSE' for a bool literal, 'DEVICE' when the expression reaches a parameter / member of the builder
    (a run-time device query), else 'UNKNOWN'."""
    t = collapse(rhs)
    if t in ("true", "false"):
        return t.upper()
    ids = [i for i in re.findall(r"[A-Za-z_]\w*", t) if i not in ("true", "false", "static_cast", "bool", "const", "int",
                                                                    "unsigned", "nullptr", "sizeof", "uint8_t")]
    for ident in ids:
        if ident in params or ident.endswith("_"):
            return "DEVICE"
        if depth < 6:
            m = re.search(r"\b(?:const\s+)?(?:auto|bool|int|unsigned|uint8_t|uint32_t|size_t)\s+" + re.escape(ident) +
                          r"\s*(?:=|\{)\s*([^;]+);", code[body[0]:off])
            if m and _dev_rhs_class(code, body, off, m.group(1), params, depth + 1) == "DEVICE":
                return "DEVICE"
    return "UNKNOWN"


def _pp_site(src, off, g):
    """Where the preprocessor condition `g` (one entry of SourceFile.guard_at) came into force at `off`: 'the directive
    text at file:line' (the nearest directive before `off` whose predecessor did not have `g` in force)."""
    offs, states = src._guard_offsets, src._guard_states
    k = bisect.bisect_right(offs, off) - 1
    while k >= 0 and g in states[k]:
        k -= 1
    k += 1
    if k >= len(offs):
        return "#if %s" % g
    start = offs[k]
    nl = src.c1.find("\n", start)
    text = collapse(src.c1[start:nl if nl >= 0 else len(src.c1)])
    return "`%s` at %s" % (text, src.where(start))


def _flow_context(src, body, pos):
    """The control flow that encloses offset `pos` of the function body `body` (open, close): {dead, runtime, guard, flow,
    guard_sites}.  `runtime` = the undecided condition texts (as v3); `flow` = one text per such condition naming the
    construct and its file:first-last lines (an `if` block, an else branch, the code after an `if` that returns, a loop or
    a switch); `guard` / `guard_sites` = the preprocessor conditions that are in force at `pos` and not at the body start
    (texts, and each with its directive and line); `dead` = a literally false condition encloses it."""
    code = src.code
    sites = []
    conds, _s = _walk_conds(code, body[0], body[1], pos, (), sites)
    dead = False
    runtime = []
    flow = []

    def span(a, b):
        la, lb = src.line(a), src.line(max(a, b - 1))
        return "%s:%d" % (src.rel, la) if la == lb else "%s:%d-%d" % (src.rel, la, lb)

    for (ctext, pol), site in zip(conds, sites):
        kind, cond, a, b = site
        if pol is None:
            runtime.append(ctext)
            flow.append("%s at %s" % ("a switch block" if kind == "switch" else "a loop body", span(a, b)))
            continue
        v = _LaneReader._decide(ctext, None)
        if v is None:
            runtime.append(collapse(ctext) if pol else "!(%s)" % collapse(ctext))
            if kind == "if":
                flow.append("the `if (%s)` block at %s" % (collapse(cond), span(a, b)))
            elif kind == "else":
                flow.append("the else branch of `if (%s)` at %s" % (collapse(cond), span(a, b)))
            elif kind == "early-return-else":
                flow.append("the code after `if (%s)` whose else branch returns, at %s (it runs only when the condition is "
                            "true)" % (collapse(cond), span(a, b)))
            else:
                flow.append("the early return `if (%s)` at %s (the rest of the function runs only when it is false)" % (
                    collapse(cond), span(a, b)))
        elif v != pol:
            dead = True
    base = src.guard_at(body[0])
    guard = [g for g in src.guard_at(pos) if g not in base]
    return {"dead": dead, "runtime": runtime, "flow": flow, "guard": guard,
            "guard_sites": [_pp_site(src, pos, g) for g in guard]}


def _dev_under(w, c):
    """The write `w` as seen from a call site whose own flow context is `c`."""
    x = dict(w)
    x["runtime"] = c["runtime"] + w["runtime"]
    x["flow"] = c["flow"] + w.get("flow", [])
    x["guard"] = c["guard"] + w["guard"]
    x["guard_sites"] = c["guard_sites"] + w.get("guard_sites", [])
    return x


def _dev_scan(reader, src, lo, hi, body, fnctx, vars_, fields, depth, seen):
    """(writes, unresolved) of code[lo:hi] (inside the function body `body`): every write to a flush field, followed
    into the helpers that receive one of `vars_` (the profile) as an argument."""
    code = src.code
    events = []
    unresolved = []
    fpat = re.compile(r"(?:\.|->)\s*(" + "|".join(re.escape(f) for f in fields) + r")\s*=(?!=)")
    for m in fpat.finditer(code, lo, hi):
        end = find_statement_end(code, m.end(), hi)
        rhs = collapse(code[m.end():end].rstrip().rstrip(";"))
        ctx = _flow_context(src, body, m.start())
        cls = _dev_rhs_class(code, body, m.start(), rhs, set(fnctx["params"]))
        events.append((m.start(), "w", {
            "field": m.group(1), "rhs": rhs, "cls": cls, "where": src.where(m.start()), "dead": ctx["dead"],
            "runtime": ctx["runtime"], "guard": ctx["guard"], "flow": ctx["flow"], "guard_sites": ctx["guard_sites"],
            "fn": fnctx["name"], "fn_where": fnctx["where"]}))
    for m in re.finditer(r"\bfloatEnvironment\s*=(?!=)", code[lo:hi]):
        # v10: `<profile>.floatEnvironment = FloatEnvironment();` (or `{}`) is a RESET to the struct's declared defaults, a
        # write of every flush field (`_dev_state` reads each default from the struct); any other assignment of the whole
        # struct is a value the text cannot decide.  Both sit under the control flow of the statement (v9 gave it none).
        at = lo + m.start()
        end = find_statement_end(code, lo + m.end(), hi)
        rhs = collapse(code[lo + m.end():end].rstrip().rstrip(";"))
        reset = re.fullmatch(r"(?:\w+::)*FloatEnvironment\s*(?:\(\s*\)|\{\s*\})", rhs) is not None
        ctx = _flow_context(src, body, at)
        events.append((at, "w", {"field": "floatEnvironment", "rhs": rhs if reset else "<struct>", "cls": "OTHER",
                                 "reset": reset, "where": src.where(at), "dead": ctx["dead"],
                                 "runtime": ctx["runtime"], "guard": ctx["guard"], "flow": ctx["flow"],
                                 "guard_sites": ctx["guard_sites"],
                                 "fn": fnctx["name"], "fn_where": fnctx["where"]}))
    apat = re.compile(r"(?<!&)&(?!&)\s*(?:\w+\s*(?:\.|->)\s*)*(?:" + "|".join(re.escape(f) for f in fields) + r")\b")
    for m in apat.finditer(code, lo, hi):
        events.append((m.start(), "w", {"field": "address", "rhs": "<address taken>", "cls": "OTHER",
                                        "where": src.where(m.start()), "dead": False, "runtime": [], "guard": [],
                                        "flow": [], "guard_sites": [],
                                        "fn": fnctx["name"], "fn_where": fnctx["where"]}))
    cpat = re.compile(r"(?<![\w.>:])((?:\w+::)*\w+)\s*\(")
    for cm in cpat.finditer(code, lo, hi):
        name = cm.group(1)
        leaf = name.split("::")[-1]
        if leaf in _DEV_SKIP or name.startswith("std::") or _in_string(code, cm.start()):
            continue
        p = cm.end() - 1
        close = skip_balanced(code, p)
        args = split_args(code, p + 1, close - 1)
        pos = None
        for k, a in enumerate(args):
            am = re.fullmatch(r"(?:&|\*)?\s*(?:std::move\s*\(\s*)?(\w+)\s*\)?", collapse(a))
            if am and am.group(1) in vars_:
                pos = k
                break
        if pos is None:
            continue
        cctx = _flow_context(src, body, cm.start())
        if cctx["dead"]:
            continue  # a call under a literally false condition never runs
        defs = reader.idx.functions(leaf, r"[A-Za-z_][\w:<>,]*")
        defs = [d for d in defs if len(split_args(d[0].code, d[6] + 1, d[7] - 1)) > pos]
        uniq = {}
        for d in defs:
            uniq[(d[0].rel, d[1])] = d
        if not uniq or depth >= 5:
            unresolved.append(("the profile is passed to %s(...) (argument %d) and its definition %s" % (
                leaf, pos + 1, "is not in libnd4j/include/graph" if not uniq else "is nested deeper than 5 calls"),
                src.where(cm.start())))
            continue
        for key, d in sorted(uniq.items()):
            fsrc, foff, _q, _k, _sc, (bo, be), dp, dclose = d
            ptexts = split_args(fsrc.code, dp + 1, dclose - 1)
            pn = _param_name(ptexts[pos])
            if not _dev_param_by_ref(ptexts[pos]):
                # v10: a parameter taken BY VALUE is a copy; whatever the function writes to it never reaches the caller's
                # profile, so its writes do not apply here.  The one way a copy comes back is `profile = f(profile)`; the
                # reader does not follow a returned copy, so that call cannot be decided.
                before = code[max(lo, cm.start() - 200):cm.start()].rstrip()
                am = re.search(r"(\w+)\s*=$", before)
                if am and am.group(1) in vars_ and not before.endswith("=="):
                    unresolved.append(("the profile is passed BY VALUE to %s(...) (argument %d, `%s`) and the call's result is "
                                       "assigned back to `%s`; the reader does not follow a returned copy" % (
                                           leaf, pos + 1, collapse(ptexts[pos]), am.group(1)), src.where(cm.start())))
                continue
            if (key, pn) in seen:
                continue  # v10: `seen` is the call STACK (recursion guard), not every function ever scanned
            seen.add((key, pn))
            ctx = {"name": leaf, "where": fsrc.where(foff), "params": [_param_name(t) or "" for t in ptexts]}
            sub_vars = set([pn]) | _dev_locals(fsrc.code, bo + 1, be - 1, ptexts)
            w, u = _dev_scan(reader, fsrc, bo + 1, be - 1, (bo + 1, be - 1), ctx, sub_vars, fields, depth + 1, seen)
            # v10: a function called twice writes twice (the later call can override the earlier); only a function that is
            # still being scanned (a recursive call) is skipped
            seen.discard((key, pn))
            # v4: a write made by the helper is as conditional as the call that reaches it
            events.append((cm.start(), "s", ([_dev_under(x, cctx) for x in w], u)))
    events.sort(key=lambda e: e[0])
    writes = []
    for _o, kind, payload in events:
        if kind == "w":
            writes.append(payload)
        else:
            writes.extend(payload[0])
            unresolved.extend(payload[1])
    return writes, unresolved


def _dev_param_by_ref(param_text):
    """v10: does the parameter declaration take its argument by reference or pointer (`DeviceProfile& p`,
    `const DeviceProfile& p`, `DeviceProfile&& p`, `DeviceProfile* p`, `auto& p`)?  By value (`DeviceProfile p`) is a copy."""
    t = re.sub(r"\s*=[^,]*$", "", collapse(param_text), flags=re.S)  # a default argument
    t = re.sub(r"\s*\b\w+\s*$", "", t)  # the parameter's name (a declarator ending in & or * has none)
    return "&" in t or "*" in t


def _dev_locals(code, lo, hi, param_texts=()):
    names = set(m.group(1) for m in re.finditer(r"\bDeviceProfile\s*&?\s*(\w+)\s*[;=({]", code[lo:hi]))
    for t in param_texts:
        if "DeviceProfile" in t:
            n = _param_name(t)
            if n:
                names.add(n)
    return names


def _dev_scan_def(reader, d, name, fields, depth, seen):
    fsrc, foff, _q, _k, _s, (bo, be), dp, dclose = d
    ptexts = split_args(fsrc.code, dp + 1, dclose - 1)
    ctx = {"name": (_q + "::" if _q else "") + name.split("::")[-1], "where": fsrc.where(foff),
           "params": [_param_name(t) or "" for t in ptexts]}
    vars_ = _dev_locals(fsrc.code, bo + 1, be - 1, ptexts)
    return _dev_scan(reader, fsrc, bo + 1, be - 1, (bo + 1, be - 1), ctx, vars_, fields, depth, seen), ctx


def _dev_profile_writes(reader, rec, fields):
    """Fill rec["writes"], rec["unresolved"], rec["builders"] for one registerDeviceProfile call."""
    src = rec["src"]
    code = src.code
    prof = rec["profile"]
    mv = re.fullmatch(r"std::move\s*\(\s*(\w+)\s*\)", prof)
    if mv:
        prof = mv.group(1)
    seen = set()
    writes = []
    unresolved = []
    builders = []

    def follow(name, at):
        defs = _dev_builders(reader, name)
        uniq = {}
        for d in defs:
            uniq[(d[0].rel, d[1])] = d
        if not uniq:
            unresolved.append(("no definition of %s returning a DeviceProfile in libnd4j/include/graph" % name, at))
        for _k, d in sorted(uniq.items()):
            (w, u), ctx = _dev_scan_def(reader, d, name, fields, 0, seen)
            writes.extend(w)
            unresolved.extend(u)
            builders.append("%s (%s)" % (ctx["name"], ctx["where"]))

    cm = re.fullmatch(r"((?:\w+::)*\w+)\s*\(.*\)", prof, re.S)
    if cm and skip_balanced(prof, prof.index("(")) == len(prof):
        follow(cm.group(1), rec["where"])
    elif re.fullmatch(r"\w+", prof):
        v = prof
        fn = _enclosing_function(src, rec["off"])
        if fn is None:
            unresolved.append(("the call is in no function body the reader can delimit", rec["where"]))
        else:
            blo, bhi = fn["open"] + 1, fn["close"]
            for am in re.finditer(r"\b" + re.escape(v) + r"\s*=(?!=)\s*((?:\w+::)*\w+)\s*\(", code[blo:rec["off"]]):
                if am.group(1).split("::")[-1] in _DEV_SKIP:
                    continue
                if _dev_builders(reader, am.group(1)):
                    follow(am.group(1), src.where(blo + am.start()))
            ctx = {"name": fn["name"] or "<namespace-scope initializer>", "where": src.where(fn["name_off"]),
                   "params": fn["params"]}
            w, u = _dev_scan(reader, src, blo, rec["off"], (blo, bhi), ctx, set([v]) | _dev_locals(code, blo, rec["off"],
                                                                                                    fn["param_texts"]),
                             fields, 0, seen)
            writes.extend(w)
            unresolved.extend(u)
            builders.append("the profile `%s` of %s (%s)" % (v, ctx["name"], ctx["where"]))
    else:
        unresolved.append(("the profile argument '%s' is neither a call nor a variable" % prof[:60], rec["where"]))
    rec["writes"], rec["unresolved"], rec["builders"] = writes, unresolved, builders


def _dev_state(writes, field, default):
    """('DEFAULT',) / ('LIT', flushes, w) / ('DEVICE', w) / ('OTHER', w): the field's value after the writes, in text
    order.  v4 control-flow rule: a literal is LIT (HOLDS) only as an unconditional top-level assignment of the profile
    function (no `if` / else / switch / loop, no early return before it, no preprocessor condition); a literal flushing
    value under any of them is DEVICE (PER_DEVICE) and the guards are named from the write (see _dev_guard_text)."""
    state = ("DEFAULT",)
    for w in writes:
        if w["dead"]:
            continue
        if w.get("reset") and w["field"] == "floatEnvironment":
            # v10: `floatEnvironment = FloatEnvironment();` writes this field's declared default (read from the struct)
            w = dict(w, field=field, cls="TRUE" if default else "FALSE")
        if w["cls"] == "OTHER":
            return ("OTHER", w)
        if w["field"] != field:
            continue
        lit = {"TRUE": True, "FALSE": False}.get(w["cls"])
        conditional = bool(w["runtime"]) or bool(w["guard"])
        if lit is not None and not conditional:
            state = ("LIT", lit != default, w)
        elif lit is not None and lit == default and state[0] in ("DEFAULT", "LIT") and (state[0] == "DEFAULT" or not state[1]):
            continue  # a conditional write of the default value changes nothing
        elif w["cls"] == "UNKNOWN":
            return ("OTHER", w)
        else:
            state = ("DEVICE", w)
    return state


def _dev_guard_text(w):
    """The control flow and preprocessor conditions a write sits under, named: '' for an unconditional top-level write."""
    parts = list(w.get("flow", [])) + list(w.get("guard_sites", []))
    if not parts and w.get("runtime"):
        parts = ["the run-time condition(s) `%s`" % " && ".join(w["runtime"])]
    if not parts and w.get("guard"):
        parts = ["`#if %s`" % " && ".join(w["guard"])]
    return "; ".join(parts)


def _dev_reg_verdict(rec, flush):
    """(verdict, detail, where) of one registration call."""
    fields, defaults = flush["fields"], flush["defaults"]
    if rec["unresolved"]:
        why, at = rec["unresolved"][0]
        return (UNDECIDABLE, "profile construction of the registration at %s cannot be followed: %s" % (rec["where"], why), at)
    states = dict((f, _dev_state(rec["writes"], f, defaults[f])) for f in fields)
    other = [s for s in states.values() if s[0] == "OTHER"]
    if other:
        w = other[0][1]
        return (UNDECIDABLE, "%s = %s in %s (%s) is not a bool literal and not derived from a parameter or member of the "
                             "builder; the text cannot decide it" % (w["field"], w["rhs"], w["fn"], w["fn_where"]), w["where"])
    lit = [(f, s) for f, s in states.items() if s[0] == "LIT" and s[1]]
    if lit:
        f, s = lit[0]
        w = s[2]
        return (HOLDS, "FloatEnvironment::%s is set to %s (its default is %s) by a literal, unconditionally, in %s (%s); "
                       "flush = %s (activeDeviceComparisonsFlush %s)" % (
                           f, w["rhs"], "true" if defaults[f] else "false", w["fn"], w["fn_where"], flush["expr"],
                           flush["where"]), w["where"])
    dev = [(f, s) for f, s in states.items() if s[0] == "DEVICE"]
    if dev:
        parts = []
        first = None
        for f, s in dev:
            w = s[1]
            first = first or w
            note = []
            if w["runtime"]:
                note.append("only under the run-time condition(s) `%s`" % " && ".join(w["runtime"]))
            if w["guard"]:
                note.append("under #if %s" % " && ".join(w["guard"]))
            named = [t for t in list(w.get("flow", [])) + list(w.get("guard_sites", []))]
            if named:
                note.append("guard%s: %s" % ("s" if len(named) > 1 else "", "; ".join(named)))
            parts.append("%s = %s at %s%s" % (f, w["rhs"], w["where"], (" (" + "; ".join(note) + ")") if note else ""))
        lead = ("derived from a run-time device query" if first["cls"] == "DEVICE" else
                "a flushing literal that is not an unconditional top-level assignment of the profile function")
        return (PER_DEVICE, "%s in %s (%s): %s; flush = %s (activeDeviceComparisonsFlush %s)" % (
            lead, first["fn"], first["fn_where"], "; ".join(parts), flush["expr"], flush["where"]), first["where"])
    # v10: name the reset(s) to the struct's defaults that decided it (a fact function's `floatEnvironment = FloatEnvironment();`)
    resets = []
    for f in fields:
        s = states[f]
        if s[0] == "LIT" and s[2].get("reset"):
            at = "%s (in %s)" % (s[2]["where"], s[2]["fn"])
            if at not in resets:
                resets.append(at)
    note = ("; the last write is a reset to the defaults, `floatEnvironment = FloatEnvironment()`, at %s" % ", ".join(resets)
            ) if resets else ""
    return (ABSENT, "no profile builder for the registration at %s (%s) sets %s away from its default (%s)%s; "
                    "activeDeviceComparisonsFlush (%s) is false for it" % (
                        rec["where"], "; ".join(rec["builders"]) or "none followed", " or ".join(fields),
                        ", ".join("%s = %s at %s" % (f, "true" if defaults[f] else "false", flush["default_where"][f]) for f in fields),
                        note, flush["where"]), rec["where"])


def _device_cell(reader, consts, engine):
    """DEVICE_COMPARISONS_FLUSH for one engine (the same cell on every lane row of the engine)."""
    cache = reader.__dict__.setdefault("_v3_dev_cells", {})
    if engine in cache:
        return cache[engine]
    flush = _dev_flush_def(reader)
    if isinstance(flush, _Undecidable):
        cell = (UNDECIDABLE, flush.why, flush.where)
    else:
        recs = _dev_registrations(reader, consts)
        for r in recs:
            if "_done" not in r:
                _dev_profile_writes(reader, r, flush["fields"])
                r["_done"] = True
        mine = [r for r in recs if engine in r["engines"]]
        loose = [r for r in recs if not r["engines"]]
        if not mine:
            if loose:
                cell = (UNDECIDABLE, "no registerDeviceProfile call names engine '%s', but the registration at %s names an "
                                     "engine the text does not resolve" % (engine, loose[0]["where"]), loose[0]["where"])
            else:
                cell = (ABSENT, "no registerDeviceProfile call names engine '%s': the engine has no device profile, so "
                                "activeDeviceComparisonsFlush (no active device) is false" % engine, flush["where"])
        else:
            cells = [_dev_reg_verdict(r, flush) for r in mine]
            vs = sorted(set(c[0] for c in cells))
            if len(vs) == 1:
                cell = cells[0]
                if len(cells) > 1:
                    cell = (cell[0], cell[1] + " [same verdict at %d registration(s): %s]" % (
                        len(cells), ", ".join(r["where"] for r in mine)), cell[2])
            elif UNDECIDABLE in vs:
                cell = [c for c in cells if c[0] == UNDECIDABLE][0]
            else:
                cell = (PER_DEVICE, "the engine's %d registered profile(s) differ: %s" % (
                    len(cells), "; ".join("%s: %s" % (r["where"], c[0]) for r, c in zip(mine, cells))), cells[0][2])
    cache[engine] = cell
    return cell


def _v3_row_cells(reader, engine, region, inst, short, sources):
    consts = read_facts(reader.repo).engine_consts
    cells = _idiom_row_cells(reader, consts, region, inst, short, sources)
    cells[LF_DEVICE_FLUSH] = _device_cell(reader, consts, engine)
    return cells


# ---------------------------------------------------------------------------
# LANE FACTS v4: OFFSET_EXPANDED, the two LaneTableTraits flags, the admission-read trait sweep, policy / invariant drift
# ---------------------------------------------------------------------------
def _f_token_expanded(table, op):
    """<op>_EXPANDED: TensorLaneTable::mode(TensorOp::<op>) == EXPAND, read from the lane's tensor table by the same
    cell REDUCE_EXPANDED reads (an explicit `.expand(TensorOp::<op>)`: verb 'expand'; a presentation-bound COMPOSED cell
    is not an EXPAND)."""
    cell = table.get(op) if table else None
    if cell is None:
        return (UNDECIDABLE, "the lane's TensorOp table has no %s cell" % op, "")
    verdict, via, line = cell["verdict"], cell["via"], cell["line"] or ""
    if cell.get("conditional") or verdict in (CONDITIONAL, UNDECIDABLE):
        return (UNDECIDABLE, "%s registration is conditional: %s" % (op, via), line)
    if verdict == COMPOSED and cell.get("verb") == "expand":
        return (HOLDS, "TensorLaneTable::mode(%s) == EXPAND (%s)" % (op, via), line)
    return (ABSENT, "%s is %s (%s), not expand" % (op, verdict, via), line)


def _f_offset(table):
    """OFFSET_EXPANDED (ProgramCondition::OFFSET_EXPANDED): the lane's OFFSET token is EXPAND (_f_token_expanded)."""
    return _f_token_expanded(table, "OFFSET")


def _f_below(table):
    """BELOW_EXPANDED (ProgramCondition::BELOW_EXPANDED, ProgramPrimitives.h: "the lane's BELOW token is EXPAND
    (TensorLaneTable::mode(TensorOp::BELOW) == EXPAND)"): kernel_templates::admitBelow walks belowLessGraph through the lane's
    expression table only on such a lane.  Read from the lane's BELOW cell exactly as OFFSET_EXPANDED reads OFFSET's."""
    return _f_token_expanded(table, "BELOW")


def _trait_value_cell(field, state):
    """A cell for a LaneTableTraits member read from a registration: bool -> HOLDS / ABSENT, any other literal -> the
    verdict '=<value>' (compared by text), an _Undecidable -> UNDECIDABLE."""
    if isinstance(state, _Undecidable):
        return (UNDECIDABLE, state.why, state.where)
    value, where, detail = state
    if isinstance(value, bool):
        return (HOLDS if value else ABSENT, "%s = %s (%s)" % (field, "true" if value else "false", detail), where)
    if isinstance(value, tuple) and value and value[0] == "RUNTIME":
        # v5: a member the registration computes at run time (a parameter the call leaves unbound, a device query): the
        # expression is the source; the admission device decides it
        return (PER_DEVICE, "%s = %s is computed at run time (%s)" % (field, value[1], detail), where)
    if isinstance(value, tuple):
        return (UNDECIDABLE, "%s is artifact dependent (%s), not compared" % (field, value[3] if len(value) > 3 else "?"), where)
    return ("=%s" % value, "%s = %s (%s)" % (field, value, detail), where)


_FACT_TRAIT_FIELD = {LF_FLOAT_ONLY_INDEX: "floatOnlyIndexArithmetic", LF_GUARD_NORM_INT32: "guardNormalizedInt32Controls"}
# facts that each state one member of a list-valued LaneTableTraits member: (member, enumerator the fact asks about)
_FACT_TRAIT_LIST_MEMBER = {LF_INDEX_REGION_INT32: ("indexRegionTypes", "INT32"),
                           LF_INDEX_REGION_INT64: ("indexRegionTypes", "INT64")}


def _fact_trait_field(name):
    """The LaneTableTraits member a registration-read fact is a value of."""
    return _FACT_TRAIT_FIELD.get(name) or _FACT_TRAIT_LIST_MEMBER[name][0]


def _trait_list_member_cell(field, member, state):
    """A cell for whether the list-valued LaneTableTraits member `field` of a registration holds `member`:
    "{INT32,INT64}" -> HOLDS / ABSENT, an _Undecidable or a value the reader cannot read -> UNDECIDABLE."""
    if isinstance(state, _Undecidable):
        return (UNDECIDABLE, state.why, state.where)
    value, where, detail = state
    if isinstance(value, str) and value.startswith("{") and value.endswith("}"):
        held = [x for x in value[1:-1].split(",") if x]
        return (HOLDS if member in held else ABSENT, "%s = %s (%s)" % (field, value, detail), where)
    if isinstance(value, tuple) and value and value[0] == "RUNTIME":
        return (PER_DEVICE, "%s = %s is computed at run time (%s)" % (field, value[1], detail), where)
    return (UNDECIDABLE, "%s = %r is not a list of enumerators (%s)" % (field, value, detail), where)
# LaneTableTraits members KernelLane::derivedTraits assigns (from the Lane type / the tensor table, never from a
# registration) and the table cell a twin comparison reads for the ones no fact states
_DERIVED_FIELD_SOURCE = {"wholeSpaceReshapeLegal": ("RESHAPE", "tensorTable.legality(TensorOp::RESHAPE).empty() "
                                                            "(KernelLane::derivedTraits)")}

# The facts (names of LANE_FACT_NAMES, or LANE_PRESENTATION) that state each trait the admission code reads.  A trait
# absent from this table is UNSTATED_TRAIT.  A component of a composite the fact reads (HasInputWrite inside
# LaneInputWrite<Lane>::available) is stated by the composite's fact.
_TRAIT_STATED_BY = {
    # LaneTableTraits members
    "wholeSpace": [LF_PRESENTATION],
    "foldOrder": [LF_FOLD_HOST, LF_FOLD_DEVICE],
    "dataDependentExtents": [LF_DATA_DEP],
    "outputReadBack": [LF_OUTPUT_READ],
    "floatOnlyIndexArithmetic": [LF_FLOAT_ONLY_INDEX],
    "guardNormalizedInt32Controls": [LF_GUARD_NORM_INT32],
    "indexRegionTypes": [LF_INDEX_REGION_INT32, LF_INDEX_REGION_INT64],
    # SFINAE lane traits
    "LaneWholeSpace": [LF_PRESENTATION],
    "HasOutputRead": [LF_OUTPUT_READ],
    "HasTensorizedCarriedRegion": [LF_TENSORIZED],
    "HasNativeScanRegion": [LF_NATIVE_SCAN],
    "LaneExpandsOrderedReduce": [LF_REDUCE_EXPANDED],
    "LaneHasParallelChunks": [LF_CHUNKED],
    "LaneFoldsChunksInProgram": [LF_CHUNKED],
    "HasWholeSpaceCoordinates": [LF_WS_COORDS],
    "HasInputWrite": [LF_INPUT_WRITE],
    "MutableArgumentMetadata": [LF_INPUT_WRITE],  # `LaneInputWrite<Lane>::available = MutableArgumentMetadata || (HasInputWrite && HasOutputRead)`
    "HasSplitIndexBridge": [LF_INDEX_BRIDGE],
}

# the files whose code is row admission: the dispatch templates, the stage hooks, KernelTemplates.h and the lane tables it
# includes (KernelLaneTables.h: TensorLaneTable legality, KernelLane::derivedTraits), the central stages, the backend's lane
# admission and the program-condition provider
_ADMISSION_FILES = ("kernelspec/RowDispatchTemplates.h", "kernelspec/RowDispatch.h", "kernelspec/impl/RowDispatchStages.cpp",
                    "kernelspec/KernelTemplates.h", KLT_REL, "kernelspec/impl/RowDispatchBackend.cpp",
                    "kernelspec/impl/ProgramPrimitives.cpp")
_ADMISSION_FILE_RE = re.compile(r"(?:^|/)[A-Za-z0-9]*StageHooks\.(?:h|cpp)$")
_SFINAE_SPEC = re.compile(r"\bstruct\s+(\w+)\s*<\s*(\w+)\s*,\s*std::void_t\s*<")


def _finditer_memo(src, pat):
    """list(pat.finditer(src.code)), computed once per (SourceFile, pattern text)."""
    memo = src.__dict__.setdefault("_finditer_memo", {})
    r = memo.get(pat.pattern)
    if r is None:
        r = memo[pat.pattern] = list(pat.finditer(src.code))
    return r


def _admission_files(reader):
    out = [r for r in _ADMISSION_FILES if r in reader.idx.raw]
    out += [r for r in reader.idx.rels if r.startswith("kernelspec/") and _ADMISSION_FILE_RE.search(r) and r not in out]
    return out


def _sfinae_members(body, p):
    """(kind, name) members a void_t detection body requires of the lane type `p`: func / var / type."""
    mem = []
    for m in re.finditer(r"declval\s*<\s*(?:const\s+)?" + re.escape(p) + r"\s*&?\s*>\s*\(\s*\)\s*(?:\.|->)\s*(\w+)\s*(\(|=(?!=))?",
                         body):
        mem.append(("func" if m.group(2) == "(" else "var", m.group(1)))
    for m in re.finditer(r"(typename\s+)?\b" + re.escape(p) + r"::(\w+)\s*(\()?", body):
        mem.append(("type" if m.group(1) else ("func" if m.group(3) else "var"), m.group(2)))
    out = []
    for x in mem:
        if x not in out:
            out.append(x)
    return out


def _admission_sweep(reader):
    """Every SFINAE lane trait (a `struct T<Lane, std::void_t<...>>` partial specialization under kernelspec/) and every
    LaneTableTraits member that the admission files read, with where: {"files", "traits": [{name, kind ('field' |
    'sfinae'), reads: [file:line], members, spec, stated_by: [fact names]}]}.  A trait the admission files never read is
    not listed."""
    cached = getattr(reader, "_v4_sweep", None)
    if cached is not None:
        return cached
    files = _admission_files(reader)
    srcs = [reader.idx.source(r) for r in files]
    traits = []
    # LaneTableTraits members, in declaration order
    ds = [d for d in reader.idx.decls("LaneTableTraits") if not d.spec]
    fields = []
    err = None
    if len(ds) == 1:
        mem = reader.res.members(ds[0])
        for f in mem.var_order:
            ent = mem.vars[f][0]
            if "static" in (ent.specs or ()):
                continue
            fields.append((f, ent.where))
    else:
        err = "struct LaneTableTraits is defined %d times" % len(ds)
    if fields:
        alt = "|".join(re.escape(f) for f, _w in fields)
        pat = re.compile(r"(?:\b\w*[tT]raits\w*)\s*(?:\(\s*\))?\s*(?:\.|->)\s*(" + alt + r")\b(?!\s*\()")
        reads = dict((f, []) for f, _w in fields)
        offs = dict((f, []) for f, _w in fields)
        for rel, src in zip(files, srcs):
            for m in _finditer_memo(src, pat):
                reads[m.group(1)].append(src.where(m.start()))
                offs[m.group(1)].append((rel, m.start()))
        for f, w in fields:
            if reads[f]:
                traits.append({"name": f, "kind": "field", "reads": reads[f], "offs": offs[f], "members": [], "spec": w,
                               "stated_by": list(_TRAIT_STATED_BY.get(f, []))})
    # SFINAE lane traits
    specs = {}
    for rel in reader.idx.rels:
        if not rel.startswith("kernelspec/") or "void_t" not in reader.idx.raw[rel]:
            continue
        src = reader.idx.source(rel)
        for m in _finditer_memo(src, _SFINAE_SPEC):
            lt = m.end() - 1
            end = _skip_angle(src.code, lt)
            name = m.group(1)
            pub = name[:-4] if name.endswith("Impl") and len(name) > 4 else name
            ent = specs.setdefault(pub, {"spec": src.where(m.start()), "members": []})
            for x in _sfinae_members(src.code[lt + 1:end - 1], m.group(2)):
                if x not in ent["members"]:
                    ent["members"].append(x)
    for name in sorted(specs):
        pat = re.compile(r"\b" + re.escape(name) + r"\s*<")
        reads = []
        roffs = []
        for rel, src in zip(files, srcs):
            for m in _finditer_memo(src, pat):
                if re.search(r"\bstruct\s+$", src.code[max(0, m.start() - 12):m.start()]):
                    continue
                reads.append(src.where(m.start()))
                roffs.append((rel, m.start()))
        if reads:
            traits.append({"name": name, "kind": "sfinae", "reads": reads, "offs": roffs, "members": specs[name]["members"],
                           "spec": specs[name]["spec"], "stated_by": list(_TRAIT_STATED_BY.get(name, []))})
    res = {"files": files, "traits": traits, "error": err}
    _classify_traits(reader, res)
    reader._v4_sweep = res
    return res


# ---------------------------------------------------------------------------
# LANE FACTS v5: admission versus emission, derived from a name-level call graph over the graph sources
# ---------------------------------------------------------------------------
# A swept trait read site sits in a function (or a variable / alias / struct head).  The call graph has one node per such
# definition and an edge from a node to every node NAME its text mentions.  A read site is ADMISSION when its node is, or
# is called (transitively, at most _CALL_DEPTH levels, never through an emission function) by, an admission function: a
# name starting admit / require / legality, or KernelLane::derivedTraits.  It is EMISSION when its node is, or is called by,
# an emission function: a name starting emit, or a member of a struct named ...Emitter.  Anything else is UNDECIDABLE with
# the reason (unreachable from both, a bounded walk, a read outside every indexed definition).  A trait is ADMISSION when
# some site is, EMISSION_ONLY when every site is EMISSION, else UNDECIDABLE.
# Edge rules that keep the name-level graph honest: an edge needs `(` or `<` after the identifier (a bare identifier is a
# variable); string literals and decltype / sizeof / noexcept / alignof operands are blanked (not evaluated); a callee is
# visible only through the caller's #include closure (a .cpp callee always is); a name defined in more than
# _AMBIGUOUS_DEFS files is followed only inside its own file, except a member call (`x.M(`) in shared kernelspec code, which
# reaches the methods of every struct whose name contains "Lane"; registration functions (register / reRegister / ensure)
# are never walked through, a value stored into a registry field is classified by the functions that read the field; the
# reference/ conformance harness is not part of the graph.  This is an approximation by NAME: a same-name function in a
# different scope is one node, and a read behind a function pointer or a virtual call is not followed.
CLASS_ADMISSION = "ADMISSION"
CLASS_EMISSION_ONLY = "EMISSION_ONLY"
_ADMISSION_ROOT_RE = re.compile(r"^(?:admit|require|legality)(?:[A-Z_0-9]|$)")
_ADMISSION_ROOT_NAMES = frozenset(("derivedTraits",))
_EMISSION_ROOT_RE = re.compile(r"^emit(?:[A-Z_0-9]|$)")
_CALL_DEPTH = 8
_NOT_A_NAME = frozenset(("if", "for", "while", "switch", "catch", "return", "sizeof", "decltype", "static_assert", "alignas",
                         "alignof", "noexcept", "requires", "defined", "throw", "else", "do", "new", "delete", "case",
                         "typeof", "__attribute__", "sizeof_pack"))
_STRUCT_HEAD = re.compile(r"\s*(?:typedef\s+)?(struct|class|union)\b(.*)$", re.S)
_SCAN_STOP = re.compile(r"[(\[;{\"']")
_IDENT_ALL = re.compile(r"[A-Za-z_]\w*")


_FLAT_SPECIAL = re.compile(r"[()\[\]<>]")
_CH_ACCESS_RE = re.compile(r"\b(?:public|private|protected)\s*:")
_CH_ATTR_RE = re.compile(r"\[\[[^\]]*\]\]")
_CH_TEMPLATE_RE = re.compile(r"\btemplate\b")
_CH_REQUIRES_RE = re.compile(r"\brequires\s*\(\s*\)")
_CH_ALIGNAS_RE = re.compile(r"\balignas\s*\(\s*\)")


def _flat(h):
    """`h` with the contents of every (...) [...] <...> group blanked (same length): what is left is the top level."""
    out = []
    par = 0
    ang = 0
    n = len(h)
    last = 0
    # only ( ) [ ] < > change the state; every other character is copied (top level) or blanked (inside a group), a run at a time
    for sm in _FLAT_SPECIAL.finditer(h):
        i = sm.start()
        if i > last:
            seg = h[last:i]
            out.append(seg if (par == 0 and ang == 0) else _NON_NL_RE.sub(" ", seg))
        last = i + 1
        c = h[i]
        if c in "([":
            out.append(c if par == 0 and ang == 0 else " ")
            par += 1
        elif c in ")]":
            par = max(0, par - 1)
            out.append(c if par == 0 and ang == 0 else " ")
        elif par == 0 and c == "<":
            j = i - 1
            while j >= 0 and h[j].isspace():
                j -= 1
            prevc = h[j] if j >= 0 else ""
            nxt = h[i + 1] if i + 1 < n else ""
            if ang > 0 or ((prevc.isalnum() or prevc in "_:") and nxt not in "=<"):
                ang += 1
                out.append(" ")
            else:
                out.append(c)
        elif par == 0 and c == ">" and ang > 0 and (i == 0 or h[i - 1] != "-"):
            ang -= 1
            out.append(" ")
        else:
            out.append(c if (par == 0 and ang == 0) or c == "\n" else " ")
    if last < n:
        seg = h[last:]
        out.append(seg if (par == 0 and ang == 0) else _NON_NL_RE.sub(" ", seg))
    return "".join(out)


def _classify_head(head):
    """What the text before a `{` (or `;`) at namespace / class scope declares: (kind, name, qualifier segments), kind one
    of ns / struct / skip / var / func / other."""
    h = _CH_ACCESS_RE.sub(" ", head) if ":" in head else head
    if "[[" in h:
        h = _CH_ATTR_RE.sub(" ", h)
    fl = _flat(h)
    if "template" in fl:
        fl = _CH_TEMPLATE_RE.sub(" ", fl)
    if "requires" in fl:
        fl = _CH_REQUIRES_RE.sub(" ", fl)
    if "alignas" in fl:
        fl = _CH_ALIGNAS_RE.sub(" ", fl)
    if re.search(r"\bnamespace\b", fl) or re.match(r"\s*extern\b", fl):
        return ("ns", None, ())
    m = _STRUCT_HEAD.match(fl)
    if m and "(" not in m.group(2) and "=" not in m.group(2):
        nm = re.search(r"\b(?:struct|class|union)\b\s+(?:final\s+)?([A-Za-z_]\w*)", h)
        return ("struct", nm.group(1) if nm else None, ())
    if re.match(r"\s*enum\b", fl):
        return ("skip", None, ())
    eq = re.search(r"(?<![=!<>+\-*/%&|^])=(?!=)", fl)
    if eq and "(" not in fl[:eq.start()]:
        ids = _IDENT_ALL.findall(fl[:eq.start()])
        return ("var", ids[-1] if ids else None, ())
    for m in re.finditer(r"(~?[A-Za-z_]\w*)\s*\(", fl):
        nm = m.group(1)
        if nm in _NOT_A_NAME:
            continue
        if fl.find(")", m.end()) < 0:
            break
        qm = re.search(r"((?:[A-Za-z_]\w*\s*::\s*)+)$", fl[:m.start()])
        quals = tuple(s.strip() for s in qm.group(1).split("::") if s.strip()) if qm else ()
        return ("func", "operator" if nm == "operator" else nm, quals)
    return ("other", None, ())


def _scan_scopes(code):
    """(funcs, defs, structs) of one stripped source text: funcs = [(name, quals, struct stack, start, end)] (start = the
    first character of the declaration, end = after the body), defs = [(name, start, end)] for `NAME = ...;` / `using NAME =
    ...;` at namespace or class scope, structs = [(name, start, end)] (the head only, before the `{`)."""
    funcs = []
    defs = []
    structs = []

    def walk(lo, hi, sstack):
        i = lo
        hs = lo
        while i < hi:
            m = _SCAN_STOP.search(code, i, hi)
            if not m:
                break
            i = m.start()
            c = code[i]
            if c == '"':
                i = _skip_literal(code, i)
                continue
            if c == "'":
                prev = code[i - 1] if i > 0 else ""
                i = i + 1 if (prev.isalnum() or prev == "_") else _skip_literal(code, i)
                continue
            if c in "([":
                i = skip_balanced(code, i)
                continue
            if c == ";":
                kind, name, _q = _classify_head(code[hs:i])
                if kind == "var" and name:
                    defs.append((name, hs, i + 1, sstack[-1] if sstack else ""))
                i += 1
                hs = i
                continue
            # c == "{"
            kind, name, quals = _classify_head(code[hs:i])
            end = skip_balanced(code, i)
            if kind == "ns":
                walk(i + 1, end - 1, sstack)
                i = end
                hs = i
            elif kind == "struct":
                structs.append((name, hs, i))
                walk(i + 1, end - 1, sstack + (name or "",))
                i = end
                hs = i
            elif kind == "func":
                nxt = skip_ws(code, end, hi)
                # `Name(...) : member{...} {`: the first brace group is a member initializer, the body follows
                if (nxt < hi and code[nxt] in "{,"
                        and re.search(r"\)\s*(?:noexcept\s*)?:[^;{}]*[A-Za-z_>]\s*$", _flat(code[hs:i]))):
                    i = end
                    continue
                funcs.append((name, quals, sstack, hs, end))
                i = end
                hs = i
            else:
                i = end
    walk(0, len(code), ())
    return funcs, defs, structs


class _Node(object):
    __slots__ = ("name", "rel", "start", "end", "kind", "emitter", "where", "ids", "owner", "mids")

    def __init__(self, name, rel, start, end, kind, emitter, where, ids, owner="", mids=frozenset()):
        self.owner = owner  # the struct a member variable / alias belongs to: `Owner<Lane>::member` mentions the Owner
        self.mids = mids    # the names this node calls as members of an object (`lane.loadTensor(`, `io->read(`)
        self.name = name
        self.rel = rel
        self.start = start
        self.end = end
        self.kind = kind
        self.emitter = emitter
        self.where = where
        self.ids = ids


_INCLUDE_RE = re.compile(r'#\s*include\s*[<"]([^>"]+)[>"]')
_STRING_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"')
_REGISTRATION_RE = re.compile(r"^(?:register|reRegister|ensure)")
_REF_RE = re.compile(r"\b([A-Za-z_]\w*)\s*(?=\(|<(?![\s<=]))")
_MEMBER_CALL_RE = re.compile(r"(?:\.|->)\s*([A-Za-z_]\w*)\s*(?=\(|<(?![\s<=]))")
_AMBIGUOUS_DEFS = 2  # a name defined in MORE than this many files is followed only within its own file


class _CallIndex(object):
    def __init__(self):
        self.by_file = {}   # rel -> (starts, nodes)
        self.callers = {}   # node name -> [nodes whose text mentions it]
        self.n_nodes = 0
        self.direct = {}    # rel -> {rel of a graph file it #includes}
        self.ndefs = {}     # node name -> number of nodes defining it
        self._closure = {}

    def enclosing(self, rel, off):
        ent = self.by_file.get(rel)
        if not ent:
            return None
        starts, nodes = ent
        k = bisect.bisect_right(starts, off) - 1
        if k >= 0 and off < nodes[k].end:
            return nodes[k]
        return None

    def closure(self, rel):
        if rel in self._closure:
            return self._closure[rel]
        seen = set([rel])
        stack = [rel]
        while stack:
            for inc in self.direct.get(stack.pop(), ()):
                if inc not in seen:
                    seen.add(inc)
                    stack.append(inc)
        self._closure[rel] = seen
        return seen

    def visible(self, caller_rel, callee_rel):
        """Can code in `caller_rel` name a definition in `callee_rel`?  Same file, a file it #includes (transitively), or a
        .cpp / .cu definition (external linkage, declared by a header the caller includes)."""
        return (caller_rel == callee_rel or not callee_rel.endswith((".h", ".hpp", ".cuh", ".inc"))
                or callee_rel in self.closure(caller_rel))


_CALL_INDEX_CACHE = {}


def _call_index(reader):
    """The name-level call graph of every source file under libnd4j/include/graph (cached per repository)."""
    key = reader.repo
    if key in _CALL_INDEX_CACHE:
        return _CALL_INDEX_CACHE[key]
    ci = _CallIndex()
    allnodes = []
    by_name = set()
    rel_set = set(reader.idx.rels)
    for rel in reader.idx.rels:
        incs = set()
        for m in _INCLUDE_RE.finditer(reader.idx.raw[rel]):
            p = m.group(1)
            for cand in (p[len("graph/"):] if p.startswith("graph/") else p, p,
                         os.path.normpath(os.path.join(os.path.dirname(rel), p)).replace(os.sep, "/")):
                if cand in rel_set:
                    incs.add(cand)
        ci.direct[rel] = incs
    for rel in reader.idx.rels:
        if rel.startswith("reference/"):
            # the conformance harness around the reference lane (a test oracle, not a backend): it calls into every helper
            # to probe it, so a path through it says nothing about an engine's admission or emission
            continue
        src = reader.idx.source(rel)
        code = src.code

        def idents(s, e, _code=code):
            # a reference is an identifier followed by `(` (a call) or `<` (a template instantiation / function pointer
            # `&name<...>`); a bare identifier is a variable or a parameter, and an identifier inside a string literal (an
            # error message naming a function) is neither.  (all references, the member-call names among them)
            text = _blank_unevaluated(_STRING_RE.sub('""', _code[s:e]))
            return frozenset(_REF_RE.findall(text)), frozenset(_MEMBER_CALL_RE.findall(text))

        def at(s, e, _src=src, _code=code):
            # the line of the first token of the declaration (the text before it is the previous statement's tail and blanks)
            return _src.where(skip_ws(_code, s, e))

        funcs, defs, structs = _scan_scopes(code)
        nodes = []
        for name, quals, sstack, s, e in funcs:
            emitter = bool(_EMISSION_ROOT_RE.match(name) or any("Emitter" in x for x in sstack + quals))
            ids, mids = idents(s, e)
            owner = quals[-1] if quals else (sstack[-1] if sstack else "")
            nodes.append(_Node(name, rel, s, e, "func", emitter, at(s, e), ids, owner, mids))
        for name, s, e, owner in defs:
            ids, mids = idents(s, e)
            nodes.append(_Node(name, rel, s, e, "def", False, at(s, e), ids, owner, mids))
        for name, s, e in structs:
            if name:
                ids, mids = idents(s, e)
                nodes.append(_Node(name, rel, s, e, "struct", False, at(s, e), ids, "", mids))
        nodes.sort(key=lambda nd: nd.start)
        # a variable's / struct head's span never overlaps a function's; drop a node starting inside the previous one
        kept = []
        for nd in nodes:
            if kept and nd.start < kept[-1].end:
                continue
            kept.append(nd)
        ci.by_file[rel] = ([nd.start for nd in kept], kept)
        allnodes.extend(kept)
        for nd in kept:
            by_name.add(nd.name)
    files_of = {}
    for nd in allnodes:
        files_of.setdefault(nd.name, set()).add(nd.rel)
    for name, fs in files_of.items():
        ci.ndefs[name] = len(fs)
    for nd in allnodes:
        for ident in nd.ids & by_name:
            if ident != nd.name:
                ci.callers.setdefault(ident, []).append(nd)
    ci.n_nodes = len(allnodes)
    _CALL_INDEX_CACHE[key] = ci
    return ci


_UNEVALUATED_RE = re.compile(r"\b(?:decltype|sizeof|noexcept|alignof)\s*\(")


def _blank_unevaluated(text):
    """`text` with the operand of every decltype(...) / sizeof(...) / noexcept(...) / alignof(...) blanked: an SFINAE
    detection (`decltype(std::declval<Lane&>().loadOutputTensor(...))`) names a member without calling it."""
    out = []
    last = 0
    for m in _UNEVALUATED_RE.finditer(text):
        if m.start() < last:
            continue
        end = skip_balanced(text, m.end() - 1)
        out.append(text[last:m.end()])
        out.append(re.sub(r"[^\n]", " ", text[m.end():end - 1]))
        out.append(")")
        last = end
    out.append(text[last:])
    return "".join(out)


def _is_admission_root(nd):
    # reference/ is the conformance harness around the reference lane (a test oracle, not a backend): its admit* functions
    # probe admission, they are not an admission path of any engine
    return nd.kind == "func" and not nd.emitter and bool(_ADMISSION_ROOT_RE.match(nd.name) or nd.name in _ADMISSION_ROOT_NAMES)


def _is_emission_root(nd):
    return nd.kind == "func" and nd.emitter


def _caller_walk(ci, start, is_goal, blocked, hook_ok=None):
    """Breadth-first walk from `start` to its callers: (path [start, ..., goal] or None, exhausted?) with at most
    _CALL_DEPTH levels; a node `blocked` is neither a goal nor expanded.  hook_ok(callee), when given, decides whether a
    member call from shared kernelspec code into a Lane method (`lane.loadTensor(`) may be walked: the per-lane walk
    (_lane_reaches_trait) allows only the methods of the lane type it is asked about."""
    if is_goal(start):
        return [start], False
    seen = set([id(start)])
    frontier = [(start, [start])]
    for _level in range(_CALL_DEPTH):
        nxt = []
        for nd, path in frontier:
            if nd.kind == "def" and nd.owner:
                # a member variable / alias of a struct is named through the struct: `Owner<Lane>::member` mentions Owner
                ambiguous = ci.ndefs.get(nd.owner, 1) > _AMBIGUOUS_DEFS
                cands = list(ci.callers.get(nd.owner, ()))
            else:
                ambiguous = ci.ndefs.get(nd.name, 1) > _AMBIGUOUS_DEFS
                cands = list(ci.callers.get(nd.name, ()))
            for c in cands:
                if id(c) in seen:
                    continue
                # a member call on an object (`lane.loadTensor(`) names the hook of whichever lane type the shared code is
                # instantiated with: shared (kernelspec/) code reaches the method of every struct whose name contains Lane;
                # any other call needs the callee to be visible and, for a name defined in many files, to be in the
                # caller's file (a member call from shared code into shared code is the exception)
                hook = nd.name in c.mids and c.rel.startswith("kernelspec/") and nd.kind == "func" and "Lane" in nd.owner
                if hook and hook_ok is not None and not hook_ok(nd):
                    continue
                if not hook:
                    if not ci.visible(c.rel, nd.rel):
                        continue
                    if ambiguous and c.rel != nd.rel and not (nd.name in c.mids and c.rel.startswith("kernelspec/")):
                        continue
                seen.add(id(c))
                if blocked(c):
                    continue
                if is_goal(c):
                    return path + [c], False
                nxt.append((c, path + [c]))
        if not nxt:
            return None, True
        frontier = nxt
    return None, False


def _path_text(path):
    return " <- ".join("%s (%s)" % (nd.name, nd.where) for nd in path)


def _is_registration(nd):
    """A function that registers lane tables (register* / reRegister* / ensure*): it runs at static initialization or lazily
    before the first dispatch and stores trait values into a registry record; it is neither admission nor emission, so a walk
    does not pass through it."""
    return nd.kind == "func" and bool(_REGISTRATION_RE.match(nd.name))


def _classify_node(ci, nd):
    """(class, path or why) of the function / definition `nd` itself, by the same walks a read site gets."""
    if _is_emission_root(nd):
        return (CLASS_EMISSION_ONLY, [nd])
    if not _is_registration(nd):
        adm, _ex = _caller_walk(ci, nd, _is_admission_root, lambda c: _is_emission_root(c) or _is_registration(c))
        if adm:
            return (CLASS_ADMISSION, adm)
        emi, _ex = _caller_walk(ci, nd, _is_emission_root, lambda c: _is_admission_root(c) or _is_registration(c))
        if emi:
            return (CLASS_EMISSION_ONLY, emi)
        if _is_gate_root(nd):
            return (CLASS_GATE, [nd])
        gate, _ex = _caller_walk(ci, nd, _is_gate_root,
                                 lambda c: _is_admission_root(c) or _is_emission_root(c) or _is_registration(c))
        if gate:
            return (CLASS_GATE, gate)
    return (UNDECIDABLE, [nd])


def _classify_site(ci, rel, off, where, flow_of=None):
    nd = ci.enclosing(rel, off)
    if nd is None:
        return {"where": where, "node": None, "klass": UNDECIDABLE, "path": "", "hops": 0,
                "why": "the read at %s is outside every function, variable, alias and struct head the call graph indexes" % where}
    if _is_emission_root(nd):
        return {"where": where, "node": nd.name, "klass": CLASS_EMISSION_ONLY, "hops": 0,
                "path": "%s (%s) is an emission function" % (nd.name, nd.where), "why": ""}

    def stop_adm(c):
        return _is_emission_root(c) or _is_registration(c)

    def stop_emi(c):
        return _is_admission_root(c) or _is_registration(c)

    def stop_adm_thru(c):
        # the walk that finds an admission path THROUGH an emission function: only a registration function stops it
        return _is_registration(c)

    adm, adm_ex = _caller_walk(ci, nd, _is_admission_root, stop_adm) if not _is_registration(nd) else (None, True)
    if adm:
        return {"where": where, "node": nd.name, "klass": CLASS_ADMISSION, "path": _path_text(adm), "hops": len(adm) - 1,
                "why": ""}
    emi, _emi_ex = _caller_walk(ci, nd, _is_emission_root, stop_emi) if not _is_registration(nd) else (None, True)
    thru, _t = _caller_walk(ci, nd, _is_admission_root, stop_adm_thru)
    if emi:
        note = (" (an admission function reaches it only through an emission function: %s)" % _path_text(thru)) if thru else ""
        return {"where": where, "node": nd.name, "klass": CLASS_EMISSION_ONLY, "path": _path_text(emi) + note, "hops": len(emi) - 1,
                "why": ""}
    if thru:
        return {"where": where, "node": nd.name, "klass": UNDECIDABLE, "path": "", "hops": 0,
                "why": "%s (%s) is reached from admission only through an emission function (%s) and from no emission root "
                       "otherwise" % (nd.name, nd.where, _path_text(thru))}
    reg, _r = _caller_walk(ci, nd, lambda c: _is_admission_root(c) or _is_emission_root(c), lambda c: False)
    if reg:
        # the value is stored in a registry record field (`entry.hasProbeEmission = HasProbeEmission<Lane>::value`): follow
        # the field to the functions that read it and classify those, as a read site
        flow = flow_of(rel, off) if flow_of else None
        if flow:
            field, consumers = flow
            parts = []
            for cnd in consumers:
                sub = _classify_node(ci, cnd)
                parts.append((cnd, sub))
            adm = [p for p in parts if p[1][0] == CLASS_ADMISSION]
            if adm:
                return {"where": where, "node": nd.name, "klass": CLASS_ADMISSION, "hops": len(adm[0][1][1]),
                        "path": "stored in field `%s`, read by %s: %s" % (field, adm[0][0].name, _path_text(adm[0][1][1])),
                        "why": ""}
            gate = [p for p in parts if p[1][0] == CLASS_GATE]
            if gate and all(p[1][0] in (CLASS_GATE, CLASS_EMISSION_ONLY) for p in parts):
                return {"where": where, "node": nd.name, "klass": CLASS_GATE, "hops": len(gate[0][1][1]),
                        "path": "stored in field `%s`, read by the catalog gate %s (%s): %s" % (
                            field, gate[0][0].name, gate[0][0].where, _path_text(gate[0][1][1])), "why": ""}
            if parts and all(p[1][0] == CLASS_EMISSION_ONLY for p in parts):
                return {"where": where, "node": nd.name, "klass": CLASS_EMISSION_ONLY, "hops": 0,
                        "path": "stored in field `%s`, read only by emission-side functions: %s" % (
                            field, "; ".join("%s (%s)" % (p[0].name, p[0].where) for p in parts)), "why": ""}
            return {"where": where, "node": nd.name, "klass": UNDECIDABLE, "path": "", "hops": 0,
                    "why": "the value is stored in registry field `%s` (%s) and %s; the readers of the field are neither "
                           "admission nor emission functions: %s" % (
                               field, nd.where, "the registering function is reached from %s only through a registration "
                               "function (%s)" % ("an admission function" if _is_admission_root(reg[-1]) else "an emission "
                                                  "function", _path_text(reg)),
                               "; ".join("%s (%s)" % (p[0].name, p[0].where) for p in parts) or "none found")}
        return {"where": where, "node": nd.name, "klass": UNDECIDABLE, "path": "", "hops": 0,
                "why": "%s (%s) is reached from %s only through a registration function (register* / reRegister* / ensure*: "
                       "%s), which stores the value in a registry record; no admission verdict reads it there" % (
                           nd.name, nd.where, "an admission function" if _is_admission_root(reg[-1]) else "an emission function",
                           _path_text(reg))}
    if adm_ex:
        why = "no caller chain from %s (%s) reaches an admission or an emission function (all callers walked, none found)" % (
            nd.name, nd.where)
    else:
        why = "the walk from %s (%s) stopped at %d levels without reaching an admission or an emission function" % (
            nd.name, nd.where, _CALL_DEPTH)
    return {"where": where, "node": nd.name, "klass": UNDECIDABLE, "path": "", "why": why}


def _trait_fact_name(trait):
    """TRAIT_<UPPER_SNAKE> of a trait name: nativeRegions -> TRAIT_NATIVE_REGIONS, HasMappedProgramCall ->
    TRAIT_HAS_MAPPED_PROGRAM_CALL."""
    return "TRAIT_" + re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", trait).upper()


def _classify_traits(reader, sweep):
    """Attach to every trait of the sweep: klass (ADMISSION / EMISSION_ONLY / GATE / UNDECIDABLE), klass_path, klass_why, sites
    and, for an ADMISSION or GATE trait no v4 fact states, `fact` (its TRAIT_ fact), which then states it.  v6: GATE is a trait
    whose only non-emission reader is a catalog-gate function (crossCheck*), reached through the registry field the trait's value
    is stored in; the gate states what the catalog must hold, so the trait is a lane fact (a TRAIT_ fact, compared on twins)."""
    ci = _call_index(reader)
    sweep["call_nodes"] = ci.n_nodes
    field_re = re.compile(r"(\w+)\s*(?:\.|->)\s*(\w+)\s*=\s*[^;=]*$")

    def flow_of(rel, off):
        """(field, [reader nodes]) when the read statement is `x.field = ...`: the functions that read `.field`."""
        code = reader.idx.source(rel).code
        start = max(code.rfind(";", 0, off), code.rfind("{", 0, off), code.rfind("}", 0, off)) + 1
        m = field_re.search(code[start:off])
        if not m:
            return None
        field = m.group(2)
        pat = re.compile(r"(?:\.|->)\s*" + re.escape(field) + r"\b(?!\s*=[^=])")
        own = ci.enclosing(rel, off)
        out = []
        for r2 in reader.idx.rels:
            if r2.startswith("reference/") or field not in reader.idx.raw[r2]:
                continue
            c2 = reader.idx.source(r2).code
            for mm in pat.finditer(c2):
                nd2 = ci.enclosing(r2, mm.start())
                if nd2 is not None and nd2 is not own and not _is_registration(nd2) and nd2 not in out:
                    out.append(nd2)
        return field, out

    for t in sweep["traits"]:
        sites = [_classify_site(ci, rel, off, where, flow_of) for (rel, off), where in zip(t["offs"], t["reads"])]
        t["sites"] = sites
        t["v4_stated"] = bool(t["stated_by"])
        adm = [s for s in sites if s["klass"] == CLASS_ADMISSION]
        if adm:
            best = min(adm, key=lambda s: s["hops"])  # the shortest path; the first site wins a tie
            t["klass"] = CLASS_ADMISSION
            t["klass_path"] = best["path"]
            t["klass_why"] = "%d of %d read sites reachable from admission" % (len(adm), len(sites))
            t["adm_site"] = best["where"]
            if not t["stated_by"]:
                t["fact"] = _trait_fact_name(t["name"])
                t["stated_by"] = [t["fact"]]
        elif any(s["klass"] == CLASS_GATE for s in sites) and all(s["klass"] in (CLASS_GATE, CLASS_EMISSION_ONLY) for s in sites):
            gs = [s for s in sites if s["klass"] == CLASS_GATE]
            t["klass"] = CLASS_GATE
            t["klass_path"] = gs[0]["path"]
            t["klass_why"] = "%d of %d read sites are read only by the catalog gate (neither admission nor emission)" % (len(gs), len(sites))
            t["adm_site"] = gs[0]["where"]
            if not t["stated_by"]:
                t["fact"] = _trait_fact_name(t["name"])
                t["stated_by"] = [t["fact"]]
        elif sites and all(s["klass"] == CLASS_EMISSION_ONLY for s in sites):
            t["klass"] = CLASS_EMISSION_ONLY
            t["klass_path"] = sites[0]["path"]
            t["klass_why"] = "all %d read sites are emission-side" % len(sites)
            t["adm_site"] = None
        else:
            t["klass"] = UNDECIDABLE
            t["klass_path"] = ""
            t["klass_why"] = "; ".join(s["why"] for s in sites if s["klass"] == UNDECIDABLE) or "no read site"
            t["adm_site"] = None


# A TRAIT_ fact cell of a lane type whose own admission never reaches the trait's read: every admission path enters the
# read through a member call from shared kernelspec code into a method of ANOTHER lane type (`lane.loadTensor(` reaching
# SpirvSimtLane::loadTensor while the row is SpirvMetadataLane, which defines no loadTensor).  The trait does not take part
# in this lane's admission, so a twin comparison has nothing to compare (never a drift).
NOT_READ_ON_LANE = "NOT_READ_ON_LANE"


def _own_struct_names(reader, inst, depth=0):
    """The struct names whose methods are the lane type `inst`'s own: the struct and, transitively, its bases."""
    names = {inst.name}
    if depth > 30:
        return names
    for ref, _public, _text, _at in reader.res.bases(inst):
        base = getattr(ref, "inst", None) if getattr(ref, "kind", None) == "class" else None
        if base is not None:
            names |= _own_struct_names(reader, base, depth + 1)
    return names


def _lane_reaches_trait(reader, t, inst):
    """(reached?, detail) for an ADMISSION trait on the lane type `inst`: whether an admission function reaches one of the
    trait's ADMISSION read sites when a member call from shared kernelspec code into a Lane method may only enter the methods
    of `inst` (and its bases).  A site classified through a registry field (`stored in field ...`) is taken as reached: its
    consumers are not lane methods."""
    cache = getattr(reader, "_lane_reach_cache", None)
    if cache is None:
        cache = reader._lane_reach_cache = {}
    key = (t["name"], inst.key())
    if key in cache:
        return cache[key]
    ci = _call_index(reader)
    own = _own_struct_names(reader, inst)

    def stop_adm(c):
        return _is_emission_root(c) or _is_registration(c)

    tried = []
    result = None
    for (rel, off), site in zip(t["offs"], t.get("sites", [])):
        if site["klass"] != CLASS_ADMISSION:
            continue
        if site["path"].startswith("stored in field"):
            result = (True, "read through a registry field (%s)" % site["where"])
            break
        nd = ci.enclosing(rel, off)
        if nd is None:
            result = (True, "read at %s outside the call graph" % site["where"])
            break
        path, _ex = _caller_walk(ci, nd, _is_admission_root, stop_adm, hook_ok=lambda callee: callee.owner in own)
        if path:
            result = (True, _path_text(path))
            break
        tried.append(site["where"])
    if result is None:
        result = (False, "admission on %s reaches none of the ADMISSION reads of %s (%s): every admission path enters them "
                         "through a member call into another lane type's method (own structs: %s)" % (
                             inst.key(), t["name"], ", ".join(tried) or "none", ", ".join(sorted(own))))
    cache[key] = result
    return result


def _unstated_traits(sweep):
    """Admission-side traits no fact states: EMISSION_ONLY traits are not read by admission and need no fact."""
    return [t for t in sweep["traits"] if not t["stated_by"] and t.get("klass") != CLASS_EMISSION_ONLY]


def _emission_only_traits(sweep):
    return [t for t in sweep["traits"] if t.get("klass") == CLASS_EMISSION_ONLY]


def _gate_traits(sweep):
    return [t for t in sweep["traits"] if t.get("klass") == CLASS_GATE]


def _gate_lines(sweep):
    return ["GATE_TRAIT %s %s" % (t["name"], t["adm_site"]) for t in _gate_traits(sweep)]


def _trait_facts_of(sweep):
    """The traits a TRAIT_ fact states, in sweep order."""
    return [t for t in sweep["traits"] if t.get("fact")]


def _unstated_lines(sweep):
    un = _unstated_traits(sweep)
    lines = ["UNSTATED_TRAIT %s %s" % (t["name"], t["reads"][0]) for t in un]
    lines.append("UNSTATED_TRAIT_TOTAL %d" % len(un))
    return lines


def _emission_only_lines(sweep):
    return ["EMISSION_ONLY_TRAIT %s %s" % (t["name"], t["reads"][0]) for t in _emission_only_traits(sweep)]


def vocab_trait_names(rows):
    """The TRAIT_ fact names present on the rows, in first-seen order."""
    names = []
    for r in rows:
        for k in r.get("trait_facts", {}):
            if k not in names:
                names.append(k)
    return names


_TRAIT_LETTER = {HOLDS: "H", ABSENT: "-", PER_DEVICE: "D", CONDITIONAL: "?", UNDECIDABLE: "u", PER_CALL: "C", PER_ARTIFACT: "A",
                 NOT_READ_ON_LANE: "n"}


def _trait_cell_text(cell):
    v = cell[0]
    if v in _TRAIT_LETTER:
        return _TRAIT_LETTER[v]
    return ("`%s`" % v).replace("|", "\\|")


def _sfinae_row_cell(reader, inst, trait):
    """Name-level presence of the members a trait's detection requires of the row's lane type (signatures are not
    checked): HOLDS when every member is found, ABSENT when one is not, UNDECIDABLE when a lookup is blocked."""
    if inst is None:
        return (UNDECIDABLE, "the row has no lane struct", "")
    missing = []
    for kind, name in trait["members"]:
        look = reader.res.lookup(inst, kind, name)
        if look.status == "blocked":
            return (UNDECIDABLE, "lookup of %s '%s' in %s is blocked: %s" % (kind, name, inst.name, look.why), look.where)
        if look.status == "absent":
            missing.append("%s %s" % (kind, name))
    names = ", ".join("%s %s" % x for x in trait["members"]) or "(none read)"
    if missing:
        return (ABSENT, "%s needs {%s}; missing in %s: %s (name-level, signatures not checked)" % (
            trait["name"], names, inst.key(), ", ".join(missing)), inst.decl.where)
    return (HOLDS, "%s needs {%s}; all found in %s (name-level, signatures not checked)" % (
        trait["name"], names, inst.key()), inst.decl.where)


def _v4_row_cells(reader, table, traits_name, pref, fold_override, inst):
    """(fact cells, trait cells) of one row: OFFSET_EXPANDED, the two LaneTableTraits flags, and the cells of every
    admission-read trait no fact states (compared by the twin drift)."""
    cells = {LF_OFFSET_EXPANDED: _f_offset(table), LF_BELOW_EXPANDED: _f_below(table)}
    for fact, field in _FACT_TRAIT_FIELD.items():
        cells[fact] = _trait_value_cell(field, reader.traits_member(field, traits_name, pref, fold_override))
    list_states = {}
    for fact, (field, member) in _FACT_TRAIT_LIST_MEMBER.items():
        if field not in list_states:
            list_states[field] = reader.traits_member(field, traits_name, pref, fold_override)
        cells[fact] = _trait_list_member_cell(field, member, list_states[field])
    tcells = {}
    tfacts = {}
    for t in _admission_sweep(reader)["traits"]:
        if t.get("fact"):
            cell = _trait_fact_cell(reader, t, table, traits_name, pref, fold_override, inst)
            if t.get("klass") == CLASS_ADMISSION and inst is not None:
                reached, detail = _lane_reaches_trait(reader, t, inst)
                if not reached:
                    cell = (NOT_READ_ON_LANE, "%s (the lane's value would be %s: %s)" % (detail, cell[0], cell[1]), cell[2])
            tfacts[t["fact"]] = cell
        elif not t["stated_by"] and t.get("klass") != CLASS_EMISSION_ONLY:
            tcells[t["name"]] = _trait_fact_cell(reader, t, table, traits_name, pref, fold_override, inst, runtime=False)
    return cells, tcells, tfacts


def _reshape_legal_cell(table, name):
    """wholeSpaceReshapeLegal = tensorTable.legality(TensorOp::RESHAPE).empty() (KernelLane::derivedTraits), read from the
    lane's RESHAPE token cell: a supply is decided per dispatch (CONDITIONAL), a reject / unassigned token is false, a
    registration under a run-time condition or with a device requirement depends on the device, an emit / expand with
    neither is true (only READ / OFFSET / BELOW expand structurally, so the legality of the primitives reached is not
    involved for RESHAPE)."""
    how = "tensorTable.legality(TensorOp::RESHAPE).empty() (KernelLane::derivedTraits)"
    c = table.get("RESHAPE") if table else None
    if c is None:
        return (UNDECIDABLE, "%s: no RESHAPE cell in the lane's tensor table" % name, "")
    v = c["verdict"]
    where = c.get("line") or ""
    if v in (REJECTED, UNASSIGNED):
        return (ABSENT, "%s = false: %s; the RESHAPE token is %s (%s)" % (name, how, v, c.get("via", "")), where)
    if v == SUPPLIED:
        return (CONDITIONAL, "%s: %s; the RESHAPE token is a SUPPLY, so legality answers supplyReason(RESHAPE), decided at "
                             "admission, not evaluated by the reader" % (name, how), where)
    if c.get("verb") not in ("emit", "expand"):
        return (UNDECIDABLE, "%s: %s; the RESHAPE cell is %s (%s), not an emit / expand registration" % (
            name, how, v, c.get("via", "")), where)
    if c.get("conditional"):
        return (CONDITIONAL, "%s: %s; the RESHAPE registration is under a run-time condition (%s)" % (
            name, how, " && ".join(c.get("conds") or []) or "?"), where)
    if c.get("requires"):
        return (PER_DEVICE, "%s: %s; the RESHAPE token requires %s, which admissionDeviceLacks decides for the admission "
                            "device" % (name, how, ", ".join(c["requires"])), where)
    return (HOLDS, "%s = true: %s; the RESHAPE token is %s with no device requirement (%s)" % (name, how, c["verb"], c.get("via", "")),
            where)


def _trait_fact_cell(reader, t, table, traits_name, pref, fold_override, inst, runtime=True):
    """The cell one lane row gives a trait: an SFINAE trait is name-level presence of the members its detection needs, a
    derived LaneTableTraits member (wholeSpaceReshapeLegal) comes from the lane's tensor table, every other member is read
    from the lane's registration (bool -> HOLDS / ABSENT, other literal -> '=<value>', computed at run time -> PER_DEVICE
    naming the expression)."""
    if t["kind"] == "sfinae":
        return _sfinae_row_cell(reader, inst, t)
    if t["name"] in _DERIVED_FIELD_SOURCE:
        if runtime:
            return _reshape_legal_cell(table, t["name"])
        op, how = _DERIVED_FIELD_SOURCE[t["name"]]
        c = table.get(op) if table else None
        return ((UNDECIDABLE, "no %s cell in the lane's tensor table" % op, "") if c is None else
                ("=%s" % c["verdict"], "%s: derived from the lane's %s token cell %s (%s); the legality walk is not "
                                       "evaluated" % (t["name"], op, c["verdict"], how), c["line"] or ""))
    return _trait_value_cell(t["name"], reader.traits_member(t["name"], traits_name, pref, fold_override, runtime=runtime))


# ---- POLICY_DRIFT: LaneTableTraits::dataDependentExtents versus planningPolicy().supportsDataDependentExtents --------
_POLICY_FIELD = "supportsDataDependentExtents"


def _class_of(q, kind, scope):
    if q:
        return q.split("::")[-1]
    return scope if kind == "class" else None


def read_policy_cells(reader, consts):
    """One record per GraphBackend subclass that names a lane engine (its kernelLaneEngine() definition): {engine, cls,
    value ('true' | 'false' | 'conditional' | 'undecidable'), detail, where}.  The value is the backend's
    planningPolicy() answer for supportsDataDependentExtents: a literal assignment outside any condition, a conditional
    one, or the GraphBackendPlanningPolicy default (read from GraphBackend.h) when planningPolicy is not overridden."""
    engines = {}
    for src, off, q, kind, scope, (bo, be), p, close in reader.idx.functions("kernelLaneEngine", r"(?:const\s+)?char\s*\*"):
        cls = _class_of(q, kind, scope)
        rm = re.search(r"\breturn\s+([^;]+);", src.code[bo:be])
        eng = resolve_engine_arg(collapse(rm.group(1)), consts) if rm else None
        if rm and eng is None:
            # `return registered ? kernelspec::kEnginePtx : nullptr;`: the one engine constant the expression names
            named = set(consts[c] for c in re.findall(r"\b(kEngine\w+)\b", rm.group(1)) if c in consts)
            if len(named) == 1:
                eng = named.pop()
        if cls and eng:
            engines.setdefault(cls, (eng, src.where(off)))
    hdr = reader.idx.source("GraphBackend.h")
    dm = re.search(r"\bbool\s+" + _POLICY_FIELD + r"\s*=\s*(true|false)\s*;", hdr.code)
    default = (dm.group(1), hdr.where(dm.start())) if dm else None
    recs = []
    for cls, (eng, ewhere) in sorted(engines.items()):
        defs = [d for d in reader.idx.functions("planningPolicy", r"(?:const\s+)?(?:\w+::)*GraphBackendPlanningPolicy")
                if _class_of(d[2], d[3], d[4]) == cls]
        if default is None:
            recs.append({"engine": eng, "cls": cls, "value": "undecidable", "where": hdr.where(0),
                         "detail": "the default of GraphBackendPlanningPolicy::%s is not read from GraphBackend.h" % _POLICY_FIELD})
            continue
        if not defs:
            recs.append({"engine": eng, "cls": cls, "value": default[0], "where": default[1],
                         "detail": "%s does not override planningPolicy(): the GraphBackendPlanningPolicy default (%s)" % (
                             cls, default[1])})
            continue
        if len(defs) != 1:
            recs.append({"engine": eng, "cls": cls, "value": "undecidable", "where": defs[0][0].where(defs[0][1]),
                         "detail": "%s defines planningPolicy() %d times" % (cls, len(defs))})
            continue
        src, off, _q, _k, _s, (bo, be), _p, _c = defs[0]
        value, where, detail = default[0], default[1], "default (%s)" % default[1]
        for m in re.finditer(r"\b\w+\s*(?:\.|->)\s*" + _POLICY_FIELD + r"\s*=(?!=)\s*([^;]+);", src.code[bo:be]):
            at = bo + m.start()
            rhs = collapse(m.group(1))
            ctx = _flow_context(src, (bo + 1, be - 1), at)
            if ctx["dead"]:
                continue
            if rhs not in ("true", "false"):
                value, where, detail = "undecidable", src.where(at), "assigned `%s`, not a bool literal" % rhs
            elif ctx["flow"] or ctx["guard"]:
                value, where = "conditional", src.where(at)
                detail = "`= %s` only under %s" % (rhs, "; ".join(ctx["flow"] + ctx["guard_sites"]))
            else:
                value, where, detail = rhs, src.where(at), "`= %s` unconditionally in planningPolicy()" % rhs
        recs.append({"engine": eng, "cls": cls, "value": value, "where": where, "detail": detail})
    return recs


def _adm_value(rows, engine):
    """(laneType label, 'true' | 'false' | 'undecidable' | None, where) of LANE_DATA_DEPENDENT_EXTENTS on the engine's
    admission (PLANNER-registered) lane types; None when the engine registers no admission lane type."""
    adm = [r for r in rows if r["engine"] == engine and any(g["registry"] == PLANNER for g in r.get("registries", []))]
    if not adm:
        return None, None, ""
    labels = [r["lane"] for r in adm]
    cell = _combine_cells([r["facts"][LF_DATA_DEP] for r in adm], labels)
    v = {HOLDS: "true", ABSENT: "false"}.get(cell[0], "undecidable")
    return ("+".join(sorted(set(labels))), v, cell[2] or "-")


def _policy_drift(rows, policy):
    """[(engine, lane label, traits value, policy record)] for every backend whose planningPolicy answer differs from the
    admission lane type's LaneTableTraits::dataDependentExtents, plus engines whose traits say true and that have no backend
    class.  An undecidable or conditional answer on either side is a difference."""
    out = []
    engines = []
    for r in rows:
        if r["engine"] not in engines:
            engines.append(r["engine"])
    seen = set()
    for rec in policy:
        seen.add(rec["engine"])
        label, tv, tw = _adm_value(rows, rec["engine"])
        if tv is None:
            tv, label, tw = "unregistered", "-", "-"
        if tv != rec["value"] and not (tv == "unregistered" and rec["value"] == "false"):
            out.append({"engine": rec["engine"], "lane": label, "traits": tv, "policy": rec["value"], "traits_where": tw,
                        "policy_where": rec["where"], "cls": rec["cls"], "detail": rec["detail"]})
    for e in engines:
        if e in seen:
            continue
        label, tv, tw = _adm_value(rows, e)
        if tv not in (None, "false"):
            out.append({"engine": e, "lane": label, "traits": tv, "policy": "no_backend", "traits_where": tw,
                        "policy_where": "-", "cls": None, "detail": "no GraphBackend subclass names engine %s" % e})
    return out


def _policy_lines(drifts):
    lines = ["POLICY_DRIFT %s %s traits=%s policy=%s %s %s" % (
        d["engine"], d["lane"].replace(" ", ""), d["traits"], d["policy"], d["traits_where"], d["policy_where"])
        for d in drifts]
    lines.append("POLICY_DRIFT_TOTAL %d" % len(drifts))
    return lines


# ---- INVARIANT_DRIFT: implications between the facts of one lane ------------------------------------------------------
# (name, antecedent fact, consequent fact, why).  A lane whose antecedent HOLDS (or is PER_ARTIFACT, i.e. may hold) while the
# consequent is ABSENT violates the invariant.  Add rows to extend.
INVARIANTS = (
    ("HOST_CHUNKS=>CHUNKED_FOLD", LF_FOLD_HOST, LF_CHUNKED,
     "a lane whose fold order is host chunks must be able to fold chunks (LaneChunkedFold<Lane>)"),
)


def _invariant_drift(rows):
    """[{engine, lane, role, name, antecedent cell, consequent cell}] for every row that violates an INVARIANTS row; rows
    whose antecedent or consequent is UNDECIDABLE are counted in 'unchecked' (second value)."""
    out = []
    unchecked = []
    for r in rows:
        if r["role"] == "registered-only" or r["lane"].startswith("<"):
            continue
        for name, a, c, why in INVARIANTS:
            ac, cc = r["facts"][a], r["facts"][c]
            if ac[0] == UNDECIDABLE or cc[0] == UNDECIDABLE:
                if ac[0] in (HOLDS, PER_ARTIFACT, UNDECIDABLE):
                    unchecked.append((r["engine"], r["lane"], name))
                continue
            if ac[0] in (HOLDS, PER_ARTIFACT) and cc[0] == ABSENT:
                out.append({"engine": r["engine"], "lane": r["lane"], "role": r["role"], "name": name, "why": why,
                            "antecedent": ac, "consequent": cc})
    return out, unchecked


def _invariant_lines(drifts):
    lines = ["INVARIANT_DRIFT %s %s %s %s=%s [%s] %s=%s [%s]: %s" % (
        d["engine"], d["lane"].replace(" ", ""), d["name"], d["name"].split("=>")[0], d["antecedent"][0],
        d["antecedent"][2] or "-", d["name"].split("=>")[1], d["consequent"][0], d["consequent"][2] or "-", d["why"])
        for d in drifts]
    lines.append("INVARIANT_DRIFT_TOTAL %d" % len(drifts))
    return lines


def read_declaration_checks(repo, rows, twin_notes=None):
    """All five declaration checks on the rows already read (v6: the MAPPED_CALL self-check is the fifth): {twin, policy,
    policy_cells, invariant, unchecked, sweep, mapped, gate,
    totals}.  `totals` has TWIN_DRIFT / POLICY_DRIFT / INVARIANT_DRIFT / UNSTATED_TRAIT."""
    repo = os.path.abspath(repo)
    reader = _LaneReader(repo)
    consts = read_facts(repo).engine_consts
    twin = _twin_drift(rows, twin_notes)
    pcells = read_policy_cells(reader, consts)
    pdrift = _policy_drift(rows, pcells)
    idrift, unchecked = _invariant_drift(rows)
    sweep = _admission_sweep(reader)
    un = _unstated_traits(sweep)
    mc = read_mapped_calls(repo, rows, reader)
    return {"twin": twin, "policy": pdrift, "policy_cells": pcells, "invariant": idrift, "unchecked": unchecked,
            "sweep": sweep, "emission_only": _emission_only_traits(sweep), "gate": _gate_traits(sweep), "mapped": mc,
            "totals": {"TWIN_DRIFT": len(twin), "POLICY_DRIFT": len(pdrift), "INVARIANT_DRIFT": len(idrift),
                       "UNSTATED_TRAIT": len(un), "MAPPED_CALL_DRIFT": len(mc["problems"])}}


# ---- the fact vocabulary ---------------------------------------------------------------------------------------
# scope TYPE (a constant of the lane type) | PER_CALL (decided per dispatch) | DEVICE (a fact of the admission device).
# A ProgramCondition enumerator takes scope and group from programLaneConditionScopeName / programLaneConditionGroupName
# (kernelspec/impl/ProgramPrimitives.cpp), evaluated from their text; any other fact is defined by this reader.
_PC_CASE = re.compile(r"case\s+(?:\w+::)*ProgramCondition::(\w+)\s*:|default\s*:|\breturn\b")


def _pc_function(cpp, fname):
    m = re.search(r"\b" + fname + r"\s*\(\s*(?:\w+::)*\w+\s+(\w+)\s*\)\s*\{", cpp.code)
    if not m:
        raise _Undecidable("function %s not found in %s" % (fname, cpp.rel))
    end = skip_balanced(cpp.code, m.end() - 1)
    base = m.end()
    body = cpp.code[base:end - 1]
    where = cpp.where(m.start())
    guards = []
    cases = {}
    default = None
    trailing = None
    i = 0
    n = len(body)
    while i < n:
        i = skip_ws(body, i, n)
        if i >= n:
            break
        gm = re.compile(r"if\s*\(").match(body, i)
        if gm:
            cend = skip_balanced(body, gm.end() - 1)
            cond = collapse(body[gm.end():cend - 1])
            rm = re.compile(r"\s*return\s+(.*?);", re.S).match(body, cend)
            if not rm:
                raise _Undecidable("%s: an `if` that is not `if (...) return X;`" % fname, where)
            guards.append((cond, collapse(rm.group(1)), cpp.where(base + i)))
            i = rm.end()
            continue
        sm = re.compile(r"switch\s*\(\s*\w+\s*\)\s*\{").match(body, i)
        if sm:
            send = skip_balanced(body, sm.end() - 1)
            sbody = body[sm.end():send - 1]
            labels = []
            pos = 0
            while True:
                t = _PC_CASE.search(sbody, pos)
                if not t:
                    break
                if t.group(1):
                    labels.append((t.group(1), cpp.where(base + sm.end() + t.start())))
                    pos = t.end()
                elif t.group(0).startswith("default"):
                    labels.append(("default", cpp.where(base + sm.end() + t.start())))
                    pos = t.end()
                else:
                    semi = find_statement_end(sbody, t.end(), len(sbody))
                    expr = collapse(sbody[t.end():semi - 1])
                    for lab, ln in labels:
                        if lab == "default":
                            default = (expr, ln)
                        else:
                            cases[lab] = (expr, ln)
                    labels = []
                    pos = semi
            i = send
            continue
        rm = re.compile(r"return\s+(.*?);", re.S).match(body, i)
        if rm:
            trailing = (collapse(rm.group(1)), cpp.where(base + i))
            i = rm.end()
            continue
        raise _Undecidable("%s: statement '%s' is not an if-return, a switch or a return" % (fname, collapse(body[i:i + 50])), where)
    return {"where": where, "guards": guards, "cases": cases, "default": default, "trailing": trailing}


def _pc_value(fn, name, source_of):
    """The returned expression text and its file:line for enumerator `name`."""
    for cond, expr, ln in fn["guards"]:
        gm = re.fullmatch(r"programConditionSource\s*\(\s*\w+\s*\)\s*(!=|==)\s*(?:\w+::)*ProgramConditionSource::(\w+)", cond)
        if not gm:
            raise _Undecidable("guard `%s` is not a comparison of programConditionSource(...)" % cond, ln)
        src_val = source_of(name)
        hit = (src_val != gm.group(2)) if gm.group(1) == "!=" else (src_val == gm.group(2))
        if hit:
            return expr, ln
    if name in fn["cases"]:
        return fn["cases"][name]
    if fn["default"] is not None:
        return fn["default"]
    if fn["trailing"] is not None:
        return fn["trailing"]
    raise _Undecidable("the function does not cover %s" % name, fn["where"])


def _pc_string(expr, where):
    m = re.fullmatch(r'"([^"]*)"', expr)
    if not m:
        raise _Undecidable("returned expression '%s' is not a string literal" % expr, where)
    return m.group(1)


def read_lane_vocabulary(repo, rows=None):
    """{fact name: {"scope", "group", "source", "enumerator"}} for LANE_FACT_NAMES, in fact order, then (v5) one entry per
    TRAIT_ fact; "enumerators" is the ProgramCondition enumerator count read from ProgramPrimitives.h.  A TRAIT_ fact is
    scope TYPE (a constant of the lane type) unless some row's cell for it is PER_DEVICE (rows given), then DEVICE."""
    out, n_enum = _read_lane_vocabulary_v4(repo)
    sweep = _sweep_for_repo(repo)
    for t in _trait_facts_of(sweep):
        name = t["fact"]
        device = bool(rows) and any(r.get("trait_facts", {}).get(name, ("",))[0] == PER_DEVICE for r in rows)
        out[name] = {"scope": "DEVICE" if device else "TYPE", "group": "-", "enumerator": False,
                     "status": "TRAIT_READER_DEFINED", "kind": t["kind"], "trait": t["name"],
                     "admission_read": t["adm_site"], "class": t["klass"],
                     "source": "TRAIT fact: %s `%s` (declared %s), read by %s at %s [%s]; reader-defined, not a "
                               "ProgramCondition enumerator" % ("LaneTableTraits member" if t["kind"] == "field" else
                                                                "SFINAE lane trait", t["name"], t["spec"],
                                                                "the catalog gate" if t["klass"] == CLASS_GATE else "admission",
                                                                t["adm_site"], t["klass_path"])}
    return out, n_enum


def _read_lane_vocabulary_v4(repo):
    repo = os.path.abspath(repo)
    cache = _cache(repo)
    out = {}
    enumerators = None
    try:
        h = cache.get("kernelspec/ProgramPrimitives.h")
        cpp = cache.get("kernelspec/impl/ProgramPrimitives.cpp")
        enumerators = read_enum(h, "ProgramCondition")
        fsrc = _pc_function(cpp, "programConditionSource")
        fscope = _pc_function(cpp, "programLaneConditionScopeName")
        fgroup = _pc_function(cpp, "programLaneConditionGroupName")
        err = None
    except (_Undecidable, ValueError, FileNotFoundError, LocatorError) as e:
        err = (getattr(e, "why", None) or str(e), getattr(e, "where", "") or "kernelspec/ProgramPrimitives.h")
        enumerators = enumerators or []

    def source_of(n):
        expr, ln = _pc_value(fsrc, n, source_of)
        return re.findall(r"\w+", expr)[-1]

    for name in LANE_FACT_NAMES:
        if name in (LF_IDIOM_MAX, LF_IDIOM_MIN, LF_IDIOM_MAX_SWAPPED):
            out[name] = {"scope": "TYPE", "group": "-", "enumerator": False, "status": "READER_DEFINED",
                         "source": "reader-defined: a fact of the lane type's expression table, not a ProgramCondition enumerator"}
        elif name == LF_DEVICE_FLUSH:
            out[name] = {"scope": "DEVICE", "group": "-", "enumerator": False, "status": "READER_DEFINED",
                         "source": "reader-defined: a fact of the admission device's FloatEnvironment, not a ProgramCondition "
                                   "enumerator"}
        elif err is not None:
            out[name] = {"scope": UNDECIDABLE, "group": UNDECIDABLE, "enumerator": None, "status": UNDECIDABLE,
                         "source": "%s: %s" % (err[1], err[0])}
        elif name not in enumerators and name in PENDING_ENUMERATOR_FACTS:
            # v4: the tree has no enumerator for it yet; the scope is the reader's (a constant of the lane type's
            # registered LaneTableTraits).  Taken from the tree as soon as ProgramCondition names it.
            field = _fact_trait_field(name)
            first = _first_admission_read(repo, field)
            out[name] = {"scope": "TYPE", "group": "-", "enumerator": False, "status": "PENDING_ENUMERATOR",
                         "source": "PENDING_ENUMERATOR: no %s enumerator in ProgramCondition (%s); the fact is LaneTableTraits::%s "
                                   "of the lane's registration, read by admission at %s" % (name, h.rel, field, first)}
        elif name not in enumerators:
            out[name] = {"scope": UNDECIDABLE, "group": UNDECIDABLE, "enumerator": False, "status": UNDECIDABLE,
                         "source": "not a ProgramCondition enumerator in %s, so programLaneConditionScopeName / "
                                   "programLaneConditionGroupName do not cover it" % h.rel}
        else:
            try:
                sexpr, sln = _pc_value(fscope, name, source_of)
                gexpr, gln = _pc_value(fgroup, name, source_of)
                out[name] = {"scope": _pc_string(sexpr, sln), "group": _pc_string(gexpr, gln), "enumerator": True,
                             "status": "ENUMERATOR", "source": "%s (scope), %s (group)" % (sln, gln)}
            except _Undecidable as u:
                out[name] = {"scope": UNDECIDABLE, "group": UNDECIDABLE, "enumerator": True, "status": UNDECIDABLE,
                             "source": "%s: %s" % (u.where or fscope["where"], u.why)}
    return out, (len(enumerators) if enumerators is not None else None)


_FIRST_READ_CACHE = {}


def _sweep_for_repo(repo):
    key = os.path.abspath(repo)
    if key not in _FIRST_READ_CACHE:
        _FIRST_READ_CACHE[key] = _admission_sweep(_LaneReader(key))
    return _FIRST_READ_CACHE[key]


def _first_admission_read(repo, field):
    """file:line of the first admission read of LaneTableTraits::`field` (the admission-read sweep), or 'no admission read
    found'."""
    for t in _sweep_for_repo(repo)["traits"]:
        if t["name"] == field and t["kind"] == "field":
            return t["reads"][0]
    return "no admission read found"


# ---- SHAPE-gated token requirements of the program-primitive table (h-join-tooling T8) -------------------------------
# The row-facts file states the tokens of ONE canonical dispatch per row and dtype: a ROWFACT line lists the ROW / DTYPE / SHAPE
# conditions that dispatch holds and a ROWTOKENS line names LANE conditions only.  A table entry whose `allOf` names a SHAPE
# condition (an extent the dispatch fixes: REDUCE_EXTENT_PADDED, REDUCE_EXTENT_NOT_POWER_OF_TWO,
# PRESENTED_FOLD_EXTENT_NOT_POWER_OF_TWO, ...) adds its tokens to a dispatch whose shape holds that condition only, so a canonical
# dispatch whose extent is a power of two never lists PAD, and a whole-space lane that expands REDUCE and rejects PAD looks complete
# for every reduce, norm, loss, matmul and presented-fold row ("the facts file lacks these conditions": ks-audit-cuda-lanes.md T8).
# The gates are read from the table itself (kernelspec/impl/ProgramPrimitives.cpp buildProgramPrimitiveTable), never listed here.
PP_H_REL = "kernelspec/ProgramPrimitives.h"
PP_CPP_REL = "kernelspec/impl/ProgramPrimitives.cpp"
_PP_TABLE_FUNC = r"std::vector<ProgramPrimitiveEntry>\s+buildProgramPrimitiveTable\s*\(\s*\)"
_PP_PRESENTATIONS = {"W": "WHOLE", "P": "POSITION"}
_SHAPE_GATES_CACHE = {}


def _brace_fields(text):
    """The top-level comma-separated fields of the brace group `text`; None when `text` is not exactly one `{...}`."""
    text = text.strip()
    if not text.startswith("{") or skip_balanced(text, 0) != len(text):
        return None
    return split_args(text, 1, len(text) - 1)


def read_shape_gates(repo):
    """The SHAPE-gated token entries of the program-primitive table.

    {"file": rel, "blocks": n, "shape": [SHAPE condition names, enum order], "gates": [gate, ...]}.  One gate per `when` entry of a
    (kind, presentation) block whose `allOf` names a SHAPE-sourced ProgramCondition (programConditionSource) and whose token list is
    not empty:
      kind, presentation   the block: a RowProgramKind name, WHOLE | POSITION
      shape, row, lane     the SHAPE / ROW+DTYPE / LANE conditions of `allOf`, in the entry's order
      tokens               the TensorOps the entry adds
      companions           one list per distinct ROW+DTYPE condition set of the entries of the same block that hold no SHAPE
                           condition, add tokens and name every LANE condition of this gate (an entry with no ROW+DTYPE condition
                           gives the empty list: it applies to every dispatch of the block).  programConditionsOf sets a SHAPE condition
                           only inside the branch that also sets the ROW condition of such an entry (the fold output of a REDUCE
                           or MAP, the passes of a LOSS or MATMUL), so a dispatch can hold the gate only when it holds every
                           ROW+DTYPE condition of one companion
      where                file:line of the entry
    A moved or reshaped table, condition enum or programConditionSource is a LocatorError (never an empty list)."""
    key = os.path.abspath(repo)
    if key in _SHAPE_GATES_CACHE:
        return _SHAPE_GATES_CACHE[key]
    cache = _cache(repo)
    h = cache.get(PP_H_REL)
    cpp = cache.get(PP_CPP_REL)
    try:
        enumerators = read_enum(h, "ProgramCondition")
        fsrc = _pc_function(cpp, "programConditionSource")

        def source_of(name):
            expr, _ln = _pc_value(fsrc, name, source_of)
            return re.findall(r"\w+", expr)[-1]

        source = dict((n, source_of(n)) for n in enumerators)
    except (ValueError, _Undecidable) as e:
        raise LocatorError("%s: %s" % (cpp.rel, getattr(e, "why", None) or e))
    for name, src in source.items():
        if src not in ("ROW", "DTYPE", "SHAPE", "LANE"):
            raise LocatorError("%s: programConditionSource(%s) answers %s, which is not a ProgramConditionSource" % (
                cpp.rel, name, src))
    # the PP_ macros expand to entries this reader does not walk: none may name a SHAPE condition
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(PP_\w+)((?:[^\n]*\\\r?\n)*[^\n]*)", cpp.raw, re.M):
        shaped = [c for c in re.findall(r"\bC::(\w+)", m.group(2)) if source.get(c) == "SHAPE"]
        if shaped:
            raise LocatorError("%s: macro %s names the SHAPE condition %s, and the reader does not expand table macros" % (
                cpp.rel, m.group(1), ", ".join(shaped)))
    body, base = read_function_body(cpp, _PP_TABLE_FUNC)
    tm = re.search(r"\btable\s*=\s*\{", body)
    if not tm:
        raise LocatorError("%s: buildProgramPrimitiveTable no longer initialises `table = {...}`" % cpp.rel)
    gates = []
    blocks = 0
    pos = tm.end()
    for el in split_args(body, tm.end(), skip_balanced(body, tm.end() - 1) - 1):
        if not el:
            continue      # the trailing comma of the initializer list
        at = body.find(el, pos)
        pos = at + len(el)
        if re.match(r"PP_\w+\s*\(", el):
            continue
        where = cpp.where(base + at)
        fields = _brace_fields(el)
        km = re.fullmatch(r"K::(\w+)", fields[0]) if fields else None
        if fields is None or len(fields) < 10 or km is None or fields[1] not in _PP_PRESENTATIONS:
            raise LocatorError("%s: a table element is neither a {K::kind, W|P, ...} block of at least ten fields nor a PP_ "
                               "macro: %s" % (where, collapse(el)[:90]))
        whens = _brace_fields(fields[8])
        if whens is None:
            raise LocatorError("%s: the `when` list of block %s is not a brace group" % (where, km.group(1)))
        blocks += 1
        entries = []
        wpos = el.find(fields[8])
        for entry in whens:
            parts = _brace_fields(entry)
            eat = el.find(entry, wpos)
            wpos = eat + len(entry)
            if parts is None or len(parts) < 2:
                raise LocatorError("%s: a `when` entry of block %s is not {{conditions}, {tokens}, ...}: %s" % (
                    cpp.where(base + at + eat), km.group(1), collapse(entry)[:90]))
            names = re.findall(r"\bC::(\w+)", parts[0])
            unknown = [n for n in names if n not in source]
            if unknown:
                raise LocatorError("%s: a `when` entry of block %s names %s, which ProgramCondition does not declare" % (
                    cpp.where(base + at + eat), km.group(1), ", ".join(unknown)))
            entries.append({"shape": [c for c in names if source[c] == "SHAPE"], "lane": [c for c in names if source[c] == "LANE"],
                            "row": [c for c in names if source[c] in ("ROW", "DTYPE")],
                            "tokens": re.findall(r"\bT::(\w+)", parts[1]), "where": cpp.where(base + at + eat)})
        for e in entries:
            if not e["shape"] or not e["tokens"]:
                continue
            companions = []
            for c in entries:
                if c["shape"] or not c["tokens"] or not set(e["lane"]) <= set(c["lane"]):
                    continue
                if c["row"] not in companions:        # two entries that differ in LANE conditions only name one companion
                    companions.append(list(c["row"]))
            gates.append({"kind": km.group(1), "presentation": _PP_PRESENTATIONS[fields[1]], "shape": list(e["shape"]),
                          "row": list(e["row"]), "lane": list(e["lane"]), "tokens": list(e["tokens"]),
                          "companions": companions, "where": e["where"]})
    if not blocks:
        raise LocatorError("%s: buildProgramPrimitiveTable holds no (kind, presentation) block" % cpp.rel)
    out = {"file": cpp.rel, "blocks": blocks, "shape": [n for n in enumerators if source[n] == "SHAPE"], "gates": gates}
    _SHAPE_GATES_CACHE[key] = out
    return out


# ---- the dtype vocabulary of the census (h-join-tooling: BOOL / FP8 keys) -----------------------------------------------
# The census names a dtype cell with a short code.  kernelDTypeBitNames() lists one per KDT_* mask bit (the lane sweep, COVERAGE and
# COVERAGE_EXPECTED lines); nativeCoverageDtypes() (KernelLaneCoverage.cpp) widens that with every mask bit that binds a DataType and
# the storage types a native descriptor admits that have no mask bit (FP8 E4M3 / E5M2, UTF8 / UTF16 / UTF32).  A DataType that is no
# mask bit is spelled `DTYPE_<ordinal>` by dtypeLabel() (KernelPrimitiveConformance.cpp), the ordinal being the DataType enumerator's
# value (array/DataType.h).  The join keys a row's per-dtype verdicts by these codes, so it must know exactly the codes the census can
# print; this reader is what the join's dtype table is checked against.
KLC_REL = "dispatch/impl/KernelLaneCoverage.cpp"
# kernelDTypeBitNames() / kernelDTypeBitToDataType() live in their own TU (KernelDTypeBits.h); nativeCoverageDtypes() is the census's.
KDB_REL = "kernelspec/impl/KernelDTypeBits.cpp"
DATATYPE_REPO_REL = "libnd4j/include/array/DataType.h"
_DTYPE_VOCABULARY_CACHE = {}
_DTYPE_BIT_NAMES = r"const\s+std::vector<std::pair<uint32_t,\s*std::string>>\s*&\s*kernelDTypeBitNames\s*\(\s*\)"
_DTYPE_BIT_TO_TYPE = r"DataType\s+kernelDTypeBitToDataType\s*\(\s*uint32_t\s+\w+\s*\)"
_DTYPE_NATIVE = r"const\s+std::vector<std::pair<DataType,\s*std::string>>\s*&\s*nativeCoverageDtypes\s*\(\s*\)"


def _data_type_ordinals(src):
    """{ordinal: DataType enumerator} of `enum DataType { NAME = value, ... }` (array/DataType.h); a value that is not an integer
    literal, a repeated ordinal or a repeated name is a LocatorError."""
    m = re.search(r"\benum\s+DataType\s*\{", src.code)
    if not m:
        raise LocatorError("%s: no `enum DataType {` found" % src.rel)
    body = src.code[m.end():skip_balanced(src.code, m.end() - 1) - 1]
    out = {}
    names = set()
    nxt = 0
    for part in body.split(","):
        text = part.strip()
        if not text:
            continue
        em = re.fullmatch(r"([A-Za-z_]\w*)\s*(?:=\s*(-?\d+))?", text)
        if not em:
            raise LocatorError("%s: DataType enumerator `%s` is not NAME or NAME = <integer>" % (src.rel, collapse(text)[:60]))
        value = int(em.group(2)) if em.group(2) is not None else nxt
        if value in out or em.group(1) in names:
            raise LocatorError("%s: DataType enumerator %s repeats a name or the ordinal %d" % (src.rel, em.group(1), value))
        out[value] = em.group(1)
        names.add(em.group(1))
        nxt = value + 1
    return out


def read_coverage_dtypes(repo):
    """The dtype codes the census can print and the DataType each stands for.

    {"file", "labels": {code: DataType enumerator} (the census's order: the mask bits that bind a DataType, then the native-only
    storage types), "maskBits": [(KDT_ name, code, DataType enumerator | None)] in kernelDTypeBitNames() order, "nativeOnly":
    [code], "unboundBits": [code of a mask bit that binds no DataType], "ordinals": {DataType ordinal: enumerator}}.
    A census whose dtype export is no longer these three functions in this shape, or a DataType enum this reader cannot read, is a
    LocatorError (never a reduced vocabulary)."""
    key = os.path.abspath(repo)
    if key in _DTYPE_VOCABULARY_CACHE:
        return _DTYPE_VOCABULARY_CACHE[key]
    cache = _cache(repo)
    klc = cache.get(KLC_REL)
    kdb = cache.get(KDB_REL)
    ordinals = _data_type_ordinals(_load_repo_file(cache, DATATYPE_REPO_REL))
    # kernelDTypeBitNames(): the named mask bits, then every other bit of the mask as BIT_<n>
    body, _ = read_function_body(kdb, _DTYPE_BIT_NAMES)
    tm = re.search(r"\btable\s*=\s*\{", body)
    if not tm:
        raise LocatorError("%s: kernelDTypeBitNames no longer initialises `table = {...}`" % kdb.rel)
    init = body[tm.end():skip_balanced(body, tm.end() - 1) - 1]
    elements = [e for e in split_args(init, 0, len(init)) if e]
    pairs = re.findall(r"\{\s*static_cast<uint32_t>\(\s*(KDT_\w+)\s*\)\s*,\s*\"(\w+)\"\s*\}", init)
    if not pairs or len(pairs) != len(elements):
        raise LocatorError("%s: kernelDTypeBitNames' table is no longer {static_cast<uint32_t>(KDT_X), \"CODE\"} elements "
                           "(%d elements, %d read)" % (kdb.rel, len(elements), len(pairs)))
    if '"BIT_"' not in body:
        raise LocatorError("%s: kernelDTypeBitNames no longer names the unnamed mask bits BIT_<n>" % kdb.rel)
    if len(set(c for _k, c in pairs)) != len(pairs) or len(set(k for k, _c in pairs)) != len(pairs):
        raise LocatorError("%s: kernelDTypeBitNames repeats a mask bit or a code" % kdb.rel)
    # kernelDTypeBitToDataType(): the DataType of each mask bit; a bit with no case binds none (UNKNOWN)
    fbody, _ = read_function_body(kdb, _DTYPE_BIT_TO_TYPE)
    bound = dict(re.findall(r"\bcase\s+(KDT_\w+)\s*:\s*return\s+(?:\w+::)*DataType::(\w+)\s*;", fbody))
    if not re.search(r"\bdefault\s*:\s*return\s+(?:\w+::)*DataType::UNKNOWN\s*;", fbody):
        raise LocatorError("%s: kernelDTypeBitToDataType no longer answers UNKNOWN for a bit it does not bind" % kdb.rel)
    unknown = sorted(set(bound) - set(k for k, _c in pairs))
    if unknown:
        raise LocatorError("%s: kernelDTypeBitToDataType binds %s, which kernelDTypeBitNames does not name" % (kdb.rel, ", ".join(unknown)))
    # nativeCoverageDtypes(): the bound mask bits, then the explicit storage types
    nbody, _ = read_function_body(klc, _DTYPE_NATIVE)
    loop = re.search(r"for\s*\(\s*const\s+auto\s*&\s*(\w+)\s*:\s*kernelDTypeBitNames\s*\(\s*\)\s*\)", nbody)
    emit = re.search(r"if\s*\(\s*type\s*!=\s*(?:\w+::)*DataType::UNKNOWN\s*\)\s*types\.emplace_back\(\s*type\s*,\s*(\w+)\.second\s*\)", nbody)
    if not loop or not emit or emit.group(1) != loop.group(1) or emit.start() < loop.end():
        raise LocatorError("%s: nativeCoverageDtypes no longer builds its list from the bound bits of kernelDTypeBitNames()" % klc.rel)
    native = [(m.group(1), m.group(2), m.start()) for m in
              re.finditer(r"types\.emplace_back\(\s*(?:\w+::)*DataType::(\w+)\s*,\s*\"(\w+)\"\s*\)", nbody)]
    if any(at < emit.end() for _t, _c, at in native):
        raise LocatorError("%s: nativeCoverageDtypes states a native-only storage type before its mask bits" % klc.rel)
    names = set(ordinals.values())
    labels = {}
    mask_bits = []
    unbound = []
    for kdt, code in pairs:
        dtype = bound.get(kdt)
        mask_bits.append((kdt, code, dtype))
        if dtype is None or dtype == "UNKNOWN":
            unbound.append(code)
            continue
        labels[code] = dtype
    native_only = []
    for dtype, code, _at in native:
        if code in labels or dtype in labels.values():
            raise LocatorError("%s: nativeCoverageDtypes names %s / %s twice" % (klc.rel, code, dtype))
        labels[code] = dtype
        native_only.append(code)
    missing = sorted(d for d in labels.values() if d not in names)
    if missing:
        raise LocatorError("%s: the census names DataType enumerators %s that %s does not declare" % (klc.rel, ", ".join(missing),
                                                                                                 DATATYPE_REPO_REL))
    out = {"file": klc.rel, "bitsFile": kdb.rel, "labels": labels, "maskBits": mask_bits, "nativeOnly": native_only,
           "unboundBits": unbound, "ordinals": ordinals}
    _DTYPE_VOCABULARY_CACHE[key] = out
    return out


# ---- twin drift -------------------------------------------------------------------------------------------------
_LOC_RE = re.compile(r"[\w./+-]+\.(?:h|hpp|cpp|cc|cu|cuh):\d+")


def _cell_drift(a, b, strict=False):
    """Do two cells of one fact differ?  An UNDECIDABLE cell on either side always does; PER_CALL / PER_ARTIFACT /
    CONDITIONAL / PER_DEVICE cells differ when the verdict or the detail differs.  The detail is compared with every
    file:line location replaced by a placeholder (a twin table's own cells sit at their own lines, which the drift line
    reports separately); strict=True compares the raw text.  A NOT_READ_ON_LANE cell on either side is never drift: that
    lane's admission does not read the trait."""
    if a[0] == NOT_READ_ON_LANE or b[0] == NOT_READ_ON_LANE:
        return False
    if a[0] == UNDECIDABLE or b[0] == UNDECIDABLE:
        return True
    if a[0] != b[0]:
        return True
    if a[0] not in (PER_CALL, PER_ARTIFACT, CONDITIONAL, PER_DEVICE):
        return False
    if strict:
        return a[1] != b[1]
    return _LOC_RE.sub("<loc>", a[1]) != _LOC_RE.sub("<loc>", b[1])


def _twin_drift(rows, notes=None):
    """Every fact whose cell differs between the admission lane type (the PLANNER registration) and the engine's emitting
    type, or its checkable type: [{engine, fact, role, admission_lane, admission_verdict, other_lane, other_verdict,
    admission_source, other_source}].  A cell pair that differs only in the file:line locations inside a PER_* detail is
    not drift; it is appended to `notes` (same record shape) when a list is given."""
    by = {}
    order = []
    for r in rows:
        if r["engine"] not in by:
            by[r["engine"]] = []
            order.append(r["engine"])
        by[r["engine"]].append(r)
    out = []
    for engine in order:
        rs = by[engine]
        adm = [r for r in rs if any(g["registry"] == PLANNER for g in r.get("registries", []))]
        if not adm:
            continue
        adm_labels = [r["lane"] for r in adm]
        adm_label = adm_labels[0] if len(set(adm_labels)) == 1 else "+".join(sorted(set(adm_labels)))
        adm_keys = set(_row_key(r) for r in adm)
        others = []
        emit = [r for r in rs if r["role"].startswith("primary")]
        if emit and _row_key(emit[0]) not in adm_keys:
            others.append(("emitting", emit[0]))
        for r in rs:
            if any(g["registry"] == CHECKABLE for g in r.get("registries", [])) and _row_key(r) not in adm_keys:
                others.append(("checkable", r))
        for f in LANE_FACT_NAMES:
            ac = _combine_cells([r["facts"][f] for r in adm], adm_labels)
            for role, orow in others:
                oc = orow["facts"][f]
                rec = {"engine": engine, "fact": f, "role": role, "admission_lane": adm_label,
                       "admission_verdict": ac[0], "other_lane": orow["lane"], "other_verdict": oc[0],
                       "admission_source": ac[2] or "-", "other_source": oc[2] or "-"}
                if _cell_drift(ac, oc):
                    out.append(rec)
                elif notes is not None and _cell_drift(ac, oc, strict=True):
                    notes.append(rec)
        # v4: every admission-read trait no fact states (LaneTableTraits members, SFINAE lane traits), compared the same way
        # v5: the TRAIT_ facts (an ADMISSION trait no v4 fact states) are compared the same way, under their own names;
        # an EMISSION_ONLY trait has no cell on any row, so a twin that has no emission cannot differ on it
        missing = (UNDECIDABLE, "the trait is not read for this row", "")
        for key, prefix in (("traits", "TRAIT:"), ("trait_facts", "")):
            tnames = []
            for r in adm + [o for _role, o in others]:
                for k in r.get(key, {}):
                    if k not in tnames:
                        tnames.append(k)
            for tn in tnames:
                ac = _combine_cells([r.get(key, {}).get(tn, missing) for r in adm], adm_labels)
                for role, orow in others:
                    oc = orow.get(key, {}).get(tn, missing)
                    rec = {"engine": engine, "fact": prefix + tn, "role": role, "admission_lane": adm_label,
                           "admission_verdict": ac[0], "other_lane": orow["lane"], "other_verdict": oc[0],
                           "admission_source": ac[2] or "-", "other_source": oc[2] or "-"}
                    if _cell_drift(ac, oc):
                        out.append(rec)
                    elif notes is not None and _cell_drift(ac, oc, strict=True):
                        notes.append(rec)
    return out


def _twin_drift_lines(drifts, notes=()):
    lines = []
    for d in drifts:
        lines.append("TWIN_DRIFT %s %s %s=%s %s=%s %s %s" % (
            d["engine"], d["fact"], d["admission_lane"].replace(" ", ""), d["admission_verdict"],
            d["other_lane"].replace(" ", ""), d["other_verdict"], d["admission_source"], d["other_source"]))
    lines.append("TWIN_DRIFT_TOTAL %d" % len(drifts))
    for d in notes:
        lines.append("TWIN_DRIFT_LOCATION_ONLY %s %s %s=%s %s=%s %s %s" % (
            d["engine"], d["fact"], d["admission_lane"].replace(" ", ""), d["admission_verdict"],
            d["other_lane"].replace(" ", ""), d["other_verdict"], d["admission_source"], d["other_source"]))
    return lines


def read_twin_drift(repo):
    """The twin-drift list (see _twin_drift) of the tree at `repo`."""
    rows, _digest = read_all_lane_fact_rows(os.path.abspath(repo))
    return _twin_drift(rows)


# ---------------------------------------------------------------------------
# LANE FACTS v6: per-lane MAPPED_CALL members (V6-SPEC-mapped-call.md)
# ---------------------------------------------------------------------------
# A KernelLane's 4th constructor argument (or its `mappings` table) is a builder that returns ProgramApiMapping rows.  Each
# row is one MAPPED_CALL member of the lane: `ROWFACTS_LANE MAPPED_CALL:<regionKey>:<api>:<entry> DEVICE api=<api>@<revision>
# caps=<DeviceCapability names|-> numerics=<EXACT|APPROX_TRANSCENDENTAL|FLUSHES_SUBNORMALS>`.  The reader reads the builder
# closure from source text only: the helpers that construct a mapping (a function with an `api` parameter that assigns
# `.semantic` or forwards to one) are summarised from their own bodies (which fields they assign, from which parameter), and
# every call site of one in the closure is evaluated against its literal arguments, named constants, literal-list loop
# variables and brace-initialised structs.  A member whose fields cannot be read from the text is NOT dropped: it is the
# named condition `UNDECIDABLE:<file>:<line>:<reason>` on the lane, with the detail in UNDECIDABLE_DETAIL.  The reasons:
#   runtime_loop / runtime_guard   the site runs only under a loop over a non-literal list or under a run-time `if`
#   preprocessor_guard             the site is inside an #if
#   runtime_value                  api / entry / revision / numerics is a run-time value (a loop variable over a vector, a parameter)
#   reassigned_field               the built row is modified after construction (`row.entry = ...`) under a condition
#   registry_rows                  rows copied from delegationBackendMappings(<engine>), the run-time delegation registry
#   ambiguous_callee / unresolved_helper / ambiguous_constant / member_name_not_representable / conflicting_attributes
#   profile_guard                  a DeviceProfile api field the member needs is pushed under a guard (carries the guard text)
MC_FAMILY = "MAPPED_CALL"
MC_NUMERICS = ("EXACT", "APPROX_TRANSCENDENTAL", "FLUSHES_SUBNORMALS")
_MC_MEMBER_CHARS = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./:\-]*$")
_MC_API_REV = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.\-]*)@([0-9]+)$")
_MC_REASON_BAD = re.compile(r"[^A-Za-z0-9_./\-]+")
_MC_FIELD_RE = r"(semantic|api|entry|revision|capabilities|approximateTranscendental|preservesSubnormals)"
_MC_REGISTRY_SOURCES = ("delegationBackendMappings",)
_MC_PLATFORM_DIR = "libnd4j/include/ops/declarable/platform"
_MC_MAX_EXPANSION = 4096


def _mc_reason(text):
    return _MC_REASON_BAD.sub("_", text).strip("_") or "unspecified"


class _McFn(object):
    __slots__ = ("name", "src", "start", "params", "open", "close", "ret_vec", "ret_single", "summary", "leaf")

    def where(self, off=None):
        return self.src.where(self.start if off is None else off)

    def body(self):
        return self.src.code[self.open + 1:self.close - 1]


def _mc_params(code, lp, rp):
    out = []
    for a in split_args(code, lp + 1, rp):
        a = a.strip()
        if not a:
            continue
        default = None
        text = a
        eq = None
        depth = 0
        for k, ch in enumerate(a):
            if ch in "({[<":
                depth += 1
            elif ch in ")}]>":
                depth -= 1
            elif ch == "=" and depth == 0 and a[k - 1:k] not in ("=", "!", "<", ">") and a[k + 1:k + 2] != "=":
                eq = k
                break
        if eq is not None:
            text, default = a[:eq].strip(), a[eq + 1:].strip()
        m = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*$", text)
        pname = m.group(1) if m else ""
        ptype = text[:m.start()].strip() if m else text
        out.append((ptype, pname, default))
    return out


_MC_RET_RE = re.compile(r"(?<![\w:])(?:(?:static|inline|constexpr)\s+|\[\[[^\]]*\]\]\s*)*(?:const\s+)?(std::vector\s*<\s*)?"
                        r"(?:\w+::)*ProgramApiMapping\s*(>)?\s*&?\s*((?:\w+::)*\w+)\s*\(")
_MC_VOID_RE = re.compile(r"(?<![\w:])(?:(?:static|inline)\s+)*(?:void|bool|int|auto)\s+((?:\w+::)*\w+)\s*\(")


def _mc_defs_of(src):
    """Every function definition of `src` that returns ProgramApiMapping / std::vector<ProgramApiMapping> or takes one."""
    code = src.code
    out = []
    seen = set()
    if "ProgramApiMapping" not in code:
        return out

    def finish(m, name, ret_vec, ret_single, need_param):
        lp = m.end() - 1
        rp = skip_balanced(code, lp)
        k = skip_ws(code, rp, len(code))
        while True:
            qm = re.compile(r"(?:const|noexcept|override|final)\b").match(code, k)
            if not qm:
                break
            k = skip_ws(code, qm.end(), len(code))
        if k >= len(code) or code[k] != "{":
            return
        params = _mc_params(code, lp, rp - 1)
        if need_param and not any("ProgramApiMapping" in p[0] for p in params):
            return
        if k in seen:
            return
        seen.add(k)
        d = _McFn()
        d.name = name.split("::")[-1]
        d.src = src
        d.start = m.start()
        d.params = params
        d.open = k
        d.close = skip_balanced(code, k)
        d.ret_vec = ret_vec
        d.ret_single = ret_single
        d.summary = None
        d.leaf = False
        out.append(d)

    for m in _MC_RET_RE.finditer(code):
        finish(m, m.group(3), bool(m.group(1)), not m.group(1), False)
    for m in _MC_VOID_RE.finditer(code):
        finish(m, m.group(1), False, False, True)
    return out


class _MapIndex(object):
    """The ProgramApiMapping-bearing functions of the graph sources and of the platform delegation-provider files."""

    def __init__(self, repo, idx):
        self.repo = repo
        self.idx = idx
        self.sources = []
        for rel in idx.rels:
            if "ProgramApiMapping" in idx.raw[rel] or "delegationBackendMappings" in idx.raw[rel]:
                self.sources.append(idx.source(rel))
        self.provider_sources = []
        pdir = os.path.join(repo, _MC_PLATFORM_DIR)
        if os.path.isdir(pdir):
            for dirpath, dirnames, filenames in os.walk(pdir):
                dirnames.sort()
                for fn in sorted(filenames):
                    if not fn.endswith((".cpp", ".cu", ".mm", ".h")):
                        continue
                    path = os.path.join(dirpath, fn)
                    _note_read(path)
                    try:
                        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                            raw = f.read()
                    except OSError:
                        continue
                    if "registerDelegationBackendProvider" in raw and "ProgramApiMapping" in raw:
                        rel = os.path.relpath(path, repo).replace(os.sep, "/")
                        self.provider_sources.append(SourceFile(rel, raw))
        self.fns = {}
        for src in self.sources + self.provider_sources:
            for d in _mc_defs_of(src):
                self.fns.setdefault(d.name, []).append(d)
        self._consts = None
        self._structs = {}
        self._caps = None
        self.leaf_names = set()

    # ---- leaf helpers ------------------------------------------------------------------------------------------------
    def classify_leaves(self, roots):
        leaf = set()
        for name, defs in self.fns.items():
            if name in roots or name in _MC_REGISTRY_SOURCES:
                continue
            for d in defs:
                if not (d.ret_single or d.ret_vec) or not any(p[1] == "api" for p in d.params):
                    continue
                if re.search(r"\b\w+\s*\.\s*semantic\s*=(?!=)", d.body()):
                    leaf.add(name)
                    break
        changed = True
        while changed:
            changed = False
            for name, defs in self.fns.items():
                if name in leaf or name in roots or name in _MC_REGISTRY_SOURCES:
                    continue
                for d in defs:
                    if not d.ret_single or not any(p[1] == "api" for p in d.params):
                        continue
                    b = d.body().strip()
                    m = re.match(r"return\s+(?:\w+::)*(\w+)\s*\(", b)
                    if m and m.group(1) in leaf:
                        end = skip_balanced(b, m.end() - 1)
                        if b[end:].strip() == ";":
                            leaf.add(name)
                            changed = True
                            break
        self.leaf_names = leaf
        for name in leaf:
            for d in self.fns[name]:
                d.leaf = True

    # ---- constants ---------------------------------------------------------------------------------------------------
    def consts(self):
        if self._consts is None:
            out = {}
            pat = re.compile(r"(?:constexpr|const)\b[^;{}=()]*?\b([A-Za-z_]\w*)\s*=\s*((?:\"(?:[^\"\\\n]|\\.)*\"\s*)+|-?\d+)\s*[;,]")
            for src in self.sources + self.provider_sources:
                code = src.code
                if "const" not in code:
                    continue
                for m in pat.finditer(code):
                    out.setdefault(m.group(1), []).append((src.rel, m.group(2).strip()))
            self._consts = out
        return self._consts

    def const_value(self, name, prefer_rel):
        """(value text or None, reason): the unique `constexpr/const NAME = <literal>` of the tree (same-file ones win)."""
        hits = self.consts().get(name)
        if not hits:
            return None, "runtime_value.%s" % name
        near = [h for h in hits if h[0] == prefer_rel] or hits
        vals = sorted(set(h[1] for h in near))
        if len(vals) != 1:
            return None, "ambiguous_constant.%s" % name
        return vals[0], ""

    # ---- structs -----------------------------------------------------------------------------------------------------
    def struct_fields(self, name):
        if name in self._structs:
            return self._structs[name]
        out = None
        pat = re.compile(r"\b(?:struct|class)\s+" + re.escape(name) + r"\b[^;{]*\{")
        for src in self.sources + self.provider_sources:
            if name not in src.code:
                continue
            for m in pat.finditer(src.code):
                end = skip_balanced(src.code, m.end() - 1)
                body = src.code[m.end():end - 1]
                fields = []
                depth = 0
                cur = []
                for ch in body:
                    if ch in "({[":
                        depth += 1
                    elif ch in ")}]":
                        depth -= 1
                    if ch == ";" and depth == 0:
                        stmt = "".join(cur).strip()
                        cur = []
                        if not stmt or "(" in stmt and not re.search(r"\(\s*\*\s*\w+\s*\)", stmt):
                            continue
                        if re.match(r"(?:using|typedef|static|friend|enum)\b", stmt):
                            continue
                        fm = re.search(r"\(\s*\*\s*(\w+)\s*\)", stmt)
                        if fm:
                            fields.append(fm.group(1))
                            continue
                        stmt = re.sub(r"\s*=\s*.*$", "", stmt, flags=re.S)
                        for part in split_args(stmt, 0, len(stmt)):
                            nm = re.search(r"([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*$", part)
                            if nm:
                                fields.append(nm.group(1))
                        continue
                    cur.append(ch)
                out = fields
                break
            if out is not None:
                break
        self._structs[name] = out
        return out

    # ---- DeviceCapability enumerators --------------------------------------------------------------------------------
    def capabilities(self):
        if self._caps is None:
            names = []
            for rel in self.idx.rels:
                if "DeviceCapability" not in self.idx.raw[rel]:
                    continue
                src = self.idx.source(rel)
                m = re.search(r"\benum\s+class\s+DeviceCapability\b[^{;]*\{([^}]*)\}", src.code)
                if m:
                    for item in m.group(1).split(","):
                        item = re.sub(r"=.*$", "", item).strip()
                        if item:
                            names.append(item)
                    break
            self._caps = names
        return self._caps


def _mc_index(reader_or_idx, repo):
    idx = getattr(reader_or_idx, "idx", reader_or_idx)
    mi = getattr(idx, "_mc_index", None)
    if mi is None:
        mi = _MapIndex(repo, idx)
        idx._mc_index = mi
    return mi


# ---- expression evaluation ----------------------------------------------------------------------------------------------
class _McScope(object):
    __slots__ = ("bind", "rel")

    def __init__(self, rel, bind=None):
        self.rel = rel
        self.bind = bind or {}


def _mc_top_split(text, sep):
    out = []
    depth = 0
    angle = 0
    last = 0
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"':
            i = _skip_literal(text, i)
            continue
        if c in "({[":
            depth += 1
        elif c in ")}]":
            depth -= 1
        elif c == sep and depth == 0:
            out.append(text[last:i])
            last = i + 1
        i += 1
    out.append(text[last:])
    return out


def _mc_split_init(text):
    """(type text, [element texts]) of a brace-initialiser `T{a, b}` / `{a, b}`, else None."""
    t = text.strip()
    m = re.match(r"((?:[\w:]+(?:\s*<[^{}]*>)?)?)\s*\{", t)
    if not m:
        return None
    ob = m.end() - 1
    end = skip_balanced(t, ob)
    if end != len(t):
        return None
    return m.group(1).strip(), split_args(t, ob + 1, end - 1)


def _mc_member(mi, base, rest, sc, depth):
    """Evaluate `base.rest` where `base` is a name bound in `sc`: the element of the brace initialiser it is bound to.
    -> (text, scope) or (None, reason)."""
    b = sc.bind.get(base)
    if b is None:
        return None, "runtime_value.%s" % base
    text, bsc, hint = b
    init = _mc_split_init(text)
    if init is None:
        return None, "runtime_value.%s.%s" % (base, rest)
    tname, elems = init

    def short_of(t):
        t = re.sub(r"\b(?:const|auto|volatile)\b", " ", t or "").replace("&", " ").strip()
        return re.sub(r"<.*$", "", t).split("::")[-1].strip()

    # the declared type of the parameter / loop variable wins over the initialiser's own (possibly aliased) type name
    fields = None
    short = ""
    for cand in (short_of(hint), short_of(tname)):
        if not cand:
            continue
        short = cand
        if cand == "pair":
            fields = ["first", "second"]
        else:
            fields = mi.struct_fields(cand)
        if fields:
            break
    if not fields or rest not in fields:
        return None, "runtime_value.%s.%s" % (base, rest)
    k = fields.index(rest)
    if k >= len(elems):
        return None, "runtime_value.%s.%s" % (base, rest)
    return elems[k], bsc


def _mc_eval(mi, expr, sc, kind, depth=0):
    """Evaluate `expr` in scope `sc` as kind 'str' | 'int' | 'bool'.  -> (value, "") or (None, reason)."""
    if depth > 16:
        return None, "runtime_value.expression_too_deep"
    t = collapse(expr)
    if not t:
        return None, "runtime_value.empty"
    if t.startswith("(") and skip_balanced(t, 0) == len(t):
        return _mc_eval(mi, t[1:-1], sc, kind, depth + 1)
    q = _mc_top_split(t, "?")
    if len(q) == 2 and ":" in q[1]:
        parts = _mc_top_split(q[1], ":")
        if len(parts) == 2:
            cond, why = _mc_eval(mi, q[0], sc, "bool", depth + 1)
            if cond is None:
                return None, why
            return _mc_eval(mi, parts[0] if cond else parts[1], sc, kind, depth + 1)
    if kind == "str":
        terms = _mc_top_split(t, "+")
        if len(terms) > 1:
            pieces = []
            for term in terms:
                v, why = _mc_eval(mi, term, sc, "str", depth + 1)
                if v is None:
                    return None, why
                pieces.append(v)
            return "".join(pieces), ""
        m = re.fullmatch(r"(?:std::string\s*\(\s*)?((?:\"(?:[^\"\\]|\\.)*\"\s*)+)(?:\))?", t)
        if m:
            return "".join(re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(1))), ""
    if kind == "bool":
        if t in ("true", "1"):
            return True, ""
        if t in ("false", "0"):
            return False, ""
        if t.startswith("!") and not t.startswith("!="):
            v, why = _mc_eval(mi, t[1:], sc, "bool", depth + 1)
            return (None if v is None else (not v)), why
    if kind == "int":
        if re.fullmatch(r"-?\d+", t):
            return int(t), ""
        m = re.fullmatch(r"static_cast\s*<[^>]*>\s*\((.*)\)", t)
        if m:
            return _mc_eval(mi, m.group(1), sc, "int", depth + 1)
    chain = re.fullmatch(r"((?:\w+::)*)([A-Za-z_]\w*)((?:\s*\.\s*\w+)*)", t)
    if chain:
        name = chain.group(2)
        rest = [p.strip() for p in chain.group(3).split(".") if p.strip()]
        if name in sc.bind:
            b = sc.bind[name]
            if not rest:
                return _mc_eval(mi, b[0], b[1], kind, depth + 1)
            text, bsc = _mc_member(mi, name, rest[0], sc, depth)
            if text is None:
                return None, bsc
            if len(rest) > 1:
                bsc2 = _McScope(bsc.rel, dict(bsc.bind))
                bsc2.bind["__tmp"] = (text, bsc, "")
                return _mc_eval(mi, "__tmp." + ".".join(rest[1:]), bsc2, kind, depth + 1)
            return _mc_eval(mi, text, bsc, kind, depth + 1)
        if rest:
            return None, "runtime_value.%s.%s" % (name, rest[0])
        if kind == "bool":
            return None, "runtime_value.%s" % name
        lit, why = mi.const_value(name, sc.rel)
        if lit is None:
            return None, why or "runtime_value.%s" % name
        if kind == "str" and lit.startswith('"'):
            return "".join(re.findall(r"\"((?:[^\"\\]|\\.)*)\"", lit)), ""
        if kind == "int" and re.fullmatch(r"-?\d+", lit):
            return int(lit), ""
        return None, "runtime_value.%s" % name
    return None, "runtime_value.%s" % _mc_reason(t[:40])


def _mc_caps_of(mi, exprs):
    """({names}, notes, why) of a sequence of capabilities assignments [(op, expr)]."""
    names = set()
    notes = []
    for op, expr in exprs:
        e = collapse(expr)
        found = re.findall(r"\bDeviceCapability\s*::\s*(\w+)", e)
        rest = re.sub(r"(?:\w+::)*deviceCapabilityBit\s*\(\s*(?:\w+::)*DeviceCapability\s*::\s*\w+\s*\)", " ", e)
        rest = re.sub(r"(?:static_cast\s*<[^>]*>\s*\(\s*0\s*\))|\b0\b|\|", " ", rest)
        leftovers = re.findall(r"[A-Za-z_]\w*", rest)
        for tok in leftovers:
            if tok in ("kernelspec", "sd"):
                continue
            if re.fullmatch(r"k\w*Bit", tok):
                notes.append("non-DeviceCapability bit %s ignored" % tok)
                continue
            return set(), notes, "runtime_value.capabilities.%s" % tok
        if op == "=":
            names = set()
        names.update(found)
    return names, notes, ""


# ---- helper summaries -------------------------------------------------------------------------------------------------
def _mc_depth(code, lo, pos):
    depth = 0
    i = lo
    while i < pos:
        c = code[i]
        if c == '"':
            i = _skip_literal(code, i)
            continue
        if c == "'":
            prev = code[i - 1] if i > 0 else ""
            if prev.isalnum() or prev == "_":
                i += 1
                continue
            i = _skip_literal(code, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    return depth


def _mc_brace_less_control(code, off):
    """True when the statement that starts before `off` is the controlled statement of a brace-less if / else / for / while."""
    start = max(code.rfind(";", 0, off), code.rfind("{", 0, off), code.rfind("}", 0, off)) + 1
    return bool(re.match(r"\s*(?:if|else|for|while)\b", code[start:off]))


def _mc_assign_list(body, var, lo, base_depth, absolute_off=0):
    """[(field, op, expr, conditional, offset)] of the `var.field = / |= expr;` statements of body[lo:]; conditional when the
    statement is nested deeper than `base_depth` or is the controlled statement of a brace-less if / else / loop."""
    out = []
    pat = re.compile(r"\b" + re.escape(var) + r"\s*\.\s*" + _MC_FIELD_RE + r"\s*(\|=|=)(?!=)")
    for am in pat.finditer(body, lo):
        e = find_statement_end(body, am.end(), len(body))
        expr = body[am.end():e - 1].strip()
        depth = _mc_depth(body, 0, am.start())
        cond = depth > base_depth or _mc_brace_less_control(body, am.start())
        out.append((am.group(1), am.group(2), expr, cond, am.start() + absolute_off))
    return out


def _mc_summary(mi, d):
    if d.summary is not None:
        return d.summary
    body = d.body()
    m = re.match(r"\s*return\s+(?:\w+::)*(\w+)\s*\(", body)
    if m and d.ret_single:
        end = skip_balanced(body, m.end() - 1)
        if body[end:].strip() == ";":
            d.summary = {"forward": (m.group(1), split_args(body, m.end(), end - 1))}
            return d.summary
    dm = re.search(r"\bProgramApiMapping\s+(\w+)\s*(=(?!=)|;|\{|\()", body)
    if dm is None:
        d.summary = {"error": "no ProgramApiMapping variable in %s" % d.name}
        return d.summary
    var = dm.group(1)
    decl_depth = _mc_depth(body, 0, dm.start())
    base = None
    if dm.group(2) == "=":
        e = find_statement_end(body, dm.end(), len(body))
        init = body[dm.end():e - 1].strip()
        im = re.match(r"(?:\w+::)*(\w+)\s*\(", init)
        if im:
            end = skip_balanced(init, im.end() - 1)
            if init[end:].strip() == "":
                base = (im.group(1), split_args(init, im.end(), end - 1))
    d.summary = {"var": var, "base": base, "assigns": _mc_assign_list(body, var, dm.end(), decl_depth)}
    return d.summary


def _mc_nargs_ok(d, nargs):
    required = sum(1 for p in d.params if p[2] is None)
    return required <= nargs <= len(d.params)


def _mc_new_fields():
    return {"semantic": (None, "runtime_value.semantic"), "api": (None, "runtime_value.api"),
            "entry": (None, "runtime_value.entry"), "revision": (None, "runtime_value.revision"),
            "caps": (set(), ""), "approx": (False, ""), "subnormal": (True, ""), "notes": []}


def _mc_apply_assign(mi, fields, sc, field, op, expr, cond):
    """Apply one `x.field (=|\\|=) expr` to the evaluated `fields`.  A conditional assignment makes the field a run-time value
    (the written value is unknown), except a capabilities `|=` with only device bits, which can only widen."""
    if field == "capabilities":
        base_names, base_notes, base_why = fields["caps"][0], fields["notes"], fields["caps"][1]
        names, notes, why = _mc_caps_of(mi, [(op, expr)])
        fields["notes"] = base_notes + notes
        if why:
            fields["caps"] = (set(), why)
        elif cond:
            fields["caps"] = (set(), "reassigned_field.capabilities")
        elif base_why:
            fields["caps"] = (set(), base_why)
        else:
            fields["caps"] = ((base_names | names) if op == "|=" else names, "")
        return
    key = {"approximateTranscendental": "approx", "preservesSubnormals": "subnormal"}.get(field, field)
    kind = {"semantic": "str", "api": "str", "entry": "str", "revision": "int", "approx": "bool", "subnormal": "bool"}[key]
    if cond:
        fields[key] = (None, "reassigned_field.%s" % field)
        return
    v, why = _mc_eval(mi, expr, sc, kind)
    fields[key] = (v, why)


def _mc_eval_call(mi, name, argexprs, caller_sc, depth=0):
    """The fields one call of leaf helper `name` builds.  -> (fields dict, "") or (None, reason)."""
    if depth > 6:
        return None, "unresolved_helper.%s.forwarding_too_deep" % name
    defs = [d for d in mi.fns.get(name, ()) if d.leaf and _mc_nargs_ok(d, len(argexprs))]
    if not defs:
        return None, "unresolved_helper.%s.no_definition_for_%d_arguments" % (name, len(argexprs))
    results = []
    for d in defs:
        sm = _mc_summary(mi, d)
        if "error" in sm:
            results.append((None, "unresolved_helper.%s" % _mc_reason(sm["error"])))
            continue
        sc = _McScope(d.src.rel)
        for i, (ptype, pname, default) in enumerate(d.params):
            if not pname:
                continue
            if i < len(argexprs):
                sc.bind[pname] = (argexprs[i], caller_sc, ptype)
            elif default is not None:
                sc.bind[pname] = (default, _McScope(d.src.rel), ptype)
        if "forward" in sm:
            callee, args = sm["forward"]
            results.append(_mc_eval_call(mi, callee, args, sc, depth + 1))
            continue
        if sm["base"] is not None:
            bf, why = _mc_eval_call(mi, sm["base"][0], sm["base"][1], sc, depth + 1)
            if bf is None:
                results.append((None, why))
                continue
            fields = bf
        else:
            fields = _mc_new_fields()
        for field, op, expr, cond, _off in sm["assigns"]:
            _mc_apply_assign(mi, fields, sc, field, op, expr, cond)
        results.append((fields, ""))
    good = [r for r in results if r[0] is not None]
    if not good:
        return None, results[0][1]
    first = good[0][0]
    if any(repr(sorted(g[0].items(), key=lambda kv: kv[0])) != repr(sorted(first.items(), key=lambda kv: kv[0])) for g in good[1:]):
        return None, "unresolved_helper.%s.overload_ambiguous" % name
    return first, ""


# ---- sites ----------------------------------------------------------------------------------------------------------------
def _mc_for_header(code, start):
    """(header open, header close) of the `for (` / `while (` statement starting at `start`, else None."""
    m = re.compile(r"(for|while)\s*\(").match(code, start)
    if not m:
        return None
    op = m.end() - 1
    return op, skip_balanced(code, op)


def _mc_loop_info(code, start):
    """('literal', var, hint, [elements]) | ('runtime', detail) for the loop statement at `start`."""
    h = _mc_for_header(code, start)
    if h is None:
        return ("runtime", "loop")
    if not code.startswith("for", start):
        return ("runtime", "while")
    inner = code[h[0] + 1:h[1] - 1]
    if _mc_top_split(inner, ";")[1:]:
        return ("runtime", "counted_loop." + _mc_reason(collapse(inner)[:40]))
    k = -1
    depth = 0
    i = 0
    while i < len(inner):
        c = inner[i]
        if c in "({[<":
            depth += 1
        elif c in ")}]>":
            depth -= 1
        elif c == ":" and depth <= 0 and inner[i - 1:i] != ":" and inner[i + 1:i + 2] != ":":
            k = i
            break
        i += 1
    if k < 0:
        return ("runtime", "loop." + _mc_reason(collapse(inner)[:40]))
    decl, rng = inner[:k].strip(), inner[k + 1:].strip()
    vm = re.search(r"([A-Za-z_]\w*)\s*$", decl)
    var = vm.group(1) if vm else ""
    hint = re.sub(r"\b(?:const|auto|volatile)\b|&", " ", decl[:vm.start()] if vm else decl).strip()
    if rng.startswith("{") and skip_balanced(rng, 0) == len(rng):
        elems = split_args(rng, 1, len(rng) - 1)
        # a braced-init-list of one type: an element that is a bare `{...}` takes the type the first typed element names
        first_type = None
        for el in elems:
            init = _mc_split_init(el)
            if init and init[0]:
                first_type = init[0]
                break
        if first_type:
            elems = [(first_type + el.strip()) if el.strip().startswith("{") else el for el in elems]
        return ("literal", var, hint, elems)
    first = re.match(r"(?:\w+::)*(\w+)", rng)
    return ("runtime", "list_%s" % (first.group(1) if first else "expression"))


def _mc_stmt_start_of_call(code, off):
    return max(code.rfind(";", 0, off), code.rfind("{", 0, off), code.rfind("}", 0, off)) + 1


def _mc_enclosing_block_end(code, lo, hi, pos):
    cur_lo, cur_hi = lo, hi
    end = hi
    while True:
        blk = _brace_containing(code, cur_lo, cur_hi, pos)
        if blk is None:
            return end
        end = blk[1] - 1
        cur_lo, cur_hi = blk[0] + 1, blk[1] - 1


class _McSite(object):
    __slots__ = ("kind", "src", "off", "callee", "args", "where", "var", "post", "loops", "runtime", "preproc", "fn",
                 "hand_fields")

    def __init__(self):
        self.kind = ""
        self.callee = ""
        self.args = []
        self.var = None
        self.post = []
        self.loops = []
        self.runtime = []
        self.preproc = ()
        self.fn = None
        self.hand_fields = None


def _mc_controls(code, lo, hi, off, header_ok=True):
    """(loops [('literal', var, hint, elems, start) | ...], runtime [reason text]) enclosing `off` in code[lo:hi]; the loop whose
    header contains `off` (a `for (auto& row : CALL(...))`) is returned separately as `host`."""
    sites = []
    conds, _stmt = _walk_conds(code, lo, hi, off, (), sites)
    loops = []
    runtime = []
    host = None
    for kind, cond, start, end in sites:
        if kind == "loop":
            h = _mc_for_header(code, start)
            if h is not None and h[0] < off < h[1]:
                host = start
                continue
            info = _mc_loop_info(code, start)
            if info[0] == "literal":
                loops.append(info + (start,))
            else:
                runtime.append("runtime_loop." + info[1])
            # a `continue` guard before the call inside the loop body makes the call conditional
            hdr = _mc_for_header(code, start)
            body_lo = hdr[1] if hdr else start
            if re.search(r"\bif\s*\([^;{}]*\)\s*(?:\{\s*)?(?:continue|break)\s*;", code[body_lo:off]):
                runtime.append("runtime_guard.continue")
        elif kind in ("if", "else", "early-return", "early-return-else"):
            text = cond or ""
            lit = collapse(text)
            if lit in ("true", "false", "1", "0"):
                continue
            neg = kind in ("else", "early-return")
            runtime.append("runtime_guard." + _mc_reason(("!" if neg else "") + lit[:48]))
        elif kind == "switch":
            runtime.append("runtime_guard.switch")
    return loops, runtime, host


def _mc_call_pat(names):
    if not names:
        return None
    return re.compile(r"(?<![\w.])(?:\w+::)*(" + "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True)) + r")\s*\(")


def _mc_sites_of(mi, d):
    """The mapping-constructing sites of function `d`'s own body: leaf-helper calls, hand-built local ProgramApiMapping
    variables and run-time registry reads (delegationBackendMappings)."""
    code = d.src.code
    lo, hi = d.open + 1, d.close - 1
    body = code[lo:hi]
    sites = []
    leaf_pat = _mc_call_pat(mi.leaf_names)
    hits = []
    if leaf_pat is not None:
        for m in leaf_pat.finditer(code, lo, hi):
            hits.append(("call", m))
    reg_pat = _mc_call_pat(_MC_REGISTRY_SOURCES)
    for m in reg_pat.finditer(code, lo, hi):
        hits.append(("registry", m))
    for m in re.finditer(r"\bProgramApiMapping\s+(\w+)\s*(;|=\s*\{\s*\}\s*;)", body):
        hits.append(("hand", m, lo))
    for hit in sorted(hits, key=lambda h: (h[1].start() + (h[2] if len(h) > 2 else 0))):
        s = _McSite()
        s.src = d.src
        s.fn = d
        if hit[0] == "hand":
            m = hit[1]
            s.kind = "hand"
            s.off = lo + m.start()
            s.var = m.group(1)
            decl_depth = _mc_depth(body, 0, m.start())
            s.hand_fields = _mc_assign_list(body, s.var, m.end(), decl_depth, lo)
        else:
            m = hit[1]
            s.kind = hit[0]
            s.off = m.start()
            s.callee = m.group(1)
            op = m.end() - 1
            end, args = parse_call(code, op)
            s.args = args
            s.hand_fields = None
        s.where = d.src.where(s.off)
        s.loops, s.runtime, host = _mc_controls(code, lo, hi, s.off)
        s.preproc = d.src.guard_at(s.off)
        if s.kind == "call":
            # the variable the row is bound to and what is done to it afterwards
            start = _mc_stmt_start_of_call(code, s.off)
            prefix = code[start:s.off]
            vm = re.search(r"\bProgramApiMapping\s+(\w+)\s*=\s*(?:\w+::)*$", prefix) or re.search(r"\b(\w+)\s*=\s*(?:\w+::)*$", prefix)
            region = None
            if vm:
                s.var = vm.group(1)
                stmt_end = find_statement_end(code, s.off, hi)
                region = (stmt_end, _mc_enclosing_block_end(code, lo, hi, s.off))
            elif host is not None:
                fm = re.search(r"([A-Za-z_]\w*)\s*:\s*(?:\w+::)*$", prefix)
                if fm:
                    s.var = fm.group(1)
                    hdr = _mc_for_header(code, host)
                    region = (hdr[1], _mc_stmt_extent_end(code, hdr[1], hi))
            if s.var and region:
                seg = code[:region[1]]
                depth0 = _mc_depth(code, lo, region[0])
                for am in re.finditer(r"\b" + re.escape(s.var) + r"\s*\.\s*" + _MC_FIELD_RE + r"\s*(\|=|=)(?!=)", seg[region[0]:]):
                    at = region[0] + am.start()
                    e = find_statement_end(code, region[0] + am.end(), hi)
                    expr = code[region[0] + am.end():e - 1].strip()
                    cond = _mc_depth(code, region[0], at) > 0 or _mc_brace_less_control(code, at)
                    s.post.append((am.group(1), am.group(2), expr, cond, at))
        sites.append(s)
    return sites


def _mc_stmt_extent_end(code, start, hi):
    j = skip_ws(code, start, hi)
    if j < hi and code[j] == "{":
        return skip_balanced(code, j) - 1
    return _stmt_extent(code, j, hi)


def _mc_pick_def(mi, name, prefer_src):
    defs = [d for d in mi.fns.get(name, ()) if not d.leaf]
    if not defs:
        return None, "none"
    near = [d for d in defs if d.src is prefer_src]
    if len(near) == 1:
        return near[0], ""
    if len(near) > 1:
        return None, "ambiguous"
    if len(defs) == 1:
        return defs[0], ""
    return None, "ambiguous"


def _mc_closure(mi, root):
    """(sites, extra undecidable [(where, reason, detail)], functions visited) of the builder closure of `root`."""
    def produces(d):
        # a function that returns mappings, or fills a non-const ProgramApiMapping container / reference passed to it
        return d.ret_vec or d.ret_single or any("ProgramApiMapping" in p[0] and "&" in p[0] and "const" not in p[0] for p in d.params)

    nonleaf = set(n for n, ds in mi.fns.items() if n not in mi.leaf_names and n not in _MC_REGISTRY_SOURCES
                  and any(produces(d) for d in ds))
    pat = _mc_call_pat(nonleaf)
    seen = set()
    queue = [root]
    sites = []
    extra = []
    fns = []
    while queue:
        d = queue.pop(0)
        key = (d.src.rel, d.open)
        if key in seen:
            continue
        seen.add(key)
        fns.append(d)
        sites.extend(_mc_sites_of(mi, d))
        if pat is None:
            continue
        code = d.src.code
        for m in pat.finditer(code, d.open + 1, d.close - 1):
            name = m.group(1)
            if d.name == name and m.start() == d.start:
                continue
            callee, why = _mc_pick_def(mi, name, d.src)
            if callee is not None:
                queue.append(callee)
            elif why == "ambiguous":
                extra.append((d.src.where(m.start()), "ambiguous_callee", "%s is defined in several files and none is the caller's" % name))
    return sites, extra, fns


def _mc_registry_detail(mi, engine_text):
    eng = re.findall(r"\w+", engine_text)
    eng = eng[-1] if eng else engine_text
    where = []
    for src in mi.provider_sources + mi.sources:
        if "registerDelegationBackendProvider" not in src.code:
            continue
        for m in re.finditer(r"registerDelegationBackendProvider\s*\(", src.code):
            op = m.end() - 1
            _end, args = parse_call(src.code, op)
            if len(args) >= 2 and re.findall(r"\w+", args[1])[-1:] == [eng]:
                where.append(src.where(m.start()))
    return "rows of the run-time delegation registry for %s, registered at %s" % (eng, ", ".join(where) or "no provider found")


# ---- member assembly ----------------------------------------------------------------------------------------------------
def _mc_member_line(m):
    return "ROWFACTS_LANE %s DEVICE api=%s@%d caps=%s numerics=%s" % (
        m["name"], m["api"], m["revision"], ",".join(m["caps"]) if m["caps"] else "-", m["numerics"])


def _mc_parse_line(line, cap_names):
    """The peer's parse of a member line (tools/agent-workflow/coverage_join.py _parse_member_line), re-stated: None when it parses,
    else the error text."""
    parts = line.split(" ")
    if len(parts) != 6 or any(p == "" for p in parts) or parts[0] != "ROWFACTS_LANE":
        return "has %d fields, expected 6" % len(parts)
    name = parts[1]
    pieces = name.split(":")
    if len(pieces) != 4 or pieces[0] != MC_FAMILY or any(p == "" for p in pieces) or not _MC_MEMBER_CHARS.match(name[len(MC_FAMILY) + 1:]):
        return "malformed name %r" % name
    if parts[2] != "DEVICE":
        return "type must be DEVICE"
    if not parts[3].startswith("api="):
        return "field 4 must be api=<api>@<revision>"
    m = _MC_API_REV.match(parts[3][4:])
    if m is None or int(m.group(2)) <= 0:
        return "api must be <api>@<revision> with revision > 0"
    if m.group(1) != pieces[2]:
        return "names api %s but api= says %s" % (pieces[2], m.group(1))
    if not parts[4].startswith("caps="):
        return "field 5 must be caps="
    caps_text = parts[4][5:]
    caps = () if caps_text == "-" else tuple(caps_text.split(","))
    if (cap_names and any(c not in cap_names for c in caps)) or len(set(caps)) != len(caps) or (caps_text != "-" and caps_text.startswith("-")):
        return "caps %r are not distinct DeviceCapability names" % caps_text
    if not parts[5].startswith("numerics=") or parts[5][9:] not in MC_NUMERICS:
        return "field 6 must be numerics=<%s>" % "|".join(MC_NUMERICS)
    return None


def _mc_eval_site(mi, s, scope_binds):
    """-> fields dict (see _mc_new_fields) or (None, reason).  `scope_binds`: the literal-loop bindings of this instance."""
    sc = _McScope(s.src.rel, dict(scope_binds))
    if s.kind == "call":
        fields, why = _mc_eval_call(mi, s.callee, s.args, sc)
        if fields is None:
            return None, why
        fields = dict(fields)
        fields["notes"] = list(fields["notes"])
        for field, op, expr, cond, _off in s.post:
            _mc_apply_assign(mi, fields, sc, field, op, expr, cond)
        return fields, ""
    fields = _mc_new_fields()
    for field, op, expr, cond, _off in s.hand_fields or ():
        _mc_apply_assign(mi, fields, sc, field, op, expr, cond)
    return fields, ""


def _mc_finalize(mi, fields):
    """(member dict, "") or (None, reason) from evaluated fields."""
    for key in ("semantic", "api", "entry", "revision"):
        v, why = fields[key]
        if v is None or v == "":
            return None, why or "runtime_value.%s" % key
    if fields["revision"][0] <= 0:
        return None, "runtime_value.revision_not_positive"
    if fields["caps"][1]:
        return None, fields["caps"][1]
    for key in ("approx", "subnormal"):
        if fields[key][0] is None:
            return None, fields[key][1] or "runtime_value.numerics"
    sem, api, entry, rev = fields["semantic"][0], fields["api"][0], fields["entry"][0], fields["revision"][0]
    approx, subnormal = fields["approx"][0], fields["subnormal"][0]
    numerics = "FLUSHES_SUBNORMALS" if not subnormal else ("APPROX_TRANSCENDENTAL" if approx else "EXACT")
    order = mi.capabilities()
    caps = sorted(fields["caps"][0], key=lambda c: (order.index(c) if c in order else len(order), c))
    name = "%s:%s:%s:%s" % (MC_FAMILY, sem, api, entry)
    if len(name.split(":")) != 4 or not _MC_MEMBER_CHARS.match(name[len(MC_FAMILY) + 1:]):
        return None, "member_name_not_representable.%s" % _mc_reason(name)
    return {"name": name, "regionKey": sem, "api": api, "entry": entry, "revision": rev, "caps": caps, "numerics": numerics,
            "notes": list(fields["notes"])}, ""


def _mc_expand(mi, s):
    """[(binds, loop description)] one binding set per instance of the site's literal loops; None when too many."""
    combos = [({}, [])]
    for info in s.loops:
        _kind, var, hint, elems, _start = info
        nxt = []
        for binds, trail in combos:
            for el in elems:
                b = dict(binds)
                if var:
                    # the element is evaluated in the scope of the loops outside this one
                    b[var] = (el, _McScope(s.src.rel, dict(binds)), hint)
                nxt.append((b, trail + [el]))
        combos = nxt
        if len(combos) > _MC_MAX_EXPANSION:
            return None
    return combos


def _mc_analyze(mi, root, what, lane_guard=()):
    """The analysis of one builder root: {builder, where, sites, instances, members [..], collapsed, undecidable [..], conflicts,
    notes}."""
    sites, extra, fns = _mc_closure(mi, root)
    # the independent count: a plain textual count of the mapping-constructing names in the bodies of the closure functions
    alt = "|".join(re.escape(n) for n in sorted(mi.leaf_names | set(_MC_REGISTRY_SOURCES), key=len, reverse=True))
    independent = 0
    for f in fns:
        b = f.body()
        if alt:
            independent += len(re.findall(r"\b(?:" + alt + r")\s*\(", b))
        independent += len(re.findall(r"\bProgramApiMapping\s+\w+\s*(?:;|=\s*\{\s*\}\s*;)", b))
    res = {"builder": root.name, "where": root.where(), "functions": [f.name for f in fns], "sites": len(sites), "instances": 0,
           "members": [], "collapsed": 0, "undecidable": [], "notes": [], "guards": [], "own_sites": len(sites),
           "independent_sites": independent}
    by_name = {}
    undec = {}

    def add_undec(src, off_where, reason, detail, n=1):
        key = (off_where, reason)
        file_, _, line = off_where.rpartition(":")
        name = "UNDECIDABLE:%s:%s:%s" % (file_, line, _mc_reason(reason))
        e = undec.setdefault(key, {"name": name, "file": file_, "line": int(line) if line.isdigit() else 0, "reason": _mc_reason(reason),
                                   "detail": detail, "n": 0})
        e["n"] += n
        res["instances"] += n

    for s in sites:
        # an #if that also encloses the KernelLane construction is the lane's own build guard (the lane does not exist without
        # it), not an extra condition on the member; a site under any further #if is conditional
        residual = tuple(g for g in s.preproc if g not in lane_guard)
        if residual:
            add_undec(s.src, s.where, "preprocessor_guard", "the site is under #if %s (the lane construction is under %s)" % (
                " && ".join(residual), " && ".join(lane_guard) or "no #if"))
            continue
        if s.runtime:
            add_undec(s.src, s.where, s.runtime[0], "the site runs only under: %s" % "; ".join(s.runtime))
            continue
        if s.kind == "registry":
            add_undec(s.src, s.where, "registry_rows", _mc_registry_detail(mi, s.args[0] if s.args else ""))
            continue
        combos = _mc_expand(mi, s)
        if combos is None:
            add_undec(s.src, s.where, "runtime_loop.expansion_over_%d" % _MC_MAX_EXPANSION, "literal loop nest too large")
            continue
        for binds, _trail in combos:
            fields, why = _mc_eval_site(mi, s, binds)
            member, why2 = (None, why) if fields is None else _mc_finalize(mi, fields)
            if member is None:
                add_undec(s.src, s.where, why2 or "runtime_value", "%s at %s: %s" % (s.callee or s.var or s.kind, s.where, why2))
                continue
            res["instances"] += 1
            prev = by_name.get(member["name"])
            member["where"] = [s.where]
            if prev is None:
                by_name[member["name"]] = member
            else:
                same = all(prev[k] == member[k] for k in ("revision", "caps", "numerics"))
                if same:
                    res["collapsed"] += 1
                    if s.where not in prev["where"]:
                        prev["where"].append(s.where)
                else:
                    prev["conflict"] = prev.get("conflict", []) + ["%s: revision %d caps %s numerics %s" % (
                        s.where, member["revision"], ",".join(member["caps"]) or "-", member["numerics"])]
    for where, reason, detail in extra:
        add_undec(root.src, where, reason, detail)
        res["sites"] += 1
    members = []
    for name, m in by_name.items():
        if m.get("conflict"):
            file_, _, line = m["where"][0].rpartition(":")
            k = 1 + len(m["conflict"])  # every instance of the conflicting name counts as an UNDECIDABLE instance
            res["instances"] -= k
            add_undec(root.src, m["where"][0], "conflicting_attributes", "%s is built with differing attributes: %s vs %s" % (
                name, "revision %d caps %s numerics %s" % (m["revision"], ",".join(m["caps"]) or "-", m["numerics"]),
                "; ".join(m["conflict"])), n=k)
            continue
        m["line"] = _mc_member_line(m)
        members.append(m)
    res["members"] = members
    res["undecidable"] = sorted(undec.values(), key=lambda e: (e["file"], e["line"], e["reason"]))
    res["numerics"] = dict((n, sum(1 for m in members if m["numerics"] == n)) for n in MC_NUMERICS)
    return res


# ---- guarded DeviceProfile fields ---------------------------------------------------------------------------------------
def _mc_function_body_at(code, pos):
    lo, hi = 0, len(code)
    while True:
        blk = _brace_containing(code, lo, hi, pos)
        if blk is None:
            return None
        start = max(code.rfind(";", 0, blk[0]), code.rfind("{", 0, blk[0]), code.rfind("}", 0, blk[0])) + 1
        header = code[start:blk[0]]
        if re.search(r"\)\s*(?:const|noexcept|override|final|mutable)?\s*$", header) and not re.match(
                r"\s*(?:if|for|while|switch|catch)\b", header):
            return blk[0] + 1, blk[1] - 1
        lo, hi = blk[0] + 1, blk[1] - 1


def _mc_profile_guards(mi, apis):
    """{api: [(where, guard text)]}: `<profile>.apis.push_back({"<api>", rev})` statements under a run-time condition or an #if."""
    out = {}
    if not apis:
        return out
    # every graph source (a backend's profile builder, e.g. AclGraphBackend.cpp, does not name ProgramApiMapping) and the provider files
    srcs = [mi.idx.source(rel) for rel in mi.idx.rels if "apis" in mi.idx.raw[rel]] + list(mi.provider_sources)
    for src in srcs:
        code = src.code
        if ".apis" not in code:
            continue
        for api in apis:
            if api not in code:
                continue
            for m in re.finditer(r"\bapis\s*\.\s*push_back\s*\(\s*\{\s*\"" + re.escape(api) + r"\"", code):
                guards = []
                pre = src.guard_at(m.start())
                if pre:
                    guards.append("#if " + " && ".join(pre))
                fb = _mc_function_body_at(code, m.start())
                if fb is not None:
                    conds, _stmt = _walk_conds(code, fb[0], fb[1], m.start(), (), None)
                    for text, pol in conds:
                        if text == _LOOP or collapse(text) in ("true", "1"):
                            continue
                        guards.append(("" if pol else "!") + "(" + collapse(text) + ")" if pol is not None else "loop")
                if _mc_brace_less_control(code, m.start()):
                    start = _mc_stmt_start_of_call(code, m.start())
                    cm = re.match(r"\s*if\s*\(", code[start:m.start()])
                    if cm:
                        ctext = collapse(code[start + cm.end():skip_balanced(code, start + cm.end() - 1) - 1])
                        if not any(ctext in collapse(g) for g in guards):
                            guards.append("(" + ctext + ")")
                if guards:
                    out.setdefault(api, []).append((src.where(m.start()), " && ".join(guards)))
    return out


# ---- the lanes ------------------------------------------------------------------------------------------------------------
_MC_KL_RE = re.compile(r"\bKernelLane\s*<\s*([\w:]+)\s*>\s+(\w+)\s*\{")


def _mc_kernel_lanes(idx):
    """{lane type: [(file, line, builder call text or None)]} of every `KernelLane<T> name{...}` construction."""
    out = {}
    for rel in idx.rels:
        if "KernelLane" not in idx.raw[rel]:
            continue
        src = idx.source(rel)
        for m in _MC_KL_RE.finditer(src.code):
            op = m.end() - 1
            _end, args = parse_call(src.code, op)
            arg4 = collapse(args[3]) if len(args) > 3 else None
            out.setdefault(m.group(1).split("::")[-1], []).append((src.where(m.start()), arg4, tuple(src.guard_at(m.start()))))
    return out


def _mc_lane_type_name(row):
    t = row.get("lane_type") or ""
    ids = re.findall(r"[A-Za-z_]\w*", t.split("<")[0])
    return ids[-1] if ids else ""


def read_mapped_calls(repo, rows=None, reader=None):
    """{"lanes": [per row record], "eager": [...], "conflicts": [...], "problems": [...], "totals": {...}} (see _mc_analyze)."""
    repo = os.path.abspath(repo)
    if rows is None:
        rows, _d = read_all_lane_fact_rows(repo)
    idx = reader.idx if reader is not None else _DefIndex(repo)
    mi = _mc_index(idx, repo)
    kls = _mc_kernel_lanes(idx)
    # roots
    root_names = set()
    plan = []
    for r in rows:
        tname = _mc_lane_type_name(r)
        cons = kls.get(tname)
        if r.get("lane_type") is None or not cons:
            plan.append((r, None, "no_kernel_lane_construction_found", "no `KernelLane<%s>` construction in libnd4j/include/graph" % tname, ()))
            continue
        builders = []
        for where, arg4, guard in cons:
            if arg4 is None:
                continue
            bm = re.match(r"(?:\w+::)*(\w+)\s*\(\s*\)$", arg4)
            builders.append((where, bm.group(1) if bm else None, arg4, guard))
        if not builders:
            plan.append((r, "-", "", "the KernelLane construction(s) at %s pass no mappings argument" % ", ".join(c[0] for c in cons), ()))
            continue
        names = sorted(set(b[1] for b in builders if b[1]))
        if len(names) != 1 or any(b[1] is None for b in builders):
            plan.append((r, None, "builder_not_a_call", "the mappings argument is not a call of a builder function: %s" % "; ".join(b[2] for b in builders), ()))
            continue
        root_names.add(names[0])
        plan.append((r, names[0], "", builders[0][0], builders[0][3]))
    # eager (registry) builders: non-leaf vector builders of the platform delegation-provider files
    eager_roots = []
    for src in mi.provider_sources:
        for name, defs in sorted(mi.fns.items()):
            for d in defs:
                if d.src is src and (d.ret_vec or any("ProgramApiMapping" in p[0] for p in d.params)):
                    eager_roots.append(d)
                    root_names.add(d.name)
    mi.classify_leaves(root_names)
    cache = {}
    lanes = []
    apis = set()
    for r, builder, why, where, lane_guard in plan:
        rec = {"engine": r["engine"], "lane": r["lane"], "lane_type": r["lane_type"], "role": r["role"], "builder": builder or "-",
               "builder_where": where if builder not in (None, "-") else "-", "sites": 0, "instances": 0, "members": [],
               "collapsed": 0, "undecidable": [], "guards": [], "numerics": dict((n, 0) for n in MC_NUMERICS),
               "note": where if builder == "-" else "", "lane_guard": list(lane_guard)}
        if builder is None:
            name = "UNDECIDABLE:%s:0:%s" % (r.get("region", "?").rpartition(":")[0] or "?", _mc_reason(why))
            rec["undecidable"].append({"name": name, "file": r.get("region", "?").rpartition(":")[0], "line": 0, "reason": _mc_reason(why),
                                       "detail": where, "n": 1})
            rec["sites"] = rec["instances"] = 1
        elif builder != "-":
            ckey = (builder, lane_guard)
            if ckey not in cache:
                root, rwhy = _mc_pick_def(mi, builder, None)
                if root is None:
                    defs = [d for d in mi.fns.get(builder, ())]
                    root = defs[0] if len(defs) == 1 else None
                if root is None:
                    cache[ckey] = None
                else:
                    cache[ckey] = _mc_analyze(mi, root, builder, lane_guard)
            a = cache[ckey]
            if a is None:
                rec["undecidable"].append({"name": "UNDECIDABLE:%s:0:builder_definition_not_found" % where.rpartition(":")[0],
                                           "file": where.rpartition(":")[0], "line": 0, "reason": "builder_definition_not_found",
                                           "detail": "no unique definition of %s in the graph sources" % builder, "n": 1})
                rec["sites"] = rec["instances"] = 1
            else:
                for k in ("sites", "instances", "collapsed", "own_sites", "independent_sites"):
                    rec[k] = a[k]
                rec["members"] = a["members"]
                rec["undecidable"] = a["undecidable"]
                rec["numerics"] = a["numerics"]
                rec["builder_where"] = a["where"]
                rec["functions"] = a["functions"]
                for m in a["members"]:
                    apis.add(m["api"])
        lanes.append(rec)
    guards = _mc_profile_guards(mi, sorted(apis))
    cap_names = mi.capabilities()
    problems = []
    for rec in lanes:
        for m in rec["members"]:
            err = _mc_parse_line(m["line"], cap_names)
            if err:
                problems.append("%s/%s %s: %s" % (rec["engine"], rec["lane"], m["name"], err))
        for m in rec["members"]:
            for where, text in guards.get(m["api"], ()):
                file_, _, line = where.rpartition(":")
                g = {"name": "UNDECIDABLE:%s:%s:%s" % (file_, line, _mc_reason(text)), "file": file_, "line": int(line),
                     "reason": _mc_reason(text), "detail": "DeviceProfile api field %s@%d (needed by %s) is pushed under: %s" % (
                         m["api"], m["revision"], m["name"], text), "guard": text, "member": m["name"]}
                if g["name"] not in [x["name"] for x in rec["guards"]]:
                    rec["guards"].append(g)
        # the count self-check: every site of the closure is either a member instance, a collapsed duplicate or an UNDECIDABLE instance
        n_undec = sum(u["n"] for u in rec["undecidable"])
        rec["check"] = rec["instances"] == len(rec["members"]) + rec["collapsed"] + n_undec
        if not rec["check"]:
            problems.append("%s/%s: instances %d != members %d + collapsed %d + undecidable %d" % (
                rec["engine"], rec["lane"], rec["instances"], len(rec["members"]), rec["collapsed"], n_undec))
        if rec.get("own_sites") is not None and rec["own_sites"] != rec["independent_sites"]:
            rec["check"] = False
            problems.append("%s/%s: the structural walk found %d mapping-constructing sites in the closure of %s, the independent "
                            "textual count found %d" % (rec["engine"], rec["lane"], rec["own_sites"], rec["builder"],
                                                        rec["independent_sites"]))
    cross = {}
    for rec in lanes:
        for m in rec["members"]:
            prev = cross.setdefault(m["name"], m)
            if prev is not m and any(prev[k] != m[k] for k in ("revision", "caps", "numerics")):
                problems.append("member %s has different attributes on two lanes: %s vs %s" % (m["name"], prev["line"], m["line"]))
    eager = []
    for d in eager_roots:
        a = _mc_analyze(mi, d, d.name, tuple(d.src.guard_at(d.start)))
        eager.append({"file": d.src.rel, "builder": d.name, "where": d.where(), "sites": a["sites"], "instances": a["instances"],
                      "members": a["members"], "collapsed": a["collapsed"], "undecidable": a["undecidable"], "numerics": a["numerics"]})
    return {"lanes": lanes, "eager": eager, "problems": problems, "capabilities": cap_names, "leaf_helpers": sorted(mi.leaf_names),
            "totals": {"lanes": len(lanes), "members": sum(len(l["members"]) for l in lanes),
                       "undecidable": sum(sum(u["n"] for u in l["undecidable"]) for l in lanes),
                       "guards": sum(len(l["guards"]) for l in lanes), "problems": len(problems)}}


def _mc_lane_label(rec):
    return rec["lane"].replace(" ", "")


def _mapped_call_lines(mc):
    """The text of the MAPPED_CALL section: per lane a header, the exact member lines, the named conditions, then the table."""
    out = []
    w = out.append
    for rec in mc["lanes"]:
        w("MAPPED_CALLS %s %s builder=%s %s sites=%d instances=%d members=%d collapsed=%d undecidable=%d guards=%d numerics=%s" % (
            rec["engine"], _mc_lane_label(rec), rec["builder"], rec["builder_where"], rec["sites"], rec["instances"],
            len(rec["members"]), rec["collapsed"], sum(u["n"] for u in rec["undecidable"]), len(rec["guards"]),
            ",".join("%s:%d" % (n, rec["numerics"][n]) for n in MC_NUMERICS)) + ((" note=" + rec["note"].replace(" ", "_")) if rec.get("note") else ""))
        for m in rec["members"]:
            w(m["line"])
        for u in rec["undecidable"] + rec["guards"]:
            w("LANE_CONDITION %s %s %s" % (rec["engine"], _mc_lane_label(rec), u["name"]))
            w("UNDECIDABLE_DETAIL %s %s x%d %s" % (rec["engine"], _mc_lane_label(rec), u.get("n", 1), u["detail"]))
    w("")
    w("| lane | builder | sites | instances | members | collapsed | UNDECIDABLE | guards | EXACT | APPROX_TRANSCENDENTAL | FLUSHES_SUBNORMALS | self-check |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rec in mc["lanes"]:
        w("| %s/%s | %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %s |" % (
            rec["engine"], _mc_lane_label(rec), rec["builder"], rec["sites"], rec["instances"], len(rec["members"]), rec["collapsed"],
            sum(u["n"] for u in rec["undecidable"]), len(rec["guards"]), rec["numerics"]["EXACT"],
            rec["numerics"]["APPROX_TRANSCENDENTAL"], rec["numerics"]["FLUSHES_SUBNORMALS"], "ok" if rec.get("check") else "FAIL"))
    w("")
    for e in mc["eager"]:
        w("EAGER_BUILDER %s %s %s instances=%d members=%d collapsed=%d undecidable=%d" % (
            e["file"], e["builder"], e["where"], e["instances"], len(e["members"]), e["collapsed"],
            sum(u["n"] for u in e["undecidable"])))
    for p in mc["problems"]:
        w("MAPPED_CALL_DRIFT %s" % p)
    t = mc["totals"]
    w("MAPPED_CALL_TOTAL lanes=%d members=%d undecidable=%d guards=%d" % (t["lanes"], t["members"], t["undecidable"], t["guards"]))
    w("MAPPED_CALL_DRIFT_TOTAL %d" % t["problems"])
    return out


def _mapped_call_json(mc):
    def strip(m):
        return dict((k, v) for k, v in m.items() if k != "conflict")
    return {"lanes": [{"engine": r["engine"], "lane": r["lane"], "lane_type": r["lane_type"], "role": r["role"], "builder": r["builder"],
                       "builder_where": r["builder_where"], "sites": r["sites"], "instances": r["instances"], "collapsed": r["collapsed"],
                       "numerics": r["numerics"], "check": r.get("check"), "members": [strip(m) for m in r["members"]],
                       "undecidable": r["undecidable"], "guards": r["guards"]} for r in mc["lanes"]],
            "eager": [{"file": e["file"], "builder": e["builder"], "where": e["where"], "instances": e["instances"],
                       "collapsed": e["collapsed"], "numerics": e["numerics"], "members": [strip(m) for m in e["members"]],
                       "undecidable": e["undecidable"]} for e in mc["eager"]],
            "problems": mc["problems"], "totals": mc["totals"], "capabilities": mc["capabilities"]}


# ---------------------------------------------------------------------------
# LANE FACTS v6: the GATE trait class (a read only by the catalog gate)
# ---------------------------------------------------------------------------
CLASS_GATE = "GATE"
_GATE_ROOT_RE = re.compile(r"^crossCheck(?:[A-Z_0-9]|$)")


def _is_gate_root(nd):
    """A catalog-gate function (crossCheck*, KernelSpecConsistency.cpp): it reads registry records to check the catalog; its
    verdict is neither a row admission nor an emission."""
    return nd.kind == "func" and bool(_GATE_ROOT_RE.match(nd.name))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# v7: CONTENT-KEYED RESULT CACHE
# ---------------------------------------------------------------------------
# The lane facts need ~10 s cold (every graph source is read, stripped and walked).  The result is a pure function of
#   (this file's own bytes, the bytes of every input file, the arguments that shape the output), so it is memoised on disk under
#   $DL4J_COVERAGE_SOURCE_CACHE (default $HOME/.cache/dl4j-coverage-source), never inside the repository.
# KEY      sha256 over: the cache format, the Python major.minor, the product name, the absolute repo path, the arguments, the
#          sha256 of THIS FILE's bytes (read when the module was loaded, never at the first cached call; every cache read and write
#          re-stats the file, and a process whose file is no longer the one it loaded does not use the cache: see
#          _take_self_identity), and the sorted list of (repo-relative path, sha256 of the content) of EVERY input file the
#          reader can read: libnd4j/include/graph/** (_LF_EXTS), libnd4j/include/ops/declarable/platform/** (.cpp .cu .mm .h),
#          libnd4j/include/array/DataTypeUtils.h and (h-join-tooling T2) the chip build files libnd4j/CMakeLists.txt and
#          libnd4j/cmake/*.cmake that decide the value nativeArtifactFoldOrder() takes per chip.  Content, never mtime: an edit that
#          keeps the size and the mtime is a different key.
# VALUE    a pickle of builtins only (dict / list / tuple / str / int / bool / None), loaded through an Unpickler that refuses every
#          global, so an entry can never execute code or depend on the module name this file was loaded under.  The entry carries
#          its own key and a digest of its payload; a reader returns a value only when both match.
# WRITES   a temp file in the cache directory, then os.replace: a reader sees the old entry or the new one, never half of one.
#          A corrupt / foreign / unreadable entry is a miss and is recomputed.  An unwritable cache directory is a warning on
#          stderr and the result is computed without the cache.
# SAFETY   the inputs are hashed again after the computation; if any changed (a peer edited the tree meanwhile) or the
#          computation read a file outside the enumerated input set, the result is returned but NOT stored.
import hashlib
import pickle

CACHE_FORMAT = 1
CACHE_ENV_DIR = "DL4J_COVERAGE_SOURCE_CACHE"
CACHE_ENV_OFF = "DL4J_COVERAGE_SOURCE_NO_CACHE"
_CACHE_KEEP = 24
_CACHE_MAGIC = b"DL4JCOVSRC-CACHE\x01\n"
_PLATFORM_EXTS = (".cpp", ".cu", ".mm", ".h")
CACHE_EVENTS = []         # ("hit" | "miss" | "store" | "skip-store" | "corrupt" | "off" | "warn", product, detail): for tests
_CACHE_WARNED = set()
_READ_LOG = None          # a set of absolute paths while a cached computation runs: every input file the reader opens
_IN_CACHED = False


def _note_read(path):
    if _READ_LOG is not None:
        _READ_LOG.add(os.path.normpath(path))


def _cache_warn(msg):
    if msg not in _CACHE_WARNED:
        _CACHE_WARNED.add(msg)
        sys.stderr.write("coverage_source: result cache: %s (computing without it)\n" % msg)
    CACHE_EVENTS.append(("warn", "", msg))


def cache_dir():
    d = os.environ.get(CACHE_ENV_DIR)
    if not d:
        d = os.path.join(os.path.expanduser("~"), ".cache", "dl4j-coverage-source")
    return d


def _cache_wanted(use_cache):
    if use_cache is not None:
        return bool(use_cache)
    return os.environ.get(CACHE_ENV_OFF, "").strip().lower() not in ("1", "true", "yes", "on")


def _self_digest():
    """sha256 of this reader's own source bytes AS THEY WERE WHEN THE MODULE WAS LOADED (taken once, at module level; None when
    they could not be read then: the cache is not used)."""
    return _SELF_DIGEST


def _self_identity_problem():
    """None while the running code is the file this process hashed at load; otherwise the reason this process must neither read nor
    write the cache.  Re-stats the file on every call (the cost is one stat)."""
    if _SELF_DIGEST is None or _SELF_STAT is None:
        return _SELF_WHY or "the reader's own source was not hashed at load"
    try:
        st = os.stat(_SELF_FILE)
    except OSError as e:
        return "the reader's own file cannot be stat'ed now (%s)" % e
    cur = (st.st_ino, st.st_size, st.st_mtime_ns)
    if cur != _SELF_STAT:
        return ("the reader's own file is no longer the one this process loaded (st_ino/st_size/st_mtime_ns %s at load, %s now), "
                "so the code in memory is not the code the cache key names" % (_SELF_STAT, cur))
    return None


def _cache_identity_gate(product, what):
    """True when `what` ("read" | "write") may touch the cache.  Otherwise records ("off", product, reason) and warns once."""
    why = _self_identity_problem()
    if why is None:
        return True
    CACHE_EVENTS.append(("off", product, "no cache %s: %s" % (what, why)))
    _cache_warn(why)
    return False


def reader_input_files(repo):
    """[(repo-relative path, absolute path)] sorted by path: the exact set of files this reader can read.  The walks are the
    readers' own (_DefIndex / scan_graph_facts: graph sources by _LF_EXTS; _MapIndex: the platform provider files), plus
    DataTypeUtils.h and DataType.h (read_coverage_dtypes), which are always listed (a missing one is part of the key)."""
    repo = os.path.abspath(repo)
    found = {}
    for rel_root, exts in ((GRAPH_REL, _LF_EXTS), (_MC_PLATFORM_DIR, _PLATFORM_EXTS)):
        root = os.path.join(repo, rel_root)
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.endswith(exts):
                    path = os.path.join(dirpath, fn)
                    found[os.path.relpath(path, repo).replace(os.sep, "/")] = path
    found[DTU_REPO_REL] = os.path.join(repo, DTU_REPO_REL)
    found[DATATYPE_REPO_REL] = os.path.join(repo, DATATYPE_REPO_REL)
    # the chip build files read_chip_stamps reads (the value nativeArtifactFoldOrder() takes in each chip's artifact, T2): the top
    # CMakeLists.txt, listed whether or not it exists (a missing one is part of the key), and every libnd4j/cmake/*.cmake
    found[CMAKE_TOP_REL] = os.path.join(repo, CMAKE_TOP_REL)
    modules = os.path.join(repo, CMAKE_MODULES_REL)
    if os.path.isdir(modules):
        for fn in sorted(os.listdir(modules)):
            if fn.endswith(".cmake"):
                found["%s/%s" % (CMAKE_MODULES_REL, fn)] = os.path.join(modules, fn)
    return sorted(found.items())


def _hash_inputs(repo):
    """[(rel, sha256 hex of the bytes | '-' not a file | '!' unreadable)] for reader_input_files(repo)."""
    out = []
    for rel, path in reader_input_files(repo):
        if not os.path.isfile(path):
            out.append((rel, "-"))
            continue
        try:
            with open(path, "rb") as f:
                out.append((rel, hashlib.sha256(f.read()).hexdigest()))
        except OSError:
            out.append((rel, "!"))
    return out


def _cache_key(repo, product, args, listing, self_digest):
    h = hashlib.sha256()
    for part in ("dl4j-coverage-source", str(CACHE_FORMAT), "py%d.%d" % sys.version_info[:2], product, repr(args),
                 os.path.abspath(repo), self_digest):
        h.update(part.encode("utf-8", "replace"))
        h.update(b"\0")
    for rel, d in listing:
        h.update(rel.encode("utf-8", "replace"))
        h.update(b"\0")
        h.update(d.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


class _BuiltinsOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("cache entries may not name a global (%s.%s)" % (module, name))


def _cache_entry_path(d, product, key):
    return os.path.join(d, "%s-%s.cov" % (product, key))


def _cache_load(d, product, key):
    """(value, loaded) stored for (product, key) -- `loaded` is the sorted list of the SourceCache keys the computation had loaded --
    or the sentinel _MISS when there is none / it is not valid."""
    if not _cache_identity_gate(product, "read"):
        return _MISS
    path = _cache_entry_path(d, product, key)
    try:
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            if hasattr(os, "getuid") and (st.st_uid != os.getuid() or (st.st_mode & 0o022)):
                CACHE_EVENTS.append(("corrupt", product, "entry owned by another user or writable by others: ignored"))
                return _MISS
            blob = f.read()
    except FileNotFoundError:
        return _MISS
    except OSError as e:
        CACHE_EVENTS.append(("corrupt", product, "unreadable: %s" % e))
        return _MISS
    try:
        if not blob.startswith(_CACHE_MAGIC):
            raise ValueError("bad magic")
        rest = blob[len(_CACHE_MAGIC):]
        k, dig, payload = rest.split(b"\n", 2)
        if k.decode("ascii") != key:
            raise ValueError("entry key does not match")
        if hashlib.sha256(payload).hexdigest() != dig.decode("ascii"):
            raise ValueError("payload digest does not match")
        rec = _BuiltinsOnlyUnpickler(_io.BytesIO(payload)).load()
        if (not isinstance(rec, dict) or rec.get("format") != CACHE_FORMAT or rec.get("product") != product
                or rec.get("key") != key or "value" not in rec):
            raise ValueError("entry header does not match")
        loaded = rec.get("loaded")
        if not isinstance(loaded, list) or not all(isinstance(x, str) for x in loaded):
            raise ValueError("entry has no list of loaded sources")
        return rec["value"], loaded
    except Exception as e:  # noqa: BLE001 (any damage at all is a miss)
        CACHE_EVENTS.append(("corrupt", product, "%s: %s" % (type(e).__name__, e)))
        return _MISS


def _cache_store(d, product, key, value, loaded=()):
    """Write the entry atomically; False (and a warning) when the directory cannot be written or the value is not builtins, and
    False (an "off" event) when the reader's file is no longer the one this process loaded: the key would name the wrong code."""
    if not _cache_identity_gate(product, "write"):
        return False
    try:
        loaded = list(loaded)
        payload = pickle.dumps({"format": CACHE_FORMAT, "product": product, "key": key, "value": value, "loaded": loaded}, protocol=4)
        back = _BuiltinsOnlyUnpickler(_io.BytesIO(payload)).load()
        if back.get("value") != value or back.get("loaded") != loaded:
            raise ValueError("value does not survive a round trip")
    except Exception as e:  # noqa: BLE001
        _cache_warn("%s is not cacheable (%s: %s)" % (product, type(e).__name__, e))
        return False
    blob = _CACHE_MAGIC + key.encode("ascii") + b"\n" + hashlib.sha256(payload).hexdigest().encode("ascii") + b"\n" + payload
    tmp = None
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".cov", dir=d)
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        os.replace(tmp, _cache_entry_path(d, product, key))
        tmp = None
    except OSError as e:
        _cache_warn("cannot write %s (%s)" % (d, e))
        return False
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    CACHE_EVENTS.append(("store", product, key))
    _cache_prune(d)
    return True


def _cache_prune(d):
    """Keep the newest _CACHE_KEEP entries; drop temp files left by a killed writer (older than an hour)."""
    try:
        import time as _t
        now = _t.time()
        ents = []
        for fn in os.listdir(d):
            p = os.path.join(d, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if fn.startswith(".tmp-") and now - st.st_mtime > 3600:
                os.unlink(p)
            elif fn.endswith(".cov") and not fn.startswith(".tmp-"):
                ents.append((st.st_mtime, p))
        ents.sort(reverse=True)
        for _m, p in ents[_CACHE_KEEP:]:
            os.unlink(p)
    except OSError:
        pass


_MISS = object()
_PATCH_SKIP = frozenset(("_READ_LOG", "_IN_CACHED", "_BASE_MODS", "_BASE_CLASSES"))


def _snapshot_bindings():
    """(module-level name -> object, class name -> {attribute -> object}) as the module defined them.  Taken once, at the end of
    the module body."""
    g = globals()
    mods = {}
    classes = {}
    for k, v in list(g.items()):
        if k in _PATCH_SKIP or k.startswith("__"):
            continue
        mods[k] = v
        if isinstance(v, type) and getattr(v, "__module__", None) == g.get("__name__"):
            classes[k] = dict(vars(v))
    return mods, classes


def _bindings_replaced():
    """The first module-level name (or class attribute) that something rebound since the module was defined, else None.  A
    harness that replaces a reader function (to feed the CLI fake rows, say) changes what the computation IS without changing
    the key, so a cached result would answer for the wrong computation: such a call neither reads nor writes the cache.
    (Mutating a module-level container in place is not seen; use --no-cache for that.)"""
    g = globals()
    for k, v in _BASE_MODS.items():
        if g.get(k, _MISS) is not v:
            return k
    for k, attrs in _BASE_CLASSES.items():
        cur = vars(g[k]) if isinstance(g.get(k), type) else {}
        for n, a in attrs.items():
            if cur.get(n, _MISS) is not a:
                return "%s.%s" % (k, n)
    return None


def _drop_process_caches(repo):
    """Forget everything this process cached about `repo` (SourceFiles, facts, reduce rules, call graph, ...).  A computation whose
    result is going to be stored under the CONTENT key of the files on disk must read those files, not an earlier read of them
    (the readers' per-process caches are keyed by the repo path only)."""
    key = os.path.abspath(repo)
    old = _CACHES.pop(key, None)
    for d in (_FACTS_CACHE, _RULES_CACHE, _GRAPH_SCAN_CACHE, _CHUNK_EXPR, _CALL_INDEX_CACHE, _FIRST_READ_CACHE):
        d.pop(key, None)
    if old is not None:
        # the set of files this process has loaded for the repo is an observable (the join's `inputs` lists it): keep it
        fresh = _cache(key)
        fresh.files.replayed.update(old.files)


def _cached_products(repo, product, args, compute, use_cache=None, extras=None):
    """compute() memoised under the content key of (product, args, repo, reader source, every input file).  `extras(value)`
    may name further (product, args, value) entries the same computation yields; they are stored under their own keys."""
    global _READ_LOG, _IN_CACHED
    if _IN_CACHED:
        return compute()
    if len(CACHE_EVENTS) > 4000:
        del CACHE_EVENTS[:2000]        # the event log is for tests; a long-lived process must not grow it without bound
    why = _bindings_replaced()
    if why is not None:
        CACHE_EVENTS.append(("off", product, "module binding replaced: %s" % why))
        return compute()
    if not _cache_wanted(use_cache):
        CACHE_EVENTS.append(("off", product, ""))
        _drop_process_caches(repo)     # "from the sources": not from an earlier read of them by this process
        return compute()
    if not _cache_identity_gate(product, "read"):      # v9 fix 3: the running code is not the file that was hashed at load
        return compute()
    me = _self_digest()
    repo = os.path.abspath(repo)
    d = cache_dir()
    try:
        listing = _hash_inputs(repo)
    except OSError as e:
        _cache_warn("the inputs cannot be listed (%s)" % e)
        return compute()
    key = _cache_key(repo, product, args, listing, me)
    got = _cache_load(d, product, key)
    if got is not _MISS:
        CACHE_EVENTS.append(("hit", product, key))
        # the result stands for reading these sources: list them in this process's SourceCache (loaded for real only on first use)
        _cache(repo).files.replayed.update(got[1])
        return got[0]
    CACHE_EVENTS.append(("miss", product, key))
    _drop_process_caches(repo)
    _IN_CACHED = True
    _READ_LOG = set()
    try:
        value = compute()
        reads = _READ_LOG
    finally:
        _IN_CACHED = False
        _READ_LOG = None
    enumerated = set(os.path.normpath(p) for _rel, p in reader_input_files(repo))
    outside = sorted(r for r in reads if r not in enumerated)
    if outside:
        CACHE_EVENTS.append(("skip-store", product, "read outside the input set: %s" % ", ".join(outside[:3])))
        _cache_warn("the computation read files outside the enumerated input set (%s); result not stored" % outside[0])
        return value
    try:
        after = _hash_inputs(repo)
    except OSError:
        after = None
    if after != listing:
        CACHE_EVENTS.append(("skip-store", product, "an input file changed while the result was computed"))
        return value
    loaded = sorted(_cache(repo).files)
    _cache_store(d, product, key, value, loaded)
    if extras is not None:
        for p2, a2, v2 in extras(value):
            _cache_store(d, p2, _cache_key(repo, p2, a2, listing, me), v2, loaded)
    return value


class _LoadedFiles(dict):
    """SourceCache.files: rel -> SourceFile of the sources this process loaded.  `replayed` names further sources a cached result
    was computed from (a result-cache hit read none of them): iteration lists them after the real keys (the join's `inputs`
    reads the keys), a lookup (`rel in files`, `cache.get(rel)`) still loads one for real, on first use, as before."""

    def __init__(self):
        dict.__init__(self)
        self.replayed = set()

    def __iter__(self):
        for k in dict.__iter__(self):
            yield k
        for k in sorted(r for r in self.replayed if not dict.__contains__(self, r)):
            yield k

    def keys(self):
        return list(iter(self))


# ---- cached products ---------------------------------------------------------------------------------------------------
def _read_all_lane_admission_uncached(repo):
    rows, _digest = read_all_lane_fact_rows(repo)
    return dict((e, p[0]) for e, p in _admission_summaries(rows).items())


def read_all_lane_admission(repo, cache=None):
    """{engine: admission summary} of the registered admission lane types.  v7: memoised on disk by content (see above);
    cache=False (or DL4J_COVERAGE_SOURCE_NO_CACHE=1) computes it from the sources every time."""
    repo = os.path.abspath(repo)
    return _cached_products(repo, "admission", (), lambda: _read_all_lane_admission_uncached(repo), cache)


def _compute_lane_facts_bundle(repo):
    """Everything the lane-facts CLI writes, as plain data: the text, the rows JSON payload, the admission JSON payload and the
    --check-declarations / --check-twins lines and verdicts."""
    rows, digest = read_all_lane_fact_rows(repo)
    checks = read_declaration_checks(repo, rows)
    text = render_lane_facts(repo, rows, digest, checks)
    rows_json = _rows_json(rows, digest)
    rows_json["mapped_calls"] = _mapped_call_json(checks["mapped"])
    adm = dict((e, p[0]) for e, p in _admission_summaries(rows).items())
    admission_json = dict(adm)
    vocab, _n_enum = read_lane_vocabulary(repo, rows)
    admission_json["vocabulary"] = vocab
    admission_json["mapped_calls"] = _mapped_call_json(checks["mapped"])
    admission_json["trait_classification"] = dict(
        (t["name"], {"class": t["klass"], "kind": t["kind"], "fact": t.get("fact"), "stated_by": t["stated_by"],
                     "admission_read": t["adm_site"], "path": t["klass_path"], "why": t["klass_why"],
                     "reads": t["reads"], "sites": [dict((k, s[k]) for k in ("where", "node", "klass", "path", "why"))
                                                  for s in t["sites"]]})
        for t in checks["sweep"]["traits"])
    totals = checks["totals"]
    decl = []
    for k in ("TWIN_DRIFT", "POLICY_DRIFT", "INVARIANT_DRIFT", "UNSTATED_TRAIT", "MAPPED_CALL_DRIFT"):
        decl.append("%s_TOTAL %d" % (k, totals[k]))
    decl.append("EMISSION_ONLY_TRAIT_TOTAL %d (informational, not a failing total)" % len(checks.get("emission_only", ())))
    decl.append("GATE_TRAIT_TOTAL %d (informational, not a failing total)" % len(checks.get("gate", ())))
    for line in _mapped_call_lines(checks["mapped"]):
        if line.startswith(("|", "MAPPED_CALL_DRIFT ", "MAPPED_CALL_TOTAL", "EAGER_BUILDER")):
            decl.append(line)
    return {"text": text, "rows_json": rows_json, "admission": adm, "admission_json": admission_json,
            "decl_stderr": decl, "decl_failing": bool(any(totals.values())), "twin_total": len(checks["twin"])}


def _lane_facts_bundle(repo, cache=None):
    repo = os.path.abspath(repo)
    return _cached_products(repo, "lane-facts", (), lambda: _compute_lane_facts_bundle(repo), cache,
                            extras=lambda v: [("admission", (), v["admission"])])


def read_all_lane_facts(repo, cache=None):
    """{engine: {lane label: {fact: (verdict, detail, "file:line")}}}.  v7: memoised on disk by content, like
    read_all_lane_admission."""
    repo = os.path.abspath(repo)
    return _cached_products(repo, "all-lane-facts", (), lambda: _read_all_lane_facts_uncached(repo), cache)


def _atomic_write(path, text):
    path = os.path.abspath(path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def default_repo():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", ".."))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Source-only backend lane coverage reader")
    ap.add_argument("--repo", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_lanes = sub.add_parser("lanes", help="render the lane x primitive tables")
    p_lanes.add_argument("--out")
    p_lanes.add_argument("--json")
    p_lanes.add_argument("--repo", dest="repo_sub", default=None)
    p_cmp = sub.add_parser("compare", help="compare against native PRIMITIVE_DECL lines or a census JSON")
    p_cmp.add_argument("--decl", required=True)
    p_cmp.add_argument("--repo", dest="repo_sub", default=None)
    p_lf = sub.add_parser("lane-facts", help="render the lane x fact table (twenty-one lane facts read from the lane C++ types, the registered "
                                                      "admission type per engine, twin / policy / invariant drift, the admission-read "
                                                      "trait sweep, the fact vocabulary)")
    p_lf.add_argument("--out")
    p_lf.add_argument("--json")
    p_lf.add_argument("--admission-json", dest="admission_json", help="write the per-engine admission summaries "
                      "(read_all_lane_admission) and the fact vocabulary (key \"vocabulary\") as JSON (sorted keys, indent 1)")
    p_lf.add_argument("--check-twins", dest="check_twins", action="store_true",
                      help="exit 1 when the twin-drift total is above 0 (after writing the outputs)")
    p_lf.add_argument("--check-declarations", dest="check_declarations", action="store_true",
                      help="run TWIN_DRIFT, POLICY_DRIFT, INVARIANT_DRIFT, UNSTATED_TRAIT and the v6 MAPPED_CALL self-check "
                           "together (the per-lane member table goes to stderr); exit 1 when any total "
                           "is above 0 (after writing the outputs; the totals go to stderr). v5: an admission-read trait is "
                           "classified ADMISSION (stated as a TRAIT_ fact), EMISSION_ONLY (listed, never a failing total) or "
                           "UNDECIDABLE (the only class UNSTATED_TRAIT counts)")
    p_lf.add_argument("--repo", dest="repo_sub", default=None)
    ap.add_argument("--no-cache", dest="no_cache", action="store_true",
                    help="compute from the sources; do not read or write the result cache (%s)" % CACHE_ENV_DIR)
    for p in (p_lanes, p_cmp, p_lf):
        p.add_argument("--no-cache", dest="no_cache_sub", action="store_true", help="same as the global --no-cache")
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo_sub or args.repo or default_repo())
    if args.cmd == "lane-facts":
        bundle = _lane_facts_bundle(repo, False if (args.no_cache or args.no_cache_sub) else None)
        if args.out:
            _atomic_write(args.out, bundle["text"])
        else:
            print(bundle["text"])
        if args.json:
            _atomic_write(args.json, json.dumps(bundle["rows_json"], indent=1) + "\n")
        if args.admission_json:
            _atomic_write(args.admission_json, json.dumps(bundle["admission_json"], sort_keys=True, indent=1) + "\n")
        if args.check_declarations:
            for line in bundle["decl_stderr"]:
                sys.stderr.write(line + "\n")
            if bundle["decl_failing"]:
                return 1
        if args.check_twins:
            sys.stderr.write("TWIN_DRIFT_TOTAL %d\n" % bundle["twin_total"])
            if bundle["twin_total"]:
                return 1
        return 0
    if args.cmd == "lanes":
        if not args.out and not args.json:
            ap.error("lanes needs --out and/or --json")
        facts = read_facts(repo)
        lanes = read_all_lanes(repo)
        if args.out:
            _atomic_write(args.out, render_lanes(facts, lanes))
        if args.json:
            payload = {"universe": {"expr": facts.expr, "tensor": facts.tensor, "monoid": facts.monoid},
                       "engines": facts.engines, "lanes": lanes}
            _atomic_write(args.json, json.dumps(payload, indent=1, sort_keys=False) + "\n")
        return 0
    with open(args.decl, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    print(compare_decl(repo, text))
    return 0


_BASE_MODS, _BASE_CLASSES = _snapshot_bindings()


if __name__ == "__main__":
    sys.exit(main())
