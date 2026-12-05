#!/usr/bin/env python3
"""Delegation half of the declared coverage join (ADR-0151 section 7), read from C++ source text.

A delegation backend covers a row when one of its ProgramApiMapping entries (KernelTemplates.h)
names the row's central region key and the row's types fall inside the mapping's computeTypes /
storageTypes. The mapping is a declaration; reading it needs neither the vendor library nor a
compiler nor a built artifact. This module reads the declarations from the source text alone.

How the text is read. The registration functions and the shared mapping builders are ordinary C++
that fills vectors of ProgramApiMapping. The reader indexes every function, constant, enum and
struct of the scanned directories, then evaluates the registration entry points with a small
C++-subset evaluator: declarations, assignments, range and counted loops, if / switch, ternaries,
lambdas, function pointers, aggregate and braced initialisers, vector / string methods, enum
ordinals and calls into the indexed functions (builders in kernelspec/impl/*RegionMapping.cpp
included, so a builder's default argument or helper-derived type list is followed to the vector it
fills). A value that depends on a run-time fact evaluates to an unknown that carries a named
condition:
  HOST_ISA:<comparison><isa>     the CPU instruction set (oneDNN's oneDnnIsaComputes)
  DEVICE_CAPABILITY:<query>      a vendor runtime / device query
  DEVICE_PROFILE:<member>        a DeviceProfile field
  BUILD:<preprocessor condition> a compile-time switch (selective rendering, SDK version)
  NOT:<condition>                the complement branch of one of the above
A mapping built from such a value is still listed. Its typeConditions carry the conditions; when the
condition decides which types the mapping has, computeTypes / storageTypes are null.
null with an empty typeConditions is a declaration that states no list at all (an empty
vector in ProgramApiMapping is the unrestricted list: RowDispatch.cpp checks
`!computeTypes.empty() && !contains`).

Where a mapping came from (v13). Each record states the origin of THAT mapping, never of another one:
  source              the push (push_back / emplace_back / insert) that listed this mapping, file:line. A by-value copy
                      of a listed mapping (a range-for variable, a by-value parameter, a declaration initialised from
                      a name) is a new mapping: it is listed where the copy is, not where the original was.
  registrar           file:line of the definition of the function whose body listed it (registrarFunction: its name)
  builder             file:line of the definition of the outermost function that returned the mapping value
                      (builderFunction: its name); builderChain: every function that returned it from the one that
                      created it outward ("name file:line"); builtAt: the statement that created it
A consumer that reports a mapping (coverage_join.py: NEVER_RESOLVES / UNDECIDABLE) reports these, so a record names its own
push site and builder, not the first mapping's of the same function.

CLI:
  read --out <json> [--md <markdown>]   write the inventory (format coverage-delegation/1)
  check --runtime <log>                 compare the inventory with the runtime lines of a census log
  selftest                              run coverage_delegation_fixture.py
"""
import argparse
import bisect
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FORMAT = "coverage-delegation/1"

SCAN_DIRS = ["libnd4j/include/graph/kernelspec", "libnd4j/include/graph/cpu", "libnd4j/include/graph/tpu",
             "libnd4j/include/ops/declarable/platform"]
SCAN_FILES = ["libnd4j/include/array/DataType.h", "libnd4j/include/array/DataTypeUtils.h",
              "libnd4j/include/array/impl/DataTypeUtils.cpp", "libnd4j/include/ops/declarable/helpers/matmul.h"]
SUFFIXES = {".cpp", ".cu", ".h", ".hpp", ".mm", ".cc", ".cuh"}
SHARED_BUILDER_DIR = "libnd4j/include/graph/kernelspec/"
ENGINE_HEADER = "libnd4j/include/graph/kernelspec/KernelExprEmitter.h"

# (the mapping fields that make up a ProgramApiMapping, in declaration order of KernelTemplates.h
# are read from the source; these are only the defaults a default-constructed mapping holds)
MAPPING_TYPE = "ProgramApiMapping"
BUILTIN_STRUCTS = {"pair": ["first", "second"], "tuple": ["first", "second", "third"]}
TYPE_WORDS = {"int", "long", "short", "char", "bool", "float", "double", "unsigned", "signed", "size_t", "ssize_t",
              "int8_t", "int16_t", "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "LongType",
              "Nd4jLong", "auto", "void"}
DECL_QUALIFIERS = {"const", "static", "constexpr", "volatile", "inline", "thread_local", "extern", "mutable",
                   "register", "typename"}
KEYWORDS = {"if", "for", "while", "switch", "return", "else", "do", "case", "default", "break", "continue", "goto",
            "try", "catch", "throw", "sizeof", "new", "delete", "namespace", "struct", "class", "enum", "union",
            "using", "typedef", "template", "operator", "static_assert", "decltype", "alignof"}
ASSIGN_OPS = {"=", "+=", "-=", "*=", "/=", "%=", "|=", "&=", "^="}
BIN_PREC = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7,
            "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}
STEP_BUDGET = 6_000_000
MAX_DEPTH = 90
LOOP_CAP = 4096


# ---------------------------------------------------------------------------------------------
# lexer with preprocessor guards
# ---------------------------------------------------------------------------------------------
class Tok:
    __slots__ = ("t", "line", "g", "kind")

    def __init__(self, t, line, g, kind):
        self.t = t
        self.line = line
        self.g = g
        self.kind = kind


MASTER = re.compile(
    r'''(?P<raw>(?:u8|u|U|L)?R"(?P<d>[^\s()\\"]{0,16})\(.*?\)(?P=d)")'''
    r'''|(?P<lc>//[^\n]*)'''
    r'''|(?P<bc>/\*.*?\*/)'''
    r'''|(?P<str>(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*")'''
    r'''|(?P<chr>'(?:\\.|[^'\\\n])*')'''
    r'''|(?P<num>0[xX][0-9a-fA-F']+[uUlLzZ]*|(?:\d[\d']*\.?[\d']*|\.\d[\d']*)(?:[eE][+-]?\d+)?[fFuUlL]*)'''
    r'''|(?P<id>[A-Za-z_]\w*)'''
    r'''|(?P<op>::|->|\.\.\.|[<>=!]=|&&|\|\||\+\+|--|[-+*/%&|^]=|\S)''', re.S)
COMMENTS = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
TYPE_SWITCH = re.compile(r"defined\(HAS_[A-Z0-9_]+\)")
# Fields whose right-hand side is never evaluated.  v12 (D1): constraints, attributes, capabilities and contracts DECIDE
# whether a mapping resolves for a call (KernelTemplates.h ProgramApiMapping; resolveAgainstMapping), so they are read.
# operands / results (and variadicOperands / variadicResults) stay unread: they are the ordinal permutation between the
# API's operand order and the region's, which binds the call's operands and changes no coverage fact.
SKIP_FIELDS = {"operands", "results"}
NAMESPACE_MACRO = re.compile(r"^SD_\w*NAMESPACE_(?:BEGIN|END)$")
INCLUDE_GUARD = re.compile(r"[A-Z0-9_]+_(?:H|HPP|H_|HPP_|HH|CUH)$")


def _norm(expr):
    return re.sub(r"\s+", " ", expr).strip()


class _GuardFrame:
    __slots__ = ("prev", "cur", "ignored")

    def __init__(self, cur, ignored):
        self.prev = []
        self.cur = cur
        self.ignored = ignored

    def effective(self):
        if self.cur is None:
            parts = ["!(%s)" % p for p in self.prev]
        else:
            parts = ["!(%s)" % p for p in self.prev] + [self.cur]
        return " && ".join(parts)


def lex(text):
    """Tokens of one file; every token carries the tuple of preprocessor conditions it sits under.
    Include guards are ignored and `#if 0` text is dropped."""
    starts = [0] + [m.end() for m in re.finditer("\n", text)]
    toks = []
    stack = []
    guard = ()
    dead = 0
    pos = 0
    n = len(text)

    def refresh():
        nonlocal guard, dead
        parts = []
        dead = 0
        for frame in stack:
            if frame.ignored:
                continue
            # HAS_<TYPE> are the selective-rendering type switches: every one is taken as defined, so the
            # inventory describes the all-types build (a build that renders fewer types narrows native, not
            # the vendor's declaration).
            eff = TYPE_SWITCH.sub("1", frame.effective())
            if eff in ("0", "!(1)"):
                dead += 1
            elif eff in ("1", "!(0)"):
                continue
            else:
                parts.append(eff)
        guard = tuple(parts)

    while pos < n:
        m = MASTER.search(text, pos)
        if m is None:
            break
        kind = m.lastgroup
        if kind == "d":
            kind = "raw"
        tx = m.group()
        pos = m.end()
        if kind in ("lc", "bc"):
            continue
        line = bisect.bisect_right(starts, m.start())
        if kind == "op" and tx == "#" and text[starts[line - 1]:m.start()].strip() == "":
            end = text.find("\n", m.start())
            while end != -1 and text[end - 1] == "\\":
                end = text.find("\n", end + 1)
            if end == -1:
                end = n
            directive = COMMENTS.sub(" ", text[m.start():end].replace("\\\n", " "))
            pos = end
            dm = re.match(r"#\s*(\w+)\s*(.*)", directive, re.S)
            if dm is None:
                continue
            name, rest = dm.group(1), _norm(dm.group(2))
            if name in ("if", "ifdef", "ifndef"):
                if name == "ifdef":
                    cur = "defined(%s)" % rest.split()[0] if rest else "defined()"
                elif name == "ifndef":
                    macro = rest.split()[0] if rest else ""
                    cur = "!defined(%s)" % macro
                else:
                    cur = rest
                ignored = name == "ifndef" and bool(INCLUDE_GUARD.match(rest.split()[0] if rest else ""))
                stack.append(_GuardFrame(cur, ignored))
                refresh()
            elif name == "elif" and stack:
                stack[-1].prev.append(stack[-1].cur if stack[-1].cur is not None else "1")
                stack[-1].cur = rest
                refresh()
            elif name == "else" and stack:
                stack[-1].prev.append(stack[-1].cur if stack[-1].cur is not None else "1")
                stack[-1].cur = None
                refresh()
            elif name == "endif" and stack:
                stack.pop()
                refresh()
            continue
        if dead:
            continue
        if kind == "raw":
            kind = "str"
        toks.append(Tok(tx, line, guard, kind))
    return toks


def match_pairs(toks):
    pair = {}
    stack = []
    opens = {"(": ")", "[": "]", "{": "}"}
    for i, tok in enumerate(toks):
        if tok.kind != "op":
            continue
        t = tok.t
        if t in opens:
            stack.append(i)
        elif t in (")", "]", "}") and stack:
            j = stack.pop()
            pair[j] = i
            pair[i] = j
    return pair


def unquote(tx):
    body = tx[tx.index('"') + 1:-1]
    out = []
    i = 0
    esc = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'"}
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            out.append(esc.get(body[i + 1], body[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# corpus index: functions, constants, enums, structs
# ---------------------------------------------------------------------------------------------
class Param:
    __slots__ = ("name", "byref", "default", "type_text")

    def __init__(self, name, byref, default, type_text):
        self.name = name
        self.byref = byref
        self.default = default  # (a, b) token window or None
        self.type_text = type_text


class FuncDef:
    __slots__ = ("name", "params", "toks", "pair", "a", "b", "file", "line", "guard", "ast", "default_ast")

    def __init__(self, name, params, toks, pair, a, b, file, line, guard):
        self.name = name
        self.params = params
        self.toks = toks
        self.pair = pair
        self.a = a  # first body token
        self.b = b  # one past the last body token
        self.file = file
        self.line = line
        self.guard = guard
        self.ast = None
        self.default_ast = {}


class ConstDef:
    __slots__ = ("name", "toks", "pair", "a", "b", "file", "line", "type_toks", "value", "state", "guard", "array")

    def __init__(self, name, toks, pair, a, b, file, line, type_toks, guard, array):
        self.name = name
        self.toks = toks
        self.pair = pair
        self.a = a
        self.b = b
        self.file = file
        self.line = line
        self.type_toks = type_toks
        self.guard = guard
        self.array = array
        self.value = None
        self.state = 0


class Corpus:
    def __init__(self):
        self.funcs = {}
        self.consts = {}
        self.enums = {}
        self.structs = {}
        self.struct_files = {}
        self.engine_consts = {}
        self.files = {}  # rel -> (toks, pair)
        self.protos = {}  # name -> [params of a declaration]; default arguments live on declarations
        self.struct_defaults = {}  # struct -> {member: default initialiser window}
        self.struct_types = {}  # struct -> {member: declared type words}
        self.aliases = {}  # `using A = ...::B;` -> B
        self.methods = {}  # class -> name -> [FuncDef of an inline member function]
        self.ctors = {}  # class -> [(FuncDef, [(member, initialiser window)])]
        self.current_file = ""
        self.anon_enum = {}  # enumerator of an unnamed enum -> its integer value
        for name, members in BUILTIN_STRUCTS.items():
            self.structs[name] = list(members)

    def add_struct(self, name, toks, pair, a, b):
        members, defaults, types = struct_members(toks, pair, a, b)
        self.structs[name] = members
        self.struct_defaults[name] = defaults
        self.struct_types[name] = types
        self._class_functions(toks, pair, a, b, name)

    def _class_functions(self, toks, pair, a, b, cls):
        """Inline constructors and member functions of a class body."""
        i = a
        while i < b:
            j = i
            paren = None
            colon = False
            seen_eq = False
            while j < b:
                tk = toks[j]
                if tk.kind == "op" and tk.t in ("(", "[", "{"):
                    if tk.t == "(" and paren is None and not seen_eq:
                        paren = j
                    if tk.t == "{" and paren is not None and not seen_eq \
                            and not (colon and toks[j - 1].kind == "id"):
                        self._class_function(toks, pair, i, paren, j, cls)
                        j = pair.get(j, j) + 1
                        break
                    j = pair.get(j, j) + 1
                    continue
                if tk.kind == "op" and tk.t == ":" and paren is not None:
                    colon = True
                if tk.kind == "op" and tk.t == "=":
                    seen_eq = True
                if tk.kind == "op" and tk.t == ";":
                    j += 1
                    break
                j += 1
            i = j

    def _class_function(self, toks, pair, start, paren, brace, cls):
        name_tok = toks[paren - 1]
        close = pair.get(paren)
        if name_tok.kind != "id" or close is None:
            return
        params = split_params(toks, pair, paren, close)
        fd = FuncDef(name_tok.t, params, toks, pair, brace + 1, pair.get(brace, len(toks)), "", name_tok.line,
                     toks[brace].g)
        fd.file = self.current_file
        if name_tok.t != cls:
            self.methods.setdefault(cls, {}).setdefault(name_tok.t, []).append(fd)
            return
        inits = []
        k = close + 1
        while k < brace and toks[k].t != ":":
            k += 1
        k += 1
        while k < brace:
            if toks[k].kind == "id" and k + 1 < brace and toks[k + 1].t in ("(", "{"):
                group = k + 1
                inits.append((toks[k].t, (toks, pair, group + 1, pair.get(group, group))))
                k = pair.get(group, group) + 1
            else:
                k += 1
        self.ctors.setdefault(cls, []).append((fd, inits))

    def find_method(self, cls, name, argc):
        for fd in self.methods.get(cls, {}).get(name, ()):
            if sum(1 for p in fd.params if p.default is None) <= argc <= len(fd.params):
                return fd
        return None

    def add_alias(self, toks, pair, i, end):
        """`using NAME = qualified-name<...>;` records NAME -> the last component of the qualified name."""
        if not (i + 2 < end and toks[i].t == "using" and toks[i + 1].kind == "id" and toks[i + 2].t == "="):
            return
        j = i + 3
        last = None
        while j < end and toks[j].t != ";":
            if toks[j].kind == "id" and toks[j].t not in DECL_QUALIFIERS:
                last = toks[j].t
                if j + 1 < end and toks[j + 1].t == "::":
                    j += 2
                    continue
                break
            j += 1
        if last is not None and last != toks[i + 1].t:
            self.aliases[toks[i + 1].t] = last

    def resolve(self, name):
        seen = set()
        while name in self.aliases and name not in seen:
            seen.add(name)
            name = self.aliases[name]
        return name

    def finish(self):
        """Give each definition the default arguments its declaration states."""
        for name, protos in self.protos.items():
            for fd in self.funcs.get(name, ()):
                for proto in protos:
                    if len(proto) != len(fd.params):
                        continue
                    for mine, theirs in zip(fd.params, proto):
                        if mine.default is None and theirs.default is not None:
                            mine.default = theirs.default

    # --- registration -------------------------------------------------------------------
    def add_file(self, rel, text):
        toks = lex(text)
        pair = match_pairs(toks)
        self.files[rel] = (toks, pair)
        self.current_file = rel
        self._scan(rel, toks, pair, 0, len(toks))
        for m in re.finditer(r"\b(kEngine\w+)\s*=\s*\"([^\"]+)\"", text):
            self.engine_consts[m.group(1)] = m.group(2)

    def _scan(self, rel, toks, pair, i, end):
        while i < end:
            t = toks[i].t
            kind = toks[i].kind
            if kind != "id" and t not in ("[",):
                i += 1
                continue
            if NAMESPACE_MACRO.match(t):
                i += 1
                continue
            if t == "namespace":
                j = i + 1
                while j < end and toks[j].t not in ("{", ";", "="):
                    j += 1
                if j < end and toks[j].t == "{":
                    self._scan(rel, toks, pair, j + 1, pair.get(j, end))
                    i = pair.get(j, end) + 1
                else:
                    i = j + 1
                continue
            if t == "extern" and i + 2 < end and toks[i + 1].kind == "str" and toks[i + 2].t == "{":
                self._scan(rel, toks, pair, i + 3, pair.get(i + 2, end))
                i = pair.get(i + 2, end) + 1
                continue
            if t == "template":
                j = i + 1
                if j < end and toks[j].t == "<":
                    j = skip_template_parameters(toks, pair, j, end)
                i = j
                continue
            if t == "enum":
                i = self._enum(toks, pair, i, end)
                continue
            if t in ("struct", "class", "union"):
                j = self._struct(rel, toks, pair, i, end)
                if j is not None:
                    i = j
                    continue
            if t in ("using", "typedef", "static_assert", "friend"):
                if t == "using":
                    self.add_alias(toks, pair, i, end)
                i = skip_statement(toks, pair, i, end)
                continue
            i = self._declaration(rel, toks, pair, i, end)

    def _enum(self, toks, pair, i, end):
        j = i + 1
        if j < end and toks[j].t in ("class", "struct"):
            j += 1
        name = None
        if j < end and toks[j].kind == "id":
            name = toks[j].t
            j += 1
        while j < end and toks[j].t not in ("{", ";"):
            j += 1
        if j >= end or toks[j].t != "{":
            return j + 1
        close = pair.get(j, end)
        members = {}
        ordinal = 0
        k = j + 1
        while k < close:
            if toks[k].kind == "id":
                member = toks[k].t
                k += 1
                if k < close and toks[k].t == "=":
                    k += 1
                    first = k
                    while k < close and toks[k].t != ",":
                        k = pair.get(k, k) + 1 if toks[k].t in ("(", "[", "{") else k + 1
                    value = integer_constant(toks[first:k], members, self.anon_enum)
                    if value is not None:
                        ordinal = value
                members[member] = ordinal
                ordinal += 1
            else:
                k += 1
        if name is not None:
            self.enums[name] = members
        else:
            self.anon_enum.update(members)  # the enumerators of an unnamed enum are plain integer constants
        k = close + 1
        while k < end and toks[k].t != ";":
            k += 1
        return k + 1

    def _struct(self, rel, toks, pair, i, end):
        j = i + 1
        name = None
        if j < end and toks[j].kind == "id":
            name = toks[j].t
            j += 1
        if j < end and toks[j].t == "final":
            j += 1
        if j < end and toks[j].t == ":":
            while j < end and toks[j].t not in ("{", ";"):  # the base-class list
                j += 1
        if j >= end or toks[j].t != "{" or name is None:
            return None
        close = pair.get(j, end)
        self.add_struct(name, toks, pair, j + 1, close)
        self.struct_files[name] = rel
        k = close + 1
        while k < end and toks[k].t != ";":
            k += 1
        return k + 1

    def _declaration(self, rel, toks, pair, i, end):
        j = i
        seen_eq = False
        first_open = None
        while j < end:
            tj = toks[j].t
            if toks[j].kind == "op":
                if tj in ("(", "["):
                    if tj == "(" and first_open is None and not seen_eq:
                        first_open = j
                    j = pair.get(j, j) + 1
                    continue
                if tj == "{":
                    k = j - 1
                    while k > i and toks[k].t in ("const", "noexcept", "override", "final", "&", "&&"):
                        k -= 1
                    if not seen_eq and toks[k].t == ")":
                        self._function(rel, toks, pair, i, k, j)
                        return pair.get(j, end) + 1
                    if not seen_eq and toks[j - 1].kind == "id" and toks[j - 1].t not in KEYWORDS:
                        self._const(rel, toks, pair, i, j - 1, j, pair.get(j, end) + 1, brace=True)
                        j = pair.get(j, end) + 1
                        continue
                    j = pair.get(j, end) + 1
                    continue
                if tj == "}":
                    return j + 1
                if tj == "=":
                    if not seen_eq:
                        seen_eq = True
                        eq = j
                if tj == ";":
                    if seen_eq:
                        self._const(rel, toks, pair, i, None, eq + 1, j, brace=False, eq=eq)
                    elif first_open is not None and toks[first_open - 1].kind == "id" \
                            and toks[first_open - 1].t not in KEYWORDS:
                        close = pair.get(first_open)
                        if close is not None:
                            self.protos.setdefault(toks[first_open - 1].t, []).append(
                                split_params(toks, pair, first_open, close))
                    return j + 1
            j += 1
        return j

    def _function(self, rel, toks, pair, start, close_paren, brace):
        open_paren = pair.get(close_paren)
        if open_paren is None or open_paren < 1:
            return
        name_tok = toks[open_paren - 1]
        if name_tok.kind != "id" or name_tok.t in KEYWORDS:
            return
        key = name_tok.t
        if open_paren >= 2 and toks[open_paren - 2].t == "::":
            # an out-of-line member: kept under its qualified name, never as a free function
            if open_paren < 3 or toks[open_paren - 3].kind != "id":
                return
            key = "%s::%s" % (toks[open_paren - 3].t, name_tok.t)
        params = split_params(toks, pair, open_paren, close_paren)
        fd = FuncDef(key, params, toks, pair, brace + 1, pair.get(brace, len(toks)), rel,
                     name_tok.line, toks[brace].g)
        self.funcs.setdefault(key, []).append(fd)

    def _const(self, rel, toks, pair, start, name_idx, a, b, brace, eq=None):
        if brace:
            name = toks[name_idx].t
            type_toks = toks[start:name_idx]
            cd = ConstDef(name, toks, pair, a, b, rel, toks[name_idx].line, type_toks, toks[name_idx].g, False)
        else:
            decl = toks[start:eq]
            idx = len(decl) - 1
            array = False
            depth_idx = None
            for k, tk in enumerate(decl):
                if tk.t == "[" and depth_idx is None:
                    depth_idx = k
            if depth_idx is not None:
                idx = depth_idx - 1
                array = True
            if idx < 0 or decl[idx].kind != "id":
                return
            name = decl[idx].t
            cd = ConstDef(name, toks, pair, a, b, rel, decl[idx].line, decl[:idx], decl[idx].g, array)
        if name in KEYWORDS:
            return
        self.consts.setdefault(name, []).append(cd)

    # --- lookup -------------------------------------------------------------------------
    def find_func(self, name, file, argc, args=None):
        cands = self.funcs.get(name)
        if not cands:
            return None
        fit = [c for c in cands if sum(1 for p in c.params if p.default is None) <= argc <= len(c.params)]
        if not fit:
            return None
        if len(fit) > 1 and args is not None:
            scored = []
            for c in fit:
                score = 0
                for p, a in zip(c.params, args):
                    wants_list = "initializer_list" in p.type_text or "vector" in p.type_text
                    value = unwrap(a)[0]
                    score += 1 if wants_list == isinstance(value, list) else 0
                    words = p.type_text.split()
                    if isinstance(value, Enum):
                        if value.ty in words:
                            score += 4
                        elif any(w in self.enums for w in words):
                            score -= 4
                score += 2 * (len(c.params) == argc)
                score += 1 if c.file == file else 0
                scored.append((score, c))
            fit = [max(scored, key=lambda s: s[0])[1]]
        else:
            same = [c for c in fit if c.file == file]
            fit = same or fit
        return fit[0]

    def find_const(self, name, file):
        cands = self.consts.get(name)
        if not cands:
            return None
        same = [c for c in cands if c.file == file]
        return (same or cands)[0]


def skip_statement(toks, pair, i, end):
    j = i
    while j < end:
        if toks[j].t in ("(", "[", "{") and toks[j].kind == "op":
            j = pair.get(j, j) + 1
            continue
        if toks[j].t == ";":
            return j + 1
        j += 1
    return j


def integer_constant(window, names, more=None):
    """The integer an enumerator's initialiser spells: literals, earlier enumerators, shifts and bit/arithmetic
    operators. None for anything else."""
    parts = []
    for index, tk in enumerate(window):
        if tk.t in ("<", ">") and index > 0 and window[index - 1].t == tk.t and parts and parts[-1] == tk.t:
            parts[-1] = tk.t + tk.t  # the lexer keeps `<` and `>` single: two in a row are one shift
            continue
        if tk.kind == "num":
            text = tk.t.replace("'", "").rstrip("uUlL")
            if not re.fullmatch(r"(0[xX][0-9a-fA-F]+|[0-9]+)", text):
                return None
            parts.append(str(int(text, 0)))
        elif tk.kind == "id":
            value = names.get(tk.t, (more or {}).get(tk.t))
            if value is None:
                return None
            parts.append(str(value))
        elif tk.t in ("<", ">", "|", "&", "^", "+", "-", "*", "(", ")", "~"):
            parts.append(tk.t)
        else:
            return None
    if not parts or "<" in parts or ">" in parts:  # a lone angle bracket is a comparison, not a shift
        return None
    try:
        return int(eval(" ".join(parts), {"__builtins__": {}}, {}))  # only digits and operators reach here
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError):
        return None


def skip_angle(toks, pair, i, end):
    """Index just after the `>` that closes the `<` at i, or None when the tokens are no type arguments."""
    depth = 0
    j = i
    while j < end:
        tk = toks[j]
        t = tk.t
        if tk.kind == "op":
            if t == "<":
                depth += 1
            elif t == ">":
                depth -= 1
                if depth == 0:
                    return j + 1
            elif t in ("(", "[", "{"):
                j = pair.get(j, j)
            elif t in (";", "&&", "||", "==", "!=", "=", "?", "+", "-", "/", "%", "!", ".", "->", ")", "]", "}"):
                return None
        j += 1
    return None


def skip_template_parameters(toks, pair, i, end):
    """Index after the `>` closing a template parameter list; defaults (`typename Y = X`) are part of it."""
    depth = 0
    j = i
    while j < end:
        tk = toks[j]
        if tk.kind == "op":
            if tk.t == "<":
                depth += 1
            elif tk.t == ">":
                depth -= 1
                if depth == 0:
                    return j + 1
            elif tk.t in ("(", "[", "{"):
                j = pair.get(j, j)
        j += 1
    return end


def split_params(toks, pair, open_paren, close_paren):
    segments = []
    cur = []
    angle = 0
    j = open_paren + 1
    in_default = False
    while j < close_paren:
        tk = toks[j]
        t = tk.t
        if tk.kind == "op" and t in ("(", "[", "{"):
            k = pair.get(j, j)
            cur.extend(range(j, k + 1))
            j = k + 1
            continue
        if tk.kind == "op" and t == "=":
            in_default = True
        if tk.kind == "op" and t == "<" and not in_default and j > 0 and toks[j - 1].kind == "id":
            angle += 1
        elif tk.kind == "op" and t == ">" and not in_default and angle > 0:
            angle -= 1
        if tk.kind == "op" and t == "," and angle == 0:
            segments.append(cur)
            cur = []
            in_default = False
        else:
            cur.append(j)
        j += 1
    if cur:
        segments.append(cur)
    params = []
    for seg in segments:
        eq = None
        for pos, idx in enumerate(seg):
            if toks[idx].t == "=" and toks[idx].kind == "op":
                eq = pos
                break
        pre = seg[:eq] if eq is not None else seg
        default = (seg[eq + 1], seg[-1] + 1) if eq is not None and eq + 1 < len(seg) else None
        if default is not None:
            default = (toks, pair, default[0], default[1])
        pre_text = " ".join(toks[x].t for x in pre)
        if not pre:
            continue
        if pre_text.strip() == "void":
            continue
        name = None
        if len(pre) >= 2 and toks[pre[-1]].kind == "id" and toks[pre[-1]].t not in TYPE_WORDS \
                and toks[pre[-1]].t not in DECL_QUALIFIERS:
            name = toks[pre[-1]].t
        for at in range(len(pre) - 3):  # a function-pointer parameter: `ret (*name)(args)`
            if toks[pre[at]].t == "(" and toks[pre[at + 1]].t == "*" and toks[pre[at + 2]].kind == "id" \
                    and toks[pre[at + 3]].t == ")":
                name = toks[pre[at + 2]].t
                break
        byref = any(toks[x].t in ("&", "&&") for x in pre)
        params.append(Param(name, byref, default, pre_text))
    return params


MEMBER_SKIP = {"using", "typedef", "friend", "static_assert", "enum", "struct", "class", "union", "template",
               "static"}


def struct_members(toks, pair, a, b):
    """The data members of a struct body: (names in declaration order, {name: default initialiser window},
    {name: declared type words}). A window is (toks, pair, first, end); a function-pointer member counts
    as a data member."""
    members = []
    defaults = {}
    types = {}
    i = a
    while i < b:
        top = []  # token index of each depth-0 token, a group by its opening bracket
        is_function = False
        j = i
        while j < b:
            tk = toks[j]
            if tk.kind == "op" and tk.t in ("(", "[", "{"):
                close = pair.get(j, j)
                if tk.t == "{" and top and (toks[top[-1]].t == "(" or toks[top[-1]].t in
                                           ("const", "noexcept", "override", "final")):
                    is_function = True
                    j = close + 1
                    break
                top.append(j)
                j = close + 1
                continue
            if tk.kind == "op" and tk.t == ";":
                j += 1
                break
            top.append(j)
            j += 1
        i = j
        while len(top) >= 2 and toks[top[0]].t in ("public", "private", "protected") and toks[top[1]].t == ":":
            top = top[2:]
        if is_function or not top or toks[top[0]].t in MEMBER_SKIP:
            continue
        eq = next((k for k in top if toks[k].t == "=" and toks[k].kind == "op"), None)
        head = [k for k in top if eq is None or k < eq]
        pointer = None
        for k in head:
            if toks[k].t == "(" and k + 3 < len(toks) and toks[k + 1].t == "*" and toks[k + 2].kind == "id" \
                    and toks[k + 3].t == ")":
                pointer = toks[k + 2].t
        if pointer is not None:
            members.append(pointer)
            continue
        if any(toks[k].t == "(" for k in head):
            continue  # a member function declaration
        parts = [[]]
        angle = 0
        for k in top:
            t = toks[k].t
            if toks[k].kind == "op" and t == "<":
                angle += 1
            elif toks[k].kind == "op" and t == ">":
                angle -= 1
            if toks[k].kind == "op" and t == "," and angle <= 0:
                parts.append([])
            else:
                parts[-1].append(k)
        type_words = []
        for index, part in enumerate(parts):
            names = []
            marker = None
            for k in part:
                if toks[k].t in ("=", "{", "[") and toks[k].kind == "op":
                    marker = k
                    break
                if toks[k].kind == "id" and toks[k].t not in ("const", "constexpr", "mutable"):
                    names.append(toks[k].t)
            if not names or (index == 0 and len(names) < 2):
                continue
            if index == 0:
                type_words = names[:-1]
            members.append(names[-1])
            types[names[-1]] = " ".join(type_words)
            if marker is not None and toks[marker].t == "=":
                last = part[-1]
                end = pair[last] + 1 if toks[last].t in ("(", "[", "{") and last in pair and pair[last] > last \
                    else last + 1
                defaults[names[-1]] = (toks, pair, marker + 1, end)
            elif marker is not None and toks[marker].t == "{":
                defaults[names[-1]] = (toks, pair, marker, pair.get(marker, marker) + 1)
    return members, defaults, types


# ---------------------------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------------------------
class Unknown:
    __slots__ = ("why", "conds")

    def __init__(self, why, conds=()):
        self.why = why
        self.conds = tuple(conds)


class Cond:
    __slots__ = ("v", "conds")

    def __init__(self, v, conds):
        self.v = v
        self.conds = tuple(conds)


class Enum:
    __slots__ = ("ty", "name", "ord")

    def __init__(self, ty, name, ordinal):
        self.ty = ty
        self.name = name
        self.ord = ordinal

    def __eq__(self, other):
        return isinstance(other, Enum) and other.ty == self.ty and other.name == self.name

    def __hash__(self):
        return hash((self.ty, self.name))

    def __repr__(self):
        return f"{self.ty}::{self.name}"


class Sym:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Sym) and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"Sym({self.name!r})"


class Rec:
    """A struct value.  `chain`: the call chain where a mapping first entered a list (its registration).  `born`: (function name,
    file, line of the function's definition, line of the statement) of the function whose body created a mapping value.
    `built`: ((function name, file, line of its definition), ..) of the functions that returned the mapping, the one that
    created it first and the outermost last (its builders); all three stay with the mapping through every copy.  `reg`: (function
    name, file, line of its definition) of the function whose body listed the mapping, with `chain` the stamp of that listing:
    a by-value copy of a listed mapping is a new mapping, listed again where its own copy is (`unlist`)."""
    __slots__ = ("ty", "f", "chain", "born", "built", "reg")

    def __init__(self, ty, fields=None):
        self.ty = ty
        self.f = fields if fields is not None else {}
        self.chain = None
        self.born = None
        self.built = ()
        self.reg = None

    def copy(self):
        out = Rec(self.ty, {k: copy_val(v) for k, v in self.f.items()})
        out.chain = self.chain
        out.born = self.born
        out.built = self.built
        out.reg = self.reg
        return out

    def unlist(self):
        self.chain = None
        self.reg = None


class TList(list):
    """A vector whose declared element type is a struct: `v.push_back({a, b})` builds that struct."""
    __slots__ = ("elem",)

    def __init__(self, items=(), elem=None):
        super().__init__(items)
        self.elem = elem


class IterRef:
    __slots__ = ("seq", "idx")

    def __init__(self, seq, idx):
        self.seq = seq
        self.idx = idx


class Closure:
    __slots__ = ("params", "body", "env", "file")

    def __init__(self, params, body, env, file):
        self.params = params
        self.body = body
        self.env = env
        self.file = file


class FnPtr:
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name


ISA_QUERY_MARK = "HOST_ISA:?"
ISA_QUERY_NAMED = "HOST_ISA:dnnl_get_effective_cpu_isa"


def _named_isa_query(conds):
    """`conds` deduplicated, with the unnamed host-ISA query mark (a call the interpreter knows is an ISA query, not compared
    to a named ISA level) named after the query."""
    return tuple(dict.fromkeys(ISA_QUERY_NAMED if c == ISA_QUERY_MARK else c for c in conds))


def _name_isa_queries_in(value):
    """Apply _named_isa_query to the `conditions` of every dict in `value` (a list of attribute / constraint entries, a dict of
    them, or nested lists), in place."""
    if isinstance(value, dict):
        if isinstance(value.get("conditions"), list):
            value["conditions"] = list(_named_isa_query(value["conditions"]))
        for v in value.values():
            if isinstance(v, (list, dict)):
                _name_isa_queries_in(v)
    elif isinstance(value, list):
        for v in value:
            _name_isa_queries_in(v)


def merge(a, b):
    if not b:
        return tuple(a)
    if not a:
        return tuple(dict.fromkeys(b))
    return tuple(dict.fromkeys(tuple(a) + tuple(b)))


def mk_cond(value, conds):
    conds = tuple(conds)
    if isinstance(value, Cond):
        conds = merge(value.conds, conds)
        value = value.v
    if isinstance(value, Unknown):
        return Unknown(value.why, merge(value.conds, conds))
    return Cond(value, conds) if conds else value


def unwrap(value):
    if isinstance(value, Cond):
        return value.v, value.conds
    if isinstance(value, Unknown):
        return value, value.conds
    return value, ()


def copy_val(value):
    if isinstance(value, list):
        items = [copy_val(v) for v in value]
        return TList(items, value.elem) if isinstance(value, TList) else items
    if isinstance(value, Rec):
        return value.copy()
    if isinstance(value, Cond):
        return Cond(copy_val(value.v), value.conds)
    return value


def copy_unlisted(value):
    """A by-value copy that binds a name (a range-for variable, a by-value parameter): a copy of a listed mapping is a new
    mapping, listed where its own copy is (Rec.unlist), not where the original was; any other value is copy_val's."""
    out = copy_val(value)
    plain, _ = unwrap(out)
    if isinstance(plain, Rec):
        plain.unlist()
    return out


# ---------------------------------------------------------------------------------------------
# expression / statement parser
# ---------------------------------------------------------------------------------------------
class ParseError(Exception):
    pass


class Parser:
    def __init__(self, corpus, toks, pair, i, end, base_guard):
        self.corpus = corpus
        self.toks = toks
        self.pair = pair
        self.i = i
        self.end = end
        self.base = base_guard

    # --- helpers ---------------------------------------------------------------------------
    def peek(self, k=0):
        j = self.i + k
        return self.toks[j].t if j < self.end else None

    def kind(self, k=0):
        j = self.i + k
        return self.toks[j].kind if j < self.end else None

    def line(self):
        return self.toks[min(self.i, len(self.toks) - 1)].line if self.toks else 0

    def expect(self, t):
        if self.peek() != t or self.kind() == "str":
            raise ParseError("expected %r near line %d, found %r" % (t, self.line(), self.peek()))
        self.i += 1

    def extra_guard(self, tok):
        g = tok.g
        base = self.base
        if g[:len(base)] == base:
            return tuple("BUILD:" + x for x in g[len(base):])
        return ()

    def text_of(self, a, b, limit=220):
        text = " ".join(t.t for t in self.toks[a:b])
        text = re.sub(r"\s+([,;)\]])", r"\1", text)
        text = re.sub(r"([(\[])\s+", r"\1", text)
        text = text.replace(" :: ", "::").replace(" . ", ".").replace(" -> ", "->")
        return text if len(text) <= limit else text[:limit] + "..."

    # --- statements ------------------------------------------------------------------------
    def parse_stmts(self):
        out = []
        while self.i < self.end:
            out.append(self.parse_stmt())
        return out

    def parse_stmt(self):
        start = self.i
        tok = self.toks[self.i]
        guard = self.extra_guard(tok)
        try:
            node = self._stmt()
        except ParseError as err:
            self._recover(start)
            node = ("bad", str(err), tok.line, self.text_of(start, self.i))
        if guard and node[0] not in ("bad",):
            return ("guarded", guard, node)
        return node

    def _recover(self, start):
        j = max(self.i, start)
        j = start
        while j < self.end:
            tk = self.toks[j]
            if tk.kind == "op" and tk.t in ("(", "[", "{"):
                j = self.pair.get(j, j) + 1
                continue
            if tk.kind == "op" and tk.t == ";":
                self.i = j + 1
                return
            j += 1
        self.i = self.end

    def block_or_stmt(self):
        if self.peek() == "{" and self.kind() == "op":
            return self.parse_block()
        return self.parse_stmt()

    def parse_block(self):
        open_idx = self.i
        close = self.pair.get(open_idx)
        if close is None:
            raise ParseError("unbalanced block")
        sub = Parser(self.corpus, self.toks, self.pair, open_idx + 1, close, self.base)
        stmts = sub.parse_stmts()
        self.i = close + 1
        return ("block", stmts)

    def _stmt(self):
        t = self.peek()
        kind = self.kind()
        line = self.line()
        if kind == "op":
            if t == "{":
                return self.parse_block()
            if t == ";":
                self.i += 1
                return ("block", [])
        if kind == "id":
            if t == "if":
                return self._if()
            if t == "for":
                return self._for()
            if t == "while":
                self.i += 1
                cond = self._paren_expr()
                body = self.block_or_stmt()
                return ("while", cond, body)
            if t == "do":
                self.i += 1
                body = self.block_or_stmt()
                if self.peek() == "while":
                    self.i += 1
                    cond = self._paren_expr()
                    if self.peek() == ";":
                        self.i += 1
                    return ("dowhile", body, cond)
                raise ParseError("do without while")
            if t == "switch":
                return self._switch()
            if t == "return":
                self.i += 1
                if self.peek() == ";":
                    self.i += 1
                    return ("return", None, line)
                value = self.parse_expr()
                self.expect(";")
                return ("return", value, line)
            if t == "break":
                self.i += 1
                self.expect(";")
                return ("break",)
            if t == "continue":
                self.i += 1
                self.expect(";")
                return ("continue",)
            if t == "throw":
                self.i += 1
                if self.peek() != ";":
                    self.parse_expr()
                self.expect(";")
                return ("throw", line)
            if t == "try":
                self.i += 1
                body = self.parse_block()
                while self.peek() == "catch":
                    self.i += 1
                    if self.peek() == "(":
                        self.i = self.pair.get(self.i, self.i) + 1
                    self.parse_block()
                return body
            if t in ("using", "typedef", "static_assert"):
                if t == "using":
                    self.corpus.add_alias(self.toks, self.pair, self.i, self.end)
                self.i = skip_statement(self.toks, self.pair, self.i, self.end)
                return ("block", [])
            if t in ("delete", "namespace"):
                self.i = skip_statement(self.toks, self.pair, self.i, self.end)
                return ("block", [])
            if t in ("struct", "class", "union") and self._local_struct():
                return ("block", [])
            if t == "enum":
                self.i = self.corpus._enum(self.toks, self.pair, self.i, self.end)
                return ("block", [])
            decl = self._try_decl()
            if decl is not None:
                return decl
        start = self.i
        expr = self.parse_expr()
        self.expect(";")
        return ("expr", expr, line, self.text_of(start, self.i - 1))

    def _local_struct(self):
        j = self.i + 1
        if j >= self.end or self.toks[j].kind != "id":
            return False
        name = self.toks[j].t
        if j + 1 < self.end and self.toks[j + 1].t == "{":
            close = self.pair.get(j + 1, self.end)
            self.corpus.add_struct(name, self.toks, self.pair, j + 2, close)
            k = close + 1
            while k < self.end and self.toks[k].t != ";":
                k += 1
            self.i = k + 1
            return True
        return False

    def _paren_expr(self):
        self.expect("(")
        close = self.pair.get(self.i - 1)
        sub = Parser(self.corpus, self.toks, self.pair, self.i, close, self.base)
        node = sub.parse_expr()
        self.i = close + 1
        return node

    def _if(self):
        self.i += 1
        if self.peek() == "constexpr":
            self.i += 1
        start = self.i
        cond = self._paren_expr()
        text = self.text_of(start + 1, self.i - 1)
        then = self.block_or_stmt()
        other = None
        if self.peek() == "else" and self.kind() == "id":
            self.i += 1
            other = self.block_or_stmt()
        return ("if", cond, then, other, text)

    def _for(self):
        self.i += 1
        self.expect("(")
        open_idx = self.i - 1
        close = self.pair.get(open_idx)
        header_end = close
        # range-for: a top-level ':' in the header
        j = self.i
        colon = None
        while j < header_end:
            tk = self.toks[j]
            if tk.kind == "op" and tk.t in ("(", "[", "{"):
                j = self.pair.get(j, j) + 1
                continue
            if tk.kind == "op" and tk.t == ";":
                break
            if tk.kind == "op" and tk.t == ":":
                colon = j
                break
            j += 1
        if colon is not None:
            decl = self.toks[self.i:colon]
            names = []
            byref = any(x.t in ("&", "&&") for x in decl)
            bracket = [x for x in decl if x.t == "["]
            if bracket:
                inside = False
                for x in decl:
                    if x.t == "[":
                        inside = True
                    elif x.t == "]":
                        inside = False
                    elif inside and x.kind == "id":
                        names.append(x.t)
            else:
                names = [decl[-1].t] if decl and decl[-1].kind == "id" else []
            if not names:
                raise ParseError("range-for declaration not understood")
            sub = Parser(self.corpus, self.toks, self.pair, colon + 1, header_end, self.base)
            rng = sub.parse_expr()
            self.i = close + 1
            body = self.block_or_stmt()
            return ("forrange", names, byref, rng, body, self.toks[open_idx].line)
        # counted for
        sub = Parser(self.corpus, self.toks, self.pair, self.i, header_end, self.base)
        init = None
        if sub.peek() != ";":
            decl = sub._try_decl(terminator=";")
            if decl is None:
                e = sub.parse_expr()
                sub.expect(";")
                init = ("expr", e, self.toks[open_idx].line, "")
            else:
                init = decl
        else:
            sub.i += 1
        cond = None
        if sub.peek() != ";":
            cond = sub.parse_expr()
        sub.expect(";")
        inc = []
        while sub.i < sub.end:
            inc.append(sub.parse_expr())
            if sub.peek() == ",":
                sub.i += 1
        self.i = close + 1
        body = self.block_or_stmt()
        return ("for", init, cond, inc, body, self.toks[open_idx].line)

    def _switch(self):
        self.i += 1
        value = self._paren_expr()
        if self.peek() != "{":
            raise ParseError("switch without block")
        open_idx = self.i
        close = self.pair.get(open_idx)
        sub = Parser(self.corpus, self.toks, self.pair, open_idx + 1, close, self.base)
        sections = []  # [labels, stmts]; labels: list of expr nodes, None for default
        labels = []
        stmts = []

        def flush():
            nonlocal labels, stmts
            if labels or stmts:
                sections.append([labels, stmts])
            labels, stmts = [], []

        while sub.i < sub.end:
            t = sub.peek()
            if t == "case" and sub.kind() == "id":
                if stmts:
                    flush()
                sub.i += 1
                labels.append(sub.parse_ternary())
                sub.expect(":")
            elif t == "default" and sub.kind() == "id":
                if stmts:
                    flush()
                sub.i += 1
                sub.expect(":")
                labels.append(None)
            else:
                stmts.append(sub.parse_stmt())
        flush()
        self.i = close + 1
        return ("switch", value, sections)

    def _try_decl(self, terminator=None):
        """A declaration statement, or None when the tokens are an expression."""
        i = self.i
        end = self.end
        toks = self.toks
        j = i
        while j < end and toks[j].kind == "id" and toks[j].t in DECL_QUALIFIERS:
            j += 1
        if j >= end or toks[j].kind != "id" or toks[j].t in KEYWORDS:
            return None
        # type name (qualified), template arguments, ref / pointer marks
        j += 1
        while j + 1 < end and toks[j].t == "::" and toks[j + 1].kind == "id":
            j += 2
        if j < end and toks[j].t == "<":
            k = skip_angle(toks, self.pair, j, end)
            if k is None:
                return None
            j = k
            while j + 1 < end and toks[j].t == "::" and toks[j + 1].kind == "id":
                j += 2
        while j < end and (toks[j].t in ("&", "&&", "*", "const") and toks[j].kind in ("op", "id")):
            j += 1
        if j >= end:
            return None
        if toks[j].t == "[" and toks[i].t == "auto":
            raise ParseError("structured binding declaration")
        if toks[j].kind != "id" or toks[j].t in KEYWORDS:
            return None
        nxt = toks[j + 1].t if j + 1 < end else None
        if nxt not in ("=", ";", "(", "{", "[", ",", ":"):
            return None
        type_toks = toks[i:j]
        type_text = " ".join(x.t for x in type_toks)
        byref = any(x.t in ("&", "&&") for x in type_toks)
        self.i = j
        declarators = []
        line = toks[j].line
        while True:
            name = toks[self.i].t
            self.i += 1
            array = False
            if self.peek() == "[":
                array = True
                self.i = self.pair.get(self.i, self.i) + 1
                while self.peek() == "[":
                    self.i = self.pair.get(self.i, self.i) + 1
            init = None
            ctor = None
            if self.peek() == "=":
                self.i += 1
                init = self.parse_assign()
            elif self.peek() == "(":
                close = self.pair.get(self.i)
                sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
                ctor = sub.parse_args()
                self.i = close + 1
            elif self.peek() == "{":
                init = self.parse_init_list(None)
            declarators.append((name, init, ctor, array))
            if self.peek() == ",":
                self.i += 1
                continue
            break
        self.expect(terminator or ";")
        return ("decl", type_text, byref, declarators, line)

    # --- expressions -----------------------------------------------------------------------
    def parse_args(self):
        args = []
        while self.i < self.end:
            args.append(self.parse_assign())
            if self.peek() == ",":
                self.i += 1
            else:
                break
        if self.i < self.end:
            raise ParseError("trailing tokens in argument list near line %d" % self.line())
        return args

    def parse_expr(self):
        node = self.parse_assign()
        while self.peek() == "," and self.kind() == "op":
            self.i += 1
            node = ("comma", node, self.parse_assign())
        return node

    def parse_assign(self):
        lhs = self.parse_ternary()
        t = self.peek()
        if t in ASSIGN_OPS and self.kind() == "op":
            line = self.line()
            self.i += 1
            rhs = self.parse_assign()
            return ("assign", t, lhs, rhs, line)
        return lhs

    def parse_ternary(self):
        cond = self.parse_binary(1)
        if self.peek() == "?" and self.kind() == "op":
            self.i += 1
            a = self.parse_assign()
            self.expect(":")
            b = self.parse_assign()
            return ("tern", cond, a, b)
        return cond

    def parse_binary(self, minprec):
        lhs = self.parse_unary()
        while True:
            t = self.peek()
            width = 1
            if self.kind() == "op" and t in ("<", ">") and self.peek(1) == t and self.kind(1) == "op":
                op, prec, width = t + t, 8, 2  # a shift: the lexer keeps `<` and `>` single
            else:
                op = t
                prec = BIN_PREC.get(t) if self.kind() == "op" else None
            if prec is None or prec < minprec:
                return lhs
            self.i += width
            rhs = self.parse_binary(prec + 1)
            lhs = ("bin", op, lhs, rhs)

    def _is_type_cast(self):
        # ( type ) operand   -- only primitive and known type names
        if self.peek() != "(":
            return None
        close = self.pair.get(self.i)
        if close is None or close == self.i + 1:
            return None
        inner = self.toks[self.i + 1:close]
        words = [x.t for x in inner if x.t not in ("const", "*", "&", "::", "unsigned", "signed", "struct")]
        if not words or not all(x.kind == "id" or x.t in ("*", "&", "::", "const") for x in inner):
            return None
        last = words[-1]
        if last not in TYPE_WORDS and last != "DataType":
            return None
        nxt = self.toks[close + 1] if close + 1 < self.end else None
        if nxt is None or not (nxt.kind in ("id", "num", "str") or nxt.t in ("(", "-", "!", "&")):
            return None
        return close, last

    def parse_unary(self):
        t = self.peek()
        kind = self.kind()
        if kind == "op":
            if t in ("!", "-", "+", "~"):
                self.i += 1
                return ("un", t, self.parse_unary())
            if t == "*":
                self.i += 1
                return ("deref", self.parse_unary())
            if t == "&":
                self.i += 1
                return ("addr", self.parse_unary())
            if t in ("++", "--"):
                self.i += 1
                return ("preinc", t, self.parse_unary())
            if t == "(":
                cast = self._is_type_cast()
                if cast is not None:
                    close, last = cast
                    self.i = close + 1
                    return ("cast", last, self.parse_unary())
        elif kind == "id":
            if t == "sizeof":
                self.i += 1
                if self.peek() == "(":
                    close = self.pair.get(self.i)
                    sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
                    try:
                        inner = sub.parse_expr()
                        if sub.i < sub.end:
                            inner = None
                    except ParseError:
                        inner = None  # sizeof of a type
                    self.i = close + 1
                else:
                    inner = self.parse_unary()
                return ("sizeof", inner)
            if t == "new":
                self.i += 1
                self._qualified_name()
                while self.peek() in ("(", "{", "[") and self.kind() == "op":
                    self.i = self.pair.get(self.i, self.i) + 1
                return ("unknown", "new expression")
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            t = self.peek()
            kind = self.kind()
            if kind != "op":
                return node
            line = self.line()
            if t == "(":
                close = self.pair.get(self.i)
                if close is None:
                    raise ParseError("unbalanced call")
                sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
                args = sub.parse_args()
                self.i = close + 1
                node = ("call", node, args, line)
            elif t == "[":
                close = self.pair.get(self.i)
                sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
                idx = sub.parse_expr()
                self.i = close + 1
                node = ("index", node, idx)
            elif t in (".", "->"):
                self.i += 1
                if self.peek() == "template":
                    self.i += 1
                if self.kind() != "id":
                    raise ParseError("member name expected near line %d" % line)
                name = self.peek()
                self.i += 1
                if self.peek() == "<":
                    k = skip_angle(self.toks, self.pair, self.i, self.end)
                    if k is not None and k < self.end and self.toks[k].t == "(":
                        self.i = k
                node = ("member", node, name)
            elif t in ("++", "--"):
                self.i += 1
                node = ("postinc", t, node)
            else:
                return node

    def parse_init_list(self, ty):
        open_idx = self.i
        close = self.pair.get(open_idx)
        if close is None:
            raise ParseError("unbalanced initializer")
        sub = Parser(self.corpus, self.toks, self.pair, open_idx + 1, close, self.base)
        elems = []
        while sub.i < sub.end:
            tok = sub.toks[sub.i]
            guard = sub.extra_guard(tok)
            if sub.peek() == "." and sub.kind() == "op" and sub.kind(1) == "id" and sub.peek(2) == "=":
                sub.i += 3  # designated initializer: positional order is the member order
            node = sub.parse_assign()
            elems.append(("guarded", guard, node) if guard else node)
            if sub.peek() == ",":
                sub.i += 1
            else:
                break
        if sub.i < sub.end:
            raise ParseError("trailing tokens in initializer near line %d" % self.toks[open_idx].line)
        self.i = close + 1
        return ("init", elems, ty)

    def _qualified_name(self):
        parts = []
        if self.peek() == "::":
            self.i += 1
        while True:
            if self.kind() != "id":
                raise ParseError("identifier expected near line %d" % self.line())
            parts.append(self.peek())
            self.i += 1
            if self.peek() == "<":
                k = skip_angle(self.toks, self.pair, self.i, self.end)
                if k is not None and k < self.end and self.toks[k].t in ("(", "{", "::") and self._types_only(self.i, k):
                    self.i = k
            if self.peek() == "::" and self.kind(1) == "id":
                self.i += 1
                continue
            return parts

    def _types_only(self, a, b):
        for x in self.toks[a + 1:b - 1]:
            if x.kind == "id" or x.kind == "num":
                continue
            if x.t in ("::", ",", "*", "&", "<", ">", "const"):
                continue
            return False
        return True

    def parse_primary(self):
        tok = self.toks[self.i] if self.i < self.end else None
        if tok is None:
            raise ParseError("expression expected at end of statement")
        t = tok.t
        kind = tok.kind
        line = tok.line
        if kind == "num":
            self.i += 1
            return ("lit", parse_number(t))
        if kind == "str":
            parts = []
            while self.i < self.end and self.toks[self.i].kind == "str":
                parts.append(unquote(self.toks[self.i].t))
                self.i += 1
            return ("lit", "".join(parts))
        if kind == "chr":
            self.i += 1
            body = t[1:-1]
            return ("lit", ord(body[-1]) if body else 0)
        if kind == "op":
            if t == "(":
                close = self.pair.get(self.i)
                sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
                node = sub.parse_expr()
                if sub.i < sub.end:
                    raise ParseError("trailing tokens in parentheses near line %d" % line)
                self.i = close + 1
                return ("paren", node)
            if t == "{":
                return self.parse_init_list(None)
            if t == "[":
                return self._lambda()
            if t == "::":
                parts = self._qualified_name()
                return self._after_name(parts, line)
            raise ParseError("unexpected %r near line %d" % (t, line))
        # identifier
        if t in ("true", "false"):
            self.i += 1
            return ("lit", t == "true")
        if t == "nullptr" or t == "NULL":
            self.i += 1
            return ("lit", None)
        if t in ("static_cast", "const_cast", "reinterpret_cast", "dynamic_cast"):
            self.i += 1
            if self.peek() != "<":
                raise ParseError("cast without type")
            k = skip_angle(self.toks, self.pair, self.i, self.end)
            if k is None:
                raise ParseError("cast type not understood")
            type_words = [x.t for x in self.toks[self.i + 1:k - 1] if x.t not in ("const", "*", "&", "::", "unsigned")]
            self.i = k
            close = self.pair.get(self.i)
            sub = Parser(self.corpus, self.toks, self.pair, self.i + 1, close, self.base)
            inner = sub.parse_expr()
            self.i = close + 1
            return ("cast", type_words[-1] if type_words else "", inner)
        if t in KEYWORDS and t not in ("operator",):
            raise ParseError("keyword %r in expression near line %d" % (t, line))
        parts = self._qualified_name()
        return self._after_name(parts, line)

    def _after_name(self, parts, line):
        last = parts[-1]
        # in expression position a name directly followed by `{` is a braced construction: `T{...}`
        if self.peek() == "{" and self.kind() == "op":
            return self.parse_init_list(last)
        return ("name", "::".join(parts), tuple(parts), line)

    def _lambda(self):
        close = self.pair.get(self.i)
        self.i = close + 1
        params = []
        if self.peek() == "(":
            pclose = self.pair.get(self.i)
            for p in split_params(self.toks, self.pair, self.i, pclose):
                params.append((p.name, p.byref))
            self.i = pclose + 1
        while self.peek() in ("mutable", "noexcept", "constexpr"):
            self.i += 1
        if self.peek() == "->":
            self.i += 1
            while self.peek() != "{":
                self.i += 1
        if self.peek() != "{":
            raise ParseError("lambda body expected near line %d" % self.line())
        body = self.parse_block()
        return ("lambda", params, body)


def parse_number(t):
    s = t.replace("'", "")
    try:
        if s.lower().startswith("0x"):
            return int(s.rstrip("uUlLzZ"), 16)
        if re.fullmatch(r"\d+[uUlL]*", s):
            return int(s.rstrip("uUlL"))
        return float(s.rstrip("fFlL"))
    except ValueError:
        return Unknown("number literal " + t)


# ---------------------------------------------------------------------------------------------
# evaluator
# ---------------------------------------------------------------------------------------------
class Signal(Exception):
    pass


class ReturnSignal(Signal):
    def __init__(self, value):
        self.value = value


class BreakSignal(Signal):
    pass


class ContinueSignal(Signal):
    pass


class ThrowSignal(Signal):
    def __init__(self, where=None):
        super().__init__()
        self.where = where


class BudgetExceeded(Exception):
    pass


class Env:
    __slots__ = ("vars", "parent", "file")

    def __init__(self, parent, file):
        self.vars = {}
        self.parent = parent
        self.file = file

    def lookup(self, name):
        env = self
        while env is not None:
            if name in env.vars:
                return True, env.vars[name]
            env = env.parent
        return False, None

    def assign(self, name, value):
        env = self
        while env is not None:
            if name in env.vars:
                env.vars[name] = value
                return
            env = env.parent
        self.vars[name] = value


DEVICE_QUERY = re.compile(r"^(cuda|cudnn|cublas|cusolver|hip|miopen|rocm|acl|ACL|MTL|vk|ze)[A-Za-z_0-9]*")
ISA_QUERY = re.compile(r"cpu_isa|CpuIsa|cpuIsa|hostIsa|HostIsa|__builtin_cpu|getCpuFeatures")


def truthy(value):
    value, conds = unwrap(value)
    if isinstance(value, Unknown):
        return value
    if isinstance(value, Enum):
        return value.ord != 0
    if isinstance(value, (list, str)):
        return len(value) != 0
    if value is None:
        return False
    if isinstance(value, Sym):
        return Unknown("symbolic value " + value.name)
    return bool(value)


class Interp:
    def __init__(self, corpus):
        self.corpus = corpus
        self.amb = []
        self.base = 0
        self.steps = 0
        self.depth = 0
        self.pos = []  # stack of [file, line] per active call frame
        self.defs = []  # the same frames' definitions: (function name, file, line of the definition)
        self.classes = []  # the class of each active out-of-line member function, None for a free function
        self.providers = {}  # samediff::Engine enumerator -> the FuncDef of that backend's op list
        self.provider_cache = {}
        self.threw = []  # throws the evaluation reached: (file, line)
        self.runtime = []  # unnamed run-time conditions encountered: (file, line, text, why)
        self.bad = []  # statements the parser could not read: (file, line, text, why)
        self.undecided = {}  # text of a condition no named fact covers -> why it was not decided
        self.datatype = corpus.enums.get("DataType", {})

    # --- bookkeeping -----------------------------------------------------------------------
    def tick(self):
        self.steps += 1
        if self.steps > STEP_BUDGET:
            raise BudgetExceeded("evaluation step budget of %d exceeded" % STEP_BUDGET)

    def where(self):
        if not self.pos:
            return ("?", 0)
        return tuple(self.pos[-1])

    @staticmethod
    def _built_by(fd, value):
        """`value` as a function returns it; a mapping value it returns records the function among its builders."""
        plain, _ = unwrap(value)
        if isinstance(plain, Rec) and plain.ty == MAPPING_TYPE:
            step = (fd.name, fd.file, fd.line)
            if not plain.built or plain.built[-1] != step:
                plain.built = plain.built + (step,)
        return value

    def born(self):
        """(function name, file, line of its definition, line of the running statement) of the active frame: the function
        that creates a mapping value now; None outside any frame."""
        if not self.pos or not self.defs:
            return None
        name, file, line = self.defs[-1]
        return (name, file, line, self.pos[-1][1])

    def wrap(self, value):
        conds = self.amb[self.base:]
        return mk_cond(value, conds) if conds else value

    def func_ast(self, fd):
        if fd.ast is None:
            parser = Parser(self.corpus, fd.toks, fd.pair, fd.a, fd.b, fd.guard)
            fd.ast = parser.parse_stmts()
        return fd.ast

    def const_value(self, cd):
        if cd.state == 2:
            return cd.value
        if cd.state == 1:
            return Unknown("constant %s depends on itself" % cd.name)
        cd.state = 1
        try:
            parser = Parser(self.corpus, cd.toks, cd.pair, cd.a, cd.b, cd.guard)
            if cd.toks[cd.a].t == "{" and cd.toks[cd.a].kind == "op":
                node = parser.parse_init_list(None)
            else:
                node = parser.parse_assign()
            env = Env(None, cd.file)
            self.pos.append([cd.file, cd.line])
            self.defs.append((cd.name, cd.file, cd.line))
            try:
                saved = self.base
                self.base = len(self.amb)
                cd.value = self.init_value(node, env, [x.t for x in cd.type_toks], cd.array)
                self.base = saved
            finally:
                self.defs.pop()
                self.pos.pop()
        except ParseError as err:
            cd.value = Unknown("constant %s: %s" % (cd.name, err))
        cd.state = 2
        return cd.value

    # --- statements ------------------------------------------------------------------------
    def run_block(self, stmts, env):
        for stmt in stmts:
            self.exec(stmt, env)

    def exec(self, node, env):
        self.tick()
        kind = node[0]
        if kind == "expr":
            self.pos[-1][1] = node[2]
            self.eval(node[1], env)
        elif kind == "decl":
            self.pos[-1][1] = node[4]
            self.exec_decl(node, env)
        elif kind == "block":
            inner = Env(env, env.file)
            self.run_block(node[1], inner)
        elif kind == "guarded":
            mark = len(self.amb)
            self.amb.extend(node[1])
            try:
                self.exec(node[2], env)
            finally:
                del self.amb[mark:]
        elif kind == "if":
            self.exec_if(node, env)
        elif kind == "forrange":
            self.exec_forrange(node, env)
        elif kind == "for":
            self.exec_for(node, env)
        elif kind == "while":
            count = 0
            while count < LOOP_CAP:
                cond = truthy(self.eval(node[1], env))
                if isinstance(cond, Unknown) or not cond:
                    break
                try:
                    self.exec(node[2], env)
                except BreakSignal:
                    break
                except ContinueSignal:
                    pass
                count += 1
        elif kind == "dowhile":
            count = 0
            while count < LOOP_CAP:
                try:
                    self.exec(node[1], env)
                except BreakSignal:
                    break
                except ContinueSignal:
                    pass
                cond = truthy(self.eval(node[2], env))
                if isinstance(cond, Unknown) or not cond:
                    break
                count += 1
        elif kind == "switch":
            self.exec_switch(node, env)
        elif kind == "return":
            self.pos[-1][1] = node[2]
            value = self.eval(node[1], env) if node[1] is not None else None
            raise ReturnSignal(self.wrap(value))
        elif kind == "break":
            raise BreakSignal()
        elif kind == "continue":
            raise ContinueSignal()
        elif kind == "throw":
            self.pos[-1][1] = node[1]
            raise ThrowSignal(self.where())
        elif kind == "bad":
            self.bad.append((self.pos[-1][0], node[2], node[3], node[1]))
        else:
            raise ParseError("unknown statement node " + kind)

    def exec_decl(self, node, env):
        _, type_text, byref, declarators, line = node
        type_words = type_text.split()
        for name, init, ctor, array in declarators:
            if init is not None:
                value = self.init_value(init, env, type_words, array)
            elif ctor is not None:
                args = [self.eval(a, env) for a in ctor]
                value = self.construct(type_words, args, array)
            else:
                value = self.default_value(type_words, array)
            if not byref:
                value = copy_val(value)
                if isinstance(value, Rec) and init is not None and init[0] in ("name", "member", "index", "deref"):
                    value.unlist()  # a copy of a listed mapping is a new mapping: it is stamped where it is listed
            env.vars[name] = value

    def default_value(self, type_words, array):
        if any(w in ("vector", "list", "set", "array", "map", "unordered_map", "deque") for w in type_words) or array:
            return TList([], self.struct_of(type_words))
        sname = self.struct_of(type_words)
        if sname == MAPPING_TYPE:
            rec = Rec(MAPPING_TYPE, {"semantic": "", "route": Enum("ProgramRoute", "TRANSLATE", 0), "api": "",
                                     "entry": "", "computeTypes": [], "storageTypes": []})
            rec.born = self.born()
            return rec
        if sname is not None:
            return Rec(sname, {})
        if "string" in type_words:
            return ""
        if any(w in ("int", "long", "size_t", "unsigned", "short") for w in type_words):
            return Unknown("uninitialized integer")
        if "bool" in type_words:
            return Unknown("uninitialized bool")
        return Unknown("default-constructed " + " ".join(type_words))

    def construct(self, type_words, args, array):
        elem = self.struct_of(type_words)
        if any(w in ("vector", "array") for w in type_words):
            if args and isinstance(unwrap(args[0])[0], int) and not isinstance(unwrap(args[0])[0], bool):
                fill = args[1] if len(args) > 1 else Unknown("value-initialized element")
                return TList([copy_val(fill) for _ in range(min(unwrap(args[0])[0], 4096))], elem)
            if args and isinstance(unwrap(args[0])[0], list):
                return TList(unwrap(args[0])[0], elem)
            return TList([], elem)
        if "string" in type_words:
            return unwrap(args[0])[0] if args and isinstance(unwrap(args[0])[0], str) else ""
        if "VendorElementMap" in type_words:
            return Rec("VendorElementMap", {"entries": args[1] if len(args) > 1 else []})
        sname = elem
        if sname in self.corpus.ctors:
            return self.run_ctor(sname, args)
        if sname is None and len(args) == 1 and type_words and self.corpus.resolve(type_words[-1]) in TYPE_WORDS:
            # `DeviceCapabilityMask{1}` (an alias of uint32_t): a scalar type constructed from one value is that value
            plain = unwrap(args[0])[0]
            if isinstance(plain, (int, float)) and not isinstance(plain, bool):
                return args[0]
        if sname == MAPPING_TYPE and not args:
            return self.default_value(type_words, False)
        if args:
            first = args[0]
            if isinstance(unwrap(first)[0], (Rec, list)) and len(args) == 1:
                return copy_val(first)
        return self.default_value(type_words, array)

    def struct_of(self, type_words):
        for w in reversed(type_words):
            w = self.corpus.resolve(w)
            if w in self.corpus.structs:
                return w
        return None

    def init_value(self, node, env, type_words, array):
        """Evaluate an initialiser; a braced list becomes a list, or a Rec when the declared type is a struct."""
        sname = self.struct_of(type_words)
        container = any(w in ("vector", "list", "array", "initializer_list", "set", "deque") for w in type_words) or array
        if node[0] == "init":
            if sname is not None and not container:
                return self.eval_init(node, env, sname)
            if sname is not None and container:
                return self.eval_init(node, env, None, element_struct=sname)
            return self.eval_init(node, env, None)
        return self.eval(node, env)

    def eval_init(self, node, env, struct, element_struct=None):
        _, elems, ty = node
        if struct is None and ty is not None:
            resolved = self.corpus.resolve(ty)
            if resolved in self.corpus.structs:
                struct = resolved
        if struct is None and element_struct is None:
            # `{T{...}, {...}}`: an untyped nested list takes the type of its typed sibling
            for el in elems:
                inner = el[2] if el[0] == "guarded" else el
                if inner[0] == "init" and inner[2] is not None:
                    resolved = self.corpus.resolve(inner[2])
                    if resolved in self.corpus.structs:
                        element_struct = resolved
                        break
        out = TList([], element_struct) if element_struct is not None else []
        for el in elems:
            guard = ()
            if el[0] == "guarded":
                guard = el[1]
                el = el[2]
            if el[0] == "init":
                if element_struct is not None:
                    value = self.eval_init(el, env, element_struct)
                else:
                    value = self.eval_init(el, env, None)
            else:
                value = self.eval(el, env)
            self.stamp(value)
            out.append(mk_cond(value, guard) if guard else value)
        if struct is not None:
            members = self.corpus.structs.get(struct, [])
            rec = Rec(struct, {})
            if struct == MAPPING_TYPE:
                rec.f.update(self.default_value([MAPPING_TYPE], False).f)
                rec.born = self.born()
            for name, value in zip(members, out):
                rec.f[name] = value
            return rec
        if ty is not None and element_struct is None and len(out) == 1 and self.corpus.resolve(ty) in TYPE_WORDS:
            return out[0]  # `DeviceCapabilityMask{1}` (an alias of uint32_t) is the scalar, not a one-element list
        return out

    def exec_if(self, node, env):
        _, cond_node, then, other, text = node
        value = self.eval(cond_node, env)
        plain, conds = unwrap(value)
        cond = truthy(plain)
        if not isinstance(cond, Unknown):
            mark = len(self.amb)
            self.amb.extend(conds)
            try:
                if cond:
                    self.exec(then, env)
                elif other is not None:
                    self.exec(other, env)
            finally:
                del self.amb[mark:]
            return
        labels = self.condition_labels(cond, conds, text)
        negated = tuple("NOT:" + x for x in labels) if labels else ()
        for branch, tag in ((then, labels), (other, negated)):
            if branch is None:
                continue
            mark = len(self.amb)
            self.amb.extend(tag)
            try:
                self.exec(branch, env)
            except (ReturnSignal, ThrowSignal, BreakSignal, ContinueSignal) as sig:
                if isinstance(sig, ReturnSignal):
                    self._pending_return(sig, tag)
            finally:
                del self.amb[mark:]

    def _pending_return(self, sig, tag):
        # a return on one side of a run-time condition: the value the function returns when the
        # other side falls through is the final return; remember this side's conditions
        self.pending = getattr(self, "pending", [])
        self.pending.append((sig.value, tag))

    def condition_labels(self, unknown, conds, text):
        named = tuple(c for c in unknown.conds + tuple(conds)) if isinstance(unknown, Unknown) else tuple(conds)
        if named:
            return tuple(dict.fromkeys(named))
        if isinstance(unknown, Unknown):
            self.undecided.setdefault(text, unknown.why)
        return ("RUNTIME:" + text,)

    def exec_forrange(self, node, env):
        _, names, byref, rng, body, line = node
        self.pos[-1][1] = line
        value = self.eval(rng, env)
        plain, conds = unwrap(value)
        mark = len(self.amb)
        self.amb.extend(conds)
        try:
            if isinstance(plain, Unknown):
                if plain.conds:
                    items = [Unknown("element of a run-time list", plain.conds)]
                else:
                    self.runtime.append((self.where()[0], line, "range of " + plain.why, plain.why))
                    return
            elif isinstance(plain, list):
                items = list(plain) if byref else [copy_unlisted(x) for x in plain]
            elif isinstance(plain, IterRef):
                items = plain.seq[plain.idx:]
            elif isinstance(plain, str):
                items = [ord(ch) for ch in plain]
            else:
                self.runtime.append((self.where()[0], line, "range over a non-sequence", type(plain).__name__))
                return
            for position, item in enumerate(items):
                self.tick()
                inner = Env(env, env.file)
                item_plain, item_conds = unwrap(item)
                if len(names) == 1:
                    inner.vars[names[0]] = item
                else:
                    seq = item_plain.f.values() if isinstance(item_plain, Rec) else (
                        item_plain if isinstance(item_plain, list) else [])
                    for name, v in zip(names, list(seq)):
                        inner.vars[name] = v
                mark2 = len(self.amb)
                self.amb.extend(item_conds)
                try:
                    self.exec(body, inner)
                except BreakSignal:
                    break
                except ContinueSignal:
                    pass
                finally:
                    del self.amb[mark2:]
                    if isinstance(plain, str) and byref and len(names) == 1:
                        items[position] = unwrap(inner.vars.get(names[0], item))[0]
            if isinstance(plain, str) and byref:
                # a `char&` loop edits the string in place
                if all(isinstance(c, int) and not isinstance(c, bool) for c in items):
                    self.store(rng, "".join(chr(c) for c in items), env)
        finally:
            del self.amb[mark:]

    def exec_for(self, node, env):
        _, init, cond, inc, body, line = node
        self.pos[-1][1] = line
        inner = Env(env, env.file)
        if init is not None:
            self.exec(init, inner)
        count = 0
        while count < LOOP_CAP:
            self.tick()
            if cond is not None:
                value = truthy(self.eval(cond, inner))
                if isinstance(value, Unknown):
                    self.runtime.append((self.where()[0], line, "counted loop bound", value.why))
                    return
                if not value:
                    return
            try:
                self.exec(body, Env(inner, env.file))
            except BreakSignal:
                return
            except ContinueSignal:
                pass
            for e in inc:
                self.eval(e, inner)
            count += 1

    def exec_switch(self, node, env):
        _, value_node, sections = node
        value, conds = unwrap(self.eval(value_node, env))
        start = None
        if isinstance(value, Unknown):
            self.runtime.append((self.where()[0], self.where()[1], "switch on run-time value", value.why))
            return
        for index, (labels, _stmts) in enumerate(sections):
            for label in labels:
                if label is None:
                    continue
                lv, _ = unwrap(self.eval(label, env))
                if self.equals(value, lv) is True:
                    start = index
                    break
            if start is not None:
                break
        if start is None:
            for index, (labels, _stmts) in enumerate(sections):
                if None in labels:
                    start = index
                    break
        if start is None:
            return
        inner = Env(env, env.file)
        mark = len(self.amb)
        self.amb.extend(conds)
        try:
            for labels, stmts in sections[start:]:
                for st in stmts:
                    self.exec(st, inner)
        except BreakSignal:
            pass
        finally:
            del self.amb[mark:]

    # --- expressions -----------------------------------------------------------------------
    def eval(self, node, env):
        self.tick()
        kind = node[0]
        if kind == "lit":
            return node[1]
        if kind == "name":
            return self.eval_name(node, env)
        if kind == "paren":
            return self.eval(node[1], env)
        if kind == "call":
            return self.eval_call(node, env)
        if kind == "member":
            return self.eval_member(node, env)
        if kind == "bin":
            return self.eval_bin(node, env)
        if kind == "un":
            return self.eval_un(node, env)
        if kind == "assign":
            return self.eval_assign(node, env)
        if kind == "tern":
            return self.eval_tern(node, env)
        if kind == "init":
            return self.eval_init(node, env, None)
        if kind == "index":
            return self.eval_index(node, env)
        if kind == "cast":
            return self.eval_cast(node, env)
        if kind == "addr":
            inner = node[1]
            if inner[0] == "name" and not env.lookup(inner[2][-1])[0]:
                return FnPtr(inner[2][-1])
            return self.eval(inner, env)
        if kind == "deref":
            return self.eval(node[1], env)
        if kind == "lambda":
            return Closure(node[1], node[2], env, env.file)
        if kind == "comma":
            self.eval(node[1], env)
            return self.eval(node[2], env)
        if kind in ("postinc", "preinc"):
            target = node[2]
            current = self.eval(target, env)
            plain, conds = unwrap(current)
            if isinstance(plain, int) and not isinstance(plain, bool):
                new = plain + (1 if node[1] == "++" else -1)
                self.store(target, new, env)
                return plain if kind == "postinc" else new
            return current
        if kind == "unknown":
            return Unknown(node[1])
        if kind == "sizeof":
            return self.eval_sizeof(node, env)
        raise ParseError("unknown expression node " + kind)

    def eval_sizeof(self, node, env):
        # only the element-count idiom sizeof(array) / sizeof(array[0]) is decided: every element counts 1
        inner = node[1]
        if inner is None:
            return Unknown("sizeof a type")
        if inner[0] == "index":
            return 1
        value, conds = unwrap(self.eval(inner, env))
        if isinstance(value, list):
            return mk_cond(len(value), conds)
        return Unknown("sizeof a value that is no array")

    def eval_name(self, node, env):
        _, full, parts, line = node
        last = parts[-1]
        if len(parts) == 1:
            found, value = env.lookup(last)
            if found:
                return value
            has_this, this = env.lookup("this")
            if has_this and isinstance(this, Rec) and (last in this.f or last in self.corpus.structs.get(this.ty, ())):
                return self.member_of(this, last, env)
        if len(parts) >= 2:
            en = self.corpus.resolve(parts[-2])
            members = self.corpus.enums.get(en)
            if members is not None and last in members:
                return Enum(en, last, members[last])
        if len(parts) == 1 and last in self.datatype:
            return Enum("DataType", last, self.datatype[last])
        cd = self.corpus.find_const(last, env.file)
        if cd is not None:
            return self.const_value(cd)
        if last in self.corpus.anon_enum:
            return self.corpus.anon_enum[last]
        if last in self.corpus.funcs:
            return FnPtr(last)
        if len(parts) == 1:
            for en, members in self.corpus.enums.items():
                if last in members and en != "DataType":
                    return Enum(en, last, members[last])
        return Sym(full)

    def eval_member(self, node, env):
        _, obj_node, name = node
        obj = self.eval(obj_node, env)
        plain, conds = unwrap(obj)
        if isinstance(plain, Rec):
            return mk_cond(self.member_of(plain, name, env), conds)
        if isinstance(plain, Unknown):
            return Unknown("member %s of a run-time value" % name, plain.conds)
        return Unknown("member %s of %s" % (name, type(plain).__name__), conds)

    def member_of(self, rec, name, env):
        """A data member of a record; one never assigned takes its declared default."""
        if name not in rec.f:
            window = self.corpus.struct_defaults.get(rec.ty, {}).get(name)
            declared = self.corpus.struct_types.get(rec.ty, {}).get(name, "").split()
            if window is not None:
                rec.f[name] = self.eval_window(window, env.file)
            elif "string" in declared and "*" not in declared:
                rec.f[name] = ""  # a default-constructed std::string is empty
            elif any(w in ("vector", "list", "set") for w in declared):
                rec.f[name] = TList([], None)
        return rec.f.get(name, Unknown("field %s of %s is not set" % (name, rec.ty)))

    def eval_window(self, window, file, env=None):
        """A default initialiser, parsed once per evaluation from its token window."""
        toks, pair, a, b = window
        try:
            if a >= b:
                return Unknown("empty initialiser")
            parser = Parser(self.corpus, toks, pair, a, b, toks[a].g)
            if toks[a].t == "{" and toks[a].kind == "op":
                node = parser.parse_init_list(None)
            else:
                node = parser.parse_assign()
            return copy_val(self.eval(node, env if env is not None else Env(None, file)))
        except ParseError as err:
            return Unknown("default initialiser: %s" % err)

    def eval_index(self, node, env):
        obj = self.eval(node[1], env)
        idx = self.eval(node[2], env)
        plain, conds = unwrap(obj)
        iplain, iconds = unwrap(idx)
        if isinstance(iplain, Enum):
            iplain = iplain.ord
        if isinstance(plain, list) and isinstance(iplain, int) and not isinstance(iplain, bool):
            if 0 <= iplain < len(plain):
                return mk_cond(plain[iplain], merge(conds, iconds))
            return Unknown("index %d outside a list of %d" % (iplain, len(plain)))
        if isinstance(plain, str) and isinstance(iplain, int):
            return plain[iplain] if 0 <= iplain < len(plain) else 0
        return Unknown("subscript of a non-list", merge(conds, iconds))

    def eval_cast(self, node, env):
        _, ty, inner = node
        value = self.eval(inner, env)
        plain, conds = unwrap(value)
        target = self.corpus.resolve(ty)
        if isinstance(plain, Enum):
            if target in self.corpus.enums:
                return value if plain.ty == target else self._enum_of(target, plain.ord, conds)
            return mk_cond(plain.ord, conds)
        if target in self.corpus.enums and isinstance(plain, int) and not isinstance(plain, bool):
            return self._enum_of(target, plain, conds)
        if ty in ("bool",):
            t = truthy(plain)
            return mk_cond(t, conds) if not isinstance(t, Unknown) else t
        if ty in ("double", "float") and isinstance(plain, (int, float)):
            return mk_cond(float(plain), conds)
        if ty in TYPE_WORDS and ty not in ("auto", "void") and isinstance(plain, float):
            return mk_cond(int(plain), conds)
        return value

    def _enum_of(self, enum, ordinal, conds):
        for name, value in self.corpus.enums[enum].items():
            if value == ordinal:
                return mk_cond(Enum(enum, name, value), conds)
        return Unknown("no %s has ordinal %d" % (enum, ordinal))

    def equals(self, a, b):
        a, ac = unwrap(a)
        b, bc = unwrap(b)
        if isinstance(a, Unknown) or isinstance(b, Unknown):
            return Unknown("comparison with a run-time value", merge(a.conds if isinstance(a, Unknown) else (),
                                                                       b.conds if isinstance(b, Unknown) else ()))
        if a is None or b is None:
            return a is None and b is None  # `nullptr`: a found element is never null
        if isinstance(a, IterRef) and isinstance(b, IterRef):
            return a.seq is b.seq and a.idx == b.idx
        if isinstance(a, Enum) and isinstance(b, int) and not isinstance(b, bool):
            return a.ord == b
        if isinstance(b, Enum) and isinstance(a, int) and not isinstance(a, bool):
            return b.ord == a
        if isinstance(a, Sym) or isinstance(b, Sym):
            return a == b if (isinstance(a, Sym) and isinstance(b, Sym)) else Unknown("symbolic comparison")
        if isinstance(a, (list, Rec)) or isinstance(b, (list, Rec)):
            return Unknown("comparison of aggregates")
        return a == b

    def eval_bin(self, node, env):
        _, op, ln, rn = node
        lv = self.eval(ln, env)
        lp, lc = unwrap(lv)
        if op in ("&&", "||"):
            lt = truthy(lp)
            if not isinstance(lt, Unknown):
                if op == "&&" and not lt:
                    return mk_cond(False, lc)
                if op == "||" and lt:
                    return mk_cond(True, lc)
                rv = self.eval(rn, env)
                return mk_cond(rv, lc)
            rv = self.eval(rn, env)
            rp, rc = unwrap(rv)
            rt = truthy(rp)
            if not isinstance(rt, Unknown):
                if op == "&&" and not rt:
                    return mk_cond(False, rc)
                if op == "||" and rt:
                    return mk_cond(True, rc)
            return Unknown("run-time condition", merge(lp.conds if isinstance(lp, Unknown) else (),
                                                       rp.conds if isinstance(rp, Unknown) else ()))
        rv = self.eval(rn, env)
        rp, rc = unwrap(rv)
        conds = merge(lc, rc)
        if isinstance(lp, Unknown) or isinstance(rp, Unknown):
            unk, other = (lp, rp) if isinstance(lp, Unknown) else (rp, lp)
            marks = merge(lp.conds if isinstance(lp, Unknown) else (), rp.conds if isinstance(rp, Unknown) else ())
            if "HOST_ISA:?" in marks and isinstance(other, Sym) and other.name.startswith("dnnl_cpu_isa_"):
                isa = other.name[len("dnnl_cpu_isa_"):]
                marks = tuple("HOST_ISA:%s%s" % (op, isa) if m == "HOST_ISA:?" else m for m in marks)
            return Unknown("run-time comparison", merge(conds, marks))
        try:
            if op == "==":
                return mk_cond(self.equals(lp, rp), conds)
            if op == "!=":
                eq = self.equals(lp, rp)
                return mk_cond(eq if isinstance(eq, Unknown) else not eq, conds)
            if isinstance(lp, Enum) and isinstance(rp, Enum):
                lp, rp = lp.ord, rp.ord
            if isinstance(lp, Enum):
                lp = lp.ord
            if isinstance(rp, Enum):
                rp = rp.ord
            if isinstance(lp, (int, float)) and isinstance(rp, (int, float)):
                if op == "<":
                    return mk_cond(lp < rp, conds)
                if op == ">":
                    return mk_cond(lp > rp, conds)
                if op == "<=":
                    return mk_cond(lp <= rp, conds)
                if op == ">=":
                    return mk_cond(lp >= rp, conds)
                if op == "+":
                    return mk_cond(lp + rp, conds)
                if op == "-":
                    return mk_cond(lp - rp, conds)
                if op == "*":
                    return mk_cond(lp * rp, conds)
                if op == "/" and rp != 0:
                    return mk_cond(lp // rp if isinstance(lp, int) and isinstance(rp, int) else lp / rp, conds)
                if op == "%" and rp != 0 and isinstance(lp, int) and isinstance(rp, int):
                    return mk_cond(lp % rp, conds)
                if op in ("|", "&", "^") and isinstance(lp, int) and isinstance(rp, int):
                    return mk_cond({"|": lp | rp, "&": lp & rp, "^": lp ^ rp}[op], conds)
                if op in ("<<", ">>") and isinstance(lp, int) and isinstance(rp, int) and 0 <= rp < 64:
                    return mk_cond(lp << rp if op == "<<" else lp >> rp, conds)
            if op == "+" and isinstance(lp, str) and isinstance(rp, str):
                return mk_cond(lp + rp, conds)
            if op == "+" and isinstance(lp, str) and isinstance(rp, (int, float)) and not isinstance(rp, bool):
                return mk_cond(lp, conds)
        except TypeError:
            pass
        return Unknown("operator %s over these operands" % op, conds)

    def eval_un(self, node, env):
        _, op, inner = node
        value = self.eval(inner, env)
        plain, conds = unwrap(value)
        if isinstance(plain, Unknown):
            return plain
        if op == "!":
            t = truthy(plain)
            return t if isinstance(t, Unknown) else mk_cond(not t, conds)
        if op == "-" and isinstance(plain, (int, float)):
            return mk_cond(-plain, conds)
        if op == "+":
            return value
        return Unknown("unary %s" % op, conds)

    def eval_tern(self, node, env):
        _, cond_node, a, b = node
        value = self.eval(cond_node, env)
        plain, conds = unwrap(value)
        cond = truthy(plain)
        if not isinstance(cond, Unknown):
            return mk_cond(self.eval(a if cond else b, env), conds)
        labels = self.condition_labels(cond, conds, "ternary")
        va = self.eval(a, env)
        vb = self.eval(b, env)
        pa, _ = unwrap(va)
        pb, _ = unwrap(vb)
        if not isinstance(pa, (Unknown, list, Rec)) and not isinstance(pb, (Unknown, list, Rec)) and pa == pb:
            return va
        return Unknown("ternary over a run-time condition", labels)

    def store(self, target, value, env):
        kind = target[0]
        if kind == "name":
            env.assign(target[2][-1], value)
        elif kind == "member":
            obj, _ = unwrap(self.eval(target[1], env))
            if isinstance(obj, Rec):
                obj.f[target[2]] = value
        elif kind == "index":
            obj, _ = unwrap(self.eval(target[1], env))
            idx, _ = unwrap(self.eval(target[2], env))
            if isinstance(obj, list) and isinstance(idx, int) and 0 <= idx < len(obj):
                obj[idx] = value
        elif kind == "paren":
            self.store(target[1], value, env)
        elif kind == "deref":
            self.store(target[1], value, env)

    def eval_assign(self, node, env):
        _, op, target, rhs, line = node
        self.pos[-1][1] = line
        if target[0] == "member" and target[2] in SKIP_FIELDS:
            return None  # a field no coverage fact reads: its right-hand side is never needed
        value = self.eval(rhs, env)
        if op != "=":
            current = self.eval(target, env)
            cp, cc = unwrap(current)
            vp, vc = unwrap(value)
            base = op[0]
            if isinstance(cp, str) and isinstance(vp, str) and base == "+":
                value = mk_cond(cp + vp, merge(cc, vc))
            elif isinstance(cp, (int, float)) and isinstance(vp, (int, float)) and base in "+-*":
                value = mk_cond({"+": cp + vp, "-": cp - vp, "*": cp * vp}[base], merge(cc, vc))
            elif isinstance(cp, int) and isinstance(vp, int) and base in "|&^":
                value = mk_cond({"|": cp | vp, "&": cp & vp, "^": cp ^ vp}[base], merge(cc, vc))
            else:
                value = Unknown("compound assignment %s" % op, merge(cc, vc))
        stored = copy_val(value)
        self.store(target, stored, env)
        return stored

    # --- calls -----------------------------------------------------------------------------
    def eval_call(self, node, env):
        _, fnode, arg_nodes, line = node
        self.pos[-1][1] = line
        if fnode[0] == "member":
            return self.eval_method(fnode, arg_nodes, env, line)
        args = [self.eval(a, env) for a in arg_nodes]
        self.pos[-1][1] = line  # a nested call on a later line moved the position: the call itself is here
        if fnode[0] == "name":
            parts = fnode[2]
            last = parts[-1]
            if len(parts) == 1:
                found, value = env.lookup(last)
                if found:
                    return self.call_value(value, args, env)
                has_this, this = env.lookup("this")
                if has_this and isinstance(this, Rec):
                    fd = self.corpus.find_method(this.ty, last, len(args))
                    if fd is not None:
                        return self.call_def(fd, args, this=this)
            builtin = self.builtin(last, parts, args, env)
            if builtin is not NotImplemented:
                return builtin
            return self.call_named(last, args, env.file, line,
                                   parts[-2] if len(parts) >= 2 else self.member_class())
        callee = self.eval(fnode, env)
        return self.call_value(callee, args, env)

    def call_value(self, callee, args, env):
        plain, conds = unwrap(callee)
        if isinstance(plain, Closure):
            return mk_cond(self.call_closure(plain, args), conds)
        if isinstance(plain, FnPtr):
            return mk_cond(self.call_named(plain.name, args, env.file, 0), conds)
        return Unknown("call of a non-function value", conds)

    def call_closure(self, closure, args):
        if self.depth > MAX_DEPTH:
            raise BudgetExceeded("call depth exceeded")
        env = Env(closure.env, closure.file)
        for (name, byref), arg in zip(closure.params, args):
            if name:
                env.vars[name] = arg if byref else copy_unlisted(arg)
        self.depth += 1
        saved = self.base
        self.base = len(self.amb)
        pending = getattr(self, "pending", None)
        self.pending = []
        try:
            self.run_block(closure.body[1], env)
            return None
        except ReturnSignal as ret:
            return self._final_return(ret.value)
        finally:
            self.base = saved
            self.depth -= 1
            self.pending = pending if pending is not None else []

    def _final_return(self, value):
        pend = getattr(self, "pending", [])
        if pend:
            conds = []
            for _v, tag in pend:
                conds.extend(tag)
            return mk_cond(value, tuple(dict.fromkeys(conds)))
        return value

    def call_named(self, name, args, file, line, qualifier=None):
        fd = None
        if qualifier:
            fd = self.corpus.find_func("%s::%s" % (qualifier, name), file, len(args), args)
        if fd is None:
            fd = self.corpus.find_func(name, file, len(args), args)
        if fd is None:
            if name in self.corpus.structs:
                if name == MAPPING_TYPE:
                    return self.default_value([MAPPING_TYPE], False)
                return Rec(name, {})
            return self.undefined_call(name)
        return self.call_def(fd, args)

    def registered_mappings(self, engine):
        """kernelspec::delegationBackendMappings(engine): the rows another backend's provider registers."""
        plain, _ = unwrap(engine)
        key = (plain.name if isinstance(plain, Sym) else getattr(plain, "name", "")).split("::")[-1]
        fd = self.providers.get(key)
        if fd is None:
            return Unknown("no provider registers engine %s" % key)
        if key not in self.provider_cache:
            sub = Interp(self.corpus)
            sub.providers = self.providers
            sub.provider_cache = self.provider_cache
            self.provider_cache[key] = None
            try:
                self.provider_cache[key] = sub.call_def(fd, [])
            except (Signal, BudgetExceeded):
                return Unknown("provider of engine %s did not evaluate" % key)
        cached = self.provider_cache[key]
        if cached is None:
            return Unknown("provider of engine %s depends on itself" % key)
        return copy_val(cached)

    def member_class(self):
        """The class whose out-of-line member is executing: its unqualified calls name its own members."""
        return self.classes[-1] if self.classes else None

    def undefined_call(self, name):
        if ISA_QUERY.search(name) or name == "dnnl_get_effective_cpu_isa":
            return Unknown("host ISA query %s" % name, ("HOST_ISA:?",))
        if DEVICE_QUERY.match(name) and ("Get" in name or "Query" in name or "Version" in name or "Capab" in name
                                         or "Is" in name or "Has" in name or "Device" in name):
            return Unknown("device query %s" % name, ("DEVICE_CAPABILITY:%s" % name,))
        return Unknown("call to %s, which is not in the scanned source" % name)

    def run_ctor(self, cls, args):
        for fd, inits in self.corpus.ctors[cls]:
            if not (sum(1 for p in fd.params if p.default is None) <= len(args) <= len(fd.params)):
                continue
            rec = Rec(cls, {})
            env = Env(None, fd.file)
            for index, param in enumerate(fd.params):
                if param.name is not None:
                    env.vars[param.name] = args[index] if index < len(args) else Unknown("missing argument")
            env.vars["this"] = rec
            self.pos.append([fd.file, fd.line])
            self.defs.append((fd.name, fd.file, fd.line))
            try:
                for member, window in inits:
                    rec.f[member] = self.eval_window(window, fd.file, env)
            finally:
                self.defs.pop()
                self.pos.pop()
            return rec
        return Rec(cls, {})

    def call_def(self, fd, args, this=None):
        if self.depth > MAX_DEPTH:
            raise BudgetExceeded("call depth exceeded in %s" % fd.name)
        ast = self.func_ast(fd)
        env = Env(None, fd.file)
        if this is not None:
            env.vars["this"] = this
        for index, param in enumerate(fd.params):
            if param.name is None:
                continue
            if index < len(args):
                value = args[index]
                if not param.byref:
                    value = copy_unlisted(value)
            elif param.default is not None:
                value = self.default_value_of(fd, index, env)
            else:
                value = Unknown("missing argument")
            env.vars[param.name] = value
        self.depth += 1
        saved = self.base
        self.base = len(self.amb)
        pending = getattr(self, "pending", None)
        self.pending = []
        self.pos.append([fd.file, fd.line])
        self.defs.append((fd.name, fd.file, fd.line))
        self.classes.append(fd.name.split("::")[0] if "::" in fd.name else None)
        try:
            self.run_block(ast, env)
            return None
        except ReturnSignal as ret:
            return self._built_by(fd, self._final_return(ret.value))
        except ThrowSignal as sig:
            self.threw.append(tuple(sig.where) if sig.where else ("?", 0))
            return Unknown("the function reached a throw")
        finally:
            self.classes.pop()
            self.defs.pop()
            self.pos.pop()
            self.base = saved
            self.depth -= 1
            self.pending = pending if pending is not None else []

    def default_value_of(self, fd, index, env):
        node = fd.default_ast.get(index)
        if node is None:
            toks, pair, a, b = fd.params[index].default
            parser = Parser(self.corpus, toks, pair, a, b, toks[a].g)
            if toks[a].t == "{" and toks[a].kind == "op":
                node = parser.parse_init_list(None)
            else:
                node = parser.parse_assign()
            fd.default_ast[index] = node
        return self.eval(node, Env(None, fd.file))

    # --- builtins and methods ---------------------------------------------------------------
    def builtin(self, name, parts, args, env):
        if name in ("delegate", "delegateUniform"):
            return args[0] if args else Unknown("delegate without a mapping")
        if name == "withLiteral":
            return args[0] if args else Unknown("withLiteral without a mapping")
        if name in ("move", "forward", "ref", "cref"):
            return args[0] if args else None
        if name in ("vector", "array", "list", "initializer_list", "deque"):
            if not args:
                return []
            return self.construct([name], args, False)
        if name == "string" and parts[0] in ("std", "string"):
            return unwrap(args[0])[0] if args and isinstance(unwrap(args[0])[0], str) else ""
        if name in ("make_pair", "make_tuple", "tie", "pair"):
            return Rec("pair", {"first": args[0] if args else None, "second": args[1] if len(args) > 1 else None,
                                "third": args[2] if len(args) > 2 else None})
        if name in ("min", "max") and len(args) == 2:
            a, ac = unwrap(args[0])
            b, bc = unwrap(args[1])
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return mk_cond(min(a, b) if name == "min" else max(a, b), merge(ac, bc))
            return Unknown("%s over non-numbers" % name)
        if name in ("THROW_EXCEPTION", "THROW_EXCEPTION_IF"):
            raise ThrowSignal(self.where())
        if name == "delegationBackendMappings" and args:
            return self.registered_mappings(args[0])
        if name == "dnnl_get_effective_cpu_isa":
            return Unknown("host ISA query", ("HOST_ISA:?",))
        if name in ("size", "strlen") and len(args) == 1:
            plain, _c = unwrap(args[0])
            if isinstance(plain, (list, str)):
                return len(plain)
        if name in ("find", "count") and len(args) == 3 and isinstance(unwrap(args[0])[0], IterRef):
            return self.search_range(name, args)
        if name == "static_assert":
            return None
        if name == "to_string" and len(args) == 1:
            plain, conds = unwrap(args[0])
            if isinstance(plain, Enum):
                plain = plain.ord
            if isinstance(plain, bool):
                plain = int(plain)
            if isinstance(plain, int):
                return mk_cond(str(plain), conds)
            if isinstance(plain, Sym):
                # a vendor enumerator (dnnl_graph_op_matmul): its number lives in the vendor header outside the scanned
                # source, so the text is the enumerator's own name -- one stable label for the entry or attribute it names
                return mk_cond(plain.name.split("::")[-1], conds)
            return Unknown("to_string of a non-integer value", conds)
        if name in ("tolower", "toupper") and len(args) == 1:
            plain, conds = unwrap(args[0])
            if isinstance(plain, int) and not isinstance(plain, bool):
                ch = chr(plain)
                return mk_cond(ord(ch.lower() if name == "tolower" else ch.upper()), conds)
        return NotImplemented

    def search_range(self, name, args):
        """std::find / std::count over [first, last): the first equal element (or the end iterator), or the count."""
        first, last, needle = (unwrap(a) for a in args)
        start, stop, (want, want_conds) = first[0], last[0], needle
        upto = stop.idx if isinstance(stop, IterRef) else len(start.seq)
        found = 0
        for position in range(start.idx, upto):
            item, item_conds = unwrap(start.seq[position])
            eq = self.equals(item, want)
            if isinstance(eq, Unknown):
                return Unknown("element comparison of a search", eq.conds)
            if eq:
                if name == "find":
                    return mk_cond(IterRef(start.seq, position), merge(item_conds, want_conds))
                found += 1
        return IterRef(start.seq, upto) if name == "find" else found

    def eval_method(self, fnode, arg_nodes, env, line):
        _, obj_node, name = fnode
        if obj_node[0] == "member" and obj_node[2] in SKIP_FIELDS:
            return None  # a method on a field no coverage fact reads
        obj = self.eval(obj_node, env)
        plain, conds = unwrap(obj)
        hint = plain.elem if isinstance(plain, TList) and name in ("push_back", "emplace_back") else None
        args = [self.eval_init(a, env, hint) if (hint is not None and a[0] == "init") else self.eval(a, env)
                for a in arg_nodes]
        self.pos[-1][1] = line
        self.tick()
        if isinstance(plain, list):
            return self.list_method(plain, conds, name, args)
        if isinstance(plain, str):
            if name in ("size", "length"):
                return len(plain)
            if name == "empty":
                return len(plain) == 0
            if name in ("c_str", "str", "data"):
                return plain
            return Unknown("string method %s" % name)
        if isinstance(plain, Rec):
            if plain.ty in ("pair", "tuple") and name in ("first", "second"):
                return plain.f.get(name)
            if plain.ty == "VendorElementMap" and name in ("mapped", "find") and args:
                kind = unwrap(self.call_named("elementKind", [args[0]], env.file, 0))[0]
                entries = unwrap(plain.f.get("entries"))[0]
                if isinstance(kind, Enum) and isinstance(entries, list):
                    for entry in entries:
                        pair = unwrap(entry)[0]
                        if isinstance(pair, list) and pair and unwrap(pair[0])[0] == kind:
                            if name == "find" and len(arg_nodes) == 2 and len(pair) > 1:
                                self.store(arg_nodes[1], pair[1], env)  # the out-parameter takes the vendor element
                            return mk_cond(True, conds)
                    return mk_cond(False, conds)
                return Unknown("element kind of a type")
            fd = self.corpus.find_method(plain.ty, name, len(args))
            if fd is not None:
                return mk_cond(self.call_def(fd, args, this=plain), conds)
            return Unknown("method %s of %s" % (name, plain.ty))
        if isinstance(plain, IterRef):
            return Unknown("iterator method %s" % name)
        if isinstance(plain, Closure) and name == "operator()":
            return self.call_closure(plain, args)
        if isinstance(plain, Unknown):
            if name == "capability":
                # a vendor primitive's own admission: what the vendor library accepts at run time
                return Unknown("vendor primitive capability()", merge(plain.conds, ("DEVICE_CAPABILITY:capability",)))
            return Unknown("method %s of a run-time value" % name, plain.conds)
        if isinstance(plain, Sym):
            return self.method_on_symbol(plain, name, args)
        return Unknown("method %s of %s" % (name, type(plain).__name__), conds)

    def method_on_symbol(self, sym, name, args):
        full = sym.name
        if full in ("DataTypeUtils",) or name in ("asString",):
            return Unknown("method %s::%s" % (full, name))
        return self.undefined_call(name) if DEVICE_QUERY.match(name) else Unknown("method %s of symbol %s" % (name, full))

    def stamp(self, value):
        """Record where a mapping first enters a list: the call chain at that moment."""
        plain, _ = unwrap(value)
        if isinstance(plain, Rec) and plain.chain is None:
            plain.chain = tuple((p[0], p[1]) for p in self.pos)
            plain.reg = self.defs[-1] if self.defs else None
        return value

    def list_method(self, seq, conds, name, args):
        if name in ("push_back", "emplace_back", "push", "emplace"):
            if args:
                value = args[0]
                if name in ("emplace_back", "emplace") and len(args) > 1:
                    value = Rec("pair", {"first": args[0], "second": args[1]})
                seq.append(self.wrap(copy_val(self.stamp(value))))
            return None
        if name == "insert":
            if len(args) >= 3 and isinstance(unwrap(args[1])[0], IterRef):
                src = unwrap(args[1])[0]
                stop = unwrap(args[2])[0]
                upto = stop.idx if isinstance(stop, IterRef) else len(src.seq)
                for item in src.seq[src.idx:upto]:
                    seq.append(self.wrap(copy_val(self.stamp(item))))
            elif len(args) == 2:
                seq.append(self.wrap(copy_val(self.stamp(args[1]))))
            return None
        if name == "size":
            return mk_cond(len(seq), conds)
        if name == "empty":
            return mk_cond(len(seq) == 0, conds)
        if name in ("begin", "cbegin"):
            return IterRef(seq, 0)
        if name in ("end", "cend"):
            return IterRef(seq, len(seq))
        if name == "back":
            return mk_cond(seq[-1], conds) if seq else Unknown("back of an empty list")
        if name == "front":
            return mk_cond(seq[0], conds) if seq else Unknown("front of an empty list")
        if name == "at" and args:
            idx = unwrap(args[0])[0]
            if isinstance(idx, int) and 0 <= idx < len(seq):
                return mk_cond(seq[idx], conds)
            return Unknown("index outside the list")
        if name == "clear":
            del seq[:]
            return None
        if name in ("reserve", "shrink_to_fit"):
            return None
        if name == "resize" and args:
            n = unwrap(args[0])[0]
            if isinstance(n, int):
                if n < len(seq):
                    del seq[n:]
                else:
                    seq.extend(Unknown("value-initialized element") for _ in range(min(n - len(seq), 4096)))
            return None
        if name == "data":
            return seq
        if name in ("count", "find", "contains") and args:
            needle = unwrap(args[0])[0]
            for item in seq:
                eq = self.equals(item, needle)
                if eq is True:
                    return True if name != "find" else IterRef(seq, 0)
            return False if name != "find" else IterRef(seq, len(seq))
        return Unknown("list method %s" % name, conds)


# ---------------------------------------------------------------------------------------------
# inventory
# ---------------------------------------------------------------------------------------------
def backend_id(engine):
    token = engine.lower()
    for suffix in ("_delegation_eager",):
        if token.endswith(suffix):
            token = token[:-len(suffix)]
    return token


def relpath(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def collect_files():
    files = []
    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in SUFFIXES:
                files.append(p)
    for f in SCAN_FILES:
        if (ROOT / f).is_file():
            files.append(ROOT / f)
    return files


def load_corpus(files=None):
    """files: dict rel -> text (the fixture form), or None for the repository."""
    corpus = Corpus()
    if files is None:
        for p in collect_files():
            corpus.add_file(relpath(p), p.read_text(errors="replace"))
    else:
        for rel, text in files.items():
            corpus.add_file(rel, text)
    corpus.finish()
    return corpus


def call_args(toks, pair, open_idx):
    close = pair.get(open_idx)
    if close is None:
        return [], open_idx + 1
    args = []
    cur = []
    j = open_idx + 1
    angle = 0
    while j < close:
        tk = toks[j]
        if tk.kind == "op" and tk.t in ("(", "[", "{"):
            k = pair.get(j, j)
            cur.append((j, k))
            j = k + 1
            continue
        if tk.kind == "op" and tk.t == "," and angle == 0:
            args.append(cur)
            cur = []
        else:
            cur.append((j, j))
        j += 1
    if cur:
        args.append(cur)
    return args, close + 1


def arg_tokens(toks, arg):
    out = []
    for a, b in arg:
        out.extend(toks[a:b + 1])
    return out


class Inventory:
    def __init__(self, corpus):
        self.corpus = corpus
        self.backends = {}
        self.unresolved = []
        self.meta = {}  # backend -> {"deviceEngine": str, "registration": "file:line"}
        self._seen_unresolved = set()
        self.undecided = {}  # condition text -> why the interpreter could not decide it

    def note(self, backend, source, text, why):
        key = (backend, source, text, why)
        if key in self._seen_unresolved:
            return
        self._seen_unresolved.add(key)
        self.unresolved.append({"backend": backend, "source": source, "text": text, "why": why})

    # --- discovery -------------------------------------------------------------------------
    def eager_registrations(self):
        out = []
        for rel, (toks, pair) in self.corpus.files.items():
            if rel.endswith("DelegationBackend.cpp") or rel.endswith("DelegationBackend.h"):
                continue
            for i, tk in enumerate(toks):
                if tk.kind != "id" or tk.t not in ("registerDelegationBackendProvider", "registerDelegationBackend",
                                                  "registerDerivedDelegationHelpers"):
                    continue
                if i + 1 >= len(toks) or toks[i + 1].t != "(":
                    continue
                if i > 0 and toks[i - 1].t in ("bool", "void"):
                    continue
                args, _ = call_args(toks, pair, i + 1)
                out.append((rel, toks, pair, i, tk, args))
        return out

    def run(self):
        self.providers = {}
        registrations = self.eager_registrations()
        for rel, toks, pair, i, tk, args in registrations:
            if tk.t == "registerDelegationBackendProvider" and len(args) >= 4:
                engine = [t.t for t in arg_tokens(toks, args[1]) if t.kind == "id"]
                ops_fn = self.fn_ref(toks, args[3])
                fd = self.corpus.find_func(ops_fn, rel, 0) if ops_fn else None
                if engine and fd is not None:
                    self.providers[engine[-1]] = fd
        for rel, toks, pair, i, tk, args in registrations:
            source = "%s:%d" % (rel, tk.line)
            if tk.t != "registerDelegationBackendProvider":
                self.note("?", source, tk.t + "(...)",
                          "a registration call other than registerDelegationBackendProvider: its op list is built "
                          "outside the provider form this reader follows")
                continue
            self.eager_provider(rel, toks, pair, i, tk, args, source)
        self.graph_lanes()
        return self

    # --- eager vendors ---------------------------------------------------------------------
    def fn_ref(self, toks, arg):
        ts = [t for t in arg_tokens(toks, arg) if t.t != "&"]
        ids = [t.t for t in ts if t.kind == "id"]
        if not ids:
            return None
        return ids[-1]

    def device_engine(self, name, file):
        fd = self.corpus.find_func(name, file, 0)
        if fd is None:
            return None
        toks = fd.toks
        for j in range(fd.a, fd.b - 2):
            if toks[j].t == "engine" and toks[j + 1].t == "=" and toks[j + 2].kind == "str":
                return unquote(toks[j + 2].t)
        return None

    def eager_provider(self, rel, toks, pair, i, tk, args, source):
        if len(args) < 4:
            self.note("?", source, "registerDelegationBackendProvider(...)", "fewer than four arguments")
            return
        name_toks = arg_tokens(toks, args[0])
        label = unquote(name_toks[0].t) if name_toks and name_toks[0].kind == "str" else None
        device_fn = self.fn_ref(toks, args[2])
        ops_fn = self.fn_ref(toks, args[3])
        engine = self.device_engine(device_fn, rel) if device_fn else None
        backend = backend_id(engine or label or "unknown")
        guard = " && ".join(tk.g) if tk.g else None
        if ops_fn is None:
            self.note(backend, source, "registerDelegationBackendProvider(...)", "the op-list argument is not a function")
            return
        ip = Interp(self.corpus)
        ip.providers = self.providers
        fd = self.corpus.find_func(ops_fn, rel, 0)
        if fd is None:
            self.note(backend, source, ops_fn, "the op-list function is not defined in the scanned source")
            return
        value = self.evaluate(ip, fd, backend, source)
        entry = self.backends.setdefault(backend, {"family": "eager", "engine": None, "sdkGuard": guard,
                                                   "mappings": []})
        if entry["sdkGuard"] is None:
            entry["sdkGuard"] = guard
        self.meta[backend] = {"deviceEngine": engine, "registration": source, "label": label}
        self.emit(ip, backend, value, entry)

    def evaluate(self, ip, fd, backend, source):
        try:
            return ip.call_def(fd, [])
        except ThrowSignal as sig:
            where = "%s:%s" % tuple(sig.where) if sig.where else "?"
            self.note(backend, "%s:%d" % (fd.file, fd.line), fd.name, "evaluation reached a throw at %s" % where)
        except Signal:
            self.note(backend, "%s:%d" % (fd.file, fd.line), fd.name, "evaluation ended on a control-flow signal")
        except BudgetExceeded as err:
            self.note(backend, "%s:%d" % (fd.file, fd.line), fd.name, str(err))
        except ParseError as err:
            self.note(backend, "%s:%d" % (fd.file, fd.line), fd.name, "unparsed: %s" % err)
        return []

    # --- graph lanes -----------------------------------------------------------------------
    def graph_lanes(self):
        engines = self.corpus.engine_consts
        for rel, (toks, pair) in self.corpus.files.items():
            for i, tk in enumerate(toks):
                if tk.kind != "id" or tk.t != "registerLaneTables":
                    continue
                j = i + 1
                if j < len(toks) and toks[j].t == "<":
                    k = skip_angle(toks, pair, j, len(toks))
                    j = k if k is not None else j
                if j >= len(toks) or toks[j].t != "(":
                    continue
                if i > 0 and toks[i - 1].t in ("bool", "void"):
                    continue
                args, _ = call_args(toks, pair, j)
                if len(args) < 2:
                    continue
                const = [t.t for t in arg_tokens(toks, args[0]) if t.kind == "id"]
                lane_fn = self.fn_ref(toks, args[1])
                if not const or lane_fn is None:
                    continue
                engine = engines.get(const[-1])
                if engine is None:
                    continue
                self.lane(rel, engine, lane_fn, "%s:%d" % (rel, tk.line))

    def lane(self, rel, engine, lane_fn, source):
        fd = self.corpus.find_func(lane_fn, rel, 0)
        if fd is None:
            return
        toks, pair = fd.toks, fd.pair
        mapping_fn = None
        for j in range(fd.a, fd.b):
            if toks[j].kind == "id" and toks[j].t == "KernelLane":
                k = j + 1
                if k < fd.b and toks[k].t == "<":
                    k = skip_angle(toks, pair, k, fd.b) or k
                while k < fd.b and toks[k].kind == "id":
                    k += 1
                if k < fd.b and toks[k].t == "{":
                    args, _ = call_args(toks, pair, k)
                    if len(args) >= 4:
                        last = arg_tokens(toks, args[3])
                        if last and last[0].kind == "id" and len(last) >= 3 and last[1].t == "(" and last[2].t == ")":
                            mapping_fn = last[0].t
                        elif last:
                            self.note("graph:" + engine, "%s:%d" % (rel, toks[k].line), " ".join(t.t for t in last),
                                      "the lane's mapping argument is not a call of a mapping function")
                break
        if mapping_fn is None:
            return
        # an eager backend that shares the engine name keeps the plain id; the graph lane is suffixed
        backend = engine + "_graph" if engine in self.backends else engine
        mfd = self.corpus.find_func(mapping_fn, rel, 0)
        if mfd is None:
            self.note(backend, source, mapping_fn, "the lane's mapping function is not defined in the scanned source")
            return
        ip = Interp(self.corpus)
        ip.providers = self.providers
        value = self.evaluate(ip, mfd, backend, source)
        entry = self.backends.setdefault(backend, {"family": "graph", "engine": engine, "sdkGuard": None, "mappings": []})
        self.meta[backend] = {"deviceEngine": engine, "registration": source, "label": engine}
        self.emit(ip, backend, value, entry)

    # --- emission --------------------------------------------------------------------------
    def emit(self, ip, backend, value, entry):
        plain, _conds = unwrap(value)
        self.undecided = ip.undecided
        if not isinstance(plain, list):
            self.note(backend, "?:0", "ops", "the registration function did not return a list (%s)" %
                      (plain.why if isinstance(plain, Unknown) else type(plain).__name__))
            plain = []
        for src_file, src_line in dict.fromkeys(ip.threw):
            self.note(backend, "%s:%d" % (src_file, src_line), "throw",
                      "evaluation reached this throw, so the value it guards is not decided from source")
        for src_file, src_line, text, why in ip.bad:
            self.note(backend, "%s:%d" % (src_file, src_line), text, "statement not understood by the reader: " + why)
        for src_file, src_line, text, why in ip.runtime:
            self.note(backend, "%s:%d" % (src_file, src_line), text, "run-time fact without a named condition: " + why)
        for element in plain:
            m, conds = unwrap(element)
            where = self.origin(m) if isinstance(m, Rec) else "?:0"
            if not isinstance(m, Rec) or "semantic" not in m.f:
                self.note(backend, where, "element of the registered list",
                          "not a ProgramApiMapping: %s" % (m.why if isinstance(m, Unknown) else type(m).__name__))
                continue
            record = self.mapping_record(backend, m, conds, where)
            if record is not None:
                entry["mappings"].append(record)

    def origin(self, rec):
        chain = rec.chain or ()
        pick = None
        for file, line in reversed(chain):
            if not file.startswith(SHARED_BUILDER_DIR):
                pick = (file, line)
                break
        if pick is None and chain:
            pick = chain[0]
        return "%s:%d" % pick if pick else "?:0"

    def type_list(self, backend, rec, field, where):
        raw = rec.f.get(field, [])
        plain, conds = unwrap(raw)
        if isinstance(plain, Unknown):
            if not plain.conds:
                self.note(backend, where, "%s of %s/%s" % (field, self.text(rec.f.get("api")),
                                                          self.text(rec.f.get("entry"))), plain.why)
            return None, merge(conds, plain.conds)
        if not isinstance(plain, list):
            self.note(backend, where, field, "not a list of types (%s)" % type(plain).__name__)
            return None, conds
        names = []
        gathered = list(conds)
        for el in plain:
            p, c = unwrap(el)
            gathered.extend(c)
            if isinstance(p, Enum) and p.ty == "DataType":
                names.append(p.name)
            elif isinstance(p, Unknown):
                if not p.conds:
                    self.note(backend, where, "%s of %s/%s" % (field, self.text(rec.f.get("api")),
                                                              self.text(rec.f.get("entry"))), p.why)
                return None, merge(tuple(gathered), p.conds)
            else:
                self.note(backend, where, field, "element is not a DataType (%r)" % (p,))
                return None, tuple(gathered)
        if not names:
            return None, tuple(dict.fromkeys(gathered))
        return list(dict.fromkeys(names)), tuple(dict.fromkeys(gathered))

    @staticmethod
    def text(value):
        plain, _ = unwrap(value)
        return plain if isinstance(plain, str) else "?"

    def string_field(self, backend, rec, field, where):
        plain, conds = unwrap(rec.f.get(field))
        if isinstance(plain, str) and plain:
            return plain, conds
        why = plain.why if isinstance(plain, Unknown) else "empty or non-literal"
        self.note(backend, where, "%s of a registered mapping" % field, why)
        return None, conds

    def mapping_record(self, backend, rec, conds, where):
        semantic, c1 = self.string_field(backend, rec, "semantic", where)
        api, c2 = self.string_field(backend, rec, "api", where)
        entry, c3 = self.string_field(backend, rec, "entry", where)
        route_plain, c4 = unwrap(rec.f.get("route"))
        route = route_plain.name if isinstance(route_plain, Enum) else None
        if route is None:
            self.note(backend, where, "route of a registered mapping", "not an enumerator")
        compute, cc = self.type_list(backend, rec, "computeTypes", where)
        storage, cs = self.type_list(backend, rec, "storageTypes", where)
        if semantic is None or api is None or entry is None or route is None:
            return None
        gathered = _named_isa_query(tuple(conds) + c1 + c2 + c3 + c4 + cc + cs)
        runtime = [c for c in gathered if c.startswith("RUNTIME:")]
        for c in runtime:
            text = c[len("RUNTIME:"):]
            reason = self.undecided.get(text)
            self.note(backend, where, text,
                      "mapping registered under a condition with no named fact (%s/%s)%s" %
                      (api, entry, "; undecided because: " + reason if reason else ""))
        # the mapping's own registration (`source`: where it entered the list) and its own builder: the outermost function that
        # returned the mapping value (`builder`: its definition; `builderFunction`: its name), the functions that returned it from
        # the one that created it outward (`builderChain`), and the statement that created it (`builtAt`)
        born = rec.born
        steps = list(rec.built) or ([tuple(born[:3])] if born else [])
        record = {"semantic": semantic, "route": route, "api": api, "entry": entry, "computeTypes": compute,
                  "storageTypes": storage, "typeConditions": list(gathered), "source": where,
                  "builder": "%s:%d" % (steps[-1][1], steps[-1][2]) if steps else None,
                  "builderFunction": steps[-1][0] if steps else None,
                  "builderChain": ["%s %s:%d" % step for step in steps],
                  "builtAt": "%s:%d" % (born[1], born[3]) if born else None,
                  "registrar": "%s:%d" % (rec.reg[1], rec.reg[2]) if rec.reg else None,
                  "registrarFunction": rec.reg[0] if rec.reg else None,
                  "constraints": self.attribute_list(backend, rec, "constraints", where),
                  "attributes": self.attribute_maps(backend, rec, where),
                  "capabilities": self.capability_mask(backend, rec, where),
                  "contracts": self.contract_list(backend, rec, where)}
        # the conditions every constraint / attribute entry carries name the host ISA query the same way the mapping's own
        # conditions do (an unnamed `HOST_ISA:?` mark is the query itself)
        for field in ("constraints", "attributes"):
            _name_isa_queries_in(record[field])
        # every part of a field the interpreter could not decide, and that names no condition, is one unresolved line
        # (the attribute lists note their own elements above); a decided field never reaches here
        for field in ("attributes", "capabilities", "contracts"):
            value = record[field]
            parts = value if isinstance(value, list) else [value]
            for part in parts:
                if isinstance(part, dict) and part.get("unread") and not part.get("conditions"):
                    self.note(backend, where, "%s of %s/%s" % (field, api, entry), part["unread"])
        return record

    # --- v12 (D1): the fields that decide whether a mapping resolves ---------------------------
    @staticmethod
    def scalar_value(p):
        """A literal of an attribute value as JSON data (an Enum as its name), or None when it is not one."""
        if isinstance(p, Enum):
            return p.name
        if isinstance(p, bool) or isinstance(p, (int, float, str)):
            return p
        return None

    def scalar_list(self, raw):
        """([value], [named condition], why | None) of a list of literals; why when an element is not a literal."""
        plain, conds = unwrap(raw)
        gathered = list(conds)
        if isinstance(plain, Unknown):
            return None, list(dict.fromkeys(gathered + list(plain.conds))), plain.why
        if not isinstance(plain, list):
            return None, gathered, "not a list (%s)" % type(plain).__name__
        out = []
        for element in plain:
            p, c = unwrap(element)
            gathered.extend(c)
            if isinstance(p, Unknown):
                return None, list(dict.fromkeys(gathered + list(p.conds))), p.why
            value = self.scalar_value(p)
            if value is None:
                return None, list(dict.fromkeys(gathered)), "element is not a literal (%r)" % (p,)
            out.append(value)
        return out, list(dict.fromkeys(gathered)), None

    def attribute_entry(self, element, named=True):
        """One ProgramAttribute as {"name", "kind", "values", "conditions", "unread"}: kind INTEGERS | REALS | TEXT (the
        values are the integers / reals, or the one text); a part the interpreter cannot decide is None with `unread` naming
        why and `conditions` the named conditions it carries (a run-time value is a named condition, never a guess)."""
        plain, conds = unwrap(element)
        out = {"name": None, "kind": None, "values": None, "conditions": list(conds), "unread": None}
        if isinstance(plain, Unknown):
            out["conditions"] = list(dict.fromkeys(out["conditions"] + list(plain.conds)))
            out["unread"] = plain.why
            return out
        if not isinstance(plain, Rec):
            out["unread"] = "not a ProgramAttribute (%s)" % type(plain).__name__
            return out
        name, nc = unwrap(plain.f.get("name"))
        out["conditions"] = list(dict.fromkeys(out["conditions"] + list(nc)))
        if isinstance(name, str):
            out["name"] = name
        elif not named:
            pass  # a projection's literal states a value; its API name is the projection's target
        else:
            out["unread"] = "the attribute name is not a literal: %s" % (name.why if isinstance(name, Unknown) else name)
            if isinstance(name, Unknown):
                out["conditions"] = list(dict.fromkeys(out["conditions"] + list(name.conds)))
        # `ProgramAttribute::Kind` is an enumeration nested in the struct, so the interpreter holds an enumerator of it as a
        # symbol (its qualified name); a builder that never sets `kind` leaves the struct's default, `Kind::INTEGERS`
        # (KernelTemplates.h `Kind kind = Kind::INTEGERS;`)
        if "kind" in plain.f:
            kind, kc = unwrap(plain.f.get("kind"))
        else:
            kind, kc = Enum("ProgramAttribute::Kind", "INTEGERS", 0), ()
        out["conditions"] = list(dict.fromkeys(out["conditions"] + list(kc)))
        if isinstance(kind, Sym):
            kind = Enum("ProgramAttribute::Kind", kind.name.split("::")[-1], -1)
        if not isinstance(kind, Enum) or kind.name not in ("INTEGERS", "REALS", "TEXT"):
            out["unread"] = out["unread"] or "the attribute kind is not an enumerator of ProgramAttribute::Kind"
            return out
        out["kind"] = kind.name
        if kind.name == "TEXT":
            text, tc = unwrap(plain.f.get("text"))
            out["conditions"] = list(dict.fromkeys(out["conditions"] + list(tc)))
            if isinstance(text, str):
                out["values"] = [text]
            elif isinstance(text, Unknown) and text.why.startswith("method str of a run-time value"):
                # a text built at run time by a string stream (the canonical key of an expression graph): the constraint is
                # real and named, its value is one opaque string the source does not state, so the join compares by name
                out["opaque"] = text.why
                out["conditions"] = list(dict.fromkeys(out["conditions"] + list(text.conds)))
            else:
                out["unread"] = out["unread"] or "the text value is not a literal: %s" % (
                    text.why if isinstance(text, Unknown) else text)
                if isinstance(text, Unknown):
                    out["conditions"] = list(dict.fromkeys(out["conditions"] + list(text.conds)))
            return out
        values, vc, why = self.scalar_list(plain.f.get("integers" if kind.name == "INTEGERS" else "reals"))
        out["conditions"] = list(dict.fromkeys(out["conditions"] + vc))
        if values is None:
            out["unread"] = out["unread"] or why
        else:
            out["values"] = values
        return out

    def attribute_list(self, backend, rec, field, where):
        """[attribute_entry] of a ProgramAttribute list field (constraints), or {"unread": why, "conditions": [...]} when the
        list itself is not decided."""
        plain, conds = unwrap(rec.f.get(field, []))
        if isinstance(plain, Unknown):
            return {"unread": plain.why, "conditions": list(dict.fromkeys(list(conds) + list(plain.conds)))}
        if not isinstance(plain, list):
            return {"unread": "not a list (%s)" % type(plain).__name__, "conditions": list(conds)}
        entries = []
        for element in plain:
            entry = self.attribute_entry(element)
            if entry["unread"] and not entry["conditions"]:
                self.note(backend, where, "%s of %s/%s" % (field, self.text(rec.f.get("api")), self.text(rec.f.get("entry"))),
                          entry["unread"])
            entries.append(entry)
        return entries

    def attribute_maps(self, backend, rec, where):
        """[{"target", "source", "literal": attribute_entry | None, "unread"}] of the ProgramAttributeMap list."""
        plain, conds = unwrap(rec.f.get("attributes", []))
        if isinstance(plain, Unknown):
            return {"unread": plain.why, "conditions": list(dict.fromkeys(list(conds) + list(plain.conds)))}
        if not isinstance(plain, list):
            return {"unread": "not a list (%s)" % type(plain).__name__, "conditions": list(conds)}
        out = []
        for element in plain:
            p, c = unwrap(element)
            if isinstance(p, list) and len(p) in (2, 3):
                # a braced `{target, source, literal}` the interpreter holds as a plain list: the struct's own member order
                p = Rec("ProgramAttributeMap", {"target": p[0], "source": p[1],
                                                "literal": p[2] if len(p) == 3 else Rec("ProgramAttribute", {})})
            if not isinstance(p, Rec):
                why = p.why if isinstance(p, Unknown) else "not a ProgramAttributeMap (%s)" % type(p).__name__
                out.append({"target": None, "source": None, "literal": None, "unread": why,
                            "conditions": list(dict.fromkeys(list(c) + (list(p.conds) if isinstance(p, Unknown) else [])))})
                continue
            target, tc = unwrap(p.f.get("target"))
            source, sc = unwrap(p.f.get("source"))
            literal_raw = p.f.get("literal")
            if isinstance(unwrap(literal_raw)[0], list):
                # `{"", Kind::INTEGERS, {0}, {}, ""}`: the ProgramAttribute members in declaration order
                parts = unwrap(literal_raw)[0]
                literal_raw = Rec("ProgramAttribute", dict(zip(("name", "kind", "integers", "reals", "text"), parts)))
            literal = (self.attribute_entry(literal_raw, named=False)
                       if isinstance(source, str) and not source else None)
            out.append({"target": target if isinstance(target, str) else None,
                        "source": source if isinstance(source, str) else None, "literal": literal,
                        "unread": None if isinstance(target, str) and isinstance(source, str) else
                        "the target or source name is not a literal",
                        "conditions": list(dict.fromkeys(list(c) + list(tc) + list(sc)))})
        return out

    def capability_mask(self, backend, rec, where):
        """{"mask": int | None, "unread": why | None, "conditions": [...]}: DeviceCapabilityMask `capabilities`."""
        plain, conds = unwrap(rec.f.get("capabilities", 0))
        if isinstance(plain, bool) or not isinstance(plain, int):
            return {"mask": None, "unread": plain.why if isinstance(plain, Unknown) else
                    "not an integer mask (%s)" % type(plain).__name__,
                    "conditions": list(dict.fromkeys(list(conds) + (list(plain.conds) if isinstance(plain, Unknown) else [])))}
        # DeviceProfile::lacks tests only bits [0, kDeviceCapabilityCount): those are the device capabilities the mapping
        # requires, by name; a higher bit (kGraphPartitionRowDivergesBit) is a marker the lane reads, never a requirement
        members = self.corpus.enums.get("DeviceCapability", {})
        names = [n for n, o in sorted(members.items(), key=lambda kv: kv[1]) if plain & (1 << o)]
        markers = [b for b in range(len(members), 32) if plain & (1 << b)]
        return {"mask": plain, "names": names, "markerBits": markers, "unread": None, "conditions": list(conds)}

    def contract_list(self, backend, rec, where):
        """[{"left", "right", "compute", "accumulator", "result", "leftQuant", "rightQuant", "resultQuant", "association",
        "rounding", "narrowing", "inputPrecision", "fusedMultiplyAdd", "unread", "conditions"}] of the ContractSignature
        tuples, or {"unread": why, "conditions": [...]} when the list is not decided."""
        plain, conds = unwrap(rec.f.get("contracts", []))
        if isinstance(plain, Unknown):
            return {"unread": plain.why, "conditions": list(dict.fromkeys(list(conds) + list(plain.conds)))}
        if not isinstance(plain, list):
            return {"unread": "not a list (%s)" % type(plain).__name__, "conditions": list(conds)}
        out = []
        for element in plain:
            p, c = unwrap(element)
            entry = {"unread": None, "conditions": list(c)}
            if not isinstance(p, Rec):
                entry["unread"] = p.why if isinstance(p, Unknown) else "not a ContractSignature"
                if isinstance(p, Unknown):
                    entry["conditions"] = list(dict.fromkeys(entry["conditions"] + list(p.conds)))
                out.append(entry)
                continue
            # ContractSignature's member defaults (KernelTemplates.h): a signature that never sets one holds the default
            defaults = {"leftQuant": "NONE", "rightQuant": "NONE", "resultQuant": "NONE", "association": "TILED_DOT",
                        "rounding": "NATIVE_DOT", "narrowing": "NONE", "inputPrecision": "EXACT",
                        "fusedMultiplyAdd": True}
            for member in ("left", "right", "compute", "accumulator", "result", "leftQuant", "rightQuant", "resultQuant",
                           "association", "rounding", "narrowing", "inputPrecision", "fusedMultiplyAdd"):
                if member in defaults and member not in p.f:
                    entry[member] = defaults[member]
                    continue
                v, vc = unwrap(p.f.get(member))
                entry["conditions"] = list(dict.fromkeys(entry["conditions"] + list(vc)))
                if isinstance(v, Sym):
                    v = Enum("", v.name.split("::")[-1], -1)  # an enumerator of an enumeration nested in a struct
                value = self.scalar_value(v)
                entry[member] = value
                if value is None:
                    entry["unread"] = entry["unread"] or "%s is not a literal: %s" % (
                        member, v.why if isinstance(v, Unknown) else v)
                    if isinstance(v, Unknown):
                        entry["conditions"] = list(dict.fromkeys(entry["conditions"] + list(v.conds)))
            out.append(entry)
        return out

    def result(self):
        # the DataType enumerators and their ordinals: a constraint's integers (compute_type, storage_type ...) are ordinals
        return {"format": FORMAT, "backends": self.backends, "unresolved": self.unresolved,
                "dataTypes": dict(self.corpus.enums.get("DataType", {}))}


def read_inventory(files=None):
    inv = Inventory(load_corpus(files)).run()
    return inv


def verify_engines(result):
    """A graph lane's engine name must be one coverage_source.py knows (its LOCATORS keys)."""
    problems = []
    try:
        sys.path.insert(0, str(HERE))
        import coverage_source  # noqa: WPS433 (read-only use of the sibling reader)
        known = set(coverage_source.LOCATORS)
    except Exception as err:  # the sibling reader is optional context, never a requirement
        return ["coverage_source.LOCATORS not importable (%s)" % err]
    for name, entry in result["backends"].items():
        if entry["family"] == "graph" and entry["engine"] not in known:
            problems.append("%s: engine %r is not a coverage_source.LOCATORS engine" % (name, entry["engine"]))
    return problems


# ---------------------------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------------------------
def backend_stats(entry):
    maps = entry["mappings"]
    semantics = {}
    for m in maps:
        semantics.setdefault(m["semantic"], 0)
        semantics[m["semantic"]] += 1
    resolved = sum(1 for m in maps if m["computeTypes"] is not None and m["storageTypes"] is not None)
    unrestricted = sum(1 for m in maps if m["computeTypes"] is None and m["storageTypes"] is None
                       and not m["typeConditions"])
    partial = sum(1 for m in maps if (m["computeTypes"] is None) != (m["storageTypes"] is None))
    conditional = sum(1 for m in maps if m["typeConditions"])
    null_with_condition = sum(1 for m in maps if (m["computeTypes"] is None or m["storageTypes"] is None)
                              and m["typeConditions"])
    return {"mappings": len(maps), "semantics": semantics, "resolved": resolved, "unrestricted": unrestricted,
            "partial": partial, "conditional": conditional, "nullWithCondition": null_with_condition}


def semantic_index(result):
    index = {}
    for name, entry in result["backends"].items():
        for m in entry["mappings"]:
            index.setdefault(m["semantic"], set()).add(name)
    return {k: sorted(v) for k, v in sorted(index.items())}


def render_markdown(result):
    out = ["# Delegation coverage inventory", "",
           "Format `%s`, read from C++ source text; no compiler, artifact or vendor library was used." % FORMAT, ""]
    out.append("| backend | family | engine | SDK guard | mappings | distinct semantics | typed | conditional | unresolved |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    per_backend_unresolved = {}
    for u in result["unresolved"]:
        per_backend_unresolved[u["backend"]] = per_backend_unresolved.get(u["backend"], 0) + 1
    for name, entry in sorted(result["backends"].items()):
        s = backend_stats(entry)
        out.append("| %s | %s | %s | %s | %d | %d | %d | %d | %d |" % (
            name, entry["family"], entry["engine"] or "-", entry["sdkGuard"] or "-", s["mappings"],
            len(s["semantics"]), s["resolved"], s["conditional"], per_backend_unresolved.get(name, 0)))
    out.append("")
    for name, entry in sorted(result["backends"].items()):
        s = backend_stats(entry)
        out.append("## %s" % name)
        out.append("")
        out.append("- mappings: %d" % s["mappings"])
        out.append("- distinct semantics: %d" % len(s["semantics"]))
        out.append("- both type lists resolved: %d; unrestricted (no list declared): %d; one list only: %d; "
                   "null with a named condition: %d; registered or typed under a condition: %d" % (
                       s["resolved"], s["unrestricted"], s["partial"], s["nullWithCondition"], s["conditional"]))
        out.append("")
        out.append("| semantic | mappings |")
        out.append("|---|---|")
        for sem, count in sorted(s["semantics"].items()):
            out.append("| %s | %d |" % (sem, count))
        out.append("")
        rows = [u for u in result["unresolved"] if u["backend"] == name]
        out.append("Unresolved entries: %d" % len(rows))
        for u in rows:
            out.append("- `%s` `%s`: %s" % (u["source"], u["text"], u["why"]))
        out.append("")
    other = [u for u in result["unresolved"] if u["backend"] not in result["backends"]]
    if other:
        out.append("## Unresolved entries naming no backend")
        out.append("")
        for u in other:
            out.append("- %s `%s` `%s`: %s" % (u["backend"], u["source"], u["text"], u["why"]))
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------
# check: inventory versus runtime lines
# ---------------------------------------------------------------------------------------------
RE_UNREACHED = re.compile(r"DELEGATION_MAPPING_UNREACHED (\S+) (\S+) (\S+) compute=(\S+) storage=(\S+)")
RE_UNSEEN = re.compile(r"DELEGATION_MAPPING_SEMANTIC_UNSEEN (\S+) (\S+) (\S+)")
RE_TOTAL = re.compile(r"DELEGATION_MAPPING_VOCABULARY_TOTAL .*?mappings=(\d+)")
RE_EAGER = re.compile(r"COVERAGE_DELEGATION_EAGER (\S+) (\S+) (\S+) (DERIVED|HAND_WRITTEN)\b")
RE_EAGER_DTYPE = re.compile(r"COVERAGE_DELEGATION_EAGER_DTYPE (\S+) (\S+) (\S+) (\S+)")
RE_EAGER_DECLINE = re.compile(r"COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE (\S+) (\S+) (\S+) (\S+)")
RE_ROUTES = re.compile(r"COVERAGE_DELEGATION_EAGER_ROUTES (\S+) derived=(\d+) hand_written=(\d+)")


def parse_runtime(text):
    log = {"unreached": [], "unseen": [], "total": None, "rows": {}, "covered": set()}
    for line in text.splitlines():
        m = RE_UNREACHED.search(line)
        if m:
            log["unreached"].append(m.groups())
            log["covered"].add(m.group(1))
            continue
        m = RE_UNSEEN.search(line)
        if m:
            log["unseen"].append(m.groups())
            log["covered"].add(m.group(1))
            continue
        m = RE_TOTAL.search(line)
        if m:
            log["total"] = int(m.group(1))
            continue
        m = RE_EAGER_DECLINE.search(line) or RE_EAGER_DTYPE.search(line) or RE_EAGER.search(line)
        if m:
            log["covered"].add(m.group(1))
            log["rows"].setdefault(m.group(1), set()).add(m.group(3))
            continue
        m = RE_ROUTES.search(line)
        if m:
            log["covered"].add(m.group(1))
    return log


def type_cell(text):
    return None if text == "-" else sorted(t.strip().upper() for t in text.split(",") if t.strip())


def compare_types(log_list, inv_list, conditions):
    """(agrees, named): named is True when a disagreement is covered by a named condition."""
    if inv_list is None:
        if conditions:
            return True, True
        return log_list is None, False
    if log_list is None:
        return False, bool(conditions)
    return sorted(inv_list) == log_list, bool(conditions) and sorted(inv_list) != log_list


def check_runtime(result, log_text, device_engines):
    """Returns (lines, fatal): the report lines and the number of differences that are not named conditions."""
    log = parse_runtime(log_text)
    lines = []
    fatal = 0
    if not log["covered"] and log["total"] is None:
        lines.append("the log carries no delegation lines (DELEGATION_MAPPING_*, COVERAGE_DELEGATION_EAGER*)")
        return lines, -1
    by_token = {}
    for backend, meta in device_engines.items():
        if backend in result["backends"] and result["backends"][backend]["family"] == "eager":
            by_token[(meta.get("deviceEngine") or backend)] = backend
            by_token[backend_id(meta.get("deviceEngine") or backend)] = backend
    covered = {}
    for token in sorted(log["covered"]):
        covered[token] = by_token.get(token) or by_token.get(backend_id(token))
    for token, backend in covered.items():
        if backend is None:
            lines.append("DIFF %s: the log covers this engine and the inventory has no eager backend for it" % token)
            fatal += 1
    for token, backend in sorted(covered.items()):
        if backend is None:
            continue
        mappings = result["backends"][backend]["mappings"]
        matched = 0
        named = 0
        diffs = 0
        for kind, entries in (("UNREACHED", log["unreached"]), ("SEMANTIC_UNSEEN", log["unseen"])):
            for item in entries:
                if item[0] != token:
                    continue
                api_entry, semantic = item[1], item[2]
                cands = [m for m in mappings if "%s/%s" % (m["api"], m["entry"]) == api_entry
                         and m["semantic"] == semantic]
                if not cands:
                    lines.append("DIFF %s: runtime %s %s %s is not in the inventory" % (backend, kind, api_entry, semantic))
                    diffs += 1
                    continue
                if kind == "SEMANTIC_UNSEEN":
                    matched += 1
                    continue
                want_c, want_s = type_cell(item[3]), type_cell(item[4])
                verdicts = []
                for m in cands:
                    ac, nc = compare_types(want_c, m["computeTypes"], m["typeConditions"])
                    as_, ns = compare_types(want_s, m["storageTypes"], m["typeConditions"])
                    verdicts.append((ac and as_, nc or ns, m))
                if any(v[0] and not v[1] for v in verdicts):
                    matched += 1
                elif any(v[1] for v in verdicts):
                    named += 1
                    explaining = next(v for v in verdicts if v[1])[2]
                    lines.append("NAMED %s: %s %s types differ under %s" % (
                        backend, api_entry, semantic, ",".join(explaining["typeConditions"])))
                else:
                    lines.append("DIFF %s: %s %s runtime compute=%s storage=%s; inventory %s" % (
                        backend, api_entry, semantic, item[3], item[4],
                        "; ".join("compute=%s storage=%s" % (m["computeTypes"], m["storageTypes"]) for m in cands)))
                    diffs += 1
        if token in log["rows"] and not mappings:
            lines.append("DIFF %s: the log serves %d rows through this engine and the inventory has no mapping" % (
                backend, len(log["rows"][token])))
            diffs += 1
        lines.append("backend %s: runtime mapping lines matched=%d named-condition=%d differences=%d; rows in log=%d" % (
            backend, matched, named, diffs, len(log["rows"].get(token, ()))))
        fatal += diffs
    if log["total"] is not None:
        live = [b for b in covered.values() if b is not None]
        low = sum(1 for b in live for m in result["backends"][b]["mappings"] if not m["typeConditions"])
        high = sum(len(result["backends"][b]["mappings"]) for b in live)
        if low <= log["total"] <= high:
            lines.append("total mappings: runtime %d within inventory range [%d, %d] for %s" % (
                log["total"], low, high, ",".join(sorted(live))))
        else:
            lines.append("DIFF total mappings: runtime %d outside inventory range [%d, %d] for %s" % (
                log["total"], low, high, ",".join(sorted(live))))
            fatal += 1
    return lines, fatal


# ---------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------
def cmd_read(args):
    inv = read_inventory()
    result = inv.result()
    problems = verify_engines(result)
    for p in problems:
        print("engine check: " + p, file=sys.stderr)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, sort_keys=False) + "\n")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_markdown(result) + "\n")
    for name, entry in sorted(result["backends"].items()):
        s = backend_stats(entry)
        print("%-12s %-6s mappings=%-4d semantics=%-3d typed=%-4d unrestricted=%-3d conditional=%-4d" % (
            name, entry["family"], s["mappings"], len(s["semantics"]), s["resolved"], s["unrestricted"],
            s["conditional"]))
    print("unresolved: %d" % len(result["unresolved"]))
    groups = {}
    for u in result["unresolved"]:
        key = (u["backend"], u["why"][:110])
        groups.setdefault(key, []).append(u)
    for (backend, why), rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print("  %3d x %-12s %s   e.g. %s | %s" % (len(rows), backend, why, rows[0]["source"], rows[0]["text"][:80]))
    return 0


def cmd_check(args):
    inv = read_inventory()
    result = inv.result()
    text = Path(args.runtime).read_text(errors="replace")
    lines, fatal = check_runtime(result, text, inv.meta)
    for line in lines:
        print(line)
    if fatal < 0:
        return 2
    print("check: %s (%d difference%s outside the named conditions)" % (
        "FAIL" if fatal else "OK", fatal, "" if fatal == 1 else "s"))
    return 1 if fatal else 0


def cmd_defs(args):
    corpus = load_corpus()
    for name in args.names:
        found = False
        for key, defs in sorted(corpus.funcs.items()):
            if key == name or key.endswith("::" + name):
                for fd in defs:
                    found = True
                    print("func %s %s:%d params=%s" % (key, fd.file, fd.line,
                                                      [(p.name, p.default is not None) for p in fd.params]))
        for cd in corpus.consts.get(name, []):
            found = True
            print("const %s %s:%d array=%s" % (name, cd.file, cd.line, cd.array))
        if name in corpus.structs:
            found = True
            print("struct %s %s members=%s" % (name, corpus.struct_files.get(name, "?"), corpus.structs[name]))
        if name in corpus.enums:
            found = True
            print("enum %s %s" % (name, list(corpus.enums[name].items())[:12]))
        if name in corpus.anon_enum:
            found = True
            print("enumerator %s = %d" % (name, corpus.anon_enum[name]))
        if not found:
            print("%s: not indexed" % name)
    return 0


def probe_argument(corpus, text):
    """A literal command-line argument of `probe`: Enum::NAME, true/false, an integer, or a string."""
    if "::" in text:
        enum, _, name = text.rpartition("::")
        enum = corpus.resolve(enum.split("::")[-1])
        members = corpus.enums.get(enum, {})
        if name in members:
            return Enum(enum, name, members[name])
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text, 0)
    except ValueError:
        return text


def describe_value(value, depth=0):
    plain, conds = unwrap(value)
    suffix = " if %s" % ",".join(conds) if conds else ""
    if isinstance(plain, Unknown):
        return "Unknown(%s)%s" % (plain.why, " [%s]" % ",".join(plain.conds) if plain.conds else "")
    if isinstance(plain, Enum):
        return "%s::%s%s" % (plain.ty, plain.name, suffix)
    if isinstance(plain, Rec):
        if depth > 1:
            return "%s{...}" % plain.ty
        return "%s{%s}%s" % (plain.ty, ", ".join("%s=%s" % (k, describe_value(v, depth + 1))
                                                   for k, v in plain.f.items()), suffix)
    if isinstance(plain, list):
        return "[%s]%s" % (", ".join(describe_value(v, depth + 1) for v in plain[:8]) +
                           (", ... %d more" % (len(plain) - 8) if len(plain) > 8 else ""), suffix)
    return "%r%s" % (plain, suffix)


def cmd_probe(args):
    """Evaluate one indexed function over literal arguments and print its value."""
    corpus = load_corpus()
    ip = Interp(corpus)
    fd = corpus.find_func(args.function, "", len(args.args))
    if fd is None:
        print("%s: not indexed with %d parameters" % (args.function, len(args.args)))
        return 1
    try:
        value = ip.call_def(fd, [probe_argument(corpus, a) for a in args.args])
    except (Signal, BudgetExceeded) as err:
        print("%s ended on %s" % (args.function, type(err).__name__))
        return 1
    print(describe_value(value))
    return 0


def restrict_to_expected(have, want):
    """`have` backends with each mapping cut to the keys its expected mapping states.  A fixture of the pre-v12 shape
    pins the type fields (semantic, api, computeTypes ...); the v12 fields a mapping now also carries (constraints,
    attributes, capabilities, contracts) are pinned by the cases that name them, in coverage_join_fixture.py."""
    out = {}
    for name, entry in have.items():
        expected = want.get(name)
        if expected is None or len(expected.get("mappings", [])) != len(entry["mappings"]):
            out[name] = entry
            continue
        mappings = []
        for got, exp in zip(entry["mappings"], expected["mappings"]):
            mappings.append({k: v for k, v in got.items() if k in exp})
        out[name] = dict(entry, mappings=mappings)
    return out


def cmd_selftest(args):
    sys.path.insert(0, str(HERE))
    import coverage_delegation_fixture as fixture
    failures = 0
    for case in fixture.CASES:
        inv = read_inventory(case["files"])
        got = inv.result()
        want = {"backends": case["expect"]["backends"], "unresolved": case["expect"].get("unresolved", [])}
        have = {"backends": restrict_to_expected(got["backends"], want["backends"]), "unresolved": got["unresolved"]}
        if json.dumps(have, sort_keys=True) == json.dumps(want, sort_keys=True):
            print("PASS %s" % case["name"])
        else:
            failures += 1
            print("FAIL %s" % case["name"])
            print("  expected: %s" % json.dumps(want, sort_keys=True))
            print("  actual:   %s" % json.dumps(have, sort_keys=True))
    for case in fixture.CHECK_CASES:
        inv = read_inventory(case["files"])
        lines, fatal = check_runtime(inv.result(), case["log"], inv.meta)
        ok = fatal == case["fatal"] and all(any(s in line for line in lines) for s in case["contains"])
        if ok:
            print("PASS %s" % case["name"])
        else:
            failures += 1
            print("FAIL %s: fatal=%s expected %s; lines=%s" % (case["name"], fatal, case["fatal"], lines))
    total = len(fixture.CASES) + len(fixture.CHECK_CASES)
    print("selftest: %d cases, %d failed" % (total, failures))
    return 1 if failures else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="write the declared delegation inventory")
    r.add_argument("--out", required=True)
    r.add_argument("--md")
    c = sub.add_parser("check", help="compare the inventory with runtime lines of a census log")
    c.add_argument("--runtime", required=True)
    sub.add_parser("selftest", help="run coverage_delegation_fixture.py")
    d = sub.add_parser("defs", help="show where functions, constants, structs and enums are indexed")
    d.add_argument("names", nargs="+")
    p = sub.add_parser("probe", help="evaluate one function over literal arguments")
    p.add_argument("function")
    p.add_argument("args", nargs="*")
    args = ap.parse_args(argv)
    return {"read": cmd_read, "check": cmd_check, "selftest": cmd_selftest, "defs": cmd_defs,
            "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
