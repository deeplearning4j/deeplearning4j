#!/usr/bin/env python3
"""Reads JUnit tags from compiled test classes for the workflow wrappers (workflow_common.sh).

  class_tags.py tags --classes DIR              stdin: tee-log lines that hold "[INFO] Running <class>"
  class_tags.py first-line --pattern REGEX      stdin: `grep -n` output of "Running" and backend lines

`tags` prints one line per class the log shows running: "CLASS <name> <tag,tag>" ("-" when it carries
none) or "MISSING <name>" when DIR holds no class file for it. The tags are exactly the
org.junit.jupiter.api.Tag values in the class file's RuntimeVisibleAnnotations: a lone @Tag, or the
@Tags container javac emits for repeated @Tag. They are read from the class itself and from its
enclosing classes (JUnit inherits an enclosing class's tags into a @Nested class). A superclass's tags
and tags reached through a meta-annotation are NOT read: such a class reads as untagged and the wrapper
keeps its backend-line check (fail closed). No class-name pattern, comment or source text is consulted.

`first-line` prints the first line matching REGEX and the class that was running before it.
Exit status 1 with a message on stderr when a class file exists but cannot be parsed.
"""
import argparse
import re
import struct
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RUNNING = re.compile(r"^\s*\[INFO\]\s+Running ([\w.$]+)\s*$")
GREP_LINE = re.compile(r"^(\d+):(.*)$")
TAG = "Lorg/junit/jupiter/api/Tag;"
TAGS = "Lorg/junit/jupiter/api/Tags;"


class ClassFileError(Exception):
    pass


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, fmt):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ClassFileError("truncated class file")
        value = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += size
        return value

    def skip(self, count):
        if self.pos + count > len(self.data):
            raise ClassFileError("truncated class file")
        self.pos += count

    def raw(self, count):
        start = self.pos
        self.skip(count)
        return self.data[start:self.pos]


def read_constant_pool(reader):
    """The Utf8 entries by index (None elsewhere); every other constant is skipped by its fixed size."""
    count = reader.take(">H")
    pool = [None] * count
    index = 1
    while index < count:
        kind = reader.take(">B")
        if kind == 1:
            pool[index] = reader.raw(reader.take(">H")).decode("utf-8", "replace")
        elif kind in (3, 4, 9, 10, 11, 12, 17, 18):
            reader.skip(4)
        elif kind in (5, 6):
            reader.skip(8)
            index += 1
        elif kind in (7, 8, 16, 19, 20):
            reader.skip(2)
        elif kind == 15:
            reader.skip(3)
        else:
            raise ClassFileError("unknown constant pool tag %d" % kind)
        index += 1
    return pool


def utf8(pool, index):
    if not 0 < index < len(pool) or pool[index] is None:
        raise ClassFileError("constant pool index %d is not a Utf8 entry" % index)
    return pool[index]


def element_value(reader, pool):
    kind = chr(reader.take(">B"))
    if kind == "s":
        return utf8(pool, reader.take(">H"))
    if kind in "BCDFIJSZc":
        reader.skip(2)
        return None
    if kind == "e":
        reader.skip(4)
        return None
    if kind == "@":
        return annotation(reader, pool)
    if kind == "[":
        return [element_value(reader, pool) for _ in range(reader.take(">H"))]
    raise ClassFileError("unknown annotation element tag %r" % kind)


def annotation(reader, pool):
    type_name = utf8(pool, reader.take(">H"))
    pairs = {}
    for _ in range(reader.take(">H")):
        name = utf8(pool, reader.take(">H"))
        pairs[name] = element_value(reader, pool)
    return type_name, pairs


def collect(parsed, found):
    type_name, pairs = parsed
    value = pairs.get("value")
    if type_name == TAG and isinstance(value, str):
        found.add(value)
    elif type_name == TAGS and isinstance(value, list):
        for item in value:
            if isinstance(item, tuple):
                collect(item, found)


def skip_attributes(reader):
    for _ in range(reader.take(">H")):
        reader.skip(2)
        reader.skip(reader.take(">I"))


def tags_of(data):
    """The set of org.junit.jupiter.api.Tag values on the class the bytes describe."""
    reader = Reader(data)
    if reader.take(">I") != 0xCAFEBABE:
        raise ClassFileError("not a class file")
    reader.skip(4)  # minor and major version
    pool = read_constant_pool(reader)
    reader.skip(6)  # access flags, this class, super class
    reader.skip(2 * reader.take(">H"))  # interfaces
    for _ in range(2):  # fields, then methods
        for _ in range(reader.take(">H")):
            reader.skip(6)
            skip_attributes(reader)
    found = set()
    for _ in range(reader.take(">H")):
        name = utf8(pool, reader.take(">H"))
        # Read the u4 length before taking the position: the attribute body starts after it.
        length = reader.take(">I")
        end = reader.pos + length
        if name == "RuntimeVisibleAnnotations":
            for _ in range(reader.take(">H")):
                collect(annotation(reader, pool), found)
        reader.pos = end
    return found


def class_file(directory, name):
    return directory / (name.replace(".", "/") + ".class")


def tags_for(directory, name):
    """The tags on the class and its enclosing classes; None when DIR holds no class file for it."""
    own = class_file(directory, name)
    if not own.is_file():
        return None
    found = tags_of(own.read_bytes())
    outer = name
    while "$" in outer:
        outer = outer.rsplit("$", 1)[0]
        path = class_file(directory, outer)
        if path.is_file():
            found |= tags_of(path.read_bytes())
    return found


def command_tags(args):
    names = {}
    for raw in sys.stdin:
        running = RUNNING.match(ANSI.sub("", raw).rstrip("\n"))
        if running:
            names[running[1]] = None
    for name in names:
        try:
            tags = tags_for(args.classes, name)
        except ClassFileError as error:
            print("class_tags: %s: %s" % (name, error), file=sys.stderr)
            return 1
        if tags is None:
            print("MISSING %s" % name)
        else:
            print("CLASS %s %s" % (name, ",".join(sorted(tags)) or "-"))
    return 0


def command_first_line(args):
    pattern = re.compile(args.pattern)
    current = "none"
    first = None
    for raw in sys.stdin:
        numbered = GREP_LINE.match(raw.rstrip("\n"))
        if not numbered:
            continue
        text = ANSI.sub("", numbered[2])
        running = RUNNING.match(text)
        if running:
            current = running[1]
        elif first is None and pattern.search(text):
            first = (numbered[1], current)
    if first is None:
        print("no backend line found")
    else:
        print("first backend line is log line %s, after class %s starts" % first)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="JUnit tags of compiled test classes")
    modes = parser.add_subparsers(dest="mode", required=True)
    tags = modes.add_parser("tags")
    tags.add_argument("--classes", required=True, type=Path)
    first = modes.add_parser("first-line")
    first.add_argument("--pattern", required=True)
    args = parser.parse_args(argv)
    sys.stdin.reconfigure(errors="replace")
    return command_tags(args) if args.mode == "tags" else command_first_line(args)


if __name__ == "__main__":
    sys.exit(main())
