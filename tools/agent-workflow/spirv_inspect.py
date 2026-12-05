#!/usr/bin/env python3
"""Read-only SPIR-V instruction inspection, not semantic validation or device qualification.

Reports float types, execution modes and conversions without requiring spirv-dis.
Only the SPIR-V header and instruction bounds are validated. Cache files are never changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct


MODE_NAMES = {17: "LocalSize", 4459: "DenormPreserve", 4460: "DenormFlushToZero",
              4461: "SignedZeroInfNanPreserve", 4462: "RoundingModeRTE", 4463: "RoundingModeRTZ"}
OP_NAMES = {16: "OpExecutionMode", 61: "OpLoad", 62: "OpStore", 65: "OpAccessChain",
            115: "OpFConvert", 124: "OpBitcast", 129: "OpFAdd", 131: "OpFSub", 133: "OpFMul",
            136: "OpFDiv", 169: "OpSelect", 194: "OpShiftRightLogical", 195: "OpShiftRightArithmetic",
            196: "OpShiftLeftLogical", 197: "OpBitwiseOr", 198: "OpBitwiseXor", 199: "OpBitwiseAnd"}
TYPED_RESULTS = {12, 43, 50, 55, 59, 61, 65, 66, 77, 79, 80, 81, 82, 83, 115, 124,
                 129, 131, 133, 136, 169, 194, 195, 196, 197, 198, 199, 245}


def inspect_spirv(data, limit=64):
    if limit <= 0:
        raise ValueError("instruction limit must be positive")
    if len(data) < 20 or len(data) % 4:
        raise ValueError("SPIR-V must contain a five-word header and whole words")
    if data[:4] == b"\x03\x02\x23\x07":
        endian, order = "<", "little"
    elif data[:4] == b"\x07\x23\x02\x03":
        endian, order = ">", "big"
    else:
        raise ValueError("invalid SPIR-V magic")
    words = struct.unpack(f"{endian}{len(data) // 4}I", data)
    if words[3] == 0 or words[4] != 0:
        raise ValueError("invalid SPIR-V header bound or reserved word")
    instructions = []
    offset = 5
    while offset < len(words):
        size, opcode = words[offset] >> 16, words[offset] & 0xffff
        if size == 0 or offset + size > len(words):
            raise ValueError(f"invalid instruction bounds at word {offset}")
        instructions.append((offset, opcode, words[offset + 1:offset + size]))
        offset += size

    float_types, result_types, modes, capabilities, constants = {}, {}, [], [], []
    for offset, opcode, operands in instructions:
        if opcode == 22 and len(operands) == 2:  # OpTypeFloat
            float_types[operands[0]] = operands[1]
        if opcode in TYPED_RESULTS and len(operands) >= 2:
            result_types[operands[1]] = operands[0]
        if opcode == 16:
            if len(operands) < 2:
                raise ValueError(f"malformed OpExecutionMode at word {offset}")
            modes.append({"entryPointId": operands[0], "mode": operands[1],
                          "name": MODE_NAMES.get(operands[1], "UNKNOWN"), "parameters": list(operands[2:])})
        if opcode == 17 and len(operands) == 1:  # OpCapability
            capabilities.append(operands[0])
        if opcode == 43 and len(operands) >= 3:  # OpConstant, raw literal words
            constants.append({"resultTypeId": operands[0], "resultId": operands[1],
                              "literalWords": [f"0x{word:08x}" for word in operands[2:]]})

    selected, conversions = [], []
    for offset, opcode, operands in instructions:
        if opcode in OP_NAMES:
            selected.append({"wordOffset": offset, "opcode": opcode, "name": OP_NAMES[opcode],
                             "operands": list(operands)})
        if opcode == 115:
            if len(operands) != 3:
                raise ValueError(f"malformed OpFConvert at word {offset}")
            conversions.append({"resultId": operands[1], "operandId": operands[2],
                                "destinationFloatWidth": float_types.get(operands[0]),
                                "sourceFloatWidth": float_types.get(result_types.get(operands[2]))})
    return {"validation": "header and instruction bounds only; not semantic or device validation",
            "byteOrder": order, "wordCount": len(words), "version": f"0x{words[1]:08x}",
            "bound": words[3], "sha256": hashlib.sha256(data).hexdigest(),
            "floatTypes": [{"id": key, "width": value} for key, value in sorted(float_types.items())],
            "executionModes": modes, "capabilities": capabilities, "conversions": conversions,
            "constants": constants[:limit], "truncatedConstantCount": max(0, len(constants) - limit),
            "selectedInstructions": selected[:limit], "truncatedInstructionCount": max(0, len(selected) - limit)}


def positive(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--limit", type=positive, default=64)
    parser.add_argument("--max-bytes", type=positive, default=8 * 1024 * 1024)
    args = parser.parse_args(argv)
    reports = []
    try:
        for path in args.files:
            with path.open("rb") as source:
                data = source.read(args.max_bytes + 1)
            if len(data) > args.max_bytes:
                raise ValueError(f"{path}: file exceeds --max-bytes")
            reports.append({"path": str(path), "module": inspect_spirv(data, args.limit)})
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"files": reports}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
