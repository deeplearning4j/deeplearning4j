"""Read-only shader-inspection fixtures; these are not Vulkan execution tests."""
import importlib.util
from pathlib import Path
import struct
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "tools/agent-workflow/spirv_inspect.py"
SPEC = importlib.util.spec_from_file_location("spirv_inspect", SCRIPT)
INSPECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSPECTOR)


def instruction(opcode, *operands):
    return [((len(operands) + 1) << 16) | opcode, *operands]


def module_bytes(instructions=(), endian="<"):
    # Instruction-safe fixture only, deliberately not a full executable shader.
    words = [0x07230203, 0x00010300, 0, 32, 0, *instructions]
    return struct.pack(f"{endian}{len(words)}I", *words)


class SpirvInspectionTest(unittest.TestCase):
    def test_float_modes_and_conversion_keep_exact_instruction_evidence(self):
        data = module_bytes(instruction(22, 1, 32) + instruction(22, 2, 64)
                            + instruction(43, 1, 3, 0x00010000)
                            + instruction(16, 7, 4459, 32) + instruction(16, 7, 4459, 64)
                            + instruction(16, 7, 4461, 32) + instruction(115, 2, 4, 3))
        result = INSPECTOR.inspect_spirv(data)
        self.assertEqual([32, 64], [item["width"] for item in result["floatTypes"]])
        self.assertEqual([[32], [64], [32]], [item["parameters"] for item in result["executionModes"]])
        self.assertEqual("DenormPreserve", result["executionModes"][0]["name"])
        self.assertEqual("SignedZeroInfNanPreserve", result["executionModes"][2]["name"])
        self.assertEqual(32, result["conversions"][0]["sourceFloatWidth"])
        self.assertEqual(64, result["conversions"][0]["destinationFloatWidth"])
        self.assertEqual(["0x00010000"], result["constants"][0]["literalWords"])
        self.assertIn("not semantic or device validation", result["validation"])

    def test_big_endian_and_unknown_modes_are_not_misclassified(self):
        result = INSPECTOR.inspect_spirv(module_bytes(instruction(16, 7, 99999, 32), ">"))
        self.assertEqual("big", result["byteOrder"])
        self.assertEqual("UNKNOWN", result["executionModes"][0]["name"])
        self.assertEqual(99999, result["executionModes"][0]["mode"])

    def test_reports_bounded_instruction_output_without_dropping_mode_evidence(self):
        data = module_bytes(instruction(16, 7, 4459, 32) + instruction(16, 7, 4459, 64))
        result = INSPECTOR.inspect_spirv(data, limit=1)
        self.assertEqual(1, len(result["selectedInstructions"]))
        self.assertEqual(1, result["truncatedInstructionCount"])
        self.assertEqual(2, len(result["executionModes"]))

    def test_rejects_invalid_headers_truncation_and_instruction_bounds(self):
        invalid = [b"", b"wrong magic" * 4, module_bytes() + b"x", module_bytes([0]),
                   module_bytes([(5 << 16) | 115, 2, 4, 3]), module_bytes(instruction(16, 7))]
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                INSPECTOR.inspect_spirv(data)
        with self.assertRaises(ValueError):
            INSPECTOR.inspect_spirv(module_bytes(), limit=0)


if __name__ == "__main__":
    unittest.main()
