/* SPDX-License-Identifier: Apache-2.0 */
#include <graph/dispatch/CoverageExemptions.h>

namespace sd {
namespace kernelspec {

const char* coverageExemptionKindName(CoverageExemptionKind kind) {
  switch (kind) {
    case CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP: return "FIXTURE_NOT_PRODUCT_OP";
    case CoverageExemptionKind::OPAQUE_NATIVE: return "OPAQUE_NATIVE";
  }
  return "?";
}

const std::vector<CoverageExemption>& coverageExemptions() {
  static const std::vector<CoverageExemption> table = {
      // E4 -- test fixtures compiled into libnd4j (ops/declarable/generic/tests/).
      {"noop", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      {"test_output_reshape", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      {"test_scalar", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      {"testcustom", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      {"testop2i2o", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      {"testreduction", CoverageExemptionKind::FIXTURE_NOT_PRODUCT_OP, "FIXTURE_NOT_PRODUCT_OP"},
      // E5 -- UTF8/16/32 string ops: strings have no KernelDType bit, so no
      // ADR-0161 type signature can state the op.
      {"split_string", CoverageExemptionKind::OPAQUE_NATIVE, "NO_STRING_KERNEL_DTYPE"},
      {"compat_string_split", CoverageExemptionKind::OPAQUE_NATIVE, "NO_STRING_KERNEL_DTYPE"},
  };
  return table;
}

const CoverageExemption* coverageExemptionOf(const std::string& op) {
  for (const CoverageExemption& exemption : coverageExemptions())
    if (op == exemption.op) return &exemption;
  return nullptr;
}

}  // namespace kernelspec
}  // namespace sd
