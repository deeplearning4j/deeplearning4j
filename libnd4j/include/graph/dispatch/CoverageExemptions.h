/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_COVERAGE_EXEMPTIONS_H
#define LIBND4J_KERNELSPEC_COVERAGE_EXEMPTIONS_H

#include <cstdint>
#include <string>
#include <vector>

// ADR-0169: the coverage contract's named exemptions. A native op that no
// KernelSpec row can honestly describe is declared here, with a reason, instead
// of staying an anonymous NO_ROW gap. An exemption is a statement about the
// OP, never a way to hide a missing lowering:
//
//   FIXTURE_NOT_PRODUCT_OP -- a test fixture compiled into the production
//     registry (tests/*.cpp). It is not a product op, so it gets no row and
//     is reported under its own status, never counted as work or as a decline.
//
//   OPAQUE_NATIVE -- a product op whose data model has no KernelSpec
//     representation, named by a stable reason token. Today the only reason is
//     NO_STRING_KERNEL_DTYPE: UTF8/16/32 buffers have no KernelDType bit, so no
//     ADR-0161 type signature can be written for the op.
//
// Both report every lane's verdict as NATIVE_DEFERRED (KernelLaneCoverage.h)
// with the exemption's own cause token, and the census identity export carries
// the kind and reason, so the exempt count is visible and joinable.
//
// An exempt op must not also have a KernelSpec row (crossCheckKernelSpecCatalog
// reports COVERAGE_EXEMPTION_HAS_ROW): a row means the op is describable.
namespace sd {
namespace kernelspec {

enum class CoverageExemptionKind : uint8_t { FIXTURE_NOT_PRODUCT_OP = 0, OPAQUE_NATIVE = 1 };

struct CoverageExemption {
  const char* op;  // the declarable's primary name (OpDescriptor::getOpName)
  CoverageExemptionKind kind;
  // Stable token naming why no row describes the op. For FIXTURE_NOT_PRODUCT_OP
  // it is the kind name itself.
  const char* reason;
};

const char* coverageExemptionKindName(CoverageExemptionKind kind);

// Every declared exemption, in table order.
const std::vector<CoverageExemption>& coverageExemptions();

// The exemption declared for the declarable whose primary name is `op`, or
// nullptr when none is.
const CoverageExemption* coverageExemptionOf(const std::string& op);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COVERAGE_EXEMPTIONS_H
