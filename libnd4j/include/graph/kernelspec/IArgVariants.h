/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_IARG_VARIANTS_H
#define LIBND4J_KERNELSPEC_IARG_VARIANTS_H

// Rows whose program is selected by the call's own integer arguments (ADR-0184).
//
// A quantization row's program is a composition over its format: the same op decodes Q4_0 or IQ3_S, E4M3 or E5M2,
// INT8 or INT4, and each is a different body over the same primitives. An integer argument is never a runtime-bound body
// input (KernelSpec::requiredIArgs), so the format cannot be an operand of one static body; it selects among
// bodies. A family declares, once and centrally, how a row's integer arguments name a variant and how that variant is
// built from the registered row:
//
//   select(iArgs, n, param)   the variant the arguments name, or -1 when they name none (the call then resolves to the
//                             registered row, exactly as before). A family with no select has the one variant 0 for
//                             every call: the row's program is fixed by the row alone, there is nothing in the call to
//                             select on;
//   build(base, v, param, out) `out` arrives as a copy of the registered row; the family sets the body, alignments and
//                             signature of variant v.
//
// `param` is the row parameter: the one integer a row declares with its family when its program is a function of the
// row and not of the call. quantize_q4_0 and quantize_q8_0 share one build and differ only in the GGML quant type their
// declarations carry, so no build branches on a row's name and no select returns a constant per row: a row carries no
// op identity a lane (or a family) can branch on (ADR-0184 decision 3). A family whose rows need none takes 0.
//
// A family belongs to the registered row it is declared on -- the row the registry holds, the one a lane resolves -- so
// the table is keyed by that row's address and no name is looked up when a call is resolved.
//
// A variant is interned per (registered row, selector), so equal calls share one row (and one plan-cache identity),
// and it is a resolved row in the sense RowDispatchSelect.cpp's describeCropAndResize states: built for the call,
// walked by the one central MAP dispatcher (describeMap reads it through kernelExprMapRowOf, MetaOpTable.h), never
// registered as a registry row.
//
// Resolving a call takes no process-wide lock. The family table is an immutable map that declareIArgVariants publishes
// (a declaration is a catalog-registration event and is serialized against other declarations only), so a resolution
// reads it with one acquire load; each family publishes its interned variants the same way, and a variant is built
// exactly once per (row, selector) under that key's own once-flag. A build therefore never blocks the resolution of
// another key and never runs under a lock a resolution takes.
//
// A variant is checked before it is interned. A body the walk plan rejects, an operand or scalar the row does not have,
// an output spec, alignment rule or signature that does not match the row's inputs, or a build that throws is a defect
// of the family: the resolution of that (row, selector) throws, naming the row, the selector and the defect, on every
// call (a defect is a property of the declaration, so retrying cannot clear it). KernelSpec::validate() is the check
// for a registered row and does not state a variant's contract; the check a variant gets is variantDefect in
// impl/IArgVariants.cpp.

#include <graph/kernelspec/KernelSpec.h>

#include <cstdint>
#include <string>

namespace sd {
namespace kernelspec {

struct IArgVariantFamily {
  int64_t (*select)(const LongType* iArgs, int numIArgs, int64_t param) = nullptr;
  void (*build)(const KernelSpec& base, int64_t selector, int64_t param, KernelSpec* variant) = nullptr;
};

// Declares that the registered row `rowName` has the variants `family` builds, `param` being the row parameter every
// select and build for that row receives. The row must already be registered. Returns false (and names the row in
// *error when given) for a row that is not registered, a family with no build, or a row already declared with a
// different family or parameter; declaring the same family and parameter again is a no-op. The declaration is visible to
// every resolution that starts after this returns.
bool declareIArgVariants(const char* rowName, const IArgVariantFamily& family, int64_t param, std::string* error);

// The variant of `base` the integer arguments select, or null when `base` declares no family or they select none.
// The returned row's address is stable for the life of the process. Safe to call from any number of threads. Throws
// when the selected variant is invalid (see above).
const KernelSpec* iArgVariantRow(const KernelSpec* base, const LongType* iArgs, int numIArgs);

// Whether `base` declares an iArg variant family at all: its integer arguments may select its program, whatever
// they select for one call, so none of them is a value of the call alone. Safe to call from any number of threads.
bool iArgVariantsDeclared(const KernelSpec* base);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_IARG_VARIANTS_H
