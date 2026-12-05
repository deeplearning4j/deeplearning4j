/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_BATCHROWS_H
#define LIBND4J_KERNELSPEC_BATCHROWS_H

#include <string>

// ADR-0169: the rows for the declarable ops that had no KernelSpec row are
// registered by one file per batch (impl/KernelSpecRows<Batch>.cpp), not in the
// 474 KB KernelSpecOpTable.cpp, so parallel authors never edit the same file.
//
// Each register<Batch>Rows registers every row of its batch (one
// `KernelSpecBuilder(...)...registerSpec(&err)` per op, each wrapped in the
// `#if NOT_EXCLUDED(OP_<name>)` guard of the op's own translation unit) and
// returns true only if all of them validated. It must attempt EVERY row before
// returning, appending each failure to *err, so one run names every defective
// row rather than only the first. It must not read another batch's rows.
//
// registerBatchKernelSpecRows (KernelSpecBatchRows.cpp) calls them in a fixed
// order from registerOpTableKernelSpecs(), after every existing op-table row,
// so a batch row may name an existing row as a dependency but must never
// re-register an identity that already has one.
//
// No header-only code lives here: a batch file's contents are not visible to
// any other translation unit, so adding rows to one never recompiles another.
namespace sd {
namespace kernelspec {

// Calls every batch registrar below. Returns true if all returned true;
// otherwise appends the concatenated failures to *failures and returns false.
bool registerBatchKernelSpecRows(std::string* failures);

bool registerM2Rows(std::string* err);  // predicates, activations, scalar/elementwise maps, bit ops
bool registerSGRows(std::string* err);  // segment ops, statistics/selection, detection
bool registerSPRows(std::string* err);  // sparse CSR/COO/CSC/BSR family (pending design, ADR-0169)
bool registerLYRows(std::string* err);  // layout / shape movement
bool registerRCRows(std::string* err);  // recurrent cells and their backward
bool registerN1Rows(std::string* err);  // normalization
bool registerRBRows(std::string* err);  // reduce _bp (needs the adjoint table, ADR-0156 P2)
bool registerM1Rows(std::string* err);  // binary _bp (needs the adjoint table)
bool registerLBRows(std::string* err);  // layout _bp (needs the adjoint table)
bool registerCVRows(std::string* err);  // convolution / pooling variants
bool registerLSRows(std::string* err);  // losses and their grads
bool registerAURows(std::string* err);  // audio
bool registerATRows(std::string* err);  // attention
bool registerQTRows(std::string* err);  // quantization
bool registerMORows(std::string* err);  // mixture-of-experts
bool registerVLRows(std::string* err);  // VLM
bool registerLARows(std::string* err);  // linear algebra
bool registerSMRows(std::string* err);  // sampling / CTC
bool registerNLRows(std::string* err);  // nlp / tsne
bool registerSHRows(std::string* err);  // shape-value ops
bool registerERows(std::string* err);   // CONTROL / LIST / HOST_EFFECT rows (body-less, ADR-0169)

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_BATCHROWS_H
