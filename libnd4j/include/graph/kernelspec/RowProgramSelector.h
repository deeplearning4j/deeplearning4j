/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_KERNELSPEC_ROW_PROGRAM_SELECTOR_H
#define LIBND4J_KERNELSPEC_ROW_PROGRAM_SELECTOR_H

// The program a row lowers to is chosen from what the row declares. Before a
// row's category is consulted, a row may declare one of a fixed set of
// "selectors" -- a declarative RowGraph, an optimizer updater, a KV-cache
// expansion, a linalg op, ... -- each of which names the row's program whatever
// its category is. selectProgram (RowDispatchSelect.cpp) used to test those as
// a chain of `if (row->field ...)` statements, and the catalog's overlap report
// kept a second, shorter copy of the same list: the precedence between two
// selectors existed only as the order of the statements.
//
// rowProgramSelectors() is that list, once, in precedence order. selectProgram
// walks it and the overlap report reads it, so a selector is added in one place
// and the two can never disagree. A row that declares two selectors gets the
// earlier one; the report names every such row (PROGRAM_SELECTOR_OVERLAP), and
// with none the order of this table decides nothing.
//
// Not included by KernelSpec.h: only the dispatcher and the catalog report need
// it.

#include <cstdint>
#include <vector>

namespace sd {
namespace kernelspec {

struct KernelSpec;

enum class RowProgramSelector : uint8_t {
  COMPOSITE,               // KernelSpec::composite: the declared RowGraph is the program
  UPDATER,                 // updaterKind
  KV_CACHE,                // kvCacheExpansion (CACHE_UPDATE / SCATTER / PAGED_APPEND)
  KV_SCATTER_DYNAMIC,      // kvScatterDynamic
  VISION_EMBEDDING_MERGE,  // visionEmbeddingMerge
  TOKEN_SAMPLER,           // tokenSamplerExpansion (TOKEN_SAMPLE, or a token filter)
  RECURRENT_SCAN,          // recurrentScanExpansion
  DENSE_RECURRENCE,        // denseRecurrenceExpansion
  LINALG,                  // linalgOp
  CTC,                     // ctcOp
  SPATIAL_TRANSFORM,       // spatialTransformOp
  EINSUM,                  // einsumContraction
  DROPOUT,                 // the custom dropout family (isDropoutFamilyRow)
  STOCHASTIC_BIAS_SUM,     // stochasticBiasSum; applies only to a slot with no expression-map row
  SCATTER_UPDATE_TAD,      // indirect scatter addressed by TAD iArgs (isScatterUpdateTadRow)
  SCATTER_INDEX,           // indirect scatter addressed by an index operand (isScatterIndexRow)
};

struct RowProgramSelectorEntry {
  RowProgramSelector selector;
  const char* name;                      // the report's spelling, e.g. "KV_CACHE"
  bool (*declares)(const KernelSpec&);   // whether the row declares this selector
};

// Every selector, in the order selectProgram applies them (earlier wins).
// Defined in impl/RowDispatchSelect.cpp, beside the describers they select.
const std::vector<RowProgramSelectorEntry>& rowProgramSelectors();

// The selectors `row` declares, in precedence order. Empty: the row's category
// (and its category-specific fields) names its program.
std::vector<const RowProgramSelectorEntry*> declaredRowProgramSelectors(const KernelSpec& row);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ROW_PROGRAM_SELECTOR_H
