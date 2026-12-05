/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <config.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN

#include <ops/declarable/helpers/BarnesHutTsne.h>

#include <cstring>

namespace sd {
namespace ops {
namespace helpers {

// Counts the non-zero entries per row of the symmetrized CSR graph P + P^T.
// Like helpers/vulkan/axis.cpp, this operates solely on INT32 CSR index
// metadata for DECLARE_SHAPE_FN (no floating-point tensor math).
LongType barnes_row_count(NDArray* rowP, NDArray* colP, LongType N,
                          NDArray& rowCounts) {
  if (rowP == nullptr || colP == nullptr || N <= 0) return 0;

  rowP->syncToHost();
  colP->syncToHost();
  rowCounts.syncToHost();

  int* pRowCounts = reinterpret_cast<int*>(rowCounts.buffer());
  const int* pRows = reinterpret_cast<const int*>(rowP->buffer());
  const int* pCols = reinterpret_cast<const int*>(colP->buffer());
  const LongType colLen = colP->lengthOf();

  LongType totalElements = 0;
  for (LongType n = 0; n < N; ++n) {
    const int begin = pRows[n];
    const int end = pRows[n + 1];
    for (int i = begin; i < end; ++i) {
      if (i < 0 || static_cast<LongType>(i) >= colLen) continue;
      const int col = pCols[i];
      if (col < 0 || static_cast<LongType>(col) >= N) continue;
      bool present = false;
      for (int m = pRows[col]; m < pRows[col + 1]; ++m) {
        if (m >= 0 && static_cast<LongType>(m) < colLen && pCols[m] == n) {
          present = true;
          break;
        }
      }
      ++pRowCounts[n];
      ++totalElements;
      if (!present) {
        ++pRowCounts[col];
        ++totalElements;
      }
    }
  }

  rowCounts.tickWriteHost();
  rowCounts.syncToDevice();
  return totalElements;
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // SD_VULKAN && HAVE_VULKAN
