/* ******************************************************************************
 *
 * Copyright (c) 2026 Eclipse Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef LIBND4J_LEGACY_INDEXING_OPS_H
#define LIBND4J_LEGACY_INDEXING_OPS_H

#include <ops/declarable/CustomOperations.h>

namespace sd {
namespace ops {

/**
 * Descriptor identities for the NativeOps indexed-TAD movement ABI.
 *
 * These are ordinary declarable ops so every backend uses the canonical
 * descriptor hash and op-local traits. Backend emitters select their lowering
 * by descriptor identity; no operation-name routing is required.
 */
DECLARE_CUSTOM_OP(legacy_pull_rows, 2, 1, false, 0, 2);
/**
 * legacy_shuffle: the NativeOps::shuffle contract (for r in order, when
 * map[r] >= 0, x[i] slot r is swapped with z[i] slot map[r]) with the ordered
 * swaps already composed on the host into per-array slot moves
 * (helpers/ShuffleSlotPlan.h).
 *
 *   IArgs:   [N, (dimCount, dims...) x N]            arrayCount = IArg 0
 *   Inputs:  x [0, N), z [N, 2N), INT32 moves [2N, 3N)
 *   Outputs: x [0, N), z [N, 2N)
 *
 * moves[i] = [sources..., destinations...] over the slot id space
 * [x slots..., z slots...]. When x[i] and z[i] are one view (the in-place
 * form) every id is an x slot and output z[i] equals output x[i]. Slots are
 * TADs along the encoded dimensions, or elements of a rank-1 array.
 */
DECLARE_CUSTOM_OP(legacy_shuffle, -1, -1, true, 0, -1);

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_LEGACY_INDEXING_OPS_H
