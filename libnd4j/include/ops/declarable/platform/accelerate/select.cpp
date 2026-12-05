/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Apple Accelerate framework - Selection and indexing operations
// Uses vDSP for optimized select/where, gather, scatter operations
//

#include <graph/dispatch/EagerTranslation.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

// WHERE (three-input select) has no Accelerate helper (ADR-0159 G18, §3n): vDSP
// has no select, and the former PLATFORM_IMPL(Where) was a plain C loop -- no
// vendor call to delegate, nothing faster than native. The selection is the
// central TERNARY_SELECT/1 region (TernarySelectRegion.h), served by vendors
// that do have a select primitive (oneDNN binary_select).
//
// PAD, TILE and CONCAT have no Accelerate helper and no delegation row (ADR-0184): the former
// accelerateConstantPad1D/accelerateTileRepeats1D/accelerateConcatInputs PLATFORM_IMPL/CHECK pairs
// were a vDSP_vfill plus a cblas copy, a copy per repetition and a copy per operand, several vendor
// calls assembling one result, and vDSP has no single pad / tile / concatenate function. The native
// ops run them; see accelerateOps.cpp's provenance header.

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
