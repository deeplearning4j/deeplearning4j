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
// Apple Accelerate framework - clip via vDSP.
//
// No legacy Sign helper: the former one was a scalar C++ loop (no vendor kernel) running
// single-threaded against the multi-threaded native transform of the same loop.
//
// reduce_norm_max has no Accelerate helper and no row (ADR-0184): cblas_i?amax returns an index and
// documents no NaN behavior, so max(|x|) under the central NaN-first rule needs a native read of the
// indexed element plus an explicit scan, which is not one vendor operation. Its
// PLATFORM_IMPL/PLATFORM_CHECK pair is deleted and the native op runs it.
//

#include <graph/dispatch/EagerTranslation.h>
#include <ops/declarable/PlatformHelper.h>
#include <ops/declarable/OpRegistrator.h>
#include <system/platform_boilerplate.h>

#include "accelerateUtils.h"

#include <cmath>
#include <limits>

#ifdef HAVE_ACCELERATE

namespace sd {
namespace ops {
namespace platforms {

// Element-wise maximum / minimum are not here: they are the vdsp_max / vdsp_min
// ELEMENTWISE_BINARY/1 delegation rows (accelerateOps.cpp, AccelerateBinaryMathPrimitive), whose
// native fix-up (VendorNativeFixup.h) completes every pick vDSP is not proven to make as native does.

// argmax / argmin are not here either (ADR-0159 G16): they are AccelerateIndexReducePrimitive's
// REDUCE/1 index rows (accelerateOps.cpp), reached for eager and DSP calls through the derived helper.
//
// clipbyvalue: covered by the ELEMENTWISE/1 ACTIVATION CLAMP row (accelerateOps.cpp's
// addActivationRows, AccelerateActivationPrimitive in acceleratePrimitives.{h,cpp}) -- the SAME row
// relu6 already matched, now also reading a dynamic clamp_bound_inputs/activation_parameters bound
// instead of only relu6's literal [0, 6]. Unlike maximum/minimum above (declined unconditionally),
// this was never in the "undocumented NaN rule" risk class: native's clipByValue_<T>
// (helpers/cpu/clip.cpp) is the plain `_x > right ? right : (_x < left ? left : _x)` compare
// vDSP_vclip's own documented pseudocode already uses, so a NaN _x fails both comparisons on
// either side and passes through unclamped identically -- a proven match, not an undocumented gap.
// Its hand PLATFORM_IMPL/PLATFORM_CHECK pair is deleted from this file.

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
