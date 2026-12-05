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
// Apple Accelerate framework - Utility operations via vDSP
// Provides reverse, sort, ramp, fill, polynomial, and other utility ops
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

// REVERSE: covered by LAYOUT/1 (accelerateOps.cpp's addLayoutRows, AccelerateLayoutPrimitive in
// acceleratePrimitives.{h,cpp}), ported verbatim from this file's former
// accelerateFullReverse/PLATFORM_IMPL/CHECK pair; its hand pair is deleted from this file.
//
// LEGACY_SORT: covered by ORDER/1 (accelerateOps.cpp's addOrderRows, AccelerateSortPrimitive in
// acceleratePrimitives.{h,cpp}) over delegation-central-gaps G-B's sortRegionMapping, ported
// verbatim from this file's former PLATFORM_IMPL/CHECK pair; its hand pair is deleted from this
// file.
//
//==============================================================================
// LINSPACE - Generate linearly spaced values (like ramp)
//==============================================================================

// No fill helper: the former PLATFORM_IMPL/PLATFORM_CHECK(fill, ENGINE_ACCELERATE) pair (the
// tArg-constant-only vDSP_vfill/vDSP_vfillD body) shadowed accelerateOps.cpp's derived FILL/1 row
// (fillMapping/AccelerateFillPrimitive, registered through the SAME canonical (fill, ENGINE_ACCELERATE)
// OpRegistrator slot via registerDerivedDelegationHelpers -- DerivedDelegationHelper.cpp's
// registrator.hasHelper() check recorded it HAND_WRITTEN and skipped registering the derived helper
// rather than ever running it). Deleted so the FILL/1 row actually runs.
//
//==============================================================================
// POLYNOMIAL - Evaluate polynomial: y = c0 + c1*x + c2*x^2 + ...
//==============================================================================

//==============================================================================
// INTERP - Linear interpolation
//==============================================================================

//==============================================================================
// HAMMING_DISTANCE - Hamming distance between two arrays
//==============================================================================

//==============================================================================
// COSINE_DISTANCE - Cosine distance: 1 - cos_similarity
//==============================================================================

//==============================================================================
// EUCLIDEAN_DISTANCE - Euclidean distance (L2)
//==============================================================================

//==============================================================================
// MANHATTAN_DISTANCE - Manhattan distance (L1)
//==============================================================================

}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // HAVE_ACCELERATE
