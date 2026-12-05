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
//  @author George A. Shulinok <sgazeos@gmail.com>
//
#ifndef __MATRIX_BAND_H_HELPERS__
#define __MATRIX_BAND_H_HELPERS__
#include <array/NDArray.h>
#include <helpers/IntegerScalar.h>
#include <system/op_boilerplate.h>

namespace sd {
namespace ops {
namespace helpers {

// A band bound tensor (inputs 1 and 2) has an integer dtype (isIntegerScalarType) and is read through it
// (integerScalarAsLong, helpers/IntegerScalar.h: a UINT64 above the signed range saturates, never wrapping to "keep
// all"). A bound is admitted when negative (keep every diagonal on that side) or at most its limit: the matrix rows for
// the lower bound, its columns for the upper one (TF's MatrixBandPart rule; a bound equal to its limit keeps that whole
// side, as a negative one does).
SD_HOST_DEVICE SD_INLINE bool matrixBandBoundAdmits(LongType bound, LongType limit) { return bound < 0 || bound <= limit; }

// Bounds given as integer arguments: op attributes, the same on every execution and every replay.
SD_LIB_HIDDEN void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, LongType lowerBand,
                                  LongType upperBand);

// Bounds given as integer scalar tensors (inputs 1 and 2). CPU reads them on the host and refuses a bound at the call.
// CUDA reads them in the kernel on every launch, so a CUDA-graph replay sees the bounds of that replay and nothing is
// read back or waited for; a bound its limit refuses is recorded in the device's kernel status record
// (KERNEL_STATUS_MATRIX_BAND_LOWER / _UPPER, execution/KernelStatusRecord.h), and the kernel writes the band as given.
// Both render the text of the op's own host check.
SD_LIB_HIDDEN void matrixBandPart(LaunchContext* context, NDArray* input, NDArray* output, NDArray* lowerBand,
                                  NDArray* upperBand);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
