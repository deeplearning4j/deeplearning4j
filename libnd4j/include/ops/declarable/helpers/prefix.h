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
// @author raver119@gmail.com
//

#ifndef LIBND4J_PREFIX_HELPER_H
#define LIBND4J_PREFIX_HELPER_H

#include <array/NDArray.h>
#include <types/float16.h>

#include <vector>

namespace sd {
namespace ops {
namespace helpers {


SD_LIB_HIDDEN void prefix(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z, bool exclusive,
                          bool reverse);

SD_LIB_HIDDEN void prefix(LaunchContext* context, scalar::Ops op, NDArray* x, NDArray* z,
                          const std::vector<LongType>& dims, bool exclusive, bool reverse);

// cumprod_bp's gradient, exact at zero inputs (no division). Scanned in the same direction as
// the forward cumprod (`reverse`); `exclusive` matches the forward op's own flag. Combined
// with an ordinary exclusive prefix product of x in that same direction (this file's own
// `prefix(..., exclusive=true, reverse=reverse)`), dL/dx = that prefix product times this
// call's result -- see cumprod.cpp's CUSTOM_OP_IMPL(cumprod_bp) for the exact composition.
// Per scan line: z[last in scan order] = g'[last], z[k] = g'[k] + x[next in scan order] *
// z[next in scan order], where g'[k] = g[k] when !exclusive, else g[next in scan order] (0
// when there is no next). x, g and z must share one dtype and length; x and z must not alias.
SD_LIB_HIDDEN void cumprodBpScan(LaunchContext* context, NDArray* x, NDArray* g, NDArray* z, bool exclusive,
                                 bool reverse);

SD_LIB_HIDDEN void cumprodBpScan(LaunchContext* context, NDArray* x, NDArray* g, NDArray* z,
                                 const std::vector<LongType>& dims, bool exclusive, bool reverse);
}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif
