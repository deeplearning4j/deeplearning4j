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

#ifndef LIBND4J_HELPERS_LOG10_H
#define LIBND4J_HELPERS_LOG10_H
#include <ops/declarable/helpers/helpers.h>

#include "array/NDArray.h"

namespace sd {
namespace ops {
namespace helpers {

// Log10's kernel: z[i] = T(sd_log10_raw(double(x[i]))) over the float type T x and z share, every operand read and
// written through its own shape and strides (x and z may be the same array: the op is in-place capable). Named
// base10Logarithm, not log10, so it never hides ::log10 from the helpers namespace.
SD_LIB_HIDDEN void base10Logarithm(LaunchContext* context, NDArray* x, NDArray* z);

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_LOG10_H
