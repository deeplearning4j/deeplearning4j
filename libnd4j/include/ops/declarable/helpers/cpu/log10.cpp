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

#include <execution/Threads.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/log10.h>
#if NOT_EXCLUDED(OP_Log10)
namespace sd {
namespace ops {
namespace helpers {

// Every element's sd_log10_raw in DOUBLE, narrowed once to T. applyLambda maps each logical index through x's and
// z's own shapes and strides, so views and an F-order output are read and written where they live.
template <typename T>
static void base10Logarithm_(NDArray* x, NDArray* z) {
  auto logarithm = LAMBDA_T(x_) {
    return static_cast<T>(sd::math::sd_log10_raw(static_cast<double>(x_)));
  });

  x->applyLambda<T>(logarithm, z);
}

void base10Logarithm(LaunchContext* context, NDArray* x, NDArray* z) {
  BUILD_SINGLE_SELECTOR(x->dataType(), base10Logarithm_, (x, z), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE(void base10Logarithm_, (NDArray * x, NDArray* z), SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
