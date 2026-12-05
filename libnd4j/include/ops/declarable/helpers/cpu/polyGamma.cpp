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
// Created by Yurii Shyrma on 12.12.2017
//
#include <array/NDArrayFactory.h>
#include <execution/Threads.h>
#include <ops/declarable/helpers/gammaMathFunc.h>
#include <ops/declarable/helpers/zeta.h>
#if NOT_EXCLUDED(OP_polygamma)
namespace sd {
namespace ops {
namespace helpers {

//////////////////////////////////////////////////////////////////////////
// calculate polygamma function for arrays
template <typename T>
static void polyGamma_(sd::LaunchContext* context, NDArray& n, NDArray& x, NDArray& output) {
  auto func = PRAGMA_THREADS_FOR {
    for (auto i = start; i < stop; i++) output.p(i, polyGammaScalar<T>(n.e<T>(i), x.e<T>(i)));
  };
  samediff::Threads::parallel_for(func, 0, x.lengthOf());
}

void polyGamma(sd::LaunchContext* context, NDArray& n, NDArray& x, NDArray& output) {
  BUILD_SINGLE_SELECTOR(x.dataType(), polyGamma_, (context, n, x, output), SD_FLOAT_TYPES);
}

BUILD_SINGLE_TEMPLATE( void polyGamma_,
                      (sd::LaunchContext * context, NDArray& n, NDArray& x, NDArray& output),
                      SD_FLOAT_TYPES);

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif