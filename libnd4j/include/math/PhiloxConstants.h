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

#ifndef LIBND4J_MATH_PHILOX_CONSTANTS_H
#define LIBND4J_MATH_PHILOX_CONSTANTS_H

#include <cstdint>

// The Philox-4x32-10 round constants (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC'11): the two
// Weyl key increments and the two round multipliers. One definition for both users, so the native generator and every
// compiled lane draw the same stream:
//   - graph/RandomGenerator.h philoxBlockFromWords (native CPU / CUDA, host and device);
//   - graph/kernelspec/impl/RandomGenerationContract.cpp buildPhiloxBlock (the ExprGraph every emitter lowers).
// platform-tests' PhiloxReference.java keeps its own copy on purpose: it is the independent oracle.

namespace sd {
namespace math {

constexpr uint32_t kPhilox4x32Weyl0 = 0x9E3779B9u;
constexpr uint32_t kPhilox4x32Weyl1 = 0xBB67AE85u;
constexpr uint32_t kPhilox4x32Mul0 = 0xD2511F53u;
constexpr uint32_t kPhilox4x32Mul1 = 0xCD9E8D57u;

}  // namespace math
}  // namespace sd

#endif  // LIBND4J_MATH_PHILOX_CONSTANTS_H
