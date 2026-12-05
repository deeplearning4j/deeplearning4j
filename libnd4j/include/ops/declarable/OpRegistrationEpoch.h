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

// The op and platform-helper registration epoch: advanced by every OpRegistrator registration (an operation, a
// platform helper, a legacy helper). An emission oracle that reads the op registry (op definition facts, value
// inputs, the native helper engine) answers the same while this is unchanged, so the emission-oracle stamp
// (dispatch/RuntimeOracleReplay.h emissionOracleStamp) folds it in. Header-only, so OpRegistrator.h is untouched.

#ifndef LIBND4J_OPS_DECLARABLE_OPREGISTRATIONEPOCH_H
#define LIBND4J_OPS_DECLARABLE_OPREGISTRATIONEPOCH_H

#include <atomic>
#include <cstdint>

namespace sd {
namespace ops {

inline std::atomic<uint64_t>& opRegistrationEpochCounter() {
  static std::atomic<uint64_t> counter{0};
  return counter;
}

// The number of registrations so far.
inline uint64_t opRegistrationEpoch() { return opRegistrationEpochCounter().load(std::memory_order_acquire); }

// Called by OpRegistrator after each registration lands in its tables.
inline void advanceOpRegistrationEpoch() { opRegistrationEpochCounter().fetch_add(1, std::memory_order_acq_rel); }

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPS_DECLARABLE_OPREGISTRATIONEPOCH_H
