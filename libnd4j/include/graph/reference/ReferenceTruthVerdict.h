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

#ifndef LIBND4J_GRAPH_REFERENCE_REFERENCETRUTHVERDICT_H
#define LIBND4J_GRAPH_REFERENCE_REFERENCETRUTHVERDICT_H

#include <array/NDArray.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {
namespace reference {

// The fp64-truth measurement of ONE output, in that output's OWN storage type (never the row's dtype).
// `compared` is false when the output's type has no wider truth: not a native float, or DOUBLE itself.
struct TruthUlps {
  LongType nativeUlps = 0;
  LongType laneUlps = 0;
  bool nonFinite = false;
  bool compared = false;
};

// nativeOutput: native's output as stored. truth: the same output computed by native over inputs widened
// exactly to DOUBLE (a DOUBLE array of the same length). laneBits: the lane's raw output bits in
// nativeOutput's storage type, or nullptr when the lane holds none.
TruthUlps truthUlpsForOutput(NDArray* nativeOutput, NDArray* truth, const std::vector<uint64_t>* laneBits);

// The verdict text for one measurement. Native and the lane are judged against the truth INDEPENDENTLY.
// "native loses half its mantissa" fires on nativeUlps > narrowingUlpThreshold(outputDtype) alone. When
// the lane exceeds the same threshold it is reported as sharing native's error (the reference lane
// evaluates native's own scalar), never read as native being the baseline.
std::string truthVerdict(LongType nativeUlps, LongType laneUlps, DataType outputDtype, bool nonFinite);

}  // namespace reference
}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_GRAPH_REFERENCE_REFERENCETRUTHVERDICT_H
