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

// ADR-0202 Decision 6: the coverage sweep's cell-cache key, for kernelSpecCoverageFingerprint (NativeOpsDsp.h). A
// header of its own, with exactly two includers (KernelLaneCoverage.cpp defines it, NativeOps_dsp_shared.cpp calls
// it), so declaring it never recompiles KernelLaneCoverage.h's includers.

#ifndef LIBND4J_KERNELSPEC_COVERAGE_SWEEP_FINGERPRINT_H
#define LIBND4J_KERNELSPEC_COVERAGE_SWEEP_FINGERPRINT_H

#include <string>

namespace sd {
namespace kernelspec {

// The key the coverage sweep's cell cache is filed under for this process's current state (coverageSweepFingerprint:
// the registered row count, every registered lane with its coverage profiles' capability contracts, and ADR-0168's
// dispatch-epoch fingerprint), after the coverage section's lane and profile registration, followed by one "inputs="
// line (DispatchEpoch::describe(): each dispatch input's value hash). Two processes whose texts are equal key their
// coverage cells identically; the dispatch hashes are hashes of values, so the text compares across processes. No
// cell is asked.
std::string kernelLaneCoverageSweepFingerprint();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_COVERAGE_SWEEP_FINGERPRINT_H
