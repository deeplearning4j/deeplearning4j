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

// The artifact side of the emission-oracle tape (ADR-0192 section 4, kernelspec/RuntimeOracles.h).
//
// An engine whose key is computed before emission does three things:
// - binds an EmissionOracleTape around one artifact's lowering;
// - stores the tape with the artifact (appendEmissionOracleFields);
// - sets KernelArtifactLayout::oracleStaleReason to emissionOracleStaleReason, so the shared store replays the tape
//   before it serves the entry.

#ifndef LIBND4J_DISPATCH_RUNTIMEORACLEREPLAY_H
#define LIBND4J_DISPATCH_RUNTIMEORACLEREPLAY_H

#include <graph/KernelArtifactStore.h>
#include <system/common.h>

#include <cstdint>
#include <string>

namespace sd {
namespace kernelspec {

// The .meta fields every tape-gated entry records:
// - emissionOracles, the encoded tape;
// - catalogOracles, this process's catalog-initialisation digest.
// False, with nothing appended, for an empty or conflicted encoding: such a lowering cannot be gated, so its
// artifact is not stored.
SD_LIB_EXPORT bool appendEmissionOracleFields(const std::string& encodedTape, graph::KernelArtifactFieldList& fields);

// True when every record of `encodedTape` still has its recorded answer in this process. Each query is evaluated
// live with no tape bound. `why` names the first record that differs, or the decode failure.
SD_LIB_EXPORT bool emissionOraclesCurrent(const std::string& encodedTape, std::string& why);

// The digest of this process's catalog-initialisation answers. The registry is initialised first.
SD_LIB_EXPORT std::string catalogOracleDigest();

// KernelArtifactLayout::oracleStaleReason for a tape-gated engine. Returns:
// - "emission-oracles" when the entry has no tape, or a recorded answer no longer holds;
// - "catalog-oracles" when its catalog digest is not this process's;
// - "" when the entry may be served.
SD_LIB_EXPORT std::string emissionOracleStaleReason(const graph::KernelArtifactFields& fields);

// A fingerprint, on the calling thread, of the in-process settings the emission oracles read:
// - the Environment numerics and BLAS settings (fp16 compute, TF32, fusion scoring);
// - the thread's BLAS delegation and the helper gates (env_helpersAllowed, env_isEnableBlas, the oneDNN/MPS/
//   Accelerate switches, each helper engine's KernelSelectionEnvironment disable);
// - the op/helper registration epoch (ops/declarable/OpRegistrationEpoch.h).
// An in-memory artifact records the stamp its tape was last proven under. While the stamp is unchanged the tape
// needs no replay; a different stamp means replay it (emissionOraclesCurrent) before reuse. Not covered: a process
// environment variable a lowering read through environmentVariable(), and launch-dimension overrides; a runtime
// setenv between two lowerings in one process is not detected (ADR-0192 section 4). The disk tiers replay every
// tape on load, so they never rely on this.
SD_LIB_EXPORT uint64_t emissionOracleStamp();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_DISPATCH_RUNTIMEORACLEREPLAY_H
