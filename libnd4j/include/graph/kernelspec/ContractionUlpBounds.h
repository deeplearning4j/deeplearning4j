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

#ifndef LIBND4J_KERNELSPEC_CONTRACTIONULPBOUNDS_H
#define LIBND4J_KERNELSPEC_CONTRACTIONULPBOUNDS_H

#include <array/DataType.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

// How far a K-contraction (a matmul, the im2col GEMM of a convolution, the dots of an attention) evaluated by a
// lane or a vendor library may sit from native's own result.
//
// Parity against native is bit-exact (ADR-0184, decision 5) where the framework orders the K fold on both sides.
// Who orders a contraction's K fold is read off registrations (ContractionOrder below), never off a hand-maintained
// engine list: two results owe each other their bits only when both folds are FRAMEWORK. Every other pair (a lane
// whose compiler or driver chooses the association, a vendor GEMM: oneDNN, cuBLAS/cuBLASLt, OpenVINO, ACL, NNAPI,
// MIOpen, MPS, Accelerate, MLX, StableHLO dot_general) owes the residual its translation leaves once it has set every
// numeric knob the vendor exposes (user ruling 2026-11-19): measured per (registrant, dtype) on each artifact against
// native's FRAMEWORK fold and declared once, here (ContractionResidualUlp, contractionResidualUlp), as
// TranscendentalUlpBounds.h declares the transcendentals. The worst-case envelope contractionCeilingUlp(dtype, K) is a
// correctness ceiling only: no declaration exceeds it, and it is never a steady-state tolerance. A comparison is held
// to min(declared, ceiling at its own K) (contractionBoundUlp), and to the ceiling alone where its registrant is
// declared UNMEASURED on the artifact. No parity test or harness states an epsilon of its own for a contraction.
//
// The unit. The envelope is relative to the magnitude of the contraction, in units of the output dtype's unit in the
// last place at magnitude 1 (contractionUlpUnit: 2^-52 DOUBLE, 2^-23 FLOAT32, 2^-10 HALF, 2^-7 BFLOAT16):
//
//   |native - lane| <= ulp * contractionUlpUnit(dtype) * M
//   M = |alpha| * sum_k |x_k * y_k| + sum |addend|      (every separately rounded term the epilogue adds)
//
// It is relative to M and not to the result because a contraction that cancels leaves a result far smaller than
// the terms it summed, and a reassociation moves it by a share of the terms, not of the result. MatmulContractionBound
// states the same M.
//
// The ceiling. MatmulContractionBound's worst-case envelope |native - lane| <= (2 gamma_K + 4 u) M (any two
// summation orders of K products, gamma_K = K u / (1 - K u) at the accumulator's unit roundoff u) is
// contractionCeilingUlp(dtype, K). The inventory prints it at kContractionMeasurementK for every dtype
// (CONTRACTION_ULP_CEILING, KernelSpecConsistency.cpp) and ContractionUlp.java reads it; a comparison at a smaller K
// is clamped to the ceiling at its own K.

namespace sd {
namespace kernelspec {

struct RegisteredLaneTables;

// The K the ceiling is printed at: the largest K of the measurement corpus (its skinny K-large family).
inline constexpr int kContractionMeasurementK = 4096;

// The output dtypes a figure is declared for: the floating types a contraction produces. An integer contraction
// is exact modulo its storage width in every order and has nothing to declare.
inline const std::vector<DataType>& contractionOutputTypes() {
  static const std::vector<DataType> types{DataType::HALF, DataType::BFLOAT16, DataType::FLOAT32, DataType::DOUBLE};
  return types;
}

// The output dtype's unit in the last place at magnitude 1 (its machine epsilon): 0.0 for a dtype that carries no
// declaration.
inline double contractionUlpUnit(DataType outputType) {
  switch (outputType) {
    case DataType::DOUBLE:
      return std::ldexp(1.0, -52);
    case DataType::FLOAT32:
      return std::ldexp(1.0, -23);
    case DataType::HALF:
      return std::ldexp(1.0, -10);
    case DataType::BFLOAT16:
      return std::ldexp(1.0, -7);
    default:
      return 0.0;
  }
}

// The worst-case envelope of a K-term contraction in contractionUlpUnit: (2 gamma_K + 4 u) / unit,
// u the output storage's unit roundoff and gamma_K taken at the accumulator's (never above FLOAT32's 2^-24: a HALF
// or BFLOAT16 contraction accumulates in FLOAT32). MatmulContractionBound.boundFromMagnitude states the same
// envelope per element, with the separately rounded addends and one flushed subnormal added. Infinity when
// K u >= 1 (gamma_K is undefined) and 0.0 for a dtype that carries no declaration.
inline double contractionCeilingUlp(DataType outputType, double k) {
  const double unit = contractionUlpUnit(outputType);
  if (unit <= 0.0 || k < 1.0) return 0.0;
  const double u = unit / 2.0;
  const double accumulator = u < std::ldexp(1.0, -24) ? u : std::ldexp(1.0, -24);
  if (k * accumulator >= 1.0) return std::numeric_limits<double>::infinity();
  const double gamma = k * accumulator / (1.0 - k * accumulator);
  return (2.0 * gamma + 4.0 * u) / unit;
}

// Who orders a contraction's K fold (ADR-0184 decision 5). Every value is read off a registration, never a
// hand-maintained engine list: a lane's from the mode its own tensor table registers for the CONTRACT token
// (laneContractionOrder), an eager vendor helper's from what it is (a vendor primitive), and native's from the GEMM
// the artifact's own native kernel runs (nativeContractionOrder).
//   FRAMEWORK  the central CONTRACT template expands the contraction into the framework's ascending chain (an
//              EXPANDed or unassigned CONTRACT token; RowDispatchTemplates.h contractExpandsFor).
//   TARGET     the lane emits CONTRACT itself: its compiler or driver chooses the association of the tile dot. A lane
//              that emits CONTRACT may still expand a given call (SERIAL_FMA, an uncovered tuple); TARGET is then the
//              looser claim, and the envelope below holds for it all the same.
//   VENDOR     a vendor primitive chooses it: a lane that SUPPLIES CONTRACT, an eager vendor helper, or cuBLAS under
//              the CUDA artifact's native GEMM.
// Two results owe each other their bits only when both folds are FRAMEWORK. Every other pair owes the residual
// declared for its registrant (contractionResidualUlp), which never exceeds the worst-case envelope
// contractionCeilingUlp(dtype, K).
enum class ContractionOrder : uint8_t { FRAMEWORK = 0, TARGET, VENDOR };

inline const char* contractionOrderName(ContractionOrder order) {
  switch (order) {
    case ContractionOrder::FRAMEWORK: return "FRAMEWORK";
    case ContractionOrder::TARGET: return "TARGET";
    case ContractionOrder::VENDOR: return "VENDOR";
  }
  return "?";
}

inline bool contractionOrdersOweBits(ContractionOrder left, ContractionOrder right) {
  return left == ContractionOrder::FRAMEWORK && right == ContractionOrder::FRAMEWORK;
}

// The order of `lane`'s contractions, from its own tensor table's CONTRACT token (impl/ContractTemplates.cpp).
ContractionOrder laneContractionOrder(const RegisteredLaneTables& lane);

// The order of native's own GEMM on this artifact for an output of `type`, asked live (impl/ContractTemplates.cpp):
// a host build's FLOAT32/DOUBLE GEMM is the linked BLAS's while BLAS is enabled on the calling thread.
ContractionOrder nativeContractionOrder(DataType type);

// The eager-delegation spellings of an engine: a DelegationCatalogRow and the COVERAGE_DELEGATION_* report lines
// name a vendor by the DeviceProfile::engine string its deferred provider registers (oneDNN's
// onednnPrimitives.cpp, ACL's aclPrimitives.cpp, cudnnOps.cu, cusolverOps.cu, miopenOps.cpp, mpsOps, the Accelerate
// provider), which is not the samediff::Engine name a helper engine is selected and reported by. One alias list,
// printed on CONTRACTION_HELPER_ENGINE lines, so the Java reader never carries a second vendor table.
struct ContractionHelperAlias {
  const char* deviceProfileEngine;
  const char* engine;
};

inline const std::vector<ContractionHelperAlias>& contractionHelperAliases() {
  static const std::vector<ContractionHelperAlias> aliases{
      {"oneDNN", "onednn"},
      {"acl", "arm"},
      {"Accelerate", "accelerate"},
      {"MPS", "mps"},
      {"cudnn_delegation_eager", "cuda"},
      {"cusolver_delegation_eager", "cuda"},
      {"miopen_delegation_eager", "zluda_amd"}};
  return aliases;
}

// The residual a registrant's contraction leaves on one artifact once its translation has set every numeric knob
// the vendor exposes (ADR-0184 decision 5, user ruling 2026-11-19), in contractionUlpUnit of the output dtype relative
// to the call's magnitude M -- the unit and the M of the envelope above. It is measured by
// ContractionUlpMeasurementTest (platform-tests) against native's FRAMEWORK fold (BLAS delegation off), copied from
// the CONTRACTION_ULP_UNDECLARED line that run prints, and never written from anything else.
//   artifact    contractionArtifactName() of the artifact it was measured on: the association is the artifact's.
//   registrant  who orders the fold: a lane's RegisteredLaneTables::engine, or an eager vendor's DeviceProfile::engine
//               spelling (contractionHelperAliases' deviceProfileEngine). Never a samediff::Engine, which can stand
//               for several vendors.
//   state       MEASURED: `ulp` was copied from that line. UNMEASURED: no run has measured `registrant` at `type` on
//               `artifact` (an artifact not yet measured, a runtime this host cannot run, a dtype the registrant does
//               not compute); `ulp` is 0 and a comparison is held to the ceiling alone.
//   ulp         MEASURED: in [0, contractionCeilingUlp(type, kContractionMeasurementK)].
//   source      the measurement run it was copied from, or why there is none.
enum class ContractionResidualState : uint8_t { MEASURED = 0, UNMEASURED };

inline const char* contractionResidualStateName(ContractionResidualState state) {
  return state == ContractionResidualState::MEASURED ? "MEASURED" : "UNMEASURED";
}

struct ContractionResidualUlp {
  const char* artifact;
  const char* registrant;
  DataType type;
  ContractionResidualState state;
  double ulp;
  const char* source;
};

// This artifact's name in a ContractionResidualUlp: "cuda", "vulkan", "tpu" or "host" (impl/ContractTemplates.cpp).
const char* contractionArtifactName();

// Every declared residual of every artifact, validated once (impl/ContractTemplates.cpp): a row without a source,
// of an unknown artifact or an undeclared dtype, a MEASURED figure outside [0, ceiling], an UNMEASURED row carrying a
// figure, or a duplicate THROWS.
const std::vector<ContractionResidualUlp>& declaredContractionResiduals();

// Every registrant of this artifact, once each: each registered lane with a tensor table (RegisteredLaneTables::engine),
// then each eager vendor of contractionHelperAliases() (its DeviceProfile::engine spelling).
std::vector<std::string> contractionRegistrants();

// The row `registrant` declares at `type` on this artifact. THROWS when there is none: every registrant of every
// artifact declares every contractionOutputTypes() dtype, MEASURED or UNMEASURED, so a missing key is a registration
// defect (crossCheckKernelSpecCatalogRegistration reports it as CONTRACTION_RESIDUAL_UNREGISTERED).
const ContractionResidualUlp& contractionResidualUlp(const std::string& registrant, DataType type);

// The bound a comparison of `registrant`'s contraction against native's FRAMEWORK fold is held to at fold length k, in
// contractionUlpUnit(type) x M: min(declared, contractionCeilingUlp(type, k)) for a MEASURED row, the ceiling alone
// for an UNMEASURED one.
double contractionBoundUlp(const std::string& registrant, DataType type, double k);

// contractionBoundUlp for an eager helper engine, named by its samediff::Engine name: the lane a lane-backed helper
// engine executes (EagerLaneHelperEngines.h), else the loosest bound of the vendors contractionHelperAliases() maps to
// it (the CUDA helper engine stands for cuDNN and cuSOLVER). THROWS for an engine that is neither.
double contractionHelperBoundUlp(const std::string& helperEngine, DataType type, double k);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_CONTRACTIONULPBOUNDS_H
