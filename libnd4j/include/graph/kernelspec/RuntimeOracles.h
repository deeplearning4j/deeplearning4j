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

// The runtime oracles of emission (ADR-0192 section 4): every fact the emitter reads from outside its own values.
// They cover:
// - the native op definitions;
// - native platform-helper admission;
// - the process configuration.
//
// Each oracle is a function of a value query that returns a value answer. The live definitions are in
// graph/dispatch/impl/RuntimeOracles.cpp; the emitter directories never evaluate one themselves.
//
// Every evaluation is recorded on the EmissionOracleTape bound to the calling thread, as
// (oracle, encoded query, encoded answer). An engine whose artifact key is computed before emission (the Vulkan
// pre-lowering carrier) binds a tape around one artifact's lowering and stores it with the artifact. The shared
// store replays it before serving the artifact (graph/dispatch/RuntimeOracleReplay.h), so an answer that changed
// since the artifact was lowered makes it a miss, never a stale hit.

#ifndef LIBND4J_KERNELSPEC_RUNTIME_ORACLES_H
#define LIBND4J_KERNELSPEC_RUNTIME_ORACLES_H

#include <array/DataType.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// ── The tape ────────────────────────────────────────────────────────────────

struct EmissionOracleRecord {
  std::string oracle;
  std::string query;
  std::string answer;
};

class SD_LIB_EXPORT EmissionOracleTape {
 public:
  EmissionOracleTape() = default;
  EmissionOracleTape(const EmissionOracleTape&) = delete;
  EmissionOracleTape& operator=(const EmissionOracleTape&) = delete;

  // One answer. The same (oracle, query) records once. A second, different answer to it THROWs: the reader read two
  // values of one fact, so the query does not name everything the answer depends on, or the answer moved under it.
  void record(const std::string& oracle, const std::string& query, const std::string& answer);
  std::vector<EmissionOracleRecord> records() const;

  // One line: the tape version and the record count, followed by each record's oracle, query and answer as encoded
  // strings.
  std::string encode() const;
  static bool decode(const std::string& text, std::vector<EmissionOracleRecord>& records, std::string& why);
  // SHA-256 of the records in sorted order: independent of the order they were recorded in.
  std::string digest() const;

 private:
  mutable std::mutex _mutex;
  std::vector<EmissionOracleRecord> _records;
};

// Binds `tape` (nullptr: none) to the calling thread for the scope's lifetime and restores the previous binding.
// A nested scope replaces the binding, so an oracle evaluated inside another oracle, or a lazy catalog
// initialisation inside a lowering, never records on the outer tape.
class SD_LIB_EXPORT EmissionOracleScope {
 public:
  explicit EmissionOracleScope(EmissionOracleTape* tape);
  ~EmissionOracleScope();
  EmissionOracleScope(const EmissionOracleScope&) = delete;
  EmissionOracleScope& operator=(const EmissionOracleScope&) = delete;

 private:
  EmissionOracleTape* _previous;
};

SD_LIB_EXPORT EmissionOracleTape* boundEmissionOracleTape();
// Records on the bound tape; a no-op when none is bound.
SD_LIB_EXPORT void recordEmissionOracle(const char* oracle, const std::string& query, const std::string& answer);

// The process's catalog-initialisation tape. KernelSpecRegistry binds it while it resolves rows from the native op
// definitions. Its digest identifies those answers (catalogOracles in .meta).
SD_LIB_EXPORT EmissionOracleTape& catalogEmissionOracleTape();

// ── Oracle names (the tape's oracle field; the replay table keys on them) ───────────

constexpr const char* kOracleOpFacts = "op.facts";
constexpr const char* kOracleOpFactsByHash = "op.facts.hash";
constexpr const char* kOracleOpIsValueInput = "op.valueInput";
constexpr const char* kOracleOpValueInputComputeType = "op.valueInputComputeType";
constexpr const char* kOracleOpUsesInputValuesForShape = "op.shapeValueInput";
constexpr const char* kOracleOpInputRole = "op.inputRole";
constexpr const char* kOracleLegacyWrapperTraits = "legacy.traits";
constexpr const char* kOracleRowCallOutputs = "op.rowCallOutputs";
constexpr const char* kOracleNativeRowSampleOutputType = "native.rowSampleOutputType";
constexpr const char* kOracleNativeDtypeMask = "native.dtypeMask";
constexpr const char* kOracleNativeHelperEngine = "native.helperEngine";
constexpr const char* kOracleEnvironmentVariable = "env.variable";
constexpr const char* kOracleFp16Compute = "env.fp16Compute";
constexpr const char* kOracleTf32 = "env.tf32";
constexpr const char* kOracleFusionScoring = "env.fusionScoring";
constexpr const char* kOracleDefaultFloatDataType = "env.defaultFloatDataType";
constexpr const char* kOracleBlasDelegationOff = "blas.delegationOff";
constexpr const char* kOracleHostBlasGemm = "blas.hostGemm";
constexpr const char* kOracleFusedGqaDecodeThreads = "launch.fusedGqaDecode";
constexpr const char* kOracleFusedCausalSoftmaxThreads = "launch.fusedCausalSoftmax";

// ── Native op definitions ───────────────────────────────────────────────────

// What the op registry declares for one op. found is false when no declarable op is registered under the name
// (or hash).
struct OpDefinitionFacts {
  bool found = false;
  std::string name;
  LongType hash = 0;
  uint64_t traits = 0;
  int structuralIArgs = -1;
  int numOutputs = 0;
  bool declaresValueInputs = false;       // OpDescriptor::hasValueInputs
  bool declaresShapeValueInputs = false;  // OpDescriptor::declaresShapeValueInputs
};
SD_LIB_EXPORT OpDefinitionFacts opDefinitionFacts(const std::string& name);
SD_LIB_EXPORT OpDefinitionFacts opDefinitionFactsByHash(LongType hash);

// OpDescriptor::isValueInput of op `name`'s input `index` under `bArgs`. False for an unregistered op and for an
// op that declares no VALUE input.
SD_LIB_EXPORT bool opIsValueInput(const std::string& name, int index, const std::vector<uint8_t>& bArgs);
// OpDescriptor::valueInputComputeType: the type op `name`'s VALUE inputs convert to for one call. UNKNOWN for an
// unregistered op and for an op that declares no VALUE input.
SD_LIB_EXPORT DataType opValueInputComputeType(const std::string& name, DataType outputType,
                                               const std::vector<DataType>& inputTypes,
                                               const std::vector<uint8_t>& bArgs);
// OpDescriptor::usesInputValuesForShape of the op with descriptor hash `hash`. False for an unregistered op and for
// an op that declares no shape-value input.
SD_LIB_EXPORT bool opUsesInputValuesForShape(LongType hash, int index, int numInputs, int numIArgs,
                                             const std::vector<uint8_t>& bArgs);
// OpDescriptor::inputRole of the op with descriptor hash `hash` (ADR-0166 "Input roles"): input `index` of a call
// wired with `numInputs` inputs. DATA for an unregistered op.
SD_LIB_EXPORT ::sd::ops::InputRole opInputRole(LongType hash, int index, int numInputs, int numIArgs,
                                               const std::vector<uint8_t>& bArgs);
// The traits of the legacy wrapper (family, opNum): its per-op-number addTraits() policy. 0 for an unknown tuple.
SD_LIB_EXPORT uint64_t legacyWrapperTraits(int family, int opNum);

// A row call's result operands from the called op's own shape function, over shape-only operands. A known-valued
// operand is given its values, so a shape function that reads them computes the shape they give. False, with
// `reason`, when the op has no shape function to ask, its result shape depends on operand values, or the shape
// function rejects the operands.
SD_LIB_EXPORT bool rowCallOutputs(const SlotDescriptor& call, const std::vector<SlotOperand>& operands,
                                  std::vector<SlotOperand>& outputs, std::string& reason);

// The output type native writes for `row`'s sample call in `dtype`, or UNKNOWN when native rejects it (its shape
// function throws, or DeclarableOp::validateDataTypes refuses an input or output type).
SD_LIB_EXPORT DataType nativeRowSampleOutputType(const KernelSpec& row, DataType dtype);
SD_LIB_EXPORT bool nativeAcceptsRowSample(const KernelSpec& row, DataType dtype);
// Every KernelDTypeMask bit native admits for `row` (dispatch/KernelLaneCoverage.h's
// kernelCoverageNativeDtypeMask: the op's own live DECLARE_TYPES for a CANONICAL row whose op resolves, the
// SD_COVERAGE_LEGACY family table for a LEGACY row); 0 when no native source resolves. effectiveKernelSpecDtypes
// (NativeTypePolicy.h) asks it here, so the mask an admission used is on the caller's tape on every call, not
// only on the first (the live mask is cached per row).
SD_LIB_EXPORT uint32_t nativeDtypeMask(const KernelSpec& row);

// ── Native platform-helper admission ────────────────────────────────────────

// The engine whose platform helper native execution runs, instead of libnd4j's own kernel, for the call `slot`
// describes. The helper is the first engine of KernelDispatchHelper::helperEngines() that:
// - is enabled;
// - registers a helper for the op;
// - has a helper whose isUsableWithVersionCheck accepts the call.
// -1 when none does.
// A lane-backed helper engine (EagerLaneHelperEngines.h) is never probed: its helper runs the row's own central
// program.
SD_LIB_EXPORT int nativeHelperEngineFor(const SlotDescriptor& slot);

// ── Process configuration ───────────────────────────────────────────────────

// The process environment variable `name`. True with `value` set when it is present.
SD_LIB_EXPORT bool environmentVariable(const std::string& name, std::string& value);
// Environment.dspFp16Compute: an FP32 operand of an FP32 x HALF/BF16 product may be read in 16-bit storage.
SD_LIB_EXPORT bool fp16ComputePermitted();
// The TF32 opt-in for FLOAT32 GEMM inputs: Environment.cublasTf32Enabled or Environment.tritonTf32Enabled.
SD_LIB_EXPORT bool tf32Permitted();
// Environment.tritonFusionScoring.
SD_LIB_EXPORT bool fusionScoringEnabled();
// Environment.defaultFloatDataType: the process default floating type used when a floating-join op has no floating input.
SD_LIB_EXPORT DataType defaultFloatDataType();
// Floating type-promotion join of `types` (matching ops::helpers::valueInputJoinType): the widest floating type among
// `types`, or defaultFloatDataType() when none is floating.
SD_LIB_EXPORT DataType valueInputFloatingJoinType(const std::vector<DataType>& types);
// BlasHelper::delegationOff on the calling thread: SD_BLAS_FALLBACK, or a ThreadDelegationOff scope.
SD_LIB_EXPORT bool blasDelegationOff();
// Whether a host build's mmul hands a `type` GEMM to the linked BLAS (helpers/cpu/MmulHelper.cpp's sgemm/dgemm
// path): BLAS is enabled (env_isEnableBlas) and the library provides that GEMM (BlasHelper::hasGEMM). Asked live,
// so a BlasHelper::ThreadDelegationOff scope reads what native then runs.
SD_LIB_EXPORT bool hostBlasGemm(DataType type);
// The thread count native's fused GQA decode launch resolves (getFusedGQADecodeDims(...).y on a CUDA build; the
// BLOCK_SIZE_FUSED_GQA_DECODE override included). 0 on a build without that launch.
SD_LIB_EXPORT int fusedGqaDecodeThreads(int qHeads, int batch, int seqK, int headDim, int dtypeSize);
// The thread count native's fused causal softmax launch resolves (getFusedCausalSoftmaxDims(...).y on a CUDA build;
// its launch-dims override included). 0 on a build without that launch.
SD_LIB_EXPORT int fusedCausalSoftmaxThreads(LongType numRows, LongType seqKV, int accSize);

// Diagnostic self-check switch (Environment::isDebug). Not recorded on the emission oracle tape:
// callers use it only for invariant assertions that never alter emitted code or admission verdicts.
SD_LIB_EXPORT bool environmentDebugEnabled();

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_RUNTIME_ORACLES_H
