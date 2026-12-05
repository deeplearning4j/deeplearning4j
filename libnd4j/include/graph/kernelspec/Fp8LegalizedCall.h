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

// Native's FP8 legalization (OpDescriptor.h's Fp8Legalization, ADR-0166) as the emitter reads it: the ONE
// derivation of the tuple a call holding FP8 arrays runs on. Elementwise admission (admitKernelExpr), the dispatch
// spelling (RowDispatchSelect's STORAGE_ROUND elision) and the exported contract (jsonKernelSpec) all read it; no
// row lists FP8 by hand and no lane casts locally.
//
// FLOAT8 / FLOAT8_E5M2 are storage types: no shared type list instantiates an arithmetic kernel for them (types.h
// keeps SD_FP8_TYPES_L out of every shared list). An op declaring WIDEN_COMPUTE or ACCUMULATOR runs an FP8 call on
// carriers: each FP8 operand that is not a VALUE input converts exactly to FLOAT32, the op runs at the carrier type,
// and each FP8 output is rounded into its array once (LegalizedOutputAdmission.h). A VALUE input
// (OpDescriptor::setValueInputs) converts to OpDescriptor::valueInputComputeType whatever the mode
// (ValueInputDtypeGuard). So the row's own signature for the CARRIED tuple is the FP8 call's exact equation, with
// the conversions at the read and the one narrowing store. STORAGE_COPY (a UINT8 byte view) and NONE (no FP8 kernel)
// carry nothing here. An op with a per-call policy (OpDescriptor::setFp8LegalizationFn) takes the mode its policy picks
// for the native call itself (slotFp8CallMode): that call's own dtypes and arguments, never the restated operand list
// of the program admission matches.

#ifndef LIBND4J_KERNELSPEC_FP8_LEGALIZED_CALL_H
#define LIBND4J_KERNELSPEC_FP8_LEGALIZED_CALL_H

#include <array/DataType.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstdint>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// The emission-oracle names (RuntimeOracles.cpp records them on the bound tape and replays them from its table).
constexpr const char* kOracleOpFp8Legalization = "op.fp8Legalization";
constexpr const char* kOracleLegacyFp8Call = "legacy.fp8Call";
constexpr const char* kOracleOpFp8CallMode = "op.fp8CallMode";

// One bit per OpDescriptor Fp8Legalization mode a call of the op may take (OpDescriptor::mayTakeFp8Legalization).
constexpr uint8_t kFp8ModeNone = 1u << 0;
constexpr uint8_t kFp8ModeStorageCopy = 1u << 1;
constexpr uint8_t kFp8ModeWidenCompute = 1u << 2;
constexpr uint8_t kFp8ModeAccumulator = 1u << 3;

// What the op registry declares about one op's FP8 calls. found is false when no declarable op is registered under
// the name (a legacy row's "family/Name" spelling, a fused member).
struct OpFp8LegalizationFacts {
  bool found = false;
  uint8_t possibleModes = 0;  // kFp8Mode* bits; exactly one for an op with a fixed mode
  bool namesFp8Type = false;  // OpDescriptor::namesFp8Type: the op owns an FP8 kernel and lists FP8 itself
};

// The oracle: evaluated live with no tape bound, recorded on the caller's tape (RuntimeOracles.cpp).
SD_LIB_EXPORT OpFp8LegalizationFacts opFp8Legalization(const std::string& name);

// What native declares about one FP8 call: the legalization, the call's VALUE positions (bit i: input i, read at no
// B-arguments; positions past 31 are never VALUE here) and the type those convert to (OpDescriptor::
// valueInputComputeType of the call's types; UNKNOWN when it has none).
struct OpFp8CallFacts {
  OpFp8LegalizationFacts legalization;
  uint32_t valueInputs = 0;
  DataType valueCompute = DataType::UNKNOWN;
};

// The oracle for a LEGACY row: the facts of the real wrapper that runs (family, opNum) for the call (inputTypes) ->
// outputType. Every legacy wrapper registers under the one "LegacyOp" name, so opFp8Legalization(name) never
// reaches its per-op-number descriptor (a strict transform's VALUE input 0). Not found for a family no wrapper runs.
SD_LIB_EXPORT OpFp8CallFacts legacyFp8CallFacts(int family, int opNum, DataType outputType,
                                                const std::vector<DataType>& inputTypes);

// The oracle for one native call: the kFp8Mode* bit OpDescriptor::fp8LegalizationFor returns for the op registered
// under `opHash` called with these operand dtypes and arguments (a per-call policy reads any of them: pad's mode iArg
// and pad value, scatter_update's op code, im2col's fill). 0 when no declarable op is registered under the hash.
SD_LIB_EXPORT uint8_t opFp8CallMode(LongType opHash, const std::vector<DataType>& inputTypes,
                                    const std::vector<DataType>& outputTypes, const std::vector<LongType>& iArgs,
                                    const std::vector<double>& tArgs, const std::vector<uint8_t>& bArgs);

// The FP8 legalization mode native takes for `slot`'s call: opFp8CallMode over the slot's bound operand dtypes
// (operandLiveType) and its iArgs, tArgs and bArgs. 0 when the call holds no FP8 array or names no declarable op
// (a legacy or fused slot: its wrapper's legalization is fixed, legacyFp8CallFacts).
SD_LIB_EXPORT uint8_t slotFp8CallMode(const SlotDescriptor& slot);

// FLOAT8 or FLOAT8_E5M2.
SD_LIB_EXPORT bool isFp8StorageType(DataType type);

// The tuple native runs `row`'s call (inputTypes) -> outputType on: the op registered under the row's name, or for a
// LEGACY row its (family, opNum) wrapper. `callMode` is the mode native takes for the call being admitted
// (slotFp8CallMode); an op with one fixed mode takes that mode whatever it is, and an op with a per-call policy takes
// `callMode`, which is 0 only when the admission holds no native call. True, with carriedInputs/carriedOutput set,
// when the call holds an FP8 array and the mode carries every one of them; false otherwise, with `reason` naming why
// native has no carried equation for it (empty when the call holds no FP8).
SD_LIB_EXPORT bool fp8CarriedTuple(const KernelSpec& row, const std::vector<DataType>& inputTypes,
                                   DataType outputType, uint8_t callMode, std::vector<DataType>& carriedInputs,
                                   DataType& carriedOutput, std::string& reason);

// Full call form: actual output types, including secondary outputs, are staged independently.
SD_LIB_EXPORT bool fp8CarriedTuple(const KernelSpec& row, const std::vector<DataType>& inputTypes,
                                   const std::vector<DataType>& outputTypes, uint8_t callMode,
                                   const std::vector<uint8_t>& bArgs, std::vector<DataType>& carriedInputs,
                                   std::vector<DataType>& carriedOutputs, std::string& reason);

// True when the selected carried signature writes any output through native's FP8 legalization.
SD_LIB_EXPORT bool fp8CarriedOutput(const KernelExprInvocation& invocation);

// The signatures the exported contract states beyond `row`'s own (jsonKernelSpec): for every own signature with a
// position native's FP8 legalization carries, that signature over the FP8 storage types (bodyDescribes as the
// carried signature's own). Derived from native's own legalization, never from the swept dtype mask. Empty for a
// row that states no signature.
SD_LIB_EXPORT std::vector<KernelTypeSignature> nativeLegalizedContractSignatures(const KernelSpec* row);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_FP8_LEGALIZED_CALL_H
