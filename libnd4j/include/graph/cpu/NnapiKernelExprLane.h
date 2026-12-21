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

#ifndef LIBND4J_NNAPI_KERNEL_EXPR_LANE_H
#define LIBND4J_NNAPI_KERNEL_EXPR_LANE_H

#include <config.h>

#if HAVE_NNAPI

#include <android/NeuralNetworks.h>

#include <array/DataType.h>
#include <graph/NativeDynamicShapePlan.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace sd {
namespace kernelspec { struct RowDispatch; }
namespace graph {

// The artifact-owned converted constants of one emitted calibrated Q4_K
// CONV_2D (kernelspec::describeCalibratedContraction /
// convertCalibratedWeights). NNAPI retains setOperandValue pointers for
// constants larger than its immediate-copy threshold, so every emitted row
// appends one record through NnapiKernelExprContext::q4kConstants; the model's
// owner reserves the vector up front (one record per slot, at most
// kMaxNnapiSegmentOps slots per segment) and frees it only after
// ANeuralNetworksModel_free, so a retained pointer never dangles.
struct QuantizedQ4KConstant {
  int slotIndex = -1;
  int sourceIndex = 0;
  LongType outputChannels = 0;
  LongType inputChannels = 0;
  float activationScale = 0.0f;
  float outputScale = 0.0f;
  std::vector<int8_t> filter;              // [N, K] per-output-channel symmetric codes
  std::vector<float> perChannelScales;     // filterQuant.scales[N]
  std::vector<float> perChannelBiasScales; // activationScale * filterScale[c]
  std::vector<int32_t> zeroBias;           // N zeros at the implicit per-channel bias scale
  std::string packedWeightDigest;          // ContentDigest256 of the packed source bytes
  std::string loweringDigest;              // contract + source + converted identity

  size_t ownedBytes() const {
    return filter.size() * sizeof(int8_t) + perChannelScales.size() * sizeof(float) +
           perChannelBiasScales.size() * sizeof(float) + zeroBias.size() * sizeof(int32_t);
  }
};

// The NNAPI model-building context every row-backed template statement
// (ADR-0141) writes through: the model under construction and the next free
// operand index, threaded the same way NnapiGraphBackend::buildModel threads
// its own `nextOperand` counter. NNAPI copies an ANeuralNetworksOperandType
// (including its `dimensions` array) when an operand is added, but a value
// given through ANeuralNetworksModel_setOperandValue must stay valid until
// the model is compiled; `int32Pool`/`floatPool`/`boolPool` give every
// template statement the same persistent-storage lifetime buildModel's own
// literal operands already rely on (its `vectorStorage`).
struct NnapiKernelExprContext {
  ANeuralNetworksModel* model = nullptr;
  uint32_t* nextOperand = nullptr;
  std::vector<std::vector<int32_t>>* int32Pool = nullptr;
  std::vector<std::vector<float>>* floatPool = nullptr;
  std::vector<std::vector<uint8_t>>* boolPool = nullptr;
  // One entry per NNAPI operation, NOT per framework slot: a semantic
  // program may expand to several ABI calls. Used by device support queries.
  std::vector<int>* operationSourceSlots = nullptr;
  // Parallel to operationSourceSlots when provided: records each added NNAPI
  // operation opcode for device-classification diagnostics.
  std::vector<ANeuralNetworksOperationType>* operationTypes = nullptr;
  // Operand handles actually written by API operations. A forwarded input
  // or constant is not a legal NNAPI model output until it is materialized.
  std::unordered_set<uint32_t>* operationOutputOperands = nullptr;
  int sourceSlot = -1;
  // Artifact-owned storage for calibrated Q4_K CONV_2D constants (above).
  // Null outside calibrated emission; the calibrated emitter refuses to emit
  // without it, because a retained constant pointer into a dead stack vector
  // would corrupt every later execution of the compiled model. The owner must
  // reserve the vector before the first emission: NNAPI keeps the bound
  // pointers, so a reallocation would move every earlier record's bytes.
  std::vector<QuantizedQ4KConstant>* q4kConstants = nullptr;
  // The model's one [65536, 1] BFLOAT16 -> FLOAT32 table operand (nnapiBf16Widen), shared by every BFLOAT16 input of
  // the model: UINT32_MAX until the first BFLOAT16 input declares it. Null: each widen declares its own table.
  uint32_t* bf16WidenTable = nullptr;
  int addOperation(ANeuralNetworksOperationType operation,
                   const std::vector<uint32_t>& inputs,
                   const std::vector<uint32_t>& outputs) const {
    const int status = ANeuralNetworksModel_addOperation(
        model, operation, static_cast<uint32_t>(inputs.size()), inputs.data(),
        static_cast<uint32_t>(outputs.size()), outputs.data());
    if (status == ANEURALNETWORKS_NO_ERROR) {
      if (operationSourceSlots != nullptr) operationSourceSlots->push_back(sourceSlot);
      if (operationTypes != nullptr) operationTypes->push_back(operation);
      if (operationOutputOperands != nullptr)
        operationOutputOperands->insert(outputs.begin(), outputs.end());
    }
    return status;
  }

  bool valid() const {
    return model != nullptr && nextOperand != nullptr && int32Pool != nullptr && floatPool != nullptr &&
           boolPool != nullptr;
  }
};

// One tensor operand already added to `ctx.model`: unlike MLX's mx::array,
// an NNAPI operand index does not self-describe its dtype and shape (NNAPI's
// model-building API has no operand-type query), so every value this lane
// reads carries them alongside the index.
// `bound` is false for an index read's axis tensor (kernelspec::
// indexReadAxisInput), a host control the program decodes before emission,
// which carries no operand; `type` and `shape` still describe it.
// A BFLOAT16 input's model operand (ADR-0141 2026-11-27 "NNAPI BFLOAT16 operands"). NNAPI has no bfloat16 operand
// type, so the input array's bytes bind as a TENSOR_QUANT8_ASYMM_SIGNED [elements, 2] operand at scale 1 and zero
// point -128 (NnapiGraphBackend::buildModel's Phase 1, probeEmission's disposable twin): each byte b dequantizes to
// the integer b ^ 0x80, and the lane rebuilds the exact FLOAT32 value from those integers (nnapiBf16Widen).
inline constexpr int32_t kNnapiBf16BytesCode = ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED;
inline constexpr float kNnapiBf16BytesScale = 1.0f;
inline constexpr int32_t kNnapiBf16BytesZeroPoint = -128;

struct NnapiKernelExprValue {
  uint32_t operand = 0;
  DataType type = DataType::UNKNOWN;
  std::vector<LongType> shape;
  bool bound = true;
};

// Selected NNAPI accelerator device handle published by
// NnapiGraphBackend::resolveRequiredAcceleratorDevice() so probeEmission can
// run ANeuralNetworksModel_getSupportedOperationsForDevices against the same
// pinned device compileSegment compiles for, without static-init recursion.
void setNnapiSelectedAcceleratorDevice(const ANeuralNetworksDevice* device,
                                       const std::string& deviceName);
const ANeuralNetworksDevice* nnapiSelectedAcceleratorDevice(std::string* outDeviceName = nullptr);

// Production entry: admission and emission use the same central resolved
// dispatch, including family staging and metadata-selected vendor calls.
std::vector<uint32_t> emitNnapiKernelDispatch(const kernelspec::RowDispatch& dispatch,
                                             const NnapiKernelExprContext& ctx,
                                             const std::vector<NnapiKernelExprValue>& inputs,
                                             std::string& reason,
                                             std::string* programFingerprint = nullptr);

// Admission-time answer of this lane's central calibrated-contraction
// selection (CALIBRATED_CONTRACT/1) for `dispatch`: empty iff the row is a
// supported calibrated contraction AND the lane's registered ProgramApiMapping
// resolves it on the row's device. A non-empty answer names the central
// rejection; it is NOT a native-supply verdict -- the caller falls back to the
// ordinary lane admission for every non-calibrated row. Selection is central
// metadata only: no op names, no backend-local classifier.
std::string nnapiCalibratedAdmission(const kernelspec::RowDispatch& dispatch);

// Emits one supported calibrated contraction as its NNAPI vendor ABI: the
// int8-quantized activation (ANEURALNETWORKS_QUANTIZE at the finalized
// activationScale), a metadata-only NHWC reshape, the per-output-channel
// INT8 1x1 ANEURALNETWORKS_CONV_2D built from kernelspec::
// convertCalibratedWeights' requantized filter/zero bias, a metadata-only
// reshape back, and ANEURALNETWORKS_DEQUANTIZE (plus a HALF CAST when the
// row's result is HALF) back to the row's own result storage. `packedWeights`
// must be the dispatch's immutable packed-weight operand itself; converted
// constants are appended to ctx.q4kConstants. Every decline sets `reason` and
// returns false -- a labelled row never silently falls back to f32 BATCH_MATMUL.
bool nnapiCalibratedCall(const kernelspec::RowDispatch& dispatch, NDArray* packedWeights,
                         uint32_t activationOperand, const NnapiKernelExprContext& ctx,
                         std::string& reason, std::vector<uint32_t>& outputs);

// REDUCE, NORMALIZATION and MATMUL-CONTRACT rows have no dedicated
// admission/emission pair of their own: they lower only through
// nnapiTensorTable()'s REDUCE/CONTRACT statements (tokenReduce/
// tokenContract) and this lane's registered KernelLane
// (kernelspec::registerLaneTables), chosen by the central dispatcher's
// admitDispatch/emitDispatch, the same switch every category uses.

}  // namespace graph
}  // namespace sd

#endif  // HAVE_NNAPI

#endif  // LIBND4J_NNAPI_KERNEL_EXPR_LANE_H
