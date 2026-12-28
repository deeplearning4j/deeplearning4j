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

// The slot, as a value (RowDispatch.h section 1): the only places a live
// slot, a bound eager invocation or a row's sample instance is read.

#include <array/ShapeList.h>
#include <exceptions/ErrorContextProbeGuard.h>
#include <graph/Context.h>
#include <graph/DspAnalysisUtils.h>
#include <graph/DspDiagnostics.h>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <graph/RegistrationProbeDiagnosticsScope.h>
#include <graph/dispatch/ConstantSourceInput.h>
#include <graph/dispatch/DynamicOutputExtents.h>
#include <graph/dispatch/IndexMovementSlot.h>
#include <graph/kernelspec/IndexReadProgram.h>
#include <graph/dispatch/KernelLaneCoverage.h>
#include <graph/dispatch/RuntimeOracleLive.h>
#include <graph/dispatch/RuntimeOracleReplay.h>
#include <graph/dispatch/SlotBinding.h>
#include <graph/kernelspec/IArgVariants.h>
#include <graph/kernelspec/KernelSpecFusedMembers.h>
#include <graph/kernelspec/OperandTypeSample.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/dispatch/RowDispatchSlot.h>
#include <graph/dispatch/KernelLaneCoverageSlot.h>
#include <graph/dispatch/AttentionContractSlot.h>
#include <graph/dispatch/ArithmeticSequenceContractSlot.h>
#include <graph/dispatch/CachePositionSlot.h>
#include <graph/kernelspec/RowGraph.h>
#include <graph/kernelspec/RuntimeScalar.h>
#include <graph/reference/DelegationValueSweep.h>
#include <graph/reference/ReferenceSampleInstance.h>
#include <array/ArrayOptions.h>
#include <execution/AffinityManager.h>
#include <helpers/DebugHelper.h>
#include <helpers/DenseOutputShape.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/ShapeUtils.h>
#include <helpers/shape.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/LegalizedOutputAdmission.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/helpers/einsum_shape.h>
#include <types/float8.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

bool isConstantSourceAdmitted(const graph::NativeSlot* slots, int slotIdx, int inputIdx);

namespace {

// Admission reads an operand's elements only when this small: axes, shapes,
// indices and scalar controls. Larger constants are data, never a control.
constexpr LongType kMaxDescribedValues = LongType{1} << 16;

void describeSameInputViews(SlotDescriptor& d, const std::vector<NDArray*>& arrays) {
  for (size_t i = 0; i < arrays.size(); ++i) {
    if (arrays[i] == nullptr) continue;
    for (size_t j = 0; j < i; ++j) {
      if (arrays[j] == nullptr) continue;
      const bool sameStorage = arrays[i]->dataBuffer() != nullptr &&
                               arrays[i]->dataBuffer() == arrays[j]->dataBuffer() &&
                               arrays[i]->offset() == arrays[j]->offset();
      const bool sameBoundPointer = arrays[i]->buffer() != nullptr && arrays[i]->buffer() == arrays[j]->buffer();
      if ((sameStorage || sameBoundPointer) &&
          shape::haveSameShapeAndStrides(arrays[i]->shapeInfo(), arrays[j]->shapeInfo()))
        d.sameInputViews.emplace_back(static_cast<int>(j), static_cast<int>(i));
    }
  }
}

SlotOperand operandOfShapeInfo(const LongType* info) {
  SlotOperand operand;
  operand.type = ArrayOptions::dataType(info);
  const int rank = shape::rank(info);
  const LongType* extents = shape::shapeOf(info);
  const LongType* strides = shape::stride(info);
  operand.shape.assign(extents, extents + rank);
  operand.strides.assign(strides, strides + rank);
  operand.order = shape::order(info);
  operand.flaggedEmpty = shape::isEmptyConst(info);
  return operand;
}

// A range is described before its internal producers execute. Missing cache
// entries therefore require shape inference, not a capability decline. This
// description owns only metadata wrappers; it neither runs kernels nor changes
// plan caches, array ownership, or the execution lifecycle.
struct FlatResolvedShapeCache {
  std::vector<const LongType*> outVals;
  std::vector<uint8_t> outHas;
  std::vector<const LongType*> extVals;
  std::vector<uint8_t> extHas;
  std::unordered_map<int, const LongType*> overflow;

  void clear() {
    if (!outHas.empty()) std::memset(outHas.data(), 0, outHas.size());
    if (!extHas.empty()) std::memset(extHas.data(), 0, extHas.size());
    overflow.clear();
  }

  void resetAll() {
    outVals.clear();
    outHas.clear();
    extVals.clear();
    extHas.clear();
    overflow.clear();
  }

  void ensureSizes(size_t outCap, size_t extCap) {
    if (outCap > outHas.size()) {
      outVals.resize(outCap, nullptr);
      outHas.resize(outCap, 0);
    }
    if (extCap > extHas.size()) {
      extVals.resize(extCap, nullptr);
      extHas.resize(extCap, 0);
    }
  }

  bool find(int source, const LongType*& outVal) const {
    if (source >= 0) {
      const size_t idx = static_cast<size_t>(source);
      if (idx < outHas.size()) {
        if (outHas[idx]) {
          outVal = outVals[idx];
          return true;
        }
        return false;
      }
    } else {
      const size_t extIdx = static_cast<size_t>(-(source + 1));
      if (extIdx < extHas.size()) {
        if (extHas[extIdx]) {
          outVal = extVals[extIdx];
          return true;
        }
        return false;
      }
    }
    auto it = overflow.find(source);
    if (it != overflow.end()) {
      outVal = it->second;
      return true;
    }
    return false;
  }

  void store(int source, const LongType* val) {
    if (source >= 0) {
      const size_t idx = static_cast<size_t>(source);
      if (idx < outHas.size()) {
        outVals[idx] = val;
        outHas[idx] = 1;
        return;
      }
    } else {
      const size_t extIdx = static_cast<size_t>(-(source + 1));
      if (extIdx < extHas.size()) {
        extVals[extIdx] = val;
        extHas[extIdx] = 1;
        return;
      }
    }
    overflow[source] = val;
  }
};

struct BuildSegmentsShapeMemo {
  const graph::NativeSlot* slots = nullptr;
  int totalSlots = 0;
  int depth = 0;
  // Direct O(1) output-slot -> (producerStep, outputOrdinal) index table built once per
  // (slots, totalSlots) during buildSegments().
  bool producerIndexBuilt = false;
  std::vector<std::pair<int, int>> producerByOutSlot;
  std::unordered_map<int, std::pair<int, int>> producerByOutSlotOverflow;
  // Resolved shape cache keyed on exact shape-source pointers/counts for this buildSegments() call.
  // Caches both positive (ConstantShapeHelper / shapeCache / live array) and negative (nullptr)
  // resolutions so provisional builds with missing external shapes never re-walk O(N^2) ancestors.
  NDArray** liveOutputs = nullptr;
  int liveNumOutputs = 0;
  NDArray** externalInputs = nullptr;
  int numExternalInputs = 0;
  const LongType* const* externalShapes = nullptr;
  int numExternalShapes = 0;
  FlatResolvedShapeCache resolvedShapesNoLive;
  FlatResolvedShapeCache resolvedShapesWithLive;
  FlatResolvedShapeCache* activeResolvedShapes = &resolvedShapesNoLive;

  void clearAll() {
    slots = nullptr;
    totalSlots = 0;
    producerIndexBuilt = false;
    producerByOutSlot.clear();
    producerByOutSlotOverflow.clear();
    liveOutputs = nullptr;
    liveNumOutputs = 0;
    externalInputs = nullptr;
    numExternalInputs = 0;
    externalShapes = nullptr;
    numExternalShapes = 0;
    resolvedShapesNoLive.resetAll();
    resolvedShapesWithLive.resetAll();
    activeResolvedShapes = &resolvedShapesNoLive;
  }

  void ensureFor(const graph::NativeSlot* s, int nSlots, NDArray** out, int nOut, NDArray** extIn, int nExtIn,
                 const LongType* const* extSh, int nExtSh) {
    const int denseCap = std::max(nSlots * 4, 65536);
    if (!producerIndexBuilt || totalSlots != nSlots) {
      totalSlots = nSlots;
      producerByOutSlot.clear();
      producerByOutSlotOverflow.clear();
      int maxDense = 0;
      for (int step = 0; step < nSlots; ++step) {
        const auto& w = s[step].wiring;
        if (w.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < w.numOutputs; ++o) {
          const int outIdx = w.outputSlotIndices[o];
          if (outIdx >= 0 && outIdx < denseCap && outIdx >= maxDense) maxDense = outIdx + 1;
        }
      }
      producerByOutSlot.assign(static_cast<size_t>(maxDense), {-1, -1});
      for (int step = 0; step < nSlots; ++step) {
        const auto& w = s[step].wiring;
        if (w.outputSlotIndices == nullptr) continue;
        for (int o = 0; o < w.numOutputs; ++o) {
          const int outIdx = w.outputSlotIndices[o];
          if (outIdx < 0) continue;
          if (outIdx < maxDense) {
            if (producerByOutSlot[static_cast<size_t>(outIdx)].first < 0)
              producerByOutSlot[static_cast<size_t>(outIdx)] = {step, o};
          } else {
            producerByOutSlotOverflow.emplace(outIdx, std::make_pair(step, o));
          }
        }
      }
      producerIndexBuilt = true;
      resolvedShapesNoLive.clear();
      resolvedShapesWithLive.clear();
    }
    if (externalInputs != extIn || numExternalInputs != nExtIn ||
        externalShapes != extSh || numExternalShapes != nExtSh) {
      externalInputs = extIn;
      numExternalInputs = nExtIn;
      externalShapes = extSh;
      numExternalShapes = nExtSh;
      resolvedShapesNoLive.clear();
      resolvedShapesWithLive.clear();
    }
    const size_t outCap = std::min<size_t>(
        std::max<size_t>(producerByOutSlot.size(), nOut > 0 ? static_cast<size_t>(nOut) : 0u),
        static_cast<size_t>(denseCap));
    const size_t extCap = std::min<size_t>(
        static_cast<size_t>(std::max(std::max(nExtIn, nExtSh), 0)), 65536u);
    if (out != nullptr && nOut > 0) {
      if (liveOutputs != out || liveNumOutputs != nOut) {
        liveOutputs = out;
        liveNumOutputs = nOut;
        resolvedShapesWithLive.clear();
      }
      resolvedShapesWithLive.ensureSizes(outCap, extCap);
      activeResolvedShapes = &resolvedShapesWithLive;
    } else {
      resolvedShapesNoLive.ensureSizes(outCap, extCap);
      activeResolvedShapes = &resolvedShapesNoLive;
    }
  }

  std::pair<int, int> findProducer(int outSlot) const {
    if (outSlot < 0) return {-1, -1};
    if (static_cast<size_t>(outSlot) < producerByOutSlot.size())
      return producerByOutSlot[static_cast<size_t>(outSlot)];
    auto it = producerByOutSlotOverflow.find(outSlot);
    return it != producerByOutSlotOverflow.end() ? it->second : std::make_pair(-1, -1);
  }
};

// Single TLS block for RowDispatchDescribe: collapses separate thread_local
// variables into one __emutls_get_address anchor, and relaxed atomic depth
// bypasses TLS altogether outside buildSegments scopes.
struct RowDispatchDescribeTls {
  BuildSegmentsShapeMemo shapeMemo;
  std::unordered_map<const KernelSpec*, bool> compilationRuleCache;
};
std::atomic<int> g_activeBuildSegmentsShapeMemoCount{0};
RowDispatchDescribeTls& rowDispatchDescribeTls() {
  static thread_local RowDispatchDescribeTls tls;
  return tls;
}

class PlanShapeDescription {
 public:
  PlanShapeDescription(const graph::NativeSlot* slots, int totalSlots, NDArray** outputs, int numOutputs,
                       NDArray** externalInputs, int numExternalInputs, const LongType* const* externalShapes,
                       int numExternalShapes)
      : slots_(slots), totalSlots_(totalSlots), outputs_(outputs), numOutputs_(numOutputs),
        externalInputs_(externalInputs), numExternalInputs_(numExternalInputs), externalShapes_(externalShapes),
        numExternalShapes_(numExternalShapes) {
    if (slots != nullptr && totalSlots > 0 &&
        g_activeBuildSegmentsShapeMemoCount.load(std::memory_order_relaxed) > 0) {
      BuildSegmentsShapeMemo& m = rowDispatchDescribeTls().shapeMemo;
      if (m.depth > 0 && m.slots == slots) {
        memo_ = &m;
        m.ensureFor(slots, totalSlots, outputs, numOutputs, externalInputs, numExternalInputs,
                    externalShapes, numExternalShapes);
      }
    }
  }

  ~PlanShapeDescription() {
    for (NDArray* input : ownedInputs_) delete input;
  }

  const LongType* resolve(int source) {
    if (memo_ != nullptr) {
      const LongType* cached = nullptr;
      if (memo_->activeResolvedShapes->find(source, cached)) return cached;
    } else {
      const LongType* cached = nullptr;
      if (findLocal(source, cached)) return cached;
    }

    auto storeResolved = [&](int key, const LongType* val) {
      if (memo_ != nullptr) {
        memo_->activeResolvedShapes->store(key, val);
      } else {
        storeLocal(key, val);
      }
    };

    if (source < 0) {
      const int extIdx = -(source + 1);
      const LongType* info = nullptr;
      if (extIdx >= 0 && extIdx < numExternalInputs_ && externalInputs_ != nullptr) {
        NDArray* arr = externalInputs_[extIdx];
        if (arr != nullptr && arr->hasValidShapeInfo()) info = arr->shapeInfo();
      }
      if (info == nullptr && extIdx >= 0 && extIdx < numExternalShapes_ && externalShapes_ != nullptr) {
        info = externalShapes_[extIdx];
      }
      storeResolved(source, info);
      return info;
    }

    if (source < numOutputs_ && outputs_ != nullptr) {
      NDArray* arr = outputs_[source];
      if (arr != nullptr && arr->hasValidShapeInfo()) {
        const LongType* info = arr->shapeInfo();
        storeResolved(source, info);
        return info;
      }
    }

    int producer = -1;
    int producerOutOrd = -1;
    if (memo_ != nullptr) {
      const auto p = memo_->findProducer(source);
      producer = p.first;
      producerOutOrd = p.second;
    } else if (slots_ != nullptr) {
      if (source < totalSlots_) {
        const auto& w = slots_[source].wiring;
        if (w.outputSlotIndices != nullptr) {
          for (int o = 0; o < w.numOutputs; ++o) {
            if (w.outputSlotIndices[o] == source) {
              producer = source;
              producerOutOrd = o;
              break;
            }
          }
        }
      }
      if (producer < 0) {
        for (int s = 0; s < totalSlots_; ++s) {
          if (s == source) continue;
          const auto& w = slots_[s].wiring;
          if (w.outputSlotIndices == nullptr) continue;
          for (int o = 0; o < w.numOutputs; ++o) {
            if (w.outputSlotIndices[o] == source) {
              producer = s;
              producerOutOrd = o;
              break;
            }
          }
          if (producer >= 0) break;
        }
      }
    }

    if (producer < 0) {
      storeResolved(source, nullptr);
      return nullptr;
    }

    const graph::NativeSlot& slot = slots_[producer];
    if (producerOutOrd >= 0 && static_cast<size_t>(producerOutOrd) < slot.shapeCache.cachedOutputShapes.size() &&
        slot.shapeCache.cachedOutputShapes[static_cast<size_t>(producerOutOrd)] != nullptr) {
      const LongType* info = slot.shapeCache.cachedOutputShapes[static_cast<size_t>(producerOutOrd)];
      storeResolved(source, info);
      return info;
    }

    if (visited_.empty()) visited_.assign(static_cast<size_t>(totalSlots_), 0);
    if (visited_[producer] != 0) return nullptr;
    visited_[producer] = 1;
    if (slot.wiring.outputSlotIndices == nullptr) {
      visited_[producer] = 2;
      storeResolved(source, nullptr);
      return nullptr;
    }

    auto recordFailure = [&]() -> const LongType* {
      visited_[producer] = 2;
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        storeResolved(slot.wiring.outputSlotIndices[o], nullptr);
      }
      return nullptr;
    };

    auto publish = [&](const LongType* shapeInfo, int output) {
      auto& helper = ConstantShapeHelper::getInstance();
      auto* raw = const_cast<LongType*>(shapeInfo);
      const LongType* cached = output == 0 && slot.isViewCapableOp()
                                  ? helper.bufferForShapeInfoWithView(raw)->primary()
                                  : helper.createFromExisting(denseOutputShapeInfo(raw));
      storeResolved(slot.wiring.outputSlotIndices[output], cached);
    };
    if (slot.shapeCache.staticOutputShapeInfos.size() >= static_cast<size_t>(slot.wiring.numOutputs)) {
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        const auto& declared = slot.shapeCache.staticOutputShapeInfos[o];
        if (declared.empty()) return recordFailure();
        publish(declared.data(), o);
      }
    } else {
      // Value-dependent extents need real controls from the plan's shape pass.
      // Never invent payloads for them or read a previous execution's arrays.
      if (slot.ident.op == nullptr || slot.hasValueDependentShape()) return recordFailure();
      if (slot.wiring.numInputs > 0 && slot.wiring.inputSourceIndices == nullptr) return recordFailure();
      // Resolve all input shapes BEFORE constructing Context or NDArray wrappers so
      // missing-shape slots during provisional buildSegments fail in O(1) with zero allocs.
      const int nIn = slot.wiring.numInputs;
      const LongType* stackResolved[16];
      std::vector<const LongType*> heapResolved;
      const LongType** resolvedPtrs = stackResolved;
      if (nIn > 16) {
        heapResolved.resize(static_cast<size_t>(nIn));
        resolvedPtrs = heapResolved.data();
      }
      for (int i = 0; i < nIn; ++i) {
        const LongType* inputInfo = resolve(slot.wiring.inputSourceIndices[i]);
        if (inputInfo == nullptr) return recordFailure();
        resolvedPtrs[i] = inputInfo;
      }
      Context ctx(producer);
      ShapeList inputShapes;
      for (int i = 0; i < nIn; ++i) {
        NDArray* input =
            new NDArray(nullptr, const_cast<LongType*>(resolvedPtrs[i]), LaunchContext::defaultContext(), false, 0);
        ownedInputs_.push_back(input);
        ctx.setInputArray(i, input);
        inputShapes.push_back(input->shapeInfo());
      }
      graph::setSlotArguments(ctx, slot.args, slot.legacy.legacyOpType);
      struct InferredShapes {
        ShapeList* value;
        ~InferredShapes() { delete value; }
      } inferred{slot.ident.op->calculateOutputShape(&inputShapes, ctx)};
      if (inferred.value == nullptr || inferred.value->size() < slot.wiring.numOutputs) return recordFailure();
      for (int o = 0; o < slot.wiring.numOutputs; ++o) {
        if (inferred.value->at(o) == nullptr) return recordFailure();
        publish(inferred.value->at(o), o);
      }
      DSP_DIAG(SHAPE, "DESCRIBE_SHAPE_INFER: slot=%d op=%s outputs=%d", producer, slot.ident.opName.c_str(),
               slot.wiring.numOutputs);
    }
    visited_[producer] = 2;
    if (memo_ != nullptr) {
      const LongType* cached = nullptr;
      return memo_->activeResolvedShapes->find(source, cached) ? cached : nullptr;
    }
    const LongType* cached = nullptr;
    return findLocal(source, cached) ? cached : nullptr;
  }

 private:
  static constexpr int kSmallLocalCap = 16;

  bool findLocal(int key, const LongType*& out) const {
    for (int i = 0; i < smallCount_; ++i) {
      if (smallKeys_[i] == key) {
        out = smallVals_[i];
        return true;
      }
    }
    if (shapes_.empty()) return false;
    auto known = shapes_.find(key);
    if (known == shapes_.end()) return false;
    out = known->second;
    return true;
  }

  void storeLocal(int key, const LongType* val) {
    for (int i = 0; i < smallCount_; ++i) {
      if (smallKeys_[i] == key) {
        smallVals_[i] = val;
        return;
      }
    }
    if (smallCount_ < kSmallLocalCap) {
      smallKeys_[smallCount_] = key;
      smallVals_[smallCount_] = val;
      ++smallCount_;
      return;
    }
    shapes_[key] = val;
  }

  const graph::NativeSlot* slots_;
  int totalSlots_;
  NDArray** outputs_;
  int numOutputs_;
  NDArray** externalInputs_;
  int numExternalInputs_;
  const LongType* const* externalShapes_;
  int numExternalShapes_;
  BuildSegmentsShapeMemo* memo_ = nullptr;
  int smallKeys_[kSmallLocalCap];
  const LongType* smallVals_[kSmallLocalCap];
  int smallCount_ = 0;
  std::vector<uint8_t> visited_;
  std::unordered_map<int, const LongType*> shapes_;
  std::vector<NDArray*> ownedInputs_;
};

// Relative offset of logical C-order element `linearIndex`: buffer() is already shifted to a
// view's base, so only the shape strides apply (NDArray::getOffset minus the view offset).
LongType relativeElementOffset(LongType linearIndex, int rank, const LongType* shapeOf, const LongType* stridesOf) {
  if (rank == 0) return 0;
  LongType coords[SD_MAX_RANK] = {};
  INDEX2COORDS(linearIndex, rank, shapeOf, coords);
  LongType offset = 0;
  COORDS2INDEX(rank, stridesOf, coords, offset);
  return offset;
}

// True when the relative offset of logical C-order element i is i: every axis longer than one
// has the stride of a packed C-order layout (an axis of length one always has coordinate 0, so
// its stride never contributes). Computed from the strides themselves, not from ews/order flags.
bool denseCOrderStrides(int rank, const LongType* shapeOf, const LongType* stridesOf) {
  LongType expected = 1;
  for (int axis = rank - 1; axis >= 0; --axis) {
    if (shapeOf[axis] == 1) continue;
    if (stridesOf[axis] != expected) return false;
    expected *= shapeOf[axis];
  }
  return true;
}

template <typename T>
void copyElementsAsDouble(const void* buffer, const LongType* shapeInfo, LongType length, double* out) {
  const auto* base = static_cast<const T*>(buffer);
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* stridesOf = shape::stride(shapeInfo);
  if (denseCOrderStrides(rank, shapeOf, stridesOf)) {
    for (LongType linearIndex = 0; linearIndex < length; ++linearIndex)
      out[linearIndex] = sd::sd_cast<T, double>(base[linearIndex]);
    return;
  }
  for (LongType linearIndex = 0; linearIndex < length; ++linearIndex)
    out[linearIndex] = sd::sd_cast<T, double>(base[relativeElementOffset(linearIndex, rank, shapeOf, stridesOf)]);
}

// FLOAT8 / FLOAT8_E5M2 arrays are excluded from SD_COMMON_TYPES_ALL (types.h: "targeted list
// for CUTLASS-specific .cu files only"), so neither e<double> nor the selector below covers them.
// Their storage is the one-byte FP8 code; decode it through types/float8.h's own element types
// (operator float matches the CUDA/CPU conversions exactly).
void copyFp8ElementsAsDouble(DataType dtype, const void* buffer, const LongType* shapeInfo, LongType length,
                             double* out) {
  const auto* base = static_cast<const unsigned char*>(buffer);
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* stridesOf = shape::stride(shapeInfo);
  const bool dense = denseCOrderStrides(rank, shapeOf, stridesOf);
  for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
    const unsigned char code =
        base[dense ? linearIndex : relativeElementOffset(linearIndex, rank, shapeOf, stridesOf)];
    if (dtype == DataType::FLOAT8) {
      quarter_e4m3 bits;
      bits.x = code;
      out[linearIndex] = static_cast<double>(static_cast<float>(float8_e4m3(bits)));
    } else {
      quarter_e5m2 bits;
      bits.x = code;
      out[linearIndex] = static_cast<double>(static_cast<float>(float8_e5m2(bits)));
    }
  }
}

// The inverses of copyElementsAsDouble / copyFp8ElementsAsDouble: logical C-order values stored through the
// array's own shape and strides, each the conversion a cast to the storage type performs.
template <typename T>
void storeElementsFromDouble(void* buffer, const LongType* shapeInfo, LongType length, const double* values) {
  auto* base = static_cast<T*>(buffer);
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* stridesOf = shape::stride(shapeInfo);
  const bool dense = denseCOrderStrides(rank, shapeOf, stridesOf);
  for (LongType linearIndex = 0; linearIndex < length; ++linearIndex)
    base[dense ? linearIndex : relativeElementOffset(linearIndex, rank, shapeOf, stridesOf)] =
        sd::sd_cast<double, T>(values[linearIndex]);
}

void storeFp8ElementsFromDouble(DataType dtype, void* buffer, const LongType* shapeInfo, LongType length,
                                const double* values) {
  auto* base = static_cast<unsigned char*>(buffer);
  const int rank = shape::rank(shapeInfo);
  const LongType* shapeOf = shape::shapeOf(shapeInfo);
  const LongType* stridesOf = shape::stride(shapeInfo);
  const bool dense = denseCOrderStrides(rank, shapeOf, stridesOf);
  for (LongType linearIndex = 0; linearIndex < length; ++linearIndex) {
    unsigned char& code = base[dense ? linearIndex : relativeElementOffset(linearIndex, rank, shapeOf, stridesOf)];
    if (dtype == DataType::FLOAT8) {
      float8_e4m3 element;
      element.assign(values[linearIndex]);
      code = element.data.x;
    } else {
      float8_e5m2 element;
      element.assign(values[linearIndex]);
      code = element.data.x;
    }
  }
}

// Every element of a host-current, non-string array as a double, in logical C order -- the
// elements and values e<double>(i) gives, read in one typed pass. e<double>(i) per element
// repeated the bounds check, the preparePrimaryUse/registerPrimaryUse pair and the dtype
// selector for each element (~0.23 us each), paid by every eager admission on every input of
// up to kMaxDescribedValues elements.
void hostElementsAsDouble(NDArray* array, std::vector<double>& out) {
  const LongType length = array->lengthOf();
  out.resize(static_cast<size_t>(length));
  if (length == 0) return;
  NDArray::preparePrimaryUse({}, {array});
  const void* buffer = array->buffer();
  const DataType dtype = array->dataType();
  if (dtype == DataType::FLOAT8 || dtype == DataType::FLOAT8_E5M2) {
    copyFp8ElementsAsDouble(dtype, buffer, array->shapeInfo(), length, out.data());
  } else {
    BUILD_SINGLE_SELECTOR(dtype, copyElementsAsDouble, (buffer, array->shapeInfo(), length, out.data()),
                          SD_COMMON_TYPES_ALL);
  }
  NDArray::registerPrimaryUse({}, {array});
}

// The elements of a host-current array (no device read-back: an array whose
// host copy is stale is described without values).
void readHostValues(NDArray* array, SlotOperand& operand, bool declaredShapeValue = false) {
  if (array == nullptr) return;
  const LongType length = array->isEmpty() ? 0 : array->lengthOf();
  if (length == 0) {
    // An empty array has zero elements; all zero of them are trivially known without a backing host buffer.
    operand.values.clear();
    operand.valuesKnown = true;
    return;
  }
  if (!hostCurrentValues(array)) return;
  if ((!declaredShapeValue && length > kMaxDescribedValues) || DataTypeUtils::isS(array->dataType())) return;
  hostElementsAsDouble(array, operand.values);
  operand.valuesKnown = true;
}

bool declaredShapeValueInput(const graph::NativeSlot& slot, int input, int numInputs) {
  const auto* descriptor = slot.ident.op ? slot.ident.op->getOpDescriptor() : nullptr;
  return descriptor && descriptor->declaresShapeValueInputs() &&
      descriptor->usesInputValuesForShape(input, numInputs, slot.args.numIArgs,
                                          slot.args.bArgs, slot.args.numBArgs);
}

// The op's own role for input `input` (OpDescriptor::inputRole, ADR-0166 "Input roles"); DATA for an op-less slot
// (a control-flow router forwards whole inputs).
sd::ops::InputRole declaredInputRole(const graph::NativeSlot& slot, int input, int numInputs) {
  const auto* descriptor = slot.ident.op ? slot.ident.op->getOpDescriptor() : nullptr;
  return descriptor ? descriptor->inputRole(input, numInputs, slot.args.numIArgs, slot.args.bArgs, slot.args.numBArgs)
                    : sd::ops::InputRole::DATA;
}

// A bounded integer-range proof for a keyed operand's host-current array.
// Larger declared controls retain their exact values but have no range proof.
// An empty array has no value outside any range.
void readKeyedRange(NDArray* array, SlotOperand& operand) {
  if (array == nullptr || !DataTypeUtils::isZ(array->dataType())) return;
  const LongType length = array->lengthOf();
  if (length == 0) {
    operand.keyedRangeKnown = true;
    return;
  }
  if (operand.valuesKnown && static_cast<LongType>(operand.values.size()) == length) {
    double lowest = operand.values[0];
    double highest = lowest;
    for (size_t i = 1; i < operand.values.size(); ++i) {
      if (operand.values[i] < lowest) lowest = operand.values[i];
      if (operand.values[i] > highest) highest = operand.values[i];
    }
    operand.keyedMin = lowest;
    operand.keyedMax = highest;
    operand.keyedRangeKnown = true;
    return;
  }
  if (length > kMaxDescribedValues || !hostCurrentValues(array)) return;
  std::vector<double> values;
  hostElementsAsDouble(array, values);
  double lowest = values[0];
  double highest = lowest;
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] < lowest) lowest = values[i];
    if (values[i] > highest) highest = values[i];
  }
  operand.keyedMin = lowest;
  operand.keyedMax = highest;
  operand.keyedRangeKnown = true;
}

void copySlotIdentity(const graph::NativeSlot& slot, SlotDescriptor& d) {
  d.opHash = slot.ident.opHash;
  d.legacyFamily = slot.legacy.legacyOpType;
  d.legacyOpNum = slot.legacy.legacyOpNum;
  d.opName = slot.ident.opName;
  d.iArgs.assign(slot.args.iArgs, slot.args.iArgs + slot.args.numIArgs);
  d.tArgs.assign(slot.args.tArgs, slot.args.tArgs + slot.args.numTArgs);
  d.bArgs.clear();
  for (int i = 0; i < slot.args.numBArgs; ++i) d.bArgs.push_back(slot.args.bArgs[i] ? 1 : 0);
  d.dArgs.assign(slot.args.dArgs, slot.args.dArgs + slot.args.numDArgs);
  d.sArgs.assign(slot.args.sArgs, slot.args.sArgs + slot.args.numSArgs);
  d.flags = slot.flags;
  d.fusedChain = slot.fusedChain;
  d.opTraits = slot.opTraits_;
}

// The packed-weight operand's block format, whatever the row's category: MatmulArgSpec::packedWeightFormatIArg
// names the iArg holding the ggml quant-type code; the packed operand is input 1. The FUSED_LLM ggml rows
// (ggml_qmatmul, _bp, _lora, _lora_bp) declare it as a MATMUL row would. Their RowGraph's block-decode part reads the
// container bytes (stagedRowCallPart carries the called row's own declaration), so admission asks the device to read
// the format only where a contraction reads it (RowDispatchStages.cpp's operandDeviceRejection, quantizedInputAdmitted).
void applyDeclaredQuantFormats(const KernelSpec* row, SlotDescriptor& d) {
  if (row == nullptr) return;
  const int formatIArg = row->matmulArgs.packedWeightFormatIArg;
  if (formatIArg < 0 || d.inputs.size() < 2) return;
  if (static_cast<size_t>(formatIArg) >= d.iArgs.size()) {
    d.rejection = row->name + ": packed weight format iArg " + std::to_string(formatIArg) + " is not set";
    return;
  }
  const QuantFormat format = quantFormatOfGgml(d.iArgs[static_cast<size_t>(formatIArg)]);
  if (format == QuantFormat::NONE) {
    d.rejection = row->name + ": packed weight format code " +
                  std::to_string(d.iArgs[static_cast<size_t>(formatIArg)]) + " names no ggml block format";
    return;
  }
  d.inputs[1].quantFormat = format;
}

// Apply the row's declared runtime initializers without making them constants;
// runtime operands still have their admission values cleared below. Shape and
// literal controls retain their separately declared content.
void fillDeclaredSampleOperands(const KernelSpec* row, NDArray* const* arrays, int n) {
  for (size_t operand = 0; operand < row->sampleInputValues.size(); ++operand) {
    const auto& values = row->sampleInputValues[operand];
    if (values.empty()) continue;
    if (operand >= static_cast<size_t>(n) || arrays[operand] == nullptr) {
      if (!row->compositeAlternatives.empty()) continue;
      throw std::runtime_error(row->name + ": runtime sample values do not match the bound operand shape");
    }
    NDArray* array = arrays[operand];
    if (array->lengthOf() == static_cast<LongType>(values.size())) {
      for (LongType d = 0; d < array->lengthOf(); ++d)
        writeDoubleElement(array, d, values[static_cast<size_t>(d)]);
    } else if (values.size() == 1 && array->lengthOf() > 0 && !row->compositeAlternatives.empty()) {
      for (LongType d = 0; d < array->lengthOf(); ++d) writeDoubleElement(array, d, values[0]);
    } else {
      throw std::runtime_error(row->name + ": runtime sample values do not match the bound operand shape");
    }
  }
  if (row->sourceCoordKind == SourceCoordKind::INDIRECT && row->indexMovement.dataOperand < 0 &&
      row->indexMovement.shapeOperand >= 0 && row->indexMovement.shapeOperand < n) {
    NDArray* shapeArr = arrays[row->indexMovement.shapeOperand];
    for (LongType d = 0; d < shapeArr->lengthOf(); ++d) shapeArr->p<LongType>(d, static_cast<LongType>(2));
  }
  // A row whose tArg bounds must not descend (clipbyvalue: clip_by_value.cpp requires left <= right)
  // states what a valid pair of bounds is. Its scalar-bound sample tensors hold a pair well inside
  // that -- strictly ascending, none zero -- unless the row declares their values. A fresh array holds zeros, and
  // a [0, 0] clamp is a degenerate call a vendor declines by value (no single +0/-0 tie rule):
  // the row's registration sample then declined end-to-end for a reason no real call shape has.
  if (row->tArgBoundsAscending) {
    for (size_t k = 0; k < row->scalarBoundInputs.size(); ++k) {
      const int operand = row->scalarBoundInputs[k];
      if (operand < 0 || operand >= n || arrays[operand] == nullptr) continue;
      const auto at = static_cast<size_t>(operand);
      if (at < row->sampleInputValues.size() && !row->sampleInputValues[at].empty()) continue;
      NDArray* bound = arrays[operand];
      for (LongType d = 0; d < bound->lengthOf(); ++d) writeDoubleElement(bound, d, static_cast<double>(k + 1));
    }
  }
  for (const auto& lit : row->literalIntInputs) {
    if (lit.operandIndex < 0 || lit.operandIndex >= n) continue;
    NDArray* literal = arrays[lit.operandIndex];
    for (LongType d = 0; d < literal->lengthOf() && static_cast<size_t>(d) < lit.values.size(); ++d)
      literal->p<LongType>(d, static_cast<LongType>(lit.values[static_cast<size_t>(d)]));
  }
}

// ADR-0145 case (iii), admitted: a gather / gather_nd whose index operand an op of the plan produces, on a lane
// binding device memory. The checked read records its first refused id (KernelExprEmitter: statusCode =
// KERNEL_STATUS_GATHER_INDEX / _GATHER_ND_INDEX; RowDispatchSelect keeps it iff dispatchRecordsKernelStatus), and the
// plan consumes the record at its entry, failing the execution with the producer named. The axis must be host-known:
// planKernelExprIndexRead takes the shape axis on the host. Scatter stays declined: describeScatterIndex appends
// KERNEL_STATUS_SCATTER_* but its Vulkan emission is not verified.
//
// An unsorted_segment_* reduction is admitted the same way: its program records the first id outside the classes
// (describeScatterIndex: KERNEL_STATUS_SEGMENT_IDS_RANGE; ScatterIndexTemplates.h segmentIndexProgramOf) and drops
// that row, as native's device check does (helpers/cuda/segment.cu segmentIdsCheck). The class count must be
// host-known -- it is the output's first extent, which the plan sizes before the kernel runs. A sorted segment_* stays
// declined: its extent is one past its last id (OP_TRAIT_DYNAMIC_OUTPUT_SIZE), which no host can size from ids the
// plan has not produced yet; so do the row-shaped forms, whose programs state no record.
bool deviceIndexRecordAdmitted(const DeviceProfile& device, const graph::NativeSlot& slot, const IndexCheckGuard& guard) {
  const KernelSpec* row = metaOpRow(slot);
  if (row == nullptr || !dispatchRecordsKernelStatus(device)) return false;
  if (row->sourceCoordKind != SourceCoordKind::INDIRECT) return false;
  if (guard.indexOperand < 0 || guard.indexOperand >= slot.wiring.numInputs) return false;
  if (planSourceCaseOf(slot, guard.indexOperand) != IndexCheckGuardCase::DEVICE_PRODUCED) return false;
  const IndexMovement& movement = row->indexMovement;
  if (movement.direction == IndexDirection::GATHER ||
      (movement.direction == IndexDirection::SCATTER && movement.segment == SegmentReduction::NONE))
    return guard.axisOperand < 0 || planSourceCaseOf(slot, guard.axisOperand) != IndexCheckGuardCase::DEVICE_PRODUCED;
  const bool validatedSegment = movement.segment != SegmentReduction::NONE &&
                                movement.segmentRows == SegmentRowForm::NONE &&
                                movement.keyDomain == SegmentKeyDomain::VALIDATE;
  if (!validatedSegment) return false;
  return guard.countOperand < 0 || planSourceCaseOf(slot, guard.countOperand) != IndexCheckGuardCase::DEVICE_PRODUCED;
}

// ADR-0145 case (iii): an operand the op validates on the host before it
// runs (gather / scatter checkIndices; matrix_band_part's tensor bounds)
// that an op inside the plan produces holds the PREVIOUS execution's value
// when the plan's pre-dispatch host check reads it, so no lane may run the
// slot: every lane declines it here, the one place a live slot is described.
// The KV in-place attention ops' cache position is the writers' kernel status
// record when an op of the plan produces it (CachePositionSlot.h): a lane
// binding device memory claims it (describeAttentionFamily); a host-memory
// lane cannot, so it declines and native's op body checks the position.
std::string inPlanCheckOperandRejection(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx,
                                        const KernelSpec* row) {
  const graph::NativeSlot& slot = slots[slotIdx];
  if (row != nullptr && row->category == KernelCategory::DATA_MOVEMENT &&
      row->sourceCoordKind == SourceCoordKind::INDIRECT) {
    const IndexCheckGuard indexGuard = describeIndexCheckGuard(slot);
    if (indexGuard.guardCase == IndexCheckGuardCase::DEVICE_PRODUCED &&
        !deviceIndexRecordAdmitted(device, slot, indexGuard)) {
      const std::string op = slot.ident.opName.empty() ? std::string("the op") : slot.ident.opName;
      return "ADR-0145 case (iii): " + op + " index operand is produced in-plan; no host check is possible";
    }
  }
  if (row == nullptr || row->category == KernelCategory::FUSED_ATTENTION) {
    const CachePositionGuard cachePosition = describeCachePositionGuard(slot);
    if (cachePosition.op != CachePositionOp::NONE && cachePosition.guardCase == IndexCheckGuardCase::DEVICE_PRODUCED &&
        !dispatchRecordsKernelStatus(device)) {
      const std::string op = slot.ident.opName.empty() ? std::string("the op") : slot.ident.opName;
      return "ADR-0145 case (iii): " + op +
             " cache position is produced in-plan; no host check is possible and this lane claims no kernel status record";
    }
  }
  if (metaLayoutExpansion(row) == LayoutExpansion::BAND_MASK && slot.wiring.numInputs == 3 &&
      slot.wiring.inputSourceTypes != nullptr) {
    for (int i = 1; i < 3; ++i) {
      if (slot.wiring.inputSourceTypes[i] != graph::SOURCE_OP_OUTPUT) continue;
      if (isConstantSourceAdmitted(slots, slotIdx, i)) continue;
      const std::string op = slot.ident.opName.empty() ? std::string("the op") : slot.ident.opName;
      return "ADR-0145 case (iii): " + op + " band bound operand is produced in-plan; no host check is possible";
    }
  }
  return "";
}

}  // namespace

SlotDescriptor describeSlot(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                            NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                            int numExternalInputs, const LongType* const* externalInputShapeInfos,
                            int numExternalInputShapeInfos) {
  SlotDescriptor d;
  d.device = device;
  if (slots == nullptr || slotIdx < 0 || slotIdx >= totalSlots) {
    d.rejection = "slot " + std::to_string(slotIdx) + " is outside the plan";
    return d;
  }
  const graph::NativeSlot& slot = slots[slotIdx];
  const KernelSpec* row = metaOpRow(slot);
  copySlotIdentity(slot, d);
  d.rejection = inPlanCheckOperandRejection(device, slots, slotIdx, row);
  if (!d.rejection.empty()) return d;
  PlanShapeDescription shapes(slots, totalSlots, outputSlots, totalOutputSlots, externalInputs, numExternalInputs,
                              externalInputShapeInfos, numExternalInputShapeInfos);
  // Each input's resolved shape, in wiring order: a host-shaped extent below
  // sizes its output from these for every input it reads no values from.
  std::vector<const LongType*> inputShapeInfos;
  inputShapeInfos.reserve(static_cast<size_t>(slot.wiring.numInputs));
  d.inputs.reserve(static_cast<size_t>(slot.wiring.numInputs));
  for (int i = 0; i < slot.wiring.numInputs; ++i) {
    const int src = slot.wiring.inputSourceIndices != nullptr ? slot.wiring.inputSourceIndices[i] : 0;
    const LongType* info = shapes.resolve(src);
    if (info == nullptr) {
      d.rejection = "input " + std::to_string(i) + " (source " + std::to_string(src) + ") has no recorded shape";
      return d;
    }
    inputShapeInfos.push_back(info);
    SlotOperand operand = operandOfShapeInfo(info);
    operand.id = src;
    operand.inputRole = declaredInputRole(slot, i, slot.wiring.numInputs);
    NDArray* liveArray = nullptr;
    if (src >= 0 && outputSlots != nullptr && src < totalOutputSlots) liveArray = outputSlots[src];
    if (src < 0 && externalInputs != nullptr && -(src + 1) < numExternalInputs) liveArray = externalInputs[-(src + 1)];
    if (liveArray != nullptr) operand.offset = liveArray->offset();
    // A constant source's values are fixed for the artifact, as are declared
    // shape controls after the shape pre-pass. Read only host-current arrays.
    const bool constantSource = isConstantSourceAdmitted(slots, slotIdx, i);
    // An in-plan computation whose producer is not a constant/frozen-constant slot
    // (e.g. LFM2's lm_last_begin = stack(0, actual_sequence_length - 1, 0)) can change
    // values call to call without changing output shapes or re-keying a captured segment.
    // Never read or key its runtime values here: baking them into a compiled kernel freezes
    // the compile-step value across subsequent CUDA-graph replays (LayoutContract's
    // sliceBeginInput loads runtime begin tensors on device instead).
    const bool runtimeInPlanSource = src >= 0 && !constantSource;
    const bool runtimeSliceBegin =
        runtimeInPlanSource && row != nullptr &&
        row->layoutExpansion == LayoutExpansion::SLICE &&
        row->layoutSliceArgs == LayoutSliceArgs::BEGIN_SIZE &&
        row->layoutDataInput == 0;
    const bool shapeValue = !runtimeSliceBegin && slot.hasValueDependentShape() &&
        declaredShapeValueInput(slot, i, slot.wiring.numInputs);
    // Keyed: a constant, a constant/external declared shape-value input, a constant/external
    // declared CONTROL operand (such as slice_bp/strided_slice_bp's tensor window controls),
    // or an external shape control whose values are part of the segment identity.
    const bool controlInput = !runtimeSliceBegin && operand.inputRole == sd::ops::InputRole::CONTROL;
    const bool keyed = constantSource || shapeValue || controlInput || graph::dsp::isExternalShapeControlInput(slot, i);
    if (keyed) {
      if (constantSource || shapeValue || controlInput) readHostValues(liveArray, operand, shapeValue || controlInput);
      operand.valuesKeyed = true;
      operand.valuesPending = liveArray == nullptr;
      readKeyedRange(liveArray, operand);
    }
    d.inputs.push_back(std::move(operand));
  }
  // The live arrays of the inputs, for a data-dependent extent below that reads
  // the values its guard holds on the host.
  std::vector<NDArray*> inputArrays;
  if (slot.hasDynamicOutputSize()) {
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int src = slot.wiring.inputSourceIndices != nullptr ? slot.wiring.inputSourceIndices[i] : 0;
      inputArrays.push_back(src >= 0 ? (outputSlots != nullptr && src < totalOutputSlots ? outputSlots[src] : nullptr)
                                     : (externalInputs != nullptr && -(src + 1) < numExternalInputs
                                            ? externalInputs[-(src + 1)] : nullptr));
    }
  }
  for (int k = 0; k < slot.wiring.numOutputs; ++k) {
    const int flat = slot.wiring.outputSlotIndices != nullptr ? slot.wiring.outputSlotIndices[k] : -1;
    // ADR-0144: a data-dependent output is described at the one shape its program is
    // built at -- the compaction upper bound, or a host-shaped extent (a segment
    // program: one past the last id, which no shape bounds, from the op's own shape
    // function over the operands its guard holds on the host) -- which is the shape
    // growDataDependentOutputs sizes the output to before launch. A compaction output
    // never takes its live array: before the first launch there is none, and after a
    // shrink it holds the previous execution's count, so a program described from it
    // was built for an extent the next launch does not have. A host-shaped output is
    // never shrunk: its recorded shape is the shape function's own over this
    // execution's ids (the shape pre-pass), so admission from shape records, before the
    // ids are live, describes it by that record.
    const LongType* info = nullptr;
    const bool hostShaped = hostShapesDataDependentExtent(slot);
    std::string programReason;
    if (slot.hasDynamicOutputSize())
      info = dataDependentOutputProgramShapeInfo(slot, inputArrays, inputShapeInfos, k, programReason);
    // Any other output resolves through the same precedence its consumers' inputs do
    // (planSourceShapeInfo: the live array, else the producer's cached shape), so the
    // slot writing a buffer and every slot reading it describe one layout. Preferring
    // the cache here let a producer store a c-order live buffer in its cached f-order
    // while the consumer read it as c.
    if (info == nullptr && flat >= 0) info = shapes.resolve(flat);
    if (info == nullptr && static_cast<size_t>(k) < slot.shapeCache.cachedOutputShapes.size())
      info = slot.shapeCache.cachedOutputShapes[static_cast<size_t>(k)];
    if (info == nullptr && hostShaped) {
      d.rejection = "output " + std::to_string(k) + " has no recorded shape and its host-shaped extent is "
                    "unresolved: " + programReason;
      return d;
    }
    if (info == nullptr) {
      d.rejection = "output " + std::to_string(k) + " has no recorded shape";
      return d;
    }
    SlotOperand operand = operandOfShapeInfo(info);
    operand.id = flat;
    if (flat >= 0 && outputSlots != nullptr && flat < totalOutputSlots && outputSlots[flat] != nullptr)
      operand.offset = outputSlots[flat]->offset();
    d.outputs.push_back(std::move(operand));
  }
  if (slot.wiring.optionalOutputMask != nullptr)
    d.optionalOutputs.assign(slot.wiring.optionalOutputMask, slot.wiring.optionalOutputMask + slot.wiring.numOutputs);
  if (row != nullptr && row->tadSlotMoves) {
    std::vector<NDArray*> arrays;
    for (int i = 0; i < slot.wiring.numInputs; ++i) {
      const int src = slot.wiring.inputSourceIndices != nullptr ? slot.wiring.inputSourceIndices[i] : 0;
      arrays.push_back(src >= 0 ? (outputSlots != nullptr && src < totalOutputSlots ? outputSlots[src] : nullptr)
                               : (externalInputs != nullptr && -(src + 1) < numExternalInputs
                                      ? externalInputs[-(src + 1)] : nullptr));
    }
    describeSameInputViews(d, arrays);
  }
  applyDeclaredQuantFormats(row, d);
  return d;
}

bool buildSlotDescKeyFast(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx,
                          int totalSlots, const LongType* const* externalInputShapeInfos,
                          int numExternalInputShapeInfos, bool runtimeCompilationAllowed,
                          const std::string& runtimeArtifactDirectory,
                          const std::string& artifactOutputDirectory, std::string& keyOut,
                          NDArray* const* liveOutputSlots, int numLiveOutputSlots,
                          const LongType* externalInputOffsets) {
  if (slots == nullptr || slotIdx < 0 || slotIdx >= totalSlots) return false;
  const graph::NativeSlot& slot = slots[slotIdx];
  if (slot.ident.opName == "fused_elementwise_chain" || slot.flags.ltEpilogueType != 0 ||
      slot.flags.ltEpilogueMember != 0) {
    return false;
  }
  if (slot.hasDynamicOutputSize() || slot.hasValueDependentShape()) return false;
  const int numIn = slot.wiring.numInputs;
  const int numOut = slot.wiring.numOutputs;
  if (numIn < 0 || numOut < 0 || numIn + numOut > 64) return false;
  const KernelSpec* row = metaOpRow(slot);
  if (row != nullptr && row->tadSlotMoves) return false;
  if ((row == nullptr || row->category == KernelCategory::DATA_MOVEMENT ||
       row->category == KernelCategory::FUSED_ATTENTION ||
       metaLayoutExpansion(row) == LayoutExpansion::BAND_MASK) &&
      !inPlanCheckOperandRejection(device, slots, slotIdx, row).empty()) {
    return false;
  }

  QuantFormat input1QuantFormat = QuantFormat::NONE;
  if (row != nullptr && row->matmulArgs.packedWeightFormatIArg >= 0 && numIn >= 2) {
    const int formatIArg = row->matmulArgs.packedWeightFormatIArg;
    if (slot.args.iArgs == nullptr || formatIArg >= slot.args.numIArgs) return false;
    input1QuantFormat = quantFormatOfGgml(slot.args.iArgs[formatIArg]);
    if (input1QuantFormat == QuantFormat::NONE) return false;
  }

  PlanShapeDescription shapes(slots, totalSlots, const_cast<NDArray**>(liveOutputSlots),
                              numLiveOutputSlots, nullptr, 0,
                              externalInputShapeInfos, numExternalInputShapeInfos);
  int inSrc[64];
  const LongType* inInfo[64];
  sd::ops::InputRole inRole[64];
  for (int i = 0; i < numIn; ++i) {
    const int src = slot.wiring.inputSourceIndices != nullptr ? slot.wiring.inputSourceIndices[i] : 0;
    if (src >= 0 && liveOutputSlots != nullptr && src < numLiveOutputSlots &&
        liveOutputSlots[src] != nullptr && liveOutputSlots[src]->offset() != 0) {
      return false;
    }
    if (src < 0 && externalInputOffsets != nullptr && -(src + 1) < numExternalInputShapeInfos &&
        externalInputOffsets[-(src + 1)] != 0) {
      return false;
    }
    const LongType* info = shapes.resolve(src);
    if (info == nullptr) return false;
    const sd::ops::InputRole role = declaredInputRole(slot, i, numIn);
    const bool constantSource = isConstantSourceAdmitted(slots, slotIdx, i);
    const bool runtimeInPlanSource = src >= 0 && !constantSource;
    const bool runtimeSliceBegin =
        runtimeInPlanSource && row != nullptr &&
        row->layoutExpansion == LayoutExpansion::SLICE &&
        row->layoutSliceArgs == LayoutSliceArgs::BEGIN_SIZE &&
        row->layoutDataInput == 0;
    const bool controlInput = !runtimeSliceBegin && role == sd::ops::InputRole::CONTROL;
    if (constantSource || controlInput || graph::dsp::isExternalShapeControlInput(slot, i)) {
      return false;
    }
    inSrc[i] = src;
    inInfo[i] = info;
    inRole[i] = role;
  }
  int outFlat[64];
  const LongType* outInfo[64];
  for (int k = 0; k < numOut; ++k) {
    const int flat = slot.wiring.outputSlotIndices != nullptr ? slot.wiring.outputSlotIndices[k] : -1;
    if (flat >= 0 && liveOutputSlots != nullptr && flat < numLiveOutputSlots &&
        liveOutputSlots[flat] != nullptr && liveOutputSlots[flat]->offset() != 0) {
      return false;
    }
    const LongType* info = flat >= 0 ? shapes.resolve(flat) : nullptr;
    if (info == nullptr && static_cast<size_t>(k) < slot.shapeCache.cachedOutputShapes.size()) {
      info = slot.shapeCache.cachedOutputShapes[static_cast<size_t>(k)];
    }
    if (info == nullptr) return false;
    outFlat[k] = flat;
    outInfo[k] = info;
  }

  // Exact byte-for-byte encoding matching RowDispatchBackend.cpp::buildLaneSlotDescKey.
  // Stage all ~60-100 small POD/shape/stride appends into a stack buffer so typical slots
  // perform ONE keyOut.assign() instead of ~90 out-of-line std::string::append calls.
  char stackBuf[2048];
  size_t stackPos = 0;
  bool flushed = false;
  auto flushBuf = [&]() {
    if (stackPos > 0) {
      if (!flushed) {
        keyOut.assign(stackBuf, stackPos);
        flushed = true;
      } else {
        keyOut.append(stackBuf, stackPos);
      }
      stackPos = 0;
    }
  };
  auto appendBytes = [&](const void* ptr, size_t n) {
    if (n == 0) return;
    if (stackPos + n <= sizeof(stackBuf)) {
      std::memcpy(stackBuf + stackPos, ptr, n);
      stackPos += n;
      return;
    }
    flushBuf();
    if (n <= sizeof(stackBuf)) {
      std::memcpy(stackBuf, ptr, n);
      stackPos = n;
    } else if (!flushed) {
      keyOut.assign(static_cast<const char*>(ptr), n);
      flushed = true;
    } else {
      keyOut.append(static_cast<const char*>(ptr), n);
    }
  };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  auto appendStr = [&](const std::string& str) {
    const size_t n = str.size();
    appendPod(n);
    if (n > 0) appendBytes(str.data(), n);
  };
  LongType seenIds[64];
  int numSeen = 0;
  auto internId = [&](LongType id) -> int {
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i;
    if (numSeen >= 64) return -1;
    seenIds[numSeen] = id;
    return numSeen++;
  };
  auto appendOperand = [&](LongType id, sd::ops::InputRole inputRole, const LongType* info,
                           QuantFormat quantFormat) -> bool {
    const int cid = internId(id);
    if (cid < 0) return false;
    const OperandRole role = OperandRole::DATA;
    const DataType type = ArrayOptions::dataType(info);
    const DataType liveType = DataType::UNKNOWN;
    const char order = shape::order(info);
    const bool flaggedEmpty = shape::isEmptyConst(info);
    const int rank = shape::rank(info);
    const size_t nRank = rank > 0 ? static_cast<size_t>(rank) : 0;
    const bool falseVal = false;
    const size_t zeroSize = 0;
    appendPod(cid);
    appendPod(role);
    appendPod(inputRole);
    appendPod(type);
    appendPod(liveType);
    appendPod(order);
    appendPod(quantFormat);
    appendPod(flaggedEmpty);
    appendPod(nRank);
    if (nRank > 0) appendBytes(shape::shapeOf(info), nRank * sizeof(LongType));
    appendPod(nRank);
    if (nRank > 0) appendBytes(shape::stride(info), nRank * sizeof(LongType));
    appendPod(falseVal);  // valuesKnown
    appendPod(falseVal);  // valuesKeyed
    appendPod(falseVal);  // valuesPending
    appendPod(zeroSize);  // values.size()
    appendPod(falseVal);  // keyedRangeKnown
    return true;
  };

  const KernelSpec* resolvedRowNull = nullptr;
  appendPod(slot.ident.opHash);
  appendPod(slot.legacy.legacyOpType);
  appendPod(slot.legacy.legacyOpNum);
  appendPod(resolvedRowNull);
  appendPod(slot.opTraits_);
  appendStr(slot.ident.opName);
  appendPod(slot.flags.isCustomOp);
  appendPod(slot.flags.inPlaceFused);
  appendPod(slot.flags.inPlaceFusedInputIdx);
  appendPod(slot.flags.ltEpilogueType);
  appendPod(slot.flags.ltEpilogueMember);
  appendPod(slot.flags.priorOutputInputs);
  appendPod(slot.flags.structuralIArgCount);
  const size_t nOpt = slot.wiring.optionalOutputMask != nullptr ? static_cast<size_t>(numOut) : 0;
  appendPod(nOpt);
  for (size_t k = 0; k < nOpt; ++k) {
    const uint8_t optByte = static_cast<uint8_t>(slot.wiring.optionalOutputMask[k]);
    appendPod(optByte);
  }
  const size_t nSame = 0;
  appendPod(nSame);
  const size_t nI = slot.args.numIArgs > 0 ? static_cast<size_t>(slot.args.numIArgs) : 0;
  appendPod(nI);
  if (nI > 0) appendBytes(slot.args.iArgs, nI * sizeof(LongType));
  const size_t nT = slot.args.numTArgs > 0 ? static_cast<size_t>(slot.args.numTArgs) : 0;
  appendPod(nT);
  for (size_t i = 0; i < nT; ++i) appendDouble(slot.args.tArgs[i]);
  const size_t nB = slot.args.numBArgs > 0 ? static_cast<size_t>(slot.args.numBArgs) : 0;
  appendPod(nB);
  for (size_t i = 0; i < nB; ++i) {
    const uint8_t b = slot.args.bArgs[i] ? 1 : 0;
    appendPod(b);
  }
  const size_t nD = slot.args.numDArgs > 0 ? static_cast<size_t>(slot.args.numDArgs) : 0;
  appendPod(nD);
  if (nD > 0) appendBytes(slot.args.dArgs, nD * sizeof(DataType));
  const size_t nS = slot.args.numSArgs > 0 ? static_cast<size_t>(slot.args.numSArgs) : 0;
  appendPod(nS);
  for (size_t i = 0; i < nS; ++i) appendStr(slot.args.sArgs[i]);
  const size_t nInSize = static_cast<size_t>(numIn);
  appendPod(nInSize);
  for (int i = 0; i < numIn; ++i) {
    if (!appendOperand(static_cast<LongType>(inSrc[i]), inRole[i], inInfo[i],
                       i == 1 ? input1QuantFormat : QuantFormat::NONE)) {
      return false;
    }
  }
  const size_t nOutSize = static_cast<size_t>(numOut);
  appendPod(nOutSize);
  for (int k = 0; k < numOut; ++k) {
    if (!appendOperand(static_cast<LongType>(outFlat[k]), sd::ops::InputRole::DATA, outInfo[k],
                       QuantFormat::NONE)) {
      return false;
    }
  }
  appendPod(runtimeCompilationAllowed);
  appendStr(runtimeArtifactDirectory);
  appendStr(artifactOutputDirectory);
  flushBuf();
  if (!flushed) keyOut.clear();
  return true;
}

void beginBuildSegmentsShapeMemo(const graph::NativeSlot* slots) {
  BuildSegmentsShapeMemo& memo = rowDispatchDescribeTls().shapeMemo;
  if (memo.depth == 0 || memo.slots != slots) {
    memo.clearAll();
    memo.slots = slots;
  }
  ++memo.depth;
  g_activeBuildSegmentsShapeMemoCount.fetch_add(1, std::memory_order_relaxed);
}

void endBuildSegmentsShapeMemo() {
  if (g_activeBuildSegmentsShapeMemoCount.load(std::memory_order_relaxed) <= 0) return;
  BuildSegmentsShapeMemo& memo = rowDispatchDescribeTls().shapeMemo;
  if (memo.depth > 0) {
    --memo.depth;
    g_activeBuildSegmentsShapeMemoCount.fetch_sub(1, std::memory_order_relaxed);
    if (memo.depth == 0) {
      memo.clearAll();
    }
  }
}

void clearBuildSegmentsShapeMemoResolved() {
  if (g_activeBuildSegmentsShapeMemoCount.load(std::memory_order_relaxed) <= 0) return;
  BuildSegmentsShapeMemo& memo = rowDispatchDescribeTls().shapeMemo;
  if (memo.depth > 0) {
    memo.resolvedShapesNoLive.clear();
    memo.resolvedShapesWithLive.clear();
  }
}

// describeBoundSlot over the outputs' shapeInfos: `outputInfoOf(k)` is output k's shapeInfo, or nullptr for an
// unbound output. Nothing of an output but its shapeInfo is read, so a described sample (DescribedSampleStorage
// below) passes its outputs' shapeInfos without materializing the arrays.
template <typename OutputInfoOf>
static SlotDescriptor describeBoundOperands(const DeviceProfile& device, const graph::NativeSlot& slot,
                                            NDArray* const* inputs, int numInputs, int numOutputs,
                                            const OutputInfoOf& outputInfoOf) {
  SlotDescriptor d;
  d.device = device;
  copySlotIdentity(slot, d);
  for (int i = 0; i < numInputs; ++i) {
    if (inputs == nullptr) {
      d.rejection = "bound input " + std::to_string(i) + " is null";
      return d;
    }
    if (inputs[i] == nullptr) {
      // Optional null gap in a bound OpContext (e.g. onnx_multi_head_attention with absent attn_bias):
      // keep later inputs at their declared positions by pushing an absent empty SlotOperand with a
      // valid placeholder dtype so device storage validation passes while empty() remains true.
      SlotOperand absent;
      absent.type = DataType::FLOAT32;
      absent.flaggedEmpty = true;
      absent.inputRole = declaredInputRole(slot, i, numInputs);
      d.inputs.push_back(std::move(absent));
      continue;
    }
    SlotOperand operand = operandOfShapeInfo(inputs[i]->shapeInfo());
    operand.offset = inputs[i]->offset();
    operand.inputRole = declaredInputRole(slot, i, numInputs);
    // An eager invocation owns its operands. Capture small host-current values
    // and complete declared controls, matching the plan-side shape-value identity.
    // A SOURCE_PLACEHOLDER operand is data an executor's cached artifact must not
    // depend on (resolveDelegationCall's invocation): only a declared control's
    // values are described, as describeSlot reads a non-constant source's values
    // only when it is a declared shape-value input. A value-baked operand
    // (ADR-0159) is read from its array by valueBakedCacheKeySuffix /
    // resolveValueBakedClamp, never from this description.
    const bool shapeValue = declaredShapeValueInput(slot, i, numInputs);
    const bool controlInput = operand.inputRole == sd::ops::InputRole::CONTROL;
    const bool placeholder =
        slot.wiring.inputSourceTypes != nullptr && slot.wiring.inputSourceTypes[i] == graph::SOURCE_PLACEHOLDER;
    if (!placeholder || shapeValue || controlInput) readHostValues(inputs[i], operand, shapeValue || controlInput);
    d.inputs.push_back(std::move(operand));
  }
  for (int k = 0; k < numOutputs; ++k) {
    const LongType* outputInfo = outputInfoOf(k);
    if (outputInfo == nullptr) {
      d.rejection = "bound output " + std::to_string(k) + " is null";
      return d;
    }
    d.outputs.push_back(operandOfShapeInfo(outputInfo));
  }
  // The same per-output demand describeSlot carries: a plan slot run through an eager
  // executor (slot-by-slot warmup) binds the plan's payload-less placeholder for an
  // output the compiler elided, and admission must elide it too (ADR-0141). An eager
  // invocation's own slot records that placeholder in its mask (EagerDispatch.cpp,
  // bindEagerElidedOutputs).
  if (slot.wiring.optionalOutputMask != nullptr && numOutputs == slot.wiring.numOutputs)
    d.optionalOutputs.assign(slot.wiring.optionalOutputMask, slot.wiring.optionalOutputMask + numOutputs);
  if (const KernelSpec* row = metaOpRow(slot); row != nullptr && row->tadSlotMoves)
    describeSameInputViews(d, std::vector<NDArray*>(inputs, inputs + numInputs));
  applyDeclaredQuantFormats(metaOpRow(slot), d);
  return d;
}

SlotDescriptor describeBoundSlot(const DeviceProfile& device, const graph::NativeSlot& slot, NDArray* const* inputs,
                                 int numInputs, NDArray* const* outputs, int numOutputs) {
  SlotDescriptor d = describeBoundOperands(device, slot, inputs, numInputs, numOutputs, [&](int k) -> const LongType* {
    return outputs == nullptr || outputs[k] == nullptr ? nullptr : outputs[k]->shapeInfo();
  });
  if (outputs != nullptr && d.rejection.empty()) {
    for (int k = 0; k < numOutputs && static_cast<size_t>(k) < d.outputs.size(); ++k) {
      if (outputs[k] != nullptr) d.outputs[static_cast<size_t>(k)].offset = outputs[k]->offset();
    }
  }
  return d;
}

RowSampleInstance::~RowSampleInstance() {
  for (NDArray* array : inputs) delete array;
  for (NDArray* array : outputs) delete array;
  for (LongType* info : ownedShapeInfos) delete[] info;
}

RowGraphProbeInstance::~RowGraphProbeInstance() {
  for (NDArray* a : inputs) delete a;
  for (NDArray* a : outputs) delete a;
}

namespace {

// ---------------------------------------------------------------------------
// The storage of a sample that is only described (describeRowSample).
//
// A description reads the sample's descriptor and drops the sample. Built on fresh storage, every input took a new
// DataBuffer (NDArray's allocating constructor, NDArray.hXX:689-782) and every output one more, so each (row, dtype)
// description allocated and freed a buffer per operand: about 93k DataBuffers in the CPU-MLIR provider's walk inside
// the process's first helper lookup (eagerRowsAdmittedOnLane), enough to wrap the diagnostic ring. A described
// sample's inputs borrow pooled buffers instead, and its outputs are never materialized: describeBoundOperands reads
// an output's shapeInfo only.
//
// Every row still runs its own shape function over real input arrays: many shape functions read input NDArrays, not
// only their shapeInfo (INPUT_VARIABLE). A borrowed buffer is indistinguishable from a fresh one for every read a
// description makes:
//  - bytes: it is created by the call the allocating constructor makes (NDArray.hXX:775) and reset on every
//    check-out by the same setToZeroBuffers() (:779), before the row's declared operand fills write it;
//  - host/device currency: that reset is the buffer's newest content write on every backend. On CPU the primary is
//    always current. On CUDA and Vulkan setToZeroBuffers ends in writeSpecial() (DataBuffer.cu's
//    setToZeroBuffers), so isPrimaryActual() is false and isSpecialActual() true, exactly what a fresh buffer's
//    constructor stamp plus the same reset leave; hostCurrentValues (ConstantSourceInput.cpp) answers as for a fresh
//    buffer;
//  - identity: one buffer per input position, at offset 0, never shared by two inputs, so describeSameInputViews
//    pairs nothing a fresh sample does not pair;
//  - device: the key carries the describing thread's current device, the device a fresh buffer takes.
// A buffer is checked out for one description and returned after it. A nested or concurrent description asking for
// the same key gets another buffer: no two descriptions ever touch one buffer.
class DescribedSampleStoragePool {
 public:
  // (input position, dtype, bytes, device)
  using Key = std::tuple<int, int, LongType, int>;

  // An idle buffer of `key`, or a new one. Not yet reset: the caller records the borrow first, so a reset that
  // throws still returns the buffer.
  DataBuffer* checkOut(const Key& key) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto idle = idle_.find(key);
      if (idle != idle_.end() && !idle->second.empty()) {
        DataBuffer* buffer = idle->second.back();
        idle->second.pop_back();
        return buffer;
      }
    }
    // The buffer NDArray's allocating constructor makes for this input (NDArray.hXX:775), never workspace-owned
    // (describeRowSample keeps fresh storage under a workspace-bound default context).
    // On Vulkan, DescribedSampleStorage only serves host-side shape functions and host value reads (never GPU
    // kernels); using host-only primary storage avoids thousands of Vulkan device allocations, vkCmdFillBuffer
    // submissions, and GPU->host syncToPrimary stalls during KernelSpec registration and probe description.
#if defined(SD_VULKAN)
    DataBuffer* buffer = new DataBuffer(static_cast<void*>(nullptr), static_cast<void*>(nullptr),
                                        static_cast<size_t>(std::get<2>(key)),
                                        static_cast<DataType>(std::get<1>(key)), false, false, nullptr);
    buffer->allocatePrimary();
#else
    DataBuffer* buffer = new DataBuffer(std::get<2>(key), static_cast<DataType>(std::get<1>(key)), nullptr);
#endif
    size_t entries = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      entries = ++entries_;
    }
    DSP_DIAG(MEMORY,
             "DESCRIBE_SAMPLE_POOL new buffer: db=%p position=%d dtype=%d bytes=%lld device=%d entries=%zu",
             (void*)buffer, std::get<0>(key), std::get<1>(key), static_cast<long long>(std::get<2>(key)),
             std::get<3>(key), entries);
    return buffer;
  }

  void checkIn(const Key& key, DataBuffer* buffer) {
    // A description writes no string payload, so its buffer keeps the length its key names. One whose length
    // changed is no longer the buffer a fresh sample of this key holds: it leaves the pool.
    if (static_cast<LongType>(buffer->getLenInBytes()) != std::get<2>(key)) {
      DSP_DIAG(MEMORY, "DESCRIBE_SAMPLE_POOL retired resized buffer: db=%p position=%d bytes=%lld now=%lld",
               (void*)buffer, std::get<0>(key), static_cast<long long>(std::get<2>(key)),
               static_cast<long long>(buffer->getLenInBytes()));
      delete buffer;
      std::lock_guard<std::mutex> lock(mutex_);
      --entries_;
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    idle_[key].push_back(buffer);
  }

 private:
  std::mutex mutex_;
  std::map<Key, std::vector<DataBuffer*>> idle_;
  size_t entries_ = 0;
};

DescribedSampleStoragePool& describedSampleStoragePool() {
  // INTENTIONALLY NEVER FREED -- do not add a destructor, a static instance or a shutdown release.
  // Pooled buffers may own device storage. A static pool's destructor would run at static destruction, after the
  // CUDA context and the DeallocatorService are torn down, and its cudaFree would be the pipeline-close teardown
  // crash class. So neither the pool nor a pooled buffer is ever destroyed: their storage returns with the process.
  // The buffers are native-only (never wrapped for Java), so no Java deallocator tracks them. Growth is bounded:
  // per key, at most one buffer per description holding that key at once (one per concurrent describing thread;
  // a description never describes again), over the catalog's fixed (position, dtype, bytes, device) keys.
  static auto* pool = new DescribedSampleStoragePool();
  return *pool;
}

// The shapeInfo NDArray's allocating constructor gives an array built on `info` (NDArray.hXX:713-745, copyStrides
// false): the same extents rebuilt at `dtype`, dense C order for a string dtype.
LongType* freshArrayShapeInfo(DataType dtype, LongType* info) {
  const bool stringStorage = DataTypeUtils::isS(dtype) || DataTypeUtils::isS(ArrayOptions::dataType(info));
  return ShapeBuilders::createShapeInfo(dtype, stringStorage ? 'c' : shape::order(info), shape::rank(info),
                                        shape::shapeOf(info), nullptr, false);
}

// One description's borrowed storage. Declared before the RowSampleInstance it serves, so the instance's arrays
// (which borrow, never own, these buffers) are gone before the buffers return to the pool.
class DescribedSampleStorage {
 public:
  // The shapeInfos of the sample's outputs, as fresh output arrays would hold them (owned by the instance's
  // ownedShapeInfos).
  std::vector<const LongType*> outputInfos;

  DescribedSampleStorage() = default;
  DescribedSampleStorage(const DescribedSampleStorage&) = delete;
  DescribedSampleStorage& operator=(const DescribedSampleStorage&) = delete;
  ~DescribedSampleStorage() {
    for (const auto& entry : borrowed_) describedSampleStoragePool().checkIn(entry.first, entry.second);
  }

  // Input `position` of the sample, on `arrayInfo` (freshArrayShapeInfo). An empty shape holds no storage, as the
  // allocating constructor gives it none.
  NDArray* input(int position, LongType* arrayInfo, LaunchContext* launch) {
    const LongType length = shape::length(arrayInfo);
    if (shape::isEmptyConst(arrayInfo) || length == 0)
      return new NDArray(static_cast<DataBuffer*>(nullptr), arrayInfo, launch, 0, false);
    // NDArray.hXX's freshBufferBytes: a string dtype stores its zeroed offset header, any other dtype its elements.
    const DataType stored = ArrayOptions::dataType(arrayInfo);
    const LongType bytes = DataTypeUtils::isS(stored)
                               ? ShapeUtils::stringBufferHeaderRequirements(length)
                               : length * static_cast<LongType>(DataTypeUtils::sizeOf(stored));
    const DescribedSampleStoragePool::Key key{position, static_cast<int>(stored), bytes,
                                              AffinityManager::currentDeviceId()};
    DataBuffer* buffer = describedSampleStoragePool().checkOut(key);
    borrowed_.emplace_back(key, buffer);
    // The allocating constructor's nullify (NDArray.hXX:779), on every check-out.
#if defined(SD_VULKAN)
    if (buffer->primary() == nullptr) buffer->allocatePrimary();
    if (buffer->primary() != nullptr && bytes > 0) std::memset(buffer->primary(), 0, static_cast<size_t>(bytes));
    buffer->writePrimary();
#else
    buffer->setToZeroBuffers();
#endif
    return new NDArray(buffer, arrayInfo, launch, 0, false);
  }

 private:
  std::vector<std::pair<DescribedSampleStoragePool::Key, DataBuffer*>> borrowed_;
};

}  // namespace

// The native half of a row's sample: the probe slot, its input arrays, and the outputs
// native's own shape function allocates for them -- the exact call native runs, built
// without any dispatch or admission. Returns the shape-level rejection (empty when native's
// shape function accepts the sample); `n` receives the input count.
// `operandType`, when given, types that one input position as stated instead
// of the type the sweep derives for it from `dtype` (OperandTypeSample.h).
// `fill`, when given, writes the inputs' data after the declared operand values and before the
// op's shape function sizes the outputs (SampleInputFill, DelegationValueSweep.h).
// `described`, when given, builds the sample on borrowed storage for a description (DescribedSampleStorage): its
// inputs borrow pooled buffers and its outputs are only shapeInfos, in `described->outputInfos`, with
// `instance.outputs` left empty.
static std::string buildNativeSampleCall(const KernelSpec& row, DataType dtype, const ProbeExtents& extents,
                                         RowSampleInstance& instance, int& n,
                                         const OperandTypeOverride* operandType = nullptr,
                                         const SampleInputFill* fill = nullptr,
                                         DescribedSampleStorage* described = nullptr,
                                         NativeSampleCallIdentity* earlyRejectCall = nullptr,
                                         bool* earlyRejected = nullptr);

// buildRowSampleInstance with buildNativeSampleCall's optional operand type and input fill.
static void buildTypedRowSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                        const ProbeExtents& extents, const OperandTypeOverride* operandType,
                                        RowSampleInstance& instance, const SampleInputFill* fill = nullptr,
                                        DescribedSampleStorage* described = nullptr) {
  // `instance` is caller-owned and already default-constructed (never
  // heap-allocated: RowSampleInstance embeds a NativeSlot, which deletes all
  // four special members). Filled in place here, so the caller's own scope
  // gives it RAII cleanup on every path, exceptions included.
  int n = 0;
  const std::string rejection =
      buildNativeSampleCall(row, dtype, extents, instance, n, operandType, fill, described);
  std::vector<NDArray*>& inputs = instance.inputs;
  std::vector<NDArray*>& outputs = instance.outputs;
  // A described sample has no output arrays: its outputs are the shapeInfos fresh output arrays would hold.
  SlotDescriptor d =
      described != nullptr
          ? describeBoundOperands(device, instance.slot, inputs.data(), n,
                                  static_cast<int>(described->outputInfos.size()),
                                  [&](int k) -> const LongType* {
                                    return described->outputInfos[static_cast<size_t>(k)];
                                  })
          : describeBoundSlot(device, instance.slot, inputs.data(), n, outputs.data(),
                              static_cast<int>(outputs.size()));
  if (d.rejection.empty()) d.rejection = rejection;
  // The sample is a live plan's instance, not an eager call: only a declared
  // value operand (a graph constant or an external shape control) is keyed
  // with its values; every other operand is runtime data whose values no
  // admission knows (kernelCoverageSampleOperandSource).
  for (size_t i = 0; i < d.inputs.size(); ++i) {
    SlotOperand& operand = d.inputs[i];
    if (kernelCoverageSampleOperandSource(&row, static_cast<int>(i)) == SampleOperandSource::RUNTIME) {
      operand.values.clear();
      operand.valuesKnown = false;
      continue;
    }
    operand.valuesKeyed = true;
    if (DataTypeUtils::isZ(operand.type) && operand.valuesKnown) {
      operand.keyedRangeKnown = true;
      if (!operand.values.empty()) {
        operand.keyedMin = *std::min_element(operand.values.begin(), operand.values.end());
        operand.keyedMax = *std::max_element(operand.values.begin(), operand.values.end());
      }
    }
  }
  instance.descriptor = std::move(d);
  instance.rejection = rejection;
}

void buildRowSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                            const ProbeExtents& extents, RowSampleInstance& instance) {
  buildTypedRowSampleInstance(row, dtype, device, extents, nullptr, instance);
}

// A slot's frozen I/T/B arguments as the vectors an FP8 legalization policy reads
// (OpDescriptor::fp8LegalizationFor, through LegalizedOutputAdmission.h).
struct SlotPolicyArguments {
  std::vector<LongType> iArgs;
  std::vector<double> tArgs;
  std::vector<bool> bArgs;
};

template <typename Args>
static SlotPolicyArguments slotPolicyArguments(const Args& args) {
  SlotPolicyArguments out;
  if (args.iArgs != nullptr) out.iArgs.assign(args.iArgs, args.iArgs + args.numIArgs);
  if (args.tArgs != nullptr) out.tArgs.assign(args.tArgs, args.tArgs + args.numTArgs);
  if (args.bArgs != nullptr) out.bArgs.assign(args.bArgs, args.bArgs + args.numBArgs);
  return out;
}

// DeclarableOp::validateDataTypes' two checks, on the call native itself would get: every
// input type against the op descriptor, every output type against the descriptor's output
// rule -- including an FP8 input or output a legalized op admits by its call's mode
// (LegalizedOutputAdmission.h). True for a sample no declarable op backs (a legacy identity
// has no descriptor).
static bool nativeValidatesSampleTypes(const RowSampleInstance& instance, int n,
                                       const DescribedSampleStorage* described = nullptr) {
  sd::ops::DeclarableOp* op = instance.slot.ident.op;
  if (op == nullptr || op->getOpDescriptor() == nullptr) return true;
  sd::ops::OpDescriptor& descriptor = *op->getOpDescriptor();
  std::vector<DataType> inputTypes;
  for (int i = 0; i < n; ++i) inputTypes.push_back(instance.inputs[static_cast<size_t>(i)]->dataType());
  std::vector<DataType> outputTypes;
  if (described != nullptr) {
    for (const LongType* info : described->outputInfos) outputTypes.push_back(ArrayOptions::dataType(info));
  } else {
    for (auto* output : instance.outputs) outputTypes.push_back(output->dataType());
  }
  const SlotPolicyArguments args = slotPolicyArguments(instance.slot.args);
  for (int i = 0; i < n; ++i) {
    const DataType type = inputTypes[static_cast<size_t>(i)];
    if (sd::ops::admitInputDataType(descriptor, i, type, inputTypes, static_cast<int>(args.iArgs.size()), args.bArgs) !=
            sd::ops::InputDataTypeAdmission::ADMITTED ||
        !sd::ops::admitLegalizedInputDataType(descriptor, i, type, inputTypes, &outputTypes, args.iArgs, args.tArgs,
                                              args.bArgs))
      return false;
  }
  for (size_t k = 0; k < outputTypes.size(); ++k) {
    const DataType type = outputTypes[k];
    const DataType sameModeInput = inputTypes.empty() ? type : inputTypes[0];
    if (sd::ops::admitLegalizedOutputDataType(descriptor, static_cast<int>(k), type, sameModeInput, inputTypes,
                                              outputTypes, args.iArgs, args.tArgs, args.bArgs) !=
        sd::ops::OutputDataTypeAdmission::ADMITTED)
      return false;
  }
  return true;
}

// The call `instance` makes of native (RuntimeOracleLive.h's NativeSampleCallIdentity): its op, every slot argument
// and each input built so far.
static NativeSampleCallIdentity nativeSampleCallIdentityOf(const RowSampleInstance& instance) {
  NativeSampleCallIdentity call;
  const graph::NativeSlot& slot = instance.slot;
  sd::ops::DeclarableOp* op = slot.ident.op;
  call.opHash = op != nullptr && op->getOpDescriptor() != nullptr ? op->getOpDescriptor()->getHash() : 0;
  call.legacyOpType = slot.legacy.legacyOpType;
  call.legacyOpNum = slot.legacy.legacyOpNum;
  const graph::SlotArgs& args = slot.args;
  for (int k = 0; k < args.numIArgs; ++k) call.iArgs.push_back(args.iArgs[k]);
  for (int k = 0; k < args.numTArgs; ++k) {
    uint64_t bits = 0;
    std::memcpy(&bits, &args.tArgs[k], sizeof(bits));
    call.tArgBits.push_back(bits);
  }
  for (int k = 0; k < args.numBArgs; ++k) call.bArgs.push_back(args.bArgs[k] ? 1 : 0);
  for (int k = 0; k < args.numDArgs; ++k) call.dArgs.push_back(args.dArgs[k]);
  for (int k = 0; k < args.numSArgs; ++k) call.sArgs.push_back(args.sArgs[k]);
  for (NDArray* input : instance.inputs) {
    if (input == nullptr) {
      call.inputTypes.push_back(DataType::UNKNOWN);
      call.inputShapes.emplace_back();
      continue;
    }
    call.inputTypes.push_back(input->dataType());
    const LongType* info = input->shapeInfo();
    call.inputShapes.emplace_back(shape::shapeOf(info), shape::shapeOf(info) + shape::rank(info));
  }
  return call;
}

// The live answer of the nativeRowSampleOutputType oracle (RuntimeOracleLive.h).
DataType evaluateNativeRowSampleOutputType(const KernelSpec& row, DataType dtype, NativeSampleCallIdentity& call) {
  const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
  bool usePool = LaunchContext::defaultContext()->getWorkspace() == nullptr;
#if defined(SD_CUDA)
  if (DebugHelper::inCaptureRegion()) usePool = false;
#endif
  if (usePool) {
    DescribedSampleStorage storage;  // outlives the instance: its arrays go before their buffers return
    RowSampleInstance instance;
    int n = 0;
    bool built = false;
    bool earlyRejected = false;
    try {
      // The probe asks native a question; an exception is its answer, not the caller's error.
      const ErrorContextProbeGuard callerError;
      built = buildNativeSampleCall(row, dtype, ProbeExtents{}, instance, n, nullptr, nullptr, &storage,
                                    &call, &earlyRejected)
                  .empty();
    } catch (const std::exception&) {
      built = false;
    }
    // The call native was asked, whatever it answered: the oracle's query names it.
    if (!earlyRejected) call = nativeSampleCallIdentityOf(instance);
    if (!built) return DataType::UNKNOWN;
    const DataType written =
        storage.outputInfos.empty() ? dtype : ArrayOptions::dataType(storage.outputInfos[0]);
    return nativeValidatesSampleTypes(instance, n, &storage) ? written : DataType::UNKNOWN;
  }
  RowSampleInstance instance;
  int n = 0;
  bool built = false;
  try {
    // The probe asks native a question; an exception is its answer, not the caller's error.
    const ErrorContextProbeGuard callerError;
    built = buildNativeSampleCall(row, dtype, ProbeExtents{}, instance, n).empty();
  } catch (const std::exception&) {
    built = false;
  }
  // The call native was asked, whatever it answered: the oracle's query names it.
  call = nativeSampleCallIdentityOf(instance);
  if (!built) return DataType::UNKNOWN;
  const DataType written = instance.outputs.empty() ? dtype : instance.outputs[0]->dataType();
  return nativeValidatesSampleTypes(instance, n) ? written : DataType::UNKNOWN;
}

// KernelSpec::sampleOperandRelations over a sample's filled inputs: each unit of a relation's operand that the relation
// selects takes its `of` operand's value plus the offset, computed in double and stored at the operand's own type
// through the cast every sample fill applies. Element k of a unit reads element 0 of a FIRST_ELEMENT `of`, else the
// same element of an `of` as long as the operand, else (whole slices) element k of an `of` one slice long; any other
// length is refused naming the row, never broadcast or wrapped.
static void applySampleOperandRelations(const KernelSpec& row, NDArray* const* inputs, int n) {
  for (const SampleOperandRelation& relation : row.sampleOperandRelations) {
    const std::string which = row.name + ": sampleOperandRelation " + std::to_string(relation.operand) + " <- " +
                              std::to_string(relation.of);
    if (relation.operand < 0 || relation.operand >= n || relation.of < 0 || relation.of >= n ||
        inputs[relation.operand] == nullptr || inputs[relation.of] == nullptr)
      throw std::runtime_error(which + " names an operand the sample does not build");
    NDArray* target = inputs[relation.operand];
    NDArray* source = inputs[relation.of];
    const DataType storage = target->dataType();
    if (DataTypeUtils::isS(storage) || DataTypeUtils::isS(source->dataType()))
      throw std::runtime_error(which + " relates a string operand");
    const LongType length = target->lengthOf();
    if (length == 0) continue;
    std::vector<double> targetValues;
    std::vector<double> sourceValues;
    hostElementsAsDouble(target, targetValues);
    hostElementsAsDouble(source, sourceValues);
    const LongType sourceLength = static_cast<LongType>(sourceValues.size());
    LongType units = length;
    LongType unitLength = 1;
    if (relation.wholeSlices) {
      if (target->rankOf() < 1 || target->sizeAt(0) <= 0)
        throw std::runtime_error(which + " relates whole slices of an operand with no leading axis");
      units = target->sizeAt(0);
      unitLength = length / units;
    }
    const bool firstElement = static_cast<size_t>(relation.of) < row.alignments.size() &&
                              row.alignments[static_cast<size_t>(relation.of)] == KernelOperandAlignment::FIRST_ELEMENT;
    const bool sameLength = sourceLength == length;
    if (firstElement ? sourceLength < 1 : !sameLength && !(relation.wholeSlices && sourceLength == unitLength))
      throw std::runtime_error(which + ": operand " + std::to_string(relation.of) + " holds " +
                               std::to_string(sourceLength) + " elements, not the operand's " + std::to_string(length) +
                               (relation.wholeSlices ? " nor one slice's " + std::to_string(unitLength) : std::string()) +
                               ", and is not read at its first element");
    for (LongType unit = relation.phase; unit < units; unit += relation.period) {
      for (LongType k = 0; k < unitLength; ++k) {
        const LongType index = unit * unitLength + k;
        const LongType from = firstElement ? 0 : sameLength ? index : k;
        targetValues[static_cast<size_t>(index)] = sourceValues[static_cast<size_t>(from)] + relation.offset;
      }
    }
    NDArray::preparePrimaryUse({target}, {});
    if (storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2) {
      storeFp8ElementsFromDouble(storage, target->buffer(), target->shapeInfo(), length, targetValues.data());
    } else {
      BUILD_SINGLE_SELECTOR(storage, storeElementsFromDouble,
                            (target->buffer(), target->shapeInfo(), length, targetValues.data()), SD_COMMON_TYPES_ALL);
    }
    NDArray::registerPrimaryUse({target});
  }
}

static std::string buildNativeSampleCall(const KernelSpec& row, DataType dtype, const ProbeExtents& extents,
                                         RowSampleInstance& instance, int& n,
                                         const OperandTypeOverride* operandType, const SampleInputFill* fill,
                                         DescribedSampleStorage* described,
                                         NativeSampleCallIdentity* earlyRejectCall,
                                         bool* earlyRejected) {
  buildKernelCoverageProbeSlot(&row, instance.slot);
  // A row whose DArgs select its output type (KernelSpec::sampleDTypeArgumentCount: tri, sequence_mask) has output 0
  // as its dtype cell (kernelCoverageDtypeCell), so each DArg binds the census dtype: the sample is the call a caller
  // makes for that cell, never native's default output type probed in every cell.
  if (row.sampleDTypeArgumentCount > 0) {
    delete[] instance.slot.args.dArgs;
    instance.slot.args.dArgs = new DataType[row.sampleDTypeArgumentCount];
    for (int k = 0; k < row.sampleDTypeArgumentCount; ++k) instance.slot.args.dArgs[k] = dtype;
    instance.slot.args.numDArgs = row.sampleDTypeArgumentCount;
  }
  // A census key of a free-dArg output row (KernelLaneCoverage.cpp's coverageKeysOf) requests output 0's type through
  // D_ARG(0), as a caller does: native's shape function types output 0 from it, and native's descriptor judges the
  // call (nativeValidatesSampleTypes). Any further DArg the probe slot states is kept.
  if (operandType != nullptr && operandType->outputDArg != DataType::UNKNOWN) {
    if (row.sampleDTypeArgumentCount > 0) {
      const std::string message = "row '" + row.name + "' binds its DArgs to the census dtype, so no output DArg (" +
                                  DataTypeUtils::asString(operandType->outputDArg) + ") can be set on its sample";
      THROW_EXCEPTION(message.c_str());
    }
    if (instance.slot.args.dArgs == nullptr || instance.slot.args.numDArgs < 1) {
      delete[] instance.slot.args.dArgs;
      instance.slot.args.dArgs = new DataType[1];
      instance.slot.args.numDArgs = 1;
    }
    instance.slot.args.dArgs[0] = operandType->outputDArg;
  }
  // The probe slot carries an AXIS_TAD row's dimensions at the default
  // extents; these extents size the operand along their own.
  const std::vector<LongType> tadDims = kernelCoverageAxisTadDims(&row, extents);
  if (!tadDims.empty()) {
    delete[] instance.slot.args.iArgs;
    instance.slot.args.iArgs = new LongType[tadDims.size()];
    std::copy(tadDims.begin(), tadDims.end(), instance.slot.args.iArgs);
    instance.slot.args.numIArgs = static_cast<int>(tadDims.size());
  }
  instance.slot.opTraits_ =
      instance.slot.ident.op != nullptr ? instance.slot.ident.op->getOpDescriptor()->getTraits64() : row.traits;
  n = instance.slot.wiring.numInputs;
  int m = instance.slot.wiring.numOutputs;
  const std::vector<LongType> uniformShape(static_cast<size_t>(kernelCoverageProbeIndexSpaceRank(&row)), 1);
  auto types = kernelCoverageProbeInputTypes(&row, dtype, n);
  for (const auto& lit : row.literalIntInputs)
    if (lit.operandIndex >= 0 && lit.operandIndex < n) types[static_cast<size_t>(lit.operandIndex)] = lit.dtype;
  // The operand-dtype census retypes one position. Applied after the row's literal operand
  // types: a literal fixes that operand's contents for the sample, and a real call may pass
  // the same contents at another integer width.
  if (operandType != nullptr && operandType->operand >= 0 && operandType->operand < n)
    types[static_cast<size_t>(operandType->operand)] = operandType->type;
  auto operandShapes = kernelCoverageProbeInputShapes(&row, n, extents);
  // A resize row at an integer-factor upscale (ProbeExtents::resizeUpscale): the sample's iArgs 0 / 1 are the
  // target height and width, here the sampled image's own spatial extents times the factor. The row's shape
  // function then sizes its output for them, like for the declared 6x5 target.
  if (extents.resizeUpscale > 0 && instance.slot.args.numIArgs >= 2 && !operandShapes.empty() &&
      operandShapes[0].size() == 4) {
    instance.slot.args.iArgs[0] = operandShapes[0][1] * extents.resizeUpscale;
    instance.slot.args.iArgs[1] = operandShapes[0][2] * extents.resizeUpscale;
  }
  // A reinterpret to a wider element regroups the input's trailing axis into one output element:
  // that axis must be the width ratio (bitcast.cpp's shape function; LayoutContract's "exact
  // trailing byte-width dimension"). The sample of such a call -- a census retyping the target
  // (outputTypeArgumentOf, the operand-dtype census) -- carries that axis after the sampled
  // shape, so it is a call native accepts and its output keeps the sampled index space. At the
  // row's plain shape every widening probe was a call native refuses, printing its REQUIRE_TRUE.
  if (row.layoutReinterpret && n >= 1 && instance.slot.args.numIArgs >= 1 && !operandShapes.empty()) {
    const DataType target = DataTypeUtils::fromInt(static_cast<int>(instance.slot.args.iArgs[0]));
    const DataType source = types[0];
    if (target != DataType::UNKNOWN && source != DataType::UNKNOWN) {
      const auto inputSize = DataTypeUtils::sizeOf(source);
      const auto outputSize = DataTypeUtils::sizeOf(target);
      if (inputSize > 0 && inputSize < outputSize)
        operandShapes[0].push_back(static_cast<LongType>(outputSize / inputSize));
    }
  }

  // Fast-path for oracle-only type probes (evaluateNativeRowSampleOutputType): check the op
  // descriptor's input dtype admission BEFORE allocating ShapeInfos, NDArrays, DataBuffers, or
  // running sample fills. When rejected, populate earlyRejectCall with the exact same identity
  // nativeSampleCallIdentityOf(instance) would emit so catalogEmissionOracleTape() is bit-exact.
  if (earlyRejectCall != nullptr && instance.slot.ident.op != nullptr) {
    if (sd::ops::OpDescriptor* inputDescriptor = instance.slot.ident.op->getOpDescriptor()) {
      std::string earlyWhy;
      const SlotPolicyArguments callArgs = slotPolicyArguments(instance.slot.args);
      for (int i = 0; i < n && earlyWhy.empty(); ++i) {
        const DataType type = types[static_cast<size_t>(i)];
        if (sd::ops::admitInputDataType(*inputDescriptor, i, type, types,
                                        static_cast<int>(callArgs.iArgs.size()), callArgs.bArgs) !=
            sd::ops::InputDataTypeAdmission::ADMITTED)
          earlyWhy = row.name + ": native reads input " + std::to_string(i) + " typed " +
                     DataTypeUtils::asString(type) + " as numbers (STRING_READ_AS_NUMBER)";
        else if (!sd::ops::admitLegalizedInputDataType(*inputDescriptor, i, type, types, nullptr,
                                                       callArgs.iArgs, callArgs.tArgs, callArgs.bArgs))
          earlyWhy = row.name + ": native's op descriptor does not admit input " + std::to_string(i) + " typed " +
                     DataTypeUtils::asString(type);
      }
      if (!earlyWhy.empty()) {
        *earlyRejectCall = nativeSampleCallIdentityOf(instance);
        earlyRejectCall->inputTypes.reserve(static_cast<size_t>(n));
        earlyRejectCall->inputShapes.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
          earlyRejectCall->inputTypes.push_back(types[static_cast<size_t>(i)]);
          earlyRejectCall->inputShapes.push_back(
              static_cast<size_t>(i) < operandShapes.size() ? operandShapes[static_cast<size_t>(i)] : uniformShape);
        }
        if (earlyRejected != nullptr) *earlyRejected = true;
        return earlyWhy;
      }
    }
  }

  std::vector<NDArray*>& inputs = instance.inputs;
  std::vector<NDArray*>& outputs = instance.outputs;
  std::vector<LongType*>& owned = instance.ownedShapeInfos;
  ShapeList inShapes;
  LaunchContext* launch = LaunchContext::defaultContext();
  for (int i = 0; i < n; ++i) {
    const std::vector<LongType>& shape =
        static_cast<size_t>(i) < operandShapes.size() ? operandShapes[static_cast<size_t>(i)] : uniformShape;
    LongType* info = ShapeBuilders::createShapeInfo(types[static_cast<size_t>(i)], 'c', shape);
    owned.push_back(info);
    if (described != nullptr) {
      LongType* arrayInfo = freshArrayShapeInfo(types[static_cast<size_t>(i)], info);
      owned.push_back(arrayInfo);
      inputs.push_back(described->input(i, arrayInfo, launch));
    } else {
      inputs.push_back(new NDArray(info, types[static_cast<size_t>(i)], false, launch, true));
    }
    inShapes.push_back(info);
  }
  fillDeclaredSampleOperands(&row, inputs.data(), n);
  // The caller's data, before the shape function below: a shape that reads input values is sized
  // for the data the sample runs on.
  if (fill != nullptr && *fill) (*fill)(inputs);
  // The row's declared equal operand parts, over whatever the fills above wrote.
  applySampleOperandRelations(row, inputs.data(), n);

  std::string rejection;
  std::vector<std::pair<DataType, std::vector<LongType>>> outputShapes;
  if (instance.slot.ident.op != nullptr) {
    const int declaredOutputs = m;
    // ADR-0169 decision 2. Two families of body-less plan-level op have NO static output shapes by design, so native's
    // shape function is not a source of the sample's outputs and the row is not rejected for it: a list op (ADR-0152,
    // the list is a plan handle: DeclarableListOp::calculateOutputShape throws "should never be called") and a logic
    // op (a GraphExecutioner placeholder: LogicOp::calculateOutputShape returns no shapes). Each is a LIST / CONTROL
    // row whose every lane verdict is NATIVE_DEFERRED, so its sample carries the one nominal output a lane's cell
    // needs, exactly as for an identity with no declarable op below. The exception is confined to those rows and to
    // those two answers: every other op, and every other row category, keeps native's own shape function, and a
    // CONTROL / HOST_EFFECT row whose shape function throws or returns the wrong count is still an invalid sample.
    bool noStaticOutputShapes = false;
    const auto runShapeFunction = [&]() {
      rejection.clear();
      outputShapes.clear();
      m = declaredOutputs;
      noStaticOutputShapes = false;
      Context ctx(1);
      for (int i = 0; i < n; ++i) ctx.setInputArray(i, inputs[static_cast<size_t>(i)]);
      if (ctx.fastpath_in().size() < static_cast<size_t>(n)) ctx.fastpath_in().resize(static_cast<size_t>(n), nullptr);
      graph::setSlotArguments(ctx, instance.slot.args, instance.slot.legacy.legacyOpType);
      ctx.setShapeFunctionOverride(false);
      ShapeList* shapeList = nullptr;
      const bool listHandle = row.category == KernelCategory::LIST && instance.slot.isListOp();
      if (!listHandle) {
        try {
          // The shape function's exception is the sample's rejection, returned as text. Its
          // THROW_EXCEPTION already wrote that text to the thread's error reference, which the
          // Java executioner reports against whatever call this probe runs inside (the delegation
          // registration walk, inside the first eager op of a process): the guard puts the
          // caller's state back.
          const ErrorContextProbeGuard callerError;
          shapeList = instance.slot.ident.op->calculateOutputShape(&inShapes, ctx);
        } catch (std::exception& e) {
          rejection = std::string("the row's native shape function rejects its sample instance: ") + e.what();
        }
      }
      noStaticOutputShapes =
          rejection.empty() && (listHandle || (row.category == KernelCategory::CONTROL && shapeList != nullptr &&
                                                shapeList->size() == 0));
      if (noStaticOutputShapes) {
        for (int k = 0; k < m; ++k) outputShapes.emplace_back(kernelCoverageProbeOutputType(&row, dtype), uniformShape);
        delete shapeList;
        return;
      }
      // A row that declares no outputs has the op's own output count.
      if (rejection.empty() && shapeList != nullptr && row.outputs.empty() && shapeList->size() > 0)
        m = shapeList->size();
      if (rejection.empty() && (shapeList == nullptr || static_cast<int>(shapeList->size()) != m))
        rejection = row.name + ": the native shape function returned " +
                    std::to_string(shapeList == nullptr ? 0 : static_cast<int>(shapeList->size())) +
                    " output shape(s), the row declares " + std::to_string(m);
      if (rejection.empty()) {
        for (int k = 0; k < m; ++k) {
          const LongType* outInfo = shapeList->at(static_cast<size_t>(k));
          const int rank = shape::rank(outInfo);
          std::vector<LongType> shape(shape::shapeOf(outInfo), shape::shapeOf(outInfo) + rank);
          outputShapes.emplace_back(ArrayOptions::dataType(outInfo), shape);
        }
      }
      delete shapeList;
    };
    // An input type the op's own descriptor does not admit makes this a call
    // native rejects (DeclarableOp::validateDataTypes' input check, the same
    // predicate nativeValidatesSampleTypes applies) whatever its shape function
    // returns. The shape function is not asked about such a call: one whose
    // REQUIRE_TRUE restates the dtype rule (rms_norm, fused_layer_norm) printed
    // an "Error at" line per dtype for every native-mask probe of the row.
    // An FP8 input of a legalized op is admitted by its carrier (LegalizedOutputAdmission.h). The outputs are not typed
    // before the shape function, so every mode the op may take must admit it.
    if (sd::ops::OpDescriptor* inputDescriptor = instance.slot.ident.op->getOpDescriptor()) {
      std::vector<DataType> callInputTypes;
      for (int i = 0; i < n; ++i) callInputTypes.push_back(inputs[static_cast<size_t>(i)]->dataType());
      const SlotPolicyArguments callArgs = slotPolicyArguments(instance.slot.args);
      for (int i = 0; i < n && rejection.empty(); ++i) {
        const DataType type = callInputTypes[static_cast<size_t>(i)];
        if (sd::ops::admitInputDataType(*inputDescriptor, i, type, callInputTypes,
                                        static_cast<int>(callArgs.iArgs.size()), callArgs.bArgs) !=
            sd::ops::InputDataTypeAdmission::ADMITTED)
          rejection = row.name + ": native reads input " + std::to_string(i) + " typed " +
                      DataTypeUtils::asString(type) + " as numbers (STRING_READ_AS_NUMBER)";
        else if (!sd::ops::admitLegalizedInputDataType(*inputDescriptor, i, type, callInputTypes, nullptr,
                                                       callArgs.iArgs, callArgs.tArgs, callArgs.bArgs))
          rejection = row.name + ": native's op descriptor does not admit input " + std::to_string(i) + " typed " +
                      DataTypeUtils::asString(type);
      }
    }
    if (rejection.empty()) runShapeFunction();
    // An output the shape function types as one its own descriptor rejects (Log1p over an
    // integer x: the default output takes x's type, the descriptor admits only floats) is
    // selected by its D-arg, as a native caller does: each output native rejects takes the
    // type native's descriptor admits (the widened floating type, else the first it allows),
    // and the shape function runs once more. An op whose shape function ignores D-args still
    // returns the rejected type, so the call stays one native rejects.
    sd::ops::OpDescriptor* descriptor = instance.slot.ident.op->getOpDescriptor();
    if (rejection.empty() && !noStaticOutputShapes && descriptor != nullptr && !descriptor->isSameMode() &&
        instance.slot.args.numDArgs == 0) {
      std::vector<DataType> inputTypes;
      for (int i = 0; i < n; ++i) inputTypes.push_back(inputs[static_cast<size_t>(i)]->dataType());
      std::vector<DataType> selected;
      bool needsSelection = false;
      std::vector<DataType> shapedTypes;
      for (const auto& shaped : outputShapes) shapedTypes.push_back(shaped.first);
      const SlotPolicyArguments args = slotPolicyArguments(instance.slot.args);
      for (int k = 0; k < static_cast<int>(outputShapes.size()); ++k) {
        DataType type = outputShapes[static_cast<size_t>(k)].first;
        const DataType sameModeInput = inputTypes.empty() ? type : inputTypes[0];
        if (sd::ops::admitLegalizedOutputDataType(*descriptor, k, type, sameModeInput, inputTypes, shapedTypes,
                                                  args.iArgs, args.tArgs, args.bArgs) !=
            sd::ops::OutputDataTypeAdmission::ADMITTED) {
          const DataType floating = DataTypeUtils::pickFloatingType(type);
          if (descriptor->checkOutputMatch(k, floating)) {
            type = floating;
          } else {
            for (const auto& bit : kernelDTypeBitNames()) {
              const DataType candidate = kernelDTypeBitToDataType(bit.first);
              if (candidate != DataType::UNKNOWN && descriptor->checkOutputMatch(k, candidate)) {
                type = candidate;
                break;
              }
            }
          }
          needsSelection = true;
        }
        selected.push_back(type);
      }
      if (needsSelection) {
        delete[] instance.slot.args.dArgs;
        instance.slot.args.dArgs = new DataType[selected.size()];
        std::copy(selected.begin(), selected.end(), instance.slot.args.dArgs);
        instance.slot.args.numDArgs = static_cast<int>(selected.size());
        runShapeFunction();
      }
    }
  } else if (!row.sampleOutputShapes.empty()) {
    // No declarable op, and the row states its outputs: a transient RowGraph composition row
    // (KernelPrimitiveLaneProbe.cpp's ROWGRAPH family). One shape per real output, the rule
    // buildRowGraphProbeInstance applies to the same graph on the reference lane: each at its stated type
    // (KernelSpec::sampleOutputTypes), else at the probe dtype.
    for (size_t k = 0; k < row.sampleOutputShapes.size(); ++k) {
      const auto& shape = row.sampleOutputShapes[k];
      const DataType type = k < row.sampleOutputTypes.size() && row.sampleOutputTypes[k] != DataType::UNKNOWN
                                ? row.sampleOutputTypes[k]
                                : dtype;
      outputShapes.emplace_back(type, std::vector<LongType>(shape.begin(), shape.end()));
    }
  } else {
    // No declarable op (a legacy identity). A shape-preserving legacy family
    // (transform/scalar/pairwise/broadcast, scan) writes input 0's shape, at
    // input 0's own sample shape; any other family (reductions, index
    // reductions, generators) keeps the uniform index-space shape.
    bool shapePreserving = false;
    switch (row.category) {
      case KernelCategory::UNARY_ELEMENTWISE:
      case KernelCategory::BINARY_ELEMENTWISE:
      case KernelCategory::TERNARY_ELEMENTWISE:
      case KernelCategory::COMPARISON:
      case KernelCategory::LOGICAL:
      case KernelCategory::IDENTITY:
      case KernelCategory::SCAN:
        shapePreserving = true;
        break;
      case KernelCategory::CONSTANT_GENERATION:
        // A legacy random row takes native's own rule, the one
        // LegacyRandomOp::calculateOutputShape applies: an op whose native ABI
        // requires x as DATA (describeRandomGenerationOperands: readsX with
        // requiredInputs > 0 -- choice's source, the dropout family's input,
        // the merge operands) writes a copy of x's shape; every other generator
        // takes input 0 only as a shape vector and keeps the uniform
        // index-space shape. Naming the kinds here instead (dropout, alpha
        // dropout) left choice and the merges with a sample shape native never
        // produces. A CONSTANT_GENERATION row outside the legacy random family
        // has no such ABI and keeps the dropout-kind rule.
        if (row.legacyFamily == graph::LEGACY_RANDOM) {
          const auto operands = describeRandomGenerationOperands(row.legacyOpNum);
          shapePreserving = operands.has_value() && operands->readsX && operands->requiredInputs > 0;
        } else {
          shapePreserving = row.constantGenRngKind == ConstantGenRngKind::DROPOUT ||
                            row.constantGenRngKind == ConstantGenRngKind::ALPHA_DROPOUT;
        }
        break;
      default:
        break;
    }
    std::vector<LongType> outputShape =
        shapePreserving && n > 0 && !operandShapes.empty() ? operandShapes[0] : uniformShape;
    // A declared SourceCoordKind::INDIRECT + IndexMovement GATHER-direction row (no
    // declarable op backs it either -- e.g. a transient TensorOp-isolation row) is never
    // shape-preserving and never the uniform index-space shape: its real output is the
    // row's own index-read geometry (table[:axis] + indices + table[axis+1:], or the tuple
    // form). Ask describeIndexReadProgram/indexReadOutputShape -- the SAME authority every
    // real dispatch validates an index-read sample's output against (IndexReadProgram.h) --
    // instead of a parallel guess here. The probe outputShape passed in is a deliberate
    // placeholder: only the geometry fields (table/index shape, axis, tuple depth) that
    // describeIndexReadProgram resolves before it ever looks at that placeholder are used,
    // via indexReadOutputShape, so this never depends on the placeholder matching anything.
    // A row whose geometry cannot be resolved this way (missing/non-integral index operand,
    // unresolvable axis) keeps the shapePreserving/uniform fallback above. SCATTER direction
    // is left untouched: its output takes the data/shape operand's own geometry, admitted
    // through a separate describer (describeScatterIndex/describeScatterUpdate) this probe
    // path does not exercise.
    if (row.sourceCoordKind == SourceCoordKind::INDIRECT && row.indexMovement.direction == IndexDirection::GATHER) {
      const IndexReadProgram probe = describeIndexReadProgram(
          &row, operandShapes, types, std::vector<LongType>{}, kernelCoverageProbeOutputType(&row, dtype),
          instance.slot.args.iArgs, instance.slot.args.numIArgs, indexReadHasAxisTensor(&row, n));
      if (const auto expected = indexReadOutputShape(probe)) outputShape = *expected;
    }
    // An einsum-contraction row with no declarable op behind it (a transient TensorOp::CONTRACT
    // isolation row) is likewise neither shape-preserving nor index-space shaped: its output is
    // the equation's output subscript over the sample operands' label extents. The einsum op's
    // own shape rule (helpers::einsumOutputShape, the function the einsum declarable op's shape
    // function uses) is the authority, applied to the row's declared sample equation; the
    // uniform index-space placeholder made the einsum planner decline the sample as "einsum
    // output rank differs from its subscript".
    if (row.einsumContraction && !row.sampleStringArgs.empty()) {
      std::vector<const LongType*> einsumInputs;
      einsumInputs.reserve(static_cast<size_t>(inShapes.size()));
      for (int i = 0; i < inShapes.size(); ++i) einsumInputs.push_back(inShapes.at(i));
      try {
        outputShape = ops::helpers::einsumOutputShape(row.sampleStringArgs[0], einsumInputs);
      } catch (const std::exception& e) {
        rejection = row.name + ": the einsum shape rule rejects the row's own sample equation '" +
                    row.sampleStringArgs[0] + "' over its sample operands: " + e.what();
      }
    }
    for (int k = 0; k < m; ++k) outputShapes.emplace_back(kernelCoverageProbeOutputType(&row, dtype), outputShape);
  }
  if (rejection.empty() && instance.slot.ident.op != nullptr &&
      (!row.sampleOutputShapes.empty() || !row.sampleOutputTypes.empty()))
    rejection = row.name + ": sampleOutputShapes is for a row with no declarable op; native's shape function sizes "
                           "this row's outputs";
  bool allEmpty = !outputShapes.empty();
  for (const auto& shape : outputShapes) {
    LongType elements = 1;
    for (LongType extent : shape.second) elements *= extent;
    allEmpty = allEmpty && elements == 0;
  }
  if (rejection.empty() && allEmpty)
    rejection = row.name + ": every output of the sample instance is empty, which proves no emission";
  for (const auto& shape : outputShapes) {
    LongType* info = ShapeBuilders::createShapeInfo(shape.first, 'c', shape.second);
    owned.push_back(info);
    if (described != nullptr) {
      LongType* arrayInfo = freshArrayShapeInfo(shape.first, info);
      owned.push_back(arrayInfo);
      described->outputInfos.push_back(arrayInfo);
    } else {
      outputs.push_back(new NDArray(info, shape.first, false, launch, true));
    }
  }
  const int newNumOutputs = static_cast<int>(outputShapes.size());
  if (instance.slot.wiring.outputSlotIndices == nullptr || instance.slot.wiring.numOutputs != newNumOutputs) {
    delete[] instance.slot.wiring.outputSlotIndices;
    instance.slot.wiring.outputSlotIndices = newNumOutputs > 0 ? new int[newNumOutputs] : nullptr;
    for (int k = 0; k < newNumOutputs; ++k) instance.slot.wiring.outputSlotIndices[k] = k;
  }
  instance.slot.wiring.numOutputs = newNumOutputs;
  return rejection;
}

namespace {

// The first field in which two descriptors of one row's sample differ, as "<field> fresh=<a> described=<b>".
struct FirstDivergence {
  std::string text;
  void note(const std::string& field, const std::string& fresh, const std::string& described) {
    if (text.empty()) text = field + " fresh=" + fresh + " described=" + described;
  }
  void number(const std::string& field, long long fresh, long long described) {
    if (fresh != described) note(field, std::to_string(fresh), std::to_string(described));
  }
};

std::string renderLongs(const std::vector<LongType>& values) {
  std::string text = "[";
  for (size_t i = 0; i < values.size(); ++i) text += (i ? "," : "") + std::to_string(values[i]);
  return text + "]";
}

std::string renderDoubles(const std::vector<double>& values) {
  std::string text = "[";
  char buffer[40];
  for (size_t i = 0; i < values.size(); ++i) {
    std::snprintf(buffer, sizeof(buffer), "%.17g", values[i]);
    text += (i ? "," : "") + std::string(buffer);
  }
  return text + "]";
}

std::string renderBytes(const std::vector<uint8_t>& values) {
  std::string text = "[";
  for (size_t i = 0; i < values.size(); ++i) text += (i ? "," : "") + std::to_string(static_cast<int>(values[i]));
  return text + "]";
}

// Bitwise, so a NaN equals itself and +0 differs from -0.
bool sameBits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
bool sameBits(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

void compareOperands(FirstDivergence& out, const std::string& where, const SlotOperand& a, const SlotOperand& b) {
  out.number(where + ".role", static_cast<int>(a.role), static_cast<int>(b.role));
  if (a.type != b.type) out.note(where + ".type", DataTypeUtils::asString(a.type), DataTypeUtils::asString(b.type));
  if (a.shape != b.shape) out.note(where + ".shape", renderLongs(a.shape), renderLongs(b.shape));
  if (a.strides != b.strides) out.note(where + ".strides", renderLongs(a.strides), renderLongs(b.strides));
  out.number(where + ".order", a.order, b.order);
  out.number(where + ".quantFormat", static_cast<int>(a.quantFormat), static_cast<int>(b.quantFormat));
  out.number(where + ".valuesKnown", a.valuesKnown, b.valuesKnown);
  if (!sameBits(a.values, b.values)) out.note(where + ".values", renderDoubles(a.values), renderDoubles(b.values));
  out.number(where + ".valuesKeyed", a.valuesKeyed, b.valuesKeyed);
  out.number(where + ".valuesPending", a.valuesPending, b.valuesPending);
  out.number(where + ".keyedRangeKnown", a.keyedRangeKnown, b.keyedRangeKnown);
  if (!sameBits(a.keyedMin, b.keyedMin))
    out.note(where + ".keyedMin", renderDoubles({a.keyedMin}), renderDoubles({b.keyedMin}));
  if (!sameBits(a.keyedMax, b.keyedMax))
    out.note(where + ".keyedMax", renderDoubles({a.keyedMax}), renderDoubles({b.keyedMax}));
  out.number(where + ".id", a.id, b.id);
  out.number(where + ".flaggedEmpty", a.flaggedEmpty, b.flaggedEmpty);
  if (a.liveType != b.liveType)
    out.note(where + ".liveType", DataTypeUtils::asString(a.liveType), DataTypeUtils::asString(b.liveType));
}

// Every field a description derives from the sample's arrays, and every plain field besides. Not compared:
// flags.ltEpilogue, device and compilation. Both descriptors copy them, before any array exists, from the same probe
// slot (copySlotIdentity) or from the caller's DeviceProfile and the standalone default.
std::string sampleDescriptorDivergence(const SlotDescriptor& a, const SlotDescriptor& b) {
  FirstDivergence out;
  out.number("opHash", a.opHash, b.opHash);
  out.number("legacyFamily", a.legacyFamily, b.legacyFamily);
  out.number("legacyOpNum", a.legacyOpNum, b.legacyOpNum);
  if (a.opName != b.opName) out.note("opName", a.opName, b.opName);
  if (a.resolvedRow != b.resolvedRow) out.note("resolvedRow", a.resolvedRow ? "set" : "null", b.resolvedRow ? "set" : "null");
  out.number("inputs.size", static_cast<long long>(a.inputs.size()), static_cast<long long>(b.inputs.size()));
  for (size_t i = 0; i < a.inputs.size() && i < b.inputs.size(); ++i)
    compareOperands(out, "inputs[" + std::to_string(i) + "]", a.inputs[i], b.inputs[i]);
  out.number("outputs.size", static_cast<long long>(a.outputs.size()), static_cast<long long>(b.outputs.size()));
  for (size_t k = 0; k < a.outputs.size() && k < b.outputs.size(); ++k)
    compareOperands(out, "outputs[" + std::to_string(k) + "]", a.outputs[k], b.outputs[k]);
  if (a.optionalOutputs != b.optionalOutputs)
    out.note("optionalOutputs", renderBytes(a.optionalOutputs), renderBytes(b.optionalOutputs));
  if (a.sameInputViews != b.sameInputViews)
    out.note("sameInputViews", std::to_string(a.sameInputViews.size()) + " pairs",
             std::to_string(b.sameInputViews.size()) + " pairs");
  if (a.iArgs != b.iArgs) out.note("iArgs", renderLongs(a.iArgs), renderLongs(b.iArgs));
  if (!sameBits(a.tArgs, b.tArgs)) out.note("tArgs", renderDoubles(a.tArgs), renderDoubles(b.tArgs));
  if (a.bArgs != b.bArgs) out.note("bArgs", renderBytes(a.bArgs), renderBytes(b.bArgs));
  out.number("dArgs.size", static_cast<long long>(a.dArgs.size()), static_cast<long long>(b.dArgs.size()));
  for (size_t k = 0; k < a.dArgs.size() && k < b.dArgs.size(); ++k)
    if (a.dArgs[k] != b.dArgs[k])
      out.note("dArgs[" + std::to_string(k) + "]", DataTypeUtils::asString(a.dArgs[k]),
               DataTypeUtils::asString(b.dArgs[k]));
  out.number("sArgs.size", static_cast<long long>(a.sArgs.size()), static_cast<long long>(b.sArgs.size()));
  for (size_t k = 0; k < a.sArgs.size() && k < b.sArgs.size(); ++k)
    if (a.sArgs[k] != b.sArgs[k]) out.note("sArgs[" + std::to_string(k) + "]", a.sArgs[k], b.sArgs[k]);
  if (a.opTraits != b.opTraits)
    out.note("opTraits", std::to_string(a.opTraits), std::to_string(b.opTraits));
  out.number("flags.outputShapeDependsOnInputValues", a.flags.outputShapeDependsOnInputValues,
             b.flags.outputShapeDependsOnInputValues);
  out.number("flags.needsIntLongSync", a.flags.needsIntLongSync, b.flags.needsIntLongSync);
  out.number("flags.isCustomOp", a.flags.isCustomOp, b.flags.isCustomOp);
  out.number("flags.inPlaceFused", a.flags.inPlaceFused, b.flags.inPlaceFused);
  out.number("flags.inPlaceFusedInputIdx", a.flags.inPlaceFusedInputIdx, b.flags.inPlaceFusedInputIdx);
  out.number("flags.ltEpilogueType", a.flags.ltEpilogueType, b.flags.ltEpilogueType);
  out.number("flags.ltEpilogueBiasSourceIdx", a.flags.ltEpilogueBiasSourceIdx, b.flags.ltEpilogueBiasSourceIdx);
  out.number("flags.ltEpilogueResidualSourceIdx", a.flags.ltEpilogueResidualSourceIdx,
             b.flags.ltEpilogueResidualSourceIdx);
  out.number("flags.ltEpilogueMember", a.flags.ltEpilogueMember, b.flags.ltEpilogueMember);
  out.number("flags.structuralIArgCount", a.flags.structuralIArgCount, b.flags.structuralIArgCount);
  out.number("flags.priorOutputInputs", a.flags.priorOutputInputs, b.flags.priorOutputInputs);
  out.number("flags.isDynamicShape", a.flags.isDynamicShape, b.flags.isDynamicShape);
  const graph::FusedChain& fa = a.fusedChain;
  const graph::FusedChain& fb = b.fusedChain;
  out.number("fusedChain.isFusedChainHead", fa.isFusedChainHead, fb.isFusedChainHead);
  out.number("fusedChain.fusedChainLength", fa.fusedChainLength, fb.fusedChainLength);
  for (int k = 0; k < graph::MAX_FUSED_CHAIN; ++k) {
    const std::string at = "[" + std::to_string(k) + "]";
    out.number("fusedChain.fusedChainOpCodes" + at, fa.fusedChainOpCodes[k], fb.fusedChainOpCodes[k]);
    out.number("fusedChain.fusedChainSlots" + at, fa.fusedChainSlots[k], fb.fusedChainSlots[k]);
    out.number("fusedChain.fusedChainSecondaryInputSources" + at, fa.fusedChainSecondaryInputSources[k],
               fb.fusedChainSecondaryInputSources[k]);
    out.number("fusedChain.fusedChainSecondaryPolicy" + at, fa.fusedChainSecondaryPolicy[k],
               fb.fusedChainSecondaryPolicy[k]);
    if (!sameBits(fa.fusedChainSecondaryConstant[k], fb.fusedChainSecondaryConstant[k]))
      out.note("fusedChain.fusedChainSecondaryConstant" + at, renderDoubles({fa.fusedChainSecondaryConstant[k]}),
               renderDoubles({fb.fusedChainSecondaryConstant[k]}));
  }
  out.number("fusedChain.fusedChainHasClip", fa.fusedChainHasClip, fb.fusedChainHasClip);
  if (!sameBits(fa.fusedChainClipMin, fb.fusedChainClipMin))
    out.note("fusedChain.fusedChainClipMin", renderDoubles({fa.fusedChainClipMin}), renderDoubles({fb.fusedChainClipMin}));
  if (!sameBits(fa.fusedChainClipMax, fb.fusedChainClipMax))
    out.note("fusedChain.fusedChainClipMax", renderDoubles({fa.fusedChainClipMax}), renderDoubles({fb.fusedChainClipMax}));
  out.number("fusedChain.isFusedChainTail", fa.isFusedChainTail, fb.isFusedChainTail);
  if (a.rejection != b.rejection) out.note("rejection", a.rejection, b.rejection);
  return out.text;
}

// VERIFY only. The category is read from the enabled mask, so debug+verbose (which turns every DSP_DIAG category
// on) does not arm it. Compares the description just built on borrowed storage with the same row's description on
// fresh storage, field by field. Emits one SAMPLE_DESCRIBE_EQUIVALENCE event per description: verdict=MATCH, or
// verdict=DIVERGE naming the first differing field and both values. A fresh build that throws where the borrowed
// one did not is a DIVERGE.
void verifyDescribedSample(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                           const ProbeExtents& extents, const SlotDescriptor& described) {
  std::string divergence;
  try {
    const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
    RowSampleInstance fresh;
    buildTypedRowSampleInstance(row, dtype, device, extents, nullptr, fresh);
    divergence = sampleDescriptorDivergence(fresh.descriptor, described);
  } catch (const std::exception& e) {
    divergence = std::string("the fresh-storage description threw: ") + e.what();
  }
  DSP_DIAG(VERIFY, "SAMPLE_DESCRIBE_EQUIVALENCE row=%s dtype=%s form=%s verdict=%s%s%s", row.name.c_str(),
           DataTypeUtils::asString(dtype).c_str(), extents.name != nullptr ? extents.name : "probe",
           divergence.empty() ? "MATCH" : "DIVERGE", divergence.empty() ? "" : " ", divergence.c_str());
}

}  // namespace

SlotDescriptor describeRowSample(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                 const ProbeExtents& extents) {
#if defined(SD_CUDA)
  // Describing a sample is registration and admission work, never part of a capture region (inCaptureRegion, the
  // region predicate for leases). A pooled buffer outlives any graph, so a memset recorded into a capture would
  // re-zero, at every replay, a buffer another description may hold; a fresh sample's memset would be baked onto
  // storage freed after the capture. Either way the caller is defective.
  if (DebugHelper::inCaptureRegion()) {
    const std::string message = "describeRowSample inside a capture region: row " + row.name + " dtype " +
                                DataTypeUtils::asString(dtype) + " form " +
                                (extents.name != nullptr ? extents.name : "probe") +
                                " (a described sample's storage must not be leased inside a CUDA graph capture)";
    THROW_EXCEPTION(message.c_str());
  }
#endif
  // A default context bound to a workspace gives a fresh sample workspace-owned buffers, which no process-lifetime
  // pool may hold past the workspace: that description keeps fresh storage.
  if (LaunchContext::defaultContext()->getWorkspace() != nullptr) {
    const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
    RowSampleInstance instance;
    buildRowSampleInstance(row, dtype, device, extents, instance);
    return std::move(instance.descriptor);
  }
  SlotDescriptor described;
  {
    const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
    DescribedSampleStorage storage;  // outlives the instance: its arrays go before their buffers return
    RowSampleInstance instance;
    buildTypedRowSampleInstance(row, dtype, device, extents, nullptr, instance, nullptr, &storage);
    described = std::move(instance.descriptor);
  }
  if ((graph::DspDiagnostics::getInstance().getEnabledMask() & graph::DSP_DIAG_VERIFY) != 0)
    verifyDescribedSample(row, dtype, device, extents, described);
  return described;
}

SlotDescriptor describeRowSample(const KernelSpec& row, DataType dtype, const DeviceProfile& device) {
  return describeRowSample(row, dtype, device, ProbeExtents{});
}

SlotDescriptor describeRowSampleWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                               const OperandTypeOverride& operandType, bool& nativeAccepts) {
  const graph::RegistrationProbeDiagnosticsScope registrationProbeDiagnostics;
  bool usePool = LaunchContext::defaultContext()->getWorkspace() == nullptr;
#if defined(SD_CUDA)
  if (DebugHelper::inCaptureRegion()) usePool = false;
#endif
  if (usePool) {
    DescribedSampleStorage storage;  // outlives the instance: its arrays go before their buffers return
    RowSampleInstance instance;
    buildTypedRowSampleInstance(row, dtype, device, ProbeExtents{}, &operandType, instance, nullptr, &storage);
    nativeAccepts = instance.descriptor.rejection.empty() &&
                    nativeValidatesSampleTypes(instance, static_cast<int>(instance.inputs.size()), &storage);
    return std::move(instance.descriptor);
  }
  RowSampleInstance instance;
  buildTypedRowSampleInstance(row, dtype, device, ProbeExtents{}, &operandType, instance);
  nativeAccepts = instance.descriptor.rejection.empty() &&
                  nativeValidatesSampleTypes(instance, static_cast<int>(instance.inputs.size()));
  return std::move(instance.descriptor);
}

bool buildRowSampleInstanceWithOperandType(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                           const ProbeExtents& extents, const OperandTypeOverride& operandType,
                                           RowSampleInstance& instance) {
  buildTypedRowSampleInstance(row, dtype, device, extents, &operandType, instance);
  return instance.descriptor.rejection.empty() &&
         nativeValidatesSampleTypes(instance, static_cast<int>(instance.inputs.size()));
}

bool buildFilledRowSampleInstance(const KernelSpec& row, DataType dtype, const DeviceProfile& device,
                                  const ProbeExtents& extents, const OperandTypeOverride* operandType,
                                  const SampleInputFill& fill, RowSampleInstance& instance) {
  buildTypedRowSampleInstance(row, dtype, device, extents, operandType, instance, &fill);
  return instance.descriptor.rejection.empty() &&
         nativeValidatesSampleTypes(instance, static_cast<int>(instance.inputs.size()));
}

void buildRowGraphProbeInstance(DataType dtype, const std::vector<std::vector<LongType>>& inputShapes,
                                const std::vector<DataType>& fixedDtypeInputs, LongType fixedDtypeRange,
                                const std::vector<std::vector<LongType>>& outputShapes, const char* seedTag,
                                RowGraphProbeInstance& instance, const std::vector<DataType>& fixedDtypeOutputs,
                                const std::vector<std::vector<double>>& inputValues) {
  uint64_t state = 0;
  for (size_t i = 0; i < inputShapes.size(); ++i) {
    const DataType inputType =
        (i < fixedDtypeInputs.size() && fixedDtypeInputs[i] != DataType::UNKNOWN) ? fixedDtypeInputs[i] : dtype;
    LongType* info = inputShapes[i].empty() ? ShapeBuilders::createScalarShapeInfo(inputType)
                                            : ShapeBuilders::createShapeInfo(inputType, 'c', inputShapes[i]);
    NDArray* array = new NDArray(info, inputType, false, LaunchContext::defaultContext(), true);
    delete[] info;
    if (i < inputValues.size() && !inputValues[i].empty()) {
      // The probe's stated values, as stated (a NaN, a signed zero, an exact byte).
      const std::vector<double>& values = inputValues[i];
      if (static_cast<LongType>(values.size()) != array->lengthOf())
        THROW_EXCEPTION("buildRowGraphProbeInstance: stated input values do not fill the input's shape");
      for (LongType e = 0; e < array->lengthOf(); ++e) writeDoubleElement(array, e, values[static_cast<size_t>(e)]);
      instance.inputs.push_back(array);
      instance.descriptor.inputs.push_back(operandOfShapeInfo(array->shapeInfo()));
      continue;
    }
    reference::fillRowGraphProbeInputDeterministic(seedTag, dtype, array, state);
    if (i < fixedDtypeInputs.size() && fixedDtypeInputs[i] != DataType::UNKNOWN) {
      // ids-style operand: fold the generic integer fill into [0, fixedDtypeRange).
      for (LongType e = 0; e < array->lengthOf(); ++e) {
        LongType v = array->e<LongType>(e);
        if (v < 0) v = -v;
        array->p<LongType>(e, fixedDtypeRange > 0 ? v % fixedDtypeRange : 0);
      }
    }
    instance.inputs.push_back(array);
    instance.descriptor.inputs.push_back(operandOfShapeInfo(array->shapeInfo()));
  }
  // One real output per entry -- every output is allocated at the probe's
  // own dtype unless fixedDtypeOutputs[k] states one, uninitialized, in the
  // same order the graph's RowValue::output indices expect (outputShapes[k]
  // is real output k).
  for (size_t k = 0; k < outputShapes.size(); ++k) {
    const DataType outputType =
        k < fixedDtypeOutputs.size() && fixedDtypeOutputs[k] != DataType::UNKNOWN ? fixedDtypeOutputs[k] : dtype;
    LongType* outInfo = outputShapes[k].empty() ? ShapeBuilders::createScalarShapeInfo(outputType)
                                                : ShapeBuilders::createShapeInfo(outputType, 'c', outputShapes[k]);
    NDArray* output = new NDArray(outInfo, outputType, false, LaunchContext::defaultContext(), true);
    delete[] outInfo;
    instance.outputs.push_back(output);
    instance.descriptor.outputs.push_back(operandOfShapeInfo(output->shapeInfo()));
  }
}

NDArray* describedValueArray(const SlotOperand& operand, DataType storage) {
  if (!operand.valuesKnown || static_cast<LongType>(operand.values.size()) != operand.elements())
    THROW_EXCEPTION("describedValueArray: the operand's values are not described");
  std::vector<LongType> shape = operand.shape;
  auto* array = new NDArray(operand.order, shape, storage, LaunchContext::defaultContext());
  const LongType length = array->lengthOf();
  if (length == 0) return array;
  // A host write declared through the tick system: the device side follows on a consumer's own
  // prepareSpecialUse, on its stream, never here.
  NDArray::preparePrimaryUse({array}, {});
  if (storage == DataType::FLOAT8 || storage == DataType::FLOAT8_E5M2) {
    storeFp8ElementsFromDouble(storage, array->buffer(), array->shapeInfo(), length, operand.values.data());
  } else {
    BUILD_SINGLE_SELECTOR(storage, storeElementsFromDouble,
                          (array->buffer(), array->shapeInfo(), length, operand.values.data()), SD_COMMON_TYPES_ALL);
  }
  NDArray::registerPrimaryUse({array});
  return array;
}

void bindSlotArguments(graph::Context& ctx, const SlotDescriptor& slot) {
  if (!slot.iArgs.empty()) ctx.setIArguments(slot.iArgs);
  if (!slot.tArgs.empty()) ctx.setTArguments(slot.tArgs);
  if (!slot.bArgs.empty()) {
    std::vector<bool> bArgs;
    bArgs.reserve(slot.bArgs.size());
    for (uint8_t b : slot.bArgs) bArgs.push_back(b != 0);
    ctx.setBArguments(bArgs);
  }
  if (!slot.dArgs.empty()) ctx.setDArguments(slot.dArgs);
  ctx.getSArguments()->assign(slot.sArgs.begin(), slot.sArgs.end());
  if (graph::legacyOpReadsAxisFromIArgs(slot.legacyFamily)) ctx.getAxis()->assign(slot.iArgs.begin(), slot.iArgs.end());
}

namespace {

struct EvalRowCallMemoEntry {
  bool ok = false;
  std::vector<SlotOperand> outputs;
  std::string reason;
};

struct EvalRowCallMemoCache {
  std::mutex mutex;
  std::unordered_map<std::string, EvalRowCallMemoEntry> entries;
};

EvalRowCallMemoCache& evalRowCallMemoCache_() {
  static auto* const instance = new EvalRowCallMemoCache();
  return *instance;
}

bool buildEvalRowCallKey_(uint64_t stamp, const SlotDescriptor& call,
                          const std::vector<SlotOperand>& operands,
                          std::string& keyOut) {
  size_t totalVals = 0;
  for (const SlotOperand& op : operands) {
    if (op.valuesKnown) {
      totalVals += op.values.size();
      if (totalVals > 64u) return false;
    }
  }
  keyOut.clear();
  keyOut.reserve(160u + operands.size() * 48u);
  auto appendBytes = [&](const void* ptr, size_t n) {
    keyOut.append(static_cast<const char*>(ptr), n);
  };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  appendPod(stamp);
  appendPod(call.opHash);
  appendPod(call.legacyFamily);
  appendPod(call.legacyOpNum);
  const uint8_t valueDep = slotHasValueDependentShape(call) ? 1u : 0u;
  appendPod(valueDep);
  const uint32_t nI = static_cast<uint32_t>(call.iArgs.size());
  appendPod(nI);
  if (nI > 0) appendBytes(call.iArgs.data(), nI * sizeof(LongType));
  const uint32_t nT = static_cast<uint32_t>(call.tArgs.size());
  appendPod(nT);
  for (double tv : call.tArgs) appendDouble(tv);
  const uint32_t nB = static_cast<uint32_t>(call.bArgs.size());
  appendPod(nB);
  if (nB > 0) appendBytes(call.bArgs.data(), nB);
  const uint32_t nD = static_cast<uint32_t>(call.dArgs.size());
  appendPod(nD);
  if (nD > 0) appendBytes(call.dArgs.data(), nD * sizeof(DataType));
  const uint32_t nS = static_cast<uint32_t>(call.sArgs.size());
  appendPod(nS);
  for (const std::string& sv : call.sArgs) {
    const uint32_t len = static_cast<uint32_t>(sv.size());
    appendPod(len);
    if (len > 0) appendBytes(sv.data(), len);
  }
  const uint32_t nOps = static_cast<uint32_t>(operands.size());
  appendPod(nOps);
  for (const SlotOperand& op : operands) {
    appendPod(op.type);
    const uint32_t nShape = static_cast<uint32_t>(op.shape.size());
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const bool hasVals = op.valuesKnown && static_cast<LongType>(op.values.size()) == op.elements();
    const uint8_t valFlag = hasVals ? 1u : 0u;
    appendPod(valFlag);
    if (hasVals) {
      for (double v : op.values) appendDouble(v);
    }
  }
  return true;
}

}  // namespace

// The live answer of the rowCallOutputs oracle (RuntimeOracleLive.h).
bool evaluateRowCallOutputs(const SlotDescriptor& call, const std::vector<SlotOperand>& operands,
                            std::vector<SlotOperand>& outputs, std::string& reason) {
  outputs.clear();
  const uint64_t stamp = emissionOracleStamp();
  std::string cacheKey;
  const bool cacheEligible = buildEvalRowCallKey_(stamp, call, operands, cacheKey);
  if (cacheEligible) {
    auto& cache = evalRowCallMemoCache_();
    std::lock_guard<std::mutex> lk(cache.mutex);
    auto it = cache.entries.find(cacheKey);
    if (it != cache.entries.end()) {
      outputs = it->second.outputs;
      if (!it->second.ok) reason = it->second.reason;
      return it->second.ok;
    }
  }
  auto storeMemo = [&](bool ok) {
    if (!cacheEligible || emissionOracleStamp() != stamp) return;
    auto& cache = evalRowCallMemoCache_();
    std::lock_guard<std::mutex> lk(cache.mutex);
    if (cache.entries.size() >= 4096u) cache.entries.clear();
    EvalRowCallMemoEntry entry;
    entry.ok = ok;
    entry.outputs = outputs;
    if (!ok) entry.reason = reason;
    cache.entries.emplace(std::move(cacheKey), std::move(entry));
  };
  // A legacy row's shape function is the plan's own legacy wrapper
  // (newLegacySlotOp), the same op resolution slot-by-slot execution and the
  // native reference use; a registered declarable resolves by its hash.
  const bool legacyCall = call.legacyFamily != graph::LEGACY_NOT_SET && call.legacyOpNum >= 0;
  ops::DeclarableOp* legacyOp = legacyCall ? graph::newLegacySlotOp(call.legacyFamily, call.legacyOpNum) : nullptr;
  ops::DeclarableOp* op =
      legacyCall ? legacyOp : (call.opHash != 0 ? ops::OpRegistrator::getInstance().getOperation(call.opHash) : nullptr);
  if (op == nullptr) {
    reason = "the called row has neither a declarable op nor a legacy wrapper whose shape function gives its result";
    storeMemo(false);
    return false;
  }
  if (slotHasValueDependentShape(call)) {
    delete legacyOp;
    reason = "the called row's result shape depends on operand values";
    storeMemo(false);
    return false;
  }
  // Shape-only operands (no buffers), exactly as PlanShapeDescription infers
  // a producer's shapes: the row's own shape function is the one rule. An
  // operand whose values the description holds (SlotOperand::valuesKnown: a
  // described constant, or a RowGraph node's plan-time fold) is given them
  // (describedValueArray: a host write through the tick system), so a shape
  // function that reads operand values (range's extent from its start, limit
  // and delta; fill's from its shape operand) computes the shape they give.
  std::vector<NDArray*> owned;
  struct Owned {
    std::vector<NDArray*>& arrays;
    ops::DeclarableOp* legacy;
    ~Owned() {
      for (NDArray* array : arrays) delete array;
      delete legacy;
    }
  } cleanup{owned, legacyOp};
  Context ctx(1);
  ShapeList shapes;
  for (size_t i = 0; i < operands.size(); ++i) {
    const SlotOperand& operand = operands[i];
    NDArray* array = nullptr;
    if (operand.valuesKnown && static_cast<LongType>(operand.values.size()) == operand.elements()) {
      array = describedValueArray(operand, operand.type);
    } else {
      const LongType* info = ConstantShapeHelper::getInstance().createShapeInfo(operand.type, 'c', operand.shape);
      array = new NDArray(nullptr, const_cast<LongType*>(info), LaunchContext::defaultContext(), false, 0);
    }
    owned.push_back(array);
    ctx.setInputArray(static_cast<int>(i), array);
    shapes.push_back(array->shapeInfo());
  }
  bindSlotArguments(ctx, call);
  ShapeList* inferred = nullptr;
  try {
    // A rejection returned as `reason`, not an error of the call this inference runs inside.
    const ErrorContextProbeGuard callerError;
    inferred = op->calculateOutputShape(&shapes, ctx);
  } catch (const std::exception& e) {
    reason = std::string("the called row's shape function rejects the node's operands: ") + e.what();
    storeMemo(false);
    return false;
  }
  if (inferred == nullptr || inferred->size() == 0) {
    delete inferred;
    reason = "the called row's shape function returned no result";
    storeMemo(false);
    return false;
  }
  for (int k = 0; k < inferred->size(); ++k) {
    if (inferred->at(k) == nullptr) {
      delete inferred;
      outputs.clear();
      reason = "the called row's shape function returned a null result";
      storeMemo(false);
      return false;
    }
    outputs.push_back(operandOfShapeInfo(denseOutputShapeInfo(inferred->at(k))));
  }
  delete inferred;
  storeMemo(true);
  return true;
}

// The shared slot signature form of dispatchSlot (graph/dispatch/RowDispatchSlot.h):
// the row dispatcher over the description describeSlot builds from a live plan slot.
RowDispatch dispatchSlot(const DeviceProfile& device, const graph::NativeSlot* slots, int slotIdx, int totalSlots,
                         NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                         int numExternalInputs, const LongType* const* externalInputShapeInfos,
                         int numExternalInputShapeInfos) {
  return dispatchSlot(describeSlot(device, slots, slotIdx, totalSlots, outputSlots, totalOutputSlots, externalInputs,
                                   numExternalInputs, externalInputShapeInfos, numExternalInputShapeInfos));
}

namespace {
bool exprGraphHasIArgParam(const ExprGraph& graph) {
  for (const ExprNode& node : graph.nodes()) {
    if (node.op == ExprOp::ARG_PARAM && exprArgSource(node) == ExprArgSource::IARG) {
      return true;
    }
  }
  return false;
}

// Conservative structural pre-check: returns false ONLY when compilationIArgRule(dispatchSlot(...))
// is mathematically guaranteed to return an empty CompilationIArgRule for every call of `row`.
// Covers all four sources of non-empty rules (RowDispatchRuntimeState.cpp):
//   1. TOKEN_SAMPLER / TOKEN_FILTER (seedIArg, generatedOffsetIArg)
//   2. SCATTER_INDEX / CONVOLUTION row-shaped segment programs (shapeTableIArgs)
//   3. sliceWindowScatter or ExprOp::ARG_PARAM(IARG) in body/argumentBody/variants/variadicFold (valueIArgs)
//   4. scalarBoundCompareInputs (BOUND_WORDS -> boundTArgs)
// Composite ROW_GRAPH dispatches never produce a non-empty CompilationIArgRule (hoisted.valueOnly=false,
// BOUND_WORDS rejected, and no TOKEN_SAMPLER/TOKEN_FILTER/SCATTER/CONVOLUTION shapeTableIArgs), while any
// non-composite fallback on the same row is already covered by the remaining branches below.
bool rowMayHaveNonEmptyCompilationRule(const KernelSpec* row) {
  if (row == nullptr) return false;
  auto& cache = rowDispatchDescribeTls().compilationRuleCache;
  auto it = cache.find(row);
  if (it != cache.end()) return it->second;
  bool mayHave = false;
  if (row->tokenSamplerExpansion != TokenSamplerExpansion::NONE ||
      row->sliceWindowScatter ||
      !row->scalarBoundCompareInputs.empty() ||
      row->category == KernelCategory::CONVOLUTION ||
      row->variadicFold ||
      isFusedElementwiseChainRow(row) ||
      iArgVariantsDeclared(row)) {
    mayHave = true;
  } else if (row->category == KernelCategory::DATA_MOVEMENT &&
             row->sourceCoordKind == SourceCoordKind::INDIRECT &&
             row->indexMovement.direction == IndexDirection::SCATTER) {
    mayHave = true;
  } else if ((row->hasBody && exprGraphHasIArgParam(row->body)) ||
             (!row->argumentBody.empty() && exprGraphHasIArgParam(row->argumentBody))) {
    mayHave = true;
  }
  cache.emplace(row, mayHave);
  return mayHave;
}

// The slot's held compilation rule (graph::SlotPhase::compilationIArgRule), derived once from its own dispatch.
const CompilationIArgRule& slotCompilationRule(graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                               NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                               int numExternalInputs) {
  graph::SlotPhase& phase = slots[slotIdx].slotPhase;
  if (!phase.compilationIArgRuleValid) {
    const graph::NativeSlot& slot = slots[slotIdx];
    const KernelSpec* row = metaOpRow(slot);
    if (!slot.fusedChain.isFusedChainHead && !rowMayHaveNonEmptyCompilationRule(row)) {
      phase.compilationIArgRule = CompilationIArgRule{};
      phase.compilationIArgRuleValid = true;
      return phase.compilationIArgRule;
    }
    // The profile NativeDynamicShapePlan::updateRuntimeIArgs describes the slot under for the same rule.
    const SlotDescriptor described = describeSlot(DeviceProfile{}, slots, slotIdx, totalSlots, outputSlots,
                                                  totalOutputSlots, externalInputs, numExternalInputs);
    // No kernelspec dispatch: no argument of the slot is a runtime value, so the projection is the identity.
    phase.compilationIArgRule =
        described.rejection.empty() ? compilationIArgRule(dispatchSlot(described)) : CompilationIArgRule{};
    phase.compilationIArgRuleValid = true;
  }
  return phase.compilationIArgRule;
}
}  // namespace

std::vector<LongType> slotCompilationIArgs(graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                           NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                           int numExternalInputs) {
  std::vector<LongType> iArgs = slots[slotIdx].args.runtimeIArgs();
  if (iArgs.empty()) return iArgs;
  const CompilationIArgRule& rule = slotCompilationRule(slots, slotIdx, totalSlots, outputSlots, totalOutputSlots,
                                                        externalInputs, numExternalInputs);
  rule.apply(iArgs);
  return iArgs;
}

std::vector<double> slotCompilationTArgs(graph::NativeSlot* slots, int slotIdx, int totalSlots,
                                         NDArray** outputSlots, int totalOutputSlots, NDArray** externalInputs,
                                         int numExternalInputs) {
  std::vector<double> tArgs = slots[slotIdx].args.runtimeTArgs();
  if (tArgs.empty()) return tArgs;
  const CompilationIArgRule& rule = slotCompilationRule(slots, slotIdx, totalSlots, outputSlots, totalOutputSlots,
                                                        externalInputs, numExternalInputs);
  rule.applyTArgs(tArgs);
  return tArgs;
}

}  // namespace kernelspec
}  // namespace sd
