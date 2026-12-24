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

//
// OpenVINO lane of the KernelExpr meta emitter (ADR-0141, ADR-0184): an admitted
// elementwise slot is generated from its KernelSpec body by the shared MAP
// template (kernelspec::planKernelExprMap + emitKernelExprMap), and this file
// only names the OpenVINO opset op for each ExprOp, and the OpenVINO op for each
// tensor token the MAP / REDUCE / norm templates call.
//
// This is a DELEGATION lane (ADR-0184): its two tables (openVinoExprTable, openVinoTensorTable) are the list of what
// the OpenVINO opset implements, each entry naming the vendor op it translates to ("ov::op::v1::Add"), and every op
// the opset has no op for is rejected with its reason. The lane composes nothing, supplies no native region, carries
// no native callback and re-implements no op: a slot whose walk reaches a rejected op is not an island of this lane,
// and the segment's ordinary native range runs it. A dtype or feature the opset lacks is translated where an exact
// translation over opset ops exists (a cast to a type the plugin runs and back, an exact formulation over opset ops),
// and declined, for the range as a whole, where none does (a body that computes in DOUBLE or on a 64-bit integer: the
// plugin computes neither exactly; bindTypes, admitOpenVinoNodePolicy). A fused opset op is a lowering rule
// over the central composition, applied after its emission (applyOpenVinoFusionRules), not a table entry.
//
// KernelExpr computes a floating body in FLOAT32 here (OpenVINO computes f64
// in f32; the OpenVinoGraphBackend numeric contract), so no width promotion
// happens inside the body; WIDEN brings a storage value up to FLOAT32 once and
// NARROW rounds the root back down once. An 8/16/32-bit INTEGRAL body computes
// on an i32 carrier of its shared integer type, with every statement composed
// to be exact under the CPU plugin's f32 fusion of comparisons and Selects
// ("The INTEGRAL carrier" below), a 32-bit quotient included (quotientsThrough). A row whose own compute
// policy needs a
// width this lane never promotes to -- a non-INTEGRAL signature resolving to
// DOUBLE, e.g. pairwise::FloorDiv's "(Z)floor((double)x / (double)y) for
// every storage type" -- is declined at admission too (bindTypes).
//
// Every ExprOp is one of (KernelExprMath.h):
//  - map: the opset op the CPU plugin computes it with. Probed bit-for-bit
//    against glibc over every float32: Sqrt, Log, Sin, Cos, Tan, Asin, Acos,
//    Atan, Sinh, Cosh, Asinh, Acosh, Atanh; IEEE Add / Subtract / Multiply;
//    Divide once marked non-convertible, below. The CPU plugin (OpenVINO
//    2026.0.0) runs Log through its reference executor, which calls logf, and
//    gives the trigonometric and hyperbolic family no Eltwise algorithm at all,
//    so the opset's reference kernels run it, which call the host libm
//    (std::sin, std::asinh, ...) native calls too. Power takes one of two
//    kernels by its exponent operand: a tensor exponent is
//    jit_power_dynamic_emitter, which calls powf per element, native's own
//    function; a constant exponent would be rewritten to
//    jit_power_static_emitter, a square root for +-0.5 and repeated
//    multiplication for an integer, neither of which is powf, so a constant
//    exponent is presented as runtime data (kexprPower). Exp and Tanh are the plugin's own JIT polynomial
//    emitters. No ULP bound against native is declared for any of those three
//    cases (TranscendentalUlpBounds.h declares evaluators for XLA_TPU and
//    MLX_DEVICE; this lane's is the default EXACT), so they are on this list
//    only under the approximate-transcendental permission
//    (admitOpenVinoTranscendental, admitOpenVinoPower);
//  - map, through an exact formulation over opset ops: MIN / MAX's zero
//    ordering, the integral wraps;
//  - map BITCAST onto the lane's own held storage view, StorageBitcastOp
//    (kexprBitcast over openVinoStorageRetype, ADR-0184's 2026-11-28
//    amendment): a reinterpretation of bits, no arithmetic and no opset op;
//  - reject: an op the opset has no exact op for, or whose opset op is not
//    native's function (ROUND, TRUNC, FMOD, EXPM1, LOG1P, ERF, ERFC, ATAN2,
//    LGAMMA, DIGAMMA, POLYGAMMA, IGAMMA, IGAMMAC,
//    EXP_SCALED, FMA, FAST_EXP, FAST_EXP_APPROX), each with the reason.
//    ROUND, FMOD and ERF each have an opset op, and each rejection states the
//    formula the plugin runs for it and a counterexample against native's
//    roundf / fmodf / erff. REMAINDER is not stated: its shared composition
//    reaches FMOD, so seal() derives its rejection from the one stated for
//    FMOD.
//
// Translation facts this lane encodes (not op definitions):
//  - the plugin's ConvertDivide rewrites a floating Divide as a * b^-1 (two
//    roundings); ov::disable_divide_conversion (exactDivide) keeps it IEEE;
//  - the plugin fuses a Divide or Subtract with a constant operand into its
//    producer as a scale or shift and applies the constant as the divisor or
//    subtrahend on either port (Divide(c, x) runs as x / c), so a constant
//    left operand is presented as runtime data (leftOperand);
//  - the shared ExprNode noContraction policy becomes OpenVINO's copyable
//    NoContraction runtime attribute. The pinned compiler patch preserves it
//    through snippet extraction/cache import and consumes it in both FMA
//    contraction routes and binary post-op selection; other fusion stays on;
//  - the lane's dtype-carrier nodes (openVinoLaneOpExtensions: the storage
//    bitcast, select and truth ops) are registered as extensions on the
//    backend's core, since an imported compiled model (the compiled-model
//    tier, OpenVinoGraphBackend::compileIslandModel) must deserialize them, so
//    every attribute they run from is serialized by visit_attributes;
//  - the plugin computes f64 in f32, so a body whose compute type is DOUBLE
//    is declined by bindTypes: a cast down to the width the plugin runs would
//    round every value, which is not the central program's result.
//

#include <config.h>

#if HAVE_OPENVINO

#include <graph/cpu/OpenVinoKernelExprLane.h>
#include <array/DataTypeUtils.h>
#include <graph/DspDiagnostics.h>
#include <system/config/DispatchEpoch.h>
#include <graph/cpu/OpenVinoGraphBackend.h>
#include <graph/kernelspec/AttentionVendorProfile.h>
#include <graph/kernelspec/ConversionCompositions.h>
#include <graph/kernelspec/ConvolutionWeightAxes.h>
#include <graph/kernelspec/ElementTypeTable.h>
#include <graph/kernelspec/ElidedOutputs.h>
#include <graph/kernelspec/OpenVinoElements.h>
#include <graph/kernelspec/EmissionProbe.h>
#include <graph/kernelspec/FmaSumContraction.h>
#include <graph/kernelspec/HoldableCarriers.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelTemplates.h>
#include <graph/kernelspec/LaneFusionEdges.h>
#include <graph/kernelspec/LayoutRegionMapping.h>
#include <graph/kernelspec/RowDispatch.h>
#include <graph/kernelspec/RowDispatchTemplates.h>
#include <graph/kernelspec/ScanContract.h>
#include <graph/kernelspec/MapTemplates.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/NanFirstPosition.h>
#include <graph/kernelspec/NumericsPermission.h>
#include <graph/kernelspec/OrderRegionMapping.h>
#include <graph/kernelspec/RouteVerdict.h>
#include <graph/kernelspec/StaticViewRegion.h>
#include <graph/kernelspec/TensorizedCarriedRegion.h>
#include <graph/kernelspec/VendorDeviceApis.h>
#include <execution/Threads.h>
#include <helpers/ConstantShapeHelper.h>
#include <system/common.h>
#include <types/saturating_cast.h>
#include <graph/kernelspec/LayoutIndexTemplates.h>

#include <openvino/core/attribute_visitor.hpp>
#include <openvino/core/graph_util.hpp>
#include <openvino/core/no_contraction.hpp>
#include <openvino/core/rt_info.hpp>
#include <openvino/core/version.hpp>
#include <openvino/opsets/opset.hpp>
#include <openvino/core/op_extension.hpp>
#include <openvino/op/op.hpp>
#include <openvino/openvino.hpp>
#include <openvino/op/ops.hpp>
#include <openvino/op/util/multi_subgraph_base.hpp>
#include <openvino/pass/constant_folding.hpp>
#include <openvino/pass/serialize.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <type_traits>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#include <xmmintrin.h>
#endif

// ISA detection for the real Snippets vector-register pool size
// (openVinoVecRegPoolSize, below) -- the same #if HAVE_ONEDNN / dnnl.h
// pattern OpenVinoGraphBackend.cpp's cpuHasNativeFp16() already uses
// successfully in this module.
#if HAVE_ONEDNN
#include <dnnl.h>
#include <graph/kernelspec/OneDnnElements.h>
#endif

namespace sd {
namespace graph {

// Whether the OpenVINO CPU plugin computes BFLOAT16/HALF on this host: the
// plugin's OWN rule, ov::intel_cpu::hasHardwareSupport (OpenVINO 2026.0.0
// src/plugins/intel_cpu/src/utils/precision_support.cpp:16-45: bf16 on
// avx512_core || avx2_vnni_2, f16 on avx512_core_fp16 || avx2_vnni_2), read
// through kernelspec::openVinoCpuIsaComputes (OneDnnElements.h), which states
// it in the oneDNN ISA levels the plugin's own oneDNN fork asks mayiuse with.
// It is OpenVINO's rule, not oneDNN's: the two happen to name the same levels
// today and each moves only with its own vendored source. False (declining the
// type) when oneDNN is not compiled in, because the ISA is read through it.
bool openVinoIsaComputes(DataType type) {
#if HAVE_ONEDNN
  return kernelspec::openVinoCpuIsaComputes(type);
#else
  return false;
#endif
}

namespace {

using kernelspec::ExprNode;
using kernelspec::ExprOp;
using kernelspec::ReduceMonoid;

using OvValue = ov::Output<ov::Node>;

// A storage reinterpretation primitive; no arithmetic or framework op runs
// here. The CPU plugin evaluates it as an ordinary graph node.
class StorageBitcastOp : public ov::op::Op {
 public:
  OPENVINO_OP("StorageBitcast", "dl4j_expr");
  StorageBitcastOp() = default;
  // The compiled model's global inference_precision(f32) property (set once
  // for this backend's ov::Core, OpenVinoGraphBackend.cpp) runs OpenVINO's
  // patched ConvertPrecision pass, which otherwise downcasts any f64/i64/u64
  // node it finds -- including this bitcast's own operand -- to f32 before
  // compile_model() finishes, independent of what this constructor declared.
  // That silently leaves this op's input narrower than target_ by the time
  // validate_and_infer_types() runs again during the plugin's own graph
  // passes, tripping the width-equality check below with a source the
  // original construction never had. ov::StorageExact (patch_openvino.cmake,
  // openvino/core/no_contraction.hpp) is this tree's own opt-out: every
  // patched ConvertPrecision fuse_type_to_* path declines a node carrying it.
  // Marking the operand's producer here -- once, at the one place every
  // bit-reinterpretation into this op originates -- protects it regardless of
  // whether it is a Parameter, Constant or an intermediate data-movement node.
  //
  // An f32 operand is the pass's own target precision: nothing re-types it,
  // so it has no width to protect, and the mark only makes the pass skip its
  // producer whole. A skipped v1::Select keeps the u8 the pass gives its
  // boolean condition ("Argument 0 must have boolean element type (element
  // type: u8)" in compile_model). composeFloatToBfloat16Bits bitcasts the
  // FLOAT32 body root itself, so on a host with no BFLOAT16 ISA every body
  // whose root is a Select (min, max, select, round, trunc, exp, tanh, erf,
  // fma, ...) was admitted at BFLOAT16 storage and then failed to build.
  // A HALF/BFLOAT16 Select operand is the same hazard in the storage domain
  // (markStorageExactIfNarrow): a Select re-infers its type from its held data
  // operands, so the mark could only make the pass skip it whole, condition
  // included. A boolean producer is never marked either: the pass that
  // skips it leaves a boolean the plugin's Eltwise has no store for (a truth
  // value crosses into storage as u8, heldTruth).
  StorageBitcastOp(const OvValue& value, ov::element::Type target) : ov::op::Op({value}), target_(target) {
    if (value.get_element_type() != ov::element::f32 && value.get_element_type() != ov::element::boolean &&
        !ov::is_type<ov::op::v1::Select>(value.get_node_shared_ptr()))
      value.get_node_shared_ptr()->get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
    constructor_validate_and_infer_types();
  }
  void validate_and_infer_types() override {
    const auto source = get_input_element_type(0);
    if (source.bitwidth() != target_.bitwidth()) {
      const std::string message = std::string("StorageBitcast requires equal source and destination widths: node=") +
                                  get_friendly_name() + " source=" + source.get_type_name() +
                                  " sourceBits=" + std::to_string(source.bitwidth()) +
                                  " target=" + target_.get_type_name() +
                                  " targetBits=" + std::to_string(target_.bitwidth());
      THROW_EXCEPTION(message.c_str());
    }
    set_output_type(0, target_, get_input_partial_shape(0));
  }
  bool visit_attributes(ov::AttributeVisitor& visitor) override {
    visitor.on_attribute("target", target_);
    return true;
  }
  ov::NodeVector::value_type clone_with_new_inputs(const ov::OutputVector& values) const override {
    return std::make_shared<StorageBitcastOp>(values.at(0), target_);
  }
  // A bitcast out of f16 / bf16 is never folded. ConstantFolding evaluates no f16/bf16 input
  // (ov::util::unsupported_types, constant_fold_utils.cpp:19-22): a foldable node that has one is
  // marked (pre_calculated_values_folding, constant_folding.cpp:206-207) and folded as
  // convert_to_supported_precision's clone over an f32 Convert of that input
  // (constant_folding.cpp:126-128, constant_fold_utils.cpp:136-149), and a bitcast of 32 bits into
  // 16 does not validate. bfloat16Bits keeps a Constant out of this node at emission; this covers
  // an input that becomes a Constant only while the model folds. Measured: multi_lora_matmul at
  // BFLOAT16, whose zero-filled gather arm (Convert of a Broadcast Constant to bf16) reaches its
  // bits selection through here: "StorageBitcast requires equal source and destination widths ...
  // source=f32 ... target=u16" in compile_model. The node still runs, through evaluate() (the CPU
  // plugin's Reference node), as the byte copy it is.
  bool can_constant_fold(const ov::OutputVector& inputs_values) const override {
    const ov::element::Type source =
        inputs_values.empty() ? get_input_element_type(0) : inputs_values.front().get_element_type();
    if (source == ov::element::f16 || source == ov::element::bf16) return false;
    return ov::op::Op::can_constant_fold(inputs_values);
  }
  bool has_evaluate() const override { return true; }
  bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
    outputs.at(0).set_shape(inputs.at(0).get_shape());
    const size_t bytes = inputs.at(0).get_byte_size();
    if (bytes == 0) return true;
    const auto* src = static_cast<const uint8_t*>(inputs.at(0).data());
    auto* dst = static_cast<uint8_t*>(outputs.at(0).data());
    if (bytes < (size_t{1} << 18)) {
      std::memcpy(dst, src, bytes);
    } else {
      const size_t chunks = std::min<size_t>(16, bytes / (size_t{1} << 16));
      const size_t per = bytes / chunks;
      samediff::Threads::parallel_for(
          [src, dst, bytes, chunks, per](uint64_t /*threadId*/, int64_t start, int64_t stop, int64_t /*inc*/) {
            for (int64_t c = start; c < stop; ++c) {
              const size_t off = static_cast<size_t>(c) * per;
              const size_t len = (static_cast<size_t>(c) + 1 == chunks) ? (bytes - off) : per;
              std::memcpy(dst + off, src + off, len);
            }
            },
            0, static_cast<int64_t>(chunks), 1);
      }
      return true;
    }
 private:
  ov::element::Type target_ = ov::element::dynamic;
};

// Exact scalar dtype-carrier conversion where OpenVINO CPU 2026.0.0 lacks a native exact Convert
// (mode 0: f32->bf16 IEEE RNE on non-BF16 AVX2 hosts where ov::intel_cpu::bfloat16_t drops +0x7FFF
// and jit_uni_vcvtneps2bf16 is null; mode 1: u32-bits-in-i32 -> f32; mode 2: f32 -> saturating u32-bits-in-i32).
class StorageConvertOp : public ov::op::Op {
 public:
  OPENVINO_OP("StorageConvert", "dl4j_expr");
  StorageConvertOp() = default;
  StorageConvertOp(const OvValue& value, ov::element::Type target, int64_t mode)
      : ov::op::Op({value}), target_(target), mode_(mode) {
    if (target_ == ov::element::bf16 || target_ == ov::element::f16) {
      get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
    }
    constructor_validate_and_infer_types();
  }
  void validate_and_infer_types() override {
    set_output_type(0, target_, get_input_partial_shape(0));
  }
  bool visit_attributes(ov::AttributeVisitor& visitor) override {
    visitor.on_attribute("target", target_);
    visitor.on_attribute("mode", mode_);
    return true;
  }
  ov::NodeVector::value_type clone_with_new_inputs(const ov::OutputVector& values) const override {
    return std::make_shared<StorageConvertOp>(values.at(0), target_, mode_);
  }
  bool can_constant_fold(const ov::OutputVector&) const override {
    return target_ != ov::element::bf16 && target_ != ov::element::f16;
  }
  bool has_evaluate() const override { return true; }
  bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
    const ov::Shape shape = inputs.at(0).get_shape();
    outputs.at(0).set_shape(shape);
    const size_t n = ov::shape_size(shape);
    if (n == 0) return true;
    const auto runRange = [&](auto&& fn) {
      if (n < (size_t{1} << 16)) {
        fn(size_t{0}, n);
      } else {
        const size_t chunks = std::min<size_t>(32, n / (size_t{1} << 14));
        const size_t per = n / chunks;
        samediff::Threads::parallel_for(
            [&](uint64_t /*threadId*/, int64_t start, int64_t stop, int64_t /*inc*/) {
              for (int64_t c = start; c < stop; ++c) {
                const size_t i0 = static_cast<size_t>(c) * per;
                const size_t i1 = (static_cast<size_t>(c) + 1 == chunks) ? n : (i0 + per);
                fn(i0, i1);
              }
            },
            0, static_cast<int64_t>(chunks), 1);
      }
    };
    if (mode_ == 0) {
      // Exact IEEE-754 RNE f32 -> bf16 with canonical NaN 0x7FC0.
      const auto* src = static_cast<const uint32_t*>(inputs.at(0).data());
      auto* dst = static_cast<uint16_t*>(outputs.at(0).data());
      runRange([src, dst](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
          const uint32_t b = src[i];
          if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = 0x7FC0u;
          } else {
            const uint32_t lsb = (b >> 16) & 1u;
            dst[i] = static_cast<uint16_t>((b + 0x7FFFu + lsb) >> 16);
          }
        }
      });
      return true;
    }
    if (mode_ == 1) {
      // Exact u32 (carried as i32 bits) -> f32.
      const auto* src = static_cast<const uint32_t*>(inputs.at(0).data());
      auto* dst = static_cast<float*>(outputs.at(0).data());
      runRange([src, dst](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
          dst[i] = static_cast<float>(src[i]);
        }
      });
      return true;
    }
    if (mode_ == 2) {
      // Exact saturating f32 -> u32 (carried as i32 bits).
      const auto* src = static_cast<const float*>(inputs.at(0).data());
      auto* dst = static_cast<uint32_t*>(outputs.at(0).data());
      runRange([src, dst](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) {
          const float v = src[i];
          if (!(v > 0.0f)) {
            dst[i] = 0u;
          } else if (v >= 4294967296.0f) {
            dst[i] = 0xFFFFFFFFu;
          } else {
            dst[i] = static_cast<uint32_t>(v);
          }
        }
      });
      return true;
    }
    return false;
  }
 private:
  ov::element::Type target_ = ov::element::dynamic;
  int64_t mode_ = 0;
};

struct OpenVinoExprLane {
  using Value = OvValue;
  using Index = LongType;
  static constexpr bool wholeSpace = true;
  // A chunked host order (ReduceOrder::chunks, nativeCpuReduceOrder and siblings) folds inside the one
  // ov::Model: tokenReduce's nativeOrderFloatSum sums each threadRange chunk in order and merges the chunk
  // totals linearly, so the lane realizes a HOST_CHUNKS order in-program (LaneFoldsChunksInProgram).
  static constexpr bool kFoldsChunksInProgram = true;

  int inputTotal = 0;
  std::vector<double> scalars;
  std::vector<Value> scalarOperands;
  std::vector<Value> inputs;   // in the compute type
  std::vector<Value> streams;  // the slot's tensor inputs, READ by stream
  // The invocation's own output shape (stageOutputShape(kernel, stage), bound in beginKernel below
  // the same way AclExprLane/NnapiExprLane already bind their own `shape` field) -- OUTPUT_COORD
  // (ADR-0134) is this lane's first MAP statement with no bound operand of its own shape to borrow
  // instead, so it needs the stage's real extent directly rather than through a live input.
  std::vector<LongType> shape;
  // Axis-0 chunking state when emitOpenVinoKernel wraps a large (>67M-element)
  // input-less RANDOM_GENERATION dispatch in an ov::op::v5::Loop over axis-0
  // slices concatenated via get_concatenated_slices: each iteration computes
  // [chunkAxis0Rows, ...] in L3-cache-sized buffers instead of materializing
  // multi-gigabyte intermediates per unrolled Philox round.
  std::vector<LongType> chunkFullShape;
  LongType chunkAxis0Rows = 0;
  LongType chunkAxis0Count = 0;
  Value chunkAxis0Iter;

  std::vector<LongType> effectiveChunkShape(const std::vector<LongType>& requested) const {
    if (chunkAxis0Rows > 0 && requested == chunkFullShape) {
      std::vector<LongType> chunked = requested;
      chunked[0] = chunkAxis0Rows;
      return chunked;
    }
    return requested;
  }
  // ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): bound by KernelTemplates.h's
  // emittedPass for the duration of one REDUCE pass's own .map() call -- the pass's pre-reduction
  // shape and which of its axes are reduced (RowDispatch.cpp's admitGeometry already proves them
  // ascending and distinct). kexprReduceOrdinal below reads these three instead of `shape` above,
  // since a pass's own presented shape need not match the stage's final output shape.
  std::vector<LongType> reduceFoldShape;
  std::vector<int> reduceFoldAxes;
  bool reduceFoldBound = false;
  // Per-model cache of row-tree v1::Split nodes so multi-pass normalizations (layer_norm mean + variance)
  // reuse the same split of a shared input tensor instead of copying the full tensor twice.
  struct RowSplitKey {
    const ov::Node* node = nullptr;
    size_t outputIndex = 0;
    int64_t axis = 0;
    LongType rows = 0;
    LongType width = 0;
    bool operator==(const RowSplitKey& o) const {
      return node == o.node && outputIndex == o.outputIndex && axis == o.axis && rows == o.rows && width == o.width;
    }
  };
  struct RowSplitKeyHash {
    size_t operator()(const RowSplitKey& k) const {
      size_t h = std::hash<const ov::Node*>{}(k.node);
      h ^= std::hash<size_t>{}(k.outputIndex) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<int64_t>{}(k.axis) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<LongType>{}(k.rows) + 0x9e3779b9 + (h << 6) + (h >> 2);
      h ^= std::hash<LongType>{}(k.width) + 0x9e3779b9 + (h << 6) + (h >> 2);
      return h;
    }
  };
  std::unordered_map<RowSplitKey, std::shared_ptr<ov::op::v1::Split>, RowSplitKeyHash> rowSplitCache;
  // KernelTemplates.h's foldStep also instantiates over this lane (ConvolutionGemmTemplates.h's
  // GEMM-scheduled CONVOLUTION rows reduce their accumulation through emitStreamedContract, which
  // reaches foldStep the same way a per-element EXPAND lane does) even though this lane's own
  // REDUCE_POSITION rows never take that path (indexreduce's ReducePass always EMITs whole here,
  // never GEMM-schedules): needed only so foldStep<OpenVinoExprLane> type-checks, never populated.
  std::optional<Value> reduceFoldPosition;

  // kernelspec::TensorizedCarriedRegion<OpenVinoExprLane> provider primitives
  // (TensorizedCarriedRegion.h): the row-major offset fold ExprOp::INPUT_GATHER
  // needs is KernelSpec's own linearOffsets, built once centrally instead of
  // copied into this lane. This lane supplies only the Reshape{-1}+Gather
  // primitive (tensorizedGather, including the existing f64 StorageBitcastOp
  // detour) and plain i64 index arithmetic -- the runtime coordinate domain
  // ov::op::v8::Gather's own flat-index operand already used, never
  // `positionType` (which narrows to the INTEGRAL i32 carrier). Defined
  // out-of-line below, after storageOf/longShape.
  void tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const;
  void tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const;
  std::vector<LongType> tensorizedIndexShape(const Value& index) const;
  Value tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) const;
  Value tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) const;
  Value tensorizedIndexAdd(const Value& left, const Value& right) const;
  Value tensorizedIndexScale(const Value& value, LongType scale) const;
  Value tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) const;
  Value tensorizedGather(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                         const Value& offsets, const std::vector<LongType>& iterationShape, LongType sourceElements,
                         LongType iterationElements) const;

  // The rest of the provider (TensorizedCarriedRegion.h). The nested marker is what
  // carried::HasTensorizedCarriedRegion reads (ProgramAdmission.h), which opens every
  // central tensorized carried-region program to this lane: the whole-space
  // RECURRENT_SCAN and DENSE_RECURRENCE regions (CarriedStageHooks.h
  // carriesRecurrenceRegion), the whole-tensor token programs (TokenStageHooks.h,
  // TokenTensorPrograms.h: HasTokenRegion is this provider plus HasTokenSorts and
  // HasSequentialScanAxis below), the random permutation program (RandomStageHooks.h)
  // and the tensorized scans (ScanStageHooks.h). The three primitives below are the
  // ones those programs add to the gather above: a coordinate tensor
  // (tensorizedCoordinate, an iota along one axis), a functional scatter of unique
  // flat offsets (tensorizedScatterUnique, ov::op::v3::ScatterUpdate over the
  // flattened tensor) and a loop over a carried tuple (tensorizedLoop, the
  // ov::op::v5::Loop the LOOP token builds). tensorizedLoop is defined after
  // tokenLoop; the other two after tensorizedGather. None of them is an op of the
  // program: each is one opset primitive, and the equations, schedules, rounding
  // points and output writes stay in the central program.
  //
  // The loop of this lane is an ov::op::v5::Loop (tensorizedLoop): the model holds one copy of the body for any trip
  // count, so a loop of any number of rounds is one stage (TensorizedCarriedRegion.h, the trace extent).
  struct TensorizedCarriedRegionProvider {
    static constexpr LongType kTraceRounds = kernelspec::kTensorizedUnboundedRounds;
  };
  using Values = std::vector<Value>;
  using LoopBody = std::function<Values(const Values&, const Value&)>;
  Value tensorizedCoordinate(const std::vector<LongType>& iterationShape, size_t axis) const;
  Value tensorizedScatterUnique(const Value& source, const std::vector<LongType>& sourceShape, DataType type,
                                const Value& offsets, const std::vector<LongType>& iterationShape,
                                const Value& updates, LongType sourceElements, LongType iterationElements) const;
  Values tensorizedLoop(LongType rounds, Values carried, const LoopBody& body);

  // scan_stage::native's HasNativeScanRegion opt-in (ScanStageHooks.h):
  // ov::op::v0::CumSum folds a whole axis as ONE native op, with no
  // per-round combine-graph composition at all -- unlike
  // HasTensorizedCarriedRegion's Hillis-Steele fold above (tensorizedGather
  // etc.), which still builds the monoid's combine graph through this
  // lane's own KernelExpr machinery. Defined out-of-line below, after
  // tensorizedGather.
  std::string admitNativeScan(kernelspec::ScanMonoid monoid, bool exclusive, bool reverse) const;
  Value emitNativeScan(const Value& x, size_t axis, kernelspec::ScanMonoid monoid, bool exclusive, bool reverse) const;

  // The whole-space statements the central compositions ask of a lane beyond the carried-region provider above
  // (TokenTensorPrograms.h: HasTokenRegion = that provider + HasTokenSorts + HasSequentialScanAxis; the serial
  // scan route of ScanStageHooks.h reads padAxis / reverseAxis the same way). Each one is one opset primitive
  // over a whole static value and names no composition of its own:
  //   padAxis             ov::op::v8::Slice (the crop) and ov::op::v12::Pad (the growth, the pad value an operand)
  //   reverseAxis         ov::op::v8::Gather over the descending positions
  //   sequentialScanAxis  ov::op::v0::CumSum, whose CPU kernel is one serial left fold per line
  //   sortAxis            ov::op::v11::TopK (stable, k = the extent) and ov::op::v6::GatherElements
  //   sortPairsAxis       the same permutation applied to the keys and the payload
  // scansSequentially is the lane's answer to "is this device's scan primitive that serial loop": the CPU
  // plugin's CumSum is (cumSumForward). Defined out-of-line after nanFirstExtremeValue, which shares the TopK
  // idiom. A 64-bit operand is never one of these statements' (the plugin folds no 8-byte value), so the
  // 64-bit index domain of the token programs stays declined by the expression walk that binds it.
  Value padAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis, LongType low,
                LongType high, const Value& padValue) const;
  Value reverseAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis) const;
  bool scansSequentially() const { return true; }
  Value sequentialScanAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                           kernelspec::ScanMonoid monoid, bool reverse, bool exclusive) const;
  Value sortAxis(const Value& value, const std::vector<LongType>& shape, DataType type, size_t axis,
                 bool descending) const;
  std::pair<Value, Value> sortPairsAxis(const Value& keys, const Value& payload, const std::vector<LongType>& shape,
                                        DataType keyType, DataType payloadType, size_t axis) const;

  ov::element::Type storage = ov::element::f32;
  // FLOAT32; for an INTEGRAL invocation the i32 carrier of its 8/16/32-bit
  // compute type (carriedBits), or boolean for select/Where's BOOL-value
  // signature.
  ov::element::Type compute = ov::element::f32;
  // `compute` as the central program names it: the type tokenIota's
  // positions are held in (the i32 carrier is INT32), which the central span
  // rule (positionSpanRejection via LaneAccumulator) checks at admission and
  // emission alike. It is also the accumulator the table's per-monoid REDUCE
  // coverage reads (TensorLaneTable::coversMonoid: the integer types ReduceProd
  // folds).
  DataType positionType = DataType::FLOAT32;
  DataType accumulatorType() const { return positionType; }
  // The walk's lane contract (KernelExprEmitter.h): the compute type
  // bindTypes bound, verbatim -- UNLIKE `positionType` above, which narrows
  // to the i32 carrier's own INT32 for an 8/16/32-bit invocation (never
  // verbatim types.compute there), `boundType` always holds the row's real
  // declared compute type, so a position-carrier literal's integralConstantBits
  // resolves against INT64/its own type, never the i32 carrier.
  DataType boundType = DataType::UNKNOWN;
  DataType boundCompute() const { return boundType; }
  double scalarValue(int ordinal) const { return scalars.at(static_cast<size_t>(ordinal)); }
  bool integral = false;
  // The integer type the i32 carrier holds: its width (0 when `compute` is
  // no carrier) and signedness. An 8/16-bit value is held as its exact value,
  // a 32-bit one as its bit pattern (see "The INTEGRAL carrier" below).
  int carriedBits = 0;
  bool carriedSigned = true;
  // The lane concept of the typed plan's cross-check (KernelExprEmitter.h's LaneHeldValueTypes): the DataType a
  // value holds, as this lane rests it. An element type says it except where the carrier rule rests several types
  // at one element: the i32 carrier rests every integer of 8, 16 and 32 bits and u8 rests a UINT8 and a held truth
  // value (HoldableCarriers.h). There the invocation's carried type, the Convert that holds a truth value and the
  // target a CONVERT statement states (typedNode) say it. Defined out of line, after the carrier primitives it
  // reads.
  DataType exprValueType(const Value& value) const;
  // The result of the CONVERT statement the node policy last ran and the target that statement states for it
  // (emitOpenVinoNodePolicy): a conversion into another integer type leaves its value on the same carrier, so
  // neither the element type nor the invocation's carried type tells what the value holds. Cleared before every
  // statement, so it describes the statement just emitted and nothing else.
  const ov::Node* typedNode = nullptr;
  DataType typedAs = DataType::UNKNOWN;
  // Every node a position statement returned (emitOpenVinoNodePolicy) or the ARGMAX / ARGMIN fold picked (tokenReduce):
  // a position (ADR-0154) rests on the i32 carrier as the signed 32-bit integer its INT64 value is, which neither the
  // element type nor the walk's carried type tells. exprValueType answers INT64 for it, the type the plan holds it in, and
  // a conversion out of it reads it signed. Owning references, so no address is reused by another node while the lane
  // holds it (loopOrdinals' rule).
  std::unordered_map<const ov::Node*, std::shared_ptr<const ov::Node>> positionNodes;
  bool isPositionNode(const ov::Node* node) const { return node != nullptr && positionNodes.count(node) != 0; }
  void recordPosition(const Value& value) {
    if (value.get_node() != nullptr) positionNodes.emplace(value.get_node(), value.get_node_shared_ptr());
  }
  // The first tensor input (streams) emitOpenVinoDispatch finds with a
  // genuinely dynamic OpenVINO shape, if any. FILL and
  // BELOW build a shape-only constant with no input operand of their own to
  // read dynamism from; every input in a MAP body is aligned to the same
  // output index space (planKernelExprMap), so this reference's live axes
  // are the output's live axes too. Unset (hasLiveShapeReference false)
  // when the body has no dynamic input at all, in which case FILL/BELOW keep
  // their original all-literal fast path exactly.
  Value liveShapeReference;
  bool hasLiveShapeReference = false;
  // The axes a REDUCE dispatch reduces (common to every output's contract).
  // liveShapeReference's premise above holds only for a MAP body: a
  // reduction's kept-shape fills hold each reduced axis at extent 1, so the
  // live reference's extent on that axis (which may be 0 or N) is not the
  // fill's. liveAwareShapeTensor keeps such an axis at its literal extent.
  std::vector<int> collapsedAxes;

  // RowDispatch's whole-space IO uses the same operands as READ/TAKE,
  // not a second set of Parameters disconnected from the island.
  std::vector<Value> kernelInputs;
  std::vector<Value> kernelOutputs;
  mutable const kernelspec::ExprGraph* exprGraph = nullptr;

  // The current-iteration Parameter of every Loop body tokenLoop built: the round's INT64 ordinal (RowGraph.h's
  // LOOP contract), position arithmetic that the CPU plugin's ConvertPrecision narrows to i32 together with the
  // index constants beside it (tensorizedIndexConstant / tensorizedIndexScale). A nested Loop captures an ordinal
  // as a plain invariant input, never as held words (OpenVinoRegion::close). Owning references, so no address is
  // reused by another node while the lane holds it.
  std::vector<std::shared_ptr<const ov::Node>> loopOrdinals;
  bool isLoopOrdinal(const ov::Node* node) const {
    for (const auto& ordinal : loopOrdinals)
      if (ordinal.get() == node) return true;
    return false;
  }

  const kernelspec::ExprGraph* bindExprGraph(const kernelspec::ExprGraph* graph) const {
    const auto* previous = exprGraph;
    exprGraph = graph;
    return previous;
  }
  kernelspec::RouteVerdict bindTypes(const kernelspec::LaneTypes& types);
  std::vector<Value> emitMappedCall(const kernelspec::ResolvedProgramCall& call,
                                    const std::vector<Value>& operands);
  std::string beginKernel(const kernelspec::DispatchKernel& kernel, const kernelspec::KernelStage& stage,
                          const std::vector<kernelspec::KernelScratch>&) {
    // A staged program's scratch is the dispatch's own value table
    // (WholeSpaceScratchTable, RowDispatch.h): DispatchIO holds each ordinal
    // as a Value and this lane binds nothing for it. Indexed scratch
    // (loadScratch / storeScratch below) still has no form here and throws.
    kernelInputs = streams;
    // One stage per output: earlier stages' outputs stay (stageOutputShape).
    kernelOutputs.resize(kernel.outputs.size());
    shape = effectiveChunkShape(kernelspec::stageOutputShape(kernel, stage));
    return "";
  }
  // A stage's stream bindings end with the stage. bindStream grows `streams`
  // past the island operands (a whole-space MATMUL view's OFFSET/TAKE walk
  // binds its source at the next free index) or rebinds one of them, and the
  // next stage's beginKernel reads `streams` as the island operands again:
  // a backward pair's second part otherwise fails bindSlot's count, or reads
  // the first part's view in place of an operand.
  void endKernel() {
    streams = kernelInputs;
    kernelInputs.clear();
  }
  void bindSlot(const kernelspec::DispatchKernel& kernel) {
    if (kernelInputs.size() != kernel.inputs.size())
      THROW_EXCEPTION("OpenVinoKernelExprLane: kernel input binding does not match its island operands");
  }
  Value loadTensor(int input, const std::vector<Index>& coords) {
    if (!coords.empty())
      THROW_EXCEPTION("OpenVinoKernelExprLane: per-position read on a whole-space graph lane");
    return kernelInputs.at(static_cast<size_t>(input));
  }
  void storeTensor(int output, const std::vector<Index>& coords, const Value& value) {
    if (!coords.empty())
      THROW_EXCEPTION("OpenVinoKernelExprLane: per-position write on a whole-space graph lane");
    kernelOutputs.at(static_cast<size_t>(output)) = value;
  }
  void bindStream(int stream, std::function<Value(Index, char)> load) {
    if (stream < 0) THROW_EXCEPTION("OpenVinoKernelExprLane: negative stream binding");
    const Value value = load(0, 'c');  // whole-space loaders ignore position
    if (static_cast<size_t>(stream) >= streams.size()) streams.resize(static_cast<size_t>(stream) + 1);
    streams[static_cast<size_t>(stream)] = value;
  }

  // Whole-space stages execute their graph-building body once. Position and
  // mutable-scratch IO are not part of this lane's declared capability; the
  // dispatcher must use the presented templates, not pretend these are scalar
  // host coordinates (which would silently turn a tensor program into one row).
  static Index positionIO() {
    THROW_EXCEPTION("OpenVINO whole-space lane received streamed position/scratch IO");
    return 0;
  }
  Index row() const { return positionIO(); }
  Index constant(LongType) const { return positionIO(); }
  Index add(Index, Index) const { return positionIO(); }
  Index subtract(Index, Index) const { return positionIO(); }
  Index multiply(Index, Index) const { return positionIO(); }
  Index divide(Index, Index) const { return positionIO(); }
  Index remainder(Index, Index) const { return positionIO(); }
  Index less(Index, Index) const { return positionIO(); }
  Index select(Index, Index, Index) const { return positionIO(); }
  void positions(LongType, const std::function<void(Index)>&) const { positionIO(); }
  void leader(const std::function<void()>& body) const { body(); }
  Value loadScratch(int, Index) const { positionIO(); return {}; }
  void storeScratch(int, Index, const Value&) const { positionIO(); }

  int inputCount() const { return inputTotal; }
  int scalarCount() const { return static_cast<int>(scalars.size()); }
  // The walk's integral width (KernelExprEmitter.h): BOOL is INTEGRAL compute
  // held without a carrier (carriedBits 0), one byte wide like its storage.
  int integerWidth() const { return integral ? (carriedBits != 0 ? carriedBits : 8) : 0; }
  // The kernel templates' binding (KernelTemplates.h).
  void bind(const kernelspec::ExprGraph&, std::vector<Value> values) {
    // A large static NUMPY Broadcast of a rank-0 scalar (e.g. tokenFill / tokenBroadcast
    // over a >2^31-element random domain) is semantically identical to the scalar itself
    // inside an elementwise ExprGraph (every binary/ternary op uses NUMPY auto-broadcast,
    // and Emitter::map/mapAll broadcasts every graph output back to the target shape).
    // Unwrapping it avoids materializing multi-gigabyte scalar-broadcast intermediates
    // and lets scalar expressions (Philox keys, uniform bounds) evaluate on 4-byte scalars.
    for (Value& value : values) {
      const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(value.get_node_shared_ptr());
      if (!broadcast || broadcast->get_broadcast_spec().m_type != ov::op::BroadcastType::NUMPY) continue;
      const ov::PartialShape& outShape = value.get_partial_shape();
      if (!outShape.is_static() || ov::shape_size(outShape.to_shape()) <= 256) continue;
      const Value src = broadcast->input_value(0);
      if (src.get_element_type() != value.get_element_type()) continue;
      const ov::PartialShape& srcShape = src.get_partial_shape();
      if (!srcShape.is_static() || srcShape.rank().get_length() != 0) continue;
      if (ov::storage_is_exact(broadcast) != ov::storage_is_exact(src.get_node_shared_ptr())) continue;
      value = src;
    }
    inputTotal = static_cast<int>(values.size());
    inputs = std::move(values);
  }

  // ADR-0141 (EmissionProbe.h): runs kernelspec::emitDispatch -- the
  // SAME generic entry emitOpenVinoDispatch itself calls below, never a
  // parallel hand-written imitation of it -- for one already-admitted row,
  // against a throwaway ov::Model built from fresh ov::op::v0::Parameter
  // nodes (never the real island's bound values), and compiles that model
  // through OpenVinoGraphBackend::compileIslandModel, the one compile step
  // buildIsland takes, under every precision an island holding the row can be
  // compiled under (OpenVinoGraphBackend::islandPrecisionsOf). OpenVINO
  // validates incrementally: every node constructor runs the SAME
  // validate_and_infer_types() a real build would, and the compile runs the
  // plugin's own passes over the result, so a rejection here is a rejection the
  // real build would also hit. Defined out of line, after emitOpenVinoDispatch,
  // next to a small ov::PartialShape helper; this declaration is the only
  // probe-specific code in this struct.
  kernelspec::ProbeResult probeEmission(const kernelspec::KernelLane<OpenVinoExprLane>& tables,
                                        const kernelspec::RowDispatch& dispatch);

  // The whole-space coordinate forms (IndexedWriteStageHooks.h's HasWholeSpaceCoordinates, ADR-0144):
  // Where's and where_np's one-input form through ov::op::v3::NonZero. Defined out of line, after
  // tokenStorage/reshapeTo/staticShapeOf, which the bodies call.
  kernelspec::RouteVerdict wholeSpaceCoordinatesReason(const kernelspec::CoordinateCompactionContract& contract);
  std::vector<Value> wholeSpaceCoordinates(const Value& condition,
                                           const kernelspec::CoordinateCompactionContract& contract);

  // ADR-0141 storage views across scratch (HasScratchRetype; DispatchIO::retypeScratchEdge):
  // delegates directly to openVinoStorageRetype (StorageBitcastOp).
  Value retypeScratch(const Value& value, DataType to);
};

using OvExprArgs = kernelspec::ExprStatementArgs<OpenVinoExprLane::Value>;

// The typed-plan cross-check (KernelExprEmitter.h's requireHeldValueType) judges this lane's value of every node
// against the plan's held type, and a lane without exprValueType is neither checked nor asked: the cross-check being
// live for this lane is a build-time fact.
static_assert(kernelspec::detail::LaneHeldValueTypes<OpenVinoExprLane>::value,
              "OpenVinoExprLane must answer exprValueType: the typed-plan cross-check reads it after every node");

// Vendor ABI serialization only: no KernelSpec, op identity, family decision,
// default semantic attribute, or callback is visible to this wrapper.
class OpenVinoApiAttributes : public ov::AttributeVisitor {
 public:
  explicit OpenVinoApiAttributes(const std::vector<kernelspec::ProgramAttribute>& attributes)
      : attributes_(attributes) {}

  const kernelspec::ProgramAttribute& take(const std::string& name, kernelspec::ProgramAttribute::Kind kind) {
    const auto found = std::find_if(attributes_.begin(), attributes_.end(),
        [&](const kernelspec::ProgramAttribute& attribute) { return attribute.name == name; });
    if (found == attributes_.end() || found->kind != kind || !used_.insert(name).second)
      THROW_EXCEPTION(("OpenVINO API attribute is missing, duplicated or mistyped: " + name).c_str());
    return *found;
  }
  void finish() const {
    if (used_.size() != attributes_.size())
      THROW_EXCEPTION("OpenVINO API mapping contains an attribute the target ABI did not consume");
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<void>&) override {
    THROW_EXCEPTION(("OpenVINO API attribute has an unsupported serialization type: " + name).c_str());
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
    adapter.set(take(name, kernelspec::ProgramAttribute::Kind::TEXT).text);
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
    const auto& values = take(name, kernelspec::ProgramAttribute::Kind::INTEGERS).integers;
    if (values.size() != 1 || (values[0] != 0 && values[0] != 1))
      THROW_EXCEPTION("OpenVINO API boolean requires exactly one 0/1 value");
    adapter.set(values[0] != 0);
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
    integerScalar(name, adapter);
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
    realScalar(name, adapter);
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
    integerVector(name, adapter);
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<double>>& adapter) override {
    realVector(name, adapter);
  }

  // OV serializes Strides/Shape through unsigned vectors, AxisSet through
  // signed vectors, and epsilon-like attributes through float or double.
  // Check the actual ABI width instead of letting AttributeAdapter silently
  // wrap a negative padding/stride or truncate an out-of-range scalar.
#define SD_OV_INTEGER_ATTRIBUTE(T) \
  void on_adapter(const std::string& name, ov::ValueAccessor<T>& adapter) override { integerScalar(name, adapter); } \
  void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<T>>& adapter) override { \
    integerVector(name, adapter); \
  }
  SD_OV_INTEGER_ATTRIBUTE(int8_t)
  SD_OV_INTEGER_ATTRIBUTE(int16_t)
  SD_OV_INTEGER_ATTRIBUTE(int32_t)
  SD_OV_INTEGER_ATTRIBUTE(uint8_t)
  SD_OV_INTEGER_ATTRIBUTE(uint16_t)
  SD_OV_INTEGER_ATTRIBUTE(uint32_t)
  SD_OV_INTEGER_ATTRIBUTE(uint64_t)
#undef SD_OV_INTEGER_ATTRIBUTE
  void on_adapter(const std::string& name, ov::ValueAccessor<float>& adapter) override { realScalar(name, adapter); }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<float>>& adapter) override {
    realVector(name, adapter);
  }

 private:
  template <typename T>
  static T checkedInteger(LongType value) {
    if constexpr (std::is_signed<T>::value) {
      if (value < static_cast<LongType>(std::numeric_limits<T>::min()) ||
          value > static_cast<LongType>(std::numeric_limits<T>::max()))
        THROW_EXCEPTION("OpenVINO API integer attribute is outside its ABI range");
    } else {
      if (value < 0 || static_cast<uint64_t>(value) > std::numeric_limits<T>::max())
        THROW_EXCEPTION("OpenVINO API unsigned attribute is outside its ABI range");
    }
    return static_cast<T>(value);
  }
  template <typename T>
  static T checkedReal(double value) {
    if (std::isfinite(value) && (value < -std::numeric_limits<T>::max() || value > std::numeric_limits<T>::max()))
      THROW_EXCEPTION("OpenVINO API real attribute is outside its ABI range");
    return static_cast<T>(value);
  }
  template <typename T>
  void integerScalar(const std::string& name, ov::ValueAccessor<T>& adapter) {
    const auto& values = take(name, kernelspec::ProgramAttribute::Kind::INTEGERS).integers;
    if (values.size() != 1) THROW_EXCEPTION("OpenVINO API integer requires exactly one value");
    adapter.set(checkedInteger<T>(values[0]));
  }
  template <typename T>
  void realScalar(const std::string& name, ov::ValueAccessor<T>& adapter) {
    const auto& values = take(name, kernelspec::ProgramAttribute::Kind::REALS).reals;
    if (values.size() != 1) THROW_EXCEPTION("OpenVINO API real requires exactly one value");
    adapter.set(checkedReal<T>(values[0]));
  }
  template <typename T>
  void integerVector(const std::string& name, ov::ValueAccessor<std::vector<T>>& adapter) {
    const auto& values = take(name, kernelspec::ProgramAttribute::Kind::INTEGERS).integers;
    std::vector<T> converted;
    converted.reserve(values.size());
    for (LongType value : values) converted.push_back(checkedInteger<T>(value));
    adapter.set(converted);
  }
  template <typename T>
  void realVector(const std::string& name, ov::ValueAccessor<std::vector<T>>& adapter) {
    const auto& values = take(name, kernelspec::ProgramAttribute::Kind::REALS).reals;
    std::vector<T> converted;
    converted.reserve(values.size());
    for (double value : values) converted.push_back(checkedReal<T>(value));
    adapter.set(converted);
  }
  const std::vector<kernelspec::ProgramAttribute>& attributes_;
  std::unordered_set<std::string> used_;
};

const OvValue& operand(const OpenVinoExprLane::Value* value) { return *value; }

// Marks `value`'s producer ov::StorageExact so the CPU plugin's patched
// ConvertPrecision pass (pinned to this backend's global
// inference_precision(f32), OpenVinoGraphBackend.cpp) skips it instead of
// silently re-typing it to f32 (patch_openvino.cmake's storage_is_exact
// guard) -- the same rule OpenVinoRealConversionLane::holdStorage applies
// further down this file for exactly these five types. A node of one of
// them is never the pass's own target precision, so leaving it unmarked
// while a sibling operand of the SAME original type happens to stay
// protected (or vice versa) fails a strict type-merge check (Select's
// element::Type::merge) during compile_model -- never at construction,
// where both sides still agreed. Every multi-operand join below
// (leftOperand's integral zero, laneArith's ADD/SUB/MUL, exactDivide's DIV,
// kexprCompare's CMP_*, kexprTruth's zero-vs-x NotEqual, laneSelect's arms)
// applies it.
// The producer is never marked when it is a v1::Select. The mark makes the
// pass skip a node whole, and the skip drops the one fix-up a Select needs
// from it: fuse_type_to_logical re-types the boolean condition feeding it to
// u8, which only convert_node_input_precision's extend_select_type pairs
// with the Select. A marked Select keeps a plain v1::Select over a u8
// condition, and compile_model rejects it ("Argument 0 must have boolean
// element type (element type: u8)"). A Select has no element type of its own
// to protect: it re-infers its type from its data operands, which their own
// producers hold (holdStorage's rule: the joining Select is not marked).
// Nor is a v3::ScatterUpdate marked (tensorizedScatterUnique), for the same
// reason and a measured one of its own: its type is its data operand's,
// which tensorizedScatterUnique holds together with the updates, and a
// marked ScatterUpdate reaches the plugin with the i64 offsets the pass
// narrows to i32 everywhere else (tensorizedScatterUnique's note). A value
// read back from a scatter is therefore held through the scatter's own
// operands: holdStorageOperand's walk stops at the unmarked ScatterUpdate.
// Nor is a v1::Reshape marked: Reshape is type-preserving (it inherits its
// element type from input 0), whereas OpenVINO's ReshapeSequenceFusion fuses
// consecutive Reshapes into a new Reshape with an i64 target-shape Constant
// and OR-merges StorageExact onto it; ConvertPrecision then skips the fused
// Reshape and leaves the i64 shape constant, which oneDNN rejects ("CPU plugin
// does not support i64 for use with oneDNN", measured on sparse_mul_mat and
// vision_encode_patches at F16/BF16). Holding input 0 keeps the data producer
// exact while leaving Reshape's shape constant subject to ConvertPrecision.
void holdStorageOperand(const OvValue& value);

void markStorageExactIfNarrow(const OvValue& value) {
  const ov::element::Type type = value.get_element_type();
  if (type != ov::element::f16 && type != ov::element::bf16 && type != ov::element::f64 &&
      type != ov::element::i64 && type != ov::element::u64)
    return;
  const std::shared_ptr<ov::Node> producer = value.get_node_shared_ptr();
  if (ov::is_type<ov::op::v1::Reshape>(producer)) {
    holdStorageOperand(producer->input_value(0));
    return;
  }
  if (ov::is_type<ov::op::v1::Select>(producer) || ov::is_type<ov::op::v3::ScatterUpdate>(producer)) return;
  producer->get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
}

// copy_runtime_info for a clone of `source` (a Loop or branch body closing over
// its outer graph). StorageExact is OR-merged onto the clone, and a node with a
// boolean output never carries it: the patched ConvertPrecision pass skips an
// exact node whole, which leaves its boolean output a boolean the CPU plugin's
// Eltwise has no store for (the pass re-types a boolean output to u8 only on a
// node it visits). A truth value inside a body is held as u8 (heldTruth).
void cloneRuntimeInfo(const std::shared_ptr<ov::Node>& source, const std::shared_ptr<ov::Node>& clone) {
  ov::copy_runtime_info(source, clone);
  for (size_t i = 0; i < clone->get_output_size(); ++i) {
    if (clone->get_output_element_type(i) == ov::element::boolean) {
      clone->get_rt_info().erase(ov::StorageExact::get_type_info_static());
      return;
    }
  }
}

// OpenVINO's Constant::create<T> range-checks a value whose type T differs
// from the target storage type (in_t_range<ET>, src/core/src/op/constant.cpp),
// and that check rejects +-infinity for every floating storage type narrower
// than or equal to T even though IEEE-754 represents it exactly in all of
// them (reduce_max / reduce_min / reduce_norm_max's MAX/MIN identity is
// -inf/+inf; the logsumexp max-shift uses the same identity). Building the
// literal already in the target host type takes OpenVINO's same-type path,
// which copies the bits with no range check, so +-infinity (and any other
// value every one of these storage types represents) survives exactly.
// Integral callers already pass T matching `type` exactly (literalValue's
// per-type dispatch), so they fall through to the generic path unchanged.
template <typename T>
OvValue scalarConstant(const ov::element::Type& type, T value) {
  if (type == ov::element::f32)
    return ov::op::v0::Constant::create(type, ov::Shape{}, {static_cast<float>(value)})->output(0);
  if (type == ov::element::f16)
    return ov::op::v0::Constant::create(type, ov::Shape{}, {ov::float16(static_cast<float>(value))})->output(0);
  if (type == ov::element::bf16)
    return ov::op::v0::Constant::create(type, ov::Shape{}, {ov::bfloat16(static_cast<float>(value))})->output(0);
  return ov::op::v0::Constant::create(type, ov::Shape{}, {value})->output(0);
}

// ── The INTEGRAL carrier ────────────────────────────────────────────────────
//
// The CPU plugin's eltwise JIT runs a fused chain in one precision every op
// in it supports (jit_eltwise_common.cpp get_precision). Comparisons and
// logical ops exist only in f32, so a chain holding one -- and a Select fused
// with one -- computes its i32 operands in f32, exact only below 2^24
// (measured: Less, a Select with a constant arm and i32 Divide all turn
// 16777217 into 16777216). i32 Add / Subtract / Multiply fuse only with other
// i32 arithmetic and wrap exactly; the bitwise ops never fuse and are exact
// (Eltwise::canFuse). i8/u8 Add/Subtract saturate, an i16/u16 value is held
// in i32 between nodes without wrapping, and u32 is held as i32 bits (a u32
// Constant of 2^31 or more saturates).
//
// So an 8/16/32-bit INTEGRAL invocation computes in an i32 carrier. An
// 8/16-bit value is held as its exact value, wrapped into its type after
// every op that can leave it (wrapCarrier); below 2^16 it is exact in f32, so
// the plugin's own comparisons, Select and truncating Divide are exact on it.
// A 32-bit value is held as its bit pattern: its comparisons, Select and
// unsigned order compose from the bitwise ops and wrapping Add / Subtract,
// and its DIV is the plugin's Divide where the walk proves its operands
// within 2^24 (ExprLaneTable::quotientsThrough), composeIntegerLongQuotient's
// shift-subtract division over those same exact primitives everywhere else
// (OpenVinoQuotientConversionLane).
// Each composition below was measured exact on the CPU plugin over every
// pair of a set of edge values (2^24 +- 1, 2^31 - 1, INT32_MIN, 2^32 - 1 as
// u32, ...), standalone and fused into its neighbours.

OvValue i32Constant(int32_t value) { return scalarConstant<int32_t>(ov::element::i32, value); }

template <typename Int>
OvValue i32VectorConstant(const std::vector<Int>& values) {
  std::vector<int32_t> narrow(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const int64_t v = static_cast<int64_t>(values[i]);
    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max())
      THROW_EXCEPTION("OpenVinoKernelExprLane: shape/index constant exceeds int32 range");
    narrow[i] = static_cast<int32_t>(v);
  }
  return ov::op::v0::Constant::create(ov::element::i32, {narrow.size()}, narrow)->output(0);
}

// What heldAsConstant derived for a node, kept for the emission in progress
// (OvConstnessScope). A node's inputs are fixed once it is built, so its
// answer never changes. The node is held weakly: an entry whose node has died
// reads as absent, so a later node allocated at the same address is derived
// afresh instead of inheriting the dead node's answer, and no node outlives
// the emission's own references because of the memo.
struct OvConstness {
  std::weak_ptr<const ov::Node> node;
  bool constant = false;
};
using OvConstnessMemo = std::unordered_map<const ov::Node*, OvConstness>;
thread_local OvConstnessMemo* tl_constnessMemo = nullptr;

// What constantOf folded a node's outputs to (empty: the node does not fold),
// kept for the emission in progress (OvConstnessScope) under the same rule as
// OvConstness: the node is held weakly, so an entry whose node has died reads
// as absent and a later node at the same address is folded afresh.
struct OvFolded {
  std::weak_ptr<const ov::Node> node;
  ov::OutputVector outputs;
};
using OvFoldMemo = std::unordered_map<const ov::Node*, OvFolded>;
thread_local OvFoldMemo* tl_foldMemo = nullptr;

// One emission's constness and fold memos. The long compositions ask per step
// over a graph every step extends (composeIntegerLongQuotient: several asks for
// each of a 32-bit quotient's 32 steps); without the memo each ask re-walks the
// whole ancestry, which measured as 76% of the catalog census's CPU time
// (perf, OpenVinoExprLane::probeEmission -> kexprDivide -> signedBelowMask ->
// leftOperand). Inside a scope each node is derived once.
// The fold memo is the same fix for the constant case: when the ancestry is
// all constants (a whole-matmul input's index arithmetic over static shapes),
// every bitwise op of the quotient chain used to re-run constant_fold over the
// whole chain built so far in a fresh per-call map -- quadratic in the chain,
// measured as every native stack sample of the OpenVINO loha_matmul_bp F32
// catalog probe (foldBitwise -> constantOf, recursion up to ~160 deep, malloc
// in constantOf) while that one cell grew RSS by 3.2 GB. Inside a scope each
// node is folded once.
class OvConstnessScope {
 public:
  OvConstnessScope() : previous_(tl_constnessMemo), previousFolds_(tl_foldMemo) {
    tl_constnessMemo = &memo_;
    tl_foldMemo = &folds_;
  }
  ~OvConstnessScope() {
    tl_constnessMemo = previous_;
    tl_foldMemo = previousFolds_;
  }
  OvConstnessScope(const OvConstnessScope&) = delete;
  OvConstnessScope& operator=(const OvConstnessScope&) = delete;

 private:
  OvConstnessMemo memo_;
  OvConstnessMemo* previous_;
  OvFoldMemo folds_;
  OvFoldMemo* previousFolds_;
};

// Whether `value` reaches no Parameter (a ShapeOf of a static shape is a
// constant), so the plugin's constant folding leaves a Constant in its place.
// Outside an OvConstnessScope the memo lives for this one call.
bool heldAsConstant(const OvValue& value) {
  OvConstnessMemo local;
  OvConstnessMemo& memo = tl_constnessMemo != nullptr ? *tl_constnessMemo : local;
  const auto record = [&memo](const ov::Node* node, bool constant) {
    memo[node] = OvConstness{node->shared_from_this(), constant};
  };
  enum class Constness { CONSTANT, COMPUTED, OPEN };
  // `node`'s answer from the memo or from its own kind alone, else OPEN: its
  // inputs decide.
  const auto classify = [&memo, &record](const ov::Node* node) {
    const auto found = memo.find(node);
    if (found != memo.end() && !found->second.node.expired())
      return found->second.constant ? Constness::CONSTANT : Constness::COMPUTED;
    if (ov::is_type<ov::op::v0::Parameter>(node) || ov::pass::constant_folding_is_disabled(node))
      return Constness::COMPUTED;
    const bool shapeOf = ov::is_type<ov::op::v0::ShapeOf>(node) || ov::is_type<ov::op::v3::ShapeOf>(node);
    if (shapeOf && node->get_input_partial_shape(0).is_static()) {
      record(node, true);
      return Constness::CONSTANT;
    }
    return Constness::OPEN;
  };
  struct Open {
    const ov::Node* node;
    size_t nextInput;
  };
  Constness state = classify(value.get_node());
  if (state != Constness::OPEN) return state == Constness::CONSTANT;
  // The open nodes from `value` down to the one being read: every one of them
  // reaches whatever the deepest reaches.
  std::vector<Open> path{{value.get_node(), 0}};
  while (!path.empty()) {
    Open& open = path.back();
    if (open.nextInput == open.node->get_input_size()) {
      record(open.node, true);
      path.pop_back();
      continue;
    }
    const ov::Node* input = open.node->get_input_node_ptr(open.nextInput++);
    state = classify(input);
    if (state == Constness::COMPUTED) {
      for (const Open& reaching : path) record(reaching.node, false);
      return false;
    }
    if (state == Constness::OPEN) path.push_back({input, 0});
  }
  return true;
}

// OpenVINO has no evaluator for the v13/v15 bitwise ops (BinaryElementwiseBitwise
// declares no evaluate), so ConstantFolding keeps one over constants as a runtime
// node. The CPU plugin computes such a node once at graph init, shares its memory
// across infer requests, and lets a non-constant Eltwise consumer on port 0 run in
// place over it: measured, the BAND_MASK index select ANDed every later band into
// its "constant" indices, so after a (0, 0) band every step kept only the diagonal
// (cpu-inc37-01-ov-band-diag.log, OpenVinoBandBoundRefreshIsolationTest). The
// bitwise helpers therefore fold constant operands here, wrapped in the operands'
// own integral type exactly as the op wraps. u32 is not folded: the plugin holds
// it as i32 bits and saturates a u32 constant of 2^31 or more (convertTo).
bool foldableIntegral(const ov::element::Type& type) {
  return type == ov::element::i8 || type == ov::element::i16 || type == ov::element::i32 ||
         type == ov::element::i64 || type == ov::element::u8 || type == ov::element::u16;
}

// `value` as a Constant when it reaches no Parameter and every node on the way
// evaluates as ConstantFolding evaluates it (a ShapeOf of a static shape
// included, as in heldAsConstant), else null. A node kept out of folding
// (convertTo's u32 Convert) declines in its own constant_fold.
std::shared_ptr<ov::op::v0::Constant> constantOf(const OvValue& value, OvFoldMemo& folded) {
  const std::shared_ptr<ov::Node> node = value.get_node_shared_ptr();
  if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) return constant;
  auto found = folded.find(node.get());
  if (found != folded.end() && found->second.node.expired()) {
    folded.erase(found);
    found = folded.end();
  }
  if (found == folded.end()) {
    ov::OutputVector outputs(node->get_output_size());
    const bool shapeOf = ov::is_type<ov::op::v0::ShapeOf>(node) || ov::is_type<ov::op::v3::ShapeOf>(node);
    bool resolved = !ov::is_type<ov::op::v0::Parameter>(node);
    ov::OutputVector inputs;
    if (shapeOf && node->get_input_partial_shape(0).is_static()) {
      inputs = node->input_values();
    } else {
      for (const OvValue& input : node->input_values()) {
        const auto constant = resolved ? constantOf(input, folded) : nullptr;
        resolved = constant != nullptr;
        inputs.push_back(constant);
      }
    }
    if (!resolved || !node->constant_fold(outputs, inputs)) outputs.clear();
    found = folded.emplace(node.get(), OvFolded{node, std::move(outputs)}).first;
  }
  if (found->second.outputs.empty()) return nullptr;
  return ov::as_type_ptr<ov::op::v0::Constant>(found->second.outputs[value.get_index()].get_node_shared_ptr());
}

int64_t wrapToType(const ov::element::Type& type, int64_t value) {
  const size_t bits = type.bitwidth();
  if (bits >= 64) return value;
  const uint64_t low = static_cast<uint64_t>(value) & ((uint64_t{1} << bits) - 1u);
  if (!type.is_signed()) return static_cast<int64_t>(low);
  const uint64_t sign = uint64_t{1} << (bits - 1);
  return static_cast<int64_t>((low ^ sign) - sign);
}

// The element of an operand of `shape` that numpy broadcasting pairs with
// element `outIndex` of `out`.
size_t broadcastIndex(const ov::Shape& out, const ov::Shape& shape, size_t outIndex) {
  size_t index = 0;
  size_t stride = 1;
  for (size_t k = 0; k < out.size(); ++k) {
    const size_t coordinate = outIndex % out[out.size() - 1 - k];
    outIndex /= out[out.size() - 1 - k];
    if (k >= shape.size()) continue;
    const size_t extent = shape[shape.size() - 1 - k];
    if (extent != 1) index += coordinate * stride;
    stride *= extent;
  }
  return index;
}

// `node` (a bitwise op) as a Constant when every operand reaches only
// constants, else its own output; `apply(a, b, result)` declines a pair the
// op does not define.
template <typename Apply>
OvValue foldBitwise(const std::shared_ptr<ov::Node>& node, Apply apply) {
  const ov::element::Type type = node->get_output_element_type(0);
  if (!foldableIntegral(type) || !node->get_output_partial_shape(0).is_static()) return node->output(0);
  // The emission's fold memo (OvConstnessScope), else one for this call.
  OvFoldMemo local;
  OvFoldMemo& folded = tl_foldMemo != nullptr ? *tl_foldMemo : local;
  std::vector<std::shared_ptr<ov::op::v0::Constant>> operands;
  for (const OvValue& input : node->input_values()) {
    // An operand that reaches a Parameter folds to nothing, and the emission's
    // constness memo answers that once per node. constantOf would walk the
    // operand's whole ancestry for every bitwise op a long composition builds
    // (kexprDivide's shifts and masks): measured as 12 of 22 native stack
    // samples of the catalog census, in recursion up to 239 frames deep.
    if (!heldAsConstant(input)) return node->output(0);
    auto constant = constantOf(input, folded);
    if (constant == nullptr || constant->get_element_type() != type) return node->output(0);
    operands.push_back(std::move(constant));
  }
  const ov::Shape& shape = node->get_output_shape(0);
  const std::vector<int64_t> first = operands[0]->cast_vector<int64_t>();
  const std::vector<int64_t> second = operands.size() > 1 ? operands[1]->cast_vector<int64_t>() : std::vector<int64_t>{};
  std::vector<int64_t> values(ov::shape_size(shape));
  for (size_t i = 0; i < values.size(); ++i) {
    const int64_t a = first[broadcastIndex(shape, operands[0]->get_shape(), i)];
    const int64_t b = operands.size() > 1 ? second[broadcastIndex(shape, operands[1]->get_shape(), i)] : 0;
    int64_t result = 0;
    if (!apply(a, b, result)) return node->output(0);
    values[i] = wrapToType(type, result);
  }
  return ov::op::v0::Constant::create(type, shape, values)->output(0);
}

OvValue bitAnd(const OvValue& a, const OvValue& b) {
  return foldBitwise(std::make_shared<ov::op::v13::BitwiseAnd>(a, b),
                     [](int64_t x, int64_t y, int64_t& r) { r = x & y; return true; });
}
OvValue bitOr(const OvValue& a, const OvValue& b) {
  return foldBitwise(std::make_shared<ov::op::v13::BitwiseOr>(a, b),
                     [](int64_t x, int64_t y, int64_t& r) { r = x | y; return true; });
}
OvValue bitXor(const OvValue& a, const OvValue& b) {
  return foldBitwise(std::make_shared<ov::op::v13::BitwiseXor>(a, b),
                     [](int64_t x, int64_t y, int64_t& r) { r = x ^ y; return true; });
}
OvValue bitNot(const OvValue& a) {
  return foldBitwise(std::make_shared<ov::op::v13::BitwiseNot>(a),
                     [](int64_t x, int64_t, int64_t& r) { r = ~x; return true; });
}
OvValue shiftLeft(const OvValue& a, const OvValue& n) {
  const auto bits = static_cast<int64_t>(a.get_element_type().bitwidth());
  return foldBitwise(std::make_shared<ov::op::v15::BitwiseLeftShift>(a, n), [bits](int64_t x, int64_t s, int64_t& r) {
    if (s < 0 || s >= bits) return false;
    r = static_cast<int64_t>(static_cast<uint64_t>(x) << s);
    return true;
  });
}
// Arithmetic on i32: the sign fills. A folded signed value is held sign-extended
// and an unsigned one zero-extended, so >> on it is the op's own shift.
OvValue shiftRight(const OvValue& a, const OvValue& n) {
  const auto bits = static_cast<int64_t>(a.get_element_type().bitwidth());
  return foldBitwise(std::make_shared<ov::op::v15::BitwiseRightShift>(a, n), [bits](int64_t x, int64_t s, int64_t& r) {
    if (s < 0 || s >= bits) return false;
    r = x >> s;
    return true;
  });
}

// x >> n for an UNSIGNED value held in a signed register of its own width
// (UINT32 in i32): BitwiseRightShift on the signed register fills the sign, so
// the top n bits are cleared afterwards. Those bits are (-1 << (bits-1-n)) << 1,
// which never shifts by the full width (n == 0 gives 0, n == bits-1 all but bit
// 0). `n` is already clamped to [0, bits) by composeIntegerShift.
OvValue logicalShiftRight(const OvValue& a, const OvValue& n) {
  const ov::element::Type type = a.get_element_type();
  const int64_t bits = static_cast<int64_t>(type.bitwidth());
  const OvValue ones = scalarConstant<int64_t>(type, -1);
  const OvValue inner = std::make_shared<ov::op::v1::Subtract>(scalarConstant<int64_t>(type, bits - 1), n)->output(0);
  const OvValue high = shiftLeft(shiftLeft(ones, inner), scalarConstant<int64_t>(type, 1));
  return bitAnd(shiftRight(a, n), bitNot(high));
}

// SHR at `type`'s own semantics: logical for an unsigned type the register holds
// at full width (its top bit is the register's sign bit), arithmetic otherwise.
// A narrower unsigned value is zero-extended, so the arithmetic shift already
// is its logical one.
OvValue shiftRightAs(const OvValue& a, const OvValue& n, DataType type) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(type);
  const bool fullWidthUnsigned =
      info.isUnsignedInteger() && static_cast<size_t>(info.valueBits) == a.get_element_type().bitwidth();
  return fullWidthUnsigned ? logicalShiftRight(a, n) : shiftRight(a, n);
}

// All ones where the i32 `v` is negative, else 0.
OvValue signMask(const OvValue& v) { return shiftRight(v, i32Constant(31)); }

// All ones where the boolean `b` is true, else 0: ~(b + -1), never a Select.
OvValue boolMask(const OvValue& b) {
  const OvValue one = std::make_shared<ov::op::v0::Convert>(b, ov::element::i32)->output(0);
  return bitNot(std::make_shared<ov::op::v1::Add>(one, i32Constant(-1))->output(0));
}

// `t` where `mask` is all ones and `f` where it is 0: f ^ ((t ^ f) & mask),
// the Select of i32 data that never passes through f32. Fold constant scalar
// all-ones / all-zeros masks (e.g. composeIntegerShift's constant in-range
// guard) directly when the surviving branch already carries the broadcast shape.
OvValue blend(const OvValue& mask, const OvValue& t, const OvValue& f) {
  if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(mask.get_node_shared_ptr());
      c && c->get_shape().empty() && c->get_element_type().is_integral_number()) {
    const int64_t m = c->cast_vector<int64_t>()[0];
    const ov::PartialShape& ts = t.get_partial_shape();
    const ov::PartialShape& fs = f.get_partial_shape();
    const bool sameShape = ts.is_static() && fs.is_static() && ts == fs;
    if (m == -1 && (sameShape || (fs.is_static() && fs.rank().get_length() == 0))) return t;
    if (m == 0 && (sameShape || (ts.is_static() && ts.rank().get_length() == 0))) return f;
  }
  return bitXor(f, bitAnd(bitXor(t, f), mask));
}

// `x` (any real element type) narrowed or widened into `target` via the
// plugin's own Convert, into a fixed target integer type outside any lane
// carrier (realOf's narrow-conversion helper further down this file uses
// it directly); unrelated to the INTEGRAL carrier below, so it is not a
// composeIntegerWrap call despite the similar shape.
OvValue wrapInt(const OvValue& v, int bits, bool isSigned) {
  if (bits >= 32) return v;
  if (!isSigned) return bitAnd(v, i32Constant(static_cast<int32_t>((1u << bits) - 1u)));
  const OvValue spare = i32Constant(32 - bits);
  return shiftRight(shiftLeft(v, spare), spare);
}

// A literal the walk resolved (ExprLiteral): already the central rule's bit
// pattern (literal.bits -- ReduceContract.h integralConstantBits; this
// replaces the former per-statement static_cast<int64_t>(value) straight off
// the raw double, undefined behavior for a +-inf reduction identity sentinel)
// at `literal.type` -- the position carrier's own INT64 regardless of the
// row's own i32-carried compute type (ADR-0154), the row's declared compute
// type (== lane.boundCompute()) otherwise. A 64-bit or BOOL literal.type
// materializes as a genuine OV element of that exact type, never through the
// i32 carrier (which has no room for a 64-bit value and never holds BOOL);
// every narrower literal.type packs into the i32 carrier exactly as this
// lane's own carrier convention always has (lane.carriedBits/
// lane.carriedSigned -- "The INTEGRAL carrier" essay above kexprConstant),
// now packing the already-resolved `literal.bits` instead of re-deriving
// them. A float literal (never a position carrier: those are always
// literal.integral) takes `literal.value` directly, at `lane.compute` --
// always equal to `literal.type` in that case.
OvValue literalValue(const OpenVinoExprLane& lane, const kernelspec::ExprLiteral& literal) {
  if (!literal.integral) return scalarConstant<double>(lane.compute, literal.value);
  // select/Where's BOOL-value signature (KernelSpecOpTable.cpp,
  // integralSelectionSignature(KDT_BOOL) in the one truthSelectionSignatures
  // list both rows register) runs INTEGRAL with lane.compute == boolean; truthy()'s own
  // CONST_F(0.0) materializes here exactly as it does for every carried
  // width below.
  if (literal.type == DataType::BOOL) return scalarConstant<bool>(ov::element::boolean, literal.bits != 0);
  // A position-carrier literal rests on the i32 carrier every position of this lane rests on (emitOpenVinoNodePolicy),
  // in every walk: central admission proves each position within INT32 (positionsOnNarrowCarrier, KernelExprEmitter.h
  // checkComposedExprLane's derived-position bound) and resolves a position-carrier infinity to the carrier's own
  // extreme (narrowPositionCarrierSentinel). A literal outside INT32 would be cut to its low word, so it is refused.
  if (literal.positionCarrier) {
    const int64_t value = static_cast<int64_t>(literal.bits);
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max())
      THROW_EXCEPTION((std::string("OpenVinoKernelExprLane: the position literal ") + std::to_string(value) +
                       " does not fit the i32 carrier this lane holds a position on")
                          .c_str());
    return i32Constant(static_cast<int32_t>(value));
  }
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(literal.type);
  if (info.valueBits == 64) {
    const ov::element::Type dtype = kernelspec::openVinoStorageElements()(literal.type);
    if (info.isUnsignedInteger()) return scalarConstant<uint64_t>(dtype, literal.bits);
    return scalarConstant<int64_t>(dtype, static_cast<int64_t>(literal.bits));
  }
  const uint32_t low = static_cast<uint32_t>(literal.bits);
  const int spare = 32 - lane.carriedBits;
  if (spare == 0) return i32Constant(static_cast<int32_t>(low));
  if (!lane.carriedSigned) return i32Constant(static_cast<int32_t>(low & ((1u << lane.carriedBits) - 1u)));
  return i32Constant(static_cast<int32_t>(low << spare) >> spare);
}

OvValue isNan(const OvValue& x) { return std::make_shared<ov::op::v1::NotEqual>(x, x)->output(0); }

// The left operand of a Divide or Subtract over `a` and `b`. The CPU plugin
// fuses a Divide or Subtract whose other operand is a constant into the
// producer's post-ops as a scale or shift (Reduce, MatMul, FullyConnected and
// Convolution fusing through Node::canBePerformedAsScaleShift), and
// Node::getScalesAndShifts applies the constant as the divisor or subtrahend
// on either port: Divide(c, x) runs as x / c and Subtract(c, x) as x - c. A
// constant `a` over a computed `b` is therefore presented as a value that is
// a everywhere and which the fusing never reads as a constant weight:
// Select(isnan(b), a, a) for a real `a` (a NaN b included), a | (b & 0) for
// an integer one, whose Select would run in f32 fused with its isnan.
OvValue leftOperand(const OvValue& a, const OvValue& b) {
  if (!heldAsConstant(a) || heldAsConstant(b)) return a;
  if (a.get_element_type().is_integral_number()) {
    const OvValue zero = ov::op::v0::Constant::create(b.get_element_type(), ov::Shape{}, {0})->output(0);
    // b/zero join a BitwiseAnd (then OR with a). laneArith's own SUB case
    // never reaches here with a 64-bit pair (carriedBits == 64 is declined
    // before SUB), but a native INT64/UINT64 DIV is not carrier-wrapped at
    // all (OpenVinoQuotientConversionLane::binary falls through straight to
    // exactDivide -> this function whenever valueBits != 32) -- b keeps its
    // real i64/u64 storage type there, and this freshly-built zero must
    // match it exactly through compile_model, same hazard laneSelect
    // already guards against below.
    markStorageExactIfNarrow(a);
    markStorageExactIfNarrow(b);
    markStorageExactIfNarrow(zero);
    return bitOr(a, bitAnd(b, zero));
  }
  return std::make_shared<ov::op::v1::Select>(isNan(b), a, a)->output(0);
}

// All ones where a < b as signed 32-bit integers: the sign of
// d ^ ((a ^ b) & (d ^ a)) for the wrapping d = a - b (Hacker's Delight 2-12),
// with no comparison of the values themselves.
OvValue signedBelowMask(const OvValue& a, const OvValue& b) {
  const OvValue d = std::make_shared<ov::op::v1::Subtract>(leftOperand(a, b), b)->output(0);
  return signMask(bitXor(d, bitAnd(bitXor(a, b), bitXor(d, a))));
}

// a < b in the carried 32-bit type's own order: an unsigned pattern orders
// as the signed one with its sign bit flipped. `signedOrder` is the walk's
// own ExprStatementArgs::compare (kexprCompare below), never this lane's
// ambient lane.carriedSigned -- the two agree for every node reaching this
// (a 32-bit carrier value is never a position carrier: that is always
// INT64, which never takes this bit-pattern path), but the comparison's own
// ordering is the walk's fact to hand down, not this lane's to re-derive.
OvValue belowMask(bool signedOrder, const OvValue& a, const OvValue& b) {
  if (signedOrder) return signedBelowMask(a, b);
  const OvValue signBit = i32Constant(std::numeric_limits<int32_t>::min());
  return signedBelowMask(bitXor(a, signBit), bitXor(b, signBit));
}

OvValue maskIsSet(const OvValue& mask) {
  return std::make_shared<ov::op::v1::NotEqual>(mask, i32Constant(0))->output(0);
}

// ── The carrier rule ────────────────────────────────────────────────────────
//
// One rule decides what the plugin is shown for an integer value: an integer of
// 8, 16 or 32 bits lives on the i32 carrier, in the canonical form of its own
// type ("The INTEGRAL carrier" above: an 8/16-bit value as its exact sign- or
// zero-extended value, a 32-bit one as its bit pattern), and no node of its own
// element type -- u8, i8, u16, i16, u32 -- is the operand or the result of an
// arithmetic, bitwise, shift or compare node. Those types exist in a graph only
// at the storage boundary (atStorage), as a Convert out of the carrier. A node
// at one of them beside an i32 one is what the plugin re-types unevenly: it maps
// u32 to i32 and re-types the Constants beside it, but a StorageExact Convert
// stays u32, and BitwiseRightShift(u32, i32) fails compile_model's element-type
// merge. A truth value is the one other value the plugin stores at a width of
// its own, u8 {0, 1} (heldTruth).
//
// A 64-bit integer is not carried: the plugin runs no 8-byte Eltwise at all
// (admitOpenVinoNodePolicy), so it is only ever a bit pattern moved by the
// storage nodes below (StorageSelectOp, StorageTruthOp, StorageBitcastOp,
// StorageWordsOp), and computed, where a conversion needs its value, as four
// 16-bit limbs on the i32 carrier (OvLimbs64, after StorageWordsOp).
//
// The rule itself is not stated here. HoldableCarriers.h declares, per storage
// type, the carrier a whole-tensor vendor lane rests a value in and how a truth
// value is held and released; this lane maps that declaration to its own
// element types and primitives: carrierElement (a storage's carrier as an
// OpenVINO element type), carriedInteger, heldTruth / releasedTruth (the
// composeTruthHold / composeTruthRelease of the held-truth lane below),
// carrierSelect (composeIntegerCarrierSelect over the carrier adapter) and the
// holds* declaration of openVinoTensorTable.

// The element type the graph rests a value of `storage` at between its nodes:
// its carrier's OpenVINO element type. A storage with no stated carrier is one
// this lane does not hold.
ov::element::Type carrierElement(DataType storage) {
  const DataType carrier = kernelspec::holdableCarrierOf(storage);
  if (carrier == DataType::UNKNOWN)
    THROW_EXCEPTION("OpenVinoKernelExprLane: a value of a storage with no stated carrier reached the graph");
  return kernelspec::openVinoStorageElements()(carrier);
}

// Whether `type` is an integer the i32 carrier holds (8, 16 and 32 bits).
bool carriedInteger(DataType type) { return kernelspec::holdsOnIntegerCarrier(type); }

// The i32 that `type` (a carriedInteger type) holds the integer `value` as.
int32_t carrierValue(DataType type, int64_t value) {
  return static_cast<int32_t>(static_cast<uint32_t>(wrapToType(kernelspec::openVinoStorageElements()(type), value)));
}

OvValue carrierConstant(DataType type, int64_t value) { return i32Constant(carrierValue(type, value)); }

// A Convert into or out of u32 is kept out of constant folding: the plugin
// holds u32 as i32 bits and saturates a folded u32 constant of 2^31 or more,
// while the Convert itself is bit-preserving (measured).
OvValue convertTo(const OvValue& value, const ov::element::Type& target) {
  if (value.get_element_type() == target) return value;
  const auto convert = std::make_shared<ov::op::v0::Convert>(value, target);
  if (target == ov::element::u32 || value.get_element_type() == ov::element::u32)
    ov::pass::disable_constant_folding(convert);
  return convert->output(0);
}

// `value` of a carriedInteger `type`, held at its own element type or already
// on the carrier, as the carrier: a Convert out of u8 / i8 / u16 / i16 / u32
// (bit-preserving for u32, convertTo), none for an i32.
OvValue onCarrier(const OvValue& value, DataType type) {
  if (!carriedInteger(type))
    THROW_EXCEPTION("OpenVinoKernelExprLane: a value of a type with no integer carrier was put on the i32 carrier");
  return convertTo(value, carrierElement(type));
}

// The storage boundary: a carrier value of `type` as the node of `type`'s own
// element type, which an island's Result, a StorageBitcastOp or any consumer
// outside the carrier reads. The only place a carrier becomes u8 / i8 / u16 /
// i16 / u32.
OvValue atStorage(const OvValue& value, DataType type) {
  return convertTo(value, kernelspec::openVinoStorageElements()(type));
}

// Whether `element` is where a value of `type` rests: the element of its carrier (carrierElement: the i32 carrier of
// an integer of 8, 16 or 32 bits, u8 for a truth value) or, at the storage boundary, its own (atStorage).
bool restsAt(DataType type, const ov::element::Type& element) {
  ov::element::Type rests = ov::element::dynamic;
  const DataType carrier = kernelspec::holdableCarrierOf(type);
  if (carrier != DataType::UNKNOWN && kernelspec::openVinoStorageElements().find(carrier, rests) && rests == element)
    return true;
  return kernelspec::openVinoStorageElements().find(type, rests) && rests == element;
}

// Whether `value` is a truth value held as u8 {0, 1}, BOOL's carrier: the Convert of a boolean into that element
// that composeTruthHold makes (heldTruth), the one node that rests a value there.
bool isHeldTruth(const OvValue& value) {
  const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(value.get_node_shared_ptr());
  return convert != nullptr && value.get_element_type() == carrierElement(DataType::BOOL) &&
         convert->get_input_element_type(0) == kernelspec::openVinoStorageElements()(DataType::BOOL);
}

DataType OpenVinoExprLane::exprValueType(const Value& value) const {
  if (value.get_node() == nullptr) return DataType::UNKNOWN;
  if (value.get_node() == typedNode) return typedAs;
  // A position rests on the i32 carrier as the INT64 value the plan holds it in (positionNodes).
  if (isPositionNode(value.get_node())) return DataType::INT64;
  const ov::element::Type element = value.get_element_type();
  // The i32 carrier of an 8, 16 or 32-bit invocation holds that invocation's own integer type; an invocation with no
  // carrier (a float, BOOL or 64-bit one) holds an i32 as INT32, the type the element names.
  if (element == ov::element::i32 && carriedBits != 0 && carriedBits != 64)
    return kernelspec::integerDataType(carriedBits, carriedSigned);
  if (isHeldTruth(value)) return DataType::BOOL;
  return kernelspec::openVinoStorageElements().dataTypeOf(element);
}

// ConversionCompositions.h's ONE OpenVINO ConversionLane adapter (ADR-0154)
// for this lane's INTEGRAL i32 carrier: used by composeIntegerWrap
// (wrapCarrier below), composeIntegerShift (kexprShift), composeIntegerAbs
// and NEG's own composeIntegerWrap-backed SUB (kexprIntegralUnary), and --
// through the tiny OpenVinoQuotientConversionLane wrapper below, which adds
// only DIV -- composeIntegerQuotient (kexprDivide); and by HoldableCarriers.h's
// composeIntegerCarrierSelect (carrierSelect).
//
// Every integer DataType's Value here is held in this ONE i32 register, in
// `type`'s own canonical form: an 8/16-bit value sign- or zero-extended to
// the full register, a 32-bit value as its exact bit pattern (signed or
// unsigned read) -- exactly wrapCarrier's pre-existing convention
// throughout this file (OpenVinoExprLane::compute is always ov::element::i32
// for carriedBits != 0, bindTypes above). That single convention resolves
// every primitive below without guessing at a new one:
//   - bitcast(x, from, to) between two carrier-held integer types is just
//     re-deriving `to`'s own canonical form from `x`'s low bits --
//     composeIntegerWrap again, called on the bitcast request itself. It
//     does not care what `x`'s PRIOR signedness was, only how many low
//     bits to keep and how `to` sign-extends them: an INT8 value's low 8
//     bits ARE its UINT8 reinterpretation bit-for-bit, and masking a UINT8
//     value's low 8 bits back out to INT8 sign-extends the same bits the
//     other way. (Verified: composeIntegerShift's `bitcast(n, INT8,
//     UINT8)` for an in-carrier n == -1 (0xFFFFFFFF) masks to 255 -- the
//     correct "read as unsigned at T's width" count -- not the carrier's
//     own out-of-range 4294967295.)
//   - binary()/unary() wrap every result narrower than the carrier back to
//     `type` with that same composeIntegerWrap, the way laneArith already
//     wrapped every ADD/SUB/MUL result before this adapter existed; a
//     `type` that IS the carrier's own width (INT32/UINT32, including every
//     call composeIntegerWrap makes on itself with `carrier`) needs no
//     wrap -- the raw i32 op result already IS the exact 32-bit value, and
//     wrapping it again would be a correct but pointless no-op.
//   - select()/compare() mirror kexprSelect/kexprCompare's own carriedBits
//     == 32 special-casing (the blend trick; the unsigned sign-bit-flip
//     order), driven by `type`'s own width/signedness instead of ambient
//     lane state, since every call here already names its type explicitly.
struct OpenVinoCarrierConversionLane {
  using Value = OvValue;

  Value wrapToType(const Value& x, DataType type) {
    if (kernelspec::elementTypeInfo(type).valueBits == 64)
      return std::make_shared<ov::op::v0::Convert>(x, kernelspec::openVinoStorageElements()(type))->output(0);
    return kernelspec::composeIntegerWrap(*this, x, type, DataType::INT32);
  }

  Value constant(double value, DataType type) {
    if (kernelspec::elementTypeInfo(type).valueBits == 64)
      return scalarConstant<int64_t>(kernelspec::openVinoStorageElements()(type), static_cast<int64_t>(value));
    return carrierConstant(type, static_cast<int64_t>(value));
  }
  // `x` as a value of `to`: the Convert onto the carrier or off it (bit-preserving for u32), none
  // for a value already held at that element type.
  Value convert(const Value& x, DataType, DataType to) {
    return convertTo(x, kernelspec::openVinoStorageElements()(to));
  }
  Value bitcast(const Value& x, DataType, DataType to) { return wrapToType(x, to); }
  Value unary(ExprOp op, const Value& x, DataType type) {
    if (op == ExprOp::NEG) return binary(ExprOp::SUB, constant(0.0, type), x, type);
    if (op == ExprOp::BIT_NOT) return kernelspec::elementTypeInfo(type).valueBits < 32 ? wrapToType(bitNot(x), type) : bitNot(x);
    THROW_EXCEPTION("OpenVinoCarrierConversionLane: unary op not needed by any composition this lane uses");
    return {};
  }
  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) {
    Value result;
    switch (op) {
      case ExprOp::BIT_AND: result = bitAnd(a, b); break;
      case ExprOp::BIT_OR: result = bitOr(a, b); break;
      case ExprOp::BIT_XOR: result = bitXor(a, b); break;
      case ExprOp::SHL: result = shiftLeft(a, b); break;
      case ExprOp::SHR: result = shiftRightAs(a, b, type); break;
      case ExprOp::ADD: result = std::make_shared<ov::op::v1::Add>(a, b)->output(0); break;
      case ExprOp::SUB:
        // Every caller of this adapter (composeIntegerWrap/Shift/Abs,
        // kexprIntegralUnary's NEG) keys `type` off lane.carriedBits, and
        // admitOpenVinoNodePolicy declines lane.carriedBits == 64 before any
        // of them run -- `type` here is always a narrow (<= 32-bit) carrier
        // type, never a native i64/u64 operand pair.
        result = std::make_shared<ov::op::v1::Subtract>(leftOperand(a, b), b)->output(0);
        break;
      case ExprOp::MUL: result = std::make_shared<ov::op::v1::Multiply>(a, b)->output(0); break;
      default:
        THROW_EXCEPTION("OpenVinoCarrierConversionLane: binary op not needed by any composition this lane uses");
        return {};
    }
    return kernelspec::elementTypeInfo(type).valueBits < 32 ? wrapToType(result, type) : result;
  }
  // Exact in f32 below 2^24 (this struct's OpenVinoExprLane / "So an 8/16/
  // 32-bit INTEGRAL invocation..." essay above), which comfortably covers
  // every 8/16-bit value these compositions compare; the 32-bit branch
  // mirrors kexprCompare's own carriedBits == 32 case (belowMask/
  // maskIsSet), driven by `type` instead of lane.carriedSigned.
  Value compare(ExprOp op, const Value& a, const Value& b, DataType type) {
    if (kernelspec::elementTypeInfo(type).valueBits != 32) {
      switch (op) {
        case ExprOp::CMP_LT: return std::make_shared<ov::op::v1::Less>(a, b)->output(0);
        case ExprOp::CMP_LE: return std::make_shared<ov::op::v1::LessEqual>(a, b)->output(0);
        case ExprOp::CMP_GT: return std::make_shared<ov::op::v1::Greater>(a, b)->output(0);
        case ExprOp::CMP_GE: return std::make_shared<ov::op::v1::GreaterEqual>(a, b)->output(0);
        case ExprOp::CMP_EQ: return std::make_shared<ov::op::v1::Equal>(a, b)->output(0);
        case ExprOp::CMP_NE: return std::make_shared<ov::op::v1::NotEqual>(a, b)->output(0);
        default: break;
      }
    } else {
      const bool unsignedOrder = kernelspec::elementTypeInfo(type).isUnsignedInteger();
      const Value signBit = i32Constant(std::numeric_limits<int32_t>::min());
      const Value sa = unsignedOrder ? bitXor(a, signBit) : a;
      const Value sb = unsignedOrder ? bitXor(b, signBit) : b;
      switch (op) {
        case ExprOp::CMP_LT: return maskIsSet(signedBelowMask(sa, sb));
        case ExprOp::CMP_GT: return maskIsSet(signedBelowMask(sb, sa));
        case ExprOp::CMP_LE:
          return std::make_shared<ov::op::v1::LogicalNot>(maskIsSet(signedBelowMask(sb, sa)))->output(0);
        case ExprOp::CMP_GE:
          return std::make_shared<ov::op::v1::LogicalNot>(maskIsSet(signedBelowMask(sa, sb)))->output(0);
        case ExprOp::CMP_EQ: return std::make_shared<ov::op::v1::Equal>(bitXor(a, b), i32Constant(0))->output(0);
        case ExprOp::CMP_NE: return maskIsSet(bitXor(a, b));
        default: break;
      }
    }
    THROW_EXCEPTION("OpenVinoCarrierConversionLane: compare op not needed by any composition this lane uses");
    return {};
  }
  Value select(const Value& p, const Value& t, const Value& f, DataType type) {
    if (kernelspec::elementTypeInfo(type).valueBits == 32) return blend(boolMask(p), t, f);
    return std::make_shared<ov::op::v1::Select>(p, t, f)->output(0);
  }
  Value logical(ExprOp op, const Value& a, const Value& b) {
    if (op == ExprOp::AND) return std::make_shared<ov::op::v1::LogicalAnd>(a, b)->output(0);
    if (op == ExprOp::OR) return std::make_shared<ov::op::v1::LogicalOr>(a, b)->output(0);
    THROW_EXCEPTION("OpenVinoCarrierConversionLane: logical op not needed by any composition this lane uses");
    return {};
  }
};

OvValue wrapCarrier(const OpenVinoExprLane& lane, const OvValue& v) {
  if (lane.carriedBits == 0 || lane.carriedBits == 64) return v;
  OpenVinoCarrierConversionLane adapter;
  return adapter.wrapToType(v, kernelspec::integerDataType(lane.carriedBits, lane.carriedSigned));
}

// Add / subtract / multiply: a floating lane's own op; on the INTEGRAL
// carrier the i32 op wraps exactly, then an 8/16-bit result wraps into its
// type. BOOL compute never reaches here: the walk expands its arithmetic into
// native's per-op bool narrowing (exprIntegralCompositionFor: ADD is OR, SUB
// is !=, MUL is AND), so a boolean pair is a framework defect.
OvValue laneArith(const OpenVinoExprLane& lane, ExprOp op, const OvValue& a, const OvValue& b) {
  if (a.get_element_type() == ov::element::boolean)
    THROW_EXCEPTION("OpenVinoKernelExprLane: BOOL arithmetic reached the lane unexpanded");
  // HALF/BFLOAT16/DOUBLE reach this join as themselves (the INTEGRAL carrier
  // path is always <= 32 bits and wrapCarrier below is a no-op for it): the
  // same mismatched-marking hazard laneSelect guards against applies here,
  // generalized to every ADD/SUB/MUL this lane builds, not just Select.
  markStorageExactIfNarrow(a);
  markStorageExactIfNarrow(b);
  OvValue result;
  switch (op) {
    case ExprOp::ADD: result = std::make_shared<ov::op::v1::Add>(a, b)->output(0); break;
    case ExprOp::SUB:
      // admitOpenVinoNodePolicy declines lane.carriedBits == 64 before any
      // node reaches this function, so `a`/`b` are never a native i64/u64
      // pair here -- always the i32 carrier Subtract fuses correctly with.
      result = std::make_shared<ov::op::v1::Subtract>(leftOperand(a, b), b)->output(0);
      break;
    case ExprOp::MUL: result = std::make_shared<ov::op::v1::Multiply>(a, b)->output(0); break;
    default:
      THROW_EXCEPTION("OpenVinoKernelExprLane: not an arithmetic op");
      return {};
  }
  return wrapCarrier(lane, result);
}

// The ONE same-type binary helper of the carrier rule: `type` picks the carrier
// once, both operands move onto it, and `op` (a shift, a bitwise op, a
// subtract, a compare, a blend) runs there on operands of one element type.
template <typename Op>
OvValue carrierBinary(DataType type, const OvValue& a, const OvValue& b, Op op) {
  return op(onCarrier(a, type), onCarrier(b, type));
}

// `t` where `cond` holds and `f` elsewhere, for values of the carriedInteger
// `type`, on the carrier: HoldableCarriers.h's composeIntegerCarrierSelect over
// the carrier adapter, whose select of 32-bit values is a blend of bits, never a
// Select that the plugin would run in f32.
OvValue carrierSelect(DataType type, const OvValue& cond, const OvValue& t, const OvValue& f) {
  if (!carriedInteger(type))
    THROW_EXCEPTION("OpenVinoKernelExprLane: a select of a type with no integer carrier was put on the i32 carrier");
  OpenVinoCarrierConversionLane carrier;
  return kernelspec::composeIntegerCarrierSelect(carrier, cond, t, f, type);
}


// Hold a storage operand at its own element type through compile_model: the
// value and every placement node it is presented through (Broadcast, Reshape,
// Transpose, Gather and Slice -- every placement this lane emits -- take their
// element type from operand 0), down to the node that sets the type. Marking
// the placement alone does not hold it: the precision pass re-types the unheld
// source and the placement re-infers the narrow type. Measured on pad at
// INT64, whose fill is a literal Constant under a Broadcast: "Constant
// Broadcast:i32[4,64]" beside "Gather:i64[4,64]". Measured again through a
// Gather (DspOpenVinoShapeMetadataAndWideCastTest size_at -> reshape ->
// concat, all INT64): the concat arm's Gather was held, its constant-sourced
// data operand (the reshape slot's own TAKE Gather over size_at's FILL) was
// not, ConstantFolding folded that chain into an unheld Constant, the pass
// narrowed it to i32, and the held Gather, the StorageSelect and the Result
// re-inferred i32 ("output dtype differs from the compiled model: model=i32,
// array=i64"). StorageExact is OR-merged by copy_runtime_info, so a held chain
// folds into a held Constant.
void holdStorageOperandVisited(const OvValue& value, std::unordered_set<const ov::Node*>& visited) {
  const std::shared_ptr<ov::Node> node = value.get_node_shared_ptr();
  if (!node || !visited.insert(node.get()).second) return;
  if (!ov::is_type<ov::op::v1::Reshape>(node)) markStorageExactIfNarrow(value);
  if (ov::is_type<ov::op::v3::Broadcast>(node) || ov::is_type<ov::op::v1::Broadcast>(node) ||
      ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v1::Transpose>(node) ||
      ov::is_type<ov::op::v8::Gather>(node) || ov::is_type<ov::op::v7::Gather>(node) ||
      ov::is_type<ov::op::v1::Gather>(node) || ov::is_type<ov::op::v8::GatherND>(node) ||
      ov::is_type<ov::op::v6::GatherElements>(node) || ov::is_type<ov::op::v8::Slice>(node) ||
      ov::is_type<ov::op::v1::StridedSlice>(node) || ov::is_type<ov::op::v0::Unsqueeze>(node) ||
      ov::is_type<ov::op::v0::Squeeze>(node) || ov::is_type<ov::op::v1::Split>(node) ||
      ov::is_type<ov::op::v1::VariadicSplit>(node) || ov::is_type<ov::op::v0::Tile>(node) ||
      ov::is_type<ov::op::v0::CumSum>(node) || ov::is_type<ov::op::v1::ReduceSum>(node) ||
      ov::is_type<ov::op::v1::ReduceProd>(node) || ov::is_type<ov::op::v1::ReduceMax>(node) ||
      ov::is_type<ov::op::v1::ReduceMin>(node) || ov::is_type<ov::op::v1::Reverse>(node)) {
    holdStorageOperandVisited(node->input_value(0), visited);
  } else if (ov::is_type<ov::op::v0::Concat>(node)) {
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      holdStorageOperandVisited(node->input_value(i), visited);
    }
  } else if (ov::is_type<ov::op::v12::Pad>(node) || ov::is_type<ov::op::v1::Pad>(node)) {
    holdStorageOperandVisited(node->input_value(0), visited);
    if (node->get_input_size() > 3) holdStorageOperandVisited(node->input_value(3), visited);
  } else if (ov::is_type<ov::op::v1::Select>(node)) {
    holdStorageOperandVisited(node->input_value(1), visited);
    holdStorageOperandVisited(node->input_value(2), visited);
  } else if (ov::is_type<ov::op::v3::ScatterUpdate>(node) ||
             ov::is_type<ov::op::v15::ScatterNDUpdate>(node) ||
             ov::is_type<ov::op::v3::ScatterNDUpdate>(node) ||
             ov::is_type<ov::op::v12::ScatterElementsUpdate>(node) ||
             ov::is_type<ov::op::v3::ScatterElementsUpdate>(node)) {
    holdStorageOperandVisited(node->input_value(0), visited);
    holdStorageOperandVisited(node->input_value(2), visited);
  }
}

void holdStorageOperand(const OvValue& value) {
  std::unordered_set<const ov::Node*> visited;
  holdStorageOperandVisited(value, visited);
}

// A storage selection primitive, the companion of StorageBitcastOp: each
// output element is the bytes of `t` where `mask` is nonzero and of `f`
// elsewhere, numpy-broadcast, at the arms' own element type. No arithmetic
// runs here, and the CPU plugin evaluates it as an ordinary graph node, so it
// holds for every element width. It exists for 8-byte storage (INT64, UINT64,
// DOUBLE), which the plugin's own nodes do not select: Select and the Bitwise
// blend are Eltwise algorithms, whose JIT throws on an 8-byte precision and
// whose reference executor computes in f32 (admitOpenVinoNodePolicy's note), and
// Concat asks oneDNN for the element type, which has none for i64 / u64 / f64
// (DnnlExtensionUtils::ElementTypeToDataType). `mask` may be any integral or
// boolean type: the precision pass re-types a boolean producer to u8.
//
// The node and both arms are StorageExact. For the node itself that is what
// keeps its 64-bit output: the plugin converts the i64 / u64 output of every
// node it has no type of its own for to i32 before each consumer that is not
// a Result (InsertConvertAfterExtension), and patch_openvino.cmake exempts a
// storage-exact node from it.
class StorageSelectOp : public ov::op::Op {
 public:
  OPENVINO_OP("StorageSelect", "dl4j_expr");
  StorageSelectOp() = default;
  StorageSelectOp(const OvValue& mask, const OvValue& t, const OvValue& f) : ov::op::Op({mask, t, f}) {
    holdStorageOperand(t);
    holdStorageOperand(f);
    get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
    constructor_validate_and_infer_types();
  }
  void validate_and_infer_types() override {
    if (get_input_element_type(1) != get_input_element_type(2)) {
      const std::string message = std::string("StorageSelect requires one element type on both arms: node=") +
                                  get_friendly_name() + " t=" + get_input_element_type(1).get_type_name() +
                                  " f=" + get_input_element_type(2).get_type_name();
      THROW_EXCEPTION(message.c_str());
    }
    ov::PartialShape shape = get_input_partial_shape(1);
    if (!ov::PartialShape::broadcast_merge_into(shape, get_input_partial_shape(2), ov::op::AutoBroadcastType::NUMPY) ||
        !ov::PartialShape::broadcast_merge_into(shape, get_input_partial_shape(0), ov::op::AutoBroadcastType::NUMPY)) {
      const std::string message =
          std::string("StorageSelect operands do not broadcast: node=") + get_friendly_name();
      THROW_EXCEPTION(message.c_str());
    }
    set_output_type(0, get_input_element_type(1), shape);
  }
  bool visit_attributes(ov::AttributeVisitor&) override { return true; }
  ov::NodeVector::value_type clone_with_new_inputs(const ov::OutputVector& values) const override {
    return std::make_shared<StorageSelectOp>(values.at(0), values.at(1), values.at(2));
  }
  bool has_evaluate() const override { return true; }
  bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
    const ov::Shape maskShape = inputs.at(0).get_shape();
    const ov::Shape tShape = inputs.at(1).get_shape();
    const ov::Shape fShape = inputs.at(2).get_shape();
    ov::PartialShape merged(tShape);
    if (!ov::PartialShape::broadcast_merge_into(merged, ov::PartialShape(fShape), ov::op::AutoBroadcastType::NUMPY) ||
        !ov::PartialShape::broadcast_merge_into(merged, ov::PartialShape(maskShape), ov::op::AutoBroadcastType::NUMPY))
      return false;
    const ov::Shape shape = merged.to_shape();
    outputs.at(0).set_shape(shape);
    const size_t width = inputs.at(1).get_element_type().size();
    const size_t maskWidth = inputs.at(0).get_element_type().size();
    const auto* mask = static_cast<const uint8_t*>(inputs.at(0).data());
    const auto* t = static_cast<const uint8_t*>(inputs.at(1).data());
    const auto* f = static_cast<const uint8_t*>(inputs.at(2).data());
    auto* out = static_cast<uint8_t*>(outputs.at(0).data());
    const size_t elements = ov::shape_size(shape);
    if (elements == 0) return true;

    // Fast path 1: all three inputs have identical shape (zero broadcasting, zero divisions).
    if (maskShape == shape && tShape == shape && fShape == shape && maskWidth == 1) {
      if (width == 4) {
        const auto* t32 = reinterpret_cast<const uint32_t*>(t);
        const auto* f32 = reinterpret_cast<const uint32_t*>(f);
        auto* o32 = reinterpret_cast<uint32_t*>(out);
        for (size_t i = 0; i < elements; ++i) o32[i] = mask[i] ? t32[i] : f32[i];
        return true;
      }
      if (width == 8) {
        const auto* t64 = reinterpret_cast<const uint64_t*>(t);
        const auto* f64 = reinterpret_cast<const uint64_t*>(f);
        auto* o64 = reinterpret_cast<uint64_t*>(out);
        for (size_t i = 0; i < elements; ++i) o64[i] = mask[i] ? t64[i] : f64[i];
        return true;
      }
      if (width == 1) {
        for (size_t i = 0; i < elements; ++i) out[i] = mask[i] ? t[i] : f[i];
        return true;
      }
      if (width == 2) {
        const auto* t16 = reinterpret_cast<const uint16_t*>(t);
        const auto* f16 = reinterpret_cast<const uint16_t*>(f);
        auto* o16 = reinterpret_cast<uint16_t*>(out);
        for (size_t i = 0; i < elements; ++i) o16[i] = mask[i] ? t16[i] : f16[i];
        return true;
      }
    }

    // Fast path 2: general NumPy broadcast using precomputed element strides + odometer carry
    // (eliminates 2x per-element nested integer division/modulo loops in broadcastIndex).
    const size_t rank = shape.size();
    if (rank > 0 && rank <= 16) {
      size_t mStrides[16], tStrides[16], fStrides[16];
      auto buildBroadcastStrides = [&](const ov::Shape& inShape, size_t* dst) {
        const size_t inRank = inShape.size();
        const size_t pad = rank - inRank;
        size_t s = 1;
        for (size_t k = 0; k < inRank; ++k) {
          const size_t inAxis = inRank - 1 - k;
          const size_t outAxis = pad + inAxis;
          const size_t dim = inShape[inAxis];
          dst[outAxis] = (dim == 1) ? 0 : s;
          s *= dim;
        }
        for (size_t a = 0; a < pad; ++a) dst[a] = 0;
      };
      buildBroadcastStrides(maskShape, mStrides);
      buildBroadcastStrides(tShape, tStrides);
      buildBroadcastStrides(fShape, fStrides);

      const size_t innerLen = shape[rank - 1];
      const size_t outerCount = elements / innerLen;
      const size_t mInner = mStrides[rank - 1];
      const size_t tInner = tStrides[rank - 1];
      const size_t fInner = fStrides[rank - 1];
      size_t coords[16] = {};
      size_t mBase = 0, tBase = 0, fBase = 0;

      for (size_t outer = 0; outer < outerCount; ++outer) {
        const size_t outBase = outer * innerLen;
        if (maskWidth == 1 && width == 4) {
          const uint8_t* mp = mask + mBase;
          const auto* tp = reinterpret_cast<const uint32_t*>(t) + tBase;
          const auto* fp = reinterpret_cast<const uint32_t*>(f) + fBase;
          auto* op = reinterpret_cast<uint32_t*>(out) + outBase;
          if (mInner == 1 && tInner == 1 && fInner == 1) {
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tp[j] : fp[j];
          } else if (mInner == 0 && tInner == 1 && fInner == 1) {
            std::memcpy(op, mp[0] ? tp : fp, innerLen * sizeof(uint32_t));
          } else if (mInner == 1 && tInner == 0 && fInner == 0) {
            const uint32_t tv = tp[0];
            const uint32_t fv = fp[0];
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tv : fv;
          } else if (mInner == 1 && tInner == 1 && fInner == 0) {
            const uint32_t fv = fp[0];
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tp[j] : fv;
          } else if (mInner == 1 && tInner == 0 && fInner == 1) {
            const uint32_t tv = tp[0];
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tv : fp[j];
          } else {
            for (size_t j = 0; j < innerLen; ++j) {
              op[j] = mp[j * mInner] ? tp[j * tInner] : fp[j * fInner];
            }
          }
        } else if (maskWidth == 1 && width == 8) {
          const uint8_t* mp = mask + mBase;
          const auto* tp = reinterpret_cast<const uint64_t*>(t) + tBase;
          const auto* fp = reinterpret_cast<const uint64_t*>(f) + fBase;
          auto* op = reinterpret_cast<uint64_t*>(out) + outBase;
          if (mInner == 1 && tInner == 1 && fInner == 1) {
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tp[j] : fp[j];
          } else if (mInner == 0 && tInner == 1 && fInner == 1) {
            std::memcpy(op, mp[0] ? tp : fp, innerLen * sizeof(uint64_t));
          } else {
            for (size_t j = 0; j < innerLen; ++j) {
              op[j] = mp[j * mInner] ? tp[j * tInner] : fp[j * fInner];
            }
          }
        } else if (maskWidth == 1 && width == 1) {
          const uint8_t* mp = mask + mBase;
          const uint8_t* tp = t + tBase;
          const uint8_t* fp = f + fBase;
          uint8_t* op = out + outBase;
          if (mInner == 1 && tInner == 1 && fInner == 1) {
            for (size_t j = 0; j < innerLen; ++j) op[j] = mp[j] ? tp[j] : fp[j];
          } else if (mInner == 0 && tInner == 1 && fInner == 1) {
            std::memcpy(op, mp[0] ? tp : fp, innerLen);
          } else {
            for (size_t j = 0; j < innerLen; ++j) {
              op[j] = mp[j * mInner] ? tp[j * tInner] : fp[j * fInner];
            }
          }
        } else if (maskWidth == 1 && width == 2) {
          const uint8_t* mp = mask + mBase;
          const auto* tp = reinterpret_cast<const uint16_t*>(t) + tBase;
          const auto* fp = reinterpret_cast<const uint16_t*>(f) + fBase;
          auto* op = reinterpret_cast<uint16_t*>(out) + outBase;
          for (size_t j = 0; j < innerLen; ++j) {
            op[j] = mp[j * mInner] ? tp[j * tInner] : fp[j * fInner];
          }
        } else {
          for (size_t j = 0; j < innerLen; ++j) {
            const uint8_t* at = mask + (mBase + j * mInner) * maskWidth;
            bool chosen = false;
            for (size_t b = 0; b < maskWidth; ++b) chosen = chosen || at[b] != 0;
            const uint8_t* source =
                chosen ? (t + (tBase + j * tInner) * width) : (f + (fBase + j * fInner) * width);
            std::memcpy(out + (outBase + j) * width, source, width);
          }
        }
        // Odometer advance on outer dimensions [0 .. rank-2] without divisions.
        for (size_t a = rank - 1; a > 0; --a) {
          const size_t ax = a - 1;
          ++coords[ax];
          if (coords[ax] < shape[ax]) {
            mBase += mStrides[ax];
            tBase += tStrides[ax];
            fBase += fStrides[ax];
            break;
          }
          mBase -= (shape[ax] - 1) * mStrides[ax];
          tBase -= (shape[ax] - 1) * tStrides[ax];
          fBase -= (shape[ax] - 1) * fStrides[ax];
          coords[ax] = 0;
        }
      }
      return true;
    }

    for (size_t i = 0; i < elements; ++i) {
      const uint8_t* at = mask + broadcastIndex(shape, maskShape, i) * maskWidth;
      bool chosen = false;
      for (size_t b = 0; b < maskWidth; ++b) chosen = chosen || at[b] != 0;
      const uint8_t* source =
          chosen ? t + broadcastIndex(shape, tShape, i) * width : f + broadcastIndex(shape, fShape, i) * width;
      std::memcpy(out + i * width, source, width);
    }
    return true;
  }
};

// A storage truth primitive, the companion of StorageSelectOp: each output
// element is the u8 1 where `value` is nonzero and 0 elsewhere, decided on the
// element's own bytes (ConversionCompositions.h's composeTruth). A real value
// is zero at either sign of zero and nonzero at every subnormal and every NaN:
// its bits with the sign cleared are nonzero. An integral value is nonzero
// when any bit is set. No arithmetic runs here, and the CPU plugin evaluates
// it as an ordinary graph node, so it holds for every element width. It exists
// for 8-byte storage (INT64, UINT64, DOUBLE): NotEqual is an Eltwise
// algorithm, which the plugin does not execute at an 8-byte precision
// (admitOpenVinoNodePolicy states the measurement). Measured on select with a
// DOUBLE condition beside FLOAT values: "jit_uni_eltwise_generic.cpp:666:
// unsupported src_prc: f64" in compile_model.
//
// The operand is held at its own type, and the node refuses any other: the
// precision pass would otherwise re-type it (f64 -> f32, i64 -> i32) and the
// truth of 1e-300, or of an integer with only high bits set, would be read
// from the narrowed value.
class StorageTruthOp : public ov::op::Op {
 public:
  OPENVINO_OP("StorageTruth", "dl4j_expr");
  StorageTruthOp() = default;
  StorageTruthOp(const OvValue& value, ov::element::Type source) : ov::op::Op({value}), source_(source) {
    holdStorageOperand(value);
    constructor_validate_and_infer_types();
  }
  void validate_and_infer_types() override {
    if (get_input_element_type(0) != source_) {
      const std::string message = std::string("StorageTruth operand was re-typed: node=") + get_friendly_name() +
                                  " source=" + source_.get_type_name() +
                                  " operand=" + get_input_element_type(0).get_type_name();
      THROW_EXCEPTION(message.c_str());
    }
    set_output_type(0, carrierElement(DataType::BOOL), get_input_partial_shape(0));
  }
  bool visit_attributes(ov::AttributeVisitor& visitor) override {
    visitor.on_attribute("source", source_);
    return true;
  }
  ov::NodeVector::value_type clone_with_new_inputs(const ov::OutputVector& values) const override {
    return std::make_shared<StorageTruthOp>(values.at(0), source_);
  }
  bool has_evaluate() const override { return true; }
  bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
    const ov::element::Type type = inputs.at(0).get_element_type();
    const size_t width = type.size();
    const bool real = type.is_real();
    outputs.at(0).set_shape(inputs.at(0).get_shape());
    const auto* in = static_cast<const uint8_t*>(inputs.at(0).data());
    auto* out = static_cast<uint8_t*>(outputs.at(0).data());
    const size_t elements = ov::shape_size(inputs.at(0).get_shape());
    for (size_t i = 0; i < elements; ++i) {
      const uint8_t* at = in + i * width;
      bool nonzero = false;
      // The sign is the top bit of the element's last byte (little-endian storage).
      for (size_t b = 0; b < width; ++b) {
        const uint8_t byte = real && b + 1 == width ? static_cast<uint8_t>(at[b] & 0x7f) : at[b];
        nonzero = nonzero || byte != 0;
      }
      out[i] = nonzero ? 1 : 0;
    }
    return true;
  }
 private:
  ov::element::Type source_ = ov::element::dynamic;
};

// Whether `type` is an 8-byte integer element (INT64 / UINT64 storage).
bool isWideInteger(const ov::element::Type& type) { return type == ov::element::i64 || type == ov::element::u64; }

// Whether `type` is an 8-byte element StorageWordsOp moves: INT64 / UINT64 or DOUBLE storage.
bool isEightByteStorage(const ov::element::Type& type) { return isWideInteger(type) || type == ov::element::f64; }

// A storage reinterpretation primitive between an 8-byte element (INT64, UINT64 or DOUBLE) and its two 32-bit words,
// the width-changing companion of StorageBitcastOp. An i64 / u64 / f64 tensor of shape S becomes the i32 tensor of
// shape S + [2] holding each element's low word at [..., 0] and its high word at [..., 1] -- the element's own bytes,
// which this node requires to be little-endian (every target the CPU plugin builds for) -- and such an i32 tensor
// becomes the i64 / u64 / f64 tensor of shape S. No arithmetic runs, so it holds where no 8-byte Eltwise does (admitOpenVinoNodePolicy), and the CPU
// plugin evaluates it as an ordinary graph node. The 64-bit side is held as StorageSelectOp's is: an 8-byte operand
// by holdStorageOperand (the precision pass would narrow its producer to i32 first), and an 8-byte output by the
// node's own StorageExact (InsertConvertAfterExtension would otherwise convert it to i32 before each consumer that is
// not a Result).
class StorageWordsOp : public ov::op::Op {
 public:
  OPENVINO_OP("StorageWords", "dl4j_expr");
  StorageWordsOp() = default;
  StorageWordsOp(const OvValue& value, ov::element::Type target) : ov::op::Op({value}), target_(target) {
    if (isEightByteStorage(value.get_element_type())) holdStorageOperand(value);
    if (isEightByteStorage(target)) get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
    constructor_validate_and_infer_types();
  }
  void validate_and_infer_types() override {
    const uint16_t probe = 1;
    uint8_t firstByte = 0;
    std::memcpy(&firstByte, &probe, 1);
    if (firstByte != 1) THROW_EXCEPTION("StorageWords reads an element's words from little-endian storage");
    const ov::element::Type source = get_input_element_type(0);
    const ov::PartialShape& shape = get_input_partial_shape(0);
    const bool split = isEightByteStorage(source) && target_ == ov::element::i32;
    const bool join = source == ov::element::i32 && isEightByteStorage(target_);
    if (!split && !join) {
      const std::string message =
          std::string("StorageWords moves an 8-byte element to or from its two i32 words: node=") +
          get_friendly_name() + " source=" + source.get_type_name() + " target=" + target_.get_type_name() +
          " inputNode=" +
          (get_input_size() > 0 && input_value(0).get_node() != nullptr
               ? std::string(input_value(0).get_node()->get_type_name()) + "(" +
                     input_value(0).get_node()->get_friendly_name() + ")"
               : std::string("null"));
      THROW_EXCEPTION(message.c_str());
    }
    if (shape.rank().is_dynamic()) {
      set_output_type(0, target_, ov::PartialShape::dynamic());
      return;
    }
    std::vector<ov::Dimension> dims(shape.begin(), shape.end());
    if (split) {
      dims.emplace_back(2);
    } else {
      if (dims.empty() || !dims.back().compatible(ov::Dimension(2))) {
        const std::string message =
            std::string("StorageWords joins words held on a last axis of extent 2: node=") + get_friendly_name();
        THROW_EXCEPTION(message.c_str());
      }
      dims.pop_back();
    }
    set_output_type(0, target_, ov::PartialShape(dims));
  }
  bool visit_attributes(ov::AttributeVisitor& visitor) override {
    visitor.on_attribute("target", target_);
    return true;
  }
  ov::NodeVector::value_type clone_with_new_inputs(const ov::OutputVector& values) const override {
    return std::make_shared<StorageWordsOp>(values.at(0), target_);
  }
  bool has_evaluate() const override { return true; }
  bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override {
    ov::Shape shape = inputs.at(0).get_shape();
    if (isEightByteStorage(inputs.at(0).get_element_type())) {
      shape.push_back(2);
    } else {
      if (shape.empty() || shape.back() != 2) return false;
      shape.pop_back();
    }
    outputs.at(0).set_shape(shape);
    const size_t bytes = inputs.at(0).get_byte_size();
    if (bytes != outputs.at(0).get_byte_size()) return false;
    if (bytes != 0) std::memcpy(outputs.at(0).data(), inputs.at(0).data(), bytes);
    return true;
  }
 private:
  ov::element::Type target_ = ov::element::dynamic;
};

// The i32 words [..., 2] of the 8-byte element `x` (StorageWordsOp's split). A NUMPY Broadcast of an 8-byte value is
// split below the Broadcast, which then moves the words: words(Broadcast(v, shape)) is Broadcast(words(v), shape + [2]),
// NUMPY broadcasting aligning from the right so the word axis stays last. StorageWordsOp holds its 8-byte operand's
// data-movement chain at eight bytes (holdStorageOperand walks through a Broadcast), and the CPU plugin's Broadcast
// node asks oneDNN for its data port's element type, which has none at eight bytes (tokenBroadcast's note). A held
// Broadcast that folds becomes a held Constant and never reaches the plugin; one kept out of folding stays a Broadcast
// node at i64. Measured on flash_attention at HALF: tensorizedCoordinate's Broadcast i64 [4,4]
// (disable_constant_folding) under wordsOfStorage64's split, compile_model "CPU plugin does not support i64 for use
// with oneDNN". The moved Broadcast keeps the original's folding policy.
OvValue storageWordsOf(const OvValue& x) {
  const auto node = x.get_node_shared_ptr();
  auto appendWordAxis = [](const OvValue& vectorInput, int64_t extent) -> OvValue {
    const auto tail =
        ov::op::v0::Constant::create(vectorInput.get_element_type(), {1}, std::vector<int64_t>{extent});
    return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{vectorInput, tail->output(0)}, 0)->output(0);
  };
  if (const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(node);
      broadcast && broadcast->get_broadcast_spec().m_type == ov::op::BroadcastType::NUMPY &&
      isEightByteStorage(broadcast->get_input_element_type(0))) {
    const OvValue words = storageWordsOf(broadcast->input_value(0));
    const OvValue shape = appendWordAxis(broadcast->input_value(1), 2);
    const auto moved = std::make_shared<ov::op::v3::Broadcast>(words, shape, ov::op::BroadcastType::NUMPY);
    if (ov::pass::constant_folding_is_disabled(broadcast)) ov::pass::disable_constant_folding(moved);
    return moved->output(0);
  }
  if (const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(node);
      reshape && isEightByteStorage(reshape->get_input_element_type(0))) {
    const OvValue words = storageWordsOf(reshape->input_value(0));
    const OvValue shape = appendWordAxis(reshape->input_value(1), 2);
    const auto moved = std::make_shared<ov::op::v1::Reshape>(words, shape, reshape->get_special_zero());
    if (ov::pass::constant_folding_is_disabled(reshape)) ov::pass::disable_constant_folding(moved);
    return moved->output(0);
  }
  if (const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(node);
      slice && slice->get_input_size() == 4 && isEightByteStorage(slice->get_input_element_type(0))) {
    const OvValue words = storageWordsOf(slice->input_value(0));
    const auto moved = std::make_shared<ov::op::v8::Slice>(
        words, slice->input_value(1), slice->input_value(2), slice->input_value(3));
    if (ov::pass::constant_folding_is_disabled(slice)) ov::pass::disable_constant_folding(moved);
    return moved->output(0);
  }
  if (const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(node);
      transpose && isEightByteStorage(transpose->get_input_element_type(0)) &&
      transpose->get_input_partial_shape(0).rank().is_static() &&
      transpose->get_input_partial_shape(0).rank().get_length() > 0) {
    const OvValue words = storageWordsOf(transpose->input_value(0));
    const OvValue perm =
        appendWordAxis(transpose->input_value(1), transpose->get_input_partial_shape(0).rank().get_length());
    const auto moved = std::make_shared<ov::op::v1::Transpose>(words, perm);
    if (ov::pass::constant_folding_is_disabled(transpose)) ov::pass::disable_constant_folding(moved);
    return moved->output(0);
  }
  if (const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node);
      concat && concat->get_input_size() > 0 && isEightByteStorage(concat->get_input_element_type(0)) &&
      concat->get_input_partial_shape(0).rank().is_static() &&
      concat->get_input_partial_shape(0).rank().get_length() > 0) {
    const int64_t rank = concat->get_input_partial_shape(0).rank().get_length();
    const int64_t rawAxis = concat->get_axis();
    const int64_t normAxis = rawAxis < 0 ? rank + rawAxis : rawAxis;
    if (normAxis >= 0 && normAxis < rank) {
      ov::OutputVector wordInputs;
      wordInputs.reserve(concat->get_input_size());
      for (size_t i = 0; i < concat->get_input_size(); ++i) {
        wordInputs.push_back(storageWordsOf(concat->input_value(i)));
      }
      const auto moved = std::make_shared<ov::op::v0::Concat>(wordInputs, normAxis);
      if (ov::pass::constant_folding_is_disabled(concat)) ov::pass::disable_constant_folding(moved);
      return moved->output(0);
    }
  }
  if (const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
      gather && gather->get_batch_dims() == 0 && isEightByteStorage(gather->get_input_element_type(0)) &&
      gather->get_input_partial_shape(0).rank().is_static() &&
      gather->get_input_partial_shape(0).rank().get_length() > 0) {
    if (const auto axisConst = ov::as_type_ptr<ov::op::v0::Constant>(gather->input_value(2).get_node_shared_ptr())) {
      const auto axisVals = axisConst->cast_vector<int64_t>();
      const int64_t rank = gather->get_input_partial_shape(0).rank().get_length();
      if (axisVals.size() == 1) {
        const int64_t normAxis = axisVals[0] < 0 ? rank + axisVals[0] : axisVals[0];
        if (normAxis >= 0 && normAxis < rank) {
          const OvValue words = storageWordsOf(gather->input_value(0));
          const auto axisNode = ov::op::v0::Constant::create(ov::element::i32, {}, {static_cast<int32_t>(normAxis)});
          const auto moved = std::make_shared<ov::op::v8::Gather>(words, gather->input_value(1), axisNode->output(0), 0);
          if (ov::pass::constant_folding_is_disabled(gather)) ov::pass::disable_constant_folding(moved);
          return moved->output(0);
        }
      }
    }
  }
  if (const auto joined = ov::as_type_ptr<StorageWordsOp>(node);
      joined && isEightByteStorage(joined->get_output_element_type(0)) &&
      joined->get_input_element_type(0) == ov::element::i32) {
    return joined->input_value(0);
  }
  if (const auto cast = ov::as_type_ptr<StorageBitcastOp>(node);
      cast && isEightByteStorage(cast->get_input_element_type(0)) &&
      isEightByteStorage(cast->get_output_element_type(0))) {
    return storageWordsOf(cast->input_value(0));
  }
  if (x.get_element_type() == ov::element::i64 && node &&
      node->get_rt_info().count(ov::StorageExact::get_type_info_static()) == 0 &&
      (ov::is_type<ov::op::v1::Add>(node) || ov::is_type<ov::op::v1::Multiply>(node) ||
       (ov::is_type<ov::op::v0::Convert>(node) && node->input_value(0).get_element_type() == ov::element::i32))) {
    const OvValue low = std::make_shared<ov::op::v0::Convert>(x, ov::element::i32)->output(0);
    const OvValue zero = ov::op::v0::Constant::create(ov::element::i32, {}, {static_cast<int32_t>(0)})->output(0);
    const OvValue negOne = ov::op::v0::Constant::create(ov::element::i32, {}, {static_cast<int32_t>(-1)})->output(0);
    const OvValue neg = std::make_shared<ov::op::v1::Less>(low, zero)->output(0);
    const OvValue high = std::make_shared<ov::op::v1::Select>(neg, negOne, zero)->output(0);
    const OvValue axis = ov::op::v0::Constant::create(ov::element::i32, {}, {static_cast<int32_t>(-1)})->output(0);
    return std::make_shared<ov::op::v0::Concat>(
               ov::OutputVector{std::make_shared<ov::op::v0::Unsqueeze>(low, axis)->output(0),
                                std::make_shared<ov::op::v0::Unsqueeze>(high, axis)->output(0)},
               -1)
        ->output(0);
  }
  return std::make_shared<StorageWordsOp>(x, ov::element::i32)->output(0);
}

// The i32 words [..., 2] of any 8-byte storage element (`i64`, `u64`, or `f64`).
OvValue storage64WordsOf(const OvValue& value) {
  const OvValue bits = value.get_element_type() == ov::element::f64
                           ? std::make_shared<StorageBitcastOp>(value, ov::element::i64)->output(0)
                           : value;
  return storageWordsOf(bits);
}

// The 8-byte value of element `type` (`i64`, `u64`, or `f64`) whose i32 words are `words`.
OvValue storage64FromWords(const OvValue& words, const ov::element::Type& type) {
  if (type != ov::element::f64) return std::make_shared<StorageWordsOp>(words, type)->output(0);
  const OvValue bits = std::make_shared<StorageWordsOp>(words, ov::element::i64)->output(0);
  const OvValue result = std::make_shared<StorageBitcastOp>(bits, ov::element::f64)->output(0);
  markStorageExactIfNarrow(result);
  return result;
}

// The two i32 words of the 8-byte element `x` (i64, u64 or f64): {low, high}.
std::array<OvValue, 2> wordsOfStorage64(const OvValue& x) {
  if (!isEightByteStorage(x.get_element_type()))
    THROW_EXCEPTION("OpenVinoKernelExprLane: wordsOfStorage64 of a value that is not an 8-byte element");
  const OvValue words = storageWordsOf(x);
  const OvValue axis = i32Constant(-1);
  const auto word = [&](int32_t k) -> OvValue {
    return std::make_shared<ov::op::v8::Gather>(words, i32Constant(k), axis)->output(0);
  };
  return {word(0), word(1)};
}

// The ConversionLane (ConversionCompositions.h) of HoldableCarriers.h's
// held-truth compositions. A truth value rests at the plain element type of
// BOOL's carrier -- u8 {0, 1} -- never on the i32 integer carrier that a u8
// integer takes, and the nodes that hold and release it carry no marks. The
// compositions ask for a conversion into the carrier, a constant of it, and the
// comparison that releases a held value (x != 0).
struct OpenVinoHeldTruthLane {
  using Value = OvValue;

  Value convert(const Value& x, DataType, DataType to) {
    return std::make_shared<ov::op::v0::Convert>(x, kernelspec::openVinoStorageElements()(to))->output(0);
  }
  Value constant(double value, DataType type) {
    return scalarConstant<double>(kernelspec::openVinoStorageElements()(type), value);
  }
  Value compare(ExprOp op, const Value& a, const Value& b, DataType) {
    if (op != ExprOp::CMP_NE)
      THROW_EXCEPTION("OpenVinoHeldTruthLane: a held truth value is only ever released by comparing it with zero");
    return std::make_shared<ov::op::v1::NotEqual>(a, b)->output(0);
  }
};

// A truth value where it is held rather than consumed: the u8 {0, 1} the CPU
// plugin stores a boolean as (its Eltwise has no boolean destination), BOOL's
// carrier. A truth value is held across a Loop or branch body, as a Select's
// data, and across the clone of a body's nodes, and is produced as
// Convert(comparison, u8) and consumed as NotEqual(u8, 0): HoldableCarriers.h's
// composeTruthHold and composeTruthRelease over OpenVinoHeldTruthLane. A value
// of any other element type passes through, so the one call serves a carried
// tuple of mixed values.
OvValue heldTruth(const OvValue& truth) {
  if (truth.get_element_type() != ov::element::boolean) return truth;
  OpenVinoHeldTruthLane lane;
  return kernelspec::composeTruthHold(lane, truth);
}

// The truth a held u8 {0, 1} value stands for (heldTruth's inverse); a boolean
// passes through.
OvValue releasedTruth(const OvValue& held) {
  if (held.get_element_type() == ov::element::boolean) return held;
  OpenVinoHeldTruthLane lane;
  return kernelspec::composeTruthRelease(lane, held);
}

// ── 64-bit integers as 16-bit limbs on the i32 carrier ──────────────────────────────────────────
// The CPU plugin executes no Eltwise at an 8-byte precision (admitOpenVinoNodePolicy) and its precision pass folds an
// i64 computation to i32, so a 64-bit integer is computed here as four 16-bit limbs, each an i32, and enters or leaves
// its 8-byte storage as two i32 words (StorageWordsOp: wordsOfStorage64 / storage64OfWords). Invariant: every limb is
// in [0, 0xFFFF]; every Compare / Select of limb data is on values below 2^17, exact in the f32 the plugin runs those
// in; values that reach 2^26 (limbsToF32's kept bits) meet only bitwise ops and an exact Convert. Limbs join through
// bitwise ops only.
struct OvLimbs64 {
  std::array<OvValue, 4> limb;  // limb[k] holds bits [16k, 16k + 16), in [0, 0xFFFF]
};

OvValue limbMask() { return i32Constant(0xFFFF); }

// The 64-bit integer of element `target` (i64 or u64) whose words are `low` and `high` (i32, one shape).
OvValue storage64OfWords(const OvValue& low, const OvValue& high, const ov::element::Type& target) {
  const OvValue axis = i32VectorConstant(std::vector<int32_t>{-1});
  const OvValue words =
      std::make_shared<ov::op::v0::Concat>(
          ov::OutputVector{std::make_shared<ov::op::v0::Unsqueeze>(low, axis)->output(0),
                           std::make_shared<ov::op::v0::Unsqueeze>(high, axis)->output(0)},
          -1)
          ->output(0);
  return std::make_shared<StorageWordsOp>(words, target)->output(0);
}

// The limbs of the 64-bit integer whose words are `low` and `high`. The arithmetic shift's sign fill is masked off.
OvLimbs64 limbsFromWords(const OvValue& low, const OvValue& high) {
  const OvValue sixteen = i32Constant(16);
  OvLimbs64 l;
  l.limb[0] = bitAnd(low, limbMask());
  l.limb[1] = bitAnd(shiftRight(low, sixteen), limbMask());
  l.limb[2] = bitAnd(high, limbMask());
  l.limb[3] = bitAnd(shiftRight(high, sixteen), limbMask());
  return l;
}

// The limbs of the 32-bit value `v` on the i32 carrier, sign-extended (`isSigned`) or zero-extended to 64 bits. The
// extension limbs keep v's shape: its sign word's low 16 bits, or v's bits cleared.
inline OvLimbs64 limbsFromInt32(const OvValue& v, bool isSigned) {
  OvLimbs64 l;
  l.limb[0] = bitAnd(v, limbMask());
  l.limb[1] = bitAnd(shiftRight(v, i32Constant(16)), limbMask());
  const OvValue extension = isSigned ? bitAnd(signMask(v), limbMask()) : bitAnd(v, i32Constant(0));
  l.limb[2] = extension;
  l.limb[3] = extension;
  return l;
}

// The two i32 words {low, high} of the limbs' 64-bit integer.
std::array<OvValue, 2> limbsToWords(const OvLimbs64& l) {
  const OvValue sixteen = i32Constant(16);
  return {bitOr(shiftLeft(l.limb[1], sixteen), l.limb[0]), bitOr(shiftLeft(l.limb[3], sixteen), l.limb[2])};
}

// The limbs of the 8-byte integer `x` (i64 / u64 storage), read through its two words.
OvLimbs64 limbsOfWideInteger(const OvValue& x) {
  const std::array<OvValue, 2> words = wordsOfStorage64(x);
  return limbsFromWords(words[0], words[1]);
}

// The 8-byte integer of element `type` (i64 / u64) the limbs `l` hold, joined into its storage through its words.
OvValue wideIntegerOfLimbs(const OvLimbs64& l, const ov::element::Type& type) {
  const std::array<OvValue, 2> words = limbsToWords(l);
  return storage64OfWords(words[0], words[1], type);
}

// Each limb of the 64-bit constant `bits`, a scalar i32 that numpy-broadcasts against limb tensors.
OvLimbs64 limbsConstant(uint64_t bits) {
  OvLimbs64 l;
  for (size_t k = 0; k < 4; ++k) l.limb[k] = i32Constant(static_cast<int32_t>((bits >> (16 * k)) & 0xFFFFu));
  return l;
}

// `t` where the i32 `mask` is all ones and `f` where it is 0, limb by limb (blend: no Select).
OvLimbs64 limbsBlend(const OvValue& mask, const OvLimbs64& t, const OvLimbs64& f) {
  OvLimbs64 l;
  for (size_t k = 0; k < 4; ++k) l.limb[k] = blend(mask, t.limb[k], f.limb[k]);
  return l;
}

struct OvLimbSum {
  OvLimbs64 sum;
  OvValue carry;  // the carry out of bit 63, an i32 0 or 1
};

// a + b + carryIn (an i32 0 or 1) modulo 2^64, with its carry out. Every limb sum is at most 2 * 0xFFFF + 1.
OvLimbSum limbsAdd(const OvLimbs64& a, const OvLimbs64& b, const OvValue& carryIn) {
  OvLimbSum out;
  OvValue carry = carryIn;
  for (size_t k = 0; k < 4; ++k) {
    const OvValue pair = std::make_shared<ov::op::v1::Add>(a.limb[k], b.limb[k])->output(0);
    const OvValue sum = std::make_shared<ov::op::v1::Add>(pair, carry)->output(0);
    out.sum.limb[k] = bitAnd(sum, limbMask());
    carry = shiftRight(sum, i32Constant(16));
  }
  out.carry = carry;
  return out;
}

// ~l, limb by limb.
OvLimbs64 limbsNot(const OvLimbs64& l) {
  OvLimbs64 out;
  for (size_t k = 0; k < 4; ++k) out.limb[k] = bitXor(l.limb[k], limbMask());
  return out;
}

// Two's-complement negation, ~l + 1 modulo 2^64: 0 negates to 0 and MIN to itself.
OvLimbs64 limbsNegate(const OvLimbs64& l) { return limbsAdd(limbsNot(l), limbsConstant(0), i32Constant(1)).sum; }

// a `op` b over the limbs read as signed (two's complement, `isSigned`) or unsigned 64-bit integers, a boolean.
// Signed order is unsigned order with the sign bit flipped, and p < q exactly when p - q = p + ~q + 1 carries nothing
// out of bit 63.
inline OvValue limbsCompare(ExprOp op, const OvLimbs64& a, const OvLimbs64& b, bool isSigned) {
  const auto ordered = [&](const OvLimbs64& l) {
    OvLimbs64 o = l;
    if (isSigned) o.limb[3] = bitXor(l.limb[3], i32Constant(0x8000));
    return o;
  };
  const OvLimbs64 x = ordered(a);
  const OvLimbs64 y = ordered(b);
  const auto below = [&](const OvLimbs64& p, const OvLimbs64& q) -> OvValue {
    return std::make_shared<ov::op::v1::Equal>(limbsAdd(p, limbsNot(q), i32Constant(1)).carry, i32Constant(0))
        ->output(0);
  };
  const auto inverted = [](const OvValue& v) -> OvValue {
    return std::make_shared<ov::op::v1::LogicalNot>(v)->output(0);
  };
  switch (op) {
    case ExprOp::CMP_LT: return below(x, y);
    case ExprOp::CMP_GT: return below(y, x);
    case ExprOp::CMP_LE: return inverted(below(y, x));
    case ExprOp::CMP_GE: return inverted(below(x, y));
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE: {
      OvValue differs = bitXor(a.limb[0], b.limb[0]);
      for (size_t k = 1; k < 4; ++k) differs = bitOr(differs, bitXor(a.limb[k], b.limb[k]));
      if (op == ExprOp::CMP_EQ) return std::make_shared<ov::op::v1::Equal>(differs, i32Constant(0))->output(0);
      return std::make_shared<ov::op::v1::NotEqual>(differs, i32Constant(0))->output(0);
    }
    default: break;
  }
  THROW_EXCEPTION("OpenVinoKernelExprLane: limbsCompare of an op that is not a comparison");
  return {};
}

// A DOUBLE value's IEEE order, read off its 16-bit limbs with no 8-byte Eltwise and no f64 arithmetic (StorageWordsOp
// moves the element's words; every compare is limbsCompare's, on values below 2^17): the magnitude |s| = s & ~signBit
// of its bit pattern s, and composeIeeeCompareBits' order key (s < 0 ? -|s| : |s|) read as a signed 64-bit integer.
// Both zeros key to 0, every subnormal to a distinct nonzero key, and a NaN's magnitude exceeds the infinity pattern.
struct OvDoubleOrder {
  OvLimbs64 magnitude;
  OvLimbs64 key;
};

OvDoubleOrder doubleOrderOf(const OvValue& x) {
  if (x.get_element_type() != ov::element::f64)
    THROW_EXCEPTION("OpenVinoKernelExprLane: doubleOrderOf reads the order of a DOUBLE value");
  const std::array<OvValue, 2> words = wordsOfStorage64(x);
  const OvLimbs64 bits = limbsFromWords(words[0], words[1]);
  OvDoubleOrder order;
  order.magnitude = bits;
  order.magnitude.limb[3] = bitAnd(bits.limb[3], i32Constant(0x7FFF));
  const OvValue negative =
      std::make_shared<ov::op::v1::NotEqual>(bitAnd(bits.limb[3], i32Constant(0x8000)), i32Constant(0))->output(0);
  order.key = limbsBlend(boolMask(negative), limbsNegate(order.magnitude), order.magnitude);
  return order;
}

// Whether the DOUBLE whose order this is is a number: its magnitude does not exceed the infinity pattern.
OvValue doubleOrdered(const OvDoubleOrder& order) {
  return limbsCompare(ExprOp::CMP_LE, order.magnitude, limbsConstant(0x7FF0000000000000ull), false);
}

// composeIeeeCompareBits (ConversionCompositions.h) of the DOUBLE values `a` and `b`, on their limbs: CMP_LT / LE /
// GT / GE / EQ ordered (false when either is NaN), CMP_NE unordered (true then), -0 == +0. The shared composition
// computes on the INT64 bit pattern -- BIT_AND, SUB and compares of an 8-byte element, Eltwise nodes the CPU plugin
// does not run (admitOpenVinoNodePolicy's carriedBits == 64 note). Measured: "jit_uni_eltwise_generic.cpp:666:
// unsupported src_prc: i64" in compile_model on fill and strided_slice HALF -> DOUBLE, composeFloatWiden's NaN test of
// the widened value.
OvValue doubleCompareOnLimbs(ExprOp op, const OvValue& a, const OvValue& b) {
  switch (op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE: break;
    default: THROW_EXCEPTION("OpenVinoKernelExprLane: doubleCompareOnLimbs of an op that is not a comparison");
  }
  const OvDoubleOrder x = doubleOrderOf(a);
  const OvValue numberA = doubleOrdered(x);
  // x != x (a NaN test) reads one value: its order once.
  const bool same = a == b;
  const OvDoubleOrder y = same ? x : doubleOrderOf(b);
  const OvValue numbers =
      same ? numberA : std::make_shared<ov::op::v1::LogicalAnd>(numberA, doubleOrdered(y))->output(0);
  const OvValue keys = limbsCompare(op, x.key, y.key, true);
  if (op == ExprOp::CMP_NE)
    return std::make_shared<ov::op::v1::LogicalOr>(std::make_shared<ov::op::v1::LogicalNot>(numbers)->output(0), keys)
        ->output(0);
  return std::make_shared<ov::op::v1::LogicalAnd>(numbers, keys)->output(0);
}

enum class LimbRounding { NEAREST_EVEN, TO_ODD };

// The unsigned 64-bit value of `l` as FLOAT32, rounded once: to nearest even (static_cast<float>), or to odd, the
// first step of an integer -> BFLOAT16 narrowing (ConversionCompositions.h's composeRoundToOddIntegerToFloat, whose
// construction this is on limbs). The value's leading `keptBits` bits are taken with every dropped bit folded into the
// lowest kept one -- 24 to odd; 26 to nearest, whose two guard bits make the nearest-even rounding of that odd value
// the value's own (Boldo and Melquiond) -- converted exactly, and scaled back by 2^shift. Unlike the shared
// composition's, the leading bit is exact here: the top nonzero limb converts to FLOAT32 exactly, so its exponent field
// is that limb's bit length.
OvValue limbsToF32(const OvLimbs64& l, LimbRounding rounding) {
  const int32_t keptBits = rounding == LimbRounding::TO_ODD ? 24 : 26;
  const OvValue zero = i32Constant(0);
  const OvValue sixteen = i32Constant(16);
  const auto nonzero = [&](const OvValue& v) -> OvValue {
    return std::make_shared<ov::op::v1::NotEqual>(v, zero)->output(0);
  };
  // The top nonzero limb and its index (limb 0 and index 0 when the value is 0).
  OvValue topLimb = l.limb[0];
  OvValue topIndex = zero;
  for (int32_t k = 1; k < 4; ++k) {
    const OvValue here = boolMask(nonzero(l.limb[k]));
    topLimb = blend(here, l.limb[k], topLimb);
    topIndex = blend(here, i32Constant(k), topIndex);
  }
  // The leading bit's position: 16 * index plus the exponent of the limb's exact FLOAT32 (-127 for a zero limb, so
  // the value 0 has shift 0 and kept 0, and converts to +0).
  const OvValue topBits =
      std::make_shared<StorageBitcastOp>(convertTo(topLimb, ov::element::f32), ov::element::i32)->output(0);
  const OvValue limbExponent =
      std::make_shared<ov::op::v1::Subtract>(shiftRight(topBits, i32Constant(23)), i32Constant(127))->output(0);
  const OvValue leading = std::make_shared<ov::op::v1::Add>(shiftLeft(topIndex, i32Constant(4)), limbExponent)->output(0);
  const OvValue excess = std::make_shared<ov::op::v1::Subtract>(leading, i32Constant(keptBits - 1))->output(0);
  // shift = max(excess, 0), at most 63 - 23 = 40: the window starts at limb q = shift / 16, r bits in.
  const OvValue shift = blend(boolMask(std::make_shared<ov::op::v1::Greater>(excess, zero)->output(0)), excess, zero);
  const OvValue q = shiftRight(shift, i32Constant(4));
  const OvValue r = bitAnd(shift, i32Constant(15));
  const OvValue atLeastOne = boolMask(std::make_shared<ov::op::v1::GreaterEqual>(q, i32Constant(1))->output(0));
  const OvValue two = boolMask(std::make_shared<ov::op::v1::Equal>(q, i32Constant(2))->output(0));
  const auto limbAt = [&](int32_t index) -> OvValue { return index < 4 ? l.limb[static_cast<size_t>(index)] : zero; };
  std::array<OvValue, 3> window;
  for (int32_t j = 0; j < 3; ++j)
    window[static_cast<size_t>(j)] = blend(two, limbAt(j + 2), blend(atLeastOne, limbAt(j + 1), limbAt(j)));
  // kept = value >> shift, below 2^keptBits: the window's limbs shifted into place. Each term is a part of kept, so
  // none exceeds it; the top limb's term shifts in two steps so no count reaches 32 (16 - r is 1..16). The constant
  // minuend goes through leftOperand: the plugin fuses Subtract(constant, x) as x - constant.
  const OvValue upShift = std::make_shared<ov::op::v1::Subtract>(leftOperand(sixteen, r), r)->output(0);
  const OvValue kept = bitOr(bitOr(shiftRight(window[0], r), shiftLeft(window[1], upShift)),
                             shiftLeft(shiftLeft(window[2], sixteen), upShift));
  // Every bit below the shift: limb q's low r bits and each whole limb below q.
  const OvValue lowBits =
      std::make_shared<ov::op::v1::Add>(shiftLeft(i32Constant(1), r), i32Constant(-1))->output(0);
  OvValue dropped = bitAnd(window[0], lowBits);
  dropped = bitOr(dropped, bitAnd(l.limb[0], atLeastOne));
  dropped = bitOr(dropped, bitAnd(l.limb[1], two));
  const OvValue keptOdd = bitOr(kept, convertTo(nonzero(dropped), ov::element::i32));
  // keptOdd converts exactly below 2^24 (to odd). To nearest, its 26 bits split into a high part of at most 24
  // significant bits and its two low bits, both exact, whose one sum rounds the value to nearest even.
  OvValue keptFloat;
  if (rounding == LimbRounding::TO_ODD) {
    keptFloat = convertTo(keptOdd, ov::element::f32);
  } else {
    const OvValue high = convertTo(bitAnd(keptOdd, i32Constant(~3)), ov::element::f32);
    const OvValue low = convertTo(bitAnd(keptOdd, i32Constant(3)), ov::element::f32);
    keptFloat = std::make_shared<ov::op::v1::Add>(high, low)->output(0);
    ov::mark_fp_rounding_boundary(keptFloat.get_node_shared_ptr());
  }
  // 2^shift from its exponent field; the product is exact (a power of two, far inside FLOAT32's range).
  const OvValue scaleBits =
      shiftLeft(std::make_shared<ov::op::v1::Add>(shift, i32Constant(127))->output(0), i32Constant(23));
  const OvValue scale = std::make_shared<StorageBitcastOp>(scaleBits, ov::element::f32)->output(0);
  return std::make_shared<ov::op::v1::Multiply>(keptFloat, scale)->output(0);
}

// The limbs read as a signed (two's complement, `isSigned`) or unsigned 64-bit integer, as FLOAT32 rounded once: a
// negative value converts its magnitude (MIN's is its own bits read unsigned, limbsNegate) and negates the result,
// which is exact, as both roundings are symmetric.
OvValue limbsToF32(const OvLimbs64& l, bool isSigned, LimbRounding rounding) {
  if (!isSigned) return limbsToF32(l, rounding);
  const OvValue negative =
      std::make_shared<ov::op::v1::NotEqual>(bitAnd(l.limb[3], i32Constant(0x8000)), i32Constant(0))->output(0);
  const OvValue magnitude = limbsToF32(limbsBlend(boolMask(negative), limbsNegate(l), l), rounding);
  return std::make_shared<ov::op::v1::Select>(negative, std::make_shared<ov::op::v0::Negative>(magnitude)->output(0),
                                              magnitude)
      ->output(0);
}

// The limbs of trunc(|x|) for a FLOAT32 `x` below 2^64 in magnitude. x has at most 24 significant bits, so its
// truncation, each scaling by 2^-16k, each floor and each remainder are exact in FLOAT32, and every limb (below 2^16)
// converts to i32 exactly. Any other x (NaN, +-inf, |x| >= 2^64) gives limbs that limbsSaturate replaces.
OvLimbs64 limbsFromF32(const OvValue& x) {
  if (x.get_element_type() != ov::element::f32)
    THROW_EXCEPTION("OpenVinoKernelExprLane: limbsFromF32 splits a FLOAT32 value");
  OvValue rest =
      std::make_shared<ov::op::v0::Floor>(std::make_shared<ov::op::v0::Abs>(x)->output(0))->output(0);
  OvLimbs64 l;
  for (int k = 3; k >= 1; --k) {
    const OvValue down = scalarConstant<double>(ov::element::f32, std::ldexp(1.0, -16 * k));
    const OvValue up = scalarConstant<double>(ov::element::f32, std::ldexp(1.0, 16 * k));
    const OvValue limbFloat =
        std::make_shared<ov::op::v0::Floor>(std::make_shared<ov::op::v1::Multiply>(rest, down)->output(0))->output(0);
    rest = std::make_shared<ov::op::v1::Subtract>(rest, std::make_shared<ov::op::v1::Multiply>(limbFloat, up)->output(0))
               ->output(0);
    l.limb[static_cast<size_t>(k)] = convertTo(limbFloat, ov::element::i32);
  }
  l.limb[0] = convertTo(rest, ov::element::i32);
  return l;
}

// A FLOAT32 -> 64-bit integer conversion outside its exact range, as the consumer's native rule states it
// (types/saturating_cast.h saturatingFloatToInt, :117-142, through ConversionCompositions.h's
// SaturatingConversionPlan): NaN -> nanBits, x < lower -> belowBits, x >= upperExclusive -> aboveBits. Every other x
// truncates toward zero.
struct LimbSaturation {
  uint64_t nanBits = 0;
  uint64_t belowBits = 0;
  uint64_t aboveBits = 0;
  double lower = 0.0;
  double upperExclusive = 0.0;
};

// `l` (the limbs of x's in-range conversion) with the saturating elements of the FLOAT32 `x` replaced. lower and
// upperExclusive are powers of two or 0, exact in FLOAT32.
OvLimbs64 limbsSaturate(const OvLimbs64& l, const OvValue& x, const LimbSaturation& rule) {
  const auto where = [](const OvValue& condition, uint64_t bits, const OvLimbs64& otherwise) {
    return limbsBlend(boolMask(condition), limbsConstant(bits), otherwise);
  };
  const OvValue above = std::make_shared<ov::op::v1::GreaterEqual>(
                            x, scalarConstant<double>(ov::element::f32, rule.upperExclusive))->output(0);
  const OvValue below =
      std::make_shared<ov::op::v1::Less>(x, scalarConstant<double>(ov::element::f32, rule.lower))->output(0);
  return where(isNan(x), rule.nanBits, where(below, rule.belowBits, where(above, rule.aboveBits, l)));
}

// The masks selecting a whole-limb move of q = count / 16 limbs, q in [0, 3] (count in [0, 63]): mask j is all ones
// where q == j. Each compare is on values below 4, exact in the f32 the plugin runs it in.
std::array<OvValue, 4> limbMoveMasks(const OvValue& count) {
  const OvValue q = shiftRight(count, i32Constant(4));
  std::array<OvValue, 4> by;
  for (int32_t j = 0; j < 4; ++j)
    by[static_cast<size_t>(j)] = boolMask(std::make_shared<ov::op::v1::Equal>(q, i32Constant(j))->output(0));
  return by;
}

// l >> count (logical), `count` an i32 in [0, 63] per element: whole limbs move down by count / 16 (a blend over the
// four moves), then each limb takes its own bits shifted down by r = count % 16 and the next limb's low r bits shifted
// up into its top. Every shift count is in [0, 16], and every limb stays in [0, 0xFFFF].
OvLimbs64 limbsShiftRight(const OvLimbs64& l, const OvValue& count) {
  const OvValue zero = bitAnd(l.limb[0], i32Constant(0));
  const std::array<OvValue, 4> by = limbMoveMasks(count);
  const OvValue r = bitAnd(count, i32Constant(15));
  // 16 - r, in [1, 16]; the constant minuend goes through leftOperand (limbsToF32's note).
  const OvValue up = std::make_shared<ov::op::v1::Subtract>(leftOperand(i32Constant(16), r), r)->output(0);
  const auto limbAt = [&](int32_t index) -> OvValue { return index < 4 ? l.limb[static_cast<size_t>(index)] : zero; };
  std::array<OvValue, 5> moved;
  for (int32_t k = 0; k < 4; ++k) {
    OvValue m = bitAnd(by[0], limbAt(k));
    for (int32_t j = 1; j < 4; ++j) m = bitOr(m, bitAnd(by[static_cast<size_t>(j)], limbAt(k + j)));
    moved[static_cast<size_t>(k)] = m;
  }
  moved[4] = zero;
  OvLimbs64 out;
  for (size_t k = 0; k < 4; ++k)
    out.limb[k] = bitAnd(bitOr(shiftRight(moved[k], r), shiftLeft(moved[k + 1], up)), limbMask());
  return out;
}

// l << count modulo 2^64, `count` an i32 in [0, 63] per element: whole limbs move up by count / 16, then each limb
// takes its own bits shifted up by r = count % 16 and the limb below's top r bits shifted down into its bottom. Every
// shift count is in [0, 16], and every limb stays in [0, 0xFFFF].
OvLimbs64 limbsShiftLeft(const OvLimbs64& l, const OvValue& count) {
  const OvValue zero = bitAnd(l.limb[0], i32Constant(0));
  const std::array<OvValue, 4> by = limbMoveMasks(count);
  const OvValue r = bitAnd(count, i32Constant(15));
  const OvValue down = std::make_shared<ov::op::v1::Subtract>(leftOperand(i32Constant(16), r), r)->output(0);
  const auto limbAt = [&](int32_t index) -> OvValue { return index >= 0 ? l.limb[static_cast<size_t>(index)] : zero; };
  std::array<OvValue, 4> moved;
  for (int32_t k = 0; k < 4; ++k) {
    OvValue m = bitAnd(by[0], limbAt(k));
    for (int32_t j = 1; j < 4; ++j) m = bitOr(m, bitAnd(by[static_cast<size_t>(j)], limbAt(k - j)));
    moved[static_cast<size_t>(k)] = m;
  }
  OvLimbs64 out;
  for (size_t k = 0; k < 4; ++k) {
    const OvValue carried = k == 0 ? zero : shiftRight(moved[k - 1], down);
    out.limb[k] = bitAnd(bitOr(shiftLeft(moved[k], r), carried), limbMask());
  }
  return out;
}

// Whether a BFLOAT16 selection runs on the values' UINT16 bits. The CPU plugin's Select emitter
// executes in f32 or i32 only (jit_select_emitter::get_supported_precisions), so a Select held at
// bf16 runs in f32 and stores each result back to bf16 through uni_vcvtneps2bf16, an emitter
// jit_uni_eltwise_generic<isa>::generate() creates only under AVX512_CORE or AVX2_VNNI_2 and
// store_vector/store_scalar call without a null check: on any other ISA the kernel's code
// generation dereferences null. Measured on an AVX2 host: narrowRealDeviceNan's last Select under a
// composed EXP body, stored f32 -> bf16. Bits select exactly on every ISA.
bool selectsBfloat16OnBits(const ov::element::Type& type) {
  return type == ov::element::bf16 && !openVinoIsaComputes(DataType::BFLOAT16);
}

// The UINT16 bits of a BFLOAT16 storage value: the operand of the bitcast that produced it where
// there is one, a Constant's own bytes as a UINT16 Constant, its own bitcast otherwise.
//
// A Constant never goes through a bitcast node. ConstantFolding evaluates no f16/bf16 input
// (ov::util::unsupported_types, constant_fold_utils.cpp): for a foldable node that has one it clones
// the node over an f32 copy of that Constant (convert_to_supported_precision), and a bitcast of 32
// bits into 16 does not validate. Measured: narrowRealDeviceNan's infinities under every FLOAT32
// body stored as BFLOAT16, "StorageBitcast requires equal source and destination widths ...
// source=f32 ... target=u16" in compile_model.
//
// A data movement (Broadcast, Reshape, Transpose, Gather, Slice: input 0 the moved data, the others its shape or
// index operands -- holdStorageOperand's set) of a value whose bits either case above recovers moves those bits
// instead: the same movement over the UINT16 bits, never a bitcast of the moved value. Such a chain over a Constant
// folds, and ConstantFolding folds a BFLOAT16 node over an f32 copy of its input (the Constant case above), so the
// bitcast would meet f32. Measured on reduce_max_bp and reduce_min_bp at BFLOAT16: a literal's bitcast (Constant
// i32 -> Convert u16 -> StorageBitcast bf16) Reshaped and Broadcast to the row's [3, 8], its bits taken here by
// laneSelect, "StorageBitcast requires equal source and destination widths ... source=f32 ... target=u16" in
// compile_model.
bool isDataMovementNode(const std::shared_ptr<ov::Node>& node) {
  return ov::is_type<ov::op::v3::Broadcast>(node) || ov::is_type<ov::op::v1::Reshape>(node) ||
         ov::is_type<ov::op::v1::Transpose>(node) || ov::is_type<ov::op::v8::Gather>(node) ||
         ov::is_type<ov::op::v8::Slice>(node);
}

// Whether bfloat16Bits reads `value`'s UINT16 bits without a bitcast of its own.
bool bfloat16BitsRecoverable(const OvValue& value) {
  const std::shared_ptr<ov::Node> node = value.get_node_shared_ptr();
  if (const auto cast = ov::as_type_ptr<StorageBitcastOp>(node)) return cast->get_input_element_type(0) == ov::element::u16;
  if (ov::is_type<ov::op::v0::Constant>(node)) return true;
  return isDataMovementNode(node) && bfloat16BitsRecoverable(node->input_value(0));
}

OvValue bfloat16Bits(const OvValue& value) {
  const std::shared_ptr<ov::Node> node = value.get_node_shared_ptr();
  const auto cast = ov::as_type_ptr<StorageBitcastOp>(node);
  if (cast && cast->get_input_element_type(0) == ov::element::u16) return cast->input_value(0);
  if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node))
    return std::make_shared<ov::op::v0::Constant>(ov::element::u16, constant->get_shape(), constant->get_data_ptr())
        ->output(0);
  if (isDataMovementNode(node) && bfloat16BitsRecoverable(node->input_value(0))) {
    ov::OutputVector inputs = node->input_values();
    inputs[0] = bfloat16Bits(inputs[0]);
    return node->clone_with_new_inputs(inputs)->output(0);
  }
  return std::make_shared<StorageBitcastOp>(value, ov::element::u16)->output(0);
}

// A selection never computes on the values it moves: the 32-bit carrier used
// by conversion compositions blends integer bits, and 8-byte storage (INT64,
// UINT64, DOUBLE) moves bytes through StorageSelectOp.
OvValue laneSelect(const OvValue& condition, const OvValue& t, const OvValue& f) {
  // A condition held as u8 {0, 1} (heldTruth) reaches the Select as the truth it stands for.
  const OvValue cond = releasedTruth(condition);
  const auto type = t.get_element_type();
  // A selection between truth values is their logic, (cond AND t) OR (NOT cond AND f), never a
  // v1::Select. The precision pass (boolean -> u8) makes a Select a TypeRelaxed<Select> whose
  // condition's origin type is boolean, re-types every boolean producer to u8 and then drops each
  // held arm's Convert(u8 -> u8) (convert_precision.cpp:337-347). Validating that Select,
  // TypeRelaxedBase::remember_input_data_types (type_relaxed.cpp:24-31) sets boolean on input 0's
  // tensor, which is the condition producer's own output tensor: an arm that is the same output
  // then reads boolean while the other arm reads u8, and compile_model throws "Argument 1 and 2
  // element types must match" (select.cpp:68). An arm is the condition whenever a program selects
  // with its own predicate: TokenTensorPrograms.h's bothOn(a, b) = select(a, b, a) and eitherOn(a, b)
  // = select(a, a, b). Measured: probability_row_sample's storedRowsDraw, Select(Greater, Equal,
  // Greater) at F32/F16/BF16. LogicalAnd / LogicalOr / LogicalNot re-type with EVERY input at origin
  // boolean (fuse_type_to_logical), so no input of theirs is read at two types, and their u8 output
  // is the store a truth value has in the plugin's Eltwise.
  if (type == ov::element::boolean) {
    const OvValue whenTrue = std::make_shared<ov::op::v1::LogicalAnd>(cond, releasedTruth(t))->output(0);
    const OvValue notCond = std::make_shared<ov::op::v1::LogicalNot>(cond)->output(0);
    const OvValue whenFalse = std::make_shared<ov::op::v1::LogicalAnd>(notCond, releasedTruth(f))->output(0);
    return std::make_shared<ov::op::v1::LogicalOr>(whenTrue, whenFalse)->output(0);
  }
  if (type == ov::element::i32) return blend(boolMask(cond), t, f);
  if (selectsBfloat16OnBits(type)) {
    const OvValue bits = laneSelect(cond, bfloat16Bits(t), bfloat16Bits(f));
    const OvValue selected = std::make_shared<StorageBitcastOp>(bits, ov::element::bf16)->output(0);
    markStorageExactIfNarrow(selected);
    return selected;
  }
  // u32 and the 16-bit integers select on the i32 carrier (the carrier rule, carrierSelect) and
  // return at their own type through atStorage. A plain 16-bit Select breaks when it feeds a
  // StorageBitcastOp (the f16/bf16 storage-bits domain: composeFloatToBfloat16Bits,
  // composePinCanonicalNan): that op marks its producer StorageExact, so the precision pass skips
  // the Select while still re-typing its u16 operands to i32 and its boolean condition to u8
  // ("Argument 0 must have boolean element type"). Here the held producer is the Convert, whose
  // i32 input and 16-bit output both survive the pass unchanged.
  if (type == ov::element::u32 || type == ov::element::u16 || type == ov::element::i16) {
    const DataType carried = kernelspec::openVinoStorageElements().dataTypeOf(type);
    return atStorage(carrierSelect(carried, cond, t, f), carried);
  }
  if (type != ov::element::f64 && type != ov::element::i64 && type != ov::element::u64) {
    // HALF/BFLOAT16: both data operands must survive to compile_model() at
    // the SAME element type they already agree on right here (construction
    // already validated it -- the declared output type the admitted-but-
    // failed-to-build diagnostic later echoes, e.g. "-> (f16[6])"). Without
    // this, a literal Constant built via literalValue (unmarked) feeding one
    // arm narrows to f32 while a nested Select/Multiply chain feeding the
    // other arm happens to stay f16/bf16 (its own operands held exact by an
    // unrelated composition upstream), and compile_model's revalidation
    // throws "Argument 1 and 2 element types must match" -- reproduced
    // verbatim by composeAtan2 (tf_atan2 (HALF,HALF)->(HALF)) and shared by
    // every other composed row whose expansion reaches a HALF/BFLOAT16
    // Select, including plain EDGE:divide and EXPR:abs islands sharing a
    // segment with one.
    if (type == ov::element::f16 || type == ov::element::bf16) {
      markStorageExactIfNarrow(t);
      markStorageExactIfNarrow(f);
    }
    return std::make_shared<ov::op::v1::Select>(cond, t, f)->output(0);
  }
  // `t` and `f` share one framework DataType by SELECT's own contract, but
  // their OpenVINO representations can still diverge: one branch's upstream
  // composition may have stayed in its native 64-bit element type while the
  // other's passed through a different path and never widened back.
  // `f` is read at its OWN element type and bitcast to `t`'s where the two
  // differ -- never assumed to be `t`'s, which let a genuinely i32 `f` reach
  // a blend against an i64 `t` uncast: "BitwiseXor_... (Gather i32[2], Gather
  // i64[2]) ... arg0 i32, arg1 i64"
  // (SecondOrderGradientTestLoss#testCtcLossBpFloatMatchesDouble, island
  // [58-74]).
  const OvValue fs = f.get_element_type() == type ? f : std::make_shared<StorageBitcastOp>(f, type)->output(0);
  // Split 8-byte arms into i32 [..., 2] word pairs before StorageSelectOp so upstream placement chains
  // (e.g. matrix_diag's Reshape1 -> Reshape2 under PER_ROW without Broadcast) move in i32 instead of holding
  // 8-byte inPlace Reshape edges that trigger Edge::enforceReorder() -> oneDNN Reorder ("does not support i64").
  const OvValue wordCond =
      std::make_shared<ov::op::v0::Unsqueeze>(cond, i32VectorConstant(std::vector<int32_t>{-1}))->output(0);
  const OvValue selectedWords =
      std::make_shared<StorageSelectOp>(wordCond, storage64WordsOf(t), storage64WordsOf(fs))->output(0);
  return storage64FromWords(selectedWords, type);
}

// A bound input of a carried INTEGRAL walk is held in the walk's types (KernelTemplates.h map / mapAll: an input is held
// in the compute type unless the caller declares another), and every integer of 8, 16 or 32 bits rests on the i32
// carrier there. A value bound at its own storage element (a staged u32 tensor a token-stage graph reads: xtc_filter's
// "Equal (Broadcast:u32[4,1], Constant:i32[]) [failed in EXPR eq compute=UINT32 integral]") is put on the carrier
// (onCarrier: bit-preserving for u32), so it meets the walk's literals and statements at one element. A raw predicate
// stays in its storage (ExprStatementArgs::rawTruthiness), and an 8-byte or real value has no carrier.
OvValue kexprInput(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& value = lane.inputs[static_cast<size_t>(args.node.index)];
  if (!lane.integral || lane.carriedBits == 0 || lane.carriedBits == 64 || args.rawTruthiness != DataType::UNKNOWN ||
      value.get_node() == nullptr || value.get_element_type() == ov::element::i32)
    return value;
  const DataType stored = kernelspec::openVinoStorageElements().dataTypeOf(value.get_element_type());
  if (stored == DataType::UNKNOWN || !carriedInteger(stored)) return value;
  return onCarrier(value, stored);
}

// Forward declarations: defined later in this file, needed here by kexprInputGather's thin
// TensorizedCarriedRegion<OpenVinoExprLane> wrapper below.
DataType storageOf(const ov::element::Type& type);
std::vector<LongType> longShape(const ov::Shape& shape);

// ExprOp::INPUT_GATHER (ADR-0134/ADR-0141): args.gatherCoords gives one already-emitted runtime Value per
// axis of input `args.gatherInput`, lane.shape-shaped like every other MAP node here -- unlike this lane's
// own loadTensor (throws on a non-empty coords list: "per-position read on a whole-space graph lane"),
// ExprGather's coordinates are already whole tensors, not per-position host scalars. The row-major offset
// fold (and the rank-0 "flat index 0" case) is KernelSpec's own TensorizedCarriedRegion::gather; this lane
// supplies only the Reshape{-1}+Gather primitive (tensorizedGather above, including the f64 StorageBitcastOp
// detour) and the coordinates' conversion into i64, the runtime index domain ov::op::v8::Gather's own
// flat-index operand already used. storageOf/longShape need the operand fully static (every row that also
// reaches StableHloKernelExprEmitter.cpp requires static shapes throughout, so this leaf never sees a
// genuinely OpenVINO-dynamic gather target). Returns the gathered value still in the input's own native
// element type (reads the stored value unchanged, like kexprInput above, which this lane also never widens
// toward lane.compute at the leaf): the walk converts it (KernelExprEmitter.h's ExprGatherSources).
// A coordinate entering the tensorized index domain (TensorizedCarriedRegion::gather's row-major offset fold).
// That domain is unheld i64 arithmetic which the CPU plugin's ConvertPrecision narrows to i32 as one piece: the
// plugin's Gather reads its indices as int32 only (intel_cpu nodes/gather.cpp, addSupportedPrimDesc and
// execReference), so the index domain has no wider representation on this plugin. A position coordinate rests on
// the i32 carrier (emitOpenVinoNodePolicy) and converts to i64 like any other. A held 8-byte coordinate -- an INT64
// storage value the walk reads as an index -- would stay i64 beside the narrowed stride constants, so it joins the
// domain through the conversion the plugin applies to every other index value: a Convert out of the held producer
// into i32 (the Convert InsertConvertAfterExtension places after a held node), then a Convert back to i64 that the
// pass re-types to i32 with the fold. Neither Convert is constant-folded: a folded chain over a held Constant inherits
// its StorageExact mark (copy_runtime_info OR-merges it) and would be held at i64 again.
OvValue indexDomainCoordinate(const OvValue& coordinate) {
  if (coordinate.get_element_type() != ov::element::i64) return convertTo(coordinate, ov::element::i64);
  const auto joined = std::make_shared<ov::op::v0::Convert>(coordinate, ov::element::i32);
  ov::pass::disable_constant_folding(joined);
  const auto index = std::make_shared<ov::op::v0::Convert>(joined->output(0), ov::element::i64);
  ov::pass::disable_constant_folding(index);
  return index->output(0);
}

OvValue kexprInputGather(OpenVinoExprLane& lane, const OvExprArgs& args) {
  if (args.gatherCoords == nullptr)
    THROW_EXCEPTION("OpenVinoKernelExprLane: INPUT_GATHER reached with no gather coordinates bound");
  const OvValue& raw = lane.kernelInputs.at(static_cast<size_t>(args.gatherInput));
  if (!raw.get_partial_shape().is_static())
    THROW_EXCEPTION("OpenVinoKernelExprLane: INPUT_GATHER's input operand needs a static shape");
  const std::vector<LongType> shape = longShape(raw.get_shape());
  if (shape.size() != args.gatherCoords->size())
    THROW_EXCEPTION("OpenVinoKernelExprLane: INPUT_GATHER coordinate count does not match input rank");
  std::vector<OvValue> coordinates(args.gatherCoords->size());
  for (size_t axis = 0; axis < coordinates.size(); ++axis)
    coordinates[axis] = indexDomainCoordinate((*args.gatherCoords)[axis]);
  return kernelspec::TensorizedCarriedRegion<OpenVinoExprLane>(lane).gather(
      raw, shape, storageOf(raw.get_element_type()), coordinates, lane.shape);
}

OvValue kexprConstant(OpenVinoExprLane& lane, const OvExprArgs& args) {
  if (args.node.op == ExprOp::SCALAR_PARAM && args.node.index >= 0 &&
      static_cast<size_t>(args.node.index) < lane.scalarOperands.size())
    return lane.scalarOperands[static_cast<size_t>(args.node.index)];
  return literalValue(lane, args.resolvedLiteral());
}

// INTEGRAL meanings of the shared unary ops: rounding is the identity on an
// integer, NEG wraps (0 - x) via OpenVinoCarrierConversionLane::binary's own
// composeIntegerWrap-backed SUB, and ABS is composeIntegerAbs
// (ConversionCompositions.h) over that same adapter -- the identity for an
// unsigned type, otherwise exactly the (x ^ s) - s sign-mask trick this
// file already used by hand (composeIntegerAbs's compare+select form and
// this bit trick are the same Hacker's-Delight identity; ABS(MIN) wraps to
// itself either way -- hand-traced for INT8 MIN=-128: compare(-128<0)=true,
// SUB(0,-128) raw i32 = 128, wrapToType(128, INT8) sign-extends bit 7 of
// 128's low byte (0x80) back out to i32 = -128, so select picks -128).
OvValue kexprIntegralUnary(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& x = operand(args.a);
  const DataType type = kernelspec::integerDataType(lane.carriedBits, lane.carriedSigned);
  switch (args.node.op) {
    case ExprOp::NEG: {
      OpenVinoCarrierConversionLane adapter;
      return adapter.binary(ExprOp::SUB, adapter.constant(0.0, type), x, type);
    }
    case ExprOp::ABS: {
      // lane.carriedBits == 0 inside this INTEGRAL-carrier switch can only
      // mean the compute type is BOOL: kexprDirect routes here only when
      // lane.integral is already true, and bindTypes's own derivation
      // (carriedBits = resolvedIntegral && resolvedCompute != boolean ?
      // integerBits(resolvedCompute) : 0) sets carriedBits to 0 for no other
      // reason once integral is true. integerDataType(0, ...) has no 1-bit
      // width to map and would hand composeIntegerAbs DataType::UNKNOWN,
      // which throws -- but ABS of a BOOL value is the value itself, the
      // same identity composeIntegerAbs already returns for a type whose
      // isBool() it can see (ConversionCompositions.h). Return it directly
      // instead of reconstructing a type integerDataType cannot represent,
      // the same carriedBits==0/getWidth()==1 -> BOOL convention
      // kspecIntegralDataType (KernelExprMlirEmitter.h, CPU-MLIR/Triton/
      // Vulkan's shared entry point) and kexprOperandDataType
      // (SpirvExprLane.h) already apply before calling this composition.
      if (lane.carriedBits == 0) return x;
      OpenVinoCarrierConversionLane adapter;
      return kernelspec::composeIntegerAbs(adapter, x, type);
    }
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::ROUND:
    case ExprOp::RINT:
    case ExprOp::TRUNC:
    case ExprOp::STORAGE_ROUND:
      return x;
    default: break;
  }
  THROW_EXCEPTION("KernelExpr op has no integral OpenVINO statement");
  return {};
}

// Native's expf at the points where the plugin's jit_exp_emitter leaves it, evaluated once with the libm function
// native's EXP calls (exprMathFunction's "expf"; platformmath.h's p_exp<float>), never typed in:
//  - largestFinite: the largest float whose expf is finite (above it expf is +inf; the emitter clamps its input at
//    ln(FLT_MAX) and returns FLT_MAX);
//  - at88 / atMinus88: expf(+-88), the two values sdExp's clamp feeds every larger magnitude to (the emitter gives
//    0x7ef882b3 at 88 where expf gives 0x7ef882b7, and 0 at -88 where expf gives the subnormal 0x0041edc4);
//  - normalFloor: the smallest float whose expf is still normal (below it the emitter returns 0 and expf a
//    subnormal or 0).
struct OpenVinoExpNativePoints {
  float largestFinite;
  float at88;
  float atMinus88;
  float normalFloor;
};

const OpenVinoExpNativePoints& openVinoExpNativePoints() {
  static const OpenVinoExpNativePoints points = [] {
    OpenVinoExpNativePoints p{};
    float x = 88.0f;
    while (std::isfinite(sd::math::sd_expf_raw(std::nextafter(x, std::numeric_limits<float>::infinity()))))
      x = std::nextafter(x, std::numeric_limits<float>::infinity());
    p.largestFinite = x;
    p.at88 = sd::math::sd_expf_raw(88.0f);
    p.atMinus88 = sd::math::sd_expf_raw(-88.0f);
    float floor = -87.0f;
    while (sd::math::sd_expf_raw(std::nextafter(floor, -std::numeric_limits<float>::infinity())) >=
           std::numeric_limits<float>::min())
      floor = std::nextafter(floor, -std::numeric_limits<float>::infinity());
    p.normalFloor = floor;
    return p;
  }();
  return points;
}

// ExprOp::EXP on the FLOAT32 compute admitOpenVinoTranscendental admits: native's expf wherever the plugin's
// jit_exp_emitter departs from it by a special value, the emitter itself (under the OPENVINO_JIT bound,
// TranscendentalUlpBounds.h) everywhere else.
//  - NaN returns itself. The emitter's input clamp is a vminps/vmaxps pair that answers NaN with its bound, so it
//    returned FLT_MAX-range values for NaN (and expEquation's HALF cap then 65504).
//  - Above largestFinite: +inf, as expf.
//  - Exactly +-88: expf(+-88). sdExp's clamp hands every larger magnitude to the leaf as exactly +-88, so these two
//    points carry every clamped input; they are equalities, not ranges, because a raw exp() node (no clamp, native
//    expf over the whole line) reaches this leaf too, and expf(88.5) is not expf(88).
//  - Below normalFloor: exp(x + 64) * fl(e^-64). x + 64 is exact there (both terms are multiples of x's spacing
//    and the sum is smaller), exp(x + 64) is a normal emitter result, and the product rounds once into expf's
//    subnormal or zero result (measured within 2 ULP on every float in [-88, normalFloor), the fewest results off
//    native of the forms measured; OPENVINO_EXP_TAIL in OpenVinoTranscendentalUlpMeasurementTest). Below about
//    -151 the emitter's own exp(x + 64) is 0 and so is expf(x).
// +-0 and every other input take the emitter's Exp.
// Reachable domain: every exp a row emits is sdExp (KernelExpr.cpp, exp(clamp(x, -88, 88)), native's sd_exp clamp
// in templatemath.h) except raw exp() nodes whose arguments are <= 0 by construction:
//  - softmax / logsumexp / CTC / attention shifts x - max (OnlineSoftmaxTemplates.h, CtcLatticeTemplates.h,
//    FAST_EXP's flash-attention scores);
//  - Poisson's exp(-lambda): native returns 0 unless lambda > 0 (random_ops.h:257) and takes that arm only for
//    lambda < 10 (:258), mirrored by RandomGenerationContract.cpp's POISSON_VALID / POISSON_USE_KNUTH steps;
//  - Gamma's exp(log(ub) / alpha): native returns 0 unless alpha > 0 (random_ops.h:307), boosts only for
//    alpha < 1 (:308), and ub is an open uniform in (0, 1), mirrored by GAMMA_VALID_ALPHA / GAMMA_BOOST.
// igamma's raw prefactor exp (KernelExprMath.cpp composeIgammaPrefactor, native's raw p_exp<double>) is DOUBLE
// compute, which admitOpenVinoTranscendental declines. So the leaf sees NaN, [-88, 88], and below -88 only from
// those raw nodes; no graph reaches the emitter arm for 88 < x <= largestFinite or the +inf arm. LogPoissonLoss's
// raw exp(c) and mamba2_ssm's raw exp(A * dt) were the rows that did, and both are sdExp now, as native. That arm is the same
// ov::op::v0::Exp as the interior, whose evidence is OpenVinoTranscendentalUlpMeasurementTest
// #expInteriorEveryFloatWithinMeasuredBound (every FLOAT whose native result is normal, within
// kOpenVinoExpMeasuredUlp); the tail arm's is #expShift64TailOverTheWholeRawTail, and the pinned points' and NaN's
// #expEveryFloatMatchesNativeAtThePinnedPointsAndWithinTheBound. A raw exp row that can pass x > 88 brings its own
// witness.
OvValue kexprExpLeaf(const OvValue& x) {
  const OpenVinoExpNativePoints& native = openVinoExpNativePoints();
  const auto f32 = ov::element::f32;
  const OvValue emitter = std::make_shared<ov::op::v0::Exp>(x)->output(0);
  const auto shifted = std::make_shared<ov::op::v1::Add>(x, scalarConstant<float>(f32, 64.0f));
  ov::disable_fp_contract(shifted);
  const auto tail = std::make_shared<ov::op::v1::Multiply>(
      std::make_shared<ov::op::v0::Exp>(shifted->output(0))->output(0),
      scalarConstant<float>(f32, static_cast<float>(std::exp(-64.0))));
  ov::disable_fp_contract(tail);
  auto select = [](const OvValue& when, const OvValue& then, const OvValue& otherwise) {
    return std::make_shared<ov::op::v1::Select>(when, then, otherwise)->output(0);
  };
  auto constant = [&](float value) { return scalarConstant<float>(f32, value); };
  OvValue result =
      select(std::make_shared<ov::op::v1::Less>(x, constant(native.normalFloor))->output(0), tail->output(0), emitter);
  result = select(std::make_shared<ov::op::v1::Equal>(x, constant(-88.0f))->output(0), constant(native.atMinus88),
                  result);
  result = select(std::make_shared<ov::op::v1::Equal>(x, constant(88.0f))->output(0), constant(native.at88), result);
  result = select(std::make_shared<ov::op::v1::Greater>(x, constant(native.largestFinite))->output(0),
                  constant(std::numeric_limits<float>::infinity()), result);
  return select(std::make_shared<ov::op::v10::IsNaN>(x)->output(0), x, result);
}

// The OpenVINO op each ExprOp translates to one-to-one. The op's contract is the ExprOp's exactly, except for Exp and
// Tanh, which the CPU plugin evaluates with its own JIT polynomial emitters (jit_exp_emitter, and
// jit_dnnl_aux_emitter for Tanh; OpenVINO 2026.0.0) rather than libm. Exp is kexprExpLeaf above: exact at expf's
// special points, under the OPENVINO_JIT bound the lane declares between them. Tanh carries no declaration; it maps
// behind admitOpenVinoTranscendental's permission gate until ADR-0196 A1 composes it. Log runs the plugin's
// reference executor (logf) and the trigonometric / hyperbolic family has no Eltwise algorithm, so the opset's
// reference kernels run it (std::sin, std::asinh, ...): the host libm native calls too. No host evaluation stands in
// for any of them.
// kexprDirect's INT64 / UINT64 statements (the ops openVinoWideIntegerOnLimbs admits on an 8-byte walk), exact on the
// value's 16-bit limbs because the CPU plugin runs no 8-byte Eltwise (admitOpenVinoNodePolicy): ADD / SUB / NEG wrap
// modulo 2^64 through limbsAdd's carries, as native's two's-complement arithmetic; a signed ABS negates a negative
// value (MIN wraps to itself, as native's abs) and an unsigned one is the value; the integer rounding ops are the
// identity, as kexprIntegralUnary's. Each result returns to the operand's own 8-byte storage (storage64OfWords).
OvValue wideIntegerDirect(const OpenVinoExprLane& lane, const OvExprArgs& args, const OvValue& x) {
  const ov::element::Type type = x.get_element_type();
  switch (args.node.op) {
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::RINT: return x;
    case ExprOp::NEG: return wideIntegerOfLimbs(limbsNegate(limbsOfWideInteger(x)), type);
    case ExprOp::ABS: {
      if (!lane.carriedSigned) return x;
      const OvLimbs64 l = limbsOfWideInteger(x);
      const OvValue negative =
          std::make_shared<ov::op::v1::NotEqual>(bitAnd(l.limb[3], i32Constant(0x8000)), i32Constant(0))->output(0);
      return wideIntegerOfLimbs(limbsBlend(boolMask(negative), limbsNegate(l), l), type);
    }
    case ExprOp::ADD:
    case ExprOp::SUB: {
      const OvValue y = operand(args.b);
      if (y.get_element_type() != type)
        THROW_EXCEPTION("OpenVinoKernelExprLane: an 8-byte ADD / SUB reached the lane with operands of two element types");
      const OvLimbs64 a = limbsOfWideInteger(x);
      const OvLimbs64 b = limbsOfWideInteger(y);
      if (args.node.op == ExprOp::ADD) return wideIntegerOfLimbs(limbsAdd(a, b, i32Constant(0)).sum, type);
      return wideIntegerOfLimbs(limbsAdd(a, limbsNot(b), i32Constant(1)).sum, type);
    }
    default: break;
  }
  THROW_EXCEPTION("OpenVinoKernelExprLane: an 8-byte op reached kexprDirect that openVinoWideIntegerOnLimbs does not admit");
  return {};
}

OvValue kexprDirect(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& x = operand(args.a);
  if (isWideInteger(x.get_element_type())) return wideIntegerDirect(lane, args, x);
  if (lane.integral && args.b == nullptr) return kexprIntegralUnary(lane, args);
  switch (args.node.op) {
    case ExprOp::NEG: return std::make_shared<ov::op::v0::Negative>(x)->output(0);
    case ExprOp::ABS: return std::make_shared<ov::op::v0::Abs>(x)->output(0);
    case ExprOp::FLOOR: return std::make_shared<ov::op::v0::Floor>(x)->output(0);
    case ExprOp::CEIL: return std::make_shared<ov::op::v0::Ceiling>(x)->output(0);
    // SQRT_SEED is the lane's own square root with no rounding promise; OpenVINO's Sqrt is its square root.
    case ExprOp::SQRT:
    case ExprOp::SQRT_SEED: return std::make_shared<ov::op::v0::Sqrt>(x)->output(0);
    case ExprOp::EXP: return kexprExpLeaf(x);
    case ExprOp::TANH: return std::make_shared<ov::op::v0::Tanh>(x)->output(0);
    case ExprOp::LOG: return std::make_shared<ov::op::v0::Log>(x)->output(0);
    case ExprOp::TAN: return std::make_shared<ov::op::v0::Tan>(x)->output(0);
    case ExprOp::SIN: return std::make_shared<ov::op::v0::Sin>(x)->output(0);
    case ExprOp::COS: return std::make_shared<ov::op::v0::Cos>(x)->output(0);
    case ExprOp::ASIN: return std::make_shared<ov::op::v0::Asin>(x)->output(0);
    case ExprOp::ACOS: return std::make_shared<ov::op::v0::Acos>(x)->output(0);
    case ExprOp::ATAN: return std::make_shared<ov::op::v0::Atan>(x)->output(0);
    case ExprOp::SINH: return std::make_shared<ov::op::v0::Sinh>(x)->output(0);
    case ExprOp::COSH: return std::make_shared<ov::op::v0::Cosh>(x)->output(0);
    case ExprOp::ASINH: return std::make_shared<ov::op::v3::Asinh>(x)->output(0);
    case ExprOp::ACOSH: return std::make_shared<ov::op::v3::Acosh>(x)->output(0);
    case ExprOp::ATANH: return std::make_shared<ov::op::v3::Atanh>(x)->output(0);
    // Native's RINT is ties-to-even; ov::op::v5::Round::RoundMode::HALF_TO_EVEN
    // is the same rule exactly (not an approximation).
    case ExprOp::RINT:
      return std::make_shared<ov::op::v5::Round>(x, ov::op::v5::Round::RoundMode::HALF_TO_EVEN)->output(0);
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::MUL: return laneArith(lane, args.node.op, x, operand(args.b));
    default: break;
  }
  THROW_EXCEPTION("KernelExpr op has no direct OpenVINO statement");
  return {};
}

// POW: ov::op::v1::Power over the two operands (numpy broadcast). The plugin runs it as one of two kernels, chosen by
// the exponent operand (nodes/kernels/x64/jit_uni_eltwise_generic.cpp and emitters/plugin/x64/
// jit_eltwise_emitters.cpp, OpenVINO 2026.0.0):
//   a tensor exponent    EltwisePowerDynamic: jit_power_dynamic_emitter calls the host powf once per element, the
//                        function native's pow calls, so the result is native's bit for bit;
//   a constant exponent  the plugin rewrites the node to EltwisePowerStatic: jit_power_static_emitter takes a square
//                        root for +-0.5, multiplies repeatedly for an integer exponent and calls powf only for any
//                        other, so its result is not powf's for those exponents.
// Native's pow is powf for every exponent (platformmath.h p_pow<float>), and native bodies raise to constant integer
// exponents (RationalTanh / RationalTanhDerivative: sd_pow(dis, 4) and sd_pow(dis, 3), ops.h), where x*x*x*x rounds
// three times and differs from powf by a few ulp (OPENVINO/rationaltanh_bp/FLOAT: 56 of 256 elements, 1-3 ulp). Both
// rewrites key on a literal constant exponent: the plugin's ConvertToPowerStatic on an ov::op::v0::Constant input 1
// (intel_cpu convert_to_power_static.cpp:85-101), Snippets' ConvertPowerToPowerStatic on a snippets::op::Scalar input
// 1 (convert_power_to_powerstatic.cpp:23-27, a Scalar being a Constant scalar inside a Subgraph). A constant exponent
// over a computed base is therefore presented as runtime data, the value leftOperand gives a constant minuend or
// dividend for the same reason (Select(isnan(base), c, c): c everywhere, never read as a constant), so the plugin runs
// jit_power_dynamic_emitter's powf on every element (Snippets' generator maps v1::Power to it, cpu_generator.cpp:308).
// A constant base and exponent fold to a constant; a computed exponent is already the dynamic kernel.
OvValue kexprPower(OpenVinoExprLane&, const OvExprArgs& args) {
  const OvValue a = operand(args.a);
  const OvValue b = operand(args.b);
  markStorageExactIfNarrow(a);
  markStorageExactIfNarrow(b);
  return std::make_shared<ov::op::v1::Power>(a, leftOperand(b, a))->output(0);
}

// v1::Power is the real-valued x^y. An INTEGRAL or BOOL carrier holds no real operand for it: the walk expands
// integer POW through a real-scoped node, which admitOpenVinoNodePolicy answers before this. Every exponent reaches
// the plugin as a tensor (kexprPower presents a constant one as runtime data), so every POW is the host powf, exact.
kernelspec::RouteVerdict admitOpenVinoPower(const OpenVinoExprLane& lane, const ExprNode&) {
  if (lane.compute != ov::element::f32)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_DTYPE,
        "OpenVINO v1::Power is the FLOAT32-compute x^y of this lane; another compute carrier is not a real power");
  return kernelspec::RouteVerdict();
}

// Exp and Tanh (Power has its own predicate above): the plugin's JIT emitters, f32 only (their
// get_supported_precisions is {f32}). Another compute element has no emitter at all, so the node is declined: it runs
// on another lane or as its own native op.
//
// Exp's leaf (kexprExpLeaf) takes expf's own values where jit_exp_emitter leaves it by a special value (NaN, above
// ln(FLT_MAX), +-88, below ln(FLT_MIN)) and the emitter between them, under the OPENVINO_JIT bound the lane declares
// for EXP (openVinoKernelLane's withTranscendentalEvaluator). Tanh runs at the vendor's accuracy with no declaration.
// OpenVinoTranscendentalUlpMeasurementTest measures what the plugin does on a host that has it.
kernelspec::RouteVerdict admitOpenVinoTranscendental(const OpenVinoExprLane& lane, const ExprNode&) {
  if (lane.compute != ov::element::f32)
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_DTYPE,
                                             "OpenVINO's JIT Exp and Tanh emitters execute FLOAT32 compute only");
  return kernelspec::RouteVerdict();
}

// MIN / MAX: ov::op::v1::Minimum / Maximum on the integer carriers, whose order is the carrier's own signed order
// (an unsigned 8- or 16-bit value is zero-extended onto the i32 carrier, so its order is the signed one). A BOOL is
// the LogicalAnd / LogicalOr of its operands: false < true.
// A floating MIN / MAX is native's own ternary, sd_min = `a < b ? a : b` and sd_max = `a > b ? a : b` (KernelExpr.h
// sdMin / sdMax; KernelExprMath.cpp composeMinTernary / composeMaxTernary), built from exactly this lane's CMP_LT /
// CMP_GT statement (kexprCompare's floating path: an ordered IEEE Less / Greater, false on a NaN either side and on
// two zeros of either sign) and its SELECT statement (laneSelect, which moves the chosen operand's bits). So a NaN on
// either side, or a signed-zero tie, yields b, as native's does on every host. The plugin's Minimum / Maximum are
// never used for a float: they order a NaN and a signed zero by host ISA (x86 vminps / vmaxps return the second
// operand, aarch64 fminnm / fmaxnm return the number and order -0 below +0).
OvValue kexprMinMax(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue a = operand(args.a);
  const OvValue b = operand(args.b);
  const bool isMin = args.node.op == ExprOp::MIN;
  if (!lane.integral) {
    markStorageExactIfNarrow(a);
    markStorageExactIfNarrow(b);
    const OvValue keepsA = isMin ? std::make_shared<ov::op::v1::Less>(a, b)->output(0)
                                 : std::make_shared<ov::op::v1::Greater>(a, b)->output(0);
    return laneSelect(keepsA, a, b);
  }
  if (lane.carriedBits == 0) {
    if (isMin) return std::make_shared<ov::op::v1::LogicalAnd>(a, b)->output(0);
    return std::make_shared<ov::op::v1::LogicalOr>(a, b)->output(0);
  }
  if (isMin) return std::make_shared<ov::op::v1::Minimum>(a, b)->output(0);
  return std::make_shared<ov::op::v1::Maximum>(a, b)->output(0);
}

// A floating MIN / MAX is admitted: kexprMinMax builds native's ternary from the lane's own compare and select. An
// unsigned 32-bit value rides an i32 carrier whose Minimum / Maximum order is signed.
kernelspec::RouteVerdict admitOpenVinoMinMax(const OpenVinoExprLane& lane, const ExprNode&) {
  if (lane.integral && lane.carriedBits == 32 && !lane.carriedSigned)
    return "OpenVINO's Minimum / Maximum order the i32 carrier of an unsigned 32-bit value as signed";
  return kernelspec::RouteVerdict();
}

// TRUTH (ConversionRule::TO_BOOL): native truthiness of the operand in its
// own representation (KernelExpr.h's ExprOp::TRUTH doc comment) -- BOOL is
// already a truth value; every other type is NotEqual against a zero built
// in that SAME operand's own element type. `x` already carries whatever OV
// element type this lane bound it in -- its own raw storage type when it is
// a raw-truthiness predicate (ExprStatementArgs::rawTruthinessOf(args.node.a)
// != UNKNOWN: "a raw predicate stays in its storage", NodePolicyTemplates.h),
// or lane.compute otherwise -- so building the zero from x's own
// get_element_type() always matches without a second typed-constant step.
// This replaces the former truthy()-via-CMP_NE special case (the deleted
// inTypeOf helper and kexprCompare's mixed-element-type branch immediately
// below): that path existed only because truthy() used to emit a raw CMP_NE
// node whose zero constant came pre-built in the walk's compute type. TRUTH
// is now its own ExprOp with its own statement, so no comparison on this
// lane ever sees two operands of different element types any more.
//
// Native TRUTH for a float is decided on its representation, not a flushing
// compare (ConversionCompositions.h's composeTruth: NaN true, +-0 false,
// every subnormal true). This lane's ordinary float comparisons (kexprCompare
// below, used throughout every other float op here) already rely on
// OpenVINO's compiled comparison kernels preserving subnormals; nothing in
// this file shows the compiled v1::NotEqual this statement emits flushes
// subnormals. This uses
// the plain NotEqual rather than ConversionCompositions.h's composeTruth,
// which would route every float truth through the lane's bitcast for no
// gain on a device whose comparisons preserve subnormals. DeviceProfile::
// floatEnvironment.comparisonsPreserveSubnormals (DeviceProfile.h) is where
// that fact belongs if a future probe on this build's compiled comparisons
// ever proves otherwise; the central walk would then decide float
// comparisons on bit patterns for that device (floatEnvironmentNodeRejection,
// routesPredicateOnBits), over this lane's BITCAST (kexprBitcast).
// The boolean truth of a value in its own storage type: TRUTH's statement, and the condition test
// of the whole-space coordinate forms (wholeSpaceCoordinates).
OvValue truthOf(const OvValue& x) {
  if (x.get_element_type() == ov::element::boolean) return x;
  // An 8-byte operand (INT64, UINT64, DOUBLE: a raw predicate in its storage)
  // takes its truth from its bytes; the NotEqual then runs on the held u8
  // result, a width the plugin's Eltwise executes (StorageTruthOp's note above).
  if (x.get_element_type().size() == 8)
    return releasedTruth(std::make_shared<StorageTruthOp>(x, x.get_element_type())->output(0));
  const OvValue zero = scalarConstant<double>(x.get_element_type(), 0.0);
  // `zero` is a fresh literal at x's own type, built right here rather than
  // read from args.b -- the one join in this file whose second operand
  // never passes through an existing args-level accessor, so it needs its
  // own explicit mark alongside x, same StorageExact join hazard as Select.
  markStorageExactIfNarrow(x);
  markStorageExactIfNarrow(zero);
  return std::make_shared<ov::op::v1::NotEqual>(x, zero)->output(0);
}

OvValue kexprTruth(OpenVinoExprLane&, const OvExprArgs& args) { return truthOf(operand(args.a)); }

// Ordered IEEE comparisons: false on NaN except NE, -0 == +0. The plugin
// compares in f32, which is exact for every floating and 8/16-bit carried
// value; a 32-bit carried value compares through its bit pattern instead.
// `a`/`b` are always the same element type now that TRUTH (above) owns the
// one raw-storage-vs-compute-type mismatch this lane ever had to bridge.
OvValue kexprCompare(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue a = operand(args.a);
  const OvValue b = operand(args.b);
  // An INT64 / UINT64 pair (an 8-byte walk, openVinoWideIntegerOnLimbs): the plugin runs no 8-byte Less / Equal, so
  // the order is limbsCompare's on the values' 16-bit limbs, in the walk's own signedness (ExprStatementArgs::compare).
  if (isWideInteger(a.get_element_type()) || isWideInteger(b.get_element_type())) {
    if (a.get_element_type() != b.get_element_type())
      THROW_EXCEPTION("OpenVinoKernelExprLane: an 8-byte comparison reached the lane with operands of two element types");
    return limbsCompare(args.node.op, limbsOfWideInteger(a), limbsOfWideInteger(b), args.compareOrder().isSigned());
  }
  if (lane.carriedBits == 32 && a.get_element_type() == ov::element::i32) {
    // The walk's ordering (ExprStatementArgs::compare): order.isSigned()
    // decides the 32-bit carrier's own bit-pattern order (belowMask). Always
    // SIGNED or UNSIGNED here, never FLOAT: lane.carriedBits == 32 implies
    // an INTEGRAL invocation.
    const bool signedOrder = args.compareOrder().isSigned();
    switch (args.node.op) {
      case ExprOp::CMP_LT: return maskIsSet(belowMask(signedOrder, a, b));
      case ExprOp::CMP_GT: return maskIsSet(belowMask(signedOrder, b, a));
      case ExprOp::CMP_LE:
        return std::make_shared<ov::op::v1::LogicalNot>(maskIsSet(belowMask(signedOrder, b, a)))->output(0);
      case ExprOp::CMP_GE:
        return std::make_shared<ov::op::v1::LogicalNot>(maskIsSet(belowMask(signedOrder, a, b)))->output(0);
      case ExprOp::CMP_EQ: return std::make_shared<ov::op::v1::Equal>(bitXor(a, b), i32Constant(0))->output(0);
      case ExprOp::CMP_NE: return maskIsSet(bitXor(a, b));
      default: break;
    }
    THROW_EXCEPTION("KernelExpr op is not an OpenVINO comparison");
    return {};
  }
  // Past the 32-bit INTEGRAL carrier case above: a/b are HALF/BFLOAT16/
  // DOUBLE compute values, or a native INT64/UINT64 pair, built directly
  // from args.a/args.b with no carrier adapter in between -- the same
  // StorageExact join hazard laneSelect/laneArith guard against applies to
  // every comparator below.
  markStorageExactIfNarrow(a);
  markStorageExactIfNarrow(b);
  switch (args.node.op) {
    case ExprOp::CMP_LT: return std::make_shared<ov::op::v1::Less>(a, b)->output(0);
    case ExprOp::CMP_LE: return std::make_shared<ov::op::v1::LessEqual>(a, b)->output(0);
    case ExprOp::CMP_GT: return std::make_shared<ov::op::v1::Greater>(a, b)->output(0);
    case ExprOp::CMP_GE: return std::make_shared<ov::op::v1::GreaterEqual>(a, b)->output(0);
    case ExprOp::CMP_EQ: return std::make_shared<ov::op::v1::Equal>(a, b)->output(0);
    case ExprOp::CMP_NE: return std::make_shared<ov::op::v1::NotEqual>(a, b)->output(0);
    default: break;
  }
  THROW_EXCEPTION("KernelExpr op is not an OpenVINO comparison");
  return {};
}

OvValue kexprLogical(OpenVinoExprLane&, const OvExprArgs& args) {
  switch (args.node.op) {
    case ExprOp::NOT: return std::make_shared<ov::op::v1::LogicalNot>(operand(args.a))->output(0);
    case ExprOp::AND: return std::make_shared<ov::op::v1::LogicalAnd>(operand(args.a), operand(args.b))->output(0);
    case ExprOp::OR: return std::make_shared<ov::op::v1::LogicalOr>(operand(args.a), operand(args.b))->output(0);
    default: break;
  }
  THROW_EXCEPTION("KernelExpr op is not an OpenVINO logical op");
  return {};
}

OvValue kexprSelect(OpenVinoExprLane& lane, const OvExprArgs& args) {
  return laneSelect(operand(args.a), operand(args.b), operand(args.c));
}

// ExprOp::BITCAST (ADR-0184's 2026-11-28 amendment): the operand's bits as the same-width value of the other
// representation (KernelExpr.h). A reinterpretation runs no arithmetic, and no opset op computes one: it is the lane's
// one held storage view, openVinoStorageRetype -- OpenVinoRealConversionLane::bitcast's StorageBitcastOp (an
// ov::OpExtension this file registers: a narrow-float or 8-byte result held StorageExact, its producer marked), a
// Constant's own bytes for a Constant, an existing bitcast's operand for its exact inverse -- the same retype the
// backend applies to a storage-view operand (ADR-0141). The typed plan reads the operand in its held type (heldTypeOf)
// and holds the result in kspecBitcastResultType of it (args.held). An integer of 8 or 16 bits rests on the i32
// carrier as its value (the carrier rule), so it is first put at its own storage width (atStorage), whose bits the
// reinterpretation reads, and an integer result goes back onto the carrier the same way (below).
OvValue kexprBitcast(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& x = operand(args.a);
  const DataType held = args.heldTypeOf(args.node.a);
  const DataType from = held != DataType::UNKNOWN ? held : lane.exprValueType(x);
  const DataType to = args.held;
  if (from == DataType::UNKNOWN || to == DataType::UNKNOWN) {
    THROW_EXCEPTION("OpenVinoKernelExprLane: BITCAST of a value the typed plan holds in no known type");
    return {};
  }
  const OvValue source =
      carriedInteger(from) && kernelspec::elementTypeInfo(from).valueBits < 32 ? atStorage(x, from) : x;
  std::string reason;
  const std::shared_ptr<void> retyped = openVinoStorageRetype(std::make_shared<OvValue>(source), to, reason);
  if (!retyped) {
    const std::string message = "OpenVinoKernelExprLane: BITCAST " + DataTypeUtils::asString(from) + " -> " +
                                DataTypeUtils::asString(to) + ": " + reason;
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  const OvValue result = *static_cast<const OvValue*>(retyped.get());
  // The retype leaves a u8 / i8 / u16 / i16 / u32 result at its own element (the storage boundary). In an INTEGRAL
  // walk an integer of 8, 16 or 32 bits rests on the i32 carrier in its canonical form (the carrier rule, at the
  // ConversionLane adapter's comment): its consumers compute there -- the sign flip's BitwiseXor against an i32
  // literal, a word Select's i32 arms (laneSelect) -- and an i16 beside them is an operand OpenVINO's validation
  // refuses. onCarrier sign-extends an INT16, zero-extends a UINT16 and keeps a UINT32's bits (convertTo);
  // emitOpenVinoNodePolicy records the target (typedNode), as it does a CONVERT's, so exprValueType answers the type
  // the plan holds the result in.
  if (lane.integral && carriedInteger(to)) return onCarrier(result, to);
  return result;
}

// The index of `node` in `graph`, by address: -1 for a node `graph` does not hold (or no graph). The node a lane's
// admission hook or node policy is asked about is a node of the bound walk (ExprGraphScope binds lane.exprGraph,
// ExprTypedWalkScope the typed plan over it).
int32_t openVinoWalkIndexOf(const kernelspec::ExprGraph* graph, const ExprNode& node) {
  if (graph == nullptr || graph->nodes().empty()) return -1;
  const ExprNode* first = graph->nodes().data();
  const ExprNode* end = first + graph->nodes().size();
  const std::less<const ExprNode*> before;
  if (before(&node, first) || !before(&node, end)) return -1;
  return static_cast<int32_t>(&node - first);
}

// BITCAST's admission: openVinoStorageRetype's refusals, asked of the typed plan before anything is built, so a cell
// kexprBitcast cannot build declines instead of throwing at emission (the reasons are the retype's own). The walk
// under admission (activeExprTypedWalkSlot) holds the result's type and the operand's (heldTypeOf).
//  - a result the plan holds in no known type (kexprBitcast's own refusal);
//  - an element type OpenVINO has none for, either side;
//  - unequal storage widths;
//  - a BOOL on either side, except BOOL into an integer (a Convert of 0 / 1).
// The retype's fourth refusal, a 16-bit integer Select producer, cannot be reached from kexprBitcast: laneSelect
// selects a u16 / i16 on the i32 carrier and returns it through atStorage's Convert, and kexprBitcast puts a carried
// source at its storage width through atStorage, so the retype's producer is a Convert or a node that is no v1::Select.
// The retype keeps that refusal, and kexprBitcast throws on it: a future producer that broke this is a build error,
// never a wrong graph. An operand the plan holds in no type is resolved at emission from its value (exprValueType).
kernelspec::RouteVerdict admitOpenVinoBitcast(const OpenVinoExprLane&, const ExprNode& node) {
  const kernelspec::ExprTypedWalk& walk = kernelspec::activeExprTypedWalkSlot();
  const int32_t index = openVinoWalkIndexOf(walk.graph, node);
  if (walk.plan == nullptr || index < 0) return kernelspec::RouteVerdict();
  const DataType to = walk.plan->heldTypeOf(index);
  if (to == DataType::UNKNOWN)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "OpenVinoKernelExprLane: BITCAST of a value the typed plan holds in no known type");
  const DataType from = walk.plan->heldTypeOf(node.a);
  if (from == DataType::UNKNOWN) return kernelspec::RouteVerdict();
  ov::element::Type toElement;
  if (!kernelspec::openVinoStorageElements().find(to, toElement))
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_ADMISSION,
                                             "OpenVINO has no element type for " + DataTypeUtils::asString(to));
  ov::element::Type fromElement;
  if (!kernelspec::openVinoStorageElements().find(from, fromElement))
    return kernelspec::RouteVerdict::decline(kernelspec::RouteCause::PRIMITIVE_ADMISSION,
                                             "OpenVINO has no element type for " + DataTypeUtils::asString(from));
  const kernelspec::ElementTypeInfo& source = kernelspec::elementTypeInfo(from);
  const kernelspec::ElementTypeInfo& destination = kernelspec::elementTypeInfo(to);
  if (!source.known() || !destination.known() || source.storageBits != destination.storageBits)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "a storage retype needs equal storage widths, but " + fromElement.get_type_name() + " (" +
            std::to_string(source.storageBits) + " bits) meets " + toElement.get_type_name() + " (" +
            std::to_string(destination.storageBits) + " bits)");
  if ((source.isBool() || destination.isBool()) && !(source.isBool() && destination.isInteger()))
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        std::string("OpenVINO has no bit-exact primitive from ") + fromElement.get_type_name() + " into " +
            toElement.get_type_name() +
            ": a Convert or NotEqual maps every nonzero byte to 1, and a StorageBitcast would leave a declared "
            "boolean output the plugin's boolean -> u8 precision pass cannot re-type");
  return kernelspec::RouteVerdict();
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): defined below, after
// exactFloatToInt/realOf/tokenNarrow -- the same already-proven
// conversionRuleOf-driven primitives this lane's own storage-boundary NARROW
// dispatches on (int<->int wrap, real->int saturating, ->real, plain
// Convert), never a second conversion path of its own.
OvValue kexprConvert(OpenVinoExprLane& lane, const OvExprArgs& args);

OvValue kexprBoundedLoop(OpenVinoExprLane& lane, const OvExprArgs& args) {
  if (!args.loopInitial || !args.loopOutputs || !args.loopStep || args.loopCap < 0)
    THROW_EXCEPTION("OpenVINO BOUNDED_LOOP requires its cap, carried values and body");
  if (args.loopCap == 0) {
    *args.loopOutputs = *args.loopInitial;
    return {};
  }
  const auto extent = ov::op::v0::Constant::create(ov::element::i64, {lane.shape.size()}, lane.shape);
  const auto yes = scalarConstant<bool>(ov::element::boolean, true);
  const auto cap = scalarConstant<int64_t>(ov::element::i64, args.loopCap);
  const auto loop = std::make_shared<ov::op::v5::Loop>(cap, yes);
  ov::ParameterVector parameters;
  ov::OutputVector initial, carried;
  std::unordered_set<const ov::Node*> localParameters;
  // A truth value crosses the body as u8 {0, 1} (heldTruth): its Parameter and Result are u8, the
  // body reads NotEqual(Parameter, 0) where the carried value is the truth itself, and the loop's
  // outputs are released back to truth values below.
  std::vector<bool> truthCarried;
  for (const auto& value : *args.loopInitial) {
    const auto broadcast = std::make_shared<ov::op::v3::Broadcast>(value, extent)->output(0);
    const bool truth = broadcast.get_element_type() == ov::element::boolean;
    truthCarried.push_back(truth);
    const OvValue held = heldTruth(broadcast);
    auto parameter = std::make_shared<ov::op::v0::Parameter>(held.get_element_type(), held.get_partial_shape());
    parameters.push_back(parameter);
    localParameters.insert(parameter.get());
    initial.push_back(held);
    if (truth) {
      const OvValue released = releasedTruth(parameter->output(0));
      localParameters.insert(released.get_node());
      carried.push_back(released);
    } else {
      carried.push_back(parameter->output(0));
    }
  }
  const ov::element::Type truthElement = carrierElement(DataType::BOOL);
  const auto activeInitial =
      std::make_shared<ov::op::v3::Broadcast>(scalarConstant<double>(truthElement, 1.0), extent)->output(0);
  const auto active = std::make_shared<ov::op::v0::Parameter>(truthElement, activeInitial.get_partial_shape());
  parameters.push_back(active);
  const OvValue activeTruth = releasedTruth(active->output(0));
  localParameters.insert(activeTruth.get_node());

  // Close the body over its outer graph values without sharing Parameters or
  // mutating outer users. Each boundary output becomes one invariant input.
  std::unordered_set<const ov::Node*> outer;
  std::function<void(const OvValue&)> remember = [&](const OvValue& value) {
    if (!outer.insert(value.get_node()).second) return;
    for (const auto& input : value.get_node()->input_values()) remember(input);
  };
  for (const auto& value : lane.streams) remember(value);
  for (const auto& value : lane.inputs) remember(value);
  for (const auto& value : lane.scalarOperands) remember(value);
  for (const auto& value : *args.loopInitial) remember(value);
  const auto next = args.loopStep(carried);
  if (next.size() != carried.size() + 1)
    THROW_EXCEPTION("OpenVINO BOUNDED_LOOP body must return carried values and continue");
  std::map<std::pair<const ov::Node*, size_t>, OvValue> localized;
  std::vector<std::pair<ov::ParameterVector::value_type, OvValue>> invariants;
  std::function<OvValue(const OvValue&)> localize = [&](const OvValue& value) -> OvValue {
    const auto key = std::make_pair(value.get_node(), value.get_index());
    const auto found = localized.find(key);
    if (found != localized.end()) return found->second;
    if (localParameters.count(value.get_node()) || ov::is_type<ov::op::v0::Constant>(value.get_node())) return value;
    if (outer.count(value.get_node()) || ov::is_type<ov::op::v0::Parameter>(value.get_node())) {
      const auto parameter = std::make_shared<ov::op::v0::Parameter>(value.get_element_type(), value.get_partial_shape());
      parameters.push_back(parameter);
      invariants.emplace_back(parameter, value);
      return localized.emplace(key, parameter->output(0)).first->second;
    }
    ov::OutputVector inputs;
    for (const auto& input : value.get_node()->input_values()) inputs.push_back(localize(input));
    const auto clone = value.get_node()->clone_with_new_inputs(inputs);
    cloneRuntimeInfo(value.get_node_shared_ptr(), clone);
    for (size_t i = 0; i < clone->get_output_size(); ++i)
      localized.emplace(std::make_pair(value.get_node(), i), clone->output(i));
    return localized.at(key);
  };
  ov::ResultVector results;
  for (size_t i = 0; i < carried.size(); ++i) {
    const OvValue stepped = localize(next[i]);
    results.push_back(std::make_shared<ov::op::v0::Result>(
        laneSelect(activeTruth, truthCarried[i] ? heldTruth(stepped) : stepped, parameters[i]->output(0))));
  }
  const OvValue nextActive =
      std::make_shared<ov::op::v1::LogicalAnd>(activeTruth, localize(next.back()))->output(0);
  results.push_back(std::make_shared<ov::op::v0::Result>(heldTruth(nextActive)));
  std::vector<int64_t> axes(lane.shape.size());
  for (size_t i = 0; i < axes.size(); ++i) axes[i] = static_cast<int64_t>(i);
  const auto axis = ov::op::v0::Constant::create(ov::element::i64, {axes.size()}, axes);
  const auto condition = std::make_shared<ov::op::v1::ReduceLogicalOr>(nextActive, axis, false);
  results.push_back(std::make_shared<ov::op::v0::Result>(condition));
  loop->set_function(std::make_shared<ov::Model>(results, parameters));
  loop->set_special_body_ports({-1, static_cast<int64_t>(results.size() - 1)});
  for (size_t i = 0; i < carried.size(); ++i)
    loop->set_merged_input(parameters[i], initial[i], results[i]->input_value(0));
  loop->set_merged_input(active, activeInitial, results[carried.size()]->input_value(0));
  for (const auto& invariant : invariants) loop->set_invariant_input(invariant.first, invariant.second);
  ov::OutputVector iterated;
  for (size_t i = 0; i < carried.size(); ++i) iterated.push_back(loop->get_iter_value(results[i]->input_value(0), -1));
  loop->validate_and_infer_types();
  args.loopOutputs->clear();
  for (size_t i = 0; i < carried.size(); ++i)
    args.loopOutputs->push_back(truthCarried[i] ? releasedTruth(iterated[i]) : iterated[i]);
  return {};
}

// Forward declaration: the narrow half of this round-trip must pin NaN to
// the target's canonical bit pattern exactly like the NARROW token boundary
// does (narrowRealDeviceNan / composeNarrowFloat, ConversionCompositions.h,
// defined further down next to OpenVinoRealConversionLane, the adapter it is
// built over) -- a plain Convert alone would not reproduce that pin for a
// HALF/BFLOAT16 storage type, exactly the gap narrowRealDeviceNan's own doc
// comment (ADR-0154) exists to close. Only the widen-back leg stays a plain
// Convert: narrowRealDeviceNan's own doc notes composeNarrowFloat's convert()
// calls are plain float<->float widen/narrow, which plain Convert already is.
OvValue narrowRealDeviceNan(const OvValue& x, const ov::element::Type& target);

// ConversionCompositions.h's ONE OpenVINO ConversionLane adapter for this
// lane's REAL (genuinely OV-typed) float/int domain (ADR-0154): used by
// composeNarrowFloat (narrowRealDeviceNan below -- the native
// cpu_float2ihalf_rn / bfloat16::operator=(float&) canonical-NaN pin,
// 0x7FFF / 0x7FC0 regardless of source sign or payload, that a plain
// Convert alone would not reproduce), composeSaturatingFloatToInt
// (exactFloatToInt further down, replacing the former realToI32/realToU32/
// narrowIntBound/narrowIntZero/narrowFloatBounds family) and an integer /
// BOOL storage's composeStorageRound (kexprStorageRound right below). Every
// Value here is a genuine OV element of its own DataType via
// kernelspec::openVinoStorageElements() -- the NARROW output boundary, never
// OpenVinoCarrierConversionLane's INTEGRAL carrier. A DOUBLE comparison
// (composeFloatWiden's and composePinCanonicalNan's NaN tests, round-to-odd
// narrowing, the saturating clamp) is decided on the value's 16-bit limbs
// (doubleCompareOnLimbs), with no 8-byte Eltwise and no f64 arithmetic.
//
// Hand-traced: FLOAT32 300.5 -> INT8 (composeSaturatingFloatToInt, 8-bit
// target, patchMax=false): v=300.5 (from==floatType); isNan=false;
// safe=v=300.5; clamped=select(300.5<-128.0,...)=300.5, then
// select(300.5>127.0,127.0,...)=127.0; result=convert(127.0,FLOAT32,INT8)
// = genuine Convert, exact since 127 is already in [dstMin,dstMax] (the
// essay above exactFloatToInt measured Convert exact in-range) = 127.
// Native saturating clamp: 300.5 -> INT8_MAX=127. Match.
// FLOAT32 NaN -> UINT8: v=NaN; isNan=NotEqual(NaN,NaN)=true;
// safe=select(true,0.0,NaN)=0.0; clamped stays 0.0 (already in [0,255]);
// result=convert(0.0,FLOAT32,UINT8)=0. Native: NaN -> 0. Match.
struct OpenVinoRealConversionLane {
  using Value = OvValue;
  // Every compose* composition in ConversionCompositions.h (composeNarrowFloat,
  // composeRoundToOddDoubleToFloat, composeSaturatingFloatToInt,
  // composeIeeeCompareBits, ...) builds its own literals exclusively through
  // this method, never a raw scalarConstant call: holding here (holdStorage
  // below) protects every one of them for a storage-sensitive type without a
  // per-composition patch in that shared, backend-agnostic header.
  //
  // An integer of 8, 16 or 32 bits is the i32 carrier's canonical value of its
  // type (the carrier rule, carriedInteger): a u32 Constant of 2^31 or more is
  // what the plugin's precision pass saturates (measured: UINT32_MAX came out
  // as 2147483647), and a u8 / u16 / i16 Constant beside i32 operands is the
  // element-type mismatch the rule exists to prevent.
  Value constant(double value, DataType type) {
    if (carriedInteger(type)) return carrierConstant(type, static_cast<int64_t>(value));
    return holdStorage(scalarConstant<double>(kernelspec::openVinoStorageElements()(type), value));
  }
  // Reached for a 32-bit saturating target's exact max bit pattern
  // (composeSaturatingFloatToInt's patchMax step), a NaN's canonical bits and
  // a mask of bits: an integer type, never float, so a plain Constant of the
  // raw bits is exact (two's complement / unsigned storage, no IEEE encoding
  // to get wrong). An 8/16/32-bit one is the carrier's value of those bits
  // (constant() above); a 64-bit one is held by the same holdStorage rule as
  // constant(), so a 64-bit target's literal can never be the one node the
  // precision pass narrows beside a held 64-bit operand.
  Value bitsConstant(uint64_t bits, DataType type) {
    if (carriedInteger(type)) return carrierConstant(type, static_cast<int64_t>(bits));
    const ov::element::Type t = kernelspec::openVinoStorageElements()(type);
    if (kernelspec::elementTypeInfo(type).isUnsignedInteger()) return holdStorage(scalarConstant<uint64_t>(t, bits));
    if (kernelspec::elementTypeInfo(type).isInteger())
      return holdStorage(scalarConstant<int64_t>(t, static_cast<int64_t>(bits)));
    // A float constant is its bit pattern reinterpreted (composeFloatWiden's
    // canonical NaN): the unsigned integer of its width, then this adapter's
    // own bitcast (StorageBitcastOp), so no value conversion touches the bits.
    if (kernelspec::elementTypeInfo(type).isFloat()) {
      const DataType bitsType =
          kernelspec::conversion_detail::unsignedOfWidth(kernelspec::elementTypeInfo(type).storageBits);
      return bitcast(bitsConstant(bits, bitsType), bitsType, type);
    }
    THROW_EXCEPTION("OpenVinoRealConversionLane: bitsConstant has no typed constant for this DataType");
    return {};
  }
  Value convert(const Value& x, DataType from, DataType to) {
    // composeSaturatingFloatToInt only ever calls convert() on a value
    // already clamped into [dstMin, dstMax] (or exactly 0 for NaN) --
    // OpenVINO's plain Convert is bit-exact there (this file's own essay
    // above exactFloatToInt measured it; only the UNCLAMPED Convert
    // disagrees with native). composeNarrowFloat's own convert() calls are
    // plain float<->float widen/narrow, which plain Convert already was
    // (the deleted hand narrowRealDeviceNan's own `narrowed` value).
    //
    // BFLOAT16 is the one FLOAT_NARROW target the CPU plugin's compiled
    // kernel cannot always physically store: jit_uni_eltwise_generic::
    // generate() (openvino_external's nodes/kernels/x64/
    // jit_uni_eltwise_generic.cpp) only builds its FLOAT32->BFLOAT16 JIT
    // emitter (jit_uni_vcvtneps2bf16) under AVX512_CORE or AVX2_VNNI_2;
    // store_vector/store_scalar's `case ov::element::bf16` then call that
    // emitter unconditionally the moment a chain's compute precision and
    // BFLOAT16 storage actually disagree (needing a real down-convert, not
    // the src_prc==dst_prc identity store), with no null check -- on any
    // other host (plain AVX2, this lane's own openVinoIsaComputes
    // (BFLOAT16) ISA gate already used above in bindTypes) that emitter is
    // a null shared_ptr and the physical store segfaults. Build the IEEE
    // round-to-nearest-even BFLOAT16 bit pattern ourselves, entirely in the
    // UINT32/UINT16 integer domain (composeFloatToBfloat16Bits,
    // ConversionCompositions.h -- the primitive its own doc comment says a
    // lane "without a correctly rounding FLOAT32 -> BFLOAT16 conversion"
    // stores or bitcasts), then reinterpret those bits as BFLOAT16 storage
    // with a zero-cost StorageBitcastOp: the plugin's integer eltwise store
    // path has no conditionally-null emitter, and a bitcast rewrites no
    // byte in memory, so the physical store downstream this produces is a
    // plain copy, never jit_uni_vcvtneps2bf16. The composition computes on the
    // i32 carrier (the carrier rule): its UINT16 result becomes the u16 the
    // bitcast reads at the storage boundary, atStorage.
    if (to == DataType::BFLOAT16 && !openVinoIsaComputes(DataType::BFLOAT16)) {
      const ov::element::Type target = kernelspec::openVinoStorageElements()(to);
      if (from == DataType::FLOAT32 && x.get_element_type() == ov::element::f32) {
        return holdStorage(std::make_shared<StorageConvertOp>(x, target, 0)->output(0));
      }
      const Value bits = atStorage(kernelspec::composeFloatToBfloat16Bits(*this, x), DataType::UINT16);
      return holdStorage(std::make_shared<StorageBitcastOp>(bits, target)->output(0));
    }
    // An integer into an integer, both of 8/16/32 bits: the carrier's value of the target type's
    // two's-complement wrap (sign- or zero-extension of a narrower source is already the carrier's
    // own form, a narrower target keeps its low bits).
    if (carriedInteger(from) && carriedInteger(to)) {
      OpenVinoCarrierConversionLane carrier;
      return carrier.wrapToType(onCarrier(x, from), to);
    }
    // FLOAT32 -> an integer of 32 bits or fewer: one float conversion for every
    // such target, the plugin's signed f32 -> i32 convert, which is the
    // conversion it has (it computes 8/16/32-bit integers on an i32 carrier and
    // holds u32 as i32 bits). That convert is exact for an integral-range value
    // below 2^31 in magnitude, which the saturating rule's clamp leaves for
    // every target but UINT32. A UINT32 value in [2^31, 2^32) is outside it
    // (measured: each came out as 0x80000000); such a value less 2^32 is exact
    // in FLOAT32 (it lies in [-2^31, 0), where the spacing is no coarser) and
    // its signed convert is the same 32 bits the unsigned value has, so the
    // upper half converts as that difference. The i32 result is the target's
    // own value on the carrier, and reaches the target's element type at the
    // storage boundary (atStorage).
    const kernelspec::ElementTypeInfo& target = kernelspec::elementTypeInfo(to);
    if (target.isInteger() && !target.isBool() && target.valueBits <= 32 && x.get_element_type() == ov::element::f32) {
      Value source = x;
      if (to == DataType::UINT32) {
        const Value half = scalarConstant<double>(ov::element::f32, 2147483648.0);
        const Value span = scalarConstant<double>(ov::element::f32, 4294967296.0);
        const Value upper = std::make_shared<ov::op::v1::GreaterEqual>(x, half)->output(0);
        const Value moved = std::make_shared<ov::op::v1::Subtract>(x, span)->output(0);
        source = std::make_shared<ov::op::v1::Select>(upper, moved, x)->output(0);
      }
      const Value bits = convertTo(source, ov::element::i32);
      ov::mark_fp_rounding_boundary(bits.get_node_shared_ptr());
      // The i32 is the target's own value (the clamp left it inside the target's range): the
      // carrier's canonical form, which the storage boundary (atStorage) converts to the target.
      return bits;
    }
    // Every Convert this hook builds is a rounding boundary (never one it
    // short-circuited past, which is someone else's node); one into a 16-bit
    // float is also storage (holdStorage below).
    const Value result = convertTo(x, kernelspec::openVinoStorageElements()(to));
    if (result.get_node_shared_ptr() == x.get_node_shared_ptr()) return result;
    ov::mark_fp_rounding_boundary(result.get_node_shared_ptr());
    return holdStorage(result);
  }
  Value bitcast(const Value& x, DataType from, DataType to) {
    // Between integers of 8/16/32 bits a reinterpretation changes only the canonical form on the
    // carrier (UINT32 <-> INT32 is the same i32 bits).
    if (carriedInteger(from) && carriedInteger(to)) {
      OpenVinoCarrierConversionLane carrier;
      return carrier.wrapToType(onCarrier(x, from), to);
    }
    // A 32-bit integer is the i32 carrier, so a reinterpretation into UINT32 is the i32
    // StorageBitcastOp itself: the plugin holds u32 as i32 bits and re-types every u32 node
    // beside it, but cannot re-type StorageBitcastOp's own declared output.
    const ov::element::Type target = carriedInteger(to) && kernelspec::elementTypeInfo(to).valueBits == 32
                                         ? ov::element::i32
                                         : kernelspec::openVinoStorageElements()(to);
    if (x.get_element_type() == target) return x;
    // A carried integer narrower than 32 bits is held on the i32 carrier (bitsConstant,
    // onCarrier), and a bitcast reinterprets its STORAGE bits: the carrier becomes the source
    // type's own u8/i8/u16/i16 at the storage boundary (atStorage) first, so the
    // StorageBitcastOp sees equal widths. composePinCanonicalNan's UINT16 -> HALF / BFLOAT16
    // canonical-NaN bits otherwise reached it as i32 -> f16/bf16 and failed its width check:
    // "StorageBitcast requires equal source and destination widths: source=i32 sourceBits=32
    // target=f16 targetBits=16" on every F16/BF16 NARROW and storage_round row.
    const Value source =
        carriedInteger(from) && kernelspec::elementTypeInfo(from).valueBits < 32 ? atStorage(x, from) : x;
    return holdStorage(std::make_shared<StorageBitcastOp>(source, target)->output(0));
  }
  // A value this adapter holds in a 16-bit float is the NARROW boundary's
  // storage value (composeNarrowFloat's rounded Convert and the canonical-NaN
  // bits composePinCanonicalNan's Select joins): the compiled model's
  // inference_precision(f32) ConvertPrecision pass must not re-type either
  // to f32. Its output re-typing path checks only ov::StorageExact
  // (patch_openvino.cmake), not FpRoundingBoundary, so marking just the
  // Convert left the canonical-NaN constant f32 against the protected f16
  // Convert: "Select ... Argument 1 and 2 element types must match" in
  // compile_model (KernelPrimitiveConformanceTest, HALF narrow islands). Both
  // operands are marked, BFLOAT16 by the same rule. The Select joining them is
  // not: StorageExact skips the whole node in that pass, including the
  // boolean condition's own re-typing, and a skipped Select keeps a u8
  // condition the validator rejects ("Argument 0 must have boolean element
  // type"); with both data operands held it re-infers their 16-bit type.
  // f64/i64/u64 are exactly as storage-sensitive here as f16/bf16: the same
  // patched ConvertPrecision pass (convert_precision.cpp's storage_is_exact
  // guards, patch_openvino.cmake) narrows them to f32/i32 under this
  // backend's pinned inference_precision(f32) (OpenVinoGraphBackend.cpp
  // marks every DOUBLE/INT64/UINT64 island Parameter StorageExact for the
  // same reason). narrowRealDeviceNan's Greater(Abs(x), bound) pairs a
  // Parameter-derived f64 operand (held at Parameter creation) against a
  // freshly built f64 Constant: unheld here, only the Constant was silently
  // downcast to f32, the same operand asymmetry the f16/bf16 case above was
  // written to prevent. markStorageExactIfNarrow (above laneSelect) is the
  // one place this exact five-type rule is spelled out; every caller here
  // goes through it rather than re-deriving the type list.
  static Value holdStorage(const Value& value) {
    markStorageExactIfNarrow(value);
    return value;
  }
  // The CPU plugin runs no Eltwise at an 8-byte element (admitOpenVinoNodePolicy's carriedBits == 64 note). An
  // 8-byte operand reaching this adapter's arithmetic or comparison primitives is refused where the node would be
  // built, never handed to compile_model, so emission builds no 8-byte Eltwise admission did not gate. A DOUBLE
  // comparison is decided on limbs instead (doubleCompareOnLimbs).
  static void refuseEightByteEltwise(const char* primitive, const Value& a, const Value& b) {
    if (!isEightByteStorage(a.get_element_type()) && !isEightByteStorage(b.get_element_type())) return;
    THROW_EXCEPTION((std::string("OpenVinoRealConversionLane: the ") + primitive + " of " +
                     a.get_element_type().get_type_name() + " and " + b.get_element_type().get_type_name() +
                     " would be an 8-byte Eltwise, which the CPU plugin does not run")
                        .c_str());
  }
  Value unary(ExprOp op, const Value& x, DataType type) {
    if (carriedInteger(type)) {
      OpenVinoCarrierConversionLane carrier;
      return carrier.unary(op, onCarrier(x, type), type);
    }
    refuseEightByteEltwise("unary primitive", x, x);
    if (op == ExprOp::NEG) return std::make_shared<ov::op::v0::Negative>(x)->output(0);
    if (op == ExprOp::BIT_NOT) return bitNot(x);
    THROW_EXCEPTION("OpenVinoRealConversionLane: invalid conversion unary primitive");
    return {};
  }
  // An integer of 8/16/32 bits (the carrier rule) takes every operation through carrierBinary: both
  // operands on the carrier first, the carrier lane's exact composition of the op, the result left
  // on the carrier. The switch below is the floating set; an 8-byte operand is refused
  // (refuseEightByteEltwise).
  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) {
    if (carriedInteger(type)) {
      OpenVinoCarrierConversionLane carrier;
      return carrierBinary(type, a, b, [&](const Value& x, const Value& y) { return carrier.binary(op, x, y, type); });
    }
    refuseEightByteEltwise("binary primitive", a, b);
    switch (op) {
      case ExprOp::ADD: return std::make_shared<ov::op::v1::Add>(a, b)->output(0);
      case ExprOp::SUB: return std::make_shared<ov::op::v1::Subtract>(a, b)->output(0);
      case ExprOp::MUL: return std::make_shared<ov::op::v1::Multiply>(a, b)->output(0);
      case ExprOp::BIT_AND: return bitAnd(a, b);
      case ExprOp::BIT_OR: return bitOr(a, b);
      case ExprOp::BIT_XOR: return bitXor(a, b);
      case ExprOp::SHL: return shiftLeft(a, b);
      case ExprOp::SHR: return shiftRightAs(a, b, type);
      default: break;
    }
    THROW_EXCEPTION("OpenVinoRealConversionLane: invalid conversion binary primitive");
    return {};
  }
  Value compare(ExprOp op, const Value& a, const Value& b, DataType type) {
    if (carriedInteger(type)) {
      OpenVinoCarrierConversionLane carrier;
      return carrierBinary(type, a, b, [&](const Value& x, const Value& y) { return carrier.compare(op, x, y, type); });
    }
    if (type == DataType::DOUBLE) return doubleCompareOnLimbs(op, a, b);
    refuseEightByteEltwise("comparison", a, b);
    switch (op) {
      case ExprOp::CMP_EQ: return std::make_shared<ov::op::v1::Equal>(a, b)->output(0);
      case ExprOp::CMP_NE: return std::make_shared<ov::op::v1::NotEqual>(a, b)->output(0);
      case ExprOp::CMP_LT: return std::make_shared<ov::op::v1::Less>(a, b)->output(0);
      case ExprOp::CMP_LE: return std::make_shared<ov::op::v1::LessEqual>(a, b)->output(0);
      case ExprOp::CMP_GT: return std::make_shared<ov::op::v1::Greater>(a, b)->output(0);
      case ExprOp::CMP_GE: return std::make_shared<ov::op::v1::GreaterEqual>(a, b)->output(0);
      default: break;
    }
    THROW_EXCEPTION("OpenVinoRealConversionLane: compare op not needed by any composition this lane uses");
    return {};
  }
  Value select(const Value& p, const Value& a, const Value& b, DataType type) {
    if (carriedInteger(type)) return carrierSelect(type, p, a, b);
    return laneSelect(p, a, b);
  }
  Value logical(ExprOp op, const Value& a, const Value& b) {
    if (op == ExprOp::AND) return std::make_shared<ov::op::v1::LogicalAnd>(a, b)->output(0);
    if (op == ExprOp::OR) return std::make_shared<ov::op::v1::LogicalOr>(a, b)->output(0);
    THROW_EXCEPTION("OpenVinoRealConversionLane: invalid conversion logical primitive");
    return {};
  }
};

// Pre-rounds an intermediate value to what it would hold in storage and back
// (layer_norm's "rounding to storage at each step" contract) without ending
// the body; the identity under INTEGRAL compute or when storage already is
// the compute type.
OvValue kexprStorageRound(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& x = operand(args.a);
  if (lane.integral) return x;
  // An integer / BOOL T intermediate under real compute (a random program over
  // an integer or BOOL output): the shared composeStorageRound's saturating
  // conversion into T and back, the reference lane's round trip -- never a
  // raw Convert, which wraps an out-of-range value instead of saturating it.
  if (!lane.storage.is_real()) {
    OpenVinoRealConversionLane adapter;
    return kernelspec::composeStorageRound(adapter, x, storageOf(lane.compute), storageOf(lane.storage));
  }
  if (lane.storage == lane.compute) {
    ov::mark_fp_rounding_boundary(x.get_node_shared_ptr());
    return x;
  }
  const OvValue narrowed = narrowRealDeviceNan(x, lane.storage);
  const OvValue widened = std::make_shared<ov::op::v0::Convert>(narrowed, lane.compute)->output(0);
  // Both sides are part of the shared STORAGE_ROUND primitive. In particular,
  // propagating a precision hint must not erase the lossy conversion.
  ov::mark_fp_rounding_boundary(narrowed.get_node_shared_ptr());
  ov::mark_fp_rounding_boundary(widened.get_node_shared_ptr());
  return widened;
}

// A carried signed value is sign-extended, so AND / OR / XOR / NOT keep it
// in its type; a carried unsigned one's NOT sets the carrier's spare high
// bits, which wrap away.
OvValue kexprBitwise(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& a = operand(args.a);
  switch (args.node.op) {
    case ExprOp::BIT_AND: return bitAnd(a, operand(args.b));
    case ExprOp::BIT_OR: return bitOr(a, operand(args.b));
    case ExprOp::BIT_XOR: return bitXor(a, operand(args.b));
    case ExprOp::BIT_NOT: return lane.carriedSigned ? bitNot(a) : wrapCarrier(lane, bitNot(a));
    default: break;
  }
  THROW_EXCEPTION("KernelExpr op is not an OpenVINO bitwise op");
  return {};
}

int integerBits(const ov::element::Type& t) {
  if (t == ov::element::i8 || t == ov::element::u8) return 8;
  if (t == ov::element::i16 || t == ov::element::u16) return 16;
  if (t == ov::element::i32 || t == ov::element::u32) return 32;
  if (t == ov::element::i64 || t == ov::element::u64) return 64;
  THROW_EXCEPTION("OpenVinoKernelExprLane: not an integer compute type");
  return 0;
}

bool isSignedInt(const ov::element::Type& t) {
  return t == ov::element::i8 || t == ov::element::i16 || t == ov::element::i32 || t == ov::element::i64;
}

// KernelSpec's left shift by n >= bits(T) is 0 and its right shift the sign
// fill for a signed T, 0 for an unsigned one; the count is unsigned at T's
// width (ops.h sdShiftLeft / sdShiftRight), so a negative count is such a
// count too. composeIntegerShift (ConversionCompositions.h) over
// OpenVinoCarrierConversionLane is exactly this rule: it reads the count as
// unsigned at `type`'s own width via the adapter's bitcast
// (composeIntegerWrap masking to the low bits(type) bits, discarding
// whatever the carrier's full i32 pattern looked like beyond them), then
// clamps/shifts/selects over that adapter's carrier-aware binary/compare/
// select.
//
// Hand-traced (bits=8 throughout):
//   INT8 SHR by 9, a=-5: bitcast(9,I8,U8) via wrapToType = 9 (already < 256);
//     inRange = 9<8 = false; clamped = constant(7,I8) = 7;
//     shifted = binary(SHR,-5,7,I8) = arithmetic-shift(-5,7) = -1, wrapped
//     (identity, already in range) = -1; signed SHR shortcut returns -1
//     directly. Native: count>=8, a<0 -> sign fill -1. Match.
//   INT8 SHR by -1, a=-5: bitcast(-1,I8,U8) = wrapToType(-1,U8) =
//     BIT_AND(0xFFFFFFFF, 0xFF) = 255; inRange = 255<8 = false; same as
//     above -> -1. Native: count read unsigned = 255 >= 8 -> sign fill -1.
//     Match (confirms bitcast reads the count at T's own width, not the
//     carrier's raw -1-as-4294967295 pattern).
//   UINT8 SHL by 8, a=200: count=n=8 (unsigned, no bitcast); inRange =
//     8<8 = false; clamped = constant(7,U8) = 7; shifted =
//     wrapToType(SHL(200,7)=25600, U8) = 25600 & 0xFF = 0; outer select
//     (inRange=false) returns constant(0,U8) = 0 regardless. Native:
//     count>=8 -> 0. Match.
OvValue kexprShift(OpenVinoExprLane& lane, const OvExprArgs& args) {
  if (lane.carriedBits == 0) THROW_EXCEPTION("OpenVinoKernelExprLane: a shift outside the INTEGRAL carrier");
  const OvValue& a = operand(args.a);
  const OvValue& n = operand(args.b);
  OpenVinoCarrierConversionLane adapter;
  return kernelspec::composeIntegerShift(adapter, a, n,
                                         kernelspec::integerDataType(lane.carriedBits, lane.carriedSigned),
                                         args.node.op == ExprOp::SHL);
}

// a / b as one IEEE (or truncating integer) quotient. The CPU plugin's
// ConvertDivide otherwise rewrites a floating Divide as a * b^-1 (two
// roundings, and a different result outside exact-reciprocal operand
// ranges -- this was the root of OPENVINO/ada_grad_updater's 1-2 ulp drift
// at iteration 2: lr*g/(sqrt(acc)+eps) lowers to exactly this Divide shape).
// ov::disable_divide_conversion is ConvertDivide's own, real opt-out
// (transformations/rt_info/nonconvertible_divide.hpp; declared for us in
// the patched openvino/core/no_contraction.hpp -- see patch_openvino.cmake
// -- since that header itself is transformations-component-private and
// never installed, but the symbol it declares already has a real, linked
// definition upstream). A previous version of this function tried to set
// the same opt-out by hand via a raw rt_info string key
// ("nonconvertable_divide_0"), which never matched the key
// NonconvertibleDivide::get_type_info_static() actually uses and held a
// bare bool where a NonconvertibleDivide instance belongs -- inert on both
// counts, so ConvertDivide ran unopposed. A constant dividend is presented
// through leftOperand.
OvValue exactDivide(const OvValue& a, const OvValue& b) {
  // Reached directly (no carrier adapter) for HALF/BFLOAT16/DOUBLE compute
  // and for a native INT64/UINT64 DIV (OpenVinoQuotientConversionLane::binary
  // falls through here whenever valueBits != 32) -- the same StorageExact
  // join hazard laneSelect/laneArith guard against applies to this Divide's
  // two data operands too. leftOperand(a, b) marks `b` itself when it takes
  // its integral branch; marking `a`/`b` here as well covers the plain
  // (`!heldAsConstant(a) || heldAsConstant(b)`) leftOperand return of `a`.
  markStorageExactIfNarrow(a);
  markStorageExactIfNarrow(b);
  const auto divide = std::make_shared<ov::op::v1::Divide>(leftOperand(a, b), b, false);
  ov::disable_divide_conversion(divide);
  return divide->output(0);
}

// Adds DIV to OpenVinoCarrierConversionLane's own primitives for
// composeIntegerQuotient below -- the only one of the four
// composeInteger*/composeSaturating* compositions this lane uses that needs
// it. DIV is never needed by composeIntegerWrap/Shift/Abs, and exactDivide
// is defined above (it needs leftOperand, itself defined between the
// carrier adapter and here), so this one extra primitive is layered on by
// delegation instead of growing the shared adapter or reordering the file.
// The plugin's i32 Divide is an f32 quotient truncated: exact for every
// 8/16-bit value (below 2^16), and for a 32-bit one only within 2^24
// (quotientsThrough(FLOAT32)). `inCarrier` is the walk's proof that this DIV's
// operands lie there (ExprStatementArgs::quotientInCarrier); an unproven
// 32-bit DIV is composeIntegerLongQuotient over the carrier's exact wrapping
// primitives instead, exact over the whole type.
struct OpenVinoQuotientConversionLane {
  using Value = OvValue;
  OpenVinoCarrierConversionLane carrier;
  bool inCarrier = false;
  Value constant(double value, DataType type) { return carrier.constant(value, type); }
  Value binary(ExprOp op, const Value& a, const Value& b, DataType type) {
    if (op != ExprOp::DIV) return carrier.binary(op, a, b, type);
    if (!inCarrier && kernelspec::elementTypeInfo(type).valueBits == 32)
      return kernelspec::composeIntegerLongQuotient(carrier, a, b, type);
    return exactDivide(a, b);
  }
  Value compare(ExprOp op, const Value& a, const Value& b, DataType type) { return carrier.compare(op, a, b, type); }
  Value select(const Value& p, const Value& a, const Value& b, DataType type) {
    return carrier.select(p, a, b, type);
  }
  Value logical(ExprOp op, const Value& a, const Value& b) { return carrier.logical(op, a, b); }
};

// INTEGRAL DIV is C's truncating quotient; OpenVINO's Divide with
// pythondiv = false is exactly that (pythondiv = true, the default, is
// Python's floor division instead) for a carried value: the plugin's i32
// Divide is an f32 quotient truncated, exact while both operands are within
// 2^24 -- every 8/16-bit value, and a 32-bit one the walk proves there (a
// position program's bounded index arithmetic); any other 32-bit quotient
// composes exactly instead (OpenVinoQuotientConversionLane above).
// A 0 divisor, and for a signed type a -1 divisor, is replaced by 1 so the
// division itself is always safe; those points select 0 and the wrapping
// 0 - a. The INTEGRAL body below is composeIntegerQuotient
// (ConversionCompositions.h) over the adapter above.
OvValue kexprDivide(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& a = operand(args.a);
  const OvValue& b = operand(args.b);
  if (!lane.integral) return exactDivide(a, b);
  if (lane.carriedBits == 0) THROW_EXCEPTION("OpenVinoKernelExprLane: a BOOL DIV reached emission");
  OpenVinoQuotientConversionLane adapter;
  adapter.inCarrier = args.quotientInCarrier;
  // A position DIV runs in its statement's INT32 carrier scope (emitOpenVinoNodePolicy: positions rest on the i32
  // carrier), so its quotient is the signed INT32 one below and no INT64 operand reaches here. An 8-byte operand is an
  // INT64 storage value, whose quotient this lane does not compute: refused rather than cut to its low word.
  if (a.get_element_type() == ov::element::i64 || b.get_element_type() == ov::element::i64)
    THROW_EXCEPTION("OpenVinoKernelExprLane: an INT64 operand reached an INTEGRAL DIV on the i32 carrier");
  return kernelspec::composeIntegerQuotient(adapter, a, b,
                                            kernelspec::integerDataType(lane.carriedBits, lane.carriedSigned));
}

// kexprDivide's own refusal, stated at admission: BOOL has no quotient.
kernelspec::RouteVerdict admitOpenVinoDivide(const OpenVinoExprLane& lane, const ExprNode&) {
  if (lane.integral && lane.carriedBits == 0) return "OpenVINO computes no BOOL quotient";
  return kernelspec::RouteVerdict();
}

// The storage dtype an OpenVINO element type holds; UNKNOWN for a type no
// framework dtype is (f8, nf4, string, ...). dataTypeOf (ADR-0154) derives
// this from the one vendor-wide kernelspec::openVinoStorageElements() table
// (kernelspec/OpenVinoElements.h) -- the same table resultDtype/integerType
// below and OpenVinoGraphBackend.cpp's mapDataType use -- instead of a
// second hand-written if-chain copy of the thirteen-entry correspondence.
DataType storageOf(const ov::element::Type& type) {
  return kernelspec::openVinoStorageElements().dataTypeOf(type);
}

std::vector<LongType> longShape(const ov::Shape& shape) { return std::vector<LongType>(shape.begin(), shape.end()); }

// kernelspec::TensorizedCarriedRegion<OpenVinoExprLane> provider primitives (declared above). The runtime
// coordinate domain is plain i64 -- ov::op::v8::Gather's own flat-index operand type -- never `positionType`
// (the INTEGRAL i32 carrier).
void OpenVinoExprLane::tensorizedCheckValue(const Value& value, const std::vector<LongType>& shape, DataType type) const {
  if (!value.get_partial_shape().is_static() || longShape(value.get_shape()) != shape || storageOf(value.get_element_type()) != type)
    THROW_EXCEPTION("OpenVinoKernelExprLane: tensorized carried value differs from its shape/type contract");
}
void OpenVinoExprLane::tensorizedCheckIndex(const Value& index, const std::vector<LongType>& shape) const {
  if (!index.get_partial_shape().is_static() || longShape(index.get_shape()) != shape || index.get_element_type() != ov::element::i64)
    THROW_EXCEPTION("OpenVinoKernelExprLane: tensorized index differs from its shape/type contract");
}
std::vector<LongType> OpenVinoExprLane::tensorizedIndexShape(const Value& index) const {
  if (!index.get_partial_shape().is_static())
    THROW_EXCEPTION("OpenVinoKernelExprLane: a tensorized index needs a static shape");
  return longShape(index.get_shape());
}
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedIndexConstant(const std::vector<LongType>& shape, LongType value) const {
  const OvValue scalar = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{value})->output(0);
  return tensorizedIndexBroadcast(scalar, shape);
}
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedIndexBroadcast(const Value& scalar, const std::vector<LongType>& shape) const {
  if (shape.empty()) return scalar;
  for (LongType d : shape) {
    if (d == 0) {
      const ov::Shape ovShape(shape.begin(), shape.end());
      return ov::op::v0::Constant::create(scalar.get_element_type(), ovShape, std::vector<int64_t>{})->output(0);
    }
  }
  // OpenVINO's CPU plugin Broadcast node maps its data port through oneDNN
  // (tile_broadcast_utils.cpp), which rejects i64 ("CPU plugin does not support
  // i64 for use with oneDNN"). Index-domain coordinates are bounded by
  // kOpenVinoIndexDomainLimit (INT32_MAX), so broadcast in i32 and widen back
  // to the unheld i64 index domain.
  const OvValue narrowed = scalar.get_element_type() == ov::element::i32
                               ? scalar
                               : std::make_shared<ov::op::v0::Convert>(scalar, ov::element::i32)->output(0);
  const auto shapeConst = ov::op::v0::Constant::create(ov::element::i32, {shape.size()},
                                                       std::vector<int32_t>(shape.begin(), shape.end()));
  const OvValue broadcast = std::make_shared<ov::op::v3::Broadcast>(narrowed, shapeConst->output(0))->output(0);
  return scalar.get_element_type() == ov::element::i32
             ? broadcast
             : std::make_shared<ov::op::v0::Convert>(broadcast, ov::element::i64)->output(0);
}
namespace {
bool needsIndexDomainJoin(const OvValue& value) {
  if (value.get_element_type() != ov::element::i64) return true;
  const auto node = value.get_node_shared_ptr();
  if (!node) return false;
  if (ov::is_type<ov::op::v0::Constant>(node))
    return node->get_rt_info().count(ov::StorageExact::get_type_info_static()) != 0;
  if (ov::is_type<ov::op::v0::Convert>(node) &&
      node->get_rt_info().count(ov::StorageExact::get_type_info_static()) == 0 &&
      node->input_value(0).get_element_type() == ov::element::i32) {
    return false;
  }
  return true;
}
}  // namespace

OpenVinoExprLane::Value OpenVinoExprLane::tensorizedIndexAdd(const Value& left, const Value& right) const {
  const OvValue lhs = needsIndexDomainJoin(left) ? indexDomainCoordinate(left) : left;
  const OvValue rhs = needsIndexDomainJoin(right) ? indexDomainCoordinate(right) : right;
  return std::make_shared<ov::op::v1::Add>(lhs, rhs)->output(0);
}
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedIndexScale(const Value& value, LongType scale) const {
  const OvValue v = needsIndexDomainJoin(value) ? indexDomainCoordinate(value) : value;
  const auto scaleConst = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{scale});
  return std::make_shared<ov::op::v1::Multiply>(v, scaleConst->output(0))->output(0);
}
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedEmptyValue(const std::vector<LongType>& shape, DataType type) const {
  ov::element::Type elementType;
  if (!kernelspec::openVinoStorageElements().find(type, elementType))
    THROW_EXCEPTION("OpenVinoKernelExprLane: tensorized empty value has no OpenVINO element type");
  const ov::Shape ovShape(shape.begin(), shape.end());
  return ov::op::v0::Constant::create(elementType, ovShape, std::vector<int64_t>{})->output(0);
}
// The same Reshape{-1}+Gather(axis=0) idiom this lane's INPUT_GATHER always used, including the f64 ->
// i64 StorageBitcastOp detour ov::op::v8::Gather needs for a DOUBLE operand. `offsets` already carries
// `iterationShape` (built entirely from tensorizedIndexConstant/Add/Scale above), and OpenVINO's Gather
// over 1-D data at axis 0 already returns a result shaped like the indices -- no explicit reshape on
// either side.
// The tensorized index domain's capability on the CPU plugin. Its Gather reads the flat offsets as int32 only
// (intel_cpu nodes/gather.cpp:220-238: every supported primitive descriptor binds GATHER_INDICES to i32;
// execReference, :932, reads them as `const int32_t*`). ScatterUpdate binds its indices through oneDNN, which has
// no i64 type (scatter_update.cpp). ConvertPrecision narrows every unheld index value to i32. A flat offset into an
// operand of more than INT32_MAX elements therefore has no representation here. Such an operand is declined at
// admission (openVinoIndexDomainRejection) or refused before any node is built (requireOpenVinoIndexDomain, at
// emission, which runs when the island is built for the dispatch's shapes, never at execution). It is never
// truncated.
constexpr LongType kOpenVinoIndexDomainLimit = std::numeric_limits<int32_t>::max();

std::string openVinoIndexDomainReason(const std::string& elements) {
  return "OpenVINO's CPU plugin addresses a tensorized gather/scatter through int32 flat offsets (intel_cpu "
         "nodes/gather.cpp:220-238 binds GATHER_INDICES to i32 and :932 reads them as int32; ScatterUpdate's indices "
         "have no i64 oneDNN type): an operand of " +
         elements + " elements exceeds INT32_MAX (" + std::to_string(kOpenVinoIndexDomainLimit) + ")";
}

void requireOpenVinoIndexDomain(LongType elements) {
  if (elements > kOpenVinoIndexDomainLimit) THROW_EXCEPTION(openVinoIndexDomainReason(std::to_string(elements)).c_str());
}

OpenVinoExprLane::Value OpenVinoExprLane::tensorizedGather(const Value& source,
                                                            const std::vector<LongType>& /*sourceShape*/,
                                                            DataType type, const Value& offsets,
                                                            const std::vector<LongType>& /*iterationShape*/,
                                                            LongType sourceElements,
                                                            LongType /*iterationElements*/) const {
  requireOpenVinoIndexDomain(sourceElements);
  const bool wideReal = type == DataType::DOUBLE;
  const OvValue stored =
      wideReal ? std::make_shared<StorageBitcastOp>(source, ov::element::i64)->output(0) : source;
  // The bitcast is an extension node whose i64 output feeds the Reshape, not a
  // Result: unmarked, the plugin narrows it to i32 there
  // (InsertConvertAfterExtension, StorageSelectOp's note above), the Gather
  // follows its data to i32, and the bitcast back to f64 fails its width check
  // in compile_model. Measured on kv_cache_update at DOUBLE:
  // "StorageBitcast requires equal source and destination widths: source=i32
  // sourceBits=32 target=f64 targetBits=64".
  if (wideReal) markStorageExactIfNarrow(stored);
  const OvValue flatConst = i32VectorConstant(std::vector<int32_t>{-1});
  const OvValue flat = std::make_shared<ov::op::v1::Reshape>(stored, flatConst, false)->output(0);
  const OvValue offsetsI32 =
      offsets.get_element_type() == ov::element::i32 ? offsets : convertTo(offsets, ov::element::i32);
  const OvValue gathered = std::make_shared<ov::op::v8::Gather>(flat, offsetsI32, i32Constant(0))->output(0);
  return wideReal ? std::make_shared<StorageBitcastOp>(gathered, ov::element::f64)->output(0) : gathered;
}

// One INT64 coordinate tensor over `iterationShape`: each element's position along `axis`. The positions
// are a line constant placed on that axis through a Reshape kept out of constant folding (tokenIota's
// idiom: the offset sums built over a coordinate never fold into one whole-space constant) and
// broadcast to the whole iteration domain, the shape tensorizedCheckIndex requires of a coordinate.
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedCoordinate(const std::vector<LongType>& iterationShape,
                                                               size_t axis) const {
  if (axis >= iterationShape.size())
    THROW_EXCEPTION("OpenVinoKernelExprLane: tensorized coordinate axis is outside the iteration shape");
  for (LongType d : iterationShape) {
    if (d == 0) {
      const ov::Shape ovShape(iterationShape.begin(), iterationShape.end());
      return ov::op::v0::Constant::create(ov::element::i64, ovShape, std::vector<int64_t>{})->output(0);
    }
  }
  const size_t extent = static_cast<size_t>(iterationShape[axis]);
  std::vector<int64_t> positions(extent);
  for (size_t position = 0; position < extent; ++position) positions[position] = static_cast<int64_t>(position);
  const auto line = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{extent}, positions);
  std::vector<int64_t> alongAxis(iterationShape.size(), 1);
  alongAxis[axis] = static_cast<int64_t>(extent);
  const auto alongAxisConst = ov::op::v0::Constant::create(ov::element::i64, {alongAxis.size()}, alongAxis);
  const auto placed = std::make_shared<ov::op::v1::Reshape>(line->output(0), alongAxisConst->output(0), false);
  ov::pass::disable_constant_folding(placed);
  const std::vector<int64_t> dims(iterationShape.begin(), iterationShape.end());
  const auto dimsConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
  const auto spread = std::make_shared<ov::op::v3::Broadcast>(placed->output(0), dimsConst->output(0));
  ov::pass::disable_constant_folding(spread);
  return spread->output(0);
}

// The functional scatter TensorizedCarriedRegion::scatterUnique asks for: `source` and `updates` flattened
// to one axis, `updates[i]` written to flat position `offsets[i]` by ov::op::v3::ScatterUpdate (axis 0:
// over 1-D data each index selects one element), and the result reshaped back to `sourceShape`. The
// callers prove the offsets unique and in range, so no write order is defined and none is needed.
// ScatterUpdate copies elements as bytes, but the CPU plugin has no f64 path for it, so a DOUBLE operand
// moves as its i64 bits exactly as tensorizedGather's does. The Reshape back to `sourceShape` comes
// before the bitcast to f64 so the producer the bitcast marks StorageExact is that Reshape: a marked
// ScatterUpdate would reach the plugin with the i64 offsets the pass narrows to i32 on every other
// node, and the node asks oneDNN for the offsets' element type (scatter_update.cpp), which has none at i64.
// The data and the updates are held together (holdStorageOperand), the rule every join of two storage
// operands follows (markStorageExactIfNarrow): ScatterUpdate requires one element type on both, and the
// pass re-types only the unheld one. Measured on sru at HALF and BFLOAT16: the updates are the row's
// narrowed storage values, a held conversion, and the data is the carried output buffer, an unheld Loop
// body Parameter the pass re-typed to f32 ("Element types for input data and updates do not match (data
// element type: f32, updates element type: f16)"). tokenLoop carries a body Parameter's hold out to the
// value the Loop starts it from.
OpenVinoExprLane::Value OpenVinoExprLane::tensorizedScatterUnique(
    const Value& source, const std::vector<LongType>& sourceShape, DataType type, const Value& offsets,
    const std::vector<LongType>& /*iterationShape*/, const Value& updates, LongType sourceElements,
    LongType /*iterationElements*/) const {
  requireOpenVinoIndexDomain(sourceElements);
  holdStorageOperand(source);
  holdStorageOperand(updates);
  const bool wideReal = type == DataType::DOUBLE;
  const OvValue flatConst = i32VectorConstant(std::vector<int32_t>{-1});
  const auto flattened = [&](const Value& value) -> OvValue {
    const OvValue stored = wideReal ? std::make_shared<StorageBitcastOp>(value, ov::element::i64)->output(0) : value;
    if (wideReal) markStorageExactIfNarrow(stored);
    return std::make_shared<ov::op::v1::Reshape>(stored, flatConst, false)->output(0);
  };
  const OvValue offsetsI32 =
      offsets.get_element_type() == ov::element::i32 ? offsets : convertTo(offsets, ov::element::i32);
  const OvValue flatOffsets = std::make_shared<ov::op::v1::Reshape>(offsetsI32, flatConst, false)->output(0);
  const OvValue scattered =
      std::make_shared<ov::op::v3::ScatterUpdate>(flattened(source), flatOffsets, flattened(updates), i32Constant(0))
          ->output(0);
  const OvValue shaped = std::make_shared<ov::op::v1::Reshape>(scattered, i32VectorConstant(sourceShape), false)->output(0);
  return wideReal ? std::make_shared<StorageBitcastOp>(shaped, ov::element::f64)->output(0) : shaped;
}

// HasNativeScanRegion opt-in (ScanStageHooks.h's scan_stage::native): CumSum
// has no product or affine mode, only a plain running sum, so every monoid
// scan_stage::native::admit can ever hand this ADD-only lane is declined
// except ADD itself -- cumprod and cumsum_bp/cumprod_bp (AFFINE/derivative,
// already filtered to a different ScanStageHooks.h phase before this is
// even called) stay correctly declined.
std::string OpenVinoExprLane::admitNativeScan(kernelspec::ScanMonoid monoid, bool /*exclusive*/,
                                               bool /*reverse*/) const {
  if (monoid != kernelspec::ScanMonoid::ADD)
    return "OpenVINO's native whole-tensor scan (ov::op::v0::CumSum) has no product or affine mode";
  return "";
}
// `axis`/`exclusive`/`reverse` map onto CumSum's own constructor arguments
// directly -- the whole reason this lane supplies ScanStageHooks.h's
// native-scan opt-in instead of the composed Hillis-Steele fold is that
// OpenVINO already has one vendor primitive with this exact contract.
OpenVinoExprLane::Value OpenVinoExprLane::emitNativeScan(const Value& x, size_t axis, kernelspec::ScanMonoid /*monoid*/,
                                                          bool exclusive, bool reverse) const {
  const auto axisConst =
      ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{static_cast<int64_t>(axis)});
  return std::make_shared<ov::op::v0::CumSum>(x, axisConst->output(0), exclusive, reverse)->output(0);
}

// ─── Snippets register-pressure fusion boundaries ──────────────────────────
// OpenVINO's x64 CPU-plugin Snippets JIT hard-asserts when one fused kernel
// body (one Subgraph, one LinearIR) needs more simultaneously-live vector
// values than its physical register pool --
// OPENVINO_ASSERT(active.size() != reg_pool.size(), "Can't allocate
// registers for a snippet: not enough registers"), vendored openvino-2026.0.0
// tree's src/common/snippets/src/lowered/pass/assign_registers.cpp:190. That
// allocator is a non-spilling linear scan over (start, stop) op-index
// LiveInterval ranges (its own doc comment, same file, lines 142-144) --
// real simultaneous-liveness pressure, not total op count -- and the assert
// itself carries no spare margin. The pool itself
// (CPUTargetMachine::get_vec_reg_pool(),
// src/plugins/intel_cpu/src/emitters/snippets/x64/cpu_generator.cpp:427-446)
// hands back the full per-ISA n_vregs count -- 16 for SSE4.1/AVX2, 32 for
// AVX512 -- with nothing subtracted before populating it, so neither side of
// the contract reserves headroom; openVinoVecRegPoolSize() below mirrors
// that zero-reserve count directly.
//
// ov::snippets::pass::SetSnippetsNodeType(node, SkippedByPlugin) -- which
// src/common/snippets/src/pass/collapse_subgraph.cpp:287 respects as a
// tokenization boundary -- excludes `node` from whatever Subgraph the
// tokenizer would otherwise fuse it into, splitting the surrounding nodes
// into separate, independently-register-allocated Subgraphs instead. The
// math on both sides of the split still compiles and runs through OpenVINO,
// bit-exact; only the fusion boundary moves. That function lives in
// snippets/pass/tokenization.hpp, a Snippets-internal header
// Dependencies.cmake's openvino_interface target never exposes (its SYSTEM
// INTERFACE include dirs are OPENVINO_INSTALL_DIR's runtime/include and
// include only; Snippets/intel_cpu-plugin headers are implementation-private
// and never installed). ov::mark_snippets_fusion_boundary (declared in the
// installed, already-patched no_contraction.hpp included above; defined by
// patch_openvino.cmake directly inside tokenization.cpp, where
// SetSnippetsNodeType is reachable) is the reachable wrapper this lane calls
// instead -- the same declare-here/define-there split no_contraction.hpp's
// own mark_fp_rounding_boundary/disable_fp_contract already use a few lines
// below.

// The real ISA-detected physical vector-register pool Snippets' x64
// allocator targets (cpu_generator.cpp's own get_vec_reg_pool/get_lanes
// switches on dnnl::impl::cpu::x64::{avx2, sse41, avx512_core} via
// cpu_isa_traits_t<ISA>::n_vregs; this mirrors it through the public dnnl.h
// C API instead of that internal C++ namespace, the same reachability
// trade this module's own cpuHasNativeFp16() already made successfully in
// OpenVinoGraphBackend.cpp). Falls back to this JIT's smallest physical
// pool (SSE4.1/AVX2) when the real ISA cannot be queried: correctness --
// never crossing the pool -- matters more than fusing a few extra nodes
// when the probe is unavailable.
size_t openVinoVecRegPoolSize() {
#if HAVE_ONEDNN
  const dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
  return (isa >= dnnl_cpu_isa_avx512_core) ? size_t{32} : size_t{16};
#else
  return 16;
#endif
}

// What markOpenVinoRegisterPressureCuts found for one slot. A slot that fits
// the pool has no partition and 0 cuts. An overflowing slot is fenced, and its
// remaining nodes are split, in producer-first order, into consecutive fusion
// groups that each fit the pool; a node that overflows the pool alone is kept
// out of every Subgraph (`excluded`).
struct OpenVinoRegisterSweep {
  int cuts = 0;          // fusion-group boundaries plus the fenced and excluded nodes: 0 exactly when the slot fit
  size_t uncutPeak = 0;  // vector registers live at once before any cut
  size_t peak = 0;       // after the cuts: the largest group's
  size_t pinned = 0;     // after the cuts: values moved before a group's loop and live through it, at most
  std::vector<std::vector<const ov::Node*>> partition;  // the fusion groups, producers first
  std::vector<const ov::Node*> excluded;                // nodes that alone overflow the pool
};

// The Snippets register demand of one slot, simulated the way the OpenVINO
// CPU plugin lowers it (the vendored openvino-2026.0.0 tree; the paths below
// are under its src/), and the cuts that bring it within `pool`. The
// allocator (above) never spills, so a body whose live values outnumber the
// pool is refused. The plugin does not allocate one register per slot node:
// lowering adds a Scalar per consuming node, a Load per consumer port,
// BroadcastMoves and the precision converts; ExtractLoopInvariants moves values
// before the loop that are then live through all of it; folding, the Select
// collapse and the shared-op merge remove nodes. scalar/Atan2 (y=[] against
// x=[4,64]) has fewer than 16 slot nodes, yet the plugin's count is 22
// registers.
//
// 1. The graph the plugin tokenizes: MOCTransformations
//    (common/transformations/src/transformations/common_optimizations/
//    common_optimizations.cpp:139), then CommonOptimizations' decompositions.
//    * ConstantFolding folds every node whose inputs are all constant, unless
//      folding is disabled on it, into a constant of the node's shape.
//      SelectWithOneValueCondition (moc_transformations.cpp:212-216,
//      select_with_one_value_condition.cpp:35-97) resolves a Select whose
//      boolean constant condition holds one value: a branch of the Select's
//      static shape replaces it (unless replace_output_update_name keeps a
//      Result's producer, graph_util.cpp:277-281); a branch of another shape
//      is broadcast to it. ConstantFolding (:218) folds the Broadcast of a
//      constant branch into a constant of the Select's shape, and the plugin
//      keeps any other Broadcast out of Snippets
//      (plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:
//      1456-1466).
//    * SubtractFusion (moc_transformations.cpp:245, subtract_fusion.cpp; Add
//      matches commutatively, input 1 first, core/src/pattern/
//      matcher.cpp:159-180): Add(a, Negative(y) | Multiply(y, -1)) ->
//      Subtract(a, y). ConvertSubtractWithConstant (:265): Subtract(a, c) ->
//      Add(a, -c). ConvertNegative (:266): Negative(x) -> Multiply(x, -1).
//    * SharedOpOptimization (:292, shared_ops_optimization.cpp:61-120) merges
//      nodes of one type, with equal attributes, over the same inputs or
//      bytewise-equal constants. The survivor keeps only its own rt_info, so a
//      cut marks every slot node merged into the cut one.
//    * ConvertSubtract (common_optimizations.cpp:174, after the merge): a
//      Subtract with a signed subtrahend becomes Add(a, Multiply(b, -1)).
//    * ConvertPowerToPowerStatic (common/snippets/src/pass/
//      convert_power_to_powerstatic.cpp) makes Power(x, scalar constant) unary.
//    * Element types (emitterPrecisionTable and the rules beside it, pinned
//      to this tree by their static_assert). ConvertPrecision
//      (plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:
//      511-531, 654-662) gives every value its plugin type: a StorageExact
//      node keeps its own, a boolean is u8, the rest is re-inferred from its
//      inputs or mapped (pluginElementType), and a Convert whose input already
//      has its type is dropped. Snippets' PropagatePrecision (common/snippets/
//      src/pass/propagate_precision.cpp:34-307) then fits every node to its x64
//      emitter's input precisions: one ConvertSaturation per (producer, type)
//      on a producer that is not a ConvertSaturation, a per-port one on a
//      ConvertSaturation, and a restore ConvertSaturation back to the node's own
//      type that every other reader reads (SlotBody::propagatePrecision).
//      ConstantFolding (common/snippets/src/op/subgraph.cpp:485) folds a
//      convert of a constant, and RemoveConverts (plugins/intel_cpu/src/
//      transformations/snippets/x64/pass/remove_converts.cpp:21-49) lets the
//      readers of an f32 -> f16|bf16 -> f32 pair read the f32 value.
//    * Tokenization copies a constant of one element into the body per
//      consuming node (common/snippets/src/utils/tokenization_utils.cpp:209,
//      326-329); any other constant becomes a body Parameter, and a
//      RankNormalization follows every lower-rank Parameter. A Broadcast the
//      plugin keeps out of Snippets splits the body like a cut node, as does
//      every node the tokenizer refuses (SnippetsTokenization: collapse_
//      subgraph.cpp:274-290 and the plugin's callback, transformation_
//      pipeline.cpp:1449-1508, 1560-1578), such as IsNaN, a Bitwise op or any
//      Eltwise with an i32 tensor.
//    * MulAddToFMA (plugins/intel_cpu/src/transformations/snippets/common/
//      pass/mul_add_to_fma.cpp) fuses Add(Multiply(a, b), c) when the
//      Multiply has one consumer and neither NoContraction nor
//      FpRoundingBoundary blocks it.
// 2. The LinearIR (common/snippets/src/lowered/). Its order follows
//    ov::topological_sort (linear_ir.cpp:56-90,
//    core/include/openvino/core/graph_util.hpp:226-270): Parameters, then each
//    Result's tree from the last Result, post-order, input 0 first. MarkLoops
//    (pass/mark_loops.cpp:50-96) makes a loop of every run of expressions each
//    consuming the previous one. FuseLoops (pass/fuse_loops.cpp:103-378)
//    fuses them; it visits consumers by (port, Expression creation order) --
//    the pinned compiler patch (patch_openvino.cmake) replaces OpenVINO's own
//    heap-address order, which made the fused order a function of the
//    allocator's history (INC-bf9c95e8cda8) -- so construction order is
//    exactly OpenVINO's order, and keeps only the last consumer's verdict
//    per port (:143-158), as the plugin does. InsertLoadStore
//    (pass/insert_load_store.cpp:36-88) puts a Load before every Parameter
//    consumer port and a Store after each output's producer;
//    MoveScalarToConsumer and InsertBroadcastMove
//    (pass/insert_broadcastmove.cpp:69-119) put Scalars and BroadcastMoves just
//    before their consumer. ExtractLoopInvariants
//    (pass/extract_loop_invariants.cpp:82-236) moves an expression whose inputs
//    are all last-dimension-1 loop ports or single-consumer Scalars before the
//    loop; a value the loop still reads is then live through the whole loop.
//    FuseLoadStoreConvert (plugins/intel_cpu/src/transformations/snippets/x64/
//    pass/lowered/fuse_load_store_and_convert.cpp:26-148, after InsertLoops)
//    merges a convert to f32|i32 into the Load only it reads, and a convert of
//    an f32|i32 value into the one Store reading it. A value is live from its
//    expression through its last consumer, both inclusive
//    (pass/init_live_ranges.cpp:39-105).
// 3. The cuts. A cut node is SkippedByPlugin: its output is a body Parameter
//    and its inputs body Results. The first value past the pool is charged to
//    the slot nodes producing it (for a Load, Scalar or BroadcastMove, to its
//    consumer's); those are cut, and the slot is simulated again, fenced from
//    its neighbours as the caller fences every cut slot. A slot boundary value
//    counts as live from the loop start through its last read: an unfenced
//    slot may share a body with the neighbour holding it. The cut sweep
//    simulates the slot as one body. Which bodies the tokenizer then builds
//    across slots (its GPR budget, Result children, broadcast and cycle
//    aborts) the island's tokenizer replay decides (TokenizerReplay,
//    OpenVinoIslandTokenizer), once every Result exists.
namespace openvino_register_sweep {

using NodeSet = std::unordered_set<const ov::Node*>;

// The slot nodes a body leaves out: cut, fenced, held by another fusion group, or refused by the Snippets tokenizer
// (SnippetsTokenization). Their outputs are body Parameters and their inputs body Results. A set of refused nodes, or
// every node `position` maps outside the run [begin, end) of the sweep's work order; kOutsideWork (the fence and the
// refused nodes) is outside every run. A range test per node, so a probe of the split sweep builds no set of its own.
class ExternalNodes {
 public:
  static constexpr size_t kOutsideWork = std::numeric_limits<size_t>::max();

  ExternalNodes() = default;
  explicit ExternalNodes(const NodeSet& refused) : refused_(&refused) {}
  ExternalNodes(const std::unordered_map<const ov::Node*, size_t>& position, size_t begin, size_t end)
      : position_(&position), begin_(begin), end_(end) {}

  bool contains(const ov::Node* node) const {
    if (refused_ != nullptr && refused_->count(node) != 0) return true;
    if (position_ == nullptr) return false;
    const auto it = position_->find(node);
    return it != position_->end() && (it->second < begin_ || it->second >= end_);
  }

 private:
  const NodeSet* refused_ = nullptr;
  const std::unordered_map<const ov::Node*, size_t>* position_ = nullptr;
  size_t begin_ = 0;
  size_t end_ = 0;
};

// SharedOpOptimization's NodeComparingVisitor (shared_ops_optimization.cpp:26-59) records the attributes the merge
// compares. It throws on an attribute it cannot compare, and nodes_are_equal (:108-118) then holds the node unequal
// to every other, as it holds a node with control dependencies (:99-102).
class MergeAttributeCollector : public ov::AttributeVisitor {
 public:
#define OV_SWEEP_ACCESSOR(type) \
  void on_adapter(const std::string& name, ov::ValueAccessor<type>& adapter) override { map_[name] = adapter.get(); }
#define OV_SWEEP_ACCESSOR_V(type) OV_SWEEP_ACCESSOR(type) OV_SWEEP_ACCESSOR(std::vector<type>)
  OV_SWEEP_ACCESSOR(bool)
  OV_SWEEP_ACCESSOR_V(std::string)
  OV_SWEEP_ACCESSOR_V(int8_t)
  OV_SWEEP_ACCESSOR_V(int16_t)
  OV_SWEEP_ACCESSOR_V(int32_t)
  OV_SWEEP_ACCESSOR_V(int64_t)
  OV_SWEEP_ACCESSOR_V(uint8_t)
  OV_SWEEP_ACCESSOR_V(uint16_t)
  OV_SWEEP_ACCESSOR_V(uint32_t)
  OV_SWEEP_ACCESSOR_V(uint64_t)
  OV_SWEEP_ACCESSOR_V(float)
  OV_SWEEP_ACCESSOR_V(double)
#undef OV_SWEEP_ACCESSOR_V
#undef OV_SWEEP_ACCESSOR
  void on_adapter(const std::string&, ov::ValueAccessor<void>&) override { comparable_ = false; }
  void on_adapter(const std::string&, ov::ValueAccessor<void*>&) override { comparable_ = false; }
  void on_adapter(const std::string&, ov::ValueAccessor<std::shared_ptr<ov::Model>>&) override { comparable_ = false; }

  // False when the merge holds `node` unequal to every other node.
  bool collect(const ov::Node* node, ov::AnyMap* attributes) {
    map_.clear();
    comparable_ = node->get_control_dependents().empty() && node->get_control_dependencies().empty();
    try {
      const_cast<ov::Node*>(node)->visit_attributes(*this);
    } catch (...) {
      comparable_ = false;
    }
    *attributes = map_;
    return comparable_;
  }

 private:
  ov::AnyMap map_;
  bool comparable_ = true;
};

// The last dimension as InsertBroadcastMove reads it (a rank-0 shape counts as 1); -1 when dynamic.
int64_t lastDim(const ov::PartialShape& shape) {
  if (shape.rank().is_dynamic()) return -1;
  const int64_t rank = shape.rank().get_length();
  if (rank == 0) return 1;
  const ov::Dimension& last = shape[static_cast<size_t>(rank - 1)];
  return last.is_static() ? last.get_length() : -1;
}

bool hasNoContraction(const ov::Node* node) {
  return node->get_rt_info().count(ov::NoContraction::get_type_info_static()) != 0;
}

bool hasRoundingBoundary(const ov::Node* node) {
  return node->get_rt_info().count(ov::FpRoundingBoundary::get_type_info_static()) != 0;
}

// A shape of one element: Snippets inlines a constant of it as a Scalar and makes any other constant a body
// Parameter (tokenization_utils.cpp:326-329).
bool scalarShape(const ov::PartialShape& shape) {
  return shape.is_static() && ov::shape_size(shape.to_shape()) == 1;
}

// A node computing each output element from the input elements at its broadcast position: on constants whose
// elements each hold one value, its folding is the folding of scalars of those values.
bool elementwise(const ov::Node* node) {
  return ov::is_type_any_of<ov::op::util::UnaryElementwiseArithmetic, ov::op::util::BinaryElementwiseArithmetic,
                            ov::op::util::BinaryElementwiseComparison, ov::op::util::BinaryElementwiseLogical,
                            ov::op::v1::Select, ov::op::v0::Convert, ov::op::v1::LogicalNot, ov::op::v0::Clamp>(node);
}

// ---- Element types: the vendored plugin's precision rules, mirrored for the simulation ----
// Audited against the vendored openvino-2026.0.0 tree only. Another tree needs every row and rule below re-audited
// against its cited files and lines before this check moves; until then the build fails, so the mirror cannot drift
// from the plugin it simulates.
static_assert(OPENVINO_VERSION_MAJOR == 2026 && OPENVINO_VERSION_MINOR == 0 && OPENVINO_VERSION_PATCH == 0,
              "OpenVINO register sweep: emitterPrecisionTable, mappedElementType, SlotBody::pluginElementType and "
              "SlotBody::propagatePrecision mirror openvino-2026.0.0; re-audit them against the vendored tree before "
              "changing this version check");

// ConvertPrecision's map under this backend's pinned inference_precision(f32) (OpenVinoGraphBackend.cpp;
// plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:511-531): f16 maps to f32 on every host, since
// the inference precision is not f16; bf16 maps only where the plugin's hasHardwareSupport(bf16) is false
// (openVinoIsaComputes).
ov::element::Type mappedElementType(const ov::element::Type& type) {
  if (type == ov::element::i64 || type == ov::element::u64 || type == ov::element::i16 || type == ov::element::u16 ||
      type == ov::element::u32)
    return ov::element::i32;
  if (type == ov::element::f64 || type == ov::element::f16) return ov::element::f32;
  if (type == ov::element::boolean || type == ov::element::u4) return ov::element::u8;
  if (type == ov::element::i4) return ov::element::i8;
  if (type == ov::element::bf16 && !openVinoIsaComputes(DataType::BFLOAT16)) return ov::element::f32;
  return type;
}

using Precisions = std::set<std::vector<ov::element::Type>>;

// The input precisions of a node type's x64 Snippets emitter, as PropagatePrecision reads them through
// CPUTargetMachine (common/snippets/src/pass/propagate_precision.cpp:49-54). `source` cites the jitter in
// plugins/intel_cpu/src/emitters/snippets/x64/cpu_generator.cpp (cg) and the emitter's get_supported_precisions under
// plugins/intel_cpu/src/emitters/plugin/x64/: jit_eltwise_emitters.cpp (elt), jit_dnnl_emitters.cpp (dnnl, kept by
// every jit_dnnl_emitter subclass of jit_dnnl_ext_emitters.hpp) and jit_emitter.cpp (base: no precisions, so
// PropagatePrecision leaves the node as it is, propagate_precision.cpp:52-54).
struct EmitterPrecisions {
  Precisions precisions;
  const char* source;
};

// One row per jitter of cg:280-351 whose node type reaches PropagatePrecision. A node type without a row has no x64
// Snippets emitter: the tokenizer keeps it out of every Subgraph, and PropagatePrecision never visits it.
const std::unordered_map<const ov::DiscreteTypeInfo*, EmitterPrecisions>& emitterPrecisionTable() {
  static const std::unordered_map<const ov::DiscreteTypeInfo*, EmitterPrecisions> table = [] {
    using Types = std::vector<ov::element::Type>;
    const ov::element::Type f32 = ov::element::f32;
    const ov::element::Type i32 = ov::element::i32;
    const Precisions f32Only{Types{f32}};
    const Precisions f32OrI32{Types{f32}, Types{i32}};
    const Precisions f32Pair{Types{f32, f32}};
    const Precisions f32OrI32Pair{Types{f32, f32}, Types{i32, i32}};
    std::unordered_map<const ov::DiscreteTypeInfo*, EmitterPrecisions> rows;
    auto row = [&rows](const ov::DiscreteTypeInfo& type, const Precisions& precisions, const char* source) {
      rows.emplace(&type, EmitterPrecisions{precisions, source});
    };
    // TransformConvertToConvertTruncation (common/snippets/src/pass/transform_convert.cpp:22-45) makes a Convert a
    // ConvertTruncation.
    row(ov::op::v0::Convert::get_type_info_static(), Precisions{}, "cg:280-281 ConvertTruncation; base:77-79");
    row(ov::op::v1::Select::get_type_info_static(), Precisions{Types{f32, f32, f32}, Types{i32, i32, i32}},
        "cg:286; elt:2584-2586");
    row(ov::op::v1::Add::get_type_info_static(), f32OrI32Pair, "cg:290; elt:95-97");
    row(ov::op::v1::Divide::get_type_info_static(), f32OrI32Pair, "cg:291; elt:390-392");
    row(ov::op::v1::Equal::get_type_info_static(), f32Pair, "cg:292; elt:945-947");
    row(ov::op::v1::FloorMod::get_type_info_static(), f32Pair, "cg:293; elt:496-498");
    row(ov::op::v1::Greater::get_type_info_static(), f32Pair, "cg:294; elt:1091-1093");
    row(ov::op::v1::GreaterEqual::get_type_info_static(), f32Pair, "cg:295; elt:1164-1166");
    row(ov::op::v1::Less::get_type_info_static(), f32Pair, "cg:296; elt:1235-1237");
    row(ov::op::v1::LessEqual::get_type_info_static(), f32Pair, "cg:297; elt:1307-1309");
    row(ov::op::v1::LogicalAnd::get_type_info_static(), f32Pair, "cg:298; elt:1381-1383");
    row(ov::op::v1::LogicalOr::get_type_info_static(), f32Pair, "cg:299; elt:1474-1476");
    row(ov::op::v1::LogicalXor::get_type_info_static(), f32Pair, "cg:300; elt:1567-1569");
    row(ov::op::v1::Maximum::get_type_info_static(), f32OrI32Pair, "cg:301; elt:667-669");
    row(ov::op::v1::Minimum::get_type_info_static(), f32OrI32Pair, "cg:302; elt:730-732");
    row(ov::op::v1::Mod::get_type_info_static(), f32Pair, "cg:303; elt:560-562");
    row(ov::op::v1::Multiply::get_type_info_static(), f32OrI32Pair, "cg:304; elt:320-322");
    row(ov::op::v1::NotEqual::get_type_info_static(), f32Pair, "cg:305; elt:1018-1020");
    row(ov::op::v1::Power::get_type_info_static(), f32Pair, "cg:308; elt:816-818");
    row(ov::op::v0::PRelu::get_type_info_static(), f32Pair, "cg:309; elt:1948-1950");
    row(ov::op::v0::SquaredDifference::get_type_info_static(), f32OrI32Pair, "cg:310-311; elt:796-798");
    row(ov::op::v1::Subtract::get_type_info_static(), f32OrI32Pair, "cg:312; elt:259-261");
    row(ov::op::v0::Xor::get_type_info_static(), f32Pair, "cg:313; elt:1567-1569");
    row(ov::op::v0::Abs::get_type_info_static(), f32OrI32, "cg:316; elt:2925-2927");
    row(ov::op::v0::Ceiling::get_type_info_static(), f32Only, "cg:317; elt:454-456");
    row(ov::op::v0::Clamp::get_type_info_static(), f32OrI32, "cg:318; elt:3025-3027");
    row(ov::op::v0::Elu::get_type_info_static(), f32Only, "cg:319; dnnl:31-33");
    row(ov::op::v0::Erf::get_type_info_static(), f32Only, "cg:320; elt:2230-2232");
    row(ov::op::v0::Exp::get_type_info_static(), f32Only, "cg:321; elt:2105-2107");
    row(ov::op::v0::Floor::get_type_info_static(), f32Only, "cg:322; elt:412-414");
    row(ov::op::v5::Round::get_type_info_static(), f32Only, "cg:323; dnnl:31-33");
    row(ov::op::v1::LogicalNot::get_type_info_static(), f32Only, "cg:324; elt:1660-1662");
    row(ov::op::v0::Negative::get_type_info_static(), f32Only, "cg:325; elt:2059-2061");
    row(ov::op::v0::Relu::get_type_info_static(), f32Only, "cg:326; dnnl:31-33");
    row(ov::op::v0::Sigmoid::get_type_info_static(), f32Only, "cg:327; dnnl:31-33");
    row(ov::op::v0::Sqrt::get_type_info_static(), f32Only, "cg:328; elt:2017-2019");
    row(ov::op::v0::Tanh::get_type_info_static(), f32Only, "cg:329; dnnl:31-33");
    // ConvertToSwishCPU (nodes/subgraph.cpp:549, before PropagatePrecision) makes a Swish the plugin's SwishNode.
    row(ov::op::v4::Swish::get_type_info_static(), f32Only, "cg:331 SwishNode; dnnl:31-33");
    row(ov::op::v4::HSwish::get_type_info_static(), f32Only, "cg:332; dnnl:31-33");
    row(ov::op::v0::Gelu::get_type_info_static(), f32Only, "cg:333; dnnl:31-33");
    row(ov::op::v7::Gelu::get_type_info_static(), f32Only, "cg:334; dnnl:31-33");
    // ReduceToSnippetsReduce (common/snippets/src/op/subgraph.cpp:480, before PropagatePrecision).
    row(ov::op::v1::ReduceMax::get_type_info_static(), f32Only, "cg:350 snippets ReduceMax");
    row(ov::op::v1::ReduceSum::get_type_info_static(), f32Only, "cg:351 snippets ReduceSum");
    return rows;
  }();
  return table;
}

// A body Op's row; null when its node type has no x64 Snippets emitter. ConvertPowerToPowerStatic
// (common/snippets/src/pass/convert_power_to_powerstatic.cpp, before PropagatePrecision) makes a Power of a scalar
// constant a PowerStatic.
const EmitterPrecisions* emitterPrecisions(const ov::DiscreteTypeInfo* type, bool powerStatic) {
  static const EmitterPrecisions kPowerStatic{Precisions{std::vector<ov::element::Type>{ov::element::f32}},
                                              "cg:306-307 PowerStatic; elt:1748-1750"};
  if (powerStatic) return &kPowerStatic;
  if (type == nullptr) return nullptr;
  const auto& table = emitterPrecisionTable();
  const auto found = table.find(type);
  return found == table.end() ? nullptr : &found->second;
}

// PropagatePrecision::can_be_fused (propagate_precision.cpp:261-279).
bool canBeFused(const ov::element::Type& actual, const ov::element::Type& required) {
  if (actual == required) return true;
  if ((actual == ov::element::bf16 || actual == ov::element::f16 || actual == ov::element::f32) &&
      (required == ov::element::u8 || required == ov::element::i8))
    return true;
  if (actual == ov::element::f32 && (required == ov::element::u16 || required == ov::element::i16)) return true;
  return actual.is_signed() == required.is_signed() && actual.is_real() == required.is_real() &&
         actual.bitwidth() > required.bitwidth();
}

// PropagatePrecision::can_be_removed (propagate_precision.cpp:251-259).
bool canBeRemoved(const ov::element::Type& before, const ov::element::Type& after, const ov::element::Type& required) {
  return before == required && canBeFused(after, before);
}

// PropagatePrecision::get_precisions (propagate_precision.cpp:281-307): the first set, in the set's own order, whose
// every precision has its input's realness and at least its width; else the first set.
std::vector<ov::element::Type> choosePrecisions(const std::vector<ov::element::Type>& inputs, const Precisions& pack) {
  for (const std::vector<ov::element::Type>& candidate : pack) {
    if (candidate.size() != inputs.size())  // propagate_precision.cpp:81-86
      THROW_EXCEPTION("OpenVINO register sweep: input precisions count is not equal for supported precisions");
    bool found = false;
    for (size_t i = 0; i < candidate.size(); ++i) {
      if (candidate[i].is_real() != inputs[i].is_real() || inputs[i].bitwidth() > candidate[i].bitwidth()) {
        found = false;
        break;
      }
      found = true;
    }
    if (found) return candidate;
  }
  return pack.empty() ? std::vector<ov::element::Type>{} : *pack.begin();
}

// The element type ConvertPrecision (transformation_pipeline.cpp:654-662; common/transformations/src/
// transformations/convert_precision.cpp) leaves on a value. A StorageExact producer keeps its own (:185, :630). A
// boolean is u8 (the map, transformation_pipeline.cpp:518). A Convert takes its mapped destination
// (fuse_type_to_convert). Any other node only re-infers its type from its inputs (:200-202), so an elementwise node
// of its reference input's type (a Select's data operand, else input 0) keeps that input's type. A model Parameter
// (fuse_type_to_parameter's Convert, :627-663), a Constant (fuse_type_to_constant) and every other node take the
// map. Memoized per value, and iterative: a chain of held values can be deeper than a thread's stack holds.
class PluginElementTypes {
 public:
  ov::element::Type of(const OvValue& value) {
    const auto key = std::make_pair(value.get_node(), value.get_index());
    const auto found = types_.find(key);
    if (found != types_.end()) return found->second;
    std::vector<OvValue> stack{value};
    while (!stack.empty()) {
      const OvValue current = stack.back();
      const auto currentKey = std::make_pair(current.get_node(), current.get_index());
      if (types_.count(currentKey) != 0) {
        stack.pop_back();
        continue;
      }
      const ov::Node* node = current.get_node();
      const ov::element::Type et = current.get_element_type();
      ov::element::Type type;
      if (node->get_rt_info().count(ov::StorageExact::get_type_info_static()) != 0) {
        type = et;
      } else if (et == ov::element::boolean) {
        type = ov::element::u8;
      } else if (ov::is_type<ov::op::v0::Convert>(node) || !elementwise(node)) {
        type = mappedElementType(et);
      } else {
        const OvValue reference = node->input_value(ov::is_type<ov::op::v1::Select>(node) ? 1 : 0);
        if (reference.get_element_type() != et) {
          type = mappedElementType(et);
        } else {
          const auto in = types_.find(std::make_pair(reference.get_node(), reference.get_index()));
          if (in == types_.end()) {
            stack.push_back(reference);
            continue;
          }
          type = in->second;
        }
      }
      types_[currentKey] = type;
      stack.pop_back();
    }
    return types_.at(key);
  }

 private:
  std::map<std::pair<const ov::Node*, size_t>, ov::element::Type> types_;
};

// ConvertPrecision drops a Convert whose input already has its type unless constant folding is disabled on it or its
// producer has several outputs (convert_precision.cpp:337-347); the plugin's EliminateConvert drops it unless
// NoContraction or FpRoundingBoundary holds it (transformation_pipeline.cpp:661; common_optimizations/
// nop_elimination.cpp:468-486). The caller has checked the types.
bool convertEliminatedBeforeSnippets(const ov::Node* convert) {
  const bool byPrecision = !ov::pass::constant_folding_is_disabled(convert) &&
                           convert->input_value(0).get_node()->get_output_size() == 1;
  return byPrecision || (!hasNoContraction(convert) && !hasRoundingBoundary(convert));
}

// Whether the CPU plugin's Snippets tokenizer leaves a node out of every Subgraph. Such a node runs as a plugin node of
// its own, so in the body the sweep simulates its output is a Parameter and its inputs are Results, as for a cut
// node. TokenizeSnippets takes a node when AppropriateForSubgraph holds (common/snippets/src/pass/
// collapse_subgraph.cpp:274-277, 282-290) and the plugin's transformation callback does not decline it
// (plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:1560-1578). The node is the one
// MOCTransformations and ConvertPrecision leave (SlotBody::lowerMoc): a node ConstantFolding folds is no node, nor is a
// Convert ConvertPrecision or EliminateConvert drops, and every tensor has its PluginElementTypes type. The slot's
// boundary values are Parameters of the body, never folded (SlotBody::moc).
class SnippetsTokenization {
 public:
  explicit SnippetsTokenization(const NodeSet& boundary) : boundary_(boundary) {}

  bool refuses(const ov::Node* node) {
    const auto found = refuses_.find(node);
    if (found != refuses_.end()) return found->second;
    const bool refused = !ov::is_type<ov::op::v0::Constant>(node) && !ov::is_type<ov::op::v0::Parameter>(node) &&
                         !folds(node) && !dropped(node) && declines(node);
    refuses_.emplace(node, refused);
    return refused;
  }

  // ConstantFolding leaves `node` a constant.
  bool foldsToConstant(const ov::Node* node) { return folds(node); }

  // ConvertPrecision or EliminateConvert drops the Convert `node`: its readers read its input.
  bool dropsConvert(const ov::Node* node) { return dropped(node); }

 private:
  const NodeSet& boundary_;
  PluginElementTypes types_;
  std::unordered_map<const ov::Node*, bool> folds_;
  std::unordered_map<const ov::Node*, bool> refuses_;

  // ConstantFolding as SlotBody::lowerMoc folds: every input a Constant or folded, and folding not disabled on it.
  bool folds(const ov::Node* root) {
    std::vector<const ov::Node*> stack{root};
    while (!stack.empty()) {
      const ov::Node* node = stack.back();
      if (folds_.count(node) != 0) {
        stack.pop_back();
        continue;
      }
      if (ov::is_type<ov::op::v0::Constant>(node)) {
        folds_[node] = true;
        stack.pop_back();
        continue;
      }
      if (boundary_.count(node) != 0 || node->get_input_size() == 0 ||
          ov::pass::constant_folding_is_disabled(node)) {
        folds_[node] = false;
        stack.pop_back();
        continue;
      }
      bool ready = true;
      bool all = true;
      for (size_t i = 0; i < node->get_input_size(); ++i) {
        const ov::Node* input = node->get_input_node_ptr(i);
        const auto known = folds_.find(input);
        if (known == folds_.end()) {
          stack.push_back(input);
          ready = false;
        } else {
          all = all && known->second;
        }
      }
      if (!ready) continue;
      folds_[node] = all;
      stack.pop_back();
    }
    return folds_.at(root);
  }

  bool dropped(const ov::Node* node) {
    if (!ov::is_type<ov::op::v0::Convert>(node)) return false;
    const OvValue output = std::const_pointer_cast<ov::Node>(node->shared_from_this())->output(0);
    return types_.of(node->input_value(0)) == types_.of(output) && convertEliminatedBeforeSnippets(node);
  }

  // is_supported_op (collapse_subgraph.cpp:93-237) as the x64 callback narrows it (transformation_pipeline.cpp:
  // 1449-1466): no Mish, no Swish of a non-constant beta, and no Softmax, MatMul, Transpose, Broadcast, ReduceMax or
  // ReduceSum, which only the MHA and MLP patterns tokenize.
  bool supportedOp(const ov::Node* node) {
    if (ov::is_type<ov::op::v0::FakeQuantize>(node))
      THROW_EXCEPTION("OpenVINO register sweep: a FakeQuantize reached a slot body; is_supported_fq_op "
                      "(collapse_subgraph.cpp:138-140) is not mirrored by SnippetsTokenization");
    if (ov::is_type<ov::op::v4::Swish>(node)) {
      if (node->get_input_size() < 2) return true;
      const ov::Node* beta = node->get_input_node_ptr(1);
      return ov::is_type<ov::op::v0::Constant>(beta) || folds(beta);
    }
    return ov::is_type_any_of<ov::op::v1::Select, ov::op::v1::Add, ov::op::v1::Divide, ov::op::v1::Equal,
                              ov::op::v1::FloorMod, ov::op::v1::Greater, ov::op::v1::GreaterEqual, ov::op::v1::Less,
                              ov::op::v1::LessEqual, ov::op::v1::LogicalAnd, ov::op::v1::LogicalOr,
                              ov::op::v1::LogicalXor, ov::op::v1::Maximum, ov::op::v1::Minimum, ov::op::v1::Mod,
                              ov::op::v1::Multiply, ov::op::v1::NotEqual, ov::op::v0::PRelu, ov::op::v1::Power,
                              ov::op::v0::SquaredDifference, ov::op::v1::Subtract, ov::op::v0::Xor,
                              ov::op::v0::Convert, ov::op::v0::Abs, ov::op::v0::Clamp, ov::op::v0::Floor,
                              ov::op::v0::Ceiling, ov::op::v0::Elu, ov::op::v0::Erf, ov::op::v0::Exp,
                              ov::op::v1::LogicalNot, ov::op::v0::Negative, ov::op::v0::Relu, ov::op::v5::Round,
                              ov::op::v0::Sigmoid, ov::op::v0::Sqrt, ov::op::v0::Tanh, ov::op::v0::Gelu,
                              ov::op::v7::Gelu, ov::op::v4::HSwish>(node);
  }

  bool declines(const ov::Node* node) {
    if (!supportedOp(node)) return true;
    // has_supported_in_out (collapse_subgraph.cpp:239-262): static ranks, and no Loop reads it.
    for (size_t i = 0; i < node->get_input_size(); ++i)
      if (node->get_input_partial_shape(i).rank().is_dynamic()) return true;
    for (const auto& output : node->outputs()) {
      if (output.get_partial_shape().rank().is_dynamic()) return true;
      for (const auto& reader : output.get_target_inputs())
        if (ov::is_type<ov::op::v5::Loop>(reader.get_node())) return true;
    }
    if (!node->get_control_dependencies().empty()) return true;  // AppropriateForSubgraph (:275)
    // Subgraph::check_broadcast (common/snippets/src/op/subgraph.cpp:335-340).
    if (const auto* binary = ov::as_type<const ov::op::util::BinaryElementwiseArithmetic>(node)) {
      if (binary->get_input_partial_shape(0).size() != binary->get_input_partial_shape(1).size() &&
          binary->get_autob().m_type == ov::op::AutoBroadcastType::PDPD)
        return true;
    }
    // The plugin's callback (transformation_pipeline.cpp:1560-1578): no dynamic node, no node of Constant inputs
    // only, and has_supported_tensors (:1470-1508): f32, bf16, f16, i8 or u8 on every input and output (i32 only into
    // Transpose, Broadcast, ReduceMax and ReduceSum, which supportedOp declines), at rank 6 at most.
    if (node->is_dynamic()) return true;
    bool constantInputs = node->get_input_size() > 0;
    for (size_t i = 0; i < node->get_input_size() && constantInputs; ++i) {
      const ov::Node* input = node->get_input_node_ptr(i);
      constantInputs = ov::is_type<ov::op::v0::Constant>(input) || folds(input);
    }
    if (constantInputs) return true;
    auto supportedTensor = [](const ov::element::Type& type, const ov::PartialShape& shape) {
      const bool typed = type == ov::element::f32 || type == ov::element::bf16 || type == ov::element::f16 ||
                         type == ov::element::i8 || type == ov::element::u8;
      return typed && shape.rank().get_length() <= 6;
    };
    for (size_t i = 0; i < node->get_input_size(); ++i)
      if (!supportedTensor(types_.of(node->input_value(i)), node->get_input_partial_shape(i))) return true;
    const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
    for (size_t k = 0; k < self->get_output_size(); ++k)
      if (!supportedTensor(types_.of(self->output(k)), self->get_output_partial_shape(k))) return true;
    return false;
  }
};

// A node of the graph MOCTransformations leaves (folding, the Select collapse, SubtractFusion,
// ConvertSubtractWithConstant, ConvertNegative, SharedOpOptimization).
struct MocNode {
  enum Kind : uint8_t { Param, Const, Op };
  Kind kind = Op;
  const ov::DiscreteTypeInfo* type = nullptr;
  ov::AnyMap attrs;
  bool comparable = true;
  std::vector<int> in;
  ov::PartialShape shape;
  ov::element::Type et;                            // the type the lane built
  ov::element::Type pet;                           // the type ConvertPrecision leaves (pluginElementType)
  std::vector<const ov::Node*> members;            // the slot nodes this node stands for
  bool nc = false;                                 // NoContraction
  bool frb = false;                                // FpRoundingBoundary
  bool constKnown = false;                         // Const: every element holds one value, and it is known
  double constValue = 0.0;
  int canonicalConst = -1;                         // Const: canonical id for opMoc (shared_ops_optimization.cpp:68-77)
  std::shared_ptr<ov::op::v0::Constant> constant;  // Const: a scalar Constant holding that value, when there is one
  bool stream = false;                             // Param: a slot boundary value
  // replace_output_update_name (graph_util.cpp:277-281) does not make this node the producer a Result reads: a value
  // it stands for comes from a Parameter or a node of several outputs, or feeds a Result (feedsResult).
  bool keepsResultProducer = false;
};

enum class ExprKind : uint8_t { Param, RankNorm, Const, Op, Result };

// What a body Op converts: nothing, a Convert (a ConvertTruncation once TransformConvertToConvertTruncation runs), or
// a ConvertSaturation PropagatePrecision made.
enum class BodyConvert : uint8_t { None, Truncation, Saturation };

// An expression of the body Snippets lowers.
struct BodyExpr {
  ExprKind kind = ExprKind::Op;
  int owner = -1;  // the MocNode whose cut removes this expression
  std::vector<int> in;
  ov::PartialShape shape;
  ov::element::Type et;                        // the value's element type in the body
  const ov::DiscreteTypeInfo* type = nullptr;  // Op: the node type; null for a ConvertSaturation
  BodyConvert convert = BodyConvert::None;
  bool powerStatic = false;  // a Power ConvertPowerToPowerStatic made unary
  bool relaxed = false;      // a boolean output ConvertPrecision re-typed to u8: TypeRelaxed, re-inferred from input 0
  bool mul = false;          // a Multiply MulAddToFMA may fold
  bool add = false;          // an Add MulAddToFMA may fold into
  bool nc = false;           // NoContraction
  bool frb = false;          // FpRoundingBoundary
  bool stream = false;       // a Parameter of a slot boundary value
};

// replace_output_update_name (core/src/graph_util.cpp:277-281) keeps the producer of a value a Result reads. The sweep
// runs once the island's Results exist (sweepEmittedIsland), so this is the test the plugin's passes make.
bool feedsResult(const OvValue& value) {
  for (const auto& input : value.get_target_inputs())
    if (ov::is_type<ov::op::v0::Result>(input.get_node())) return true;
  return false;
}

// The body the plugin builds from one slot: the MOC graph `m`, then the Snippets expressions `x` (each made after its
// inputs) and the body outputs `results`.
class SlotBody {
 public:
  std::vector<MocNode> m;
  std::vector<BodyExpr> x;
  std::vector<int> results;

  SlotBody(const NodeSet& boundary, const ExternalNodes& external, size_t rank, bool rankKnown)
      : boundary_(boundary), external_(external), rank_(rank), rankKnown_(rankKnown) {}

  // A body output for `value`: a slot output, or the input of a cut or fenced node.
  void addResult(const OvValue& value) {
    if (isExternal(value.get_node())) return;
    addResultOf(moc(value), value.get_partial_shape());
  }

  // The body outputs the Select collapse adds: each branch a Broadcast outside the body reads.
  void addBroadcastReads() {
    for (int node : broadcastReads_) addResultOf(node, m[static_cast<size_t>(node)].shape);
  }

  // Snippets' PropagatePrecision (common/snippets/src/pass/propagate_precision.cpp:34-188) over the finished body, in
  // its topological order (each expression is made after its inputs), then the passes that drop what it made:
  // ConstantFolding (common/snippets/src/op/subgraph.cpp:485) folds a convert of a constant into the Scalar its reader
  // reads, and RemoveConverts (plugins/intel_cpu/src/transformations/snippets/x64/pass/remove_converts.cpp:21-49,
  // registered at PipelineEnd before MulAddToFMA, nodes/subgraph.cpp:615-619) lets the readers of an
  // f32 -> f16|bf16 -> f32 ConvertSaturation pair read the f32 value. The converts are appended to `x`; the LinearIR
  // orders expressions from the Results, not by index.
  void propagatePrecision() {
    const size_t original = x.size();
    readers_.assign(original, {});
    for (size_t e = 0; e < original; ++e)
      for (size_t p = 0; p < x[e].in.size(); ++p)
        readers_[static_cast<size_t>(x[e].in[p])].push_back({static_cast<int>(e), static_cast<int>(p)});
    std::vector<ov::element::Type> resultTypes;
    for (int r : results) resultTypes.push_back(x[static_cast<size_t>(x[static_cast<size_t>(r)].in[0])].et);
    bool updated = false;  // was_updated (:44): once set, every later node is validated again (:168-172)
    for (size_t e = 0; e < original; ++e) {
      if (x[e].kind != ExprKind::Op) continue;
      const int op = static_cast<int>(e);
      const EmitterPrecisions* row = emitterPrecisions(x[e].type, x[e].powerStatic);
      if (row == nullptr || row->precisions.empty()) continue;  // :49-54
      // :61-73: an input a ConvertSaturation only widens is read through it.
      for (size_t p = 0; p < x[e].in.size(); ++p) {
        const int source = x[e].in[static_cast<size_t>(p)];
        if (x[static_cast<size_t>(source)].convert != BodyConvert::Saturation) continue;
        const int before = x[static_cast<size_t>(source)].in[0];
        if (!canBeRemoved(x[static_cast<size_t>(before)].et, x[static_cast<size_t>(source)].et,
                          x[static_cast<size_t>(before)].et))
          continue;
        setInput(op, p, before);
        updated = true;
      }
      std::vector<ov::element::Type> types;
      for (int i : x[e].in) types.push_back(x[static_cast<size_t>(i)].et);
      if (row->precisions.count(types) == 0) {  // :88-166
        const std::vector<ov::element::Type> required = choosePrecisions(types, row->precisions);
        for (size_t p = 0; p < required.size(); ++p) {
          if (types[p] == required[p]) continue;
          updated = true;
          setInput(op, p, convertInput(op, x[e].in[p], required[p]));
        }
      }
      if (!updated && !x[e].relaxed) continue;
      // validate_and_infer_types_and_restore_outputs (:190-249): a TypeRelaxed node takes input 0's type (:200-213);
      // any other re-infers the precisions it now reads, one type on every port of every x64 row. A changed output
      // gets a restore ConvertSaturation back to the old type, and every other reader reads the restore.
      const ov::element::Type before = x[e].et;
      const ov::element::Type after = x[static_cast<size_t>(x[e].in[0])].et;
      if (after == before) continue;
      x[e].et = after;
      const int restore = saturate(op, before, x[e].owner);
      const std::vector<std::pair<int, int>> others = readers_[e];
      for (const auto& reader : others)
        if (reader.first != restore) setInput(reader.first, static_cast<size_t>(reader.second), restore);
    }
    // :175-185: a Result whose input changed type stores it through a ConvertSaturation back to the old one.
    for (size_t k = 0; k < results.size(); ++k) {
      const int result = results[k];
      const int source = x[static_cast<size_t>(result)].in[0];
      if (x[static_cast<size_t>(source)].et == resultTypes[k]) continue;
      setInput(result, 0, saturate(source, resultTypes[k], x[static_cast<size_t>(source)].owner));
    }
    // RemoveConverts.
    for (size_t c = 0; c < x.size(); ++c) {
      if (x[c].convert != BodyConvert::Saturation || x[c].et != ov::element::f32) continue;
      const int parent = x[c].in[0];
      const BodyExpr& narrowed = x[static_cast<size_t>(parent)];
      if (narrowed.convert != BodyConvert::Saturation ||
          (narrowed.et != ov::element::f16 && narrowed.et != ov::element::bf16))
        continue;
      const int source = narrowed.in[0];
      if (x[static_cast<size_t>(source)].et != ov::element::f32) continue;
      const std::vector<std::pair<int, int>> others = readers_[c];
      for (const auto& reader : others) setInput(reader.first, static_cast<size_t>(reader.second), source);
    }
  }

  // The expressions a body output reads, directly or through others.
  std::vector<uint8_t> liveExpressions() const {
    std::vector<uint8_t> live(x.size(), 0);
    std::vector<int> stack(results.begin(), results.end());
    while (!stack.empty()) {
      const int e = stack.back();
      stack.pop_back();
      if (live[static_cast<size_t>(e)]) continue;
      live[static_cast<size_t>(e)] = 1;
      for (int i : x[static_cast<size_t>(e)].in) stack.push_back(i);
    }
    return live;
  }

  // MulAddToFMA over the finished body (nodes/subgraph.cpp:619, after RemoveConverts): a Multiply its Add alone reads.
  // A convert no body output reads any more is no reader.
  void fuseMulAdd() {
    const std::vector<uint8_t> live = liveExpressions();
    std::vector<int> uses(x.size(), 0);
    for (size_t e = 0; e < x.size(); ++e)
      if (live[e])
        for (int i : x[e].in) ++uses[static_cast<size_t>(i)];
    for (size_t a = 0; a < x.size(); ++a) {
      BodyExpr& add = x[a];
      if (!live[a] || add.kind != ExprKind::Op || !add.add || add.nc || add.in.size() != 2) continue;
      for (int side = 0; side < 2; ++side) {
        const int mulId = add.in[static_cast<size_t>(side)];
        const BodyExpr& mul = x[static_cast<size_t>(mulId)];
        if (mul.kind != ExprKind::Op || !mul.mul || mul.nc || mul.frb || uses[static_cast<size_t>(mulId)] != 1) continue;
        const int other = add.in[static_cast<size_t>(1 - side)];
        add.in = {mul.in[0], mul.in[1], other};
        add.add = false;
        uses[static_cast<size_t>(mulId)] = 0;
        break;
      }
    }
  }

 private:
  const NodeSet& boundary_;
  const ExternalNodes& external_;
  size_t rank_;
  bool rankKnown_;
  std::map<std::pair<const ov::Node*, size_t>, int> mocOf_;
  // (element type, shape, value bits) -> its Const
  std::map<std::tuple<int, std::vector<size_t>, uint64_t>, int> knownConstants_;
  std::map<std::pair<uintptr_t, std::vector<int>>, std::vector<int>> opsByInputs_;  // (type, inputs) -> Ops
  std::map<const ov::DiscreteTypeInfo*, std::pair<ov::AnyMap, bool>> defaultAttrs_;
  std::vector<int> broadcastReads_;  // the branches a Broadcast outside the body reads
  std::unordered_set<int> stored_;   // the expressions a body output stores
  std::unordered_map<int, int> snipOf_;
  PluginElementTypes pluginTypes_;
  std::vector<std::vector<std::pair<int, int>>> readers_;  // propagatePrecision: the (expression, port) reading each
  std::map<std::pair<int, int>, int> foldedConstants_;     // (constant, element type) -> the constant folding leaves
  MergeAttributeCollector collector_;

  bool isExternal(const ov::Node* node) const { return boundary_.count(node) != 0 || external_.contains(node); }

  // The element type ConvertPrecision leaves on `value` (PluginElementTypes).
  ov::element::Type pluginElementType(const OvValue& value) { return pluginTypes_.of(value); }

  void addResultOf(int node, ov::PartialShape shape) {
    if (m[static_cast<size_t>(node)].kind != MocNode::Op) return;  // a constant or a Parameter: nothing to store
    const int id = snip(node);
    if (!stored_.insert(id).second) return;  // one body output per value
    results.push_back(make(ExprKind::Result, -1, {id}, std::move(shape)));
  }

  // ---- The MOC graph ----
  int addMoc(MocNode node) {
    m.push_back(std::move(node));
    return static_cast<int>(m.size()) - 1;
  }

  // A constant of static `shape`. Known values are one node per element type, shape and bit pattern:
  // SharedOpOptimization compares constant inputs by element type, shape and bytes (shared_ops_optimization.cpp:68-77).
  // A value only a rewrite made (the -1 of ConvertNegative, the -c of ConvertSubtractWithConstant) has no Constant
  // until a slot or folded constant of the same value arrives; it feeds no fold before then, since the rewritten node
  // has a non-constant input.
  int constantMoc(const ov::element::Type& et, const ov::element::Type& pet, const ov::PartialShape& shape, bool known,
                  double value, std::shared_ptr<ov::op::v0::Constant> constant = nullptr) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    // SharedOpOptimization does not deduplicate standalone Constants into one op::Scalar (it compares
    // constant inputs of shared consumers via inputs_from_same_source_or_equal_constants, :68-77). Keep
    // distinct Constant nodes as distinct MocNode::Const / op::Scalar entries while recording a canonical id
    // for opMoc's consumer equality check.
    int canonicalConst = -1;
    if (known && shape.is_static()) {
      const ov::Shape dims = shape.to_shape();
      const auto key = std::make_tuple(static_cast<int>(static_cast<ov::element::Type_t>(et)),
                                       std::vector<size_t>(dims.begin(), dims.end()), bits);
      auto it = knownConstants_.find(key);
      if (it != knownConstants_.end()) {
        canonicalConst = it->second;
      } else {
        canonicalConst = static_cast<int>(m.size());
        knownConstants_.emplace(key, canonicalConst);
      }
    }
    MocNode c;
    c.kind = MocNode::Const;
    c.et = et;
    c.pet = pet;
    c.shape = shape;
    c.constKnown = known;
    c.constValue = value;
    c.canonicalConst = canonicalConst;
    c.constant = std::move(constant);
    return addMoc(std::move(c));
  }

  // The value of a Constant whose elements all hold one, as a scalar Constant (of its first element's bytes when
  // the Constant has more elements); null for any other.
  static std::shared_ptr<ov::op::v0::Constant> oneValue(std::shared_ptr<ov::op::v0::Constant> constant) {
    const ov::Shape& shape = constant->get_shape();
    if (ov::shape_size(shape) == 1) return constant;
    if (constant->get_element_type() == ov::element::string || ov::shape_size(shape) == 0 ||
        !constant->get_all_data_elements_bitwise_identical())
      return nullptr;
    return std::make_shared<ov::op::v0::Constant>(constant->get_element_type(), ov::Shape{}, constant->get_data_ptr());
  }

  // A constant of `shape` whose elements all hold the value of the scalar Constant `one`; of unknown value when null.
  int valueMoc(const ov::element::Type& et, const ov::element::Type& pet, const ov::PartialShape& shape,
               std::shared_ptr<ov::op::v0::Constant> one) {
    if (one == nullptr) return constantMoc(et, pet, shape, false, 0.0);
    const double value = one->cast_vector<double>(1)[0];  // read before `one` is moved from
    return constantMoc(et, pet, shape, true, value, std::move(one));
  }

  int literalMoc(const ov::op::v0::Constant* literal) {
    auto self = std::const_pointer_cast<ov::op::v0::Constant>(
        ov::as_type_ptr<const ov::op::v0::Constant>(literal->shared_from_this()));
    const ov::element::Type pluginType = pluginElementType(self->output(0));
    return valueMoc(literal->get_element_type(), pluginType, literal->get_shape(), oneValue(std::move(self)));
  }

  // The node's own evaluate over the scalar Constants of its inputs.
  std::shared_ptr<ov::op::v0::Constant> fold(const OvValue& value, const std::vector<int>& ins) {
    ov::OutputVector inputs;
    for (int i : ins) {
      const auto& c = m[static_cast<size_t>(i)].constant;
      if (c == nullptr) return nullptr;
      inputs.push_back(c->output(0));
    }
    ov::OutputVector outputs(value.get_node()->get_output_size());
    try {
      if (!const_cast<ov::Node*>(value.get_node())->constant_fold(outputs, inputs)) return nullptr;
    } catch (...) {
      return nullptr;
    }
    if (value.get_index() >= outputs.size()) return nullptr;
    return ov::as_type_ptr<ov::op::v0::Constant>(outputs[value.get_index()].get_node_shared_ptr());
  }

  // The attributes a node of `T` a rewrite makes carries.
  template <typename T>
  void defaults(MocNode* node) {
    auto it = defaultAttrs_.find(&T::get_type_info_static());
    if (it == defaultAttrs_.end()) {
      auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
      auto made = std::make_shared<T>(p, p);
      ov::AnyMap attrs;
      const bool comparable = collector_.collect(made.get(), &attrs);
      it = defaultAttrs_.emplace(&T::get_type_info_static(), std::make_pair(std::move(attrs), comparable)).first;
    }
    node->type = &T::get_type_info_static();
    node->attrs = it->second.first;
    node->comparable = it->second.second;
  }

  static bool sameAttributes(const ov::AnyMap& a, const ov::AnyMap& b) {
    try {
      return a == b;
    } catch (...) {
      return false;  // nodes_are_equal (shared_ops_optimization.cpp:108-118) holds them unequal
    }
  }

  // SharedOpOptimization: an equal node already made, else `node` itself.
  int opMoc(MocNode node) {
    node.kind = MocNode::Op;
    std::vector<int> keyIn = node.in;
    for (int& i : keyIn) {
      const int canonical = m[static_cast<size_t>(i)].canonicalConst;
      if (canonical >= 0) i = canonical;
    }
    std::vector<int>& candidates = opsByInputs_[std::make_pair(reinterpret_cast<uintptr_t>(node.type), std::move(keyIn))];
    if (node.comparable)
      for (int id : candidates) {
        MocNode& other = m[static_cast<size_t>(id)];
        if (!other.comparable || !sameAttributes(other.attrs, node.attrs)) continue;
        other.members.insert(other.members.end(), node.members.begin(), node.members.end());
        return id;
      }
    const int id = addMoc(std::move(node));
    candidates.push_back(id);
    return id;
  }

  // Multiply(y, -1) in either operand order: `y`.
  bool negLike(int id, int* operand) const {
    const MocNode& n = m[static_cast<size_t>(id)];
    if (n.kind != MocNode::Op || n.type != &ov::op::v1::Multiply::get_type_info_static()) return false;
    for (int side = 0; side < 2; ++side) {
      const MocNode& c = m[static_cast<size_t>(n.in[static_cast<size_t>(side)])];
      if (c.kind == MocNode::Const && c.constKnown && c.constValue == -1.0) {
        *operand = n.in[static_cast<size_t>(1 - side)];
        return true;
      }
    }
    return false;
  }

  // The MOC node of `value`. The values it reads are lowered first, producers before consumers and each node's
  // inputs in order, from an explicit stack: a slot's dependency chain can be deeper than a thread's stack holds.
  int moc(const OvValue& value) {
    auto found = mocOf_.find(std::make_pair(value.get_node(), value.get_index()));
    if (found != mocOf_.end()) return found->second;
    struct Pending {
      OvValue value;
      size_t next;
    };
    std::vector<Pending> stack{{value, 0}};
    while (!stack.empty()) {
      const ov::Node* node = stack.back().value.get_node();
      const bool leaf = isExternal(node) || ov::is_type<ov::op::v0::Constant>(node);
      if (!leaf && stack.back().next < node->get_input_size()) {
        OvValue input = node->input_value(stack.back().next++);
        if (mocOf_.count(std::make_pair(input.get_node(), input.get_index())) == 0)
          stack.push_back({std::move(input), 0});
        continue;
      }
      const OvValue current = stack.back().value;
      stack.pop_back();
      const auto key = std::make_pair(node, current.get_index());
      if (mocOf_.count(key) != 0) continue;  // a value reached twice before it was lowered
      const int id = lowerMoc(current);
      mocOf_[key] = id;
      if (node->get_output_size() != 1 || ov::is_type<ov::op::v0::Parameter>(node) || feedsResult(current))
        m[static_cast<size_t>(id)].keepsResultProducer = true;
    }
    return mocOf_.at(std::make_pair(value.get_node(), value.get_index()));
  }

  int lowerMoc(const OvValue& value) {
    const ov::Node* node = value.get_node();
    if (isExternal(node)) {
      MocNode p;
      p.kind = MocNode::Param;
      p.shape = value.get_partial_shape();
      p.et = value.get_element_type();
      p.pet = pluginElementType(value);
      p.stream = boundary_.count(node) != 0;
      return addMoc(std::move(p));
    }
    if (const auto* literal = ov::as_type<const ov::op::v0::Constant>(node)) return literalMoc(literal);
    std::vector<int> ins;
    bool allConstant = node->get_input_size() > 0;
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      ins.push_back(moc(node->input_value(i)));
      if (m[static_cast<size_t>(ins.back())].kind != MocNode::Const) allConstant = false;
    }
    const ov::PartialShape& shape = value.get_partial_shape();
    if (allConstant && !ov::pass::constant_folding_is_disabled(node)) {
      // ConstantFolding: a constant of the node's shape, known when the node's own evaluate gives one value for
      // every element. An elementwise node folds the scalars of its inputs' values; any other node folds only
      // scalar inputs.
      bool scalarInputs = true;
      for (int i : ins) scalarInputs = scalarInputs && scalarShape(m[static_cast<size_t>(i)].shape);
      std::shared_ptr<ov::op::v0::Constant> folded;
      if (shape.is_static() && (scalarInputs || elementwise(node))) folded = fold(value, ins);
      return valueMoc(value.get_element_type(), pluginElementType(value), shape,
                      folded == nullptr ? nullptr : oneValue(std::move(folded)));
    }
    if (ov::is_type<ov::op::v1::Select>(node)) {
      const int selected = collapseSelect(value, ins);
      if (selected >= 0) return selected;
    }
    MocNode op;
    op.shape = shape;
    op.et = value.get_element_type();
    op.pet = pluginElementType(value);
    op.members.push_back(node);
    op.nc = hasNoContraction(node);
    op.frb = hasRoundingBoundary(node);
    if (ov::is_type<ov::op::v0::Negative>(node)) {  // ConvertNegative
      defaults<ov::op::v1::Multiply>(&op);
      op.in = {ins[0], constantMoc(op.et, op.pet, ov::PartialShape{}, true, -1.0)};
      return opMoc(std::move(op));
    }
    if (ov::is_type<ov::op::v1::Add>(node)) {  // SubtractFusion
      for (int side = 1; side >= 0; --side) {
        int y = -1;
        if (!negLike(ins[static_cast<size_t>(side)], &y)) continue;
        const MocNode& negated = m[static_cast<size_t>(ins[static_cast<size_t>(side)])];
        op.nc = op.nc || negated.nc;
        op.frb = op.frb || negated.frb;
        return subtractMoc(std::move(op), ins[static_cast<size_t>(1 - side)], y);
      }
    }
    if (ov::is_type<ov::op::v1::Subtract>(node)) return subtractMoc(std::move(op), ins[0], ins[1]);
    op.type = &node->get_type_info();
    op.comparable = collector_.collect(node, &op.attrs);
    op.in = std::move(ins);
    return opMoc(std::move(op));
  }

  // SelectWithOneValueCondition (select_with_one_value_condition.cpp:35-97) over a boolean constant condition
  // whose elements all hold one value; -1 when the Select stays. A branch of the Select's static shape replaces
  // the Select, unless replace_output_update_name declines. A branch of another shape is broadcast to the Select's
  // shape: ConstantFolding folds the Broadcast of a constant branch, and the plugin keeps the Broadcast of any
  // other branch out of Snippets (transformation_pipeline.cpp:1456-1466), so the body stores that branch and reads
  // the broadcast value as a Parameter.
  int collapseSelect(const OvValue& value, const std::vector<int>& ins) {
    const MocNode& condition = m[static_cast<size_t>(ins[0])];
    if (condition.kind != MocNode::Const || !condition.constKnown || condition.et != ov::element::boolean) return -1;
    const ov::PartialShape& shape = value.get_partial_shape();
    if (!shape.is_static()) return -1;
    const size_t port = condition.constValue != 0.0 ? 1 : 2;
    const int branch = ins[port];
    if (value.get_node()->get_input_partial_shape(port).same_scheme(shape)) {
      if (feedsResult(value) && m[static_cast<size_t>(branch)].keepsResultProducer) return -1;
      return branch;
    }
    const MocNode& selected = m[static_cast<size_t>(branch)];
    if (selected.kind == MocNode::Const) {
      // Copied first: constantMoc may grow `m`, which `selected` refers into.
      const ov::element::Type et = selected.et;
      const ov::element::Type pet = selected.pet;
      const bool known = selected.constKnown;
      const double v = selected.constValue;
      std::shared_ptr<ov::op::v0::Constant> one = selected.constant;
      return constantMoc(et, pet, shape, known, v, std::move(one));
    }
    MocNode p;
    p.kind = MocNode::Param;
    p.shape = shape;
    p.et = value.get_element_type();
    p.pet = pluginElementType(value);
    broadcastReads_.push_back(branch);
    return addMoc(std::move(p));
  }

  // Subtract(a, b) after SubtractFusion; ConvertSubtractWithConstant turns a constant subtrahend into an Add.
  int subtractMoc(MocNode op, int a, int b) {
    const MocNode& subtrahend = m[static_cast<size_t>(b)];
    if (subtrahend.kind == MocNode::Const && subtrahend.et.is_signed()) {
      // Copied first: constantMoc may grow `m`, which `subtrahend` refers into.
      const ov::element::Type et = subtrahend.et;
      const ov::element::Type pet = subtrahend.pet;
      const ov::PartialShape shape = subtrahend.shape;
      const bool known = subtrahend.constKnown;
      const double value = subtrahend.constValue;
      const int negated = constantMoc(et, pet, shape, known, -value);
      defaults<ov::op::v1::Add>(&op);
      op.in = {a, negated};
      return opMoc(std::move(op));
    }
    defaults<ov::op::v1::Subtract>(&op);
    op.in = {a, b};
    return opMoc(std::move(op));
  }

  // ---- The Snippets body ----
  int make(ExprKind kind, int owner, std::vector<int> in, ov::PartialShape shape) {
    BodyExpr e;
    e.kind = kind;
    e.owner = owner;
    e.in = std::move(in);
    e.shape = std::move(shape);
    x.push_back(std::move(e));
    return static_cast<int>(x.size()) - 1;
  }

  // ---- PropagatePrecision's edits ----
  // Expression `e` reads `source` at `port`.
  void setInput(int e, size_t port, int source) {
    const int old = x[static_cast<size_t>(e)].in[port];
    if (old == source) return;
    std::vector<std::pair<int, int>>& list = readers_[static_cast<size_t>(old)];
    const auto at = std::find(list.begin(), list.end(), std::make_pair(e, static_cast<int>(port)));
    if (at != list.end()) list.erase(at);
    readers_[static_cast<size_t>(source)].push_back({e, static_cast<int>(port)});
    x[static_cast<size_t>(e)].in[port] = source;
  }

  // A ConvertSaturation of `source` to `type`; its reader is wired by the caller.
  int saturate(int source, const ov::element::Type& type, int owner) {
    ov::PartialShape shape = x[static_cast<size_t>(source)].shape;
    const int id = make(ExprKind::Op, owner, {source}, std::move(shape));
    x[static_cast<size_t>(id)].et = type;
    x[static_cast<size_t>(id)].convert = BodyConvert::Saturation;
    readers_.emplace_back();
    readers_[static_cast<size_t>(source)].push_back({id, 0});
    return id;
  }

  // What `consumer` reads at a port holding `source` once that port needs `type` (propagate_precision.cpp:112-164).
  // A constant's convert folds into a constant of `type` (common/snippets/src/op/subgraph.cpp:485), a Scalar per
  // reader as before. A producer that is not a ConvertSaturation shares one convert per type among its readers
  // (find_convert, :101-128); a ConvertSaturation producer is read through, or converted again from its input or from
  // itself for this port alone (:139-163).
  int convertInput(int consumer, int source, const ov::element::Type& type) {
    const BodyExpr& s = x[static_cast<size_t>(source)];
    if (s.kind == ExprKind::Const) {
      const auto key = std::make_pair(source, static_cast<int>(static_cast<ov::element::Type_t>(type)));
      const auto found = foldedConstants_.find(key);
      if (found != foldedConstants_.end()) return found->second;
      const int owner = s.owner;
      const int id = make(ExprKind::Const, owner, {}, ov::PartialShape{});
      x[static_cast<size_t>(id)].et = type;
      readers_.emplace_back();
      foldedConstants_.emplace(key, id);
      return id;
    }
    if (s.convert != BodyConvert::Saturation) {
      for (const auto& reader : readers_[static_cast<size_t>(source)]) {
        const BodyExpr& r = x[static_cast<size_t>(reader.first)];
        if (r.convert == BodyConvert::Saturation && r.et == type) return reader.first;
      }
      const int owner = s.kind == ExprKind::Op ? s.owner : -1;
      return saturate(source, type, owner);
    }
    const int input = s.in[0];
    const ov::element::Type before = x[static_cast<size_t>(input)].et;
    const ov::element::Type after = s.et;
    const int owner = x[static_cast<size_t>(consumer)].owner;
    if (canBeRemoved(before, after, type)) return input;
    if (canBeFused(after, type)) return saturate(input, type, owner);
    return saturate(source, type, owner);
  }

  // Whether ConvertPrecision or EliminateConvert drops the Convert `n` stands for (convertEliminatedBeforeSnippets).
  static bool convertEliminated(const MocNode& n) { return convertEliminatedBeforeSnippets(n.members.front()); }

  // Power(x, c) that ConvertPowerToPowerStatic makes unary: the exponent is a Scalar.
  bool powerStatic(const MocNode& n) const {
    if (n.type != &ov::op::v1::Power::get_type_info_static()) return false;
    const MocNode& exponent = m[static_cast<size_t>(n.in[1])];
    return exponent.kind == MocNode::Const && scalarShape(exponent.shape);
  }

  // The body expression of MOC node `root`. Each node reads its operands in order, each right after the operand's
  // own expressions are made, from an explicit stack: a slot's dependency chain can be deeper than a thread's
  // stack holds.
  int snip(int root) {
    auto found = snipOf_.find(root);
    if (found != snipOf_.end()) return found->second;
    struct Pending {
      int node;
      std::vector<int> operands;
      size_t next;
      std::vector<int> reads;
    };
    auto pending = [this](int node) {
      const MocNode& n = m[static_cast<size_t>(node)];
      Pending p{node, {}, 0, {}};
      if (n.kind == MocNode::Op) p.operands = powerStatic(n) ? std::vector<int>{n.in[0]} : n.in;
      return p;
    };
    std::vector<Pending> stack;
    stack.push_back(pending(root));
    while (!stack.empty()) {
      Pending& top = stack.back();
      if (top.next < top.operands.size()) {
        const int operand = top.operands[top.next];
        auto done = snipOf_.find(operand);
        if (done == snipOf_.end()) {
          stack.push_back(pending(operand));  // `top` is not used past this push
          continue;
        }
        top.reads.push_back(done->second);
        ++top.next;
        continue;
      }
      const int id = lowerSnip(top.node, top.reads);
      snipOf_[top.node] = id;
      stack.pop_back();
    }
    return snipOf_.at(root);
  }

  // The expressions of MOC node `node` over `reads`, what it reads at each operand snip() visits. `m` is not resized
  // while the body is built, so `n` stays valid.
  int lowerSnip(int node, const std::vector<int>& reads) {
    const MocNode& n = m[static_cast<size_t>(node)];
    if (n.kind == MocNode::Const && scalarShape(n.shape)) {
      const int id = make(ExprKind::Const, node, {}, ov::PartialShape{});
      x[static_cast<size_t>(id)].et = n.pet;
      return id;
    }
    if (n.kind != MocNode::Op) {  // a Parameter, or a constant of more than one element
      int id = make(ExprKind::Param, node, {}, n.shape);
      x[static_cast<size_t>(id)].stream = n.stream;
      x[static_cast<size_t>(id)].et = n.pet;
      if (rankKnown_ && n.shape.rank().is_static() && static_cast<size_t>(n.shape.rank().get_length()) < rank_) {
        id = make(ExprKind::RankNorm, node, {id}, n.shape);
        x[static_cast<size_t>(id)].et = n.pet;
      }
      return id;
    }
    const bool convert = n.type == &ov::op::v0::Convert::get_type_info_static();
    if (convert && x[static_cast<size_t>(reads[0])].et == n.pet && convertEliminated(n)) return reads[0];
    auto op = [&](std::vector<int> in) {
      const int id = make(ExprKind::Op, node, std::move(in), n.shape);
      BodyExpr& e = x[static_cast<size_t>(id)];
      e.nc = n.nc;
      e.frb = n.frb;
      e.et = n.pet;
      e.type = n.type;
      e.convert = convert ? BodyConvert::Truncation : BodyConvert::None;
      e.relaxed = n.et == ov::element::boolean;
      return id;
    };
    if (n.type == &ov::op::v1::Subtract::get_type_info_static() && m[static_cast<size_t>(n.in[1])].et.is_signed()) {
      // ConvertSubtract: Add(a, Multiply(b, -1)), the Multiply an expression of its own.
      const int a = reads[0];
      const int b = reads[1];
      const int minusOne = make(ExprKind::Const, node, {}, ov::PartialShape{});
      x[static_cast<size_t>(minusOne)].et = n.pet;
      ov::PartialShape shape = x[static_cast<size_t>(b)].shape;
      const int negated = make(ExprKind::Op, node, {b, minusOne}, std::move(shape));
      BodyExpr& multiply = x[static_cast<size_t>(negated)];
      multiply.mul = true;
      multiply.nc = n.nc;
      multiply.frb = n.frb;
      multiply.et = n.pet;
      multiply.type = &ov::op::v1::Multiply::get_type_info_static();
      const int id = op({a, negated});
      x[static_cast<size_t>(id)].type = &ov::op::v1::Add::get_type_info_static();
      x[static_cast<size_t>(id)].add = true;
      return id;
    }
    if (powerStatic(n)) {
      const int id = op({reads[0]});
      x[static_cast<size_t>(id)].powerStatic = true;
      return id;
    }
    const int id = op(reads);
    x[static_cast<size_t>(id)].mul = n.type == &ov::op::v1::Multiply::get_type_info_static();
    x[static_cast<size_t>(id)].add = n.type == &ov::op::v1::Add::get_type_info_static();
    return id;
  }
};

// One LinearIR expression after InsertLoadStore, MoveScalarToConsumer and InsertBroadcastMove.
struct LirUnit {
  enum Type : uint8_t { Load, BLoad, Scalar, BM, Op, Store };
  Type type = Op;
  int expr = -1;                          // Op/Store: the expression; Load/BLoad: the Parameter; Scalar: the constant
  std::vector<int> in;                    // input units, per port
  std::vector<std::pair<int, int>> uses;  // (consumer unit, port)
  int64_t outLast = 1;                    // last dimension of the output
  int64_t inLast = 1;                     // Load/BLoad: last dimension of the Parameter (its one loop port)
  int scalarPorts = 0;                    // Scalar: the consumer ports reading it
  int seq = 0;                            // position in the loop body before ExtractLoopInvariants
  bool pre = false;                       // moved before the loop
  int pos = 0;
};

struct LiveInterval {
  int start = 0;
  int stop = 0;
  int unit = -1;  // -1: a slot boundary value
};

struct RegisterSimulation {
  size_t peak = 0;
  size_t pinned = 0;
  int overflowAt = -1;                   // where the live values first outnumber the pool; -1 when they never do
  std::vector<const ov::Node*> victims;  // the slot nodes to cut next
  std::vector<std::string> peakLive;     // describePeak: the values live at the first peak, by start
  std::string orderDescribed;            // describePeak: every LinearIR position, "#position unit; ..."
  std::string intervalsDescribed;        // describePeak: every interval by start, "[start, stop] unit -> #stop reader; ..."
  std::string resultsDescribed;          // describePeak: the body Results in list order, "R<index> stored value; ..."
};

// Register-sweep diagnostics only (ADR-0141): the name compileIslandModel gives each node of the model the plugin
// compiles -- nameModelNodesByPlace's (OpenVinoGraphBackend.cpp): get_type_info().name + "#" + the node's index in
// Model::get_ordered_ops(). sweepEmittedIsland builds it from ov::topological_sort over the same Results then
// Parameters that model is built from (Model::get_ordered_ops sorts its Results, sinks and Parameters with the same
// sorter), before compileIslandModel renames them, so a sweep line and the plugin's assign_registers refusal name a
// node alike. Installed only while COMPILE diagnostics are enabled; null otherwise.
struct SweepPlaceNames {
  std::unordered_map<const ov::Node*, std::string> byNode;
  std::string listed;    // every name in island order, comma-joined, as OPENVINO_MODEL_NODE_NAMES lists the model's
  size_t count = 0;
  bool emitted = false;  // the list goes out once per island, at its first group within one register of the pool
};
thread_local SweepPlaceNames* sweepPlaceNames = nullptr;

// A node's name in a register-sweep line: its place name while sweepEmittedIsland installed them, its friendly name
// otherwise. A node the island order does not hold says so, since no place name of it would be the plugin's.
std::string sweepNodeName(const ov::Node* node) {
  if (sweepPlaceNames == nullptr) return node->get_friendly_name();
  const auto found = sweepPlaceNames->byNode.find(node);
  if (found != sweepPlaceNames->byNode.end()) return found->second;
  return node->get_friendly_name() + "(not in the island order)";
}

// One register-sweep diagnostic text, whole, in numbered parts that each fit a DSP_DIAG message with the head (the
// "[part i/n]" form diagRefusedModelParts uses); concatenating parts 1..n of one head recovers the text.
void diagSweepParts(const std::string& head, const std::string& text) {
  constexpr size_t kPart = 384;
  const size_t parts = text.empty() ? 1 : (text.size() + kPart - 1) / kPart;
  for (size_t part = 0; part < parts; ++part) {
    const std::string piece = text.substr(part * kPart, kPart);
    DSP_DIAG(COMPILE, "OPENVINO_REGISTER_SWEEP %s [part %zu/%zu]: %s", head.c_str(), part + 1, parts, piece.c_str());
  }
}

// The body the plugin lowers from the slot with the `external` nodes (cut, fenced, other groups) left out, its
// LinearIR, and the vector registers that LinearIR holds live at once. At most `charges` nodes are charged with
// victims. `readers` are the external nodes whose inputs the body may store, in the slot's producer-first creation
// order (the order the island emits the values the body stores in); see markOpenVinoRegisterPressureCuts for which
// external nodes that list may leave out.
RegisterSimulation simulate(const NodeSet& boundary, const std::vector<OvValue>& outputs,
                            const ExternalNodes& external, const std::vector<const ov::Node*>& readers, size_t pool,
                            size_t charges, bool describePeak = false, bool lastResultFirst = false) {
  RegisterSimulation sim;
  bool rankKnown = true;
  size_t rank = 0;
  for (const OvValue& value : outputs) {
    const ov::PartialShape& shape = value.get_partial_shape();
    if (shape.rank().is_dynamic()) {
      rankKnown = false;
      break;
    }
    rank = std::max(rank, static_cast<size_t>(shape.rank().get_length()));
  }

  SlotBody body(boundary, external, rank, rankKnown);
  for (const OvValue& value : outputs) body.addResult(value);
  for (const ov::Node* node : readers)
    for (size_t i = 0; i < node->get_input_size(); ++i) body.addResult(node->input_value(i));
  body.addBroadcastReads();
  if (body.results.empty()) return sim;
  body.propagatePrecision();
  body.fuseMulAdd();
  const std::vector<BodyExpr>& x = body.x;
  const size_t n = x.size();
  auto X = [&x](int e) -> const BodyExpr& { return x[static_cast<size_t>(e)]; };

  // The reachable expressions in LinearIR order: Parameters, then each Scalar inserted at std::next(last_param) in
  // LIFO order as LinearIR constructs (linear_ir.cpp:72-78), then each Result's tree from the first Result, post-order,
  // input 0 first. `built` records construction (get_ordered_ops) order for consumer sorting.
  std::vector<uint8_t> reach(n, 0);
  {
    std::vector<int> stack(body.results.begin(), body.results.end());
    while (!stack.empty()) {
      const int e = stack.back();
      stack.pop_back();
      if (reach[static_cast<size_t>(e)]) continue;
      reach[static_cast<size_t>(e)] = 1;
      for (int i : X(e).in) stack.push_back(i);
    }
  }
  std::vector<int> params;
  std::vector<int> scalars;
  std::vector<int> ops;
  std::vector<int> built(n, -1);
  int nextBuilt = 0;
  std::vector<uint8_t> placed(n, 0);
  for (size_t e = 0; e < n; ++e) {
    if (!reach[e]) continue;
    if (x[e].kind == ExprKind::Param) {
      params.push_back(static_cast<int>(e));
      built[e] = nextBuilt++;
      placed[e] = 1;
    }
  }
  // lastResultFirst=false visits the Results in list order, as LinearIR::get_ordered_ops does
  // (common/snippets/src/lowered/linear_ir.cpp:147-156 hands topological_sort the Results reversed, and its stack visits
  // R0 first). Passing lastResultFirst=true walks them in reverse list order for COMPILE comparison.
  for (size_t k = 0; k < body.results.size(); ++k) {
    const size_t r = lastResultFirst ? body.results.size() - 1 - k : k;
    struct Frame {
      int e;
      size_t next;
    };
    std::vector<Frame> stack{{body.results[r], 0}};
    while (!stack.empty()) {
      Frame& top = stack.back();  // re-read every iteration: a push may move the stack
      if (placed[static_cast<size_t>(top.e)]) {
        stack.pop_back();
        continue;
      }
      const std::vector<int>& in = X(top.e).in;
      if (top.next < in.size()) {
        const int operand = in[top.next++];
        if (!placed[static_cast<size_t>(operand)]) stack.push_back({operand, 0});
        continue;
      }
      placed[static_cast<size_t>(top.e)] = 1;
      built[static_cast<size_t>(top.e)] = nextBuilt++;
      if (X(top.e).kind == ExprKind::Const)
        scalars.push_back(top.e);
      else
        ops.push_back(top.e);
      stack.pop_back();
    }
  }
  std::vector<int> order = std::move(params);
  order.insert(order.end(), scalars.rbegin(), scalars.rend());
  order.insert(order.end(), ops.begin(), ops.end());

  // Consumers in std::set<ExpressionPort> order (expression_port.cpp:73-77 as the compiler patch, patch_openvino.cmake,
  // leaves it): port index, then the Expression's creation order, which is construction order.
  std::vector<std::vector<std::pair<int, int>>> consumers(n);
  for (int e : order)
    for (size_t p = 0; p < X(e).in.size(); ++p)
      consumers[static_cast<size_t>(X(e).in[p])].push_back({e, static_cast<int>(p)});
  for (auto& list : consumers)
    std::sort(list.begin(), list.end(), [&built](const std::pair<int, int>& l, const std::pair<int, int>& r) {
      if (l.second != r.second) return l.second < r.second;
      return built[static_cast<size_t>(l.first)] < built[static_cast<size_t>(r.first)];
    });
  // MarkLoops excludes Parameter, Constant, Result, RankNormalization and Reshape (mark_loops.cpp:35-41), NOT
  // snippets::op::Scalar (ov::is_type<Constant> is false on op::Scalar).
  auto outsideLoops = [&X](int e) { return X(e).kind != ExprKind::Op && X(e).kind != ExprKind::Const; };

  // MarkLoops.
  struct Loop {
    std::vector<std::pair<int, int>> inputs;  // (expression, port) reading a value from outside the loop
    std::vector<int> outputs;                 // expressions read outside the loop
  };
  std::vector<Loop> loops;
  std::vector<int> loopOf(n, -1);
  for (size_t i = 0; i < order.size(); ++i) {
    if (outsideLoops(order[i])) continue;
    size_t j = i;
    while (j + 1 < order.size()) {
      const int next = order[j + 1];
      if (outsideLoops(next)) break;
      const std::vector<int>& in = X(next).in;
      if (std::find(in.begin(), in.end(), order[j]) == in.end()) break;
      ++j;
    }
    const int id = static_cast<int>(loops.size());
    loops.emplace_back();
    for (size_t k = i; k <= j; ++k) loopOf[static_cast<size_t>(order[k])] = id;
    for (size_t k = i; k <= j; ++k) {
      const int e = order[k];
      for (size_t p = 0; p < X(e).in.size(); ++p) {
        const int source = X(e).in[p];
        if (loopOf[static_cast<size_t>(source)] == id) continue;
        loops.back().inputs.push_back({e, static_cast<int>(p)});
      }
      for (const auto& c : consumers[static_cast<size_t>(e)])
        if (loopOf[static_cast<size_t>(c.first)] != id) {
          loops.back().outputs.push_back(e);
          break;
        }
    }
    i = j;
  }

  // FuseLoops. Every loop's expressions are one run of `lir`: MarkLoops makes runs, and a fusion moves one loop's
  // run next to the other's, so each loop keeps the two ends of its run. A fused loop's id resolves through
  // `joined` to the loop it joined. `lirRank` orders `lir`; a moved run takes ranks between its new neighbours.
  std::list<int> lir(order.begin(), order.end());
  std::vector<std::list<int>::iterator> runFirst(loops.size(), lir.end());
  std::vector<std::list<int>::iterator> runLast(loops.size(), lir.end());
  for (auto it = lir.begin(); it != lir.end(); ++it) {
    const int loop = loopOf[static_cast<size_t>(*it)];
    if (loop < 0) continue;
    if (runFirst[static_cast<size_t>(loop)] == lir.end()) runFirst[static_cast<size_t>(loop)] = it;
    runLast[static_cast<size_t>(loop)] = it;
  }
  std::vector<int> joined(loops.size());
  for (size_t l = 0; l < joined.size(); ++l) joined[l] = static_cast<int>(l);
  auto loopAt = [&joined, &loopOf](int e) {
    int loop = loopOf[static_cast<size_t>(e)];
    if (loop < 0) return -1;
    int root = loop;
    while (joined[static_cast<size_t>(root)] != root) root = joined[static_cast<size_t>(root)];
    while (joined[static_cast<size_t>(loop)] != root) {
      const int next = joined[static_cast<size_t>(loop)];
      joined[static_cast<size_t>(loop)] = root;
      loop = next;
    }
    return root;
  };
  constexpr int64_t kRankGap = int64_t{1} << 20;
  std::vector<int64_t> lirRank(n, 0);
  auto rankAll = [&]() {
    int64_t r = 0;
    for (int e : lir) {
      lirRank[static_cast<size_t>(e)] = r;
      r += kRankGap;
    }
  };
  rankAll();
  auto bounds = [&](int loop) {
    return std::make_pair(runFirst[static_cast<size_t>(loop)], runLast[static_cast<size_t>(loop)]);
  };
  auto fusePorts = [&](int upper, int lower) {
    std::vector<std::pair<int, int>> lowerInputs = loops[static_cast<size_t>(lower)].inputs;
    std::vector<int> kept;
    for (int out : loops[static_cast<size_t>(upper)].outputs) {
      bool outside = false;
      for (const auto& c : consumers[static_cast<size_t>(out)]) {
        auto it = std::find(lowerInputs.begin(), lowerInputs.end(), c);
        if (it != lowerInputs.end()) {
          lowerInputs.erase(it);
          continue;
        }
        if (loopAt(c.first) != upper) outside = true;
      }
      if (outside) kept.push_back(out);
    }
    Loop merged;
    merged.inputs = loops[static_cast<size_t>(upper)].inputs;
    merged.inputs.insert(merged.inputs.end(), lowerInputs.begin(), lowerInputs.end());
    merged.outputs = kept;
    merged.outputs.insert(merged.outputs.end(), loops[static_cast<size_t>(lower)].outputs.begin(),
                          loops[static_cast<size_t>(lower)].outputs.end());
    return merged;
  };
  // Moves the run [first, last] before `at`.
  auto moveRange = [&](std::list<int>::iterator first, std::list<int>::iterator last, std::list<int>::iterator at) {
    lir.splice(at, lir, first, std::next(last));
    int64_t count = 0;
    for (auto i = first; i != at; ++i) ++count;
    const bool head = first == lir.begin();
    const bool tail = at == lir.end();
    if (head && tail) return rankAll();
    const int64_t lo = head ? lirRank[static_cast<size_t>(*at)] - (count + 1) * kRankGap
                            : lirRank[static_cast<size_t>(*std::prev(first))];
    const int64_t hi = tail ? lo + (count + 1) * kRankGap : lirRank[static_cast<size_t>(*at)];
    if (hi - lo <= count) return rankAll();
    const int64_t step = (hi - lo) / (count + 1);
    int64_t r = lo;
    for (auto i = first; i != at; ++i) lirRank[static_cast<size_t>(*i)] = (r += step);
  };
  // A loop's check repeats only after a fusion: until one, every check of it finds the same.
  int fusions = 0;
  std::vector<int> checkedAt(loops.size(), -1);
  std::vector<uint8_t> fusedBefore(loops.size(), 0);
  for (auto it = lir.begin(); it != lir.end(); ++it) {
    const int current = loopAt(*it);
    if (outsideLoops(*it) || current < 0 || fusedBefore[static_cast<size_t>(current)]) continue;
    for (;;) {
      if (checkedAt[static_cast<size_t>(current)] == fusions) break;
      auto currentBounds = bounds(current);
      const auto inputs = loops[static_cast<size_t>(current)].inputs;
      bool fusedUp = false;
      for (size_t k = 0; !fusedUp && k < inputs.size(); ++k) {
        const int consumerExpr = inputs[k].first;
        const int parent = X(consumerExpr).in[static_cast<size_t>(inputs[k].second)];
        if (outsideLoops(parent)) continue;
        const int target = loopAt(parent);
        if (target < 0 || target == current) continue;
        // fuse_loops.cpp:143-158: every other consumer of the upper loop's outputs must sit in one of the two loops
        // or after the current loop; only the last consumer's verdict per output counts.
        const auto after = std::next(currentBounds.second);
        const bool followed = after != lir.end();
        const int64_t threshold = followed ? lirRank[static_cast<size_t>(*after)] : 0;
        bool allowed = true;
        for (size_t o = 0; o < loops[static_cast<size_t>(target)].outputs.size() && allowed; ++o) {
          for (const auto& c : consumers[static_cast<size_t>(loops[static_cast<size_t>(target)].outputs[o])]) {
            if (X(c.first).kind == ExprKind::Result || c.first == consumerExpr) continue;
            const int consumerLoop = loopAt(c.first);
            allowed = consumerLoop == target || consumerLoop == current ||
                      (followed && lirRank[static_cast<size_t>(c.first)] > threshold);
          }
        }
        if (!allowed) continue;
        const auto targetBounds = bounds(target);
        loops[static_cast<size_t>(current)] = fusePorts(target, current);
        joined[static_cast<size_t>(target)] = current;
        if (std::next(targetBounds.second) != currentBounds.first)
          moveRange(targetBounds.first, targetBounds.second, currentBounds.first);
        runFirst[static_cast<size_t>(current)] = targetBounds.first;
        ++fusions;
        fusedUp = true;
        fusedBefore[static_cast<size_t>(current)] = 1;
      }
      if (fusedUp && inputs != loops[static_cast<size_t>(current)].inputs) continue;
      currentBounds = bounds(current);
      bool fusedDown = false;
      const auto outputs = loops[static_cast<size_t>(current)].outputs;
      for (size_t o = 0; !fusedDown && o < outputs.size(); ++o) {
        const int out = outputs[o];
        for (const auto& c : consumers[static_cast<size_t>(out)]) {
          if (outsideLoops(c.first)) continue;
          const int target = loopAt(c.first);
          if (target < 0 || target == current) continue;
          bool allowed = true;
          for (size_t k = 0; k < loops[static_cast<size_t>(target)].inputs.size() && allowed; ++k) {
            const auto& port = loops[static_cast<size_t>(target)].inputs[k];
            const int parent = X(port.first).in[static_cast<size_t>(port.second)];
            if (X(parent).kind == ExprKind::Param || parent == out) continue;
            allowed = loopAt(parent) == current ||
                      lirRank[static_cast<size_t>(parent)] < lirRank[static_cast<size_t>(*currentBounds.first)];
          }
          if (!allowed) continue;
          const auto targetBounds = bounds(target);
          loops[static_cast<size_t>(current)] = fusePorts(current, target);
          joined[static_cast<size_t>(target)] = current;
          if (std::next(currentBounds.second) != targetBounds.first)
            moveRange(targetBounds.first, targetBounds.second, std::next(currentBounds.second));
          runLast[static_cast<size_t>(current)] = targetBounds.second;
          ++fusions;
          fusedDown = true;
          fusedBefore[static_cast<size_t>(current)] = 1;
          break;
        }
      }
      if (!fusedDown) {
        checkedAt[static_cast<size_t>(current)] = fusions;
        break;
      }
    }
  }
  for (size_t e = 0; e < n; ++e) loopOf[e] = loopAt(static_cast<int>(e));

  // InsertLoadStore, MoveScalarToConsumer, InsertBroadcastMove, LoadMoveBroadcastToBroadcastLoad.
  std::vector<int> lirPos(n, -1);
  {
    int k = 0;
    for (int e : lir) lirPos[static_cast<size_t>(e)] = k++;
  }
  auto paramOf = [&X](int e) {
    while (X(e).kind == ExprKind::RankNorm) e = X(e).in[0];
    return e;
  };
  std::vector<int> resultUses(n, 0);
  for (int r : body.results) ++resultUses[static_cast<size_t>(X(r).in[0])];
  std::vector<LirUnit> u;
  auto unit = [&u](LirUnit::Type type, int expr, std::vector<int> in, int64_t outLast) {
    LirUnit w;
    w.type = type;
    w.expr = expr;
    w.in = std::move(in);
    w.outLast = outLast;
    u.push_back(std::move(w));
    return static_cast<int>(u.size()) - 1;
  };
  std::vector<int> opUnit(n, -1);
  std::vector<int> seq;
  std::map<std::pair<int, int>, int> loadOfPort;
  std::unordered_map<int, int> scalarUnit;
  for (int e : lir) {
    if (X(e).kind != ExprKind::Op) continue;
    const BodyExpr& ex = X(e);
    int64_t maxLast = 0;
    for (int s : ex.in) maxLast = std::max(maxLast, lastDim(X(s).shape));
    const bool canBroadcast = ex.in.size() >= 2 && maxLast > 0;
    std::vector<int> inUnits(ex.in.size(), -1);
    std::vector<std::pair<int, int>> loads;
    std::vector<int> scalars, moves;
    for (size_t p = 0; p < ex.in.size(); ++p) {
      const int s = ex.in[p];
      const ExprKind kind = X(s).kind;
      const int64_t last = lastDim(X(s).shape);
      const bool broadcast = canBroadcast && kind != ExprKind::Const && last >= 0 && last != maxLast;
      int w;
      if (kind == ExprKind::Param || kind == ExprKind::RankNorm) {
        const int param = paramOf(s);
        w = unit(broadcast ? LirUnit::BLoad : LirUnit::Load, param, {}, broadcast ? maxLast : last);
        u[static_cast<size_t>(w)].inLast = last;
        loads.push_back({lirPos[static_cast<size_t>(param)], w});
        loadOfPort[{e, static_cast<int>(p)}] = w;
      } else if (kind == ExprKind::Const) {
        auto it = scalarUnit.find(s);
        if (it == scalarUnit.end()) {
          w = unit(LirUnit::Scalar, s, {}, 1);
          scalarUnit[s] = w;
          scalars.push_back(w);
        } else {
          w = it->second;
        }
        ++u[static_cast<size_t>(w)].scalarPorts;
      } else {
        w = opUnit[static_cast<size_t>(s)];
        if (w < 0) THROW_EXCEPTION("OpenVINO register sweep: an expression precedes its producer in the simulated LinearIR");
        if (broadcast) {
          const int b = unit(LirUnit::BM, -1, {w}, maxLast);
          u[static_cast<size_t>(w)].uses.push_back({b, 0});
          moves.push_back(b);
          w = b;
        }
      }
      inUnits[p] = w;
    }
    std::stable_sort(loads.begin(), loads.end());
    for (const auto& l : loads) seq.push_back(l.second);
    for (int s : scalars) seq.push_back(s);
    for (int b : moves) seq.push_back(b);
    const int op = unit(LirUnit::Op, e, inUnits, lastDim(ex.shape));
    for (size_t p = 0; p < inUnits.size(); ++p) u[static_cast<size_t>(inUnits[p])].uses.push_back({op, static_cast<int>(p)});
    seq.push_back(op);
    opUnit[static_cast<size_t>(e)] = op;
    for (int r = 0; r < resultUses[static_cast<size_t>(e)]; ++r) {
      const int store = unit(LirUnit::Store, e, {op}, lastDim(ex.shape));
      u[static_cast<size_t>(op)].uses.push_back({store, 0});
      seq.push_back(store);
    }
  }
  for (size_t i = 0; i < seq.size(); ++i) u[static_cast<size_t>(seq[i])].seq = static_cast<int>(i);

  // ExtractLoopInvariants over the loop-input ports, in the order FuseLoops left them: each step extracts the
  // first unit in that order that is applicable, and the ports of its consumers left in the loop take its place.
  // A unit becomes applicable only when a port of it is added, so the applicable units wait in an ordered set
  // keyed by the rank of their first port; ranks keep gaps for the ports a step adds.
  std::vector<int> preOrder;
  if (rankKnown) {
    struct Port {
      int unit;
      int port;
      int64_t rank;
    };
    constexpr int64_t kPortGap = int64_t{1} << 20;
    std::list<Port> ports;
    std::set<int> seenLoops;
    for (int e : lir) {
      const int loop = loopOf[static_cast<size_t>(e)];
      if (loop < 0 || !seenLoops.insert(loop).second) continue;
      for (const auto& port : loops[static_cast<size_t>(loop)].inputs) {
        auto it = loadOfPort.find(port);
        if (it != loadOfPort.end()) ports.push_back({it->second, 0, 0});
      }
    }
    std::vector<std::vector<std::list<Port>::iterator>> portsOf(u.size());
    std::unordered_map<int64_t, int> listedPorts;  // (unit, port) -> its entries
    auto key = [](int w, int p) {
      return (static_cast<int64_t>(w) << 32) | static_cast<int64_t>(static_cast<uint32_t>(p));
    };
    auto listed = [&listedPorts, &key](int w, int p) {
      auto it = listedPorts.find(key(w, p));
      return it != listedPorts.end() && it->second > 0;
    };
    std::vector<int64_t> firstRank(u.size(), std::numeric_limits<int64_t>::max());
    std::set<std::pair<int64_t, int>> ready;  // (rank of its first port, unit), for the applicable units
    std::vector<uint8_t> isReady(u.size(), 0);
    auto lowerFirstRank = [&](int id, int64_t rank) {
      int64_t& first = firstRank[static_cast<size_t>(id)];
      if (rank >= first) return;
      if (isReady[static_cast<size_t>(id)]) {
        ready.erase({first, id});
        ready.insert({rank, id});
      }
      first = rank;
    };
    auto rankPorts = [&]() {
      std::fill(firstRank.begin(), firstRank.end(), std::numeric_limits<int64_t>::max());
      int64_t r = 0;
      for (Port& p : ports) {
        p.rank = r;
        r += kPortGap;
        firstRank[static_cast<size_t>(p.unit)] = std::min(firstRank[static_cast<size_t>(p.unit)], p.rank);
      }
      std::set<std::pair<int64_t, int>> rekeyed;
      for (const auto& entry : ready) rekeyed.insert({firstRank[static_cast<size_t>(entry.second)], entry.second});
      ready.swap(rekeyed);
    };
    for (auto it = ports.begin(); it != ports.end(); ++it) {
      portsOf[static_cast<size_t>(it->unit)].push_back(it);
      ++listedPorts[key(it->unit, it->port)];
    }
    rankPorts();
    auto applicable = [&](int id) {
      const LirUnit& w = u[static_cast<size_t>(id)];
      if (w.pre || w.type == LirUnit::Scalar) return false;
      if (w.type == LirUnit::Load || w.type == LirUnit::BLoad) return listed(id, 0) && w.inLast == 1;
      if (w.in.empty()) return false;
      for (size_t p = 0; p < w.in.size(); ++p) {
        const LirUnit& s = u[static_cast<size_t>(w.in[p])];
        if (s.type == LirUnit::Scalar && s.scalarPorts == 1) continue;
        if (!listed(id, static_cast<int>(p)) || s.outLast != 1) return false;
      }
      return true;
    };
    auto admit = [&](int id) {
      if (isReady[static_cast<size_t>(id)] || !applicable(id)) return;
      isReady[static_cast<size_t>(id)] = 1;
      ready.insert({firstRank[static_cast<size_t>(id)], id});
    };
    for (size_t id = 0; id < u.size(); ++id)
      if (!portsOf[id].empty()) admit(static_cast<int>(id));
    auto extract = [&](int id) {
      for (int s : u[static_cast<size_t>(id)].in)
        if (u[static_cast<size_t>(s)].type == LirUnit::Scalar && !u[static_cast<size_t>(s)].pre) {
          u[static_cast<size_t>(s)].pre = true;
          preOrder.push_back(s);
        }
      LirUnit& w = u[static_cast<size_t>(id)];
      w.pre = true;
      preOrder.push_back(id);
      std::vector<std::pair<int, int>> fresh;
      for (const auto& use : w.uses)
        if (!u[static_cast<size_t>(use.first)].pre) fresh.push_back(use);
      std::stable_sort(fresh.begin(), fresh.end(), [&u](const std::pair<int, int>& l, const std::pair<int, int>& r) {
        if (l.second != r.second) return l.second < r.second;
        return u[static_cast<size_t>(l.first)].seq < u[static_cast<size_t>(r.first)].seq;
      });
      // The fresh ports go where the unit's first port was: before the first port after it of another unit.
      std::vector<std::list<Port>::iterator>& own = portsOf[static_cast<size_t>(id)];
      auto first = own.front();
      for (auto entry : own)
        if (entry->rank < first->rank) first = entry;
      auto anchor = first;
      while (anchor != ports.end() && anchor->unit == id) ++anchor;
      for (auto entry : own) {
        --listedPorts[key(entry->unit, entry->port)];
        ports.erase(entry);
      }
      own.clear();
      if (fresh.empty()) return;
      const int64_t count = static_cast<int64_t>(fresh.size());
      const bool head = anchor == ports.begin();
      const bool tail = anchor == ports.end();
      const int64_t lo = head ? (tail ? 0 : anchor->rank - (count + 1) * kPortGap) : std::prev(anchor)->rank;
      const int64_t hi = tail ? lo + (count + 1) * kPortGap : anchor->rank;
      const bool spaced = hi - lo > count;
      const int64_t step = spaced ? (hi - lo) / (count + 1) : 0;
      int64_t r = lo;
      for (const auto& use : fresh) {
        auto entry = ports.insert(anchor, Port{use.first, use.second, r += step});
        portsOf[static_cast<size_t>(use.first)].push_back(entry);
        ++listedPorts[key(use.first, use.second)];
        if (spaced) lowerFirstRank(use.first, entry->rank);
      }
      if (!spaced) rankPorts();
      for (const auto& use : fresh) admit(use.first);
    };
    while (!ready.empty()) {
      const int id = ready.begin()->second;
      ready.erase(ready.begin());
      isReady[static_cast<size_t>(id)] = 0;
      extract(id);
    }
  }

  // FuseLoadStoreConvert (plugins/intel_cpu/src/transformations/snippets/x64/pass/lowered/
  // fuse_load_store_and_convert.cpp:26-148, after InsertLoops: nodes/subgraph.cpp:691-693, so after
  // ExtractLoopInvariants). A convert to f32 or i32 whose input is a Load only it reads becomes a LoadConvert; failing
  // that, a convert of an f32 or i32 value that only a Store reads becomes a StoreConvert. The fused expression stands
  // where the last one it replaces stood (linear_ir.cpp:452-463), and the pair holds one register.
  std::vector<uint8_t> fusedAway(u.size(), 0);  // units whose register the fusion takes away
  std::vector<int> storedBy(u.size(), -1);      // a convert fused into a Store: that Store
  auto wide32 = [](const ov::element::Type& t) { return t == ov::element::f32 || t == ov::element::i32; };
  for (size_t id = 0; id < u.size(); ++id) {
    const LirUnit& w = u[id];
    if (w.type != LirUnit::Op || X(w.expr).convert == BodyConvert::None || w.in.size() != 1) continue;
    const LirUnit& source = u[static_cast<size_t>(w.in[0])];
    if (wide32(X(w.expr).et) && source.type == LirUnit::Load && source.uses.size() == 1 && source.pre == w.pre) {
      fusedAway[static_cast<size_t>(w.in[0])] = 1;
      continue;
    }
    if (!wide32(X(X(w.expr).in[0]).et) || w.uses.size() != 1) continue;
    const int store = w.uses.front().first;
    if (u[static_cast<size_t>(store)].type != LirUnit::Store || u[static_cast<size_t>(store)].pre != w.pre) continue;
    fusedAway[id] = 1;
    storedBy[id] = store;
  }

  // Positions and live intervals.
  int pos = 0;
  for (int id : preOrder) u[static_cast<size_t>(id)].pos = ++pos;
  const int loopStart = pos + 1;
  for (int id : seq)
    if (!u[static_cast<size_t>(id)].pre) u[static_cast<size_t>(id)].pos = ++pos;
  const int loopEnd = pos + 1;
  auto stopOf = [&](const LirUnit& w) {
    int stop = w.pos;
    for (const auto& use : w.uses) {
      const int fusedStore = storedBy[static_cast<size_t>(use.first)];
      const LirUnit& c = u[static_cast<size_t>(fusedStore >= 0 ? fusedStore : use.first)];
      stop = std::max(stop, (w.pre && !c.pre) ? loopEnd : c.pos);
    }
    return stop;
  };
  std::vector<LiveInterval> intervals;
  std::map<int, int> streamStop;
  for (size_t id = 0; id < u.size(); ++id) {
    const LirUnit& w = u[id];
    if (w.type == LirUnit::Store) continue;
    const int stop = stopOf(w);
    if (w.type == LirUnit::Load && !w.pre && X(w.expr).stream) {
      // A slot boundary value: one register from the loop start through its last read, plus a Load for each further
      // port one consumer reads it on.
      streamStop[w.expr] = std::max(streamStop[w.expr], stop);
      const LirUnit& consumer = u[static_cast<size_t>(w.uses.front().first)];
      bool repeat = false;
      for (size_t p = 0; p < static_cast<size_t>(w.uses.front().second); ++p) {
        const LirUnit& other = u[static_cast<size_t>(consumer.in[p])];
        if (other.type == LirUnit::Load && other.expr == w.expr) repeat = true;
      }
      if (!repeat) continue;
    }
    if (fusedAway[id]) continue;
    intervals.push_back({w.pos, stop, static_cast<int>(id)});
    if (w.pre && stop == loopEnd) ++sim.pinned;
  }
  for (const auto& s : streamStop) intervals.push_back({loopStart, s.second, -1});

  // AssignRegisters' linear scan (assign_registers.cpp:167-203): an interval expires once its stop precedes the
  // next start.
  std::vector<size_t> byStart(intervals.size());
  for (size_t i = 0; i < byStart.size(); ++i) byStart[i] = i;
  std::stable_sort(byStart.begin(), byStart.end(),
                   [&intervals](size_t l, size_t r) { return intervals[l].start < intervals[r].start; });
  std::multiset<int> active;
  size_t peakAt = 0;  // the byStart index where the live values first reach the peak
  for (size_t k = 0; k < byStart.size(); ++k) {
    const size_t i = byStart[k];
    while (!active.empty() && *active.begin() < intervals[i].start) active.erase(active.begin());
    active.insert(intervals[i].stop);
    if (active.size() > sim.peak) {
      sim.peak = active.size();
      peakAt = k;
    }
    if (sim.overflowAt < 0 && active.size() > pool) sim.overflowAt = intervals[i].start;
  }

  // The values live at the first peak, each as `#position expression -> #position its last reader`, named like the
  // plugin's assign_registers refusal (patch_openvino.cmake) so the two lists diff by node name. Positions count this
  // simulation's units (no Parameters, Results or loop markers), not OpenVINO's expressions.
  if (describePeak && sim.peak != 0) {
    std::vector<int> unitAt(static_cast<size_t>(loopEnd) + 1, -1);
    for (size_t id = 0; id < u.size(); ++id)
      if (u[id].pos > 0 && u[id].pos < loopEnd) unitAt[static_cast<size_t>(u[id].pos)] = static_cast<int>(id);
    std::function<std::string(int)> exprName = [&](int e) -> std::string {
      const BodyExpr& b = X(e);
      if (b.convert == BodyConvert::Saturation)
        return "ConvertSaturation->" + b.et.get_type_name() + " (of " + exprName(b.in[0]) + ")";
      std::string text = b.type != nullptr                ? b.type->name
                         : b.kind == ExprKind::Param    ? "Parameter"
                         : b.kind == ExprKind::Const    ? "Constant"
                         : b.kind == ExprKind::RankNorm ? "RankNormalization"
                                                        : "Result";
      if (b.owner >= 0 && !body.m[static_cast<size_t>(b.owner)].members.empty()) {
        const std::vector<const ov::Node*>& members = body.m[static_cast<size_t>(b.owner)].members;
        text += "/" + sweepNodeName(members.front());
        if (members.size() > 1) text += "+" + std::to_string(members.size() - 1);
      }
      return text;
    };
    auto unitName = [&](int id) -> std::string {
      const LirUnit& w = u[static_cast<size_t>(id)];
      switch (w.type) {
        case LirUnit::Load: return "Load(" + exprName(w.expr) + ")";
        case LirUnit::BLoad: return "BroadcastLoad(" + exprName(w.expr) + ")";
        case LirUnit::Scalar: return "Scalar(" + exprName(w.expr) + ")";
        case LirUnit::BM: return "BroadcastMove(" + exprName(u[static_cast<size_t>(w.in[0])].expr) + ")";
        case LirUnit::Store: return "Store(" + exprName(w.expr) + ")";
        case LirUnit::Op: break;
      }
      return exprName(w.expr);
    };
    auto positionName = [&](int position) -> std::string {
      const std::string at = "#" + std::to_string(position) + " ";
      if (position >= loopEnd) return at + "loop end";
      const int id = position > 0 ? unitAt[static_cast<size_t>(position)] : -1;
      return id < 0 ? at + "?" : at + unitName(id);
    };
    std::multimap<int, size_t> live;  // stop -> interval
    for (size_t k = 0; k <= peakAt; ++k) {
      const size_t i = byStart[k];
      while (!live.empty() && live.begin()->first < intervals[i].start) live.erase(live.begin());
      live.emplace(intervals[i].stop, i);
    }
    std::vector<size_t> held;
    for (const auto& entry : live) held.push_back(entry.second);
    std::sort(held.begin(), held.end(), [&intervals](size_t l, size_t r) {
      return std::make_pair(intervals[l].start, intervals[l].stop) < std::make_pair(intervals[r].start, intervals[r].stop);
    });
    for (size_t i : held) {
      const LiveInterval& value = intervals[i];
      const std::string start = value.unit < 0 ? "#" + std::to_string(value.start) + " slot boundary value"
                                               : positionName(value.start);
      sim.peakLive.push_back(start + " -> " + positionName(value.stop));
    }
    // The whole group, to find where its order first parts from the plugin's: every position, then every interval.
    for (int position = 1; position < loopEnd; ++position) {
      if (!sim.orderDescribed.empty()) sim.orderDescribed += "; ";
      sim.orderDescribed += positionName(position);
    }
    for (size_t k = 0; k < byStart.size(); ++k) {
      const LiveInterval& value = intervals[byStart[k]];
      if (!sim.intervalsDescribed.empty()) sim.intervalsDescribed += "; ";
      sim.intervalsDescribed += "[" + std::to_string(value.start) + ", " + std::to_string(value.stop) + "] " +
                                (value.unit < 0 ? std::string("slot boundary value") : unitName(value.unit)) + " -> " +
                                positionName(value.stop);
    }
    for (size_t r = 0; r < body.results.size(); ++r) {
      if (!sim.resultsDescribed.empty()) sim.resultsDescribed += "; ";
      sim.resultsDescribed += "R" + std::to_string(r) + " " + exprName(X(body.results[r]).in[0]);
    }
  }
  if (sim.overflowAt < 0) return sim;

  // The victims, charged in one more scan. A value that does not fit charges the node owning it (for a Load, Scalar
  // or BroadcastMove, its consumer's), else the first uncharged loop-body node at or after it; every slot node merged
  // into a charged node is a victim. Cutting a node takes its values out of the body, so a charged node's values
  // leave the scan, and a charge that frees no live register lets the value that did not fit go. The scan stops at
  // the `charges` limit. The caller simulates the cut slot again, so every value the scan let go is checked on the
  // next round.
  auto ownerOf = [&](int id) -> int {
    while (id >= 0 && u[static_cast<size_t>(id)].type != LirUnit::Op)
      id = u[static_cast<size_t>(id)].uses.empty() ? -1 : u[static_cast<size_t>(id)].uses.front().first;
    return id < 0 ? -1 : X(u[static_cast<size_t>(id)].expr).owner;
  };
  auto cuttable = [&body](int owner) { return owner >= 0 && !body.m[static_cast<size_t>(owner)].members.empty(); };
  std::vector<int> intervalOwner(intervals.size(), -1);
  std::unordered_map<int, std::vector<size_t>> intervalsOf;
  for (size_t i = 0; i < intervals.size(); ++i) {
    if (intervals[i].unit < 0) continue;
    intervalOwner[i] = ownerOf(intervals[i].unit);
    if (intervalOwner[i] >= 0) intervalsOf[intervalOwner[i]].push_back(i);
  }
  std::vector<std::pair<int, int>> bodyOps;  // (position, owner) of every cuttable loop-body node
  for (const LirUnit& w : u)
    if (w.type == LirUnit::Op && !w.pre && cuttable(X(w.expr).owner)) bodyOps.emplace_back(w.pos, X(w.expr).owner);
  std::sort(bodyOps.begin(), bodyOps.end());
  std::unordered_set<int> charged;
  std::set<std::pair<int, size_t>> live;  // (stop, interval)
  for (size_t i : byStart) {
    while (!live.empty() && live.begin()->first < intervals[i].start) live.erase(live.begin());
    if (intervalOwner[i] >= 0 && charged.count(intervalOwner[i]) != 0) continue;
    live.emplace(intervals[i].stop, i);
    if (live.size() <= pool) continue;
    int owner = cuttable(intervalOwner[i]) ? intervalOwner[i] : -1;
    if (owner < 0)
      for (auto at = std::lower_bound(bodyOps.begin(), bodyOps.end(),
                                      std::make_pair(intervals[i].start, std::numeric_limits<int>::min()));
           at != bodyOps.end(); ++at)
        if (charged.count(at->second) == 0) {
          owner = at->second;
          break;
        }
    if (owner < 0) break;
    charged.insert(owner);
    const auto& members = body.m[static_cast<size_t>(owner)].members;
    sim.victims.insert(sim.victims.end(), members.begin(), members.end());
    const size_t before = live.size();
    for (size_t j : intervalsOf[owner]) live.erase(std::make_pair(intervals[j].stop, j));
    if (live.size() == before) live.erase(std::make_pair(intervals[i].stop, i));
    if (charged.size() == charges) break;
  }
  return sim;
}

// The slot's own nodes, producers first; the walk stops at boundary nodes.
std::vector<const ov::Node*> slotNodes(const NodeSet& boundary, const std::vector<OvValue>& outputs) {
  std::vector<const ov::Node*> order;
  NodeSet done;
  struct Frame {
    const ov::Node* node;
    size_t next;
  };
  for (const OvValue& value : outputs) {
    if (boundary.count(value.get_node()) != 0 || done.count(value.get_node()) != 0) continue;
    std::vector<Frame> stack{{value.get_node(), 0}};
    while (!stack.empty()) {
      Frame& top = stack.back();  // re-read every iteration: a push may move the stack
      if (done.count(top.node) != 0) {
        stack.pop_back();
        continue;
      }
      if (top.next < top.node->get_input_size()) {
        const ov::Node* operand = top.node->get_input_node_ptr(top.next++);
        if (boundary.count(operand) == 0 && done.count(operand) == 0) stack.push_back({operand, 0});
        continue;
      }
      done.insert(top.node);
      order.push_back(top.node);
      stack.pop_back();
    }
  }
  return order;
}

// The nodes fenceOpenVinoSlotFromNeighbors marks: every output producer and every node reading a boundary value.
std::vector<const ov::Node*> fenceNodes(const NodeSet& boundary, const std::vector<OvValue>& outputs,
                                        const std::vector<const ov::Node*>& nodes) {
  NodeSet fenced;
  for (const OvValue& value : outputs)
    if (boundary.count(value.get_node()) == 0) fenced.insert(value.get_node());
  for (const ov::Node* node : nodes)
    for (size_t i = 0; i < node->get_input_size(); ++i)
      if (boundary.count(node->get_input_node_ptr(i)) != 0) fenced.insert(node);
  std::vector<const ov::Node*> ordered;
  for (const ov::Node* node : nodes)
    if (fenced.count(node) != 0) ordered.push_back(node);
  return ordered;
}

// The general-purpose registers the plugin gives Snippets for data pointers and loop work amounts
// (plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:1211-1229, TokenizationConfig).
size_t snippetsAvailableGprs() {
#if defined(OPENVINO_ARCH_ARM64)
  return 25;
#elif defined(OPENVINO_ARCH_X86_64)
  return 14;
#elif defined(OPENVINO_ARCH_RISCV64)
  return 23;
#else
  return 0;
#endif
}

// The Subgraphs the patched tokenize_node (common/snippets/src/utils/tokenization_utils.cpp:119-482, with
// patch_openvino.cmake's fusion-group and reachability hunks) builds over an island, node by node in
// Model::get_ordered_ops order (core/src/model.cpp:283-310: the Results, then the Parameters, as the roots of
// graph_util.hpp:226-272). The graph is the one TokenizeSnippets sees: a node ConstantFolding folds is a constant, a
// Convert ConvertPrecision or EliminateConvert drops is its input, and a node the tokenizer refuses
// (SnippetsTokenization) or the lane marked SkippedByPlugin stays a plugin node.
class TokenizerReplay {
 public:
  struct Body {
    std::vector<const ov::Node*> members;
    std::vector<OvValue> params;   // the values the body reads as Parameters, in tokenize_node's order
    std::vector<OvValue> outputs;  // the values the body stores as Results, in tokenize_node's order
    bool grouped = false;          // carries an ov::SnippetsFusionGroup
    int64_t group = 0;
    bool live = true;
  };

  TokenizerReplay(SnippetsTokenization& tokenizer, size_t gprs) : tokenizer_(tokenizer), gprs_(gprs) {}

  // The bodies over `order` (the island in get_ordered_ops order), tokenizing the candidates `admit` accepts; every
  // other node is a plugin node to them.
  std::vector<Body> run(const std::vector<const ov::Node*>& order, const std::function<bool(const ov::Node*)>& admit) {
    ensureOrderCache(order);
    bodies_.clear();
    owner_.clear();
    if (orderCacheReady_) {
      for (size_t i = 0; i < order.size(); ++i) {
        const ov::Node* node = order[i];
        if (staticCandidate_[i] && node->get_rt_info().count("SnippetsNodeType") == 0 && admit(node)) tokenize(node);
      }
    } else {
      for (const ov::Node* node : order)
        if (candidate(node) && admit(node)) tokenize(node);
    }
    std::vector<Body> live;
    for (Body& body : bodies_)
      if (body.live) live.push_back(std::move(body));
    return live;
  }

  // Incremental forward-causal replay for OpenVinoIslandTokenizer: advances committed prefix once in O(N)
  // across all slots of an island, and evaluates each candidate fusion group from committedPrefix_ onward
  // with an O(slot) undo log instead of re-tokenizing the entire island O(S * N) times.
  bool prepareIncremental(const std::vector<const ov::Node*>& order) {
    ensureOrderCache(order);
    bodies_.clear();
    owner_.clear();
    committedPrefix_ = 0;
    recordingUndo_ = false;
    undoBodyLimit_ = 0;
    undoDeadBodies_.clear();
    undoOwner_.clear();
    return orderCacheReady_ && allEdgesForward_;
  }

  int topoIndexOf(const ov::Node* node) const {
    const auto it = topoIdx_.find(node);
    return it == topoIdx_.end() ? -1 : it->second;
  }

  bool orderCacheReady() const { return orderCacheReady_; }

  bool isStaticCandidate(size_t idx) const {
    return idx < staticCandidate_.size() && staticCandidate_[idx] != 0;
  }

  // Exact O(|subset|) replay over a closed fusion-group subset (sorted topological indices):
  // when every decided candidate node carries a non-zero SnippetsFusionGroup, nodes of other
  // groups cannot merge with or affect cycle/output/register checks of `candidateGroup`.
  bool trySubset(const std::vector<size_t>& sortedIndices, const std::function<bool(const Body&)>& checkBody) {
    std::vector<Body> savedBodies;
    std::unordered_map<const ov::Node*, size_t> savedOwner;
    savedBodies.swap(bodies_);
    savedOwner.swap(owner_);
    const bool savedRecording = recordingUndo_;
    recordingUndo_ = false;
    struct RestoreGuard {
      TokenizerReplay* self;
      std::vector<Body>* savedBodies;
      std::unordered_map<const ov::Node*, size_t>* savedOwner;
      bool savedRecording;
      ~RestoreGuard() {
        self->bodies_.swap(*savedBodies);
        self->owner_.swap(*savedOwner);
        self->recordingUndo_ = savedRecording;
      }
    } guard{this, &savedBodies, &savedOwner, savedRecording};

    for (size_t i : sortedIndices) {
      if (!staticCandidate_[i]) continue;
      const ov::Node* node = cachedOrder_[i];
      if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
      tokenize(node);
    }
    for (const Body& body : bodies_) {
      if (!body.live) continue;
      if (!checkBody(body)) return false;
    }
    return true;
  }

  void advanceCommitted(size_t targetPrefix, const std::vector<uint8_t>& admittedMask) {
    const size_t limit = std::min(targetPrefix, cachedOrder_.size());
    while (committedPrefix_ < limit) {
      const size_t i = committedPrefix_++;
      if (!staticCandidate_[i] || !admittedMask[i]) continue;
      const ov::Node* node = cachedOrder_[i];
      if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
      tokenize(node);
    }
  }

  bool tryIncremental(const std::vector<uint8_t>& admittedMask, const std::vector<uint32_t>& slotStamp,
                      uint32_t activeStamp, const std::function<bool(const Body&)>& checkBody) {
    const size_t savedBodiesSize = bodies_.size();
    undoBodyLimit_ = savedBodiesSize;
    undoDeadBodies_.clear();
    undoOwner_.clear();
    recordingUndo_ = true;
    struct UndoGuard {
      TokenizerReplay* self;
      size_t savedBodiesSize;
      ~UndoGuard() {
        self->recordingUndo_ = false;
        self->bodies_.resize(savedBodiesSize);
        for (size_t b : self->undoDeadBodies_) self->bodies_[b].live = true;
        for (size_t k = self->undoOwner_.size(); k > 0; --k) {
          const OwnerUndo& entry = self->undoOwner_[k - 1];
          if (entry.hadPrev) self->owner_[entry.node] = entry.prevBody;
          else self->owner_.erase(entry.node);
        }
        self->undoDeadBodies_.clear();
        self->undoOwner_.clear();
      }
    } guard{this, savedBodiesSize};

    const size_t n = cachedOrder_.size();
    for (size_t i = committedPrefix_; i < n; ++i) {
      if (!staticCandidate_[i]) continue;
      if (!admittedMask[i] && slotStamp[i] != activeStamp) continue;
      const ov::Node* node = cachedOrder_[i];
      if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
      tokenize(node);
    }
    for (size_t b = savedBodiesSize; b < bodies_.size(); ++b) {
      if (!bodies_[b].live) continue;
      if (!checkBody(bodies_[b])) return false;
    }
    return true;
  }

  size_t countLiveIncremental(const std::vector<uint8_t>& admittedMask) {
    const size_t savedBodiesSize = bodies_.size();
    undoBodyLimit_ = savedBodiesSize;
    undoDeadBodies_.clear();
    undoOwner_.clear();
    recordingUndo_ = true;
    struct UndoGuard {
      TokenizerReplay* self;
      size_t savedBodiesSize;
      ~UndoGuard() {
        self->recordingUndo_ = false;
        self->bodies_.resize(savedBodiesSize);
        for (size_t b : self->undoDeadBodies_) self->bodies_[b].live = true;
        for (size_t k = self->undoOwner_.size(); k > 0; --k) {
          const OwnerUndo& entry = self->undoOwner_[k - 1];
          if (entry.hadPrev) self->owner_[entry.node] = entry.prevBody;
          else self->owner_.erase(entry.node);
        }
        self->undoDeadBodies_.clear();
        self->undoOwner_.clear();
      }
    } guard{this, savedBodiesSize};

    const size_t n = cachedOrder_.size();
    for (size_t i = committedPrefix_; i < n; ++i) {
      if (!staticCandidate_[i] || !admittedMask[i]) continue;
      const ov::Node* node = cachedOrder_[i];
      if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
      tokenize(node);
    }
    size_t liveCount = 0;
    for (const Body& body : bodies_) {
      if (body.live) ++liveCount;
    }
    return liveCount;
  }

  // The register demand of `body`: its members and the Converts the plugin drops between them and what they read;
  // every other producer but a constant is a body Parameter, and its outputs are the body Results in its order.
  RegisterSimulation simulateBody(const Body& body, size_t pool) {
    NodeSet inside(body.members.begin(), body.members.end());
    NodeSet inputs;
    for (const ov::Node* member : body.members) {
      for (size_t i = 0; i < member->get_input_size(); ++i) {
        const ov::Node* producer = member->get_input_node_ptr(i);
        while (inside.count(producer) == 0 && tokenizer_.dropsConvert(producer)) {
          inside.insert(producer);
          producer = producer->get_input_node_ptr(0);
        }
        if (inside.count(producer) == 0 && !constant(producer)) inputs.insert(producer);
      }
    }
    auto mergeWorst = [](RegisterSimulation& best, RegisterSimulation probe) {
      probe.peak = std::max(best.peak, probe.peak);
      probe.pinned = std::max(best.pinned, probe.pinned);
      if (probe.overflowAt >= 0 && best.overflowAt < 0) {
        best = std::move(probe);
      } else {
        best.peak = probe.peak;
        best.pinned = probe.pinned;
      }
    };
    RegisterSimulation sim = simulate(inputs, body.outputs, ExternalNodes(), {}, pool, 1);
    if (sim.overflowAt < 0 && body.outputs.size() > 1) {
      mergeWorst(sim, simulate(inputs, body.outputs, ExternalNodes(), {}, pool, 1, false, true));
    }
    // OpenVINO tokenization_utils.cpp iterates unordered_set<Node> input_subgraphs before
    // appending the merged node's output; also check reversed side-consumer order so the
    // sweep catches pointer-hash-sensitive multi-output bodies (e.g. zeta F32>F32).
    if (sim.overflowAt < 0 && body.outputs.size() > 2) {
      std::vector<OvValue> reordered = body.outputs;
      std::reverse(reordered.begin(), reordered.end() - 1);
      mergeWorst(sim, simulate(inputs, reordered, ExternalNodes(), {}, pool, 1));
      if (sim.overflowAt < 0) {
        mergeWorst(sim, simulate(inputs, reordered, ExternalNodes(), {}, pool, 1, false, true));
      }
    }
    return sim;
  }

 private:
  SnippetsTokenization& tokenizer_;
  size_t gprs_;
  std::vector<Body> bodies_;
  std::unordered_map<const ov::Node*, size_t> owner_;
  std::vector<const ov::Node*> cachedOrder_;
  std::unordered_map<const ov::Node*, int> topoIdx_;
  std::vector<std::vector<int>> adjProducers_;
  std::vector<uint8_t> staticCandidate_;
  std::vector<size_t> cachedResultReaders_;
  std::vector<uint32_t> visitStamp_;
  std::vector<uint32_t> mergedStamp_;
  std::vector<int> pendingIdx_;
  uint32_t currentVisitStamp_ = 0;
  uint32_t currentMergedStamp_ = 0;
  bool orderCacheReady_ = false;
  bool allEdgesForward_ = false;
  struct OwnerUndo {
    const ov::Node* node = nullptr;
    bool hadPrev = false;
    size_t prevBody = 0;
  };
  size_t committedPrefix_ = 0;
  bool recordingUndo_ = false;
  size_t undoBodyLimit_ = 0;
  std::vector<size_t> undoDeadBodies_;
  std::vector<OwnerUndo> undoOwner_;

  void setOwner(const ov::Node* node, size_t bodyIdx) {
    if (recordingUndo_) {
      const auto it = owner_.find(node);
      if (it == owner_.end()) {
        undoOwner_.push_back({node, false, 0});
      } else {
        undoOwner_.push_back({node, true, it->second});
      }
    }
    owner_[node] = bodyIdx;
  }

  void ensureOrderCache(const std::vector<const ov::Node*>& order) {
    if (orderCacheReady_ && cachedOrder_.size() == order.size() &&
        std::equal(cachedOrder_.begin(), cachedOrder_.end(), order.begin())) {
      return;
    }
    cachedOrder_ = order;
    const size_t n = order.size();
    topoIdx_.clear();
    topoIdx_.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) topoIdx_.emplace(order[i], static_cast<int>(i));
    staticCandidate_.assign(n, 0);
    cachedResultReaders_.assign(n, 0);
    adjProducers_.assign(n, {});
    visitStamp_.assign(n, 0);
    mergedStamp_.assign(n, 0);
    currentVisitStamp_ = 0;
    currentMergedStamp_ = 0;
    bool allInOrder = true;
    bool allForward = true;
    std::vector<const ov::Node*> producers;
    for (size_t i = 0; i < n; ++i) {
      const ov::Node* node = order[i];
      if (!ov::is_type_any_of<ov::op::v0::Constant, ov::op::v0::Parameter, ov::op::v0::Result>(node) &&
          !tokenizer_.foldsToConstant(node) && !tokenizer_.dropsConvert(node) && !tokenizer_.refuses(node)) {
        staticCandidate_[i] = 1;
      }
      cachedResultReaders_[i] = computeResultReaders(node);
      producers.clear();
      producersOf(node, producers);
      auto& adj = adjProducers_[i];
      adj.reserve(producers.size());
      for (const ov::Node* p : producers) {
        const auto it = topoIdx_.find(p);
        if (it == topoIdx_.end()) {
          allInOrder = false;
          allForward = false;
        } else {
          const int pIdx = it->second;
          if (pIdx >= static_cast<int>(i)) allForward = false;
          adj.push_back(pIdx);
        }
      }
    }
    orderCacheReady_ = true;
    allEdgesForward_ = allInOrder && allForward;
  }

  bool constant(const ov::Node* node) {
    return ov::is_type<ov::op::v0::Constant>(node) || tokenizer_.foldsToConstant(node);
  }

  // A node TokenizeSnippets visits (collapse_subgraph.cpp:274-290 and the plugin's callback): one the tokenizer takes,
  // that folding and ConvertPrecision leave in the graph, and that the lane did not mark SkippedByPlugin.
  bool candidate(const ov::Node* node) {
    if (ov::is_type_any_of<ov::op::v0::Constant, ov::op::v0::Parameter, ov::op::v0::Result>(node)) return false;
    if (node->get_rt_info().count("SnippetsNodeType") != 0) return false;
    return !tokenizer_.foldsToConstant(node) && !tokenizer_.dropsConvert(node) && !tokenizer_.refuses(node);
  }

  OvValue resolve(OvValue value) {
    while (tokenizer_.dropsConvert(value.get_node())) value = value.get_node()->input_value(0);
    return value;
  }

  long bodyOf(const OvValue& value) const {
    const auto found = owner_.find(value.get_node());
    return found == owner_.end() ? -1 : static_cast<long>(found->second);
  }

  // A Constant of one element stays inside the body that reads it (tokenization_utils.cpp:326-329).
  bool scalarConstant(const OvValue& value) {
    if (!constant(value.get_node())) return false;
    const ov::PartialShape& shape = value.get_partial_shape();
    return shape.is_static() && ov::shape_size(shape.to_shape()) == 1;
  }

  // The nodes reading `value` once the dropped Converts are gone.
  void readersOf(const OvValue& value, std::vector<const ov::Node*>& readers) {
    for (const auto& input : value.get_target_inputs()) {
      ov::Node* reader = input.get_node();
      if (tokenizer_.dropsConvert(reader)) {
        readersOf(reader->output(0), readers);
      } else {
        readers.push_back(reader);
      }
    }
  }

  // get_num_result_children (tokenization_utils.cpp:62-70).
  size_t computeResultReaders(const ov::Node* node) {
    const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
    std::vector<const ov::Node*> readers;
    for (size_t k = 0; k < self->get_output_size(); ++k) readersOf(self->output(k), readers);
    return static_cast<size_t>(std::count_if(readers.begin(), readers.end(), [](const ov::Node* reader) {
      return ov::is_type<ov::op::v0::Result>(reader);
    }));
  }

  size_t resultReaders(const ov::Node* node) {
    if (orderCacheReady_) {
      const auto it = topoIdx_.find(node);
      if (it != topoIdx_.end()) return cachedResultReaders_[static_cast<size_t>(it->second)];
    }
    return computeResultReaders(node);
  }

  // has_result_child (tokenization_utils.cpp:55-60).
  bool hasResultReader(const Body& body) {
    return std::any_of(body.members.begin(), body.members.end(),
                       [this](const ov::Node* member) { return resultReaders(member) != 0; });
  }

  // A node's producers in the graph the tokenizer sees: inputs past dropped Converts, constants left out, and control
  // dependencies, which topological_sort follows as well.
  void producersOf(const ov::Node* node, std::vector<const ov::Node*>& producers) {
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      const OvValue value = resolve(node->input_value(i));
      if (!constant(value.get_node())) producers.push_back(value.get_node());
    }
    for (const auto& dependency : node->get_control_dependencies()) producers.push_back(dependency.get());
  }

  // The patched cyclicDependencyIsIntoduced (patch_openvino.cmake): merging body `b` into the merge so far closes a
  // cycle exactly when a producer walk from the merge's outside producers reaches a merged node. A refusal stands for
  // the rest of the merge.
  bool cyclic(long b, NodeSet& merged, std::set<long>& mergedBodies, std::set<long>& refusedBodies) {
    if (mergedBodies.count(b) != 0) return false;
    if (refusedBodies.count(b) != 0) return true;
    const Body& body = bodies_[static_cast<size_t>(b)];
    if (allEdgesForward_) {
      if (++currentMergedStamp_ == 0) {
        std::fill(mergedStamp_.begin(), mergedStamp_.end(), 0);
        currentMergedStamp_ = 1;
      }
      const uint32_t mStamp = currentMergedStamp_;
      int minMergedIdx = static_cast<int>(cachedOrder_.size());
      auto markMerged = [&](const ov::Node* node) -> int {
        const auto it = topoIdx_.find(node);
        if (it == topoIdx_.end()) return -1;
        const int idx = it->second;
        mergedStamp_[static_cast<size_t>(idx)] = mStamp;
        if (idx < minMergedIdx) minMergedIdx = idx;
        return idx;
      };
      bool allMapped = true;
      for (const ov::Node* member : merged) {
        if (markMerged(member) < 0) { allMapped = false; break; }
      }
      for (const ov::Node* member : body.members) {
        if (!allMapped || markMerged(member) < 0) { allMapped = false; break; }
      }
      if (allMapped) {
        if (++currentVisitStamp_ == 0) {
          std::fill(visitStamp_.begin(), visitStamp_.end(), 0);
          currentVisitStamp_ = 1;
        }
        const uint32_t vStamp = currentVisitStamp_;
        pendingIdx_.clear();
        auto seedOutside = [&](const ov::Node* member) {
          const int mIdx = topoIdx_.find(member)->second;
          for (int pIdx : adjProducers_[static_cast<size_t>(mIdx)]) {
            if (pIdx < minMergedIdx) continue;
            if (mergedStamp_[static_cast<size_t>(pIdx)] != mStamp &&
                visitStamp_[static_cast<size_t>(pIdx)] != vStamp) {
              visitStamp_[static_cast<size_t>(pIdx)] = vStamp;
              pendingIdx_.push_back(pIdx);
            }
          }
        };
        for (const ov::Node* member : merged) seedOutside(member);
        for (const ov::Node* member : body.members) seedOutside(member);
        bool cycle = false;
        while (!pendingIdx_.empty() && !cycle) {
          const int curIdx = pendingIdx_.back();
          pendingIdx_.pop_back();
          for (int pIdx : adjProducers_[static_cast<size_t>(curIdx)]) {
            if (pIdx < minMergedIdx) continue;
            if (mergedStamp_[static_cast<size_t>(pIdx)] == mStamp) {
              cycle = true;
              break;
            }
            if (visitStamp_[static_cast<size_t>(pIdx)] != vStamp) {
              visitStamp_[static_cast<size_t>(pIdx)] = vStamp;
              pendingIdx_.push_back(pIdx);
            }
          }
        }
        if (cycle) {
          refusedBodies.insert(b);
        } else {
          merged.insert(body.members.begin(), body.members.end());
          mergedBodies.insert(b);
        }
        return cycle;
      }
    }
    merged.insert(body.members.begin(), body.members.end());
    NodeSet visited;
    std::vector<const ov::Node*> pending;
    std::vector<const ov::Node*> producers;
    for (const ov::Node* member : merged) {
      producers.clear();
      producersOf(member, producers);
      for (const ov::Node* producer : producers)
        if (merged.count(producer) == 0 && visited.insert(producer).second) pending.push_back(producer);
    }
    bool cycle = false;
    while (!pending.empty() && !cycle) {
      const ov::Node* current = pending.back();
      pending.pop_back();
      producers.clear();
      producersOf(current, producers);
      for (const ov::Node* producer : producers) {
        if (merged.count(producer) != 0) {
          cycle = true;
          break;
        }
        if (visited.insert(producer).second) pending.push_back(producer);
      }
    }
    if (cycle) {
      for (const ov::Node* member : body.members) merged.erase(member);
      refusedBodies.insert(b);
    } else {
      mergedBodies.insert(b);
    }
    return cycle;
  }

  // The stitch and the cycle walk agree, as patch_openvino.cmake's check in tokenize_node requires of the plugin: the
  // bodies the walk merged are exactly the absorbed ones, every stitched edge reads an absorbed body, and no external
  // input is produced inside the merge. The walk treats every edge among the merged nodes as internal, so a
  // disagreement is a body whose Parameters the plugin would drop (the census SIGSEGV in OptimizeDomain::run); it is a
  // defect, thrown by name.
  void requireStitchMatchesWalk(const ov::Node* node, const std::vector<long>& absorbed,
                                const std::set<long>& mergedBodies, const std::vector<long>& stitched,
                                const std::vector<OvValue>& external) {
    const std::set<long> absorbedSet(absorbed.begin(), absorbed.end());
    auto at = [&]() { return "TokenizerReplay at " + node->get_friendly_name() + ": "; };
    if (absorbedSet != mergedBodies)
      THROW_EXCEPTION((at() + "the cycle walk merged " + std::to_string(mergedBodies.size()) +
                       " input bodies but the merge absorbed " + std::to_string(absorbedSet.size()))
                          .c_str());
    for (long t : stitched)
      if (absorbedSet.count(t) == 0)
        THROW_EXCEPTION((at() + "a stitched edge reads body " + std::to_string(t) + ", which the merge did not absorb")
                            .c_str());
    NodeSet members{node};
    for (long b : absorbed) {
      const Body& body = bodies_[static_cast<size_t>(b)];
      members.insert(body.members.begin(), body.members.end());
    }
    for (const OvValue& value : external)
      if (members.count(value.get_node()) != 0)
        THROW_EXCEPTION((at() + "external input " + value.get_node()->get_friendly_name() + "." +
                         std::to_string(value.get_index()) +
                         " is produced inside the merge; the stitch and the cycle walk disagree")
                            .c_str());
  }

  // create_single_node_subgraph (tokenization_utils.cpp:129-134): the node alone, its own group.
  void single(const ov::Node* node) {
    Body body;
    body.members.push_back(node);
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      const OvValue value = resolve(node->input_value(i));
      if (!scalarConstant(value)) body.params.push_back(value);
    }
    const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
    for (size_t k = 0; k < self->get_output_size(); ++k) body.outputs.push_back(self->output(k));
    body.grouped = ov::snippets_fusion_group(*node, body.group);
    setOwner(node, bodies_.size());
    bodies_.push_back(std::move(body));
  }

  void tokenize(const ov::Node* node) {
    std::vector<OvValue> inputs;
    for (size_t i = 0; i < node->get_input_size(); ++i) inputs.push_back(resolve(node->input_value(i)));
    // The fusion group (patch_openvino.cmake): the node's own, or its first grouped input body's.
    int64_t group = 0;
    bool grouped = ov::snippets_fusion_group(*node, group);
    for (const OvValue& value : inputs) {
      if (grouped) break;
      const long b = bodyOf(value);
      if (b >= 0 && bodies_[static_cast<size_t>(b)].grouped) {
        grouped = true;
        group = bodies_[static_cast<size_t>(b)].group;
      }
    }
    auto same = [&](long b) {
      const Body& body = bodies_[static_cast<size_t>(b)];
      return !grouped || !body.grouped || body.group == group;
    };
    // No input body of the group: a body of its own (:215-221).
    if (std::none_of(inputs.begin(), inputs.end(), [&](const OvValue& value) {
          const long b = bodyOf(value);
          return b >= 0 && same(b);
        })) {
      single(node);
      return;
    }
    // The merge loop (:229-339), with patch_openvino.cmake's stitching hunk: an edge from one input body of the node to
    // another is internal to the merged body when the cycle test takes its producer (the ternary merge is the case
    // where the node reads the same value).
    NodeSet merged{node};
    std::set<long> mergedBodies;
    std::set<long> refusedBodies;
    std::vector<long> absorbed;
    std::vector<OvValue> external;
    size_t resultChildren = 0;
    auto listed = [](const std::vector<OvValue>& values, const OvValue& value) {
      return std::find(values.begin(), values.end(), value) != values.end();
    };
    auto inputBody = [&](long t) {
      return std::any_of(inputs.begin(), inputs.end(), [&](const OvValue& value) { return bodyOf(value) == t; });
    };
    std::vector<long> stitched;
    for (const OvValue& value : inputs) {
      const long b = bodyOf(value);
      if (b >= 0 && same(b) && !cyclic(b, merged, mergedBodies, refusedBodies)) {
        if (std::find(absorbed.begin(), absorbed.end(), b) != absorbed.end()) continue;
        absorbed.push_back(b);
        if (hasResultReader(bodies_[static_cast<size_t>(b)])) ++resultChildren;
        for (const OvValue& param : bodies_[static_cast<size_t>(b)].params) {
          if (listed(external, param)) continue;
          const long t = bodyOf(param);
          if (t >= 0 && same(t) && inputBody(t)) {
            if (!cyclic(t, merged, mergedBodies, refusedBodies)) {
              stitched.push_back(t);
              continue;
            }
            if (listed(inputs, param)) {
              single(node);
              return;
            }
          }
          external.push_back(param);
        }
      } else if (!scalarConstant(value)) {
        external.push_back(value);
      }
    }
    requireStitchMatchesWalk(node, absorbed, mergedBodies, stitched, external);
    // At most one Result reader among the merged bodies and the node (:340-344).
    resultChildren += resultReaders(node);
    if (resultChildren > 1) {
      single(node);
      return;
    }
    // The body Results (:365-419): each output of an absorbed body read outside the merge, then the node's own.
    std::vector<OvValue> outputs;
    for (long b : absorbed) {
      for (const OvValue& output : bodies_[static_cast<size_t>(b)].outputs) {
        std::vector<const ov::Node*> readers;
        readersOf(output, readers);
        const bool outside = std::any_of(readers.begin(), readers.end(), [&](const ov::Node* reader) {
          if (reader == node) return false;
          const auto owner = owner_.find(reader);
          return owner == owner_.end() ||
                 std::find(absorbed.begin(), absorbed.end(), static_cast<long>(owner->second)) == absorbed.end();
        });
        if (outside) outputs.push_back(output);
      }
    }
    const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
    for (size_t k = 0; k < self->get_output_size(); ++k) outputs.push_back(self->output(k));
    // The GPR budget (:425-440, TokenizationConfig::is_gprs_count_sufficient): a data pointer per body Parameter and
    // Result, plus the loop depth 2, within the available GPRs less one.
    if (gprs_ == 0 || external.size() + outputs.size() + 2 > gprs_ - 1) {
      single(node);
      return;
    }
    // outputs_are_not_broadcastable (:72-85, :457-459).
    if (outputs.size() > 1) {
      ov::PartialShape shape = outputs.front().get_partial_shape();
      for (size_t k = 1; k < outputs.size(); ++k) {
        if (!ov::PartialShape::broadcast_merge_into(shape, outputs[k].get_partial_shape(),
                                                    ov::op::AutoBroadcastType::NUMPY)) {
          single(node);
          return;
        }
      }
    }
    // The merged body: copy_runtime_info over the replaced nodes keeps the largest fusion group id.
    Body body;
    body.members.push_back(node);
    body.grouped = ov::snippets_fusion_group(*node, body.group);
    for (long b : absorbed) {
      Body& input = bodies_[static_cast<size_t>(b)];
      body.members.insert(body.members.end(), input.members.begin(), input.members.end());
      if (input.grouped && (!body.grouped || input.group > body.group)) {
        body.grouped = true;
        body.group = input.group;
      }
      if (recordingUndo_ && static_cast<size_t>(b) < undoBodyLimit_ && input.live) {
        undoDeadBodies_.push_back(static_cast<size_t>(b));
      }
      input.live = false;
    }
    body.params = std::move(external);
    body.outputs = std::move(outputs);
    const size_t index = bodies_.size();
    for (const ov::Node* member : body.members) setOwner(member, index);
    bodies_.push_back(std::move(body));
  }
};

}  // namespace openvino_register_sweep

// Splits an overflowing slot into Snippets fusion groups that each fit `pool`.
// The slot is simulated whole first; one that fits is left as is (no cut, the
// caller gives it an open group). One that overflows is fenced from its
// neighbours (the caller marks the fence, fenceOpenVinoSlotFromNeighbors), and
// its other nodes, producers first, are grouped greedily: each group is the
// longest run, from where the previous one ended, whose own body -- every slot
// node outside the run treated as external, the way the plugin lowers a body
// whose inputs and readers lie in other Subgraphs -- simulates within the pool.
// The caller gives the groups consecutive closed fusion group ids
// (assignOpenVinoSplitFusionGroups), and the patched tokenizer merges a node
// only into input Subgraphs of its own group, so each group compiles as its own
// fused body and the slot runs as a handful of loops. Producer-first order
// keeps every edge from an earlier group to a later one, so no two groups
// depend on each other.
//
// The earlier sweep cut every node charged with an overflow out of every
// Subgraph (SkippedByPlugin). A composed tanh (34 vector registers live at
// once against 16) lost 91 nodes that way, and each ran as a standalone pass
// over the whole tensor: 2.62x the native op (DspOpenVinoSingleOpPerfGateTest
// TANH). Only a node that overflows the pool on its own is still kept out of
// every Subgraph (ov::mark_snippets_fusion_boundary): no body holds it.
OpenVinoRegisterSweep markOpenVinoRegisterPressureCuts(const std::vector<OvValue>& boundary,
                                                       const std::vector<OvValue>& outputs, size_t pool,
                                                       const std::string& slotName) {
  namespace sweep = openvino_register_sweep;
  OpenVinoRegisterSweep result;
  if (pool == 0 || outputs.empty()) return result;
  sweep::NodeSet boundaryNodes;
  for (const OvValue& value : boundary) boundaryNodes.insert(value.get_node());
  const std::vector<const ov::Node*> nodes = sweep::slotNodes(boundaryNodes, outputs);
  // The nodes the Snippets tokenizer refuses run outside every Subgraph: external to every body simulated below, and
  // readers of the values the body stores for them, producers first.
  sweep::SnippetsTokenization tokenizer(boundaryNodes);
  sweep::NodeSet refused;
  std::vector<const ov::Node*> refusedReaders;
  for (const ov::Node* node : nodes)
    if (tokenizer.refuses(node)) {
      refused.insert(node);
      refusedReaders.push_back(node);
    }

  // Structural memoization for multi-node slots (e.g. 16x sigmoid, 17x tanh, 12x GELU/LayerNorm
  // in TTS/transformer islands): when COMPILE diagnostics are off, structurally identical slots
  // (same pool, GPRs, topology, dtypes, partial shapes, constant bytes, refusal/result flags)
  // yield identical register-pressure simulations and partition ranges.
  struct CachedSlotSweep {
    int cuts = 0;
    size_t uncutPeak = 0;
    size_t peak = 0;
    size_t pinned = 0;
    size_t workSize = 0;
    std::vector<size_t> excludedWorkIdx;
    std::vector<std::pair<size_t, size_t>> partitionWorkRanges;
  };
  static std::mutex slotSweepCacheMtx;
  static auto* slotSweepCache = new std::unordered_map<std::string, CachedSlotSweep>();
  constexpr size_t kMaxSlotSweepCacheEntries = 2048;

  std::string memoKey;
  bool canMemoize = !DSP_DIAG_ENABLED(COMPILE) && nodes.size() >= 3;
  if (canMemoize) {
    std::unordered_map<const ov::Node*, int32_t> nodeId;
    nodeId.reserve(nodes.size() * 2);
    for (size_t i = 0; i < nodes.size(); ++i) nodeId.emplace(nodes[i], static_cast<int32_t>(i));
    std::unordered_map<const ov::Node*, int32_t> boundaryId;
    boundaryId.reserve(boundary.size() * 2);
    int32_t nextBoundaryId = 0;
    auto internBoundary = [&](const ov::Node* n) -> int32_t {
      auto it = boundaryId.find(n);
      if (it != boundaryId.end()) return it->second;
      const int32_t id = nextBoundaryId++;
      boundaryId.emplace(n, id);
      return id;
    };
    auto appendBytes = [&](const void* ptr, size_t n) {
      memoKey.append(static_cast<const char*>(ptr), n);
    };
    auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
    auto appendStr = [&](const char* s) {
      const uint32_t len = s != nullptr ? static_cast<uint32_t>(std::strlen(s)) : 0u;
      appendPod(len);
      if (len > 0) appendBytes(s, len);
    };
    auto appendPartialShape = [&](const ov::PartialShape& ps) {
      const uint8_t rankDyn = ps.rank().is_dynamic() ? 1u : 0u;
      appendPod(rankDyn);
      if (!rankDyn) {
        const uint32_t rk = static_cast<uint32_t>(ps.rank().get_length());
        appendPod(rk);
        for (uint32_t d = 0; d < rk; ++d) {
          const auto& dim = ps[d];
          const int64_t lo = dim.get_min_length();
          const int64_t hi = dim.get_max_length();
          appendPod(lo);
          appendPod(hi);
        }
      }
    };
    memoKey.reserve(nodes.size() * 96);
    const uint64_t pool64 = static_cast<uint64_t>(pool);
    const uint64_t gprs64 = static_cast<uint64_t>(sweep::snippetsAvailableGprs());
    const uint32_t nNodes = static_cast<uint32_t>(nodes.size());
    const uint32_t nOutVals = static_cast<uint32_t>(outputs.size());
    appendPod(pool64);
    appendPod(gprs64);
    appendPod(nNodes);
    appendPod(nOutVals);
    for (const OvValue& ov : outputs) {
      const auto it = nodeId.find(ov.get_node());
      int32_t id = (it != nodeId.end()) ? it->second : (-1 - internBoundary(ov.get_node()));
      const uint32_t port = static_cast<uint32_t>(ov.get_index());
      appendPod(id);
      appendPod(port);
    }
    for (size_t idx = 0; idx < nodes.size(); ++idx) {
      const ov::Node* node = nodes[idx];
      if (!node->get_control_dependencies().empty()) {
        canMemoize = false;
        break;
      }
      const auto& ti = node->get_type_info();
      appendStr(ti.name);
      appendStr(ti.version_id);
      const uint8_t flags =
          (ov::pass::constant_folding_is_disabled(node) ? 1u : 0u) |
          (node->get_rt_info().count("SnippetsNodeType") != 0 ? 2u : 0u) |
          (refused.count(node) != 0 ? 4u : 0u) |
          (tokenizer.foldsToConstant(node) ? 8u : 0u) |
          (tokenizer.dropsConvert(node) ? 16u : 0u);
      appendPod(flags);
      if (const auto* binary = ov::as_type<const ov::op::util::BinaryElementwiseArithmetic>(node)) {
        const int32_t ab = static_cast<int32_t>(binary->get_autob().m_type);
        appendPod(ab);
      }
      if (const auto* c = ov::as_type<const ov::op::v0::Constant>(node)) {
        const size_t nBytes = c->get_byte_size();
        if (nBytes > 64) {
          canMemoize = false;
          break;
        }
        const uint32_t nb32 = static_cast<uint32_t>(nBytes);
        appendPod(nb32);
        if (nBytes > 0) appendBytes(c->get_data_ptr(), nBytes);
      }
      const uint32_t nIn = static_cast<uint32_t>(node->get_input_size());
      appendPod(nIn);
      for (uint32_t i = 0; i < nIn; ++i) {
        const OvValue iv = node->input_value(i);
        const ov::Node* prod = iv.get_node();
        int32_t pid = 0;
        auto it = nodeId.find(prod);
        if (it != nodeId.end()) {
          pid = it->second;
        } else if (boundaryNodes.count(prod) != 0) {
          pid = -1 - internBoundary(prod);
        } else {
          canMemoize = false;
          break;
        }
        const uint32_t pport = static_cast<uint32_t>(iv.get_index());
        const uint32_t dt = static_cast<uint32_t>(static_cast<ov::element::Type_t>(iv.get_element_type()));
        appendPod(pid);
        appendPod(pport);
        appendPod(dt);
        appendPartialShape(iv.get_partial_shape());
      }
      if (!canMemoize) break;
      const uint32_t nOut = static_cast<uint32_t>(node->get_output_size());
      appendPod(nOut);
      const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
      for (uint32_t p = 0; p < nOut; ++p) {
        const OvValue outVal = self->output(p);
        const uint32_t dt = static_cast<uint32_t>(static_cast<ov::element::Type_t>(outVal.get_element_type()));
        const uint8_t fr = sweep::feedsResult(outVal) ? 1u : 0u;
        uint32_t resReaders = 0;
        uint8_t hasExtReader = 0;
        for (const auto& tgt : outVal.get_target_inputs()) {
          const ov::Node* r = tgt.get_node();
          if (ov::is_type<ov::op::v0::Result>(r)) ++resReaders;
          if (nodeId.count(r) == 0) hasExtReader = 1u;
        }
        appendPod(dt);
        appendPod(fr);
        appendPod(resReaders);
        appendPod(hasExtReader);
        appendPartialShape(outVal.get_partial_shape());
      }
    }
    if (canMemoize) {
      std::lock_guard<std::mutex> lock(slotSweepCacheMtx);
      auto it = slotSweepCache->find(memoKey);
      if (it != slotSweepCache->end()) {
        const CachedSlotSweep& cached = it->second;
        result.cuts = cached.cuts;
        result.uncutPeak = cached.uncutPeak;
        result.peak = cached.peak;
        result.pinned = cached.pinned;
        if (cached.cuts == 0) return result;
        const std::vector<const ov::Node*> fence = sweep::fenceNodes(boundaryNodes, outputs, nodes);
        const sweep::NodeSet fenced(fence.begin(), fence.end());
        std::vector<const ov::Node*> work;
        work.reserve(nodes.size());
        for (const ov::Node* node : nodes)
          if (!ov::is_type<ov::op::v0::Constant>(node) && fenced.count(node) == 0 && refused.count(node) == 0)
            work.push_back(node);
        if (work.size() == cached.workSize) {
          result.excluded.reserve(cached.excludedWorkIdx.size());
          for (size_t wi : cached.excludedWorkIdx) {
            result.excluded.push_back(work[wi]);
            ov::mark_snippets_fusion_boundary(std::const_pointer_cast<ov::Node>(work[wi]->shared_from_this()));
          }
          result.partition.reserve(cached.partitionWorkRanges.size());
          for (const auto& rng : cached.partitionWorkRanges) {
            result.partition.emplace_back(work.begin() + static_cast<std::ptrdiff_t>(rng.first),
                                          work.begin() + static_cast<std::ptrdiff_t>(rng.second));
          }
          return result;
        }
      }
    }
  }

  // Hoist TokenizerReplay across all replayOverflow calls in this slot so ensureOrderCache(nodes)
  // runs once instead of 20-30x per overflowing slot.
  sweep::TokenizerReplay slotReplay(tokenizer, sweep::snippetsAvailableGprs());
  auto replayOverflow = [&](const auto& admit, sweep::RegisterSimulation& sim) {
    for (const sweep::TokenizerReplay::Body& body : slotReplay.run(nodes, admit)) {
      const sweep::RegisterSimulation replayed = slotReplay.simulateBody(body, pool);
      sim.peak = std::max(sim.peak, replayed.peak);
      sim.pinned = std::max(sim.pinned, replayed.pinned);
      if (replayed.overflowAt >= 0) {
        sim = replayed;
        return true;
      }
    }
    return false;
  };

  sweep::RegisterSimulation whole =
      sweep::simulate(boundaryNodes, outputs, sweep::ExternalNodes(refused), refusedReaders, pool, 1);
  if (whole.overflowAt < 0 && outputs.size() + refusedReaders.size() > 1) {
    sweep::RegisterSimulation rev =
        sweep::simulate(boundaryNodes, outputs, sweep::ExternalNodes(refused), refusedReaders, pool, 1, false, true);
    whole.peak = std::max(whole.peak, rev.peak);
    whole.pinned = std::max(whole.pinned, rev.pinned);
    if (rev.overflowAt >= 0) whole = std::move(rev);
  }
  if (whole.overflowAt < 0)
    replayOverflow([&](const ov::Node* node) { return refused.count(node) == 0; }, whole);
  result.uncutPeak = whole.peak;
  result.peak = whole.peak;
  result.pinned = whole.pinned;
  DSP_DIAG(COMPILE, "OpenVinoKernelExprLane: %s register sweep: %zu of %zu vector registers live at most (%zu held "
           "through the loop; %zu nodes outside Snippets)%s",
           slotName.c_str(), whole.peak, pool, whole.pinned, refused.size(),
           whole.overflowAt < 0 ? "" : ", splitting");
  if (whole.overflowAt < 0) {
    if (canMemoize) {
      CachedSlotSweep entry;
      entry.cuts = 0;
      entry.uncutPeak = result.uncutPeak;
      entry.peak = result.peak;
      entry.pinned = result.pinned;
      std::lock_guard<std::mutex> lock(slotSweepCacheMtx);
      if (slotSweepCache->size() < kMaxSlotSweepCacheEntries) slotSweepCache->emplace(std::move(memoKey), std::move(entry));
    }
    return result;
  }

  const std::vector<const ov::Node*> fence = sweep::fenceNodes(boundaryNodes, outputs, nodes);
  const sweep::NodeSet fenced(fence.begin(), fence.end());
  // The slot's nodes that enter a body. Constants stay out: none is a body node of its own (folded, or a Scalar or
  // Parameter of the node reading it), so a constant is neither grouped nor external.
  std::vector<const ov::Node*> bodyNodes;
  for (const ov::Node* node : nodes)
    if (!ov::is_type<ov::op::v0::Constant>(node)) bodyNodes.push_back(node);
  // The nodes a group may hold: every body node but the fence and the refused nodes, which stay external to every run
  // (kOutsideWork) and read what a run stores for them (readersOf).
  std::vector<const ov::Node*> work;
  for (const ov::Node* node : bodyNodes)
    if (fenced.count(node) == 0 && refused.count(node) == 0) work.push_back(node);

  // The body of the run work[begin, end): every other body node -- the fence, excluded nodes, the earlier and later
  // runs -- is external, its output a body Parameter and its inputs body Results, as the plugin lowers a body whose
  // producers and readers lie outside it. A run is a contiguous range of `work`, so external membership is a range
  // test on each body node's work position (the fence: outside every run), fixed once per slot.
  std::unordered_map<const ov::Node*, size_t> workPosition;
  workPosition.reserve(bodyNodes.size());
  for (const ov::Node* node : bodyNodes) workPosition.emplace(node, sweep::ExternalNodes::kOutsideWork);
  for (size_t i = 0; i < work.size(); ++i) workPosition[work[i]] = i;

  // The external nodes whose inputs a run's body may store, fixed per slot except for the run's own readers. An
  // external node's input adds a body Result (SlotBody::addResult) only when its producer is not itself external.
  // Every slot node's producer is a boundary node (external), a body node, or a Constant (slotNodes stops at the
  // boundary), so an external node reaches the body only through (a) a producer inside the run, or (b) a Constant.
  // (a) are the run's readers, collected per run from `readersOf`. For (b), the Constant's MOC node is never stored
  // (addResultOf keeps only Ops) and its value and shape are the same whichever reader lowers it first; what that
  // first lowering can change is the MOC node's keepsResultProducer flag, which SlotBody::moc sets for a value that
  // may feed a Result and collapseSelect reads. So a reader of such a Constant stays in every run's list, at its
  // place in creation order; a reader of any other Constant changes only MOC numbering, which no LinearIR position
  // or live count reads, and is left out. Nodes left out of the list made SlotBody calls that return at once, or
  // ones the simulation's result does not depend on, so every run simulates exactly the body it did when the list
  // was every external node.
  auto constantMayFeedResult = [](const ov::Node* constant) {
    return constant->get_output_size() != 1 ||
           sweep::feedsResult(std::const_pointer_cast<ov::Node>(constant->shared_from_this())->output(0));
  };
  std::vector<std::vector<size_t>> readersOf(work.size());  // work position -> readers, as bodyNodes indices
  std::vector<size_t> alwaysRead;                           // bodyNodes indices whose inputs every run may store
  for (size_t b = 0; b < bodyNodes.size(); ++b) {
    const ov::Node* node = bodyNodes[b];
    bool always = false;
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      const ov::Node* producer = node->get_input_node_ptr(i);
      if (boundaryNodes.count(producer) != 0) continue;
      const auto at = workPosition.find(producer);
      if (at != workPosition.end()) {
        if (at->second != sweep::ExternalNodes::kOutsideWork) readersOf[at->second].push_back(b);
      } else if (!ov::is_type<ov::op::v0::Constant>(producer) || constantMayFeedResult(producer)) {
        always = true;
      }
    }
    if (always) alwaysRead.push_back(b);
  }
  std::vector<size_t> bodyWorkPosition(bodyNodes.size());
  for (size_t b = 0; b < bodyNodes.size(); ++b) bodyWorkPosition[b] = workPosition.at(bodyNodes[b]);

  auto simulateRun = [&](size_t begin, size_t end, bool describePeak, bool lastResultFirst = false) {
    auto external = [&](size_t b) { return bodyWorkPosition[b] < begin || bodyWorkPosition[b] >= end; };
    std::vector<size_t> visit;
    for (size_t b : alwaysRead)
      if (external(b)) visit.push_back(b);
    for (size_t w = begin; w < end; ++w)
      for (size_t b : readersOf[w])
        if (external(b)) visit.push_back(b);
    std::sort(visit.begin(), visit.end());
    visit.erase(std::unique(visit.begin(), visit.end()), visit.end());
    std::vector<const ov::Node*> readers;
    readers.reserve(visit.size());
    for (size_t b : visit) readers.push_back(bodyNodes[b]);
    sweep::RegisterSimulation sim =
        sweep::simulate(boundaryNodes, outputs, sweep::ExternalNodes(workPosition, begin, end), readers, pool, 1,
                        describePeak, lastResultFirst);
    if (sim.overflowAt < 0 && !lastResultFirst) {
      sweep::RegisterSimulation rev =
          sweep::simulate(boundaryNodes, outputs, sweep::ExternalNodes(workPosition, begin, end), readers, pool, 1,
                          describePeak, true);
      sim.peak = std::max(sim.peak, rev.peak);
      sim.pinned = std::max(sim.pinned, rev.pinned);
      if (rev.overflowAt >= 0) {
        sim = std::move(rev);
      } else {
        replayOverflow(
            [&](const ov::Node* node) {
              const auto at = workPosition.find(node);
              return at != workPosition.end() && at->second >= begin && at->second < end;
            },
            sim);
      }
    }
    return sim;
  };

  result.peak = 0;
  result.pinned = 0;
  size_t begin = 0;
  while (begin < work.size()) {
    // The run's end: gallop to the first end that overflows, then bisect between the last end that fit and it.
    // Only an end whose own run was simulated to fit is ever taken, so the search needs no monotonicity: the
    // demand of a longer run is not always higher (a reader joining the run ends values the body would store).
    size_t end = begin;   // the longest run found to fit ends here; begin: none yet
    size_t over = 0;      // an end found to overflow; 0: none yet
    sweep::RegisterSimulation fits;
    for (size_t step = 1;; step *= 2) {
      const size_t probe = std::min(begin + step, work.size());
      const sweep::RegisterSimulation sim = simulateRun(begin, probe, false);
      if (sim.overflowAt >= 0) {
        over = probe;
        break;
      }
      end = probe;
      fits = sim;
      if (probe == work.size()) break;
    }
    while (over != 0 && over - end > 1) {
      const size_t mid = end + (over - end) / 2;
      const sweep::RegisterSimulation sim = simulateRun(begin, mid, false);
      if (sim.overflowAt >= 0) {
        over = mid;
      } else {
        end = mid;
        fits = sim;
      }
    }
    if (end == begin) {
      // work[begin] overflows the pool alone: no body can hold it.
      result.excluded.push_back(work[begin]);
      ov::mark_snippets_fusion_boundary(std::const_pointer_cast<ov::Node>(work[begin]->shared_from_this()));
      DSP_DIAG(COMPILE, "OpenVinoKernelExprLane: %s register sweep: %s:%s overflows %zu vector registers alone, kept "
               "out of every Snippets subgraph",
               slotName.c_str(), work[begin]->get_type_name(), work[begin]->get_friendly_name().c_str(), pool);
      ++begin;
      continue;
    }
    result.partition.emplace_back(work.begin() + static_cast<std::ptrdiff_t>(begin),
                                  work.begin() + static_cast<std::ptrdiff_t>(end));
    result.peak = std::max(result.peak, fits.peak);
    result.pinned = std::max(result.pinned, fits.pinned);
    DSP_DIAG(COMPILE, "OpenVinoKernelExprLane: %s register sweep: fusion group %zu holds %zu nodes, %zu of %zu vector "
             "registers live at most (%zu held through the loop)",
             slotName.c_str(), result.partition.size() - 1, end - begin, fits.peak, pool, fits.pinned);
    // A group within one register of the pool: its peak live set, to diff against a plugin refusal by node name.
    if (DSP_DIAG_ENABLED(COMPILE) && fits.peak + 1 >= pool) {
      const sweep::RegisterSimulation described = simulateRun(begin, end, true);
      for (const std::string& value : described.peakLive)
        DSP_DIAG(COMPILE, "OpenVinoKernelExprLane: %s register sweep: fusion group %zu peak holds %s", slotName.c_str(),
                 result.partition.size() - 1, value.c_str());
      // The island's place names once (OPENVINO_MODEL_NODE_NAMES' format, to check they are the compiled model's),
      // then this group's whole order and every interval, by those names.
      if (sweep::sweepPlaceNames != nullptr && !sweep::sweepPlaceNames->emitted) {
        sweep::sweepPlaceNames->emitted = true;
        sweep::diagSweepParts(slotName + " island nodes=" + std::to_string(sweep::sweepPlaceNames->count),
                              sweep::sweepPlaceNames->listed);
      }
      const std::string group = slotName + " group " + std::to_string(result.partition.size() - 1);
      sweep::diagSweepParts(group + " order", described.orderDescribed);
      sweep::diagSweepParts(group + " intervals", described.intervalsDescribed);
    }
    if (DSP_DIAG_ENABLED(COMPILE)) {
      const size_t index = result.partition.size() - 1;
      const std::string group = slotName + " group " + std::to_string(index);
      if (sweep::sweepPlaceNames != nullptr && !sweep::sweepPlaceNames->emitted) {
        sweep::sweepPlaceNames->emitted = true;
        sweep::diagSweepParts(slotName + " island nodes=" + std::to_string(sweep::sweepPlaceNames->count),
                              sweep::sweepPlaceNames->listed);
      }
      const sweep::RegisterSimulation direct = simulateRun(begin, end, true);
      sweep::diagSweepParts(group + " results", direct.resultsDescribed);
      if (fits.peak + 1 < pool) {
        sweep::diagSweepParts(group + " order", direct.orderDescribed);
        sweep::diagSweepParts(group + " intervals", direct.intervalsDescribed);
      }
    }
    begin = end;
  }
  const size_t groupBoundaries = result.partition.empty() ? 0 : result.partition.size() - 1;
  result.cuts = static_cast<int>(groupBoundaries + fence.size() + result.excluded.size());
  if (canMemoize) {
    CachedSlotSweep entry;
    entry.cuts = result.cuts;
    entry.uncutPeak = result.uncutPeak;
    entry.peak = result.peak;
    entry.pinned = result.pinned;
    entry.workSize = work.size();
    entry.excludedWorkIdx.reserve(result.excluded.size());
    for (const ov::Node* ex : result.excluded) {
      const auto it = workPosition.find(ex);
      if (it != workPosition.end() && it->second < work.size()) entry.excludedWorkIdx.push_back(it->second);
    }
    entry.partitionWorkRanges.reserve(result.partition.size());
    for (const auto& grp : result.partition) {
      if (grp.empty()) continue;
      const auto itB = workPosition.find(grp.front());
      const auto itE = workPosition.find(grp.back());
      if (itB != workPosition.end() && itE != workPosition.end() && itB->second <= itE->second &&
          itE->second < work.size()) {
        entry.partitionWorkRanges.emplace_back(itB->second, itE->second + 1);
      }
    }
    if (entry.excludedWorkIdx.size() == result.excluded.size() &&
        entry.partitionWorkRanges.size() == result.partition.size()) {
      std::lock_guard<std::mutex> lock(slotSweepCacheMtx);
      if (slotSweepCache->size() < kMaxSlotSweepCacheEntries)
        slotSweepCache->emplace(std::move(memoKey), std::move(entry));
    }
  }
  return result;
}

// The sweep above bounds one slot's own nodes only. A slot whose own live set
// already reached the pool (the sweep cut it at least once) has no register
// left for a neighbor slot's nodes; once those joined the same Subgraph,
// compile_model threw "Can't allocate registers for a snippet"
// (KernelSpecLaneRowParityTest cases [692]/[5412], cpu-inc30-06-lanerow.log:242939).
// Fences such a slot off its neighbors: every node of the slot that reads one
// of its inputs (`boundary`), and every node producing one of its outputs, is
// a Snippets fusion boundary. Snippets tokenizes a node into its producers'
// Subgraph, so no Subgraph then holds nodes of this slot and of another -- the
// standalone island the sweep above is measured on. Returns the fenced count.
int fenceOpenVinoSlotFromNeighbors(const std::vector<OvValue>& boundary, const std::vector<OvValue>& outputs) {
  std::unordered_set<const ov::Node*> isBoundary;
  for (const OvValue& value : boundary) isBoundary.insert(value.get_node());
  std::unordered_set<const ov::Node*> seen;
  std::unordered_set<const ov::Node*> fenced;
  std::vector<std::shared_ptr<ov::Node>> pending;
  auto fence = [&fenced](const std::shared_ptr<ov::Node>& node) {
    if (fenced.insert(node.get()).second) ov::mark_snippets_fusion_boundary(node);
  };
  for (const OvValue& value : outputs) {
    std::shared_ptr<ov::Node> root = value.get_node_shared_ptr();
    if (isBoundary.count(root.get()) != 0) continue;  // an output that is itself one of this slot's inputs
    fence(root);
    if (seen.insert(root.get()).second) pending.push_back(std::move(root));
  }
  while (!pending.empty()) {
    std::shared_ptr<ov::Node> node = std::move(pending.back());
    pending.pop_back();
    for (size_t i = 0; i < node->get_input_size(); ++i) {
      std::shared_ptr<ov::Node> operand = node->get_input_source_output(i).get_node_shared_ptr();
      if (isBoundary.count(operand.get()) != 0) {
        fence(node);
      } else if (seen.insert(operand.get()).second) {
        pending.push_back(std::move(operand));
      }
    }
  }
  return static_cast<int>(fenced.size());
}

// One slot as emitOpenVinoKernel leaves it for the island sweep (sweepEmittedIsland): the values it reads, the outputs
// the island keeps, and whether a vendor fusion rule restated it as the library's op (no Snippets body).
struct EmittedOpenVinoSlot {
  int slot = -1;
  std::string name;
  std::vector<OvValue> boundary;
  std::vector<OvValue> outputs;
  bool vendorFused = false;
};

// The island the sweep places fusion groups on, as the patched Snippets tokenizer sees it once every Result exists
// (ADR-0141 "The register sweep runs once per island"): its nodes in Model::get_ordered_ops order, which of them a slot
// emitted, and the slots whose groups are decided. A slot's candidate group is kept when every Subgraph the tokenizer
// replay (openvino_register_sweep::TokenizerReplay) builds holding one of the slot's nodes fits the vector-register
// pool. The replay covers the decided slots, the slot, and the island's own nodes (the Converts and Transposes before
// its Results); a later slot's nodes carry no group yet and are plain readers to it.
class OpenVinoIslandTokenizer {
 public:
  OpenVinoIslandTokenizer(std::vector<const ov::Node*> order, openvino_register_sweep::NodeSet slotNodes, size_t pool)
      : order_(std::move(order)),
        slotNodes_(std::move(slotNodes)),
        pool_(pool),
        tokenizer_(noBoundary_),
        replay_(tokenizer_, openvino_register_sweep::snippetsAvailableGprs()) {
    incremental_ = replay_.prepareIncremental(order_);
    if (replay_.orderCacheReady()) {
      groupTracked_.assign(order_.size(), 0);
      for (size_t i = 0; i < order_.size(); ++i) {
        if (slotNodes_.count(order_[i]) != 0) continue;
        if (!replay_.isStaticCandidate(i)) continue;
        if (order_[i]->get_rt_info().count("SnippetsNodeType") != 0) continue;
        groupTracked_[i] = 1;
        int64_t g = 0;
        if (ov::snippets_fusion_group(*order_[i], g) && g != 0) {
          groupTopoIndices_[g].push_back(i);
        } else {
          ++ungroupedCandidates_;
        }
      }
    }
    if (incremental_) {
      admittedMask_.assign(order_.size(), 1);
      for (const ov::Node* node : slotNodes_) {
        const int idx = replay_.topoIndexOf(node);
        if (idx >= 0) admittedMask_[static_cast<size_t>(idx)] = 0;
      }
      slotStamp_.assign(order_.size(), 0);
      while (firstUndecided_ < order_.size() && admittedMask_[firstUndecided_] != 0) ++firstUndecided_;
      replay_.advanceCommitted(firstUndecided_, admittedMask_);
    }
  }

  // Whether every replayed Subgraph holding a node of `slot` fits the pool.
  bool fits(const openvino_register_sweep::NodeSet& slot, int64_t candidateGroup = 0) {
    if (replay_.orderCacheReady() && candidateGroup != 0 && ungroupedCandidates_ == 0) {
      std::vector<size_t> slotIndices;
      slotIndices.reserve(slot.size());
      bool canSubset = true;
      for (const ov::Node* node : slot) {
        const int idx = replay_.topoIndexOf(node);
        if (idx < 0) {
          canSubset = false;
          break;
        }
        const size_t uidx = static_cast<size_t>(idx);
        if (!replay_.isStaticCandidate(uidx)) continue;
        if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
        int64_t ng = 0;
        if (!ov::snippets_fusion_group(*node, ng) || ng != candidateGroup) {
          canSubset = false;
          break;
        }
        slotIndices.push_back(uidx);
      }
      if (canSubset) {
        if (slotIndices.empty()) return true;
        std::sort(slotIndices.begin(), slotIndices.end());
        slotIndices.erase(std::unique(slotIndices.begin(), slotIndices.end()), slotIndices.end());
        auto it = groupTopoIndices_.find(candidateGroup);
        std::vector<size_t> merged;
        if (it != groupTopoIndices_.end() && !it->second.empty()) {
          merged.reserve(it->second.size() + slotIndices.size());
          std::set_union(it->second.begin(), it->second.end(), slotIndices.begin(), slotIndices.end(),
                         std::back_inserter(merged));
        } else {
          merged = std::move(slotIndices);
        }
        return replay_.trySubset(merged, [&](const openvino_register_sweep::TokenizerReplay::Body& body) {
          if (std::none_of(body.members.begin(), body.members.end(),
                           [&slot](const ov::Node* member) { return slot.count(member) != 0; }))
            return true;
          return fitsPool(body);
        });
      }
    }
    if (incremental_) {
      if (++currentSlotStamp_ == 0) {
        std::fill(slotStamp_.begin(), slotStamp_.end(), 0);
        currentSlotStamp_ = 1;
      }
      const uint32_t stamp = currentSlotStamp_;
      bool canIncremental = true;
      for (const ov::Node* node : slot) {
        const int idx = replay_.topoIndexOf(node);
        if (idx < static_cast<int>(firstUndecided_)) {
          canIncremental = false;
          break;
        }
        slotStamp_[static_cast<size_t>(idx)] = stamp;
      }
      if (canIncremental) {
        return replay_.tryIncremental(admittedMask_, slotStamp_, stamp,
                                      [&](const openvino_register_sweep::TokenizerReplay::Body& body) {
                                        if (std::none_of(body.members.begin(), body.members.end(),
                                                         [&slot](const ov::Node* member) {
                                                           return slot.count(member) != 0;
                                                         }))
                                          return true;
                                        return fitsPool(body);
                                      });
      }
      // Fallback: invalidate incremental state so run() rebuilds from scratch.
      incremental_ = false;
    }
    const auto bodies =
        replay_.run(order_, [&](const ov::Node* node) { return admits(node) || slot.count(node) != 0; });
    for (const auto& body : bodies) {
      if (std::none_of(body.members.begin(), body.members.end(),
                       [&slot](const ov::Node* member) { return slot.count(member) != 0; }))
        continue;
      if (!fitsPool(body)) return false;
    }
    return true;
  }

  void decide(const std::vector<const ov::Node*>& nodes) {
    decided_.insert(nodes.begin(), nodes.end());
    if (replay_.orderCacheReady()) {
      for (const ov::Node* node : nodes) {
        const int idx = replay_.topoIndexOf(node);
        if (idx < 0) continue;
        const size_t uidx = static_cast<size_t>(idx);
        if (groupTracked_[uidx] || !replay_.isStaticCandidate(uidx)) continue;
        if (node->get_rt_info().count("SnippetsNodeType") != 0) continue;
        groupTracked_[uidx] = 1;
        int64_t g = 0;
        if (ov::snippets_fusion_group(*node, g) && g != 0) {
          auto& vec = groupTopoIndices_[g];
          auto pos = std::lower_bound(vec.begin(), vec.end(), uidx);
          if (pos == vec.end() || *pos != uidx) vec.insert(pos, uidx);
        } else {
          ++ungroupedCandidates_;
        }
      }
    }
    if (incremental_) {
      for (const ov::Node* node : nodes) {
        const int idx = replay_.topoIndexOf(node);
        if (idx >= 0) {
          if (static_cast<size_t>(idx) < firstUndecided_) {
            incremental_ = false;
            return;
          }
          admittedMask_[static_cast<size_t>(idx)] = 1;
        }
      }
      while (firstUndecided_ < order_.size() && admittedMask_[firstUndecided_] != 0) ++firstUndecided_;
      replay_.advanceCommitted(firstUndecided_, admittedMask_);
    }
  }

  // The Subgraphs the replay builds over the whole island.
  size_t subgraphs() {
    if (incremental_) {
      return replay_.countLiveIncremental(admittedMask_);
    }
    return replay_.run(order_, [this](const ov::Node* node) { return admits(node); }).size();
  }

 private:
  std::vector<const ov::Node*> order_;
  openvino_register_sweep::NodeSet slotNodes_;
  openvino_register_sweep::NodeSet decided_;
  size_t pool_;
  // The island's Parameters are the only values outside it: nothing else is held unfoldable.
  const openvino_register_sweep::NodeSet noBoundary_;
  openvino_register_sweep::SnippetsTokenization tokenizer_;
  openvino_register_sweep::TokenizerReplay replay_;
  std::map<std::vector<size_t>, bool> fits_;  // (members, outputs) -> the body fits the pool
  bool incremental_ = false;
  size_t firstUndecided_ = 0;
  std::vector<uint8_t> admittedMask_;
  std::vector<uint32_t> slotStamp_;
  uint32_t currentSlotStamp_ = 0;
  std::vector<uint8_t> groupTracked_;
  std::unordered_map<int64_t, std::vector<size_t>> groupTopoIndices_;
  size_t ungroupedCandidates_ = 0;

  bool admits(const ov::Node* node) const { return slotNodes_.count(node) == 0 || decided_.count(node) != 0; }

  bool fitsPool(const openvino_register_sweep::TokenizerReplay::Body& body) {
    namespace sweep = openvino_register_sweep;
    std::vector<size_t> key;
    key.reserve(body.members.size() + 1 + body.outputs.size() * 2);
    for (const ov::Node* member : body.members) key.push_back(member->get_instance_id());
    std::sort(key.begin(), key.end());
    key.push_back(std::numeric_limits<size_t>::max());
    for (const OvValue& output : body.outputs) {
      key.push_back(output.get_node()->get_instance_id());
      key.push_back(output.get_index());
    }
    const auto known = fits_.find(key);
    if (known != fits_.end()) return known->second;

    // Cross-block structural memoization for repeated island bodies (e.g. 16x WaveNet gated blocks
    // or 12x Transformer blocks): structurally identical bodies yield identical simulateBody results.
    static std::mutex bodyFitCacheMtx;
    static auto* bodyFitCache = new std::unordered_map<std::string, bool>();
    constexpr size_t kMaxBodyFitCacheEntries = 4096;

    std::string structKey;
    bool canStructMemo = !DSP_DIAG_ENABLED(COMPILE) && body.members.size() >= 3 && !body.outputs.empty();
    if (canStructMemo) {
      sweep::NodeSet inside(body.members.begin(), body.members.end());
      sweep::NodeSet inputs;
      for (const ov::Node* member : body.members) {
        for (size_t i = 0; i < member->get_input_size(); ++i) {
          const ov::Node* producer = member->get_input_node_ptr(i);
          while (inside.count(producer) == 0 && tokenizer_.dropsConvert(producer)) {
            inside.insert(producer);
            producer = producer->get_input_node_ptr(0);
          }
          if (inside.count(producer) == 0 && !ov::is_type<ov::op::v0::Constant>(producer) &&
              !tokenizer_.foldsToConstant(producer)) {
            inputs.insert(producer);
          }
        }
      }
      // Deterministic post-order walk from body.outputs stopping at `inputs`.
      std::vector<const ov::Node*> reachOrder;
      std::unordered_map<const ov::Node*, int32_t> reachId;
      reachId.reserve(inside.size() * 2 + 8);
      struct Frame {
        const ov::Node* node;
        size_t next;
      };
      for (const OvValue& out : body.outputs) {
        const ov::Node* root = out.get_node();
        if (inputs.count(root) != 0 || reachId.count(root) != 0) continue;
        std::vector<Frame> stack{{root, 0}};
        while (!stack.empty()) {
          Frame& top = stack.back();
          if (reachId.count(top.node) != 0) {
            stack.pop_back();
            continue;
          }
          if (top.next < top.node->get_input_size()) {
            const ov::Node* prod = top.node->get_input_node_ptr(top.next++);
            if (inputs.count(prod) == 0 && reachId.count(prod) == 0) stack.push_back({prod, 0});
            continue;
          }
          reachId.emplace(top.node, static_cast<int32_t>(reachOrder.size()));
          reachOrder.push_back(top.node);
          stack.pop_back();
        }
      }
      std::unordered_map<const ov::Node*, int32_t> inputId;
      inputId.reserve(inputs.size() * 2 + 4);
      int32_t nextInputId = 0;
      auto internInput = [&](const ov::Node* n) -> int32_t {
        auto it = inputId.find(n);
        if (it != inputId.end()) return it->second;
        const int32_t id = nextInputId++;
        inputId.emplace(n, id);
        return id;
      };
      auto appendBytes = [&](const void* ptr, size_t n) {
        structKey.append(static_cast<const char*>(ptr), n);
      };
      auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
      auto appendStr = [&](const char* s) {
        const uint32_t len = s != nullptr ? static_cast<uint32_t>(std::strlen(s)) : 0u;
        appendPod(len);
        if (len > 0) appendBytes(s, len);
      };
      auto appendPartialShape = [&](const ov::PartialShape& ps) {
        const uint8_t rankDyn = ps.rank().is_dynamic() ? 1u : 0u;
        appendPod(rankDyn);
        if (!rankDyn) {
          const uint32_t rk = static_cast<uint32_t>(ps.rank().get_length());
          appendPod(rk);
          for (uint32_t d = 0; d < rk; ++d) {
            const auto& dim = ps[d];
            const int64_t lo = dim.get_min_length();
            const int64_t hi = dim.get_max_length();
            appendPod(lo);
            appendPod(hi);
          }
        }
      };
      structKey.reserve(reachOrder.size() * 88 + 64);
      const uint64_t pool64 = static_cast<uint64_t>(pool_);
      const uint64_t gprs64 = static_cast<uint64_t>(sweep::snippetsAvailableGprs());
      const uint32_t nReach = static_cast<uint32_t>(reachOrder.size());
      const uint32_t nOuts = static_cast<uint32_t>(body.outputs.size());
      appendPod(pool64);
      appendPod(gprs64);
      appendPod(nReach);
      appendPod(nOuts);
      for (const OvValue& ov : body.outputs) {
        const auto it = reachId.find(ov.get_node());
        const int32_t id = (it != reachId.end()) ? it->second : (-1 - internInput(ov.get_node()));
        const uint32_t port = static_cast<uint32_t>(ov.get_index());
        const uint32_t dt = static_cast<uint32_t>(static_cast<ov::element::Type_t>(ov.get_element_type()));
        appendPod(id);
        appendPod(port);
        appendPod(dt);
        appendPartialShape(ov.get_partial_shape());
      }
      for (const ov::Node* node : reachOrder) {
        if (!node->get_control_dependencies().empty()) {
          canStructMemo = false;
          break;
        }
        const auto& ti = node->get_type_info();
        appendStr(ti.name);
        appendStr(ti.version_id);
        const uint8_t flags =
            (ov::pass::constant_folding_is_disabled(node) ? 1u : 0u) |
            (tokenizer_.dropsConvert(node) ? 2u : 0u) |
            (tokenizer_.foldsToConstant(node) ? 4u : 0u);
        appendPod(flags);
        if (const auto* binary = ov::as_type<const ov::op::util::BinaryElementwiseArithmetic>(node)) {
          const int32_t ab = static_cast<int32_t>(binary->get_autob().m_type);
          appendPod(ab);
        }
        if (const auto* c = ov::as_type<const ov::op::v0::Constant>(node)) {
          const size_t nBytes = c->get_byte_size();
          if (nBytes > 64) {
            canStructMemo = false;
            break;
          }
          const uint32_t nb32 = static_cast<uint32_t>(nBytes);
          appendPod(nb32);
          if (nBytes > 0) appendBytes(c->get_data_ptr(), nBytes);
        }
        const uint32_t nIn = static_cast<uint32_t>(node->get_input_size());
        appendPod(nIn);
        for (uint32_t i = 0; i < nIn; ++i) {
          const OvValue iv = node->input_value(i);
          const ov::Node* prod = iv.get_node();
          const auto it = reachId.find(prod);
          const int32_t pid = (it != reachId.end()) ? it->second : (-1 - internInput(prod));
          const uint32_t pport = static_cast<uint32_t>(iv.get_index());
          const uint32_t dt = static_cast<uint32_t>(static_cast<ov::element::Type_t>(iv.get_element_type()));
          appendPod(pid);
          appendPod(pport);
          appendPod(dt);
          appendPartialShape(iv.get_partial_shape());
        }
        const uint32_t nOut = static_cast<uint32_t>(node->get_output_size());
        appendPod(nOut);
        const std::shared_ptr<ov::Node> self = std::const_pointer_cast<ov::Node>(node->shared_from_this());
        for (uint32_t p = 0; p < nOut; ++p) {
          const OvValue outVal = self->output(p);
          const uint32_t dt = static_cast<uint32_t>(static_cast<ov::element::Type_t>(outVal.get_element_type()));
          const uint8_t fr = sweep::feedsResult(outVal) ? 1u : 0u;
          appendPod(dt);
          appendPod(fr);
          appendPartialShape(outVal.get_partial_shape());
        }
      }
      if (canStructMemo) {
        std::lock_guard<std::mutex> lock(bodyFitCacheMtx);
        const auto hit = bodyFitCache->find(structKey);
        if (hit != bodyFitCache->end()) {
          fits_.emplace(std::move(key), hit->second);
          return hit->second;
        }
      }
    }

    const bool fit = replay_.simulateBody(body, pool_).overflowAt < 0;
    fits_.emplace(std::move(key), fit);
    if (canStructMemo) {
      std::lock_guard<std::mutex> lock(bodyFitCacheMtx);
      if (bodyFitCache->size() < kMaxBodyFitCacheEntries) bodyFitCache->emplace(std::move(structKey), fit);
    }
    return fit;
  }
};

// Gives a slot's nodes a Snippets fusion group (ov::SnippetsFusionGroup).
// markOpenVinoRegisterPressureCuts bounds one slot, but Snippets' tokenizer
// fuses a node into its producers' Subgraphs, so the uncut slots of an island
// fuse into one body across their boundaries. Two slots that each fit the
// pool can overflow it together (a slot at exactly the pool is not cut; 12
// and 14 registers overflow), and compile_model refused the island with "not
// enough registers". The patched tokenizer merges a node only into input
// Subgraphs of one group (ADR-0141). An `open` (uncut) slot joins the group
// of a producer of one of its inputs when every Subgraph the island's
// tokenizer replay (OpenVinoIslandTokenizer) builds holding the slot's nodes
// fits the pool; otherwise it starts a
// group above every input's. A slot the sweep cut is fenced
// (fenceOpenVinoSlotFromNeighbors) and starts a closed group, a negative id
// no later slot joins. The fence alone did not keep it apart: an island of an
// uncut slot of 14 registers feeding a cut slot of 18 was refused while the
// cut slot's nodes carried no group (an ungrouped node joins its first grouped
// input Subgraph), and compiled once they carried their own. Groups follow
// the island's structure only, so topology-equal islands carry equal groups.
// Returns the slot's group.
int64_t assignOpenVinoFusionGroup(const std::vector<OvValue>& boundary, const std::vector<OvValue>& outputs,
                                  OpenVinoIslandTokenizer& island, bool open) {
  namespace sweep = openvino_register_sweep;
  // Constants and Parameters never enter a Subgraph's body, and a Constant
  // can be shared by slots, so neither carries nor links a group.
  auto groupable = [](const ov::Node* node) {
    return !ov::is_type<ov::op::v0::Constant>(node) && !ov::is_type<ov::op::v0::Parameter>(node);
  };
  auto groupOf = [&groupable](const ov::Node* node, int64_t& group) {
    return groupable(node) && ov::snippets_fusion_group(*node, group);
  };
  sweep::NodeSet boundaryNodes;
  for (const OvValue& value : boundary) boundaryNodes.insert(value.get_node());
  const std::vector<const ov::Node*> nodes = sweep::slotNodes(boundaryNodes, outputs);
  const sweep::NodeSet slot(nodes.begin(), nodes.end());
  std::vector<int64_t> candidates;
  int64_t fresh = 1;
  for (const OvValue& value : boundary) {
    int64_t group = 0;
    if (!groupOf(value.get_node(), group)) continue;
    fresh = std::max(fresh, (group < 0 ? -group : group) + 1);
    if (open && group > 0 && std::find(candidates.begin(), candidates.end(), group) == candidates.end())
      candidates.push_back(group);
  }
  int64_t chosen = open ? fresh : -fresh;
  auto mark = [&nodes, &groupable](int64_t group) {
    for (const ov::Node* node : nodes)
      if (groupable(node))
        ov::set_snippets_fusion_group(std::const_pointer_cast<ov::Node>(node->shared_from_this()), group);
  };
  for (int64_t group : candidates) {
    // The Subgraphs the tokenizer builds with the slot in `group`, each simulated as the body the plugin lowers.
    mark(group);
    if (island.fits(slot, group)) {
      chosen = group;
      break;
    }
  }
  mark(chosen);
  return chosen;
}

// Gives the fusion groups markOpenVinoRegisterPressureCuts split an
// overflowing slot into consecutive closed ids, -fresh, -(fresh + 1), ...,
// `fresh` chosen above every input's group as assignOpenVinoFusionGroup
// chooses it. Closed (negative) ids are never a later slot's candidate, so no
// neighbour joins a group, and the patched tokenizer merges a node only into
// input Subgraphs of its own group, so group k never fuses into group k - 1.
// The fenced and excluded nodes run outside every Subgraph; they carry the last
// id, so a slot reading this one's outputs (fenced producers) starts above all
// of its groups. Returns the last id.
int64_t assignOpenVinoSplitFusionGroups(const std::vector<OvValue>& boundary, const std::vector<OvValue>& outputs,
                                        const OpenVinoRegisterSweep& sweep) {
  namespace rs = openvino_register_sweep;
  auto groupable = [](const ov::Node* node) {
    return !ov::is_type<ov::op::v0::Constant>(node) && !ov::is_type<ov::op::v0::Parameter>(node);
  };
  int64_t fresh = 1;
  for (const OvValue& value : boundary) {
    int64_t group = 0;
    if (groupable(value.get_node()) && ov::snippets_fusion_group(*value.get_node(), group))
      fresh = std::max(fresh, (group < 0 ? -group : group) + 1);
  }
  auto mark = [](const ov::Node* node, int64_t group) {
    ov::set_snippets_fusion_group(std::const_pointer_cast<ov::Node>(node->shared_from_this()), group);
  };
  int64_t id = -fresh;
  for (size_t g = 0; g < sweep.partition.size(); ++g) {
    id = -(fresh + static_cast<int64_t>(g));
    for (const ov::Node* node : sweep.partition[g]) mark(node, id);
  }
  rs::NodeSet boundaryNodes;
  for (const OvValue& value : boundary) boundaryNodes.insert(value.get_node());
  rs::NodeSet grouped;
  for (const auto& group : sweep.partition) grouped.insert(group.begin(), group.end());
  for (const ov::Node* node : rs::slotNodes(boundaryNodes, outputs))
    if (groupable(node) && grouped.count(node) == 0) mark(node, id);
  return id;
}

// ADR-0141 "Registered traits reach admission": admitOpenVinoNodePolicy
// receives the bare OpenVinoExprLane, never a KernelLane<OpenVinoExprLane>
// whose own per-registration view would already carry the registered
// fmaPolicy -- the same shape CpuKernelExprLane.cpp's cpuSumRejection and
// TritonKernelExprLane.cpp's tritonFmaPolicy are in, and the same fix:
// kernelspec::activeAdmissionLaneTraits() when an erased admission call has
// bound one (a re-registration's override included), this lane's own default
// (SEPARATE, openVinoKernelLane()'s withFmaPolicy) otherwise. Without this,
// a re-registration of these tables under a different policy would decide
// axpy's product-fed sum exactly as if it were still SEPARATE, no matter what
// it actually registered.
kernelspec::RouteVerdict admitOpenVinoSum(const OpenVinoExprLane& lane, const ExprNode& node) {
  const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits();
  const kernelspec::NativeFmaPolicy policy =
      registered != nullptr ? registered->fmaPolicy : kernelspec::NativeFmaPolicy::SEPARATE;
  const int computeWidth = static_cast<int>(lane.compute.bitwidth());
  const int storageBits = static_cast<int>(lane.storage.bitwidth());
  const DataType computeType = kernelspec::openVinoStorageElements().dataTypeOf(lane.compute);
  return kernelspec::admitFmaSum(
      lane.exprGraph, node,
      kernelspec::contractionWalkPolicy(
          policy, computeType, [computeType] { return computeType; },
          [computeWidth, storageBits] { return kernelspec::storageRoundIsIdentity(computeWidth, storageBits); },
          nullptr));
}

// Whether operand `k` of a node of a storage-word scope is one the scope may read (openVinoFloat32ScopeOfIntegralWalk's
// rule (a)): a node of the scope itself; the value of a HALF word (its INT16 bits BITCAST to binary16, widened to
// FLOAT32); the value of a BFLOAT16 word (the word shifted into the high half of a FLOAT32 pattern, BITCAST); a value
// of the scope rounded to HALF / BFLOAT16 and widened back (a member's STORAGE_ROUND, which the storage-word program
// restates as those two conversions); or the BITCAST of a non-finite constant's FLOAT32 pattern (a UINT32 literal).
// Every one is a value a T word holds exactly, so the scope computes on exactly the floats native's T operators widen
// to.
bool openVinoStorageWordScopeOperand(const kernelspec::ExprGraph& graph, int32_t k) {
  const auto& nodes = graph.nodes();
  const auto at = [&nodes](int32_t i) -> const ExprNode* {
    return i >= 0 && static_cast<size_t>(i) < nodes.size() ? &nodes[static_cast<size_t>(i)] : nullptr;
  };
  const ExprNode* operand = at(k);
  if (operand == nullptr) return false;
  if (operand->computeType == DataType::FLOAT32) return true;
  if (operand->op == ExprOp::BITCAST) {
    const ExprNode* bits = at(operand->a);
    if (bits == nullptr) return false;
    if (bits->op == ExprOp::SHL) {
      const ExprNode* by = at(bits->b);
      return by != nullptr && by->op == ExprOp::CONST_F && by->f == 16.0;
    }
    return bits->op == ExprOp::CONST_F && bits->computeType == DataType::UINT32;
  }
  if (operand->op != ExprOp::CONVERT || kernelspec::exprConvertTarget(*operand) != DataType::FLOAT32) return false;
  const ExprNode* from = at(operand->a);
  if (from == nullptr) return false;
  if (from->op == ExprOp::BITCAST) {
    const ExprNode* bits = at(from->a);
    return bits != nullptr && bits->op == ExprOp::CONVERT && kernelspec::exprConvertTarget(*bits) == DataType::INT16;
  }
  if (from->op != ExprOp::CONVERT) return false;
  const DataType rounded = kernelspec::exprConvertTarget(*from);
  const ExprNode* value = at(from->a);
  return (rounded == DataType::HALF || rounded == DataType::BFLOAT16) && value != nullptr &&
         value->computeType == DataType::FLOAT32;
}

// Whether every value node `k` of a storage-word scope yields stays a T word (openVinoFloat32ScopeOfIntegralWalk's
// rule (b)): each user outside the scope is a CONVERT into HALF / BFLOAT16 (the word of a value, or a rounding) or a
// SELECT reading it as its condition only (a word selection), and the node is no output of the program.
bool openVinoStorageWordScopeSinks(const kernelspec::ExprGraph& graph, int32_t k) {
  for (int32_t o = 0; o < graph.outputCount(); ++o)
    if (graph.outputIndex(o) == k) return false;
  for (const ExprNode& user : graph.nodes()) {
    if (user.a != k && user.b != k && user.c != k) continue;
    if (user.computeType == DataType::FLOAT32) continue;
    if (user.op == ExprOp::CONVERT && user.a == k) {
      const DataType target = kernelspec::exprConvertTarget(user);
      if (target == DataType::HALF || target == DataType::BFLOAT16) continue;
    }
    if (user.op == ExprOp::SELECT && user.a == k && user.b != k && user.c != k) continue;
    return false;
  }
  return true;
}

// Whether `node` is a FLOAT32 comparison of two integers, each converted once to FLOAT32 (openVinoFloat32ScopeOfIntegralWalk's
// rule (c)): CMP_LT / LE / GT / GE / EQ / NE whose operands are both a CONVERT into FLOAT32 of a value the INTEGRAL
// walk holds as an integer (no float scope, no BITCAST, no CONVERT into a float). That is the compare-scalar rows'
// body (neq_scalar / gt_scalar / gte_scalar / lt_scalar / lte_scalar on their integer signature), which states
// native's own comparison: neq_scalar.cpp:34 `x->e<float>(0) != y->e<float>(0)` (and the same line in its four
// siblings), where e<float> is templatedGet<X, float> (NDArray.hXX:5866), static_cast<float> of the integer -- one
// round to nearest even per operand -- and the comparison is made on those floats. The walk's CONVERT is
// INTEGER_TO_FLOAT, the same one rounding, and this lane's realOf rounds once for every 32-bit-or-narrower integer, a
// UINT32 on the i32 carrier included (its 16-bit halves). So the comparison is native's on every operand, f32-exact or
// not, and its result is a truth value whoever reads it.
bool openVinoFloatComparisonOfIntegers(const kernelspec::ExprGraph& graph, const ExprNode& node) {
  switch (node.op) {
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE:
      break;
    default:
      return false;
  }
  const auto& nodes = graph.nodes();
  const auto at = [&nodes](int32_t i) -> const ExprNode* {
    return i >= 0 && static_cast<size_t>(i) < nodes.size() ? &nodes[static_cast<size_t>(i)] : nullptr;
  };
  const auto floatType = [](DataType dt) {
    return dt != DataType::UNKNOWN && kernelspec::elementTypeInfo(dt).isFloat();
  };
  for (const int32_t operand : {node.a, node.b}) {
    const ExprNode* convert = at(operand);
    if (convert == nullptr || convert->op != ExprOp::CONVERT ||
        kernelspec::exprConvertTarget(*convert) != DataType::FLOAT32 || floatType(convert->computeType))
      return false;
    const ExprNode* integer = at(convert->a);
    if (integer == nullptr || floatType(integer->computeType) || integer->op == ExprOp::BITCAST ||
        (integer->op == ExprOp::CONVERT && floatType(kernelspec::exprConvertTarget(*integer))))
      return false;
  }
  return true;
}

// A FLOAT32 scope of an INTEGRAL walk (ADR-0184's 2026-11-28 amendment): a node the central program annotates with
// FLOAT32 compute while the walk computes on the i32 carrier -- a storage-word chain's comparisons, member arithmetic
// and constants (ADR-0154 chain words). The lane runs it as the FLOAT walk it is, f32 Eltwise nodes over f32
// operands, on this StorageExact proof:
//  - the island holding an INTEGRAL dispatch compiles under inference_precision(f32): islandPrecisionsOf lists bf16
//    only for a BFLOAT16-compute dispatch, and islandPrecision takes a member of every dispatch's set
//    (OpenVinoGraphBackend.cpp);
//  - under it ConvertPrecision maps f32 to f32 (mappedElementType; transformation_pipeline.cpp:511-531), so no node the
//    scope builds is re-typed;
//  - every narrow value the scope hands to the integer walk -- the HALF / BFLOAT16 rounding a stored word is taken
//    from -- is built by the lane's one conversion adapter, which holds it StorageExact
//    (OpenVinoRealConversionLane::convert's holdStorage), and the StorageBitcastOp that reads its word marks that
//    producer StorageExact too (StorageBitcastOp's constructor).
// That proof is exact only for a scope of storage words, and this one predicate states that provenance. Admission
// (admitOpenVinoNodePolicy) and emission (emitOpenVinoNodePolicy) both ask it, with the statement's position fact:
//  (a) every operand a node of the scope reads is a value a HALF / BFLOAT16 word holds exactly, or a node of the scope
//      (openVinoStorageWordScopeOperand), and its only leaves are those and its constants: the row's FLOAT32
//      literals, which the value program emits at f32 in the same scope;
//  (b) every value of the scope leaves it as a T word (openVinoStorageWordScopeSinks);
//  or (c) the scope is one comparison of two integers each converted once to FLOAT32, native's e<float> comparison
//      (openVinoFloatComparisonOfIntegers);
//  and the statement is no position statement, which runs on the position carrier (OvPositionCarrierScope).
// (a) and (b) describe describeFusedElementwiseChain's storage-word program exactly (ADR-0154 chain words). Its scopes
// are the member bodies at T = float16 / bfloat16, which native evaluates in float through T's operators
// (float16.h / bfloat16.h), on values a T word holds exactly. The central integral float boundary
// (composeIntegralFloatReturn, KernelExprMath.cpp) fails both: it reads integer operands and narrows into an integer
// storage. Its FLOAT32 tag disagrees with native, whose integral p_* evaluate in DOUBLE (INC-5316b2c2fb35), so those
// cells decline (admitOpenVinoNodePolicy) until that central scope is widened, after which they are DOUBLE scopes
// under this lane's DOUBLE policy.
bool openVinoFloat32ScopeOfIntegralWalk(const OpenVinoExprLane& lane, const ExprNode& node, bool positionStatement) {
  if (positionStatement || !lane.integral || lane.compute != ov::element::i32 ||
      node.computeType != DataType::FLOAT32)
    return false;
  const int32_t index = openVinoWalkIndexOf(lane.exprGraph, node);
  if (index < 0) return false;
  if (openVinoFloatComparisonOfIntegers(*lane.exprGraph, node)) return true;
  if (kernelspec::exprOpArity(node.op) == 0 && node.op != ExprOp::CONST_F) return false;
  for (const int32_t operand : {node.a, node.b, node.c})
    if (operand >= 0 && !openVinoStorageWordScopeOperand(*lane.exprGraph, operand)) return false;
  return openVinoStorageWordScopeSinks(*lane.exprGraph, index);
}

// The lane as a FLOAT32 scope of an INTEGRAL walk runs it: a FLOAT walk's f32 compute, with no carrier.
void enterOpenVinoFloat32Scope(OpenVinoExprLane& lane) {
  lane.integral = false;
  lane.carriedBits = 0;
  lane.carriedSigned = true;
  lane.compute = ov::element::f32;
  lane.positionType = DataType::FLOAT32;
  lane.boundType = DataType::FLOAT32;
}

// The statement of a FLOAT32 scope runs on the lane itself under the scope (emitOpenVinoNodePolicy), the way a
// position statement runs under OvPositionCarrierScope, and the walk's own state is put back after it.
struct OvFloat32Scope {
  OvFloat32Scope(OpenVinoExprLane& lane, bool active)
      : lane_(lane),
        active_(active),
        integral_(lane.integral),
        carriedBits_(lane.carriedBits),
        carriedSigned_(lane.carriedSigned),
        compute_(lane.compute),
        positionType_(lane.positionType),
        boundType_(lane.boundType) {
    if (active_) enterOpenVinoFloat32Scope(lane);
  }
  ~OvFloat32Scope() {
    if (!active_) return;
    lane_.integral = integral_;
    lane_.carriedBits = carriedBits_;
    lane_.carriedSigned = carriedSigned_;
    lane_.compute = compute_;
    lane_.positionType = positionType_;
    lane_.boundType = boundType_;
  }
  OvFloat32Scope(const OvFloat32Scope&) = delete;
  OvFloat32Scope& operator=(const OvFloat32Scope&) = delete;

 private:
  OpenVinoExprLane& lane_;
  const bool active_;
  const bool integral_;
  const int carriedBits_;
  const bool carriedSigned_;
  const ov::element::Type compute_;
  const DataType positionType_;
  const DataType boundType_;
};

// A node at a precision the CPU plugin does not execute exactly. This lane is a vendor op list (ADR-0184): the
// vendor has no op for the node at that precision, so the slot is declined here and runs on another lane or as its
// own native op, outside the island. It is never a native region inside the island's ov::Model.
// The refusal is the vendor's element-type entry, keyed by (node, dtype) (ADR-0201 Decision 7.3): a named
// LIBRARY_LIMIT, never prose for the census to classify. A widen-only compute-type route does not lift it where
// native's result needs the 8-byte arithmetic itself; the RNG samplers are that case (ADR-0201 Decision 7.3).
kernelspec::RouteVerdict openVinoUncomputablePrecision(DataType type) {
  std::string reason = std::string("OpenVINO's CPU plugin has no exact op for a node computed in ") +
                       DataTypeUtils::asString(type);
  // admitOpenVinoNodePolicy's measurement: jit_uni_eltwise_generic loads and stores 1- and 4-byte precisions only.
  if (DataTypeUtils::sizeOfElement(type) == 8) reason += ": the plugin executes no Eltwise at an 8-byte element type";
  return kernelspec::RouteVerdict::libraryLimit("OPENVINO_ELTWISE_PRECISION", reason);
}

// The ops an INT64 / UINT64 walk (lane.carriedBits == 64) computes on the value's 16-bit limbs instead of an 8-byte
// Eltwise: kexprDirect's wideIntegerDirect (ADD, SUB, NEG, ABS and the integer-identity FLOOR / CEIL / RINT) and
// kexprCompare's limbsCompare branch (CMP_*). Admission and emission read this one list (ADR-0141).
bool openVinoWideIntegerOnLimbs(ExprOp op) {
  switch (op) {
    case ExprOp::ADD:
    case ExprOp::SUB:
    case ExprOp::NEG:
    case ExprOp::ABS:
    case ExprOp::FLOOR:
    case ExprOp::CEIL:
    case ExprOp::RINT:
    case ExprOp::CMP_LT:
    case ExprOp::CMP_LE:
    case ExprOp::CMP_GT:
    case ExprOp::CMP_GE:
    case ExprOp::CMP_EQ:
    case ExprOp::CMP_NE: return true;
    default: return false;
  }
}

// Every mapped scalar statement already returns a separately typed value.
// The compiler, not the caller, owns preserving that boundary when the shared
// graph forbids contraction. The installed SDK header is deliberately
// required: an unpatched vendor build fails closed.
kernelspec::RouteVerdict admitOpenVinoNodePolicy(
    const OpenVinoExprLane& lane, const ExprNode& node,
    kernelspec::ExprLaneTable<OpenVinoExprLane>::Admission original) {
  // All three branches below are hardware/plugin precision limits, not
  // upstream bugs. A DOUBLE scope is always declined (the plugin computes f64
  // in f32 and executes no 8-byte Eltwise); any other scope is realized only
  // as this lane's own element compute type.
  if (node.computeType == DataType::DOUBLE) return openVinoUncomputablePrecision(node.computeType);
  // A FLOAT32 scope of an INTEGRAL walk is admitted as the FLOAT walk it runs as, on its StorageExact proof
  // (openVinoFloat32ScopeOfIntegralWalk, asked with the position fact emission asks it with): every rule below, the
  // statement's own admission included, asked of the lane as the scope sets it (OvFloat32Scope at emission).
  // Two statements of the scope would read state the scope does not rescope, the walk's INT16 storage view
  // (lane.storage), and decline:
  //  - STORAGE_ROUND: kexprStorageRound would round the f32 value through the integer storage. The storage-word
  //    program restates every member's rounding as its two conversions (describeFusedElementwiseChain), so none
  //    reaches a scope from it;
  //  - a sum under a contracting policy: admitOpenVinoSum's walk reads the storage width. This lane registers
  //    SEPARATE arithmetic (openVinoKernelLane's withFmaPolicy), under which admitFmaSum admits every sum before
  //    reading any width, so the scope's sums are admitted only under SEPARATE.
  if (openVinoFloat32ScopeOfIntegralWalk(lane, node, kernelspec::activeExprNodeRunsOnPositionCarrier(node))) {
    if (node.op == ExprOp::STORAGE_ROUND)
      return kernelspec::RouteVerdict::decline(
          kernelspec::RouteCause::PRIMITIVE_ADMISSION,
          "OpenVINO declines a STORAGE_ROUND inside a FLOAT32 scope of an INTEGRAL walk: it would round through "
          "the walk's integer storage view, not the scope's float storage");
    const kernelspec::LaneTableTraits* registered = kernelspec::activeAdmissionLaneTraits();
    const kernelspec::NativeFmaPolicy policy =
        registered != nullptr ? registered->fmaPolicy : kernelspec::NativeFmaPolicy::SEPARATE;
    if ((node.op == ExprOp::ADD || node.op == ExprOp::SUB) && policy != kernelspec::NativeFmaPolicy::SEPARATE)
      return kernelspec::RouteVerdict::decline(
          kernelspec::RouteCause::PRIMITIVE_ADMISSION,
          "OpenVINO admits a sum inside a FLOAT32 scope of an INTEGRAL walk only under SEPARATE arithmetic: the "
          "contraction walk (admitOpenVinoSum) reads the walk's integer storage width, not the scope's");
    OpenVinoExprLane scoped = lane;
    enterOpenVinoFloat32Scope(scoped);
    return admitOpenVinoNodePolicy(scoped, node, original);
  }
  // Any other FLOAT32 scope of an i32 INTEGRAL walk reads or yields integers: the central integral float boundary
  // (composeIntegralFloatReturn), whose FLOAT32 tag is not native's DOUBLE evaluation (INC-5316b2c2fb35).
  if (lane.integral && lane.compute == ov::element::i32 && node.computeType == DataType::FLOAT32)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_ADMISSION,
        "OpenVINO admits a FLOAT32 scope of an INTEGRAL walk only over HALF / BFLOAT16 storage words or as one "
        "comparison of two integers each converted to FLOAT32 (ADR-0184, 2026-11-28): this scope reads or yields "
        "integers, the central integral float boundary whose FLOAT32 tag disagrees with native's DOUBLE evaluation "
        "(INC-5316b2c2fb35)");
  if (node.computeType != DataType::UNKNOWN) {
    ov::element::Type scopeElement = ov::element::dynamic;
    if (!kernelspec::openVinoStorageElements().find(node.computeType, scopeElement) || scopeElement != lane.compute)
      return openVinoUncomputablePrecision(node.computeType);
  }
  // lane.carriedBits == 64 is the ambient native INT64/UINT64 kernel (bound
  // once per kernel at bindTypes, never narrowed to the i32 carrier -- see
  // that function's own compute/positionType resolution). Every ExprOp this
  // table maps for an INTEGRAL lane becomes one of intel_cpu's Eltwise
  // Algorithm::Eltwise{Add,Subtract,Multiply,Negative,Divide,FloorMod,Select,
  // Less,Equal,...,BitwiseAnd/Or/Xor/LeftShift/RightShift} nodes (Select's own
  // mapping: post_ops.cpp:301, cpu_types.h:199). Measured against the vendored
  // OpenVINO 2026.0.0 tree, none of them execute an 8-byte element type
  // exactly on this plugin regardless of ov::StorageExact: the x64 JIT
  // executor's own precision gate (EltwiseJitExecutor::supports,
  // jit/eltwise.cpp:377-404) has no precision check at all on x86_64 (so
  // admission would reach codegen), and
  // jit_uni_eltwise_generic<isa>::load_scalar/load_vector
  // (kernels/x64/jit_uni_eltwise_generic.cpp:563-589,613-624) switch only on
  // 1- and 4-byte src_prc/dst_prc -- an 8-byte precision falls to
  // `default: OPENVINO_THROW("unsupported src_prc/prc: ...")`, a hard
  // compile_model() failure. For the algorithms JIT excludes outright
  // (EltwiseLog, EltwiseBitwiseLeftShift, EltwiseBitwiseRightShift;
  // jit/eltwise.cpp:396-401) the reference executor's own type mapping
  // (eltwise_implementations.cpp:146-155, `eltwiseReferenceTypeMapping` /
  // `bitwiseReferenceTypeMapping`) forces every precision outside
  // {u8,i8,u16,i16,i32} to f32 -- strictly worse than the i32 this lane
  // already carried before StorageExact, not a fix. Declining here, the same
  // way DOUBLE already is above, keeps ADR-0141 ("a lane admits exactly what
  // it can emit"): this measured incapability is recorded once, centrally,
  // not patched per op.
  // Scoped to the nodes that run an 8-byte Eltwise: a CONVERT out of the 64-bit value is the plugin's
  // Convert node, not an Eltwise (cpu_convert.cpp:543-575, a per-element static_cast), and what follows it
  // runs on i32 or f32. Admitted targets, each proven on the plugin's own code:
  //   FLOAT32: static_cast<float>(int64), one rounding (an integral source keeps its full range, :471-479).
  //   HALF: float16(static_cast<float>(x)) (float16.hpp:34), one rounding: every |x| < 2^24 is exact in f32,
  //     and every |x| >= 65520 is infinity either way (float16.cpp:87-91).
  //   BOOL: truthOfValue (Convert to f32, then an f32 NotEqual); the plugin's own i64 -> boolean clamps to
  //     [0, 1] (:563-565), so -5 would be false.
  //   8/16/32-bit integers: integerOf's Convert to i32 is static_cast's wrap (:555-558), then i32 wrapping.
  // No ISA the plugin runs on folds such a Convert into a consuming Eltwise's load (MergeConvertAndEltwise asks
  // Eltwise::canFuseParent, nodes/eltwise.cpp:1148-1168): x86_64 and RISC-V64 (its #else branch) fuse only a
  // u8/i8 -> f32 Convert, and ARM64 fuses only what EltwiseJitExecutor::supports accepts for the Convert's input
  // precisions, {f16, f32, i32, i8, u8} (executors/jit/eltwise.cpp:415-419, checked at :498-516) -- never i64 or
  // u64. So the admission needs no ISA in its key; arm64/riscv64 are an untested tier (ADR-0102).
  // The 64-bit Parameter itself is StorageExact (OpenVinoGraphBackend;
  // holdStorage's note), so the precision pass does not narrow it first.
  //   BFLOAT16: rounded once, never through the plugin's Convert (which rounds twice, static_cast<float> first):
  //     realOf's wideIntegerToBfloat16 takes the value's two words (StorageWordsOp, data movement), rounds its
  //     16-bit limbs to odd in FLOAT32 on the i32 carrier and narrows that to BFLOAT16.
  // DOUBLE and the 64 <-> 64 reinterpretation are not proven here.
  // WORDS_TO_64 / HIGH_WORD_64 are StorageWordsOp moves of the 8-byte value's i32 words (kexprWordsTo64 /
  // kexprHighWord64): data movement, no Eltwise at the 8-byte type, like the CONVERT targets below.
  const bool wordMove = node.op == ExprOp::WORDS_TO_64 || node.op == ExprOp::HIGH_WORD_64;
  // A position statement of the walk is no 8-byte Eltwise either: it runs on the i32 carrier whatever the walk computes
  // in (emitOpenVinoNodePolicy's OvPositionCarrierScope), decided by the one fact emission asks
  // (exprRunsOnPositionCarrier, here through the typed walk under admission). Its non-position operands are proven on
  // that carrier by central admission (checkComposedExprLane's operand bound).
  const bool positionCarrier = kernelspec::activeExprNodeRunsOnPositionCarrier(node);
  // Nor is a node that only moves the 8-byte value: a leaf (kexprInput's StorageExact Parameter, a Constant, a scalar
  // Parameter), SELECT (StorageSelectOp, a byte move), BITCAST (StorageBitcastOp) -- the central exprOpMovesBitsOnly
  // list -- and INPUT_GATHER (kexprInputGather: a Reshape + Gather of the stored element over the i32 index domain).
  // This policy is asked for every node (everyNode), leaves included, so without these no 8-byte walk was admitted.
  const bool movesBits = kernelspec::exprOpMovesBitsOnly(node.op) || node.op == ExprOp::INPUT_GATHER;
  // Nor is an op this lane composes on the 8-byte value's 16-bit limbs (openVinoWideIntegerOnLimbs): StorageWordsOp
  // moves and i32 limb arithmetic, e.g. RECURRENT_SCAN's INT64 gate graphs (counter < actualLen, counter + 1).
  const bool onLimbs = openVinoWideIntegerOnLimbs(node.op);
  if (lane.carriedBits == 64 && !wordMove && !positionCarrier && !movesBits && !onLimbs) {
    if (node.op != ExprOp::CONVERT) return openVinoUncomputablePrecision(lane.boundType);
    const DataType target = kernelspec::exprConvertTarget(node);
    switch (target) {
      case DataType::FLOAT32:
      case DataType::HALF:
      case DataType::BFLOAT16:
      case DataType::BOOL:
      case DataType::INT8:
      case DataType::INT16:
      case DataType::INT32:
      case DataType::UINT8:
      case DataType::UINT16:
      case DataType::UINT32:
        break;
      default:
        return openVinoUncomputablePrecision(lane.boundType);
    }
  }
  // A real value reaches INT64/UINT64 through the saturating composition (exactFloatToInt), whose 64-bit result is
  // assembled on 16-bit limbs of the i32 carrier and joined into its 8-byte storage by StorageWordsOp: from a FLOAT32
  // / HALF / BFLOAT16 value's FLOAT32 (exactFloatToWideInt), and from a DOUBLE value's own bit fields
  // (exactDoubleToWideInt). No 8-byte Eltwise and no f64 arithmetic runs, so no CONVERT into a 64-bit integer is
  // declined here.
  // Reads the registered fmaPolicy (above), not a hardcoded SEPARATE
  // assumption: a product-fed ADD/SUB is declined under VENDOR_DECIDES
  // without the approximate-numerics permission, same as every other
  // contracting lane; under this lane's own SEPARATE/CONTRACT_ONE_PRODUCT
  // default (the only policy ever registered for real routing today)
  // admitFmaSum's own short-circuit keeps this "" exactly as before.
  if (lane.compute.is_real() && (node.op == ExprOp::ADD || node.op == ExprOp::SUB)) {
    const kernelspec::RouteVerdict contraction = admitOpenVinoSum(lane, node);
    if (!contraction.empty()) return contraction;
  }
  return original == nullptr ? kernelspec::RouteVerdict() : original(lane, node);
}

// The native CPU build this host lane answers to rounds every float multiply
// and add on its own (no FMA ISA in its flags), so an unmarked MUL / ADD / SUB
// is as much a contraction boundary here as a noContraction node: the
// plugin's FMA routes would otherwise fuse a product into its sum.
bool openVinoContractionSite(const OpenVinoExprLane& lane, ExprOp op) {
  return lane.compute.is_real() && (op == ExprOp::MUL || op == ExprOp::ADD || op == ExprOp::SUB);
}

// The node policy (ExprLaneTable::nodePolicy, every node): this lane's realization of the typed plan (ADR-0161), by
// the rule NodePolicyTemplates.h's ScopedComputeNodePolicy states. Operand k reaches the statement in the type the plan
// reads it in (ExprStatementArgs::operandTypeOf), converted exactly where its child holds another type (heldTypeOf):
// never a raw predicate, and an operand the plan states no type for is left as it is. The conversion is the lane's one
// CONVERT statement (kexprConvert) asked for the plan's type. A node runs on the lane itself, never a rescoped copy:
// admitOpenVinoNodePolicy admits an annotated precision only where it is this lane's own compute element, or a FLOAT32
// scope of an INTEGRAL walk, whose statement runs on the lane under OvFloat32Scope. The
// statement returns the value it holds and nothing converts it: exprValueType answers what that value holds and
// emitExpr cross-checks it against the plan after the node. A CONVERT is the one statement whose target the lane
// records (typedNode), because the value it returns can rest on the same carrier as its operand. What remains is this
// lane's own: the contraction boundary of a float MUL / ADD / SUB and of a noContraction node.
// Positions on the i32 carrier (ADR-0154). A position statement is a node the typed plan holds as a position
// (ExprStatementArgs::position) or a comparison of one. Every position of this lane rests on the i32 carrier as the
// signed 32-bit integer its INT64 value is -- exact ONLY because central admission proves every position node of
// this positionsOnNarrowCarrier() lane within narrowPositionCarrierRange and declines the slot otherwise
// (KernelExprEmitter.h checkComposedExprLane, the derived-position bound): a position that cannot be proven to fit
// leaves the lane at admission and never wraps here. Each statement runs on that carrier whatever the walk computes
// in (an 8/16-bit or unsigned carrier, a float or 8-byte walk): its arithmetic is the INT32 carrier's, its order
// signed, its quotient C's. One carrier for every position replaces the i64 positions the plugin's precision pass
// narrowed on one side of a join only (a held i64 Constant beside a narrowed i32 line: "Arguments do not have the
// same element type" in compile_model) and the per-join conversions that patched that.
struct OvPositionCarrierScope {
  OvPositionCarrierScope(OpenVinoExprLane& lane, bool active)
      : lane_(lane),
        active_(active),
        integral_(lane.integral),
        carriedBits_(lane.carriedBits),
        carriedSigned_(lane.carriedSigned),
        compute_(lane.compute),
        positionType_(lane.positionType) {
    if (!active_) return;
    lane.integral = true;
    lane.carriedBits = 32;
    lane.carriedSigned = true;
    lane.compute = ov::element::i32;
    lane.positionType = DataType::INT32;
  }
  ~OvPositionCarrierScope() {
    if (!active_) return;
    lane_.integral = integral_;
    lane_.carriedBits = carriedBits_;
    lane_.carriedSigned = carriedSigned_;
    lane_.compute = compute_;
    lane_.positionType = positionType_;
  }
  OvPositionCarrierScope(const OvPositionCarrierScope&) = delete;
  OvPositionCarrierScope& operator=(const OvPositionCarrierScope&) = delete;

 private:
  OpenVinoExprLane& lane_;
  const bool active_;
  const bool integral_;
  const int carriedBits_;
  const bool carriedSigned_;
  const ov::element::Type compute_;
  const DataType positionType_;
};

// Operand `value` of a position statement, which the typed plan reads as INT64, on the i32 carrier the statement runs
// on. Central admission (KernelExprEmitter.h checkComposedExprLane, the operand bound after the derived-position
// bound) admits the statement only where every such operand that is no position is a value of the carrier: its held
// type converts into it whole, or its own bound lies within it, or it is an integer a modular node (ADD / SUB / MUL /
// BIT_AND / BIT_OR / BIT_XOR) reads, whose proven result is its value modulo 2^32. So each converts exactly here: a
// position and a 32-bit integer already rest on the carrier (a UINT32 as its bits, the value itself where proven, its
// residue where modular); a truth value and every other integer (an 8/16-bit one extended, an 8-byte one wrapped by
// the plugin's Convert, cpu_convert.cpp:555-558) convert to i32; a real value converts by the saturating rule
// (kexprConvert into INT32), exact on a proven value.
OvValue positionOperandOnCarrier(OpenVinoExprLane& lane, const OvExprArgs& args, const OvValue& value) {
  const ov::element::Type& element = value.get_element_type();
  if (element == ov::element::i32) return value;
  if (element == ov::element::boolean || element.is_integral_number()) return convertTo(value, ov::element::i32);
  if (element.is_real()) {
    ExprNode conversion{};
    conversion.op = ExprOp::CONVERT;
    conversion.index = static_cast<int32_t>(DataType::INT32);
    const OvExprArgs request{conversion, &value, nullptr, nullptr, false, args.values};
    return kexprConvert(lane, request);
  }
  THROW_EXCEPTION((std::string("OpenVinoKernelExprLane: a ") + element.get_type_name() +
                   " value is neither an integer, a truth value nor a real value: it has no conversion onto the i32 "
                   "carrier a position rests on")
                      .c_str());
  return value;
}

OvValue emitOpenVinoNodePolicy(
    OpenVinoExprLane& lane, const OvExprArgs& args,
    kernelspec::ExprLaneTable<OpenVinoExprLane>::Statement original) {
  lane.typedNode = nullptr;
  lane.typedAs = DataType::UNKNOWN;
  // A CONVERT the plan holds as a position into INT64 (a coordinate taken into the position type) is that operand on
  // the carrier: the position it names rests there.
  if (args.node.op == ExprOp::CONVERT && args.position && !args.booleanResult && args.a != nullptr &&
      kernelspec::exprConvertTarget(args.node) == DataType::INT64) {
    const OvValue onCarrier = positionOperandOnCarrier(lane, args, *args.a);
    lane.recordPosition(onCarrier);
    return onCarrier;
  }
  const bool positionStatement = args.runsOnPositionCarrier();
  OvValue converted[3];
  const OvValue* operands[3] = {args.a, args.b, args.c};
  const int32_t children[3] = {args.node.a, args.node.b, args.node.c};
  for (int slot = 0; slot < 3; ++slot) {
    if (operands[slot] == nullptr || args.rawTruthinessOf(children[slot]) != DataType::UNKNOWN) continue;
    const DataType from = args.heldTypeOf(children[slot]);
    const DataType to = args.operandTypeOf(slot);
    if (positionStatement && to == DataType::INT64) {
      // The plan's position promotion (an operand beside a position read as INT64) lands on the carrier, an operand
      // already held as INT64 (an INT64 input, a 64-bit CONVERT) included: the statement runs on i32.
      converted[slot] = positionOperandOnCarrier(lane, args, *operands[slot]);
    } else {
      if (from == DataType::UNKNOWN || to == DataType::UNKNOWN || from == to) continue;
      ExprNode conversion{};
      conversion.op = ExprOp::CONVERT;
      conversion.index = static_cast<int32_t>(to);
      const OvExprArgs request{conversion, operands[slot], nullptr, nullptr, false, args.values};
      converted[slot] = kexprConvert(lane, request);
    }
    operands[slot] = &converted[slot];
  }
  // The args copied whole (raw truthiness, the held-type plan, the loop fields), only a / b / c replaced.
  OvExprArgs typed = args;
  typed.a = operands[0];
  typed.b = operands[1];
  typed.c = operands[2];
  OvValue result;
  // Decided on the walk's own state, before any scope changes it, by admission's own predicate.
  const bool float32Scope = openVinoFloat32ScopeOfIntegralWalk(lane, args.node, positionStatement);
  {
    // The statement and its contraction marks run on the position carrier when it is one: an i32 position is no float
    // contraction site. A FLOAT32 scope of an INTEGRAL walk runs as a FLOAT walk, its float MUL / ADD / SUB a
    // contraction site like any other.
    const OvPositionCarrierScope carrier(lane, positionStatement);
    const OvFloat32Scope floatScope(lane, float32Scope);
    result = original(lane, typed);
    // A CONVERT's target, and a BITCAST's (the plan's held type: kexprBitcast leaves an integer result on the carrier),
    // can rest on the same carrier as another type's value.
    if ((args.node.op == ExprOp::CONVERT || args.node.op == ExprOp::BITCAST) && result.get_node() != nullptr) {
      const DataType target =
          args.node.op == ExprOp::CONVERT ? kernelspec::exprConvertTarget(args.node) : args.held;
      if (restsAt(target, result.get_element_type())) {
        lane.typedNode = result.get_node();
        lane.typedAs = target;
      }
    }
    if (args.node.noContraction) {
      if (args.node.op == ExprOp::STORAGE_ROUND || kernelspec::exprOpArity(args.node.op) == 0)
        ov::mark_fp_rounding_boundary(result.get_node_shared_ptr());
      else
        ov::disable_fp_contract(result.get_node_shared_ptr());
    } else if (openVinoContractionSite(lane, args.node.op)) {
      ov::disable_fp_contract(result.get_node_shared_ptr());
    }
  }
  if (positionStatement && !args.booleanResult) lane.recordPosition(result);
  return result;
}

// The element type a POSITION_WORD leaves in. A word the plan holds at 64 bits (an 8-byte integral invocation's)
// leaves as that integer through storage64OfWords; every other leaves in lane.compute. The count leaves (OUTPUT_COORD,
// OUTPUT_EXTENT, REDUCE_POSITION) do not read this: a position rests on the i32 carrier (emitOpenVinoNodePolicy), and a
// float walk's coordinate that is no position is its compute.
ov::element::Type ovCountLeafElement(const OpenVinoExprLane& lane, DataType held) {
  if (lane.integral && held != DataType::UNKNOWN && kernelspec::elementTypeInfo(held).isInteger() &&
      !carriedInteger(held))
    return kernelspec::openVinoStorageElements()(held);
  return lane.compute;
}

// ExprOp::OUTPUT_COORD (ADR-0134): the destination element's own coordinate along output axis
// args.node.index, under the stage's own output shape (lane.shape, bound in beginKernel above via
// stageOutputShape). ov::op::v4::Range saturates at INT32_MAX regardless of declared element type
// (DspOpenVinoIntegerPrecisionTest), so the FULL flat index POSITION_WORD needs is built from limb lines
// instead (kexprPositionWord below); a per-axis coordinate is bounded by that one axis's own extent instead, always
// far below INT32_MAX for any realizable tensor, and shapes are static per compile here, so the
// same compile-time-constant path tokenIota (below) already uses for its own single-axis IOTA
// applies directly, with no runtime Range at all. Reuses tokenIota's exact technique: an
// extent-sized ov::op::v0::Constant in lane.compute (Constant::create converts the int64 host
// positions to whichever element type lane.compute already is, so this leaf carries OUTPUT_COORD's
// dual integral/float meaning with no separate conversion step), Reshaped into a broadcastable
// [1,...,extent,...,1] layout and kept out of constant folding like tokenIota's own Reshape, then an
// explicit ov::op::v3::Broadcast to the full lane.shape (tokenBroadcast's own idiom below) since --
// unlike tokenIota's token, meant for a later OFFSET/BELOW combination -- this leaf's result is
// consumed directly as a whole-tensor ExprGraph value like any other MAP node here.
OvValue kexprOutputCoord(OpenVinoExprLane& lane, const OvExprArgs& args) {
  // A negative index counts from the end (kernelspec::exprOutputCoordAxis against lane.shape), so outputCoord(-1)
  // reads the last axis at any rank.
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("OpenVinoKernelExprLane: OUTPUT_COORD axis out of range");
  const auto axis = static_cast<size_t>(resolved);
  const LongType extent = lane.shape[axis];
  const ov::element::Type lineType = args.position ? ov::element::i32 : lane.compute;
  OvValue line;
  if (extent > 256 && extent <= static_cast<LongType>(std::numeric_limits<int32_t>::max()) &&
      (lineType == ov::element::i32 || lineType == ov::element::i64 || lineType == ov::element::f32)) {
    const auto range = std::make_shared<ov::op::v4::Range>(
        i32Constant(0), i32Constant(static_cast<int32_t>(extent)), i32Constant(1), ov::element::i32);
    ov::pass::disable_constant_folding(range);
    line = lineType == ov::element::i32 ? range->output(0) : convertTo(range->output(0), lineType);
    if (lineType != ov::element::i32) ov::pass::disable_constant_folding(line.get_node_shared_ptr());
  } else {
    std::vector<int64_t> positions(static_cast<size_t>(extent));
    for (LongType c = 0; c < extent; ++c) positions[static_cast<size_t>(c)] = c;
    // A position coordinate rests on the i32 carrier (an INT8 row's coordinate 300 is 300, as native's INT64 is); a float
    // walk's coordinate that is no position is its compute.
    line = ov::op::v0::Constant::create(lineType, ov::Shape{static_cast<size_t>(extent)}, positions)->output(0);
  }
  if (lane.chunkAxis0Rows > 0 && axis == 0 && lane.chunkAxis0Iter.get_node_shared_ptr()) {
    const OvValue iterCast =
        (lineType == lane.chunkAxis0Iter.get_element_type())
            ? lane.chunkAxis0Iter
            : std::make_shared<ov::op::v0::Convert>(lane.chunkAxis0Iter, lineType)->output(0);
    const OvValue strideVal =
        ov::op::v0::Constant::create(lineType, ov::Shape{}, std::vector<int64_t>{lane.chunkAxis0Rows})->output(0);
    const OvValue base = std::make_shared<ov::op::v1::Multiply>(iterCast, strideVal)->output(0);
    line = std::make_shared<ov::op::v1::Add>(line, base)->output(0);
  }
  std::vector<int64_t> broadcastable(lane.shape.size(), 1);
  broadcastable[axis] = extent;
  const auto broadcastableShapeConst =
      ov::op::v0::Constant::create(ov::element::i64, {broadcastable.size()}, broadcastable);
  const auto placed =
      std::make_shared<ov::op::v1::Reshape>(line, broadcastableShapeConst->output(0), false);
  ov::pass::disable_constant_folding(placed);
  const std::vector<int64_t> dims(lane.shape.begin(), lane.shape.end());
  for (int64_t d : dims) {
    if (d == 0) {
      const ov::Shape ovShape(dims.begin(), dims.end());
      return ov::op::v0::Constant::create(line.get_element_type(), ovShape, std::vector<int64_t>{})->output(0);
    }
  }
  const auto targetShapeConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
  return std::make_shared<ov::op::v3::Broadcast>(placed->output(0), targetShapeConst->output(0),
                                                  ov::op::BroadcastType::NUMPY)
      ->output(0);
}

// ExprOp::OUTPUT_EXTENT: the extent of output axis args.node.index under lane.shape -- the bound the coordinate
// kexprOutputCoord above reads stays below, the same value for every element. Shapes are static per compile, so it is a
// compile-time constant: the one typed-literal path every CONST_F takes (literalValue over resolveExprLiteral, which
// packs a narrow integral width into the lane's i32 carrier exactly as a CONST_F of that value would), Broadcast to the
// whole lane.shape like OUTPUT_COORD and kept out of constant folding. A negative index counts from the end
// (kernelspec::exprOutputCoordAxis against lane.shape).
OvValue kexprOutputExtent(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const int resolved = kernelspec::exprOutputCoordAxis(args.node.index, lane.shape.size());
  if (resolved < 0) THROW_EXCEPTION("OpenVinoKernelExprLane: OUTPUT_EXTENT axis out of range");
  const LongType axisExtent = (lane.chunkAxis0Rows > 0 && resolved == 0 && !lane.chunkFullShape.empty())
                                  ? lane.chunkFullShape[0]
                                  : lane.shape[static_cast<size_t>(resolved)];
  // A position extent rests on the i32 carrier (emitOpenVinoNodePolicy; admission proves it within INT32); every other
  // is the typed literal of the compute.
  const OvValue extent =
      args.position
          ? i32Constant(static_cast<int32_t>(axisExtent))
          : literalValue(lane, kernelspec::resolveExprLiteral(static_cast<double>(axisExtent), lane.boundCompute(),
                                                              lane.integerWidth() != 0));
  const std::vector<int64_t> dims(lane.shape.begin(), lane.shape.end());
  for (int64_t d : dims) {
    if (d == 0) {
      const ov::Shape ovShape(dims.begin(), dims.end());
      return ov::op::v0::Constant::create(extent.get_element_type(), ovShape, std::vector<int64_t>{})->output(0);
    }
  }
  const auto targetShapeConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
  const auto whole = std::make_shared<ov::op::v3::Broadcast>(extent, targetShapeConst->output(0),
                                                             ov::op::BroadcastType::NUMPY);
  ov::pass::disable_constant_folding(whole);
  return whole->output(0);
}

// ExprOp::REDUCE_POSITION (ReduceContract.h's matchPositionProgram): lane.reduceFoldShape/reduceFoldAxes
// are bound above (struct comment) for the duration of this pass's own .map() call. This wholeSpace lane
// has no per-element position (POSITION_WORD's own comment below explains why a v4::Range-based one does
// not map), so it builds the position the same way kexprOutputCoord just above builds one output axis's
// own coordinate: a compile-time Constant(0..extent-1) per reduced axis, Reshaped (disable_constant_folding,
// same as kexprOutputCoord) into a broadcastable layout and Broadcast to the full pre-reduction shape, each
// weighted by that axis's own C-order stride AMONG JUST THE REDUCED AXES and folded together -- a
// per-axis-stride fold over just the reduced axes of this pass's own presented shape, rather than every
// axis of one operand (ExprOp::INPUT_GATHER's own row-major offset, which routes through KernelSpec's
// TensorizedCarriedRegion::gather instead). The fold runs in i64 (the same runtime index domain
// tensorizedGather's offsets use) and converts to lane.compute only at the end, so a large stride product
// never loses precision the way folding directly in a float lane.compute could.
OvValue kexprReduceOrdinal(OpenVinoExprLane& lane, const OvExprArgs& args) {
  if (!lane.reduceFoldBound)
    THROW_EXCEPTION("OpenVinoKernelExprLane: REDUCE_POSITION reached before emittedPass bound a reduce fold shape");
  const std::vector<LongType>& shape = lane.reduceFoldShape;
  const std::vector<int>& axes = lane.reduceFoldAxes;
  if (axes.empty()) THROW_EXCEPTION("OpenVinoKernelExprLane: REDUCE_POSITION reached with no reduced axes bound");
  std::vector<int64_t> strides(axes.size(), 1);
  for (size_t ri = 1; ri < axes.size(); ++ri) {
    const size_t i = axes.size() - 1 - ri;
    strides[i] = strides[i + 1] * static_cast<int64_t>(shape[static_cast<size_t>(axes[i + 1])]);
  }
  const std::vector<int64_t> dims(shape.begin(), shape.end());
  for (int64_t d : dims) {
    if (d == 0) {
      const ov::Shape emptyShape(dims.begin(), dims.end());
      return ov::op::v0::Constant::create(ov::element::i64, emptyShape, std::vector<int64_t>{})->output(0);
    }
  }
  const auto targetShapeConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
  auto axisCoord = [&](int axis) {
    const LongType extent = shape[static_cast<size_t>(axis)];
    std::vector<int64_t> positions(static_cast<size_t>(extent));
    for (LongType c = 0; c < extent; ++c) positions[static_cast<size_t>(c)] = c;
    const auto line =
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{static_cast<size_t>(extent)}, positions);
    std::vector<int64_t> broadcastable(shape.size(), 1);
    broadcastable[static_cast<size_t>(axis)] = extent;
    const auto broadcastableShapeConst =
        ov::op::v0::Constant::create(ov::element::i64, {broadcastable.size()}, broadcastable);
    const auto placed =
        std::make_shared<ov::op::v1::Reshape>(line->output(0), broadcastableShapeConst->output(0), false);
    ov::pass::disable_constant_folding(placed);
    return std::make_shared<ov::op::v3::Broadcast>(placed->output(0), targetShapeConst->output(0),
                                                    ov::op::BroadcastType::NUMPY)
        ->output(0);
  };
  OvValue position = axisCoord(axes[0]);
  if (strides[0] != 1) {
    const auto scale = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{strides[0]});
    position = std::make_shared<ov::op::v1::Multiply>(position, scale->output(0))->output(0);
  }
  for (size_t i = 1; i < axes.size(); ++i) {
    OvValue term = axisCoord(axes[i]);
    if (strides[i] != 1) {
      const auto scale = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{strides[i]});
      term = std::make_shared<ov::op::v1::Multiply>(term, scale->output(0))->output(0);
    }
    position = std::make_shared<ov::op::v1::Add>(position, term)->output(0);
  }
  // The position rests on the i32 carrier (emitOpenVinoNodePolicy); the i64 fold above is the plugin's own index
  // domain, narrowed with it.
  return convertTo(position, args.position ? ov::element::i32 : lane.compute);
}

// ExprOp::POSITION_WORD (ADR-0141 RNG contract, KernelExpr.h): word args.node.index (0 = bits 0-31, 1 = bits 32-63)
// of the destination element's own flat C-order position under lane.shape (stageOutputShape, as OUTPUT_COORD reads),
// the counter word native's Philox block reads. This wholeSpace lane has no per-element position and
// ov::op::v4::Range saturates at INT32_MAX (DspOpenVinoIntegerPrecisionTest), and central admission does not bound
// a POSITION_WORD by the position carrier (propagateExprPositions marks no word as a position), so the words are
// built exactly for any flat index, with no 64-bit Eltwise (the plugin folds an i64 computation to i32,
// admitOpenVinoNodePolicy):
//  - axis a's contribution c * stride_a (c in [0, extent_a), stride_a its C-order stride) is a uint64 the host splits
//    into its four 16-bit limbs. Limb k of axis a is an extent-sized i32 Constant line in [0, 0xFFFF] on the
//    broadcastable [1, .., extent_a, .., 1] layout, its Reshape kept out of constant folding as kexprOutputCoord's.
//    A line that is zero everywhere is not built;
//  - S_k, the numpy-broadcast Add of limb k's lines, is below rank * 2^16 <= 2^21: exact in the i32 Add, and in any f32
//    the plugin could run it in;
//  - the carry chain q_k = S_k + (q_{k-1} >> 16), r_k = q_k & 0xFFFF keeps every q_k non-negative and below 2^22, and
//    the flat position is r_3 r_2 r_1 r_0: word 0 = (r_1 << 16) | r_0, word 1 = (r_3 << 16) | r_2 (limbsToWords' join),
//    the UINT32 word held as i32 bits, as the carrier holds every UINT32.
// Word 0 needs limbs 0 and 1 only. The word is Broadcast to lane.shape. A word the plan holds at 64 bits leaves as
// that integer through storage64OfWords (high word 0), never an 8-byte Eltwise. Past 2^31 elements the lines meet only
// Broadcast, Reshape and Add (Add and Reshape are measured exact at that size, DspOpenVinoIntegerPrecisionTest;
// Gather is the family that is not).
bool broadcastIsIdentity(const OvValue& value, const std::vector<LongType>& target);

// A 4-byte scalar i32 zero derived from a static non-empty <=32-bit integral island input
// (e.g. Philox runtimeState u32[4]). Anchoring a large (>256-element) kexprPositionWord 1D
// limb line with BitwiseOr(placed, zeroAnchor) marks the position-word subgraph non-constant
// for OpenVINO's CPU plugin Graph::InitGraph(), preventing InitConstantGraph() from eagerly
// executing and permanently caching every 8+ GiB constant-only intermediate (position words +
// Round 0 mulHi) at compile_model() time without MemoryControl buffer reuse.
OvValue nonConstantZeroAnchor(const OpenVinoExprLane& lane) {
  for (const OvValue& stream : lane.streams) {
    if (!stream.get_node_shared_ptr()) continue;
    const ov::PartialShape& ps = stream.get_partial_shape();
    if (!ps.is_static()) continue;
    if (ov::shape_size(ps.to_shape()) == 0) continue;
    const ov::element::Type et = stream.get_element_type();
    if (!et.is_integral_number() || et.bitwidth() > 32) continue;
    const auto flatShape = ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{-1});
    const OvValue flat = std::make_shared<ov::op::v1::Reshape>(stream, flatShape->output(0), false)->output(0);
    const OvValue e0 =
        std::make_shared<ov::op::v8::Gather>(flat, i32Constant(0), i32Constant(0))->output(0);
    const OvValue asI32 =
        (et == ov::element::i32) ? e0 : std::make_shared<ov::op::v0::Convert>(e0, ov::element::i32)->output(0);
    return std::make_shared<ov::op::v13::BitwiseAnd>(asI32, i32Constant(0))->output(0);
  }
  return {};
}

OvValue kexprPositionWord(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const int word = args.node.index;
  if (word != 0 && word != 1)
    THROW_EXCEPTION("OpenVinoKernelExprLane: POSITION_WORD selects word 0 (low) or word 1 (high)");
  const std::vector<LongType>& shape = lane.shape;
  const bool chunked = lane.chunkAxis0Rows > 0 && lane.chunkAxis0Iter.get_node_shared_ptr() &&
                       lane.chunkFullShape.size() == shape.size();
  const std::vector<LongType>& fullShape = chunked ? lane.chunkFullShape : shape;
  const size_t rank = shape.size();
  uint64_t totalElements = 1;
  bool totalOverflow = false;
  for (LongType dim : fullShape) {
    if (dim <= 0) {
      totalElements = 0;
      totalOverflow = false;
      break;
    }
    const auto d = static_cast<uint64_t>(dim);
    if (totalElements > std::numeric_limits<uint64_t>::max() / d) {
      totalOverflow = true;
      break;
    }
    totalElements *= d;
  }
  const ov::element::Type element = ovCountLeafElement(lane, args.held);
  // Every flat index in [0, totalElements) fits in 32 bits whenever totalElements <= 2^32,
  // so word 1 (bits 32..63) is identically 0 across the entire tensor. Returning a non-folding
  // scalar-Broadcast 0 avoids emitting 11 full-tensor limb/carry arrays just to compute zero,
  // and OpenVinoExprLane::bind unwraps it back to a 4-byte scalar 0 for elementwise consumers.
  if (word == 1 && !totalOverflow && totalElements <= (uint64_t{1} << 32)) {
    OvValue wordValue = i32Constant(0);
    if (totalElements == 0) {
      const ov::Shape emptyShape(shape.begin(), shape.end());
      wordValue = ov::op::v0::Constant::create(ov::element::i32, emptyShape, std::vector<int32_t>{})->output(0);
    } else if (!broadcastIsIdentity(wordValue, shape)) {
      const std::vector<int64_t> dims(shape.begin(), shape.end());
      const auto targetShapeConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
      const auto whole =
          std::make_shared<ov::op::v3::Broadcast>(wordValue, targetShapeConst->output(0), ov::op::BroadcastType::NUMPY);
      ov::pass::disable_constant_folding(whole);
      wordValue = whole->output(0);
    }
    if (element.bitwidth() == 64) return storage64OfWords(wordValue, bitAnd(wordValue, i32Constant(0)), element);
    return wordValue;
  }
  const OvValue anchor = (totalOverflow || totalElements > 256) ? nonConstantZeroAnchor(lane) : OvValue{};
  std::vector<uint64_t> strides(rank, 1);
  for (size_t i = rank; i > 1; --i) strides[i - 2] = strides[i - 1] * static_cast<uint64_t>(fullShape[i - 1]);
  const size_t limbsNeeded = word == 0 ? 2 : 4;
  std::array<OvValue, 4> sums{};
  std::array<bool, 4> summed{};
  if (chunked && rank > 0) {
    const uint64_t chunkStride = static_cast<uint64_t>(lane.chunkAxis0Rows) * strides[0];
    const OvValue iterI32 =
        (lane.chunkAxis0Iter.get_element_type() == ov::element::i32)
            ? lane.chunkAxis0Iter
            : std::make_shared<ov::op::v0::Convert>(lane.chunkAxis0Iter, ov::element::i32)->output(0);
    const auto chunkCount = static_cast<size_t>(lane.chunkAxis0Count);
    for (size_t k = 0; k < limbsNeeded; ++k) {
      std::vector<int32_t> chunkLine(chunkCount);
      bool nonzero = false;
      for (size_t t = 0; t < chunkCount; ++t) {
        chunkLine[t] = static_cast<int32_t>(((static_cast<uint64_t>(t) * chunkStride) >> (16 * k)) & 0xFFFFu);
        nonzero = nonzero || chunkLine[t] != 0;
      }
      if (!nonzero) continue;
      const auto table = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{chunkCount}, chunkLine);
      sums[k] = std::make_shared<ov::op::v8::Gather>(table->output(0), iterI32, i32Constant(0))->output(0);
      summed[k] = true;
    }
  }
  for (size_t a = 0; a < rank; ++a) {
    const auto extent = static_cast<size_t>(shape[a]);
    std::vector<int64_t> broadcastable(rank, 1);
    broadcastable[a] = static_cast<int64_t>(extent);
    for (size_t k = 0; k < limbsNeeded; ++k) {
      std::vector<int32_t> line(extent);
      bool nonzero = false;
      for (size_t c = 0; c < extent; ++c) {
        line[c] = static_cast<int32_t>(((static_cast<uint64_t>(c) * strides[a]) >> (16 * k)) & 0xFFFFu);
        nonzero = nonzero || line[c] != 0;
      }
      if (!nonzero) continue;
      const auto constant = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{extent}, line);
      const OvValue layout = i32VectorConstant(broadcastable);
      const auto placed = std::make_shared<ov::op::v1::Reshape>(constant->output(0), layout, false);
      ov::pass::disable_constant_folding(placed);
      OvValue placedVal = placed->output(0);
      if (!summed[k] && anchor.get_node_shared_ptr()) {
        placedVal = std::make_shared<ov::op::v13::BitwiseOr>(placedVal, anchor)->output(0);
      }
      sums[k] = summed[k] ? std::make_shared<ov::op::v1::Add>(sums[k], placedVal)->output(0) : placedVal;
      summed[k] = true;
    }
  }
  const OvValue sixteen = i32Constant(16);
  std::array<OvValue, 4> limbs{};
  OvValue carry;
  bool carried = false;
  for (size_t k = 0; k < limbsNeeded; ++k) {
    OvValue q;
    if (summed[k] && carried)
      q = std::make_shared<ov::op::v1::Add>(sums[k], carry)->output(0);
    else if (summed[k])
      q = sums[k];
    else if (carried)
      q = carry;
    if (!summed[k] && !carried) {
      limbs[k] = i32Constant(0);
      continue;
    }
    limbs[k] = bitAnd(q, limbMask());
    carry = shiftRight(q, sixteen);
    carried = true;
  }
  const size_t low = 2 * static_cast<size_t>(word);
  const OvValue bits = bitOr(shiftLeft(limbs[low + 1], sixteen), limbs[low]);
  OvValue wordValue = bits;
  if (!broadcastIsIdentity(bits, shape)) {
    const std::vector<int64_t> dims(shape.begin(), shape.end());
    const auto targetShapeConst = ov::op::v0::Constant::create(ov::element::i64, {dims.size()}, dims);
    const auto whole =
        std::make_shared<ov::op::v3::Broadcast>(bits, targetShapeConst->output(0), ov::op::BroadcastType::NUMPY);
    ov::pass::disable_constant_folding(whole);
    wordValue = whole->output(0);
  }
  if (element.bitwidth() == 64) return storage64OfWords(wordValue, bitAnd(wordValue, i32Constant(0)), element);
  return wordValue;
}

// POSITION_WORD is INTEGRAL-only (no float meaning, KernelExpr.h): kexprPositionWord's word is a UINT32 on the i32
// carrier, so it is admitted where the walk computes on that carrier. Any other walk declines the slot, which runs
// where it is admitted.
kernelspec::RouteVerdict admitOpenVinoPositionWord(const OpenVinoExprLane& lane, const ExprNode&) {
  if (!lane.integral || lane.compute != ov::element::i32)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_DTYPE,
        "POSITION_WORD is an INTEGRAL-only counter word this lane builds on its i32 carrier; this walk computes in " +
            lane.compute.get_type_name());
  return kernelspec::RouteVerdict();
}

// ExprOp::WORDS_TO_64 (KernelExpr.h): on an 8-byte walk, StorageWordsOp's join of the two operands' LOW words (a
// word widened into 64 bits by either extension has the same low word), data movement with no 8-byte Eltwise
// (admitOpenVinoNodePolicy). On the i32 carrier the value modulo 2^32 is the low operand itself.
OvValue kexprWordsTo64(OpenVinoExprLane&, const OvExprArgs& args) {
  const OvValue low = operand(args.a);
  const OvValue high = operand(args.b);
  if (!isWideInteger(low.get_element_type())) return low;
  return storage64OfWords(wordsOfStorage64(low)[0], wordsOfStorage64(high)[0], low.get_element_type());
}

// ExprOp::HIGH_WORD_64: on an 8-byte walk, the operand's high word joined over a zero high word (StorageWordsOp
// both ways, data movement). On the i32 carrier a value has no high word: 0.
OvValue kexprHighWord64(OpenVinoExprLane&, const OvExprArgs& args) {
  const OvValue x = operand(args.a);
  if (!isWideInteger(x.get_element_type())) return bitAnd(x, i32Constant(0));
  const OvValue high = wordsOfStorage64(x)[1];
  return storage64OfWords(high, bitAnd(high, i32Constant(0)), x.get_element_type());
}

// WORDS_TO_64 / HIGH_WORD_64 are INTEGRAL-only word moves (KernelExpr.h); a float walk declines them.
kernelspec::RouteVerdict admitOpenVinoWords64(const OpenVinoExprLane& lane, const ExprNode&) {
  if (!lane.integral)
    return kernelspec::RouteVerdict::decline(
        kernelspec::RouteCause::PRIMITIVE_DTYPE,
        "WORDS_TO_64 / HIGH_WORD_64 move the words of an INTEGRAL value; this walk computes in " +
            lane.compute.get_type_name());
  return kernelspec::RouteVerdict();
}

const kernelspec::ExprLaneTable<OpenVinoExprLane>& openVinoExprTable() {
  static const kernelspec::ExprLaneTable<OpenVinoExprLane> table = [] {
    kernelspec::ExprLaneTable<OpenVinoExprLane> lane;
    // ADR-0184: this table is the lane's vendor op list. Every map() names the OpenVINO opset op the ExprOp
    // translates to (opset version + op name), every ExprOp the opset has no exact op for is reject()ed with the
    // reason, and nothing is composed, supplied or run as a native region: an ExprOp the vendor does not implement
    // is not on the list, and the central dispatcher runs its slot on another lane or as the native op.
    lane.delegatingVendorOps();
    // everyNode: an unannotated float MUL / ADD / SUB is a contraction site too (openVinoContractionSite, the
    // ov::disable_fp_contract lowering rule of the pinned no-contraction compiler patch,
    // libnd4j/cmake/patch_openvino.cmake), so the policy sees every node; its admission still only constrains
    // annotated computeType.
    lane.nodePolicy(emitOpenVinoNodePolicy, admitOpenVinoNodePolicy, /*everyNode=*/true);
    // The CPU plugin computes an unheld INT64 in 32 bits (wholeSpaceCoordinatesReason's numeric contract), and a float
    // walk holds a position in its float compute: central admission proves every position within that carrier
    // (ExprLaneTable::positionsOnNarrowCarrier) or the slot routes.
    lane.positionsOnNarrowCarrier();
    lane.map(ExprOp::INPUT, kexprInput, nullptr, "ov::op::v0::Parameter")
        .map(ExprOp::INPUT_GATHER, kexprInputGather, nullptr, "ov::op::v8::Gather")
        .map(ExprOp::SCALAR_PARAM, kexprConstant, nullptr, "ov::op::v0::Constant")
        .map(ExprOp::CONST_F, kexprConstant, nullptr, "ov::op::v0::Constant")
        .map(ExprOp::SELECT, kexprSelect, nullptr, "ov::op::v1::Select")
        .map(ExprOp::STORAGE_ROUND, kexprStorageRound, nullptr, "ov::op::v0::Convert")
        .map(ExprOp::DIV, kexprDivide, admitOpenVinoDivide, "ov::op::v1::Divide")
        .quotientsThrough(DataType::FLOAT32);
    // The one-to-one unary / binary arithmetic. Log, the trigonometric and the hyperbolic ops are the host libm run
    // through the plugin's reference kernels (kexprDirect states which). Exp, Tanh and Power execute FLOAT32 compute
    // only on the CPU plugin (admitOpenVinoTranscendental / admitOpenVinoPower gate on lane.compute == ov::element::f32;
    // their distance from native is carried by TranscendentalUlpBounds.h, never a permission decline).
    struct VendorExprOp {
      ExprOp op;
      const char* vendorOp;
    };
    static const VendorExprOp kDirect[] = {
        {ExprOp::NEG, "ov::op::v0::Negative"}, {ExprOp::ABS, "ov::op::v0::Abs"},
        {ExprOp::FLOOR, "ov::op::v0::Floor"},  {ExprOp::CEIL, "ov::op::v0::Ceiling"},
        {ExprOp::SQRT, "ov::op::v0::Sqrt"},    {ExprOp::SQRT_SEED, "ov::op::v0::Sqrt"},
        {ExprOp::LOG, "ov::op::v0::Log"},      {ExprOp::TAN, "ov::op::v0::Tan"},
        {ExprOp::SIN, "ov::op::v0::Sin"},      {ExprOp::COS, "ov::op::v0::Cos"},
        {ExprOp::ASIN, "ov::op::v0::Asin"},    {ExprOp::ACOS, "ov::op::v0::Acos"},
        {ExprOp::ATAN, "ov::op::v0::Atan"},    {ExprOp::SINH, "ov::op::v0::Sinh"},
        {ExprOp::COSH, "ov::op::v0::Cosh"},    {ExprOp::ASINH, "ov::op::v3::Asinh"},
        {ExprOp::ACOSH, "ov::op::v3::Acosh"},  {ExprOp::ATANH, "ov::op::v3::Atanh"},
        // Native's RINT is ties-to-even; v5::Round's HALF_TO_EVEN is the same rule exactly (oneDNN's vroundps with
        // the nearest-even immediate).
        {ExprOp::RINT, "ov::op::v5::Round"},   {ExprOp::ADD, "ov::op::v1::Add"},
        {ExprOp::SUB, "ov::op::v1::Subtract"}, {ExprOp::MUL, "ov::op::v1::Multiply"}};
    for (const VendorExprOp& entry : kDirect) lane.map(entry.op, kexprDirect, nullptr, entry.vendorOp);
    static const VendorExprOp kTranscendental[] = {{ExprOp::EXP, "ov::op::v0::Exp"},
                                                   {ExprOp::TANH, "ov::op::v0::Tanh"}};
    for (const VendorExprOp& entry : kTranscendental)
      lane.map(entry.op, kexprDirect, admitOpenVinoTranscendental, entry.vendorOp);
    lane.map(ExprOp::POW, kexprPower, admitOpenVinoPower, "ov::op::v1::Power");
    lane.map(ExprOp::MIN, kexprMinMax, admitOpenVinoMinMax, "ov::op::v1::Minimum")
        .map(ExprOp::MAX, kexprMinMax, admitOpenVinoMinMax, "ov::op::v1::Maximum");
    static const VendorExprOp kCompare[] = {
        {ExprOp::CMP_LT, "ov::op::v1::Less"},      {ExprOp::CMP_LE, "ov::op::v1::LessEqual"},
        {ExprOp::CMP_GT, "ov::op::v1::Greater"},   {ExprOp::CMP_GE, "ov::op::v1::GreaterEqual"},
        {ExprOp::CMP_EQ, "ov::op::v1::Equal"},     {ExprOp::CMP_NE, "ov::op::v1::NotEqual"}};
    for (const VendorExprOp& entry : kCompare) lane.map(entry.op, kexprCompare, nullptr, entry.vendorOp);
    // truthy() (KernelSpecOpTable.cpp) emits ExprOp::TRUTH directly (KernelExpr.h), never CMP_NE: x != 0 in the
    // operand's own element type.
    lane.map(ExprOp::TRUTH, kexprTruth, nullptr, "ov::op::v1::NotEqual");
    static const VendorExprOp kLogical[] = {{ExprOp::NOT, "ov::op::v1::LogicalNot"},
                                            {ExprOp::AND, "ov::op::v1::LogicalAnd"},
                                            {ExprOp::OR, "ov::op::v1::LogicalOr"}};
    for (const VendorExprOp& entry : kLogical) lane.map(entry.op, kexprLogical, nullptr, entry.vendorOp);
    static const VendorExprOp kBitwise[] = {
        {ExprOp::BIT_AND, "ov::op::v13::BitwiseAnd"}, {ExprOp::BIT_OR, "ov::op::v13::BitwiseOr"},
        {ExprOp::BIT_XOR, "ov::op::v13::BitwiseXor"}, {ExprOp::BIT_NOT, "ov::op::v13::BitwiseNot"}};
    for (const VendorExprOp& entry : kBitwise) lane.map(entry.op, kexprBitwise, nullptr, entry.vendorOp);
    lane.map(ExprOp::SHL, kexprShift, nullptr, "ov::op::v15::BitwiseLeftShift")
        .map(ExprOp::SHR, kexprShift, nullptr, "ov::op::v15::BitwiseRightShift");
    // The leaves whose value is a compile-time-constant coordinate line: kexprOutputCoord / kexprReduceOrdinal
    // build the position along an axis as an extent-sized Constant, Reshape it to a broadcastable layout and
    // Broadcast it to the whole shape (a per-axis coordinate is bounded by one axis's extent, never the full flat
    // index ov::op::v4::Range saturates at). ReduceContract.h's REDUCE_POSITION folds several reduced axes the same
    // way. OUTPUT_EXTENT is the bound that coordinate stays below: one typed constant Broadcast to the whole shape.
    lane.map(ExprOp::OUTPUT_COORD, kexprOutputCoord, nullptr, "ov::op::v3::Broadcast");
    lane.map(ExprOp::OUTPUT_EXTENT, kexprOutputExtent, nullptr, "ov::op::v3::Broadcast");
    lane.map(ExprOp::REDUCE_POSITION, kexprReduceOrdinal, nullptr, "ov::op::v3::Broadcast");
    // POSITION_WORD: the flat position's word from per-axis 16-bit limb lines (kexprPositionWord), Broadcast to the
    // whole shape like the coordinate leaves above; no Range, whose result saturates at INT32_MAX.
    lane.map(ExprOp::POSITION_WORD, kexprPositionWord, admitOpenVinoPositionWord, "ov::op::v3::Broadcast");
    // WORDS_TO_64 / HIGH_WORD_64: the plugin runs no 8-byte Eltwise, so the central shift / or composition cannot run
    // here; the words move instead (kexprWordsTo64 / kexprHighWord64). Each names the opset op that moves them:
    // WORDS_TO_64 joins the two low words along a last axis (v0::Concat), HIGH_WORD_64 takes word 1 (v8::Gather).
    // StorageWordsOp, which reads the 8-byte element as that word pair and back, is the lane's own held storage view
    // (an ov::OpExtension this file registers, openVinoLaneOpExtensions), not an opset op. Like StorageSelectOp under
    // SELECT and StorageBitcastOp under INPUT_GATHER, it is never a vendor-list name where an opset op carries the token
    // (ADR-0184).
    lane.map(ExprOp::WORDS_TO_64, kexprWordsTo64, admitOpenVinoWords64, "ov::op::v0::Concat")
        .map(ExprOp::HIGH_WORD_64, kexprHighWord64, admitOpenVinoWords64, "ov::op::v8::Gather");
    // BITCAST is carried by no opset op at all: the lane's held storage view StorageBitcastOp is its whole translation
    // (kexprBitcast), so it is the one token named by that view, as dl4j_expr::StorageBitcast (ADR-0184's 2026-11-28
    // amendment). It runs no arithmetic, so no float environment or precision pass changes its bits.
    lane.map(ExprOp::BITCAST, kexprBitcast, admitOpenVinoBitcast, "dl4j_expr::StorageBitcast");
    // The opset Loop enforces the declared cap and carries independent element-active masks; body precision remains
    // subject to nodePolicy. INPUT_SHIFTED is rewritten by the shared dispatcher before this table.
    lane.map(ExprOp::BOUNDED_LOOP, kexprBoundedLoop, nullptr, "ov::op::v5::Loop");
    lane.map(ExprOp::CONVERT, kexprConvert, nullptr, "ov::op::v0::Convert");
    // What the opset does not implement. Each reason states what the vendor lacks, or the formula the vendor runs and
    // where it leaves native's function (ROUND, FMOD, ERF: from the vendored plugin's own emitters and reference
    // executor); a slot whose walk reaches one of these declines on this lane and runs wherever else it is admitted.
    // REMAINDER is not stated here: its shared composition reaches FMOD, rejected below, so seal() derives its
    // rejection from that one (a derived reject that names FMOD as the primitive this list rejects), the single
    // derivation every lane gets, and the vendor reason lives once, on FMOD.
    // ERF is a reject here and not a permission-gated map like Exp and Tanh: that permission (NumericsPermission.h) is
    // the opt-in for a vendor kernel whose distance from native is not established, and Erf's is. jit_erf_emitter is an
    // absolute-error polynomial that returns 0 for a tiny input, which NumericsPermission.h names a SIGNIFICANT
    // deviation (a defect to fix at its root, not a permission to request) that no ULP bound can cover.
    // ROUND (native's roundf, half away from zero) is left unassigned on purpose (user ruling): the vendor's
    // own ov::op::v5::Round HALF_AWAY_FROM_ZERO is NOT used, because the CPU plugin runs it as oneDNN's
    // floor(|x| + 0.5) with the sign put back, which rounds the largest float below one half up to 1 (both signs),
    // rounds every odd integer in [2^23, 2^24) one too high (|x| + 0.5 is a float32 tie that rounds to even) and returns
    // +0 for -0. seal() derives ROUND from the central composeRoundHalfAway (KernelExprMath.cpp) over this lane's Abs,
    // Floor, Subtract, Multiply, Add, GreaterEqual, Less, Negative, Equal and Select: bit-exact, and its two products
    // (the doubled fraction and x * 0) are exact, so no plugin contraction can change a result.
    lane
        // MUL_HI is left unassigned on purpose (the same ruling as TRUNC below): opset16 has no widening
        // multiply-high op, and seal() derives it from the one central composition composeMulHi (KernelExprMath.cpp:
        // the schoolbook halves on the W/2-bit boundary) over this lane's SHR, BitwiseAnd, Multiply and Add. On the
        // i32 carrier every partial is a UINT32 below 2^32 that the wrapping i32 ops hold exactly, SHR of a UINT32
        // is logical (shiftRightAs), and the composition has no compare or Select the plugin would run in f32.
        // TRUNC is left unassigned on purpose (user ruling): opset16 has no truncation op, and seal()
        // derives it from the one central composition composeTrunc (KernelExprMath.cpp: x < 0 ? ceil(x) : floor(x),
        // bit-exact incl. -0.0, +-inf and NaN) over this lane's own Floor, Ceiling, Less and Select. A delegation lane
        // may run a central composition over vendor ops; it never states one of its own.
        .reject(ExprOp::FMOD,
                "ov::op::v1::Mod is x - trunc(x / y) * y in float32 (jit_mod_emitter and the reference executor), the "
                "trunc of a rounded quotient times a rounded divisor, not the exact fmodf: fmodf(3, 0.1f) is just "
                "under 0.1 where it gives 0 (the quotient rounds up to 30), and it differs from fmodf on 61% of a "
                "random float32 sweep; v1::FloorMod floors the quotient, so its result takes the divisor's sign")
        .reject(ExprOp::EXPM1, "opset16 has no exp(x) - 1 op; exp(x) - 1 cancels near 0")
        .reject(ExprOp::LOG1P, "opset16 has no log(1 + x) op; log(1 + x) drops the low bits of x")
        .reject(ExprOp::LOG10,
                "opset16 has ov::op::v0::Log (natural logarithm) and no base-10 logarithm: log(x) / ln(10) is two "
                "roundings where native's log10 is ADR-0196's composition, rounded once")
        .reject(ExprOp::LOG2,
                "opset16 has ov::op::v0::Log (natural logarithm) and no base-2 logarithm: log(x) / ln(2) is two "
                "roundings where native's log2 is ADR-0196's composition, rounded once")
        .reject(ExprOp::ERF,
                "ov::op::v0::Erf is jit_erf_emitter's Abramowitz-Stegun 7.1.26 polynomial, an absolute-error "
                "approximation (about 4.5e-7 in float32), not native's erf: it returns 0 for |x| up to about 1.8e-7, "
                "where erf is about 1.13 x, and sits thousands of ULP or more from native's erf below |x| = 1, so no "
                "ULP bound against native's erf can be declared for it")
        .reject(ExprOp::ERFC, "opset16 has no erfc op; 1 - erf(x) cancels in the tail")
        .reject(ExprOp::ATAN2, "opset16 has no two-argument arctangent op; v0::Atan of y / x loses the quadrant")
        .reject(ExprOp::LGAMMA, "opset16 has no lgamma op")
        .reject(ExprOp::DIGAMMA, "opset16 has no digamma op")
        .reject(ExprOp::POLYGAMMA, "opset16 has no polygamma op")
        .reject(ExprOp::IGAMMA, "opset16 has no regularized incomplete gamma op")
        .reject(ExprOp::IGAMMAC, "opset16 has no regularized upper incomplete gamma op")
        .reject(ExprOp::EXP_SCALED, "opset16 has no exp(x) * 2^scale op that shifts the exponent before rebuilding")
        .reject(ExprOp::FMA, "opset16 has no single-rounding fused multiply-add op")
        .reject(ExprOp::FAST_EXP, "FAST_EXP is the CUDA flashExp softmax exponential; opset16 has no such op")
        .reject(ExprOp::FAST_EXP_APPROX, "FAST_EXP_APPROX is CUDA's __expf (ex2.approx.f32); opset16 has no such op");
    lane.seal(kernelspec::kEngineOpenVino);
    return lane;
  }();
  return table;
}

// Storage transport uses the shared vendor element table. DOUBLE payloads
// retain their bits through gather/selection and shared narrowing compositions;
// bindTypes independently gates floating arithmetic precision.

// The OpenVINO element type that holds a result of `type`; false for a
// storage this lane does not write as a floating result (integers, which
// resultDtype never covers; the lane writes those through integerType).
bool resultDtype(DataType type, ov::element::Type& dtype) {
  if (type != DataType::HALF && type != DataType::BFLOAT16 && type != DataType::FLOAT32 &&
      type != DataType::DOUBLE && type != DataType::BOOL)
    return false;
  return kernelspec::openVinoStorageElements().find(type, dtype);
}

bool integerType(DataType type, ov::element::Type& dtype) {
  if (!kernelspec::elementTypeInfo(type).isInteger()) return false;
  return kernelspec::openVinoStorageElements().find(type, dtype);
}

// integerType plus BOOL: the compute-type resolution for an INTEGRAL body
// (bindTypes below), which also runs select/
// Where's BOOL-value signature (KernelSpecOpTable.cpp). integerType itself
// stays integer-only (it also gates the narrow-saturating/shift-truncation
// decline rules above, which never apply to BOOL); OpenVINO holds BOOL in
// ov::element::boolean, already returned by resultDtype above, the same
// split the per-output storage check a few hundred lines down already uses.
bool integralComputeType(DataType type, ov::element::Type& dtype) {
  if (type == DataType::BOOL) {
    dtype = ov::element::boolean;
    return true;
  }
  return integerType(type, dtype);
}

// One typed representation for both registered admission and MAP emission.
// A type being representable does not certify a vendor operation's math:
// expression policies and the tensor table's contracts still apply.
kernelspec::RouteVerdict OpenVinoExprLane::bindTypes(const kernelspec::LaneTypes& types) {
  ov::element::Type resolvedCompute = ov::element::f32;
  const bool resolvedIntegral = integralComputeType(types.compute, resolvedCompute);
  // FLOAT32 is always exact. BFLOAT16/HALF compute is admitted only when this
  // host's effective CPU ISA actually computes it (openVinoIsaComputes /
  // kernelspec::oneDnnIsaComputes above): unlike the oneDNN Graph lane, this
  // lane's own narrowRealDeviceNan/composeNarrowFloat adapter (further down
  // this file) already builds an exact STORAGE_ROUND through OpenVINO's real
  // NotEqual/Select nodes, so a BFLOAT16/HALF compute paired with a different
  // storage is not the structural dead end it is for oneDNN Graph (which has
  // no NotEqual op::kind at all) -- this widening needs no compute == storage
  // restriction.
  const bool resolvedNativeHalf = !resolvedIntegral &&
      (types.compute == DataType::BFLOAT16 || types.compute == DataType::HALF) &&
      openVinoIsaComputes(types.compute) && resultDtype(types.compute, resolvedCompute);
  // A compute type this lane's primitives do not run exactly (DOUBLE: the CPU
  // plugin computes f64 as f32; HALF / BFLOAT16 off an ISA that computes them)
  // is declined: the vendor has no exact op at that precision (ADR-0184), so
  // the slot runs on another lane or as its own native op, outside the island.
  // A storage-only DOUBLE, HALF or BFLOAT16 bind (LaneTypes::storageOnly: a
  // body-less movement such as concat/pad/permute/band, no arithmetic) is not
  // that case. No f64/f16/bf16 primitive runs; the lane only holds and moves
  // the bits (StorageExact Parameters, Gather / StorageSelectOp / Concat move
  // the payload exactly, as they do for INT64). That holds on any host ISA,
  // because no 16-bit arithmetic runs. Its compute is the storage's own element
  // type, so literalValue's constants keep their exact value. CPU-MLIR, Triton
  // and oneDNN Graph honor storageOnly the same way. RowDispatchStages.cpp's
  // dispatchLaneTypes binds every body-less position program's rest state this
  // way. Other storage-only types (FP8) are declined below.
  const bool carriedFloatStorage = types.storageOnly && types.compute == types.storage &&
      (types.storage == DataType::DOUBLE || types.storage == DataType::HALF ||
       types.storage == DataType::BFLOAT16) &&
      resultDtype(types.storage, resolvedCompute);
  // One conversion into DOUBLE is a vendor primitive, not f64 arithmetic: a CAST pair HALF -> DOUBLE
  // (LaneTypes::conversionSource) on x86_64. Its emission (tokenNarrow -> realOf -> narrowRealDeviceNan ->
  // composeFloatWiden) is one Convert f16 -> f64, held StorageExact and a rounding boundary
  // (OpenVinoRealConversionLane::convert), plus the HALF NaN pin, whose test reads the f64 on its limbs
  // (doubleCompareOnLimbs) and whose select is StorageSelectOp: no Eltwise runs at an 8-byte element type. The
  // held Convert keeps both element types through compile_model: ConvertPrecision skips a storage-exact node and
  // NopElimination a rounding-boundary Convert pair (patch_openvino.cmake); EnforceInferencePrecision does nothing
  // at the f32 inference precision every island holding this dispatch compiles under (islandPrecisionsOf);
  // MergeEltwiseAndConvert runs on ARM64 only; Snippets tokenizes no f64. Without a native FP16 ISA the operand is
  // the f32 Parameter presented as f16 through a held Convert (presentedOpenVinoStream), so the conversion's input
  // is f16 on every host. The CPU node therefore runs cpu_convert from f16 into f64 with an f64 interim, whose
  // x86_64 specialization ConvertPrecision<std::tuple<ov::float16, dst_t>> (nodes/common/cpu_convert.cpp, under
  // OPENVINO_ARCH_X86_64) widens through f32 and static_casts with no clamp: +-inf, +-0, subnormals and every
  // finite HALF arrive exact. The admission is keyed by architecture and source. The generic ConvertPrecision every
  // other build runs clamps a HALF to its finite range (+-inf -> +-65504), and a FLOAT32 or BFLOAT16 source clamps on
  // x86_64 too (+-inf -> +-FLT_MAX through the generic path), so those cells keep the decline below and run native
  // (ADR-0201 Decision 11).
  // An integer into DOUBLE is the same single held Convert (realOf), on that generic path. With an f64 interim,
  // Range<src_t> of an integral source never narrows (Range::fit), so the value is static_cast<double>(src): exact for
  // every integer of 32 bits or fewer, and for an INT64 / UINT64 the one round-to-nearest-even of native's
  // INTEGER_TO_FLOAT. A UINT32 enters through its held UINT64 words, never as the i32 bits the precision pass re-types
  // a u32 node inside the island to. A BOOL reaches it as one byte holding 0 or 1 (a boolean Parameter unchanged, an
  // in-island truth re-typed to u8), so its value is 0.0 or 1.0, native's FROM_BOOL. The CPU node's executor was read
  // on x86_64 (CommonConvertExecutor), so the same key holds these cells there. Witness: OpenVinoDoubleConversionSpecialValueTest, each source -> DOUBLE in its
  // admitted branch (OpenVINO-compiled, bit-exact with native over special values, INT64 extremes and 2^53 +- 1).
#if defined(__x86_64__) || defined(_M_X64)
  constexpr bool convertsExactlyIntoDouble = true;
#else
  constexpr bool convertsExactlyIntoDouble = false;
#endif
  const DataType conversionSource = types.conversionSource;
  const bool exactSourceIntoDouble =
      conversionSource == DataType::HALF || conversionSource == DataType::INT8 ||
      conversionSource == DataType::UINT8 || conversionSource == DataType::INT16 ||
      conversionSource == DataType::UINT16 || conversionSource == DataType::INT32 ||
      conversionSource == DataType::UINT32 || conversionSource == DataType::INT64 ||
      conversionSource == DataType::UINT64 || conversionSource == DataType::BOOL;
  const bool convertedIntoDouble = convertsExactlyIntoDouble && exactSourceIntoDouble &&
      types.compute == DataType::DOUBLE && types.storage == DataType::DOUBLE &&
      resultDtype(types.storage, resolvedCompute);
  if (!resolvedIntegral && !resolvedNativeHalf && !carriedFloatStorage && !convertedIntoDouble &&
      types.compute != DataType::FLOAT32)
    return openVinoUncomputablePrecision(types.compute);
  // ADR-0141 stage (b): an 8- or 16-bit compute type runs on the
  // i32 INTEGRAL carrier, wrapped into its width by tokenWiden/tokenNarrow
  // (OpenVinoIntegerBoolReductionParityTest proves it bit-exact).
  ov::element::Type resolvedStorage = ov::element::f32;
  if (!resultDtype(types.storage, resolvedStorage) && !integerType(types.storage, resolvedStorage))
    return "OpenVINO has no exact lane storage binding for " + DataTypeUtils::asString(types.storage);

  integral = resolvedIntegral;
  carriedBits = resolvedIntegral && resolvedCompute != ov::element::boolean ? integerBits(resolvedCompute) : 0;
  carriedSigned = carriedBits == 0 || isSignedInt(resolvedCompute);
  compute = carriedBits == 0 || carriedBits == 64 ? resolvedCompute : ov::element::i32;
  positionType = carriedBits == 0 || carriedBits == 64 ? types.compute : DataType::INT32;
  boundType = types.compute;
  storage = resolvedStorage;
  scalars = types.scalars;
  return "";
}

ov::Shape ovShape(const std::vector<LongType>& shape) {
  ov::Shape converted;
  converted.reserve(shape.size());
  for (LongType dim : shape) converted.push_back(static_cast<size_t>(dim));
  return converted;
}

std::vector<LongType> frameworkShape(const OvValue& value) {
  const ov::Shape& shape = value.get_shape();
  std::vector<LongType> out;
  out.reserve(shape.size());
  for (size_t dim : shape) out.push_back(static_cast<LongType>(dim));
  return out;
}

// Guards every remaining frameworkShape()/get_shape() call this lane makes on
// a graph-time value: throws a libnd4j exception (THROW_EXCEPTION, never an
// ov::Exception) when `value`'s partial shape is not fully static, instead of
// reaching OpenVINO's own PartialShape::to_shape(), which throws an
// ov::Exception that OpenVinoGraphBackend.cpp's buildIsland catches and
// silently reports as a generic "OpenVINO refused this island" (ADR-0141
// admission/build parity). Every call site using this is
// one this file has reasoned is provably static -- see the comment at each
// site for why; if that reasoning is ever wrong for a future lowering, this
// throws loudly and attributably instead of crashing inside to_shape() or
// silently computing from a stale build-time snapshot.
std::vector<LongType> staticShapeOf(const OvValue& value, const std::string& what) {
  if (!value.get_partial_shape().is_static())
    THROW_EXCEPTION(
        ("OpenVinoKernelExprLane: " + what + " needs a static shape, and the operand is OpenVINO-dynamic").c_str());
  return frameworkShape(value);
}

// True when `ref`'s live OpenVINO shape may no longer match a build-time
// literal snapshot of it: a dynamic rank, or any axis OV itself marks
// dynamic. A MAP token whose own declared target is such a snapshot (e.g.
// BROADCAST/FILL/BELOW's args.shape, KernelTemplates.h) cannot trust that
// literal for `ref` when this is true.
bool shapeMayBeStale(const OvValue& ref) {
  const ov::PartialShape& liveShape = ref.get_partial_shape();
  if (!liveShape.rank().is_static()) return true;
  for (const auto& dim : liveShape)
    if (dim.is_dynamic()) return true;
  return false;
}

// A target shape tensor for a Broadcast whose declared literal `snapshot`
// (a MAP template's build-time outputShape) may be stale on any axis that
// `ref`'s own live PartialShape carries as OV-dynamic: `ref`'s graph (an
// elementwise op or MatMul's auto-broadcast) already resolved that axis from
// the real dynamic operand, so this reads it back from `ref`'s own ShapeOf
// per axis instead of trusting the snapshot. A statically known axis still
// broadcasts from the literal, unchanged. Only called when
// shapeMayBeStale(ref) is true; shared by every token that targets a
// snapshot shape against a possibly-dynamic reference value (tokenBroadcast,
// tokenFill below).
OvValue liveAwareShapeTensor(const OvValue& ref, const std::vector<LongType>& snapshot,
                             const std::vector<int>& collapsedAxes = {}) {
  const OvValue staticConst = i32VectorConstant(snapshot);
  // A rank-0 scalar target has no axes to read back from `ref` (and v1::Select over [0] and ShapeOf(ref)[R] with
  // R > 0 fails OpenVINO shape inference). Likewise, when `ref` has a static rank different from `snapshot.size()`
  // (e.g. a rank-0 or lower-rank FILL inside a composite whose liveShapeReference is a higher-rank real input),
  // `liveDims` has length rank(ref) != snapshot.size() and cannot align with `snapshot` per axis.
  if (snapshot.empty()) return staticConst;
  const ov::PartialShape& liveShape = ref.get_partial_shape();
  if (liveShape.rank().is_static() && static_cast<size_t>(liveShape.rank().get_length()) != snapshot.size())
    return staticConst;
  std::vector<uint8_t> dynamicMask(snapshot.size(), 0);
  if (liveShape.rank().is_static())
    for (size_t d = 0; d < snapshot.size() && d < liveShape.size(); ++d)
      dynamicMask[d] = liveShape[d].is_dynamic() ? 1 : 0;
  else
    std::fill(dynamicMask.begin(), dynamicMask.end(), 1);
  // A reduced axis a reduction keeps as 1 is 1 whatever the reference's live
  // extent on it; a fill of the full presented shape (extent > 1 there) still
  // reads the live reference.
  for (const int d : collapsedAxes)
    if (d >= 0 && static_cast<size_t>(d) < snapshot.size() && snapshot[static_cast<size_t>(d)] == 1)
      dynamicMask[static_cast<size_t>(d)] = 0;
  if (std::find(dynamicMask.begin(), dynamicMask.end(), 1) == dynamicMask.end()) return staticConst;
  const OvValue liveDims = std::make_shared<ov::op::v3::ShapeOf>(ref, ov::element::i32)->output(0);
  const auto maskConst = ov::op::v0::Constant::create(ov::element::boolean, {dynamicMask.size()}, dynamicMask);
  return std::make_shared<ov::op::v1::Select>(maskConst->output(0), liveDims, staticConst)->output(0);
}

// True when broadcasting `value` to `target` can only be the identity: the
// rank is static and already the target's, and every axis `value` carries
// statically already has the target's extent. An axis OpenVINO carries as
// dynamic is the identity by construction: liveAwareShapeTensor reads it back
// from `value`'s own ShapeOf, so a Broadcast never changes it. Every position
// program ends in exactly this Broadcast (RowDispatchTemplates.h
// emitPosition): its result is already laid out in the row's output shape.
bool broadcastIsIdentity(const OvValue& value, const std::vector<LongType>& target) {
  const ov::PartialShape& live = value.get_partial_shape();
  if (!live.rank().is_static() || static_cast<size_t>(live.rank().get_length()) != target.size()) return false;
  for (size_t d = 0; d < target.size(); ++d)
    if (live[d].is_static() && static_cast<LongType>(live[d].get_length()) != target[d]) return false;
  return true;
}

// value laid out in `shape`. Never calls get_shape()/to_shape() on `value`:
// a single -1 target axis (flatten, tokenPrefix's reshapeTo(value, {-1})) is
// symbolically exact for any input, static or dynamic -- OV's Reshape infers
// that one axis from the input's own live element count at replay, with no
// shape introspection at all. Otherwise, when `value`'s rank matches
// `shape`'s own size, each axis that is unchanged in value and position --
// already exactly that literal, or live-dynamic there -- survives via
// special_zero's `0`, which copies the LIVE axis through symbolically for
// every replay extent; an axis that genuinely changes value at that position
// still uses its literal target, which every MAP-template RESHAPE token
// declares as a build-time-static fact of the kernel's own math (a fixed
// head/tile count, never the dynamic KV-length axis itself). A rank-changing
// reshape (axis merge/split) has no general, sound, position-preserving
// passthrough rule -- which output axis absorbs which input axis is the
// kernel's own math, not something this generic utility can infer from ranks
// alone -- so it requires `value` fully static instead of silently building a
// target that could validate wrong at a replay with a different dynamic
// extent.
OvValue reshapeTo(const OvValue& value, const std::vector<LongType>& shape) {
  // Collapse consecutive plain static Reshapes (and any Reshape before a flat {-1})
  // so OpenVINO's ReshapeSequenceFusion does not fuse them into a Reshape with an i64
  // target-shape Constant that oneDNN rejects on F16/BF16 ("CPU plugin does not support
  // i64 for use with oneDNN", measured on sparse_mul_mat and vision_encode_patches).
  OvValue source = value;
  const bool flattenAll = shape.size() == 1 && shape[0] == -1;
  while (auto prev = ov::as_type_ptr<ov::op::v1::Reshape>(source.get_node_shared_ptr())) {
    if (!prev->get_rt_info().empty()) break;
    if (!flattenAll && !source.get_partial_shape().is_static()) break;
    source = prev->input_value(0);
  }
  if (flattenAll)
    return std::make_shared<ov::op::v1::Reshape>(source, i32VectorConstant(std::vector<int32_t>{-1}), false)->output(0);
  const ov::PartialShape& live = source.get_partial_shape();
  const bool sameRank = live.rank().is_static() && static_cast<size_t>(live.rank().get_length()) == shape.size();
  if (!sameRank) {
    // A rank-changing reshape (axis merge/split) always targets `shape`
    // literally -- never special_zero/live-axis passthrough, since there is
    // no general, sound, position-preserving rule for which output axis
    // absorbs which input axis (doc comment above) -- and `shape` is itself
    // always a build-time-static fact of the kernel's own math (a fixed
    // head/tile count, never the dynamic KV-length axis itself, same doc
    // comment). That target Constant is therefore already fully known
    // without ever reading `source`'s own shape; `source`'s own shape is read
    // only for the no-op short-circuit below ("source already is `shape`"), a
    // pure optimization, never a correctness requirement. OpenVINO's
    // v1::Reshape natively accepts a dynamic-shaped input against a fully
    // static target shape -- it only needs the live element count to match
    // `shape`'s product at replay, which the kernel's own math already
    // guarantees -- so `source` is never required to be static here: a
    // rank-changing reshape whose operand carries a decode-time dynamic axis
    // elsewhere in its rank (measured: DspLifecycleValidationTest's
    // static-KV decode lifecycle tests) still emits the literal-target
    // Reshape below. The static no-op fast path is taken only when `source`
    // IS fully static; otherwise the literal-target Reshape is always
    // emitted, built directly from the kernel's own declared target shape,
    // never from `source`'s own shape.
    if (live.is_static() && frameworkShape(source) == shape) return source;
    if (shape.empty()) {
      // OpenVINO Snippets' tokenize_reshape_around_softmax matches v1::Reshape after MatMul and
      // segfaults on a 0-D scalar output shape (rank 0). Squeezing all unit axes with v0::Squeeze
      // produces the exact 0-D scalar view without entering that v1::Reshape pattern; for a
      // dynamic-rank fallback, fence the v1::Reshape out of Snippets tokenization.
      if (live.is_static()) {
        std::vector<int32_t> axes;
        axes.reserve(static_cast<size_t>(live.rank().get_length()));
        bool allUnit = true;
        for (int64_t a = 0; a < live.rank().get_length(); ++a) {
          if (live[a].get_length() != 1) {
            allUnit = false;
            break;
          }
          axes.push_back(static_cast<int32_t>(a));
        }
        if (allUnit && !axes.empty()) {
          return std::make_shared<ov::op::v0::Squeeze>(source, i32VectorConstant(axes))->output(0);
        }
      }
      const auto scalarReshape = std::make_shared<ov::op::v1::Reshape>(source, i32VectorConstant(shape), false);
      ov::mark_snippets_fusion_boundary(scalarReshape);
      return scalarReshape->output(0);
    }
    return std::make_shared<ov::op::v1::Reshape>(source, i32VectorConstant(shape), false)->output(0);
  }
  std::vector<int64_t> dims;
  dims.reserve(shape.size());
  bool anyZero = false;
  bool allIdentity = true;
  for (size_t i = 0; i < shape.size(); ++i) {
    const bool dynHere = live[i].is_dynamic();
    const bool staticMatches = !dynHere && static_cast<int64_t>(live[i].get_length()) == static_cast<int64_t>(shape[i]);
    if (dynHere || staticMatches) {
      dims.push_back(0);
      anyZero = true;
    } else {
      dims.push_back(static_cast<int64_t>(shape[i]));
      allIdentity = false;
    }
  }
  if (allIdentity) return source;
  return std::make_shared<ov::op::v1::Reshape>(source, i32VectorConstant(dims), /*special_zero=*/anyZero)->output(0);
}

// Emit a permutation as a Reshape (collapsing with any preceding Reshape via reshapeTo)
// whenever `value` has a static shape and every non-unit axis stays in strictly increasing
// order under `order` (pure size-1 axis shuffle). Otherwise OpenVINO's NopElimination turns
// the no-op Transpose into a Reshape right next to an adjacent Reshape, and
// ReshapeSequenceFusion synthesizes an i64 shape Constant that oneDNN rejects on F16/BF16
// (measured on decoder_masked_mha).
OvValue transposeTo(const OvValue& value, const std::vector<int64_t>& order) {
  if (order.empty()) return value;
  const ov::PartialShape& ps = value.get_partial_shape();
  if (ps.is_static() && static_cast<size_t>(ps.rank().get_length()) == order.size()) {
    const ov::Shape inShape = ps.to_shape();
    bool preservesOrder = true;
    int64_t lastNonUnit = -1;
    std::vector<LongType> outShape(order.size());
    bool identity = true;
    for (size_t i = 0; i < order.size(); ++i) {
      const int64_t srcAxis = order[i];
      if (srcAxis < 0 || static_cast<size_t>(srcAxis) >= inShape.size()) {
        preservesOrder = false;
        break;
      }
      if (srcAxis != static_cast<int64_t>(i)) identity = false;
      const LongType dim = static_cast<LongType>(inShape[static_cast<size_t>(srcAxis)]);
      outShape[i] = dim;
      if (dim != 1) {
        if (srcAxis < lastNonUnit) preservesOrder = false;
        lastNonUnit = srcAxis;
      }
    }
    if (identity) return value;
    if (preservesOrder) return reshapeTo(value, outShape);
  }
  return std::make_shared<ov::op::v1::Transpose>(value, i32VectorConstant(order))->output(0);
}

}  // namespace

std::vector<std::shared_ptr<void>> openVinoLaneOpExtensions() {
  // One entry per OPENVINO_OP class in this file, each held as the
  // ov::Extension base, so static_pointer_cast<ov::Extension> recovers it
  // exactly. Every class keeps all of its state in visit_attributes, which is
  // what lets the IR reader rebuild it from a cache entry. These are the
  // dtype-carrier nodes that keep an 8-byte or sub-f32 payload exact where the
  // plugin's own ConvertPrecision would narrow it (storage reinterpretation,
  // selection and truth of a held value): data movement and bit tests only,
  // no framework op runs in any of them.
  const std::vector<std::shared_ptr<ov::Extension>> extensions = {
      std::make_shared<ov::OpExtension<StorageBitcastOp>>(), std::make_shared<ov::OpExtension<StorageConvertOp>>(),
      std::make_shared<ov::OpExtension<StorageSelectOp>>(), std::make_shared<ov::OpExtension<StorageTruthOp>>(),
      std::make_shared<ov::OpExtension<StorageWordsOp>>()};
  return std::vector<std::shared_ptr<void>>(extensions.begin(), extensions.end());
}

namespace {

// ── tensor tokens (KernelTemplates.h) ───────────────────────────────────────
//
// The REDUCE template and the normalization template are kernelspec's; the
// lane names the OpenVINO op for each tensor token. OpenVINO reduces with
// its own ReduceSum / ReduceProd / ReduceMax / ReduceMin, so the lane EMITs
// REDUCE: OpenVINO fixes the fold order its own kernel runs, which is not
// promised to match native's at all -- the ADR-0141 contract this lane holds
// itself to is raw-bit equality, not an ulp bound. A SUM/PROD-class pass with
// a floating accumulator is therefore association-sensitive
// (kernelspec::reduceAssociationSensitive, ReduceContract.h/.cpp): a floating
// SUM is lowered through CumSum in native's own association
// (nativeOrderFloatSum), a floating PROD has no ordered primitive and is
// declined (openVinoTensorTable's coversMonoid), and MAX/MIN, BOOL OR/AND and
// an exact bounded integer SUM/PROD are never association-sensitive and keep
// emitting here.

using OvTokenArgs = kernelspec::TensorTokenArgs<OpenVinoExprLane::Value>;

std::vector<OpenVinoExprLane::Value> tokenValue(OvValue value) { return {std::move(value)}; }

ov::element::Type tokenStorage(DataType type) {
  ov::element::Type dtype = ov::element::f32;
  if (!resultDtype(type, dtype) && !integerType(type, dtype)) {
    const std::string message = "OpenVinoKernelExprLane: OpenVINO holds no " + DataTypeUtils::asString(type) + " value";
    THROW_EXCEPTION(message.c_str());
  }
  return dtype;
}

// The coordinate forms (CoordinateCompactionContract.h, ADR-0144). ov::op::v3::NonZero writes the
// coordinates of every non-zero element as a [rank, count] matrix, elements in C order: row `axis`
// is where_np's output `axis`, and the transpose is Where's [count, rank] matrix. `count` is the
// one data-dependent extent; the backend sizes it at run time (OpenVinoGraphBackend.cpp's
// DynamicOutputResizer, LaneTableTraits::dataDependentExtents). The plugin computes an INT64 value
// in 32 bits (OpenVinoGraphBackend.cpp's numeric contract), which holds every coordinate, and the
// whole matrix's element count, exactly when the contract says fitsInt32Carrier.
kernelspec::RouteVerdict OpenVinoExprLane::wholeSpaceCoordinatesReason(
    const kernelspec::CoordinateCompactionContract& contract) {
  using Kind = kernelspec::KernelSpec::CompactionKind;
  if (!contract.ok()) return contract.reason;
  if (contract.kind != Kind::WHERE_COORDINATES && contract.kind != Kind::WHERE_NP)
    return std::string("OpenVINO whole-space coordinates: not a coordinate form");
  if (contract.rank <= 0) return std::string("OpenVINO whole-space coordinates: a scalar condition has no axis");
  if (contract.coordinateType != DataType::INT64)
    return std::string("OpenVINO whole-space coordinates: NonZero's coordinates are stated as INT64");
  if (contract.kind == Kind::WHERE_NP && static_cast<int>(contract.outputTypes.size()) > contract.rank)
    return std::string("OpenVINO whole-space coordinates: more coordinate outputs than condition axes");
  if (contract.kind == Kind::WHERE_COORDINATES && contract.outputTypes.size() != 1)
    return std::string("OpenVINO whole-space coordinates: Where's coordinate form writes one matrix");
  if (!contract.fitsInt32Carrier)
    return kernelspec::RouteVerdict::libraryLimit(
        "OPENVINO_COORDINATE_CARRIER",
        "OpenVINO whole-space coordinates: the plugin computes INT64 in 32 bits, and this condition's coordinate "
        "matrix (rank * length elements) does not fit it");
  return kernelspec::RouteVerdict::admit();
}

std::vector<OpenVinoExprLane::Value> OpenVinoExprLane::wholeSpaceCoordinates(
    const Value& condition, const kernelspec::CoordinateCompactionContract& contract) {
  using Kind = kernelspec::KernelSpec::CompactionKind;
  // The row's own test (x != 0, NaN true) in the condition's storage type, never the plugin's
  // reading of a re-typed operand: NonZero then sees a boolean.
  //
  // The INT64 coordinates are NOT held (holdStorage): the plugin's NonZero node writes 32-bit
  // coordinates only and refuses a held INT64 one at compile_model (measured: "NonZero node ...
  // doesn't support demanded output precision", non_zero.cpp's i32 check). Unheld, the plugin
  // computes them in 32 bits and returns the INT64 the model states, which is every coordinate
  // exactly: wholeSpaceCoordinatesReason admits only a contract that fitsInt32Carrier.
  const OvValue matrix = std::make_shared<ov::op::v3::NonZero>(truthOf(condition), ov::element::i64)->output(0);
  std::vector<Value> coordinates;
  if (contract.kind == Kind::WHERE_COORDINATES) {
    const auto order = ov::op::v0::Constant::create(ov::element::i64, {2}, std::vector<int64_t>{1, 0});
    coordinates.push_back(std::make_shared<ov::op::v1::Transpose>(matrix, order->output(0))->output(0));
    return coordinates;
  }
  const auto axis0 = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{0});
  for (size_t axis = 0; axis < contract.outputTypes.size(); ++axis) {
    const auto row = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{static_cast<int64_t>(axis)});
    coordinates.push_back(std::make_shared<ov::op::v8::Gather>(matrix, row->output(0), axis0->output(0))->output(0));
  }
  return coordinates;
}

// The integer type `value` holds in `lane`: a position the signed 32-bit integer its INT64 value is on the i32 carrier
// (positionNodes); an i32 value of an 8-byte walk -- which holds its own values at 8 bytes, and a position on i32 --
// the same; another i32 value the carried type of the lane's own carrier; else the element type's own.
void heldInteger(const OpenVinoExprLane& lane, const OvValue& value, int& bits, bool& isSigned) {
  const ov::element::Type& type = value.get_element_type();
  if (type == ov::element::i32 && (lane.isPositionNode(value.get_node()) || lane.carriedBits == 64)) {
    bits = 32;
    isSigned = true;
    return;
  }
  if (lane.carriedBits != 0 && type == ov::element::i32) {
    bits = lane.carriedBits;
    isSigned = lane.carriedSigned;
    return;
  }
  bits = integerBits(type);
  isSigned = isSignedInt(type);
}

// Whether every value of one integer type is a value of another.
bool integerFits(int bits, bool isSigned, int toBits, bool toSigned) {
  if (isSigned == toSigned) return bits <= toBits;
  return !isSigned && bits < toBits;
}

// `x`, an integer value of (bits, isSigned) or a boolean, as static_cast to
// the carried type on the i32 carrier.
OvValue toCarrier(const OpenVinoExprLane& lane, const OvValue& x, int bits, bool isSigned) {
  if (lane.carriedBits == 64) return convertTo(x, lane.compute);
  const OvValue carried = convertTo(x, ov::element::i32);
  if (x.get_element_type() == ov::element::boolean || integerFits(bits, isSigned, lane.carriedBits, lane.carriedSigned))
    return carried;
  return wrapCarrier(lane, carried);
}

// `x` (any real element type) narrowed or widened into `target` via the
// plugin's own Convert, with every NaN pinned to the bits the framework's
// native device conversions store for HALF/BFLOAT16 -- the same canonical
// values as kernelspec::kspecDeviceNanBits (MlirNarrowing.h) for the MLIR
// lanes, restated here because this lane narrows through OpenVINO's own
// Convert node rather than arith.truncf and has no MLIR headers on its
// include path to share that function directly. ov::float16/ov::bfloat16's
// own float constructors (src/core/src/type/float16.cpp: biased_exp_field_32
// == emask_32 && frac != 0) preserve the source sign and mantissa payload
// bits instead of collapsing every NaN to one canonical pattern, so a plain
// convertTo would let a negative or payload-carrying source NaN produce a
// different f16/bf16 bit pattern than native's cpu_float2ihalf_rn /
// bfloat16::operator=(float&) (both unconditional: 0x7FFF / 0x7FC0
// regardless of the source sign or payload). A no-op for every other real
// target, so WIDEN (always into lane.compute, which the OpenVinoGraphBackend
// numeric contract fixes at FLOAT32) is unaffected.
// composeNarrowFloat (ConversionCompositions.h) over OpenVinoRealConversionLane
// above replaces this hand body's pin step
// for a genuine real source; an INTEGRAL-carrier or other non-float source
// reaching a real target has no NaN to pin at all (composeNarrowFloat's own
// FLOAT_NARROW rule does not admit such a pair), so that case -- and the
// from == to identity WIDEN itself always calls this with (lane.compute,
// lane.compute) == (FLOAT32, FLOAT32) -- stays the plain plugin Convert,
// exactly as this function already returned for every "every other real
// target" case before.
// The magnitude from which a round-to-nearest-even narrowing into FLOAT_NARROW's
// target (FLOAT32 / HALF / BFLOAT16, the only narrow targets) is infinite: the
// format's largest finite value plus half its last place, (2 - 2^-(m+1)) * 2^emax
// over the m fraction bits and the exponent range the one ElementTypeTable states
// (HALF: 65520, not its largest finite 65504). A magnitude between the largest
// finite value and this bound rounds DOWN to that value; the bound itself is a
// tie, and the largest finite value's significand is odd, so the tie is infinity.
// Exact in every FLOAT_NARROW source it is compared in, or rounds up to the
// source's next value (65536 in BFLOAT16, infinity in HALF for a BFLOAT16 target),
// below which no source value reaches it.
double roundsToInfinityFrom(DataType to) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(to);
  if (!info.isFloat() || info.exponentBits == 0)
    THROW_EXCEPTION("OpenVinoKernelExprLane: roundsToInfinityFrom has no float range for this target");
  const int emax = (1 << (info.exponentBits - 1)) - 1;
  return std::ldexp(2.0 - std::ldexp(1.0, -(static_cast<int>(info.mantissaBits) + 1)), emax);
}

OvValue narrowRealDeviceNan(const OvValue& x, const ov::element::Type& target) {
  const DataType from = storageOf(x.get_element_type());
  const DataType to = storageOf(target);
  if (from == DataType::UNKNOWN || to == DataType::UNKNOWN) return convertTo(x, target);
  const kernelspec::ConversionRule rule = kernelspec::conversionRuleOf(from, to);
  OpenVinoRealConversionLane adapter;
  // A FLOAT_WIDEN pair is exact, except that the plugin Convert keeps a HALF
  // NaN's payload: the central float conversion widens it to the one canonical
  // NaN (composeFloatConversion, ADR-0154).
  if (rule == kernelspec::ConversionRule::FLOAT_WIDEN)
    return kernelspec::composeFloatConversion(adapter, x, from, to);
  // Every other pair but FLOAT_NARROW has no NaN to pin, but still holds narrow/wide storage types (StorageExact)
  // so inference_precision(f32) does not erase an intentional rounding boundary (e.g. integer -> HALF / BFLOAT16).
  if (rule != kernelspec::ConversionRule::FLOAT_NARROW) return OpenVinoRealConversionLane::holdStorage(convertTo(x, target));
  // On non-BF16 hosts, adapter.convert(FLOAT32 -> BFLOAT16) runs composeFloatToBfloat16Bits,
  // which already performs IEEE RNE rounding, overflow-to-infinity, and canonical NaN (0x7FC0)
  // in one pass. Calling composeNarrowFloat + the overflow select on top would emit 26 redundant
  // full-tensor passes.
  if (from == DataType::FLOAT32 && to == DataType::BFLOAT16 && !openVinoIsaComputes(DataType::BFLOAT16)) {
    return adapter.convert(x, from, to);
  }
  const OvValue narrowed = kernelspec::composeNarrowFloat(adapter, x, from, to);
  // composeNarrowFloat's own rounding step is this lane's plugin Convert, which
  // does not reproduce IEEE-754 overflow-to-infinity on a float->float narrow:
  // measured, DOUBLE->FLOAT32 of a magnitude beyond FLT_MAX returns FLT_MAX, not
  // +-inf. Patch it the same way composeSaturatingFloatToInt's SaturatingConversionPlan
  // patches a 32/64-bit integer's max: select the correctly signed infinity when
  // the source magnitude reaches the bound a round-to-nearest narrowing overflows
  // from (roundsToInfinityFrom). The bound is NOT the target's largest finite
  // value: 65504 < |x| < 65520 is 65504 in HALF, which the Convert already
  // returns, and selecting infinity there turned softsign(65504)'s stored
  // 1 + |x| = 65505 into infinity (compiled 0 where native is 1) and a biasadd
  // sum of 65504.5 into infinity where native stores 65504.
  const ov::element::Type& source = x.get_element_type();
  OvValue overflows;
  OvValue negative;
  if (source == ov::element::f64) {
    // A DOUBLE source is decided on its limbs (doubleOrderOf): Abs, GreaterEqual and Less of an f64 are 8-byte
    // Eltwise nodes the CPU plugin does not run -- measured as "jit_uni_eltwise_generic.cpp:666: unsupported
    // src_prc: f64" in compile_model on random_gamma DOUBLE -> FLOAT32 / HALF / BFLOAT16. The bound is exact in
    // DOUBLE. A NaN passes neither test, as the IEEE GreaterEqual and Less these replace are false for NaN.
    const double boundValue = roundsToInfinityFrom(to);
    uint64_t boundBits = 0;
    std::memcpy(&boundBits, &boundValue, sizeof(boundBits));
    const OvDoubleOrder order = doubleOrderOf(x);
    const OvValue number = doubleOrdered(order);
    overflows = std::make_shared<ov::op::v1::LogicalAnd>(
                    number, limbsCompare(ExprOp::CMP_GE, order.magnitude, limbsConstant(boundBits), false))
                    ->output(0);
    negative = std::make_shared<ov::op::v1::LogicalAnd>(
                   number, limbsCompare(ExprOp::CMP_LT, order.key, limbsConstant(0), true))
                   ->output(0);
  } else {
    const OvValue magnitude = std::make_shared<ov::op::v0::Abs>(x)->output(0);
    // bound/zero pair directly against magnitude/x: an unheld 16-bit float Constant here is exactly the
    // asymmetry the holdStorage comment below documents for posInf/negInf, just one step earlier in this same
    // function.
    const OvValue bound =
        OpenVinoRealConversionLane::holdStorage(scalarConstant<double>(source, roundsToInfinityFrom(to)));
    overflows = std::make_shared<ov::op::v1::GreaterEqual>(magnitude, bound)->output(0);
    negative = std::make_shared<ov::op::v1::Less>(
        x, OpenVinoRealConversionLane::holdStorage(scalarConstant<double>(source, 0.0)))->output(0);
  }
  // holdStorage below (OpenVinoRealConversionLane, ADR-0141): a bare f16/bf16
  // Constant is exactly what inference_precision(f32)'s ConvertPrecision pass
  // re-types to f32 (it only skips a node carrying ov::StorageExact), while
  // `narrowed`'s own f16/bf16 nodes already carry that marker through
  // composeNarrowFloat's convert()/bitcast() primitives. An unmarked posInf/
  // negInf paired with the marked `narrowed` is precisely the asymmetry this
  // pass leaves inconsistent: measured, compile_model then rejects the Select
  // with "Argument 1 and 2 element types must match" (one operand re-typed to
  // f32, the other re-inferred f16/bf16 from its still-held operands).
  const OvValue posInf =
      OpenVinoRealConversionLane::holdStorage(scalarConstant<double>(target, std::numeric_limits<double>::infinity()));
  const OvValue negInf = OpenVinoRealConversionLane::holdStorage(
      scalarConstant<double>(target, -std::numeric_limits<double>::infinity()));
  // Each Select pairs one infinity with the live narrowed value, never two
  // constants: compile_model's precision pipeline re-types a constant-only
  // f16/bf16 subgraph (Select(negative, -inf, +inf) folds to one) to f32, so a
  // Select whose other arm stays the narrowed f16 fails validation there.
  const OvValue negativeOverflow = std::make_shared<ov::op::v1::LogicalAnd>(overflows, negative)->output(0);
  // A BFLOAT16 target the host ISA does not compute selects on its bits (selectsBfloat16OnBits).
  if (selectsBfloat16OnBits(target))
    return laneSelect(negativeOverflow, negInf, laneSelect(overflows, posInf, narrowed));
  const OvValue positiveSaturated = std::make_shared<ov::op::v1::Select>(overflows, posInf, narrowed)->output(0);
  return std::make_shared<ov::op::v1::Select>(negativeOverflow, negInf, positiveSaturated)->output(0);
}

// A FLOAT32 / HALF / BFLOAT16 `x` saturated into INT64 / UINT64 (`target`) by native's rule (saturatingFloatToInt)
// with no 8-byte Eltwise: the value widens exactly to FLOAT32 (as composeSaturatingFloatToInt's plan does), its
// truncated magnitude splits into limbs (limbsFromF32), a negative value takes the limbs' two's-complement negation,
// the plan's NaN / below / above cases replace their elements (limbsSaturate), and StorageWordsOp joins the two words
// into the target's storage. composeSaturatingFloatToInt itself selects and patches on the 64-bit result, an Eltwise
// the plugin does not run at 8 bytes. A DOUBLE source is decided on its bits instead (exactDoubleToWideInt): FLOAT32
// would round it, and the plugin computes f64 arithmetic in f32.
OvValue exactFloatToWideInt(const OvValue& x, const ov::element::Type& target) {
  const DataType from = storageOf(x.get_element_type());
  const DataType to = storageOf(target);
  const kernelspec::SaturatingConversionPlan plan = kernelspec::saturatingConversionPlan(from, to);
  if (!plan.valid || plan.floatType != DataType::FLOAT32 || !isWideInteger(target))
    THROW_EXCEPTION("OpenVinoKernelExprLane: exactFloatToWideInt converts FLOAT32 / HALF / BFLOAT16 into INT64 / UINT64");
  OpenVinoRealConversionLane adapter;
  const OvValue v = from == DataType::FLOAT32 ? x : adapter.convert(x, from, DataType::FLOAT32);
  OvLimbs64 l = limbsFromF32(v);
  if (target == ov::element::i64) {
    const OvValue negative =
        std::make_shared<ov::op::v1::Less>(v, scalarConstant<double>(ov::element::f32, 0.0))->output(0);
    l = limbsBlend(boolMask(negative), limbsNegate(l), l);
  }
  LimbSaturation rule;
  rule.nanBits = 0;
  // min(Z): INT64_MIN (plan.lower is -2^63, exact in int64) or 0 for UINT64.
  rule.belowBits = static_cast<uint64_t>(static_cast<int64_t>(plan.lower));
  rule.aboveBits = plan.maxBits;
  rule.lower = plan.lower;
  rule.upperExclusive = plan.upperExclusive;
  const std::array<OvValue, 2> words = limbsToWords(limbsSaturate(l, v, rule));
  return storage64OfWords(words[0], words[1], target);
}

// A DOUBLE `x` saturated into INT64 / UINT64 (`target`) by native's rule (saturatingFloatToInt) with no f64
// arithmetic and no 8-byte Eltwise. StorageWordsOp splits x's bits into two i32 words, read as limbs; the sign, the
// 11-bit exponent field E and the 52-bit fraction are bit fields of those limbs. The significand M (the fraction with
// the implicit bit where E != 0) moves by limb shifts to trunc(|x|) = M >> (1075 - E) for E <= 1075 and
// M << (E - 1075) above, each count clamped to [0, 63]: a right shift of 53 or more is 0, and a left shift that
// loses bits is replaced by saturation, whose upper bound is at most 2^64 (E = 1087, a count of 12). INT64 negates a
// negative value; -2^63 negates to itself, INT64_MIN. The plan's cases are decided on the fields, every compare on
// values below 2^12: x >= upperExclusive = 2^u is a clear sign with E >= 1023 + u (+inf included); x < lower is,
// for lower = -2^l, a set sign with E > 1023 + l, or E == 1023 + l and a nonzero fraction, and for lower = 0 a set
// sign with any nonzero field (-0 is not below 0, and truncates to 0). NaN (E == 0x7FF with a nonzero fraction, any
// sign or payload) is the outermost select, applied last, so it wins over the bound tests that a NaN's exponent field
// also passes.
OvValue exactDoubleToWideInt(const OvValue& x, const ov::element::Type& target) {
  const kernelspec::SaturatingConversionPlan plan =
      kernelspec::saturatingConversionPlan(DataType::DOUBLE, storageOf(target));
  if (x.get_element_type() != ov::element::f64 || !plan.valid || plan.floatType != DataType::DOUBLE ||
      !isWideInteger(target))
    THROW_EXCEPTION("OpenVinoKernelExprLane: exactDoubleToWideInt converts DOUBLE into INT64 / UINT64");
  // frexp states a power of two 2^u as 0.5 * 2^(u + 1).
  int upperExponent = 0;
  const double upperFraction = std::frexp(plan.upperExclusive, &upperExponent);
  int lowerExponent = 0;
  const double lowerFraction = plan.lower == 0.0 ? 0.5 : std::frexp(-plan.lower, &lowerExponent);
  if (upperFraction != 0.5 || plan.upperExclusive < 2.0 || lowerFraction != 0.5 || plan.lower > 0.0)
    THROW_EXCEPTION("OpenVinoKernelExprLane: exactDoubleToWideInt decides bounds of 0 or -2^l below and 2^u above");
  const int32_t upperField = 1023 + (upperExponent - 1);
  const int32_t lowerField = 1023 + (lowerExponent - 1);

  const std::array<OvValue, 2> words = wordsOfStorage64(x);
  const OvLimbs64 bits = limbsFromWords(words[0], words[1]);
  const OvValue zero = i32Constant(0);
  const auto nonzero = [&](const OvValue& v) -> OvValue {
    return std::make_shared<ov::op::v1::NotEqual>(v, zero)->output(0);
  };
  const auto both = [](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::LogicalAnd>(a, b)->output(0);
  };
  const auto either = [](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::LogicalOr>(a, b)->output(0);
  };
  const OvValue top = bits.limb[3];
  const OvValue negative = nonzero(bitAnd(top, i32Constant(0x8000)));
  const OvValue field = bitAnd(shiftRight(top, i32Constant(4)), i32Constant(0x7FF));
  const OvValue fractionTop = bitAnd(top, i32Constant(0xF));
  const OvValue fractionNonzero = nonzero(bitOr(bitOr(fractionTop, bits.limb[2]), bitOr(bits.limb[1], bits.limb[0])));

  // M: the fraction, with the implicit bit (bit 52: limb 3's bit 4) where E != 0.
  OvLimbs64 significand = bits;
  significand.limb[3] = bitOr(fractionTop, bitAnd(boolMask(nonzero(field)), i32Constant(0x10)));
  const auto clampCount = [&](const OvValue& c) -> OvValue {
    const OvValue atLeastZero = blend(boolMask(std::make_shared<ov::op::v1::Greater>(c, zero)->output(0)), c, zero);
    return blend(boolMask(std::make_shared<ov::op::v1::Greater>(atLeastZero, i32Constant(63))->output(0)),
                 i32Constant(63), atLeastZero);
  };
  const OvValue rightCount = clampCount(
      std::make_shared<ov::op::v1::Subtract>(leftOperand(i32Constant(1075), field), field)->output(0));
  const OvValue leftCount = clampCount(std::make_shared<ov::op::v1::Subtract>(field, i32Constant(1075))->output(0));
  OvLimbs64 l = limbsShiftLeft(limbsShiftRight(significand, rightCount), leftCount);
  if (target == ov::element::i64) l = limbsBlend(boolMask(negative), limbsNegate(l), l);

  const OvValue positive = std::make_shared<ov::op::v1::LogicalNot>(negative)->output(0);
  const OvValue above = both(
      positive, std::make_shared<ov::op::v1::GreaterEqual>(field, i32Constant(upperField))->output(0));
  OvValue below;
  if (plan.lower == 0.0) {
    below = both(negative, either(nonzero(field), fractionNonzero));
  } else {
    const OvValue beyond = std::make_shared<ov::op::v1::Greater>(field, i32Constant(lowerField))->output(0);
    const OvValue atBound = both(std::make_shared<ov::op::v1::Equal>(field, i32Constant(lowerField))->output(0),
                                 fractionNonzero);
    below = both(negative, either(beyond, atBound));
  }
  const OvValue isNanBits =
      both(std::make_shared<ov::op::v1::Equal>(field, i32Constant(0x7FF))->output(0), fractionNonzero);
  const auto where = [](const OvValue& condition, uint64_t value, const OvLimbs64& otherwise) {
    return limbsBlend(boolMask(condition), limbsConstant(value), otherwise);
  };
  // min(Z): INT64_MIN (plan.lower is -2^63, exact in int64) or 0 for UINT64. NaN -> 0 is applied last (outermost).
  const uint64_t belowBits = static_cast<uint64_t>(static_cast<int64_t>(plan.lower));
  const OvLimbs64 saturated = where(isNanBits, 0, where(below, belowBits, where(above, plan.maxBits, l)));
  const std::array<OvValue, 2> out = limbsToWords(saturated);
  return storage64OfWords(out[0], out[1], target);
}

// An INT64 / UINT64 `x` into BFLOAT16, rounded once (ConversionCompositions.h's StorageNarrowing::throughOddFloat):
// its words as limbs, rounded to odd in FLOAT32 (limbsToF32), then the FLOAT32 -> BFLOAT16 narrowing every float takes
// here (narrowRealDeviceNan). The plugin's own Convert rounds twice, static_cast<float> first: 2^32 + 2^24 + 1 becomes
// 2^32 + 2^24 in FLOAT32, a BFLOAT16 tie that rounds to even, 2^32, where the value's nearest BFLOAT16 is
// 2^32 + 2^25. No 8-byte Eltwise runs: StorageWordsOp moves the words and the limbs are i32.
OvValue wideIntegerToBfloat16(const OvValue& x) {
  const std::array<OvValue, 2> words = wordsOfStorage64(x);
  const OvValue oddFloat = limbsToF32(limbsFromWords(words[0], words[1]), x.get_element_type() == ov::element::i64,
                                      LimbRounding::TO_ODD);
  return narrowRealDeviceNan(oddFloat, ov::element::bf16);
}

// `x` as the real `target`. A u32 value (a u32 element or the u32 carrier)
// converts through its two 16-bit halves: lo is the low 16 bits, and the i32
// bits - lo (exact, wrapping arithmetic) has 16 significant bits, so its f32 is
// exact, and so is that f32 lifted by 2^32 when the pattern is negative. The
// sum is one rounding of the exact value, as static_cast<float> is. One
// bitwise op, which the plugin never fuses; the rest are i32 and f32
// arithmetic chains. The plugin's own Convert is exact only from a u32
// Parameter, never from i32 bits.
OvValue realOf(const OpenVinoExprLane& lane, const OvValue& x, const ov::element::Type& target) {
  const ov::element::Type& source = x.get_element_type();
  // An INT64 / UINT64 into BFLOAT16 rounds once, through its limbs (wideIntegerToBfloat16).
  if (isWideInteger(source) && target == ov::element::bf16) return wideIntegerToBfloat16(x);
  // A position is the signed 32-bit integer its INT64 value is, whatever the walk's carrier (positionNodes).
  const bool u32Bits = !lane.isPositionNode(x.get_node()) &&
                       (source == ov::element::u32 ||
                        (source == ov::element::i32 && lane.carriedBits == 32 && !lane.carriedSigned));
  // An integer into DOUBLE is one held Convert (OpenVinoRealConversionLane::convert: a rounding boundary held
  // StorageExact, so the precision pass keeps its f64 output). The CPU node runs cpu_convert's generic
  // ConvertPrecision<std::tuple<src_t, double>> with an f64 interim. Range<src_t> of an integral source never narrows
  // for a real interim (cpu_convert.cpp Range::fit), so its clamp is the identity and the value is
  // static_cast<double>(src): exact for every integer of 32 bits or fewer, and for an INT64 / UINT64 the one
  // round-to-nearest-even static_cast that native's INTEGER_TO_FLOAT is. A Parameter keeps its own element type into
  // the Convert (fuse_type_to_parameter inserts no Convert before a Convert consumer), and a 16-bit value the pass
  // re-types to i32 keeps its value. A u32 node inside the island is the one value the pass re-types to i32 *bits*,
  // which the Convert would read as signed. So a UINT32 enters through its UINT64 words: the low word its bits, the
  // high word zero, held 8-byte storage (StorageWordsOp) that the Convert reads unsigned. The f32 arithmetic below
  // rounds a UINT32 past 2^24 and serves only the 32-bit-and-narrower float targets.
  // A BOOL is the same held Convert (FROM_BOOL). It reaches the Convert as one byte holding 0 or 1:
  // - a boolean Parameter keeps its element type (no Convert is inserted before a Convert consumer);
  // - an in-island truth is a boolean node the precision pass re-types to u8 {0, 1}, never to i32 / f32;
  // - the plugin reads boolean storage as uint8_t (cpu_convert.cpp PrecisionInfo<boolean>).
  // So the value is static_cast<double>(0 or 1). ov::element::boolean is not is_integral_number(), so it is named.
  if (target == ov::element::f64 && (source.is_integral_number() || source == ov::element::boolean)) {
    OvValue wide = x;
    if (u32Bits) {
      const OvValue low = source == ov::element::i32 ? x : convertTo(x, ov::element::i32);
      wide = storage64OfWords(low, bitAnd(low, i32Constant(0)), ov::element::u64);
    }
    OpenVinoRealConversionLane adapter;
    return adapter.convert(wide, storageOf(wide.get_element_type()), DataType::DOUBLE);
  }
  // A 32-bit integer into BFLOAT16 rounds once too, through its limbs rounded to odd in FLOAT32: the plugin's Convert
  // rounds twice (through FLOAT32 first) for a magnitude past 2^24.
  if (target == ov::element::bf16 && (source == ov::element::i32 || source == ov::element::u32)) {
    const OvValue carried = convertTo(x, ov::element::i32);
    const OvValue oddFloat = limbsToF32(limbsFromInt32(carried, !u32Bits), !u32Bits, LimbRounding::TO_ODD);
    return narrowRealDeviceNan(oddFloat, ov::element::bf16);
  }
  // A <=16-bit integer (or boolean, or i32 into f16 whose finite range is < 2^16) converts losslessly to f32,
  // then narrows through narrowRealDeviceNan so HALF/BFLOAT16 rounding holds StorageExact, overflows to +-inf,
  // and uses composeFloatToBfloat16Bits on non-BF16 CPUs (rationaltanh_bp SHORT/UINT16 -> HALF/BFLOAT16).
  if (!u32Bits && (source.is_integral_number() || source == ov::element::boolean) &&
      (target == ov::element::f16 || target == ov::element::bf16) &&
      (source.bitwidth() <= 16 || (target == ov::element::f16 && source == ov::element::i32))) {
    return narrowRealDeviceNan(convertTo(x, ov::element::f32), target);
  }
  if (!u32Bits) return narrowRealDeviceNan(x, target);
  const OvValue bits = convertTo(x, ov::element::i32);
  const OvValue sum = std::make_shared<StorageConvertOp>(bits, ov::element::f32, 1)->output(0);
  return target == ov::element::f32 ? sum : narrowRealDeviceNan(sum, target);
}

// The saturating float->int rule (types/saturating_cast.h) is composeSaturatingFloatToInt
// (ConversionCompositions.h) over OpenVinoRealConversionLane above, rather
// than mapped onto OpenVINO's own Convert directly (ADR-0141): v0::Convert
// from a real source into an integer destination does not saturate NaN /
// +-inf / out-of-range magnitudes -- it reinterprets the wrapped bit
// pattern (measured: FLOAT32->INT8 of 255.9 produces -1, not the saturated
// 127; FLOAT32->INT32 of NaN/inf/overflow all collapse to INT32_MIN).
// Convert IS bit-exact for every value already inside [dstMin, dstMax],
// which is exactly the clamp-then-convert shape the central composition
// already encodes once for every lane (ADR-0154); the former
// realToI32/realToU32/narrowIntBound/narrowIntZero/narrowFloatBounds family
// (this lane's own by-hand version of that same clamp/patch shape,
// including the 32-bit-target "subtract the overflow flag" trick) is
// deleted in favor of it. storageOf (above) recovers the DataType either
// side of `x`/`target` needs; composeSaturatingFloatToInt itself widens a
// HALF/BFLOAT16 source to FLOAT32 first (plan.floatType), so the former
// separate f16/bf16 pre-widening step for the i32/u32 branch is no longer
// needed either -- every admitted target width (8/16/32-bit) now shares
// the one call below.
OvValue exactFloatToInt(const OvValue& x, const ov::element::Type& target) {
  // An INT64 / UINT64 target assembles its result on limbs: from a DOUBLE's bit fields (exactDoubleToWideInt), from
  // any other real's FLOAT32 (exactFloatToWideInt).
  if (isWideInteger(target))
    return x.get_element_type() == ov::element::f64 ? exactDoubleToWideInt(x, target) : exactFloatToWideInt(x, target);
  const DataType from = storageOf(x.get_element_type());
  const DataType to = storageOf(target);
  if (from == DataType::UNKNOWN || to == DataType::UNKNOWN)
    THROW_EXCEPTION("OpenVinoKernelExprLane: exactFloatToInt has no DataType for this element type");
  OpenVinoRealConversionLane adapter;
  // Snippets-fusable saturating FLOAT32 -> 8/16/32-bit integer path:
  // uses v0::Clamp (1 op instead of 4) and for INT32/UINT32 replaces the 7-op bitwise
  // blend(boolMask(saturates), maxBits, result) with exact i32 Add(result, saturates * delta)
  // (INT32: 2147483520 + 127 = INT32_MAX; UINT32: -256 + 255 = -1 = UINT32_MAX).
  const kernelspec::SaturatingConversionPlan plan = kernelspec::saturatingConversionPlan(from, to);
  if (plan.valid && plan.floatType == DataType::FLOAT32 &&
      (from == DataType::FLOAT32 || from == DataType::HALF || from == DataType::BFLOAT16) &&
      (to == DataType::INT8 || to == DataType::UINT8 || to == DataType::INT16 || to == DataType::UINT16 ||
       to == DataType::INT32 || to == DataType::UINT32)) {
    const OvValue v = from == DataType::FLOAT32 ? x : adapter.convert(x, from, DataType::FLOAT32);
    if (to == DataType::UINT32) {
      return atStorage(std::make_shared<StorageConvertOp>(v, ov::element::i32, 2)->output(0), DataType::UINT32);
    }
    const OvValue isNan = std::make_shared<ov::op::v1::NotEqual>(v, v)->output(0);
    const OvValue safe =
        std::make_shared<ov::op::v1::Select>(isNan, scalarConstant<float>(ov::element::f32, 0.0f), v)->output(0);
    const OvValue clamped = std::make_shared<ov::op::v0::Clamp>(safe, plan.lower, plan.clampHigh)->output(0);
    OvValue result = adapter.convert(clamped, DataType::FLOAT32, to);
    if (plan.patchMax) {
      const OvValue saturates =
          std::make_shared<ov::op::v1::GreaterEqual>(v, scalarConstant<double>(ov::element::f32, plan.upperExclusive))
              ->output(0);
      const int32_t maxDelta = (to == DataType::INT32) ? 127 : 255;
      const OvValue delta =
          std::make_shared<ov::op::v1::Multiply>(convertTo(saturates, ov::element::i32), i32Constant(maxDelta))
              ->output(0);
      result = std::make_shared<ov::op::v1::Add>(result, delta)->output(0);
    }
    return atStorage(result, to);
  }
  // The composition's result of an 8/16/32-bit target is on the i32 carrier; it leaves as the
  // node of the target's own element type (the storage boundary).
  return atStorage(kernelspec::composeSaturatingFloatToInt(adapter, x, from, to), to);
}

// static_cast of the integer `x` into the integer `target`: the plugin's Convert when the target
// holds every source value; the same eight bytes when both are 64 bits wide (they differ in
// signedness alone, so the cast is the held reinterpretation); else the low bits of the target's
// width on the i32 carrier, sign-extended or masked. The carrier holds 32 bits: measured on cast
// INT64 <-> UINT64 before the 64-bit case was stated, 2^53 + 1 came out as 1 and a negative INT64
// as the sign extension of its low word.
OvValue integerOf(const OpenVinoExprLane& lane, const OvValue& x, const ov::element::Type& target) {
  int bits = 0, toBits = integerBits(target);
  bool isSigned = false, toSigned = isSignedInt(target);
  heldInteger(lane, x, bits, isSigned);
  // A value of at most 32 bits into an 8-byte integer is built from its two words (StorageWordsOp, data movement):
  // the low word its own bits, the high word its sign (signed) or zero -- static_cast's extension, read in the target's
  // signedness. A plain Convert into i64 / u64 is an unheld 8-byte value the plugin's precision pass narrows back to
  // i32, which no 8-byte store or reinterpretation reads (an INT64 -> UINT64 store's StorageBitcast of it, measured).
  if (toBits == 64 && bits <= 32) {
    const OvValue low = x.get_element_type() == ov::element::i32 ? x : convertTo(x, ov::element::i32);
    const OvValue high = isSigned ? shiftRight(low, i32Constant(31)) : bitAnd(low, i32Constant(0));
    return storage64OfWords(low, high, target);
  }
  if (integerFits(bits, isSigned, toBits, toSigned)) return convertTo(x, target);
  if (bits == 64 && toBits == 64) {
    OpenVinoRealConversionLane adapter;
    return adapter.bitcast(x, storageOf(x.get_element_type()), storageOf(target));
  }
  return convertTo(wrapInt(convertTo(x, ov::element::i32), toBits, toSigned), target);
}

// static_cast<bool>(x) of a non-boolean `x`: x != 0, NaN true, -0 false (IEEE NotEqual) -- stated as the
// compare rather than left to the plugin's Convert-to-boolean, which clamps to [0, 1] and truncates (0.5
// and -5 become false). The zero is held at x's own storage type (holdStorage): the precision pass re-types
// a bare f16/bf16 Constant to f32 while x keeps its type, and compile_model then refuses the compare.
// Measured on cast HALF -> BOOL and BFLOAT16 -> BOOL: NotEqual(f16 | bf16, Constant f32). A 64-bit integer
// is compared as its f32: every nonzero value rounds to a nonzero f32 (its magnitude is at least 1), and an
// 8-byte Eltwise compare does not execute on this plugin (admitOpenVinoNodePolicy's carriedBits == 64 note).
OvValue truthOfValue(const OvValue& x) {
  const ov::element::Type& source = x.get_element_type();
  // A DOUBLE is decided on its limbs (doubleOrderOf): nonzero exactly when its magnitude bits are, so NaN is true and
  // -0 false. An f64 NotEqual is an 8-byte Eltwise the plugin does not run.
  if (source == ov::element::f64)
    return limbsCompare(ExprOp::CMP_NE, doubleOrderOf(x).magnitude, limbsConstant(0), false);
  const OvValue compared =
      source.is_integral_number() && integerBits(source) == 64 ? convertTo(x, ov::element::f32) : x;
  const OvValue zero =
      OpenVinoRealConversionLane::holdStorage(scalarConstant<double>(compared.get_element_type(), 0.0));
  return std::make_shared<ov::op::v1::NotEqual>(compared, zero)->output(0);
}

// A storage value into the compute type: an integer one onto the INTEGRAL
// carrier (wrapped when the carried type does not hold every value of its
// storage type); a real one into INTEGRAL compute by native's sd_cast into
// the carried integer type -- the saturating float->int rule (exactFloatToInt,
// the same conversion NARROW and CONVERT run), whose result is inside the
// carried range and so goes onto the carrier without a wrap (cumsum of a
// FLOAT input into an INT32 output: helpers::prefix's sd_cast<X,
// AggregateType<Z>>); anything else converted.
std::vector<OpenVinoExprLane::Value> tokenWiden(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const OvValue& x = operand(&args.operands[0]);
  const ov::element::Type& source = x.get_element_type();
  if (lane.carriedBits != 0) {
    if (source.is_real()) {
      const ov::element::Type carried =
          lane.carriedBits == 64 ? lane.compute
                                 : tokenStorage(kernelspec::integerDataType(lane.carriedBits, lane.carriedSigned));
      return tokenValue(toCarrier(lane, exactFloatToInt(x, carried), lane.carriedBits, lane.carriedSigned));
    }
    int bits = 0;
    bool isSigned = false;
    if (source != ov::element::boolean) {
      bits = integerBits(source);
      isSigned = isSignedInt(source);
    }
    return tokenValue(toCarrier(lane, x, bits, isSigned));
  }
  if (lane.compute.is_real()) return tokenValue(realOf(lane, x, lane.compute));
  return tokenValue(convertTo(x, lane.compute));
}

// An OpenVINO value carries its own element type, so a NARROW `from` a READ
// storage converts from the type the value already holds.
std::vector<OpenVinoExprLane::Value> tokenNarrow(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const ov::element::Type target = tokenStorage(args.type);
  const OvValue& x = operand(&args.operands[0]);
  if (target == ov::element::boolean && x.get_element_type() != target) return tokenValue(truthOfValue(x));
  const ov::element::Type& source = x.get_element_type();
  OvValue narrowed;
  if (source.is_integral_number() && target.is_integral_number() && source != target) {
    narrowed = integerOf(lane, x, target);
  } else if (source.is_real() && target.is_integral_number()) {
    narrowed = exactFloatToInt(x, target);
  } else if (target.is_real()) {
    narrowed = realOf(lane, x, target);
  } else {
    narrowed = convertTo(x, target);
  }
  // NARROW is the shared templates' native storage boundary (MapTemplates.h),
  // including f32 -> f32. Preserve its rounding without inserting a tensor,
  // partition or identity op. Within a body, ExprNode's policy remains the
  // authority; this token additionally prevents contraction across slot stores.
  if (target.is_real()) ov::mark_fp_rounding_boundary(narrowed.get_node_shared_ptr());
  return tokenValue(narrowed);
}

// ExprOp::CONVERT (ADR-0165 Decision 1, step 2): the explicit dtype
// transition node, over the identical (from, to) dispatch tokenNarrow above
// already runs at the storage boundary -- int<->int through integerOf, a real
// source into an integer destination through
// the saturating rule (exactFloatToInt / composeSaturatingFloatToInt), any
// destination into a real through realOf, and the plugin's own plain Convert
// otherwise. `from` is read off the operand's own ov::element::Type: an
// OvValue always carries its real element type, never assumed.
OvValue kexprConvert(OpenVinoExprLane& lane, const OvExprArgs& args) {
  const OvValue& x = operand(args.a);
  const ov::element::Type& source = x.get_element_type();
  const ov::element::Type target = tokenStorage(kernelspec::exprConvertTarget(args.node));
  if (source == target) return x;
  if (target == ov::element::boolean) return truthOfValue(x);
  if (source.is_integral_number() && target.is_integral_number()) return integerOf(lane, x, target);
  if (source.is_real() && target.is_integral_number()) return exactFloatToInt(x, target);
  if (target.is_real()) return realOf(lane, x, target);
  return convertTo(x, target);
}

// Forward declarations: tokenFill shares tokenBroadcast's 8-byte word-broadcast path
// so oneDNN never receives an f64/i64/u64 Broadcast and ConvertPrecision cannot narrow
// an unmarked f64 Constant+Broadcast to f32.
bool crossesLoopAsWords(const ov::element::Type& type);
OvValue loopPortWords(const OvValue& value);
OvValue loopPortValue(const OvValue& words, const ov::element::Type& type);

std::vector<OpenVinoExprLane::Value> tokenFill(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const std::vector<LongType> targetDims = lane.effectiveChunkShape(args.shape);
  const OvValue scalar = literalValue(lane, args.resolvedLiteral());
  if (broadcastIsIdentity(scalar, targetDims)) return tokenValue(scalar);
  const ov::element::Type& element = scalar.get_element_type();
  const bool asWords = crossesLoopAsWords(element);
  const OvValue moved = asWords ? loopPortWords(scalar) : scalar;
  OvValue targetShape;
  if (!lane.hasLiveShapeReference || !shapeMayBeStale(lane.liveShapeReference)) {
    std::vector<LongType> dims(targetDims.begin(), targetDims.end());
    if (asWords) dims.push_back(2);
    targetShape = i32VectorConstant(dims);
  } else {
    // FILL has no operand of its own to read a live extent back from, unlike
    // BROADCAST (tokenBroadcast) or a MAP body's other tensor tokens. When the
    // body carries a genuinely dynamic input (lane.liveShapeReference, set in
    // emitOpenVinoDispatch), FILL's own literal args.shape snapshot can
    // be stale on that same axis for exactly the reason tokenBroadcast's
    // comment below explains, so it borrows the body's reference operand
    // instead: every input in a MAP body is aligned to the same output index
    // space (planKernelExprMap), so that reference's live axis is the output's
    // live axis too.
    targetShape = liveAwareShapeTensor(lane.liveShapeReference, targetDims, lane.collapsedAxes);
    if (asWords) {
      const OvValue wordAxis = i32VectorConstant(std::vector<int32_t>{2});
      targetShape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{targetShape, wordAxis}, 0)->output(0);
    }
  }
  const auto broadcastNode =
      std::make_shared<ov::op::v3::Broadcast>(moved, targetShape, ov::op::BroadcastType::NUMPY);
  if (broadcastNode->get_output_partial_shape(0).is_static() &&
      ov::shape_size(broadcastNode->get_output_shape(0)) > 256) {
    ov::pass::disable_constant_folding(broadcastNode);
  }
  const OvValue broadcast = broadcastNode->output(0);
  return tokenValue(asWords ? loopPortValue(broadcast, element) : broadcast);
}

// The structural primitives the template expands READ / OFFSET / BELOW from
// (KernelTemplates.h expandRead, Emitter::offset / Emitter::below). A whole
// read the template knows is the input itself never reaches PREFIX, and a
// read of every element is a flatten (bound < 0): no Slice and no live-shape
// read, so a dynamic stream axis stays live. A strict prefix slices to the
// literal `bound` (kept's own product, never a live size).
std::vector<OpenVinoExprLane::Value> tokenPermute(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const OvValue value =
      args.operands.empty() ? lane.streams.at(static_cast<size_t>(args.stream)) : operand(&args.operands[0]);
  std::vector<int64_t> order(args.axes.begin(), args.axes.end());
  if (order.empty() && args.order == 'f') {
    const auto liveRank = value.get_partial_shape().rank();
    if (!liveRank.is_static()) THROW_EXCEPTION("OpenVinoKernelExprLane: PERMUTE needs a static rank");
    const size_t rank = static_cast<size_t>(liveRank.get_length());
    if (rank > 1)
      for (size_t i = 0; i < rank; ++i) order.push_back(static_cast<int64_t>(rank - 1 - i));
  }
  if (order.empty()) return tokenValue(value);
  return tokenValue(transposeTo(value, order));
}

std::vector<OpenVinoExprLane::Value> tokenPrefix(OpenVinoExprLane&, const OvTokenArgs& args) {
  OvValue flat = reshapeTo(operand(&args.operands[0]), {-1});
  if (args.bound < 0) return tokenValue(flat);
  const OvValue start = i32VectorConstant(std::vector<int32_t>{0});
  const OvValue stop = i32VectorConstant(std::vector<LongType>{args.bound});
  const OvValue step = i32VectorConstant(std::vector<int32_t>{1});
  return tokenValue(std::make_shared<ov::op::v8::Slice>(flat, start, stop, step)->output(0));
}

// IOTA: the positions along one axis, in the compute type. The constant is
// presented through a Reshape kept out of constant folding, so the expanded
// OFFSET's scaled sums over it never fold into one whole-space constant.
std::vector<OpenVinoExprLane::Value> tokenIota(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const size_t axis = static_cast<size_t>(args.axes.at(0));
  const bool chunkAxis0 = lane.chunkAxis0Rows > 0 && lane.chunkAxis0Iter.get_node_shared_ptr() && axis == 0 &&
                          args.shape.size() == lane.chunkFullShape.size() && args.shape[0] == lane.chunkFullShape[0];
  std::vector<LongType> targetShape = args.shape;
  if (chunkAxis0) targetShape[0] = lane.chunkAxis0Rows;
  const LongType extent = targetShape.at(axis);
  OvValue line;
  // ov::op::v4::Range only saturates above INT32_MAX; for large static extents
  // (e.g. 1.77M-element reshape/RoPE spaces), emitting v4::Range with constant
  // folding disabled is bit-exact and avoids embedding multi-megabyte Constant
  // tables inside ov::Model / cached blobs.
  if (extent > 256 && extent <= static_cast<LongType>(std::numeric_limits<int32_t>::max()) &&
      (lane.compute == ov::element::i32 || lane.compute == ov::element::i64 || lane.compute == ov::element::f32)) {
    const auto range = std::make_shared<ov::op::v4::Range>(
        i32Constant(0), i32Constant(static_cast<int32_t>(extent)), i32Constant(1), ov::element::i32);
    ov::pass::disable_constant_folding(range);
    line = lane.compute == ov::element::i32 ? range->output(0) : convertTo(range->output(0), lane.compute);
    if (lane.compute != ov::element::i32) ov::pass::disable_constant_folding(line.get_node_shared_ptr());
  } else {
    std::vector<int64_t> positions(static_cast<size_t>(extent));
    for (LongType c = 0; c < extent; ++c) positions[static_cast<size_t>(c)] = c;
    line = ov::op::v0::Constant::create(lane.compute, ov::Shape{static_cast<size_t>(extent)}, positions)->output(0);
  }
  if (chunkAxis0) {
    const OvValue iterCast =
        (lane.compute == lane.chunkAxis0Iter.get_element_type())
            ? lane.chunkAxis0Iter
            : std::make_shared<ov::op::v0::Convert>(lane.chunkAxis0Iter, lane.compute)->output(0);
    const OvValue strideVal =
        ov::op::v0::Constant::create(lane.compute, ov::Shape{}, std::vector<int64_t>{lane.chunkAxis0Rows})->output(0);
    const OvValue base = std::make_shared<ov::op::v1::Multiply>(iterCast, strideVal)->output(0);
    line = std::make_shared<ov::op::v1::Add>(line, base)->output(0);
  }
  const auto placed = std::make_shared<ov::op::v1::Reshape>(line, i32VectorConstant(targetShape), false);
  ov::pass::disable_constant_folding(placed);
  return tokenValue(placed->output(0));
}

// PAD: operands[0] extended along its last axis with the resolved constant up to the last extent of `args.shape`
// (ov::op::v12::Pad, constant mode, high side only: the operand's positions keep their place). The dispatcher asks
// for it only to present a reduced axis at the width an EXPANDed REDUCE folds, and this lane EMITs REDUCE (the
// opset's own Reduce / CumSum primitives), so the statement is the token's translation onto the opset's Pad and no
// row of this lane reaches it.
std::vector<OpenVinoExprLane::Value> tokenPad(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const OvValue& value = operand(&args.operands[0]);
  const ov::PartialShape& shape = value.get_partial_shape();
  if (shape.rank().is_dynamic() || shape.rank().get_length() < 1 ||
      args.shape.size() != static_cast<size_t>(shape.rank().get_length()))
    THROW_EXCEPTION("OpenVinoKernelExprLane: PAD presented a shape of another rank than its operand");
  const size_t rank = static_cast<size_t>(shape.rank().get_length());
  const ov::Dimension held = shape[rank - 1];
  if (held.is_dynamic())
    THROW_EXCEPTION("OpenVinoKernelExprLane: PAD of an operand whose last axis is not static has no fixed width to pad to");
  const LongType heldExtent = static_cast<LongType>(held.get_length());
  const LongType extent = args.shape.back();
  if (extent < heldExtent) THROW_EXCEPTION("OpenVinoKernelExprLane: PAD presented a width narrower than its operand");
  if (extent == heldExtent) return tokenValue(value);
  std::vector<int64_t> after(rank, 0);
  after[rank - 1] = static_cast<int64_t>(extent - heldExtent);
  const OvValue padsBegin = i32VectorConstant(std::vector<int32_t>(rank, 0));
  const OvValue padsEnd = i32VectorConstant(after);
  return tokenValue(std::make_shared<ov::op::v12::Pad>(value, padsBegin, padsEnd,
                                                       literalValue(lane, args.resolvedLiteral()),
                                                       ov::op::PadMode::CONSTANT)
                        ->output(0));
}

std::vector<OpenVinoExprLane::Value> tokenReshape(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  return tokenValue(reshapeTo(operand(&args.operands[0]), lane.effectiveChunkShape(args.shape)));
}

std::vector<OpenVinoExprLane::Value> tokenHalves(OpenVinoExprLane&, const OvTokenArgs& args) {
  const auto split = std::make_shared<ov::op::v1::Split>(
      operand(&args.operands[0]), i32Constant(static_cast<int32_t>(args.axes[0])), 2);
  return {split->output(0), split->output(1)};
}

std::vector<OpenVinoExprLane::Value> tokenSelect(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  return tokenValue(
      laneSelect(operand(&args.operands[0]), operand(&args.operands[1]), operand(&args.operands[2])));
}

// An 8-byte value crosses a Loop boundary as its two i32 words. The CPU plugin runs ov::op::v5::Loop as its
// TensorIterator node, and every port of it -- an invariant input, a merged input, a back edge, an iterated output --
// is a oneDNN reorder between oneDNN memories (nodes/tensoriterator.cpp: PortIteratorHelper :128-150,
// BackEdgePortHelper :175-180, prepareInputPorts / prepareOutputPorts / prepareBackEdges :734-778, built at compile
// time by prepareParamsImpl :627-645). Memory::getPrimitive builds that memory through convertToDnnlMemoryDesc
// (cpu_memory.cpp:222), and oneDNN spells no f64, i64 or u64 element (DnnlExtensionUtils::ElementTypeToDataType,
// dnnl_extension_utils.cpp:71-114), so compile_model throws "CPU plugin does not support i64 for use with oneDNN".
// Measured on dynamic_rnn, gru, lstmLayer and static_rnn at INT64 and UINT64: their recurrence bodies load x
// (DenseRecurrenceTemplates.h) from an invariant input held at its 8-byte storage. The words are the element's own
// bytes (StorageWordsOp), so the crossing is a move; a DOUBLE crosses as the words of its i64 bits. An If is not
// affected: its ports copy through cpu_convert (nodes/if.cpp:49-58), which moves every element type.
bool crossesLoopAsWords(const ov::element::Type& type) {
  return type == ov::element::i64 || type == ov::element::u64 || type == ov::element::f64;
}

// The i32 words [..., 2] of the 8-byte `value` (crossesLoopAsWords).
OvValue loopPortWords(const OvValue& value) { return storage64WordsOf(value); }

// The 8-byte value of element `type` whose i32 words are `words` (loopPortWords' inverse).
OvValue loopPortValue(const OvValue& words, const ov::element::Type& type) {
  return storage64FromWords(words, type);
}

std::vector<OpenVinoExprLane::Value> tokenBroadcast(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const std::vector<LongType> targetDims = lane.effectiveChunkShape(args.shape);
  const OvValue& value = operand(&args.operands[0]);
  // A value that already has the target shape is the result: every axis
  // static and equal, or OpenVINO-dynamic, which the Broadcast below would
  // read back from the value's own ShapeOf (liveAwareShapeTensor). A
  // Broadcast to the value's own shape is not always removed by the plugin,
  // and its Broadcast node asks oneDNN for the data port's element type
  // (intel_cpu nodes/common/tile_broadcast_utils.cpp), which has none for
  // 8-byte storage (f64, i64, u64). Measured on concat of one element: at
  // FLOAT32 and INT32 the runtime model is Parameter -> Broadcast -> Result
  // (no Gather is left over a one-element axis, the Broadcast is); at INT64
  // compile_model throws "CPU plugin does not support i64 for use with
  // oneDNN". Three elements keep the Gather and no Broadcast node, at every
  // type. A [1] concatenated with an empty [0] is a one-element output whose
  // FILL positions read the live extent, so its Gather result is
  // OpenVINO-dynamic and a static-shape test alone would keep the Broadcast.
  if (broadcastIsIdentity(value, targetDims)) return tokenValue(value);
  for (LongType d : targetDims) {
    if (d == 0) {
      const ov::Shape emptyShape(targetDims.begin(), targetDims.end());
      return tokenValue(
          ov::op::v0::Constant::create(value.get_element_type(), emptyShape, std::vector<int64_t>{})->output(0));
    }
  }
  // A broadcast that does change the shape meets the same refusal at an
  // 8-byte integer: the census reports compile_model's "CPU plugin does not
  // support i64 | u64 for use with oneDNN" on assign's BROADCAST row, scalar
  // CopyPws and matrix_diag at INT64 and UINT64. Such a value broadcasts as
  // its two i32 words instead (StorageWordsOp, the words a Loop port moves:
  // loopPortWords / loopPortValue above), so the Broadcast node runs at i32
  // and the result is the same eight bytes per element. The words sit on a
  // trailing axis of extent 2 that the target shape also ends in; NUMPY
  // broadcasting aligns from the right, so every value axis keeps its place.
  const ov::element::Type& element = value.get_element_type();
  const bool asWords = crossesLoopAsWords(element);
  const OvValue moved = asWords ? loopPortWords(value) : value;
  OvValue targetShape;
  if (!shapeMayBeStale(value)) {
    std::vector<LongType> dims(targetDims.begin(), targetDims.end());
    if (asWords) dims.push_back(2);
    targetShape = i32VectorConstant(dims);
  } else {
    // `args.shape` is a build-time snapshot of extents (e.g. the MAP
    // template's outputShape, KernelTemplates.h emitContract); a later
    // replay with a different KV length, etc. makes any axis `value` itself
    // still carries dynamically stale. That axis is live, not stale: the
    // same expression graph that produced `value` already resolved it from
    // the real (dynamic) operand through ov::op::v0::MatMul/elementwise
    // auto-broadcast, so read it back from `value`'s own ShapeOf instead of
    // the snapshot (liveAwareShapeTensor). Every statically known axis still
    // broadcasts from the literal snapshot, unchanged.
    targetShape = liveAwareShapeTensor(value, targetDims);
    if (asWords) {
      const OvValue wordAxis = i32VectorConstant(std::vector<int32_t>{2});
      targetShape = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{targetShape, wordAxis}, 0)->output(0);
    }
  }
  const OvValue broadcast =
      std::make_shared<ov::op::v3::Broadcast>(moved, targetShape, ov::op::BroadcastType::NUMPY)->output(0);
  return tokenValue(asWords ? loopPortValue(broadcast, element) : broadcast);
}

// Close a tensor region over its actual graph operands. No upstream node is
// mutated: clones carry the original runtime attributes (in particular the
// serializable contraction/rounding markers). Boundary values become explicit
// Loop/If inputs rather than free Parameters in a nested model.
struct OpenVinoRegion {
  ov::ParameterVector parameters;
  std::vector<std::pair<std::shared_ptr<ov::op::v0::Parameter>, OvValue>> captures;
  std::unordered_set<const ov::Node*> locals;
  std::map<OvValue, OvValue> boundaries;
  std::unordered_map<const ov::Node*, std::shared_ptr<ov::Node>> clones;
  // The lane whose Loop ordinals (OpenVinoExprLane::loopOrdinals) a capture may be.
  const OpenVinoExprLane* owner = nullptr;
  // A Loop body's region (tokenLoop): an 8-byte capture crosses as its words (crossesLoopAsWords), except a Loop
  // ordinal (close).
  bool loopPorts = false;

  explicit OpenVinoRegion(const OpenVinoExprLane& lane, const std::vector<OvValue>& initial, bool loopBody = false)
      : owner(&lane), loopPorts(loopBody) {
    for (const auto* values : {&lane.streams, &lane.inputs, &lane.kernelInputs, &initial})
      for (const auto& value : *values)
        if (value.get_node_shared_ptr()) boundaries.emplace(value, OvValue{});
    if (lane.hasLiveShapeReference) boundaries.emplace(lane.liveShapeReference, OvValue{});
  }
  std::shared_ptr<ov::op::v0::Parameter> parameter(const OvValue& value) {
    auto p = std::make_shared<ov::op::v0::Parameter>(value.get_element_type(), value.get_partial_shape());
    parameters.push_back(p);
    locals.insert(p.get());
    return p;
  }
  // `value`, built inside the body over one of its Parameters through single-input nodes, as a local: close()
  // returns it uncloned.
  OvValue local(const OvValue& value) {
    for (OvValue at = value; !ov::is_type<ov::op::v0::Parameter>(at.get_node_shared_ptr());
         at = at.get_node_shared_ptr()->input_value(0))
      locals.insert(at.get_node());
    return value;
  }
  OvValue close(const OvValue& value) {
    const auto node = value.get_node_shared_ptr();
    if (locals.count(node.get()) != 0 || ov::is_type<ov::op::v0::Constant>(node)) return value;
    auto boundary = boundaries.find(value);
    if (boundary != boundaries.end() || ov::is_type<ov::op::v0::Parameter>(node)) {
      if (boundary == boundaries.end()) boundary = boundaries.emplace(value, OvValue{}).first;
      if (!boundary->second.get_node_shared_ptr()) {
        // An enclosing Loop's ordinal is index arithmetic, not 8-byte storage: StorageWordsOp would hold the
        // ordinal Parameter itself (holdStorageOperand), the precision pass would then skip it
        // (fuse_type_to_parameter's storage_is_exact guard) while narrowing every index constant the enclosing
        // body combines it with, and compile_model refuses the join -- measured on dynamic_rnn, gru, lstmLayer,
        // static_rnn ("Multiply (Parameter:i64[], Constant:i32[])", DenseRecurrenceTemplates.h's backward
        // scale(t, -1)) and sru ("Add (Parameter:i64[], Constant:i32[2,4])"), whose x-side Loop reads the time
        // step. Captured plainly, the pass narrows it to i32 on both sides of the inner Loop's port.
        if (loopPorts && crossesLoopAsWords(value.get_element_type()) && !owner->isLoopOrdinal(node.get())) {
          const OvValue words = loopPortWords(value);
          auto p = parameter(words);
          boundary->second = local(loopPortValue(p->output(0), value.get_element_type()));
          captures.emplace_back(p, words);
        } else {
          auto p = parameter(value);
          boundary->second = p->output(0);
          captures.emplace_back(p, value);
        }
      }
      return boundary->second;
    }
    auto found = clones.find(node.get());
    if (found == clones.end()) {
      ov::OutputVector inputs;
      const bool unheldIndexI64 =
          node->get_output_element_type(0) == ov::element::i64 &&
          node->get_rt_info().count(ov::StorageExact::get_type_info_static()) == 0 &&
          (ov::is_type<ov::op::v1::Add>(node) || ov::is_type<ov::op::v1::Multiply>(node) ||
           ov::is_type<ov::op::v1::Subtract>(node));
      for (const auto& input : node->input_values()) {
        OvValue closed = close(input);
        if (unheldIndexI64 && needsIndexDomainJoin(closed)) closed = indexDomainCoordinate(closed);
        inputs.push_back(closed);
      }
      auto clone = node->clone_with_new_inputs(inputs);
      cloneRuntimeInfo(node, clone);
      found = clones.emplace(node.get(), std::move(clone)).first;
    }
    return found->second->output(value.get_index());
  }
};

std::vector<OpenVinoExprLane::Value> tokenLoop(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  if (!args.body || (args.rounds.empty() && args.bound < 0))
    THROW_EXCEPTION("OpenVINO LOOP requires a finite nonnegative trip count and body");
  if (args.rounds.empty() && args.bound == 0) return args.operands;
  // The trip count: the constant `bound`, or (ADR-0194) the run-time count's one element as an i64 scalar.
  OvValue count;
  if (args.rounds.empty()) {
    count = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {args.bound})->output(0);
  } else {
    const OvValue rounds = args.rounds.front();
    if (!rounds.get_element_type().is_integral_number() || rounds.get_element_type() == ov::element::boolean)
      THROW_EXCEPTION("OpenVINO LOOP: a run-time trip count must be integral");
    const OvValue wide = rounds.get_element_type() == ov::element::i64
                             ? rounds
                             : std::make_shared<ov::op::v0::Convert>(rounds, ov::element::i64)->output(0);
    const auto scalar = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{0}, std::vector<int64_t>{});
    count = std::make_shared<ov::op::v1::Reshape>(wide, scalar, false)->output(0);
  }
  OpenVinoRegion region(lane, args.operands, /*loopBody=*/true);
  const auto iteration = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{});
  region.parameters.push_back(iteration);
  region.locals.insert(iteration.get());
  // Registered before the body is built, so a Loop the body nests captures it as an ordinal (OpenVinoRegion::close).
  lane.loopOrdinals.push_back(iteration);
  // A truth value is carried as u8 {0, 1} (heldTruth): its Parameter and Result are u8, the body
  // reads NotEqual(Parameter, 0) where the carried value is the truth itself, and the loop's
  // outputs are released back to truth values once the loop has inferred its types. An 8-byte
  // value is carried as its i32 words (crossesLoopAsWords): its Parameter and Result hold the
  // words, the body reads the value they join to, and the loop's outputs are joined back.
  ov::ParameterVector carried;
  std::vector<OvValue> initialHeld;
  std::vector<OvValue> values;
  std::vector<bool> truthCarried;
  std::vector<bool> wordsCarried;
  for (const auto& initial : args.operands) {
    const bool words = crossesLoopAsWords(initial.get_element_type());
    const OvValue held = words ? loopPortWords(initial) : heldTruth(initial);
    const bool truth = !words && held.get_element_type() != initial.get_element_type();
    truthCarried.push_back(truth);
    wordsCarried.push_back(words);
    initialHeld.push_back(held);
    carried.push_back(region.parameter(held));
    if (truth) {
      const OvValue released = releasedTruth(carried.back()->output(0));
      region.locals.insert(released.get_node());
      values.push_back(released);
    } else if (words) {
      values.push_back(region.local(loopPortValue(carried.back()->output(0), initial.get_element_type())));
    } else {
      values.push_back(carried.back()->output(0));
    }
  }
  const auto next = args.body(values, iteration->output(0));
  if (next.size() != carried.size()) THROW_EXCEPTION("OpenVINO LOOP body changed carried arity");
  ov::OutputVector outputs;
  for (size_t i = 0; i < next.size(); ++i) {
    if (next[i].get_element_type() != args.operands[i].get_element_type() ||
        !next[i].get_partial_shape().compatible(args.operands[i].get_partial_shape()))
      THROW_EXCEPTION("OpenVINO LOOP body changed carried type or shape");
    const OvValue closed = region.close(next[i]);
    outputs.push_back(wordsCarried[i] ? loopPortWords(closed) : heldTruth(closed));
  }
  // A carried value is one value on both sides of the Loop: Loop's own
  // validate_and_infer_types gives each merged body Parameter the element type
  // of the value the Loop starts it from (loop.cpp), so a hold on the
  // Parameter alone is undone once the pass re-types an unheld initial value
  // and the Loop revalidates. A body that holds a carried Parameter (the
  // carried output buffer tensorizedScatterUnique writes) holds its initial
  // value too, through every placement it is presented in.
  for (size_t i = 0; i < carried.size(); ++i)
    if (ov::storage_is_exact(carried[i])) holdStorageOperand(initialHeld[i]);
  const auto condition = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
  outputs.push_back(condition->output(0));
  auto body = std::make_shared<ov::Model>(outputs, region.parameters);
  auto loop = std::make_shared<ov::op::v5::Loop>(count, condition->output(0));
  loop->set_function(body);
  loop->set_special_body_ports({0, static_cast<int64_t>(next.size())});
  for (size_t i = 0; i < carried.size(); ++i)
    loop->set_merged_input(carried[i], initialHeld[i], outputs[i]);
  for (const auto& capture : region.captures) loop->set_invariant_input(capture.first, capture.second);
  ov::OutputVector iterated;
  for (size_t i = 0; i < next.size(); ++i) iterated.push_back(loop->get_iter_value(outputs[i], -1));
  loop->validate_and_infer_types();
  std::vector<OvValue> result;
  for (size_t i = 0; i < next.size(); ++i) {
    if (truthCarried[i]) result.push_back(releasedTruth(iterated[i]));
    else if (wordsCarried[i]) result.push_back(loopPortValue(iterated[i], args.operands[i].get_element_type()));
    else result.push_back(iterated[i]);
  }
  return result;
}

// TensorizedCarriedRegion::loop: `rounds` rounds of `body` over the carried tuple, the body's second
// argument the round's ordinal as an i64 scalar. It is the LOOP token's own ov::op::v5::Loop (tokenLoop:
// the carried values are the Loop's merged ports, every outer value the body reads an invariant input,
// a truth value crosses as u8 {0, 1}), not a second construction of it.
OpenVinoExprLane::Values OpenVinoExprLane::tensorizedLoop(LongType rounds, Values carried, const LoopBody& body) {
  OvTokenArgs args;
  args.op = kernelspec::TensorOp::LOOP;
  args.bound = rounds;
  args.operands = std::move(carried);
  args.body = body;
  return tokenLoop(*this, args);
}

std::vector<OpenVinoExprLane::Value> tokenWhen(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  if (args.operands.empty() || !args.body || args.operands[0].get_element_type() != ov::element::boolean)
    THROW_EXCEPTION("OpenVINO WHEN requires a boolean condition and body");
  const auto& condition = args.operands[0];
  if (condition.get_partial_shape().is_static() && ov::shape_size(condition.get_shape()) != 1)
    THROW_EXCEPTION("OpenVINO WHEN requires one uniform condition");
  std::vector<OvValue> initial(args.operands.begin() + 1, args.operands.end());
  OpenVinoRegion region(lane, initial);
  // A truth value crosses both bodies as u8 {0, 1} (heldTruth), as tokenLoop's carried values do:
  // each body reads NotEqual(Parameter, 0) where the carried value is the truth itself, and the
  // branch's outputs are released back to truth values once it has inferred its types.
  std::vector<OvValue> values;
  std::vector<OvValue> initialHeld;
  std::vector<bool> truthCarried;
  ov::ParameterVector carried;
  for (const auto& value : initial) {
    const OvValue held = heldTruth(value);
    const bool truth = held.get_element_type() != value.get_element_type();
    truthCarried.push_back(truth);
    initialHeld.push_back(held);
    carried.push_back(region.parameter(held));
    if (truth) {
      const OvValue released = releasedTruth(carried.back()->output(0));
      region.locals.insert(released.get_node());
      values.push_back(released);
    } else {
      values.push_back(carried.back()->output(0));
    }
  }
  const auto next = args.body(values, condition);
  if (next.size() != initial.size()) THROW_EXCEPTION("OpenVINO WHEN body changed carried arity");
  ov::OutputVector thenOutputs;
  for (size_t i = 0; i < next.size(); ++i) {
    if (next[i].get_element_type() != initial[i].get_element_type() ||
        !next[i].get_partial_shape().compatible(initial[i].get_partial_shape()))
      THROW_EXCEPTION("OpenVINO WHEN body changed carried type or shape");
    thenOutputs.push_back(heldTruth(region.close(next[i])));
  }
  auto thenBody = std::make_shared<ov::Model>(thenOutputs, region.parameters);
  ov::ParameterVector otherwise;
  ov::OutputVector elseOutputs;
  for (const auto& value : initialHeld) {
    auto p = std::make_shared<ov::op::v0::Parameter>(value.get_element_type(), value.get_partial_shape());
    otherwise.push_back(p);
    elseOutputs.push_back(p->output(0));
  }
  auto elseBody = std::make_shared<ov::Model>(elseOutputs, otherwise);
  auto branch = std::make_shared<ov::op::v8::If>(reshapeTo(condition, {}));
  branch->set_then_body(thenBody);
  branch->set_else_body(elseBody);
  for (size_t i = 0; i < initial.size(); ++i) branch->set_input(initialHeld[i], carried[i], otherwise[i]);
  for (const auto& capture : region.captures) branch->set_input(capture.second, capture.first, nullptr);
  ov::OutputVector branched;
  for (size_t i = 0; i < initial.size(); ++i)
    branched.push_back(branch->set_output(thenBody->get_results()[i], elseBody->get_results()[i]));
  branch->validate_and_infer_types();
  std::vector<OvValue> result;
  for (size_t i = 0; i < initial.size(); ++i) result.push_back(truthCarried[i] ? releasedTruth(branched[i]) : branched[i]);
  return result;
}

// TAKE: the stream's elements in C order at each position, in its storage.
// The positions are in range (the address graph clamps them), so Gather's
// negative-index wrap is never reached.
std::vector<OpenVinoExprLane::Value> tokenTake(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const OvValue& input = lane.streams.at(static_cast<size_t>(args.stream));
  // OpenVINO's CPU plugin Gather binds GATHER_INDICES to i32 (intel_cpu nodes/gather.cpp),
  // so enforce the index-domain bound on the actually gathered source stream here (checked in
  // both probeEmission and buildIsland) rather than rejecting unrelated >INT32_MAX outputs.
  if (input.get_partial_shape().is_static()) {
    const ov::Shape inputShape = input.get_shape();
    LongType elements = 1;
    for (size_t d : inputShape) {
      if (d == 0) {
        elements = 0;
        break;
      }
      if (elements > kOpenVinoIndexDomainLimit / static_cast<LongType>(d))
        THROW_EXCEPTION(openVinoIndexDomainReason("more than " + std::to_string(kOpenVinoIndexDomainLimit)).c_str());
      elements *= static_cast<LongType>(d);
    }
    requireOpenVinoIndexDomain(elements);
  }
  // A TAKE of storage bits (Emitter::takeBits, TensorTokenArgs::bitsOf): the stream is reinterpreted at the integer
  // type of its width (StorageBitcastOp) before the Gather, held StorageExact as tensorizedGather holds its DOUBLE
  // detour, so the gathered elements are the bits and no value conversion touches them.
  OvValue source = input;
  if (args.bitsOf != DataType::UNKNOWN) {
    ov::element::Type bitsType;
    if (!kernelspec::openVinoStorageElements().find(args.bitsOf, bitsType))
      THROW_EXCEPTION("OpenVinoKernelExprLane: a TAKE of storage bits names an integer type with no OpenVINO element");
    source = std::make_shared<StorageBitcastOp>(input, bitsType)->output(0);
    markStorageExactIfNarrow(source);
  }
  const OvValue& rawIndices = operand(&args.operands[0]);
  const OvValue indices =
      rawIndices.get_element_type() == ov::element::i32 ? rawIndices : convertTo(rawIndices, ov::element::i32);
  return tokenValue(std::make_shared<ov::op::v8::Gather>(reshapeTo(source, {-1}), indices, i32Constant(0))->output(0));
}

// OpenVINO's integer SUM, its operand prepared for the primitive that adds integers exactly. The CPU
// plugin's Reduce converts every operand to f32 (foldsThrough), so its integer fold rounds once a partial
// passes 2^24; its CumSum (nodes/cum_sum.cpp, CumSum::cumSum<reverse, exclusive, dataType>) adds i8 / u8 /
// i16 / i32 / i64 / u64 in the element's own C++ type. An integer of 8, 16 or 32 bits reaches here on the
// i32 carrier (an 8/16-bit value sign- or zero-extended, a 32-bit one as its bit pattern), and native folds
// it in AggregateType's INT32 / UINT32: the same two's-complement addition on both sides, whose signed
// overflow is formally undefined in C++ in both and wraps on every target this lane runs on. That addition
// is associative and commutative, so folding the reduced axes one at a time is native's sum bit for bit.
// Per axis, the reverse inclusive CumSum leaves the axis's whole sum at position 0, which a Slice keeps
// (the axis stays, size 1: reduceKept's contract). An axis not known to be non-empty first gets SUM's
// identity, one zero, in front, so position 0 exists (CumSum reads position extent - 1). No element is
// converted.
OvValue exactIntegerSum(const OvValue& mapped, const std::vector<int>& axes) {
  const ov::element::Type type = mapped.get_element_type();
  if (type != ov::element::i8 && type != ov::element::u8 && type != ov::element::i16 && type != ov::element::i32 &&
      type != ov::element::i64 && type != ov::element::u64)
    THROW_EXCEPTION("OpenVinoKernelExprLane: an integer SUM reached the lowering in a type CumSum does not add");
  if (mapped.get_partial_shape().rank().is_dynamic())
    THROW_EXCEPTION("OpenVinoKernelExprLane: an integer SUM over a value of unknown rank");
  const auto rank = static_cast<size_t>(mapped.get_partial_shape().rank().get_length());
  const OvValue first = i32VectorConstant(std::vector<int32_t>{0});
  const OvValue one = i32VectorConstant(std::vector<int32_t>{1});
  OvValue folded = mapped;
  for (int axis : axes) {
    if (axis < 0 || static_cast<size_t>(axis) >= rank)
      THROW_EXCEPTION("OpenVinoKernelExprLane: an integer SUM over an axis outside its operand's rank");
    const size_t at = static_cast<size_t>(axis);
    const ov::Dimension extent = folded.get_partial_shape()[at];
    if (extent.is_dynamic() || extent.get_length() == 0) {
      std::vector<int32_t> before(rank, 0);
      before[at] = 1;
      const OvValue padsBegin = i32VectorConstant(before);
      const OvValue padsEnd = i32VectorConstant(std::vector<int32_t>(rank, 0));
      folded = std::make_shared<ov::op::v12::Pad>(folded, padsBegin, padsEnd, scalarConstant<int64_t>(type, 0),
                                                  ov::op::PadMode::CONSTANT)
                   ->output(0);
    }
    const OvValue sums =
        std::make_shared<ov::op::v0::CumSum>(folded, i32Constant(axis), /*exclusive=*/false, /*reverse=*/true)
            ->output(0);
    const OvValue sliceAxis = i32VectorConstant(std::vector<int32_t>{axis});
    folded = std::make_shared<ov::op::v8::Slice>(sums, first, one, one, sliceAxis)->output(0);
  }
  return folded;
}

// `value` with its reduced `axes` moved last (in order) and merged into one trailing axis, plus the keepdims
// shape the merged result goes back to. The merged axis's C order is the C order of the reduced axes: the
// order native's TAD walk (a partial axis) and its linear index (the whole array) visit them in. Shared by
// the index monoids and the native-order floating SUM.
//
// The flatten-merge (Transpose -> Reshape) and the reshape back are rank-changing, so reshapeTo's
// literal-target path cannot serve them. The axes are position lists, always known at build time
// (ADR-0141 M4 fixes this lane's axis count per op; OpenVinoGraphBackend.cpp's buildIsland marks individual
// axes dynamic, never the rank), but a kept or reduced axis's extent may itself be OV-dynamic. So both
// targets are graph tensors computed from the value's own live ShapeOf through Gather/ReduceProd/Concat: a
// static and a dynamic input take the same path, and no staticShapeOf call is reachable here.
struct ReducedLast {
  OvValue merged;      // [kept..., product of the reduced extents]
  OvValue backTarget;  // i64 [rank]: every reduced axis 1, every kept axis its live extent
  int64_t axis = 0;    // the merged axis: the kept-axis count
};
ReducedLast reducedLast(const OvValue& value, const std::vector<int>& axes, const char* who) {
  const auto rankDim = value.get_partial_shape().rank();
  if (!rankDim.is_static()) {
    const std::string message = std::string("OpenVinoKernelExprLane: ") + who + " needs a static rank";
    THROW_EXCEPTION(message.c_str());
  }
  const size_t rank = static_cast<size_t>(rankDim.get_length());
  std::vector<char> isReduced(rank, 0);
  for (int axis : axes) isReduced[static_cast<size_t>(axis)] = 1;
  std::vector<int64_t> order;
  std::vector<int64_t> keptAxes;
  for (size_t d = 0; d < rank; ++d) {
    if (isReduced[d]) continue;
    order.push_back(static_cast<int64_t>(d));
    keptAxes.push_back(static_cast<int64_t>(d));
  }
  std::vector<int64_t> reducedAxes(axes.begin(), axes.end());
  for (int64_t axis : reducedAxes) order.push_back(axis);

  const OvValue liveShape = std::make_shared<ov::op::v3::ShapeOf>(value, ov::element::i32)->output(0);
  const OvValue axis0 = i32Constant(0);
  const OvValue keptAxesConst = i32VectorConstant(keptAxes);
  const OvValue reducedAxesConst = i32VectorConstant(reducedAxes);
  const OvValue keptExtents = std::make_shared<ov::op::v8::Gather>(liveShape, keptAxesConst, axis0)->output(0);
  const OvValue reducedExtents = std::make_shared<ov::op::v8::Gather>(liveShape, reducedAxesConst, axis0)->output(0);
  const OvValue reduceAxis0 = i32VectorConstant(std::vector<int32_t>{0});
  const OvValue mergedCount = std::make_shared<ov::op::v1::ReduceProd>(reducedExtents, reduceAxis0, true)->output(0);
  const OvValue flatTarget =
      std::make_shared<ov::op::v0::Concat>(ov::OutputVector{keptExtents, mergedCount}, 0)->output(0);

  bool identityOrder = order.size() == rank;
  for (size_t d = 0; identityOrder && d < rank; ++d) {
    if (order[d] != static_cast<int64_t>(d)) identityOrder = false;
  }
  const OvValue transposed =
      identityOrder ? value : std::make_shared<ov::op::v1::Transpose>(value, i32VectorConstant(order))->output(0);

  ReducedLast result;
  result.merged = (identityOrder && axes.size() == 1)
                      ? transposed
                      : std::make_shared<ov::op::v1::Reshape>(transposed, flatTarget, false)->output(0);
  result.axis = static_cast<int64_t>(keptAxes.size());
  // The reshape-back target restores the value's own rank with every reduced axis collapsed to 1 (the
  // keepdims shape every reduceKept case produces), reading the same liveShape the flatten above computed
  // flatTarget from, so a dynamic kept axis comes back with its live extent instead of a build-time
  // literal: the Select-over-boolean-mask idiom liveAwareShapeTensor applies to a snapshot that may be
  // stale on a live-dynamic axis.
  std::vector<uint8_t> reducedMask(rank, 0);
  for (int axis : axes) reducedMask[static_cast<size_t>(axis)] = 1;
  const auto reducedMaskConst = ov::op::v0::Constant::create(ov::element::boolean, {rank}, reducedMask);
  const OvValue onesConst = i32VectorConstant(std::vector<int32_t>(rank, 1));
  result.backTarget =
      std::make_shared<ov::op::v1::Select>(reducedMaskConst->output(0), onesConst, liveShape)->output(0);
  return result;
}

// The forward inclusive CumSum of `value` along `axis`. The CPU plugin's CumSum (nodes/cum_sum.cpp) adds
// out[i] = in[i] + out[i - 1] in a scalar loop in the element's own type, with no fast-math reassociation:
// a sequential left fold.
OvValue cumSumForward(const OvValue& value, int64_t axis) {
  return std::make_shared<ov::op::v0::CumSum>(value, i32Constant(static_cast<int32_t>(axis)), /*exclusive=*/false,
                                              /*reverse=*/false)
      ->output(0);
}

// Positions [from, to) of `value` along `axis` (a negative bound counts from the end, as Slice's does).
OvValue sliceAlong(const OvValue& value, int64_t axis, int64_t from, int64_t to) {
  const OvValue start = i32VectorConstant(std::vector<int64_t>{from});
  const OvValue stop = i32VectorConstant(std::vector<int64_t>{to});
  const OvValue step = i32VectorConstant(std::vector<int32_t>{1});
  const OvValue at = i32VectorConstant(std::vector<int64_t>{axis});
  return std::make_shared<ov::op::v8::Slice>(value, start, stop, step, at)->output(0);
}

// The last position of `value` along `axis`, the axis kept as size 1.
OvValue lastAlong(const OvValue& value, int64_t axis) {
  return sliceAlong(value, axis, -1, std::numeric_limits<int32_t>::max());
}

// The in-order sum of `value` along `axis` from SUM's identity, ((+0 + x0) + x1) + ...: native's sequential
// accumulator (reduce_same.hpp's startingValue then update; Loops.h's per-TAD fold). That includes the
// signed zero: +0 + -0 == +0, which a fold starting at x0 would miss on an all -0.0 slice. One +0 goes in
// front, CumSum adds forward, and the last position is the sum. The axis stays, size 1.
OvValue inOrderSum(const OvValue& value, int64_t axis) {
  const auto rank = static_cast<size_t>(value.get_partial_shape().rank().get_length());
  std::vector<int32_t> before(rank, 0);
  before[static_cast<size_t>(axis)] = 1;
  const OvValue padsBegin = i32VectorConstant(before);
  const OvValue padsEnd = i32VectorConstant(std::vector<int32_t>(rank, 0));
  const OvValue padded =
      std::make_shared<ov::op::v12::Pad>(value, padsBegin, padsEnd,
                                         scalarConstant<double>(value.get_element_type(), 0.0),
                                         ov::op::PadMode::CONSTANT)
          ->output(0);
  return lastAlong(cumSumForward(padded, axis), axis);
}

// A Reshape target that keeps the leading `kept` axes (Reshape's special_zero: 0 copies the input's extent
// at that index) and then lists `trailing`.
OvValue keptThen(int64_t kept, std::initializer_list<LongType> trailing) {
  std::vector<int64_t> pattern(static_cast<size_t>(kept), 0);
  for (LongType extent : trailing) pattern.push_back(static_cast<int64_t>(extent));
  return i32VectorConstant(pattern);
}

// Depth-first exact binary halving tree over `count` (a power of two) slices in `leaves`,
// pairing i with i + count/2 at each level while bounding live vector registers to log2(count) + 1.
OvValue halvingCombine(const std::vector<OvValue>& leaves, size_t base, size_t count, size_t step) {
  if (count == 1) return leaves[base];
  const size_t half = count / 2;
  const OvValue lo = halvingCombine(leaves, base, half, step * 2);
  const OvValue hi = halvingCombine(leaves, base + step, half, step * 2);
  return std::make_shared<ov::op::v1::Add>(lo, hi)->output(0);
}

// The halving merge of the `span` (a power of two) positions of `value` along axis 0: position i of the
// lower half adds position i of the upper half, until one position remains (the shuffle-down tree).
// Merging along axis 0 makes every v1::Split zero-copy in OpenVINO's CPU plugin, and folding up to 8
// slices at a time (within Snippets' 14-GPR x86_64 port budget) fuses 3 binary-tree levels into a single
// Snippets Subgraph while preserving the exact IEEE-754 halving tree.
OvValue halvingMergeAxis0(OvValue value, int64_t span) {
  const OvValue zeroAxis = i32Constant(0);
  while (span > 1) {
    const int64_t radix = std::min<int64_t>(span, 8);
    const auto split = std::make_shared<ov::op::v1::Split>(value, zeroAxis, static_cast<size_t>(radix));
    std::vector<OvValue> leaves(static_cast<size_t>(radix));
    for (int64_t i = 0; i < radix; ++i) leaves[static_cast<size_t>(i)] = split->output(static_cast<size_t>(i));
    value = halvingCombine(leaves, 0, static_cast<size_t>(radix), 1);
    span /= radix;
  }
  return value;
}

// A floating SUM over `axes` of `mapped` in native CPU's association (NATIVE_ORDER, ADR-0180), the axes kept
// as size 1. The CPU plugin's ReduceSum folds in an order of its own, which rounds differently.
// - f16/bf16 widen to f32, the InterType native folds them in (op_macros_reduce.h AggregateType), and the
//   sum narrows back ONCE at the end, as native stores it.
// - `order` is the host order the dispatcher resolved (TensorTokenArgs::reduceOrder), over the operand
//   extents `shape` (TensorTokenArgs::reduceShape):
//   - {lanes <= 1, chunks <= 1}: one sequential accumulator per output, a partial axis or a whole array too
//     small to thread.
//   - chunks > 1 (nativeCpuReduceOrder / nativeCpuLossOrder / hostMapOrder / einsumFoldChunks over the whole
//     array, nativeNormParamOrder per kept column): chunk t is ThreadsHelper::threadRange(0, count, 1, t,
//     chunks)'s [from, to). Threads.cpp:47-54 gives per = floor(count / chunks) to chunks 0..n-2 and the
//     remainder-carrying rest to the last. Each chunk is summed from +0 in order, and the chunk totals merge
//     left to right: reduce_same's intermediate[0] += intermediate[e], layer_norm.cpp's gain = +0;
//     gain += chunk. Both agree, because a +0-started partial is never -0 under round-to-nearest.
//   - lanes > 1 (nativeCpuNormOrder for a row with a native row kernel: nativeOrderOf's row-block tree):
//     W = min(lanes, expandedPresentedExtent(count)) lane partials, partial t folding positions t, t+W, ...
//     in order from +0 (KernelTemplates.h foldStart/expandedPass). Runs of min(group, W) partials merge by
//     halving, then the runs merge by halving. Positions past the count add +0, which leaves a +0-started
//     partial unchanged.
std::shared_ptr<ov::op::v1::Split> getOrCreateRowSplit(OpenVinoExprLane* lane, const OvValue& src, int64_t axis,
                                                       LongType rows, LongType width) {
  if (lane != nullptr) {
    const OpenVinoExprLane::RowSplitKey key{src.get_node(), src.get_index(), axis, rows, width};
    const auto it = lane->rowSplitCache.find(key);
    if (it != lane->rowSplitCache.end()) return it->second;
    const OvValue reshaped =
        std::make_shared<ov::op::v1::Reshape>(src, keptThen(axis, {rows, width}), true)->output(0);
    auto split = std::make_shared<ov::op::v1::Split>(reshaped, i32Constant(static_cast<int32_t>(axis)),
                                                     static_cast<size_t>(rows));
    lane->rowSplitCache.emplace(key, split);
    return split;
  }
  const OvValue reshaped =
      std::make_shared<ov::op::v1::Reshape>(src, keptThen(axis, {rows, width}), true)->output(0);
  return std::make_shared<ov::op::v1::Split>(reshaped, i32Constant(static_cast<int32_t>(axis)),
                                             static_cast<size_t>(rows));
}

// Sinks a small exact f32 arithmetic DAG (Add/Subtract/Multiply over a single full-row source plus
// row-invariant scalars/broadcasts, e.g. x*x in rms_norm or (x-mean)^2 in layer_norm) underneath
// the row-tree v1::Split. This avoids materializing a full-tensor intermediate before Split and lets
// multi-pass norms (layer_norm mean + variance) reuse the exact same Split of x via lane->rowSplitCache,
// while evaluating identical IEEE-754 operations in identical order.
bool trySinkRowSplit(OpenVinoExprLane* lane, const OvValue& expr, int64_t axis, LongType rows, LongType width,
                     std::vector<OvValue>& sliceOutputs) {
  if (expr.get_element_type() != ov::element::f32) return false;
  const auto exprShape = expr.get_partial_shape();
  if (!exprShape.rank().is_static() || exprShape.rank().get_length() != axis + 1) return false;

  auto tryMakeRowInvariant = [&](const OvValue& v, OvValue& out) -> bool {
    OvValue base = v;
    if (const auto bcast = ov::as_type_ptr<ov::op::v3::Broadcast>(v.get_node_shared_ptr())) {
      const auto mode = bcast->get_broadcast_spec().m_type;
      if (mode == ov::op::BroadcastType::NUMPY || mode == ov::op::BroadcastType::BIDIRECTIONAL) {
        base = bcast->input_value(0);
      }
    }
    if (base.get_element_type() != ov::element::f32) return false;
    const auto pshape = base.get_partial_shape();
    if (!pshape.rank().is_static()) return false;
    const int64_t rnk = pshape.rank().get_length();
    if (rnk == 0 || (rnk == 1 && pshape[0].is_static() && pshape[0].get_length() == 1)) {
      out = base;
      return true;
    }
    if (rnk == axis + 1 && pshape[axis].is_static() && pshape[axis].get_length() == 1) {
      out = std::make_shared<ov::op::v1::Reshape>(base, keptThen(axis, {1, 1}), true)->output(0);
      return true;
    }
    return false;
  };

  auto isSinkableOp = [](const std::shared_ptr<ov::Node>& node) -> bool {
    if (!node || node->get_input_size() != 2 || node->get_output_size() != 1) return false;
    if (!ov::is_type<ov::op::v1::Add>(node) && !ov::is_type<ov::op::v1::Subtract>(node) &&
        !ov::is_type<ov::op::v1::Multiply>(node)) {
      return false;
    }
    return node->get_output_element_type(0) == ov::element::f32 &&
           node->get_input_element_type(0) == ov::element::f32 &&
           node->get_input_element_type(1) == ov::element::f32;
  };

  OvValue singleLeaf;
  int sinkableCount = 0;
  std::unordered_map<const ov::Node*, OvValue> invariantCache;

  std::function<bool(const OvValue&, int)> analyze = [&](const OvValue& v, int depth) -> bool {
    if (depth > 4) return false;
    OvValue inv;
    if (tryMakeRowInvariant(v, inv)) {
      invariantCache.emplace(v.get_node(), inv);
      return true;
    }
    const auto node = v.get_node_shared_ptr();
    if (isSinkableOp(node)) {
      ++sinkableCount;
      return analyze(node->input_value(0), depth + 1) && analyze(node->input_value(1), depth + 1);
    }
    if (v.get_element_type() != ov::element::f32 || v.get_partial_shape() != exprShape) return false;
    if (!singleLeaf.get_node_shared_ptr()) {
      singleLeaf = v;
      return true;
    }
    return singleLeaf.get_node() == v.get_node() && singleLeaf.get_index() == v.get_index();
  };

  if (!analyze(expr, 0) || sinkableCount == 0 || !singleLeaf.get_node_shared_ptr()) return false;

  const auto split = getOrCreateRowSplit(lane, singleLeaf, axis, rows, width);
  sliceOutputs.resize(static_cast<size_t>(rows));
  for (LongType rIdx = 0; rIdx < rows; ++rIdx) {
    const OvValue leafSlice = split->output(static_cast<size_t>(rIdx));
    std::unordered_map<const ov::Node*, OvValue> memo;
    std::function<OvValue(const OvValue&)> emitSlice = [&](const OvValue& v) -> OvValue {
      if (v.get_node() == singleLeaf.get_node() && v.get_index() == singleLeaf.get_index()) return leafSlice;
      const auto invIt = invariantCache.find(v.get_node());
      if (invIt != invariantCache.end()) return invIt->second;
      const auto memoIt = memo.find(v.get_node());
      if (memoIt != memo.end()) return memoIt->second;
      const auto node = v.get_node_shared_ptr();
      const OvValue lhs = emitSlice(node->input_value(0));
      const OvValue rhs = emitSlice(node->input_value(1));
      auto cloned = node->clone_with_new_inputs({lhs, rhs});
      cloneRuntimeInfo(node, cloned);
      const OvValue out = cloned->output(0);
      memo.emplace(v.get_node(), out);
      return out;
    };
    sliceOutputs[static_cast<size_t>(rIdx)] = emitSlice(expr);
  }
  return true;
}

OvValue nativeOrderFloatSum(const OvValue& mapped, const std::vector<int>& axes, const kernelspec::ReduceOrder& order,
                            const std::vector<LongType>& shape, OpenVinoExprLane* lane = nullptr) {
  const ov::element::Type storage = mapped.get_element_type();
  if (storage != ov::element::f32 && storage != ov::element::f16 && storage != ov::element::bf16)
    THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM reached the lowering in a type it does not fold");
  if (order.blocks > 1)
    THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM was handed a device grid order (blocks > 1)");
  if (order.chunks > 1 && (order.lanes > 1 || order.group > 1))
    THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM was handed chunks together with lanes");
  const OvValue wide = storage == ov::element::f32 ? mapped : convertTo(mapped, ov::element::f32);
  const ReducedLast r = reducedLast(wide, axes, "a native-order floating SUM");
  const bool chunked = order.chunks > 1;
  const bool tree = order.lanes > 1;
  LongType count = 1;
  if (chunked || tree) {
    if (shape.empty())
      THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM was handed a host order without its extents");
    for (int a : axes) count *= shape.at(static_cast<size_t>(a));
  }
  OvValue sum;
  if (chunked) {
    const LongType chunks = order.chunks;
    const LongType per = count / chunks;  // floor, as threadRange
    if (per < 1)
      THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM was handed more chunks than elements");
    const LongType prefix = per * (chunks - 1);
    // [kept..., chunks-1, per]: slot t along r.axis is chunk t, each summed in order from +0.
    const OvValue grid =
        std::make_shared<ov::op::v1::Reshape>(sliceAlong(r.merged, r.axis, 0, prefix),
                                              keptThen(r.axis, {chunks - 1, per}), true)
            ->output(0);
    const OvValue heads =
        std::make_shared<ov::op::v1::Reshape>(inOrderSum(grid, r.axis + 1), keptThen(r.axis, {chunks - 1}), true)
            ->output(0);                                                                        // [kept..., chunks-1]
    const OvValue tail = inOrderSum(sliceAlong(r.merged, r.axis, prefix, count), r.axis);  // [kept..., 1]
    const OvValue partials = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{heads, tail}, r.axis)->output(0);
    sum = lastAlong(cumSumForward(partials, r.axis), r.axis);  // the LINEAR merge, no identity
  } else if (tree) {
    const LongType width =
        std::min<LongType>(order.lanes, kernelspec::kernel_templates::expandedPresentedExtent(count));
    const LongType run = std::min<LongType>(std::max(order.group, 1), width);
    const auto powerOfTwo = [](LongType v) { return v >= 1 && (v & (v - 1)) == 0; };
    if (!powerOfTwo(width) || !powerOfTwo(run))
      THROW_EXCEPTION("OpenVinoKernelExprLane: a native-order floating SUM tree needs power-of-two lanes and group");
    const LongType rows = (count + width - 1) / width;
    OvValue padded = r.merged;
    if (rows * width > count) {
      const auto rank = static_cast<size_t>(r.axis + 1);
      std::vector<int64_t> after(rank, 0);
      after[static_cast<size_t>(r.axis)] = rows * width - count;
      const OvValue padsBegin = i32VectorConstant(std::vector<int32_t>(rank, 0));
      const OvValue padsEnd = i32VectorConstant(after);
      padded = std::make_shared<ov::op::v12::Pad>(r.merged, padsBegin, padsEnd,
                                                  scalarConstant<double>(ov::element::f32, 0.0),
                                                  ov::op::PadMode::CONSTANT)
                   ->output(0);
    }
    // [kept..., rows, W]: column t holds lane t's positions t, t+W, ...; each column folds in order from +0.
    auto addPosZero = [](const OvValue& x) -> OvValue {
      // OpenVINO's EliminateAdd pass deletes Add(+0.0, x), which violates IEEE-754 (+0.0) + (-0.0) == +0.0
      // on all-negative-zero rows. Select(Equal(x, +0.0), +0.0, x) produces identical IEEE-754 bits for
      // every float value (-0.0 -> +0.0; finite, +-Inf, subnormals, and NaN unchanged) and is preserved.
      const OvValue posZero = scalarConstant<double>(ov::element::f32, 0.0);
      const OvValue isZero = std::make_shared<ov::op::v1::Equal>(x, posZero)->output(0);
      return std::make_shared<ov::op::v1::Select>(isZero, posZero, x)->output(0);
    };
    OvValue partials;
    if (rows > 1 && rows <= 32) {
      // Exact IEEE-754 left-associated fold ((+0 + row_0) + row_1) + ... + row_{rows-1} via SIMD Add,
      // avoiding Pad + scalar CumSum + Slice full-tensor allocations for small row-tree depths.
      std::vector<OvValue> rowSlices;
      const bool sank = (rows * width == count) && trySinkRowSplit(lane, r.merged, r.axis, rows, width, rowSlices);
      if (!sank) {
        const auto split = getOrCreateRowSplit(lane, padded, r.axis, rows, width);
        rowSlices.resize(static_cast<size_t>(rows));
        for (LongType rIdx = 0; rIdx < rows; ++rIdx) {
          rowSlices[static_cast<size_t>(rIdx)] = split->output(static_cast<size_t>(rIdx));
        }
      }
      partials = addPosZero(rowSlices[0]);
      for (LongType rIdx = 1; rIdx < rows; ++rIdx) {
        partials = std::make_shared<ov::op::v1::Add>(partials, rowSlices[static_cast<size_t>(rIdx)])->output(0);
      }
    } else {
      const OvValue lanes =
          std::make_shared<ov::op::v1::Reshape>(padded, keptThen(r.axis, {rows, width}), true)->output(0);
      if (rows == 1) {
        partials = addPosZero(lanes);
      } else {
        partials = inOrderSum(lanes, r.axis);  // [kept..., 1, W]
      }
    }
    if (width == 1) {
      sum = partials;
    } else {
      const LongType groups = width / run;
      // Transpose [M, groups, run] -> [run, groups, M] once so both halving merges run along axis 0
      // (zero-copy Split + contiguous SIMD Add over M). Final [1, M] has the same row-major order as [kept..., 1].
      const OvValue runs =
          std::make_shared<ov::op::v1::Reshape>(partials, i32VectorConstant(std::vector<int64_t>{-1, groups, run}),
                                                false)
              ->output(0);
      const OvValue runsFirst =
          std::make_shared<ov::op::v1::Transpose>(runs, i32VectorConstant(std::vector<int64_t>{2, 1, 0}))->output(0);
      const OvValue runSums = halvingMergeAxis0(runsFirst, run);  // [1, groups, M]
      const OvValue across =
          std::make_shared<ov::op::v1::Reshape>(runSums, i32VectorConstant(std::vector<int64_t>{groups, -1}), false)
              ->output(0);
      sum = halvingMergeAxis0(across, groups);  // [1, M]
    }
  } else {
    sum = inOrderSum(r.merged, r.axis);
  }
  const OvValue kept = std::make_shared<ov::op::v1::Reshape>(sum, r.backTarget, false)->output(0);
  if (storage == ov::element::f32) return kept;
  // The narrow back to f16/bf16 is native's single store rounding (RNE, as OV's Convert). It is a rounding
  // boundary and storage: the compiled model's inference_precision(f32) ConvertPrecision pass re-types every
  // unmarked 16-bit float node to f32 and checks only ov::StorageExact (patch_openvino.cmake). Same rule as
  // OpenVinoRealConversionLane's narrow (convertTo + mark_fp_rounding_boundary + holdStorage).
  const OvValue narrowed = convertTo(kept, storage);
  ov::mark_fp_rounding_boundary(narrowed.get_node_shared_ptr());
  return OpenVinoRealConversionLane::holdStorage(narrowed);
}

// This lane's policy of kernelspec::composeNanFirstPosition (NanFirstPosition.h holds the ADR-0182 contract), over the
// merged axis `lastAxis`: a stable, lowest-index-on-tie TopK picks the extreme. TopK is not NaN-safe, so the plain pick
// runs on the row with each NaN masked to the identity (-inf for MAX / ARGMAX, +inf for MIN / ARGMIN); a second stable
// TopK over the NaN mask gives the first NaN. NaN exists only for a real storage type (holdsNan): building the infinity
// identity for an INTEGRAL type has nothing to mask and is unrepresentable in it (OpenVINO's Constant range check throws
// 'in_t_range<ET>(value) failed' for INT8/INT16/UINT8/UINT16), so that type takes the plain TopK alone.
struct OvNanFirstPositionOps {
  using Value = OvValue;
  int64_t lastAxis = 0;
  bool holdsNan(const OvValue& flat) const {
    return kernelspec::reduceMonoidNanMaskApplies(flat.get_element_type().is_real());
  }
  // Qualified: the free function of the same name, which this member would otherwise hide.
  OvValue isNan(const OvValue& flat) const { return sd::graph::isNan(flat); }
  OvValue maskForPick(const OvValue& flat, const OvValue& nan, bool argmax) const {
    const double inf = std::numeric_limits<double>::infinity();
    // holdStorage: the f16/bf16 re-typing asymmetry against the already-held `flat` operand
    // (compile_model's "element types must match" otherwise).
    const OvValue identity = OpenVinoRealConversionLane::holdStorage(
        scalarConstant<double>(flat.get_element_type(), argmax ? -inf : inf));
    return std::make_shared<ov::op::v1::Select>(nan, identity, flat)->output(0);
  }
  OvValue topKIndex(const OvValue& x, ov::op::v11::TopK::Mode mode) const {
    const auto kOne = ov::op::v0::Constant::create(ov::element::i32, {}, {1});
    return std::make_shared<ov::op::v11::TopK>(x, kOne->output(0), lastAxis, mode,
                                               ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i32, true)
        ->output(1);
  }
  OvValue pick(const OvValue& x, bool argmax) const {
    return topKIndex(x, argmax ? ov::op::v11::TopK::Mode::MAX : ov::op::v11::TopK::Mode::MIN);
  }
  OvValue firstTrue(const OvValue& mask) const {
    return topKIndex(convertTo(mask, ov::element::i32), ov::op::v11::TopK::Mode::MAX);
  }
  OvValue anyTrue(const OvValue& mask) const {
    const auto axis =
        ov::op::v0::Constant::create(ov::element::i32, {1}, std::vector<int32_t>{static_cast<int32_t>(lastAxis)});
    return std::make_shared<ov::op::v1::ReduceLogicalOr>(mask, axis->output(0), true)->output(0);
  }
  OvValue where(const OvValue& cond, const OvValue& a, const OvValue& b) const {
    return std::make_shared<ov::op::v1::Select>(cond, a, b)->output(0);
  }
};

// ADR-0182 NaN-first position of the extreme along the last (merged) axis of `flat`, an i32 [kept..., 1]. This is the
// one position rule: the MAX/MIN value cases gather their element from it, never a second NaN rule.
OvValue nanFirstExtremePosition(const OvValue& flat, int64_t lastAxis, bool argmax) {
  return kernelspec::composeNanFirstPosition(OvNanFirstPositionOps{lastAxis}, flat, argmax);
}

// The MAX / MIN value over `axes` of a FLOATING `mapped` (axes kept as size 1) under ADR-0182: the element AT the
// NaN-first extreme position, gathered whole, so the first NaN keeps its own bits (payload, sign) and a tie keeps the
// first element's (-0 vs +0), with no mask or identity arithmetic. The reduced axes move last and merge
// (reducedLast), nanFirstExtremePosition picks along the merged axis, GatherElements copies that element, and the
// result reshapes back to the keepdims shape.
OvValue nanFirstExtremeValue(const OvValue& mapped, const std::vector<int>& axes, bool max) {
  const ReducedLast r = reducedLast(mapped, axes, "reduceKept (MAX/MIN)");
  // Fast bit-exact path for large static FLOAT32 tensors: when no element is NaN or +-0.0,
  // hardware-accelerated ReduceMax/ReduceMin is 100% bit-exact (no NaN payload or signed-zero tie),
  // avoiding two TopK passes + GatherElements.
  if (r.merged.get_element_type() == ov::element::f32 && r.merged.get_partial_shape().is_static()) {
    const ov::Shape mShape = r.merged.get_shape();
    uint64_t totalElems = 1;
    bool overflow = false;
    for (size_t d : mShape) {
      if (d == 0) {
        totalElems = 0;
        break;
      }
      if (totalElems > std::numeric_limits<uint64_t>::max() / d) {
        overflow = true;
        break;
      }
      totalElems *= d;
    }
    if (!overflow && totalElems >= 4096) {
      const OvValue zeroF32 = scalarConstant<double>(ov::element::f32, 0.0);
      const OvValue isNanElem = std::make_shared<ov::op::v1::NotEqual>(r.merged, r.merged)->output(0);
      const OvValue isZeroElem = std::make_shared<ov::op::v1::Equal>(r.merged, zeroF32)->output(0);
      const OvValue specialElem = std::make_shared<ov::op::v1::LogicalOr>(isNanElem, isZeroElem)->output(0);
      std::vector<int32_t> allAxes(mShape.size());
      for (size_t a = 0; a < mShape.size(); ++a) allAxes[a] = static_cast<int32_t>(a);
      const OvValue hasSpecial =
          std::make_shared<ov::op::v1::ReduceLogicalOr>(specialElem, i32VectorConstant(allAxes), false)->output(0);

      auto pThen = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, mShape);
      const OvValue thenPos = nanFirstExtremePosition(pThen->output(0), r.axis, max);
      const OvValue thenPicked =
          std::make_shared<ov::op::v6::GatherElements>(pThen->output(0), thenPos, r.axis)->output(0);
      auto thenBody = std::make_shared<ov::Model>(ov::OutputVector{thenPicked}, ov::ParameterVector{pThen});

      auto pElse = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, mShape);
      const OvValue redAxis = ov::op::v0::Constant::create(ov::element::i64, {1}, std::vector<int64_t>{r.axis});
      const OvValue elsePicked =
          max ? std::make_shared<ov::op::v1::ReduceMax>(pElse->output(0), redAxis, true)->output(0)
              : std::make_shared<ov::op::v1::ReduceMin>(pElse->output(0), redAxis, true)->output(0);
      auto elseBody = std::make_shared<ov::Model>(ov::OutputVector{elsePicked}, ov::ParameterVector{pElse});

      auto branch = std::make_shared<ov::op::v8::If>(reshapeTo(hasSpecial, {}));
      branch->set_then_body(thenBody);
      branch->set_else_body(elseBody);
      branch->set_input(r.merged, pThen, pElse);
      const OvValue picked = branch->set_output(thenBody->get_results()[0], elseBody->get_results()[0]);
      branch->validate_and_infer_types();
      return std::make_shared<ov::op::v1::Reshape>(picked, r.backTarget, false)->output(0);
    }
  }
  const OvValue position = nanFirstExtremePosition(r.merged, r.axis, max);
  const OvValue picked = std::make_shared<ov::op::v6::GatherElements>(r.merged, position, r.axis)->output(0);
  return std::make_shared<ov::op::v1::Reshape>(picked, r.backTarget, false)->output(0);
}

// ─── The whole-space statements (OpenVinoExprLane::padAxis ... sortPairsAxis, declared with the class) ─────────────
//
// A statement is handed a whole static value and the shape its program states for it, so a value that differs from
// that shape, an axis outside it, or an element the plugin cannot fold in 4 bytes is the program's contract broken
// and throws here; it is never repaired. `computed` statements (the scan and the sorts) fold or compare the
// elements, so they run on an f32 or on the i32 carrier only; a pad, a crop and a reversal only move them.
// `wideWords` statements (the pad, the reversal and the sorts) also take a 64-bit integer (i64 / u64, the INDEX
// domain's coordinates and picks): they run on its two i32 words (wordsOfStorage64), moving or ordering each word
// and joining them back (storage64OfWords), so the 8-byte value is never folded and never moved through the
// plugin's 4-byte data paths. The serial scan is not one: an exact 64-bit prefix add needs limb carries.
void checkWholeStatement(const OvValue& value, const std::vector<LongType>& shape, size_t axis, const char* statement,
                         bool computed, bool wideWords) {
  const std::string who = std::string("OpenVinoKernelExprLane: ") + statement;
  if (!value.get_partial_shape().is_static() || longShape(value.get_shape()) != shape)
    THROW_EXCEPTION((who + " was handed a value that is not the static shape its program states").c_str());
  if (axis >= shape.size()) THROW_EXCEPTION((who + " names an axis outside its shape").c_str());
  const ov::element::Type type = value.get_element_type();
  if (wideWords && isWideInteger(type)) return;
  if (type.size() > 4 || (computed && type != ov::element::f32 && type != ov::element::i32))
    THROW_EXCEPTION((who + " runs on a 4-byte value (an f32 or the i32 carrier where it folds or compares; a 64-bit "
                           "integer only in a statement that runs on its two i32 words): an 8-byte element is a bit "
                           "pattern the storage nodes move, never a value the plugin folds")
                        .c_str());
}

// The positions that sort every line of `keys` along `axis`, an i64 tensor shaped like `keys`: ascending with a NaN
// last, or descending with a NaN first, a tied key keeping its input position. One stable ov::op::v11::TopK with
// k = the extent is the sort. The plugin orders a floating NaN by its own comparator, so a NaN is masked to the end
// the first sort starts from (+inf ascending, -inf descending) and a second stable TopK over the NaN flag, read in
// the order the first sort left, moves the NaN columns to the end the contract names; the two permutations
// compose through GatherElements. The result is a permutation, so a statement that gathers through it moves the
// elements whole (a NaN keeps its payload, a -0 stays a -0) and never rounds one. An integer line has no NaN and
// takes the first sort alone.
// `value` permuted along `axis` by `order`, every element moved whole: one GatherElements, or one per word of an
// 8-byte element (`i64`, `u64`, `f64`), joined back (the CPU plugin refuses 8-byte `inputData` on GatherElements).
OvValue permuted(const OvValue& value, const OvValue& order, int64_t axis) {
  const ov::element::Type elemType = value.get_element_type();
  if (!isEightByteStorage(elemType))
    return std::make_shared<ov::op::v6::GatherElements>(value, order, axis)->output(0);
  const OvValue wordTensor = storage64WordsOf(value);
  const OvValue wordAxis = i32Constant(-1);
  const OvValue low = std::make_shared<ov::op::v8::Gather>(wordTensor, i32Constant(0), wordAxis)->output(0);
  const OvValue high = std::make_shared<ov::op::v8::Gather>(wordTensor, i32Constant(1), wordAxis)->output(0);
  const ov::element::Type packType = elemType == ov::element::f64 ? ov::element::i64 : elemType;
  const OvValue packed = storage64OfWords(
      std::make_shared<ov::op::v6::GatherElements>(low, order, axis)->output(0),
      std::make_shared<ov::op::v6::GatherElements>(high, order, axis)->output(0), packType);
  return elemType == ov::element::f64
             ? std::make_shared<StorageBitcastOp>(packed, ov::element::f64)->output(0)
             : packed;
}

OvValue sortedOrder(const OvValue& keys, int64_t axis, int64_t extent, bool descending) {
  const double inf = std::numeric_limits<double>::infinity();
  const bool real = keys.get_element_type().is_real();
  const auto count = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{extent});
  const auto mode = descending ? ov::op::v11::TopK::Mode::MAX : ov::op::v11::TopK::Mode::MIN;
  OvValue masked = keys;
  OvValue nan;
  if (real) {
    const OvValue end = OpenVinoRealConversionLane::holdStorage(
        scalarConstant<double>(keys.get_element_type(), descending ? -inf : inf));
    nan = isNan(keys);
    masked = std::make_shared<ov::op::v1::Select>(nan, end, keys)->output(0);
  }
  const ov::element::Type indexType =
      extent <= std::numeric_limits<int32_t>::max() ? ov::element::i32 : ov::element::i64;
  const auto sorted = std::make_shared<ov::op::v11::TopK>(masked, count->output(0), axis, mode,
                                                          ov::op::v11::TopK::SortType::SORT_VALUES, indexType,
                                                          true);
  const OvValue order = sorted->output(1);
  if (!real) return order;
  const OvValue flagged =
      std::make_shared<ov::op::v6::GatherElements>(convertTo(nan, ov::element::i32), order, axis)->output(0);
  const auto grouped = std::make_shared<ov::op::v11::TopK>(flagged, count->output(0), axis, mode,
                                                           ov::op::v11::TopK::SortType::SORT_VALUES, indexType,
                                                           true);
  return permuted(order, grouped->output(1), axis);
}

// The order of every line of the 64-bit integers whose words are `words` ({low, high}, i32: wordsOfStorage64), with
// sortedOrder's contract (ascending or descending, a tied value keeping its input position). Two stable passes, the
// least significant first: the low word, unsigned (its sign bit flipped), then the high word read in that order --
// signed for i64, sign-flipped for u64. A stable sort by the high word keeps the low word's order within each high
// word, so the composition orders by (high, low), the 64-bit value's own order. Each pass is sortedOrder over an i32
// line (one stable TopK); the passes compose through GatherElements, as sortedOrder's NaN pass does.
OvValue sortedOrder64(const std::array<OvValue, 2>& words, bool unsignedValue, int64_t axis, int64_t extent,
                      bool descending) {
  const OvValue signBit = i32Constant(std::numeric_limits<int32_t>::min());
  const auto flipped = [&](const OvValue& word) -> OvValue {
    return std::make_shared<ov::op::v13::BitwiseXor>(word, signBit)->output(0);
  };
  const OvValue byLow = sortedOrder(flipped(words[0]), axis, extent, descending);
  const OvValue high = unsignedValue ? flipped(words[1]) : words[1];
  const OvValue highByLow = std::make_shared<ov::op::v6::GatherElements>(high, byLow, axis)->output(0);
  const OvValue byHigh = sortedOrder(highByLow, axis, extent, descending);
  return permuted(byLow, byHigh, axis);
}

// The order of every line of `keys` along `axis`: sortedOrder, or sortedOrder64 over a 64-bit integer's words.
OvValue lineOrder(const OvValue& keys, int64_t axis, int64_t extent, bool descending) {
  if (!isWideInteger(keys.get_element_type())) return sortedOrder(keys, axis, extent, descending);
  return sortedOrder64(wordsOfStorage64(keys), keys.get_element_type() == ov::element::u64, axis, extent, descending);
}

// The two i32 words of a 64-bit integer value's pad scalar: its own words, or an integral Constant's exact bits.
std::array<OvValue, 2> padWords64(const OvValue& padValue) {
  if (isWideInteger(padValue.get_element_type())) return wordsOfStorage64(padValue);
  const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(padValue.get_node_shared_ptr());
  if (!constant)
    THROW_EXCEPTION("OpenVinoKernelExprLane: padAxis of a 64-bit integer was handed a pad value that is neither a "
                    "64-bit integer nor a constant");
  const double held = constant->cast_vector<double>().at(0);
  if (!(held == std::floor(held)) || !(std::fabs(held) <= 9007199254740992.0))
    THROW_EXCEPTION("OpenVinoKernelExprLane: padAxis of a 64-bit integer was handed a pad constant that is not an "
                    "exact integer");
  const uint64_t bits = static_cast<uint64_t>(static_cast<int64_t>(held));
  return {i32Constant(static_cast<int32_t>(static_cast<uint32_t>(bits & 0xFFFFFFFFu))),
          i32Constant(static_cast<int32_t>(static_cast<uint32_t>(bits >> 32)))};
}

// stablehlo.pad's contract on one axis of one value of at most 4 bytes per element (padAxis below).
static OvValue padLine(const OvValue& value, const std::vector<LongType>& shape, size_t axis, LongType low,
                       LongType high, const OvValue& padValue) {
  const LongType extent = shape[axis];
  const LongType outExtent = extent + low + high;
  bool inputEmpty = false;
  for (LongType d : shape)
    if (d == 0) inputEmpty = true;
  if (inputEmpty) {
    std::vector<LongType> outShape = shape;
    outShape[axis] = outExtent;
    bool outEmpty = false;
    for (LongType d : outShape)
      if (d == 0) outEmpty = true;
    const OvValue convertedPad = convertTo(padValue, value.get_element_type());
    if (outEmpty) {
      const ov::Shape emptyShape(outShape.begin(), outShape.end());
      return ov::op::v0::Constant::create(convertedPad.get_element_type(), emptyShape, std::vector<int64_t>{})
          ->output(0);
    }
    const auto shapeConst = ov::op::v0::Constant::create(ov::element::i64, {outShape.size()}, outShape);
    return std::make_shared<ov::op::v3::Broadcast>(convertedPad, shapeConst->output(0), ov::op::BroadcastType::NUMPY)
        ->output(0);
  }
  OvValue result = value;
  if (low < 0 || high < 0)
    result = sliceAlong(result, static_cast<int64_t>(axis), low < 0 ? -low : 0, extent - (high < 0 ? -high : 0));
  if (low > 0 || high > 0) {
    const size_t rank = shape.size();
    std::vector<int64_t> before(rank, 0);
    std::vector<int64_t> after(rank, 0);
    before[axis] = low > 0 ? low : 0;
    after[axis] = high > 0 ? high : 0;
    const OvValue padsBegin = i32VectorConstant(before);
    const OvValue padsEnd = i32VectorConstant(after);
    result = std::make_shared<ov::op::v12::Pad>(result, padsBegin, padsEnd,
                                                convertTo(padValue, value.get_element_type()),
                                                ov::op::PadMode::CONSTANT)
                 ->output(0);
  }
  return result;
}

// stablehlo.pad's contract on one axis: it grows by low + high and a negative side crops. The crop is a Slice and the
// growth a constant-mode Pad with non-negative widths, so neither op is asked for a negative pad. A 64-bit integer
// pads and crops each of its words (the plugin has no 8-byte Pad or Slice data port) and joins them back.
OpenVinoExprLane::Value OpenVinoExprLane::padAxis(const Value& value, const std::vector<LongType>& shape,
                                                  DataType /*type*/, size_t axis, LongType low, LongType high,
                                                  const Value& padValue) const {
  checkWholeStatement(value, shape, axis, "padAxis", false, true);
  const LongType extent = shape[axis];
  if (extent + low + high < 1)
    THROW_EXCEPTION("OpenVinoKernelExprLane: padAxis leaves no position on its axis");
  const auto padScalar = padValue.get_partial_shape();
  if (!padScalar.rank().is_static() || padScalar.rank().get_length() != 0)
    THROW_EXCEPTION("OpenVinoKernelExprLane: padAxis was handed a pad value that is not a scalar");
  if (!isWideInteger(value.get_element_type())) return padLine(value, shape, axis, low, high, padValue);
  const std::array<OvValue, 2> words = wordsOfStorage64(value);
  const std::array<OvValue, 2> pad = padWords64(padValue);
  return storage64OfWords(padLine(words[0], shape, axis, low, high, pad[0]),
                          padLine(words[1], shape, axis, low, high, pad[1]), value.get_element_type());
}

// The axis read back to front: Gather over the descending positions copies each element whole (each word of a
// 64-bit integer, joined back).
OpenVinoExprLane::Value OpenVinoExprLane::reverseAxis(const Value& value, const std::vector<LongType>& shape,
                                                      DataType /*type*/, size_t axis) const {
  checkWholeStatement(value, shape, axis, "reverseAxis", false, true);
  const LongType extent = shape[axis];
  std::vector<int64_t> descending(static_cast<size_t>(extent));
  for (LongType position = 0; position < extent; ++position)
    descending[static_cast<size_t>(position)] = extent - 1 - position;
  const auto positions = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{descending.size()}, descending);
  const auto at = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{static_cast<int64_t>(axis)});
  const auto reversed = [&](const OvValue& x) -> OvValue {
    return std::make_shared<ov::op::v8::Gather>(x, positions->output(0), at->output(0))->output(0);
  };
  if (!isWideInteger(value.get_element_type())) return reversed(value);
  const std::array<OvValue, 2> words = wordsOfStorage64(value);
  return storage64OfWords(reversed(words[0]), reversed(words[1]), value.get_element_type());
}

// The identity-seeded serial ADD scan of every line, in native's own fold (helpers/cpu/prefix.cpp: the running sum
// starts at 0 and each element is added to it). The CPU plugin's CumSum is one serial left fold per line, but it
// COPIES the line's first element where native adds it to +0, so a leading -0.0 would survive it and be +0.0
// natively. The identity is therefore placed in the line itself, as inOrderSum does for a sum: one +0 goes where
// the fold starts (before the line, or after it for a reverse scan), CumSum scans the seeded line, and the slice
// that reads the line's own positions drops it. The seeded scan holds [0, s0, s1, ...] forward and [..., s1, s0, 0]
// reversed, so an inclusive scan reads positions 1.. forward and 0.. reversed, an exclusive one the other window.
OpenVinoExprLane::Value OpenVinoExprLane::sequentialScanAxis(const Value& value, const std::vector<LongType>& shape,
                                                             DataType /*type*/, size_t axis,
                                                             kernelspec::ScanMonoid monoid, bool reverse,
                                                             bool exclusive) const {
  checkWholeStatement(value, shape, axis, "sequentialScanAxis", true, false);
  if (monoid != kernelspec::ScanMonoid::ADD)
    THROW_EXCEPTION("OpenVinoKernelExprLane: sequentialScanAxis folds ADD only: ov::op::v0::CumSum is OpenVINO's one "
                    "scan primitive and the opset has no cumulative product");
  const size_t rank = shape.size();
  std::vector<int64_t> before(rank, 0);
  std::vector<int64_t> after(rank, 0);
  (reverse ? after : before)[axis] = 1;
  const OvValue padsBegin = i32VectorConstant(before);
  const OvValue padsEnd = i32VectorConstant(after);
  const OvValue seeded =
      std::make_shared<ov::op::v12::Pad>(value, padsBegin, padsEnd,
                                         scalarConstant<double>(value.get_element_type(), 0.0),
                                         ov::op::PadMode::CONSTANT)
          ->output(0);
  const OvValue scanned =
      std::make_shared<ov::op::v0::CumSum>(seeded, i32Constant(static_cast<int32_t>(axis)), /*exclusive=*/false,
                                           reverse)
          ->output(0);
  const int64_t from = reverse == exclusive ? 1 : 0;
  return sliceAlong(scanned, static_cast<int64_t>(axis), from, from + shape[axis]);
}

// The ordered sort of every line: one permutation (sortedOrder, or sortedOrder64 over a 64-bit integer's words)
// gathered over the values, so a value moves whole.
OpenVinoExprLane::Value OpenVinoExprLane::sortAxis(const Value& value, const std::vector<LongType>& shape,
                                                   DataType /*type*/, size_t axis, bool descending) const {
  checkWholeStatement(value, shape, axis, "sortAxis", true, true);
  const auto line = static_cast<int64_t>(axis);
  const OvValue order = lineOrder(value, line, shape[axis], descending);
  return permuted(value, order, line);
}

// One stable ascending permutation of the keys moves both operands, so a tie keeps its input order in both and the
// pair cannot disagree with itself.
std::pair<OpenVinoExprLane::Value, OpenVinoExprLane::Value> OpenVinoExprLane::sortPairsAxis(
    const Value& keys, const Value& payload, const std::vector<LongType>& shape, DataType /*keyType*/,
    DataType /*payloadType*/, size_t axis) const {
  checkWholeStatement(keys, shape, axis, "sortPairsAxis", true, true);
  checkWholeStatement(payload, shape, axis, "sortPairsAxis", true, true);
  const auto line = static_cast<int64_t>(axis);
  const OvValue order = lineOrder(keys, line, shape[axis], false);
  return {permuted(keys, order, line), permuted(payload, order, line)};
}

// The declaration is checked where it is made: the whole-space token programs (the sampler and the filters) compose
// over exactly the carried-region provider, the two sorts and the serial scan, and a lane that loses one of them
// would fall back to the central "does not declare" decline without a word.
static_assert(kernelspec::token_tensor::HasTokenRegion<OpenVinoExprLane>::value,
              "OpenVinoExprLane must declare the whole-space token region: the carried-region provider, "
              "sortAxis / sortPairsAxis and sequentialScanAxis / scansSequentially");

// The monoid over `axes` of `mapped`, those axes kept as size 1. A floating MAX and MIN take the element at the
// NaN-first extreme position (nanFirstExtremeValue). An index monoid takes the position in the C order of the
// reduced axes: they move last (in order), merge into one, and nanFirstExtremePosition picks it. `order` and
// `shape` are the dispatcher's resolved host order and the
// operand extents it partitions (TensorTokenArgs::reduceOrder / reduceShape), read by a floating SUM.
OvValue reduceKept(ReduceMonoid monoid, const OvValue& mapped, const std::vector<int>& axes,
                   const kernelspec::ReduceOrder& order, const std::vector<LongType>& shape,
                   OpenVinoExprLane* lane = nullptr) {
  if (mapped.get_partial_shape().is_static()) {
    ov::Shape outShape = mapped.get_shape();
    for (int axis : axes) {
      const int normAxis = axis < 0 ? axis + static_cast<int>(outShape.size()) : axis;
      if (normAxis >= 0 && static_cast<size_t>(normAxis) < outShape.size()) {
        outShape[static_cast<size_t>(normAxis)] = 1;
      }
    }
    if (ov::shape_size(outShape) == 0) {
      // A kept axis has extent 0 so the reduction output holds zero elements. Emit an empty
      // Constant directly rather than feeding a 0-element tensor through Pad/CumSum/Slice/TopK,
      // where OpenVINO's constant folder and CPU StaticMemoryBlock reject 0-sized intermediates.
      static const uint64_t emptyDummy = 0;
      if (monoid == ReduceMonoid::ARGMAX || monoid == ReduceMonoid::ARGMIN) {
        kernelspec::noteEmittedExprOp(kernelspec::ExprOp::REDUCE_POSITION, false);
        return std::make_shared<ov::op::v0::Constant>(ov::element::i32, outShape,
                                                      static_cast<const void*>(&emptyDummy))
            ->output(0);
      }
      const ov::element::Type outElem = mapped.get_element_type();
      OvValue emptyOut =
          std::make_shared<ov::op::v0::Constant>(outElem, outShape, static_cast<const void*>(&emptyDummy))->output(0);
      if (outElem == ov::element::f16 || outElem == ov::element::bf16) {
        emptyOut = OpenVinoRealConversionLane::holdStorage(emptyOut);
      }
      return emptyOut;
    }
  }
  std::vector<int64_t> axesVec(axes.begin(), axes.end());
  const auto axesConst = ov::op::v0::Constant::create(ov::element::i64, {axesVec.size()}, axesVec);
  switch (monoid) {
    case ReduceMonoid::SUM:
      // An integer SUM adds in its own type (exactIntegerSum, foldsInAccumulator(SUM)); a floating SUM folds
      // in native's association (nativeOrderFloatSum, NATIVE_ORDER). BOOL never reaches here:
      // reduceProgramOf resolves a BOOL accumulator's SUM to MAX.
      if (mapped.get_element_type().is_integral_number()) return exactIntegerSum(mapped, axes);
      if (mapped.get_element_type().is_real()) return nativeOrderFloatSum(mapped, axes, order, shape, lane);
      return std::make_shared<ov::op::v1::ReduceSum>(mapped, axesConst->output(0), true)->output(0);
    case ReduceMonoid::PROD: return std::make_shared<ov::op::v1::ReduceProd>(mapped, axesConst->output(0), true)->output(0);
    case ReduceMonoid::MAX: {
      // BOOL and every integer accumulator emitOpenVinoReduction admits have no
      // NaN, so the NaN-first position/gather below is a floating-only concern. BOOL's
      // own MAX is native's AggregateType<bool> OR (ReduceContract.h's
      // reduceProgramOf(contract) already resolves a BOOL accumulator's SUM to
      // this MAX before reduceKept ever sees it).
      if (mapped.get_element_type() == ov::element::boolean)
        return std::make_shared<ov::op::v1::ReduceLogicalOr>(mapped, axesConst->output(0), true)->output(0);
      // kernelspec::reduceMonoidNanMaskApplies: the one shared answer to
      // "does this dtype have NaN to mask", also asked by ARGMAX/ARGMIN below
      // and by MlxKernelExprLane.cpp's MAX/MIN/ARGMAX/ARGMIN.
      if (!kernelspec::reduceMonoidNanMaskApplies(mapped.get_element_type().is_real()))
        return std::make_shared<ov::op::v1::ReduceMax>(mapped, axesConst->output(0), true)->output(0);
      return nanFirstExtremeValue(mapped, axes, true);
    }
    case ReduceMonoid::MIN: {
      // Symmetric with MAX above: BOOL's MIN is AND (reduceProgramOf(contract)'s
      // PROD -> MIN resolution), and every other admitted integer type has no NaN.
      if (mapped.get_element_type() == ov::element::boolean)
        return std::make_shared<ov::op::v1::ReduceLogicalAnd>(mapped, axesConst->output(0), true)->output(0);
      if (!kernelspec::reduceMonoidNanMaskApplies(mapped.get_element_type().is_real()))
        return std::make_shared<ov::op::v1::ReduceMin>(mapped, axesConst->output(0), true)->output(0);
      return nanFirstExtremeValue(mapped, axes, false);
    }
    case ReduceMonoid::ARGMAX:
    case ReduceMonoid::ARGMIN: {
      // The TopK built below realizes ExprOp::REDUCE_POSITION directly (one
      // of its own outputs IS the winning position) -- never through an
      // ExprGraph node walk, since this lane never builds the comparison-loop
      // composition other lanes' indexKeep does. That is a direct emission
      // of the primitive, not a rewrite through some other composition, so
      // it is witnessed unexpanded (false), matching emittedPass's
      // native-branch REDUCE tag rather than indexKeep's own composed
      // (true) one.
      kernelspec::noteEmittedExprOp(kernelspec::ExprOp::REDUCE_POSITION, false);
      // The reduced axes move last and merge (reducedLast: Transpose -> Reshape over live ShapeOf targets),
      // TopK picks along the merged axis, and the result reshapes back to the keepdims shape.
      const ReducedLast r = reducedLast(mapped, axes, "reduceKept (ARGMAX/ARGMIN)");
      const OvValue& flat = r.merged;

      // The one NaN-first position rule (ADR-0182) the MAX/MIN value cases above gather from too. The winning position
      // rests on the i32 carrier, as every position of this lane does (emitOpenVinoNodePolicy); TopK's i64 index is the
      // plugin's own index domain, narrowed with it.
      const OvValue index = nanFirstExtremePosition(flat, r.axis, monoid == ReduceMonoid::ARGMAX);
      return convertTo(std::make_shared<ov::op::v1::Reshape>(index, r.backTarget, false)->output(0),
                       ov::element::i32);
    }
  }
  THROW_EXCEPTION("OpenVinoKernelExprLane: unknown reduction monoid");
  return {};
}

std::vector<OpenVinoExprLane::Value> tokenReduce(OpenVinoExprLane& lane, const OvTokenArgs& args) {
  const OvValue reduced =
      reduceKept(args.monoid, operand(&args.operands[0]), args.axes, args.reduceOrder, args.reduceShape, &lane);
  // An ARGMAX / ARGMIN fold's result is a position (positionNodes): a store reads it as the INT64 it is.
  if (args.monoid == ReduceMonoid::ARGMAX || args.monoid == ReduceMonoid::ARGMIN) lane.recordPosition(reduced);
  return tokenValue(reduced);
}

// CONTRACT's own statement (ADR-0141 M4): OpenVINO's native K-contraction
// primitive is ov::op::v0::MatMul over the two operands CONTRACT presents,
// already through the program's leftPrologue when it has one. The left
// operand's K is its last axis; the right operand's is its second-to-last
// (axes {-1, -2}) or, for a K-last tile, its last (axes {-1, -1}), which
// MatMul's transpose_b reads. The exact tuple is the central
// kernelspec::denseContractSignature(FLOAT32, FLOAT32, FLOAT32).

std::vector<OpenVinoExprLane::Value> tokenContract(OpenVinoExprLane&, const OvTokenArgs& args) {
  if (args.operands.size() != 2 || args.operands[0].get_element_type() != tokenStorage(args.contract.left) ||
      args.operands[1].get_element_type() != tokenStorage(args.contract.right))
    THROW_EXCEPTION("OpenVINO CONTRACT bindings differ from the centrally admitted tuple");
  if (args.axes.size() != 2 || args.axes[0] != -1 || (args.axes[1] != -1 && args.axes[1] != -2))
    THROW_EXCEPTION("OpenVinoKernelExprLane: CONTRACT over axes other than the left's last and the right's last two");
  const bool rightKLast = args.axes[1] == -1;
  const OvValue result = std::make_shared<ov::op::v0::MatMul>(args.operands[0], args.operands[1], false, rightKLast)
                             ->output(0);
  if (result.get_element_type() != tokenStorage(args.contract.result))
    THROW_EXCEPTION("OpenVINO CONTRACT result differs from the centrally admitted accumulator/result tuple");
  return tokenValue(result);
}

// The NARROW pairs this lane cannot compute exactly, with why ("" when it computes the pair): none. No 64-bit pair
// runs an Eltwise at an 8-byte element type, which the CPU plugin does not execute (admitOpenVinoNodePolicy states
// the measurement), and none runs f64 arithmetic, which it computes in f32: a real saturated into INT64 / UINT64
// assembles its result on 16-bit limbs of the i32 carrier -- from a FLOAT32 / HALF / BFLOAT16 value's FLOAT32
// (exactFloatToWideInt), from a DOUBLE value's bit fields (exactDoubleToWideInt) -- and joins the two words into
// storage, and the truth of a 64-bit integer is the compare of its f32 with zero (truthOfValue).
std::string openVinoUncomputableConversion(kernelspec::TensorOp, DataType, DataType) { return ""; }

const kernelspec::TensorLaneTable<OpenVinoExprLane>& openVinoTensorTable() {
  static const kernelspec::TensorLaneTable<OpenVinoExprLane> table = [] {
    using kernelspec::TensorOp;
    kernelspec::TensorLaneTable<OpenVinoExprLane> lane;
    // The vendor op list of the opset (ADR-0184): every token below names the opset op its statement builds, and the
    // tokens the opset has no primitive for are the ones it does not emit. Nothing is composed, supplied or run by a
    // native callback here; a slot the list does not take runs on another lane.
    lane.delegatingVendorOps();
    lane.emit(TensorOp::WIDEN, tokenWiden, "ov::op::v0::Convert")
        .emit(TensorOp::NARROW, tokenNarrow, "ov::op::v0::Convert")
        .emit(TensorOp::FILL, tokenFill, "ov::op::v3::Broadcast")
        .emit(TensorOp::BROADCAST, tokenBroadcast, "ov::op::v3::Broadcast")
        .emit(TensorOp::RESHAPE, tokenReshape, "ov::op::v1::Reshape")
        .emit(TensorOp::HALVES, tokenHalves, "ov::op::v1::Split")
        // READ / OFFSET / BELOW are the template's expansions over the
        // opset's Transpose, Reshape/Slice and a fold-free iota constant.
        .expand(TensorOp::BELOW)
        .expand(TensorOp::READ)
        .expand(TensorOp::OFFSET)
        // TREE_FOLD / GATHER_ROW / CLASS_POSITION (the whole-space row-statistics norm tokens, U26 unit 2) are the
        // template's compositions (KernelTemplates.h treeFoldOf / gatherRowOf / classPositionOf) over the opset's
        // Pad, Reshape, Split, Broadcast, Select and the iota constant, the merges and the slot pick through this
        // lane's own expression walks: the opset states none of the three itself.
        .expand(TensorOp::TREE_FOLD)
        .expand(TensorOp::GATHER_ROW)
        .expand(TensorOp::CLASS_POSITION)
        .emit(TensorOp::PERMUTE, tokenPermute, "ov::op::v1::Transpose")
        .emit(TensorOp::PREFIX, tokenPrefix, "ov::op::v8::Slice")
        .emit(TensorOp::IOTA, tokenIota, "ov::op::v0::Constant")
        .emit(TensorOp::PAD, tokenPad, "ov::op::v12::Pad")
        .emit(TensorOp::SELECT, tokenSelect, "ov::op::v1::Select")
        // One statement, one opset primitive per monoid (reduceKept): CumSum adds an integer in its own type and a
        // floating SUM in native's association, ReduceProd folds an integer product, ReduceMax / ReduceMin an
        // integer extreme, ReduceLogicalOr / ReduceLogicalAnd a BOOL one, and TopK with GatherElements picks the
        // NaN-first extreme of a floating MAX / MIN and the position of ARGMAX / ARGMIN.
        .emit(TensorOp::REDUCE, tokenReduce,
              "ov::op::v0::CumSum,ov::op::v1::ReduceProd,ov::op::v1::ReduceMax,ov::op::v1::ReduceMin,"
              "ov::op::v1::ReduceLogicalOr,ov::op::v1::ReduceLogicalAnd,ov::op::v11::TopK,ov::op::v6::GatherElements")
        .emit(TensorOp::CONTRACT, tokenContract, "ov::op::v0::MatMul")
        .emit(TensorOp::TAKE, tokenTake, "ov::op::v8::Gather")
        .emit(TensorOp::LOOP, tokenLoop, "ov::op::v5::Loop")
        .emit(TensorOp::WHEN, tokenWhen, "ov::op::v8::If")
        // The whole-space row-statistics lowering (emitNorm's flag-admitted branch) runs over the three expanded
        // tokens above, so the lane declares it implemented. A windowed normalization also needs WINDOW, which the
        // opset has no clipped-window statement for and the template no composition of: lrn / lrn_bp stay
        // declined, by the typed token rejection that names WINDOW.
        .wholeSpaceNormReady()
        .presentsWholeTensors();
    // MatMul returns its operands' element type. Only this exact f32
    // accumulator/result tuple is declared; low storage is not evidence of
    // a low-input/f32-accumulator primitive. The shared program owns separate
    // prologue, epilogue and output NARROW boundaries.
    lane.covers(TensorOp::CONTRACT, {DataType::FLOAT32})
        .contracts({kernelspec::denseContractSignature(DataType::FLOAT32, DataType::FLOAT32, DataType::FLOAT32)});
    lane.require(TensorOp::CONTRACT, kernelspec::DeviceCapability::MATRIX_UNIT);
    // The CPU plugin's Reduce node (nodes/reduce.cpp: jit_uni_reduce_kernel_f32
    // and reduce_ref(const float*, float*)) converts every operand to f32 and
    // folds in its own order, and an integer fold through Reduce is exact only
    // within f32's 2^24: foldsThrough(FLOAT32) states that carrier, and a fold
    // whose values or partials leave it is declined (foldCarrierRejection), never
    // supplied. SUM is lowered through CumSum instead, which adds sequentially in
    // the element's own type: an integer SUM folds exactly in its accumulator
    // (exactIntegerSum: foldsInAccumulator(SUM)), and a floating SUM reproduces
    // the CPU oracle's association -- the dispatcher's resolved ReduceOrder
    // (threadRange chunks, linear merge; lane/run halving) in f32 for f16/bf16
    // storage (nativeOrderFloatSum), so the opset's own order never rounds it.
    // A floating PROD has no ordered primitive: the opset's only prefix scan is
    // CumSum, and ReduceProd folds in the plugin's own order, which rounds a
    // floating product differently from native's. It is declined (coversMonoid
    // below) and runs on another lane.
    lane.foldsThrough(DataType::FLOAT32).foldsInAccumulator(ReduceMonoid::SUM);
    // The accumulators accumulatorType() reports for an integer fold (the i32
    // carrier of an 8/16/32-bit row, the compute type of a 64-bit one): the
    // only ones ReduceProd folds exactly, within foldCarrierRejection's bound.
    lane.coversMonoid(ReduceMonoid::PROD, {DataType::INT32, DataType::INT64, DataType::UINT64});
    // Every tensor edge retains its declared storage type; what the graph carries a value as between its
    // nodes is the storage's carrier (HoldableCarriers.h): i32 for an integer of 8, 16 or 32 bits, u8
    // {0, 1} for a truth value, the type itself for floating storage and for the 64-bit integers. The
    // declaration is generated from that table: a storage is held when it has a stated carrier and
    // OpenVINO has an element type for it and for its carrier. An element type OpenVINO maps that the
    // table states no carrier for would be a type the lane admits without one, so it is a defect, never
    // an omission. A product eager rounds once into f16/bf16 storage is computed in the type the
    // expression holds that storage in (ElementTypeInfo::heldAs, f32) and ends its island; runIsland
    // rounds it with the eager conversion (OpenVinoGraphBackend.cpp, OvIsland::outputIsRoundedAnchor).
    // Floating arithmetic and association-sensitive folds have separate gates.
    for (int kind = 1; kind < kernelspec::kElementKindCount; ++kind) {
      const DataType mapped = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(kind));
      if (kernelspec::openVinoStorageMapped(mapped) && kernelspec::holdableCarrierOf(mapped) == DataType::UNKNOWN)
        THROW_EXCEPTION("OpenVinoKernelExprLane: OpenVINO maps an element type that has no stated carrier");
    }
    size_t heldStorages = 0;
    for (const kernelspec::HoldableCarrier& row : kernelspec::kHoldableCarriers) {
      if (!kernelspec::openVinoStorageMapped(row.storage)) continue;
      if (!kernelspec::openVinoStorageMapped(row.carrier))
        THROW_EXCEPTION("OpenVinoKernelExprLane: OpenVINO has no element type for a stated carrier");
      lane.holdsInputs({row.storage});
      const kernelspec::ElementTypeInfo& storage = kernelspec::elementTypeInfo(row.storage);
      if (storage.isNarrowFloat()) lane.holdsRoundedOutput(row.storage, storage.heldAs);
      else lane.holdsOutputs({row.storage});
      ++heldStorages;
    }
    if (heldStorages == 0) THROW_EXCEPTION("OpenVinoKernelExprLane: no storage has a stated carrier");
    // A DOUBLE value converts to another type only through arithmetic on the 8-byte value: its truth
    // test (tokenNarrow's x != 0), the saturating clamp into an integer (exactFloatToInt) and the
    // narrowing's overflow selection (narrowRealDeviceNan) are all Eltwise nodes, and the CPU plugin
    // executes no Eltwise at an 8-byte element type (admitOpenVinoNodePolicy states the measurement).
    // Measured on cast DOUBLE -> BOOL and DOUBLE -> INT32: compile_model refuses the island. The
    // limit that declines DOUBLE compute declines a conversion from DOUBLE too: the WIDEN sources
    // are every held storage but DOUBLE, and a conversion the list does not cover is a plain
    // LANE_TABLE:WIDEN / LANE_TABLE:NARROW decline that runs on another lane. DOUBLE storage itself
    // is still held and moved (holdsInputs / holdsOutputs above).
    lane.covers(TensorOp::WIDEN, {DataType::FLOAT32, DataType::INT32, DataType::UINT32, DataType::INT16,
                                  DataType::UINT16, DataType::BOOL, DataType::HALF, DataType::BFLOAT16,
                                  DataType::INT8, DataType::UINT8, DataType::INT64, DataType::UINT64})
        .conversionPairs(openVinoUncomputableConversion);
    // FIRST_MATCH/LAST_MATCH (ReduceContract.h's matchPositionProgram) never reach this table at
    // all: reduceProgramOf gives their pass ReduceMonoid::MIN/MAX (plus needsReducePosition), the same
    // plain value monoid tokenReduce's TopK-less MIN/MAX path already covers, with the tie-break and
    // no-match correction folded into the pass's own map/finalize ExprGraphs via REDUCE_POSITION
    // (openVinoExprTable above) instead of depending on TopK's first-extreme-only tie rule.
    // The coupled folds -- MOMENTS's (n, mean, M2) and ONLINE_SOFTMAX's (max, mass) -- have no
    // opset primitive and no reduceKept case. They need no declaration here: a monoid whose emitted
    // REDUCE returns a whole fold state is declined centrally for a lane that declares no coverage
    // for it (TensorLaneTable::monoidTypeRejection), so a reduce_variance / reduce_stdev row
    // declines on this lane at dispatch time and runs on another.
    // The LOOP/WHEN carry-type rule's (KernelTemplates.h's
    // TensorLaneTable::apply/carryTypedBody) lane-generic read of a carried
    // slot's declared or produced type: this lane's own ov::element::Type ->
    // DataType reverse mapping (storageOf), already used throughout this file.
    lane.declareValueType(
        +[](const OpenVinoExprLane&, const OvValue& value) -> DataType { return storageOf(value.get_element_type()); });
    // LOOP's run-time trip count (ADR-0194): tokenLoop's ov::op::v5::Loop trip-count input.
    lane.runtimeLoopRounds();
    // A TAKE of storage bits (Emitter::takeBits): this lane has no retypeScratch, so tokenTake reads the bits itself.
    lane.storageBitsTake();
    lane.seal(kernelspec::kEngineOpenVino);
    return lane;
  }();
  return table;
}

// The central CONVOLUTION/1 and POOL/1 regions (RowDispatch.cpp's
// dispatchProgramMetadata) openVinoWindowRegion translates onto the opset's
// forward window primitives. Each mapping is one complete legal tuple: its
// constraints pin the expansion, the FLOAT32 boundary tuple, the
// association/rounding/tie policy, no fused activation and no temporal
// history; every other region attribute is projected for the translator.
// AvgPool has no dilation attribute, so its tuples pin unit dilation per rank
// and its divisor rule becomes the exclude_pad literal. The opset has no
// backward window primitive, so the _BP expansions, the separable/causal/
// temporal forms, the column transforms and non-FLOAT32 storage resolve no
// mapping and run natively.
void appendOpenVinoWindowMappings(std::vector<kernelspec::ProgramApiMapping>& mappings) {
  using C = kernelspec::ConvolutionExpansion;
  using Tuple = kernelspec::WindowRegionTuple;
  std::vector<Tuple> tuples;
  for (const auto& family : {std::pair<C, const char*>{C::CONV_IM2COL_GEMM, "Convolution"},
                             std::pair<C, const char*>{C::DEPTHWISE_IM2COL_GEMM, "GroupConvolution"},
                             std::pair<C, const char*>{C::DECONV_GEMM_COL2IM, "ConvolutionBackpropData"}}) {
    tuples.push_back({family.first, family.second, 2, 1, false, false, false, 0, 0});
    tuples.push_back({family.first, family.second, 3, 1, false, false, false, 0, 0});
  }
  // MaxPool states native's NaN-first fold (kWindowMaxNanFirstPolicy, ADR-0182) at every storage this lane holds
  // (kHoldableCarriers), which openVinoWindowMaxFold folds over the central tap plan; the opset's MaxPool is not the
  // realization (its NaN and signed-zero choices are not native's, and it has no 8-byte or 16-bit integer kernel).
  // An integer or BOOL storage also states kWindowMaxPolicy: a region whose windows all hold a tap states that text
  // (RowDispatch.cpp windowMaxPolicyOf), and the fold is native's there too.
  for (const kernelspec::HoldableCarrier& held : kernelspec::kHoldableCarriers) {
    const bool floating = kernelspec::elementTypeInfo(held.storage).isFloat();
    for (const char* policy : {kernelspec::kWindowMaxNanFirstPolicy, kernelspec::kWindowMaxPolicy}) {
      if (floating && policy == kernelspec::kWindowMaxPolicy) continue;
      Tuple maxPoolTuple{C::MAX_POOL, "MaxPool", 1, 1, true, false, false, 0, 0, held.storage, held.storage};
      maxPoolTuple.maxPolicy = policy;
      tuples.push_back(maxPoolTuple);
    }
  }
  for (int rank : {1, 2, 3})
    for (int includePad : {0, 1}) tuples.push_back({C::AVG_POOL, "AvgPool", 1, 1, true, true, false, rank, includePad});
  for (const Tuple& tuple : tuples) mappings.push_back(kernelspec::windowRegionMapping("openvino.window", tuple));
}

// A reusable central CONTRACT region, not a native-op registry. All
// mathematical facts are exact constraints; only vendor ABI attributes are
// serialized here. OpenVINO MatMul returns its operand element type, so this
// mapping covers FLOAT32 storage/accumulation without an implicit cast.
std::vector<kernelspec::ProgramApiMapping> openVinoApiMappings() {
  using Kind = kernelspec::ProgramAttribute::Kind;
  std::vector<kernelspec::ProgramApiMapping> mappings{kernelspec::denseContractMapping(
      "openvino.opset", "MatMul", 13, DataType::FLOAT32,
      {{"transpose_a", "", {"", Kind::INTEGERS, {0}, {}, ""}}, {"transpose_b", "", {"", Kind::INTEGERS, {0}, {}, ""}}})};
  // ADR-0159 B7: the shared row builder (StaticViewRegion.h) every B7
  // static-view lane uses now -- this used to be its own copy of the
  // identical mapping shape oneDNN Graph's oneDnnApiMappings also built.
  // The row's element types are the ones openVinoStorageElements() maps: the
  // table OpenVinoGraphBackend and this lane turn every element type
  // through, so a view row never claims a type they cannot spell.
  // Reshape moves no element, and buildIsland builds an island that only
  // moves a DOUBLE / INT64 / UINT64 Parameter exact, so it takes every mapped
  // type. Transpose and Broadcast reach CPU plugin nodes that hold their data
  // port in a oneDNN memory, which spells no 8-byte element (buildIsland: "oneDNN
  // has no f64/i64/u64 memory descriptor"; tokenBroadcast: compile_model
  // refuses a Broadcast over one), so those two take the mapped types of at
  // most 4 bytes.
  struct StaticView {
    const char* semantic;
    const char* entry;
    bool (*storageMapped)(DataType);
  };
  for (const StaticView& view : {StaticView{"RESHAPE", "Reshape", &kernelspec::openVinoStorageMapped},
                                 StaticView{"PERMUTE", "Transpose", &kernelspec::openVinoMemoryStorageMapped},
                                 StaticView{"BROADCAST", "Broadcast", &kernelspec::openVinoMemoryStorageMapped}})
    mappings.push_back(kernelspec::staticViewRegionMapping("openvino.static_view", view.semantic, view.entry,
                                                           view.storageMapped));
  appendOpenVinoWindowMappings(mappings);
  // ORDER/1 (ADR-0159 G8, OrderRegionMapping.h): the sort family and top_k are the opset's ov::op::v11::TopK
  // (openVinoOrderRegion). One row per variant, as a delegated vendor registers one per primitive form it
  // implements: the whole-line and the along-axis sort, each single and paired with a companion, and top_k with
  // either index type. The storages are the f32 and i32 values TopK orders in 4 bytes (an i32 is the integer
  // carrier's exact value); in_top_k, which the opset has no primitive for, and every other storage resolve no
  // mapping and run natively.
  for (DataType type : {DataType::FLOAT32, DataType::INT32}) {
    for (bool paired : {false, true})
      for (bool tad : {false, true})
        mappings.push_back(kernelspec::sortRegionMapping("openvino.opset", "TopK", 11, type, paired, tad));
    for (DataType indexType : {DataType::INT32, DataType::INT64})
      mappings.push_back(kernelspec::topkRegionMapping("openvino.opset", "TopK", 11, type, indexType));
  }
  // LAYOUT/1 PERMUTE/TRANSPOSE/CONCAT/RESHAPE: route directly to OpenVINO's
  // native layout ops (v1::Transpose, v0::Concat, v1::Reshape) instead of
  // falling through to emitPosition's 1D IOTA+DIV+FMOD+Gather/Select
  // expansion, which materializes full-size index buffers and explodes multi-
  // input concats into thousands of nodes (e.g. 32-input boolean concat ->
  // 1,973 nodes / 64 live vector registers / 800 ms compile on SigLIP Vision).
  auto widenLayoutCompute = [](kernelspec::ProgramApiMapping& mapping, DataType type) {
    const DataType compute =
        (type == DataType::HALF || type == DataType::BFLOAT16) ? DataType::FLOAT32 : type;
    if (compute != type) {
      mapping.computeTypes = {compute};
      for (auto& c : mapping.constraints) {
        if (c.name == "compute_type") {
          c.integers = {static_cast<LongType>(compute)};
        }
      }
    }
  };
  for (int kind = 1; kind < kernelspec::kElementKindCount; ++kind) {
    const DataType type = kernelspec::dataTypeOf(static_cast<kernelspec::ElementKind>(kind));
    if (kernelspec::openVinoMemoryStorageMapped(type)) {
      for (const kernelspec::LayoutExpansion expansion :
           {kernelspec::LayoutExpansion::PERMUTE, kernelspec::LayoutExpansion::TRANSPOSE}) {
        auto mapping = kernelspec::permuteLayoutMapping("openvino.opset", "Transpose", 1, type, expansion,
                                                        kernelspec::ProgramRoute::DELEGATE);
        widenLayoutCompute(mapping, type);
        mappings.push_back(std::move(mapping));
      }
      {
        auto mapping = kernelspec::concatLayoutMapping("openvino.opset", "Concat", 1, type,
                                                       kernelspec::ProgramRoute::DELEGATE);
        widenLayoutCompute(mapping, type);
        mappings.push_back(std::move(mapping));
      }
      {
        auto mapping = kernelspec::sliceLayoutMapping("openvino.opset", "Slice", 8, type,
                                                      kernelspec::ProgramRoute::DELEGATE);
        widenLayoutCompute(mapping, type);
        mappings.push_back(std::move(mapping));
      }
      for (const kernelspec::LayoutExpansion expansion :
           {kernelspec::LayoutExpansion::SPLIT, kernelspec::LayoutExpansion::SPLIT_V,
            kernelspec::LayoutExpansion::UNSTACK}) {
        auto mapping = kernelspec::splitLikeLayoutMapping("openvino.opset", "VariadicSplit", 1, type, expansion,
                                                          kernelspec::ProgramRoute::DELEGATE);
        widenLayoutCompute(mapping, type);
        mappings.push_back(std::move(mapping));
      }
      // OpenVINO CPU Pad supports f32/i32/bf16/f16/i8/u8 natively and widens other <=32-bit
      // integers via i32 (lossless for i16/u16/bool, saturating for u32 >= 2^31).
      if (type != DataType::UINT32) {
        auto mapping = kernelspec::padLayoutMapping("openvino.opset", "Pad", 12, type,
                                                    kernelspec::ProgramRoute::DELEGATE);
        mapping.constraints.push_back(
            kernelspec::programInts("pad_mode", {static_cast<LongType>(kernelspec::LayoutBoundaryRule::CONSTANT)}));
        mapping.constraints.push_back(kernelspec::programInts("pad_value_input", {-1}));
        mapping.constraints.push_back(kernelspec::programInts("pad_linear", {0}));
        widenLayoutCompute(mapping, type);
        mappings.push_back(std::move(mapping));
      }
    }
    if (kernelspec::openVinoStorageMapped(type)) {
      auto mapping = kernelspec::flatCopyLayoutMapping("openvino.opset", "Reshape", 1, type,
                                                       kernelspec::LayoutExpansion::RESHAPE,
                                                       kernelspec::ProgramRoute::DELEGATE);
      mapping.constraints.push_back(kernelspec::programInts("fortran_order_flatten", {0}));
      widenLayoutCompute(mapping, type);
      mappings.push_back(std::move(mapping));
    }
  }
  return mappings;
}

// The shape-only static-view ABI consumes central presentation fields. All
// constants here are vendor operation inputs, never native-op parameters.
std::vector<OvValue> openVinoStaticView(const kernelspec::ResolvedProgramCall& call,
                                      const std::vector<OvValue>& values) {
  // ADR-0159 B7: decodeStaticViewCall (StaticViewRegion.h) runs the shared
  // central-side ladder this used to duplicate (oneDNN Graph's
  // oneDnnStaticView ran the byte-identical ladder). The one vendor-SDK
  // check this lane still makes itself -- comparing ov::PartialShape/
  // ov::element::Type against the central descriptor -- is passed in as two
  // booleans instead of being re-derived centrally.
  if (values.size() != 1) THROW_EXCEPTION("OpenVINO static-view ABI has an incomplete boundary");
  const bool haveOperand = call.operands.size() == 1;
  const bool typeOk = haveOperand && values[0].get_element_type() == tokenStorage(call.operands[0].type);
  const bool shapeOk = haveOperand &&
      values[0].get_partial_shape().compatible(ov::PartialShape(ovShape(call.operands[0].shape)));
  // The central decline names the failing field; only this lane knows the
  // bound OpenVINO value, so its element type and shape are appended here.
  kernelspec::DecodedStaticView view;
  try {
    view = kernelspec::decodeStaticViewCall(call, shapeOk, typeOk);
  } catch (const std::exception& error) {
    THROW_EXCEPTION((std::string(error.what()) + " (OpenVINO value " + values[0].get_element_type().get_type_name() +
                     values[0].get_partial_shape().to_string() + ")")
                        .c_str());
  }
  const auto& target = view.outputShape;
  const auto& axes = view.axes;
  const DataType outputType = call.results.size() == 1 ? call.results[0].type : view.type;
  OvValue result;
  if (call.entry == "Transpose") {
    if (axes.size() != view.inputShape.size()) THROW_EXCEPTION("OpenVINO transpose has an incomplete central permutation");
    std::vector<int64_t> permOrder(axes.begin(), axes.end());
    result = transposeTo(values[0], permOrder);
  } else if (call.entry == "Reshape") {
    if (!axes.empty()) THROW_EXCEPTION("OpenVINO reshape received an unconsumed central permutation");
    result = reshapeTo(values[0], target);
  } else if (call.entry == "Broadcast") {
    if (!axes.empty()) THROW_EXCEPTION("OpenVINO broadcast received an unconsumed central permutation");
    bool emptyTarget = false;
    for (LongType d : target)
      if (d == 0) emptyTarget = true;
    if (emptyTarget) {
      result = ov::op::v0::Constant::create(values[0].get_element_type(), ovShape(target), std::vector<int64_t>{})
                   ->output(0);
    } else {
      result = std::make_shared<ov::op::v3::Broadcast>(values[0], i32VectorConstant(target), ov::op::BroadcastType::NUMPY)
                   ->output(0);
    }
  } else {
    THROW_EXCEPTION("OpenVINO static-view ABI entry is not registered");
  }
  if (result.get_element_type() != tokenStorage(outputType) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(target))))
    THROW_EXCEPTION("OpenVINO static-view SDK result differs from the central result descriptor");
  return {result};
}

// The central window max fold over every storage this lane holds (kernelspec::windowTapPlan; ADR-0182), in the
// operand's own layout, axis by axis (the last spatial axis first). Values are only ever moved:
//   * a tap plane is a v8::Gather of the axis at the plan's clamped source indices, and a padded tap is masked out of
//     the fold by its `valid` bit, so nothing is padded, sliced or transposed (the plugin has no 8-byte Pad, Slice or
//     Transpose data port);
//   * a value moves as its integer bits (HALF / BFLOAT16 as u16, FLOAT32 as i32, DOUBLE as i64, StorageBitcastOp)
//     or as itself (an integer; BOOL as its held u8 truth), and laneSelect picks one, so a NaN keeps payload and sign.
// A decision orders those bits, never a float: a float's sign-magnitude bits become a signed key on the i32 carrier
// (the magnitude, negated when the sign is set, so -0 and +0 tie) and it is NaN when the magnitude exceeds the
// exponent mask; an integer's carrier value is its key (UINT32's sign bit flipped); an 8-byte value compares as its
// (high, low) i32 words (wordsOfStorage64), the low word unsigned, because the plugin computes INT64 in 32 bits. The
// step is sd_nanFirstMaxReplaces (templatemath.h): the accumulator is not NaN and the tap is NaN or greater. An output
// with no in-range tap is 0 (+0 for a float, false for BOOL). An integer or BOOL region may state kWindowMaxPolicy,
// which dispatchProgramMetadata projects only where every window holds a tap and native's fold equals the seed
// composition (RowDispatch.cpp windowMaxPolicyOf).
OvValue openVinoWindowMaxFold(const kernelspec::WindowRegion& region, DataType storage, const OvValue& input) {
  const kernelspec::ElementTypeInfo& info = kernelspec::elementTypeInfo(storage);
  const bool floating = info.isFloat();
  if (region.maxPolicy != kernelspec::kWindowMaxNanFirstPolicy &&
      (floating || region.maxPolicy != kernelspec::kWindowMaxPolicy))
    THROW_EXCEPTION("OpenVINO max-pooling region states a max_policy this lane does not fold");
  const kernelspec::WindowTapPlan plan = kernelspec::windowTapPlan(region);
  if (!plan.ok()) THROW_EXCEPTION(("OpenVINO " + plan.reason).c_str());
  if (input.get_partial_shape().is_dynamic()) THROW_EXCEPTION("OpenVINO max-pooling fold needs a static operand");
  const size_t rank = static_cast<size_t>(region.spatial);
  const size_t operandRank = rank + 2;
  const size_t firstSpatial = region.channelsFirst ? 2 : 1;
  ov::Shape outShape = input.get_shape();
  if (outShape.size() != operandRank) THROW_EXCEPTION("OpenVINO max-pooling operand rank differs from its region");
  for (size_t d = 0; d < rank; ++d) outShape[firstSpatial + d] = static_cast<size_t>(region.spatialOutput[d]);

  const auto i32Scalar = [](int64_t value) -> OvValue {
    return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{static_cast<int32_t>(value)})
        ->output(0);
  };
  const auto i64Scalar = [](int64_t value) -> OvValue {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{value})->output(0);
  };
  const OvValue signBit = i32Scalar(static_cast<int64_t>(std::numeric_limits<int32_t>::min()));
  const OvValue zero32 = i32Scalar(0);
  // OpenVINO CPU executes v1::Greater/Less/Equal/NotEqual in f32 (24-bit mantissa),
  // which truncates low bits of 32-bit integers above 2^24 (e.g. sign-bit-flipped
  // UINT32/INT64/UINT64 low words and FLOAT32 sNaN payload 0x7f800001 vs 0x7f800000).
  // Use the lane's pure-i32 exact comparison primitives instead.
  const auto i32Gt = [&](const OvValue& a, const OvValue& b) -> OvValue { return maskIsSet(signedBelowMask(b, a)); };
  const auto i32Lt = [&](const OvValue& a, const OvValue& b) -> OvValue { return maskIsSet(signedBelowMask(a, b)); };
  const auto i32Eq = [&](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::Equal>(bitXor(a, b), zero32)->output(0);
  };
  const auto i32Ne = [&](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::NotEqual>(bitXor(a, b), zero32)->output(0);
  };
  const auto both = [](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::LogicalAnd>(a, b)->output(0);
  };
  const auto either = [](const OvValue& a, const OvValue& b) -> OvValue {
    return std::make_shared<ov::op::v1::LogicalOr>(a, b)->output(0);
  };
  const auto negation = [](const OvValue& a) -> OvValue { return std::make_shared<ov::op::v1::LogicalNot>(a)->output(0); };

  // The moving form every Gather and laneSelect carries.
  ov::element::Type bitsType = ov::element::dynamic;
  if (storage == DataType::HALF || storage == DataType::BFLOAT16) bitsType = ov::element::u16;
  else if (storage == DataType::FLOAT32) bitsType = ov::element::i32;
  else if (storage == DataType::DOUBLE) bitsType = ov::element::i64;
  OvValue moving = input;
  if (bitsType != ov::element::dynamic) {
    moving = std::make_shared<StorageBitcastOp>(input, bitsType)->output(0);
    markStorageExactIfNarrow(moving);
  } else if (storage == DataType::BOOL) {
    moving = heldTruth(input);
  }

  // The order of a moving value: `hi` (and, at 8 bytes, `lo`) are signed i32 keys compared lexicographically;
  // `nan` is set for a float.
  struct Order {
    OvValue nan, hi, lo;
  };
  const auto orderOf = [&](const OvValue& x) -> Order {
    Order order;
    if (info.storageBits == 64) {
      // The two 32-bit words, low first (StorageWordsOp); a DOUBLE already moves as its i64 bits.
      const std::array<OvValue, 2> words = wordsOfStorage64(x);
      OvValue lo = words[0];
      OvValue hi = words[1];
      if (storage == DataType::DOUBLE) {
        const OvValue magnitude = bitAnd(hi, i32Scalar(0x7fffffff));
        const OvValue infinityHigh = i32Scalar(0x7ff00000);
        const OvValue lowNonZero = i32Ne(lo, zero32);
        order.nan = either(i32Gt(magnitude, infinityHigh), both(i32Eq(magnitude, infinityHigh), lowNonZero));
        const OvValue isZero = both(i32Eq(magnitude, zero32), negation(lowNonZero));
        const OvValue negative = both(i32Lt(hi, zero32), negation(isZero));
        // A negative value's key is its magnitude's complement, which descends as the magnitude grows; -0 is +0.
        hi = laneSelect(negative, bitNot(magnitude), magnitude);
        lo = laneSelect(negative, bitNot(lo), lo);
      } else if (storage == DataType::UINT64) {
        hi = bitXor(hi, signBit);
      }
      order.hi = hi;
      order.lo = bitXor(lo, signBit);  // the low limb orders unsigned
      return order;
    }
    const OvValue word = convertTo(x, ov::element::i32);
    if (floating) {
      const bool narrow = info.storageBits == 16;
      const OvValue magnitude = bitAnd(word, i32Scalar(narrow ? 0x7fff : 0x7fffffff));
      const OvValue negative = narrow ? i32Ne(bitAnd(word, i32Scalar(0x8000)), zero32) : i32Lt(word, zero32);
      const int64_t exponentMask =
          storage == DataType::HALF ? 0x7c00 : storage == DataType::BFLOAT16 ? 0x7f80 : 0x7f800000;
      order.nan = i32Gt(magnitude, i32Scalar(exponentMask));
      // v0::Negative is f32-only in OpenVINO CPU; use i32 Subtract(0, magnitude) to keep all 31 bits exact.
      order.hi = laneSelect(negative, std::make_shared<ov::op::v1::Subtract>(zero32, magnitude)->output(0), magnitude);
      return order;
    }
    order.hi = storage == DataType::UINT32 ? bitXor(word, signBit) : word;
    return order;
  };
  const auto greater = [&](const Order& tap, const Order& acc) -> OvValue {
    const OvValue high = i32Gt(tap.hi, acc.hi);
    if (tap.lo.get_node() == nullptr) return high;
    return either(high, both(i32Eq(tap.hi, acc.hi), i32Gt(tap.lo, acc.lo)));
  };
  const auto replaces = [&](const OvValue& accValue, const OvValue& tapValue) -> OvValue {
    const Order acc = orderOf(accValue);
    const Order tap = orderOf(tapValue);
    const OvValue wins = greater(tap, acc);
    if (acc.nan.get_node() == nullptr) return wins;
    return both(negation(acc.nan), either(tap.nan, wins));
  };
  // A boolean [1, ..., extent at spatial axis d, ..., 1] constant that broadcasts over every other axis.
  const auto axisMask = [&](size_t d, const std::vector<uint8_t>& bits) -> OvValue {
    ov::Shape shape(operandRank, 1);
    shape[firstSpatial + d] = bits.size();
    return ov::op::v0::Constant::create(ov::element::boolean, shape, bits)->output(0);
  };

  OvValue current = moving;
  for (size_t step = 0; step < rank; ++step) {
    const size_t d = rank - 1 - step;
    const kernelspec::WindowAxisTaps& axis = plan.axes[d];
    const OvValue gatherAxis = i64Scalar(static_cast<int64_t>(firstSpatial + d));
    OvValue acc, seeded;  // seeded: positions holding a tap so far (unset once allSeeded)
    bool started = false, allSeeded = false;
    for (const kernelspec::WindowAxisTap& tap : axis.taps) {
      const std::vector<int64_t> source(tap.source.begin(), tap.source.end());
      const OvValue indices =
          ov::op::v0::Constant::create(ov::element::i64, ov::Shape{source.size()}, source)->output(0);
      const OvValue plane = std::make_shared<ov::op::v8::Gather>(current, indices, gatherAxis)->output(0);
      markStorageExactIfNarrow(plane);
      const OvValue valid = tap.allValid ? OvValue() : axisMask(d, tap.valid);
      if (!started) {
        acc = plane;
        started = true;
        if (tap.allValid) allSeeded = true;
        else seeded = valid;
        continue;
      }
      OvValue take = replaces(acc, plane);
      if (!allSeeded) take = either(negation(seeded), take);
      if (valid.get_node() != nullptr) take = both(valid, take);
      acc = laneSelect(take, plane, acc);
      if (!allSeeded) {
        if (tap.allValid) allSeeded = true;
        else seeded = either(seeded, valid);
      }
    }
    current = acc;
  }

  bool anyEmpty = false;
  for (const kernelspec::WindowAxisTaps& axis : plan.axes) anyEmpty = anyEmpty || !axis.everyOutputHasTap;
  if (anyEmpty) {
    // An output whose window holds no in-range tap on some axis is 0 (all bits clear: +0, false, integer 0).
    const size_t elements = ov::shape_size(outShape);
    std::vector<uint8_t> nonEmpty(elements, 1);
    std::vector<size_t> coordinate(operandRank, 0);
    for (size_t flat = 0; flat < elements; ++flat) {
      bool keep = true;
      for (size_t d = 0; d < rank && keep; ++d) keep = plan.axes[d].hasTap[coordinate[firstSpatial + d]] != 0;
      nonEmpty[flat] = keep ? 1 : 0;
      for (size_t k = operandRank; k-- > 0;) {
        if (++coordinate[k] < outShape[k]) break;
        coordinate[k] = 0;
      }
    }
    const OvValue mask = ov::op::v0::Constant::create(ov::element::boolean, outShape, nonEmpty)->output(0);
    const OvValue zero =
        ov::op::v0::Constant::create(current.get_element_type(), outShape, std::vector<int64_t>(elements, 0))->output(0);
    markStorageExactIfNarrow(zero);
    current = laneSelect(mask, current, zero);
  }
  if (bitsType != ov::element::dynamic) {
    const OvValue stored = std::make_shared<StorageBitcastOp>(current, tokenStorage(storage))->output(0);
    markStorageExactIfNarrow(stored);
    return stored;
  }
  return storage == DataType::BOOL ? releasedTruth(current) : current;
}

// The forward window ABI over a central CONVOLUTION/1 or POOL/1 region. Every
// geometry, layout, role and policy value is a projected central attribute;
// the weight presentation is kernelspec::convolutionWeightsToFormat1. The
// opset computes in [N, C, spatial...] order, so a channel-last region is
// transposed around the primitive.
std::vector<OvValue> openVinoWindowRegion(const kernelspec::ResolvedProgramCall& call,
                                          const std::vector<OvValue>& values) {
  using Kind = kernelspec::ProgramAttribute::Kind;
  if (call.revision != 1 || values.size() != call.operands.size() || values.size() != call.inputs.size() ||
      call.results.size() != 1 || call.outputs.size() != 1)
    THROW_EXCEPTION("OpenVINO window ABI has an incomplete boundary");
  // The region's attributes are decoded centrally (kernelspec::
  // decodeWindowRegion), once for every translating lane; this translator
  // only binds the decoded values to opset primitives.
  const kernelspec::WindowRegion region = kernelspec::decodeWindowRegion(call);
  if (!region.ok()) THROW_EXCEPTION(("OpenVINO window ABI: " + region.reason).c_str());
  const auto integers = [&](const std::string& name) -> const std::vector<LongType>& {
    for (const auto& attribute : call.attributes)
      if (attribute.name == name && attribute.kind == Kind::INTEGERS) return attribute.integers;
    THROW_EXCEPTION(("OpenVINO window ABI is missing central attribute " + name).c_str());
    static const std::vector<LongType> none;
    return none;
  };
  for (size_t i = 0; i < values.size(); ++i) {
    const auto& descriptor = call.operands[i];
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        values[i].get_element_type() != tokenStorage(descriptor.type) ||
        !values[i].get_partial_shape().compatible(ov::PartialShape(ovShape(descriptor.shape))) ||
        integers("input_shape_" + std::to_string(i)) != descriptor.shape)
      THROW_EXCEPTION("OpenVINO window operand differs from its central region descriptor");
  }
  const auto& output = call.results[0];
  // A max pool moves its operand's own storage (openVinoWindowMaxFold); every other window primitive is FLOAT32.
  const bool maxPoolRegion = region.expansion == kernelspec::ConvolutionExpansion::MAX_POOL;
  const ov::element::Type resultElement = maxPoolRegion ? tokenStorage(call.operands[0].type) : ov::element::f32;
  if (output.quantFormat != kernelspec::QuantFormat::NONE || tokenStorage(output.type) != resultElement ||
      integers("output_shape_0") != output.shape)
    THROW_EXCEPTION("OpenVINO window result differs from its central region descriptor");

  // Dispatches on the central decoded `region.expansion` (ConvolutionExpansion, WindowRegion --
  // RowDispatch.h), not `call.entry`. `region.forwardOnly()` is already asserted below, so only
  // the forward-direction tags are possible here: MAX_POOL/AVG_POOL for the two pooling entries,
  // DEPTHWISE_IM2COL_GEMM for "GroupConvolution", DECONV_GEMM_COL2IM for "ConvolutionBackpropData",
  // and CONV_IM2COL_GEMM for the plain "Convolution" entry.
  using Expansion = kernelspec::ConvolutionExpansion;
  const bool maxPool = region.expansion == Expansion::MAX_POOL;
  const bool avgPool = region.expansion == Expansion::AVG_POOL;
  const bool grouped = region.expansion == Expansion::DEPTHWISE_IM2COL_GEMM;
  const bool transposed = region.expansion == Expansion::DECONV_GEMM_COL2IM;
  if (!maxPool && !avgPool && !grouped && !transposed && region.expansion != Expansion::CONV_IM2COL_GEMM)
    THROW_EXCEPTION("OpenVINO window ABI entry is not registered");
  const int spatial = region.spatial;
  const auto& kernel = region.kernel;
  const auto& strides = region.strides;
  const auto& dilations = region.dilations;
  const auto& padsBegin = region.padsBegin;
  const auto& padsEnd = region.padsEnd;
  const bool channelsFirst = region.channelsFirst;
  const auto& roles = region.roles;
  if (!region.forwardOnly())
    THROW_EXCEPTION("OpenVINO forward window region names a pointwise or gradient role");
  // A max pool folds in the operand's own layout and storage (no transpose: the plugin has no 8-byte Transpose).
  if (maxPool) {
    if (values.size() != 1) THROW_EXCEPTION("OpenVINO pooling region arity differs from its primitive");
    const DataType storage = call.operands[0].type;
    OvValue folded;
    bool usedFastMaxPool = false;
    if (storage == DataType::FLOAT32 && region.maxPolicy == kernelspec::kWindowMaxNanFirstPolicy &&
        spatial >= 1 && spatial <= 3 && values[0].get_partial_shape().is_static()) {
      const ov::Shape inShape = values[0].get_shape();
      const size_t firstSpatial = channelsFirst ? 2 : 1;
      bool allNonEmpty = inShape.size() == static_cast<size_t>(spatial + 2);
      for (size_t dim : inShape) {
        if (dim == 0) allNonEmpty = false;
      }
      for (int d = 0; allNonEmpty && d < spatial; ++d) {
        const LongType inExtent = static_cast<LongType>(inShape[firstSpatial + static_cast<size_t>(d)]);
        const LongType outExtent = region.spatialOutput[static_cast<size_t>(d)];
        if (outExtent <= 0) {
          allNonEmpty = false;
          break;
        }
        for (LongType outPos = 0; outPos < outExtent; ++outPos) {
          bool anyTap = false;
          for (LongType k = 0; k < kernel[static_cast<size_t>(d)]; ++k) {
            const LongType inPos = outPos * strides[static_cast<size_t>(d)] -
                                   padsBegin[static_cast<size_t>(d)] + k * dilations[static_cast<size_t>(d)];
            if (inPos >= 0 && inPos < inExtent) {
              anyTap = true;
              break;
            }
          }
          if (!anyTap) {
            allNonEmpty = false;
            break;
          }
        }
      }
      if (allNonEmpty) {
        const auto transposeMax = [](const OvValue& x, const std::vector<int64_t>& order) -> OvValue {
          const auto permutation = ov::op::v0::Constant::create(ov::element::i64, {order.size()}, order);
          return std::make_shared<ov::op::v1::Transpose>(x, permutation)->output(0);
        };
        std::vector<int64_t> toChSecond{0, spatial + 1}, toChLast{0};
        for (int d = 0; d < spatial; ++d) {
          toChSecond.push_back(d + 1);
          toChLast.push_back(d + 2);
        }
        toChLast.push_back(1);
        const ov::Strides mpStride(strides.begin(), strides.end());
        const ov::Strides mpDilation(dilations.begin(), dilations.end());
        const ov::Shape mpWindow(kernel.begin(), kernel.end());
        const ov::Shape mpBegin(padsBegin.begin(), padsBegin.end());
        const ov::Shape mpEnd(padsEnd.begin(), padsEnd.end());

        auto pElse = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inShape);
        const OvValue mpIn = channelsFirst ? pElse->output(0) : transposeMax(pElse->output(0), toChSecond);
        const OvValue mpRaw =
            std::make_shared<ov::op::v8::MaxPool>(mpIn, mpStride, mpDilation, mpBegin, mpEnd, mpWindow,
                                                  ov::op::RoundingType::FLOOR, ov::op::PadType::EXPLICIT)
                ->output(0);
        const OvValue mpOut = channelsFirst ? mpRaw : transposeMax(mpRaw, toChLast);
        if (mpOut.get_element_type() == tokenStorage(output.type) &&
            mpOut.get_partial_shape().compatible(ov::PartialShape(ovShape(output.shape)))) {
          // Exact bit-parity guard: hardware MaxPool is bit-exact with native NaN-first / signed-zero-first
          // pooling whenever the input has no NaN and no +-0.0. Inputs containing NaN or +-0.0 branch to
          // openVinoWindowMaxFold for exact NaN payload & signed-zero preservation (INC-513fe7ccf87b).
          const OvValue x = values[0];
          const OvValue isNan = std::make_shared<ov::op::v1::NotEqual>(x, x)->output(0);
          const OvValue isZero =
              std::make_shared<ov::op::v1::Equal>(x, scalarConstant<double>(ov::element::f32, 0.0))->output(0);
          const OvValue special = std::make_shared<ov::op::v1::LogicalOr>(isNan, isZero)->output(0);
          std::vector<int32_t> allAxes(inShape.size());
          for (size_t a = 0; a < inShape.size(); ++a) allAxes[a] = static_cast<int32_t>(a);
          const OvValue hasSpecial =
              std::make_shared<ov::op::v1::ReduceLogicalOr>(special, i32VectorConstant(allAxes), false)->output(0);

          auto pThen = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inShape);
          const OvValue exactOut = openVinoWindowMaxFold(region, storage, pThen->output(0));
          auto thenBody = std::make_shared<ov::Model>(ov::OutputVector{exactOut}, ov::ParameterVector{pThen});
          auto elseBody = std::make_shared<ov::Model>(ov::OutputVector{mpOut}, ov::ParameterVector{pElse});
          auto branch = std::make_shared<ov::op::v8::If>(reshapeTo(hasSpecial, {}));
          branch->set_then_body(thenBody);
          branch->set_else_body(elseBody);
          branch->set_input(x, pThen, pElse);
          folded = branch->set_output(thenBody->get_results()[0], elseBody->get_results()[0]);
          branch->validate_and_infer_types();
          usedFastMaxPool = true;
        }
      }
    }
    if (!usedFastMaxPool) {
      folded = openVinoWindowMaxFold(region, storage, values[0]);
    }
    if (folded.get_element_type() != tokenStorage(output.type) ||
        !folded.get_partial_shape().compatible(ov::PartialShape(ovShape(output.shape))))
      THROW_EXCEPTION("OpenVINO max-pooling fold result differs from the central result descriptor");
    return {folded};
  }
  const auto operandAt = [&](LongType index) -> OvValue {
    if (index < 0 || static_cast<size_t>(index) >= values.size())
      THROW_EXCEPTION("OpenVINO window role names no region operand");
    return values[static_cast<size_t>(index)];
  };
  const auto transpose = [](const OvValue& x, const std::vector<int64_t>& order) -> OvValue {
    const auto permutation = ov::op::v0::Constant::create(ov::element::i64, {order.size()}, order);
    return std::make_shared<ov::op::v1::Transpose>(x, permutation)->output(0);
  };
  std::vector<int64_t> toChannelSecond{0, spatial + 1}, toChannelLast{0};
  for (int d = 0; d < spatial; ++d) {
    toChannelSecond.push_back(d + 1);
    toChannelLast.push_back(d + 2);
  }
  toChannelLast.push_back(1);
  const auto present = [&](const OvValue& x) { return channelsFirst ? x : transpose(x, toChannelSecond); };
  const ov::Strides stride(strides.begin(), strides.end());
  const ov::Strides dilation(dilations.begin(), dilations.end());

  OvValue computed;
  if (avgPool) {
    if (values.size() != 1) THROW_EXCEPTION("OpenVINO pooling region arity differs from its primitive");
    const OvValue image = present(values[0]);
    const ov::Shape window(kernel.begin(), kernel.end());
    const ov::Shape begin(padsBegin.begin(), padsBegin.end());
    const ov::Shape end(padsEnd.begin(), padsEnd.end());
    if (region.excludePad < 0) THROW_EXCEPTION("OpenVINO average-pooling mapping has no exclude_pad literal");
    computed = std::make_shared<ov::op::v1::AvgPool>(image, stride, begin, end, window, region.excludePad != 0,
                                                     ov::op::RoundingType::FLOOR, ov::op::PadType::EXPLICIT)
                   ->output(0);
  } else {
    // [leading channel slot, trailing channel slot, kernel...] is the opset's
    // OIX (Convolution) / IOX (ConvolutionBackpropData) filter order. A
    // grouped row's slots are [mC, iC]; GroupConvolution's filters are
    // [groups = iC, mC, 1, kernel...], so the slots swap before the reshape
    // (kernelspec::windowWeights states the permutation and group count).
    if (roles[1] < 0 || static_cast<size_t>(roles[1]) >= call.operands.size())
      THROW_EXCEPTION("OpenVINO convolution region has no weights role");
    const auto& weightShape = call.operands[static_cast<size_t>(roles[1])].shape;
    const kernelspec::WindowWeights weights = kernelspec::windowWeights(region, weightShape, grouped);
    if (!weights.reason.empty()) THROW_EXCEPTION(("OpenVINO " + weights.reason).c_str());
    OvValue filters =
        weights.permutation.empty() ? operandAt(roles[1]) : transpose(operandAt(roles[1]), weights.permutation);
    if (grouped) {
      // The trailing (kernel) extents are the permuted weights' own.
      std::vector<LongType> groupedShape{weights.groups, region.depthMultiplier, 1};
      for (size_t d = 2; d < weightShape.size(); ++d)
        groupedShape.push_back(weightShape.at(
            weights.permutation.empty() ? d : static_cast<size_t>(weights.permutation[d])));
      filters = reshapeTo(filters, groupedShape);
    }
    const OvValue data = present(operandAt(roles[0]));
    const ov::CoordinateDiff begin(padsBegin.begin(), padsBegin.end());
    const ov::CoordinateDiff end(padsEnd.begin(), padsEnd.end());
    if (grouped) {
      computed = std::make_shared<ov::op::v1::GroupConvolution>(data, filters, stride, begin, end, dilation)->output(0);
    } else if (transposed) {
      computed =
          std::make_shared<ov::op::v1::ConvolutionBackpropData>(data, filters, stride, begin, end, dilation)->output(0);
    } else {
      computed = std::make_shared<ov::op::v1::Convolution>(data, filters, stride, begin, end, dilation)->output(0);
    }
    if (region.hasBias) {
      // The opset has no bias input on its convolutions; the CPU plugin folds
      // this per-channel Add into the convolution as its own fused bias.
      if (roles[2] < 0 || static_cast<size_t>(roles[2]) >= call.operands.size())
        THROW_EXCEPTION("OpenVINO convolution region declares a bias with no bias role");
      LongType biasElements = 1;
      for (LongType extent : call.operands[static_cast<size_t>(roles[2])].shape) biasElements *= extent;
      std::vector<LongType> biasShape{1, biasElements};
      for (int d = 0; d < spatial; ++d) biasShape.push_back(1);
      computed = std::make_shared<ov::op::v1::Add>(computed, reshapeTo(operandAt(roles[2]), biasShape))->output(0);
    }
  }
  const OvValue result = channelsFirst ? computed : transpose(computed, toChannelLast);
  if (result.get_element_type() != ov::element::f32 ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(output.shape))))
    THROW_EXCEPTION("OpenVINO window primitive result differs from the central result descriptor");
  return {result};
}

// The central ORDER/1 region (OrderRegionMapping.h, ADR-0159 G8) on the opset's one ordering primitive,
// ov::op::v11::TopK, which the vendor ABI takes with its k as a second input. The region carries k in its `order`
// attribute (top_k) or sorts a whole line (k = the extent), so this translation is where that attribute becomes the
// primitive's k operand, the one thing the generic delegated call cannot do (its operands are the region's own).
// The order is the central contract's, not the plugin's: top_k ranks "value descending, NaN above every value, a
// tie to the LOWER index" (helpers/top_k.h topKRanksBefore) and a sort is ascending or descending with a NaN the
// greatest value and a tie kept in input order. sortedOrder states exactly that permutation (a stable TopK, the NaN
// columns regrouped), and every value moves through GatherElements, so a sort moves its elements whole and never
// rounds one. top_k takes the first k positions of the descending order; an unsorted top_k is the same selected set
// in ascending position order. The registered rows are the f32 and i32 storages the TopK node holds in 4 bytes; a
// row the translation cannot state (in_top_k, a sort over several axes, a dynamic operand) throws here, which the
// admission emission probe turns into that row's decline.
std::vector<OvValue> openVinoOrderRegion(const kernelspec::ResolvedProgramCall& call,
                                         const std::vector<OvValue>& values) {
  const kernelspec::OrderRegion region = kernelspec::decodeOrderRegion(call);
  if (!region.ok()) THROW_EXCEPTION(("OpenVINO ORDER/1: " + region.reason).c_str());
  using OK = kernelspec::OrderKind;
  if (region.kind == OK::IN_TOP_K)
    THROW_EXCEPTION("OpenVINO ORDER/1 registers no in_top_k row: the opset has no membership primitive");
  if (values.size() != call.operands.size() || region.dataInput < 0 ||
      static_cast<size_t>(region.dataInput) >= values.size())
    THROW_EXCEPTION("OpenVINO ORDER/1 has an incomplete boundary");
  for (size_t i = 0; i < values.size(); ++i) {
    const auto& descriptor = call.operands[i];
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        values[i].get_element_type() != tokenStorage(descriptor.type) ||
        !values[i].get_partial_shape().compatible(ov::PartialShape(ovShape(descriptor.shape))))
      THROW_EXCEPTION("OpenVINO ORDER/1 operand differs from its central primitive descriptor");
  }
  const OvValue key = values[static_cast<size_t>(region.dataInput)];
  if (!key.get_partial_shape().is_static() || key.get_shape().empty())
    THROW_EXCEPTION("OpenVINO ORDER/1 needs a static operand of rank 1 or more");
  const ov::Shape keyShape = key.get_shape();
  const std::vector<LongType> keyDims = longShape(keyShape);
  std::vector<OvValue> results;
  if (region.kind == OK::TOP_K) {
    const int64_t axis = static_cast<int64_t>(keyShape.size()) - 1;
    const int64_t width = static_cast<int64_t>(keyShape[static_cast<size_t>(axis)]);
    if (region.k < 1 || region.k > width || region.secondOutput < 0 ||
        static_cast<size_t>(region.secondOutput) >= call.results.size())
      THROW_EXCEPTION("OpenVINO ORDER/1 TOP_K k must be in [1, input.sizeAt(-1)] and name an index result");
    OvValue top = sliceAlong(lineOrder(key, axis, width, /*descending=*/true), axis, 0, region.k);
    if (!region.sorted) {
      const auto count = ov::op::v0::Constant::create(ov::element::i64, {}, std::vector<int64_t>{region.k});
      const ov::element::Type topIdxType =
          region.k <= std::numeric_limits<int32_t>::max() ? ov::element::i32 : ov::element::i64;
      top = std::make_shared<ov::op::v11::TopK>(convertTo(top, ov::element::i32), count->output(0), axis,
                                                ov::op::v11::TopK::Mode::MIN, ov::op::v11::TopK::SortType::SORT_VALUES,
                                                topIdxType, true)
                ->output(0);
    }
    results.push_back(permuted(key, top, axis));
    const ov::element::Type outIndexType = tokenStorage(call.results[static_cast<size_t>(region.secondOutput)].type);
    if (isWideInteger(outIndexType) && top.get_element_type() == ov::element::i32) {
      results.push_back(storage64OfWords(top, bitAnd(top, i32Constant(0)), outIndexType));
    } else {
      results.push_back(convertTo(top, outIndexType));
    }
    return results;
  }
  const bool wholeLine = region.kind == OK::FULL_SORT || region.kind == OK::PAIR_SORT;
  const bool paired = region.kind == OK::PAIR_SORT || region.kind == OK::PAIR_TAD_SORT;
  const size_t rank = keyShape.size();
  std::vector<int64_t> sortAxes;
  if (!wholeLine) {
    if (region.axes.empty())
      THROW_EXCEPTION("OpenVINO ORDER/1 TAD sort names no sort axis");
    std::vector<char> seen(rank, 0);
    for (int64_t a : region.axes) {
      if (a < 0 || a >= static_cast<int64_t>(rank))
        THROW_EXCEPTION("OpenVINO ORDER/1 TAD sort names an axis outside its operand");
      if (seen[static_cast<size_t>(a)])
        THROW_EXCEPTION("OpenVINO ORDER/1 TAD sort names a duplicate axis");
      seen[static_cast<size_t>(a)] = 1;
      sortAxes.push_back(a);
    }
    std::sort(sortAxes.begin(), sortAxes.end());
  }
  const bool flattenAll = wholeLine || sortAxes.size() == rank;
  const bool permuteTad = !flattenAll && sortAxes.size() > 1;
  const std::vector<LongType> flatDims{static_cast<LongType>(ov::shape_size(keyShape))};
  int64_t axis = 0;
  std::vector<int32_t> forwardPerm;
  std::vector<int32_t> inversePerm;
  std::vector<LongType> transposedDims;
  std::vector<LongType> mergedDims;
  if (permuteTad) {
    std::vector<char> isSort(rank, 0);
    for (int64_t a : sortAxes) isSort[static_cast<size_t>(a)] = 1;
    std::vector<int64_t> keptAxes;
    for (size_t d = 0; d < rank; ++d)
      if (!isSort[d]) keptAxes.push_back(static_cast<int64_t>(d));
    axis = static_cast<int64_t>(keptAxes.size());
    for (int64_t k : keptAxes) forwardPerm.push_back(static_cast<int32_t>(k));
    for (int64_t s : sortAxes) forwardPerm.push_back(static_cast<int32_t>(s));
    inversePerm.resize(rank);
    for (size_t i = 0; i < rank; ++i) inversePerm[static_cast<size_t>(forwardPerm[i])] = static_cast<int32_t>(i);
    for (int32_t p : forwardPerm) transposedDims.push_back(keyDims[static_cast<size_t>(p)]);
    LongType sortProduct = 1;
    for (int64_t k : keptAxes) mergedDims.push_back(keyDims[static_cast<size_t>(k)]);
    for (int64_t s : sortAxes) sortProduct *= keyDims[static_cast<size_t>(s)];
    mergedDims.push_back(sortProduct);
  } else if (!flattenAll) {
    axis = sortAxes[0];
  }
  const auto prepare = [&](const OvValue& value) -> OvValue {
    if (flattenAll) return reshapeTo(value, flatDims);
    if (!permuteTad) return value;
    return reshapeTo(transposeTo(value, std::vector<int64_t>(forwardPerm.begin(), forwardPerm.end())), mergedDims);
  };
  const auto restored = [&](const OvValue& value) -> OvValue {
    if (flattenAll) return reshapeTo(value, keyDims);
    if (!permuteTad) return value;
    return transposeTo(reshapeTo(value, transposedDims), std::vector<int64_t>(inversePerm.begin(), inversePerm.end()));
  };
  const OvValue flatKey = prepare(key);
  const int64_t extent = static_cast<int64_t>(flatKey.get_shape()[static_cast<size_t>(axis)]);
  const OvValue order = lineOrder(flatKey, axis, extent, region.descending);
  results.push_back(restored(permuted(flatKey, order, axis)));
  if (paired) {
    if (region.pairInput < 0 || static_cast<size_t>(region.pairInput) >= values.size())
      THROW_EXCEPTION("OpenVINO ORDER/1 paired sort names no companion operand");
    const OvValue companion = values[static_cast<size_t>(region.pairInput)];
    if (!companion.get_partial_shape().is_static() || companion.get_shape() != keyShape)
      THROW_EXCEPTION("OpenVINO ORDER/1 paired sort needs a static companion of the key's shape");
    const ov::element::Type elemType = companion.get_element_type();
    if (isEightByteStorage(elemType)) {
      const OvValue words = loopPortWords(companion);
      const auto wordAxis = ov::op::v0::Constant::create(ov::element::i32, {}, std::vector<int32_t>{-1});
      const auto idx0 = ov::op::v0::Constant::create(ov::element::i32, {}, std::vector<int32_t>{0});
      const auto idx1 = ov::op::v0::Constant::create(ov::element::i32, {}, std::vector<int32_t>{1});
      const OvValue low = std::make_shared<ov::op::v8::Gather>(words, idx0->output(0), wordAxis->output(0))->output(0);
      const OvValue high = std::make_shared<ov::op::v8::Gather>(words, idx1->output(0), wordAxis->output(0))->output(0);
      const OvValue gLow = restored(std::make_shared<ov::op::v6::GatherElements>(prepare(low), order, axis)->output(0));
      const OvValue gHigh = restored(std::make_shared<ov::op::v6::GatherElements>(prepare(high), order, axis)->output(0));
      const ov::element::Type packType = elemType == ov::element::f64 ? ov::element::i64 : elemType;
      const OvValue packed = storage64OfWords(gLow, gHigh, packType);
      results.push_back(elemType == ov::element::f64
                            ? std::make_shared<StorageBitcastOp>(packed, ov::element::f64)->output(0)
                            : packed);
    } else if (elemType.size() > 4) {
      THROW_EXCEPTION("OpenVINO ORDER/1 paired sort moves a companion of at most 8 bytes per element");
    } else {
      results.push_back(
          restored(std::make_shared<ov::op::v6::GatherElements>(prepare(companion), order, axis)->output(0)));
    }
  }
  return results;
}

std::vector<OvValue> openVinoPermuteLayout(const kernelspec::ResolvedProgramCall& call,
                                           const std::vector<OvValue>& operands) {
  if (operands.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose has an incomplete ABI signature");
  const auto& inDesc = call.operands[0];
  const auto& outDesc = call.results[0];
  if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      outDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      operands[0].get_element_type() != tokenStorage(inDesc.type) ||
      !operands[0].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose operand differs from its central descriptor");
  std::vector<LongType> permutation;
  bool foundPerm = false;
  for (const auto& attr : call.attributes) {
    if (attr.name == "permutation" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      permutation = attr.integers;
      foundPerm = true;
      break;
    }
  }
  if (!foundPerm) THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose is missing its central permutation");
  if (permutation.empty()) {
    if (!inDesc.shape.empty() || !outDesc.shape.empty())
      THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose received an empty permutation for a non-scalar tensor");
    return {operands[0]};
  }
  if (permutation.size() != inDesc.shape.size())
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose permutation rank differs from input rank");
  const OvValue result = transposeTo(operands[0], std::vector<int64_t>(permutation.begin(), permutation.end()));
  if (result.get_element_type() != tokenStorage(outDesc.type) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Transpose result differs from its central descriptor");
  return {result};
}

std::vector<OvValue> openVinoConcatLayout(const kernelspec::ResolvedProgramCall& call,
                                          const std::vector<OvValue>& operands) {
  if (operands.empty() || operands.size() != call.operands.size() || call.results.size() != 1)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Concat has an incomplete ABI signature");
  const auto& outDesc = call.results[0];
  if (outDesc.quantFormat != kernelspec::QuantFormat::NONE)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Concat does not support quantized results");
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto& inDesc = call.operands[i];
    if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
        operands[i].get_element_type() != tokenStorage(inDesc.type) ||
        !operands[i].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
      THROW_EXCEPTION("OpenVINO LAYOUT/1 Concat operand differs from its central descriptor");
  }
  LongType axis = -1;
  bool foundAxis = false;
  for (const auto& attr : call.attributes) {
    if (attr.name == "axis" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
        attr.integers.size() == 1) {
      axis = attr.integers[0];
      foundAxis = true;
      break;
    }
  }
  if (!foundAxis || axis < 0 || axis >= static_cast<LongType>(outDesc.shape.size()))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Concat has a missing or out-of-range central axis");
  ov::OutputVector ovInputs;
  ovInputs.reserve(operands.size());
  for (size_t i = 0; i < operands.size(); ++i) {
    // concat.cpp / LayoutContract.cpp: a rank-0 scalar input joins a rank-1 concat as a length-1 vector.
    if (call.operands[i].shape.empty() && outDesc.shape.size() == 1) {
      ovInputs.push_back(reshapeTo(operands[i], {1}));
    } else {
      ovInputs.push_back(operands[i]);
    }
  }
  const OvValue result = std::make_shared<ov::op::v0::Concat>(ovInputs, static_cast<int64_t>(axis))->output(0);
  if (result.get_element_type() != tokenStorage(outDesc.type) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Concat result differs from its central descriptor");
  return {result};
}

std::vector<OvValue> openVinoReshapeLayout(const kernelspec::ResolvedProgramCall& call,
                                           const std::vector<OvValue>& operands) {
  if (operands.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Reshape has an incomplete ABI signature");
  const auto& inDesc = call.operands[0];
  const auto& outDesc = call.results[0];
  if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      outDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      operands[0].get_element_type() != tokenStorage(inDesc.type) ||
      !operands[0].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Reshape operand differs from its central descriptor");
  for (const auto& attr : call.attributes) {
    if (attr.name == "fortran_order_flatten" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
        !attr.integers.empty() && attr.integers[0] != 0)
      THROW_EXCEPTION("OpenVINO LAYOUT/1 Reshape does not handle Fortran-order flatten");
  }
  bool anyLiteralZero = false;
  for (LongType d : outDesc.shape) {
    if (d == 0) {
      anyLiteralZero = true;
      break;
    }
  }
  const OvValue result =
      anyLiteralZero
          ? std::make_shared<ov::op::v1::Reshape>(operands[0], i32VectorConstant(outDesc.shape), false)->output(0)
          : reshapeTo(operands[0], outDesc.shape);
  if (result.get_element_type() != tokenStorage(outDesc.type) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Reshape result differs from its central descriptor");
  return {result};
}

OvValue ovPadScalarConstant(DataType storage, double val) {
  switch (storage) {
    case DataType::FLOAT32:
      return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {static_cast<float>(val)})->output(0);
    case DataType::HALF:
      return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {ov::float16(static_cast<float>(val))})
          ->output(0);
    case DataType::BFLOAT16:
      return ov::op::v0::Constant::create(ov::element::bf16, ov::Shape{}, {ov::bfloat16(static_cast<float>(val))})
          ->output(0);
    case DataType::INT32:
      return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {static_cast<int32_t>(static_cast<int64_t>(val))})
          ->output(0);
    case DataType::INT16:
      return ov::op::v0::Constant::create(ov::element::i16, ov::Shape{}, {static_cast<int16_t>(static_cast<int64_t>(val))})
          ->output(0);
    case DataType::UINT16:
      return ov::op::v0::Constant::create(ov::element::u16, ov::Shape{}, {static_cast<uint16_t>(static_cast<int64_t>(val))})
          ->output(0);
    case DataType::INT8:
      return ov::op::v0::Constant::create(ov::element::i8, ov::Shape{}, {static_cast<int8_t>(static_cast<int64_t>(val))})
          ->output(0);
    case DataType::UINT8:
      return ov::op::v0::Constant::create(ov::element::u8, ov::Shape{}, {static_cast<uint8_t>(static_cast<int64_t>(val))})
          ->output(0);
    case DataType::BOOL:
      return ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {val != 0.0})->output(0);
    default:
      THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad received an unsupported storage type");
  }
}

std::vector<OvValue> openVinoPadLayout(const kernelspec::ResolvedProgramCall& call,
                                       const std::vector<OvValue>& operands) {
  if (operands.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad has an incomplete ABI signature");
  const auto& inDesc = call.operands[0];
  const auto& outDesc = call.results[0];
  if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      outDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      operands[0].get_element_type() != tokenStorage(inDesc.type) ||
      !operands[0].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad operand differs from its central descriptor");

  std::vector<LongType> paddings;
  bool foundPaddings = false;
  LongType padMode = -1;
  double padConstant = 0.0;
  LongType padValueInput = -1;
  LongType padLinear = 0;
  for (const auto& attr : call.attributes) {
    if (attr.name == "paddings" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      paddings = attr.integers;
      foundPaddings = true;
    } else if (attr.name == "pad_mode" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
               attr.integers.size() == 1) {
      padMode = attr.integers[0];
    } else if (attr.name == "pad_constant" && attr.kind == kernelspec::ProgramAttribute::Kind::REALS &&
               attr.reals.size() == 1) {
      padConstant = attr.reals[0];
    } else if (attr.name == "pad_value_input" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
               attr.integers.size() == 1) {
      padValueInput = attr.integers[0];
    } else if (attr.name == "pad_linear" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
               attr.integers.size() == 1) {
      padLinear = attr.integers[0];
    }
  }
  if (!foundPaddings || padMode != static_cast<LongType>(kernelspec::LayoutBoundaryRule::CONSTANT) ||
      padValueInput != -1 || padLinear != 0)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad received unsupported pad attributes");

  const size_t rank = inDesc.shape.size();
  if (paddings.size() != 2 * rank)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad paddings length differs from 2 * rank");

  bool anyInZero = false;
  for (LongType d : inDesc.shape)
    if (d == 0) anyInZero = true;
  bool anyOutZero = false;
  for (LongType d : outDesc.shape)
    if (d == 0) anyOutZero = true;

  OvValue result;
  if (anyOutZero) {
    result = ov::op::v0::Constant::create(tokenStorage(outDesc.type), ovShape(outDesc.shape), std::vector<int64_t>{})
                 ->output(0);
  } else if (rank == 0) {
    result = operands[0];
  } else if (anyInZero) {
    const OvValue padVal = ovPadScalarConstant(inDesc.type, padConstant);
    result = std::make_shared<ov::op::v3::Broadcast>(padVal, i32VectorConstant(outDesc.shape),
                                                     ov::op::BroadcastType::NUMPY)
                 ->output(0);
  } else {
    std::vector<LongType> padsBegin(rank);
    std::vector<LongType> padsEnd(rank);
    bool allZeroPad = true;
    for (size_t d = 0; d < rank; ++d) {
      padsBegin[d] = paddings[2 * d];
      padsEnd[d] = paddings[2 * d + 1];
      if (padsBegin[d] < 0 || padsEnd[d] < 0)
        THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad received negative padding");
      if (padsBegin[d] != 0 || padsEnd[d] != 0) allZeroPad = false;
    }
    if (allZeroPad) {
      result = operands[0];
    } else {
      const OvValue padVal = ovPadScalarConstant(inDesc.type, padConstant);
      result = std::make_shared<ov::op::v12::Pad>(operands[0], i32VectorConstant(padsBegin),
                                                  i32VectorConstant(padsEnd), padVal, ov::op::PadMode::CONSTANT)
                   ->output(0);
    }
  }
  if (result.get_element_type() != tokenStorage(outDesc.type) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Pad result differs from its central descriptor");
  return {result};
}

std::vector<OvValue> openVinoSliceLayout(const kernelspec::ResolvedProgramCall& call,
                                         const std::vector<OvValue>& operands) {
  if (operands.size() != 1 || call.operands.size() != 1 || call.results.size() != 1)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Slice has an incomplete ABI signature");
  const auto& inDesc = call.operands[0];
  const auto& outDesc = call.results[0];
  if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      outDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      operands[0].get_element_type() != tokenStorage(inDesc.type) ||
      !operands[0].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Slice operand differs from its central descriptor");

  std::vector<LongType> sliceBegin, sliceEnd, sliceStride;
  bool foundBegin = false, foundEnd = false, foundStride = false;
  for (const auto& attr : call.attributes) {
    if (attr.name == "slice_begin" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      sliceBegin = attr.integers;
      foundBegin = true;
    } else if (attr.name == "slice_end" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      sliceEnd = attr.integers;
      foundEnd = true;
    } else if (attr.name == "slice_stride" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      sliceStride = attr.integers;
      foundStride = true;
    }
  }
  const size_t rank = inDesc.shape.size();
  if (!foundBegin || !foundEnd || !foundStride || sliceBegin.size() != rank || sliceEnd.size() != rank ||
      sliceStride.size() != rank)
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Slice is missing resolved slice window attributes");

  bool anyOutZero = false;
  for (LongType d : outDesc.shape)
    if (d == 0) anyOutZero = true;

  OvValue result;
  if (anyOutZero) {
    result = ov::op::v0::Constant::create(tokenStorage(outDesc.type), ovShape(outDesc.shape), std::vector<int64_t>{})
                 ->output(0);
  } else if (rank == 0) {
    result = outDesc.shape.empty() ? operands[0] : reshapeTo(operands[0], outDesc.shape);
  } else {
    bool isIdentity = true;
    std::vector<int32_t> starts(rank), stops(rank), steps(rank), axes(rank);
    for (size_t d = 0; d < rank; ++d) {
      const LongType beg = sliceBegin[d];
      const LongType end = sliceEnd[d];
      const LongType stp = sliceStride[d];
      if (stp == 0) THROW_EXCEPTION("OpenVINO LAYOUT/1 Slice received zero stride");
      if (beg != 0 || end != inDesc.shape[d] || stp != 1) isIdentity = false;
      starts[d] = static_cast<int32_t>(beg);
      steps[d] = static_cast<int32_t>(stp);
      // In LayoutContract, negative stride with end < 0 walks through index 0 inclusive.
      // OpenVINO v8::Slice treats stop = -1 as dim - 1, so pass INT32_MIN to clamp below 0.
      stops[d] = (stp < 0 && end < 0) ? std::numeric_limits<int32_t>::min() : static_cast<int32_t>(end);
      axes[d] = static_cast<int32_t>(d);
    }
    OvValue sliced = isIdentity
                         ? operands[0]
                         : std::make_shared<ov::op::v8::Slice>(operands[0], i32VectorConstant(starts),
                                                               i32VectorConstant(stops), i32VectorConstant(steps),
                                                               i32VectorConstant(axes))
                               ->output(0);
    result = sliced.get_partial_shape() == ov::PartialShape(ovShape(outDesc.shape))
                 ? sliced
                 : reshapeTo(sliced, outDesc.shape);
  }
  if (result.get_element_type() != tokenStorage(outDesc.type) ||
      !result.get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 Slice result differs from its central descriptor");
  return {result};
}

std::vector<OvValue> openVinoSplitLayout(const kernelspec::ResolvedProgramCall& call,
                                         const std::vector<OvValue>& operands) {
  if (operands.size() != 1 || call.operands.size() != 1 || call.results.empty())
    THROW_EXCEPTION("OpenVINO LAYOUT/1 VariadicSplit has an incomplete ABI signature");
  const auto& inDesc = call.operands[0];
  if (inDesc.quantFormat != kernelspec::QuantFormat::NONE ||
      operands[0].get_element_type() != tokenStorage(inDesc.type) ||
      !operands[0].get_partial_shape().compatible(ov::PartialShape(ovShape(inDesc.shape))))
    THROW_EXCEPTION("OpenVINO LAYOUT/1 VariadicSplit operand differs from its central descriptor");

  LongType axis = -1;
  bool foundAxis = false;
  std::vector<LongType> chunkExtents;
  bool foundChunks = false;
  for (const auto& attr : call.attributes) {
    if (attr.name == "axis" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS &&
        attr.integers.size() == 1) {
      axis = attr.integers[0];
      foundAxis = true;
    } else if (attr.name == "chunk_extents" && attr.kind == kernelspec::ProgramAttribute::Kind::INTEGERS) {
      chunkExtents = attr.integers;
      foundChunks = true;
    }
  }
  if (!foundAxis || !foundChunks || axis < 0 || axis >= static_cast<LongType>(inDesc.shape.size()) ||
      chunkExtents.size() != call.results.size())
    THROW_EXCEPTION("OpenVINO LAYOUT/1 VariadicSplit is missing valid axis/chunk_extents attributes");

  bool anyInZero = false;
  for (LongType d : inDesc.shape)
    if (d == 0) anyInZero = true;

  std::vector<OvValue> results;
  results.reserve(call.results.size());
  if (anyInZero) {
    for (const auto& outDesc : call.results) {
      results.push_back(
          ov::op::v0::Constant::create(tokenStorage(outDesc.type), ovShape(outDesc.shape), std::vector<int64_t>{})
              ->output(0));
    }
  } else if (call.results.size() == 1) {
    const auto& outDesc = call.results[0];
    OvValue r = operands[0];
    if (r.get_partial_shape() != ov::PartialShape(ovShape(outDesc.shape))) r = reshapeTo(r, outDesc.shape);
    results.push_back(r);
  } else {
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(
        operands[0], i32Constant(static_cast<int32_t>(axis)), i32VectorConstant(chunkExtents));
    for (size_t i = 0; i < call.results.size(); ++i) {
      const auto& outDesc = call.results[i];
      bool anyOutZero = false;
      for (LongType d : outDesc.shape)
        if (d == 0) anyOutZero = true;
      OvValue r = anyOutZero
                      ? ov::op::v0::Constant::create(tokenStorage(outDesc.type), ovShape(outDesc.shape),
                                                     std::vector<int64_t>{})
                            ->output(0)
                      : split->output(i);
      if (!anyOutZero && r.get_partial_shape() != ov::PartialShape(ovShape(outDesc.shape))) {
        r = reshapeTo(r, outDesc.shape);
      }
      results.push_back(r);
    }
  }
  for (size_t i = 0; i < call.results.size(); ++i) {
    const auto& outDesc = call.results[i];
    if (outDesc.quantFormat != kernelspec::QuantFormat::NONE ||
        results[i].get_element_type() != tokenStorage(outDesc.type) ||
        !results[i].get_partial_shape().compatible(ov::PartialShape(ovShape(outDesc.shape))))
      THROW_EXCEPTION("OpenVINO LAYOUT/1 VariadicSplit result differs from its central descriptor");
  }
  return results;
}

std::vector<OpenVinoExprLane::Value> OpenVinoExprLane::emitMappedCall(
    const kernelspec::ResolvedProgramCall& call, const std::vector<Value>& operands) {
  if (call.route == kernelspec::ProgramRoute::TRANSLATE && call.api == "openvino.static_view")
    return openVinoStaticView(call, operands);
  if (call.route == kernelspec::ProgramRoute::TRANSLATE && call.api == "openvino.window")
    return openVinoWindowRegion(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "TopK")
    return openVinoOrderRegion(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "Transpose")
    return openVinoPermuteLayout(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "Concat")
    return openVinoConcatLayout(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "Reshape")
    return openVinoReshapeLayout(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "Pad")
    return openVinoPadLayout(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "Slice")
    return openVinoSliceLayout(call, operands);
  if (call.route == kernelspec::ProgramRoute::DELEGATE && call.api == "openvino.opset" && call.entry == "VariadicSplit")
    return openVinoSplitLayout(call, operands);
  if (call.route != kernelspec::ProgramRoute::DELEGATE || call.api != "openvino.opset" ||
      call.operands.size() != operands.size())
    THROW_EXCEPTION("OpenVINO mapped call has no complete delegated API signature");
  const auto& opsets = ov::get_available_opsets();
  const auto opset = opsets.find("opset" + std::to_string(call.revision));
  if (opset == opsets.end()) THROW_EXCEPTION("OpenVINO mapped opset is not installed");
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto& descriptor = call.operands[i];
    const ov::Shape shape(descriptor.shape.begin(), descriptor.shape.end());
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        operands[i].get_element_type() != tokenStorage(descriptor.type) ||
        !operands[i].get_partial_shape().compatible(ov::PartialShape(shape)))
      THROW_EXCEPTION("OpenVINO mapped operand differs from its central primitive descriptor");
  }
  std::shared_ptr<ov::Node> node(opset->second().create(call.entry));
  if (!node) THROW_EXCEPTION("OpenVINO mapped API entry is not installed");
  node->set_arguments(operands);
  OpenVinoApiAttributes attributes(call.attributes);
  if (!node->visit_attributes(attributes)) THROW_EXCEPTION("OpenVINO mapped API rejected its attributes");
  attributes.finish();
  node->validate_and_infer_types();
  if (node->get_output_size() != call.results.size() || call.outputs.size() != call.results.size())
    THROW_EXCEPTION("OpenVINO mapped API result arity differs from the central signature");
  std::vector<Value> results;
  for (size_t i = 0; i < call.results.size(); ++i) {
    const auto& descriptor = call.results[i];
    const ov::Shape shape(descriptor.shape.begin(), descriptor.shape.end());
    if (descriptor.quantFormat != kernelspec::QuantFormat::NONE ||
        node->get_output_element_type(i) != tokenStorage(descriptor.type) ||
        !node->get_output_partial_shape(i).compatible(ov::PartialShape(shape)))
      THROW_EXCEPTION("OpenVINO mapped API result differs from its central primitive descriptor");
    results.push_back(node->output(i));
  }
  return results;
}

// OpenVINO holds each lane value as a whole ov::Output<ov::Node> tensor (a
// graph-builder lane), never one position/row per invocation, so the
// presented templates (emitReduce/emitNorm/emitContract/emitKernelExprMap)
// run, not the streamed ones -- KernelTemplates.h's LaneTableTraits::wholeSpace.
// DELEGATION (LaneKind.h, ADR-0184): the OpenVINO opset is the vendor op list
// (openVinoExprTable / openVinoTensorTable, sealed with delegatingVendorOps())
// and the lane only translates the centrally resolved calls onto it. It hosts
// no native region, so `nativeRegions` stays null: a slot the list does not
// take is declined here and the central dispatcher runs it on another lane or
// as the native op between segments.
const kernelspec::KernelLane<OpenVinoExprLane>& openVinoKernelLane() {
  static const kernelspec::KernelLane<OpenVinoExprLane> lane{
      openVinoExprTable(), openVinoTensorTable(),
      // OpenVinoGraphBackend's planning policy sizes data-dependent extents
      // (supportsDataDependentExtents, DynamicOutputResizer).
      // HOST_CHUNKS: the association a SUM folds in is the CPU oracle's host
      // chunk order, which tokenReduce reproduces in-program
      // (OpenVinoExprLane::kFoldsChunksInProgram). loneRangesProfitable: the
      // island runs the plugin's own kernels, so a lone op keeps its placement
      // here instead of meeting ADR-0142's host-chunk floor.
      kernelspec::LaneTableTraits{/*wholeSpace=*/true, kernelspec::LaneFoldOrder::HOST_CHUNKS}
          .profitableOnLoneRanges()
          .declared(kernelspec::LaneKind::DELEGATION)
          .sizingDataDependentExtents()
          // openVinoStorageRetype (StorageBitcastOp) retypes a value inside
          // one island, bit-exact; the pairs it cannot express decline there
          // with their reason.
          .retypingStorageViewsInRange()
          // SEPARATE: the plugin's own FMA routes are switched off on every
          // float MUL/ADD/SUB this lane emits (emitOpenVinoNodePolicy ->
          // ov::disable_fp_contract, honored by the pinned no-contraction
          // patch, patch_openvino.cmake), so each primitive rounds on its own
          // as the native CPU build does.
          .withFmaPolicy(kernelspec::NativeFmaPolicy::SEPARATE)
          // The plugin runs no 8-byte Eltwise (admitOpenVinoNodePolicy), so index
          // arithmetic over an 8-byte control would be declined. A guarded control
          // (matrix_band_part's tensor bounds) is exact in INT32 once the host has
          // checked its guard, and OpenVinoGraphBackend::runIsland feeds it from the
          // array's host value as that normalized INT32 on every call (negative ->
          // -1, otherwise the value): the island reads it as an INT32 Parameter.
          .takingGuardNormalizedInt32Controls()
          // The position region an expanded OFFSET / BELOW enters: bindTypes
          // binds INT32 and INT64 compute (integralComputeType) over any storage
          // it holds. Whether the region's walk is then admitted here is the walk's
          // own expression admission (no 8-byte Eltwise), not this binding.
          .withIndexRegionTypes({DataType::INT32, DataType::INT64})
          // emitDispatch expands KernelStages::loops via stageLaunchOrder with wholeSpaceScratch rebind.
          .runningStageLoops()
          // EXP's leaf runs jit_exp_emitter between expf's special points (kexprExpLeaf), and TANH runs oneDNN's
          // tanh_compute_vector_fwd (measured maxUlp=2 at FLOAT, 0 at HALF/BFLOAT16, 0 special-value diffs): both are
          // declared under OPENVINO_JIT in TranscendentalUlpBounds.h.
          .withTranscendentalEvaluator(kernelspec::TranscendentalEvaluator::OPENVINO_JIT,
                                       {ExprOp::EXP, ExprOp::TANH}),
      openVinoApiMappings()};
  return lane;
}

const bool kOpenVinoLaneTablesRegistered =
    kernelspec::registerLaneTables<OpenVinoExprLane>(kernelspec::kEngineOpenVino, &openVinoKernelLane);

// ── Vendor fusion rules (ADR-0184 decision 2: lowering owns vendor fusion) ─────────────────────────────────────
//
// A fused opset op is not a vendor primitive: it is the library's own fusion of primitives the central program already
// names. The lane's tables (openVinoExprTable / openVinoTensorTable) therefore list primitives only, and a fusion is a
// rule applied here, after the central emission of a dispatch (emitOpenVinoKernel -> applyOpenVinoFusionRules). A rule
// reads the contract the dispatch is driven by, never a row, and the composition the lane's own tokens emitted stays
// the semantic definition: a dispatch no rule takes runs as that composition. Admission is the composition's
// (openVinoDispatchRejection answers admitDispatch alone); a rule only restates an admitted composition.
//
//   SDPA   the central whole-tensor attention composition (AttentionWholeTemplates.h: Q.K^T contraction, scale, key
//          exclusion, max / mass passes, P.V contraction) of a dispatch whose AttentionContract the opset's
//          ScaledDotProductAttention realizes whole: ov::op::v13::ScaledDotProductAttention (confirmed against the
//          installed openvino/op/scaled_dot_product_attention.hpp, its reference kernel and shape-inference header, and
//          the PyTorch frontend's own GQA decomposition, all read from this build's vendored openvino-2026.0.0
//          sources). The fused op evaluates the softmax's exp and its row reductions in the plugin's own order, so its
//          result is bound-close to native, never bit-identical (AttentionRegionMapping.h states the same for every
//          vendor SDPA); the contracts a rule takes are the ones the lane's pre-ADR-0184 mapping took, and the parity
//          test compares them within that bound.
//
// v1 scope (ADR-0141): storage is FLOAT32, or BFLOAT16/HALF when the
// dispatch's own output is already that type and openVinoIsaComputes (this
// file's wrapper over kernelspec::oneDnnIsaComputes, the same single-sourced
// CPU-ISA predicate the oneDNN Graph lane's own SDPA path gates 16-bit
// compute with) admits it on this host -- v13::ScaledDotProductAttention's
// own validate_and_infer_types (scaled_dot_product_attention.cpp) merges
// every real-valued input to one element type ("Mixed input types are not
// supported"), so mask/scale are built in that same resolved storage type
// below rather than a separate TypeCast; see AttentionContract.h's
// attentionNormalizeBeforePv headroom analysis for why storage ==
// accumulator here has no separate accumulator-exactness case to prove. No
// dualBuffer/gguf KV-cache concatenation (needs an extra Concat this
// lowering does not build); no window (the row-relative band needs its own
// masking proof); no additive bias (the "first seqK columns apply" slice and
// the rank-2/3/4 normalization need their own proof). Plain or causal
// (optionally GQA, qHeads an exact multiple of kvHeads) self/cross attention
// is the subset the rule fuses; every other contract keeps its composition.
//
// ADR-0159 B7: the contract ladder is the central
// kernelspec::attentionProfileRejection (AttentionVendorProfile.h) over
// dispatch.attention; this lane states only its profile, where its lowering
// differs from the central defaults (supportsCausal=true: an explicit additive
// mask).
//
// Empty when the SDPA rule takes `dispatch`, otherwise why it does not (the dispatch keeps its composition).
std::string openVinoSdpaFusionRejection(const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::ATTENTION)
    return "the dispatch is not an attention composition";
  // A projection-bearing row's Q/K/V are the raw pre-projection operands (AttentionContract.h `projected`); the fused
  // op reads head-split operands, so that composition (Wq/Wk/Wv/Wo around the attention core) is not what it states.
  if (dispatch.attention.projected)
    return "a projection-bearing attention (Wq/Wk/Wv/Wo) is a composition the fused op does not state";
  if (dispatch.attention.valueDim <= 0) return "a non-positive attention value extent has no SDPA shape";
  DataType storage = DataType::FLOAT32;
  if (!dispatch.slot.outputs.empty()) {
    const DataType outType = dispatch.slot.outputs.front().type;
    if ((outType == DataType::BFLOAT16 || outType == DataType::HALF) && openVinoIsaComputes(outType))
      storage = outType;
  }
  const kernelspec::AttentionVendorProfile profile{/*supportsCausal=*/true,   /*supportsDualBuffer=*/false,
                                                    /*supportsGguf=*/false,   /*supportsNonBshd=*/false,
                                                    /*supportsWindow=*/false, /*supportsBias=*/false,
                                                    /*storageType=*/storage};
  return kernelspec::attentionProfileRejection(dispatch, profile);
}

// The SDPA rule's declared vendor edge (VendorEdgeFacts.h; ruling 68496f6a: the fused op stays the vendor op). The
// fused op's softmax evaluates exp(s - rowMax) along each query row, so a row whose FLOAT32 score maximum is +inf
// (scale * q . k overflowing, or an infinite operand) evaluates exp(+inf - +inf) = NaN at that key and every output of
// the row is NaN, where native's OnlineSoftmaxTemplates.h weighs the max key 1 (score == rowMax == +inf). Measured:
// KernelPrimitiveConformanceTest#emissionDefectRegression OPENVINO/flash_attention/FLOAT and
// grouped_query_attention/FLOAT, 5/64 elements NaN where native is finite. A row reaches the rule when a dispatch of
// it is a forward attention composition: the FUSED_ATTENTION category with the forward ABI and no projection
// (openVinoSdpaFusionRejection refuses a projected one). Which dispatches the rule takes stays the contract's.
bool openVinoSdpaReachesRow(const kernelspec::KernelSpec& row) {
  return row.category == kernelspec::KernelCategory::FUSED_ATTENTION && row.attentionArgs.present &&
         !row.attentionArgs.backward && row.attentionArgs.projectionInput < 0;
}

const bool kOpenVinoSdpaVendorEdgesRegistered = kernelspec::registerLaneFusionEdges(kernelspec::LaneFusionEdges{
    kernelspec::kEngineOpenVino, "SDPA", &openVinoSdpaReachesRow,
    {kernelspec::vendorEdgeOn(kernelspec::VendorEdgeOperand::ROW_MAX,
                              kernelspec::vendorEdge(kernelspec::VendorEdgeKind::NONFINITE_ROW_MAX,
                                                     "ov_v13_sdpa_softmax_exp_inf_minus_inf_measured_kpc_float"))}});

// Builds the real ov::op::v13::ScaledDotProductAttention node for a dispatch
// openVinoSdpaFusionRejection admitted (""). Q/K/V arrive [B, S, H*D]
// (AttentionContract's qIsBSHD/kIsBSHD convention -- rank 3, heads folded into the
// last axis); reshaped to [B,S,H,D] (a pure relabel, reshapeTo) then transposed to
// [B,H,S,D] (a real permutation, matching SDPA's own reference kernel layout and
// OpenVINO's PyTorch frontend's translate_scaled_dot_product_attention_common).
// GQA (qHeads a multiple of kvHeads) reshapes/unsqueezes exactly as that same
// frontend's own decompose_gqa does (scaled_dot_product_attention.cpp), except
// every shape here is a build-time-static int from the contract already, so none
// of its ShapeOf/Divide/Concat dynamic-shape arithmetic is needed -- a literal
// target Constant suffices. Causal masking is folded into an explicit additive
// mask input rather than the node's own `causal` attribute: that attribute's
// reference semantics (ov::reference::helpers::create_causal_attention_mask)
// assume query row i aligns with key column i, which only matches
// AttentionContract's right-aligned rule (row r sees keys up to
// r + max(seqK-seqQ,0)) when seqQ == seqK; building the band explicitly handles
// every admitted seqQ/seqK pair the same way, so this always passes causal=false
// to the node itself.
OvValue emitOpenVinoSdpa(const kernelspec::RowDispatch& dispatch, const std::vector<OvValue>& inputs) {
  const kernelspec::AttentionContract& c = dispatch.attention;
  const int qOrdinal = kernelspec::dispatchInputOf(dispatch, c.qSrc);
  const int kOrdinal = kernelspec::dispatchInputOf(dispatch, c.kSrc);
  const int vOrdinal = kernelspec::dispatchInputOf(dispatch, c.vSrc);
  const OvValue& qFlat = inputs.at(static_cast<size_t>(qOrdinal));
  const OvValue& kFlat = inputs.at(static_cast<size_t>(kOrdinal));
  const OvValue& vFlat = inputs.at(static_cast<size_t>(vOrdinal));
  // openVinoSdpaFusionRejection already proved every operand and the output
  // are exactly this one storage type (attentionProfileRejection's
  // storage-type checks), so mask/scale below are built in that same type --
  // the node's own validate_and_infer_types requires every real-valued input
  // to merge to one element type.
  const ov::element::Type elementType = tokenStorage(dispatch.slot.outputs.front().type);
  const LongType batch = static_cast<LongType>(c.batch), qHeads = static_cast<LongType>(c.qHeads),
                 kvHeads = static_cast<LongType>(c.kvHeads), seqQ = static_cast<LongType>(c.seqQ),
                 seqK = static_cast<LongType>(c.seqK), headDim = static_cast<LongType>(c.headDim),
                 valueDim = static_cast<LongType>(c.valueDim), group = qHeads / kvHeads;

  // [B, S, H*D] -> [B, S, H, D] -> [B, H, S, D].
  const auto toBHSD = [&](const OvValue& bshd, LongType heads, LongType seq, LongType features) -> OvValue {
    const OvValue bshd4 = reshapeTo(bshd, {batch, seq, heads, features});
    return transposeTo(bshd4, {0, 2, 1, 3});
  };
  const OvValue qBHSD = toBHSD(qFlat, qHeads, seqQ, headDim);
  const OvValue kBHSD = toBHSD(kFlat, kvHeads, seqK, headDim);
  const OvValue vBHSD = toBHSD(vFlat, kvHeads, seqK, valueDim);

  // GQA: [B,Hq,L,D] -> [B,Hk,group,L,D]; [B,Hk,S,D] -> [B,Hk,1,S,D].
  OvValue qForSdpa = qBHSD, kForSdpa = kBHSD, vForSdpa = vBHSD;
  if (group != 1) {
    qForSdpa = reshapeTo(qBHSD, {batch, kvHeads, group, seqQ, headDim});
    kForSdpa = reshapeTo(kBHSD, {batch, kvHeads, 1, seqK, headDim});
    vForSdpa = reshapeTo(vBHSD, {batch, kvHeads, 1, seqK, valueDim});
  }

  // window == 0 is already required for admission; the mask is therefore either a
  // true no-op (full attention) or the plain right-aligned causal band, built
  // explicitly so it matches AttentionContract's rule for every seqQ/seqK pair.
  OvValue mask;
  if (!c.causal) {
    mask = ov::op::v0::Constant::create(elementType, ov::Shape{}, {0.0f})->output(0);
  } else {
    const LongType shift = std::max<LongType>(seqK - seqQ, 0);
    std::vector<float> band(static_cast<size_t>(seqQ * seqK));
    for (LongType r = 0; r < seqQ; ++r) {
      const LongType diag = std::min<LongType>(r + shift, seqK - 1);
      for (LongType col = 0; col < seqK; ++col)
        band[static_cast<size_t>(r * seqK + col)] = col <= diag ? 0.0f : -std::numeric_limits<float>::infinity();
    }
    mask = ov::op::v0::Constant::create(elementType, ov::Shape{static_cast<size_t>(seqQ), static_cast<size_t>(seqK)},
                                        band)
               ->output(0);
  }
  const OvValue scaleValue =
      ov::op::v0::Constant::create(elementType, ov::Shape{}, {static_cast<float>(c.scale)})->output(0);
  const OvValue sdpa =
      std::make_shared<ov::op::v13::ScaledDotProductAttention>(qForSdpa, kForSdpa, vForSdpa, mask, scaleValue,
                                                                /*causal=*/false)
          ->output(0);

  OvValue result = sdpa;
  if (group != 1) result = reshapeTo(sdpa, {batch, qHeads, seqQ, valueDim});
  // [B,Hq,L,D] -> [B,L,Hq,D] -> [B,L,Hq*D]: the inverse of toBHSD, matching the
  // output's own BSHD-flattened storage convention.
  const OvValue outBSHD = transposeTo(result, {0, 2, 1, 3});
  return reshapeTo(outBSHD, {batch, seqQ, qHeads * valueDim});
}

// The lane's vendor fusion rules, applied to the composition emitOpenVinoKernel has just emitted for `dispatch` over the
// streams `lane` holds. A rule replaces lane.kernelOutputs by the fused op's outputs only where it states the SAME
// outputs the composition produced (same element type, same static shape); every other dispatch keeps its composition,
// which stays the semantic definition (ADR-0184 decision 2). Returns whether a rule fired.
bool applyOpenVinoFusionRules(OpenVinoExprLane& lane, const kernelspec::RowDispatch& dispatch) {
  // SDPA: the fused op is built whole from the contract's static extents and writes the primary output only, so a
  // dispatch that also writes another output (present K/V, scores, logits) or reads an operand whose live shape may
  // differ from the contract's keeps its composition.
  if (dispatch.kind == kernelspec::RowProgramKind::ATTENTION) {
    if (dispatch.slot.outputs.size() != 1 || lane.kernelOutputs.size() != 1) return false;
    const kernelspec::AttentionContract& c = dispatch.attention;
    for (const int source : {c.qSrc, c.kSrc, c.vSrc}) {
      const int ordinal = kernelspec::dispatchInputOf(dispatch, source);
      if (ordinal < 0 || static_cast<size_t>(ordinal) >= lane.streams.size() ||
          shapeMayBeStale(lane.streams[static_cast<size_t>(ordinal)]))
        return false;
    }
    if (!openVinoSdpaFusionRejection(dispatch).empty()) return false;
    const OvValue composed = lane.kernelOutputs[0];
    if (!composed.get_partial_shape().is_static()) return false;
    const std::vector<LongType> composedShape = frameworkShape(composed);
    OvValue fused = emitOpenVinoSdpa(dispatch, lane.streams);
    if (fused.get_element_type() != composed.get_element_type()) return false;
    if (!fused.get_partial_shape().is_static()) return false;
    if (frameworkShape(fused) != composedShape) {
      // The fused op's [B, Sq, Hq * Dv] and a declared output of the same elements in another factoring are one
      // relabel apart (reshapeTo is a view, never a copy).
      if (ov::shape_size(fused.get_shape()) != ov::shape_size(composed.get_shape())) return false;
      fused = reshapeTo(fused, composedShape);
    }
    lane.kernelOutputs[0] = fused;
    // After the event's fixed text (OpenVinoAttentionParityTest matches it): the contract the fused op was built from,
    // which are the dispatch inputs Q, K and V are read from, the geometry, the FLOAT32 scale emitOpenVinoSdpa applies
    // and the causal band. A comparator folds each query row's FLOAT32 score maximum from these to apply the rule's
    // NONFINITE_ROW_MAX edge (kOpenVinoSdpaVendorEdgesRegistered; platform-tests' OpenVinoSdpaFusionEdge), never
    // re-deriving the contract from the op's arguments.
    const kernelspec::AttentionContract& stated = dispatch.attention;
    DSP_DIAG(COMPILE,
             "OpenVinoKernelExprLane: vendor fusion rule SDPA stated the attention composition of %s as "
             "ov::op::v13::ScaledDotProductAttention query=%d key=%d value=%d batch=%d qHeads=%d kvHeads=%d seqQ=%d "
             "seqK=%d headDim=%d valueDim=%d scale=%.9g causal=%d",
             dispatch.slot.opName.c_str(), kernelspec::dispatchInputOf(dispatch, stated.qSrc),
             kernelspec::dispatchInputOf(dispatch, stated.kSrc), kernelspec::dispatchInputOf(dispatch, stated.vSrc),
             stated.batch, stated.qHeads, stated.kvHeads, stated.seqQ, stated.seqK, stated.headDim, stated.valueDim,
             static_cast<double>(static_cast<float>(stated.scale)), stated.causal ? 1 : 0);
    return true;
  }
  return false;
}

std::shared_ptr<void> holdValue(OvValue value) {
  return std::shared_ptr<void>(new OvValue(std::move(value)), [](void* p) { delete static_cast<OvValue*>(p); });
}

}  // namespace

// The SDK this file compiles against is the pinned release whose opsets openVinoPinnedDeviceApis
// (VendorDeviceApis.h) lists: its newest opset header is opset16.hpp and no newer one exists. A
// different SDK stops the build here until kOpenVinoPinnedLatestOpset and these checks name its
// newest opset, so the canonical samples cannot drift from the SDK the lane is built with.
#if !__has_include(<openvino/opsets/opset16.hpp>) || __has_include(<openvino/opsets/opset17.hpp>)
#error "OpenVINO SDK opsets differ from kOpenVinoPinnedLatestOpset (VendorDeviceApis.h); update the pinned opset list"
#endif
static_assert(kernelspec::kOpenVinoPinnedLatestOpset == 16,
              "the opset16/opset17 header checks above must name kOpenVinoPinnedLatestOpset's opset");

// The registered device's list: the lane's own namespaces plus every opset of the SDK linked at run
// time. The canonical samples carry openVinoPinnedDeviceApis (VendorDeviceApis.h), the opsets of
// the pinned OpenVINO release, on every build: canonicalProfiles links no OpenVINO.
std::vector<kernelspec::DeviceApi> openVinoAvailableApis() {
  std::vector<kernelspec::DeviceApi> apis = kernelspec::openVinoLaneApis();
  for (const auto& opset : ov::get_available_opsets()) {
    if (opset.first.compare(0, 5, "opset") != 0) continue;
    const int revision = std::stoi(opset.first.substr(5));
    if (revision <= 0 || opset.first != "opset" + std::to_string(revision))
      THROW_EXCEPTION("OpenVINO SDK exposes a malformed opset revision");
    apis.push_back({"openvino.opset", revision});
  }
  return apis;
}

// Admission is the central composition's alone: admitDispatch walks the dispatch's program over this lane's tables,
// ATTENTION's included (the whole-tensor composition of AttentionWholeTemplates.h, which a projected row, an in-place KV
// cache or an aux output it cannot place declines with its reason). A vendor fusion rule (applyOpenVinoFusionRules)
// restates a composition admitted here and adds no admission of its own, so a row is admitted exactly when its
// composition builds. The plugin's INT32_MAX flat-index bound (requireOpenVinoIndexDomain) is enforced by the actual
// gather/scatter primitives (tensorizedGather, tensorizedScatterUnique, tokenTake) during both probeEmission and
// buildIsland, so non-gathering ops with >INT32_MAX outputs (such as distribution_uniform via POSITION_WORD) admit and
// build cleanly while gathers/scatters over >INT32_MAX sources decline identically at admission and build.
namespace {
bool buildProbeDispatchKey(const kernelspec::RowDispatch& d, std::string& keyOut);
}  // namespace

kernelspec::RouteVerdict openVinoDispatchRejection(const kernelspec::RowDispatch& dispatch) {
  if (kernelspec::probeDepth() == 0 && dispatch.slot.compilation.isDefault() && !DSP_DIAG_ENABLED(COMPILE)) {
    thread_local std::unordered_map<std::string, kernelspec::RouteVerdict> tlAdmitCache;
    std::string key;
    const bool hasKey = buildProbeDispatchKey(dispatch, key);
    if (hasKey) {
      const auto it = tlAdmitCache.find(key);
      if (it != tlAdmitCache.end()) {
        ++kernelspec::emissionAdmissionCount();
        return it->second;
      }
    }
    OpenVinoExprLane lane;
    kernelspec::RouteVerdict verdict = kernelspec::admitDispatch(lane, openVinoKernelLane(), dispatch);
    if (hasKey) {
      if (tlAdmitCache.size() >= 4096) tlAdmitCache.clear();
      tlAdmitCache.emplace(std::move(key), verdict);
    }
    return verdict;
  }
  OpenVinoExprLane lane;
  return kernelspec::admitDispatch(lane, openVinoKernelLane(), dispatch);
}

std::vector<int> openVinoGuardNormalizedControls(const kernelspec::RowDispatch& dispatch) {
  return kernelspec::guardNormalizedControlInputs(dispatch, openVinoKernelLane().traits);
}

bool openVinoOutputIsRounded(const kernelspec::RowDispatch& dispatch, size_t output) {
  if (output >= dispatch.slot.outputs.size()) return false;
  // ADR-0141 admission/build parity: holdsRoundedOutput's "computed wide,
  // rounded once at the island boundary" contract is only actually wired
  // into a MATMUL/CONTRACT dispatch's own emission -- RowDispatchTemplates.h
  // reads tables.tensors.laneOutputStorage(...) as the accumulator's stored
  // type there (the two laneOutputStorage call sites in this codebase are
  // both inside the CONTRACT branch). A MAP body -- every elementwise or
  // index-read row, products (mul_scalar) included -- always narrows its
  // root to the exact declared output storage inside the island
  // (MapTemplates.h's storedValue: "Each numeric output NARROWs once to its
  // storage"); that one narrow IS the single rounding holdsRoundedOutput
  // promises, identical to native's own static_cast<T>, so the lane's graph
  // node for a MAP output is never left as the wide value. Treating it as
  // "rounded" anyway makes the island-extension loop and the decline check
  // below expect an f32 Result that emission never produces (ADR-0141
  // admitted-but-build-failed), for a value that was already exact. Only a
  // contraction's output can legitimately be held wide here: an unstaged
  // MATMUL's, or a staged program's (MATMUL or ROW_GRAPH) output whose writer
  // is a plain GEMM part (kernelspec::row_dispatch::outputStoreOf, the same answer
  // admission's held-wide check reads). A staged output a row-call part,
  // REDUCE part or combine writes is narrowed inside the island like any MAP
  // output.
  if (kernelspec::row_dispatch::outputStoreOf(dispatch, output) == kernelspec::row_dispatch::OutputStore::NARROWED)
    return false;
  const auto& tensors = openVinoKernelLane().tensors;
  const DataType storage = dispatch.slot.outputs[output].type;
  if (tensors.holdsOutput(storage) || tensors.laneOutputStorage(storage) == storage) return false;
  // The central program holds the wide value, and an island is only ever built from that program.
  return true;
}

// A stage whose output has zero elements writes nothing (emitStage returns
// before its io.write; an empty range owns no output positions), so on this
// whole-space lane that output is still unbound after emitDispatch. Every such
// output is bound here to its typed empty Constant. The backend already carries
// an empty Result: a dummy output buffer, and no copy-back when actualElements
// is 0. ADR-0141 keeps empty outputs as device no-ops; this is how this lane
// holds one. Only outputs whose static extents are all known with a zero among
// them are bound. Any other unbound output still fails at its caller. Called
// after emitDispatch by both the real build and probeEmission, so admission and
// build agree (the probe key is extent-blind).
void bindEmptyOutputs(OpenVinoExprLane& lane, const kernelspec::RowDispatch& dispatch) {
  for (size_t k = 0; k < lane.kernelOutputs.size() && k < dispatch.slot.outputs.size(); ++k) {
    if (lane.kernelOutputs[k].get_node_shared_ptr()) continue;
    const auto& output = dispatch.slot.outputs[k];
    bool known = true, empty = false;
    for (LongType extent : output.shape) {
      if (extent < 0) known = false;
      if (extent == 0) empty = true;
    }
    if (known && empty) lane.kernelOutputs[k] = lane.tensorizedEmptyValue(output.shape, output.type);
  }
}

namespace {
// A stream is its operand's stored value in the operand's declared storage
// type: the tensor table holds HALF inputs (holdsInputs) and every template
// reads a stream as that type. On a host without a native FP16 ISA the
// backend binds a HALF array as an f32 Parameter that runIsland fills with
// the exact widening (OpenVinoGraphBackend::islandParameterElementOf), so a
// program that forwards stored values without arithmetic -- a same-type
// cast, assign, identity, a scatter's untouched elements, a static view --
// handed that f32 reading to a HALF output or a typed vendor call: "narrow
// dtype f16 from graph type f32" and "static-view binding differs from its
// central descriptors" on an admitted island. Present the operand as HALF.
// Every element is the image of a HALF value, so this Convert rounds
// nothing. The island build (emitOpenVinoDispatch) and the emission probe
// (OpenVinoExprLane::probeEmission) present every slot operand through it.
OvValue presentedOpenVinoStream(OvValue stream, DataType declared) {
  if (declared == DataType::HALF && stream.get_element_type() == ov::element::f32) {
    OpenVinoRealConversionLane storage;
    return storage.convert(stream, DataType::FLOAT32, DataType::HALF);
  }
  return stream;
}

// The one emission of a central dispatch over the operand streams `lane`
// holds. The island build (emitOpenVinoDispatch) and the emission probe
// (OpenVinoExprLane::probeEmission) both emit through it, so the model the
// probe compiles holds what an island build of the row holds: the
// reduction's collapsed axes, every stage of the dispatch, the empty
// outputs, and the Snippets register-pressure cuts and neighbour fence on
// the slot's own nodes (markOpenVinoRegisterPressureCuts,
// fenceOpenVinoSlotFromNeighbors), or for an uncut slot its fusion group
// (assignOpenVinoFusionGroup). A probe that emitted the slot without
// those cuts asked compile_model about a graph no build hands it: OpenVINO's
// snippets allocator refused the long compositions (elu, sigmoid, tanh, the
// exp/expm1/erf families) with "Can't allocate registers for a snippet"
// (assign_registers.cpp:190), the overflow the cuts exist to prevent, and the
// census reported rows every island build compiles as emission defects
// (ADR-0141: admission must equal build). Returns the number of
// register-pressure cuts.
// Reusable BACKEND diagnostic: the slot's emitted ov::Node graph as the Snippets tokenizer receives it, one event per
// node, producers first -- its type, element type and shape, its operands (#k: the slot's k-th node, B: a boundary
// value, C: a Constant), its Snippets fusion group (ov::SnippetsFusionGroup, "-" when none) and whether it is kept
// out of every Snippets subgraph (rt_info "SnippetsNodeType", set only by mark_snippets_fusion_boundary here). The
// plugin's runtime model (OpenVinoGraphBackend.cpp's logOpenVinoRuntimeModel) shows how many bodies the tokenizer
// made; this shows what it made them from, so its merge decisions (I/O register cap, cycle check, fusion groups) can
// be replayed against the graph. Costs nothing when BACKEND diagnostics are off.
void logOpenVinoSlotGraph(const std::vector<OvValue>& boundary, const std::vector<OvValue>& outputs,
                          const std::string& slotName) {
  if (!DSP_DIAG_ENABLED(BACKEND)) return;
  namespace sweep = openvino_register_sweep;
  sweep::NodeSet boundaryNodes;
  for (const OvValue& value : boundary) boundaryNodes.insert(value.get_node());
  const std::vector<const ov::Node*> nodes = sweep::slotNodes(boundaryNodes, outputs);
  std::unordered_map<const ov::Node*, size_t> index;
  for (size_t i = 0; i < nodes.size(); ++i) index.emplace(nodes[i], i);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const ov::Node* node = nodes[i];
    std::string operands;
    for (size_t k = 0; k < node->get_input_size(); ++k) {
      const ov::Node* producer = node->get_input_node_ptr(k);
      if (!operands.empty()) operands += ",";
      const auto at = index.find(producer);
      if (at != index.end()) {
        operands += "#" + std::to_string(at->second);
      } else if (ov::is_type<ov::op::v0::Constant>(producer)) {
        operands += "C" + producer->get_output_partial_shape(0).to_string();
      } else {
        operands += "B:" + producer->get_friendly_name();
      }
    }
    int64_t group = 0;
    const std::string groupText = ov::snippets_fusion_group(*node, group) ? std::to_string(group) : std::string("-");
    const bool skipped = node->get_rt_info().count("SnippetsNodeType") != 0;
    DSP_DIAG(BACKEND, "OpenVinoKernelExprLane: %s slot node #%zu %s %s %s operands=[%s] group=%s%s", slotName.c_str(),
             i, node->get_type_name(), node->get_output_size() > 0 ? node->get_output_element_type(0).get_type_name().c_str() : "-",
             node->get_output_size() > 0 ? node->get_output_partial_shape(0).to_string().c_str() : "-", operands.c_str(),
             groupText.c_str(), skipped ? " skippedByPlugin" : "");
  }
}

bool tryEmitChunkedRandomLoop(OpenVinoExprLane& lane, const kernelspec::KernelLane<OpenVinoExprLane>& tables,
                              const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::RANDOM_GENERATION) return false;
  if (!dispatch.slot.inputs.empty()) return false;
  if (dispatch.slot.outputs.size() != 1 || kernelspec::slotOutputElided(dispatch.slot, 0)) return false;
  if (lane.hasLiveShapeReference || lane.chunkAxis0Rows > 0) return false;
  const std::vector<LongType>& fullShape = dispatch.slot.outputs[0].shape;
  if (fullShape.empty() || fullShape[0] < 2) return false;
  uint64_t totalElements = 1;
  for (LongType dim : fullShape) {
    if (dim <= 0) return false;
    const auto d = static_cast<uint64_t>(dim);
    if (totalElements > std::numeric_limits<uint64_t>::max() / d) return false;
    totalElements *= d;
  }
  constexpr uint64_t kChunkThreshold = uint64_t{1} << 26;  // >67M elements (>256 MB per i32 tensor)
  if (totalElements <= kChunkThreshold) return false;
  const LongType fullRows = fullShape[0];
  const uint64_t innerElements = totalElements / static_cast<uint64_t>(fullRows);
  constexpr uint64_t kTargetChunkElements = uint64_t{1} << 20;  // ~1M elements (~21 MB working set, L3 resident: 4.66 GB RSS & faster than 33.5M)
  const LongType maxRows =
      std::max<LongType>(1, std::min<LongType>(fullRows - 1, static_cast<LongType>(kTargetChunkElements / innerElements)));
  LongType chunkRows = 0;
  for (LongType d = 1; d * d <= fullRows; ++d) {
    if (fullRows % d != 0) continue;
    if (d <= maxRows && d > chunkRows) chunkRows = d;
    const LongType other = fullRows / d;
    if (other < fullRows && other <= maxRows && other > chunkRows) chunkRows = other;
  }
  if (chunkRows <= 0 || chunkRows >= fullRows) return false;
  const LongType numChunks = fullRows / chunkRows;
  if (numChunks < 2 || numChunks > (LongType{1} << 20)) return false;

  OpenVinoExprLane bodyLane;
  bodyLane.chunkFullShape = fullShape;
  bodyLane.chunkAxis0Rows = chunkRows;
  bodyLane.chunkAxis0Count = numChunks;
  const auto iteration = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{});
  bodyLane.chunkAxis0Iter = iteration->output(0);
  bodyLane.loopOrdinals.push_back(iteration);
  ov::ParameterVector bodyParams{iteration};
  std::vector<std::pair<std::shared_ptr<ov::op::v0::Parameter>, OvValue>> invariants;
  for (const OvValue& outerStream : lane.streams) {
    const bool words = crossesLoopAsWords(outerStream.get_element_type());
    const OvValue held = words ? loopPortWords(outerStream) : heldTruth(outerStream);
    const bool truth = !words && held.get_element_type() != outerStream.get_element_type();
    const auto param = std::make_shared<ov::op::v0::Parameter>(held.get_element_type(), held.get_partial_shape());
    if (ov::storage_is_exact(held.get_node_shared_ptr())) {
      param->get_rt_info()[ov::StorageExact::get_type_info_static()] = ov::StorageExact{};
    }
    bodyParams.push_back(param);
    invariants.emplace_back(param, held);
    if (truth) {
      bodyLane.streams.push_back(releasedTruth(param->output(0)));
    } else if (words) {
      bodyLane.streams.push_back(loopPortValue(param->output(0), outerStream.get_element_type()));
    } else {
      bodyLane.streams.push_back(param->output(0));
    }
  }
  {
    OvConstnessScope constness;
    kernelspec::emitDispatch(bodyLane, tables, dispatch);
  }
  if (bodyLane.kernelOutputs.size() != 1 || !bodyLane.kernelOutputs[0].get_node_shared_ptr()) {
    THROW_EXCEPTION("OpenVinoKernelExprLane: chunked RANDOM_GENERATION dispatch did not produce output 0");
  }
  const OvValue sliceOut = bodyLane.kernelOutputs[0];
  const ov::element::Type outEt = sliceOut.get_element_type();
  const bool outWords = crossesLoopAsWords(outEt);
  const OvValue heldOut = outWords ? loopPortWords(sliceOut) : heldTruth(sliceOut);
  const bool outTruth = !outWords && heldOut.get_element_type() != outEt;
  const bool narrowFloat =
      heldOut.get_element_type() == ov::element::f16 || heldOut.get_element_type() == ov::element::bf16;
  if (narrowFloat) holdStorageOperand(heldOut);
  std::vector<LongType> unsqueezedDims;
  unsqueezedDims.reserve(fullShape.size() + (outWords ? 2 : 1));
  unsqueezedDims.push_back(1);
  unsqueezedDims.push_back(chunkRows);
  for (size_t a = 1; a < fullShape.size(); ++a) unsqueezedDims.push_back(fullShape[a]);
  if (outWords) unsqueezedDims.push_back(2);
  // Use v1::Reshape with an i32 target-shape vector (never v0::Unsqueeze marked StorageExact):
  // OpenVINO's EliminateUnsqueeze rewrites Unsqueeze to Reshape with an i64 shape constant,
  // and StorageExact on Unsqueeze propagates onto that shape constant so ConvertPrecision
  // leaves it as i64 and oneDNN rejects it. v1::Reshape is type-preserving and inherits
  // heldOut's exact element type directly.
  const OvValue unsqueezed = reshapeTo(heldOut, unsqueezedDims);
  const auto bodyCond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
  const auto body = std::make_shared<ov::Model>(ov::OutputVector{unsqueezed, bodyCond->output(0)}, bodyParams);
  const auto outerCond = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
  const OvValue tripCount = i32Constant(static_cast<int32_t>(numChunks));
  const auto loop = std::make_shared<ov::op::v5::Loop>(tripCount, outerCond->output(0));
  loop->set_function(body);
  loop->set_special_body_ports({0, 1});
  for (const auto& inv : invariants) loop->set_invariant_input(inv.first, inv.second);
  const OvValue concatenated = loop->get_concatenated_slices(unsqueezed, 0, 1, 1, -1, 0);
  loop->validate_and_infer_types();
  std::vector<LongType> flatTarget = fullShape;
  if (outWords) flatTarget.push_back(2);
  const OvValue reshaped = reshapeTo(concatenated, flatTarget);
  const OvValue finalOut = outTruth ? releasedTruth(reshaped) : (outWords ? loopPortValue(reshaped, outEt) : reshaped);
  lane.kernelOutputs = {finalOut};
  DSP_DIAG(COMPILE,
           "OpenVinoKernelExprLane: chunked RANDOM_GENERATION %s along axis 0 (%lld chunks x %lld rows -> %lld full)",
           dispatch.slot.opName.c_str(), static_cast<long long>(numChunks), static_cast<long long>(chunkRows),
           static_cast<long long>(fullRows));
  return true;
}

bool tryEmitAxisGather(OpenVinoExprLane& lane, const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::MAP || !dispatch.map.indexRead.present) return false;
  if (dispatch.slot.opName != "gather") return false;
  const kernelspec::KernelExprIndexRead& read = dispatch.map.indexRead;
  if (read.allZero || read.statusCode != 0 || read.tableStreams.size() != 1 || read.idStream < 0 ||
      read.idScales.size() != 1)
    return false;
  if (dispatch.slot.inputs.size() != 2 || dispatch.slot.outputs.size() != 1 || dispatch.map.outputs.size() != 1)
    return false;
  if (dispatch.map.outputs[0].summed || dispatch.map.outputs[0].boolean) return false;
  if (dispatch.map.invocation.spec != nullptr && !dispatch.map.invocation.spec->outputs.empty() &&
      dispatch.map.invocation.spec->outputs[0].epilogue.outputCount() != 0)
    return false;
  if (read.tableStorage != dispatch.slot.outputs[0].type) return false;
  const bool fastTableType =
      read.tableStorage == DataType::FLOAT32 || read.tableStorage == DataType::HALF ||
      read.tableStorage == DataType::BFLOAT16 || read.tableStorage == DataType::INT32 ||
      read.tableStorage == DataType::INT16 || read.tableStorage == DataType::INT8 ||
      read.tableStorage == DataType::UINT8 || read.tableStorage == DataType::UINT16;
  if (!fastTableType || read.idStorage != DataType::INT32) return false;
  const size_t tableStream = static_cast<size_t>(read.tableStreams[0]);
  const size_t idStream = static_cast<size_t>(read.idStream);
  if (tableStream >= lane.streams.size() || idStream >= lane.streams.size()) return false;
  const OvValue& table = lane.streams[tableStream];
  const OvValue& rawIds = lane.streams[idStream];
  if (!table.get_partial_shape().is_static() || !rawIds.get_partial_shape().is_static()) return false;
  const ov::Shape tableShape = table.get_shape();
  const ov::Shape idShape = rawIds.get_shape();
  if (tableShape.empty()) return false;
  LongType axis = dispatch.slot.iArgs.empty() ? 0 : dispatch.slot.iArgs[0];
  if (axis < 0) axis += static_cast<LongType>(tableShape.size());
  if (axis < 0 || static_cast<size_t>(axis) >= tableShape.size()) return false;
  const size_t axisIdx = static_cast<size_t>(axis);
  const size_t axisExtent = tableShape[axisIdx];
  if (axisExtent == 0 || axisExtent > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return false;
  const std::vector<LongType>& outShape = dispatch.map.space;
  if (outShape.size() != tableShape.size() - 1 + idShape.size()) return false;
  for (size_t d = 0; d < axisIdx; ++d)
    if (outShape[d] != static_cast<LongType>(tableShape[d])) return false;
  for (size_t d = 0; d < idShape.size(); ++d)
    if (outShape[axisIdx + d] != static_cast<LongType>(idShape[d])) return false;
  LongType innerElems = 1;
  for (size_t d = axisIdx + 1; d < tableShape.size(); ++d) {
    if (outShape[idShape.size() + d - 1] != static_cast<LongType>(tableShape[d])) return false;
    innerElems *= static_cast<LongType>(tableShape[d]);
  }
  if (innerElems <= 1) return false;
  LongType tableElems = 1;
  for (size_t d : tableShape) {
    if (d == 0) return false;
    if (tableElems > kOpenVinoIndexDomainLimit / static_cast<LongType>(d)) return false;
    tableElems *= static_cast<LongType>(d);
  }
  LongType idElems = 1;
  for (size_t d : idShape) {
    if (d == 0) return false;
    idElems *= static_cast<LongType>(d);
  }
  if (idElems <= 0) return false;

  const OvValue ids32 = rawIds.get_element_type() == ov::element::i32 ? rawIds : convertTo(rawIds, ov::element::i32);
  const OvValue zero32 = i32Constant(0);
  const OvValue limit32 = i32Constant(static_cast<int32_t>(axisExtent));
  const OvValue maxIdx32 = i32Constant(static_cast<int32_t>(axisExtent - 1));
  const OvValue belowZero = maskIsSet(signedBelowMask(ids32, zero32));
  const OvValue belowLimit = maskIsSet(signedBelowMask(ids32, limit32));
  const OvValue inRange =
      std::make_shared<ov::op::v1::LogicalAnd>(std::make_shared<ov::op::v1::LogicalNot>(belowZero)->output(0),
                                               belowLimit)
          ->output(0);
  const OvValue clamped = laneSelect(belowZero, zero32, laneSelect(belowLimit, ids32, maxIdx32));
  const OvValue gathered =
      std::make_shared<ov::op::v8::Gather>(table, clamped, i32Constant(static_cast<int32_t>(axis)))->output(0);
  if (read.clamp) {
    lane.kernelOutputs = {gathered};
    return true;
  }

  OvValue allInRange = inRange;
  if (!idShape.empty()) {
    std::vector<int32_t> idAxes(idShape.size());
    for (size_t a = 0; a < idShape.size(); ++a) idAxes[a] = static_cast<int32_t>(a);
    allInRange =
        std::make_shared<ov::op::v1::ReduceLogicalAnd>(inRange, i32VectorConstant(idAxes), false)->output(0);
  }
  const ov::Shape outOvShape = ovShape(outShape);
  const ov::element::Type outElemType = gathered.get_element_type();
  auto pThenG = std::make_shared<ov::op::v0::Parameter>(outElemType, outOvShape);
  auto thenBody = std::make_shared<ov::Model>(ov::OutputVector{pThenG->output(0)}, ov::ParameterVector{pThenG});

  auto pElseG = std::make_shared<ov::op::v0::Parameter>(outElemType, outOvShape);
  auto pElseMask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, idShape);
  std::vector<LongType> maskBcastShape(outShape.size(), 1);
  for (size_t d = 0; d < idShape.size(); ++d) maskBcastShape[axisIdx + d] = static_cast<LongType>(idShape[d]);
  const OvValue maskReshaped = reshapeTo(pElseMask->output(0), maskBcastShape);
  const OvValue zeroOut = OpenVinoRealConversionLane::holdStorage(scalarConstant<double>(outElemType, 0.0));
  const OvValue masked = laneSelect(maskReshaped, pElseG->output(0), zeroOut);
  auto elseBody = std::make_shared<ov::Model>(ov::OutputVector{masked}, ov::ParameterVector{pElseG, pElseMask});

  auto branch = std::make_shared<ov::op::v8::If>(reshapeTo(allInRange, {}));
  branch->set_then_body(thenBody);
  branch->set_else_body(elseBody);
  branch->set_input(gathered, pThenG, pElseG);
  branch->set_input(inRange, nullptr, pElseMask);
  const OvValue result = branch->set_output(thenBody->get_results()[0], elseBody->get_results()[0]);
  branch->validate_and_infer_types();
  lane.kernelOutputs = {result};
  return true;
}

bool tryEmitFastSoftmax(OpenVinoExprLane& lane, const kernelspec::KernelLane<OpenVinoExprLane>& tables,
                        const kernelspec::RowDispatch& dispatch) {
  if (dispatch.kind != kernelspec::RowProgramKind::NORM || dispatch.slot.opName != "softmax") return false;
  if (dispatch.norm.row == nullptr || dispatch.norm.row->normExpansion != kernelspec::NormExpansion::SOFTMAX)
    return false;
  if (!dispatch.norm.params.empty() || dispatch.norm.axes.size() != 1) return false;
  if (dispatch.norm.inputType != DataType::FLOAT32 || dispatch.norm.outputType != DataType::FLOAT32) return false;
  if (dispatch.slot.inputs.size() != 1 || dispatch.slot.outputs.size() != 1 || lane.streams.size() != 1) return false;
  if (kernelspec::slotOutputElided(dispatch.slot, 0) || lane.hasLiveShapeReference || lane.chunkAxis0Rows > 0)
    return false;
  const OvValue& x = lane.streams[0];
  if (x.get_element_type() != ov::element::f32 || !x.get_partial_shape().is_static()) return false;
  const ov::Shape xShape = x.get_shape();
  uint64_t totalElems = 1;
  for (size_t d : xShape) {
    if (d == 0) return false;
    if (totalElems > std::numeric_limits<uint64_t>::max() / d) return false;
    totalElems *= d;
  }
  if (totalElems < 4096) return false;

  // Guard: when every element is strictly in (-40.0f, 40.0f) (false for NaN, +-inf, |x| >= 40),
  // x - rowMax lies strictly in (-80.0f, 0.0f], inside kexprExpLeaf's normal interior; route to
  // OpenVINO's fused oneDNN v8::Softmax kernel while keeping the exact composition for all edge cases.
  const OvValue gtNeg =
      std::make_shared<ov::op::v1::Greater>(x, scalarConstant<float>(ov::element::f32, -40.0f))->output(0);
  const OvValue ltPos =
      std::make_shared<ov::op::v1::Less>(x, scalarConstant<float>(ov::element::f32, 40.0f))->output(0);
  const OvValue slowElem =
      std::make_shared<ov::op::v1::LogicalNot>(std::make_shared<ov::op::v1::LogicalAnd>(gtNeg, ltPos)->output(0))
          ->output(0);
  std::vector<int32_t> allAxes(xShape.size());
  for (size_t a = 0; a < xShape.size(); ++a) allAxes[a] = static_cast<int32_t>(a);
  const OvValue needsSlow =
      std::make_shared<ov::op::v1::ReduceLogicalOr>(slowElem, i32VectorConstant(allAxes), false)->output(0);

  // Slow path: exact full central composition.
  auto pThen = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, xShape);
  OpenVinoExprLane thenLane;
  thenLane.streams = {pThen->output(0)};
  {
    OvConstnessScope constness;
    kernelspec::emitDispatch(thenLane, tables, dispatch);
  }
  if (thenLane.kernelOutputs.size() != 1 || !thenLane.kernelOutputs[0].get_node_shared_ptr()) return false;
  auto thenBody =
      std::make_shared<ov::Model>(ov::OutputVector{thenLane.kernelOutputs[0]}, ov::ParameterVector{pThen});

  // Fast path: hardware-accelerated fused ov::op::v8::Softmax.
  auto pElse = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, xShape);
  const OvValue fastOut =
      std::make_shared<ov::op::v8::Softmax>(pElse->output(0), static_cast<int64_t>(dispatch.norm.axes[0]))
          ->output(0);
  auto elseBody = std::make_shared<ov::Model>(ov::OutputVector{fastOut}, ov::ParameterVector{pElse});

  auto branch = std::make_shared<ov::op::v8::If>(reshapeTo(needsSlow, {}));
  branch->set_then_body(thenBody);
  branch->set_else_body(elseBody);
  branch->set_input(x, pThen, pElse);
  const OvValue result = branch->set_output(thenBody->get_results()[0], elseBody->get_results()[0]);
  branch->validate_and_infer_types();
  lane.kernelOutputs = {result};
  return true;
}

EmittedOpenVinoSlot emitOpenVinoKernel(OpenVinoExprLane& lane, const kernelspec::KernelLane<OpenVinoExprLane>& tables,
                                       const kernelspec::RowDispatch& dispatch) {
  // A reduction's kept-shape fills hold the reduced axes at 1; only the axes
  // every output reduces are collapsed, so no output's kept axis is excluded.
  if (dispatch.kind == kernelspec::RowProgramKind::REDUCE && !dispatch.reduceOutputs.empty()) {
    lane.collapsedAxes = dispatch.reduceOutputs.front().axes;
    for (size_t k = 1; k < dispatch.reduceOutputs.size(); ++k) {
      const std::vector<int>& axes = dispatch.reduceOutputs[k].axes;
      lane.collapsedAxes.erase(std::remove_if(lane.collapsedAxes.begin(), lane.collapsedAxes.end(),
                                              [&axes](int a) { return std::find(axes.begin(), axes.end(), a) == axes.end(); }),
                               lane.collapsedAxes.end());
    }
  }
  if (!tryEmitAxisGather(lane, dispatch) && !tryEmitFastSoftmax(lane, tables, dispatch) &&
      !tryEmitChunkedRandomLoop(lane, tables, dispatch)) {
    OvConstnessScope constness;
    kernelspec::emitDispatch(lane, tables, dispatch);
  }
  bindEmptyOutputs(lane, dispatch);
  // An output the plan elided (ADR-0141, kernelspec::slotOutputElided) needs no value: no boundary exposes it, so it
  // is never an island Result, and the backend maps no tensor to it. Every other output must have a node. The island
  // sweep (sweepEmittedIsland: register-pressure sweep, fence, fusion groups, slot-graph log) visits the outputs the
  // island keeps: `walked`, every output but an elided one. Vendor fusion (applyOpenVinoFusionRules) returns before
  // reading an output on any multi-output row, and an elided output exists only on one, so it never meets an elided
  // output.
  std::vector<OvValue> walked;
  for (size_t k = 0; k < lane.kernelOutputs.size(); ++k) {
    if (kernelspec::slotOutputElided(dispatch.slot, k)) continue;
    if (!lane.kernelOutputs[k].get_node_shared_ptr()) THROW_EXCEPTION("OpenVINO dispatch did not produce every output");
    walked.push_back(lane.kernelOutputs[k]);
  }
  EmittedOpenVinoSlot emitted;
  emitted.name = dispatch.slot.opName;
  emitted.boundary = lane.streams;
  // Vendor fusion (ADR-0184 decision 2): a rule restates the admitted composition as the library's fused op. The fused
  // slot is the library's own op, not a Snippets elementwise body, so no register-pressure cut or fusion group applies
  // to it, and the composition nodes it replaced stay unreferenced (they never reach the model).
  if (applyOpenVinoFusionRules(lane, dispatch)) {
    emitted.vendorFused = true;
    emitted.outputs = lane.kernelOutputs;
    return emitted;
  }
  emitted.outputs = std::move(walked);
  return emitted;
}

// The island's register-pressure cuts and fusion groups, once every Result exists (ADR-0141 "The register sweep runs
// once per island"). Per slot in island order: the cut sweep on the slot's own graph (markOpenVinoRegisterPressureCuts);
// a cut slot is fenced and split into closed groups, an uncut one joins a neighbour's group only when the tokenizer
// replay's Subgraphs holding it fit (assignOpenVinoFusionGroup). The Result readers the MOC mirror and the replay read
// are the model's own. `roots` are get_ordered_ops' roots, the Results then the Parameters. Returns slot -> cuts for
// every slot cut.
std::unordered_map<int, int> sweepEmittedIsland(const std::vector<EmittedOpenVinoSlot>& slots,
                                                const ov::NodeVector& roots) {
  namespace sweep = openvino_register_sweep;
  const size_t pool = openVinoVecRegPoolSize();
  std::vector<std::vector<const ov::Node*>> nodesOf(slots.size());
  sweep::NodeSet slotNodes;
  for (size_t k = 0; k < slots.size(); ++k) {
    sweep::NodeSet boundaryNodes;
    for (const OvValue& value : slots[k].boundary) boundaryNodes.insert(value.get_node());
    nodesOf[k] = sweep::slotNodes(boundaryNodes, slots[k].outputs);
    slotNodes.insert(nodesOf[k].begin(), nodesOf[k].end());
  }
  std::vector<const ov::Node*> order;
  for (const auto& node : ov::topological_sort(roots)) order.push_back(node.get());
  // COMPILE diagnostics only: the place names compileIslandModel gives these nodes (sweep::SweepPlaceNames), for the
  // register sweep's lines; nothing is built or installed otherwise. Restored on every exit.
  sweep::SweepPlaceNames placeNames;
  struct PlaceNamesScope {
    sweep::SweepPlaceNames* previous;
    ~PlaceNamesScope() { sweep::sweepPlaceNames = previous; }
  } placeNamesScope{sweep::sweepPlaceNames};
  if (DSP_DIAG_ENABLED(COMPILE)) {
    for (size_t i = 0; i < order.size(); ++i) {
      std::string place = std::string(order[i]->get_type_info().name) + "#" + std::to_string(i);
      if (i != 0) placeNames.listed += ",";
      placeNames.listed += place;
      placeNames.byNode.emplace(order[i], std::move(place));
    }
    placeNames.count = order.size();
    sweep::sweepPlaceNames = &placeNames;
  }
  OpenVinoIslandTokenizer island(std::move(order), std::move(slotNodes), pool);
  std::unordered_map<int, int> cuts;
  for (size_t k = 0; k < slots.size(); ++k) {
    const EmittedOpenVinoSlot& slot = slots[k];
    if (!slot.vendorFused) {
      const OpenVinoRegisterSweep measured = markOpenVinoRegisterPressureCuts(slot.boundary, slot.outputs, pool,
                                                                              slot.name);
      if (measured.cuts > 0) {
        const int fenced = fenceOpenVinoSlotFromNeighbors(slot.boundary, slot.outputs);
        const int64_t group = assignOpenVinoSplitFusionGroups(slot.boundary, slot.outputs, measured);
        DSP_DIAG(COMPILE,
                 "OpenVinoKernelExprLane: %s (%d register-pressure cuts; %zu vector registers live at most before "
                 "them, %zu after, %zu held through the loop) splits into %zu closed fusion groups (last %lld), %zu "
                 "nodes kept out of every Snippets subgraph, and fences %d nodes off its neighbors' Snippets subgraphs",
                 slot.name.c_str(), measured.cuts, measured.uncutPeak, measured.peak, measured.pinned,
                 measured.partition.size(), static_cast<long long>(group), measured.excluded.size(), fenced);
        cuts[slot.slot] = measured.cuts;
      } else {
        const int64_t group = assignOpenVinoFusionGroup(slot.boundary, slot.outputs, island, true);
        DSP_DIAG(COMPILE,
                 "OpenVinoKernelExprLane: %s (%zu vector registers live at most, %zu held through the loop) joins "
                 "Snippets fusion group %lld",
                 slot.name.c_str(), measured.peak, measured.pinned, static_cast<long long>(group));
      }
    }
    island.decide(nodesOf[k]);
    logOpenVinoSlotGraph(slot.boundary, slot.outputs, slot.name);
  }
  // One replay over the whole decided island, on every island: besides the count BACKEND reports, it holds every merge
  // the plugin's tokenizer will make to requireStitchMatchesWalk, including on an island whose slots had no neighbour
  // group to try (assignOpenVinoFusionGroup replays only for a candidate group).
  const size_t subgraphs = island.subgraphs();
  DSP_DIAG(BACKEND, "OpenVinoKernelExprLane: island tokenizer replay builds %zu Snippets Subgraphs", subgraphs);
  return cuts;
}
}  // namespace

std::vector<std::shared_ptr<void>> emitOpenVinoDispatch(const kernelspec::RowDispatch& dispatch,
                                                        const std::vector<std::shared_ptr<void>>& inputs,
                                                        OpenVinoSlotEmission& emission) {
  OpenVinoExprLane lane;
  // tokenFill/tokenBroadcast's dynamic rescue (liveAwareShapeTensor) assumes
  // lane.liveShapeReference's rank matches whatever target shape it is asked
  // to broadcast toward -- true only for RowProgramKind::MAP, whose own
  // documented invariant (KernelTemplates.h's liveAwareShapeTensor comment:
  // "every input in a MAP body is aligned to the same output index space")
  // is what makes that rescue sound. A position-program dispatch
  // (SHAPE_METADATA/EYE/DTYPE_LIMIT/LINSPACE/ARITHMETIC_SEQUENCE) reads no
  // operand at all in its own body -- RowDispatchTemplates.h's emitPosition
  // builds its one FILL/BROADCAST target from the row's own declared output
  // shape (p.shape), which has no relation to the rank of whichever dispatch
  // operand happens to be live/dynamic. size_at's EXPAND-mode OFFSET degrades
  // to fill({}, 0.0) for a scalar output; capturing a stale rank-4 KV-cache
  // source there as the rescue's reference built
  // Select(bool[0], ShapeOf(source)[4], Constant[0]) -- mismatched operand
  // shapes OpenVINO's own Select shape inference correctly refuses
  // (broadcast_merge_into), which is exactly the island this backend then
  // reported as admitted-but-build-failed. LAYOUT also has a position
  // program but is excluded from this list deliberately: it genuinely reads
  // real operands aligned to its own output rank (concat/pad/tile), so it
  // keeps relying on this same capture.
  const bool positionValueKind = dispatch.kind == kernelspec::RowProgramKind::SHAPE_METADATA ||
                                 dispatch.kind == kernelspec::RowProgramKind::EYE ||
                                 dispatch.kind == kernelspec::RowProgramKind::DTYPE_LIMIT ||
                                 dispatch.kind == kernelspec::RowProgramKind::LINSPACE ||
                                 dispatch.kind == kernelspec::RowProgramKind::ARITHMETIC_SEQUENCE;
  // Each operand as its declared storage type (presentedOpenVinoStream); the
  // operand order is dispatchKernelOf's (slot inputs, then runtime state),
  // which the backend binds and bindSlot checks.
  const std::vector<kernelspec::SlotOperand> declared = kernelspec::dispatchKernelOf(dispatch).inputs;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& input = inputs[i];
    if (!input) THROW_EXCEPTION("OpenVINO dispatch received a null island operand");
    OvValue stream = *static_cast<const OvValue*>(input.get());
    if (i < declared.size()) stream = presentedOpenVinoStream(stream, declared[i].type);
    lane.streams.push_back(stream);
    if (!positionValueKind && !lane.hasLiveShapeReference && shapeMayBeStale(lane.streams.back())) {
      lane.liveShapeReference = lane.streams.back();
      lane.hasLiveShapeReference = true;
    }
  }
  // An index read's positions are built from the framework shapes at build, which a dynamic operand's later extents
  // would leave stale. The backend admits no such slot to an island (OpenVinoGraphBackend::compileSegment's admission
  // scan leaves it to its segment's native range), so a slot that reaches this build is a defect: it fails here,
  // attributed, rather than building positions from a stale snapshot.
  if (dispatch.kind == kernelspec::RowProgramKind::MAP && dispatch.map.indexRead.present && lane.hasLiveShapeReference)
    THROW_EXCEPTION(("OpenVinoKernelExprLane: " + dispatch.slot.opName +
                     " reads by index over a dynamic operand, whose later extents leave the positions built at this "
                     "island's build stale")
                        .c_str());
  const EmittedOpenVinoSlot emitted = emitOpenVinoKernel(lane, openVinoKernelLane(), dispatch);
  emission.name = emitted.name;
  emission.vendorFused = emitted.vendorFused;
  emission.boundary.clear();
  emission.outputs.clear();
  for (const OvValue& value : emitted.boundary) emission.boundary.push_back(holdValue(value));
  for (const OvValue& value : emitted.outputs) emission.outputs.push_back(holdValue(value));
  std::vector<std::shared_ptr<void>> outputs;
  outputs.reserve(lane.kernelOutputs.size());
  for (const auto& output : lane.kernelOutputs) outputs.push_back(holdValue(output));
  return outputs;
}

std::unordered_map<int, int> sweepOpenVinoIsland(const std::vector<OpenVinoSlotEmission>& slots,
                                                 const std::vector<std::shared_ptr<void>>& roots) {
  auto unwrap = [](const std::shared_ptr<void>& held) {
    if (!held) THROW_EXCEPTION("OpenVINO island sweep received a null value");
    return *static_cast<const OvValue*>(held.get());
  };
  std::vector<EmittedOpenVinoSlot> emitted;
  emitted.reserve(slots.size());
  for (const OpenVinoSlotEmission& slot : slots) {
    EmittedOpenVinoSlot one;
    one.slot = slot.slot;
    one.name = slot.name;
    one.vendorFused = slot.vendorFused;
    for (const auto& value : slot.boundary) one.boundary.push_back(unwrap(value));
    for (const auto& value : slot.outputs) one.outputs.push_back(unwrap(value));
    emitted.push_back(std::move(one));
  }
  ov::NodeVector rootNodes;
  rootNodes.reserve(roots.size());
  for (const auto& root : roots) rootNodes.push_back(unwrap(root).get_node_shared_ptr());
  return sweepEmittedIsland(emitted, rootNodes);
}

// ADR-0141 "A storage-view operand": the one retype an island applies where a value held at one
// element type is read, or written, at another over the same bytes (declared in the header,
// which states the contract). Everything it builds is a primitive this file already measured:
//  - a Constant never goes through a bitcast node. ConstantFolding evaluates no f16 / bf16
//    input (ov::util::unsupported_types): for a foldable node that has one it clones the node
//    over an f32 copy of that Constant, and a bitcast of 32 bits into 16 does not validate
//    (bfloat16Bits above, measured). Its own bytes become a Constant of the target element type,
//    a UINT32 target as i32 bits under convertTo's bit-preserving Convert (the plugin saturates a
//    u32 constant of 2^31 or more when it re-types one, convertTo's comment);
//  - every node the retype builds is kept out of constant folding, so a bitcast over a value a
//    foldable chain computes (a Broadcast of a Constant) is never cloned over an f32 copy of it;
//  - OpenVinoRealConversionLane::bitcast is the lane's one equal-width bitcast: a 32-bit integer
//    target lands in i32 bits (the carrier rule), and atStorage makes a UINT32 one the node of
//    its element type through a bit-preserving Convert (the plugin holds u32 as i32 and re-types
//    a u32 Constant beside it, but cannot re-type StorageBitcastOp's own declared u32 output),
//    and a narrow-float or 64-bit result is held StorageExact;
//  - StorageBitcastOp marks its operand's producer StorageExact unless that is an f32 value or a
//    Select (see its constructor); a Select never carries a 16-bit integer here (laneSelect
//    selects those in i32 and hands on the Convert), and the one that would is refused below;
//  - BOOL is not a reinterpretation. Its storage holds 0 or 1 (ElementTypeTable.h), so every BOOL
//    value is the byte a BOOL store writes (truth ? 1 : 0) and a plain Convert into an 8-bit
//    integer is exact for every value the type has; the reverse, an 8-bit integer into BOOL,
//    would map every nonzero byte to 1 (the framework's BOOL load is byte != 0), which keeps no
//    byte outside {0, 1}, so that pair is refused rather than converted. A StorageBitcastOp
//    would be width-valid (boolean is 8 bits wide) but is not used: it would mark a boolean
//    producer StorageExact, which skips the pass that re-types boolean to u8 (the plugin's
//    Eltwise has no boolean precision), and its declared boolean output cannot be re-typed.
std::shared_ptr<void> openVinoStorageRetype(const std::shared_ptr<void>& value, DataType target,
                                            std::string& reason) {
  reason.clear();
  if (!value) {
    reason = "OpenVINO storage retype received a null island value";
    return {};
  }
  const OvValue held = *static_cast<const OvValue*>(value.get());
  ov::element::Type to;
  if (!kernelspec::openVinoStorageElements().find(target, to)) {
    reason = "OpenVINO has no element type for " + DataTypeUtils::asString(target);
    return {};
  }
  const ov::element::Type from = held.get_element_type();
  if (from == to) return value;

  const DataType fromType = storageOf(from);
  const kernelspec::ElementTypeInfo& source = kernelspec::elementTypeInfo(fromType);
  const kernelspec::ElementTypeInfo& destination = kernelspec::elementTypeInfo(target);
  if (!source.known() || !destination.known() || source.storageBits != destination.storageBits) {
    reason = "a storage retype needs equal storage widths, but " + from.get_type_name() + " (" +
             std::to_string(source.storageBits) + " bits) meets " + to.get_type_name() + " (" +
             std::to_string(destination.storageBits) + " bits)";
    return {};
  }

  if (source.isBool() || destination.isBool()) {
    if (source.isBool() && destination.isInteger()) return holdValue(convertTo(held, to));
    reason = std::string("OpenVINO has no bit-exact primitive from ") + from.get_type_name() + " into " +
             to.get_type_name() +
             ": a Convert or NotEqual maps every nonzero byte to 1, and a StorageBitcast would leave a declared "
             "boolean output the plugin's boolean -> u8 precision pass cannot re-type";
    return {};
  }

  const std::shared_ptr<ov::Node> producer = held.get_node_shared_ptr();
  if (source.isInteger() && source.storageBits == 16 && ov::is_type<ov::op::v1::Select>(producer)) {
    reason = std::string("a ") + from.get_type_name() +
             " Select cannot feed a StorageBitcast: the precision pass re-types its operands to i32 and the "
             "bitcast then sees a width it was not built for";
    return {};
  }

  if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(producer)) {
    const ov::element::Type carrier = to == ov::element::u32 ? ov::element::i32 : to;
    const OvValue bits =
        std::make_shared<ov::op::v0::Constant>(carrier, constant->get_shape(), constant->get_data_ptr())->output(0);
    return holdValue(carrier == to ? OpenVinoRealConversionLane::holdStorage(bits) : convertTo(bits, to));
  }

  // The exact inverse of a bitcast already built: its own operand, as bfloat16Bits unwraps a u16 one.
  if (const auto cast = ov::as_type_ptr<StorageBitcastOp>(producer)) {
    if (cast->get_input_element_type(0) == to) return holdValue(cast->input_value(0));
  }

  OpenVinoRealConversionLane adapter;
  // The adapter's bitcast leaves a 32-bit integer target on the i32 carrier; the retype's own
  // result is the node of the target's element type (the storage boundary).
  const OvValue retyped = atStorage(adapter.bitcast(held, fromType, target), target);
  // Every node the retype built stays out of constant folding: a UINT32 target is a Convert over
  // the i32 StorageBitcastOp, so the bitcast under it is kept out as well.
  const std::shared_ptr<ov::Node> built = retyped.get_node_shared_ptr();
  ov::pass::disable_constant_folding(built);
  if (ov::is_type<ov::op::v0::Convert>(built)) {
    const std::shared_ptr<ov::Node> beneath = built->input_value(0).get_node_shared_ptr();
    if (beneath != held.get_node_shared_ptr()) ov::pass::disable_constant_folding(beneath);
  }
  return holdValue(retyped);
}

OpenVinoExprLane::Value OpenVinoExprLane::retypeScratch(const Value& value, DataType to) {
  // FP8 storage views (FLOAT8 / FLOAT8_E5M2) carry no native OpenVINO element type;
  // OpenVINO binds them as their 8-bit integer storage-view carrier (INT8), matching
  // OpenVinoGraphBackend's view binding so FP8 <-> INT8 scratch edges preserve exact bits.
  const DataType effectiveTarget =
      (to == DataType::FLOAT8 || to == DataType::FLOAT8_E5M2) ? DataType::INT8 : to;
  std::string reason;
  const std::shared_ptr<void> retyped =
      openVinoStorageRetype(std::make_shared<OvValue>(value), effectiveTarget, reason);
  if (!retyped) {
    const std::string message =
        "OpenVinoKernelExprLane: scratch retype -> " + DataTypeUtils::asString(to) + ": " + reason;
    THROW_EXCEPTION(message.c_str());
    return {};
  }
  return *static_cast<const OvValue*>(retyped.get());
}

namespace {
// Logical extents (SlotOperand::shape) to an OpenVINO partial shape: a
// non-positive extent (unknown at admission time) stays dynamic on that
// axis, everything else is the literal dim the real build would also see.
// Rank itself always stays static -- OpenVINO's incremental validators
// generally check rank, not just per-axis extent, so an all-dynamic-rank
// Parameter would hide exactly the shape-mismatch class of bug this probe
// exists to catch.
ov::PartialShape probePartialShapeOf(const std::vector<LongType>& shape) {
  std::vector<ov::Dimension> dims;
  dims.reserve(shape.size());
  for (LongType extent : shape) dims.push_back(extent > 0 ? ov::Dimension(extent) : ov::Dimension::dynamic());
  return ov::PartialShape(dims);
}

// ── One compile per distinct probe model and precision ──────────────────────
//
// probeEmission compiles every dispatch it probes (compileIslandModel), and the
// coverage census probes a dispatch once per coverage device profile of the
// engine, while many rows and dtypes emit one graph. Every such call was a
// compile or a disk-cache import, and the discarded compiled model ran
// ov::ICompiledModel's destructor, which calls malloc_trim(0) over the whole
// process heap (OpenVINO's src/inference/src/dev/icompiled_model.cpp). The CPU
// census ran past the test fork's hour that way. A compile verdict is a function
// of the model and the precision alone (one ov::Core, the "CPU" device and the
// properties the backend set at construction), so each distinct model is
// compiled once per precision and its verdict is kept for the process.
//
// A model's key is OpenVinoGraphBackend::forEachModelIdentityPart, the same
// model identity the persistent compiled-model key (modelArtifactKey) hashes: it
// tells apart at least every pair of models OpenVINO's own
// ModelCache::compute_hash tells apart (the serialized graph with ops named by
// position, then every op's deterministic runtime attribute). A model that does
// not serialize gets no key and is compiled on every probe, as before.
struct ProbeModelKey {
  uint64_t first = 0x243f6a8885a308d3ULL;
  uint64_t second = 0x13198a2e03707344ULL;

  void mix(uint64_t value) {
    first ^= value + 0x9e3779b97f4a7c15ULL + (first << 6) + (first >> 2);
    second = (second ^ value) * 0x100000001b3ULL;
    second ^= second >> 29;
  }
  void mixBytes(const void* data, size_t size) {
    mix(static_cast<uint64_t>(size));
    const auto* bytes = static_cast<const unsigned char*>(data);
    size_t at = 0;
    for (; at + sizeof(uint64_t) <= size; at += sizeof(uint64_t)) {
      uint64_t word = 0;
      std::memcpy(&word, bytes + at, sizeof(uint64_t));
      mix(word);
    }
    uint64_t tail = 0;
    for (size_t shift = 0; at < size; ++at, shift += 8) tail |= static_cast<uint64_t>(bytes[at]) << shift;
    mix(tail);
  }
  void mixText(const std::string& text) { mixBytes(text.data(), text.size()); }
  bool operator==(const ProbeModelKey& other) const { return first == other.first && second == other.second; }
};

struct ProbeModelKeyHash {
  size_t operator()(const ProbeModelKey& key) const {
    return static_cast<size_t>(key.first ^ (key.second + 0x9e3779b97f4a7c15ULL + (key.first << 6) + (key.first >> 2)));
  }
};

// The key of `model`, or false when it does not serialize.
bool probeModelKeyOf(const std::shared_ptr<ov::Model>& model, ProbeModelKey& key) {
  return OpenVinoGraphBackend::forEachModelIdentityPart(model, [&key](const std::string& part) { key.mixText(part); });
}

// The verdicts, bounded like EmissionProbe.h's probe cache: the census probes a
// few tens of thousands of cells over a few thousand distinct models.
constexpr size_t kMaxProbeCompileVerdicts = 16384;

struct ProbeCompileVerdicts {
  std::mutex mutex;
  std::list<ProbeModelKey> order;  // most recently used first
  std::unordered_map<ProbeModelKey, std::pair<std::string, std::list<ProbeModelKey>::iterator>, ProbeModelKeyHash>
      refusals;
};

ProbeCompileVerdicts& probeCompileVerdicts() {
  static ProbeCompileVerdicts verdicts;
  return verdicts;
}

// The key of one model under one precision.
ProbeModelKey probeCompileKeyOf(const ProbeModelKey& model, const ov::element::Type& precision) {
  ProbeModelKey key = model;
  key.mixText(precision.get_type_name());
  // A verdict holds only for the configuration it was compiled under.
  key.mixText(OpenVinoGraphBackend::compileConfigFingerprint(precision));
  return key;
}

bool lookupProbeCompile(const ProbeModelKey& key, std::string& refusal) {
  ProbeCompileVerdicts& verdicts = probeCompileVerdicts();
  std::lock_guard<std::mutex> lock(verdicts.mutex);
  const auto found = verdicts.refusals.find(key);
  if (found == verdicts.refusals.end()) return false;
  verdicts.order.splice(verdicts.order.begin(), verdicts.order, found->second.second);
  refusal = found->second.first;
  return true;
}

void storeProbeCompile(const ProbeModelKey& key, const std::string& refusal) {
  ProbeCompileVerdicts& verdicts = probeCompileVerdicts();
  std::lock_guard<std::mutex> lock(verdicts.mutex);
  const auto found = verdicts.refusals.find(key);
  if (found != verdicts.refusals.end()) {
    found->second.first = refusal;
    verdicts.order.splice(verdicts.order.begin(), verdicts.order, found->second.second);
    return;
  }
  if (verdicts.refusals.size() >= kMaxProbeCompileVerdicts) {
    verdicts.refusals.erase(verdicts.order.back());
    verdicts.order.pop_back();
  }
  verdicts.order.push_front(key);
  verdicts.refusals.emplace(key, std::make_pair(refusal, verdicts.order.begin()));
}

// Fast pre-emission structural memo for OpenVinoExprLane::probeEmission under
// default compilation policy when COMPILE diagnostics are off. Avoids
// re-emitting 100-200 ov::Nodes, sweeping, constructing ov::Model, and
// serializing XML just to hit lookupProbeCompile for identical dispatches
// across prefill/decode/repeated transformer layers.
struct ProbeDispatchVerdicts {
  std::mutex mutex;
  std::list<std::string> order;
  std::unordered_map<std::string, std::pair<std::string, std::list<std::string>::iterator>> verdicts;
};

ProbeDispatchVerdicts& probeDispatchVerdicts() {
  static ProbeDispatchVerdicts cache;
  return cache;
}

bool buildProbeDispatchKey(const kernelspec::RowDispatch& d, std::string& keyOut) {
  const kernelspec::SlotDescriptor& sl = d.slot;
  if (sl.opName == "fused_elementwise_chain" ||
      d.compaction.kind != kernelspec::KernelSpec::CompactionKind::NONE) {
    return false;
  }
  keyOut.clear();
  keyOut.reserve(512);
  auto appendBytes = [&](const void* ptr, size_t n) { keyOut.append(static_cast<const char*>(ptr), n); };
  auto appendPod = [&](const auto& v) { appendBytes(&v, sizeof(v)); };
  auto appendDouble = [&](double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    appendPod(bits);
  };
  auto appendStr = [&](const std::string& str) {
    const size_t n = str.size();
    appendPod(n);
    if (n > 0) keyOut.append(str.data(), n);
  };
  LongType seenIds[16];
  int numSeen = 0;
  auto internId = [&](LongType id) -> int {
    for (int i = 0; i < numSeen; ++i)
      if (seenIds[i] == id) return i;
    if (numSeen >= 16) return -1;
    seenIds[numSeen] = id;
    return numSeen++;
  };
  auto appendOperand = [&](const kernelspec::SlotOperand& op) -> bool {
    const int cid = internId(op.id);
    if (cid < 0) return false;
    appendPod(cid);
    appendPod(op.role);
    appendPod(op.inputRole);
    appendPod(op.type);
    appendPod(op.liveType);
    appendPod(op.order);
    appendPod(op.quantFormat);
    appendPod(op.flaggedEmpty);
    const size_t nShape = op.shape.size();
    appendPod(nShape);
    if (nShape > 0) appendBytes(op.shape.data(), nShape * sizeof(LongType));
    const size_t nStrides = op.strides.size();
    appendPod(nStrides);
    if (nStrides > 0) appendBytes(op.strides.data(), nStrides * sizeof(LongType));
    appendPod(op.valuesKnown);
    appendPod(op.valuesKeyed);
    appendPod(op.valuesPending);
    const size_t nVals = op.values.size();
    appendPod(nVals);
    for (double v : op.values) appendDouble(v);
    appendPod(op.keyedRangeKnown);
    if (op.keyedRangeKnown) {
      appendDouble(op.keyedMin);
      appendDouble(op.keyedMax);
    }
    return true;
  };

  const uint64_t epochFp = sd::config::DispatchEpoch::getInstance().fingerprint();
  appendPod(epochFp);
  const auto precisions = OpenVinoGraphBackend::islandPrecisionsOf(d);
  const size_t nPrec = precisions.size();
  appendPod(nPrec);
  for (const ov::element::Type& p : precisions) {
    appendStr(p.get_type_name());
    appendStr(OpenVinoGraphBackend::compileConfigFingerprint(p));
  }
  appendPod(d.row);
  appendPod(d.programSpec);
  appendPod(d.kind);
  appendPod(d.compute);
  appendPod(d.storage);
  appendPod(d.randomDrawCount);
  const size_t nRs = d.runtimeState.size();
  appendPod(nRs);
  for (const kernelspec::SlotOperand& st : d.runtimeState) {
    appendPod(st.role);
    appendPod(st.type);
    const size_t nStShape = st.shape.size();
    appendPod(nStShape);
    if (nStShape > 0) appendBytes(st.shape.data(), nStShape * sizeof(LongType));
    const size_t nStStrides = st.strides.size();
    appendPod(nStStrides);
    if (nStStrides > 0) appendBytes(st.strides.data(), nStStrides * sizeof(LongType));
  }
  appendPod(d.mapReadsShapeTableExtents);
  const size_t nStIArgs = d.shapeTableIArgs.size();
  appendPod(nStIArgs);
  if (nStIArgs > 0) appendBytes(d.shapeTableIArgs.data(), nStIArgs * sizeof(int));
  const size_t nIntSrc = d.integralScalarSources.size();
  appendPod(nIntSrc);
  for (const auto& src : d.integralScalarSources) {
    appendPod(src.op);
    appendPod(src.ordinal);
    appendPod(src.selector);
    appendPod(src.hasDefault);
    appendPod(src.defaultValue);
    appendPod(src.valueOnly);
    appendPod(src.part);
  }
  appendPod(sl.opHash);
  appendPod(sl.legacyFamily);
  appendPod(sl.legacyOpNum);
  appendPod(sl.opTraits);
  appendStr(sl.opName);
  appendPod(sl.flags.isCustomOp);
  appendPod(sl.flags.inPlaceFused);
  appendPod(sl.flags.inPlaceFusedInputIdx);
  appendPod(sl.flags.ltEpilogueType);
  appendPod(sl.flags.ltEpilogueMember);
  appendPod(sl.flags.priorOutputInputs);
  appendPod(sl.flags.structuralIArgCount);
  const size_t nOpt = sl.optionalOutputs.size();
  appendPod(nOpt);
  if (nOpt > 0) appendBytes(sl.optionalOutputs.data(), nOpt);
  const size_t nSame = sl.sameInputViews.size();
  appendPod(nSame);
  for (const auto& p : sl.sameInputViews) {
    appendPod(p.first);
    appendPod(p.second);
  }
  const size_t nI = sl.iArgs.size();
  appendPod(nI);
  if (nI > 0) appendBytes(sl.iArgs.data(), nI * sizeof(LongType));
  const size_t nT = sl.tArgs.size();
  appendPod(nT);
  for (double tv : sl.tArgs) appendDouble(tv);
  const size_t nB = sl.bArgs.size();
  appendPod(nB);
  if (nB > 0) appendBytes(sl.bArgs.data(), nB);
  const size_t nD = sl.dArgs.size();
  appendPod(nD);
  if (nD > 0) appendBytes(sl.dArgs.data(), nD * sizeof(DataType));
  const size_t nS = sl.sArgs.size();
  appendPod(nS);
  for (const std::string& sv : sl.sArgs) appendStr(sv);
  appendStr(sl.rejection);
  const size_t nIn = sl.inputs.size();
  appendPod(nIn);
  for (const kernelspec::SlotOperand& inOp : sl.inputs)
    if (!appendOperand(inOp)) return false;
  const size_t nOut = sl.outputs.size();
  appendPod(nOut);
  for (const kernelspec::SlotOperand& outOp : sl.outputs)
    if (!appendOperand(outOp)) return false;
  return true;
}

bool lookupProbeDispatch(const std::string& key, std::string& rejectionOut) {
  ProbeDispatchVerdicts& cache = probeDispatchVerdicts();
  std::lock_guard<std::mutex> lock(cache.mutex);
  const auto found = cache.verdicts.find(key);
  if (found == cache.verdicts.end()) return false;
  cache.order.splice(cache.order.begin(), cache.order, found->second.second);
  rejectionOut = found->second.first;
  return true;
}

void storeProbeDispatch(const std::string& key, const std::string& rejection) {
  ProbeDispatchVerdicts& cache = probeDispatchVerdicts();
  std::lock_guard<std::mutex> lock(cache.mutex);
  const auto found = cache.verdicts.find(key);
  if (found != cache.verdicts.end()) {
    found->second.first = rejection;
    cache.order.splice(cache.order.begin(), cache.order, found->second.second);
    return;
  }
  if (cache.verdicts.size() >= kMaxProbeCompileVerdicts) {
    cache.verdicts.erase(cache.order.back());
    cache.order.pop_back();
  }
  cache.order.push_front(key);
  cache.verdicts.emplace(key, std::make_pair(rejection, cache.order.begin()));
}

// The attributes a node's visit_attributes states, as name=value text, which
// is what rebuilds the node outside this process. Types this visitor has no
// overload for print "?". A Constant's values are read through cast_vector by
// the caller, not through its "value" buffer.
class DiagAttributeText final : public ov::AttributeVisitor {
 public:
  std::string text;
  void on_adapter(const std::string& name, ov::ValueAccessor<void>&) override { add(name, "?"); }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::string>& adapter) override {
    add(name, adapter.get());
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<bool>& adapter) override {
    add(name, adapter.get() ? "true" : "false");
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
    add(name, std::to_string(adapter.get()));
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<double>& adapter) override {
    add(name, real(adapter.get()));
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::vector<int64_t>>& adapter) override {
    std::string joined;
    for (const int64_t value : adapter.get()) joined += (joined.empty() ? "" : ",") + std::to_string(value);
    add(name, "[" + joined + "]");
  }
  void on_adapter(const std::string& name, ov::ValueAccessor<std::shared_ptr<ov::Model>>&) override {
    add(name, "body");
  }
  static std::string real(double value) {
    std::ostringstream out;
    out.precision(17);
    out << value;
    return out.str();
  }

 private:
  void add(const std::string& name, const std::string& value) {
    text += (text.empty() ? "" : ";") + name + "=" + value;
  }
};

// A model compile_model refused, node by node, as DSP_DIAG COMPILE events:
// the graph the plugin's passes and the Snippets tokenizer were handed. One
// event names the slot, the precision and the refusal. Then one event per node
// of the model, and of every subgraph body, in get_ordered_ops order. Each
// gives the node's ordinal, type and opset, each output's element type and
// shape, each input as its producer's ordinal and port, and the names of its
// runtime attributes (StorageExact, NoContraction, FpRoundingBoundary, the
// Snippets fusion boundary markOpenVinoRegisterPressureCuts places). A node
// with attributes gets a second event: its visit_attributes text and, for a
// Constant of at most 16 elements, its values. Together they rebuild the model
// outside this process. Emitted only by a compile that ran (never by a memo
// replay), and only under -Dnd4j.dsp.diagnostics=COMPILE.
// One OPENVINO_REFUSED_MODEL event's text, whole: a DSP_DIAG message holds DSP_DIAG_MSG_LEN bytes, which a refusal
// (a plugin's register-allocation list, a validation message naming every operand) or a node's attributes exceed. It
// goes out in numbered parts that each fit with the head (the "[part i/n]" form placeSegmentBackend's decline uses), so
// a reader that concatenates parts 1..n of one head recovers the text.
void diagRefusedModelParts(const std::string& head, const std::string& text) {
  constexpr size_t kPart = 384;
  const size_t parts = text.empty() ? 1 : (text.size() + kPart - 1) / kPart;
  for (size_t part = 0; part < parts; ++part) {
    const std::string piece = text.substr(part * kPart, kPart);
    DSP_DIAG(COMPILE, "OPENVINO_REFUSED_MODEL %s [part %zu/%zu]: %s", head.c_str(), part + 1, parts, piece.c_str());
  }
}

void diagRefusedProbeModel(const kernelspec::RowDispatch& dispatch, const std::shared_ptr<ov::Model>& model,
                           const ov::element::Type& precision, const std::string& refusal) {
  if (!DSP_DIAG_ENABLED(COMPILE)) return;
  const std::string& opName = dispatch.slot.opName;
  diagRefusedModelParts(opName + " precision=" + precision.get_type_name(), refusal);
  std::function<void(const std::shared_ptr<ov::Model>&, const std::string&)> dump =
      [&](const std::shared_ptr<ov::Model>& body, const std::string& scope) {
        const auto ops = body->get_ordered_ops();
        std::unordered_map<const ov::Node*, size_t> ordinalOf;
        for (size_t i = 0; i < ops.size(); ++i) ordinalOf[ops[i].get()] = i;
        for (size_t i = 0; i < ops.size(); ++i) {
          const std::shared_ptr<ov::Node>& node = ops[i];
          std::string line = scope + "#" + std::to_string(i) + " " + node->get_type_info().name + "@" +
                             node->get_type_info().version_id + " out=[";
          for (size_t o = 0; o < node->get_output_size(); ++o) {
            if (o != 0) line += ",";
            line += node->get_output_element_type(o).get_type_name() + node->get_output_partial_shape(o).to_string();
          }
          line += "] in=[";
          for (size_t k = 0; k < node->get_input_size(); ++k) {
            if (k != 0) line += ",";
            const ov::Output<ov::Node> source = node->get_input_source_output(k);
            const auto found = ordinalOf.find(source.get_node());
            line += (found == ordinalOf.end() ? std::string("?") : "#" + std::to_string(found->second)) + "." +
                    std::to_string(source.get_index());
          }
          line += "] rt=[";
          bool first = true;
          for (const auto& attribute : node->get_rt_info()) {
            if (!first) line += ",";
            first = false;
            line += attribute.first;
          }
          line += "]";
          diagRefusedModelParts(opName + " " + scope + "#" + std::to_string(i), line);
          DiagAttributeText attributes;
          if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            const ov::element::Type& element = constant->get_element_type();
            const bool readable = element.bitwidth() >= 8 && (element.is_real() || element.is_integral_number() ||
                                                              element == ov::element::boolean);
            if (readable && ov::shape_size(constant->get_shape()) <= 16) {
              std::string values;
              for (const double value : constant->cast_vector<double>())
                values += (values.empty() ? "" : ",") + DiagAttributeText::real(value);
              attributes.text = "values=[" + values + "]";
            }
          } else {
            node->visit_attributes(attributes);
          }
          if (!attributes.text.empty())
            diagRefusedModelParts(opName + " " + scope + "#" + std::to_string(i) + " attrs", attributes.text);
          if (const auto multi = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node))
            for (size_t b = 0; b < multi->get_internal_subgraphs_size(); ++b)
              dump(multi->get_function(static_cast<int>(b)), scope + "#" + std::to_string(i) + "/" + std::to_string(b) + " ");
        }
      };
  dump(model, "");

  // FIRST_REFUSING_NODE: a refusal raised inside the plugin (a oneDNN data-type check, a plugin pass's assertion)
  // often names no node, so at level FULL the refused model is bisected by node prefixes. Each candidate keeps the
  // model's Parameters and returns every output of one top-level node; the candidates compile in get_ordered_ops
  // order, so every producer of the first one refused compiled as a candidate of its own (or is a Parameter or a
  // Constant), and the node it returns is the one whose presence the plugin rejects. Same precision and compile
  // configuration as the probe, under the standalone policy (a bundle-only plan's policy would serve no candidate);
  // nothing is executed. "none" when every prefix compiles: the refusal needs the whole model.
  if (dspDiagLevel() < DSP_LEVEL_FULL) return;
  OpenVinoGraphBackend& backend = OpenVinoGraphBackend::getInstance();
  const GraphCompilationPolicy standalone;
  const auto ops = model->get_ordered_ops();
  for (size_t i = 0; i < ops.size(); ++i) {
    const std::shared_ptr<ov::Node>& node = ops[i];
    if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::v0::Constant>(node) ||
        ov::is_type<ov::op::v0::Result>(node))
      continue;
    std::string refused;
    try {
      ov::ResultVector results;
      for (size_t o = 0; o < node->get_output_size(); ++o)
        results.push_back(std::make_shared<ov::op::v0::Result>(node->output(o)));
      const auto candidate = std::make_shared<ov::Model>(results, model->get_parameters());
      backend.compileIslandModel(candidate, precision, standalone, std::string(), "probe-bisect");
    } catch (const std::exception& e) {
      refused = e.what();
      if (refused.empty()) refused = "compile_model threw an exception with no message";
    }
    if (!refused.empty()) {
      diagRefusedModelParts(opName + " FIRST_REFUSING_NODE #" + std::to_string(i) + " " + node->get_type_info().name +
                                "@" + node->get_type_info().version_id,
                            refused);
      if (const auto multi = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
        for (size_t b = 0; b < multi->get_internal_subgraphs_size(); ++b) {
          const auto sub = multi->get_function(static_cast<int>(b));
          std::string subRefused;
          try {
            backend.compileIslandModel(sub->clone(), precision, standalone, std::string(), "probe-bisect-sub");
          } catch (const std::exception& e) {
            subRefused = e.what();
          }
          diagRefusedModelParts(
              opName + " FIRST_REFUSING_SUBGRAPH #" + std::to_string(i) + "/" + std::to_string(b),
              subRefused.empty() ? "body compiled standalone (refusal is on outer MultiSubGraphOp/ports)" : subRefused);
          if (!subRefused.empty()) {
            const auto subOps = sub->get_ordered_ops();
            for (size_t s = 0; s < subOps.size(); ++s) {
              const std::shared_ptr<ov::Node>& sn = subOps[s];
              if (ov::is_type<ov::op::v0::Parameter>(sn) || ov::is_type<ov::op::v0::Constant>(sn) ||
                  ov::is_type<ov::op::v0::Result>(sn))
                continue;
              std::string snRefused;
              try {
                ov::ResultVector sr;
                for (size_t o = 0; o < sn->get_output_size(); ++o)
                  sr.push_back(std::make_shared<ov::op::v0::Result>(sn->output(o)));
                const auto sc = std::make_shared<ov::Model>(sr, sub->get_parameters());
                backend.compileIslandModel(sc->clone(), precision, standalone, std::string(), "probe-bisect-sub");
              } catch (const std::exception& e) {
                snRefused = e.what();
              }
              if (!snRefused.empty()) {
                diagRefusedModelParts(opName + " FIRST_REFUSING_SUBNODE #" + std::to_string(i) + "/" +
                                          std::to_string(b) + " #" + std::to_string(s) + " " +
                                          sn->get_type_info().name + "@" + sn->get_type_info().version_id,
                                      snRefused);
                break;
              }
            }
          }
        }
      }
      return;
    }
  }
  diagRefusedModelParts(opName + " FIRST_REFUSING_NODE none", "every node prefix compiled");
}
}  // namespace

kernelspec::ProbeResult OpenVinoExprLane::probeEmission(const kernelspec::KernelLane<OpenVinoExprLane>& tables,
                                                        const kernelspec::RowDispatch& dispatch) {
  kernelspec::ProbeResult result;
  result.available = true;
  const bool useDispatchMemo = dispatch.slot.compilation.isDefault() && !DSP_DIAG_ENABLED(COMPILE);
  std::string dispatchKey;
  bool hasDispatchKey = false;
  if (useDispatchMemo) {
    hasDispatchKey = buildProbeDispatchKey(dispatch, dispatchKey);
    if (hasDispatchKey && lookupProbeDispatch(dispatchKey, result.rejection)) {
      return result;
    }
  }
  try {
    kernelspec::RowDispatch probe = dispatch;
    // dispatchKernelOf, not a hand-copied slot.inputs loop: it is the one
    // place that already knows kernel.inputs is slot.inputs + runtimeState
    // (RowDispatchStages.cpp), which is exactly what bindSlot's size check
    // below expects streams to cover.
    const kernelspec::DispatchKernel kernel = kernelspec::dispatchKernelOf(probe, tables);

    // Every operand is bound as buildIsland binds it. A slot operand goes
    // through the backend's own binding (OpenVinoGraphBackend::
    // islandParameterElementOf / islandParameter): f16 is read as f32
    // without a native FP16 ISA, and every f16, bf16, f64, i64 or u64
    // Parameter is StorageExact. It is then presented as its declared type
    // (presentedOpenVinoStream). A runtime-state operand is bound at its own
    // element type, as buildIsland binds runtime state. A probe whose 16-bit
    // Parameters were unmarked had them retyped to f32 by the plugin's
    // precision pass, which no island build allows: StorageBitcast saw an f32
    // source (concat, pad, rope, triu, ... BFLOAT16), and Select and
    // ScatterUpdate met an f32 operand beside an f16 or bf16 one (pad, triu,
    // matrix_band_part, the rope family, sru).
    OpenVinoExprLane lane;
    ov::ParameterVector parameters;
    for (size_t i = 0; i < kernel.inputs.size(); ++i) {
      const kernelspec::SlotOperand& input = kernel.inputs[i];
      const ov::PartialShape shape = probePartialShapeOf(input.shape);
      const ov::element::Type stored = tokenStorage(input.type);
      auto parameter =
          i < probe.slot.inputs.size()
              ? OpenVinoGraphBackend::islandParameter(OpenVinoGraphBackend::islandParameterElementOf(stored, false),
                                                      shape)
              : std::make_shared<ov::op::v0::Parameter>(stored, shape);
      parameters.push_back(parameter);
      lane.streams.push_back(presentedOpenVinoStream(parameter->output(0), input.type));
    }

    // The island build's own emission (emitOpenVinoKernel, which
    // emitOpenVinoDispatch calls): every statement this row's admitted graph
    // reaches.
    EmittedOpenVinoSlot emitted = emitOpenVinoKernel(lane, tables, probe);

    // The island's Results: every output but one the plan elided (ADR-0141), which no boundary exposes.
    ov::ResultVector results;
    for (size_t k = 0; k < lane.kernelOutputs.size(); ++k) {
      if (kernelspec::slotOutputElided(probe.slot, k)) continue;
      results.push_back(std::make_shared<ov::op::v0::Result>(lane.kernelOutputs[k]));
    }
    // Then the island build's sweep over this one-slot island once its Results exist (sweepEmittedIsland): the
    // register-pressure cuts and the fusion group buildIsland places.
    ov::NodeVector roots(results.begin(), results.end());
    roots.insert(roots.end(), parameters.begin(), parameters.end());
    (void)sweepEmittedIsland({std::move(emitted)}, roots);
    // ov::Model's constructor topologically validates the graph it is given,
    // which checks each node's own types and no more: the plugin's passes
    // re-type and fuse the graph afterwards, and a model they leave
    // inconsistent fails only in the compile. The model therefore goes through
    // the backend's own compile step -- its ov::Core, the "CPU" device and its
    // properties, exactly what buildIsland gives an island -- under every
    // precision an island holding this dispatch can be compiled under
    // (OpenVinoGraphBackend::islandPrecisionsOf): the island's own precision
    // follows from all of its dispatches, so a row that compiles under the bf16
    // hint alone in its island is also compiled without it, as it is beside a
    // dispatch that computes another type. A refusal under any of them is the
    // decline, so a row the probe admits is a row every island build compiles.
    // Never executed, discarded on return. A model this process already
    // compiled under a precision has that compile's verdict (probeModelKeyOf).
    //
    // The compile step follows the admitting plan's artifact policy
    // (SlotDescriptor::compilation, which the probe cache keys): the bundle,
    // then the compiled-model tier, then compile_model only when the policy
    // allows runtime compilation, and an export into the policy's output
    // directory, so bundle generation carries the probe models a bundle-only
    // plan's admission imports. The in-process verdict memo stands in for that
    // step under the standalone policy alone: under any other it would skip the
    // bundle lookup or the export. A bundle-only model neither the bundle nor
    // the tier serves is not a compile refusal: the slot is outside what this
    // plan may build (COMPILE_SCOPE) and runs elsewhere, never compiled here.
    const GraphCompilationPolicy& policy = probe.slot.compilation;
    const bool memoized = policy.isDefault();
    auto model = std::make_shared<ov::Model>(results, parameters);
    OpenVinoGraphBackend& backend = OpenVinoGraphBackend::getInstance();
    ProbeModelKey modelKey;
    const bool keyed = probeModelKeyOf(model, modelKey);
    std::string operandTypes;
    for (const auto& parameter : parameters)
      operandTypes += (operandTypes.empty() ? "" : ",") + parameter->get_element_type().get_type_name();
    for (const ov::element::Type& precision : OpenVinoGraphBackend::islandPrecisionsOf(probe)) {
      const ProbeModelKey key = probeCompileKeyOf(modelKey, precision);
      std::string refusal;
      std::string missingArtifact;
      if (memoized && keyed && lookupProbeCompile(key, refusal)) {
        // A verdict this process already reached for this exact keyed model and config.
        DSP_DIAG(COMPILE, "OPENVINO_PROBE_CACHE %s operands=%s precision=%s verdict=%s source=memo config=%s",
                 probe.slot.opName.c_str(), operandTypes.c_str(), precision.get_type_name().c_str(),
                 refusal.empty() ? "admit" : "refuse",
                 OpenVinoGraphBackend::compileConfigFingerprint(precision).c_str());
      } else {
        int loadedFromCache = -1;  // -1: compile_model threw, so there is no CompiledModel to ask
        try {
          OpenVinoGraphBackend::ModelSource source = OpenVinoGraphBackend::ModelSource::COMPILED;
          const ov::CompiledModel compiled =
              backend.compileIslandModel(model, precision, policy, std::string(), "probe", &source);
          // 1: imported from the compiled-model tier or the bundle (KernelArtifactStore), as an island is.
          loadedFromCache = source == OpenVinoGraphBackend::ModelSource::COMPILED ? 0 : 1;
        } catch (const OpenVinoGraphBackend::MissingArtifact& e) {
          // Bundle-only and nothing serves the model: no compile ran, nothing was refused.
          missingArtifact = e.what();
        } catch (const std::exception& e) {
          refusal = e.what();
          // An exception with no message still refused the model.
          if (refusal.empty()) refusal = "compile_model threw an exception with no message";
        }
        if (!missingArtifact.empty()) {
          DSP_DIAG(COMPILE,
                   "OPENVINO_PROBE_CACHE %s operands=%s precision=%s verdict=decline source=bundle-only-miss "
                   "config=%s",
                   probe.slot.opName.c_str(), operandTypes.c_str(), precision.get_type_name().c_str(),
                   OpenVinoGraphBackend::compileConfigFingerprint(precision).c_str());
        } else {
          DSP_DIAG(COMPILE,
                   "OPENVINO_PROBE_CACHE %s operands=%s precision=%s verdict=%s source=compile loaded_from_cache=%d "
                   "config=%s",
                   probe.slot.opName.c_str(), operandTypes.c_str(), precision.get_type_name().c_str(),
                   refusal.empty() ? "admit" : "refuse", loadedFromCache,
                   OpenVinoGraphBackend::compileConfigFingerprint(precision).c_str());
          if (!refusal.empty()) diagRefusedProbeModel(probe, model, precision, refusal);
          if (memoized && keyed) storeProbeCompile(key, refusal);
        }
      }
      if (!missingArtifact.empty()) {
        result.verdict = kernelspec::RouteVerdict::decline(
            kernelspec::RouteCause::COMPILE_SCOPE,
            std::string("bundle-only: no precompiled OpenVINO model serves this slot under inference precision ") +
                precision.get_type_name() + ": " + missingArtifact);
        break;
      }
      if (!refusal.empty()) {
        result.rejection = std::string("OpenVINO's compile_model refused the emitted model under inference precision ") +
                           precision.get_type_name() + ": " +
                           OpenVinoGraphBackend::withoutProcessNodeCounters(refusal);
        while (!result.rejection.empty() &&
               (result.rejection.back() == '\n' || result.rejection.back() == '\r' ||
                result.rejection.back() == ' ' || result.rejection.back() == '\t')) {
          result.rejection.pop_back();
        }
        break;
      }
    }
  } catch (const std::exception& e) {
    // The probe's rejections go out free of process-global node counters (OpenVinoGraphBackend.h); the memo and the
    // COMPILE diagnostics (diagRefusedProbeModel) keep the raw text.
    if (DSP_DIAG_ENABLED(COMPILE)) {
      std::string opCtx = "op=" + dispatch.slot.opName + " inputs=[";
      for (size_t i = 0; i < dispatch.slot.inputs.size(); ++i) {
        if (i) opCtx += ",";
        opCtx += DataTypeUtils::asString(dispatch.slot.inputs[i].type) + "{";
        for (size_t d = 0; d < dispatch.slot.inputs[i].shape.size(); ++d) {
          if (d) opCtx += ",";
          opCtx += std::to_string(dispatch.slot.inputs[i].shape[d]);
        }
        opCtx += "}";
      }
      opCtx += "] outputs=[";
      for (size_t i = 0; i < dispatch.slot.outputs.size(); ++i) {
        if (i) opCtx += ",";
        opCtx += DataTypeUtils::asString(dispatch.slot.outputs[i].type) + "{";
        for (size_t d = 0; d < dispatch.slot.outputs[i].shape.size(); ++d) {
          if (d) opCtx += ",";
          opCtx += std::to_string(dispatch.slot.outputs[i].shape[d]);
        }
        opCtx += "}";
      }
      opCtx += "]";
      DSP_DIAG(COMPILE, "OPENVINO_PROBE_THROW %s: %s", opCtx.c_str(), e.what());
    }
    result.rejection =
        std::string("real emission threw: ") + OpenVinoGraphBackend::withoutProcessNodeCounters(e.what());
    while (!result.rejection.empty() &&
           (result.rejection.back() == '\n' || result.rejection.back() == '\r' ||
            result.rejection.back() == ' ' || result.rejection.back() == '\t')) {
      result.rejection.pop_back();
    }
  } catch (...) {
    result.rejection = "real emission threw an unknown exception";
  }
  if (hasDispatchKey && result.verdict.empty()) {
    storeProbeDispatch(dispatchKey, result.rejection);
  }
  return result;
}

}  // namespace graph
}  // namespace sd

#endif  // HAVE_OPENVINO
