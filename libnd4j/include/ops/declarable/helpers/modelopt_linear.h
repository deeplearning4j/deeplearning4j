/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_MODELOPT_LINEAR_H
#define LIBND4J_MODELOPT_LINEAR_H

#include <system/op_boilerplate.h>
#if NOT_EXCLUDED(OP_modelopt_nvfp4_linear) || NOT_EXCLUDED(OP_modelopt_fp8_linear)
#include <array/DataTypeUtils.h>
#include <helpers/shape.h>
#include <math/templatemath.h>
#include <ops/declarable/helpers/helpers.h>
#include <ops/declarable/helpers/reproducible_math.h>
#include <ops/op_types.h>
#include <types/saturating_cast.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace sd {
namespace ops {
namespace helpers {

// The type the ModelOpt linears compute in for activations X, and store their output from: a floating X its
// aggregate type (HALF / BFLOAT16 / FP8 widen to FLOAT, DOUBLE stays DOUBLE); an integer X FLOAT -- the FP32 accumulator
// both tensor-core routes (cuBLASLt's scaled GEMM, the weight-only MMA) accumulate in. An integer activation is a
// value converted once on load; nothing is rounded to the integer type before the final store.
template <typename X>
using ModelOptAcc = std::conditional_t<std::is_integral<X>::value, float, typename simdOps::AggregateType<X>::type>;

// A storage activation: an integer X, or an FP8 X (E4M3 / E5M2). Its values convert once to the compute type
// (ModelOptAcc: FLOAT for both), and nothing is rounded back to its storage before the final store.
template <typename X>
static constexpr bool kModelOptStorageActivation = std::is_integral<X>::value ||
                                                   std::is_same<X, float8_e4m3>::value ||
                                                   std::is_same<X, float8_e5m2>::value;

// The element the NVFP4 weights dequantize into before the product (ModelOpt's NVFP4QTensor.dequantize, to the
// activation dtype): X itself for HALF / BFLOAT16 / FLOAT / DOUBLE. A storage activation has no such element --
// rounding a dequantized E2M1 weight to an integer would discard it, and to FP8 would re-quantize it -- so its
// weights dequantize into the compute type.
template <typename X>
using ModelOptElement = std::conditional_t<kModelOptStorageActivation<X>, ModelOptAcc<X>, X>;

// The activation and output storage the ModelOpt linears compute over: every compiled numeric type -- the float
// and integer types the kernels' SD_NUMERIC_TYPES selectors name (DECLARE_TYPES' ALL_FLOATS and ALL_INTS), and the
// two FP8 storages, which sit outside the shared lists (types.h's SD_FP8_TYPES_L) and are dispatched by their own
// explicit cases. BOOL and the strings are not numeric. Guarded by the exact HAS_* macros storeModelOptOutput uses
// below so a selective build refuses any uncompiled dtype on the host before launch on both CPU and CUDA.
SD_INLINE bool modelOptActivationTypeAdmitted(DataType type) {
  switch (type) {
#ifdef HAS_FLOAT16
    case DataType::HALF: return true;
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16: return true;
#endif
#ifdef HAS_FLOAT32
    case DataType::FLOAT32: return true;
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE: return true;
#endif
#ifdef HAS_INT8
    case DataType::INT8: return true;
#endif
#ifdef HAS_INT16
    case DataType::INT16: return true;
#endif
#ifdef HAS_INT32
    case DataType::INT32: return true;
#endif
#ifdef HAS_INT64
    case DataType::INT64: return true;
#endif
#ifdef HAS_UINT8
    case DataType::UINT8: return true;
#endif
#ifdef HAS_UINT16
    case DataType::UINT16: return true;
#endif
#ifdef HAS_UINT32
    case DataType::UINT32: return true;
#endif
#ifdef HAS_UNSIGNEDLONG
    case DataType::UINT64: return true;
#endif
#ifdef HAS_FLOAT8
    case DataType::FLOAT8:
    case DataType::FLOAT8_E5M2:
      return true;
#endif
    default:
      return false;
  }
}

// Tag selecting runtime-dispatched store across all admitted output dtypes (avoids O(14x14) template blowup
// while keeping the hot <X, X> and <X, float> paths statically typed on both CPU and CUDA).
struct ModelOptDynamicOutput {};

// Single host/device output store shared by CPU and CUDA native ModelOpt kernels, kept directly next to
// modelOptActivationTypeAdmitted with the exact same HAS_* guards so the predicate and store cannot drift apart.
template <typename AccT>
SD_HOST_DEVICE SD_INLINE void storeModelOptOutput(void* outBuf, DataType outType, LongType offset, AccT sum) {
  switch (outType) {
#ifdef HAS_FLOAT16
    case DataType::HALF:
      static_cast<float16*>(outBuf)[offset] = sd::sd_cast<AccT, float16>(sum);
      return;
#endif
#ifdef HAS_BFLOAT16
    case DataType::BFLOAT16:
      static_cast<bfloat16*>(outBuf)[offset] = sd::sd_cast<AccT, bfloat16>(sum);
      return;
#endif
#ifdef HAS_FLOAT32
    case DataType::FLOAT32:
      static_cast<float*>(outBuf)[offset] = sd::sd_cast<AccT, float>(sum);
      return;
#endif
#ifdef HAS_DOUBLE
    case DataType::DOUBLE:
      static_cast<double*>(outBuf)[offset] = sd::sd_cast<AccT, double>(sum);
      return;
#endif
#ifdef HAS_INT8
    case DataType::INT8:
      static_cast<int8_t*>(outBuf)[offset] = sd::sd_cast<AccT, int8_t>(sum);
      return;
#endif
#ifdef HAS_INT16
    case DataType::INT16:
      static_cast<int16_t*>(outBuf)[offset] = sd::sd_cast<AccT, int16_t>(sum);
      return;
#endif
#ifdef HAS_INT32
    case DataType::INT32:
      static_cast<int32_t*>(outBuf)[offset] = sd::sd_cast<AccT, int32_t>(sum);
      return;
#endif
#ifdef HAS_INT64
    case DataType::INT64:
      static_cast<LongType*>(outBuf)[offset] = sd::sd_cast<AccT, LongType>(sum);
      return;
#endif
#ifdef HAS_UINT8
    case DataType::UINT8:
      static_cast<uint8_t*>(outBuf)[offset] = sd::sd_cast<AccT, uint8_t>(sum);
      return;
#endif
#ifdef HAS_UINT16
    case DataType::UINT16:
      static_cast<uint16_t*>(outBuf)[offset] = sd::sd_cast<AccT, uint16_t>(sum);
      return;
#endif
#ifdef HAS_UINT32
    case DataType::UINT32:
      static_cast<uint32_t*>(outBuf)[offset] = sd::sd_cast<AccT, uint32_t>(sum);
      return;
#endif
#ifdef HAS_UNSIGNEDLONG
    case DataType::UINT64:
      static_cast<uint64_t*>(outBuf)[offset] = sd::sd_cast<AccT, uint64_t>(sum);
      return;
#endif
#ifdef HAS_FLOAT8
    case DataType::FLOAT8:
      static_cast<float8_e4m3*>(outBuf)[offset] = sd::sd_cast<AccT, float8_e4m3>(sum);
      return;
    case DataType::FLOAT8_E5M2:
      static_cast<float8_e5m2*>(outBuf)[offset] = sd::sd_cast<AccT, float8_e5m2>(sum);
      return;
#endif
    default:
#if defined(__CUDA_ARCH__)
      __trap();
#else
      // Unreachable behind modelOptActivationTypeAdmitted() (checked before samediff::Threads dispatch).
      throw std::invalid_argument("ModelOpt linear: unsupported output dtype");
#endif
  }
}

template <typename T>
SD_HOST_DEVICE SD_INLINE bool modelOptValidScale(T value) {
  return value > static_cast<T>(0) && math::sd_isfin<T>(value);
}

// Per-element scale validation fused into the device kernels that read the
// scales: the single on-stream source of truth (captured, replayed, and observed
// at the caller's stream completion boundary). The device trap remains active in
// release builds (plain assert() disappears under NDEBUG). Host callers validate
// every scale, with exceptions, before reading any.
template <typename T>
SD_HOST_DEVICE SD_INLINE T modelOptScaleChecked(T value) {
#if defined(__CUDA_ARCH__)
  if (!modelOptValidScale<T>(value)) __trap();
#endif
  return value;
}

// ModelOpt NVFP4QTensor.dequantize: S(blockScale * globalScale), then
// S(e2m1 * scale), THEN one conversion to Z (the activation dtype, or its
// tensor-core element; for an integer or FP8 activation the compute type,
// ModelOptElement). Every E2M1 code is exact in S.
// Source: NVIDIA/Model-Optimizer modelopt/torch/quantization/qtensor/nvfp4_tensor.py.
template <typename Z, typename S>
SD_HOST_DEVICE SD_INLINE Z modelOptNvfp4Weight(float4_e2m1 code, S blockScale, S globalScale) {
  const S scale = reproducible::multiply<S>(blockScale, globalScale);
  return static_cast<Z>(reproducible::multiply<S>(static_cast<S>(code), scale));
}

// ModelOpt tensor_quant.py _fp8_eager: x / inputScale clamped to Q's finite
// range, then converted to Q (sd_saturate: saturating round to nearest even,
// NaN stays NaN). inputScale is the exported dequantization scale, NOT amax or
// its reciprocal.
template <typename Q, typename AccT>
SD_HOST_DEVICE SD_INLINE Q modelOptQuantize(AccT x, AccT inputScale) {
  return math::sd_saturate<AccT, Q>(reproducible::divide<AccT>(x, inputScale));
}

// The quantized activation re-expanded: Q(x) * inputScale.
template <typename Q, typename AccT>
SD_HOST_DEVICE SD_INLINE AccT modelOptFakeQuantize(AccT x, AccT inputScale) {
  return reproducible::multiply<AccT>(static_cast<AccT>(modelOptQuantize<Q, AccT>(x, inputScale)), inputScale);
}

// Whether a[0, N) and b[0, N) hold the same bits, compared a word at a time.
template <typename T, int N>
SD_HOST_DEVICE SD_INLINE bool modelOptSameBits(const T* a, const T* b) {
  constexpr int kBytes = static_cast<int>(sizeof(T)) * N;
  using Word = std::conditional_t<kBytes % 4 == 0, uint32_t, std::conditional_t<kBytes % 2 == 0, uint16_t, uint8_t>>;
  bool same = true;
  for (int offset = 0; offset < kBytes; offset += static_cast<int>(sizeof(Word))) {
    Word left;
    Word right;
    memcpy(&left, reinterpret_cast<const unsigned char*>(a) + offset, sizeof(Word));
    memcpy(&right, reinterpret_cast<const unsigned char*>(b) + offset, sizeof(Word));
    same &= left == right;
  }
  return same;
}

// modelOptQuantize of N consecutive elements by one inputScale s, without a
// division per element. With y = RN(1/s), e the machine epsilon of AccT (twice
// its unit roundoff u),
//   lower = RN(y * (1 - 2e)) and upper = RN(y * (1 + 2e))
// satisfy lower * s <= (1 + u)^2 (1 - 4u) < 1 < (1 - u)^2 (1 + 4u) <= upper * s
// when both are normal and finite (bracketing, checked once). So the reals
// x * lower and x * upper enclose x / s, and as rounding and the saturating
// conversion are monotone, the codes of RN(x * lower) and RN(x * upper)
// enclose the code of RN(x / s), modelOptQuantize(x). When they are the same
// code, it is modelOptQuantize(x)'s: all three values carry x's sign, zeros
// included, and every NaN converts to the canonical NaN. A group with an
// element whose two codes differ (one within a few u of a rounding boundary of
// Q: about one element in 10^5) is quantized element by element with
// modelOptQuantize, as is every group when the scale does not bracket.
template <typename Q, typename AccT>
struct ModelOptQuantizer {
  AccT inputScale;
  AccT lower;
  AccT upper;
  bool bracketing;

  SD_HOST_DEVICE SD_INLINE static ModelOptQuantizer of(AccT inputScale) {
    const AccT one = static_cast<AccT>(1);
    const AccT margin = static_cast<AccT>(2) * DataTypeUtils::eps<AccT>();
    const AccT reciprocal = reproducible::divide<AccT>(one, inputScale);
    ModelOptQuantizer quantizer;
    quantizer.inputScale = inputScale;
    quantizer.lower = reproducible::multiply<AccT>(reciprocal, one - margin);
    quantizer.upper = reproducible::multiply<AccT>(reciprocal, one + margin);
    quantizer.bracketing =
        quantizer.lower >= std::numeric_limits<AccT>::min() && quantizer.upper <= std::numeric_limits<AccT>::max();
    return quantizer;
  }

  // codes[i] = modelOptQuantize<Q, AccT>(values[i], inputScale) for i < N.
  template <int N>
  SD_HOST_DEVICE SD_INLINE void quantize(const AccT* values, Q* codes) const {
    static_assert(N % 2 == 0, "the codes convert in pairs");
    AccT low[N];
    AccT high[N];
    for (int i = 0; i < N; i++) {
      low[i] = reproducible::multiply<AccT>(values[i], lower);
      high[i] = reproducible::multiply<AccT>(values[i], upper);
    }
    Q highCodes[N];
    for (int i = 0; i < N; i += 2) {
      math::sd_saturate_n<AccT, Q, 2>(low + i, codes + i);
      math::sd_saturate_n<AccT, Q, 2>(high + i, highCodes + i);
    }
    if (!bracketing || !modelOptSameBits<Q, N>(codes, highCodes))
      for (int i = 0; i < N; i++) codes[i] = modelOptQuantize<Q, AccT>(values[i], inputScale);
  }
};

// Format policies: each format's storage types plus the per-element arithmetic
// every native kernel shares (the general and tiled kernels here, the CPU
// kernel, and WeightOnlyGemm):
//  - weightScale(scale, second): the per-tensor weight factor;
//  - activation<AccT>(x, second): the activation as the format consumes it;
//  - weight<X, AccT>(...): the dequantized weight (n, k) of a strided view.
// second is the format's scalar FP32 scale: the NVFP4 global scale, or the FP8
// static input scale.

// W [N, K/2] packed E2M1 (even k in the low nibble); block scales [N, K/16]
// E4M3; FP32 global scale.
struct ModelOptNvfp4 {
  using Weight = float4_e2m1;
  using Storage = uint8_t;
  using ScaleStorage = float8_e4m3;
  using Scale = float;
  static constexpr bool kHasSecondScale = true;
  static constexpr int kWeightsPerStorage = Weight::codesPer<Storage>();
  static constexpr int kBlockLength = 16;
  static_assert(kBlockLength % kWeightsPerStorage == 0, "an NVFP4 block covers whole storage words");
  static constexpr const char* kName = "NVFP4";
  static constexpr const char* kInvalidScale = "ModelOpt NVFP4 linear: every block scale must be positive and finite";

  SD_HOST_DEVICE SD_INLINE static Scale weightScale(const ScaleStorage*, Scale globalScale) { return globalScale; }

  template <typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT activation(AccT value, Scale) {
    return value;
  }

  template <typename X, typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT weight(const Storage* w, const LongType* ws, const ScaleStorage* scale,
                                              const LongType* ss, Scale globalScale, LongType n, LongType k,
                                              LongType = 0) {
    const Weight code = Weight::unpack(w[n * ws[0] + (k / kWeightsPerStorage) * ws[1]],
                                       static_cast<int>(k % kWeightsPerStorage));
    const Scale blockScale = modelOptScaleChecked(static_cast<Scale>(scale[n * ss[0] + (k / kBlockLength) * ss[1]]));
    return static_cast<AccT>(modelOptNvfp4Weight<ModelOptElement<X>, Scale>(code, blockScale, globalScale));
  }
};

// W [N, K] E4M3; FP32 per-tensor weight scale; FP32 static input scale, the
// activations quantized to E4M3 per element.
struct ModelOptFp8 {
  using Weight = float8_e4m3;
  using Activation = float8_e4m3;
  using Storage = float8_e4m3;
  using ScaleStorage = float;
  using Scale = float;
  static constexpr bool kHasSecondScale = true;
  static constexpr const char* kName = "FP8";
  static constexpr const char* kInvalidScale = "ModelOpt FP8 linear: weight scale must be positive and finite";

  SD_HOST_DEVICE SD_INLINE static Scale weightScale(const ScaleStorage* scale, Scale) {
    return modelOptScaleChecked(static_cast<Scale>(scale[0]));
  }

  template <typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT activation(AccT value, Scale inputScale) {
    return modelOptFakeQuantize<Activation, AccT>(value, static_cast<AccT>(inputScale));
  }

  template <typename X, typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT weight(const Storage* w, const LongType* ws, const ScaleStorage*,
                                              const LongType*, Scale weightScale, LongType n, LongType k,
                                              LongType = 0) {
    return reproducible::multiply<AccT>(static_cast<AccT>(w[n * ws[0] + k * ws[1]]), static_cast<AccT>(weightScale));
  }
};

// Weight-only FP8 (W8A16 / W8A32): W [N, K] E4M3; FP32 per-tensor ([], [1],
// [1, 1]) or per-channel ([N], [N, 1]) weight scale; unquantized activations X.
struct ModelOptFp8WeightOnly {
  using Weight = float8_e4m3;
  using Activation = float8_e4m3;
  using Storage = float8_e4m3;
  using ScaleStorage = float;
  using Scale = float;
  static constexpr bool kHasSecondScale = false;
  static constexpr const char* kName = "FP8-WO";
  static constexpr const char* kInvalidScale = "ModelOpt FP8 linear: weight scale must be positive and finite";

  SD_HOST_DEVICE SD_INLINE static Scale weightScale(const ScaleStorage*, Scale) { return static_cast<Scale>(1); }

  template <typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT activation(AccT value, Scale) {
    return value;
  }

  template <typename X, typename AccT>
  SD_HOST_DEVICE SD_INLINE static AccT weight(const Storage* w, const LongType* ws, const ScaleStorage* scale,
                                              const LongType*, Scale, LongType n, LongType k, LongType scaleStride) {
    const Scale s = modelOptScaleChecked(static_cast<Scale>(scale[n * scaleStride]));
    return reproducible::multiply<AccT>(static_cast<AccT>(w[n * ws[0] + k * ws[1]]), static_cast<AccT>(s));
  }
};

// Valid weightScale shapes for 3-input weight-only modelopt_fp8_linear:
// per-tensor ([], [1], [1, 1]) or per-channel ([N], [N, 1]).
SD_INLINE bool modelOptFp8WeightOnlyScaleShapeValid(const LongType* wsShape, LongType n) {
  if (shape::isEmptyConst(wsShape)) return false;
  const int r = shape::rank(wsShape);
  if (r == 0) return shape::length(wsShape) == 1;
  if (r == 1) return shape::sizeAt(wsShape, 0) == 1 || shape::sizeAt(wsShape, 0) == n;
  if (r == 2) return (shape::sizeAt(wsShape, 0) == 1 || shape::sizeAt(wsShape, 0) == n) &&
                     shape::sizeAt(wsShape, 1) == 1;
  return false;
}

// Stride along output-channel dimension N for ModelOptFp8WeightOnly scales:
// 0 for per-tensor (length == 1), otherwise stride(0) for [N] or [N, 1].
SD_HOST_DEVICE SD_INLINE LongType modelOptFp8ScaleChannelStride(const LongType* wsShape) {
  return shape::length(wsShape) == 1 ? 0 : shape::stride(wsShape)[0];
}

// Host validation of host-current scales, throwing std::invalid_argument: the
// format's scalar scale, and every element of its scale tensor (any rank or view).
template <typename Format>
void modelOptCheckSecondScale(NDArray* secondScale) {
  using Scale = typename Format::Scale;
  if (!modelOptValidScale<Scale>(secondScale->bufferAsT<Scale>()[0]))
    throw std::invalid_argument("ModelOpt linear: global/input scale must be positive and finite");
}

template <typename Format>
void modelOptCheckScaleTensor(NDArray* scale) {
  using Scale = typename Format::Scale;
  if (scale->isEmpty()) return;
  const auto* values = scale->bufferAsT<typename Format::ScaleStorage>();
  const int rank = scale->rankOf();
  const LongType* shapeOf = scale->shapeOf();
  const LongType* strides = scale->stridesOf();
  const LongType length = scale->lengthOf();
  for (LongType linear = 0; linear < length; ++linear) {
    LongType coords[SD_MAX_RANK];
    INDEX2COORDS(linear, rank, shapeOf, coords);
    LongType offset = 0;
    COORDS2INDEX(rank, strides, coords, offset);
    if (!modelOptValidScale<Scale>(static_cast<Scale>(values[offset]))) throw std::invalid_argument(Format::kInvalidScale);
  }
}

// z = x . dequantize(w)^T in Format, computed in ModelOptAcc<X>. x dispatches
// over the numeric types (SD_NUMERIC_TYPES, plus the two FP8 storages by
// explicit cases); z's dtype is x's, or FLOAT32 -- the op's two output
// contracts, the only two dispatched. The store is sd_cast: an integer z
// truncates toward zero and clamps to z's range (NaN to 0), an FP8 z is
// float8's own conversion (round to nearest even; E4M3 saturates finite values
// to +-448, E5M2 overflows to infinity), another floating z a plain
// conversion. scale is the format's scale tensor and secondScale its scalar
// scale.
template <typename Format>
SD_LIB_HIDDEN void modelOptLinear(LaunchContext* context, NDArray* x, NDArray* w, NDArray* scale,
                                  NDArray* secondScale, NDArray* z);

// ─── Shared ModelOpt FP8 (E4M3FN) -> NVFP4 scalar quantizer math ────────────

SD_HOST_DEVICE SD_INLINE float modelOptDecodeE4m3Pos(uint8_t magCode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2 = 0u;
  const uint16_t packed = static_cast<uint16_t>(magCode);
  asm("{cvt.rn.f16x2.e4m3x2 %0, %1;}" : "=r"(h2) : "h"(packed));
  return __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu)));
#else
  const uint32_t exp = static_cast<uint32_t>(magCode) >> 3;
  const uint32_t mant = static_cast<uint32_t>(magCode) & 7u;
  if (exp == 0u) {
    return static_cast<float>(mant) * (1.0f / 512.0f);
  }
  const uint32_t bits = ((exp + 120u) << 23) | (mant << 20);
  float val = 0.0f;
  memcpy(&val, &bits, sizeof(float));
  return val;
#endif
}

// Branchless O(1) IEEE-754 rounding of non-negative value in [0, 464) to E4M3FN magnitude code [0..126],
// ties to even code (bit-identical to MtpDraftLmHeadQuantizer.encodeE4m3).
SD_HOST_DEVICE SD_INLINE uint8_t modelOptEncodeE4m3Pos(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed = 0u;
  const float pos = value > 0.0f ? value : 0.0f;
  asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}" : "=h"(packed) : "f"(pos), "f"(0.0f));
  return static_cast<uint8_t>(packed & 0x7Fu);
#else
  if (value < 0.015625f) {
    // Subnormal range [0, 2^-6): step is 2^-9, rintf rounds half-to-even (returns 0..8).
#if defined(__CUDA_ARCH__)
    return static_cast<uint8_t>(__float2int_rn(value * 512.0f));
#else
    return static_cast<uint8_t>(std::nearbyintf(value * 512.0f));
#endif
  }
  uint32_t bits = 0u;
  memcpy(&bits, &value, sizeof(uint32_t));
  const uint32_t rounded = bits + 0x7FFFFu + ((bits >> 20) & 1u);
  const uint32_t code = (rounded >> 20) - 960u;
  return static_cast<uint8_t>(code > 126u ? 126u : code);
#endif
}

// Non-negative E2M1 magnitude code {0..7}, nearest with ties to even code
// (bit-identical to MtpDraftLmHeadQuantizer.encodeE2m1Pos).
SD_HOST_DEVICE SD_INLINE uint8_t modelOptEncodeE2m1Pos(float mag) {
  if (mag < 1.75f) {
    if (mag < 0.75f) return mag > 0.25f ? 1u : 0u;
    if (mag < 1.25f) return 2u;
    return mag > 1.25f ? 3u : 2u;
  }
  if (mag < 3.5f) {
    if (mag < 2.5f) return 4u;
    return mag > 2.5f ? 5u : 4u;
  }
  if (mag < 5.0f) return 6u;
  return mag > 5.0f ? 7u : 6u;
}

SD_LIB_HIDDEN void modelOptFp8ToNvfp4(LaunchContext* context, NDArray* fp8Weight, NDArray* weightScale,
                                      NDArray* packed, NDArray* blockScales, NDArray* globalScale);

// Precomputed NVFP4 global abs-max handoff: eliminates the standalone full-tensor DRAM read
// pass of modelOptQuantizeXToNvfp4AmaxKernel when the producer op (silu_and_mul / swish_mul /
// rms_norm / skip_rms_norm) already holds the exact output BF16/FP16 bits in registers.
// Active on CUDA sm_100+ (Blackwell NVFP4 cuBLASLt W4A4 prefill) or when ND4J_MODELOPT_FUSE_AMAX=1.
// Kill switch: ND4J_MODELOPT_FUSE_AMAX=0.
SD_LIB_HIDDEN bool modelOptArmPrecomputedAmax(LaunchContext* context, NDArray* out);
SD_LIB_HIDDEN uint32_t* modelOptClaimPrecomputedAmaxWriter(NDArray* out, void* cudaStream);
SD_LIB_HIDDEN void modelOptFinalizePrecomputedAmax(LaunchContext* context, NDArray* out);
SD_LIB_HIDDEN bool modelOptPrecomputedAmaxMatches(LaunchContext* context, NDArray* arr);
SD_LIB_HIDDEN void modelOptRefreshPrecomputedAmaxTick(LaunchContext* context, NDArray* viewOut);
SD_LIB_HIDDEN void modelOptClearPrecomputedAmax();

}  // namespace helpers
}  // namespace ops
}  // namespace sd
#endif
#endif
