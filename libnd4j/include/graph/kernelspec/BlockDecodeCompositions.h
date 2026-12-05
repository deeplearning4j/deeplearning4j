/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_BLOCK_DECODE_COMPOSITIONS_H
#define LIBND4J_KERNELSPEC_BLOCK_DECODE_COMPOSITIONS_H

// Central quantized-block decode compositions (ADR-0184).
//
// A quantized block format is a bit layout, not an operation. Its decode is therefore composed from the raw-bit
// primitives every lane already maps -- INPUT_GATHER byte reads at computed offsets, BIT_AND / BIT_OR / BIT_XOR, SHL /
// SHR, CONVERT, BITCAST, SELECT and the FLOAT32 arithmetic -- and instantiated once, here, over an ExprGraph. No lane
// holds a per-format loop, no op name selects a decode, and no table is copied: the block geometry, the bit layouts and
// the equations are GgmlBlockDecodeTemplates.h's single definition (the very template native's ggml_dequantize and
// ggml_qmatmul instantiate over ScalarAccess), and every IQ codebook byte is read from GgmlCodebooks.h's one table
// (through ggml::gridByte) when the row's graph is built.
//
// The two pieces:
//   ExprGraphConversionLane
//                   a ConversionLane (ConversionCompositions.h) whose Value is a node of an ExprGraph. It lets the
//                   central FP8 / narrowing compositions, which are written once over a lane's nine primitives, build
//                   graph bodies instead of running scalars. Every node it makes carries an explicit computeType scope
//                   (the typed walk's rule: a scoped node reads its operands in its scope, so no operand is ever typed
//                   by assumption), and every float node is a separately materialized (noContraction) boundary: the
//                   rounding points the volatile-float scalar adapter states are the rounding points of the graph.
//                   It is NOT ExprGraphLane.h's ExprGraphLane (the kernel templates' lane, whose Value is an Expr):
//                   the two are different types in this one namespace, so they carry different names.
//   the builders    ggmlDequantizeBody(format) and the FP8 / block-scale bodies below.
//
// Everything is built from the call's own integer arguments at admission time and interned by the caller
// (IArgVariants.h); none of it is baked into a static row, because an integer argument is never a runtime-bound body
// input (KernelSpec::requiredIArgs).

#include <graph/kernelspec/KernelExpr.h>

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

class ExprGraphConversionLane {
 public:
  // A node of the lane's graph and the type the composition that made it says it holds. `scoped` is true when the
  // node's own type is decided by the graph itself (an explicit computeType scope, or a CONVERT's target) -- the only
  // operands an explicit CONVERT may read (see convert()).
  struct Value {
    int32_t node = -1;
    DataType type = DataType::UNKNOWN;
    bool scoped = false;
  };

  explicit ExprGraphConversionLane(ExprGraph& graph) : graph_(&graph) {}

  ExprGraph& graph() const { return *graph_; }

  // ── the nine ConversionLane primitives (ConversionCompositions.h) ──────────────────────────────────────────────
  Value constant(double value, DataType type);
  Value bitsConstant(uint64_t bits, DataType type);
  // CONVERT of `x`, which must be a scoped node or another CONVERT: the typed walk converts an operand from the type
  // its own node decides, and from the walk's compute type for any other operand, so an unscoped operand would be
  // read in a type this call cannot name. convertLoaded() is the one entry for a loaded (INPUT / INPUT_GATHER) value.
  Value convert(const Value& x, DataType from, DataType to);
  // Same-width reinterpretation. float -> integer and integer -> float are one BITCAST node (the typed plan types its
  // result as the signed integer pattern / the IEEE float); signed <-> unsigned integers are a wrapping CONVERT.
  Value bitcast(const Value& x, DataType from, DataType to);
  Value unary(ExprOp op, const Value& x, DataType type);
  Value binary(ExprOp op, const Value& a, const Value& b, DataType type);
  Value compare(ExprOp op, const Value& a, const Value& b, DataType type);
  Value select(const Value& p, const Value& a, const Value& b, DataType type);
  Value logical(ExprOp op, const Value& a, const Value& b);

  // ── leaves ─────────────────────────────────────────────────────────────────────────────────────────────────────
  // The destination element's flat C-order index: both 32-bit halves, zero-extended, joined at INT64.
  Value position();
  // INPUT(ordinal) / INPUT_GATHER(ordinal, coords): a loaded value is held in the walk's compute type (the lane
  // widens it on load), so it is unscoped and only convertLoaded() may read it.
  Value input(int32_t ordinal);
  Value gather(int32_t ordinal, const std::vector<Value>& coordinates);
  Value outputCoord(int32_t axis);
  // OUTPUT_EXTENT: the extent of output axis `axis`, named exactly as outputCoord names one (0-based, or counted from
  // the end when negative), the same value for every element of the call's output.
  Value outputExtent(int32_t axis);
  // CONVERT of a loaded value (see input()/gather()) to `to`.
  Value convertLoaded(const Value& x, DataType to);

  void setRoot(const Value& value);
  void addOutput(const Value& value);

 private:
  using Key = std::array<int64_t, 8>;

  Value remember(const Key& key, const Value& value);
  Value find(const Key& key, bool* found) const;
  Value scoped(Expr node, DataType type, bool noContraction, DataType held);
  void requireScoped(const Value& value, const char* what) const;
  Expr handle(const Value& value) const;

  ExprGraph* graph_;
  std::map<Key, Value> nodes_;
};

// True for every GGML block format ggml_dequantize decodes (0..22).
bool ggmlBlockDecodeSupported(int format);

// The fewest packed bytes native's ggml_dequantize accepts for an output of `outputElements` elements of GGML `format`:
// ceil(outputElements / blockElements) whole blocks of blockBytes each (helpers/cpu/ggml_dequantize.cpp:47-51 THROWs a
// buffer holding fewer). -1 for a format with no block geometry, a negative count or a size beyond int64_t. It is the
// extent the dequantize row declares of its GATHERED packed operand (KernelSpec::operandExtent), read from the one
// GgmlBlockDecodeTemplates.h geometry the decode itself and the native kernels read.
int64_t ggmlDequantizeMinPackedBytes(int format, int64_t outputElements);

// The body of `ggml_dequantize` for GGML format `format`: output element e (the destination's flat index) is
// ggml::decode(block e / blockElements, e % blockElements). One INPUT (the packed bytes, read only through
// INPUT_GATHER at computed byte offsets, KernelOperandAlignment::GATHERED); the root is the FLOAT32 decode, which the
// row's store narrows to the output storage exactly as native's static_cast<T>(static_cast<float>(decode)) does.
ExprGraph ggmlDequantizeBody(int format);

// The body of `fp8_dequantize`: decode(code) * scale, in FLOAT32, with decode ConversionCompositions.h's
// composeFp8BitsToFloat. INPUT(0) is the INT8 element holding the raw FP8 byte, INPUT(1) the row's FLOAT32 scale: the
// logical C-order element `row` of the scales (KernelOperandAlignment::PER_ROW), or the one scale native's single-scale
// form shares between every row.
ExprGraph fp8DequantizeBody(bool e4m3);

// True for the four KVQuantFormat codes kv_cache_dequantize decodes (INT8 = 0, FP8_E4M3 = 1, FP8_E5M2 = 2, INT4 = 3).
bool kvCacheDequantizeFormatSupported(int format);

// The body of `kv_cache_dequantize` for KVQuantFormat `format`: element (row, column) is AccT(code) * AccT(scale[row]),
// the product formed in the walk's own compute type (AggregateType<output>, KernelComputeType::OUTPUT_AGGREGATE) and
// narrowed once by the store, over an output [..., rowLen] of ANY rank >= 1 -- native's kvCacheDequantize takes the rows
// along the last axis, a row being one C-order enumerated index of every other axis (a rank-1 output is one row).
// INPUT(0) holds the codes (INT8 / UINT8 read as native's int8_t: sign-extended for INT8, the raw byte for FP8, the
// packed nibble pair for INT4). INT8 and FP8 read the code at the element's own position (KernelOperandAlignment::
// SAME_SHAPE). INT4 packs a row into B = ceil(rowLen / 2) bytes, so the body names the byte through INPUT_GATHER at ONE
// coordinate, its position in the codes' C-order stream, row * B + (column >> 1), with row = position / rowLen and both
// extents read through OUTPUT_EXTENT -- the same body at every rank (KernelOperandAlignment::GATHERED_FLAT: the
// dispatcher restates the leaf over the codes' own axes). INPUT(1) is the row's FLOAT32 scale, the logical C-order element
// `row` of the scales array (KernelOperandAlignment::PER_ROW).
ExprGraph kvCacheDequantizeBody(int format);

// The elements of one quantize block, Q4_0 and Q8_0 alike (helpers/cpu/ggml_quantize.cpp's QK): the stride of the body's
// block base, and the multiple native REQUIREs of the input's element count (ggml_quantize_ops.cpp:38-43), which the
// quantize rows declare as their operand extent (KernelSpec::operandExtent).
constexpr int kGgmlQuantizeBlockElements = 32;

// True for the two block formats native's quantizer writes: GGML_QUANT_Q4_0 = 0 and GGML_QUANT_Q8_0 = 4
// (helpers/ggml_quantize.h's ggmlQuantize).
bool ggmlQuantizeSupported(int quantType);

// The body of `quantize_q4_0` / `quantize_q8_0` for GGML format `quantType`: output byte p of the flat UINT8 block
// stream (block p / blockBytes, byte p % blockBytes) is, exactly as helpers/cpu/ggml_quantize.cpp writes it, the
// little-endian binary16 pattern of the block's scale d (bytes 0 and 1) or a quantized element (the bytes after):
//   Q4_0 (18 bytes): d = max / -8, the signed value of the first element of largest magnitude; qs[j] packs elements 2j
//     (low nibble) and 2j + 1 (high nibble), each clamp(int(x * (1 / d) + 8.5), 0, 15).
//   Q8_0 (34 bytes): d = max |x| / 127; qs[j] = clamp(round-half-away(x[j] * (1 / d)), -128, 127) as int8.
// `1 / d` is 0 where d is 0. INPUT(0) is the float tensor, read only through INPUT_GATHER at the block's 32 element
// positions (KernelOperandAlignment::GATHERED_FLAT: each gather names ONE coordinate, the element's position in the
// input's C-order stream, whatever the input's rank -- native takes it as one flat buffer; the dispatcher restates each
// leaf over the input's own axes, RowDispatchSelect.cpp's resolveFlatGathers), widened or narrowed to FLOAT32 exactly as
// native's `input->cast(FLOAT32)`; every step is a separately rounded FLOAT32 node, and the root is the UINT8 byte.
ExprGraph ggmlQuantizeBody(int quantType);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_BLOCK_DECODE_COMPOSITIONS_H
