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

#ifndef LIBND4J_KERNELSPEC_DENSERECURRENCEREGIONMAPPING_H
#define LIBND4J_KERNELSPEC_DENSERECURRENCEREGIONMAPPING_H

#include <array/NDArray.h>
#include <graph/kernelspec/DenseRecurrenceContract.h>
#include <graph/kernelspec/RowDispatch.h>

#include <string>
#include <vector>

// ADR-0159 Section 3b (item E): the DENSE_RECURRENCE/1 convenience builder,
// sibling to ScanFillRegionMapping.h's PREFIX_SCAN/1 and FILL/1 builders. lstmLayer/gru already have
// a central classifier (RowDispatchSelect.cpp's `row->denseRecurrenceExpansion != NONE` branch calls
// describeDenseRecurrenceContract and sets RowDispatch::kind = RowProgramKind::DENSE_RECURRENCE) and
// a central attribute projection (RowDispatch.cpp's dispatchProgramMetadata DENSE_RECURRENCE case) --
// this header is the ProgramApiMapping a cuDNN/oneDNN/MIOpen VendorPrimitive registers to match that
// projection, plus the one shared decode (decodeDenseRecurrenceRegion) every such primitive calls
// instead of hand-parsing callInts/callReals/callText itself (mirrors decodeWindowRegion's shape,
// RowDispatch.cpp).
namespace sd {
namespace kernelspec {

// "dense_recurrence_op" (DenseRecurrenceOpKind) is the one central CONSTRAINT -- the
// WindowRegion::expansion precedent: a vendor primitive switches on this int, never re-parses
// call.entry or the op name. Every other attribute (operand/output role indices, activation
// ids/alpha/beta, clip, linearBeforeReset) passes through unconstrained for the primitive's own
// capability()/run() to decode through DenseRecurrenceRegion below -- the same WindowRegion
// precedent that operand shape/strides/roles are never constrained centrally, only exposed.
//
// `op` selects the row's declared operand/output arity (the row's own maximum, not a per-call
// count -- optional operands the native op omits are absent attributes, decoded as -1 roles by
// decodeDenseRecurrenceRegion, the same "absent = -1" convention DenseRecurrenceContract's own
// Src/Slot fields already use):
//   LSTM_LAYER: up to 9 roles (x, Wx, Wr, b, hI, cI, Wp, seqLen), up to 3 outputs (h, hL, cL).
//   GRU: up to 7 roles (x, hI, Wx, Wh, b, bRc, seqLen), 1 output (h).
//   ELMAN_RNN (static_rnn / dynamic_rnn): roles x, Wx, Wh, b (split, splitBias below), then hI = h0
//     and/or seqLen = maxTimeStep; 2 outputs (h, hL = hFinal). dataFormat TNS = time-major.
// ADR-0159 item E: `describeLstmLayer`/`describeGru`
// (DenseRecurrenceContract.cpp) no longer decline the whole contract when the native op's own
// `hasSeqLen` is true -- the central contract admits it (seqLenInput below carries the real
// role index) and leaves the decision of whether it can be expressed to each vendor
// primitive's own `capability()`. A primitive that cannot express per-batch sequence lengths
// (oneDNN today) MUST decline whenever `seqLenInput >= 0`, exactly as its own hand
// PLATFORM_CHECK used to.
// SRU: describeDenseRecurrenceContract (DenseRecurrenceContract.cpp) now has a describeSru arm, and
// every compiled-lane consumer of the central contract (DenseRecurrenceTemplates.h's
// emitDenseRecurrenceProgram, CarriedStageHooks.cpp's denseRecurrenceGeometryOf,
// KernelPrimitiveConformance.cpp) already branches on DenseRecurrenceOpKind::SRU. This header's own
// vendor-facing op switch (denseRecurrenceRegionMapping below, and DenseRecurrenceRegionMapping.cpp's
// DenseRecurrenceOpKind dispatch) has no SRU case yet, so no cuDNN/oneDNN/MIOpen VendorPrimitive can
// receive a projected SRU call today -- a vendor-primitive gap, independent of the central contract.
// `approximateTranscendental` (default false, NumericsPermission.h): a dense-recurrence row whose
// vendor kernel computes its gate activations through oneDNN's shared jit_uni_eltwise_injector
// must declare this when that injector is alg_kind::eltwise_logistic (sigmoid) -- the injector's
// exp_compute_vector_fwd hard-zeroes any exponential whose argument falls below ln(FLT_MIN)
// (jit_uni_eltwise_injector.cpp's exp_ln_flt_min_f mask-and-blend), rather than producing the
// correctly-rounded subnormal result native's sd_sigmoid/sd_exp compute, because the 2^n*exp(r)
// range-reduction trick that injector uses builds its result by shifting an integer exponent into
// the IEEE exponent field, which cannot represent a subnormal result at all. This is the SAME
// documented vendor gap ADR-0155 Section 9 item 5 already excludes for the standalone
// ELEMENTWISE/1 oneDNN eltwise_logistic row, extended here because LSTM_LAYER/GRU's RNN postgemm
// kernels construct their own sigmoid_injector_ from the identical injector class (oneDNN
// jit_uni_lstm_cell_postgemm_fwd.hpp / jit_uni_gru_cell_postgemm_1_fwd.hpp), not the eltwise
// primitive itself, so the central ELEMENTWISE/1 exclusion never covered it. tanh_injector_ is NOT
// affected (tanh's own polynomial passes small magnitudes through its linear branch unchanged, no
// exp() call involved), so only rows whose vendor kernel uses sigmoid need this permission.
// `preservesSubnormals` (default true, the strict default -- KernelTemplates.h's
// ProgramApiMapping::preservesSubnormals): a SEPARATE fact from `approximateTranscendental` above,
// never the same boolean doing double duty. The injector gap described above is actually two
// independent effects of the identical range-reduction trick: for a NORMAL-range argument it is a
// few-ULP approximation (what `approximateTranscendental` already covers, the SAME bounded
// deviation ADR-0155 Section 9 item 5 declares for the standalone eltwise_logistic row); for an
// argument whose true sigmoid result would be subnormal, the trick cannot represent that result
// AT ALL and hard-zeroes it instead (exp_ln_flt_min_f's mask-and-blend) -- a flush to zero
// KernelCatalogComparison's subnormal handling treats as SIGNIFICANT regardless of any declared
// ULP bound, never a bounded rounding difference. A row can be one, the other, both, or neither;
// LSTM_LAYER/GRU's sigmoid gate is both.
ProgramApiMapping denseRecurrenceRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, DenseRecurrenceOpKind op,
                                                bool approximateTranscendental = false,
                                                bool preservesSubnormals = true,
                                                ProgramRoute route = ProgramRoute::DELEGATE);
// The same mapping for a storage type whose region computes in a wider type: the contract's
// accumulator (DenseRecurrenceContract.cpp's resolveAccumulatorType) is FLOAT32 for HALF storage,
// so a vendor row for HALF data (cuDNN's pseudo-half RNN configuration) pins compute FLOAT32.
ProgramApiMapping denseRecurrenceRegionMapping(const std::string& api, const std::string& entry, int revision,
                                                DataType storage, DataType compute, DenseRecurrenceOpKind op,
                                                bool approximateTranscendental = false,
                                                bool preservesSubnormals = true,
                                                ProgramRoute route = ProgramRoute::DELEGATE);

// The one shared decode every DENSE_RECURRENCE VendorPrimitive calls instead of its own
// callInts/callReals/callText parsing (mirrors decodeWindowRegion's shape, RowDispatch.cpp). `reason`
// non-empty means the call's own projected attributes do not state a complete region (never
// expected for a call dispatchProgramMetadata actually projected, the same invariant
// decodeWindowRegion/decodeContractPresentation already carry).
struct DenseRecurrenceRegion {
  std::string reason;
  bool ok() const { return reason.empty(); }

  DenseRecurrenceOpKind op = DenseRecurrenceOpKind::NONE;

  // Operand roles, in the ResolvedProgramCall's own input order (NOT the row's declared arity above
  // -- a role whose native operand is absent for this call is -1, the same convention
  // DenseRecurrenceContract's own Src fields use). Every vendor primitive indexes `inputs[]` by
  // these, never by a fixed positional guess.
  int xInput = -1, hIInput = -1, cIInput = -1, wxInput = -1, whInput = -1, bInput = -1, bRcInput = -1,
      wpInput = -1;
  // Per-batch sequence-length operand (DenseRecurrenceContract's own `seqLenMaskSrc`). -1 iff the
  // call's native op has no sequence_lens input (the common case); otherwise the real role index.
  // ADR-0159 item E: the central contract admits this unconditionally now --
  // a vendor primitive that cannot express per-batch sequence lengths (oneDNN today) MUST decline in
  // its own capability() whenever this is >= 0, exactly as its hand PLATFORM_CHECK used to. A
  // primitive that can (cuDNN's v8 RNN API) admits it and reads the array through this role.
  int seqLenInput = -1;

  // Output roles, in the ResolvedProgramCall's own output order. -1: this call does not request
  // that output (retFullSeq/retLastH/retLastC's native admission, not every op's capability floor).
  int hOutput = -1, hLOutput = -1, cLOutput = -1;

// Raw ONNX activation ids/alpha/beta (DenseRecurrenceContract's own fields, ADR-0159 item E):
// a vendor primitive maps these onto its own native activation enum exactly the way
  // EpilogueDescriptor::activation already drives onednnActivationAlgorithm / CUDNN_ACTIVATION_*
  // elsewhere, never re-derived from an op name or entry string.
  int gateAct = 0, cellAct = 0, outAct = -1;
  double gateAlpha = 0.0, gateBeta = 0.0;
  double cellAlpha = 0.0, cellBeta = 0.0;
  double outAlpha = 0.0, outBeta = 0.0;
  // lstmLayer's cellClip / gru's clip -- read `op` first to know which sentinel convention applies
  // (0 vs < 0; see DenseRecurrenceContract.h's own field comment).
  double clipValue = 0.0;
  bool linearBeforeReset = true;  // gru only.
  // DenseRecurrenceContract::splitBias: b is [2*nOut], {0, nOut} the input-side half and
  // {nOut, 2*nOut} the recurrent-side half (Elman rnn) -- cuDNN/MIOpen's double-bias layout.
  bool splitBias = false;

  // lstmLayer's directionMode/dataFormat (DenseRecurrenceContract's own `direction`/`dataFormat`
  // fields): a vendor primitive needs these to choose its own direction/layout enum (oneDNN's
  // rnn_direction, cuDNN's CUDNN_BIDIRECTIONAL/CUDNN_UNIDIRECTIONAL plus its own data-layout
  // descriptor) exactly the way mkldnn/lstmLayer.cpp's `lstmLayerMKLDNN` already reads them from
  // its own `params[0]`/`params[1]` today. gru has no dataFormat IArg of its own (always the TNS
  // layout's logical equivalent, DenseRecurrenceContract.h's own comment); a reader already knows
  // which op it has from `op` above.
  DenseRecurrenceDirection direction = DenseRecurrenceDirection::FORWARD;
  DenseRecurrenceDataFormat dataFormat = DenseRecurrenceDataFormat::TNS;
};

DenseRecurrenceRegion decodeDenseRecurrenceRegion(const ResolvedProgramCall& call);

// The resolved-call attributes decodeDenseRecurrenceRegion reads through the throwing accessors
// (callInts/callReals): the seven dense_recurrence_* pass-throughs denseRecurrenceRegionMapping
// projects. Every DENSE_RECURRENCE VendorPrimitive returns this from attributeReads(), so the
// registration audit (auditDelegatedAttributeReads) checks the one list both sides share.
// "dense_recurrence_op" is a constraint read through callAttribute and is not listed.
const std::vector<const char*>& denseRecurrenceAttributeReads();

// ── Vendor gate packing (ADR-0159 §3k) ──────────────────────────────────────────────────────────
// Every vendor RNN primitive stores the same native per-gate weight and bias blocks in its own gate
// order and matrix orientation. Each vendor declares that layout (DenseRecurrenceGateLayout), and the
// two pack functions below build the vendor's dense buffers from the native operands, so no primitive
// writes its own transpose, gate swap or recurrent-bias placement.
//
// The native side (DenseRecurrenceNativeGates) is fixed by the op:
//   lstmLayer: 4 gates i, f, g, o (helpers/impl/lstmLayer.cpp); b holds the input-GEMM biases only.
//   gru:       3 gates r, u, c (helpers/impl/gru.cpp); b holds the input-GEMM biases; the optional bRc
//              is the candidate's hidden-GEMM bias (c = act(x Wx_c + b_c + r * (h Wh_c + bRc)) with
//              linearBeforeReset).
//   Elman rnn: 1 gate; with splitBias, b holds [input-GEMM | hidden-GEMM] halves.
// Native weights are [inner, G*nOut] or, direction-major, [D, inner, G*nOut]; native gate g is column
// block g*nOut. Native biases are [G*nOut] (or [2*G*nOut] split) or [D, ...] the same way.
struct DenseRecurrenceNativeGates {
  int gates = 0;
  // Native gate whose hidden-GEMM bias is the separate bRc operand; -1 when the op has none.
  int candidateGate = -1;
  // b carries the hidden-GEMM biases as a second half ([input blocks | hidden blocks]).
  bool splitBias = false;
};
DenseRecurrenceNativeGates denseRecurrenceNativeGates(DenseRecurrenceOpKind op, bool splitBias);

enum class DenseRecurrenceMatrixOrientation : uint8_t {
  // [inner, G*nOut] (per direction), vendor gate s = column block s*nOut. oneDNN's ldigo.
  GATE_COLUMNS,
  // [G*nOut, inner] dense c-order (per direction), vendor gate s of direction d = the contiguous row
  // block (d*G + s)*nOut, nOut*inner elements. The vendor computes W x: cuDNN linear layers, MIOpen
  // paramIDs.
  GATE_ROWS,
};

enum class DenseRecurrenceBiasLayout : uint8_t {
  // Per direction, G input-GEMM blocks then G hidden-GEMM blocks, both in vendor gate order. Hidden
  // blocks the native op has no bias for are zero. cuDNN CUDNN_RNN_DOUBLE_BIAS and MIOpen.
  DOUBLE,
  // G input-GEMM blocks then ONE hidden-GEMM block for the candidate gate. oneDNN lbr_gru's
  // [b_u, b_r, b_cx, b_ch]. Valid only when the native hidden bias is the candidate's alone.
  CANDIDATE_HIDDEN_BLOCK,
  // G blocks, each the input-GEMM bias plus that gate's hidden-GEMM bias. Valid only for a vendor
  // cell that adds the hidden bias outside every gating term (oneDNN vanilla gru against native
  // linearBeforeReset = false).
  FOLDED,
};

struct DenseRecurrenceGateLayout {
  // vendorGates[s] = the native gate stored in vendor gate slot s (a permutation of [0, G)).
  std::vector<int> vendorGates;
  DenseRecurrenceMatrixOrientation orientation = DenseRecurrenceMatrixOrientation::GATE_ROWS;
  DenseRecurrenceBiasLayout bias = DenseRecurrenceBiasLayout::DOUBLE;
  int gates() const { return static_cast<int>(vendorGates.size()); }
  // Bias blocks per direction: 2G (DOUBLE), G + 1 (CANDIDATE_HIDDEN_BLOCK), G (FOLDED).
  int biasBlocks() const;
};

// A new dense c-order copy of native weights in the vendor's gate order and orientation: GATE_ROWS
// gives [G*nOut, inner] / [D, G*nOut, inner], GATE_COLUMNS [inner, G*nOut] / [D, inner, G*nOut].
// Works for any input strides. The caller deletes the result.
NDArray* packDenseRecurrenceWeights(NDArray* weights, const DenseRecurrenceGateLayout& layout);

// A new dense c-order bias buffer, [biasBlocks*nOut] for one direction or [D, biasBlocks*nOut], in the
// vendor's gate order and layout (block k of direction d starts at element (d*biasBlocks + k)*nOut).
// nOut, D, the data type and the context come from `weights` (the native input weights). b or bRc
// may be nullptr; absent blocks are zero. Throws std::invalid_argument when the native bias shape
// does not match or the layout cannot express the native hidden biases. The caller deletes the result.
NDArray* packDenseRecurrenceBias(NDArray* b, NDArray* bRc, NDArray* weights, const DenseRecurrenceNativeGates& native,
                                 const DenseRecurrenceGateLayout& layout);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_DENSERECURRENCEREGIONMAPPING_H
