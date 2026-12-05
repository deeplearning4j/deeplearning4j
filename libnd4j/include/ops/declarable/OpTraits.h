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

// The op trait bits, apart from OpDescriptor: a SlotDescriptor carries them as
// values (SlotDescriptor::opTraits), so the KernelSpec lowering reads them
// without the op-registration machinery OpDescriptor.h pulls in.
#ifndef LIBND4J_OPTRAITS_H
#define LIBND4J_OPTRAITS_H

#include <cstdint>

namespace sd {
namespace ops {

/**
 * Op trait flags — intrinsic properties of ops that replace scattered hardcoded lists.
 *
 * Set once at op registration time by the op's class hierarchy and DECLARE_TYPES
 * metadata. Consumers query traits via OpDescriptor instead of maintaining their
 * own brittle op-name sets.
 */
enum OpTraits : uint64_t {
  OP_TRAIT_NONE                   = 0,
  OP_TRAIT_UNARY_ELEMENTWISE      = 1 << 0,
  OP_TRAIT_BINARY_ELEMENTWISE     = 1 << 1,
  OP_TRAIT_TERNARY_ELEMENTWISE    = 1 << 2,
  OP_TRAIT_REDUCTION              = 1 << 3,
  OP_TRAIT_NORMALIZATION          = 1 << 4,
  OP_TRAIT_MATMUL                 = 1 << 5,
  OP_TRAIT_FULLY_WRITING          = 1 << 6,
  OP_TRAIT_VIEW_PRODUCING         = 1 << 7,
  OP_TRAIT_VALUE_DEPENDENT_SHAPE  = 1 << 8,
  OP_TRAIT_DATA_DEPENDENT         = 1 << 9,
  OP_TRAIT_SHAPE_ONLY_OUTPUT      = 1 << 10,
  OP_TRAIT_ACTIVATION             = 1 << 11,
  OP_TRAIT_COMPARISON             = 1 << 12,
  OP_TRAIT_LOGICAL                = 1 << 13,
  OP_TRAIT_IDENTITY               = 1 << 14,
  OP_TRAIT_DATA_MOVEMENT          = 1 << 15,
  OP_TRAIT_CONSTANT_GENERATION    = 1 << 16,
  OP_TRAIT_ATTENTION              = 1 << 17,
  OP_TRAIT_GATHER                 = 1 << 18,
  OP_TRAIT_GATHER_ND             = 1 << 19,
  OP_TRAIT_CONCAT                = 1 << 20,
  OP_TRAIT_SPLIT                 = 1 << 21,
  OP_TRAIT_SPLIT_V               = 1 << 22,
  OP_TRAIT_STACK                 = 1 << 23,
  OP_TRAIT_SLICE                 = 1 << 24,
  OP_TRAIT_TILE                  = 1 << 25,
  OP_TRAIT_SCATTER_ND            = 1 << 26,
  OP_TRAIT_SCATTER_ND_UPDATE     = 1 << 27,
  OP_TRAIT_CAST                  = 1 << 28,
  OP_TRAIT_BACKWARD              = 1 << 29,  // marks backprop / gradient ops (_bp suffix)
  OP_TRAIT_EXTERNAL_WORKSPACE    = 1 << 30,  // op uses external library workspace (cuBLAS, etc.) — capture-unsafe by default
  OP_TRAIT_DYNAMIC_OUTPUT_SIZE   = 1ULL << 31, // output size depends on runtime data (Where, NonZero) — non-capturable in CUDA graphs
  OP_TRAIT_STATEFUL              = 1ULL << 32, // observes or mutates implicit execution state — never constant-fold
  OP_TRAIT_ONEHOT                = 1ULL << 33, // one_hot: depth is EITHER a frozen iArg OR INPUT_VARIABLE(1), mutually exclusive by width
  // Op implements host-orchestrated control around backend-owned plan/kernel
  // execution instead of a single bounded tensor-math kernel: a control loop
  // with data-dependent branching driven by per-step host readback
  // (autoregressive_decode), or a host step on the bound random generator
  // (set_seed/get_seed reseed or read it; random_crop draws its window there
  // and copies through NDArray::assign). The host step must run live every
  // execution, so NativeSlot::requiresLiveHostExecution() keeps the slot out of
  // device captures and compiled segments on every backend.
  // Such ops cannot be expressed as a Vulkan catalog/SPIR-V emitter recipe.
  // VulkanEagerExecutor::execute() special-cases this trait the same way it
  // already special-cases OP_TRAIT_VIEW_PRODUCING|OP_TRAIT_IDENTITY: instead
  // of requiring a catalog entry, it calls the op's own validateAndExecute()
  // directly (DeclarableOp grants VulkanEagerExecutor friend access for this).
  // This is a GENERIC, reusable escape hatch — any future host-orchestrated
  // op (not just autoregressive_decode) can opt in by adding this trait.
  OP_TRAIT_NATIVE_HOST_LOOP       = 1ULL << 34,
  // The op's OP_TRAIT_VALUE_DEPENDENT_SHAPE comes only from an OPTIONAL trailing
  // shape-control tensor (INPUT_VARIABLE(1), e.g. resize_* size): when that tensor
  // is wired (width > 1) the shape function reads its values, otherwise it reads the
  // same controls from frozen iArgs. A width==1 invocation with iArgs therefore has
  // an output shape determined by input shapes + arguments only. Plan compilers
  // resolve this per slot exactly like OP_TRAIT_ONEHOT; ops whose shape tensor is
  // mandatory (resize_bicubic) must not carry it.
  OP_TRAIT_OPTIONAL_SHAPE_TENSOR  = 1ULL << 35,
  // The op's CUDA/GPU implementation reads device-produced tensor data on the host
  // during execution: a branch, size, prefix or validation decision is made on the
  // host from values the stream has just produced. That host decision cannot be
  // recorded into a device graph capture (recorded work has not run, and a replay
  // would freeze the captured decision), so such an op can NEVER be captured and must
  // always execute live as a gap slot. Its output SIZE stays shape-function driven
  // (unlike OP_TRAIT_DYNAMIC_OUTPUT_SIZE), so it still participates in shape freezing
  // and functional replay, which re-executes the op live every step.
  // NativeSlot::requiresLiveHostExecution() is the single consumer.
  OP_TRAIT_HOST_READBACK          = 1ULL << 36,
  // HOST_READBACK is conditional on an optional tensor being wired beyond the
  // descriptor's minimum input count. Static argument forms (e.g. prefix scans)
  // remain device-capturable. NativeSlot resolves this from the actual wiring.
  OP_TRAIT_OPTIONAL_HOST_TENSOR   = 1ULL << 37,
  // The op only inserts or removes size-one axes (expand_dims, squeeze): every
  // non-unit input axis keeps its relative order in the output, so the op's
  // logical (row-major) element i always maps to output element i regardless
  // of the input's actual C/F storage order -- unlike reshape/flatten/
  // reshape_no_copy, which share LayoutExpansion::RESHAPE but are a row-major
  // relabel only when the input is genuinely C-order (their own iArgs encode
  // which). TritonIRBuilder_internal.h's shapeCopyIsRowMajor() is the sole
  // consumer (ADR-0141 Sec.1: op identity never gates this, the trait does).
  OP_TRAIT_UNIT_AXIS_RESHAPE      = 1ULL << 38,
  // The op's per-element body reads an input at a coordinate that differs from
  // the output's own position along at least one axis (e.g. cross's neighbor-
  // index read, indices mod extent). Such an op is still a true per-element
  // MAP (one output element per output coordinate, no axis reduction), but it
  // is NEVER a same-position chain/in-place-alias member: FusionPass's
  // isElementwiseSlot() and NativePlanCompiler's in-place buffer-aliasing pass
  // both veto on this trait before considering UNARY/BINARY/TERNARY_ELEMENTWISE
  // membership. Resolve from this trait only, never from the op name. Mirrors
  // KernelSpec::usesOffsetRead for consumers that hold a KernelSpec* instead of
  // a NativeSlot/OpDescriptor (e.g. KernelSpecFusedMembers.cpp).
  OP_TRAIT_OFFSET_READ            = 1ULL << 39,
  // The op's per-element body folds a variadic (N-ary, N >= some op-declared
  // minimum) list of same-position inputs into one output via combine(acc,
  // input(i)) with a seed/finish, evaluated at the call's wired arity (e.g.
  // mergeadd/mergemax/mergeavg/mergemaxindex). It is a true per-element MAP,
  // not an axis reduction: OP_TRAIT_REDUCTION must not be set alongside this
  // trait. KernelSpec::variadicFold is the shared-DSL mechanism that resolves
  // one concrete fixed-arity KernelSpec per wired arity from a row carrying
  // this trait.
  OP_TRAIT_VARIADIC_ELEMENTWISE   = 1ULL << 40,
  // Operand placement: the shape contract the op's own validation enforces on
  // every input after input 0 (whose shape is the output's). An op carrying
  // none of these broadcasts numpy-style or declares its own placement.
  // KernelSpecRegistry::add derives a row's KernelOperandAlignment rules from
  // these bits, so the spec never admits an operand the op rejects. Resolve
  // from these traits only, never from the op name or class.
  //   SAME_SHAPE_OPERANDS: exactly input 0's shape (add_inplace, silu_and_mul).
  OP_TRAIT_SAME_SHAPE_OPERANDS    = 1ULL << 41,
  //   SCALAR_OR_SAME_SHAPE_OPERANDS: a rank-0 scalar or input 0's shape
  //   (LegacyPairwiseTransformOp: isSameShape || isScalar).
  OP_TRAIT_SCALAR_OR_SAME_SHAPE_OPERANDS = 1ULL << 42,
  //   SCALAR_OR_LENGTH_OPERANDS: a rank-0 scalar or input 0's length, read at
  //   the same C-order position (NDArray::applyPairwiseLambda's `other`).
  OP_TRAIT_SCALAR_OR_LENGTH_OPERANDS = 1ULL << 43,
  //   AXIS_TAD_OPERANDS: one value per element of input 0's TAD over the iArg
  //   dimensions, in C order over those sorted axes, repeated along every other
  //   axis (LegacyBroadcastOp: tadLen == y->lengthOf()).
  OP_TRAIT_AXIS_TAD_OPERANDS      = 1ULL << 44,
  //   FIRST_ELEMENT_OPERANDS: one value, element 0 whatever the shape
  //   (LegacyScalarOp's y, the scalar execScalar takes).
  OP_TRAIT_FIRST_ELEMENT_OPERANDS = 1ULL << 45,
  // The op updates its outputs instead of producing them: it reads what an
  // output already holds and writes only the elements it has something to
  // record (kv_scatter_dynamic's status record, whose first failure stays
  // until the record is cleared). The output is zero when the framework
  // allocates it and is not zeroed again before an execution, so the record
  // carries across the executions of one plan exactly as it does on a lane
  // that compiles the row. NativeSlot::needsPrezero() is the one consumer.
  OP_TRAIT_RETAINED_OUTPUT        = 1ULL << 46,
  // The op's typed kernel computes and stores its result in its own float type
  // T and rounds T into an output of another float type Z once: the output
  // holds Z(T(acc)) (ADR-0131, helpers/dense_staging.h). Its VALUE inputs
  // therefore convert to T -- the type-promotion join of the floating VALUE
  // inputs -- not to output 0's type (OpDescriptor::valueInputComputeType,
  // read by DeclarableOp::execute and the KernelSpec row-graph casts).
  OP_TRAIT_STAGED_FLOAT_OUTPUT    = 1ULL << 47,
  // The op is a spectral / signal transform: its output is a transform of a signal
  // along its time or frequency axis -- a (short-time) Fourier transform (dft, stft), a
  // pipeline built on one (mel_spectrogram, mfcc, whisper_mel_spectrogram, griffin_lim) or
  // a windowed-sinc resampler (audio_resample). It is none of a per-element MAP, an
  // axis REDUCTION or a NORMALIZATION: each output element folds a whole frame or kernel
  // window of the input, so no elementwise-chain, in-place or reduction-epilogue consumer
  // may treat it as one of those. A category only: it implies no layout or shape contract,
  // so an op states its FULLY_WRITING / shape traits beside it. Resolve from this trait,
  // never from the op name.
  OP_TRAIT_SPECTRAL               = 1ULL << 48,
  // ADR-0203 section 2: every output element is a copy of one input element, or a constant fill. The op computes in
  // each output's own type: a DATA input of another type converts at the store and no join is formed. Its FP8 default
  // (section 6) is the per-call movement policy: a bit-exact STORAGE_COPY when every DATA input and every output share
  // one dtype, else WIDEN_COMPUTE. Not OP_TRAIT_DATA_MOVEMENT, which also sits on ops that compute (segment sums,
  // scatter_add, resize, rope, grid_sample). Declared op-locally (addTraits), never in OpTraitTable.
  OP_TRAIT_STRUCTURAL_MOVE        = 1ULL << 49,
  // ADR-0203 section 2: a bit pattern's width is its meaning (a cyclic shift of a sign-extended INT32 is not the INT32
  // shift), so the op never converts an input. Outputs still convert at the store.
  OP_TRAIT_BITWISE_EXACT          = 1ULL << 50,
};

}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_OPTRAITS_H
