/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#ifndef SD_ZLUDA_MIOPEN_BRIDGE_H
#define SD_ZLUDA_MIOPEN_BRIDGE_H

#include <cstddef>

namespace sd {
namespace ops {
namespace platforms {
namespace miopen_bridge {

// This header is deliberately SDK-neutral. CUDA/ZLUDA translation units include
// it without seeing HIP or MIOpen declarations; miopenBridge.cpp is an
// isolated translation unit that owns the native ROCm/MIOpen headers.

enum class DataType : int {
  FLOAT32,
  FLOAT16,
  BFLOAT16,
  INT8,
  INT32,
  // 64-bit floating point. The installed ROCm miopen.h (miopenDataType_t) has a real
  // miopenDouble = 6 enumerator ("Partially supported"); this bridge entry exists so a caller can
  // probe MIOpen's own solver/workspace database for it per call (convolutionSolverUsable /
  // poolingDtypeUsable) instead of assuming no admission path exists.
  DOUBLE
};

enum class ActivationMode : int {
  RELU,
  CLIPPED_RELU,
  LOGISTIC,
  TANH,
  ELU,
  SOFT_RELU
};

// Outcome of a real MIOpen fusion-plan attempt (batchNormForwardInferenceFusedActivation,
// convolutionForwardNdFusedActivation below). Replaces a bare `bool* fused` so the caller can
// distinguish MIOpen's own deterministic capability negotiation (cacheable; a valid SELECTED
// schedule, not an error) from a capture-time cache miss (never cacheable; a property of this one
// call, not of the shape) -- any OTHER failure (allocation, bad parameter, internal error) is a
// real error and is surfaced through this function's int return + lastError(), never through this
// enum.
enum class FusionOutcome : int {
  // The fusion plan executed. Nothing else needs to run for this call.
  FUSED,
  // MIOpen's own miopenCompileFusionPlan (or an op-creation step before it) returned
  // miopenStatusUnsupportedOp/miopenStatusNotImplemented for this exact
  // shape/dtype/activation/layout key: a deterministic, cached decision. The caller runs its own
  // unfused schedule instead -- a second but equally valid way to apply every member exactly
  // once, not a "fallback" from a failure.
  DECLINED_UNSUPPORTED,
  // No plan is cached yet for this key AND the bound op stream is being captured into a CUDA/HIP
  // graph (ADR-0155 Section 5): compiling now would benchmark mid-capture, so this call declines
  // WITHOUT caching anything. A later call for the same key outside capture can still compile and
  // cache a real decision; the DSP executor's own warmup-before-capture lifecycle (every op,
  // including this one, runs once during warmup with graphCaptureActive==false before shapes
  // freeze and capture begins) is what guarantees that non-capture call happens first in practice.
  DECLINED_CAPTURE_MISS,
};

struct Tensor4D {
  DataType dataType;
  int n;
  int c;
  int h;
  int w;
};

// Largest tensor rank the N-d entry points accept (N, C plus up to three
// spatial dimensions).
constexpr int kMaxTensorRank = 5;
constexpr int kMaxSpatialDims = 3;

// A rank-3..5 tensor in N, C, spatial... dimension order with explicit element
// strides (miopenSetTensorDescriptor). Unused trailing entries are ignored.
struct TensorND {
  DataType dataType;
  int rank;
  int dims[kMaxTensorRank];
  int strides[kMaxTensorRank];
};

// N-d cross-correlation (ND4J convolution semantics) with symmetric padding.
// groups > 1 is a grouped convolution: input channels and output channels
// are split into `groups` equal, independent blocks.
struct ConvolutionND {
  int spatialDims;
  int pads[kMaxSpatialDims];
  int strides[kMaxSpatialDims];
  int dilations[kMaxSpatialDims];
  int groups;
};

enum class PoolingMode : int {
  MAX,
  // divide by the number of real (non-padding) elements in the window
  AVERAGE_EXCLUDE_PADDING,
  // divide by the full window volume
  AVERAGE_INCLUDE_PADDING
};

// N-d pooling with symmetric padding and no dilation.
struct PoolingND {
  PoolingMode mode;
  int spatialDims;
  int kernel[kMaxSpatialDims];
  int pads[kMaxSpatialDims];
  int strides[kMaxSpatialDims];
};

// Returns a thread-local diagnostic for the most recent nonzero bridge status.
const char* lastError();

// Stream contract (every entry point below):
//   `stream` is the op's own CUDA stream handle (the cudaStream_t value from
//   vendorOpStream(context), execution/cuda/VendorDelegation.h: the capture
//   stream under CUDA-graph capture, else the LaunchContext stream), passed
//   opaquely through miopenBridgeStream. ZLUDA represents a
//   CUstream/cudaStream_t with the underlying hipStream_t handle (the same ABI
//   ZludaHipMemoryBridge and HipGraphReplayHandle rely on), so the bridge binds
//   its MIOpen handle to that stream with miopenSetStream and enqueues there.
//   Nothing is synchronized: every call returns once its work is enqueued, so
//   later ND4J work on the same stream is ordered after it by the stream
//   itself, exactly like the cuDNN helpers. Asynchronous kernel faults surface
//   at the stream's next synchronization point. Bridge-owned scratch memory is
//   allocated and released in stream order on `stream`.
//
// Capture-safety contract (ADR-0155 Section 5; entry points that take `graphCaptureActive`):
//   the bool is sd::vendorCaptureActive(context) (execution/cuda/VendorCapture.h),
//   computed by the caller because this translation unit cannot see sd::DebugHelper (the single
//   capture-state authority) -- see the top-of-file isolation comment in miopenBridge.cpp. true
//   means `stream` is being captured into a CUDA/HIP graph right now, so this call must enqueue
//   nothing that launches-and-waits (miopenFind*Algorithm) or allocates outside the stream-order
//   allocator (a cache-miss hipMalloc). Entry points with no such parameter never do either, so
//   they need no capture signal at all.

int activationForward(int deviceId, void* stream, const Tensor4D& tensor,
                      const void* input, void* output,
                      ActivationMode mode, double alpha,
                      double beta, double gamma);

// gradInput = f'(input) * gradOutput through miopenActivationBackward. MIOpen's backward reads the
// forward output y as well as x, so this entry recomputes y = f(input) into stream-ordered scratch
// first (the softmaxBackward pattern); `graphCaptureActive` as there -- the scratch must fail closed
// rather than fall back to a raw hipMalloc under capture.
int activationBackward(int deviceId, void* stream, const Tensor4D& tensor,
                       const void* input, const void* gradOutput, void* gradInput,
                       ActivationMode mode, double alpha, double beta, double gamma,
                       bool graphCaptureActive);

int batchNormForwardInference(int deviceId, void* stream, const Tensor4D& tensor,
                              const Tensor4D& parameterTensor,
                              const void* input, void* output,
                              const void* scale, const void* bias,
                              const void* mean, const void* variance,
                              double epsilon);

// The same forward-inference batchnorm as above, fused with a following activation through a
// real MIOpen fusion plan (miopenCreateFusionPlan + miopenCreateOpBatchNormInference +
// miopenCreateOpActivationForward), when the solver registry has one for this exact
// shape/dtype/activation combination -- MIOpen's own capability negotiation, not every
// combination does. It is a fusion-plan entry point of the bridge: eager delegation maps one vendor
// call per op and does not call it; fusing a following activation into a batchnorm belongs to the
// backend's lowering. `*outcome` reports which path ran (FusionOutcome
// above): FUSED means the fusion plan executed (one kernel) and nothing else needs to run;
// DECLINED_UNSUPPORTED/DECLINED_CAPTURE_MISS
// mean NOTHING was executed here -- the caller runs batchNormForwardInference followed by its own
// separate activationForward call, a second but equally valid way to apply the activation exactly
// once. `*freshDecision` is true only when this call just computed and cached a NEW
// FUSED/DECLINED_UNSUPPORTED decision (false on every cache hit, and always false for
// DECLINED_CAPTURE_MISS, which is never cached) -- callers use it to log the decision exactly
// once instead of on every replay. A nonzero return is ALWAYS a genuine error (allocation
// failure, bad parameter, internal error, or a compiled plan's execute failing) -- a deterministic
// decline is reported through *outcome, never through this return value, and a real error is
// never silently absorbed into a decline.
//
// `graphCaptureActive` (ADR-0155 Section 5, the same rule pickConvolutionForwardSolution/
// runConvolutionForward follow below): a cache MISS's compile step (miopenCreateFusionPlan ->
// miopenCompileFusionPlan) benchmarks candidate solvers on the host and is not legal to run while
// the bound op stream is being captured into a CUDA/HIP graph, the identical hazard class as
// miopenFindConvolutionForwardAlgorithm. When true and no plan is already cached for this exact
// shape/dtype/activation key, this call declines (*outcome = DECLINED_CAPTURE_MISS, status 0)
// WITHOUT building or caching anything -- a capture-time decline is a property of this one call,
// not of the shape, so the cache must stay empty for a later, non-capture call to compile and
// cache the real plan. The DSP executor's own warmup-before-capture lifecycle means that
// non-capture call already happens for every op before shapes freeze and capture begins, so no
// extra pre-population step is needed here. A cache HIT (already compiled, outside or inside
// capture) always executes via miopenExecuteFusionPlan_v2, which issues no benchmarking and is
// capture-safe.
int batchNormForwardInferenceFusedActivation(int deviceId, void* stream, const Tensor4D& tensor,
                                             const Tensor4D& parameterTensor,
                                             const void* input, void* output,
                                             const void* scale, const void* bias,
                                             const void* mean, const void* variance, double epsilon,
                                             ActivationMode activationMode, double activationAlpha,
                                             double activationBeta, double activationGamma,
                                             bool graphCaptureActive, FusionOutcome* outcome,
                                             bool* freshDecision);

int batchNormBackward(int deviceId, void* stream, const Tensor4D& tensor,
                      const Tensor4D& parameterTensor,
                      const void* input, const void* gradOutput,
                      const void* scale, const void* mean,
                      const void* variance, void* gradInput,
                      void* gradScale, void* gradBias,
                      double epsilon);

int softmaxForward(int deviceId, void* stream, const Tensor4D& tensor,
                   const void* input, void* output, bool logSoftmax);

// One miopenSoftmaxBackward_V2 call. `forwardOutput` is MIOpen's y operand, the forward result
// itself, never the pre-softmax input: softmax(x) for logSoftmax == false (dx = y * (dy - sum(y * dy))),
// log_softmax(x) for logSoftmax == true (dx = dy - exp(y) * sum(dy)). The caller supplies it.
int softmaxBackward(int deviceId, void* stream, const Tensor4D& tensor,
                    const void* forwardOutput, const void* gradOutput,
                    void* gradInput, bool logSoftmax);

// LRN (local response normalization) forward, ADR-0159
// (LRN-as-NORM-extension). `tensor` is a TensorND (not Tensor4D): native lrn
// always normalizes the LAST axis (NHWC convention), never MIOpen's own
// cross-channel axis 1, so the caller describes a LOGICAL [N, C, spatial...]
// axis order over the array's REAL (unpermuted) strides -- the same
// stride-remap trick cuDNN's setCudnnSoftmaxTensors uses -- rather than
// physically permuting the buffer or declining channels-last the way
// MIOpen batchnorm's own Tensor4D path does (it has no stride field).
// `windowSize` = 2*depthBefore+1 (miopenSetLRNDescriptor/miopenLRNCrossChannel
// has no asymmetric form; the caller's capability() check enforces
// depthBefore == depthAfter before this is ever called). `alpha` already
// carries the central lrn_alpha_times_window normalization (the
// divide-by-window-width convention MIOpen shares with cuDNN/oneDNN);
// `beta`/`bias` are native's own f_i = bias + alpha * S_i coefficients.
// do_backward = false, no workspace: lrnBackward below recomputes its own forward.
int lrnForward(int deviceId, void* stream, const TensorND& tensor,
               const void* input, void* output,
               int windowSize, double alpha, double beta, double bias);

// LRN backward (lrn_bp: x, gradO -> gradI), the NORM/1 LOCAL_RESPONSE_BP region. miopenLRNBackward
// reads the forward output y and the workspace miopenLRNForward(do_backward = true) writes, so this
// entry recomputes both into stream-ordered scratch first (the softmaxBackward pattern); y takes x's
// descriptor. Each operand carries its own TensorND (the same logical [N, C, spatial...] over real
// strides as lrnForward). Window/alpha/beta/bias as lrnForward; `graphCaptureActive` as softmaxBackward.
int lrnBackward(int deviceId, void* stream, const TensorND& inputTensor, const TensorND& gradOutputTensor,
                const TensorND& gradInputTensor, const void* input, const void* gradOutput, void* gradInput,
                int windowSize, double alpha, double beta, double bias, bool graphCaptureActive);

// Index reduction (argmax / argmin), ADR-0159 Section 5 G16: miopenReduceTensor
// with MIOPEN_REDUCE_TENSOR_FLATTENED_INDICES / MIOPEN_32BIT_INDICES over ONE
// reduced axis. `reducedTensor` is `inputTensor` with the reduced axis set to
// 1 (dense); the bridge owns the reduced-VALUE scratch miopenReduceTensor
// still writes (stream-ordered, like every Workspace) and writes one INT32
// position per element of `reducedTensor`, in its dense element order, into
// `indices` (`indicesBytes` long). NaN handling is requested as
// MIOPEN_NOT_PROPAGATE_NAN; whether MIOpen's tie/all-NaN positions are
// native's is a fact the caller's capability() decides, never this bridge.
enum class IndexReduceOp : int { MAX, MIN };
int reduceTensorIndices(int deviceId, void* stream, const TensorND& inputTensor,
                        const TensorND& reducedTensor, const void* input,
                        void* indices, size_t indicesBytes, IndexReduceOp op,
                        bool graphCaptureActive);

// N-d (2-D or 3-D, optionally grouped) convolution. weightsTensor is
// [outputChannels, inputChannels / groups, kernel...]. biasTensor, when given,
// is [1, outputChannels, 1...] and is added to the output.
//
// `graphCaptureActive` is sd::vendorCaptureActive(context) (execution/cuda/
// VendorCapture.h), evaluated by the ND4J/ZLUDA-side caller: this isolated bridge TU cannot see
// sd::DebugHelper, the single capture-state authority (see this file's top comment). true routes
// algorithm selection through the non-executing miopenConvolution*GetSolution/*Immediate pair
// instead of miopenFind*Algorithm, and routes workspace through the stream-ordered allocator
// only (failing closed rather than falling back to a raw hipMalloc on a device without one) --
// exactly as cuDNN's convAlgoCapturing switches to the cudnnGet*_v7 heuristic and keeps workspace
// on PointersManager::allocateDevMem during capture (platform/cudnn/cudnnUtils.cu / conv2d.cu).
int convolutionForwardNd(int deviceId, void* stream,
                         const TensorND& inputTensor,
                         const TensorND& weightsTensor,
                         const TensorND& outputTensor,
                         const ConvolutionND& convolution,
                         const void* input, const void* weights,
                         void* output, const TensorND* biasTensor,
                         const void* bias, bool graphCaptureActive);

// Convolution + optional bias + activation as ONE real MIOpen fusion plan
// (miopenCreateOpConvForward + miopenCreateOpBiasForward + miopenCreateOpActivationForward),
// replacing convolutionForwardNd's own conv[+bias] call followed by a separate activationForward
// call: one fused kernel instead of two bridge calls when MIOpen's own
// fusion-plan compile accepts this exact shape/dtype/activation/layout combination. It is a
// fusion-plan entry point of the bridge: eager delegation maps one vendor call per op and does not
// call it; fusing an activation into a convolution belongs to the backend's lowering. `*outcome`/
// `*freshDecision` follow batchNormForwardInferenceFusedActivation's own contract exactly
// (FusionOutcome above): FUSED executed one kernel and nothing else needs to run;
// DECLINED_UNSUPPORTED (including the common NCHW-layout case -- MIOpen conv fusion plans lean
// NHWC) and DECLINED_CAPTURE_MISS both mean NOTHING here was executed and the caller runs
// convolutionForwardNd plus its own separate activationForward call, a second but equally valid
// way to apply the activation exactly once; `*freshDecision` is true only when this call just
// computed and cached a new FUSED/DECLINED_UNSUPPORTED decision. A nonzero return is ALWAYS a
// genuine error (allocation failure, bad parameter, internal error, or a compiled plan's execute
// failing) -- never how a decline is signalled, and never silently absorbed from a real error.
// `graphCaptureActive`: identical ADR-0155 Section 5 rule as convolutionForwardNd above and
// batchNormForwardInferenceFusedActivation below -- a cache miss's compile never runs
// mid-capture, and a capture-time decline is never cached (the DSP executor's own
// warmup-before-capture lifecycle populates the cache for every key before capture begins, so no
// extra pre-population step is needed here).
int convolutionForwardNdFusedActivation(int deviceId, void* stream, const TensorND& inputTensor,
                                        const TensorND& weightsTensor, const TensorND& outputTensor,
                                        const ConvolutionND& convolution, const void* input,
                                        const void* weights, void* output, const TensorND* biasTensor,
                                        const void* bias, ActivationMode activationMode,
                                        double activationAlpha, double activationBeta,
                                        double activationGamma, bool graphCaptureActive,
                                        FusionOutcome* outcome, bool* freshDecision);

// Any of gradInput, gradWeights and gradBias may be null to skip that
// gradient. Every requested gradient is fully overwritten. `graphCaptureActive`: see
// convolutionForwardNd above.
int convolutionBackwardNd(int deviceId, void* stream,
                          const TensorND& inputTensor,
                          const TensorND& weightsTensor,
                          const TensorND& gradOutputTensor,
                          const ConvolutionND& convolution,
                          const void* input, const void* weights,
                          const void* gradOutput, void* gradInput,
                          void* gradWeights, const TensorND* gradBiasTensor,
                          void* gradBias, bool graphCaptureActive);

// Which of the three solution-count queries convolutionSolverUsable below runs.
// BACKWARD_DATA/BACKWARD_WEIGHTS name the gradient being produced, matching
// pickConvolutionForwardSolution/pickConvolutionBackward{Data,Weights}Solution's own split
// (miopenBridge.cpp).
enum class ConvolutionDirection : int { FORWARD, BACKWARD_DATA, BACKWARD_WEIGHTS };

// Vendor-authoritative dtype/shape admission for an N-d convolution: true when MIOpen's own
// solver database reports at least one usable solution for this exact (direction, dtype, shape,
// geometry) combination, via the identical non-executing miopenConvolution*GetSolutionCount
// query pickConvolutionForwardSolution/pickConvolutionBackward{Data,Weights}Solution above
// already use under capture (ADR-0155 Section 5: GetSolutionCount launches no kernel and
// benchmarks nothing, so it is also legal to call from a plain, non-capturing capability()
// check). `inputTensor`/`weightsTensor`/`outputTensor` always carry the FORWARD-pass roles
// (input's own shape, the filter, and the forward output / gradOutput shape) regardless of
// `direction` -- the same three roles pickConvolutionBackward{Data,Weights}Solution's own fixed
// argument order already assigns to (gradOutputDescriptor, weightsDescriptor, inputDescriptor)
// and (gradOutputDescriptor, inputDescriptor, weightsDescriptor) respectively. This is the one
// admission predicate for any dtype beyond FLOAT32/HALF (BFLOAT16 included): no caller-side
// hardcoded allow-list decides a solver exists, MIOpen's own database does. Cached per (device,
// direction, exact tensor dtype+shape, convolution geometry) on DeviceContext, the same
// linear-scan discipline as convActivationFusionPlans.
bool convolutionSolverUsable(int deviceId, void* stream, ConvolutionDirection direction,
                             const TensorND& inputTensor, const TensorND& weightsTensor,
                             const TensorND& outputTensor, const ConvolutionND& convolution);

// N-d pooling forward. The output tensor's spatial extents must equal
// floor((in + 2 * pad - kernel) / stride) + 1.
int poolingForward(int deviceId, void* stream,
                   const TensorND& inputTensor,
                   const TensorND& outputTensor,
                   const PoolingND& pooling,
                   const void* input, void* output);

// N-d pooling backward: gradInput (shaped like inputTensor) receives the
// gradient of gradOutput (shaped like outputTensor). Max pooling recomputes
// the forward pass to locate each window's maximum.
// `graphCaptureActive` (see convolutionForwardNd above): the max-pooling path allocates two
// Workspace buffers (argmax indices, replayed forward output); both must fail closed rather
// than fall back to a raw hipMalloc under capture.
int poolingBackward(int deviceId, void* stream,
                    const TensorND& inputTensor,
                    const TensorND& outputTensor,
                    const PoolingND& pooling,
                    const void* input, const void* gradOutput,
                    void* gradInput, bool graphCaptureActive);

// Vendor-authoritative dtype admission for N-d pooling. MIOpen pooling has no solver-count
// query the way convolution does (its kernels are fixed, not solver-searched, and its pooling
// descriptor carries no dtype -- dtype lives only on the tensor descriptors), so this is the
// closest capture-safe, dtype-bearing descriptor/workspace query MIOpen exposes:
// miopenPoolingGetWorkSpaceSizeV2 against a real `outputTensor` descriptor built with the
// candidate dtype -- a size-only query, no kernel launch, enqueues nothing. True on
// miopenStatusSuccess; false on any other status (a real descriptor/API rejection is still the
// honest "do not admit" answer here, the same way a real execution error at run() is never
// absorbed into a decline -- this call never runs at execution time, only at admission time).
// Cached per (device, exact tensor dtype+shape, pooling geometry) on DeviceContext.
bool poolingDtypeUsable(int deviceId, void* stream, const PoolingND& pooling,
                        const TensorND& inputTensor, const TensorND& outputTensor);

// Single-layer RNN forward inference (ADR-0159 §3k, DENSE_RECURRENCE/1), through MIOpen's
// sequence-tensor API: miopenSetRNNDataSeqTensorDescriptor + miopenRNNForward(miopenRNNInference).
// MIOpen's own cell numbering is used throughout -- the caller maps its gates onto it:
//   LSTM paramID/biasID 0..3 = input-GEMM input/forget/output/new-memory gates, 4..7 the
//        hidden-GEMM ones;
//   GRU  0..2 = input-GEMM update/reset/new-memory gates, 3..5 the hidden-GEMM ones;
//   RELU/TANH 0 = input GEMM, 1 = hidden GEMM.
// Direction 1 (bidirectional) is MIOpen's layer directly after the forward one.
enum class RnnCell : int { RELU, TANH, LSTM, GRU };
enum class RnnLayout : int {
  SEQUENCE_MAJOR,  // [maxSequenceLength, batch, vector], miopenRNNDataSeqMajorPadded
  BATCH_MAJOR      // [batch, maxSequenceLength, vector], miopenRNNDataBatchMajorPadded
};
constexpr int kMaxRnnDirections = 2;
constexpr int kMaxRnnParams = 8;

struct RnnShape {
  RnnCell cell;
  DataType dataType;
  RnnLayout layout;
  int maxSequenceLength;
  int batch;
  int inputSize;
  int hiddenSize;
  bool bidirectional;
};

// Number of MIOpen paramIDs (= biasIDs) per direction for `cell`: 8 LSTM, 6 GRU, 2 RELU/TANH.
int rnnParamCount(RnnCell cell);

// Host-only layout proof (no device work, no handle, capture-safe): 0 when every parameter matrix
// miopenGetRNNLayerParamOffset describes for `shape` is a dense row-major [hiddenSize, inner]
// matrix (inner = inputSize for the input GEMM, hiddenSize for the hidden GEMM) and every bias a
// dense hiddenSize vector -- the layout rnnForward's sources are packed in. Nonzero (lastError())
// when MIOpen reports any other layout, so a caller can decline rather than run mis-packed weights.
int rnnParameterLayout(const RnnShape& shape);

struct RnnForwardCall {
  RnnShape shape;
  // Host sequence lengths, one per sample, each in [1, maxSequenceLength]; nullptr = every sample
  // runs the full maxSequenceLength. Read only while descriptors are built, before return.
  const int* sequenceLengths;
  // Dense row-major device sources indexed [direction][MIOpen paramID]: input-GEMM matrices are
  // [hiddenSize, inputSize], hidden-GEMM ones [hiddenSize, hiddenSize], biases [hiddenSize]. Every
  // matrix of every direction is required; a nullptr bias is zero.
  const void* matrices[kMaxRnnDirections][kMaxRnnParams];
  const void* biases[kMaxRnnDirections][kMaxRnnParams];
  // Dense device tensors: x in `layout` with inputSize vectors; hx/cx/hy/cy
  // [directions, batch, hiddenSize] (nullptr: zero initial state / final state not written; cx/cy
  // LSTM only); y in `layout` with directions * hiddenSize vectors, forward half first (nullptr:
  // the bridge owns a stream-ordered scratch output).
  const void* x;
  const void* hx;
  const void* cx;
  void* y;
  void* hy;
  void* cy;
};

// Enqueues the weight-space packing (miopenSetRNNLayerParam/Bias over a zeroed weight space) and
// the forward call on `stream`. With sequence lengths, the y positions at or past a sample's length
// hold whatever MIOpen leaves there: the bridge does not edit y after the call, so a caller that needs
// zeros there declines a shortened sample before calling. `graphCaptureActive`: see convolutionForwardNd
// above -- every scratch buffer
// (weight space, workspace, scratch y) is a stream-ordered Workspace that fails closed under capture
// on a device without a stream-ordered allocator.
int rnnForward(int deviceId, void* stream, const RnnForwardCall& call, bool graphCaptureActive);

}  // namespace miopen_bridge
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_ZLUDA_MIOPEN_BRIDGE_H
