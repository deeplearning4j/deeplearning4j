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
// @author raver119@gmail.com
//
#include <array/NDArrayFactory.h>
#include <array/DataTypeUtils.h>
#include <system/env_functions.h>
#include <system/common.h>
#include <graph/profiling/GraphProfile.h>
#include <graph/profiling/NodeProfile.h>
#include <graph/profiling/OpTimingTracker.h>
#include <graph/DspDeviceDispatch.h>
#include <graph/DspSegmentOutputUtils.h>
#include <graph/WrittenInputOverlap.h>
#include <graph/DspDiagnostics.h>
#include <graph/DspLifecycleContext.h>
#include <graph/kernelspec/CensusProbeScope.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <helpers/DenseOutputShape.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringUtils.h>
#include <ops/declarable/BroadcastableBoolOp.h>
#include <ops/declarable/BroadcastableOp.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/LegalizedOutputAdmission.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <array/DataTypeUtils.h>
#include <execution/ErrorReference.h>
#include <execution/KernelStatusRecord.h>
#include <execution/LaunchContext.h>
#include <graph/kernelspec/NativeTypePolicy.h>
#include <graph/dispatch/OpCoverageLedger.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanEagerExecutor.h>
#endif
#ifdef SD_TPU
#include <graph/tpu/TpuEagerExecutor.h>
#endif
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
#include <graph/LegacyOpTypeCodes.h>
#include <graph/NativeSlotRegion.h>
#include <ops/declarable/LegacyOp.h>
#endif

#if defined(SD_GCC_FUNCTRACE)
#include <ops/declarable/OpExecutionLogger.h>
#endif

// Define thread_local storage here (single translation unit) to avoid
// MinGW/GCC multiple TLS init function definitions from inline thread_local in header.
// This must be unconditional since NativeOpsHelpers_LifecycleTracking_Enable.cpp
// uses OpExecutionLogger without the SD_GCC_FUNCTRACE guard.
#include <ops/declarable/OpExecutionLogger.h>
thread_local std::string sd::ops::OpExecutionLogger::_currentOpName;

#include <cstdarg>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_set>
#include <vector>
#ifdef __linux__
#include <malloc.h>
#endif

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
/**
 * A descriptor-execution artifact (Vulkan, TPU) runs an op through its eager executor, never the
 * source-authored validateAndExecute body. The executor resolves a registered op by its descriptor
 * hash. A legacy wrapper (graph::newLegacySlotOp, as slot-by-slot execution, native slot regions and
 * the reference-lane oracle build it) is registered nowhere: its descriptor carries
 * legacyOpIdentityHash(family, opNum), so a by-hash lookup finds no operation and every such call
 * failed with VALIDATION. It takes the executor's (family, opNum) entry instead, with the op number
 * its own body reads (block.opNum() when set, else the wrapper's).
 */
static Status executeOnDescriptorArtifact(DeclarableOp* op, sd::graph::Context& block) {
  // ADR-0141: a descriptor-execution artifact has no native kernel to decide a written input that shares bytes with an
  // output without being the same view (graph/WrittenInputOverlap.h), so the refusal THROWs before any device work.
  const std::string overlap = sd::graph::writtenInputOverlapRefusal(op, block);
  if (!overlap.empty()) {
    const std::string msg = overlap + " (partially overlaps)";
    THROW_EXCEPTION(msg.c_str());
  }
  // Recurrent/stateful ops whose native helpers refuse partially overlapping stateIn/stateOut views
  // (helpers/cpu/causal_conv1d.cpp:1422, helpers/cpu/gated_delta_rule.cpp:1870): enforce the same contract on
  // descriptor-execution artifacts before any device staging hides the overlap.
  if (op != nullptr && op->getOpName() != nullptr && block.outputWidth() >= 2 && block.outputArray(1) != nullptr) {
    const std::string& opName = *op->getOpName();
    if (opName == "causal_conv1d" || opName == "causal_conv1d_with_prefix") {
      NDArray* stateOut = block.outputArray(1);
      for (size_t i = 2; i < block.width(); ++i) {
        NDArray* in = block.array(static_cast<int>(i));
        if (in != nullptr && in->rankOf() == stateOut->rankOf() && in->isSameShape(stateOut) &&
            sd::classifyArrayByteOverlap(in, stateOut) == sd::ArrayByteOverlap::MAY_OVERLAP) {
          THROW_EXCEPTION("causalConv1d: stateIn partially overlaps stateOut");
        }
      }
    } else if (opName == "gated_delta_rule_with_prefix" && block.width() >= 6) {
      NDArray* stateIn = block.array(5);
      NDArray* stateOut = block.outputArray(1);
      if (stateIn != nullptr && stateIn->rankOf() == stateOut->rankOf() && stateIn->isSameShape(stateOut) &&
          sd::classifyArrayByteOverlap(stateIn, stateOut) == sd::ArrayByteOverlap::MAY_OVERLAP) {
        THROW_EXCEPTION("gatedDeltaRule: stateIn partially overlaps stateOut");
      }
    }
  }
  const int legacyType = sd::graph::legacySlotOpType(op);
  const int legacyNum =
      legacyType == sd::graph::LEGACY_NOT_SET
          ? -1
          : (block.opNum() < 0 ? static_cast<const LegacyOp*>(op)->opNum() : block.opNum());
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
  // A plan/session executing this op lends its artifact policy through the context.
  const sd::graph::GraphCompilationPolicy standalonePolicy = sd::graph::GraphCompilationPolicy::standaloneEagerOp();
  const sd::graph::GraphCompilationPolicy& policy =
      block.compilationPolicy() != nullptr ? *block.compilationPolicy() : standalonePolicy;
  if (legacyType != sd::graph::LEGACY_NOT_SET)
    return sd::graph::VulkanEagerExecutor::execute(legacyType, legacyNum, block, &block.randomGenerator(), policy);
  return sd::graph::VulkanEagerExecutor::execute(op->getOpHash(), block, policy);
#else
  // TPU eager execution uses the same trait/KernelSpec/StableHLO/PJRT lane as DSP. Unsupported
  // descriptors fail instead of invoking CPU numerics.
  if (legacyType != sd::graph::LEGACY_NOT_SET)
    return sd::graph::TpuEagerExecutor::executeLegacy(legacyType, legacyNum, block);
  return sd::graph::TpuEagerExecutor::execute(op->getOpHash(), block);
#endif
}
#endif

/**
 * Debug op-I/O value previews copy device data to the host through DataBuffer::syncToPrimary,
 * which runs on legacy stream 0. Inside DSP execution the op ran on the plan's non-blocking
 * stream (tl_dspGapStream, pinned by platformBeginExecution), which stream 0 does not order, so
 * an undrained preview copies pre-kernel pool bytes and syncToPrimary marks them primary-actual.
 * The DSP producer drains key on isSpecialActual() && !isPrimaryActual(), so they then skip that
 * buffer and the next host read of the same control (shape pre-pass materialization, reshape's
 * shape operand) consumes the garbage. Drain the DSP streams before a preview reads device data.
 * In a capture or replay context a D2H is illegal or reads baked addresses: return false.
 * A composite-capture region (tl_compositeCaptureStream) is not itself a capture: its live gaps
 * run while nothing captures, so only a stream that is actually capturing blocks the drain.
 */
static bool drainDspStreamsForDebugPreview() {
  if (sd::graph::DspLifecycleContext::isCaptureActive() ||
      sd::graph::DspLifecycleContext::isDspReplaying()) {
    return false;
  }
  void* gapStream = sd::graph::dspGetGapStream();
  void* executionStream = sd::graph::dspGetExecutionStream();
  if (sd::graph::dspStreamIsCapturing(sd::graph::dspGetGraphCaptureStream()) ||
      sd::graph::dspStreamIsCapturing(gapStream) || sd::graph::dspStreamIsCapturing(executionStream) ||
      sd::graph::dspStreamIsCapturing(tl_compositeCaptureStream)) {
    return false;
  }
  if (gapStream != nullptr && !sd::graph::dspSynchronizeStream(gapStream)) {
    sd_debug("debug value preview: drain of DSP gap stream %p failed; device values not read\n", gapStream);
    return false;
  }
  if (executionStream != nullptr && executionStream != gapStream &&
      !sd::graph::dspSynchronizeStream(executionStream)) {
    sd_debug("debug value preview: drain of DSP execution stream %p failed; device values not read\n",
             executionStream);
    return false;
  }
  return true;
}

/**
 * Helper function to dump all stack traces for arrays and shape info in a Context.
 * This is called when an exception occurs during op execution to aid in debugging.
 */
static std::string dumpContextStackTraces(Context* block, const char* opName) {
  std::ostringstream oss;

  oss << "\n========================================\n";
  oss << "Exception in op: " << (opName ? opName : "unknown") << "\n";
  oss << "ALLOCATION STACK TRACES:\n";
  oss << "========================================\n\n";

#if defined(SD_GCC_FUNCTRACE) && !defined(__JAVACPP_HACK__)
  // Dump input array stack traces WITH ACTUAL ALLOCATION STACK TRACES
  oss << "INPUT ARRAYS:\n";
  oss << "-------------\n";
  for (int i = 0; i < block->width(); i++) {
    try {
      NDArray* input = block->array(i);
      if (input != nullptr) {
        oss << "\nInput " << i << ":\n";
        oss << "  Shape: " << ShapeUtils::shapeAsString(input) << "\n";
        oss << "  Data type: " << DataTypeUtils::asString(input->dataType()) << "\n";

        // Get the actual allocation stack trace from the NDArray's ConstantShapeBuffer
        oss << "\n  ALLOCATION STACK TRACE:\n";
        std::string stackTrace = input->shapeInfoConstBuffer()->getStackTraceAsString();
        if (!stackTrace.empty()) {
          oss << stackTrace;
        } else {
          oss << "  (No stack trace available)\n";
        }
        oss << "\n";
      }
    } catch (const std::exception& e) {
      safeSetErrorContext(1, e.what());
      oss << "Input " << i << ": Error accessing array - " << e.what() << "\n\n";
    }
  }

  // Dump output array info - CRASH-SAFE: output arrays may have garbage pointers during error handling
  // DO NOT call outputArray() or shapeInfo() on outputs - they may crash on garbage _shapeInfoBuffer
  // Only log pointer addresses which is safe even for corrupted arrays
  oss << "\nOUTPUT ARRAYS (pointer addresses only - crash-safe during error handling):\n";
  oss << "--------------\n";
  auto& outVec = block->fastpath_out();
  for (size_t i = 0; i < outVec.size(); i++) {
    NDArray* output = outVec[i];
    oss << "Output " << i << ": ptr=" << (void*)output << "\n";
  }
#else
  oss << "Functrace not enabled - no stack traces available\n";
  oss << "\nINPUT ARRAYS (basic info only):\n";
  oss << "-------------\n";
  for (int i = 0; i < block->width(); i++) {
    try {
      NDArray* input = block->array(i);
      if (input != nullptr) {
        oss << "Input " << i << ": ";
        oss << "Shape: " << ShapeUtils::shapeAsString(input) << ", ";
        oss << "Type: " << DataTypeUtils::asString(input->dataType()) << "\n";
      }
    } catch (const std::exception& e) {
      safeSetErrorContext(1, e.what());
      oss << "Input " << i << ": Error - " << e.what() << "\n";
    }
  }

  // Output arrays - CRASH-SAFE: only log pointer addresses
  // DO NOT call outputArray() or shapeInfo() - they may crash on garbage _shapeInfoBuffer
  oss << "\nOUTPUT ARRAYS (pointer addresses only - crash-safe during error handling):\n";
  oss << "--------------\n";
  auto& outVec2 = block->fastpath_out();
  for (size_t i = 0; i < outVec2.size(); i++) {
    NDArray* output = outVec2[i];
    oss << "Output " << i << ": ptr=" << (void*)output << "\n";
  }
#endif

  oss << "========================================\n";
  return oss.str();
}

ErrorResult conditionHelper(const char *file, int line, int condition, int argNumber, const char *format, ...) {
  if (!condition) {
    va_list args;
    va_list args_copy;

    // First, print to stdout for debugging (keep existing behavior outside census probes:
    // census key/sample discovery intentionally probes invalid (base, target) pairs like
    // numeric<->string casts, where printing + flushing stdout emits tens of thousands of
    // expected-refusal lines without affecting the returned ErrorResult::message).
    if (!sd::kernelspec::kernelSpecCensusProbeActive()) {
      printf("Error at [%s:%i:%i]:\n", file, line, argNumber);
      va_start(args, format);
      vprintf(format, args);
      va_end(args);
      printf("\n");
      fflush(stdout);
    }

    // Now build the error message string for the ErrorResult
    // First pass: determine required buffer size
    va_start(args, format);
    va_copy(args_copy, args);
    int msgLen = vsnprintf(nullptr, 0, format, args_copy);
    va_end(args_copy);
    va_end(args);

    // Keep the semantic failure first. Native ErrorReference storage is bounded,
    // so a long source path prefix used to truncate the actual validation cause.
    char locationBuf[256];
    snprintf(locationBuf, sizeof(locationBuf), " [at %s:%d, argument %d]", file, line, argNumber);

    // Allocate buffer for the formatted message
    std::string formattedMsg;
    if (msgLen > 0) {
      std::vector<char> msgBuf(msgLen + 1);
      va_start(args, format);
      vsnprintf(msgBuf.data(), msgBuf.size(), format, args);
      va_end(args);
      formattedMsg = msgBuf.data();
    }

    ErrorResult errorResult;
    errorResult.status = Status::BAD_ARGUMENTS;
    errorResult.message = formattedMsg + locationBuf;
    return errorResult;
  }
  ErrorResult errorResult;
  errorResult.status = Status::OK;
  return errorResult;
}

DeclarableOp::DeclarableOp() {
  // no-op
}

DeclarableOp::DeclarableOp(const char *name, bool isLogical) {
  _descriptor = new OpDescriptor(name, isLogical);
  _name = name;
}

DeclarableOp::DeclarableOp(const char *name, int numInputs, bool scalar) {
  _descriptor = new OpDescriptor(numInputs, name, scalar);
  _name = name;
}

DeclarableOp::DeclarableOp(int numInputs, int numOutputs, const char *opName, bool allowsInplace) {
  _descriptor = new OpDescriptor(numInputs, numOutputs, opName, allowsInplace);
  _name = opName;
}

DeclarableOp::DeclarableOp(int numInputs, int numOutputs, const char *opName, bool allowsInplace, bool divergent) {
  _descriptor = new OpDescriptor(numInputs, numOutputs, opName, allowsInplace, divergent);
  _name = opName;
}

DeclarableOp::DeclarableOp(int numInputs, int numOutputs, const char *opName, bool allowsInplace, int tArgs,
                           int iArgs) {
  _descriptor = new OpDescriptor(numInputs, numOutputs, opName, allowsInplace, tArgs, iArgs);
  _name = opName;
}

DeclarableOp::~DeclarableOp() {
  if (_descriptor != nullptr) delete _descriptor;

  if (_scalar != nullptr) delete _scalar;
}

OpDescriptor *DeclarableOp::getOpDescriptor() { return _descriptor; }

// ADR-0203 section 6: every op's FP8 default, declared once at registration so every reader sees it
// (declaresFp8Legalization, fp8LegalizationFor, the possible modes, the KernelSpec op.fp8CallMode oracle and
// fp8CarriedTuple). An op whose own DECLARE_TYPES declares nothing, names no FP8 type (it owns no FP8 kernel:
// SD_COMMON_TYPES carries none) and is not VIEW_PRODUCING, CAST or RETAINED_OUTPUT takes:
//   - OP_TRAIT_STRUCTURAL_MOVE: the per-call movement policy (OpDescriptor::setFp8MovementDefault), a bit-exact
//     STORAGE_COPY when every DATA input and every output share one dtype, else WIDEN_COMPUTE;
//   - every other op: WIDEN_COMPUTE, FP8 operands computed in FLOAT32 and an FP8 output rounded once.
// This generalises the broadcastable family's class declaration (the former Fp8BroadcastableGuard) to every op. A
// per-op declaration overrides it, so an op that carries FP8 through its own declaration keeps exactly that mode.
static void declareFp8LegalizationDefault(OpDescriptor* descriptor) {
  if (descriptor == nullptr || descriptor->declaresFp8Legalization() || descriptor->namesFp8Type()) return;
  if (descriptor->hasAnyTrait(static_cast<uint64_t>(OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_CAST | OP_TRAIT_RETAINED_OUTPUT)))
    return;
  if (descriptor->hasAnyTrait(static_cast<uint64_t>(OP_TRAIT_STRUCTURAL_MOVE)))
    descriptor->setFp8MovementDefault();
  else
    descriptor->setFp8Legalization(Fp8Legalization::WIDEN_COMPUTE);
}

void DeclarableOp::initializeDescriptor() {
  std::lock_guard<std::mutex> lock(_registrator);
  if (!_registered) {
    registerTypes();
    declareFp8LegalizationDefault(_descriptor);
    // A contradictory FP8 legalization or input-role declaration fails registration by name, never a later execution.
    if (_descriptor != nullptr) {
      _descriptor->validateFp8Legalization();
      _descriptor->validateInputRoles();
    }
    _registered = true;
  }
}

std::string *DeclarableOp::getOpName() { return _descriptor->getOpName(); }

sd::LongType DeclarableOp::getOpHash() { return _descriptor->getHash(); }

sd::NDArray *sd::ops::DeclarableOp::getNullifiedZ(Context &block, int inputId) {
  auto result = getZ(block, inputId);
  if (result != nullptr && !block.isInplace()) result->nullify();

  return result;
}

namespace {
// An in-place op whose descriptor promotes the output dtype away from its input (ANY input ->
// ALL_FLOATS output, e.g. log1p/tanh on an integer/bool input: see DataTypeAdmission.h's
// pickOutputDataType) cannot honestly write the promoted type into the input's own buffer. Build a
// fresh, densely-strided array of `resolvedType` with `x`'s shape/order instead of aliasing `x`; `x`
// itself is left completely untouched.
sd::NDArray *allocatePromotedInplaceOutput(sd::NDArray *x, sd::DataType resolvedType, sd::LaunchContext *context) {
  auto *xShape = x->shapeInfo();
  auto *newShape = sd::ConstantShapeHelper::getInstance().createShapeInfo(
      resolvedType, shape::order(xShape), shape::rank(xShape), shape::shapeOf(xShape), shape::extra(xShape));
  return new sd::NDArray(sd::denseOutputShapeInfo(newShape), true, context, false);
}

// Output `index`'s dtype for a fastpath call keyed on `x`: pickOutputDataType with the VALUE-input join of
// DataTypeAdmission.h, so an in-place call resolves the type the op's shape function (CONFIGURABLE_OP_IMPL) gives
// the same inputs.
sd::DataType resolveFastpathOutputDataType(sd::ops::OpDescriptor &descriptor, int index, sd::NDArray *x,
                                           sd::graph::Context &ctx) {
  const sd::DataType resolved = sd::ops::pickOutputDataType(descriptor, index, x->dataType());
  if (resolved == x->dataType() || !descriptor.hasValueInputs()) return resolved;
  std::vector<sd::DataType> inputTypes;
  for (auto *input : ctx.fastpath_in())
    inputTypes.push_back(input == nullptr ? sd::DataType::UNKNOWN : input->dataType());
  return sd::ops::pickOutputDataType(descriptor, index, x->dataType(), inputTypes, *ctx.getBArguments());
}
}  // namespace

sd::NDArray *sd::ops::DeclarableOp::getZ(Context &ctx, int inputId) {
  NDArray *z = nullptr;

  if (ctx.isFastPath()) {
    if (ctx.fastpath_out().size() <= static_cast<size_t>(inputId)) {
      if (ctx.isInplace()) {
        auto *x = ctx.fastpath_in()[inputId];
        const DataType resolved = resolveFastpathOutputDataType(*_descriptor, inputId, x, ctx);
        if (resolved != x->dataType()) {
          // The promoted output cannot alias x's buffer: allocate fresh and publish it as this
          // context's output so callers (including the Java OpContext bridge) read the real result
          // instead of the stale, wrongly-typed input.
          z = allocatePromotedInplaceOutput(x, resolved, ctx.launchContext());
          ctx.setOutputArray(inputId, z, true);
        } else {
          z = x;
        }
      } else
        THROW_EXCEPTION("fastpath_out: unresolved output array");
    } else {
      z = ctx.fastpath_out()[inputId];
      if (ctx.isInplace() && z != nullptr) {
        auto *x = ctx.fastpath_in().size() > static_cast<size_t>(inputId) ? ctx.fastpath_in()[inputId] : z;
        const DataType resolved = resolveFastpathOutputDataType(*_descriptor, inputId, x, ctx);
        if (resolved != z->dataType()) {
          auto *freshZ = allocatePromotedInplaceOutput(x, resolved, ctx.launchContext());
          ctx.setOutputArray(inputId, freshZ, true);
          z = freshZ;
        }
      }
    }
  } else {
    std::pair<int, int> pair(ctx.nodeId(), inputId);

    if (ctx.isInplace()) {
      z = ctx.variable(inputId)->getNDArray();

      const DataType resolved = pickOutputDataType(*_descriptor, inputId, z->dataType());
      const bool promoted = resolved != z->dataType();
      if (promoted) {
        // Same reasoning as the fastpath branch above: the promoted type cannot alias the input's
        // buffer, so this output variable gets its own freshly-allocated, framework-owned array
        // instead of sharing the input's.
        z = allocatePromotedInplaceOutput(z, resolved, ctx.launchContext());
      }

      // hypothetically it's possible to have no variable. chances are low, but who knows. let's just create it for now
      if (!ctx.getVariableSpace()->hasVariable(pair)) {
        auto var = new Variable();
        ctx.getVariableSpace()->putVariable(pair, var);
      }

      // now we're saving input array as output array (or, when promoted, the fresh array above)
      auto var = ctx.getVariableSpace()->getVariable(pair);
      // A promoted array is owned by nobody else and must stay removable so the output variable
      // can free it; an aliased array is owned by the input variable, so this variable must not
      // double-free it.
      var->markRemovable(promoted);
      var->setNDArray(z);
    } else if (!ctx.isInplace()) {
      auto var = ctx.variable(pair);
      if (var->getNDArray() != nullptr && var->getNDArray()->nonNull()) {
        z = var->getNDArray();
      } else {
        sd_debug("Can't get Z variable for node_%i!\n", ctx.nodeId());
      }
    } else {
      THROW_EXCEPTION("getZ: Unable to return z variable!");
    }
  }

  return z;
}

int sd::ops::DeclarableOp::prepareOutputs(Context &ctx) {
  auto workspace = ctx.getWorkspace();
  GraphProfile *prof = nullptr;
  NodeProfile *node = nullptr;
  std::chrono::time_point<std::chrono::system_clock> inputEnd, inputStart, shapeStart, shapeEnd, arrayStart, arrayEnd;
  bool canUseFastPath = true;

  auto fp = ctx.isFastPath();

  if (ctx.isInplace()) {
    if (sd::env_isProfiling() && node != nullptr) {
      if (fp) {
        //
      } else {
        for (auto p : *ctx.inputs()) {
          auto var = ctx.variable(p);
          if (var->variableType() == VariableType::NDARRAY) {
            NDArray *array = var->getNDArray();

            node->addInputShape(array->shapeInfo());
            node->addOutputShape(array->shapeInfo());
          }
        }
      }
    }

    // if that's not fp, we can still propagate inputs and outputs
    if (!fp) {
      int cnt = 0;
      auto id = ctx.nodeId();
      auto vs = ctx.getVariableSpace();
      for (auto p : *ctx.inputs()) {
        auto var = ctx.variable(p);
        if (var->variableType() == VariableType::NDARRAY) {
          NDArray *array = var->getNDArray();
          ctx.setInputArray(cnt, array);
          ctx.setOutputArray(cnt, array);

          // in case of this override we might need to update outputs in the Graph VariableSpace as well
          if (vs != nullptr) {
            if (vs->hasVariable(id, cnt)) {
              auto v2 = vs->getVariable(id, cnt);
              if (!v2->hasNDArray()) {
                v2->setNDArray(array);
                v2->markRemovable(false);
              }
            } else {
              auto v2 = vs->putVariable(id, cnt, array);
              v2->markRemovable(false);
            }
          }

          cnt++;
        } else {
          canUseFastPath = false;
        }
      }
    }

    if (!canUseFastPath) ctx.forbidFastPath(true);

    // do nothing, getZ result will do the trick
    return static_cast<int>(ctx.width());
  } else {
    // if op is not inplace - we should pre-allocate arrays
    ShapeList inSha;
    int results = 0;

    if (sd::env_isProfiling() && node != nullptr) inputStart = std::chrono::system_clock::now();

    // we build list of input shapes
    if (fp) {
      int fpIdx = 0;
      auto& fpIn = ctx.fastpath_in();
      for (const auto p : fpIn) {
        if (p != nullptr) {
          auto si = p->shapeInfo();
          inSha.push_back(si);
        } else {
          inSha.push_back(nullptr);
        }
        fpIdx++;
      }
    } else {
      int arrCnt = 0;
      for (auto p : *ctx.inputs()) {
        auto var = ctx.variable(p);
        if (var->variableType() == VariableType::NDARRAY) {
          NDArray *array = var->getNDArray();
          var->markRemovable(false);
          if (array == nullptr) {
            std::string msg = "OP PREPARE OUTPUTS: Variable wasn't resolved prior shape calculation; Variable: [" + std::to_string(p.first) + ":" + std::to_string(p.second) + "]";
            THROW_EXCEPTION(msg.c_str());
          }

          inSha.push_back(array->shapeInfo());

          // we're also filling ctx with arrays
          if (canUseFastPath) ctx.setInputArray(arrCnt++, array);
        } else {
          canUseFastPath = false;
        }
      }
    }


    // if we override shape function, we'll return size of fastPath
    if (fp && ctx.shapeFunctionOverride()) {
      return (int)ctx.fastpath_out().size();
    }

    // optionally saving input time
    if (sd::env_isProfiling() && node != nullptr) {
      inputEnd = std::chrono::system_clock::now();
      auto inputTime = std::chrono::duration_cast<std::chrono::nanoseconds>(inputEnd - inputStart).count();
      node->setInputTime(inputTime);

      // saving output shapes in profile
      for (int e = 0; e < inSha.size(); e++) node->addInputShape(inSha.at(e));

      shapeStart = std::chrono::system_clock::now();
    }


    auto outSha = this->calculateOutputShape(&inSha, ctx);
    if (sd::env_isDebugAndVerbose()) {
      auto* desc = this->getOpDescriptor();
      auto* namePtr = desc ? desc->getOpName() : nullptr;
      const char* opNameStr = (namePtr && !namePtr->empty()) ? namePtr->c_str() : "<unknown>";
      sd_debug("Node_%i: %s\n", ctx.nodeId(), opNameStr);
      sd_debug("Input shapes:\n",0);
      for (int e = 0; e < inSha.size(); e++) {
        if (inSha.at(e) != nullptr) {
          sd_debug("Shape_%i: ", e);
          shape::printShapeInfoLinear(inSha.at(e));
        } else {
          sd_debug("Shape_%i: nullptr\n", e);
        }
      }
      sd_debug("Output shapes:\n",0);
      for (int e = 0; e < outSha->size(); e++) {
        if (outSha->at(e) != nullptr) {
          sd_debug("Shape_%i: ", e);
          shape::printShapeInfoLinear(outSha->at(e));
        } else {
          sd_debug("Shape_%i: nullptr\n", e);
        }
      }
    }


    results = outSha->size();

    // optionally saving shapeTime
    if (sd::env_isProfiling() && node != nullptr) {
      shapeEnd = std::chrono::system_clock::now();
      auto prepTime = std::chrono::duration_cast<std::chrono::nanoseconds>(shapeEnd - shapeStart).count();
      node->setShapeFunctionTime(prepTime);

      // saving output shapes in profile
      for (int e = 0; e < outSha->size(); e++) node->addOutputShape(outSha->at(e));

      arrayStart = std::chrono::system_clock::now();
    }

    int cnt = 0;
    for (int jj = 0; jj < outSha->size(); jj++) {
      // Shape functions may return an input view's shapeInfo; arrays allocated here own their buffer.
      auto out = ownedOutputShapeInfo(outSha->at(jj));
      if (!fp) {
        // we need to check, if Z is really needed
        std::pair<int, int> pair(ctx.nodeId(), cnt++);

        if (!ctx.isValueAvailable(pair.second)) {
          if (sd::env_isDebugAndVerbose())
            shape::printShapeInfoLinear("OP PREPARE OUTPUTS: Going to create variable with shape", out);

          // we're creating non-initialized array here. The descriptor may carry the strides and view flags of an
          // input (or of the view an op can make of it), and a new array holds exactly its length elements: it is
          // allocated dense, in the descriptor's shape, type and order.
          auto outArr = new NDArray(denseOutputShapeInfo(out), true, ctx.launchContext(), false);

          ctx.pushNDArrayToVariableSpace(pair, outArr);

          if (canUseFastPath) ctx.setOutputArray(pair.second, outArr);
        } else {
          // validate/compare shapes here. existent vs provided in outSha
          auto var = ctx.variable(pair);
          auto shape = var->getNDArray()->shapeInfo();

          if (canUseFastPath) ctx.setOutputArray(pair.second, var->getNDArray());

          // note we only compare the shapes here not the shape info which may
          // have extra information attached to it. We compare data types and empty status down below.
          // sometimes empty strides (that don't actually matter) can cause errors, we omit this on purpose
          if (!shape::equalsSoft(out, shape)) {
            auto eShape = ShapeUtils::shapeAsString(out);
            auto aShape = ShapeUtils::shapeAsString(shape);
            auto eShapeInfoString = ShapeUtils::shapeInfoAsString(out);
            auto aShapeInfoString = ShapeUtils::shapeInfoAsString(shape);
            delete outSha;

            sd_printf(
                "OP PREPARE OUTPUTS: Op name: %s Failed to set output for op context. Expected vs provided shapes mismatch %s vs %s at index %i with expected shape info %s and output "
                "shape info %s\n",
                getOpName()->c_str(),eShape.c_str(), aShape.c_str(), pair.second, eShapeInfoString.c_str(), aShapeInfoString.c_str());

            THROW_EXCEPTION("OP PREPARE OUTPUTS: Expected vs provided shapes mismatch first case");
          }

          if (shape::isEmptyConst(out) != shape::isEmptyConst(shape)) {
            sd_printf("OP PREPARE OUTPUTS: First array empty: %d Second shape empty: %d\n", shape::isEmptyConst(out), shape::isEmptyConst(shape));
            delete outSha;
            THROW_EXCEPTION("OP PREPARE OUTPUTS: Expected vs provided shapes mismatch");
          }

          // checking out data type equality
          if (ArrayOptions::dataType(out) != ArrayOptions::dataType(shape)) {
            std::string msg =
                "Provided array [" + StringUtils::valueToString<int>(pair.second) + "] has unexpected data type";
            delete outSha;
            std::string dtMsg = msg + "; Expected: [" + DataTypeUtils::asString(ArrayOptions::dataType(out)) + "]; Actual: [" + DataTypeUtils::asString(ArrayOptions::dataType(shape)) + "]";
            THROW_EXCEPTION(dtMsg.c_str());
          }
        }
      } else {
        auto fout = ctx.fastpath_out();
        size_t idx = cnt++;
        if (fout.size() <= idx) {
          // array doesnt exist: a new dense array in the descriptor's shape, type and order (see above)
          auto outArr = new NDArray(denseOutputShapeInfo(out), true, ctx.launchContext());
          ctx.setOutputArray(idx, outArr, true);
        } else {
          auto array = fout[idx];
          if (array == nullptr) {
            std::string errorMessage = "OP PREPARE OUTPUTS: Output array at index ";
            errorMessage += std::to_string(idx);
            errorMessage += " is nullptr for op ";
            errorMessage += *getOpName();
            delete outSha;
            THROW_EXCEPTION(errorMessage.c_str());
          }
          sd::LongType* arrayShapeInfo = nullptr;
          try {
            arrayShapeInfo = array->shapeInfo();
          } catch (...) {
            std::string errorMessage = "OP PREPARE OUTPUTS: Output array at index ";
            errorMessage += std::to_string(idx);
            errorMessage += " has null or invalid shapeInfo for op ";
            errorMessage += *getOpName();
            errorMessage += ". This usually indicates the OpaqueNDArray was invalidated "
                           "after being passed to native code (possible Java GC issue or "
                           "array was closed/modified).";
            delete outSha;
            THROW_EXCEPTION(errorMessage.c_str());
          }
          int shapeEquals = shape::equalsSoft(out, arrayShapeInfo);
          // Empty as NDArray::isEmpty() counts it, ARRAY_EMPTY or zero length, on both sides: a
          // shape function may describe a zero-length vector (shape_of of a scalar) without the
          // flag that the caller's preallocated array carries.
          int arrayEmpty = array->isEmpty();
          int expectedEmpty = shape::isEmptyConst(out) || shape::length(out) == 0;
          if (sd::env_isDebugAndVerbose()) {
            sd_debug("OP PREPARE OUTPUTS: op=%s index=%zu array=%p expectedEmpty=%d actualEmpty=%d expectedExtras=%lld actualExtras=%lld expectedEws=%lld actualEws=%lld\n",
                     getOpName()->c_str(), idx, array, expectedEmpty, arrayEmpty,
                     static_cast<long long>(shape::extra(out)), static_cast<long long>(shape::extra(arrayShapeInfo)),
                     static_cast<long long>(shape::elementWiseStride(out)),
                     static_cast<long long>(shape::elementWiseStride(arrayShapeInfo)));
          }
          if (expectedEmpty != arrayEmpty) {
            auto expectedShapeInfo = ShapeUtils::shapeInfoAsString(out);
            auto actualShapeInfo = ShapeUtils::shapeInfoAsString(arrayShapeInfo);
            delete outSha;
            std::string errorMessage = "OP PREPARE OUTPUTS: preallocated fast-path output empty status differs from calculated output for op ";
            errorMessage += *getOpName();
            errorMessage += "; expected=" + expectedShapeInfo + "; actual=" + actualShapeInfo;
            THROW_EXCEPTION(errorMessage.c_str());
          }
          // checking out shape equality
          if (!shapeEquals) {
            auto eShape = ShapeUtils::shapeAsString(out);
            auto aShape = ShapeUtils::shapeAsString(arrayShapeInfo);
            auto eShapeInfoString = ShapeUtils::shapeInfoAsString(out);
            auto aShapeInfoString = ShapeUtils::shapeInfoAsString(arrayShapeInfo);
            if (eShapeInfoString != aShapeInfoString) {
              delete outSha;

              sd_printf(
                  "OP PREPARE OUTPUTS: OP name: %s Expected vs provided shapes mismatch %s vs %s at index %i with expected shape info %s and output "
                  "shape info %s. Conditions, shapeEquals: %d, array empty: %d\n",
                  getOpName()->c_str(),eShape.c_str(), aShape.c_str(), idx, eShapeInfoString.c_str(), aShapeInfoString.c_str(), shapeEquals,
                  arrayEmpty);
              THROW_EXCEPTION("Output array did not match expected shape.");
            }
          }
        }
      }
    }

    if (!canUseFastPath) ctx.forbidFastPath(true);

    delete outSha;

    // saving arrayTime
    if (sd::env_isProfiling() && node != nullptr) {
      arrayEnd = std::chrono::system_clock::now();
      auto arrayTime = std::chrono::duration_cast<std::chrono::nanoseconds>(arrayEnd - arrayStart).count();
      node->setArrayTime(arrayTime);
    }

    return results;
  }
}

void sd::ops::DeclarableOp::storeResult(Context &block, int outputNumber, NDArray *array) {
  this->storeResult(block, outputNumber, *array);
}

void sd::ops::DeclarableOp::storeResult(sd::graph::Context &ctx, int outputNumber, NDArray &array) {
  ctx.pushNDArrayToVariableSpace(ctx.nodeId(), outputNumber, &array, !ctx.isInplace());
}

bool sd::ops::DeclarableOp::allocateResult(Context &block, sd::LongType *shape) {
  auto var = block.variable(block.getNodeId(), 0);

  auto workspace = block.getWorkspace();

  sd::LongType len = shape::length(shape);
  sd::LongType *__shape;
  ALLOCATE(__shape, workspace, shape::shapeInfoLength(shape), sd::LongType);  // new int[shape[0] * 2 + 4];

  memcpy(__shape, shape, shape::shapeInfoByteLength(shape));

  // if that's first run - we probably have nothing here
  if (var->getNDArray() == nullptr) {
    auto shapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(__shape)->primary();
    RELEASE(__shape, workspace);
    DataBuffer * buffer = nullptr;
    try {
      buffer = new DataBuffer(len * sizeof(int8_t), ArrayOptions::dataType(shapeInfo), workspace);
      var->setNDArray(new NDArray(buffer, shapeInfo, block.launchContext()));
    } catch (...) {
      // Clean up buffer if NDArray construction fails
      if (buffer != nullptr) {
        delete buffer;
      }
      throw;
    }
  } else if (var->getNDArray()->lengthOf() != len) {
    // if length not match - lets reallocate array
    delete var->getNDArray();
    auto shapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(__shape)->primary();
    DataBuffer * buffer = nullptr;
    try {
      buffer = new DataBuffer(len * sizeof(int8_t), ArrayOptions::dataType(shapeInfo), workspace);
      var->setNDArray(new NDArray(buffer, shapeInfo, block.launchContext()));
    } catch (...) {
      // Clean up buffer if NDArray construction fails
      if (buffer != nullptr) {
        delete buffer;
      }
      RELEASE(__shape, workspace);
      throw;
    }
    RELEASE(__shape, workspace);
  } else {
    RELEASE(__shape, workspace);
  }

  return true;
}


void sd::ops::DeclarableOp::DeclarableOp::traceExecIfNeeded(Context &block) {
  if(OpRegistrator::getInstance().traceOps()) {
    std::vector<const LongType *> *inputShapeBuffers = new std::vector<const LongType *>();
    for(size_t i = 0; i < block.width(); i++) {
      inputShapeBuffers->push_back(block.variable(i)->getNDArray()->shapeInfo());
    }
    std::vector<const LongType *> *outputShapeBuffers = new std::vector<const LongType *>();
    for(size_t i = 0; i < block.outputWidth(); i++) {
      outputShapeBuffers->push_back(block.fastpath_out()[i]->shapeInfo());
    }

    OpExecTrace *opExecTrace = new OpExecTrace(inputShapeBuffers,outputShapeBuffers, getOpName());
    OpRegistrator::getInstance().registerOpExec(opExecTrace);
  }
}

bool sd::ops::DeclarableOp::allocateResult(Context &block, std::initializer_list<sd::LongType> &shape, char order) {
  auto var = block.variable(block.getNodeId(), 0);
  auto workspace = block.getWorkspace();

  std::vector<sd::LongType> shape2 = shape;
  sd::LongType len = shape::length(shape);
  // if that's first run - we probably have nothing here
  if (var->getNDArray() == nullptr) {
    var->setNDArray(new NDArray(order, shape2, block.dataType(), block.launchContext()));
  } else if (var->getNDArray()->lengthOf() != len) {
    // if length not match - lets reallocate array
    delete var->getNDArray();
    var->setNDArray(new NDArray(order, shape2, block.dataType(), block.launchContext()));
  }

  return true;
}

// validateDataTypes' refusal of a same-mode output whose type source holds no array: the input at the output's
// position, or input 0 past the last input.
static std::string sameModeOutputRefusal(sd::ops::OpDescriptor &descriptor, size_t index) {
  return "Op: [" + std::string(descriptor.getOpName()->data()) + "] same-mode output [" + std::to_string(index) +
         "] has no input at its position to take its type from";
}

sd::Status sd::ops::DeclarableOp::validateDataTypes(Context &block) {
  initializeDescriptor();

  // An FP8 input of an op that declares an FP8 legalization is admitted by the carrier Fp8LegalizationGuard hands the
  // body (LegalizedOutputAdmission.h admitLegalizedInputDataType), read with the call's operand types by position. The
  // guard legalizes every fastpath call; a VariableSpace call reaches it only when every input variable holds an array
  // (the output rule below states why), so any other VariableSpace call keeps the plain rule.
  auto fp8InputAdmitted = [&](size_t index, DataType dtype) {
    if (dtype != DataType::FLOAT8 && dtype != DataType::FLOAT8_E5M2) return false;
    std::vector<DataType> callInputTypes, callOutputTypes;
    if (block.isFastPath()) {
      for (auto in : block.fastpath_in()) callInputTypes.push_back(in != nullptr ? in->dataType() : DataType::UNKNOWN);
      for (auto out : block.fastpath_out())
        callOutputTypes.push_back(out != nullptr ? out->dataType() : DataType::UNKNOWN);
    } else {
      for (auto &p : *(block.inputs())) {
        auto input = block.variable(p);
        if (input == nullptr || input->variableType() != VariableType::NDARRAY || input->getNDArray() == nullptr)
          return false;
        callInputTypes.push_back(input->getNDArray()->dataType());
      }
      auto varSpace = block.getVariableSpace();
      for (size_t o = 0; varSpace != nullptr && varSpace->hasVariable(block.nodeId(), o); o++) {
        auto output = block.variable(block.nodeId(), o);
        callOutputTypes.push_back(output != nullptr && output->hasNDArray() ? output->getNDArray()->dataType()
                                                                            : DataType::UNKNOWN);
      }
    }
    if (index >= callInputTypes.size()) return false;
    return admitLegalizedInputDataType(*_descriptor, static_cast<int>(index), dtype, callInputTypes, &callOutputTypes,
                                       *block.getIArguments(), *block.getTArguments(), *block.getBArguments());
  };

  // The call's input dtypes by position (UNKNOWN for an absent input, or for a variable that holds no array): the
  // input kind rule and the output rule read each input's role.
  std::vector<DataType> positionalInputTypes;
  if (block.isFastPath()) {
    positionalInputTypes.reserve(block.fastpath_in().size());
    for (auto in : block.fastpath_in())
      positionalInputTypes.push_back(in != nullptr ? in->dataType() : DataType::UNKNOWN);
  } else {
    for (auto &p : *(block.inputs())) {
      auto input = block.variable(p);
      positionalInputTypes.push_back(input != nullptr && input->hasNDArray() && input->getNDArray() != nullptr
                                         ? input->getNDArray()->dataType()
                                         : DataType::UNKNOWN);
    }
  }
  const int numIArgs = static_cast<int>(block.getIArguments()->size());
  // A string the op reads as numbers is refused by its kind before the position's type set (DataTypeAdmission.h).
  auto refuseStringReadAsNumber = [&](size_t index, DataType dtype) {
    if (admitInputDataType(*_descriptor, static_cast<int>(index), dtype, positionalInputTypes, numIArgs,
                           *block.getBArguments()) != InputDataTypeAdmission::ADMITTED)
      THROW_EXCEPTION(inputDataTypeRefusal(*_descriptor, static_cast<int>(index), dtype).c_str());
  };

  // rolling over inputs first
  size_t cnt = 0;
  if (block.isFastPath()) {
    for (auto array : block.fastpath_in()) {
      if (array == nullptr) {
        cnt++;  // an absent input still holds its position: each later input is checked against its own set
        continue;
      }

      auto dtype = array->dataType();
      refuseStringReadAsNumber(cnt, dtype);

      if (!_descriptor->checkInputMatch(cnt, dtype) && !fp8InputAdmitted(cnt, dtype)) {
        auto ctype = DataTypeUtils::asString(dtype);

        auto inputTypes2 = _descriptor->getInputTypesForInput(cnt);
        if(inputTypes2.size() > 1) {
          std::string allTypes;
          for(size_t i = 0; i < inputTypes2.size(); i++) {
            allTypes += DataTypeUtils::asString(inputTypes2[i]);
            if(i < inputTypes2.size() - 1) {
              allTypes += ",";
            }
          }
          std::string errorMessage;
          errorMessage += "Op: [";
          errorMessage += _descriptor->getOpName()->data();
          errorMessage += "];";
          errorMessage += " for input: ";
          errorMessage += std::to_string(cnt);
          errorMessage += " DataType: [";
          errorMessage += ctype.c_str();
          errorMessage += "] Expected data types:[ ";
          errorMessage += allTypes.c_str();
          errorMessage += "]";
          THROW_EXCEPTION(errorMessage.c_str());
        } else {
          std::string errorMessage;
          errorMessage += "Op: [";
          errorMessage += _descriptor->getOpName()->data();
          errorMessage += "] failed check for input [";
          errorMessage += std::to_string(cnt);
          errorMessage += "], DataType: [";
          errorMessage += ctype.c_str();
          errorMessage += "]";
          THROW_EXCEPTION(errorMessage.c_str());
        }
      }
      cnt++;
    }

  } else {
    for (auto &p : *(block.inputs())) {
      auto var = block.variable(p);

      // only validating non-null variables
      if (var != nullptr && var->hasNDArray()) {
        auto array = var->getNDArray();
        refuseStringReadAsNumber(cnt, array->dataType());
        if (!_descriptor->checkInputMatch(cnt, array->dataType()) && !fp8InputAdmitted(cnt, array->dataType())) {
          auto ctype = DataTypeUtils::asString(array->dataType());
          std::string errorMessage;
          errorMessage += "Op: [";
          errorMessage += _descriptor->getOpName()->data();
          errorMessage += "] failed check for input [";
          errorMessage += std::to_string(cnt);
          errorMessage += "], DataType: [";
          errorMessage += ctype.c_str();
          errorMessage += "]";
          THROW_EXCEPTION(errorMessage.c_str());
        }
      }

      cnt++;
    }
  }

  if (block.isFastPath()) {
    // An absent output still holds its position: each later output is checked against its own rule.
    for (size_t index = 0; index < block.fastpath_out().size(); index++) {
      auto array = block.fastpath_out()[index];
      if (array == nullptr) continue;

      sd::DataType cType;
      try {
        cType = array->dataType();
      } catch (...) {
        std::string errorMessage = "validateDataTypes: Output array at index ";
        errorMessage += std::to_string(index);
        errorMessage += " has null or invalid shapeInfo for op ";
        errorMessage += _descriptor->getOpName()->data();
        errorMessage += ". This usually indicates the OpaqueNDArray was invalidated "
                       "after being passed to native code (possible Java GC issue or "
                       "array was closed/modified). Output array pointer: ";
        errorMessage += std::to_string(reinterpret_cast<uintptr_t>(array));
        THROW_EXCEPTION(errorMessage.c_str());
      }

      // for same mode, output type must be the same as input type
      DataType sameModeInput = cType;
      if (_descriptor->isSameMode()) {
        const auto &sameModeSources = block.fastpath_in();
        if (sameModeSources.empty()) continue;
        NDArray *source = sameModeSources[index < sameModeSources.size() ? index : 0];
        if (source == nullptr) THROW_EXCEPTION(sameModeOutputRefusal(*_descriptor, index).c_str());
        sameModeInput = source->dataType();
      }
      OutputDataTypeAdmission admission =
          admitOutputDataType(*_descriptor, static_cast<int>(index), cType, sameModeInput, positionalInputTypes,
                              static_cast<int>(block.getIArguments()->size()), *block.getBArguments());
      // An FP8 output of an op that declares an FP8 legalization is admitted by the call's own mode
      // (LegalizedOutputAdmission.h); the VariableSpace branch below applies the same rule to the calls the guard
      // legalizes there.
      if (admission != OutputDataTypeAdmission::ADMITTED &&
          (cType == DataType::FLOAT8 || cType == DataType::FLOAT8_E5M2)) {
        std::vector<DataType> callOutputTypes;
        for (auto out : block.fastpath_out())
          callOutputTypes.push_back(out != nullptr ? out->dataType() : DataType::UNKNOWN);
        admission = admitLegalizedOutputDataType(*_descriptor, static_cast<int>(index), cType, sameModeInput,
                                                 positionalInputTypes, callOutputTypes, *block.getIArguments(),
                                                 *block.getTArguments(), *block.getBArguments());
      }
      if (admission != OutputDataTypeAdmission::ADMITTED) {
        auto t = DataTypeUtils::asString(cType);
        std::string errorMessage;
        errorMessage += "Op: [";
        errorMessage += _descriptor->getOpName()->data();
        errorMessage += "] failed check for output [";
        errorMessage += std::to_string(index);
        errorMessage += "], DataType: [";
        errorMessage += t.c_str();
        errorMessage += outputDataTypeRefusalSuffix(admission);
        THROW_EXCEPTION(errorMessage.c_str());
      }
    }
  } else {
    // checking optionally available outputs
    auto varSpace = block.getVariableSpace();
    for (size_t index = 0; index < static_cast<size_t>(DataTypeUtils::max<int>()); index++) {
      if (varSpace != nullptr && varSpace->hasVariable(block.nodeId(), index)) {
        auto var = block.variable(block.nodeId(), index);

        // only validating non-null variables
        if (var != nullptr && var->hasNDArray()) {
          auto array = var->getNDArray();
          auto cType = array->dataType();

          // for same mode, output type must be the same as input type
          DataType sameModeInput = cType;
          if (_descriptor->isSameMode()) {
            if (block.width() == 0) continue;
            auto source = block.variable(index < block.width() ? static_cast<int>(index) : 0);
            if (source == nullptr || !source->hasNDArray() || source->getNDArray() == nullptr)
              THROW_EXCEPTION(sameModeOutputRefusal(*_descriptor, index).c_str());
            sameModeInput = source->getNDArray()->dataType();
          }
          OutputDataTypeAdmission admission =
              admitOutputDataType(*_descriptor, static_cast<int>(index), cType, sameModeInput, positionalInputTypes,
                                  static_cast<int>(block.getIArguments()->size()), *block.getBArguments());
          // The fastpath branch's FP8 output rule (LegalizedOutputAdmission.h). A VariableSpace call (evaluate, the
          // RandomGenerator execute) reaches Fp8LegalizationGuard on the fastpath as well: prepareOutputs, which runs
          // after this check and before the guard, copies every NDARRAY variable onto the fastpath and forbids it only
          // when an input variable is not an NDARRAY. The rule therefore applies exactly when every input variable
          // holds an array -- the calls the guard legalizes -- with the input types in the guard's fastpath order.
          if (admission != OutputDataTypeAdmission::ADMITTED &&
              (cType == DataType::FLOAT8 || cType == DataType::FLOAT8_E5M2)) {
            std::vector<DataType> callInputTypes, callOutputTypes;
            bool guardLegalizes = true;
            for (auto &p : *(block.inputs())) {
              auto input = block.variable(p);
              if (input == nullptr || input->variableType() != VariableType::NDARRAY ||
                  input->getNDArray() == nullptr) {
                guardLegalizes = false;
                break;
              }
              callInputTypes.push_back(input->getNDArray()->dataType());
            }
            if (guardLegalizes) {
              for (size_t o = 0; varSpace->hasVariable(block.nodeId(), o); o++) {
                auto output = block.variable(block.nodeId(), o);
                callOutputTypes.push_back(output != nullptr && output->hasNDArray() ? output->getNDArray()->dataType()
                                                                                    : DataType::UNKNOWN);
              }
              admission = admitLegalizedOutputDataType(*_descriptor, static_cast<int>(index), cType, sameModeInput,
                                                       callInputTypes, callOutputTypes, *block.getIArguments(),
                                                       *block.getTArguments(), *block.getBArguments());
            }
          }
          if (admission != OutputDataTypeAdmission::ADMITTED) {
            auto t = DataTypeUtils::asString(cType);
            std::string errorMessage;
            errorMessage += "Op: [";
            errorMessage += _descriptor->getOpName()->data();
            errorMessage += "] failed check for output [";
            errorMessage += std::to_string(index);
            errorMessage += "], DataType: [";
            errorMessage += t.c_str();
            errorMessage += outputDataTypeRefusalSuffix(admission);
            THROW_EXCEPTION(errorMessage.c_str());
          }
        }
      } else
        break;
    }
  }

  return sd::Status::OK;
}

namespace {
// One STALE_HOST_READ line per (op, node): a gap op runs on every replay, so unthrottled reports flood.
bool firstStaleHostRead(const char* opName, int nodeId) {
  static std::mutex mutex;
  static std::unordered_set<std::string> reported;
  std::string key = std::string(opName) + "#" + std::to_string(nodeId);
  std::lock_guard<std::mutex> lock(mutex);
  return reported.insert(std::move(key)).second;
}

// ADR-0151 section 3: the op-coverage execution ledger keys a cell's dtype
// through resolveCoverageDtypeCell() (NativeTypePolicy.h) -- the SAME
// function KernelLaneCoverage.cpp's native identity denominator
// (nativeCoverageIdentities) calls to build its dtype mask -- so the two
// sides can never disagree about which operand names a cell. A row's own
// declared contract (kernelCoverageDtypeCell) is authoritative when a
// KernelSpec row is registered: e.g. random_gamma/random_poisson pin input
// 0 as an integer shape argument (literalIntInput) and name input 1 (the
// float alpha/lambda operand) as the real dtype cell, so their I32 shape
// argument is never misreported as the execution's dtype. Only called when
// the ledger is enabled.
// The dtype of output `index`'s array, UNKNOWN while it has none (a failure before prepareOutputs
// allocated it). The ledger's keyed cells (nativeCoverageCellKey: cast, bitcast, ggml_dequantize)
// name output 0's type through it, and opCoverageProbeDtype reads an output dtype cell through it.
sd::DataType opCoverageOutputArrayDtype(sd::graph::Context* block, int index) {
  if (block->isFastPath()) {
    if (static_cast<int>(block->fastpath_out().size()) > index && block->fastpath_out()[index] != nullptr) {
      return block->fastpath_out()[index]->dataType();
    }
    return sd::DataType::UNKNOWN;
  }
  auto* variableSpace = block->getVariableSpace();
  if (variableSpace != nullptr && variableSpace->hasVariable(block->nodeId(), index)) {
    auto* variable = variableSpace->getVariable(block->nodeId(), index);
    if (variable != nullptr && variable->getNDArray() != nullptr) return variable->getNDArray()->dataType();
  }
  return sd::DataType::UNKNOWN;
}

sd::DataType opCoverageProbeDtype(sd::ops::DeclarableOp* op, sd::graph::Context* block, int numOutputs) {
  auto* descriptor = op->getOpDescriptor();
  const auto* row = sd::kernelspec::KernelSpecRegistry::getInstance().find(descriptor->getHash());
  const sd::kernelspec::KernelDtypeCell cell = sd::kernelspec::resolveCoverageDtypeCell(descriptor, row);
  if (!cell.isOutput) {
    if (block->width() > cell.index) {
      auto* input = block->array(cell.index);
      if (input != nullptr) return input->dataType();
    }
    return sd::DataType::UNKNOWN;
  }
  if (numOutputs <= 0) return sd::DataType::UNKNOWN;
  return opCoverageOutputArrayDtype(block, cell.index);
}

// ADR-0151 section 3: a throw -- or a plain
// REQUIRE_OK-triggered early return, which is not a throw -- out of
// validation/prepareOutputs (both before execute()'s own try/catch) is a
// failed execution of the op and must reach the ledger too, not just a
// thrown-and-caught validateAndExecute() failure. This guard's destructor
// runs on every exit from its scope -- normal return (REQUIRE_OK) or
// exception unwinding (a throw from inside prepareOutputs()/a shape
// function) alike -- so one instrumentation site covers every exit the
// plain pre-try code can take.
// Only `succeeded` being left false at scope exit fires the record; the
// normal path sets it true right after the guarded block completes.
class OpCoveragePrepGuard {
 public:
  OpCoveragePrepGuard(sd::ops::DeclarableOp* op, sd::graph::Context* block, bool* succeeded)
      : op_(op), block_(block), succeeded_(succeeded) {}
  ~OpCoveragePrepGuard() {
    if (*succeeded_) return;
    if (!sd::coverage::ledgerEnabled()) return;
    std::string message = "shape inference or validation failed before op execution";
    try {
      // THROW_EXCEPTION/resultHelper (system/common.h, system/op_boilerplate.h)
      // set this thread's error context as a side effect before a REQUIRE_OK
      // return or a throw -- peek it (restoring the code so the real failure,
      // which this guard is not swallowing, still reaches the real caller)
      // for a precise message instead of the generic one above.
      sd::ErrorReference* errRef = sd::LaunchContext::currentErrorReference();
      if (errRef != nullptr) {
        const int code = errRef->errorCode();
        if (code != 0) {
          message = errRef->errorMessage();
          errRef->setErrorCode(code);
        }
      }
    } catch (...) {
      // Never let a destructor running during unwinding throw; keep the
      // generic message on any failure to peek the error context.
    }
    sd::coverage::recordOpExecution(op_, opCoverageProbeDtype(op_, block_, 0), opCoverageOutputArrayDtype(block_, 0),
                                    true, message.c_str());
  }
  OpCoveragePrepGuard(const OpCoveragePrepGuard&) = delete;
  OpCoveragePrepGuard& operator=(const OpCoveragePrepGuard&) = delete;

 private:
  sd::ops::DeclarableOp* op_;
  sd::graph::Context* block_;
  bool* succeeded_;
};

// ops/declarable/DataTypeAdmission.h lets a descriptor admit a wider input
// dtype (ANY/INTEGER/BOOL) than the native body/helper actually computes in
// One FP8_LEGALIZATION line per (op, mode): the decision is per call, but it is the same for every call of an op with
// the same arguments, so unthrottled reports flood.
bool firstFp8Legalization(const char* opName, Fp8Legalization mode) {
  static std::mutex mutex;
  static std::unordered_set<std::string> reported;
  std::string key = std::string(opName) + "#" + OpDescriptor::fp8LegalizationName(mode);
  std::lock_guard<std::mutex> lock(mutex);
  return reported.insert(std::move(key)).second;
}

// The input ordinals one call writes in place, by the one input-write contract compiled execution and replay apply
// (dsp::forEachOpWrittenInput: OpDescriptor::addInputWrites behind its argument gate, else setInPlaceWrittenInputs),
// evaluated on the call's own fastpath arrays: input i is wired as external source i. Both dtype guards ask it on the
// arrays they are about to replace, before any is replaced, so a gate that reads an input's rank or dtype sees the call
// as its caller wired it.
std::vector<int> opWrittenInputs(DeclarableOp* op, Context* block, std::vector<NDArray*>& fpIn) {
  struct CallSlot {
    struct { DeclarableOp* op; } ident;
    struct { const int* inputSourceIndices; int numInputs; } wiring;
    struct { const LongType* iArgs; int numIArgs; } args;
  };
  const int numInputs = static_cast<int>(fpIn.size());
  std::vector<int> sources(fpIn.size());
  for (int i = 0; i < numInputs; i++) sources[static_cast<size_t>(i)] = -i - 1;
  const std::vector<LongType>& iArgs = *block->getIArguments();
  CallSlot slot{{op}, {sources.data(), numInputs}, {iArgs.data(), static_cast<int>(iArgs.size())}};
  std::vector<int> written;
  sd::graph::dsp::forEachOpWrittenInput(slot, fpIn.data(), numInputs, static_cast<NDArray**>(nullptr), 0,
                                        [&](int input, int, NDArray*) { written.push_back(input); });
  return written;
}

// FP8 legalization (ADR-0166, "FP8 legalization"; OpDescriptor.h's Fp8Legalization). FP8 has no arithmetic kernel in
// the shared type lists (types.h keeps SD_FP8_TYPES_L out of them), so an op that admits FP8 only through ANY runs an
// FP8 call in the mode its own DECLARE_TYPES declares -- never one inferred from traits -- for one execute() call:
//  - STORAGE_COPY: each FP8 fastpath array is replaced by a UINT8 view of its own bytes (same buffer, offset, shape
//    and strides, as assign.cpp's storage copy), so the op's byte kernel copies every code bit for bit and writes the
//    real storage directly.
//  - WIDEN_COMPUTE / ACCUMULATOR: each FP8 input that is not a VALUE input (ValueInputDtypeGuard converts those)
//    converts exactly to the compute type (TransformAny's FromFp8 pairs) and each FP8 output -- and each narrower
//    floating output no non-FP8 input carries, the output rule's HALF pick for the FP8 call -- is computed in a
//    temporary of that type. finish() rounds every temporary into its real array once through TransformAny's Assign,
//    which reaches float8_*::assign(float) -- the conversion float8's operator= uses -- so the result is
//    fp8(f(float(x))) with one rounding at the store. An in-place call narrows into the ORIGINAL input-0 buffer.
//
// Composition with ValueInputDtypeGuard (single-rounding invariant):
// When both guards apply on a call, Fp8LegalizationGuard is the outer guard and is the SOLE owner of every FP8 output,
// FP8-legalized floating output, and in-place FP8 input 0. `minValueCompute` carries the ADR-0166 floating join of the
// op's non-FP8 VALUE inputs so Fp8LegalizationGuard widens directly to the final compute type (e.g. DOUBLE when a DOUBLE
// VALUE input accompanies an FP8 operand). ValueInputDtypeGuard then skips every output/in-place slot owned by
// Fp8LegalizationGuard (stagesOutput / stagesInplaceInput0), guaranteeing zero nested staging and exactly ONE rounding
// at the final store.
// Restricted to the fastpath storage, as ValueInputDtypeGuard is, and restored the same way.
class Fp8LegalizationGuard {
 public:
  Fp8LegalizationGuard(DeclarableOp* op, Context* block, DataType minValueCompute = DataType::UNKNOWN)
      : _block(block), _minValueCompute(minValueCompute) {
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
    auto& fpIn = block->fastpath_in();
    auto& fpOut = block->fastpath_out();
    if (!holdsFp8(fpIn) && !holdsFp8(fpOut)) return;
    OpDescriptor* descriptor = op->getOpDescriptor();
    if (descriptor == nullptr || !descriptor->declaresFp8Legalization()) return;
    const std::vector<DataType> inputTypes = typesOf(fpIn);
    const std::vector<DataType> outputTypes = typesOf(fpOut);
    _mode = descriptor->fp8LegalizationFor(inputTypes, outputTypes, *block->getIArguments(), *block->getTArguments(),
                                           *block->getBArguments());
    if (_mode == Fp8Legalization::NONE) return;
    report(op, block);
    // An in-place call: getZ hands the body input 0, the view or the wide copy. The caller passes no fastpath output, or
    // passes input 0's own elements again as output 0 (CustomOp.setupOpContextFromCustomOp keeps an in-place op's
    // output arguments); either way output 0 is input 0, and it must be input 0's wide copy, never a temporary of its
    // own that getZ re-resolves from the FP8 input (HALF for a floating-only output) and narrow() rounds a second time.
    _inplace = block->isInplace() && (fpOut.empty() || (!fpIn.empty() && sameElements(fpOut[0], fpIn[0])));
    // The inputs this call writes in place, asked on its own arrays before any is widened. A byte view writes the
    // storage itself, so only a widened copy needs rounding back.
    if (_mode != Fp8Legalization::STORAGE_COPY) _written = opWrittenInputs(op, block, fpIn);
    if (_mode == Fp8Legalization::STORAGE_COPY)
      viewStorage(descriptor, fpIn, fpOut);
    else
      widen(descriptor, inputTypes, fpIn, fpOut);
#endif
  }

  // At the end of the execution scope: after an OK status every wide result goes into its real FP8 array, one rounding
  // each (a byte view already wrote it); then the original arrays are restored, so nothing after the op body sees a
  // view or a temporary.
  void finish(bool ok) {
    if (ok) narrow();
    restore();
  }

  static bool anyFp8(const std::vector<NDArray*>& in, const std::vector<NDArray*>& out) {
#if defined(HAS_FLOAT8) && defined(HAS_UINT8)
    return holdsFp8(in) || holdsFp8(out);
#else
    (void)in;
    (void)out;
    return false;
#endif
  }

  ~Fp8LegalizationGuard() { restore(); }

  Fp8LegalizationGuard(const Fp8LegalizationGuard&) = delete;
  Fp8LegalizationGuard& operator=(const Fp8LegalizationGuard&) = delete;

  bool stagesOutput(int index) const {
    for (const auto& swap : _outputs)
      if (swap.index == index) return true;
    return false;
  }

  bool stagesInplaceInput0() const {
    if (!_inplace) return false;
    for (const auto& swap : _inputs)
      if (swap.index == 0) return true;
    return false;
  }

  // A failed call's message with the caller's types (ADR-0166, "Input roles"). A non-DATA input carried as FLOAT32
  // reaches the body as FLOAT, so a refusal the body words from the array it sees names the carrier. The op's own text
  // is kept unchanged and one note per carried input is appended: " [input i is <original> (carried as FLOAT32 for
  // input role <ROLE>)]". A call that carried none keeps its message byte for byte. Read before restore(), while
  // _carried still describes the body's call.
  std::string callerTypesIn(const std::string& message) const {
    std::string noted = message;
    for (const auto& carried : _carried)
      noted += " [input " + std::to_string(carried.index) + " is " + DataTypeUtils::asString(carried.original) +
               " (carried as FLOAT32 for input role " + inputRoleName(carried.role) + ")]";
    return noted;
  }

  static bool isFp8Storage(DataType type) { return type == DataType::FLOAT8 || type == DataType::FLOAT8_E5M2; }

 private:
  struct Swap {
    int index;
    NDArray* original;
    NDArray* converted;
    // False when the slot shares the view or temporary of an input it aliases (an in-place output).
    bool owned;
  };

  // A non-DATA FP8 input of a STORAGE_COPY call, carried as FLOAT32, with the caller's own dtype (callerTypesIn).
  struct CarriedInput {
    int index;
    DataType original;
    InputRole role;
  };
  std::vector<CarriedInput> _carried;

  // A STORAGE_COPY call. A DATA input runs as a UINT8 view of its own bytes. A non-DATA input
  // (OpDescriptor::inputRole: ids, a target shape, begin/size, axes) is read by the op as numbers, which a byte view
  // would hand over as codes (an FP8 1.0 as 56 in e4m3, 60 in e5m2), so it runs as its exact FLOAT32 value (every FP8
  // code is one). The op's own integer reads and refusals then see what a non-legalized FP8 call shows them:
  // embedding_lookup refuses non-integer ids. Neither kind is written back.
  void viewStorage(OpDescriptor* descriptor, std::vector<NDArray*>& fpIn, std::vector<NDArray*>& fpOut) {
    const std::vector<bool>& bArgs = *_block->getBArguments();
    const int numInputs = static_cast<int>(fpIn.size());
    const int numIArgs = static_cast<int>(_block->getIArguments()->size());
    for (size_t i = 0; i < fpIn.size(); i++) {
      NDArray* original = fpIn[i];
      if (!isFp8Array(original)) continue;
      const InputRole role = descriptor->inputRole(static_cast<int>(i), numInputs, numIArgs, bArgs);
      const bool data = isDataRole(role);
      NDArray* carried = data ? storageBytes(original) : original->cast(DataType::FLOAT32);
      if (!data && role == InputRole::SHAPE && carried != nullptr) carried->syncToHost();
      _block->setInputArray(static_cast<int>(i), carried, false);
      _inputs.push_back({static_cast<int>(i), original, carried, true});
      if (!data) _carried.push_back({static_cast<int>(i), original->dataType(), role});
    }
    for (size_t i = 0; i < fpOut.size(); i++) {
      NDArray* original = fpOut[i];
      if (!isFp8Array(original)) continue;
      NDArray* bytes = convertedInput(original);
      const bool owned = bytes == nullptr;
      if (owned) bytes = storageBytes(original);
      _block->setOutputArray(static_cast<int>(i), bytes, false);
      _outputs.push_back({static_cast<int>(i), original, bytes, owned});
    }
  }

  void widen(OpDescriptor* descriptor, const std::vector<DataType>& inputTypes, std::vector<NDArray*>& fpIn,
             std::vector<NDArray*>& fpOut) {
    const DataType compute = computeType(inputTypes);
    const std::vector<bool>& bArgs = *_block->getBArguments();
    const bool hasValueInputs = descriptor->hasValueInputs();
    for (size_t i = 0; i < fpIn.size(); i++) {
      NDArray* original = fpIn[i];
      if (!isFp8Array(original)) continue;
      // A VALUE input converts to output 0's legalized type later (ValueInputDtypeGuard), except input 0 of an in-place
      // call: getZ hands the body that input as its output, so it must be the wide copy that narrow() rounds back into
      // the caller's buffer.
      const bool inplaceTarget = _inplace && i == 0;
      if (!inplaceTarget && hasValueInputs && descriptor->isValueInput(static_cast<int>(i), bArgs)) continue;
      NDArray* wide = original->cast(compute);
      _block->setInputArray(static_cast<int>(i), wide, false);
      _inputs.push_back({static_cast<int>(i), original, wide, true});
    }
    const bool fullyWriting = descriptor->hasAnyTrait(static_cast<uint64_t>(OP_TRAIT_FULLY_WRITING));
    for (size_t i = 0; i < fpOut.size(); i++) {
      NDArray* original = fpOut[i];
      if (!isFp8Array(original) && !isFp8CallFloatingOutput(original, compute, inputTypes)) continue;
      NDArray* wide = convertedInput(original);
      // An in-place call's output 0 is input 0's elements under the caller's own handle: it is input 0's wide copy.
      if (wide == nullptr && i == 0 && _inplace) wide = convertedInputAt(0);
      const bool owned = wide == nullptr;
      if (owned) {
        if (fullyWriting) {
          std::vector<LongType> shape;
          shape.reserve(original->rankOf());
          for (int d = 0; d < original->rankOf(); d++) shape.push_back(original->sizeAt(d));
          wide = new NDArray(original->ordering(), shape, compute, _block->launchContext());
        } else {
          // An op that does not overwrite every output element keeps the rest: the temporary starts as the output.
          wide = original->cast(compute);
        }
      }
      _block->setOutputArray(static_cast<int>(i), wide, false);
      _outputs.push_back({static_cast<int>(i), original, wide, owned});
    }
  }

  // FLOAT32 (DataTypeUtils::accumulatorType of either FP8 format, ADR-0166); widened by any non-FP8 floating VALUE
  // input join (_minValueCompute) so ValueInputDtypeGuard never double-stages an FP8 output, and ACCUMULATOR also
  // joins all non-FP8 floating inputs so a DOUBLE operand computes in DOUBLE.
  // The one compute-type rule (LegalizedOutputAdmission.h), which the FP8 input admission reads as well.
  DataType computeType(const std::vector<DataType>& inputTypes) const {
    return fp8LegalizedComputeType(_mode, _minValueCompute, inputTypes);
  }

  // A floating output narrower than the compute type that no non-FP8 input carries: the output rule's floating pick for
  // the FP8 call (pickOutputDataType gives a floating-only output HALF for an FP8 input, DataTypeAdmission.h), not an
  // operand's own type. The guard computes it in the compute type as well, so the body sees the one type it widened
  // the FP8 inputs to (lrn and prelu require their output in the input's type), and narrow() rounds it once.
  static bool isFp8CallFloatingOutput(NDArray* output, DataType compute, const std::vector<DataType>& inputTypes) {
    if (output == nullptr || output->isEmpty() || isFp8Array(output)) return false;
    const DataType type = output->dataType();
    return fp8LegalizedOutputType(type, compute, inputTypes) != type;
  }

  void narrow() {
    auto& fpOut = _block->fastpath_out();
    const bool storage = _mode == Fp8Legalization::STORAGE_COPY;
    for (auto& swap : _outputs) {
      NDArray* produced = fpOut[swap.index];
      if (produced == swap.converted) {
        // A byte view wrote the storage itself; a temporary rounds into it once.
        if (!storage) swap.converted->applyTransform(transform::Assign, swap.original);
        continue;
      }
      // A body that replaced the slot (OVERWRITE_RESULT) left its own array there: its bytes (a byte array) or its
      // values go into the real output, and nothing else references it once the original output is restored.
      if (!produced->isSameShape(swap.original))
        THROW_EXCEPTION("FP8 legalization: the op produced an output of another shape than its FP8 output");
      NDArray* target = storage && produced->dataType() == DataType::UINT8 ? swap.converted : swap.original;
      produced->applyTransform(transform::Assign, target);
      if (!isGuardArray(produced)) delete produced;
    }
    if (_inplace && !storage) {
      for (auto& swap : _inputs) {
        // Output 0 held this temporary and already rounded the result into the same elements once.
        if (swap.index != 0 || stagesOutputArray(swap.converted)) continue;
        swap.converted->applyTransform(transform::Assign, swap.original);
      }
    }
    // An input the op writes in place (gated_delta_rule's committed stateIn): the body updated the wide copy, so it
    // rounds into the caller's FP8 buffer once. Input 0 of an in-place call and a copy an output holds already did.
    if (!storage) {
      for (auto& swap : _inputs) {
        if (std::find(_written.begin(), _written.end(), swap.index) == _written.end()) continue;
        if ((_inplace && swap.index == 0) || stagesOutputArray(swap.converted)) continue;
        swap.converted->applyTransform(transform::Assign, swap.original);
      }
    }
  }

  void restore() {
    for (auto& swap : _inputs) _block->setInputArray(swap.index, swap.original, false);
    for (auto& swap : _outputs) _block->setOutputArray(swap.index, swap.original, false);
    for (auto& swap : _inputs)
      if (swap.owned) delete swap.converted;
    for (auto& swap : _outputs)
      if (swap.owned) delete swap.converted;
    _inputs.clear();
    _outputs.clear();
    _carried.clear();
  }

  void report(DeclarableOp* op, Context* block) const {
    if (!DSP_DIAG_ENABLED(VERIFY)) return;
    auto* name = op->getOpName();
    const char* opName = name != nullptr && !name->empty() ? name->c_str() : "<unknown>";
    if (!firstFp8Legalization(opName, _mode)) return;
    DSP_DIAG(VERIFY, "FP8_LEGALIZATION op=%s mode=%s node=%d: %s", opName, OpDescriptor::fp8LegalizationName(_mode),
             block->nodeId(),
             _mode == Fp8Legalization::STORAGE_COPY
                 ? "FP8 operands run as UINT8 views of their own bytes"
                 : "FP8 operands compute in a wide type and FP8 outputs round once");
  }

  // The view or temporary that replaced an input, when `array` is that input (an output aliasing it,
  // including a distinct NDArray* handle over the same elements such as ARRAY_COPY_OFFSET_INPUT_0).
  NDArray* convertedInput(NDArray* array) const {
    for (const auto& swap : _inputs)
      if (sameElements(array, swap.original)) return swap.converted;
    return nullptr;
  }

  // The view or temporary that replaced input `index`, if the guard replaced it.
  NDArray* convertedInputAt(int index) const {
    for (const auto& swap : _inputs)
      if (swap.index == index) return swap.converted;
    return nullptr;
  }

  bool stagesOutputArray(NDArray* array) const {
    for (const auto& swap : _outputs)
      if (swap.converted == array) return true;
    return false;
  }

  // Whether `output` is `input`'s own elements: the same array, or another handle over the same host or device
  // allocation with the same offset, dtype, shape and strides (Java builds one native handle per argument, so an
  // in-place call's output 0 is a second handle over input 0).
  static bool sameElements(NDArray* output, NDArray* input) {
    if (output == input) return output != nullptr;
    if (output == nullptr || input == nullptr || output->dataType() != input->dataType() ||
        output->offset() != input->offset() || !shape::haveSameShapeAndStrides(output->shapeInfo(), input->shapeInfo()))
      return false;
    DataBuffer* outputBuffer = output->dataBuffer();
    DataBuffer* inputBuffer = input->dataBuffer();
    if (outputBuffer == nullptr || inputBuffer == nullptr) return false;
    if (outputBuffer == inputBuffer) return true;
    return (outputBuffer->primary() != nullptr && outputBuffer->primary() == inputBuffer->primary()) ||
           (outputBuffer->special() != nullptr && outputBuffer->special() == inputBuffer->special());
  }

  bool isGuardArray(NDArray* array) const {
    for (const auto& swap : _inputs)
      if (swap.converted == array) return true;
    for (const auto& swap : _outputs)
      if (swap.converted == array) return true;
    return false;
  }

  // A one-byte UINT8 view of the array's own storage: same buffer, offset, shape and strides. It does not own the
  // buffer (NDArray's default), so deleting it never frees the storage.
  static NDArray* storageBytes(NDArray* array) {
    return new NDArray(array->dataBuffer(),
                       ConstantShapeHelper::getInstance().castToDataType(array->shapeInfo(), DataType::UINT8),
                       array->getContext(), array->offset());
  }

  static std::vector<DataType> typesOf(const std::vector<NDArray*>& arrays) {
    std::vector<DataType> types;
    types.reserve(arrays.size());
    for (NDArray* array : arrays) types.push_back(array != nullptr ? array->dataType() : DataType::UNKNOWN);
    return types;
  }

  static bool isFp8Array(NDArray* array) {
    return array != nullptr && !array->isEmpty() && isFp8Storage(array->dataType());
  }

  static bool holdsFp8(const std::vector<NDArray*>& arrays) {
    for (NDArray* array : arrays)
      if (array != nullptr && isFp8Storage(array->dataType())) return true;
    return false;
  }

  Context* _block;
  DataType _minValueCompute = DataType::UNKNOWN;
  Fp8Legalization _mode = Fp8Legalization::NONE;
  std::vector<Swap> _inputs;
  std::vector<Swap> _outputs;
  bool _inplace = false;
  std::vector<int> _written;
};

// Automatic widen-only VALUE input conversion and narrower-floating output staging for every op declaring
// OpDescriptor::setValueInputs/setValueInputFn (or OP_TRAIT_ACTIVATION):
//  - Converts each declared VALUE input in block->fastpath_in() to `computeType` (which OpDescriptor::
//    valueInputComputeType already resolves widen-only so no floating VALUE input is narrowed).
//  - When `computeType` is floating, stages any floating output in block->fastpath_out() whose dtype is strictly
//    narrower than `computeType` (resultType(outType, computeType) == computeType && outType != computeType) into a
//    `computeType` temporary, skipping any output already owned by Fp8LegalizationGuard (zero nested staging,
//    single-rounding invariant). finish(ok) rounds each staged output into its real array once via Assign on OK status.
//  - After an OK status, rounds every converted input the op wrote back into its caller array once: input 0 of an
//    in-place call and each input the call's write contract names (opWrittenInputs, asked before any swap). A written
//    input whose converted copy also serves as a staged output was already rounded by the output store.
//  - Restores every original input/output pointer on scope exit so reused Contexts (DSP replay, pooled plans) see
//    exactly what they held before.
// Restricted to Context's fastpath storage (block->fastpath_in() / fastpath_out()); legacy VariableSpace-only calls
// are left untouched.
class ValueInputDtypeGuard {
 public:
  ValueInputDtypeGuard(DeclarableOp* op, Context* block, OpDescriptor* descriptor, DataType computeType,
                       const Fp8LegalizationGuard* fp8Guard = nullptr)
      : _block(block) {
    if (descriptor == nullptr || computeType == DataType::UNKNOWN) return;
    auto& fpIn = block->fastpath_in();
    auto& fpOut = block->fastpath_out();
    const std::vector<bool>& bArgs = *block->getBArguments();
    const int numInputs = static_cast<int>(fpIn.size());
    const bool inplaceCall = fpOut.empty() && block->isInplace();
    bool writtenComputed = false;
    for (int i = 0; i < numInputs; i++) {
      if (!descriptor->isValueInput(i, bArgs)) continue;
      if (inplaceCall && i == 0 && fp8Guard != nullptr && fp8Guard->stagesInplaceInput0()) continue;
      NDArray* original = fpIn[i];
      if (original == nullptr || original->isEmpty() || original->dataType() == computeType) continue;
      if (!writtenComputed) {
        // Asked on the arrays as wired, before any VALUE input below is replaced by its converted copy.
        _written = opWrittenInputs(op, block, fpIn);
        writtenComputed = true;
      }
      NDArray* converted = original->cast(computeType);
      block->setInputArray(i, converted, false);
      _inputs.push_back({i, original, converted, true});
    }
    _inplace = inplaceCall && !fpIn.empty() &&
               (fp8Guard == nullptr || !fp8Guard->stagesInplaceInput0()) &&
               hasSwappedInput(0);
    if (!DataTypeUtils::isR(computeType)) return;
    const bool fullyWriting = descriptor->hasAnyTrait(static_cast<uint64_t>(OP_TRAIT_FULLY_WRITING));
    for (size_t o = 0; o < fpOut.size(); o++) {
      if (fp8Guard != nullptr && fp8Guard->stagesOutput(static_cast<int>(o))) continue;
      NDArray* original = fpOut[o];
      if (original == nullptr || original->isEmpty()) continue;
      const DataType outType = original->dataType();
      if (!DataTypeUtils::isR(outType) || outType == computeType) continue;
      // Widen-only staging: only stage floating outputs strictly narrower than computeType.
      // Outputs wider than computeType (e.g. OP_TRAIT_STAGED_FLOAT_OUTPUT HALF -> FLOAT32) stay untouched.
      if (DataTypeUtils::resultType(outType, computeType) != computeType) continue;
      NDArray* staged = convertedInput(original);
      const bool owned = staged == nullptr;
      if (owned) {
        if (fullyWriting) {
          std::vector<LongType> shape;
          shape.reserve(original->rankOf());
          for (int d = 0; d < original->rankOf(); d++) shape.push_back(original->sizeAt(d));
          staged = new NDArray(original->ordering(), shape, computeType, block->launchContext());
        } else {
          staged = original->cast(computeType);
        }
      }
      block->setOutputArray(static_cast<int>(o), staged, false);
      _outputs.push_back({static_cast<int>(o), original, staged, owned});
    }
  }

  void finish(bool ok) {
    if (ok) commit();
    restore();
  }

  ~ValueInputDtypeGuard() { restore(); }

  ValueInputDtypeGuard(const ValueInputDtypeGuard&) = delete;
  ValueInputDtypeGuard& operator=(const ValueInputDtypeGuard&) = delete;

 private:
  struct Swap {
    int index;
    NDArray* original;
    NDArray* converted;
    bool owned;
  };

  bool hasSwappedInput(int index) const {
    for (const auto& swap : _inputs)
      if (swap.index == index) return true;
    return false;
  }

  NDArray* convertedInput(NDArray* array) const {
    for (const auto& swap : _inputs)
      if (swap.original == array) return swap.converted;
    return nullptr;
  }

  bool isGuardArray(NDArray* array) const {
    for (const auto& swap : _inputs)
      if (swap.converted == array) return true;
    for (const auto& swap : _outputs)
      if (swap.converted == array) return true;
    return false;
  }

  bool stagesOutputArray(NDArray* array) const {
    for (const auto& swap : _outputs)
      if (swap.converted == array) return true;
    return false;
  }

  bool writesInput(int index) const {
    return (_inplace && index == 0) || std::find(_written.begin(), _written.end(), index) != _written.end();
  }

  void commit() {
    auto& fpOut = _block->fastpath_out();
    for (auto& swap : _outputs) {
      NDArray* produced = fpOut[swap.index];
      if (produced == swap.converted) {
        swap.converted->applyTransform(transform::Assign, swap.original);
        continue;
      }
      if (!produced->isSameShape(swap.original))
        THROW_EXCEPTION("ValueInputDtypeGuard: the op produced an output of another shape than its staged output");
      produced->applyTransform(transform::Assign, swap.original);
      if (!isGuardArray(produced)) delete produced;
    }
    // Each written input the op updated in its converted copy rounds into the caller's array once; one an output
    // staged through the same copy was already rounded by the loop above.
    for (auto& swap : _inputs) {
      if (!writesInput(swap.index) || stagesOutputArray(swap.converted)) continue;
      swap.converted->applyTransform(transform::Assign, swap.original);
    }
  }

  void restore() {
    for (auto& swap : _inputs) _block->setInputArray(swap.index, swap.original, false);
    for (auto& swap : _outputs) _block->setOutputArray(swap.index, swap.original, false);
    for (auto& swap : _inputs)
      if (swap.owned) delete swap.converted;
    for (auto& swap : _outputs)
      if (swap.owned) delete swap.converted;
    _inputs.clear();
    _outputs.clear();
  }

  Context* _block;
  std::vector<Swap> _inputs;
  std::vector<Swap> _outputs;
  bool _inplace = false;
  std::vector<int> _written;
};
}  // namespace

sd::Status sd::ops::DeclarableOp::execute(Context *block) {
  auto* _opNamePtr = this->getOpName();
  const char* _safeOpName = (_opNamePtr && !_opNamePtr->empty()) ? _opNamePtr->c_str() : "<unknown>";
  sd_debug("Executing op: [%s]\n", _safeOpName);

  // A device kernel on this device that refused an out-of-range request (execution/KernelStatusRecord.h) fails
  // the next op, naming the refusing producer, before this op consumes what it did not write. Non-blocking: an
  // event query, and only while a publication of the record is outstanding.
  sd::surfaceKernelStatus(block->launchContext());

  std::chrono::time_point<std::chrono::system_clock> timeEnter, timeStart, timeEnd;
  sd::LongType prepTime, outerTime;

  // Op Timing Tracker setup — only construct OpTimingRecord when timing is enabled.
  // In frozen DSP steady-state, timing is off and we skip the ~200 bytes of memset
  // per op (1761 ops/token × 200 bytes = ~350KB wasted memset per token).
  auto& timingTracker = graph::OpTimingTracker::getInstance();
  const bool doTiming = timingTracker.isEnabled();
  const bool doDetailedTiming = doTiming && timingTracker.isDetailedMode();
  // Use aligned storage to avoid default-constructor overhead when !doTiming.
  // OpTimingRecord has a non-trivial ctor (memset + loop) that costs ~200 bytes zero-init.
  // The 'timingRecord' reference is only valid when doTiming is true — all direct
  // accesses are already inside if(doTiming) blocks, and OpPhaseTimer receives nullptr
  // when !doDetailedTiming, so no UB occurs.
  alignas(graph::OpTimingRecord) char timingRecordStorage_[sizeof(graph::OpTimingRecord)];
  graph::OpTimingRecord& timingRecord = *reinterpret_cast<graph::OpTimingRecord*>(timingRecordStorage_);
  std::chrono::high_resolution_clock::time_point timingStart;

  if (doTiming) {
    new (&timingRecord) graph::OpTimingRecord();
    timingRecord.hash = this->getOpHash();
    const std::string* opNamePtr = this->getOpName();
    // Every LegacyXxxOp wrapper names its descriptor "LegacyOp", so the descriptor files every legacy transform,
    // scalar, pairwise, broadcast, reduce, stats, index-reduce and random op under one row (and, for a wrapper that
    // is not plan-owned, one hash). A legacy op's identity is its (family, opNum): file its row under that.
    {
      const std::string* legacyLabel = nullptr;
      sd::LongType legacyHash = 0;
      if (sd::coverage::legacyOpTimingIdentity(this, block->opNum(), legacyLabel, legacyHash)) {
        opNamePtr = legacyLabel;
        timingRecord.hash = legacyHash;
      }
    }
    if (opNamePtr != nullptr) {
      size_t copyLen = std::min(opNamePtr->length(), graph::OP_NAME_MAX_LEN - 1);
      std::memcpy(timingRecord.name, opNamePtr->c_str(), copyLen);
      timingRecord.name[copyLen] = '\0';
    }
    timingRecord.threadId = std::this_thread::get_id();
    timingRecord.timestampNanos = timingTracker.getTraceTimestamp();
    timingStart = std::chrono::high_resolution_clock::now();

    // Enter indirect helper tracking - track when nested ops use helpers. A top-level op starts
    // clean: helpers that ran while timing was off marked the tracker at depth 0, and that mark
    // must not be attributed to this op.
    auto& indirectHelpers = graph::getIndirectHelperTracker();
    if (indirectHelpers.depth == 0) indirectHelpers.anyHelperUsed = false;
    indirectHelpers.enter();
  }

  // The timing scope opened above closes on every exit of this call: the record at the end, the EMPTY_SKIP return,
  // and a THROW from validation, a platform helper or the op body (a refused binding, a shape error). Closing leaves
  // the indirect-helper depth it entered and files the call's row with usedHelper as it stood. When only the end of
  // the function closed it, a call that threw or returned early filed no row, so a refused call could not be told
  // from one that never ran. It also left the thread's depth above zero, so no later top-level op cleared a stale
  // helper mark at entry.
  struct TimingScope {
    graph::OpTimingTracker& tracker;
    graph::OpTimingRecord& record;
    const std::chrono::high_resolution_clock::time_point& start;
    bool open;
    void close() {
      if (!open) return;
      open = false;
      record.phaseNanos[static_cast<int>(graph::OpPhase::TOTAL)] =
          std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now() - start)
              .count();
      // Exit indirect helper tracking: an op that used no helper itself, but ran a nested op that did, used one.
      const bool indirectHelperUsed = graph::getIndirectHelperTracker().exit();
      if (!record.usedHelper && indirectHelperUsed) record.usedHelper = true;
      tracker.record(record);
    }
    ~TimingScope() { close(); }
  } timingScope{timingTracker, timingRecord, timingStart, doTiming};

  sd::LongType memoryBefore =
      block->workspace() == nullptr ? 0L : block->workspace()->getSpilledSize() + block->workspace()->getUsedSize();
  if (sd::env_isProfiling()) timeEnter = std::chrono::system_clock::now();

  // Phase: VALIDATION
  // shapeFunctionOverride requires caller-owned input admission and outputs.
  // DSP validates each bound dtype tuple before shape propagation or a shape
  // cache miss, including fused slots, so replay does not repeat validation.
  int numOutputs;
  bool prepSucceeded = false;
  OpCoveragePrepGuard prepGuard(this, block, &prepSucceeded);
  if (block->shapeFunctionOverride()) {
    numOutputs = static_cast<int>(block->fastpath_out().size());
  } else {
    {
      graph::OpPhaseTimer validationTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::VALIDATION);
      // basic validation: ensure inputs are set
      REQUIRE_OK(this->validateNonEmptyInput(*block));
      // ensure number of IArgs, TArgs match our expectations
      REQUIRE_OK(this->validateArguments(*block));
      // validating data types for inputs and (optionally) outputs
      REQUIRE_OK(this->validateDataTypes(*block));
    }

    // Phase: MEMORY_ALLOC - allocate output NDArrays
    {
      graph::OpPhaseTimer allocTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::MEMORY_ALLOC);
      numOutputs = this->prepareOutputs(*block);
    }
  }
  // Reached only when the above fell through normally (no REQUIRE_OK early
  // return, no throw): disarm the guard so it never double-records against
  // the main try/catch's own instrumentation further down.
  prepSucceeded = true;

  if (sd::env_isProfiling()) {
    timeStart = std::chrono::system_clock::now();
    prepTime = std::chrono::duration_cast<std::chrono::nanoseconds>(timeStart - timeEnter).count();
  }

  // Empty input short-circuit: if any input is empty and this op uses EMPTY_SKIP
  // (the default for all ops), skip kernel execution -- but ONLY when every
  // output is ALSO empty, i.e. there is genuinely nothing to write.
  // TF semantics: op(x, empty) -> empty covers ops whose output shape itself
  // comes out empty (shape inference already produced that empty output;
  // executing the kernel would crash on a NULL/zero-length DataBuffer). It does
  // NOT cover ops like size/rank/shape_of/size_at, or full reductions, whose
  // output is a non-empty scalar (or shape vector) even when the input is
  // empty. Skipping those left the output holding whatever a *reused* buffer
  // (e.g. a DSP plan slot) last contained -- a fresh allocation is zero-filled,
  // which hid the bug outside slot reuse. So: skip only when every output is
  // also empty; otherwise run the kernel and let it define its own
  // empty-input contract (as size/rank/shape_of/size_at and the Legacy
  // reduce ops already do).
  if (this->emptyHandling() == samediff::EmptyHandling::EMPTY_SKIP) {
    int firstEmptyInput = -1;
    for (int i = 0; i < block->width(); i++) {
      auto input = block->array(i);
      if (input != nullptr && input->isEmpty()) {
        firstEmptyInput = i;
        break;
      }
    }
    if (firstEmptyInput >= 0) {
      bool allOutputsEmpty = true;
      auto vs = block->isFastPath() ? nullptr : block->getVariableSpace();
      for (int e = 0; e < numOutputs; e++) {
        NDArray* outArr = nullptr;
        if (block->isFastPath()) {
          if (static_cast<size_t>(e) >= block->fastpath_out().size()) break;
          outArr = block->fastpath_out()[e];
        } else {
          if (vs == nullptr || !vs->hasVariable(block->nodeId(), e)) break;
          outArr = vs->getVariable(block->nodeId(), e)->getNDArray();
        }
        if (outArr != nullptr && !outArr->isEmpty()) {
          allOutputsEmpty = false;
          break;
        }
      }
      if (allOutputsEmpty) {
        if (sd::env_isDebugAndVerbose()) {
          sd_debug("node_%i (%s): EMPTY_SKIP short-circuit on empty input %i (all outputs empty)\n",
                   block->nodeId(), _safeOpName, firstEmptyInput);
        }
        timingScope.close();
        return sd::Status::OK;
      }
    }
  }

  sd::Status status;
  bool hasHelper = false;
  // DataBuffer::syncToPrimary counts the host reads whose D2H it skipped under capture or replay.
  const bool staleHostReadDiag = DSP_DIAG_ENABLED(GRAPH_REPLAY);
  const long long staleHostReadsBefore = staleHostReadDiag ? tl_staleHostReadSkips : 0;

#if defined(SD_GCC_FUNCTRACE)
  // Log operation start before execution
  // Note: Java stack trace would be captured via Context if available
  std::string javaStackTrace = "";  // Context has no Java stack trace field; left empty
  OpExecutionLogger::getInstance().logOpStart(this->getOpName()->c_str(), block, javaStackTrace);
  // Set current op name for lifecycle trackers to capture
  OpExecutionLogger::setCurrentOpName(*this->getOpName());
#endif

  // Precompute the ADR-0166 floating join of any non-FP8 VALUE inputs so Fp8LegalizationGuard widens directly to the
  // final compute type (single-rounding invariant: Fp8LegalizationGuard owns FP8/FP8-legalized outputs,
  // ValueInputDtypeGuard owns non-FP8 outputs narrower than valueInputComputeType; zero nested staging).
  OpDescriptor* valueInputDescriptor = this->getOpDescriptor();
  DataType minFp8ValueCompute = DataType::UNKNOWN;
  if (valueInputDescriptor != nullptr && valueInputDescriptor->hasValueInputs() && !block->fastpath_in().empty() &&
      Fp8LegalizationGuard::anyFp8(block->fastpath_in(), block->fastpath_out())) {
    const auto& fpIn = block->fastpath_in();
    minFp8ValueCompute = fp8ValueInputJoin(
        *valueInputDescriptor, fpIn.size(),
        [&](size_t i) {
          return (fpIn[i] != nullptr && !fpIn[i]->isEmpty()) ? fpIn[i]->dataType() : DataType::UNKNOWN;
        },
        *block->getBArguments());
  }

  // FP8 operands of an op that declares an FP8 legalization run as byte views or wide copies, and FP8 outputs as byte
  // views or wide temporaries, before anything below reads a dtype: the VALUE-input compute type resolved next is then
  // the legalized output's, never FP8.
  Fp8LegalizationGuard fp8Guard(this, block, minFp8ValueCompute);

  // Resolve the compute dtype once, outside the guard: getZ() touches protected DeclarableOp
  // state a free helper class cannot reach. Skipped entirely for the common
  // op that never calls setValueInputs/setValueInputFn (hasValueInputs()
  // false) and for the legacy VariableSpace-only path (fastpath_in() empty),
  // where ValueInputDtypeGuard would find nothing it can safely touch anyway.
  // The fastpath_out()-empty/non-inplace case mirrors getZ()'s own guard
  // against an unresolved output so this never throws somewhere new.
  DataType valueInputComputeType = DataType::UNKNOWN;
  if (valueInputDescriptor != nullptr && valueInputDescriptor->hasValueInputs() &&
      !block->fastpath_in().empty() && (!block->fastpath_out().empty() || block->isInplace())) {
    NDArray* valueInputOut0 = this->getZ(*block, 0);
    if (valueInputOut0 != nullptr) {
      const DataType outType = valueInputOut0->dataType();
      const auto& fpIn = block->fastpath_in();
      bool allFloatInputsMatchOut =
          (outType != DataType::FLOAT8 && outType != DataType::FLOAT8_E5M2);
      if (allFloatInputsMatchOut) {
        for (NDArray* input : fpIn) {
          if (input == nullptr || input->isEmpty()) continue;
          const DataType t = input->dataType();
          if (DataTypeUtils::isR(t) && t != outType) {
            allFloatInputsMatchOut = false;
            break;
          }
        }
      }
      if (allFloatInputsMatchOut) {
        // Every floating input already has outType (non-FP8), so OpDescriptor::valueInputComputeType
        // mathematically returns outType without allocating a temporary dtype vector.
        valueInputComputeType = outType;
      } else {
        // Widen-only ADR-0166 join of output 0 and floating VALUE inputs (OpDescriptor::valueInputComputeType).
        std::vector<DataType> valueInputTypes;
        valueInputTypes.reserve(fpIn.size());
        for (NDArray* input : fpIn)
          valueInputTypes.push_back((input != nullptr && !input->isEmpty()) ? input->dataType() : DataType::UNKNOWN);
        valueInputComputeType = valueInputDescriptor->valueInputComputeType(outType, valueInputTypes,
                                                                            *block->getBArguments());
      }
    }
  }

  // Wrap execution in try-catch to dump stack traces on exceptions
  {
    ValueInputDtypeGuard dtypeGuard(this, block, valueInputDescriptor, valueInputComputeType, &fp8Guard);
  try {
    // Side-loaded math override for an in-tree op: bypass compiled-in vendor helpers and
    // CUSTOM_OP_IMPL so eager mode matches the overridden KernelSpec lowered by DSP.
    // Fast O(1) atomic check costs nothing when no overrides are active.
    if (sd::kernelspec::hasAnySideLoadedOverride() &&
        sd::kernelspec::hasSideLoadedOverride(this->getOpHash())) {
      status = sd::kernelspec::executeSideLoadedOpEager(this->getOpHash(), *block);
      hasHelper = true;
    }

    if (!hasHelper && block->helpersAllowed() && sd::env_helpersAllowed()) {
      // Use the new multi-backend kernel selection infrastructure
      // This will auto-tune and select the best available backend helper
      {
        graph::OpPhaseTimer helperCheckTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_CHECK);
        graph::OpPhaseTimer helperExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_EXEC);

        int ranEngine = -1;
        auto dispatchResult = platforms::KernelDispatchHelper::dispatchWithAutoTune(this, *block, &ranEngine);
        if (dispatchResult.first) {
          // A helper was used successfully
          status = dispatchResult.second;
          hasHelper = true;
          if (doTiming) {
            timingRecord.usedHelper = true;
            timingRecord.helperEngine = ranEngine;
          }
          // Mark helper used for indirect tracking - parent ops will see this
          graph::getIndirectHelperTracker().markHelperUsed();
        }
      }
    }

    if (!hasHelper) {
      // Phase: NATIVE_EXEC
      graph::OpPhaseTimer nativeExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::NATIVE_EXEC);
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
      // A Vulkan/TPU artifact owns descriptor execution, never the
      // source-authored CPU/CUDA validateAndExecute body.
      status = executeOnDescriptorArtifact(this, *block);
      if (status != sd::Status::OK) {
        auto appendFp8Note = [&](sd::ErrorReference* err) {
          if (err == nullptr || err->errorMessage() == nullptr) return;
          const std::string original(err->errorMessage());
          const std::string noted = fp8Guard.callerTypesIn(original);
          if (noted != original) err->setErrorMessage(noted);
        };
        sd::ErrorReference* ctxErr = block->launchContext() != nullptr ? block->launchContext()->errorReference() : nullptr;
        appendFp8Note(ctxErr);
        if (LaunchContext::isInitialized()) {
          sd::ErrorReference* defErr = LaunchContext::defaultContext()->errorReference();
          if (defErr != ctxErr) appendFp8Note(defErr);
        }
      }
#else
      status = this->validateAndExecute(*block);
#endif
    }

    // ADR-0151 section 3: native op-coverage execution ledger. Reached only on
    // a non-throwing return (OK or non-OK status alike count as "executed";
    // only a thrown exception counts as "failed" -- see the catch blocks below).
    if (sd::coverage::ledgerEnabled()) {
      sd::coverage::recordOpExecution(this, opCoverageProbeDtype(this, block, numOutputs),
                                      opCoverageOutputArrayDtype(block, 0), false, "");
    }

#if defined(SD_GCC_FUNCTRACE)
    // Log successful execution
    if (status == sd::Status::OK) {
      OpExecutionLogger::getInstance().logOpSuccess(this->getOpName()->c_str(), block);
    } else {
      OpExecutionLogger::getInstance().logOpFailure(this->getOpName()->c_str(), block, "Operation returned non-OK status");
    }
    // Clear current op name after operation completes
    OpExecutionLogger::clearCurrentOpName();
#endif

  } catch (const std::exception& e) {
    // The refusal in the caller's types: a non-DATA input the FP8 guard carried as FLOAT32 is named by the dtype the
    // caller passed (Fp8LegalizationGuard::callerTypesIn; unchanged for every call that carried none).
    const std::string what = fp8Guard.callerTypesIn(e.what());
#if defined(SD_GCC_FUNCTRACE)
    // Log operation failure
    OpExecutionLogger::getInstance().logOpFailure(this->getOpName()->c_str(), block, what.c_str());
    // Clear current op name on failure
    OpExecutionLogger::clearCurrentOpName();
#endif

    // Dump stack traces for all arrays and shape buffers in the context
    std::string stackTraceDump = dumpContextStackTraces(block, this->getOpName()->c_str());

    // Create enhanced error message with stack traces
    std::string enhancedError;
    enhancedError += "Exception during op execution: ";
    enhancedError += what;
    enhancedError += stackTraceDump;

    if (sd::coverage::ledgerEnabled()) {
      sd::coverage::recordOpExecution(this, opCoverageProbeDtype(this, block, numOutputs),
                                      opCoverageOutputArrayDtype(block, 0), true, what.c_str());
    }

    // Re-throw with enhanced message
    THROW_EXCEPTION(enhancedError.c_str());
  } catch (...) {
#if defined(SD_GCC_FUNCTRACE)
    // Log operation failure
    OpExecutionLogger::getInstance().logOpFailure(this->getOpName()->c_str(), block, "Unknown exception");
    // Clear current op name on failure
    OpExecutionLogger::clearCurrentOpName();
#endif

    // Catch any other exceptions
    std::string stackTraceDump = dumpContextStackTraces(block, this->getOpName()->c_str());

    std::string enhancedError;
    enhancedError += "Unknown exception during op execution";
    enhancedError += stackTraceDump;

    if (sd::coverage::ledgerEnabled()) {
      sd::coverage::recordOpExecution(this, opCoverageProbeDtype(this, block, numOutputs),
                                      opCoverageOutputArrayDtype(block, 0), true,
                                      "Unknown exception during op execution");
    }

    THROW_EXCEPTION(enhancedError.c_str());
  }
    dtypeGuard.finish(status == sd::Status::OK);
  }  // end ValueInputDtypeGuard scope: originals are restored before anything below re-reads inputs
  fp8Guard.finish(status == sd::Status::OK);
  // The op read device data on the host and got the stale host copy. Under capture that value is
  // baked into every replay. Reads of static shape data are harmless, so this only reports.
  if (staleHostReadDiag) {
    const long long staleHostReads = tl_staleHostReadSkips - staleHostReadsBefore;
    if (staleHostReads > 0 && firstStaleHostRead(_safeOpName, block->nodeId())) {
      DSP_DIAG(GRAPH_REPLAY,
               "STALE_HOST_READ op=%s node=%d reads=%lld replay=%d: host read skipped its D2H under "
               "graph capture or DSP replay, so any data-dependent value it produced is stale",
               _safeOpName, block->nodeId(), staleHostReads, tl_dspReplayActive ? 1 : 0);
    }
  }
  // optionally saving execution time
  if (sd::env_isProfiling()) {
    timeEnd = std::chrono::system_clock::now();
    outerTime = std::chrono::duration_cast<std::chrono::nanoseconds>(timeEnd - timeStart).count();
    block->setInnerTime(outerTime);
    auto* _profOpName = this->getOpName();
    const char* _profSafeName = (_profOpName && !_profOpName->empty()) ? _profOpName->c_str() : "<unknown>";
    sd_debug("%s [%s] prepTime %lld time %lld \n", hasHelper ? "helper" : "ordinary", _profSafeName,
             static_cast<sd::LongType>(prepTime), static_cast<sd::LongType>(outerTime));
  }

  if (sd::env_isProfiling() && block->getVariableSpace() != nullptr) {
  }

  // now we print out all outputs for this node
  if (sd::env_isDebugAndVerbose()) {
    auto* _dbgOpName = this->getOpName();
    const char* _dbgSafeName = (_dbgOpName && !_dbgOpName->empty()) ? _dbgOpName->c_str() : "<unknown>";

    if(block == nullptr) {
      THROW_EXCEPTION("Block is null!");
    }
    sd_debug("Op with name %s and num inputs %i \n", _dbgSafeName, block->width());
    // One drain per op orders every preview that reads device data after this op's stream.
    int devicePreviewState = -1;  // -1 not drained yet, 1 drained, 0 device data must not be read
    auto devicePreviewReadable = [&devicePreviewState]() {
      if (devicePreviewState < 0) devicePreviewState = drainDspStreamsForDebugPreview() ? 1 : 0;
      return devicePreviewState == 1;
    };
    auto vs = block->getVariableSpace();
    int numInputs = block->width();
    for (int e = 0; e < numInputs; e++) {
      auto array = block->isFastPath() ?  block->fastpath_in()[e]
                                       : vs->getVariable(block->nodeId(), e)->getNDArray();
      sd_debug("Checking input %d  block fast path %d op name %s\n", e, block->isFastPath(), _dbgSafeName);
      if (array == nullptr) {
        std::string msg = "DeclarableOp::execute: input array at index " + std::to_string(e) +
                          " is nullptr for op " + std::string(_dbgSafeName);
        THROW_EXCEPTION(msg.c_str());
      }

      // Validate buffer before reading values — corrupt/freed buffers crash in strlen
      auto shapeInfo = array->shapeInfo();
      if (shapeInfo == nullptr) {
        sd_debug("node_%i:%i input  shape: CORRUPT (null shapeInfo); skipping\n", block->nodeId(), e);
        continue;
      }
      auto dataBuffer = array->dataBuffer();
      if (dataBuffer == nullptr || (dataBuffer->primary() == nullptr && dataBuffer->special() == nullptr)) {
        auto shape = ShapeUtils::shapeAsString(array);
        sd_debug("node_%i:%i input  shape: %s; dtype: ?; values: UNALLOCATED BUFFER\n", block->nodeId(), e, shape.c_str());
        continue;
      }
      // Guard against closed buffers — asString() calls syncToHost() which crashes on closed DataBuffers
      if (dataBuffer->isClosed()) {
        auto shape = ShapeUtils::shapeAsString(array);
        sd_debug("node_%i:%i input  shape: %s; dtype: %s; values: CLOSED BUFFER\n",
                  block->nodeId(), e, shape.c_str(), DataTypeUtils::asString(array->dataType()).c_str());
        continue;
      }

      auto shape = ShapeUtils::shapeAsString(array);
      auto type = DataTypeUtils::asString(array->dataType());

      // Crash-safe value preview. The guards above already reject null shapeInfo,
      // unallocated, and closed buffers; isValid() additionally rejects a freed/corrupted
      // DataBuffer via its magic-number before asString() triggers syncToHost()/cudaMemcpy.
      // The D2H path (syncToPrimary) itself validates the device pointer/device-id, so a
      // valid buffer reads safely. Bounded preview to limit cost.
      if (array->isEmpty()) {
        sd_debug("node_%i:%i input  shape: %s; dtype: %s; values: (empty)\n",
                  block->nodeId(), e, shape.c_str(), type.c_str());
      } else if (dataBuffer->isValid() && (array->isView() || array->offset() != 0 ||
                                             !shape::strideDescendingCAscendingF(array->shapeInfo()))) {
        // VIEW: e<T>()/asString() computes parent-relative offsets from the view's
        // shapeInfo (offset + strides), which OOB a view-length-sized synced host
        // buffer -> SIGSEGV (SEGV_MAPERR, ~100MB past base). isValid() checks the
        // buffer magic, not the offset range, so it cannot catch this. Skip the value
        // preview for views (show shape/dtype/length only); owned/contiguous arrays
        // below preview safely because e<T>(i) maps within [0,length).
        sd_debug("node_%i:%i input  shape: %s; dtype: %s; length: %lld; values: (view - host preview skipped)\n",
                  block->nodeId(), e, shape.c_str(), type.c_str(), (long long)array->lengthOf());
      } else if (dataBuffer->isValid()) {
        // Device-only buffers (view-producer outputs: expand_dims/broadcast/permute) have a null host
        // buffer, so asString() bails out with "nullptr". Allocate host + sync D2H so the values show.
        // Every preview whose host copy is not current reads device data (the forced sync below, or
        // asString()'s syncToHost), so it first needs devicePreviewReadable(): the DSP stream drain,
        // refused during capture (err 900) and replay (baked addresses). The whole dump is gated by
        // isDebugAndVerbose = debug runs.
        // Capture coherence flags BEFORE any sync mutates them — pa==true here is exactly the
        // condition under which a non-forced syncToHost would have skipped the D2H and the dump
        // would have shown the zero allocatePrimary host instead of the real device data.
        const int __saIn = (int)dataBuffer->isSpecialActual();
        const int __paIn = (int)dataBuffer->isPrimaryActual();
        if ((dataBuffer->primary() == nullptr || !__paIn) && !devicePreviewReadable()) {
          sd_debug("node_%i:%i input  shape: %s; dtype: %s; length: %lld; sa=%d pa=%d sp=%p; values: (device read skipped: DSP capture/replay or stream drain failure)\n",
                    block->nodeId(), e, shape.c_str(), type.c_str(), (long long)array->lengthOf(), __saIn, __paIn,
                    dataBuffer->special());
          continue;
        }
        if (dataBuffer->primary() == nullptr && dataBuffer->special() != nullptr) {
          dataBuffer->allocatePrimary();
          // forceSync=true bypasses syncToPrimary's isPrimaryActual early-return (~line 990) so the
          // device-only view's REAL device data reaches host; a non-forced sync would leave the
          // freshly-allocated host at zeros and the dump would falsely report a zero buffer.
          dataBuffer->syncToPrimary(sd::LaunchContext::defaultContext(), true);
        }
        auto* preview = array->asString(32);
        sd_debug("node_%i:%i input  shape: %s; dtype: %s; length: %lld; sa=%d pa=%d off=%lld sp=%p; first values: %s\n",
                  block->nodeId(), e, shape.c_str(), type.c_str(),
                  (long long)array->lengthOf(), __saIn, __paIn, (long long)array->offset(),
                  dataBuffer->special(),
                  preview ? preview->c_str() : "<null>");
        delete preview;
      } else {
        sd_debug("node_%i:%i input  shape: %s; dtype: %s; length: %lld; values: INVALID BUFFER\n",
                  block->nodeId(), e, shape.c_str(), type.c_str(), (long long)array->lengthOf());
      }
    }

    for (size_t e = 0; e < static_cast<size_t>(numOutputs); e++) {
      sd_debug("Declarable op execute: processing output %d\n", e);

      if (!block->isFastPath()) {
        if (!vs->hasVariable(block->nodeId(), e)) break;
      } else {
        if (block->fastpath_out().size() <= e) break;
      }

      auto array = block->isFastPath() ?  block->fastpath_out()[e]
                                       : vs->getVariable(block->nodeId(), e)->getNDArray();

      if(array == nullptr) {
        THROW_EXCEPTION("DeclarableOp::execute: output array is nullptr");
      }

      auto shapeInfo = array->shapeInfo();
      if (shapeInfo == nullptr) {
        sd_debug("node_%i:%i result shape: CORRUPT (null shapeInfo); skipping\n", block->nodeId(), (int)e);
        continue;
      }
      auto dataBuffer = array->dataBuffer();
      if (dataBuffer == nullptr || (dataBuffer->primary() == nullptr && dataBuffer->special() == nullptr)) {
        auto shape = ShapeUtils::shapeAsString(array);
        sd_debug("node_%i:%i result shape: %s; dtype: ?; values: UNALLOCATED BUFFER\n", block->nodeId(), (int)e, shape.c_str());
        continue;
      }
      if (dataBuffer->isClosed()) {
        auto shape = ShapeUtils::shapeAsString(array);
        sd_debug("node_%i:%i result shape: %s; dtype: %s; values: CLOSED BUFFER\n",
                  block->nodeId(), (int)e, shape.c_str(), DataTypeUtils::asString(array->dataType()).c_str());
        continue;
      }

      auto shape = ShapeUtils::shapeAsString(array);
      auto type = DataTypeUtils::asString(array->dataType());

      // Crash-safe value preview — see input-dump comment above. isValid() (magic + !closed)
      // gates the asString() read so a freed/corrupted buffer can't SIGSEGV the JVM.
      if (array->isEmpty()) {
        sd_debug("node_%i:%i result shape: %s; dtype: %s; values: (empty)\n",
                  block->nodeId(), (int)e, shape.c_str(), type.c_str());
      } else if (dataBuffer->isValid() && (array->isView() || array->offset() != 0 ||
                                             !shape::strideDescendingCAscendingF(array->shapeInfo()))) {
        // VIEW: e<T>()/asString() computes parent-relative offsets that OOB a
        // view-length-sized synced host buffer -> SIGSEGV (SEGV_MAPERR). isValid()
        // checks buffer magic, not offset range. Skip value preview for views.
        sd_debug("node_%i:%i result shape: %s; dtype: %s; length: %lld; values: (view - host preview skipped)\n",
                  block->nodeId(), (int)e, shape.c_str(), type.c_str(), (long long)array->lengthOf());
      } else if (dataBuffer->isValid()) {
        // Device-only buffers (view-producer outputs: expand_dims/broadcast/permute) have a null host
        // buffer, so asString() bails out with "nullptr". Allocate host + sync D2H so the values show.
        // Device reads need devicePreviewReadable() first — see the input-dump comment above.
        const int __saR = (int)dataBuffer->isSpecialActual();
        const int __paR = (int)dataBuffer->isPrimaryActual();
        if ((dataBuffer->primary() == nullptr || !__paR) && !devicePreviewReadable()) {
          sd_debug("node_%i:%i result shape: %s; dtype: %s; length: %lld; sa=%d pa=%d sp=%p; values: (device read skipped: DSP capture/replay or stream drain failure)\n",
                    block->nodeId(), (int)e, shape.c_str(), type.c_str(), (long long)array->lengthOf(), __saR, __paR,
                    dataBuffer->special());
          continue;
        }
        if (dataBuffer->primary() == nullptr && dataBuffer->special() != nullptr) {
          dataBuffer->allocatePrimary();
          // forceSync=true: see input-dump comment — bypass the isPrimaryActual skip so the dump
          // reflects real DEVICE data, not the zero allocatePrimary host.
          dataBuffer->syncToPrimary(sd::LaunchContext::defaultContext(), true);
        }
        auto* preview = array->asString(32);
        sd_debug("node_%i:%i result shape: %s; dtype: %s; length: %lld; sa=%d pa=%d off=%lld sp=%p; first values: %s\n",
                  block->nodeId(), (int)e, shape.c_str(), type.c_str(),
                  (long long)array->lengthOf(), __saR, __paR, (long long)array->offset(),
                  dataBuffer->special(),
                  preview ? preview->c_str() : "<null>");
        delete preview;
      } else {
        sd_debug("node_%i:%i result shape: %s; dtype: %s; length: %lld; values: INVALID BUFFER\n",
                  block->nodeId(), (int)e, shape.c_str(), type.c_str(), (long long)array->lengthOf());
      }
    }
  }

  traceExecIfNeeded(*block);

  // Record timing if enabled
  timingScope.close();

  return status;
}

void DeclarableOp::overwriteResult(Context &block, int outputIdx, NDArray *array, bool remove) {
  if (block.isFastPath()) {
    auto existing = block.fastpath_out()[outputIdx];
    if (block.shapeFunctionOverride() && existing != nullptr && existing != array) {
      // DSP mode: Java pre-allocated the output and owns its DataBuffer.
      // We must NOT delete it (Java still has a reference).
      // Copy data from the new array if shapes match.
      if (existing->isSameShape(array) && existing->dataType() == array->dataType()) {
        existing->assign(array);
        delete array;
        return;
      }
      // Shapes differ — fall through but NEVER delete the Java-managed output
      remove = false;
    }
    if (remove && existing != nullptr) {
      sd_debug("Deleting extra reference in fast path at idx %d\n",outputIdx);
      delete existing;
    }
    sd_debug("In fast path, setting variable\n", 0);
    block.fastpath_out()[outputIdx] = array;
  } else if (block.getVariableSpace() == nullptr) {
    THROW_EXCEPTION("Var space should not be null before pushing variable!");
  } else {
    block.pushNDArrayToVariableSpace(block.nodeId(), outputIdx, array, remove);
    sd_debug("After pushing variable\n", 0);
    auto varSpace = block.getVariableSpace();
    if (varSpace == nullptr) {
      THROW_EXCEPTION("Var space should not be null!");
    }
    sd_debug("After getting var space\n", 0);
    if (varSpace->hasVariable(block.getNodeId(), outputIdx)) {
      sd_debug("calling get variable\n", 0);
      auto var = varSpace->getVariable(block.getNodeId(), outputIdx);
      sd_debug("after calling get variable", 0);
      if (var->getNDArray() != nullptr && var->isRemovable()) delete var->getNDArray();

      var->setNDArray(array);
      var->markRemovable(true);
    } else {
      sd_debug("Creating new variable\n", 0);
      auto var = new Variable(array, nullptr, block.getNodeId(), outputIdx);
      varSpace->putVariable(block.getNodeId(), outputIdx, var);
      sd_debug("Putting variable\n", 0);
    }
  }
}

void DeclarableOp::overwriteResult(Context &block, int outputIdx, NDArray *array) {
  if (block.isFastPath()) {
    auto existing = block.fastpath_out()[outputIdx];
    if (block.shapeFunctionOverride() && existing != nullptr && existing != array) {
      // DSP mode: Java pre-allocated the output and owns its DataBuffer.
      // Replacing the pointer orphans the Java-managed NDArray and leaks the
      // C++-created temporary (tZ) since Java never sees the replacement.
      // Instead, copy data from tZ into the existing output if shapes match.
      if (existing->isSameShape(array) && existing->dataType() == array->dataType()) {
        existing->assign(array);
        delete array;  // Free the C++-created temporary
        return;
      }
      // Shapes differ — DSP shape computation didn't match the op's actual output.
      // Log once and fall through to replacement (will leak, but avoids data corruption).
      static bool warnedOnce = false;
      if (!warnedOnce) {
        auto existingShape = ShapeUtils::shapeAsString(existing);
        auto newShape = ShapeUtils::shapeAsString(array);
        sd_debug("WARNING: OVERWRITE_RESULT in DSP mode with shape mismatch: existing=%s new=%s (op output idx %d). "
                  "This leaks the C++ temporary array. Fix DSP shape computation for this op.\n",
                  existingShape.c_str(), newShape.c_str(), outputIdx);
        warnedOnce = true;
      }
    }
    block.fastpath_out()[outputIdx] = array;
  } else {
    auto varSpace = block.getVariableSpace();
    if (varSpace == nullptr) {
      THROW_EXCEPTION("Var space should not be null in overwriteResult!");
    }
    block.pushNDArrayToVariableSpace(block.nodeId(), outputIdx, array);
    if (varSpace->hasVariable(block.getNodeId(), outputIdx)) {
      auto var = varSpace->getVariable(block.getNodeId(), outputIdx);
      if (var->getNDArray() != nullptr && var->isRemovable()) delete var->getNDArray();

      var->setNDArray(array);
      var->markRemovable(true);
    } else {
      auto var = new Variable(array, nullptr, block.getNodeId(), outputIdx);
      varSpace->putVariable(block.getNodeId(), outputIdx, var);
    }
  }
}

void DeclarableOp::overwriteResult(Context &block, int outputIdx, NDArrayList *list) {
  block.pushNDArrayListToVariableSpace(block.nodeId(), outputIdx, list);
  auto varSpace = block.getVariableSpace();
  if (varSpace->hasVariable(block.getNodeId(), outputIdx)) {
    auto var = varSpace->getVariable(block.getNodeId(), outputIdx);
    var->setNDArrayList(list);
  } else {
    auto var = new Variable(nullptr, nullptr, block.getNodeId(), outputIdx);
    var->setNDArrayList(list);
    varSpace->putVariable(block.getNodeId(), outputIdx, var);
  }
}

sd::Status sd::ops::DeclarableOp::validateArguments(Context &block) {
  /*
   * We're checking number of T and I arguments. If number of args is finite number - we check strict equality
   * If number of args is variable (-1), but variables MUST be present - we check for non-zero number of arguments
   */
  if (_descriptor->getNumberOfTArgs() > 0) {
    if ((int)block.getTArguments()->size() < _descriptor->getNumberOfTArgs()) {
      sd_printf("%s: %i T args expected, but %i received\n", this->getOpName()->c_str(),
                _descriptor->getNumberOfTArgs(), block.getTArguments()->size());
      return sd::Status::BAD_PARAMS;
    }
  } else if (_descriptor->getNumberOfTArgs() == -1)
    if (block.getTArguments()->size() == 0) {
      sd_printf("%s: Number of T arguments should be positive number, but got 0 arguments\n",
                this->getOpName()->c_str());
      return sd::Status::BAD_PARAMS;
    }

  if (_descriptor->getNumberOfIArgs() > 0) {
    if ((int)block.getIArguments()->size() < _descriptor->getNumberOfIArgs()) {
      sd_printf("%s: %i int args expected, but %i received\n", this->getOpName()->c_str(),
                _descriptor->getNumberOfIArgs(), block.getIArguments()->size());
      return sd::Status::BAD_PARAMS;
    }
  } else if (_descriptor->getNumberOfIArgs() == -1)
    if (block.getIArguments()->size() == 0) {
      sd_printf("%s: Number of Integer arguments should be positive number, but got 0 arguments\n",
                this->getOpName()->c_str());
      return sd::Status::BAD_PARAMS;
    }

  return sd::Status::OK;
}

sd::Status sd::ops::DeclarableOp::validateInputDimensions(Context &block, int rank) {
  if (block.width() == 0) return sd::Status::OK;

  for (auto p : *block.inputs()) {
    auto v = block.variable(p);
    NDArray *aV = v->getNDArray();

    if (aV == nullptr) return sd::Status::BAD_INPUT;

    if (aV->rankOf() != rank) return sd::Status::BAD_DIMENSIONS;
  }

  return sd::Status::OK;
}

sd::Status sd::ops::DeclarableOp::validateInput2D(Context &block) { return validateInputDimensions(block, 2); }

sd::Status sd::ops::DeclarableOp::validateInput3D(Context &block) { return validateInputDimensions(block, 3); }

sd::Status sd::ops::DeclarableOp::validateInput4D(Context &block) { return validateInputDimensions(block, 4); }

sd::Status sd::ops::DeclarableOp::validateNonEmptyInput(Context &block) {
  if (this->getOpDescriptor()->getNumberOfInputs() == -2 || this->getOpDescriptor()->getNumberOfInputs() == 0)
    return sd::Status::OK;

  if (block.width() < 1 && !block.isFastPath() && block.fastpath_in().size() < 1) {
    sd_printf("%s: no operands provided for the op", this->getOpName()->c_str());
    return sd::Status::BAD_INPUT;
  }

  int cnt = 0;
  for (auto p : *block.inputs()) {
    auto v = block.variable(p);
    if (v == nullptr) {
      if (this->getOpName() != nullptr) {
        sd_printf("Node [%i:<%s>]: Variable [%i] (%i:%i) is NULL\n", block.getNodeId(), this->getOpName()->c_str(), cnt,
                  p.first, p.second);
      } else {
        sd_printf("Node [%i:<noname>]: Variable [%i] (%i:%i) is NULL\n", block.getNodeId(), cnt, p.first, p.second);
      }
      return sd::Status::BAD_INPUT;
    }

    if (v->variableType() == VariableType::NDARRAY) {
      NDArray *aV = v->getNDArray();

      // if array is empty intentionally - we're ok with that
      if (v->hasNDArray() && v->isEmpty()) continue;

      if (aV == nullptr || !aV->nonNull()) {
        if (this->getOpName() != nullptr) {
          sd_printf("Node [%i:<%s>]: NDArray [%i] (%i:%i) is NULL\n", block.getNodeId(), this->getOpName()->c_str(),
                    cnt, p.first, p.second);
        } else {
          sd_printf("Node [%i:<noname>]: NDArray [%i] (%i:%i) is NULL\n", block.getNodeId(), cnt, p.first, p.second);
        }
        return sd::Status::BAD_INPUT;
      }
    }

    cnt++;
  }

  return sd::Status::OK;
}

sd::Status sd::ops::DeclarableOp::validateOrdersMatch(Context &block) {
  if (block.width() == 0) return sd::Status::OK;

  NDArray *a0 = block.variable(0)->getNDArray();
  for (auto p : *block.inputs()) {
    auto v = block.variable(p);
    NDArray *aV = v->getNDArray();
    if (a0->ordering() != aV->ordering()) return sd::Status::BAD_ORDER;
  }

  return sd::Status::OK;
}

sd::Status sd::ops::DeclarableOp::execute(sd::graph::RandomGenerator &rng, const std::vector<NDArray *> &inputs,
                                          const std::vector<NDArray *> &outputs, const std::vector<double> &tArgs,
                                          const std::vector<sd::LongType> &iArgs, const std::vector<bool> &bArgs,
                                          const std::vector<sd::DataType> &dArgs, bool isInplace, sd::DataType type) {
  VariableSpace variableSpace;

  int cnt = -1;
  std::vector<int> in;
  for (auto v : inputs) {
    if (v == nullptr) continue;

    auto var = new Variable(v);
    var->markRemovable(false);
    in.push_back(cnt);
    variableSpace.putVariable(cnt--, var);
  }

  int et = 0;
  for (auto v : outputs) {
    auto var = new Variable(v);
    var->markRemovable(false);
    std::pair<int, int> pair(1, et++);
    variableSpace.putVariable(pair, var);
  }

  Context block(1, &variableSpace, false);
  block.fillInputs(in);
  block.markInplace(isInplace);
  block.setDataType(0, type);

  block.setRng(rng);

  for (size_t e = 0; e < tArgs.size(); e++) block.getTArguments()->emplace_back(tArgs.at(e));

  for (size_t e = 0; e < iArgs.size(); e++) block.getIArguments()->emplace_back(iArgs.at(e));

  for (size_t e = 0; e < bArgs.size(); e++) block.getBArguments()->push_back(static_cast<int>(bArgs.at(e)));

  for (size_t e = 0; e < dArgs.size(); e++) block.getDArguments()->push_back(dArgs.at(e));

  sd::Status result = this->execute(&block);
  // A random op advanced the context's copy: hand that state back, so the caller's next call draws anew.
  rng = block.getRng();

  return result;
}

sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs) {
  return execute(inputs, outputs, std::vector<double>(), std::vector<sd::LongType>(), std::vector<bool>(),
                 std::vector<sd::DataType>());
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<double> tArgs) {
  return execute(inputs, outputs, tArgs, std::vector<sd::LongType>(), std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<sd::DataType> dArgs) {
  return execute(inputs, outputs, std::vector<double>(), std::vector<sd::LongType>(), std::vector<bool>(), dArgs);
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<float> tArgs) {
  std::vector<double> realArgs;
  for (auto v : tArgs) realArgs.emplace_back(v);

  return execute(inputs, outputs, realArgs, std::vector<sd::LongType>(), std::vector<bool>(),
                 std::vector<sd::DataType>());
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<sd::LongType> iArgs) {
  return execute(inputs, outputs, std::vector<double>(), iArgs, std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<int> iArgs) {
  std::vector<sd::LongType> realArgs;
  for (auto v : iArgs) realArgs.emplace_back(v);

  return execute(inputs, outputs, std::vector<double>(), realArgs, std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 std::initializer_list<bool> bArgs) {
  return execute(inputs, outputs, std::vector<double>(), std::vector<sd::LongType>(), bArgs,
                 std::vector<sd::DataType>());
}

sd::Status DeclarableOp::execute(const std::vector<NDArray *> &inputs, const std::vector<NDArray *> &outputs,
                                 const std::vector<double> &tArgs, const std::vector<sd::LongType> &iArgs,
                                 const std::vector<bool> &bArgs, const std::vector<sd::DataType> &dArgs,
                                 bool isInplace) {
  Context ctx(1);

  for (size_t e = 0; e < inputs.size(); e++) {
    ctx.setInputArray(e, inputs[e]);
  }


  for (size_t e = 0; e < outputs.size(); e++) {
    ctx.setOutputArray(e, outputs[e]);
  }


  if (isInplace) ctx.markInplace(isInplace);

  ctx.setIArguments(iArgs);
  ctx.setTArguments(tArgs);
  ctx.setBArguments(bArgs);
  ctx.setDArguments(dArgs);

  return execute(&ctx);
}

sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs) {
  return evaluate(inputs, std::vector<double>(), std::vector<sd::LongType>(), std::vector<bool>(),
                  std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<int> iArgs) {
  std::vector<sd::LongType> realArgs;
  for (auto v : iArgs) realArgs.emplace_back(v);

  return evaluate(inputs, std::vector<double>(), realArgs, std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<sd::LongType> iArgs) {
  return evaluate(inputs, std::vector<double>(), iArgs, std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<float> tArgs) {
  std::vector<double> realArgs;
  for (auto v : tArgs) realArgs.emplace_back(v);

  return evaluate(inputs, realArgs, std::vector<sd::LongType>(), std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<double> tArgs) {
  return evaluate(inputs, tArgs, std::vector<sd::LongType>(), std::vector<bool>(), std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<bool> bArgs) {
  return evaluate(inputs, std::vector<double>(), std::vector<sd::LongType>(), bArgs, std::vector<sd::DataType>());
}

template <>
sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, std::initializer_list<sd::DataType> bArgs) {
  return evaluate(inputs, std::vector<double>(), std::vector<sd::LongType>(), std::vector<bool>(), bArgs);
}

sd::ResultSet DeclarableOp::evaluate(const std::vector<NDArray *> &inputs, const std::vector<double> &tArgs,
                                     const std::vector<sd::LongType> &iArgs, const std::vector<bool> &bArgs,
                                     const std::vector<sd::DataType> &dArgs, bool isInplace) {
  VariableSpace variableSpace;

  int cnt = -1;
  std::vector<int> in;
  for (auto v : inputs) {
    if (v == nullptr) continue;

    auto var = new Variable(v);
    var->markRemovable(false);
    in.push_back(cnt);
    variableSpace.putVariable(cnt--, var);
  }

  Context block(1, &variableSpace, false);
  block.setDataType(0, sd::DataType::FLOAT32);
  block.fillInputs(in);
  block.markInplace(isInplace);

  for (size_t e = 0; e < tArgs.size(); e++) block.getTArguments()->emplace_back(tArgs.at(e));

  for (size_t e = 0; e < iArgs.size(); e++) block.getIArguments()->emplace_back(iArgs.at(e));

  for (size_t e = 0; e < bArgs.size(); e++) block.getBArguments()->push_back(bArgs.at(e));

  for (size_t e = 0; e < dArgs.size(); e++) block.getDArguments()->push_back(dArgs.at(e));

  sd::Status status = this->execute(&block);
  ResultSet arrayList;
  if (isInplace) arrayList.setNonRemovable();

  arrayList.setStatus(status);
  if (status != sd::Status::OK) return arrayList;

  if (!isInplace) {
    if(block.isFastPath()) {
      //note this *is* similar to the code below but we use fast paths instead
      //we need to ensure variables don't get freed allowing reuse of outputs
      //as views
      for (int e = 0; e < DataTypeUtils::max<int>(); e++) {
        std::pair<int, int> pair(1, e);
        if (variableSpace.hasVariable(pair)) {
          auto var = variableSpace.getVariable(pair);
          auto arr = var->getNDArray();
          if (!arr->isAttached()) {
            var->markRemovable(false);
            arr->setContext(sd::LaunchContext::defaultContext());
          }
        } else
          break;
      }
      for(size_t e = 0; e < block.fastpath_out().size(); e++) {
        auto arr = block.fastpath_out()[e];
        if (!arr->isAttached()) {
          arr->setContext(sd::LaunchContext::defaultContext());
          arrayList.push_back(arr);
        } else {
          arrayList.push_back(arr->detach());
        }

      }

      arrayList.setNonRemovable();

    } else {
      for (int e = 0; e < DataTypeUtils::max<int>(); e++) {
        std::pair<int, int> pair(1, e);
        if (variableSpace.hasVariable(pair)) {
          auto var = variableSpace.getVariable(pair);
          auto arr = var->getNDArray();
          if (!arr->isAttached()) {
            var->markRemovable(false);
            arr->setContext(sd::LaunchContext::defaultContext());
            arrayList.push_back(arr);
          } else {
            arrayList.push_back(arr->detach());
          }
        } else
          break;
      }
    }

  } else {
    for (auto v : inputs) {
      arrayList.push_back(v);
    }
  }

  return arrayList;
}

sd::ResultSet sd::ops::DeclarableOp::execute(const sd::OpArgsHolder &holder, bool isInplace) {
  // OpArgsHolder does not carry DArgs; passing empty DataType vector
  return evaluate(holder.getInArrs(), holder.getTArgs(), holder.getIArgs(), holder.getBArgs(),
                  std::vector<sd::DataType>(), isInplace);
}

sd::Status sd::ops::DeclarableOp::validateInputDimensionsMatch(Context &block) {
  if (block.width() == 0) return sd::Status::OK;

  NDArray *a0 = block.array(0);
  for (size_t e = 1; e < block.width(); e++) {
    auto aV = block.array(e);
    if (!shape::equalsSoft(a0->shapeInfo(), aV->shapeInfo())) return sd::Status::BAD_DIMENSIONS;
  }

  return sd::Status::OK;
}

sd::Status sd::ops::DeclarableOp::validateInputLengthMatch(Context &block) {
  if (block.width() == 0) return sd::Status::OK;

  sd::LongType l0 = block.array(0)->lengthOf();
  for (uint32_t e = 0; e < block.width(); e++) {
    if (l0 != block.array(e)->lengthOf()) return sd::Status::BAD_LENGTH;
  }

  return sd::Status::OK;
}

samediff::EmptyHandling DeclarableOp::emptyHandling() { return samediff::EmptyHandling::EMPTY_SKIP; }

void DeclarableOp::registerTypes() { this->getOpDescriptor()->setSameMode(true); }


SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
