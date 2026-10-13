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
#include <graph/DspDiagnostics.h>
#include <graph/DspLifecycleContext.h>
#include <helpers/KernelSelectionEnvironment.h>
#include <helpers/ShapeUtils.h>
#include <helpers/StringUtils.h>
#include <ops/declarable/DeclarableOp.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/OwnedOutputShapes.h>
#include <array/DataTypeUtils.h>

#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
#include <graph/vulkan/VulkanEagerExecutor.h>
#endif
#ifdef SD_TPU
#include <graph/tpu/TpuEagerExecutor.h>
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

/**
 * Debug op-I/O value previews copy device data to the host through DataBuffer::syncToPrimary,
 * which runs on legacy stream 0. Inside DSP execution the op ran on the plan's non-blocking
 * stream (tl_dspGapStream, pinned by platformBeginExecution), which stream 0 does not order, so
 * an undrained preview copies pre-kernel pool bytes and syncToPrimary marks them primary-actual.
 * The DSP producer drains key on isSpecialActual() && !isPrimaryActual(), so they then skip that
 * buffer and the next host read of the same control (shape pre-pass materialization, reshape's
 * shape operand) consumes the garbage. Drain the DSP streams before a preview reads device data.
 * In a capture or replay context a D2H is illegal or reads baked addresses: return false.
 */
static bool drainDspStreamsForDebugPreview() {
  if (sd::graph::DspLifecycleContext::isCaptureActive() ||
      sd::graph::DspLifecycleContext::isDspReplaying() || tl_compositeCaptureStream != nullptr) {
    return false;
  }
  void* gapStream = sd::graph::dspGetGapStream();
  void* executionStream = sd::graph::dspGetExecutionStream();
  if (sd::graph::dspStreamIsCapturing(sd::graph::dspGetGraphCaptureStream()) ||
      sd::graph::dspStreamIsCapturing(gapStream) || sd::graph::dspStreamIsCapturing(executionStream)) {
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
#ifdef __cpp_exceptions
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
#else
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
#endif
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
#ifdef __cpp_exceptions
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
#else
    NDArray* input = block->array(i);
    if (input != nullptr) {
      oss << "Input " << i << ": ";
      oss << "Shape: " << ShapeUtils::shapeAsString(input) << ", ";
      oss << "Type: " << DataTypeUtils::asString(input->dataType()) << "\n";
    }
#endif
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

    // First, print to stdout for debugging (keep existing behavior)
    printf("Error at [%s:%i:%i]:\n", file, line, argNumber);
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    printf("\n");
    fflush(stdout);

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

void DeclarableOp::initializeDescriptor() {
  std::lock_guard<std::mutex> lock(_registrator);
  if (!_registered) {
    registerTypes();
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

sd::NDArray *sd::ops::DeclarableOp::getZ(Context &ctx, int inputId) {
  NDArray *z = nullptr;

  if (ctx.isFastPath()) {
    if (ctx.fastpath_out().size() <= static_cast<size_t>(inputId)) {
      if (ctx.isInplace()) {
        z = ctx.fastpath_in()[inputId];
      } else
        THROW_EXCEPTION("fastpath_out: unresolved output array");
    } else {
      z = ctx.fastpath_out()[inputId];
    }
  } else {
    std::pair<int, int> pair(ctx.nodeId(), inputId);

    if (ctx.isInplace()) {
      z = ctx.variable(inputId)->getNDArray();

      // hypothetically it's possible to have no variable. chances are low, but who knows. let's just create it for now
      if (!ctx.getVariableSpace()->hasVariable(pair)) {
        auto var = new Variable();
        ctx.getVariableSpace()->putVariable(pair, var);
      }

      // now we're saving input array as output array
      auto var = ctx.getVariableSpace()->getVariable(pair);
      var->markRemovable(false);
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

          // we're creating non-initialized array here
          auto outArr = new NDArray(out, true, ctx.launchContext(), false);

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
          // array doesnt exist
          auto outArr = new NDArray(out, true, ctx.launchContext());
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
          int arrayEmpty = array->isEmpty();
          int expectedEmpty = shape::isEmptyConst(out);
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
#ifdef __cpp_exceptions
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
#else
    buffer = new DataBuffer(len * sizeof(int8_t), ArrayOptions::dataType(shapeInfo), workspace);
    var->setNDArray(new NDArray(buffer, shapeInfo, block.launchContext()));
#endif
  } else if (var->getNDArray()->lengthOf() != len) {
    // if length not match - lets reallocate array
    delete var->getNDArray();
    auto shapeInfo = ConstantShapeHelper::getInstance().bufferForShapeInfo(__shape)->primary();
    DataBuffer * buffer = nullptr;
#ifdef __cpp_exceptions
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
#else
    buffer = new DataBuffer(len * sizeof(int8_t), ArrayOptions::dataType(shapeInfo), workspace);
    var->setNDArray(new NDArray(buffer, shapeInfo, block.launchContext()));
#endif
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

sd::Status sd::ops::DeclarableOp::validateDataTypes(Context &block) {
  initializeDescriptor();

  // rolling over inputs first
  size_t cnt = 0, inT = 0;
  std::vector<sd::DataType> inputTypes(block.width());
  if (block.isFastPath()) {
    for (auto array : block.fastpath_in()) {
      if (array == nullptr) {
        continue;
      }

      auto dtype = array->dataType();

      inputTypes[inT++] = dtype;
      if (!_descriptor->checkInputMatch(cnt, dtype)) {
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
        inputTypes[inT++] = array->dataType();
        if (!_descriptor->checkInputMatch(cnt, array->dataType())) {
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
    size_t index = 0;
    for (auto array : block.fastpath_out()) {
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

      if (_descriptor->isSameMode()) {
        if (index >= block.width()) {
          if (block.fastpath_in().size() == 0) continue;

          auto ia = block.fastpath_in()[0];

          if (ia->dataType() != cType) {
            auto t = DataTypeUtils::asString(cType);
            std::string errorMessage;
            errorMessage += "Op: [";
            errorMessage += _descriptor->getOpName()->data();
            errorMessage += "] failed check for output [";
            errorMessage += std::to_string(index);
            errorMessage += "], DataType: [";
            errorMessage += t.c_str();
            errorMessage += "]";
            THROW_EXCEPTION(errorMessage.c_str());
          }
        } else {
          // for same mode, output type must be the same as input type
          auto ia = block.fastpath_in()[index];

          if (ia->dataType() != cType) {
            auto t = DataTypeUtils::asString(cType);
            std::string errorMessage;
            errorMessage += "Op: [";
            errorMessage += _descriptor->getOpName()->data();
            errorMessage += "] failed check for output [";
            errorMessage += std::to_string(index);
            errorMessage += "], DataType: [";
            errorMessage += t.c_str();
            errorMessage += "]";
            THROW_EXCEPTION(errorMessage.c_str());
          }
        }
      } else if (_descriptor->isInherit(index)) {
        // in inherit mode, output type must be the same as one of input types
        if (std::find(std::begin(inputTypes), std::end(inputTypes), cType) == std::end(inputTypes)) {
          auto t = DataTypeUtils::asString(cType);
          std::string errorMessage;
          errorMessage += "Op: [";
          errorMessage += _descriptor->getOpName()->data();
          errorMessage += "] failed check for output [";
          errorMessage += std::to_string(index);
          errorMessage += "], DataType: [";
          errorMessage += t.c_str();
          errorMessage += "] - not found in input types";
          THROW_EXCEPTION(errorMessage.c_str());
        }

      } else if (!_descriptor->checkOutputMatch(index, cType)) {
        auto t = DataTypeUtils::asString(cType);
        std::string errorMessage;
        errorMessage += "Op: [";
        errorMessage += _descriptor->getOpName()->data();
        errorMessage += "] failed check for output [";
        errorMessage += std::to_string(index);
        errorMessage += "], DataType: [";
        errorMessage += t.c_str();
        errorMessage += "]";
        THROW_EXCEPTION(errorMessage.c_str());
      }
      index++;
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

          if (_descriptor->isSameMode()) {
            if (index >= block.width()) {
              if (block.width() == 0) continue;
              auto iv = block.variable(0);

              if (iv->getNDArray()->dataType() != cType) {
                auto t = DataTypeUtils::asString(cType);
                std::string errorMessage;
                errorMessage += "Op: [";
                errorMessage += _descriptor->getOpName()->data();
                errorMessage += "] failed check for output [";
                errorMessage += std::to_string(index);
                errorMessage += "], DataType: [";
                errorMessage += t.c_str();
                errorMessage += "]";
                THROW_EXCEPTION(errorMessage.c_str());
              }
            } else {

              // for same mode, output type must be the same as input type
              auto iv = block.variable(index);

              if (iv->getNDArray()->dataType() != cType) {
                auto t = DataTypeUtils::asString(cType);
                std::string errorMessage;
                errorMessage += "Op: [";
                errorMessage += _descriptor->getOpName()->data();
                errorMessage += "] failed check for output [";
                errorMessage += std::to_string(index);
                errorMessage += "], DataType: [";
                errorMessage += t.c_str();
                errorMessage += "]";
                THROW_EXCEPTION(errorMessage.c_str());
              }
            }
          } else if (_descriptor->isInherit(index)) {
            // in inherit mode, output type must be the same as one of input types
            if (std::find(std::begin(inputTypes), std::end(inputTypes), cType) == std::end(inputTypes)) {
              auto t = DataTypeUtils::asString(cType);
              std::string errorMessage;
              errorMessage += "Op: [";
              errorMessage += _descriptor->getOpName()->data();
              errorMessage += "] failed check for output [";
              errorMessage += std::to_string(index);
              errorMessage += "], DataType: [";
              errorMessage += t.c_str();
              errorMessage += "] - not found in input types";
              THROW_EXCEPTION(errorMessage.c_str());
            }

          } else if (!_descriptor->checkOutputMatch(index, cType)) {
            auto t = DataTypeUtils::asString(cType);
            std::string errorMessage;
            errorMessage += "Op: [";
            errorMessage += _descriptor->getOpName()->data();
            errorMessage += "] failed check for output [";
            errorMessage += std::to_string(index);
            errorMessage += "], DataType: [";
            errorMessage += t.c_str();
            errorMessage += "]";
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
}  // namespace

sd::Status sd::ops::DeclarableOp::execute(Context *block) {
  auto* _opNamePtr = this->getOpName();
  const char* _safeOpName = (_opNamePtr && !_opNamePtr->empty()) ? _opNamePtr->c_str() : "<unknown>";
  sd_debug("Executing op: [%s]\n", _safeOpName);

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

  sd::LongType memoryBefore =
      block->workspace() == nullptr ? 0L : block->workspace()->getSpilledSize() + block->workspace()->getUsedSize();
  if (sd::env_isProfiling()) timeEnter = std::chrono::system_clock::now();

  // Phase: VALIDATION
  // When shapeFunctionOverride is set, the caller has pre-validated inputs
  // and pre-allocated outputs (frozen DSP steady-state). Skip validation +
  // shape inference to eliminate ~50ms per-op overhead on CPU decode.
  int numOutputs;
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

  // Wrap execution in try-catch to dump stack traces on exceptions
#ifdef __cpp_exceptions
  try {
    if (block->helpersAllowed() && sd::env_helpersAllowed()) {
      // Use the new multi-backend kernel selection infrastructure
      // This will auto-tune and select the best available backend helper
      {
        graph::OpPhaseTimer helperCheckTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_CHECK);
        graph::OpPhaseTimer helperExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_EXEC);

        auto dispatchResult = platforms::KernelDispatchHelper::dispatchWithAutoTune(this, *block);
        if (dispatchResult.first) {
          // A helper was used successfully
          status = dispatchResult.second;
          hasHelper = true;
          if (doTiming) timingRecord.usedHelper = true;
          // Mark helper used for indirect tracking - parent ops will see this
          graph::getIndirectHelperTracker().markHelperUsed();
        }
      }
    }

    if (!hasHelper) {
      // Phase: NATIVE_EXEC
      graph::OpPhaseTimer nativeExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::NATIVE_EXEC);
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
      // A Vulkan artifact owns descriptor execution, never the source-authored
      // CPU/CUDA validateAndExecute body. A plan/session executing this op
      // lends its artifact policy through the context.
      const graph::GraphCompilationPolicy standalonePolicy =
          graph::GraphCompilationPolicy::standaloneEagerOp();
      status = graph::VulkanEagerExecutor::execute(
          this->getOpHash(), *block,
          block->compilationPolicy() != nullptr ? *block->compilationPolicy()
                                                : standalonePolicy);
#elif defined(SD_TPU)
      // TPU eager execution uses the same trait/KernelSpec/StableHLO/PJRT lane
      // as DSP. Unsupported descriptors fail instead of invoking CPU numerics.
      status = graph::TpuEagerExecutor::execute(this->getOpHash(), *block);
#else
      status = this->validateAndExecute(*block);
#endif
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
#if defined(SD_GCC_FUNCTRACE)
    // Log operation failure
    OpExecutionLogger::getInstance().logOpFailure(this->getOpName()->c_str(), block, e.what());
    // Clear current op name on failure
    OpExecutionLogger::clearCurrentOpName();
#endif

    // Dump stack traces for all arrays and shape buffers in the context
    std::string stackTraceDump = dumpContextStackTraces(block, this->getOpName()->c_str());

    // Create enhanced error message with stack traces
    std::string enhancedError;
    enhancedError += "Exception during op execution: ";
    enhancedError += e.what();
    enhancedError += stackTraceDump;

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

    THROW_EXCEPTION(enhancedError.c_str());
  }
#else
  // platform helpers use might be forbidden for various reasons, so we'll check it out first
  if (block->helpersAllowed() && sd::env_helpersAllowed()) {
    // Use the new multi-backend kernel selection infrastructure
    // This will auto-tune and select the best available backend helper
    {
      graph::OpPhaseTimer helperCheckTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_CHECK);
      graph::OpPhaseTimer helperExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::HELPER_EXEC);

      auto dispatchResult = platforms::KernelDispatchHelper::dispatchWithAutoTune(this, *block);
      if (dispatchResult.first) {
        // A helper was used successfully
        status = dispatchResult.second;
        hasHelper = true;
        if (doTiming) timingRecord.usedHelper = true;
        // Mark helper used for indirect tracking - parent ops will see this
        graph::getIndirectHelperTracker().markHelperUsed();
      }
    }
  }

  if (!hasHelper) {
    // Phase: NATIVE_EXEC
    graph::OpPhaseTimer nativeExecTimer(doDetailedTiming ? &timingRecord : nullptr, graph::OpPhase::NATIVE_EXEC);
#if defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN
    const graph::GraphCompilationPolicy standalonePolicy =
        graph::GraphCompilationPolicy::standaloneEagerOp();
    status = graph::VulkanEagerExecutor::execute(
        this->getOpHash(), *block,
        block->compilationPolicy() != nullptr ? *block->compilationPolicy()
                                              : standalonePolicy);
#elif defined(SD_TPU)
    status = graph::TpuEagerExecutor::execute(this->getOpHash(), *block);
#else
    status = this->validateAndExecute(*block);
#endif
  }

#if defined(SD_GCC_FUNCTRACE)
  // Log result (no exceptions in this path)
  if (status == sd::Status::OK) {
    OpExecutionLogger::getInstance().logOpSuccess(this->getOpName()->c_str(), block);
  } else {
    OpExecutionLogger::getInstance().logOpFailure(this->getOpName()->c_str(), block, "Operation returned non-OK status");
  }
  // Clear current op name after operation completes
  OpExecutionLogger::clearCurrentOpName();
#endif
#endif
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
      } else if (dataBuffer->isValid() && array->isView()) {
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
      } else if (dataBuffer->isValid() && array->isView()) {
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
  if (doTiming) {
    auto timingEnd = std::chrono::high_resolution_clock::now();
    timingRecord.phaseNanos[static_cast<int>(graph::OpPhase::TOTAL)] =
        std::chrono::duration_cast<std::chrono::nanoseconds>(timingEnd - timingStart).count();

    // Exit indirect helper tracking - check if any nested ops used helpers
    bool indirectHelperUsed = graph::getIndirectHelperTracker().exit();
    // If this op didn't directly use a helper, but nested ops did, mark it as using helper
    if (!timingRecord.usedHelper && indirectHelperUsed) {
      timingRecord.usedHelper = true;
    }

    timingTracker.record(timingRecord);
  }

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
