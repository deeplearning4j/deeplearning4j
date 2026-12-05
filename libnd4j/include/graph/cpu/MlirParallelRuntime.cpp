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
// See MlirParallelRuntime.h for the design rationale.
//
#include <graph/cpu/MlirParallelRuntime.h>

#include <execution/Threads.h>
#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <math/LogarithmCompositions.h>
#include <system/Environment.h>
#include <system/common.h>

#include <algorithm>
#include <cstring>
#include <string>

// Transcendental libm functions declared here (not through <cmath>'s std::
// overloads) so &::expm1f etc. bind to the plain-C-linkage symbol the JIT's
// func.call @expm1f also names -- see the table comment below.
#include <math.h>

extern "C" {

int64_t sd_mlir_parallel_for(SdMlirParallelBodyFn body, int64_t ctx, int64_t start, int64_t stop, int64_t increment,
                              int64_t numThreads) {
  if (body == nullptr) return 0;

  // samediff::Threads::parallel_for's FUNC_1D callback signature is
  // (threadId, start, stop, increment); forward threadId/start/stop straight
  // through to the raw body pointer together with the caller's ctx address,
  // exactly as the IR's func.constant-captured chunk_body expects.
  FUNC_1D fn = [body, ctx](sd::LongType threadId, sd::LongType from, sd::LongType to,
                           sd::LongType /*increment*/) { body(threadId, from, to, ctx); };

  // When the compiler explicitly requests numThreads > 0 (e.g. parallelChunks or
  // coarse multi-row kernels like gated_delta_rule where each row is heavy), use
  // parallel_tad clamped to maxMasterThreads so Threads::parallel_for's
  // element-count / 1024 heuristic cannot collapse coarse grids to 1 core.
  if (numThreads > 0) {
    const auto maxThreads = static_cast<sd::LongType>(sd::Environment::getInstance().maxMasterThreads());
    const auto clamped = std::min<sd::LongType>(static_cast<sd::LongType>(numThreads), maxThreads);
    return static_cast<int64_t>(samediff::Threads::parallel_tad(fn, static_cast<sd::LongType>(start),
                                                                static_cast<sd::LongType>(stop),
                                                                static_cast<sd::LongType>(increment),
                                                                clamped));
  }

  return static_cast<int64_t>(samediff::Threads::parallel_for(fn, static_cast<sd::LongType>(start),
                                                               static_cast<sd::LongType>(stop),
                                                               static_cast<sd::LongType>(increment),
                                                               static_cast<sd::LongType>(numThreads)));
}

// ADR-0196: the project's log10 / log2 / expf / tanhf leaves under the symbols ExprMathFunction names.
float sd_log10f(float x) { return sd::math::sd_log10_raw(x); }
double sd_log10(double x) { return sd::math::sd_log10_raw(x); }
float sd_log2f(float x) { return sd::math::sd_log2_raw(x); }
double sd_log2(double x) { return sd::math::sd_log2_raw(x); }
float sd_expf(float x) { return sd::math::sd_expf_raw(x); }
float sd_tanhf(float x) { return sd::math::sd_tanhf_raw(x); }

}  // extern "C"

// Host-side table createStrictFusionEngine registers with every MLIR JIT
// engine via mlir::ExecutionEngine::registerSymbols(). See the header's file
// comment for why explicit registration -- not dlsym(RTLD_DEFAULT, ...) --
// is the only mechanism that works once this runtime is loaded RTLD_LOCAL by
// JavaCPP's System.load. reinterpret_cast<void*> of an extern "C" function
// pointer is the standard idiom this table (and ORC's own ExecutorAddr::
// fromPtr) is built around; every address here is resolvable for the
// lifetime of the process, same as the functions themselves.
//
// Transcendental libm entries: CpuKernelExprLane.cpp's callLibm (and
// CpuIRBuilder.cpp's emitLibmUnaryCall) declare expm1f/log1pf/tanhf/... as
// external funcs by name. Registering `&::name` here binds them to the same
// functions native's platformmath.h p_* wrappers call, independent of libm's
// load scope. Every ExprMathFunction pair in KernelExprMath.cpp's
// buildMathTable() is listed -- one complete table, never a curated subset.
// <cmath> also places float/long double overloads of the double names in the
// global namespace, so a double entry's address names its C signature.
static void* libmDouble(double (*function)(double)) { return reinterpret_cast<void*>(function); }
static void* libmDouble2(double (*function)(double, double)) { return reinterpret_cast<void*>(function); }

// Fail-closed (ADR-0196): every name an ExprMathFunction row lists, float and double, for every ExprOp, is bound in
// `symbols`. A row renamed without its host binding (LOG10 / LOG2's sd_* leaves are the instance that made this a
// rule) would otherwise leave the CPU-MLIR and Triton-CPU JITs an unresolved external call.
static void requireEveryMathFunctionBound(const std::vector<MlirHostRuntimeSymbol>& symbols) {
  for (int ordinal = 0; ordinal < sd::kernelspec::kExprOpCount; ++ordinal) {
    const auto op = static_cast<sd::kernelspec::ExprOp>(ordinal);
    const sd::kernelspec::ExprMathFunction& fn = sd::kernelspec::exprMathFunction(op);
    if (!fn) continue;
    for (const char* name : {fn.f32, fn.f64}) {
      bool bound = false;
      for (const MlirHostRuntimeSymbol& symbol : symbols)
        if (name != nullptr && std::strcmp(symbol.name, name) == 0) {
          bound = true;
          break;
        }
      if (!bound) {
        const std::string message = std::string("mlirHostRuntimeSymbols: ExprMathFunction of ") +
                                    sd::kernelspec::exprOpName(op) + " names '" + (name ? name : "(null)") +
                                    "', which no host runtime symbol binds";
        THROW_EXCEPTION(message.c_str());
      }
    }
  }
}

const std::vector<MlirHostRuntimeSymbol>& mlirHostRuntimeSymbols() {
  static const std::vector<MlirHostRuntimeSymbol> table = [] {
    std::vector<MlirHostRuntimeSymbol> symbols = {
      {"sd_mlir_parallel_for", reinterpret_cast<void*>(&sd_mlir_parallel_for)},
      {"floorf", reinterpret_cast<void*>(&::floorf)},
      {"floor", libmDouble(&::floor)},
      {"ceilf", reinterpret_cast<void*>(&::ceilf)},
      {"ceil", libmDouble(&::ceil)},
      {"roundf", reinterpret_cast<void*>(&::roundf)},
      {"round", libmDouble(&::round)},
      {"rintf", reinterpret_cast<void*>(&::rintf)},
      {"rint", libmDouble(&::rint)},
      {"truncf", reinterpret_cast<void*>(&::truncf)},
      {"trunc", libmDouble(&::trunc)},
      {"expf", reinterpret_cast<void*>(&::expf)},
      {"sd_expf", reinterpret_cast<void*>(&sd_expf)},
      {"exp", libmDouble(&::exp)},
      {"logf", reinterpret_cast<void*>(&::logf)},
      {"log", libmDouble(&::log)},
      // LOG10 / LOG2: the project leaf shims above, not libm (ADR-0196).
      {"sd_log10f", reinterpret_cast<void*>(&sd_log10f)},
      {"sd_log10", libmDouble(&sd_log10)},
      {"sd_log2f", reinterpret_cast<void*>(&sd_log2f)},
      {"sd_log2", libmDouble(&sd_log2)},
      {"tanhf", reinterpret_cast<void*>(&::tanhf)},
      {"sd_tanhf", reinterpret_cast<void*>(&sd_tanhf)},
      {"tanh", libmDouble(&::tanh)},
      {"sinf", reinterpret_cast<void*>(&::sinf)},
      {"sin", libmDouble(&::sin)},
      {"cosf", reinterpret_cast<void*>(&::cosf)},
      {"cos", libmDouble(&::cos)},
      {"tanf", reinterpret_cast<void*>(&::tanf)},
      {"tan", libmDouble(&::tan)},
      {"erff", reinterpret_cast<void*>(&::erff)},
      {"erf", libmDouble(&::erf)},
      {"erfcf", reinterpret_cast<void*>(&::erfcf)},
      {"erfc", libmDouble(&::erfc)},
      {"expm1f", reinterpret_cast<void*>(&::expm1f)},
      {"expm1", libmDouble(&::expm1)},
      {"log1pf", reinterpret_cast<void*>(&::log1pf)},
      {"log1p", libmDouble(&::log1p)},
      {"asinf", reinterpret_cast<void*>(&::asinf)},
      {"asin", libmDouble(&::asin)},
      {"acosf", reinterpret_cast<void*>(&::acosf)},
      {"acos", libmDouble(&::acos)},
      {"atanf", reinterpret_cast<void*>(&::atanf)},
      {"atan", libmDouble(&::atan)},
      {"sinhf", reinterpret_cast<void*>(&::sinhf)},
      {"sinh", libmDouble(&::sinh)},
      {"coshf", reinterpret_cast<void*>(&::coshf)},
      {"cosh", libmDouble(&::cosh)},
      {"asinhf", reinterpret_cast<void*>(&::asinhf)},
      {"asinh", libmDouble(&::asinh)},
      {"acoshf", reinterpret_cast<void*>(&::acoshf)},
      {"acosh", libmDouble(&::acosh)},
      {"atanhf", reinterpret_cast<void*>(&::atanhf)},
      {"atanh", libmDouble(&::atanh)},
      {"atan2f", reinterpret_cast<void*>(&::atan2f)},
      {"atan2", libmDouble2(&::atan2)},
      {"fmodf", reinterpret_cast<void*>(&::fmodf)},
      {"fmod", libmDouble2(&::fmod)},
      {"remainderf", reinterpret_cast<void*>(&::remainderf)},
      {"remainder", libmDouble2(&::remainder)},
      {"powf", reinterpret_cast<void*>(&::powf)},
      {"pow", libmDouble2(&::pow)},
    };
    requireEveryMathFunctionBound(symbols);
    return symbols;
  }();
  return table;
}
