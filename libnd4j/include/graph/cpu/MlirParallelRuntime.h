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
// CPU-MLIR lane parallel runtime entry points.
//
// The CPU-MLIR JIT lowers every row kind (MAP, REDUCE, NORM, MOMENTS, cast,
// Philox random) to a single-threaded `scf.for`/unrolled sequence. This
// `extern "C"` entry gives the JIT-compiled IR a way to call back into
// samediff::Threads so the same op runs on N worker threads, exactly like the
// native (non-MLIR) CPU helpers do.
//
// Resolution mechanism:
//
// mlir::ExecutionEngine's default lookup, when no SymbolMap is registered,
// resolves through DynamicLibrarySearchGenerator::GetForCurrentProcess, which
// is dlopen(nullptr) + dlsym. dlopen(nullptr) returns the GLOBAL symbol
// scope: the main executable, its DT_NEEDED startup dependencies, and any
// object explicitly loaded with RTLD_GLOBAL. It does NOT include an object
// loaded with RTLD_LOCAL, regardless of what that object itself exports into
// its own .dynsym.
//
// JavaCPP loads libnd4jcpu.so via System.load(path), which HotSpot's
// os::dll_load implements as dlopen(path, RTLD_LAZY) -- RTLD_LOCAL is the
// default when RTLD_GLOBAL is not requested, and JavaCPP does not request
// it. So inside the real JVM deployment, sd_mlir_parallel_for's symbol sits
// in a LOCAL-scope library: default dlsym(RTLD_DEFAULT, ...) resolution
// cannot see it, and the JIT lookup fails. `.dynsym` presence is necessary
// but not sufficient -- scope is what gates dlsym(RTLD_DEFAULT, ...), and
// RTLD_LOCAL excludes the library from that scope. (libm's expf/tanf resolve
// fine only because libm.so is already global -- loaded by the dynamic
// linker itself before any JavaCPP RTLD_LOCAL load, not because of anything
// libnd4jcpu.so does. `buildInfo`/`sdxFreezeShapes` are JNI entry points
// HotSpot resolves by path-scoped dlsym against the handle System.load
// returned, not JIT lookups through the process-global scope -- they are not
// evidence that this mechanism works for the JIT.)
//
// The libm transcendentals CpuKernelExprLane.cpp/CpuIRBuilder.cpp declare by
// name (every ExprMathFunction in KernelExprMath.cpp's buildMathTable()) are
// registered the same way, as `&::name` taken in MlirParallelRuntime.cpp: the
// JIT then calls exactly the functions native's platformmath.h p_* wrappers
// call, without depending on libm being in the process-global scope.
//
// The sanctioned fix is mlir::ExecutionEngine::registerSymbols(), which
// installs an explicit SymbolMap ahead of any process-scope fallback.
// MLIREngine::createStrictFusionEngine calls registerSymbols() exactly once
// per engine (CPU and ARM pipelines alike, and any future
// createStrictFusionEngine caller) with the table `mlirHostRuntimeSymbols()`
// returns below, so every sd_mlir_* entry point -- and now every libm
// transcendental CpuKernelExprLane.cpp/CpuIRBuilder.cpp declare externally by
// name -- is resolved by explicit address registration, never by
// scope-dependent or version-ambiguous dlsym. Adding a new sd_mlir_* runtime
// entry point, or a new libm-backed ExprOp, means adding one line to that
// table's definition in MlirParallelRuntime.cpp -- never hand-listing names
// at a createStrictFusionEngine call site.
//
// Usage from generated IR (func dialect, lowered to LLVM by the existing
// func/arith/cf-to-LLVM passes already present in buildHostCPUPipeline):
//
//   1. Outline the parallelizable loop body into a private
//      `func.func @chunk_body(threadId: i64, from: i64, to: i64, ctx: i64)`.
//   2. Take its address with `func.constant` and pass it, together with a
//      caller-owned scratch-buffer address (as a plain i64), to
//      `sd_mlir_parallel_for`.
//   3. `sd_mlir_parallel_for` blocks until every spawned worker has run
//      `chunk_body` over its `[from, to)` slice and returns the actual
//      thread count used.
//
#ifndef LIBND4J_GRAPH_CPU_MLIR_PARALLEL_RUNTIME_H
#define LIBND4J_GRAPH_CPU_MLIR_PARALLEL_RUNTIME_H

#include <system/common.h>

#include <cstdint>

extern "C" {

// A single chunk's body. `threadId` is in [0, numThreads) and matches the
// `thread` argument samediff::ThreadsHelper::threadRange used to derive
// [from, to); `ctx` is the opaque scratch-buffer address the caller supplied
// to sd_mlir_parallel_for, unmodified. `from`/`to` are true global indices
// (never re-based to 0), so Philox-style counters derived from the loop
// induction variable inside the body remain globally correct under any
// partition.
typedef void (*SdMlirParallelBodyFn)(int64_t threadId, int64_t from, int64_t to, int64_t ctx);

// Runs `body` over [start, stop) stepped by `increment`, split across
// `numThreads` workers via samediff::Threads::parallel_for (FUNC_1D
// overload). `numThreads == 0` means "resolve from Environment, same as
// native". Blocks until every worker has returned. Returns the actual number
// of threads used (<= numThreads, see Threads::parallel_tad's own
// `iterations` clamp), so a caller that pre-sized a scratch buffer based on
// a separately-resolved count can assert the two agree.
SD_LIB_EXPORT int64_t sd_mlir_parallel_for(SdMlirParallelBodyFn body, int64_t ctx, int64_t start, int64_t stop,
                                           int64_t increment, int64_t numThreads);

}  // extern "C"

#include <vector>

// One (name, address) pair for a host runtime entry point the CPU-MLIR (or
// ARM-MLIR) JIT's generated IR may reference by name. Plain C++ linkage --
// this table is read directly by createStrictFusionEngine inside the same
// binary, never resolved through the JIT itself, so it is not part of the
// extern "C" ABI above.
struct MlirHostRuntimeSymbol {
  const char* name;
  void* address;
};

// Returns every sd_mlir_* entry point declared in this header, plus every
// libm transcendental function CpuKernelExprLane.cpp/CpuIRBuilder.cpp declare
// externally by name, paired with
// its real address, for createStrictFusionEngine to hand to
// mlir::ExecutionEngine::registerSymbols(). See the file comment above for
// why this explicit registration is required instead of relying on
// mlir::ExecutionEngine's dlsym(RTLD_DEFAULT, ...) fallback. Defined once in
// MlirParallelRuntime.cpp; every MLIR JIT engine in this codebase must
// register this same table, not a hand-curated subset.
SD_LIB_EXPORT const std::vector<MlirHostRuntimeSymbol>& mlirHostRuntimeSymbols();

#endif  // LIBND4J_GRAPH_CPU_MLIR_PARALLEL_RUNTIME_H
