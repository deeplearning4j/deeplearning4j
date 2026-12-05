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

#ifndef LIBND4J_PTX_LIBM_MODULE_H
#define LIBND4J_PTX_LIBM_MODULE_H

#ifdef SD_CUDA

// ADR-0141 M1 follow-on: PTX text has no libdevice-linking story of its own
// (no .func a caller can reach without a definition in the same module), so
// every libm-backed ExprOp (kernelspec::exprMathFunction) used to run native
// or on NVRTC instead of the PTX lane. This module closes that gap: it
// compiles a one-line CUDA C wrapper per libm function with NVRTC, strips
// NVRTC's own .version/.target/.address_size header (NVRTC's toolkit-driven
// stamp can exceed what the installed driver's PTX JIT accepts -- that is
// an orthogonal toolchain fact, not a statement about the wrapper's actual
// instructions), and hands ptx_lane::ptxModuleSource the bare
// `.visible .func` body text to splice in as a sibling top-level definition
// ahead of the stage entries, under the SAME header the module already
// declares via jitPtxIsaForSm. One cuModuleLoadData call loads the whole
// thing; ptxas sees the call site and the callee in one compile, same as
// any ordinary multi-function PTX module. No cuLink* API is involved --
// confirmed non-viable for NVRTC-12.9-generated relocatable PTX/CUBIN on
// this toolchain/driver combination (rejects PTX input outright, and
// CUBIN input links but the result has no kernel image for the device).
//
// The PTX lane owns the module header. This module never invents a second
// ISA-selection mechanism: callers always pass the module's own
// jitPtxIsaForSm(smVersion) result as `headerIsa`, and ptxLibmBodyOrThrow
// double-checks (defensively; the main guarantee is compiling for the
// concrete sm target in the first place, never a virtual compute_XX) that
// the compiled body needs nothing newer.

#include <graph/kernelspec/KernelExpr.h>

#include <string>
#include <vector>

namespace sd {
namespace graph {

// The one descriptor `op`/`isDouble` ever resolves to. ptxLibmCall
// and ptxModuleSource's splice (both PtxKernelExprLane.h) read this same
// table (ptxLibmFunctionFor) so the call site's symbol
// name and the compiled wrapper's exported symbol name can never drift
// apart -- the call emission is driven by this KernelSpec-token ->
// libm-symbol table, never by an op-name string.
struct PtxLibmFunction {
  sd::kernelspec::ExprOp exprOp = sd::kernelspec::ExprOp::INPUT;
  bool isDouble = false;
  std::string symbol;    // PTX .func name, e.g. "sd_ptx_expf"
  std::string mathCall;  // C math function the wrapper's body calls (the same
                          // name kernelspec::exprMathFunction gives the NVRTC
                          // lane's own libm registration), e.g. "expf"
  int arity = 0;          // 1 or 2; always equal to exprMathFunction(op).arity
};

// THROWS if `op` is not libm-backed (kernelspec::exprMathFunction(op) is
// falsy, or is one of the five whose libm function is a PTX cvt-rounding
// instruction the lane maps directly) -- callers must have already checked
// that before calling.
const PtxLibmFunction& ptxLibmFunctionFor(sd::kernelspec::ExprOp op, bool isDouble);

// Process-lifetime-cached PTX body text for the wrapper set `fns` of ONE
// module, targeting `smVersion` (jitSmVersion of the compile device): one
// `.visible .func` definition per wrapper plus each libdevice-internal helper
// they share exactly once, ready to concatenate verbatim ahead of the
// module's own PTX text. The set is compiled as one NVRTC unit because
// libdevice's functions share internal definitions (sinf and cosf both reach
// __cudart_i2opi_f; sin and cos both reach __internal_trig_reduction_slowpathd):
// per-wrapper bodies would each carry a private copy, and two of them in one
// module are a ptxas "Duplicate definition". Order and repeats in `fns` do not
// matter; the cache key is the sorted symbol set. The body comes
// from compiling one-line CUDA C wrappers around each `fn.mathCall` with NVRTC,
// using the exact IEEE compile flags (JitGraphBackendCommon.h's
// jitAppendIeeeCompileOptions) the NVRTC lane itself already proves
// bit-exact with eager native CUDA, and
// --relocatable-device-code=true targeting the concrete sm arch (never a
// virtual compute_XX) both to defeat NVRTC's dead-code elimination of an
// unreferenced __device__ function and, by the same minimum-PTX-ISA-per-SM
// invariant the jitPtxIsaForSm table is itself sourced from
// (LLVM NVPTX getMinPTXVersionForSM), to guarantee NVRTC never selects an
// instruction form requiring a newer ISA than that exact arch's minimum.
// A defensive instruction/directive scan double-checks that invariant
// against `headerIsa`.
//
// THROWS -- never declines, never falls back -- when:
//   - NVRTC fails to compile the wrapper for a valid arch (a fundamental
//     toolchain problem, not a case for silently losing bit-exactness by
//     declining the segment to native);
//   - the stripped body still contains a .version/.target/.address_size
//     directive (a stripping bug -- never silently load a module whose
//     header could collide with the one the caller is about to emit);
//   - the body needs a newer PTX ISA than `headerIsa` provides (names the
//     function, the instruction found, the ISA it needs and `headerIsa`).
// `headerIsa` must be exactly what jitPtxIsaForSm(smVersion)
// returns for the same `smVersion` -- pass it through, do not recompute it.
const std::string& ptxLibmBundleOrThrow(int smVersion, const char* headerIsa,
                                        const std::vector<const PtxLibmFunction*>& fns);

// The bundle of the one wrapper `fn`. A module that calls more than one libm
// wrapper must splice ONE ptxLibmBundleOrThrow over all of them, never one of
// these per wrapper (see above).
const std::string& ptxLibmBodyOrThrow(int smVersion, const char* headerIsa, const PtxLibmFunction& fn);

// Drops every cached wrapper body. Tests only (device-list changes, cache
// eviction audits); production code never needs this.
void ptxLibmInvalidateCache();

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
#endif  // LIBND4J_PTX_LIBM_MODULE_H
