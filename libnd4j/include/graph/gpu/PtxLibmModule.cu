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

#include <graph/gpu/PtxLibmModule.h>

#ifdef SD_CUDA

#include <graph/gpu/JitArtifactDiskCache.h>
#include <graph/gpu/JitGraphBackendCommon.h>
#include <graph/gpu/NvrtcKernelExprLane.h>
#include <graph/kernelspec/KernelExprMath.h>
#include <system/common.h>

#include <cuda_runtime.h>
#include <nvrtc.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sd {
namespace graph {

namespace {

using sd::kernelspec::ExprOp;
using sd::kernelspec::exprMathFunction;

std::string libmSymbol(const std::string& cMathName) { return std::string("sd_ptx_") + cMathName; }

// Built once from kernelspec::exprMathFunction -- the exact same source
// NvrtcKernelExprLane.h's own libm registration (nvLibm) reads -- so this
// table can never disagree with the NVRTC lane about which ExprOps are
// libm-backed or what C function backs them.
const std::unordered_map<int, std::pair<PtxLibmFunction, PtxLibmFunction>>& libmTable() {
  static const auto table = [] {
    std::unordered_map<int, std::pair<PtxLibmFunction, PtxLibmFunction>> t;
    for (int ordinal = 0; ordinal < sd::kernelspec::kExprOpCount; ++ordinal) {
      const auto op = static_cast<ExprOp>(ordinal);
      const auto& fn = exprMathFunction(op);
      if (!fn) continue;
      PtxLibmFunction f32;
      f32.exprOp = op;
      f32.isDouble = false;
      f32.symbol = libmSymbol(fn.f32);
      f32.mathCall = fn.f32;
      f32.arity = fn.arity;
      PtxLibmFunction f64;
      f64.exprOp = op;
      f64.isDouble = true;
      f64.symbol = libmSymbol(fn.f64);
      f64.mathCall = fn.f64;
      f64.arity = fn.arity;
      t.emplace(ordinal, std::make_pair(std::move(f32), std::move(f64)));
    }
    return t;
  }();
  return table;
}

// ── defensive ISA-floor scan ─────────────────────────────────────────────
//
// The main guarantee that a spliced body never needs a newer PTX ISA than
// the module header declares is structural: ptxLibmBodyOrThrow always
// compiles for the concrete sm arch the header's own jitPtxIsaForSm(sm)
// value targets (never a virtual/newer compute_XX), and jitPtxIsaForSm is
// itself sourced from LLVM NVPTX's getMinPTXVersionForSM -- the minimum ISA
// that arch's own instruction set requires. Compiling specifically for that
// arch cannot select an instruction the arch itself cannot execute, so it
// cannot select one needing an ISA newer than that arch's own minimum.
//
// This table is a second, independent check on top of that structural
// guarantee -- not a replacement for it, and not an attempt at an
// exhaustive PTX-opcode -> min-ISA map (that map is LLVM NVPTX's job, not
// this module's). It lists specifically the opcode/directive families a
// *scalar transcendental-math wrapper* would never legitimately need
// (tensor-core MMA, narrow float8 conversions, newer warp/async-copy
// synchronization forms) so that if NVRTC's codegen ever surprises this
// assumption on some future toolkit, the mismatch is caught and thrown
// instead of silently loaded.
struct IsaFloor {
  const char* needle;
  int minIsa;  // "X.Y" -> X*10+Y, the same encoding jitPtxIsaForSm's return
               // values compare under (every entry there has a single-digit
               // minor version too).
};

const std::vector<IsaFloor>& isaFloorTable() {
  static const std::vector<IsaFloor> t = {
      {"wmma.", 60},        {"mma.sp.", 71},        {"mma.", 70},         {"tcgen05", 90},
      {"griddepcontrol", 78}, {"elect.sync", 80},    {"setmaxnreg", 81},
      {"cvt.e4m3", 80},     {"cvt.e5m2", 80},        {"cvt.e3m2", 87},     {"cvt.e2m3", 87},
      {"cvt.e2m1", 87},     {"redux.sync", 70},      {"mbarrier.", 70},    {"cp.async.bulk", 80},
      {"tanh.approx", 70},
  };
  return t;
}

int isaComparable(const std::string& isa) {
  const size_t dot = isa.find('.');
  if (dot == std::string::npos) return std::atoi(isa.c_str()) * 10;
  return std::atoi(isa.substr(0, dot).c_str()) * 10 + std::atoi(isa.substr(dot + 1).c_str());
}

void checkIsaFloor(const std::string& body, const std::string& symbols, const char* headerIsa) {
  const int headerComparable = isaComparable(headerIsa);
  for (const auto& entry : isaFloorTable()) {
    if (body.find(entry.needle) == std::string::npos) continue;
    if (entry.minIsa <= headerComparable) continue;
    std::ostringstream msg;
    msg << "PtxLibmModule: " << symbols << "'s compiled body contains '" << entry.needle
        << "', which needs PTX ISA >= " << (entry.minIsa / 10) << "." << (entry.minIsa % 10)
        << ", but the module header targets PTX ISA " << headerIsa
        << " (jitPtxIsaForSm for this arch); refusing to splice a mismatched module";
    const std::string m = msg.str();
    THROW_EXCEPTION(m.c_str());
  }
}

bool startsWith(const std::string& s, const char* prefix) {
  const size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

// Strips NVRTC's own .version/.target/.address_size lines (always at
// column 0 in NVRTC's PTX output -- top-level module directives, never
// indented). THROWS if any survive: silently loading a module whose body
// still carries a second header could collide with -- or silently shadow --
// the header PtxGraphBackend is about to emit immediately before it.
std::string stripNvrtcHeader(const std::string& ptxText, const std::string& symbol) {
  std::istringstream in(ptxText);
  std::ostringstream out;
  std::string line;
  while (std::getline(in, line)) {
    if (startsWith(line, ".version") || startsWith(line, ".target") || startsWith(line, ".address_size")) continue;
    out << line << "\n";
  }
  std::string stripped = out.str();
  if (stripped.find(".version") != std::string::npos || stripped.find(".target") != std::string::npos ||
      stripped.find(".address_size") != std::string::npos) {
    const std::string msg = "PtxLibmModule: header strip left a .version/.target/.address_size directive in the "
                             "body for " +
                             symbol + "; refusing to splice a module that could carry a second header";
    THROW_EXCEPTION(msg.c_str());
  }
  return stripped;
}

// One wrapper definition: `extern "C" __device__ T symbol(T a[, T b]) { return <expr>; }`.
std::string wrapperDefinition(const PtxLibmFunction& fn) {
  const char* paramType = kernelspec::cudaCElementSpelling(fn.isDouble ? DataType::DOUBLE : DataType::FLOAT32);
  // Use the very same ExprOp emitter as the NVRTC lane. The shared math
  // table decides primitive vs composition; this module is only linkage.
  kernelspec::ExprGraph graph;
  auto value = fn.arity == 2 ? graph.binary(fn.exprOp, graph.input(0), graph.input(1))
                             : graph.unary(fn.exprOp, graph.input(0));
  graph.setRoot(value);
  nvrtc_lane::NvrtcExprLane lane;
  lane.floatCompute = fn.isDouble ? DataType::DOUBLE : DataType::FLOAT32;
  lane.storage = fn.isDouble ? DataType::DOUBLE : DataType::FLOAT32;
  lane.bind(graph, fn.arity == 2 ? std::vector<std::string>{"a", "b"} : std::vector<std::string>{"a"});
  const auto expression = kernelspec::emitExpr(lane, nvrtc_lane::nvrtcExprTable(), graph);
  if (!expression.success) {
    const std::string reason = "PtxLibmModule: shared ExprGraph emission failed for " + fn.symbol + ": " +
                               expression.error;
    THROW_EXCEPTION(reason.c_str());
  }
  std::ostringstream def;
  def << "extern \"C\" __device__ " << paramType << " " << fn.symbol << "(" << paramType << " a"
      << (fn.arity == 2 ? std::string(", ") + paramType + " b" : std::string()) << ") { return " << expression.value
      << "; }\n";
  return def.str();
}

// Compiles every wrapper one module calls as ONE NVRTC translation unit and
// returns NVRTC's raw PTX text (still carrying NVRTC's own header -- stripped
// by the caller). One unit, not one per wrapper: libdevice's functions share
// internal definitions -- sinf and cosf both reach the Payne-Hanek table
// __cudart_i2opi_f, sin and cos both reach __internal_trig_reduction_slowpathd
// -- and a per-wrapper compile emits a private copy of each into every body,
// so splicing two such bodies into one module defines the shared symbol twice
// and ptxas rejects the whole module ("Duplicate definition"). Compiled
// together, NVRTC emits each shared definition exactly once.
std::string compileWrappersPtx(const std::vector<const PtxLibmFunction*>& fns, const std::string& symbols) {
  const std::string arch = jitGetComputeArch();
  if (arch.empty()) {
    THROW_EXCEPTION("PtxLibmModule: could not query the current device's compute capability");
  }
  std::ostringstream src;
  src << nvrtc_lane::prelude();
  for (const PtxLibmFunction* fn : fns) src << wrapperDefinition(*fn);
  const std::string srcText = src.str();

  // --relocatable-device-code=true, targeting the concrete sm arch (never a
  // virtual compute_XX), is load-bearing twice over: it defeats NVRTC's
  // dead-code elimination of this otherwise-uncalled __device__ function
  // (a plain whole-program compile emits a 202-byte header-only PTX with no
  // function body at all -- confirmed empirically), and compiling for the
  // concrete arch is the structural guarantee checkIsaFloor only
  // double-checks (see isaFloorTable's comment).
  const std::string archOpt = "--gpu-architecture=" + arch;
  std::vector<const char*> opts = {archOpt.c_str(), "--relocatable-device-code=true"};
  jitAppendIeeeCompileOptions(opts);

  // ADR-0175: the raw NVRTC PTX is content-addressed on disk by compiler,
  // arch, options and source; the caller strips and ISA-checks it either way.
  int nvrtcMajor = 0, nvrtcMinor = 0;
  nvrtcVersion(&nvrtcMajor, &nvrtcMinor);
  JitArtifactRequest artifactRequest;
  artifactRequest.engine = "nvrtc-ptx-libm";
  artifactRequest.compilerVersion = "nvrtc-" + std::to_string(nvrtcMajor) + "." + std::to_string(nvrtcMinor);
  artifactRequest.targetArch = arch;
  for (const char* option : opts) artifactRequest.options.emplace_back(option);
  artifactRequest.source = &srcText;
  std::vector<char> cached;
  if (JitArtifactDiskCache::load(artifactRequest, cached)) return std::string(cached.begin(), cached.end());

  nvrtcProgram prog;
  nvrtcResult res = nvrtcCreateProgram(&prog, srcText.c_str(), "ptx_libm_wrapper.cu", 0, nullptr, nullptr);
  if (res != NVRTC_SUCCESS) {
    const std::string msg =
        std::string("PtxLibmModule: nvrtcCreateProgram failed for ") + symbols + ": " + nvrtcGetErrorString(res);
    THROW_EXCEPTION(msg.c_str());
  }
  res = nvrtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());
  if (res != NVRTC_SUCCESS) {
    size_t logSize = 0;
    nvrtcGetProgramLogSize(prog, &logSize);
    std::string log;
    if (logSize > 1) {
      log.resize(logSize);
      nvrtcGetProgramLog(prog, &log[0]);
    }
    nvrtcDestroyProgram(&prog);
    const std::string msg = std::string("PtxLibmModule: nvrtcCompileProgram failed for ") + symbols +
                             " targeting " + arch + ": " + nvrtcGetErrorString(res) + "; log: " + log;
    THROW_EXCEPTION(msg.c_str());
  }

  size_t ptxSize = 0;
  res = nvrtcGetPTXSize(prog, &ptxSize);
  std::string ptxText;
  if (res == NVRTC_SUCCESS && ptxSize > 0) {
    ptxText.resize(ptxSize);
    res = nvrtcGetPTX(prog, &ptxText[0]);
  }
  nvrtcDestroyProgram(&prog);
  if (res != NVRTC_SUCCESS || ptxSize == 0) {
    const std::string msg =
        std::string("PtxLibmModule: nvrtcGetPTX failed for ") + symbols + ": " + nvrtcGetErrorString(res);
    THROW_EXCEPTION(msg.c_str());
  }
  // nvrtcGetPTXSize's reported size includes NVRTC's own trailing NUL.
  if (!ptxText.empty() && ptxText.back() == '\0') ptxText.pop_back();
  JitArtifactDiskCache::store(artifactRequest, std::vector<char>(ptxText.begin(), ptxText.end()));
  return ptxText;
}

// One cached unit per (arch, sorted set of wrapper symbols).
struct CacheKey {
  int smVersion;
  std::string symbols;
  bool operator==(const CacheKey& o) const { return smVersion == o.smVersion && symbols == o.symbols; }
};
struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const {
    return std::hash<std::string>()(k.symbols) ^ (std::hash<int>()(k.smVersion) << 1);
  }
};

std::mutex g_libmCacheMtx;
std::unordered_map<CacheKey, std::string, CacheKeyHash> g_libmCache;

}  // namespace

const PtxLibmFunction& ptxLibmFunctionFor(ExprOp op, bool isDouble) {
  const auto& table = libmTable();
  auto it = table.find(static_cast<int>(op));
  if (it == table.end()) {
    THROW_EXCEPTION("ptxLibmFunctionFor: ExprOp is not libm-backed (kernelspec::exprMathFunction is false)");
    static const PtxLibmFunction dummy;
    return dummy;
  }
  return isDouble ? it->second.second : it->second.first;
}

const std::string& ptxLibmBundleOrThrow(int smVersion, const char* headerIsa,
                                        const std::vector<const PtxLibmFunction*>& fns) {
  if (fns.empty()) THROW_EXCEPTION("ptxLibmBundleOrThrow: a bundle needs at least one libm wrapper");
  // Canonical order: one unit (and one cache entry) per set, whatever order the
  // module's statements first called its members in.
  std::vector<const PtxLibmFunction*> ordered;
  for (const PtxLibmFunction* fn : fns) {
    if (fn == nullptr) THROW_EXCEPTION("ptxLibmBundleOrThrow: null libm wrapper");
    bool seen = false;
    for (const PtxLibmFunction* have : ordered) seen = seen || have->symbol == fn->symbol;
    if (!seen) ordered.push_back(fn);
  }
  std::sort(ordered.begin(), ordered.end(),
            [](const PtxLibmFunction* a, const PtxLibmFunction* b) { return a->symbol < b->symbol; });
  std::string symbols;
  for (const PtxLibmFunction* fn : ordered) symbols += (symbols.empty() ? "" : ",") + fn->symbol;

  const CacheKey key{smVersion, symbols};
  {
    std::lock_guard<std::mutex> lock(g_libmCacheMtx);
    auto it = g_libmCache.find(key);
    if (it != g_libmCache.end()) return it->second;
  }
  const std::string rawPtx = compileWrappersPtx(ordered, symbols);
  std::string stripped = stripNvrtcHeader(rawPtx, symbols);
  checkIsaFloor(stripped, symbols, headerIsa);
  std::lock_guard<std::mutex> lock(g_libmCacheMtx);
  auto result = g_libmCache.emplace(key, std::move(stripped));
  return result.first->second;
}

const std::string& ptxLibmBodyOrThrow(int smVersion, const char* headerIsa, const PtxLibmFunction& fn) {
  return ptxLibmBundleOrThrow(smVersion, headerIsa, std::vector<const PtxLibmFunction*>{&fn});
}

void ptxLibmInvalidateCache() {
  std::lock_guard<std::mutex> lock(g_libmCacheMtx);
  g_libmCache.clear();
}

}  // namespace graph
}  // namespace sd

#endif  // SD_CUDA
