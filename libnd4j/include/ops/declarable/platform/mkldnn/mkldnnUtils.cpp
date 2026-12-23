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
// @author saudet
// @author Yurii Shyrma (iuriish@yahoo.com)
//
#include "mkldnnUtils.h"
#include "mkldnnEltwise.h"

#include <array/DataTypeUtils.h>
#include <dnnl_types.h>
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include <dnnl_threadpool.hpp>
#endif
#include <execution/ThreadPool.h>
#include <execution/Threads.h>
#include <graph/cpu/CpuIslandSupplier.h>
#include <system/Environment.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <graph/LegacyOpTypeCodes.h>
#include <graph/dispatch/EagerDispatch.h>
#include <graph/kernelspec/MatmulEpilogueBinding.h>
#include <graph/kernelspec/MetaOpTable.h>
#include <graph/kernelspec/OneDnnElements.h>
#include <graph/kernelspec/OneDnnNumerics.h>
#include <graph/kernelspec/VendorAdmission.h>
#include <graph/kernelspec/VendorTensorLayout.h>
#include <graph/kernelspec/VendorTensorLayoutSlot.h>
#include <ops/declarable/helpers/convolutions.h>

using namespace dnnl;

#include <system/BackendNamespace.h>

namespace sd {
namespace detail {
int cpuDecodeSpinPoolMaxThreads();
int cpuWideSpinPoolMaxThreads();
bool tryRunCpuDecodeSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
bool tryRunCpuWideSpinTasks(int numTasks, void (*fn)(int, void*), void* ctx);
}  // namespace detail
}  // namespace sd

namespace sd {
SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN
namespace onednnUtils {

//////////////////////////////////////////////////////////////////////
void getDims(NDArray* array, const int rank, dnnl::memory::dims& mklDims) {
  std::vector<int64_t> vDims(rank);
  for (auto i = 0; i < rank; i++) {
    vDims[i] = array->sizeAt(i);
  }
  mklDims = dnnl::memory::dims(vDims);
}
//////////////////////////////////////////////////////////////////////
dnnl::memory::format_tag getFormat(NDArray& arr) {
  dnnl::memory::format_tag result;

  switch (arr.rankOf()) {
    case 1:
      result = dnnl::memory::format_tag::a;
      break;
    case 2:
      result = arr.ordering() == 'c' ? dnnl::memory::format_tag::ab : dnnl::memory::format_tag::ba;
      break;
    case 3:
      result = arr.ordering() == 'c' ? dnnl::memory::format_tag::abc : dnnl::memory::format_tag::cba;
      break;
    case 4:
      result = dnnl::memory::format_tag::abcd;
      break;
    case 5:
      result = dnnl::memory::format_tag::abcde;
      break;
    case 6:
      result = dnnl::memory::format_tag::abcdef;
      break;
    case 7:
      result = dnnl::memory::format_tag::abcdefg;
      break;
    case 8:
      result = dnnl::memory::format_tag::abcdefgh;
      break;
    case 9:
      result = dnnl::memory::format_tag::abcdefghi;
      break;
    case 10:
      result = dnnl::memory::format_tag::abcdefghij;
      break;
    case 11:
      result = dnnl::memory::format_tag::abcdefghijk;
      break;
    case 12:
      result = dnnl::memory::format_tag::abcdefghijkl;
      break;
    default:
      // DNNL_MAX_NDIMS is 12: every capability() rejects a rank outside [1, DNNL_MAX_NDIMS] before a
      // descriptor is built, so reaching here is a defect.
      THROW_EXCEPTION(("MKLDNN getFormat: rank " + std::to_string(arr.rankOf()) +
                       " is outside oneDNN's [1, DNNL_MAX_NDIMS] plain formats").c_str());
  }

  return result;
}

//////////////////////////////////////////////////////////////////////
// The view is described by the one central VendorTensorLayout. Permuted /
// sliced VIEWS keep their original ordering flag but carry non-canonical
// strides -- for those the oneDNN memory descriptor MUST get explicit
// strides, or oneDNN silently reads the buffer as if it were dense (softmax
// over a permuted view normalizing the wrong element groups). getFormat's tag
// describes a dense array in its own ordering for rank <= 3 and a dense C
// array for rank > 3; anything else gets explicit vendorStrides (size-1 axes
// normalized per the layout's size-1-axis rule, so the descriptor matches
// what oneDNN itself derives from a tag for the same dense layout).
void setBlockStrides(NDArray& array, dnnl::memory::desc& mklMd, const std::vector<int>& permut) {
  const kernelspec::VendorTensorLayout layout = kernelspec::vendorTensorLayoutOf(array);
  if ((array.rankOf() > 3 && array.ordering() == 'f') || !permut.empty() || !layout.isDenseOwnOrder()) {
    // OneDNN 3.x: create new memory descriptor with explicit strides
    dnnl::memory::dims dims = mklMd.get_dims();
    dnnl::memory::data_type dtype = mklMd.get_data_type();

    // Build strides vector
    dnnl::memory::dims strides(array.rankOf());
    if (permut.empty()) {
      for (auto i = 0; i < array.rankOf(); ++i) {
        strides[i] = layout.vendorStrides[i];
      }
    } else {
      if (static_cast<size_t>(array.rankOf()) != permut.size())
        THROW_EXCEPTION("mkldnnUtils::setBlockStrides: size of permut vector is not equal to array rank !");
      for (auto i = 0; i < array.rankOf(); ++i) {
        strides[i] = layout.vendorStrides[permut[i]];
      }
    }

    // Create new memory descriptor with strides
    mklMd = dnnl::memory::desc(dims, dtype, strides);
  }
}
////////////////////////////////////////////////////////////////////////////////////////////////
dnnl::memory loadDataToMklStream(NDArray& array, const dnnl::engine& engine, const dnnl::stream& stream,
                                 const dnnl::memory::desc& user_md, const dnnl::memory::desc& primitive_md,
                                 dnnl::memory& arg, std::string* trace) {
  auto user_mem = dnnl::memory(user_md, engine, const_cast<NDArray&>(array).buffer());
  const bool bReorder = primitive_md != user_mem.get_desc();
  auto mkl_mem = bReorder ? dnnl::memory(primitive_md, engine) : user_mem;
  if (bReorder) {
    // The primitive descriptor dnnl::reorder(user_mem, mkl_mem, attr) builds, made explicit so a traced call can
    // record the implementation oneDNN chose.
    dnnl::reorder::primitive_desc pd(user_mem, mkl_mem, kernelspec::oneDnnStrictAttr());
    if (trace != nullptr)
      appendOneDnnTraceStep(*trace, "load", pd.impl_info_str(), oneDnnMdText(user_mem.get_desc()), mkl_mem.get_desc());
    dnnl::reorder(pd).execute(stream, user_mem, mkl_mem);
  }
  arg = mkl_mem;
  return user_mem;
}

//////////////////////////////////////////////////////////////////////
std::string oneDnnMdText(const dnnl::memory::desc& md) {
  const char* type = "other";
  switch (md.get_data_type()) {
    case dnnl::memory::data_type::u8:
      type = "u8";
      break;
    case dnnl::memory::data_type::s8:
      type = "s8";
      break;
    case dnnl::memory::data_type::s32:
      type = "s32";
      break;
    case dnnl::memory::data_type::f16:
      type = "f16";
      break;
    case dnnl::memory::data_type::bf16:
      type = "bf16";
      break;
    case dnnl::memory::data_type::f32:
      type = "f32";
      break;
    case dnnl::memory::data_type::f64:
      type = "f64";
      break;
    default:
      break;
  }
  std::string text;
  const dnnl::memory::dims dims = md.get_dims();
  const dnnl::memory::dims strides = md.get_strides();
  for (size_t i = 0; i < dims.size(); ++i) text += (i == 0 ? "" : "x") + std::to_string(dims[i]);
  text += "/";
  for (size_t i = 0; i < strides.size(); ++i) text += (i == 0 ? "" : ",") + std::to_string(strides[i]);
  return text + "/" + type;
}

//////////////////////////////////////////////////////////////////////
void appendOneDnnTraceStep(std::string& trace, const std::string& step, const char* impl, const std::string& source,
                           const dnnl::memory::desc& target) {
  if (!trace.empty()) trace += ";";
  trace += step + ":" + (impl != nullptr ? impl : "?") + "[" + source + "->" + oneDnnMdText(target) + "]";
}

//////////////////////////////////////////////////////////////////////////
void getONEDNNMemoryDescLrn(NDArray* src, NDArray* diff_src, NDArray* dst,
                            dnnl::memory::desc* lrn_src_md, dnnl::memory::desc* lrn_diff_src_md,
                            dnnl::memory::desc* lrn_dst_md, dnnl::memory::desc* user_src_md,
                            dnnl::memory::desc* user_diff_src_md, dnnl::memory::desc* user_dst_md, int axis) {
  const sd::LongType* shape = src->shapeInfo();
  long rank = shape[0];
  long dim1 = axis;  // MKL-DNN supports only 1 axis, which has to be the "channel" one
  long dim2 = axis >= 2 ? 1 : 2;
  long dim3 = axis >= 3 ? 2 : 3;
  dnnl::memory::dims lrn_src_tz = {(int)shape[1], (int)shape[dim1 + 1], rank > 2 ? (int)shape[dim2 + 1] : 1,
                                   rank > 3 ? (int)shape[dim3 + 1] : 1};

  // Every descriptor takes the storage type of the operands (one type: the LRN rows bind one storage).
  NDArray* typed = src != nullptr ? src : (diff_src != nullptr ? diff_src : dst);
  auto type = storageType(typed->dataType());
  auto format = axis == 1 ? dnnl::memory::format_tag::nchw : dnnl::memory::format_tag::nhwc;
  auto supposed_to_be_any_format = format;  // doesn't work with "any"

  if (src != nullptr && src->buffer() != nullptr && lrn_src_md != nullptr) {
    *lrn_src_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims src_strides = {
      src->stridesOf()[0],
      src->stridesOf()[dim1],
      rank > 2 ? src->stridesOf()[dim2] : 1,
      rank > 3 ? src->stridesOf()[dim3] : 1
    };
    *user_src_md = dnnl::memory::desc({lrn_src_tz}, type, src_strides);
  }

  if (diff_src != nullptr && diff_src->buffer() != nullptr && lrn_diff_src_md != nullptr) {
    *lrn_diff_src_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims diff_src_strides = {
      diff_src->stridesOf()[0],
      diff_src->stridesOf()[dim1],
      rank > 2 ? diff_src->stridesOf()[dim2] : 1,
      rank > 3 ? diff_src->stridesOf()[dim3] : 1
    };
    *user_diff_src_md = dnnl::memory::desc({lrn_src_tz}, type, diff_src_strides);
  }

  if (dst != nullptr && dst->buffer() != nullptr && lrn_dst_md != nullptr) {
    *lrn_dst_md = dnnl::memory::desc({lrn_src_tz}, type, supposed_to_be_any_format);
    // OneDNN 3.x: use strides-based memory descriptor constructor
    dnnl::memory::dims dst_strides = {
      dst->stridesOf()[0],
      dst->stridesOf()[dim1],
      rank > 2 ? dst->stridesOf()[dim2] : 1,
      rank > 3 ? dst->stridesOf()[dim3] : 1
    };
    *user_dst_md = dnnl::memory::desc({lrn_src_tz}, type, dst_strides);
  }
}

//////////////////////////////////////////////////////////////////////////
namespace {

// The limit an open ElementwiseTeamScope set for the calling thread; 0 when none is open.
thread_local int tl_teamLimit = 0;

int onednnPhysicalCores_() {
  static const int cores = []() -> int {
#if defined(__linux__)
    std::set<int> presentCpus;
    {
      std::ifstream presentFile("/sys/devices/system/cpu/present");
      std::string line;
      if (presentFile.is_open() && std::getline(presentFile, line)) {
        size_t pos = 0;
        while (pos < line.size()) {
          while (pos < line.size() && (line[pos] == ',' || line[pos] == ' ' || line[pos] == '\n' || line[pos] == '\r'))
            ++pos;
          if (pos >= line.size()) break;
          size_t end = line.find(',', pos);
          std::string tok = line.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
          size_t dash = tok.find('-');
          try {
            if (dash == std::string::npos) {
              presentCpus.insert(std::stoi(tok));
            } else {
              int lo = std::stoi(tok.substr(0, dash));
              int hi = std::stoi(tok.substr(dash + 1));
              for (int c = lo; c <= hi; ++c) presentCpus.insert(c);
            }
          } catch (...) {
          }
          if (end == std::string::npos) break;
          pos = end + 1;
        }
      }
    }
    if (presentCpus.empty()) {
      const unsigned hc = std::thread::hardware_concurrency();
      const int maxCpu = std::max(32, static_cast<int>(hc) * 2);
      for (int cpu = 0; cpu < maxCpu; ++cpu) presentCpus.insert(cpu);
    }
    std::set<std::pair<int, int>> uniqueCores;
    for (int cpu : presentCpus) {
      std::ifstream pkgFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
      std::ifstream coreFile("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
      if (!pkgFile.is_open() || !coreFile.is_open()) continue;
      int pkg = 0, core = 0;
      if ((pkgFile >> pkg) && (coreFile >> core)) {
        uniqueCores.insert({pkg, core});
      }
    }
    if (!uniqueCores.empty()) return static_cast<int>(uniqueCores.size());
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<int>(hc) : 1;
  }();
  return cores;
}

int configuredTeam() {
  int limit = std::min(Environment::getInstance().maxMasterThreads(),
                       samediff::ThreadPool::getInstance().teamLimit());
  static const bool allowSmt = []() {
    const char* env = std::getenv("SD_ALLOW_SMT_ONEDNN");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
  }();
  if (!allowSmt) {
    limit = std::min(limit, onednnPhysicalCores_());
  }
  return std::max(1, limit);
}

#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL

// True while this thread runs closures oneDNN handed to the pool below.
thread_local bool tl_inTeam = false;

// Every closure oneDNN hands the pool runs with FTZ/DAZ clear on the thread that runs it: the JIT never writes MXCSR
// and follows the thread's floating-point environment (oneDNN 3.8.1 doc/programming_model/data_types.md), so a
// subnormal is native's gradual underflow whichever worker -- or the calling thread -- takes the share, whatever
// state that thread carried in.
void runShare(const std::function<void(int, int)>& fn, int begin, int end, int n) {
  const graph::CpuIslandNativeMathScope nativeMath;
  struct Member {
    bool previous;
    Member() : previous(tl_inTeam) { tl_inTeam = true; }
    ~Member() { tl_inTeam = previous; }
  } member;
  for (int i = begin; i < end; ++i) fn(i, n);
}

// oneDNN built with DNNL_CPU_RUNTIME=THREADPOOL opens no parallel region of its own: it asks
// the stream's threadpool how many threads to split work for (get_num_threads), then hands it
// that many closures (parallel_for). This one runs them on samediff::ThreadPool, so oneDNN
// shares libnd4j's workers and takes its thread count from Environment.
class WorkerPoolThreadpool final : public dnnl::threadpool_interop::threadpool_iface {
 public:
  int get_num_threads() const override {
    return tl_teamLimit > 0 ? std::min(configuredTeam(), tl_teamLimit) : configuredTeam();
  }

  // oneDNN runs a nested parallel call sequentially when this is true.
  bool get_in_parallel() const override { return tl_inTeam; }

  // Synchronous: parallel_for returns after every closure has run.
  uint64_t get_flags() const override { return 0; }

  void parallel_for(int n, const std::function<void(int, int)>& fn) override {
    if (n <= 0) return;
    const int team = std::min(n, get_num_threads());
    if (team <= 1) {
      runShare(fn, 0, n, n);
      return;
    }
    // Fast zero-futex dispatch on the shared physical-core spin pool (<=8 workers stay in the 4+4
    // decode tier; wider teams up to cpuWideSpinPoolMaxThreads() wake all physical cores across
    // both CCDs with ~0.5us wake latency and auto-park after 500us idle).
    if (!tl_inTeam && team <= sd::detail::cpuWideSpinPoolMaxThreads()) {
      struct OneDnnSpinCtx {
        const std::function<void(int, int)>* fn;
        int n;
        int team;
        std::mutex excMtx;
        std::exception_ptr firstExc;
      };
      OneDnnSpinCtx sctx{&fn, n, team, {}, nullptr};
      auto spinTask = [](int member, void* raw) {
        auto* c = static_cast<OneDnnSpinCtx*>(raw);
        const int begin = static_cast<int>(static_cast<LongType>(member) * c->n / c->team);
        const int end = static_cast<int>(static_cast<LongType>(member + 1) * c->n / c->team);
        if (begin >= end) return;
        try {
          runShare(*c->fn, begin, end, c->n);
        } catch (...) {
          std::lock_guard<std::mutex> lk(c->excMtx);
          if (c->firstExc == nullptr) c->firstExc = std::current_exception();
        }
      };
      const bool ranSpin = (team <= sd::detail::cpuDecodeSpinPoolMaxThreads())
          ? sd::detail::tryRunCpuDecodeSpinTasks(team, spinTask, &sctx)
          : sd::detail::tryRunCpuWideSpinTasks(team, spinTask, &sctx);
      if (ranSpin) {
        if (sctx.firstExc != nullptr) std::rethrow_exception(sctx.firstExc);
        return;
      }
    }
    // n is oneDNN's split of the work, which a primitive may have fixed when it was created;
    // the team is this thread's own limit. Workers beside the calling thread: as many of the
    // team as the pool has free now (another thread's team may hold the rest). Every closure
    // runs either way: each member takes a contiguous share of the n indices, the calling
    // thread the last one.
    int workers = 0;
    samediff::Ticket* ticket = samediff::ThreadPool::getInstance().tryAcquireTeam(team, workers);
    const int members = workers + 1;
    const auto shareBegin = [n, members](int member) {
      return static_cast<int>(static_cast<LongType>(member) * n / members);
    };
    for (int member = 0; member < workers; ++member) {
      const int begin = shareBegin(member);
      const int end = shareBegin(member + 1);
      ticket->enqueue(static_cast<uint32_t>(member), static_cast<uint32_t>(members),
                      [&fn, begin, end, n](LongType, LongType) { runShare(fn, begin, end, n); });
    }
    // The workers hold a reference to fn: they are joined before this frame unwinds.
    try {
      runShare(fn, shareBegin(workers), n, n);
    } catch (...) {
      if (ticket != nullptr) ticket->waitAndRelease();
      throw;
    }
    if (ticket != nullptr) ticket->waitAndRelease();
  }
};

WorkerPoolThreadpool g_workerPoolThreadpool;

#endif

// oneDNN assumes a thread count when a primitive is created, outside any stream; under the
// THREADPOOL runtime that is a thread-local it defaults from the machine. Keep it at the team
// executions will get.
void syncCreationConcurrency() {
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
  const int team = configuredTeam();
  thread_local int tl_lastCreationConcurrency = -1;
  if (team != tl_lastCreationConcurrency) {
    dnnl_threadpool_interop_set_max_concurrency(team);
    tl_lastCreationConcurrency = team;
  }
#endif
}

}  // namespace

ElementwiseTeamScope::ElementwiseTeamScope(LongType elements) : _previousLimit(tl_teamLimit) {
  // Small tensors (<= 16384 elements) run inline on 1 thread; medium tensors (16K..32K) use up to
  // 4 zero-futex spin workers; larger tensors scale via ThreadsHelper on the physical-core team.
  if (elements <= 16384) {
    tl_teamLimit = 1;
  } else if (elements <= 32768) {
    tl_teamLimit = std::min(4, configuredTeam());
  } else {
    tl_teamLimit = samediff::ThreadsHelper::numberOfThreads(
        configuredTeam(), static_cast<uint64_t>(std::max<LongType>(elements, 0)));
  }
}

ElementwiseTeamScope::~ElementwiseTeamScope() { tl_teamLimit = _previousLimit; }

//////////////////////////////////////////////////////////////////////////
dnnl::engine& getEngine(void* ptr) {
  static std::once_flag cacheInitFlag;
  std::call_once(cacheInitFlag, []() {
    // Respect explicit ONEDNN_PRIMITIVE_CACHE_CAPACITY / DNNL_PRIMITIVE_CACHE_CAPACITY.
    // Otherwise cap the global primitive cache at 256: hot KernelSpec primitives already live
    // in per-op DelegationArtifactCache instances, while a 2048-entry global cache retains
    // hundreds of stale dynamic-shape JIT VMAs and brgemm descriptors across TTS/audio calls.
    const char* envCap = std::getenv("ONEDNN_PRIMITIVE_CACHE_CAPACITY");
    if (envCap == nullptr || envCap[0] == '\0') envCap = std::getenv("DNNL_PRIMITIVE_CACHE_CAPACITY");
    if (envCap == nullptr || envCap[0] == '\0') {
      dnnl::set_primitive_cache_capacity(256);
    }
  });
  syncCreationConcurrency();
  auto eng = reinterpret_cast<dnnl::engine*>(ptr);
  return *eng;
}

//////////////////////////////////////////////////////////////////////////
dnnl::stream& threadStream() {
  // dnnl::stream is a reference-counted vendor handle held by value; an
  // empty (default-constructed) handle means this thread has not created
  // one yet. One in-order stream per thread per engine (ADR-0155 Section 5),
  // built lazily on the one shared LaunchContext engine every oneDNN helper
  // uses (getEngine above). Sequential primitives on one thread replay
  // correctly on a reused in-order stream; this centralizes ownership only,
  // not host/device synchronization (callers still call stream.wait()).
  static thread_local dnnl::stream tls_onednn_thread_stream;
  if (!tls_onednn_thread_stream) {
    dnnl::engine& engine = getEngine(LaunchContext::defaultContext()->engine());
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_THREADPOOL
    tls_onednn_thread_stream = dnnl::threadpool_interop::make_stream(engine, &g_workerPoolThreadpool);
#else
    tls_onednn_thread_stream = dnnl::stream(engine);
#endif
  }
  syncCreationConcurrency();
  return tls_onednn_thread_stream;
}

void checkPoolingONEDNN(Requirements& reqs, const kernelspec::ConvolutionContract& contract, sd::NDArray* in,
                        sd::NDArray* out) {
  // replicate OneDNN check that was added since v1.8
  // https://github.com/oneapi-src/oneDNN/blob/master/src/common/pooling.cpp#L108-L110
  // if (str < 1 || dil < 0 || pad_l < 0 || pad_r + str < 0) return invalid_arguments;
  //
  // kernel/stride/dilation/padBefore/isNCHW are no longer decoded here -- `contract` is the
  // one central kernelspec decode (ConvolutionContract.h) every compiled lane shares; this
  // function only re-applies oneDNN's own additional admission rule on top of it. Callers
  // only invoke this once `contract.supported()` is already true (mirrors the old `if (req)`
  // guard), so `contract.rank` always reflects `in`'s real rank here.
  const int isNCHW = contract.isNCHW ? 1 : 0;
  if (contract.rank == kernelspec::ConvSpatialRank::RANK_3D) {
    // pooling 3D: kernel/stride/dilation/padBefore index 0=D, 1=H, 2=W (ConvolutionContract.h)
    const sd::LongType kD = contract.kernel[0], kH = contract.kernel[1], kW = contract.kernel[2];
    const sd::LongType sD = contract.stride[0], sH = contract.stride[1], sW = contract.stride[2];
    const sd::LongType dD = contract.dilation[0], dH = contract.dilation[1], dW = contract.dilation[2];
    const sd::LongType pD = contract.padBefore[0], pH = contract.padBefore[1], pW = contract.padBefore[2];
    reqs.expectEq(makeInfoVariable(in->rankOf(), RANK_MSG_INPUT0), 5) &&
        // stride >=1
        reqs.expectGreaterEq(makeInfoVariable(sD, "strides#Depth"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sH, "strides#Height"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sW, "strides#Width"), 1) &&
        // dilation >=0
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Depth"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dH, "dilation#Height"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Width"), 0);
    if (reqs) {
      sd::LongType bS, iC, iD, iH, iW, oC, oD, oH,
          oW;  // batch size, input channels, input depth/height/width, output channels, output depth/height/width;
      sd::LongType indIOioC, indIOioD, indWoC, indWiC, indWkD;  // corresponding indexes
      ops::ConvolutionUtils::getSizesAndIndexesConv3d(isNCHW, 0, *in, *out, bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC,
                                                      indIOioD, indWiC, indWoC, indWkD);

      // pad_l >=0
      // pad_r + stride must be computed from the EFFECTIVE (dilated) kernel size, matching
      // what onednnPrimitives.cpp's poolGeometry actually builds the primitive descriptor with --
      // otherwise this admission check validates a different padding_r than the one that
      // will really be used whenever dilation > 1.
      const sd::LongType eKD = (kD - 1) * dD + 1;
      const sd::LongType eKH = (kH - 1) * dH + 1;
      const sd::LongType eKW = (kW - 1) * dW + 1;
      reqs.expectGreaterEq(makeInfoVariable(pD, "padding_l#Depth"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pH, "padding_l#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pW, "padding_l#Width"), 0) &&
          // pad_r+ stride
          reqs.expectGreaterEq(makeInfoVariable(((oD - 1) * sD - iD + eKD - pD) + sD, "padding_r#Depth + stride#Depth"),
                               0) &&
          reqs.expectGreaterEq(
              makeInfoVariable(((oH - 1) * sH - iH + eKH - pH) + sH, "padding_r#Height + stride#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(((oW - 1) * sW - iW + eKW - pW) + sW, "padding_r#Width + stride#Width"),
                               0);
    }
  } else {
    // pooling 2D: kernel/stride/dilation/padBefore index 0=H, 1=W (ConvolutionContract.h)
    const sd::LongType kH = contract.kernel[0], kW = contract.kernel[1];
    const sd::LongType sH = contract.stride[0], sW = contract.stride[1];
    const sd::LongType dH = contract.dilation[0], dW = contract.dilation[1];
    const sd::LongType pH = contract.padBefore[0], pW = contract.padBefore[1];
    reqs.expectEq(makeInfoVariable(in->rankOf(), RANK_MSG_INPUT0), 4) &&
        // stride >=1
        reqs.expectGreaterEq(makeInfoVariable(sH, "strides#Height"), 1) &&
        reqs.expectGreaterEq(makeInfoVariable(sW, "strides#Width"), 1) &&
        // dilation >=0
        reqs.expectGreaterEq(makeInfoVariable(dH, "dilation#Height"), 0) &&
        reqs.expectGreaterEq(makeInfoVariable(dW, "dilation#Width"), 0);
    if (reqs) {
      sd::LongType bS, iC, iD, iH, iW, oC, oD, oH, oW, indIOioC, indIiH, indWoC, indWiC, indWkH, indOoH;
      ops::ConvolutionUtils::getSizesAndIndexesConv2d(isNCHW, 0, *in, *out, bS, iC, iH, iW, oC, oH, oW, indIOioC, indIiH,
                                                      indWiC, indWoC, indWkH, indOoH);
      // pad_l >=0
      // pad_r + stride from the EFFECTIVE (dilated) kernel size -- see the 3D branch above
      // for rationale; keeps this admission check consistent with the real primitive build.
      const sd::LongType eKH = (kH - 1) * dH + 1;
      const sd::LongType eKW = (kW - 1) * dW + 1;
      reqs.expectGreaterEq(makeInfoVariable(pH, "padding_l#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(pW, "padding_l#Width"), 0) &&
          // pad_r+ stride
          reqs.expectGreaterEq(
              makeInfoVariable(((oH - 1) * sH - iH + eKH - pH) + sH, "padding_r#Height + stride#Height"), 0) &&
          reqs.expectGreaterEq(makeInfoVariable(((oW - 1) * sW - iW + eKW - pW) + sW, "padding_r#Width + stride#Width"),
                               0);
    }
  }
  return;
}

//////////////////////////////////////////////////////////////////////
kernelspec::ConvolutionContract onednnConvolutionContract(sd::graph::Context& block, sd::LongType opHash,
                                                           sd::NDArray* output) {
  return kernelspec::describeEagerConvolutionContract(opHash, block, output);
}

// Defined below, next to kOnednnActivationTable: the epilogueActivationBit() mask of that table's
// fusibleAsEpilogue rows. It is declared here because the table lives next to onednnActivationAlgorithm,
// further down this file.
static uint32_t onednnFusibleActivationMask();

// The bias and activation a oneDNN matmul or eltwise primitive applies itself: the region's own
// CONTRACT_EPILOGUE/1 members and the standalone activation rows are admitted against this profile.
// There is no residual stage; a region's own epilogue carries none.
const kernelspec::EpilogueConsumerProfile& onednnEpilogueProfile() {
  static const kernelspec::EpilogueConsumerProfile profile = [] {
    kernelspec::EpilogueConsumerProfile p;
    p.consumer = "oneDNN post-ops";
    p.bias = true;
    // Derived from kOnednnActivationTable: each row's own fusibleAsEpilogue flag (RELU, GELU_SIGMOID,
    // SILU, CLAMP, LEAKY_RELU, SIGMOID, TANH, GELU_TANH).
    p.activations = onednnFusibleActivationMask();
    // The matmul applies none of these as a dnnl post-op: OneDnnMatmulPrimitive runs the activation as the
    // standalone eltwise over its stored result, with that row's native fix-up (fuse-only-if-exact), so each
    // activation keeps the standalone row's approximate-transcendental permission.
    p.approximateActivations = p.activations & onednnApproximateActivationMask();
    p.appliesAfterLinear = false;
    // FLOAT32, plus HALF / BFLOAT16 where oneDNN's has_data_type_support admits them (post-ops ride
    // the forward matmul / eltwise primitive): the one kernelspec::oneDnnIsaHalfTypes list the matmul
    // rows are registered over, so the profile advertises no storage dtype its primitive declines.
    p.storage = kernelspec::oneDnnIsaHalfTypes({DataType::FLOAT32}, kernelspec::OneDnnTypeCheck::DATA_TYPE);
    // No storage-rounding relaxation: oneDNN's matmul adds the bias once in the f32 accumulator, which is not
    // native for a HALF / BFLOAT16 epilogue that stores the product or rounds a member to storage. Such a region
    // resolves to its bare contraction plus the central storage-precision epilogue (ADR-0159 §3w;
    // RowDispatch.cpp's resolveProgramRegionMapping), so the bias only ever fuses where the roundings are the
    // identity (FLOAT32 storage). The activation is never a dnnl post-op (OneDnnMatmulPrimitive::runActivation).
    p.activationPick.primitive = "oneDNN eltwise_relu(alpha=0)";
    p.activationPick.nan = kernelspec::VendorPickRule::RETURNS_SECOND_SLOT;
    p.activationPick.tie = kernelspec::VendorPickRule::RETURNS_SECOND_SLOT;
    // eltwise_clip: max(s, lo) then min(., hi); the reference and jit kernels
    // agree that NaN gives lo, but not on a +0/-0 tie at hi.
    p.clampPick.primitive = "oneDNN eltwise_clip";
    p.clampPick.nan = kernelspec::VendorPickRule::UNSPECIFIED;
    p.clampPick.tie = kernelspec::VendorPickRule::UNSPECIFIED;
    p.clampNan = kernelspec::EpilogueClampNaN::LOW_BOUND;
    // No activationParameters check: eltwise_relu(alpha) computes x > 0 ? x : alpha * x, native's leaky
    // relu for every alpha (a signed-zero or non-finite-alpha edge is a reported difference).
    return p;
  }();
  return profile;
}

//////////////////////////////////////////////////////////////////////
// ADR-0159 B6 item 5: THE one oneDNN (spatial rank, channelsFirst) -> tag
// table (VendorLayoutMap.h's vendorRankLayoutTag engine). Replaces the
// independent copies this same ncw/nchw/ncdhw-vs-nwc/nhwc/ndhwc split had in
// onednnConvolution.cpp's own dataFormatTag and onednnPrimitives.cpp's
// poolGeometry.
dnnl::memory::format_tag onednnDataFormatTag(int spatialRank, bool channelsFirst) {
  static constexpr kernelspec::VendorRankLayoutTags<dnnl::memory::format_tag> kTags{
      /*channelsFirst1D=*/dnnl::memory::format_tag::ncw,   /*channelsLast1D=*/dnnl::memory::format_tag::nwc,
      /*channelsFirst2D=*/dnnl::memory::format_tag::nchw,  /*channelsLast2D=*/dnnl::memory::format_tag::nhwc,
      /*channelsFirst3D=*/dnnl::memory::format_tag::ncdhw, /*channelsLast3D=*/dnnl::memory::format_tag::ndhwc};
  return kernelspec::vendorRankLayoutTag(kTags, spatialRank, channelsFirst);
}

//////////////////////////////////////////////////////////////////////
// ADR-0159 B6 item 4: THE one oneDNN activation-enum translation table
// (kernelspec::VendorActivationRow<dnnl::algorithm>, VendorActivationMap.h),
// replacing the switch this function used to keep. Every row below is
// transcribed verbatim from that switch (same algorithm, same alpha/beta
// rule, same fixed constants, same SOFTSIGN/THRESHOLDED_RELU/NONE omission
// -- a table miss falls through to the identical THROW_EXCEPTION), so this
// is a dispatch-mechanism change only, not a behavior change. `fusibleAsEpilogue`
// marks exactly the 8-activation set onednnEpilogueProfile() admits.
using OnednnActivationRule = kernelspec::VendorActivationParamRule;
// forward/backward dtype-coverage masks: the storage types oneDNN's eltwise kernel computes for the
// activation in that direction (kWide: FLOAT32, BFLOAT16, HALF; 0: no single vendor primitive in
// that direction). onednnPrimitives.cpp's ELEMENTWISE/1 and ACTIVATION_GRADIENT admission switches
// and onednnOps.cpp's row registration read them. NOT a replacement for the runtime ISA gate
// (oneDnnIsaComputes / isSupportedEltwiseType): which 16-bit types this CPU computes is a dynamic
// fact the table cannot record. A mask is never a numerics claim: a storage type's distance from
// the native functor is the vendor's accuracy, a parity-test tolerance, never a narrower mask.
static constexpr uint8_t kF32 = kernelspec::VENDOR_ACTIVATION_DTYPE_F32;
static constexpr uint8_t kWide = kernelspec::VENDOR_ACTIVATION_DTYPE_F32 | kernelspec::VENDOR_ACTIVATION_DTYPE_BF16 |
                                 kernelspec::VENDOR_ACTIVATION_DTYPE_HALF;
// Short local aliases for the scoped bool-column enums (VendorActivationMap.h, coordinator
// review): a stray true/false literal can no longer silently land in the wrong column -- a
// misordered row now fails to compile instead of only shifting values one slot, the exact bug a
// positional `false`/`true`/`0`/`0` run allowed before.
using EF = kernelspec::EpilogueFusible;
static constexpr kernelspec::VendorActivationRow<dnnl::algorithm> kOnednnActivationTable[] = {
    // RELU, GELU_SIGMOID, SILU, CLAMP, LEAKY_RELU, SIGMOID, TANH, GELU_TANH: fused epilogue members
    // (onednnEpilogueProfile's own bitmask), matching exactly.
    {kernelspec::EpilogueActivation::RELU, dnnl::algorithm::eltwise_relu, OnednnActivationRule::FIXED, 0.0, 0.0,
     EF::YES, /*forward=*/kWide, /*backward=*/kWide},
    // swish(k, x) = x * sigmoid(k * x): k = 1.702f (gelu) or 1 (silu), read from activationScale either way.
    // Backward is eltwise_swish's own eltwise_backward at the same k, d/dx [x * sigmoid(k * x)]: the
    // derivative classifyActivationGradientBody recognises for fused_gelu_bp / silu_bp, carrying k in
    // activationScale exactly as the forward classification does.
    {kernelspec::EpilogueActivation::GELU_SIGMOID, dnnl::algorithm::eltwise_swish, OnednnActivationRule::SCALE, 0.0,
     0.0, EF::YES, kWide, kWide},
    {kernelspec::EpilogueActivation::SILU, dnnl::algorithm::eltwise_swish, OnednnActivationRule::SCALE, 0.0, 0.0,
     EF::YES, kWide, kWide},
    // swish(beta, x) = x * sigmoid(beta * x), generic runtime beta (ADR-0159 G18 part 3):
    // the same eltwise_swish algorithm GELU_SIGMOID/SILU above use, now reading offered.activationAlpha
    // (ALPHA rule) instead of a SCALE-rule fixed-shape constant -- SWISH's own classification
    // (EpilogueDescriptor.cpp) sets activationAlpha, never activationScale, so the two never collide.
    // Standalone-only (EpilogueDescriptor.cpp's epilogueFamily() returns NONE for SWISH): no
    // onednnEpilogueProfile bit, same as MISH/SOFTPLUS/HARD_SIGMOID below. Forward-only: the gradient
    // classifier recognises no generic-beta swish derivative.
    {kernelspec::EpilogueActivation::SWISH, dnnl::algorithm::eltwise_swish, OnednnActivationRule::ALPHA, 0.0, 0.0,
     EF::NO, kWide, 0},
    {kernelspec::EpilogueActivation::CLAMP, dnnl::algorithm::eltwise_clip, OnednnActivationRule::CLAMP, 0.0, 0.0,
     EF::YES, kWide, kWide},
    {kernelspec::EpilogueActivation::LEAKY_RELU, dnnl::algorithm::eltwise_relu, OnednnActivationRule::ALPHA, 0.0, 0.0,
     EF::YES, kWide, kWide},
    // SIGMOID / TANH: eltwise_logistic / eltwise_tanh, standalone and as a post-op; backward is the
    // same algorithm's eltwise_backward from x (sigmoid_bp / tanh_bp).
    {kernelspec::EpilogueActivation::SIGMOID, dnnl::algorithm::eltwise_logistic, OnednnActivationRule::FIXED, 0.0,
     0.0, EF::YES, kWide, kWide},
    {kernelspec::EpilogueActivation::TANH, dnnl::algorithm::eltwise_tanh, OnednnActivationRule::FIXED, 0.0, 0.0,
     EF::YES, kWide, kWide},
    // Forward-only: the gradient classifier recognises no tanh-approximated gelu derivative.
    {kernelspec::EpilogueActivation::GELU_TANH, dnnl::algorithm::eltwise_gelu_tanh, OnednnActivationRule::FIXED, 0.0,
     0.0, EF::YES, kWide, 0},
    // ELU, HARD_SWISH, GELU_ERF: not declared fusible (onednnEpilogueProfile's own doc comment --
    // oneDNN's elu computes alpha*(exp(x)-1) not native's expm1; no native row computes hardswish
    // or the erf gelu), but still have a standalone eltwise mapping. ELU is WIDE both directions
    // (isSupportedEltwiseType+floatStorageScanCompiled, ISA-gated same as CLAMP); HARD_SWISH/
    // GELU_ERF have no ELEMENTWISE/1 row at all (mask 0 both ways).
    {kernelspec::EpilogueActivation::ELU, dnnl::algorithm::eltwise_elu, OnednnActivationRule::ALPHA, 0.0, 0.0,
     EF::NO, kWide, kWide},
    // x * max(0, min(1, alpha*x + beta)) with alpha 1/6, beta 1/2.
    {kernelspec::EpilogueActivation::HARD_SWISH, dnnl::algorithm::eltwise_hardswish, OnednnActivationRule::FIXED,
     1.0 / 6.0, 0.5, EF::NO, 0, 0},
    {kernelspec::EpilogueActivation::GELU_ERF, dnnl::algorithm::eltwise_gelu_erf, OnednnActivationRule::FIXED, 0.0,
     0.0, EF::NO, 0, 0},
    // EXP/MISH/LOG_SIGMOID/SOFTPLUS/HARD_SIGMOID: standalone-only (ADR-0155 Section 9 item 5 /
    // ADR-0159 Section 5 item G3) -- no onednnEpilogueProfile bit, reached only through the
    // ELEMENTWISE/1 standalone executor. EXP/MISH/LOG_SIGMOID have no backward row (the gradient
    // classifier recognises none of their derivatives); SOFTPLUS backward is eltwise_soft_relu's own
    // eltwise_backward at alpha = +1.
    {kernelspec::EpilogueActivation::EXP, dnnl::algorithm::eltwise_exp, OnednnActivationRule::FIXED, 0.0, 0.0,
     EF::NO, kWide, 0},
    {kernelspec::EpilogueActivation::MISH, dnnl::algorithm::eltwise_mish, OnednnActivationRule::FIXED, 0.0, 0.0,
     EF::NO, kWide, 0},
    // log(sigmoid(x)) = -softplus(-x) = (1/alpha) ln(1 + e^(alpha x)) at alpha = -1 (one eltwise_soft_relu pass).
    {kernelspec::EpilogueActivation::LOG_SIGMOID, dnnl::algorithm::eltwise_soft_relu, OnednnActivationRule::FIXED,
     -1.0, 0.0, EF::NO, kWide, 0},
    // The SAME eltwise_soft_relu primitive LOG_SIGMOID uses above, at alpha = +1: softplus(x) exactly.
    {kernelspec::EpilogueActivation::SOFTPLUS, dnnl::algorithm::eltwise_soft_relu, OnednnActivationRule::FIXED, 1.0,
     0.0, EF::NO, kWide, kWide},
    // max(0, min(1, alpha*x + beta)) with alpha/beta the storage-rounded 0.2f/0.5f EpilogueDescriptor.h fixes.
    // HARD_SIGMOID is WIDE both directions (isSupportedEltwiseType+floatStorageScanCompiled).
    {kernelspec::EpilogueActivation::HARD_SIGMOID, dnnl::algorithm::eltwise_hardsigmoid, OnednnActivationRule::FIXED,
     0.2, 0.5, EF::NO, kWide, kWide},
    // SELU, SOFTSIGN, THRESHOLDED_RELU, NONE: deliberately absent. dnnl has no algorithm that computes
    // any of the first three as one kernel, and a vendor row exists only where the vendor has one kernel
    // for the op (ADR-0184; ADR-0159 G9): selu, softsign and thresholdedrelu run natively. NONE has no
    // mapping. A table miss reaches the identical THROW_EXCEPTION below.
};
static constexpr size_t kOnednnActivationTableCount =
    sizeof(kOnednnActivationTable) / sizeof(kOnednnActivationTable[0]);

OnednnEltwiseAlgorithm onednnActivationAlgorithm(const kernelspec::EpilogueDescriptor& activation,
                                                 const char* consumer) {
  const kernelspec::VendorActivationRow<dnnl::algorithm>* row =
      kernelspec::vendorActivationRowOf(kOnednnActivationTable, kOnednnActivationTableCount, activation.activation);
  if (row == nullptr)
    THROW_EXCEPTION((std::string(consumer) + ": epilogue activation " +
                     kernelspec::epilogueActivationName(activation.activation) + " has no oneDNN eltwise mapping")
                        .c_str());
  double param0 = 0.0, param1 = 0.0;
  kernelspec::vendorActivationParams(*row, activation, param0, param1);
  return OnednnEltwiseAlgorithm{row->code, static_cast<float>(param0), static_cast<float>(param1)};
}

bool onednnActivationForwardAllowed(kernelspec::EpilogueActivation activation, sd::DataType type) {
  const kernelspec::VendorActivationRow<dnnl::algorithm>* row =
      kernelspec::vendorActivationRowOf(kOnednnActivationTable, kOnednnActivationTableCount, activation);
  return row != nullptr && kernelspec::vendorActivationDtypeAllowed(row->forwardStorageMask, type);
}

bool onednnActivationBackwardAllowed(kernelspec::EpilogueActivation activation, sd::DataType type) {
  const kernelspec::VendorActivationRow<dnnl::algorithm>* row =
      kernelspec::vendorActivationRowOf(kOnednnActivationTable, kOnednnActivationTableCount, activation);
  return row != nullptr && kernelspec::vendorActivationDtypeAllowed(row->backwardStorageMask, type);
}

// The epilogueActivationBit() mask of every kOnednnActivationTable row with
// fusibleAsEpilogue set: the 8 activations onednnEpilogueProfile() admits as post-ops.
static uint32_t onednnFusibleActivationMask() {
  return kernelspec::vendorFusibleActivationMask(kOnednnActivationTable, kOnednnActivationTableCount);
}

// EXP, MISH, LOG_SIGMOID, GELU_TANH, SILU, GELU_SIGMOID, SWISH, SOFTPLUS and ELU: the activations
// whose standalone rows have always declared approximateTranscendental (ELU evaluates
// alpha * (exp(x) - 1), not native's expm1; mkldnn/elu.cpp). TANH: eltwise_tanh is a polynomial
// measured one ulp from native tanhf at tanh(-1.375f) (mkldnn/tanh.cpp). SIGMOID: eltwise_logistic
// was measured one ulp from native sd_sigmoid in the normal range (the ADR-0155 exclusion that kept
// sigmoid off the oneDNN list; onednnOps.cpp's DENSE_RECURRENCE note on the same injector).
uint32_t onednnApproximateActivationMask() {
  using kernelspec::EpilogueActivation;
  using kernelspec::epilogueActivationBit;
  return epilogueActivationBit(EpilogueActivation::EXP) | epilogueActivationBit(EpilogueActivation::MISH) |
         epilogueActivationBit(EpilogueActivation::LOG_SIGMOID) | epilogueActivationBit(EpilogueActivation::GELU_TANH) |
         epilogueActivationBit(EpilogueActivation::SILU) | epilogueActivationBit(EpilogueActivation::GELU_SIGMOID) |
         epilogueActivationBit(EpilogueActivation::SWISH) | epilogueActivationBit(EpilogueActivation::SOFTPLUS) |
         epilogueActivationBit(EpilogueActivation::ELU) | epilogueActivationBit(EpilogueActivation::TANH) |
         epilogueActivationBit(EpilogueActivation::SIGMOID);
}

//////////////////////////////////////////////////////////////////////
// oneDNN's one storage table (kernelspec/OneDnnElements.h). The former local
// switch mapped every unknown type to f32 -- a silent reinterpretation of
// the buffer. An unmapped type is now an invariant violation: admission
// (operandRejection) declines it before any descriptor is built.
dnnl::memory::data_type storageType(sd::DataType type) {
  dnnl_data_type_t element = dnnl_data_type_undef;
  if (!kernelspec::oneDnnMemoryStorage(type, element)) {
    const std::string reason =
        "onednnUtils::storageType: oneDNN primitive memory has no element type for " + DataTypeUtils::asString(type);
    THROW_EXCEPTION(reason.c_str());
  }
  return static_cast<dnnl::memory::data_type>(element);
}

//////////////////////////////////////////////////////////////////////
static std::string operandRejectionOver(const char* consumer, std::initializer_list<NDArray*> operands, int minRank,
                                        int maxRank, std::vector<sd::DataType> computeTypes) {
  kernelspec::VendorOperandRule rule;
  rule.vendor = consumer;
  rule.storageMapped = &kernelspec::oneDnnMemoryStorageMapped;
  rule.minRank = minRank;
  rule.maxRank = maxRank;
  rule.layout = kernelspec::VendorLayoutRule::STRIDED;  // setBlockStrides describes any non-negative view
  rule.allowZeroStride = false;
  rule.computeTypes = std::move(computeTypes);
  return kernelspec::vendorOperandRejection(rule, operands);
}

std::string operandRejection(const char* consumer, std::initializer_list<NDArray*> operands, int minRank,
                             int maxRank, std::initializer_list<sd::DataType> computeTypes) {
  return operandRejectionOver(consumer, operands, minRank, maxRank,
                              std::vector<sd::DataType>(computeTypes.begin(), computeTypes.end()));
}

std::string operandRejection(const char* consumer, kernelspec::OneDnnTypeCheck check,
                             std::initializer_list<NDArray*> operands, int minRank, int maxRank) {
  return operandRejectionOver(consumer, operands, minRank, maxRank,
                              kernelspec::oneDnnIsaHalfTypes({sd::DataType::FLOAT32}, check));
}

//////////////////////////////////////////////////////////////////////
// The eltwise primitive's compute admission is oneDNN's ISA-gated set under the check the caller's
// eltwise primitive runs (kernelspec::oneDnnIsaComputes: f32 always; bf16 / f16 where oneDNN's
// has_data_type_support admits them). f64/DOUBLE is intentionally excluded:
// verified empirically that the oneDNN CPU eltwise primitive cannot create an
// f64 primitive descriptor (it throws), so DOUBLE stays on the generic kernel.
bool isSupportedEltwiseType(sd::DataType dt, kernelspec::OneDnnTypeCheck check) {
  return kernelspec::oneDnnIsaComputes(dt, check);
}

// eltwiseFwdMKLDNN / eltwiseBpMKLDNN (the generic eltwise workers) are deleted: their last callers were
// the hand eltwise files and the DEFINE_MKLDNN_ELTWISE_* macros, all gone now that every such op is an
// OneDnnEltwisePrimitive row dispatched through buildEltwiseForward/runEltwiseForward.

}  // namespace onednnUtils
SD_BACKEND_ROOT_INLINE_NAMESPACE_END
}  // namespace sd
