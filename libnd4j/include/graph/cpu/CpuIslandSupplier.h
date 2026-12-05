/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_CPU_ISLAND_SUPPLIER_H
#define LIBND4J_CPU_ISLAND_SUPPLIER_H

#include <graph/NativeSlotRegion.h>
#include <graph/kernelspec/KernelLaneTables.h>
#include <graph/kernelspec/MatmulContract.h>
#include <graph/kernelspec/NormContract.h>
#include <graph/kernelspec/ReduceContract.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <pmmintrin.h>
#endif

namespace sd {
namespace graph {

// Vendor schedulers may change per-thread FTZ/DAZ. Native supplied kernels
// require the same gradual underflow as helpers-off eager execution. Restore
// the worker's original state even when the native kernel throws.
class CpuIslandNativeMathScope {
 public:
#if defined(__x86_64__) || defined(_M_X64)
  CpuIslandNativeMathScope() : saved_(_mm_getcsr()) {
    _mm_setcsr(saved_ & ~(_MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK));
  }
  ~CpuIslandNativeMathScope() { _mm_setcsr(saved_); }
 private:
  unsigned int saved_;
#else
  CpuIslandNativeMathScope() = default;
#endif
};

// `generator`: the live RandomGenerator the caller resolved at its OWN
// actual-execution point (see NativeSlotRegion.h's execute() contract) --
// non-null only for a stateful slot the caller admitted with
// nativeSlotRegionRejection(slot, /*callerBindsRandomGenerator=*/true).
inline void executeCpuIslandSupplier(const NativeSlotRegion& region,
                                     const std::vector<NativeSlotRegionOperand>& inputs,
                                     const std::vector<NativeSlotRegionOperand>& outputs,
                                     RandomGenerator* generator = nullptr) {
  const CpuIslandNativeMathScope nativeMath;
  region.execute(inputs, outputs, generator);
}

// The fold-order and contraction supply decisions that once lived here are
// central: a library-order floating fold resolves in reduceMonoidLegality
// (ADR-0180), and contraction supply is the MatmulContract admission
// (matmulArgumentsReason).

}  // namespace graph
}  // namespace sd
#endif
