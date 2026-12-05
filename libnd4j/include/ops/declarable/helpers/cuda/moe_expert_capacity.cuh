/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_HELPERS_CUDA_MOE_EXPERT_CAPACITY_CUH
#define LIBND4J_HELPERS_CUDA_MOE_EXPERT_CAPACITY_CUH

#include <cuda_runtime.h>
#include <system/common.h>

namespace sd {
namespace ops {
namespace helpers {

/**
 * Capacity kernel of moe_shared_experts and mixture_of_experts (ADR-0186), launched only when a capacity limit binds
 * (ops/declarable/helpers/moe_expert_capacity.h gives the capacity). One block per expert. An assignment is
 * token * topK + rank, so ascending assignments are ascending tokens. Thread t owns the contiguous run
 * [t * perThread, (t + 1) * perThread) of the assignments and counts those that select the expert; a serial exclusive
 * scan of the blockDim.x counts (thread 0) gives every run the number of assignments to the expert in the runs before
 * it, which are the earlier tokens'. Each thread then walks its run in order and keeps an assignment while fewer than
 * `capacity` earlier ones selected the expert, so the lowest token indices keep their slots. No atomics: the result is
 * the same for every launch geometry, and it is the set the CPU admission scan (moeAdmitAssignments) keeps. Every
 * assignment selects exactly one expert, so each routeKeep entry is written once.
 *
 * Dynamic shared memory: [blockDim.x LongType] counts. At most 256 threads (the launch bounds).
 */
SD_KERNEL __launch_bounds__(256, 2) static void moeExpertCapacityKernel(
    const int* routeExpert,
    unsigned char* routeKeep,
    const sd::LongType assignments,
    const sd::LongType capacity) {

    extern __shared__ char moeCapacityRaw[];
    sd::LongType* counts = reinterpret_cast<sd::LongType*>(moeCapacityRaw);

    const int expert = blockIdx.x;

    const sd::LongType perThread = (assignments + blockDim.x - 1) / blockDim.x;
    sd::LongType begin = static_cast<sd::LongType>(threadIdx.x) * perThread;
    if (begin > assignments) begin = assignments;
    sd::LongType end = begin + perThread;
    if (end > assignments) end = assignments;

    sd::LongType own = 0;
    for (sd::LongType a = begin; a < end; a++) {
        if (routeExpert[a] == expert) own++;
    }
    counts[threadIdx.x] = own;
    __syncthreads();

    if (threadIdx.x == 0) {
        sd::LongType running = 0;
        for (unsigned int t = 0; t < blockDim.x; t++) {
            const sd::LongType count = counts[t];
            counts[t] = running;
            running += count;
        }
    }
    __syncthreads();

    sd::LongType before = counts[threadIdx.x];
    for (sd::LongType a = begin; a < end; a++) {
        if (routeExpert[a] == expert) {
            routeKeep[a] = before < capacity ? 1 : 0;
            before++;
        }
    }
}

}  // namespace helpers
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_HELPERS_CUDA_MOE_EXPERT_CAPACITY_CUH
