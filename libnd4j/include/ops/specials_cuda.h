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

#ifndef PROJECT_SPECIALSSD_HOST
#define PROJECT_SPECIALSSD_HOST
#include <helpers/DebugHelper.h>
#include <helpers/shape.h>

#ifdef __CUDACC__

////////////////////////////////////////////////////////////////////////
// j/k/length are sd::LongType end to end (not int): windowBound(length) can reach 1 << 31 for
// length just above 1 << 30, which wraps negative under int32 arithmetic.
//
// `vidx` (ADR-0141 ORDER stability fix): a scratch buffer the caller seeds 0..length-1 before
// the first step and that every step carries in lockstep with its x/y swap, used only as the
// tie-break between genuinely-equal, non-NaN keys -- see the ADR-0141 note on
// bitonicSortStepKernelKey (loops/cuda/specials/bitonicSortStep.cu) for why a plain key compare
// alone is not enough to make sort_by_key/sort_by_value deterministic for duplicate keys.
template <typename X, typename Y>
SD_HOST void bitonicSortStepGenericKey(dim3 &launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                                       void *vy, sd::LongType const *yShapeInfo, sd::LongType *vidx, sd::LongType j,
                                       sd::LongType k, sd::LongType length, bool descending);

////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST void bitonicArbitraryStepGenericKey(dim3 &launchDims, cudaStream_t *stream, void *vx,
                                            sd::LongType const *xShapeInfo, void *vy, sd::LongType const *yShapeInfo,
                                            sd::LongType *vidx, sd::LongType window, sd::LongType length, int reverse,
                                            bool descending);

////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST void bitonicSortStepGenericValue(dim3 &launchDims, cudaStream_t *stream, void *vx,
                                         sd::LongType const *xShapeInfo, void *vy, sd::LongType const *yShapeInfo,
                                         sd::LongType *vidx, sd::LongType j, sd::LongType k, sd::LongType length,
                                         bool descending);

////////////////////////////////////////////////////////////////////////
template <typename X, typename Y>
SD_HOST void bitonicArbitraryStepGenericValue(dim3 &launchDims, cudaStream_t *stream, void *vx,
                                              sd::LongType const *xShapeInfo, void *vy, sd::LongType const *yShapeInfo,
                                              sd::LongType *vidx, sd::LongType window, sd::LongType length, int reverse,
                                              bool descending);

////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void oesTadGeneric(dim3 &launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                           sd::LongType *dimension, sd::LongType dimensionLength, sd::LongType const *tadShapeInfo,
                           sd::LongType const *tadOffsets, bool descending);

// `vidx`: same ADR-0141 ORDER stability fix as the bitonic step kernels above, addressed through
// the SAME tadOffsets[r] the x/y buffers already use (sortTadByKey/sortTadByValue require x and y
// to share one shape and strides, so one flat, globally-seeded scratch buffer of xShapeInfo's own
// length covers every TAD).
template <typename X, typename Y>
SD_HOST void oesTadGenericKey(dim3 &launchDims, cudaStream_t *stream, void *vx, sd::LongType const *xShapeInfo,
                              void *vy, sd::LongType const *yShapeInfo, sd::LongType *vidx, sd::LongType *dimension,
                              sd::LongType dimensionLength,
                              sd::LongType const *tadShapeInfo, sd::LongType const *tadOffsets, bool descending);

////////////////////////////////////////////////////////////////////////
template <typename T>
SD_KERNEL void printCudaGlobal(void *pointer, const int len) {
  for (int i = 0; i < len; ++i) printf("%f, ", (double)reinterpret_cast<T *>(pointer)[i]);
  printf("\n");
}

////////////////////////////////////////////////////////////////////////
template <typename T>
SD_DEVICE void printCudaDevice(void *pointer, const int len, const int tid = 0) {
  if (blockIdx.x * blockDim.x + threadIdx.x != tid) return;
  for (int i = 0; i < len; ++i) printf("%f, ", (double)reinterpret_cast<T *>(pointer)[i]);
  printf("\n");
}

////////////////////////////////////////////////////////////////////////
template <typename T>
SD_HOST void printCudaHost(void *pointer, const int len, cudaStream_t &stream) {
  void *ptr = malloc(sizeof(T) * len);

  cudaMemcpyAsync(ptr, pointer, sizeof(T) * len, cudaMemcpyDeviceToHost, stream);
  cudaError_t cudaResult = cudaStreamSynchronize(stream);
  if (cudaResult != 0) THROW_EXCEPTION("printCudaHost:: cudaStreamSynchronize failed!");

  for (int i = 0; i < len; ++i) printf("%f, ", (double)reinterpret_cast<T *>(ptr)[i]);
  printf("\n");

  free(ptr);
}

#endif

#endif  // PROJECT_SPECIALSSD_HOST
