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
// Created by agibsonccc on 2/21/16.
//

#ifndef NATIVEOPS_H
#define NATIVEOPS_H

#include <array/ArrayOptions.hXX>
#include <array/DataTypeUtils.h>
#include <array/ShapeList.h>
#include <array/ConstantDataBuffer.h>
#include <array/ConstantDescriptor.h>
#include <array/InteropDataBuffer.h>
#include <array/TadPack.h>
#include <cnpy/cnpy.h>
#ifndef _WIN32
#include <execinfo.h>
#include <unistd.h>
#endif
#include <graph/GraphState.h>
#include <graph/VariablesSet.h>
#include <helpers/ConstantHelper.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DebugInfo.h>
#include <memory/MemoryCounter.h>
#include <memory/MultiBackendWorkspace.h>
#include <ops/declarable/OpRegistrator.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <types/float16.h>

typedef sd::InteropDataBuffer  OpaqueDataBuffer;
typedef sd::ops::OpExecTrace ExecTrace;
typedef sd::ShapeList OpaqueShapeList;
typedef Context OpaqueContext;
typedef sd::NDArray* OpaqueNDArray;
typedef sd::NDArray** OpaqueNDArrayArr;
typedef sd::LaunchContext* OpaqueLaunchContext;
typedef RandomGenerator OpaqueRandomGenerator;
typedef sd::graph::VariablesSet OpaqueVariablesSet;
typedef sd::graph::Variable OpaqueVariable;
typedef sd::TadPack OpaqueTadPack;

typedef sd::ConstantDataBuffer* OpaqueConstantDataBuffer;
typedef sd::ConstantShapeBuffer* OpaqueConstantShapeBuffer;
typedef sd::memory::Workspace* OpaqueWorkspace;
typedef sd::memory::MultiBackendWorkspace* OpaqueMultiBackendWorkspace;

SD_LIB_EXPORT const char* getAllCustomOps();

/**
 * Look up op trait flags by op name. Returns the OP_TRAIT_* bitmask
 * (see ops/declarable/OpDescriptor.h) or 0 if the op is not registered.
 * Backs Java-side trait queries so hardcoded string sets can be deleted.
 * Only the low 32 bits: getOpTraitMask returns all of them.
 */
SD_LIB_EXPORT unsigned int getOpTraits(const char* opName);

/**
 * The op's complete OP_TRAIT_* bitmask, including the traits above bit 31
 * (OP_TRAIT_STATEFUL), or 0 if the op is not registered.
 */
SD_LIB_EXPORT sd::LongType getOpTraitMask(const char* opName);

/** Resolve tensor-value shape dependence using the operation's invocation metadata. */
SD_LIB_EXPORT bool opShapeDependsOnInputValues(const char* opName, int numInputs, int numIArgs);

/**
 * Whether input `inputIndex` of this invocation is a shape-value control input whose
 * values shape caches key on (OpDescriptor::isShapeValueControlInput, the predicate
 * DSP plans use). Bit i of `bArgMask` is B-argument i (`numBArgs &lt;= 64`); `dtype`
 * is the sd::DataType value; an unknown op gets the small-integral answer.
 */
SD_LIB_EXPORT bool opInputIsShapeValueControl(const char* opName, int inputIndex, int numInputs, int numIArgs,
                                              sd::LongType bArgMask, int numBArgs, int dtype, sd::LongType length);

SD_LIB_EXPORT OpaqueRandomGenerator* createRandomGenerator(sd::LongType rootSeed, sd::LongType nodeSeed);

SD_LIB_EXPORT OpaqueContext *createGraphContext(int nodeId);
SD_LIB_EXPORT void setGraphContextCudaContext(OpaqueContext *ptr, void *stream, void *reductionPointer,
                                              void *allocationPointer);
SD_LIB_EXPORT OpaqueRandomGenerator* getGraphContextRandomGenerator(OpaqueContext *ptr);

/**
 * Bind (or unbind) a framework random generator to an op context for one eager execution.
 * Call after the context's T/B arguments are set. When the op registered under `opHash`
 * consumes random state for these arguments (OP_TRAIT_STATEFUL honoring its argument gate,
 * e.g. dot_product_attention_v2 dropout; LegacyRandomOp and every distribution op included),
 * the context draws from and advances `rng` in place, so no state is copied in or out: on CUDA
 * a generator with a device-resident copy is read and advanced on the device without a host
 * round-trip. Otherwise the context is unbound and the op never touches `rng`.
 * Returns 1 when bound, 0 when unbound (not a random op, gate closed, unknown op or null rng).
 */
SD_LIB_EXPORT int bindGraphContextRandomGenerator(OpaqueContext *ptr, sd::LongType opHash,
                                                  OpaqueRandomGenerator *rng);

SD_LIB_EXPORT void shuffle(sd::Pointer *extras,
                           OpaqueNDArrayArr x,
                           OpaqueNDArrayArr z,
                           int N,
                           OpaqueNDArray dimension,
                           OpaqueNDArray shuffleMap);





SD_LIB_EXPORT void pullRows(sd::Pointer *extraPointers,
                            OpaqueNDArray x,
                            OpaqueNDArray z,
                            sd::LongType n,
                            OpaqueNDArray indexes,
                            sd::LongType dimension);

SD_LIB_EXPORT std::vector<ExecTrace*> * listOpTraces();
SD_LIB_EXPORT char *opName(void *execTrace);
SD_LIB_EXPORT std::vector<bool> * bArgs(void *execTrace);
SD_LIB_EXPORT std::vector<std::string> * sArgs(void *execTrace);
SD_LIB_EXPORT std::vector<double> * tArgs(void *execTrace);
SD_LIB_EXPORT std::vector<sd::LongType> * iArgs(void *execTrace);
SD_LIB_EXPORT std::vector<int> * dArgs(void *execTrace);
SD_LIB_EXPORT std::vector<const sd::LongType *> *inputShapeBuffers(void *execTrace);
SD_LIB_EXPORT std::vector<const sd::LongType *> *outputShapeBuffers(void *execTrace);
SD_LIB_EXPORT void deleteNDArray(OpaqueNDArray array);

SD_LIB_EXPORT sd::LongType getOpaqueNDArrayOffset(OpaqueNDArray array) ;


SD_LIB_EXPORT const sd::LongType* getOpaqueNDArrayShapeInfo(OpaqueNDArray array);

SD_LIB_EXPORT void* getOpaqueNDArrayBuffer(OpaqueNDArray array);

SD_LIB_EXPORT void* getOpaqueNDArraySpecialBuffer(OpaqueNDArray array);

// Borrowed pointers that never synchronize or migrate the underlying DataBuffer.
SD_LIB_EXPORT void* getOpaqueNDArrayPrimaryBufferNoSync(OpaqueNDArray array);
SD_LIB_EXPORT void* getOpaqueNDArraySpecialBufferNoSync(OpaqueNDArray array);

SD_LIB_EXPORT OpaqueNDArray createOpaqueNDArray(OpaqueDataBuffer *shapeInfo,
                                                OpaqueDataBuffer *buffer,
                                                OpaqueDataBuffer *specialBuffer,
                                                sd::LongType offset);

/**
 * sd::NDArray::dup(order, false) on every backend: a new array with its own storage holding `array`'s values in
 * `order` ('c', 'f', or 'a' to keep `array`'s order). An empty `array` yields the canonical rank-0 empty array.
 * The caller owns the result and frees it with deleteNDArray. On failure (a null array, a failed copy) returns
 * null and sets the error context (lastErrorCode/lastErrorMessage).
 */
SD_LIB_EXPORT OpaqueNDArray dupNDArray(OpaqueNDArray array, char order);
/**
 * sd::NDArray::assign: copies `source`'s values into `target` through the backend's assign kernel. On failure
 * (a null array, incompatible shapes or types) sets the error context.
 */
SD_LIB_EXPORT void assignNDArray(OpaqueNDArray target, OpaqueNDArray source);
/**
 * sd::NDArray::syncToHost: makes `array`'s primary (host) buffer current, copying from the device when only the
 * device side holds the latest values (a no-op on CPU). getOpaqueNDArrayBuffer then reads current values. On
 * failure (a null array, a failed copy) sets the error context.
 */
SD_LIB_EXPORT void syncNDArrayToHost(OpaqueNDArray array);


SD_LIB_EXPORT  sd::Pointer loadNpyFromHeader(sd::Pointer data);
SD_LIB_EXPORT void saveNpy(std::string fname, const OpaqueDataBuffer  *data, const unsigned int *shape, const unsigned int ndims,
                           std::string mode);

SD_LIB_EXPORT void inspectArray(sd::Pointer *extraPointers, sd::Pointer buffer, sd::LongType *shapeInfo, sd::Pointer specialBuffer,
                                sd::LongType *specialShapeInfo, sd::Pointer debugInfo);

/**
 * ArrayOptions flag self-check: pure bit arithmetic over host shape words, no registry and no device. On a plain
 * [3, 4] FLOAT32 shape, every flag ArrayOptions.hXX's ARRAY_ALL_FLAGS lists is set, read, unset and read again, with
 * the raw 64-bit extra word checked beside each reader (one `"ARRAY_OPTIONS_FLAG &lt;name&gt; bit=&lt;n&gt; ok|FAIL &lt;why&gt;"` line
 * each); hasCopyOffset/toggleCopyOffset run for inputs 0..10 (`"ARRAY_OPTIONS_COPY_OFFSET input=&lt;i&gt; bit=&lt;n&gt; ..."` );
 * the plain shape must read neither padded nor elided, and flagAsPaddedBuffer must set ARRAY_HAS_PADDED_BUFFER
 * (`"ARRAY_OPTIONS_PLAIN ..."` / `"ARRAY_OPTIONS_PADDED ..."`). Ends with `"ARRAY_OPTIONS_SELF_CHECK passed=&lt;n&gt; failed=&lt;n&gt;"`;
 * a throw is one `"ARRAY_OPTIONS_SELF_CHECK_ERROR &lt;what&gt;"` line before it. The pointer is thread-local and valid until
 * the calling thread's next call.
 */
SD_LIB_EXPORT const char* arrayOptionsFlagSelfCheckReport();



SD_LIB_EXPORT sd::LongType const *getPrimaryShapeInfo(OpaqueTadPack *pack);
SD_LIB_EXPORT sd::LongType const *getPrimaryOffsets(OpaqueTadPack *pack);
SD_LIB_EXPORT sd::LongType const *getSpecialShapeInfo(OpaqueTadPack *pack);
SD_LIB_EXPORT sd::LongType const *getSpecialOffsets(OpaqueTadPack *pack);
SD_LIB_EXPORT sd::LongType getNumberOfTads(OpaqueTadPack *pack);
SD_LIB_EXPORT int getShapeInfoLength(OpaqueTadPack *pack);

/**
 * Get the stack trace for a TadPack as a string.
 * Returns the allocation stack trace if functrace is enabled, empty string otherwise.
 * This is useful for debugging TAD cache lifecycle issues.
 *
 * @param pack The TadPack to get the stack trace from
 * @return C-string containing the formatted stack trace (caller must NOT free this)
 */
SD_LIB_EXPORT const char* getTadPackStackTrace(OpaqueTadPack *pack);

SD_LIB_EXPORT OpaqueTadPack *tadOnlyShapeInfo(OpaqueDataBuffer *hXShapeInfo, sd::LongType *dimension, sd::LongType dimensionLength);
SD_LIB_EXPORT OpaqueConstantDataBuffer constantBufferLong(sd::DataType dtype, sd::LongType  *data, int length);
SD_LIB_EXPORT OpaqueConstantDataBuffer constantBufferDouble(sd::DataType dtype, double  *data, int length);
SD_LIB_EXPORT OpaqueConstantDataBuffer constantBuffer(sd::DataType dtype, sd::ConstantDescriptor *descriptor);

SD_LIB_EXPORT const char *getDeviceName(int device);

SD_LIB_EXPORT void execRandom(sd::Pointer *extraPointers, int opNum, sd::Pointer stateHost, OpaqueNDArray z, void *extraArguments);

SD_LIB_EXPORT void execRandom2(sd::Pointer *extraPointers, int opNum, sd::Pointer stateHost, OpaqueNDArray x, OpaqueNDArray z, void *extraArguments);

SD_LIB_EXPORT void execRandom3(sd::Pointer *extraPointers, int opNum, sd::Pointer stateHost,
                               OpaqueNDArray x,
                               OpaqueNDArray y, OpaqueNDArray z, void *extraArguments);

SD_LIB_EXPORT sd::LongType const *getShape(OpaqueShapeList *list, sd::LongType i);

SD_LIB_EXPORT OpaqueShapeList *calculateOutputShapes2(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *context);

/**
 * Same as calculateOutputShapes2 but skips forceSyncToHost() on input arrays.
 * Use for ops whose shape function only reads shape info (not array values).
 * Avoids expensive CUDA D2H synchronization for shape-only ops.
 */
SD_LIB_EXPORT OpaqueShapeList *calculateOutputShapesNoSync(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *context);

SD_LIB_EXPORT sd::LongType getShapeListSize(OpaqueShapeList *list);

SD_LIB_EXPORT void dbPrintAllocationTrace(OpaqueDataBuffer *db) ;
SD_LIB_EXPORT int numIntermediateResults(OpaqueContext *contextPointer) ;
SD_LIB_EXPORT sd::LongType dbBufferLength(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void toggleOpTrace(bool opTrace) ;
SD_LIB_EXPORT void purgeOpTrace() ;
SD_LIB_EXPORT void printOpTrace() ;
SD_LIB_EXPORT void copyBuffer(OpaqueDataBuffer *target, long n,  OpaqueDataBuffer *from, long fromOffset, long targetOffset) ;
// Layout-preserving storage copy from the ORIGINAL DataBuffer. Offsets/count are
// elements; n==0 means the remaining view length. Dense views allow partial ranges.
// Whole nonnegative-stride views copy their reachable storage span (including holes),
// so the destination must use the SAME strides and hold that span. Partial strided
// ranges and negative strides fail; no gather, sync or migration is performed. Returns 0 on
// success, -1 with the native error context on invalid storage/range or CUDA failure.
// Callers must retain the NDArray and its owner through enqueue, and every captured
// allocation owner through graph lifetime. Eager owning-DataBuffer release is
// copy-event ordered; borrowed workspace reuse is ordered by the workspace generation ledger.
SD_LIB_EXPORT int copyBufferFromNDArray(OpaqueDataBuffer* target, sd::LongType n, OpaqueNDArray from,
                                       sd::LongType fromOffset, sd::LongType targetOffset);
SD_LIB_EXPORT int contextNumInputs(void *contextPointer) ;
SD_LIB_EXPORT int contextNumOutputs(void *contextPointer) ;
SD_LIB_EXPORT int numInputs(void *execTrace) ;
SD_LIB_EXPORT int numOutputs(void *execTrace) ;
SD_LIB_EXPORT int getDeviceId(sd::Pointer ptrToDeviceId) ;
SD_LIB_EXPORT int getDeviceBlockThreshold(int deviceId) ;
SD_LIB_EXPORT int getDeviceSharedThreshold(int deviceId) ;
SD_LIB_EXPORT void printDeviceBuffer(OpaqueDataBuffer *buffer, sd::LongType offset) ;
SD_LIB_EXPORT void printDeviceBuffer(OpaqueDataBuffer *buffer) ;
SD_LIB_EXPORT void execPairwiseTransform(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, void *extraParams) ;
SD_LIB_EXPORT void execPairwiseTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execSummaryStatsScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, bool biasCorrected) ;
SD_LIB_EXPORT void execSummaryStatsTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z,
                                       OpaqueNDArray dimension, bool biasCorrected);
SD_LIB_EXPORT void execBroadcastBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, void *extraParams, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execScalarBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams);
////////////////////////////////////////////////////////////////////////
SD_LIB_EXPORT void execScalarBoolTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams, OpaqueNDArray dimension);
SD_LIB_EXPORT void execScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams);
SD_LIB_EXPORT void execScalarTad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, void *extraParams, OpaqueNDArray dimension);
SD_LIB_EXPORT void execBroadcast(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, void *extraParams, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execReduceFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execReduce3All(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension, void *extraParams);


SD_LIB_EXPORT void execReduceLong(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execReduceBool2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execReduceBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execIndexReduce(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execReduceFloat2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z, OpaqueNDArray dimension) ;
SD_LIB_EXPORT void execIndexReduceScalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execTransformSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execTransformBool(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execTransformAny(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execTransformStrict(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void execTransformFloat(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray z) ;
SD_LIB_EXPORT void checkP2P() ;
SD_LIB_EXPORT void enableP2P(bool enable) ;
SD_LIB_EXPORT bool isP2PAvailable() ;
SD_LIB_EXPORT void initializeDevicesAndFunctions() ;
SD_LIB_EXPORT void initializeFunctions(sd::Pointer *functions) ;

/**
 * Initialize the shape cache eagerly during early JVM startup.
 * This prevents race conditions during static initialization when multiple threads
 * try to create NDArrays concurrently before the shape cache is fully initialized.
 *
 * This should be called from Nd4j initialization before any class loading
 * that might create NDArrays (like DifferentialFunctionClassHolder).
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
SD_LIB_EXPORT void initializeShapeCache() ;

/**
 * Initialize the TAD (Tensor-Along-Dimension) cache early to prevent race conditions.
 *
 * This forces initialization of DirectTadTrie in a controlled, single-threaded context.
 * This prevents race conditions during static initialization when multiple threads
 * try to create TAD packs concurrently before the TAD cache is fully initialized.
 *
 * This should be called from Nd4j initialization before any class loading
 * that might create TAD operations.
 *
 * Safe to call multiple times - subsequent calls are no-ops.
 */
SD_LIB_EXPORT void initializeTadCache() ;

SD_LIB_EXPORT sd::Pointer mallocHost(sd::LongType memorySize, int flags) ;
SD_LIB_EXPORT sd::Pointer mallocDevice(sd::LongType memorySize, int deviceId, int flags) ;
SD_LIB_EXPORT int freeHost(sd::Pointer pointer) ;
SD_LIB_EXPORT int freeDevice(sd::Pointer pointer, int deviceId) ;

// CUDA Memory Pool functions (CUDA 11.2+)
SD_LIB_EXPORT bool isMemoryPoolEnabled() ;
SD_LIB_EXPORT void setMemoryPoolEnabled(bool enabled) ;
SD_LIB_EXPORT void getMemoryPoolStats(int deviceId, sd::LongType* usedBytes, sd::LongType* reservedBytes) ;
SD_LIB_EXPORT void trimMemoryPool(int deviceId) ;
SD_LIB_EXPORT void trimMemoryPoolOnStream(int deviceId, void *stream) ;
SD_LIB_EXPORT sd::LongType getPinnedHostBytesUsed() ;
SD_LIB_EXPORT sd::LongType getPinnedHostBytesLimit() ;
SD_LIB_EXPORT void setPinnedHostBytesLimit(sd::LongType maxBytes) ;

// Proactive soft-limit for memory pool allocation
SD_LIB_EXPORT void setMemoryPoolSoftLimitPercent(int percent) ;
SD_LIB_EXPORT int getMemoryPoolSoftLimitPercent() ;

// Device exclusion list for failover allocation
SD_LIB_EXPORT void addExcludedFailoverDevice(int deviceId) ;
SD_LIB_EXPORT void removeExcludedFailoverDevice(int deviceId) ;
SD_LIB_EXPORT void clearExcludedFailoverDevices() ;
SD_LIB_EXPORT bool isDeviceExcludedFromFailover(int deviceId) ;

SD_LIB_EXPORT sd::Pointer createContext() ;
SD_LIB_EXPORT sd::Pointer createStream() ;
SD_LIB_EXPORT sd::Pointer createEvent() ;
SD_LIB_EXPORT int registerEvent(sd::Pointer event, sd::Pointer stream) ;
SD_LIB_EXPORT int setDevice(int deviceId) ;
SD_LIB_EXPORT void setAvailableDevices(int *devices, int size) ;
SD_LIB_EXPORT sd::LongType getDeviceFreeMemoryDefault() ;
SD_LIB_EXPORT sd::LongType getDeviceFreeMemory(int device) ;
SD_LIB_EXPORT sd::LongType getDeviceTotalMemory(int device) ;
SD_LIB_EXPORT int memcpySync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) ;
SD_LIB_EXPORT int memcpyAsync(sd::Pointer dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) ;
SD_LIB_EXPORT int memsetSync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) ;
SD_LIB_EXPORT int memsetAsync(sd::Pointer dst, int value, sd::LongType size, int flags, sd::Pointer reserved) ;
SD_LIB_EXPORT int destroyEvent(sd::Pointer event) ;
SD_LIB_EXPORT int streamSynchronize(sd::Pointer stream) ;
SD_LIB_EXPORT int eventSynchronize(sd::Pointer event) ;
SD_LIB_EXPORT int getAvailableDevices() ;
SD_LIB_EXPORT bool isPeerAccessSupported(int srcDevice, int dstDevice);
SD_LIB_EXPORT void enableDebugMode(bool reallyEnable) ;
SD_LIB_EXPORT void setGridLimit(int gridSize) ;
SD_LIB_EXPORT int ompGetMaxThreads() ;
SD_LIB_EXPORT int ompGetNumThreads() ;
SD_LIB_EXPORT void setOmpNumThreads(int threads) ;
/**
 * Sets the number of threads used by OpenBLAS for BLAS operations.
 * This is separate from OMP threads and specifically controls OpenBLAS's internal threading.
 * Default should be 1 to prevent TLS corruption crashes in multi-threaded Java applications.
 * @param threads number of threads for OpenBLAS to use
 */
SD_LIB_EXPORT void setOpenBlasThreads(int threads) ;

/**
 * Gets the number of threads OpenBLAS is configured to use.
 * @return number of threads, 0 if using default
 */
SD_LIB_EXPORT int getOpenBlasThreads() ;

/**
 * Check if BLAS call serialization is enabled.
 * When enabled, external BLAS calls are serialized to prevent OpenBLAS
 * TLS corruption and race conditions in multi-threaded environments.
 * @return true if serialization is enabled
 */
SD_LIB_EXPORT bool isSerializeBlasCalls() ;

/**
 * Enable or disable BLAS call serialization.
 * When enabled, external BLAS calls are serialized to prevent OpenBLAS
 * TLS corruption and race conditions in multi-threaded environments.
 * Disable only if using a thread-safe BLAS implementation (e.g., MKL).
 * @param serialize true to enable serialization, false to disable
 */
SD_LIB_EXPORT void setSerializeBlasCalls(bool serialize) ;

/**
 * Enable or disable verbose native diagnostics.
 * @param reallyEnable true to enable verbose output, false to disable it
 */
SD_LIB_EXPORT void enableVerboseMode(bool reallyEnable) ;
SD_LIB_EXPORT int getDeviceMajor(int device) ;
SD_LIB_EXPORT int getDeviceMinor(int device) ;
SD_LIB_EXPORT int getShapeInfoLength(OpaqueTadPack *pack) ;
SD_LIB_EXPORT int memcpyConstantAsync(sd::LongType dst, sd::Pointer src, sd::LongType size, int flags, sd::Pointer reserved) ;
SD_LIB_EXPORT sd::Pointer getConstantSpace() ;
SD_LIB_EXPORT bool isExperimentalEnabled() ;
SD_LIB_EXPORT void setOmpMinThreads(int threads) ;
SD_LIB_EXPORT int getDevice() ;
SD_LIB_EXPORT void setElementThreshold(int num) ;
SD_LIB_EXPORT void setTADThreshold(int num) ;
SD_LIB_EXPORT void execReduceSame(sd::Pointer *extraPointers, int opNum, OpaqueNDArray  x,
                                  void *extraParams,OpaqueNDArray  z);
SD_LIB_EXPORT void execReduceSame2(sd::Pointer *extraPointers, int opNum,
                                   OpaqueNDArray x,void *extraParams,
                                   OpaqueNDArray z, OpaqueNDArray  dimension) ;
SD_LIB_EXPORT void execReduce3(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z) ;
SD_LIB_EXPORT void execReduce3Scalar(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z);
SD_LIB_EXPORT void execReduce3Tad(sd::Pointer *extraPointers, int opNum, OpaqueNDArray x, void *extraParams, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension);
SD_LIB_EXPORT sd::Pointer initRandom(sd::Pointer *extraPointers, long seed, long bufferSize, sd::Pointer ptrToBuffer) ;
SD_LIB_EXPORT void destroyRandom(sd::Pointer ptrBuffer) ;
SD_LIB_EXPORT void refreshBuffer(sd::Pointer *extraPointers, long seed, sd::Pointer ptrRandom) ;
SD_LIB_EXPORT void reSeedBuffer(sd::Pointer *extraPointers, long seed, sd::Pointer ptrRandom) ;
SD_LIB_EXPORT int lengthForShapeBufferPointer(sd::Pointer buffer) ;
SD_LIB_EXPORT sd::Pointer pointerForAddress(sd::LongType address) ;
SD_LIB_EXPORT void prescanArrayRecursive(sd::Pointer *extras, int *dZ, int *dX, int numElements, int level) ;
SD_LIB_EXPORT void deleteNDArray(OpaqueNDArray array) ;
SD_LIB_EXPORT bool checkOpaqueNDArrayElementsNull(OpaqueNDArrayArr elements,int numElements);
SD_LIB_EXPORT sd::LongType getOpaqueNDArrayOffset(OpaqueNDArray array) ;
SD_LIB_EXPORT void* getOpaqueNDArrayBuffer(OpaqueNDArray array) ;
SD_LIB_EXPORT void* getOpaqueNDArraySpecialBuffer(OpaqueNDArray array) ;
SD_LIB_EXPORT void* getOpaqueNDArrayPrimaryBufferNoSync(OpaqueNDArray array) ;
SD_LIB_EXPORT void* getOpaqueNDArraySpecialBufferNoSync(OpaqueNDArray array) ;
SD_LIB_EXPORT sd::LongType getShapeInfoLength(OpaqueNDArray array) ;
SD_LIB_EXPORT sd::LongType getOpaqueNDArrayLength(OpaqueNDArray array) ;
SD_LIB_EXPORT void sort(sd::Pointer *extraPointers, OpaqueNDArray x, bool descending) ;
SD_LIB_EXPORT void sortTad(sd::Pointer *extraPointers, OpaqueNDArray  x,
                           sd::LongType *dimension, sd::LongType dimensionLength,
                           sd::LongType *tadShapeInfo,  sd::LongType *tadOffsets, bool descending);
SD_LIB_EXPORT void sortByKey(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, bool descending);
SD_LIB_EXPORT void sortByValue(sd::Pointer *extraPointers, OpaqueNDArray x, OpaqueNDArray y, bool descending);

SD_LIB_EXPORT void execReduceLong2(sd::Pointer *extraPointers, int opNum, OpaqueNDArray  x,
                                   void *extraParams,
                                   OpaqueNDArray z, OpaqueNDArray dimension);

SD_LIB_EXPORT void sortTadByKey(sd::Pointer *extraPointers,
                                OpaqueNDArray x,
                                OpaqueNDArray y,
                                OpaqueNDArray dimension,
                                bool descending);

SD_LIB_EXPORT void sortTadByValue(sd::Pointer *extraPointers,
                                  OpaqueNDArray x,
                                  OpaqueNDArray y,
                                  OpaqueNDArray dimension,
                                  bool descending);
SD_LIB_EXPORT void munmapFile(sd::Pointer *extraPointers, sd::LongType *ptrMap, sd::LongType length) ;
SD_LIB_EXPORT sd::LongType* mmapFile(sd::Pointer* extraPointers, const char* fileName, sd::LongType length);

SD_LIB_EXPORT sd::LongType getShapeListSize(OpaqueShapeList *list) ;
SD_LIB_EXPORT sd::Status execCustomOp2(sd::Pointer *extraPointers, sd::LongType hash, OpaqueContext *opContext) ;
/**
 * Runs the legacy op (legacyOpType, opNum) on opContext through DeclarableOp::execute, with the same
 * execution body execCustomOp2 runs (ADR-0203 §7). legacyOpType is a LEGACY_* family code
 * (graph/LegacyOpTypeCodes.h); the op is the plan's legacy wrapper for the tuple (graph::newLegacySlotOp).
 * opContext carries the plan's legacy-slot argument layout: inputs, output, iArgs (dimensions), tArgs (the
 * op's extra arguments as exact doubles) and bArgs. rng is the caller's generator for a random op, bound
 * only when the wrapper consumes random state; it may be null otherwise.
 */
SD_LIB_EXPORT sd::Status execLegacyOp(sd::Pointer *extraPointers, int legacyOpType, int opNum,
                                      OpaqueContext *opContext, OpaqueRandomGenerator *rng) ;
SD_LIB_EXPORT sd::LongType getVariablesSetSize(OpaqueVariablesSet *set) ;
SD_LIB_EXPORT sd::Status getVariablesSetStatus(OpaqueVariablesSet *set) ;
SD_LIB_EXPORT sd::LongType const *getVariableShape(OpaqueVariable *variable) ;
SD_LIB_EXPORT OpaqueVariable *getVariable(OpaqueVariablesSet *set, sd::LongType i);
SD_LIB_EXPORT int getVariableId(OpaqueVariable *variable) ;
SD_LIB_EXPORT int getVariableIndex(OpaqueVariable *variable) ;
SD_LIB_EXPORT void* getVariableBuffer(OpaqueVariable *variable) ;
SD_LIB_EXPORT const char*  getVariableName(OpaqueVariable *variable) ;
SD_LIB_EXPORT void deletePointerArray(sd::Pointer pointer) ;
SD_LIB_EXPORT void deleteCharArray(sd::Pointer pointer) ;
SD_LIB_EXPORT void deleteIntArray(sd::Pointer pointer) ;
SD_LIB_EXPORT void deleteLongArray(sd::Pointer pointer) ;
SD_LIB_EXPORT void deleteVariablesSet(OpaqueVariablesSet *pointer) ;
SD_LIB_EXPORT void deleteShapeList(sd::Pointer shapeList) ;
SD_LIB_EXPORT sd::Pointer getGraphState(sd::LongType id) ;
SD_LIB_EXPORT void deleteGraphState(sd::Pointer state) ;
SD_LIB_EXPORT void convertTypes(sd::Pointer *extras, int srcType, sd::Pointer dX, sd::LongType N, int dstType, sd::Pointer dZ) ;
SD_LIB_EXPORT sd::Pointer createUtf8String(sd::Pointer *extraPointers, const char *string, int length) ;
SD_LIB_EXPORT sd::LongType getUtf8StringLength(sd::Pointer *extraPointers, sd::Pointer ptr) ;
SD_LIB_EXPORT void deleteUtf8String(sd::Pointer *extraPointers, sd::Pointer ptr) ;
SD_LIB_EXPORT void tryPointer(sd::Pointer extra, sd::Pointer p, int len) ;
SD_LIB_EXPORT void deleteConstantShapeBuffer(OpaqueConstantShapeBuffer *ptr) ;
SD_LIB_EXPORT void deleteConstantDataBuffer(OpaqueConstantDataBuffer *ptr) ;
SD_LIB_EXPORT void deleteTadPack(OpaqueTadPack *ptr) ;
SD_LIB_EXPORT bool isBlasVersionMatches(int major, int minor, int build) ;
SD_LIB_EXPORT sd::Pointer getConstantDataBufferPrimary(OpaqueConstantDataBuffer dbf) ;
SD_LIB_EXPORT sd::Pointer getConstantDataBufferSpecial(OpaqueConstantDataBuffer dbf) ;
SD_LIB_EXPORT sd::LongType getConstantDataBufferLength(OpaqueConstantDataBuffer dbf) ;
SD_LIB_EXPORT sd::LongType getConstantDataBufferSizeOf(OpaqueConstantDataBuffer dbf) ;
SD_LIB_EXPORT sd::Pointer getConstantShapeBufferPrimary(OpaqueConstantShapeBuffer dbf) ;
SD_LIB_EXPORT sd::Pointer getConstantShapeBufferSpecial(OpaqueConstantShapeBuffer dbf) ;

/**
 * Get the current manual reference count of a ConstantShapeBuffer (test/debug hook).
 * Exists so Java-side tests can prove that repeatedly resolving the same shape through
 * ConstantShapeHelper (e.g. via createShapeInfo) does not grow this count without bound -
 * see ConstantShapeHelper.cpp's pinAndExtractPrimary() for the corresponding native-side fix.
 *
 * @param dbf The ConstantShapeBuffer to query
 * @return current reference count, or -1 if dbf is null or fails validity check
 */
SD_LIB_EXPORT int getConstantShapeBufferRefCount(OpaqueConstantShapeBuffer dbf);

/**
 * Get the stack trace for a ConstantShapeBuffer as a string.
 * Returns the allocation stack trace if functrace is enabled, empty string otherwise.
 * This is useful for debugging shape buffer lifecycle issues.
 *
 * @param buffer The ConstantShapeBuffer to get the stack trace from
 * @return C-string containing the formatted stack trace (caller must NOT free this)
 */
SD_LIB_EXPORT const char* getConstantShapeBufferStackTrace(OpaqueConstantShapeBuffer buffer);

SD_LIB_EXPORT void markGraphContextInplace(OpaqueContext *ptr, bool reallyInplace) ;
SD_LIB_EXPORT OpaqueNDArray getOutputArrayNative(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT OpaqueNDArray getInputArrayNative(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT sd::LongType dataTypeNativeAt(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT bool bArgAtNative(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT sd::LongType iArgumentAtNative(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT sd::LongType numDNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT sd::LongType numBNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT sd::LongType numOutputsNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT sd::LongType numInputsNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT double tArgumentNative(OpaqueContext* ptr, int idx) ;
SD_LIB_EXPORT sd::LongType numTArgumentsNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT sd::LongType numIArgumentsNative(OpaqueContext* ptr) ;
SD_LIB_EXPORT void setGraphContextOutputArray(OpaqueContext* ptr, int index,OpaqueNDArray arr) ;
SD_LIB_EXPORT void setGraphContextInputArray(OpaqueContext* ptr,int index,OpaqueNDArray arr) ;
SD_LIB_EXPORT void setGraphContextOutputArraysArr(OpaqueContext* ptr, int numArrays, OpaqueNDArrayArr arr) ;
SD_LIB_EXPORT void setGraphContextInputArraysArr(OpaqueContext* ptr, int numArrays, OpaqueNDArrayArr arr) ;
SD_LIB_EXPORT void setGraphContextTArguments(OpaqueContext *ptr, double *arguments, int numberOfArguments) ;
SD_LIB_EXPORT void setGraphContextIArguments(OpaqueContext *ptr, sd::LongType *arguments, int numberOfArguments) ;
SD_LIB_EXPORT void setGraphContextBArguments(OpaqueContext *ptr, bool *arguments, int numberOfArguments) ;
SD_LIB_EXPORT void setGraphContextDArguments(OpaqueContext *ptr, int *arguments, int numberOfArguments) ;
SD_LIB_EXPORT void setGraphContextSArgument(OpaqueContext *ptr, const char *argument, int index) ;
SD_LIB_EXPORT void deleteGraphContext(OpaqueContext *ptr) ;
SD_LIB_EXPORT sd::LongType getRandomGeneratorRootState(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT sd::LongType getRandomGeneratorNodeState(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT void setRandomGeneratorStates(OpaqueRandomGenerator* ptr, sd::LongType rootSeed, sd::LongType nodeSeed) ;
SD_LIB_EXPORT float getRandomGeneratorRelativeFloat(OpaqueRandomGenerator* ptr, sd::LongType index) ;
SD_LIB_EXPORT double getRandomGeneratorRelativeDouble(OpaqueRandomGenerator* ptr, sd::LongType index) ;
SD_LIB_EXPORT int getRandomGeneratorRelativeInt(OpaqueRandomGenerator* ptr, sd::LongType index) ;
SD_LIB_EXPORT sd::LongType getRandomGeneratorRelativeLong(OpaqueRandomGenerator* ptr, sd::LongType index) ;
SD_LIB_EXPORT int getRandomGeneratorNextInt(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT sd::LongType getRandomGeneratorNextLong(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT float getRandomGeneratorNextFloat(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT double getRandomGeneratorNextDouble(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT void deleteRandomGenerator(OpaqueRandomGenerator* ptr) ;
SD_LIB_EXPORT sd::LongType getCachedMemory(int deviceId) ;
SD_LIB_EXPORT sd::Pointer lcScalarPointer(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcReductionPointer(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcAllocationPointer(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcExecutionStream(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcCopyStream(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcBlasHandle(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT sd::Pointer lcSolverHandle(OpaqueLaunchContext lc) ;
SD_LIB_EXPORT void ctxShapeFunctionOverride(OpaqueContext *ptr, bool reallyOverride) ;
SD_LIB_EXPORT void ctxPurge(OpaqueContext *ptr) ;
SD_LIB_EXPORT void ctxPurgeNoSync(OpaqueContext *ptr) ;
SD_LIB_EXPORT int binaryLevel() ;
SD_LIB_EXPORT int optimalLevel() ;
SD_LIB_EXPORT bool isMinimalRequirementsMet() ;
SD_LIB_EXPORT bool isOptimalRequirementsMet() ;
SD_LIB_EXPORT void ctxAllowHelpers(OpaqueContext *ptr, bool reallyAllow) ;
SD_LIB_EXPORT void ctxSetExecutionMode(OpaqueContext *ptr, int execMode) ;
SD_LIB_EXPORT sd::Pointer dbPrimaryBuffer(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT sd::Pointer dbSpecialBuffer(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void deleteDataBuffer(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbSetPrimaryBuffer(OpaqueDataBuffer *dataBuffer, sd::Pointer primaryBuffer, sd::LongType numBytes) ;
SD_LIB_EXPORT void dbSetSpecialBuffer(OpaqueDataBuffer *dataBuffer, sd::Pointer specialBuffer, sd::LongType numBytes) ;
SD_LIB_EXPORT void dbAllocatePrimaryBuffer(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbAllocateSpecialBuffer(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbExpandBuffer(OpaqueDataBuffer *dataBuffer, sd::LongType elements) ;
SD_LIB_EXPORT int dbUseCount(OpaqueDataBuffer* dataBuffer) ;
SD_LIB_EXPORT void dbSyncToSpecial(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbSyncToPrimary(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbForceSyncToPrimary(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbForceSyncToSpecial(OpaqueDataBuffer *dataBuffer) ;

/**
 * Batched asynchronous synchronization of multiple data buffers from host to device.
 * Uses multiple CUDA streams to transfer data in parallel, providing better performance
 * than individual synchronous transfers for model loading.
 *
 * @param buffers Array of OpaqueDataBuffer pointers to sync
 * @param bufferCount Number of buffers in the array
 * @param streamCount Number of CUDA streams to use for parallel transfers (typically 2-8)
 */
SD_LIB_EXPORT void batchSyncToSpecialAsync(OpaqueDataBuffer **buffers, int bufferCount, int streamCount);

SD_LIB_EXPORT void dbMigrate(OpaqueDataBuffer *dataBuffer) ;

/**
 * Async cross-device buffer copy: copies srcBuffer's device data into dstBuffer's device memory
 * using cudaMemcpyPeerAsync with stream-event synchronization.
 *
 * Flow:
 *   1. Issues cudaMemcpyPeerAsync(dst, dstDevice, src, srcDevice, bytes, dstStream)
 *   2. Marks dstBuffer as device-write-actual
 *
 * The caller is responsible for ensuring dstBuffer has an allocated special buffer
 * on the target device and that dstStream is the execution stream that will consume
 * the data. No host relay is involved — cudaMemcpyPeerAsync handles non-P2P staging
 * internally via the CUDA driver.
 *
 * @param dstBuffer  Destination OpaqueDataBuffer (must have special buffer on target device)
 * @param srcBuffer  Source OpaqueDataBuffer (device data must be actual)
 * @param dstStream  Stream on which to issue the copy (typically DSP execution stream).
 *                   If null, uses the default stream for dstBuffer's device.
 */
SD_LIB_EXPORT void dbAsyncCrossDeviceCopy(OpaqueDataBuffer *dstBuffer, OpaqueDataBuffer *srcBuffer, void *dstStream) ;

/**
 * Test hook: records one DataBuffer transfer under CUDA stream capture, then replays it.
 *
 * Captures `operation` onto a new stream of `captureDevice` (for operation 7, that device's per-thread stream)
 * with the calling thread's capture state set
 * the way the DSP capture paths set it: a pinned capture host workspace and, for operations 4 and 5 only, a
 * device workspace the hook owns, so every other special the operation writes must already be allocated.
 * Instantiates the graph and launches it `launches` times. Before each launch after the first, `refillBuffer`
 * (when non-null) is copied eagerly into the source for operations 0, 1, 6 and 7, otherwise into the destination.
 * Before every launch both buffers' host copies are overwritten with 0x5A bytes, so a replay that re-reads
 * host memory instead of its capture-time snapshot writes garbage. Replays re-read a device-actual source;
 * host data is recorded as a snapshot taken at capture. Afterwards the destination's special holds the
 * result, and the source's host copy holds the overwrite pattern.
 *
 * Operations: 0 = DataBuffer::memcpy(dst, src), 1 = dst.copyBufferFrom(src), 2 = dst.setToZeroBuffers(),
 * 3 = dst.syncToSpecial(), 4 = a DataBuffer built from src.primary() by the host-data constructor (its special
 * comes from the device workspace; copyBufferFromHost uploads src's length, which must not exceed dst's), then
 * DataBuffer::memcpy(dst, it), 5 = dst.expand(src's length) into the device workspace; src only supplies that
 * length, which must exceed dst's. After an expansion the hook moves dst out of the workspace with one more,
 * eager, expansion, so dst ends one element longer. 6 = memcpyAsync(dst.special(), src.special()) of src's
 * length, which must not exceed dst's, as a device-to-device copy onto the capture stream, 7 = operation 6
 * captured on cudaStreamPerThread, so memcpyAsync receives the per-thread handle. src is unused for 2 and 3.
 *
 * Restores the calling thread's device. Throws, naming the failing step; a failure after an expansion was
 * captured leaves dst pointing into the freed workspace, so it may only be released. CUDA only: other
 * backends throw.
 */
SD_LIB_EXPORT void dbCaptureAndReplay(OpaqueDataBuffer *dstBuffer, OpaqueDataBuffer *srcBuffer, OpaqueDataBuffer *refillBuffer, int captureDevice, int operation, int launches) ;

SD_LIB_EXPORT void dbTickHostRead(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbTickHostWrite(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbTickDeviceRead(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbTickDeviceWrite(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbExpand(OpaqueDataBuffer *dataBuffer, sd::LongType elements) ;
SD_LIB_EXPORT void dbClose(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbFreeBuffersOnly(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbFreeBuffersOnStream(OpaqueDataBuffer *dataBuffer, void *stream) ;
SD_LIB_EXPORT bool dbIsOwner(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbCloseGetDiagnostics(sd::LongType* outStats) ;
SD_LIB_EXPORT void dbCloseResetDiagnostics() ;
/**
 * Backend-neutral host-read counter (sd::DataBuffer::recordHostRead): every device-to-host
 * refresh of a DataBuffer's host copy, its byte total, and the reads of at least the
 * configured element count ("wide" reads; `&lt;= 0` switches wide counting off). The CPU backend
 * has no device copy and never records a read.
 */
SD_LIB_EXPORT sd::LongType dbHostReadCount() ;
SD_LIB_EXPORT sd::LongType dbHostReadBytes() ;
SD_LIB_EXPORT sd::LongType dbHostWideReadCount() ;
SD_LIB_EXPORT void dbSetHostWideReadThreshold(sd::LongType elements) ;
SD_LIB_EXPORT void dbResetHostReadStats() ;
SD_LIB_EXPORT int dbDeviceId(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT void dbSetDeviceId(OpaqueDataBuffer *dataBuffer, int deviceId) ;
SD_LIB_EXPORT int dbLocality(OpaqueDataBuffer *dataBuffer) ;
SD_LIB_EXPORT OpaqueDataBuffer* dbCreateView(OpaqueDataBuffer* dataBuffer, sd::LongType length) ;
SD_LIB_EXPORT OpaqueDataBuffer* dbAllocateDataBuffer(sd::LongType elements, int dataType, bool allocateBoth) ;
SD_LIB_EXPORT OpaqueDataBuffer* dbCreateExternalDataBuffer(sd::LongType elements, int dataType, sd::Pointer primary, sd::Pointer special) ;

/**
 * DataBuffer::copyBufferFrom: copies `bytes` (0 = as many as both buffers hold after their offsets) from the
 * source, starting `sourceOffset` elements in, into the target, starting `targetOffset` elements in. A closed
 * source copies nothing; a closed target throws.
 */
SD_LIB_EXPORT void dbCopyBufferFrom(OpaqueDataBuffer *target, OpaqueDataBuffer *source, sd::LongType bytes,
                                    sd::LongType targetOffset, sd::LongType sourceOffset) ;

/**
 * Test hooks for the DataTransferManager, on every backend (CUDA, CPU, Vulkan); where the backends differ is
 * noted below.
 *
 * Each hook runs one manager call on the calling thread inside `scope`: 0 = none, 1 = a thread-local CUDA
 * stream capture on cudaStreamPerThread that is ended and discarded after the call (the hook throws if the
 * capture cannot begin or end cleanly; CPU and Vulkan have no stream capture and throw), 2 = a DSP replay
 * scope. dtmTransfer, dtmCopyArray and dtmControl return the call's error message ("" when it succeeded) and
 * write their results into `result`, which must hold 16 doubles or be null. Exceptions the manager throws
 * propagate.
 *
 * dtmTransfer operations: 0 = transfer, 1 = transfer with async=true, 2 = p2pTransfer, 3 = p2pTransfer with
 * async=true, 4 = submitAsync with a callback that records its calls, 5 = an AsyncTransfer that is then waited
 * on, 6 = a raw copy that bypasses the manager and throws on failure: CUDA runs cudaMemcpyAsync
 * (cudaMemcpyDefault) on a new non-blocking stream of `srcDevice` (the current device when negative), Vulkan the
 * memory pool's synchronous copy for whichever pointers are pool device memory, pinned host memory counting as
 * host memory (`srcDevice` is not used), CPU memmove.
 * result: [0] success, [1] transfer id, [2] durationMs, [3] bandwidthGBps, [4] callback calls, [5] the id the
 * callback received, [6] the status the callback received, [7] isComplete (after submitAsync returns; before
 * the AsyncTransfer is waited on).
 */
SD_LIB_EXPORT const char* dtmTransfer(sd::Pointer src, sd::Pointer dst, sd::LongType bytes, int srcDevice, int dstDevice,
                                      int operation, int scope, double* result) ;
/**
 * dtmCopyArray operations: 0 = copyToDevice(src, dst, dstDevice), 1 = copyToHost(src, dst),
 * 2 = copyFromHost(src, dst, dstDevice), 3 = p2pCopy(src, dst, srcDevice, dstDevice); all with `async`.
 * result: [0] success, [1] transfer id, [2] durationMs, [3] bandwidthGBps.
 */
SD_LIB_EXPORT const char* dtmCopyArray(OpaqueNDArray src, OpaqueNDArray dst, int srcDevice, int dstDevice, int operation,
                                       bool async, int scope, double* result) ;
/**
 * dtmControl operations (`id` is `idOrBytes`; [n] are result slots):
 *   0 waitFor(id): [0] success, [1] transfer id, [2] durationMs, [3] bandwidthGBps, returns its error message
 *   1 isComplete(id): [0]          2 cancel(id): [0]          3 getPendingCount(): [0]
 *   4 waitAll()                    5 synchronizeDevice(device)                      6 synchronizeAll()
 *   7 getStats(): [0] total, [1] successful, [2] failed transfers, [3] bytes, [4] totalTimeMs,
 *     [5] average and [6] peak GB/s, [7..10] transfers and [11..14] bytes by direction
 *     (host-to-device, device-to-host, device-to-device, host-to-host)
 *   8 resetStats()                 9 setBandwidthTracking(idOrBytes != 0)
 *  10 initialize with a default ModelParallelConfig: [0] result, [1] its enableP2P, [2] its asyncCommunication
 *  11 isInitialized(): [0]         12 the manager's address: [0]
 *  13 isP2PAvailable(device, otherDevice): [0]
 *  14 enableP2P(device, otherDevice): [0], [1] the runtime error it left (CUDA: cudaGetLastError, cleared
 *     before the call; CPU and Vulkan keep no sticky error and report 0)
 *  15 estimateTransferTime(idOrBytes, device, otherDevice): [0]
 *  16 benchmarkBandwidth(device, otherDevice, idOrBytes, 0 = its default size): [0]
 *  17 the runtime's view of the address idOrBytes: [0] memory type as a cudaMemoryType value (0 = unknown to
 *     the runtime, 1 = host, 2 = device, 3 = managed), [1] its device. CUDA: cudaPointerGetAttributes. Vulkan:
 *     the memory pool's record (pinned host memory 1, every other pool allocation 2, unknown pointers 0 with
 *     device -1). CPU: always 0 and -1.
 *  18 wait for all work on `device` (the current device when negative): CUDA cudaDeviceSynchronize, Vulkan
 *     VulkanExecutionStream::synchronizeDevice, CPU nothing to wait for
 *  19 [0] the runtime's current device (CUDA cudaGetDevice, Vulkan VulkanDeviceManager::currentDeviceId, CPU
 *     AffinityManager::currentDeviceId), [1] AffinityManager::currentDeviceId
 *  20 DeviceManager::initialize(): [0]
 *  21 disableP2P(device, otherDevice): [1] the runtime error it left, as for 14
 *  22 getP2PBandwidth(device, otherDevice): [0], the GB/s the last benchmarkBandwidth of that pair recorded
 *  23 poolCaptureHold (CUDA only; test hook): idOrBytes is the action (0 to 11), `device` the device. 0 begins an own
 *     hold: a private stream gets a pool free, then a plain ThreadLocal capture of it is opened and left open on this
 *     thread. 1 ends it: [0] 1 when the capture survived, [1] the cudaStreamEndCapture code, [2] and [3] the pool bytes
 *     in use before the hold and after the owner's reclaim, [5] the claim depth the release left. 2 abandons an open
 *     hold. 3 publishes a private stream that carries a pool free; 4 claims it and opens a capture of it ([1] 1 when
 *     the gate was blocking); 5 reports [1] published stream tracked, [2] claimed streams, [3] pool host syncs in
 *     flight, [4] claimed-stream skips, [5] capture-query skips, [6] gate blocking, [7] pool bytes in use, [8] refused
 *     re-entrant claims; 6 destroys it; 7 holds it at a host function until 8 opens it; 9 holds this thread's
 *     launch stream on `device` at a host function until 10 opens it; 11 reports [0] 1 while that gate is blocking
 */
SD_LIB_EXPORT const char* dtmControl(int operation, sd::LongType idOrBytes, int device, int otherDevice, int scope,
                                     double* result) ;
/**
 * Allocates through the DataTransferManager. Kinds: 0 = pinned host memory, 1 = device memory on `deviceId`,
 * 2 = a staging buffer, 3 = a raw allocation on `deviceId` that bypasses the manager (CUDA cudaMalloc, Vulkan
 * VulkanMemoryPool::allocate, CPU malloc; the current device when negative). Raw allocations throw on failure.
 * dtmRelease frees a pointer of the same kind.
 */
SD_LIB_EXPORT sd::Pointer dtmAllocate(int kind, int deviceId, sd::LongType bytes) ;
SD_LIB_EXPORT void dtmRelease(int kind, int deviceId, sd::Pointer pointer) ;

/**
 * Test hook for the PipelineScheduler's stage-to-stage hand-off, on every backend (CUDA, CPU, Vulkan). Builds a
 * real two-stage PipelineScheduler and MicroBatch and hands `source` from the producing stage on `srcDevice` to
 * the consuming stage on `dstDevice` on the calling thread: gradients == false runs sendActivations then
 * receiveActivations from stage 0 to stage 1 (forward), gradients == true runs sendGradients then
 * receiveGradients from stage 1 to stage 0 (backward). Returns what the consuming stage received: `source`
 * itself when both stages are on the same device (the scheduler aliases it; do not delete it separately),
 * otherwise a new array on `dstDevice` holding the source's values that the caller owns and frees with
 * deleteNDArray. The calling thread's current device is unchanged on return. On failure (a null source, a
 * device the backend does not have, a failed copy) returns null and sets the error context
 * (lastErrorCode/lastErrorMessage).
 */
SD_LIB_EXPORT OpaqueNDArray pipelineSchedulerHandoff(OpaqueNDArray source, int srcDevice, int dstDevice,
                                                     bool gradients) ;

/**
 * Test hook for PipelineScheduler schedule generation, on every backend; nothing executes and no device is touched.
 * Builds a scheduler with `numStages` stages and `numMicroBatches` micro-batches, selects `schedule` (PipelineSchedule
 * ordinal: 0 GPIPE, 1 ONE_F_ONE_B, 2 INTERLEAVED_1F1B, 3 ZERO_BUBBLE, 4 ASYNC) and writes the first
 * min(count, capacity) entries in list order to `out`, four ints each: timeStep, stageId, microBatchId, isForward
 * (1 forward, 0 backward). Returns the entry count. On failure (numStages or numMicroBatches below 1, an unknown
 * schedule, a negative capacity, a null `out` with `capacity &gt; 0`) returns -1 and sets the error context.
 */
SD_LIB_EXPORT int pipelineSchedulerSchedule(int numStages, int numMicroBatches, int schedule, int* out, int capacity) ;

/**
 * Create an externalized data buffer that is ALREADY marked as constant.
 * This is critical for preventing race conditions where the Java GC can
 * finalize the buffer before setConstant() is called.
 *
 * The constant flag is set IN NATIVE CODE before returning to Java,
 * eliminating the race window between buffer creation and marking constant.
 *
 * @param elements Number of elements
 * @param dataType Data type integer
 * @param primary Primary (host) pointer
 * @param special Special (device) pointer
 * @return Buffer that is already marked as constant and will never be deallocated
 */
SD_LIB_EXPORT OpaqueDataBuffer* dbCreateConstantExternalDataBuffer(sd::LongType elements, int dataType, sd::Pointer primary, sd::Pointer special) ;

/**
 * Set the constant flag on an OpaqueDataBuffer.
 * Constant buffers (like shape info) should never be freed by the deallocator.
 * This propagates the flag from Java to the native InteropDataBuffer.
 *
 * @param dataBuffer The buffer to mark as constant
 * @param isConstant true to mark as constant, false otherwise
 * @return true if the flag was successfully set, false if the buffer was invalid
 *         (already closed or freed). If false is returned, the buffer may have
 *         been deallocated by GC and should not be used.
 */
SD_LIB_EXPORT bool dbSetConstant(OpaqueDataBuffer *dataBuffer, bool isConstant);

/**
 * Check if a buffer is marked as constant.
 */
SD_LIB_EXPORT bool dbIsConstant(OpaqueDataBuffer *dataBuffer);

// =====================================================
// DSP Lifecycle Gates — query DSP (DynamicShapePlan) state from Java
// so the slot-by-slot execution path can defer writes/syncs/closes that
// would race a live DSP capture or replay. See
// libnd4j/include/graph/DspLifecycleContext.h for semantics.
// =====================================================

/**
 * True if the underlying DataBuffer is registered in one or more frozen DSP
 * plans. Frozen plans have baked the buffer address into captured CUDA graphs
 * or slot contexts; the buffer must not be closed, reallocated, or content-
 * overwritten outside DSP's own reconciliation path.
 */
SD_LIB_EXPORT bool dbIsFrozenPlanRegistered(OpaqueDataBuffer *dataBuffer);

/**
 * True if `dataBuffer` is DSP-protected (frozen plan ref OR constant flag).
 * This is the single gate the slot-by-slot close() and resync paths consult.
 */
SD_LIB_EXPORT bool dbDspProtects(OpaqueDataBuffer *dataBuffer);

/**
 * True iff the current thread is inside a DSP graph capture session. Returns
 * the tl_graphExecutionActive flag managed by NativeDynamicShapePlan.
 */
SD_LIB_EXPORT bool dspIsCaptureActive();

/**
 * True iff the current thread is executing under a DSP-owned stream (replay
 * path or post-capture slot execution on tl_dspExecutionStream).
 */
SD_LIB_EXPORT bool dspIsReplayActive();

/**
 * True iff DSP owns the current thread's execution in ANY form (capture OR
 * replay OR slot-by-slot fallback with an active DSP stream). This is the
 * coarse gate Java uses to decide whether to skip tick/sync/close.
 */
SD_LIB_EXPORT bool dspIsOwned();

/**
 * Returns true iff the slot-by-slot path should skip issuing
 * `syncToSpecial` on this buffer before executing an op. True when DSP
 * owns the thread AND the buffer is DSP-protected.
 */
SD_LIB_EXPORT bool dspShouldSkipResync(OpaqueDataBuffer *dataBuffer);

/**
 * Returns true iff a slot-by-slot close() on this buffer must be deferred
 * to avoid freeing memory DSP still references.
 */
SD_LIB_EXPORT bool dspShouldDeferClose(OpaqueDataBuffer *dataBuffer);

/**
 * Process-wide DspExecutionMode (see graph/DspLifecycleContext.h).
 *   0 = LEGACY_UNAWARE, 1 = COEXIST_SAFE (default), 2 = STRICT_ISOLATED.
 */
SD_LIB_EXPORT int  dspGetExecutionMode();
SD_LIB_EXPORT void dspSetExecutionMode(int mode);

// =====================================================
// Transfer Metrics API - for tracking device transfers
// =====================================================

/**
 * Enable or disable transfer metrics collection
 */
SD_LIB_EXPORT void transferMetricsSetEnabled(bool enabled);

/**
 * Check if transfer metrics are enabled
 */
SD_LIB_EXPORT bool transferMetricsIsEnabled();

/**
 * Enable or disable individual transfer logging
 */
SD_LIB_EXPORT void transferMetricsSetLogTransfers(bool log);

/**
 * Set minimum bytes threshold for logging individual transfers
 */
SD_LIB_EXPORT void transferMetricsSetMinBytesForLogging(sd::LongType bytes);

/**
 * Get total bytes transferred (H2D)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetH2DBytes();

/**
 * Get total bytes transferred (D2H)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetD2HBytes();

/**
 * Get total bytes transferred (D2D within device)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetD2DBytes();

/**
 * Get total bytes transferred (P2P between devices)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetP2PBytes();

/**
 * Get total transfer count (H2D)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetH2DCount();

/**
 * Get total transfer count (D2H)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetD2HCount();

/**
 * Get total transfer count (D2D)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetD2DCount();

/**
 * Get total transfer count (P2P)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetP2PCount();

/**
 * Get total transfer time in nanoseconds (all types)
 */
SD_LIB_EXPORT sd::LongType transferMetricsGetTotalTimeNs();

/**
 * Get transfer overhead as percentage of op execution time
 */
SD_LIB_EXPORT double transferMetricsGetOverheadPercent();

/**
 * Reset all transfer metrics
 */
SD_LIB_EXPORT void transferMetricsReset();

/**
 * Print transfer metrics summary to stdout
 */
SD_LIB_EXPORT void transferMetricsPrintSummary();

SD_LIB_EXPORT void setShapeBuffer(sd::LongType *inputShapeData,sd::DataType dt,sd::LongType *bufferToSet,char order,int elementWiseStride,bool isEmpty,bool isView) ;
SD_LIB_EXPORT OpaqueConstantShapeBuffer cacheAndStoreShapeBuffer(sd::LongType *shapeInfo);
SD_LIB_EXPORT OpaqueConstantShapeBuffer shapeBuffer(int rank, sd::LongType* shape, sd::LongType* strides,
                                                    sd::DataType dtype, char order, sd::LongType ews, bool empty);
SD_LIB_EXPORT OpaqueConstantShapeBuffer shapeBufferEx(int rank, sd::LongType* shape, sd::LongType* strides,
                                                      sd::DataType dtype, char order, sd::LongType ews,
                                                      sd::LongType extras);

SD_LIB_EXPORT OpaqueDataBuffer *allocateDataBuffer(sd::LongType elements, int dataType, bool allocateBoth);


SD_LIB_EXPORT  OpaqueLaunchContext defaultLaunchContext();

SD_LIB_EXPORT sd::Pointer lcScalarPointer(OpaqueLaunchContext* lc);

SD_LIB_EXPORT sd::Pointer lcReductionPointer(OpaqueLaunchContext* lc);

SD_LIB_EXPORT sd::Pointer lcAllocationPointer(OpaqueLaunchContext* lc);

SD_LIB_EXPORT sd::Pointer lcExecutionStream(OpaqueLaunchContext* lc);

SD_LIB_EXPORT sd::Pointer lcCopyStream(OpaqueLaunchContext* lc);

SD_LIB_EXPORT sd::Pointer lcBlasHandle(OpaqueLaunchContext* lc);
SD_LIB_EXPORT  long numpyHeaderLengthWordSize(sd::Pointer shapeBuffer,long wordSize);
SD_LIB_EXPORT  long numpyHeaderLength(OpaqueDataBuffer *opaqueDataBuffer,sd::Pointer shapeBuffer);
SD_LIB_EXPORT sd::Pointer shapeBufferForNumpyHeader(sd::Pointer npyArray);
SD_LIB_EXPORT  sd::Pointer numpyHeaderForNd4j(sd::Pointer data, sd::Pointer shapeBuffer, sd::LongType wordSize,
                                              sd::LongType* headerSize) ;
SD_LIB_EXPORT  sd::Pointer numpyFromNd4j(sd::Pointer data, sd::Pointer shapeBuffer, sd::LongType wordSize);
SD_LIB_EXPORT  sd::Pointer shapeBufferForNumpyHeader(sd::Pointer npyArray);
SD_LIB_EXPORT  sd::Pointer dataPointForNumpyHeader(sd::Pointer npyArray);
SD_LIB_EXPORT  sd::Pointer dataPointForNumpyStruct(sd::Pointer npyArrayStruct);
SD_LIB_EXPORT  sd::Pointer dataPointForNumpy(sd::Pointer npyArray);
SD_LIB_EXPORT  sd::Pointer numpyFromFile(std::string path);
SD_LIB_EXPORT  void *mapFromNpzFile(std::string path);
SD_LIB_EXPORT  int getNumNpyArraysInMap(void *map);
SD_LIB_EXPORT  const char *getNpyArrayNameFromMap(void *map, int index, char *nameBuffer);
SD_LIB_EXPORT  void *getNpyArrayFromMap(void *map, int index);
SD_LIB_EXPORT  int dataTypeFromNpyHeader(void *header);
SD_LIB_EXPORT  void *getNpyArrayData(void *npArray);
SD_LIB_EXPORT  int getNpyArrayRank(void *npArray);
SD_LIB_EXPORT  sd::LongType *getNpyArrayShape(void *npArray);
SD_LIB_EXPORT  char getNpyArrayOrder(void *npArray);
SD_LIB_EXPORT  int getNpyArrayElemSize(void *npArray);
SD_LIB_EXPORT  void deleteNPArrayStruct(void *npArray);
SD_LIB_EXPORT long numpyHeaderLengthWordSize(sd::Pointer shapeBuffer,long wordSize);
SD_LIB_EXPORT long numpyHeaderLength(OpaqueDataBuffer *opaqueDataBuffer,sd::Pointer shapeBuffer);
SD_LIB_EXPORT  void deleteNPArrayMap(void *map);
SD_LIB_EXPORT  int elementSizeForNpyArray(sd::Pointer npyArray);
SD_LIB_EXPORT  int elementSizeForNpyArrayHeader(sd::Pointer npyArray);
SD_LIB_EXPORT  void releaseNumpy(sd::Pointer npyArray);
SD_LIB_EXPORT sd::Pointer shapeBufferForNumpy(sd::Pointer npyArray) ;
SD_LIB_EXPORT int dataTypeFromNpyHeader(void* header);

SD_LIB_EXPORT std::vector<OpaqueDataBuffer *> intermediateResults(OpaqueContext *contextPointer);
SD_LIB_EXPORT std::vector<const sd::LongType *> intermediateResultsShapeInfo(OpaqueContext *contextPointer);
SD_LIB_EXPORT void setIntermediateResult(OpaqueContext* contextPointer, int index, OpaqueDataBuffer* buffer,
                                         OpaqueDataBuffer* shapeInfo, sd::LongType dataOffset);
SD_LIB_EXPORT void pushIntermediateResult(OpaqueContext* contextPointer, OpaqueDataBuffer* buffer,
                                          OpaqueDataBuffer* shapeInfo, sd::LongType offset);
SD_LIB_EXPORT OpaqueDataBuffer  * intermediateResultDataAt(int index, OpaqueContext *contextPointer);
SD_LIB_EXPORT const sd::LongType * intermediateResultShapeInfoAt(int index, OpaqueContext *contextPointer);
SD_LIB_EXPORT const char *lastErrorMessage();
SD_LIB_EXPORT int lastErrorCode();
SD_LIB_EXPORT void clearLastError();
SD_LIB_EXPORT void triggerLeakCheck();
SD_LIB_EXPORT void enableNDArrayTracking();
SD_LIB_EXPORT void disableNDArrayTracking();
SD_LIB_EXPORT void enableDataBufferTracking();
SD_LIB_EXPORT void disableDataBufferTracking();
SD_LIB_EXPORT void enableTADCacheTracking();
SD_LIB_EXPORT void disableTADCacheTracking();
SD_LIB_EXPORT void enableShapeCacheTracking();
SD_LIB_EXPORT void disableShapeCacheTracking();
SD_LIB_EXPORT void enableOpContextTracking();
SD_LIB_EXPORT void disableOpContextTracking();

/**
 * Set the current operation context for allocation tracking.
 * All allocations (NDArray, DataBuffer) made while an op context is set
 * will be tagged with the operation name for per-op leak analysis.
 * @param opName The name of the operation (e.g., "matmul", "add", "conv2d")
 *               Pass nullptr to clear the context.
 */
SD_LIB_EXPORT void setLifecycleOpContext(const char* opName);

/**
 * Clear the current operation context for allocation tracking.
 * Subsequent allocations will be tagged as "(unknown)" in leak reports.
 */
SD_LIB_EXPORT void clearLifecycleOpContext();

/**
 * Get the current operation context for allocation tracking.
 * @return The current operation name, or empty string if none is set
 */
SD_LIB_EXPORT const char* getLifecycleOpContext();

/**
 * Enable operation execution logging for crash detection.
 * When enabled (and SD_GCC_FUNCTRACE is defined), all operation executions
 * are logged to a file with full unified C++/Java stack traces.
 * The log file survives crashes and can be used for post-mortem debugging.
 *
 * Log files are located at: /tmp/nd4j_op_execution_&lt;PID&gt;.log
 * (or $SD_OP_LOG_DIR if set)
 *
 * NOTE: Only available when built with -Dlibnd4j.calltrace=ON
 */
SD_LIB_EXPORT void enableOpExecutionLogging();

/**
 * Disable operation execution logging.
 * No-op if SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void disableOpExecutionLogging();

/**
 * Check if operation execution logging is currently enabled.
 * @return true if logging is enabled, false otherwise
 */
SD_LIB_EXPORT bool isOpExecutionLoggingEnabled();

/**
 * Get the current operation execution log file path.
 * Returns empty string if logging is not enabled or not available.
 *
 * @return C-string containing the log file path (caller must NOT free this)
 */
SD_LIB_EXPORT const char* getOpExecutionLogPath();

/**
 * The Vulkan SPIR-V disk-cache ABI version string (every cache .meta's
 * "cacheAbi" field, graph/vulkan/VulkanSpirvDiskCache.h's abiVersion()).
 * Read-only native identity, not a settable configuration option: Java-side
 * contract tests (SdxVulkanCacheAbiContractTest) assert against THIS accessor
 * instead of regex-scraping the literal out of VulkanSpirvDiskCache.cpp's
 * source text.
 *
 * @return the ABI string on a Vulkan-enabled build; an empty string on a
 *         backend with no Vulkan SPIR-V disk cache (CPU, CUDA, ...).
 */
SD_LIB_EXPORT const char* vulkanSpirvDiskCacheAbi();

/**
 * Size report of every persistent native disk cache this artifact owns
 * (graph/DiskCacheInventory.h): per tier its directories, entries, bytes and
 * stale bytes, stale bytes by reason, and the `topOps` largest ops (all when
 * negative). Tab-separated DISK_CACHE_TIER / DISK_CACHE_STALE / DISK_CACHE_OP
 * lines. The returned string is valid until the calling thread's next call.
 */
SD_LIB_EXPORT const char* nativeDiskCacheReport(int topOps);

/**
 * Purge native disk-cache entries: `tier` is a tier name or "all", `scope` is
 * "all", "stale" or "op" (entries recording exactly `opName`). Returns the
 * bytes removed, or -1 for an unknown tier/scope or an "op" scope without op.
 */
SD_LIB_EXPORT sd::LongType purgeNativeDiskCache(const char* tier, const char* scope, const char* opName);

/**
 * Get the current operation execution log contents as a string.
 * Useful for retrieving recent execution history for debugging.
 *
 * @param maxBytes Maximum bytes to read (0 = read entire file)
 * @param fromEnd If true, read from end of file (most recent entries)
 * @return C-string containing the log contents (caller must NOT free this)
 */
SD_LIB_EXPORT const char* getOpExecutionLogContents(size_t maxBytes, bool fromEnd);

/**
 * Force a flush of the operation execution log to disk.
 * The logger flushes after each operation by default, but this
 * can be called manually for explicit checkpointing.
 */
SD_LIB_EXPORT void dumpOpExecutionLog();

/**
 * Manually dump current state to the operation execution log.
 * Useful for checkpointing at specific points in code.
 *
 * @param message Optional message to include in the dump
 */
SD_LIB_EXPORT void dumpOpExecutionState(const char* message);

// -----------------------------------------------------------------
// Allocation Logging API (SD_GCC_FUNCTRACE only)
// Similar to OpExecutionLogging, but focuses on tracking NDArray
// and OpContext allocations for understanding memory growth patterns
// -----------------------------------------------------------------

/**
 * Get the current allocation log file path.
 * Allocation logging is always active in functrace builds (SD_GCC_FUNCTRACE).
 * Returns empty string if functrace is not enabled.
 *
 * Log file location: /tmp/nd4j_allocations_&lt;PID&gt;.log (configurable via SD_ALLOCATION_LOG_DIR)
 *
 * @return C-string containing the log file path (caller must NOT free this)
 */
SD_LIB_EXPORT const char* getAllocationLogPath();

/**
 * Set the current allocation context (operation name) for lifecycle tracking.
 * This is used to associate memory allocations with the operation that triggered them.
 * The context is thread-local, so each thread can have its own context.
 *
 * Call this before creating ops/arrays to tag allocations with the op name.
 * Call clearAllocationContext() when done.
 *
 * @param opName The operation name to associate with allocations (e.g., "Sum", "Mean", "Concat")
 */
SD_LIB_EXPORT void setAllocationContext(const char* opName);

/**
 * Clear the current allocation context for this thread.
 * Call this after op creation/execution to stop tagging allocations.
 */
SD_LIB_EXPORT void clearAllocationContext();

/**
 * Update the Java stack trace for an existing NDArray allocation record.
 * This is called from Java after creating an OpaqueNDArray to provide the full Java stack trace
 * captured before the JNI boundary. This gives much better context than capturing the stack
 * trace from within native code.
 *
 * @param array The OpaqueNDArray whose allocation record should be updated
 * @param javaStackTrace The full Java stack trace as a string
 */
SD_LIB_EXPORT void updateAllocationJavaStackTrace(OpaqueNDArray array, const char* javaStackTrace);

// ===============================
// Java-side Lifecycle Recording API
// These functions are called from Java to record allocation/deallocation events
// for lifecycle tracking. They delegate to the corresponding C++ lifecycle trackers.
// ===============================

/**
 * Record an NDArray allocation from Java side.
 * @param array The OpaqueNDArray that was allocated
 * @param size Size in bytes
 * @param dataType Data type of the array
 * @param isView Whether this is a view of another array
 */
SD_LIB_EXPORT void recordJavaNDArrayAllocation(OpaqueNDArray array, long size, int dataType, bool isView);

/**
 * Record an NDArray deallocation from Java side.
 * @param array The OpaqueNDArray being deallocated
 */
SD_LIB_EXPORT void recordJavaNDArrayDeallocation(OpaqueNDArray array);

/**
 * Record a DataBuffer allocation from Java side.
 * @param buffer The OpaqueDataBuffer that was allocated
 * @param size Size in bytes
 * @param dataType Data type of the buffer
 * @param isWorkspace Whether this buffer is from a workspace
 */
SD_LIB_EXPORT void recordJavaDataBufferAllocation(OpaqueDataBuffer *buffer, long size, int dataType, bool isWorkspace);

/**
 * Record a DataBuffer deallocation from Java side.
 * @param buffer The OpaqueDataBuffer being deallocated
 */
SD_LIB_EXPORT void recordJavaDataBufferDeallocation(OpaqueDataBuffer *buffer);

/**
 * Record an OpContext allocation from Java side.
 * @param context The OpaqueContext that was allocated
 * @param nodeId Node ID for the context
 * @param fastpathInSize Size of fastpath input arrays
 * @param fastpathOutSize Size of fastpath output arrays
 * @param intermediateResultsSize Size of intermediate results
 * @param handlesSize Size of handles
 * @param hasWorkspace Whether context has workspace
 * @param isFastPath Whether this is a fastpath context
 */
SD_LIB_EXPORT void recordJavaOpContextAllocation(OpaqueContext *context, int nodeId, long fastpathInSize, long fastpathOutSize, long intermediateResultsSize, long handlesSize, bool hasWorkspace, bool isFastPath);

/**
 * Record an OpContext deallocation from Java side.
 * @param context The OpaqueContext being deallocated
 */
SD_LIB_EXPORT void recordJavaOpContextDeallocation(OpaqueContext *context);

/**
 * Clear all cached TAD packs to prevent memory leaks during testing.
 * This frees all TadPack objects stored in the TAD cache.
 * NOTE: Will return early without action if setTADCacheShutdownInProgress(true) was called.
 */
SD_LIB_EXPORT void clearTADCache();

/**
 * Marks that shutdown is in progress.
 * Call this early in JVM shutdown (e.g., from a shutdown hook)
 * to prevent SIGSEGV crashes during cache cleanup.
 *
 * During JVM/static destruction, memory allocators may have been destroyed,
 * leaving corrupted pointers in cached data structures. Setting this flag
 * causes clearTADCache() and similar functions to skip tree traversal,
 * letting the OS safely reclaim memory at process exit instead.
 *
 * @param inProgress true to mark shutdown in progress, false otherwise
 */
SD_LIB_EXPORT void setTADCacheShutdownInProgress(bool inProgress);

/**
 * Check if TAD cache shutdown is in progress.
 * @return true if shutdown is marked as in progress
 */
SD_LIB_EXPORT bool isTADCacheShutdownInProgress();

/**
 * Clears all cached shape buffers.
 * This frees all ConstantShapeBuffer objects stored in the shape cache.
 * Called during application shutdown to prevent memory leaks.
 * NOTE: Will return early without action if setShapeCacheShutdownInProgress(true) was called.
 */
SD_LIB_EXPORT void clearShapeCache();

/**
 * Marks that shutdown is in progress for the shape cache.
 *
 * When set to true, clearShapeCache() becomes a no-op to avoid segfaults
 * during JVM/application shutdown when buffers may still have external
 * references or memory allocators may be in an inconsistent state.
 *
 * @param inProgress true to mark shutdown in progress, false otherwise
 */
SD_LIB_EXPORT void setShapeCacheShutdownInProgress(bool inProgress);

/**
 * Check if shape cache shutdown is in progress.
 * @return true if setShapeCacheShutdownInProgress(true) was called
 */
SD_LIB_EXPORT bool isShapeCacheShutdownInProgress();

/**
 * Get the total number of cached shape buffer entries.
 * @return Total number of cached shape buffers across all stripes
 */
SD_LIB_EXPORT sd::LongType getShapeCachedEntries();

/**
 * Get the total memory used by cached shape buffers in bytes.
 * @return Total memory used in bytes
 */
SD_LIB_EXPORT sd::LongType getShapeCachedBytes();

/**
 * Get the peak number of shape entries that were cached simultaneously.
 * @return Peak number of cached shape buffers
 */
SD_LIB_EXPORT sd::LongType getShapePeakCachedEntries();

/**
 * Get the peak memory usage by cached shape buffers in bytes.
 * @return Peak memory usage in bytes
 */
SD_LIB_EXPORT sd::LongType getShapePeakCachedBytes();

/**
 * Get the total number of cached TAD pack entries.
 * @return Total number of cached TAD packs across all stripes
 */
SD_LIB_EXPORT sd::LongType getTADCachedEntries();

/**
 * Get the total memory used by cached TAD packs in bytes.
 * This includes both shape_info and offset buffer sizes.
 * @return Total memory used in bytes
 */
SD_LIB_EXPORT sd::LongType getTADCachedBytes();

/**
 * Get the peak number of TAD pack entries that were cached simultaneously.
 * @return Peak number of cached TAD packs
 */
SD_LIB_EXPORT sd::LongType getTADPeakCachedEntries();

/**
 * Get the peak memory usage by cached TAD packs in bytes.
 * @return Peak memory usage in bytes
 */
SD_LIB_EXPORT sd::LongType getTADPeakCachedBytes();

/**
 * Get a string representation of the shape cache for debugging.
 * The returned string must be freed by the caller using freeString().
 *
 * @param maxDepth Maximum depth to traverse (default: 10, -1 for unlimited)
 * @param maxEntries Maximum number of entries to show (default: 100, -1 for unlimited)
 * @return String representation of the shape cache
 */
SD_LIB_EXPORT const char* getShapeCacheString(int maxDepth, int maxEntries);

/**
 * Get a string representation of the TAD cache for debugging.
 * The returned string must be freed by the caller using freeString().
 *
 * @param maxDepth Maximum depth to traverse (default: 10, -1 for unlimited)
 * @param maxEntries Maximum number of entries to show (default: 100, -1 for unlimited)
 * @return String representation of the TAD cache
 */
SD_LIB_EXPORT const char* getTADCacheString(int maxDepth, int maxEntries);

/**
 * Free a string returned by native code.
 * @param ptr String pointer to free
 */
SD_LIB_EXPORT void freeString(const char* ptr);

/**
 * Checks operation counter and automatically clears TAD/Shape caches periodically.
 * Called internally from operation execution entry points to prevent cache accumulation
 * during testing. Configurable via SD_CACHE_CLEANUP_INTERVAL and SD_AUTO_CACHE_CLEANUP
 * environment variables.
 *
 * Note: This function is available regardless of SD_GCC_FUNCTRACE build flag.
 * When SD_GCC_FUNCTRACE is disabled, it becomes a no-op stub.
 */
SD_LIB_EXPORT void checkAndCleanupCaches();

// Lifecycle tracking API
// NOTE: These functions are always declared but only fully functional with SD_GCC_FUNCTRACE.
// When SD_GCC_FUNCTRACE is not defined, stub implementations provide no-op behavior.

/**
 * Initializes lifecycle crash handlers to capture crash dumps.
 *
 * This must be called after JVM is fully initialized to ensure
 * the crash handler properly chains to JVM's hs_err generation.
 *
 * If called during library load (too early), the crash handler will capture
 * SIG_DFL instead of JVM's crash handler, preventing hs_err file generation.
 *
 * Safe to call multiple times - only initializes once.
 *
 * Recommended: Call from Java after NativeOpsHolder initialization.
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void initializeLifecycleCrashHandlers();

/**
 * Returns NDArray lifecycle statistics as a JSON string.
 * The returned string must be freed by the caller using freeString().
 *
 * JSON format:
 * {
 *   "total_allocations": &lt;count&gt;,
 *   "total_deallocations": &lt;count&gt;,
 *   "current_live": &lt;count&gt;,
 *   "peak_live": &lt;count&gt;,
 *   "current_bytes": &lt;bytes&gt;,
 *   "peak_bytes": &lt;bytes&gt;,
 *   "double_frees": &lt;count&gt;
 * }
 *
 * NOTE: Returns empty JSON "{}" when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT const char* getNDArrayLifecycleStats();

/**
 * Returns DataBuffer lifecycle statistics as a JSON string.
 * The returned string must be freed by the caller using freeString().
 *
 * JSON format:
 * {
 *   "primary": {
 *     "total_allocations": &lt;count&gt;,
 *     "total_deallocations": &lt;count&gt;,
 *     "current_live": &lt;count&gt;,
 *     "current_bytes": &lt;bytes&gt;,
 *     "peak_bytes": &lt;bytes&gt;
 *   },
 *   "special": {
 *     "total_allocations": &lt;count&gt;,
 *     "total_deallocations": &lt;count&gt;,
 *     "current_live": &lt;count&gt;,
 *     "current_bytes": &lt;bytes&gt;,
 *     "peak_bytes": &lt;bytes&gt;
 *   },
 *   "double_frees": &lt;count&gt;
 * }
 *
 * NOTE: Returns empty JSON "{}" when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT const char* getDataBufferLifecycleStats();

/**
 * Generates a flamegraph SVG file for NDArray allocations.
 * @param outputPath Path where the SVG file should be written
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateNDArrayAllocationFlamegraph(const char* outputPath);

/**
 * Generates a flamegraph SVG file for NDArray deallocations.
 * @param outputPath Path where the SVG file should be written
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateNDArrayDeallocationFlamegraph(const char* outputPath);

/**
 * Generates a flamegraph SVG file for DataBuffer allocations.
 * @param outputPath Path where the SVG file should be written
 * @param bufferType 0 = PRIMARY (host), 1 = SPECIAL (device)
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateDataBufferAllocationFlamegraph(const char* outputPath, int bufferType);

/**
 * Generates a flamegraph SVG file for DataBuffer deallocations.
 * @param outputPath Path where the SVG file should be written
 * @param bufferType 0 = PRIMARY (host), 1 = SPECIAL (device)
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateDataBufferDeallocationFlamegraph(const char* outputPath, int bufferType);

/**
 * Generates a detailed leak report showing all currently live allocations.
 * @param outputPath Path where the report file should be written
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateLifecycleLeakReport(const char* outputPath);

/**
 * Get constant cache statistics for a specific device.
 * @param deviceId The device ID (0 for CPU, 0+ for CUDA devices)
 * @return Number of bytes cached for constants
 */
SD_LIB_EXPORT sd::LongType getConstantCacheBytes(int deviceId);

/**
 * Get TAD cache statistics.
 * @return Number of cached TAD entries
 */
SD_LIB_EXPORT sd::LongType getTadCacheEntries();

/**
 * Get TAD cache memory usage in bytes.
 * @return Number of bytes used by TAD cache
 */
SD_LIB_EXPORT sd::LongType getTadCacheBytes();

/**
 * Clear constant cache for all devices.
 */
SD_LIB_EXPORT void clearConstantCache();

/**
 * Clear TAD cache.
 */
SD_LIB_EXPORT void clearTadCache();

/**
 * Generates a comprehensive leak source analysis report combining data from ALL lifecycle trackers.
 *
 * This function analyzes undeleted allocations across all 5 lifecycle trackers:
 * - NDArrayLifecycleTracker
 * - DataBufferLifecycleTracker
 * - TADCacheLifecycleTracker
 * - ShapeCacheLifecycleTracker
 * - OpContextLifecycleTracker
 *
 * For each allocation source (Java method or C++ function), the report shows:
 * - Total number of undeleted allocations
 * - Breakdown by object type (NDArray, DataBuffer, TAD, Shape, OpContext)
 * - Total bytes leaked
 * - Example stack traces (both Java and C++)
 *
 * Results are sorted by total leak count, making it easy to identify the top leak sources.
 *
 * @param outputDir Directory where report files should be written (e.g., "./leak_reports")
 *                  If NULL or empty, uses current directory.
 *
 * Output files generated:
 * - comprehensive_leak_report.txt - Detailed report with top 50 leak sources
 * - Console output shows top 20 leak sources summary
 *
 * Example usage from Java:
 *   Nd4j.getNativeOps().generateComprehensiveLeakAnalysis("./leak_reports");
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateComprehensiveLeakAnalysis(const char* outputDir);

/**
 * Generate temporal leak analysis report showing leak velocity over time windows.
 *
 * @param outputPath Path to output file
 * @param windowCount Number of time windows to analyze (default: 10)
 * @param windowDurationSec Duration of each window in seconds (default: 30.0)
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateNDArrayTemporalLeakReport(const char* outputPath, int windowCount, double windowDurationSec);
SD_LIB_EXPORT void generateTADCacheTemporalLeakReport(const char* outputPath, int windowCount, double windowDurationSec);

/**
 * Capture a snapshot of current leak state for differential analysis.
 *
 * @return Snapshot ID (use with generateSnapshotDiff)
 *
 * NOTE: Returns 0 when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT sd::LongType captureNDArrayLeakSnapshot();
SD_LIB_EXPORT sd::LongType captureTADCacheLeakSnapshot();

/**
 * Generate differential report comparing two snapshots.
 *
 * @param snapshot1 First snapshot ID
 * @param snapshot2 Second snapshot ID
 * @param outputPath Path to output file
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void generateNDArraySnapshotDiff(sd::LongType snapshot1, sd::LongType snapshot2, const char* outputPath);
SD_LIB_EXPORT void generateTADCacheSnapshotDiff(sd::LongType snapshot1, sd::LongType snapshot2, const char* outputPath);

/**
 * Clear all stored snapshots to free memory.
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void clearNDArraySnapshots();
SD_LIB_EXPORT void clearTADCacheSnapshots();

// ===============================
// DeallocatorService Lifecycle Tracking
// Records Java-side deallocation statistics from DeallocatorService
// to be merged with C++ lifecycle trackers in UnifiedMemoryReporter
// ===============================

/**
 * Records a snapshot of DeallocatorService statistics from Java.
 * Called by Java DeallocatorService to push its time-series tracking data.
 *
 * @param totalAllocations Total number of allocations tracked
 * @param totalDeallocations Total number of deallocations tracked
 * @param totalBytesAllocated Total bytes allocated
 * @param totalBytesDeallocated Total bytes deallocated
 * @param peakLiveCount Peak number of live objects observed
 * @param peakBytes Peak bytes in use observed
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void recordDeallocatorServiceSnapshot(
    sd::LongType totalAllocations, sd::LongType totalDeallocations,
    sd::LongType totalBytesAllocated, sd::LongType totalBytesDeallocated,
    sd::LongType peakLiveCount, sd::LongType peakBytes);

/**
 * Enables DeallocatorService lifecycle tracking on the C++ side.
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void enableDeallocatorServiceTracking();

/**
 * Disables DeallocatorService lifecycle tracking on the C++ side.
 *
 * NOTE: No-op when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT void disableDeallocatorServiceTracking();

/**
 * Checks if DeallocatorService tracking is enabled.
 *
 * @return true if tracking is enabled
 *
 * NOTE: Always returns false when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT bool isDeallocatorServiceTrackingEnabled();

/**
 * Gets the current live count from DeallocatorService tracker.
 *
 * @return current live count (allocations - deallocations)
 *
 * NOTE: Returns 0 when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT sd::LongType getDeallocatorServiceLiveCount();

/**
 * Gets the current bytes in use from DeallocatorService tracker.
 *
 * @return current bytes in use (allocated - deallocated)
 *
 * NOTE: Returns 0 when SD_GCC_FUNCTRACE is not defined.
 */
SD_LIB_EXPORT sd::LongType getDeallocatorServiceBytesInUse();

// =====================================================
// Op Timing Tracker API
// =====================================================

/**
 * Enable op timing tracker.
 * @param enabled 1 to enable, 0 to disable
 * @param detailed 1 for phase-level timing, 0 for total-only
 */
SD_LIB_EXPORT void setOpTimingEnabled(int enabled, int detailed);

/**
 * Enable op timing with Chrome trace export.
 * @param detailed 1 for phase-level timing, 0 for total-only
 */
SD_LIB_EXPORT void setOpTimingEnabledWithTrace(int detailed);

/**
 * Check if op timing is enabled.
 * @return 1 if enabled, 0 if disabled
 */
SD_LIB_EXPORT int isOpTimingEnabled();

/**
 * Flush ring buffer to aggregated stats.
 * Call before reading any stats.
 */
SD_LIB_EXPORT void flushOpTiming();

/**
 * Print top N ops by total time.
 * @param topN number of ops to show
 */
SD_LIB_EXPORT void printOpTimingStats(int topN);

/**
 * Print phase breakdown for a specific op.
 * @param opName name of the op to analyze
 */
SD_LIB_EXPORT void printOpTimingBreakdown(const char* opName);

/**
 * Print timing histogram for a specific op.
 * @param opName name of the op to analyze
 */
SD_LIB_EXPORT void printOpTimingHistogram(const char* opName);

/**
 * Print per-thread timing statistics.
 */
SD_LIB_EXPORT void printOpTimingThreadStats();

/**
 * Reset all timing data.
 */
SD_LIB_EXPORT void resetOpTiming();

/**
 * Get number of unique ops tracked.
 * @return number of unique ops
 */
SD_LIB_EXPORT int getOpTimingNumOps();

/**
 * Get total number of op executions tracked.
 * @return total execution count
 */
SD_LIB_EXPORT sd::LongType getOpTimingTotalExecutions();

/**
 * Export timing data to Chrome trace JSON format.
 * @param filename output file path
 * @return 1 on success, 0 on failure
 */
SD_LIB_EXPORT int exportOpTimingChromeTrace(const char* filename);

/**
 * Export timing data to CSV format.
 * @param filename output file path
 * @return 1 on success, 0 on failure
 */
SD_LIB_EXPORT int exportOpTimingCSV(const char* filename);

// ========================
// Workspace Management API
// ========================

/**
 * Create a native workspace for bump-allocated memory.
 * @param initialSize initial allocation in bytes
 * @return opaque workspace pointer
 */
SD_LIB_EXPORT OpaqueWorkspace createNativeWorkspace(sd::LongType initialSize);

/**
 * Destroy a native workspace and free all memory.
 */
SD_LIB_EXPORT void destroyNativeWorkspace(OpaqueWorkspace workspace);

/**
 * Enter workspace scope - resets offsets for new allocation cycle.
 */
SD_LIB_EXPORT void workspaceScopeIn(OpaqueWorkspace workspace);

/**
 * Exit workspace scope - resets offsets, making memory reusable.
 */
SD_LIB_EXPORT void workspaceScopeOut(OpaqueWorkspace workspace);

/**
 * Attach a workspace to an op execution context.
 * All subsequent allocations by ops using this context will come from the workspace.
 */
SD_LIB_EXPORT void attachWorkspaceToContext(OpaqueContext* ctx, OpaqueWorkspace workspace);

/**
 * Detach workspace from context (ops will allocate from heap again).
 */
SD_LIB_EXPORT void detachWorkspaceFromContext(OpaqueContext* ctx);

/**
 * Get the current used size (offset) of the workspace.
 */
SD_LIB_EXPORT sd::LongType getWorkspaceCurrentOffset(OpaqueWorkspace workspace);

/**
 * Get the total allocated size of the workspace.
 */
SD_LIB_EXPORT sd::LongType getWorkspaceAllocatedSize(OpaqueWorkspace workspace);

// ========================
// Multi-Backend Workspace API (for multi-device / multi-GPU support)
// ========================

/**
 * Create a multi-backend workspace with device awareness.
 */
SD_LIB_EXPORT OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspace(
    sd::LongType initialSize, int primaryDeviceType, int primaryDeviceIndex);

/**
 * Create a multi-backend workspace with full configuration, including
 * crossDeviceMirroring: when true, allocateBytes keeps every other device that already
 * holds a valid copy SHARED instead of invalidating it; when false (the 3-arg
 * createNativeMultiBackendWorkspace's behavior), a new allocation claims its device
 * EXCLUSIVE and invalidates the rest.
 */
SD_LIB_EXPORT OpaqueMultiBackendWorkspace createNativeMultiBackendWorkspaceWithConfig(
    sd::LongType initialSize, sd::LongType maxSize, bool crossDeviceMirroring,
    bool asyncTransfers, int primaryDeviceType, int primaryDeviceIndex, const char* id);

/**
 * Destroy a multi-backend workspace.
 */
SD_LIB_EXPORT void destroyNativeMultiBackendWorkspace(OpaqueMultiBackendWorkspace handle);

/**
 * Allocate bytes from multi-backend workspace on primary device.
 */
SD_LIB_EXPORT void* nativeMbwAllocateBytes(OpaqueMultiBackendWorkspace handle, sd::LongType numBytes);

/**
 * Multi-backend workspace scope management.
 */
SD_LIB_EXPORT void nativeMbwScopeIn(OpaqueMultiBackendWorkspace handle);
SD_LIB_EXPORT void nativeMbwScopeOut(OpaqueMultiBackendWorkspace handle);

/**
 * Transfer data between devices in multi-backend workspace.
 */
SD_LIB_EXPORT void nativeMbwTransferTo(OpaqueMultiBackendWorkspace handle,
    int srcDeviceType, int srcDeviceIndex, int dstDeviceType, int dstDeviceIndex);

/**
 * Get coherence state for a device.
 */
SD_LIB_EXPORT int nativeMbwGetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Set coherence state for a device directly. Callers are expected to only claim SHARED,
 * EXCLUSIVE or MODIFIED for a device that actually holds an allocation (nativeMbwHasDeviceAllocation);
 * marking a device INVALID is always safe, including for a device with no allocation (a no-op).
 */
SD_LIB_EXPORT void nativeMbwSetCoherenceState(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex, int state);

/**
 * Enable or disable crossDeviceMirroring after construction. Takes effect on the next
 * allocation; it does not retroactively change the coherence state of existing copies.
 */
SD_LIB_EXPORT void nativeMbwSetCrossDeviceMirroring(OpaqueMultiBackendWorkspace handle, bool enabled);

/**
 * Get total allocated size across all devices.
 */
SD_LIB_EXPORT sd::LongType nativeMbwGetTotalAllocatedSize(OpaqueMultiBackendWorkspace handle);

/**
 * Allocate bytes on a specific device of a multi-backend workspace.
 */
SD_LIB_EXPORT void* nativeMbwAllocateBytesOnDevice(OpaqueMultiBackendWorkspace handle,
    sd::LongType numBytes, int deviceType, int deviceIndex);

/**
 * Wait for the work queued on one device of a multi-backend workspace.
 */
SD_LIB_EXPORT void nativeMbwSyncDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Wait for the work queued on every device of a multi-backend workspace.
 */
SD_LIB_EXPORT void nativeMbwSyncAllDevices(OpaqueMultiBackendWorkspace handle);

/**
 * Get the allocated size on one device.
 */
SD_LIB_EXPORT sd::LongType nativeMbwGetAllocatedSizeOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Get the current offset on the primary device.
 */
SD_LIB_EXPORT sd::LongType nativeMbwGetCurrentOffset(OpaqueMultiBackendWorkspace handle);

/**
 * Get the current offset on a specific device.
 */
SD_LIB_EXPORT sd::LongType nativeMbwGetCurrentOffsetOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Release the allocation on a specific device (freeing its region entirely, not merely
 * invalidating it). The primary device's allocation must not be released this way; destroy the
 * whole workspace instead.
 */
SD_LIB_EXPORT void nativeMbwReleaseOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Get the number of devices that currently hold an allocation.
 */
SD_LIB_EXPORT int nativeMbwGetActiveDeviceCount(OpaqueMultiBackendWorkspace handle);

/**
 * Check whether a specific device currently holds an allocation.
 */
SD_LIB_EXPORT bool nativeMbwHasDeviceAllocation(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Make one device's copy valid, transferring from the newest valid device
 * when needed.
 */
SD_LIB_EXPORT void nativeMbwEnsureValidOn(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Ensure one device has a workspace of at least minSize bytes. A region that
 * holds allocations is not reallocated; a new workspace is INVALID while
 * another device holds a valid copy.
 */
SD_LIB_EXPORT void nativeMbwEnsureWorkspaceOnDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex, sd::LongType minSize);

/**
 * Record a write to one device's copy: it becomes the newest copy and every
 * other device's copy becomes stale. A device with no allocations is left alone.
 */
SD_LIB_EXPORT void nativeMbwMarkModified(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Mark one device's copy stale.
 */
SD_LIB_EXPORT void nativeMbwInvalidateDevice(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Invalidate every device's copy except the one given.
 */
SD_LIB_EXPORT void nativeMbwInvalidateAllExcept(OpaqueMultiBackendWorkspace handle,
    int deviceType, int deviceIndex);

/**
 * Test-only fault injection: make the next cross-device transfer on this workspace fail
 * after the target is marked INVALID and before any byte moves, leaving the target INVALID
 * and the source untouched. Consumed by the first transfer attempt that follows. CPU is
 * single-device and never reaches the check, so this is a documented no-op there.
 */
SD_LIB_EXPORT void nativeMbwSetFailNextTransfer(OpaqueMultiBackendWorkspace handle, bool fail);

// DSP subsystem declarations are in dsp/NativeOpsDsp.h — parsed separately by JavaCPP
// to avoid recompilation blast radius. ALL new DSP/plan/graph/triton/NCCL functions
// go there, NOT here.

#endif // NATIVEOPS_H
