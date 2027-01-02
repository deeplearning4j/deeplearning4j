/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.nativeblas;

import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.NoDeallocator;

import java.nio.IntBuffer;
import java.nio.LongBuffer;


/**
 * A common interface for misc operations
 * needed from c++
 *
 */
public interface NativeOps {


 OpaqueContext createGraphContext(int nodeId);

 void setGraphContextCudaContext(OpaqueContext ptr, Pointer stream, Pointer reductionPointer,
                                 Pointer allocationPointer);


 OpaqueRandomGenerator createRandomGenerator(long rootSeed,long nodeSeed);
 OpaqueRandomGenerator getGraphContextRandomGenerator(OpaqueContext ptr);

 /**
  * Bind {@code rng} to an eager op context for one execution iff the op registered under {@code opHash}
  * consumes random state for the context's current arguments (OP_TRAIT_STATEFUL honoring its argument
  * gate); otherwise unbind it. A bound op draws from and advances {@code rng} in place (on CUDA a
  * device-resident state is used directly, without a host round-trip). A null {@code rng} unbinds.
  * @return 1 bound, 0 unbound, -1 when these bindings do not expose the native call (the caller then
  *         carries the state through the context: DefaultOpExecutioner.bindRandomGenerator)
  */
 int bindGraphContextRandomGenerator(OpaqueContext ptr, long opHash, OpaqueRandomGenerator rng);

 void shuffle(PointerPointer extras,
              OpaqueNDArrayArr x,
              OpaqueNDArrayArr z,
              int N,
              OpaqueNDArray dimension,
              OpaqueNDArray shuffleMap);



 void pullRows(PointerPointer extraPointers,
               OpaqueNDArray x,
               OpaqueNDArray z,
               long n,
               OpaqueNDArray indexes,
              long dimension);


 PointerPointer listOpTraces();
 BytePointer opName(Pointer execTrace);
 BooleanPointer  bArgs(Pointer execTrace);
 PointerPointer sArgs(Pointer execTrace);
 DoublePointer tArgs(Pointer execTrace);
 LongPointer iArgs(Pointer execTrace);
 IntPointer dArgs(Pointer execTrace);
 PointerPointer inputShapeBuffers(Pointer execTrace);
 PointerPointer outputShapeBuffers(Pointer execTrace);

 LongPointer getOpaqueNDArrayShapeInfo(OpaqueNDArray array);




 @NoDeallocator
 OpaqueNDArray create(OpaqueDataBuffer shapeInfo,
                      OpaqueDataBuffer buffer,
                      OpaqueDataBuffer specialBuffer,
                      long offset);

 void saveNpy(String fname,  OpaqueDataBuffer  data, IntPointer shape, int ndims,
              String mode);


 LongPointer getShape(OpaqueShapeList list, long i);
 boolean checkOpaqueNDArrayElementsNull(OpaqueNDArrayArr elements,int numElements);
 OpaqueShapeList calculateOutputShapes2(PointerPointer extraPointers, long hash, OpaqueContext context);

 /**
  * Same as calculateOutputShapes2 but skips forceSyncToHost() on input arrays.
  * Use for ops whose shape function only reads shape info (not array values).
  * Avoids expensive CUDA D2H synchronization for shape-only ops.
  */
 OpaqueShapeList calculateOutputShapesNoSync(PointerPointer extraPointers, long hash, OpaqueContext context);

 void dbPrintAllocationTrace(OpaqueDataBuffer db);
 int numIntermediateResults(OpaqueContext contextPointer);
 long dbBufferLength(OpaqueDataBuffer dataBuffer);
 void toggleOpTrace(boolean opTrace);
 void purgeOpTrace();
 void printOpTrace();
 void copyBuffer(OpaqueDataBuffer target, long n, OpaqueDataBuffer from, long fromOffset, long targetOffset);
 /**
  * Flat copy from the NDArray's original native DataBuffer; preserves allocation identity,
  * source actuality and copy-read retirement. Applies the source view displacement once.
  * Whole nonnegative-stride views copy their storage span, including holes; the destination
  * must use the same strides. Partial ranges require dense geometry. No strided gather,
  * host readback or migration. Returns 0 on success, -1 with the native error context on
  * failure. Captured copies still require graph-lifetime physical allocation owners.
  */
 int copyBufferFromNDArray(OpaqueDataBuffer target, long n, OpaqueNDArray from,
                                   long fromOffset, long targetOffset);
 int contextNumInputs(Pointer contextPointer);
 int contextNumOutputs(Pointer contextPointer);
 int numInputs(Pointer execTrace);
 int numOutputs(Pointer execTrace);
 int getDeviceId(Pointer ptrToDeviceId);
 int getDeviceBlockThreshold(int deviceId);
 int getDeviceSharedThreshold(int deviceId);
 void printDeviceBuffer(OpaqueDataBuffer buffer, long offset);
 void printDeviceBuffer(OpaqueDataBuffer buffer);
 void execPairwiseTransform(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, Pointer extraParams);
 void execPairwiseTransformBool(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, Pointer extraParams, OpaqueNDArray z);
 void execSummaryStatsScalar(PointerPointer extraPointers,
                             int opNum,
                             OpaqueNDArray x,
                             Pointer extraParams,
                             OpaqueNDArray z,
                             boolean biasCorrected);

 void execSummaryStatsTad(PointerPointer extraPointers,
                          int opNum, OpaqueNDArray x,
                          Pointer extraParams,
                          OpaqueNDArray z,
                          OpaqueNDArray dimension,
                          boolean biasCorrected);

 void execRandom(PointerPointer extraPointers, int opNum, Pointer stateHost, OpaqueNDArray z, Pointer extraArguments);

 void execRandom2(PointerPointer extraPointers, int opNum,Pointer stateHost, OpaqueNDArray x,
                  OpaqueNDArray z, Pointer extraArguments);

 void execRandom3(PointerPointer extraPointers, int opNum,Pointer stateHost,
                  OpaqueNDArray x,
                  OpaqueNDArray y, OpaqueNDArray z, Pointer extraArguments);


 void execScalarBool(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, Pointer extraParams);

 void execScalarBoolTad(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, Pointer extraParams, OpaqueNDArray dimension);
 void execScalarTad(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, Pointer extraParams, OpaqueNDArray dimension);
 void execScalar(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray z, OpaqueNDArray scalar, Pointer extraParams);

 void execBroadcastBool(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, Pointer extraParams, OpaqueNDArray dimension);
 void execBroadcast(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y, OpaqueNDArray z, Pointer extraParams, OpaqueNDArray dimension);
 void execReduceFloat(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execReduceSame(PointerPointer extraPointers,
                     int opNum,
                     OpaqueNDArray x,
                     Pointer extraParams,
                     OpaqueNDArray z);
 void execReduceSame2(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execReduceLong2(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execReduceLong(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execReduceBool2(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execReduceBool(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execIndexReduce(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execReduceFloat2(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z, OpaqueNDArray dimension);
 void execIndexReduceScalar(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execTransformSame(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execTransformBool(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execTransformAny(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execTransformStrict(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);
 void execTransformFloat(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray z);

 String getAllCustomOps();

 /**
  * Look up op trait flags by op name. Returns the OP_TRAIT_* bitmask
  * matching {@code libnd4j/include/ops/declarable/OpDescriptor.h}, or 0 if
  * the op is unknown. Used by the Java session code to replace hardcoded
  * string sets with a trait query. Only the low 32 bits: {@link #getOpTraitMask}
  * returns all of them.
  */
 int getOpTraits(String opName);

 /**
  * The op's complete OP_TRAIT_* bitmask, including the traits above bit 31
  * (OP_TRAIT_STATEFUL), or 0 if the op is unknown.
  */
 long getOpTraitMask(String opName);

 /** Resolve optional tensor shape controls against frozen arguments on the native descriptor. */
 boolean opShapeDependsOnInputValues(String opName, int numInputs, int numIArgs);

 /**
  * Whether input {@code inputIndex} of this invocation is a shape-value control input whose values
  * shape caches key on: the native OpDescriptor predicate DSP plans also use. Bit i of
  * {@code bArgMask} is B-argument i ({@code numBArgs <= 64}); {@code dtype} is
  * {@code DataType.toInt()}.
  */
 boolean opInputIsShapeValueControl(String opName, int inputIndex, int numInputs, int numIArgs,
                                            long bArgMask, int numBArgs, int dtype, long length);

 void inspectArray(PointerPointer  extraPointers, Pointer  buffer, LongPointer shapeInfo, Pointer specialBuffer,
                   LongPointer specialShapeInfo, Pointer  debugInfo);

 /**
  * ArrayOptions flag self-check (libnd4j legacy/NativeOps.h): every native ARRAY_* flag set, read, unset and read
  * again on a plain shape against the raw 64-bit word, the copy-offset helpers for inputs 0..10, and the plain
  * shape's padded/elided readers. One line per check ending in "ok" or "FAIL ...", then
  * {@code ARRAY_OPTIONS_SELF_CHECK passed=<n> failed=<n>}.
  *
  * @return the formatted self-check
  */
 String arrayOptionsFlagSelfCheckReport();

 OpaqueConstantDataBuffer constantBufferDouble(int dtype, DoublePointer data, int length);

 OpaqueVariable getVariable(OpaqueVariablesSet  set, long i);


 LongPointer getVariableShape(OpaqueVariable variable);

 Pointer getVariableBuffer(OpaqueVariable variable);


 String getVariableName(OpaqueVariable variable);
 LongPointer getPrimaryShapeInfo(OpaqueTadPack pack);
 LongPointer getPrimaryOffsets(OpaqueTadPack pack);
 LongPointer getSpecialShapeInfo(OpaqueTadPack pack) ;
 LongPointer getSpecialOffsets(OpaqueTadPack pack);

 /**
  * Get the stack trace for a TadPack as a string.
  * Returns the allocation stack trace if functrace is enabled, empty string otherwise.
  * This is useful for debugging TAD cache lifecycle issues.
  *
  * @param pack The TadPack to get the stack trace from
  * @return String containing the formatted stack trace
  */
 String getTadPackStackTrace(OpaqueTadPack pack);

 OpaqueTadPack tadOnlyShapeInfo(OpaqueDataBuffer hXShapeInfo, LongPointer dimension, long dimensionLength);
 void checkP2P();
 void enableP2P(boolean enable);
 boolean isP2PAvailable();
 void initializeDevicesAndFunctions();
 void initializeFunctions(PointerPointer functions);

 /**
  * Ask this backend to initialize optional function entry points from the native process.
  *
  * <p>The backend's native {@link #initializeFunctions(PointerPointer)} implementation owns
  * the concrete symbol set and the meaning of a null pointer table. This path avoids carrying
  * JavaCPP pointer and String objects across an embedded native-image/host-JVM boundary.</p>
  */
 default void initializeFunctionsFromProcessSymbols() {
     initializeFunctions(null);
 }

 /**
  * Initialize the shape cache eagerly during early JVM startup.
  * This prevents race conditions during static initialization when multiple threads
  * try to create NDArrays concurrently before the shape cache is fully initialized.
  * <p>
  * This should be called from Nd4j initialization BEFORE any class loading
  * that might create NDArrays (like DifferentialFunctionClassHolder).
  * </p>
  * <p>
  * Safe to call multiple times - subsequent calls are no-ops.
  * </p>
  */
 void initializeShapeCache();

 /**
  * Initialize the TAD (Tensor-Along-Dimension) cache early to prevent race conditions.
  * <p>
  * This forces initialization of DirectTadTrie in a controlled, single-threaded context.
  * This prevents race conditions during static initialization when multiple threads
  * try to create TAD operations concurrently before the TAD cache is fully initialized.
  * </p>
  * <p>
  * This should be called from Nd4j initialization BEFORE any class loading
  * that might create TAD operations.
  * </p>
  * <p>
  * Safe to call multiple times - subsequent calls are no-ops.
  * </p>
  */
 void initializeTadCache();
 Pointer mallocHost(long memorySize, int flags);
 Pointer mallocDevice(long memorySize, int deviceId, int flags);
 int freeHost(Pointer pointer);
 int freeDevice(Pointer pointer, int deviceId);

 /**
  * Check if CUDA memory pools are enabled.
  * CUDA memory pools (cudaMallocAsync/cudaFreeAsync) provide efficient memory reuse
  * without explicit caching. Only effective on CUDA 11.2+ with compatible devices.
  * @return true if memory pools are enabled and supported, false otherwise
  */
 boolean isMemoryPoolEnabled();

 /**
  * Enable or disable CUDA memory pools.
  * When disabled, falls back to regular cudaMalloc/cudaFree.
  * @param enabled true to enable memory pools, false to disable
  */
 void setMemoryPoolEnabled(boolean enabled);

 /**
  * Get memory pool statistics for a device.
  * @param deviceId The device to query
  * @param usedBytes Output pointer for currently used bytes in the pool
  * @param reservedBytes Output pointer for total reserved bytes in the pool
  */
 void getMemoryPoolStats(int deviceId, LongPointer usedBytes, LongPointer reservedBytes);

 /**
  * Trim unused memory from the pool.
  * Releases cached memory back to the system.
  * @param deviceId The device whose pool to trim
  */
 void trimMemoryPool(int deviceId);

 /**
  * Trim unused memory from the pool, syncing the specified stream.
  * Use when frees were issued on a specific execution stream.
  * @param deviceId The device whose pool to trim
  * @param stream The backend execution stream to synchronize before trimming
  */
 void trimMemoryPoolOnStream(int deviceId, Pointer stream);

 /**
  * Get current pinned host memory usage from failover allocations.
  * @return bytes currently allocated in pinned host memory
  */
 long getPinnedHostBytesUsed();

 /**
  * Get pinned host memory limit for failover allocations.
  * @return max bytes, or 0 for unlimited
  */
 long getPinnedHostBytesLimit();

 /**
  * Set pinned host memory limit for failover allocations.
  * When exceeded, allocations will fail instead of consuming unbounded host memory.
  * Set to 0 for unlimited (default).
  * @param maxBytes maximum bytes allowed for pinned host failover
  */
 void setPinnedHostBytesLimit(long maxBytes);

 /**
  * Set the proactive soft-limit percentage for GPU memory pool allocation.
  * When a device's usage exceeds this threshold, new allocations are routed
  * to other devices via failover BEFORE individual allocations fail.
  * This prevents cumulative exhaustion from many small allocations
  * (e.g., DSP warmup intermediates) that individually succeed but
  * collectively fill the GPU past the watchdog's kill threshold.
  *
  * @param percent 0 = disabled (default), 1-100 = proactive failover threshold.
  *                Typical value: 70 (routes at 70%, before watchdog's 75% stop).
  */
 void setMemoryPoolSoftLimitPercent(int percent);

 /**
  * Get the current proactive soft-limit percentage for GPU memory pool allocation.
  * @return 0 if disabled, otherwise the threshold percentage (1-100).
  */
 int getMemoryPoolSoftLimitPercent();

 /**
  * Add a device to the failover exclusion list.
  * Excluded devices are skipped during memory failover allocation (Steps 2 and 2b).
  * Used to isolate subprocess memory so failover from one process doesn't
  * displace resident pages of another process on a different device.
  * @param deviceId The device to exclude from failover
  */
 void addExcludedFailoverDevice(int deviceId);

 /**
  * Remove a device from the failover exclusion list.
  * @param deviceId The device to un-exclude
  */
 void removeExcludedFailoverDevice(int deviceId);

 /**
  * Clear all device exclusions from the failover list.
  */
 void clearExcludedFailoverDevices();

 /**
  * Check if a device is excluded from failover allocation.
  * @param deviceId The device to check
  * @return true if the device is currently excluded
  */
 boolean isDeviceExcludedFromFailover(int deviceId);

 Pointer createContext();
 Pointer createStream();
 Pointer createEvent();
 int registerEvent(Pointer event, Pointer stream);
 int setDevice(int deviceId);
 void setAvailableDevices(IntPointer devices, int size);
 OpaqueConstantDataBuffer constantBufferLong(int dtype, LongPointer data, int length);
 String getDeviceName(int device);
 long getDeviceFreeMemoryDefault();
 long getDeviceFreeMemory(int device);
 long getDeviceTotalMemory(int device);
 int memcpySync(Pointer dst, Pointer src, long size, int flags, Pointer reserved);
 int memcpyAsync(Pointer dst, Pointer src, long size, int flags, Pointer reserved);
 int memsetSync(Pointer dst, int value, long size, int flags, Pointer reserved);
 int memsetAsync(Pointer dst, int value, long size, int flags, Pointer reserved);
 int destroyEvent(Pointer event);
 int streamSynchronize(Pointer stream);
 int eventSynchronize(Pointer event);
 int getAvailableDevices();
 boolean isPeerAccessSupported(int srcDevice, int dstDevice);
 void enableDebugMode(boolean reallyEnable);
 void setGridLimit(int gridSize);
 int ompGetMaxThreads();
 int ompGetNumThreads();
 void setOmpNumThreads(int threads);
 /**
  * Sets the number of threads used by OpenBLAS for BLAS operations.
  * This is separate from OMP threads and specifically controls OpenBLAS's internal threading.
  * Default should be 1 to prevent TLS corruption crashes in multi-threaded Java applications.
  * @param threads number of threads for OpenBLAS to use
  */
 void setOpenBlasThreads(int threads);

 /**
  * Gets the number of threads OpenBLAS is configured to use.
  * @return number of threads, 0 if using default
  */
 int getOpenBlasThreads();

 /**
  * Check if BLAS call serialization is enabled.
  * When enabled, external BLAS calls are serialized to prevent OpenBLAS
  * TLS corruption and race conditions in multi-threaded environments.
  * @return true if serialization is enabled
  */
 boolean isSerializeBlasCalls();

 /**
  * Enable or disable BLAS call serialization.
  * When enabled, external BLAS calls are serialized to prevent OpenBLAS
  * TLS corruption and race conditions in multi-threaded environments.
  * Disable only if using a thread-safe BLAS implementation (e.g., MKL).
  * @param serialize true to enable serialization, false to disable
  */
 void setSerializeBlasCalls(boolean serialize);

 void enableVerboseMode(boolean reallyEnable);
 int getDeviceMajor(int device);
 int getDeviceMinor(int device);
 long getNumberOfTads(OpaqueTadPack pack);
 int getShapeInfoLength(OpaqueTadPack pack);
 int memcpyConstantAsync(long dst, Pointer src, long size, int flags, Pointer reserved);
 Pointer getConstantSpace();
 boolean isExperimentalEnabled();
 void setOmpMinThreads(int threads);
 int getDevice();
 void setElementThreshold(int num);
 void setTADThreshold(int num);
 void execReduce3(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray y, OpaqueNDArray z);

 void execReduce3All(PointerPointer extraPointers, int opNum, OpaqueNDArray x, OpaqueNDArray y,
                     OpaqueNDArray z, OpaqueNDArray dimension, Pointer extraParams);
 void execReduce3Scalar(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray y, OpaqueNDArray z);
 void execReduce3Tad(PointerPointer extraPointers, int opNum, OpaqueNDArray x, Pointer extraParams, OpaqueNDArray y, OpaqueNDArray z, OpaqueNDArray dimension);
 Pointer initRandom(PointerPointer extraPointers, long seed, long bufferSize, Pointer ptrToBuffer);
 void destroyRandom(Pointer ptrBuffer);
 void refreshBuffer(PointerPointer extraPointers, long seed, Pointer ptrRandom);
 void reSeedBuffer(PointerPointer extraPointers, long seed, Pointer ptrRandom);
 int lengthForShapeBufferPointer(Pointer buffer);
 Pointer pointerForAddress(long _address);
 void prescanArrayRecursive(PointerPointer extras, IntPointer dZ, IntPointer dX, int numElements, int level);
 void prescanArrayRecursive(PointerPointer extras, IntBuffer dZ, IntBuffer dX, int numElements, int level);
 void prescanArrayRecursive(PointerPointer extras, int[] dZ, int[] dX, int numElements, int level);
 void deleteNDArray(OpaqueNDArray array);
 long getOpaqueNDArrayOffset(OpaqueNDArray array);
 Pointer getOpaqueNDArrayBuffer(OpaqueNDArray array);
 Pointer getOpaqueNDArraySpecialBuffer(OpaqueNDArray array);
 /** Borrowed raw primary pointer; does not synchronize or migrate its DataBuffer. */
 Pointer getOpaqueNDArrayPrimaryBufferNoSync(OpaqueNDArray array);
 /** Borrowed raw special pointer; does not synchronize or migrate its DataBuffer. */
 Pointer getOpaqueNDArraySpecialBufferNoSync(OpaqueNDArray array);
 long getShapeInfoLength(OpaqueNDArray array);
 long getOpaqueNDArrayLength(OpaqueNDArray array);
 /**
  * Native {@code sd::NDArray::dup(order, false)}: a new array with its own storage holding {@code array}'s values in
  * {@code order} ('c', 'f', or 'a' to keep the source order); an empty source yields the canonical rank-0 empty
  * array. The caller frees the result with {@link #deleteNDArray}. Returns null and sets the error context on
  * failure; see {@code NativeOps.h}.
  */
 OpaqueNDArray dupNDArray(OpaqueNDArray array, char order);
 /** Native {@code sd::NDArray::assign}: copies {@code source}'s values into {@code target}; sets the error context on failure. */
 void assignNDArray(OpaqueNDArray target, OpaqueNDArray source);
 /**
  * Native {@code sd::NDArray::syncToHost}: makes {@code array}'s host buffer current so {@link #getOpaqueNDArrayBuffer}
  * reads its latest values; sets the error context on failure.
  */
 void syncNDArrayToHost(OpaqueNDArray array);
 void sort(PointerPointer extraPointers, OpaqueNDArray x, boolean descending);
 void sortTad(PointerPointer extraPointers,  OpaqueNDArray x,
             LongPointer dimension,  long dimensionLength,
             LongPointer tadShapeInfo,  LongPointer tadOffsets,  boolean descending);

 void sortByValue(PointerPointer extraPointers, OpaqueNDArray x, OpaqueNDArray y, boolean descending);
 void sortTadByKey(PointerPointer extraPointers,
                   OpaqueNDArray x,
                   OpaqueNDArray y,
                   OpaqueNDArray dimension,
                   boolean descending);

 void sortTadByValue(PointerPointer extraPointers,
                     OpaqueNDArray x,
                     OpaqueNDArray y,
                     OpaqueNDArray dimension,
                     boolean descending);
 void munmapFile(PointerPointer extraPointers, LongPointer ptrMap, long length);
 void munmapFile(PointerPointer extraPointers, LongBuffer ptrMap, long length);
 void munmapFile(PointerPointer extraPointers, long[] ptrMap, long length);
 long getShapeListSize(OpaqueShapeList list);
 int execCustomOp2(PointerPointer extraPointers, long hash, OpaqueContext opContext);
 /**
  * Runs the legacy op (legacyOpType, opNum) on opContext through DeclarableOp::execute, with the body
  * execCustomOp2 uses (ADR-0203 §7). legacyOpType is a legacy family code (DynamicShapeSlot.LEGACY_*);
  * opContext carries the legacy-slot layout LegacyOpExecution builds. rng is the generator a random op
  * draws from and advances in place, null for any other op.
  */
 int execLegacyOp(PointerPointer extraPointers, int legacyOpType, int opNum, OpaqueContext opContext,
                  OpaqueRandomGenerator rng);
 long getVariablesSetSize(OpaqueVariablesSet set);
 int getVariablesSetStatus(OpaqueVariablesSet set);
 int getVariableId(OpaqueVariable variable);
 int getVariableIndex(OpaqueVariable variable);
 void deletePointerArray(Pointer pointer);
 void deleteCharArray(Pointer pointer);
 void deleteIntArray(Pointer pointer);
 void deleteLongArray(Pointer pointer);
 void deleteVariablesSet(OpaqueVariablesSet pointer);
 void deleteShapeList(Pointer shapeList);
 Pointer getGraphState(long id);
 void deleteGraphState(Pointer state);
 void convertTypes(PointerPointer extras, int srcType, Pointer dX, long N, int dstType, Pointer dZ);
 Pointer createUtf8String(PointerPointer extraPointers, String string, int length);
 Pointer createUtf8String(PointerPointer extraPointers, BytePointer string, int length);
 long getUtf8StringLength(PointerPointer extraPointers, Pointer ptr);
 void deleteUtf8String(PointerPointer extraPointers, Pointer ptr);
 void tryPointer(Pointer extra, Pointer p, int len);
 int dataTypeFromNpyHeader(Pointer header);
 void deleteConstantShapeBuffer(OpaqueConstantShapeBuffer ptr);
 void deleteConstantDataBuffer(OpaqueConstantDataBuffer ptr);
 void deleteTadPack(OpaqueTadPack ptr);
 boolean isBlasVersionMatches(int major, int minor, int build);
 Pointer getConstantDataBufferPrimary(OpaqueConstantDataBuffer dbf);
 Pointer getConstantDataBufferSpecial(OpaqueConstantDataBuffer dbf);
 long getConstantDataBufferLength(OpaqueConstantDataBuffer dbf);
 long getConstantDataBufferSizeOf(OpaqueConstantDataBuffer dbf);
 Pointer getConstantShapeBufferPrimary(OpaqueConstantShapeBuffer dbf);
 Pointer getConstantShapeBufferSpecial(OpaqueConstantShapeBuffer dbf);

 /**
  * Get the current manual reference count of a ConstantShapeBuffer (test/debug hook).
  * Mirrors native getConstantShapeBufferRefCount() in NativeOps.h. Returns -1 if dbf is
  * null or fails its native validity check.
  */
 int getConstantShapeBufferRefCount(OpaqueConstantShapeBuffer dbf);

 /**
  * Get the stack trace for a ConstantShapeBuffer as a string.
  * Returns the allocation stack trace if functrace is enabled, empty string otherwise.
  * This is useful for debugging shape buffer lifecycle issues.
  *
  * @param buffer The ConstantShapeBuffer to get the stack trace from
  * @return String containing the formatted stack trace
  */
 String getConstantShapeBufferStackTrace(OpaqueConstantShapeBuffer buffer);

 void markGraphContextInplace(OpaqueContext ptr, boolean reallyInplace);
 @NoDeallocator
 OpaqueNDArray getOutputArrayNative(OpaqueContext ptr, int idx);
 @NoDeallocator
 OpaqueNDArray getInputArrayNative(OpaqueContext ptr, int idx);
 long dataTypeNativeAt(OpaqueContext ptr, int idx);
 boolean bArgAtNative(OpaqueContext ptr, int idx);
 long iArgumentAtNative(OpaqueContext ptr, int idx);
 long numDNative(OpaqueContext ptr);
 long numBNative(OpaqueContext ptr);
 long numOutputsNative(OpaqueContext ptr);
 long numInputsNative(OpaqueContext ptr);
 double tArgumentNative(OpaqueContext ptr, int idx);
 long numTArgumentsNative(OpaqueContext ptr);
 long numIArgumentsNative(OpaqueContext ptr);
 void setGraphContextOutputArray(OpaqueContext ptr, int index, OpaqueNDArray arr);
 void setGraphContextInputArray(OpaqueContext ptr, int index, OpaqueNDArray arr);
 void setGraphContextOutputArraysArr(OpaqueContext ptr, int numArrays, OpaqueNDArrayArr arr);
 void setGraphContextInputArraysArr(OpaqueContext ptr, int numArrays, OpaqueNDArrayArr arr);
 void setGraphContextTArguments(OpaqueContext ptr, DoublePointer arguments, int numberOfArguments);
 void setGraphContextTArguments(OpaqueContext ptr, double[] arguments, int numberOfArguments);
 void setGraphContextIArguments(OpaqueContext ptr, LongPointer arguments, int numberOfArguments);
 void setGraphContextIArguments(OpaqueContext ptr, LongBuffer arguments, int numberOfArguments);
 void setGraphContextIArguments(OpaqueContext ptr, long[] arguments, int numberOfArguments);
 void setGraphContextBArguments(OpaqueContext ptr, BooleanPointer arguments, int numberOfArguments);
 void setGraphContextBArguments(OpaqueContext ptr, boolean[] arguments, int numberOfArguments);
 void setGraphContextDArguments(OpaqueContext ptr, IntPointer arguments, int numberOfArguments);
 void setGraphContextDArguments(OpaqueContext ptr, IntBuffer arguments, int numberOfArguments);
 void setGraphContextDArguments(OpaqueContext ptr, int[] arguments, int numberOfArguments);
 void setGraphContextSArgument(OpaqueContext ptr, String argument, int index);
 void deleteGraphContext(OpaqueContext ptr);
 long getRandomGeneratorRootState(OpaqueRandomGenerator ptr);
 long getRandomGeneratorNodeState(OpaqueRandomGenerator ptr);
 void setRandomGeneratorStates(OpaqueRandomGenerator ptr, long rootSeed, long nodeSeed);
 float getRandomGeneratorRelativeFloat(OpaqueRandomGenerator ptr, long index);
 double getRandomGeneratorRelativeDouble(OpaqueRandomGenerator ptr, long index);
 int getRandomGeneratorRelativeInt(OpaqueRandomGenerator ptr, long index);
 long getRandomGeneratorRelativeLong(OpaqueRandomGenerator ptr, long index);
 int getRandomGeneratorNextInt(OpaqueRandomGenerator ptr);
 long getRandomGeneratorNextLong(OpaqueRandomGenerator ptr);
 float getRandomGeneratorNextFloat(OpaqueRandomGenerator ptr);
 double getRandomGeneratorNextDouble(OpaqueRandomGenerator ptr);
 void deleteRandomGenerator(OpaqueRandomGenerator ptr);
 Pointer shapeBufferForNumpy(Pointer npyArray);
 Pointer shapeBufferForNumpyHeader(Pointer npyArray);
 long numpyHeaderLength(OpaqueDataBuffer opaqueDataBuffer,Pointer shapeBuffer);

 long getCachedMemory(int deviceId);
 Pointer lcScalarPointer(OpaqueLaunchContext lc);
 Pointer lcReductionPointer(OpaqueLaunchContext lc);
 Pointer lcAllocationPointer(OpaqueLaunchContext lc);
 Pointer lcExecutionStream(OpaqueLaunchContext lc);
 Pointer lcCopyStream(OpaqueLaunchContext lc);
 Pointer lcBlasHandle(OpaqueLaunchContext lc);
 Pointer lcSolverHandle(OpaqueLaunchContext lc);
 int lastErrorCode();
 void clearLastError();
 void ctxShapeFunctionOverride(OpaqueContext ptr, boolean reallyOverride);
 void ctxPurge(OpaqueContext ptr);
 void ctxPurgeNoSync(OpaqueContext ptr);
 int binaryLevel();
 int optimalLevel();
 boolean isMinimalRequirementsMet();
 boolean isOptimalRequirementsMet();
 void ctxAllowHelpers(OpaqueContext ptr, boolean reallyAllow);
 void ctxSetExecutionMode(OpaqueContext ptr, int execMode);
 Pointer dbPrimaryBuffer(OpaqueDataBuffer dataBuffer);
 Pointer dbSpecialBuffer(OpaqueDataBuffer dataBuffer);
 void deleteDataBuffer(OpaqueDataBuffer dataBuffer);
 void dbSetPrimaryBuffer(OpaqueDataBuffer dataBuffer, Pointer primaryBuffer, long numBytes);
 void dbSetSpecialBuffer(OpaqueDataBuffer dataBuffer, Pointer specialBuffer, long numBytes);
 void dbAllocatePrimaryBuffer(OpaqueDataBuffer dataBuffer);
 void dbAllocateSpecialBuffer(OpaqueDataBuffer dataBuffer);
 void dbExpandBuffer(OpaqueDataBuffer dataBuffer, long elements);
 int dbUseCount(OpaqueDataBuffer dataBuffer);
 void dbSyncToSpecial(OpaqueDataBuffer dataBuffer);
 void dbSyncToPrimary(OpaqueDataBuffer dataBuffer);
 void dbForceSyncToPrimary(OpaqueDataBuffer dataBuffer);
 void dbForceSyncToSpecial(OpaqueDataBuffer dataBuffer);
 void dbMigrate(OpaqueDataBuffer dataBuffer);
 void dbAsyncCrossDeviceCopy(OpaqueDataBuffer dstBuffer,
                             OpaqueDataBuffer srcBuffer,
                             Pointer dstStream);
 /**
  * Test hook: records one DataBuffer transfer under CUDA stream capture, replays it {@code launches} times
  * and throws if any step fails. Operations: 0 = memcpy, 1 = copyBufferFrom, 2 = setToZeroBuffers,
  * 3 = syncToSpecial, 4 = a buffer constructed from the source's host copy (the host-data constructor), then
  * memcpy from it, 5 = expand to the source's length
  * (the destination then ends one element longer), 6 = the raw device-to-device {@code memcpyAsync} between
  * the special allocations, 7 = that copy captured on the capture device's per-thread stream, 8 = the copy
  * through {@code dbAsyncCrossDeviceCopy}. Before each
  * launch after the first, {@code refillBuffer} (nullable) is copied into the source for 0, 1, 6, 7 and 8 and
  * into the destination otherwise. Before every launch
  * both buffers' host copies are overwritten with 0x5A bytes. See {@code NativeOps.h}.
  * <p>
  * Operations 9 to 12 stage the source's special in workspace storage the hook owns, read it into the
  * destination's special on a private stream, and then reuse the workspace in its next scope, which must
  * never hand out bytes that read still needs. The destination ends holding the source's values.
  * 9 = device storage, read behind a held stream gate; the next scope reuses the same bytes, its stream must
  * stay held behind the read, and it overwrites them from {@code refillBuffer} (required). 10 = device storage
  * whose address a captured read bakes and pins; each of {@code launches} replays follows a scope whose
  * allocation is overwritten from {@code refillBuffer} (nullable) and must lie outside the pinned storage.
  * 11 = pinned host storage read by an upload behind a held stream gate; the next scope's allocation must lie
  * outside it and is overwritten with 0x5A bytes. 12 = pinned host storage a captured upload bakes and pins,
  * reused as in 10 with 0x5A bytes. Operations 9 and 11 need {@code launches == 1}. A scenario whose reuse
  * violates this throws. CUDA only.
  */
 void dbCaptureAndReplay(OpaqueDataBuffer dstBuffer,
                                 OpaqueDataBuffer srcBuffer,
                                 OpaqueDataBuffer refillBuffer,
                                 int captureDevice, int operation, int launches);
 /**
  * DataBuffer::copyBufferFrom: copies {@code bytes} (0 = as many as both buffers hold after their offsets) from
  * {@code source}, starting {@code sourceOffset} elements in, into {@code target}, starting {@code targetOffset}
  * elements in. See {@code NativeOps.h}.
  */
 void dbCopyBufferFrom(OpaqueDataBuffer target, OpaqueDataBuffer source, long bytes, long targetOffset,
                               long sourceOffset);
 /**
  * Test hooks for the DataTransferManager: each runs one manager call, optionally inside a CUDA stream capture
  * ({@code scope} 1, refused by backends that have none) or a DSP replay ({@code scope} 2), and returns the call's
  * error message ("" on success). {@code result} holds 16 doubles or is null. The operation codes and result slots
  * are documented in {@code NativeOps.h}. Every backend implements them.
  */
 String dtmTransfer(Pointer src, Pointer dst, long bytes, int srcDevice, int dstDevice, int operation,
                            int scope, double[] result);
 /** As {@link #dtmTransfer}, for the manager's NDArray copies. */
 String dtmCopyArray(OpaqueNDArray src, OpaqueNDArray dst, int srcDevice, int dstDevice, int operation,
                             boolean async, int scope, double[] result);
 /** As {@link #dtmTransfer}, for the manager's queue, statistics, device and lifecycle calls. */
 String dtmControl(int operation, long idOrBytes, int device, int otherDevice, int scope, double[] result);
 /**
  * Allocates through the DataTransferManager, or raw from the backend's runtime (cudaMalloc, the Vulkan memory pool,
  * or malloc on CPU); see {@code NativeOps.h}.
  */
 Pointer dtmAllocate(int kind, int deviceId, long bytes);
 /** Frees a {@link #dtmAllocate} pointer of the same kind. */
 void dtmRelease(int kind, int deviceId, Pointer pointer);
 /**
  * Test hook: hands {@code source} through a real two-stage PipelineScheduler from a producing stage on
  * {@code srcDevice} to a consuming stage on {@code dstDevice} (activations forward, or gradients backward when
  * {@code gradients}) and returns what the consuming stage received: {@code source} itself on the same device,
  * otherwise a new array on {@code dstDevice} that the caller frees with {@link #deleteNDArray}. Returns null and
  * sets the error context on failure; see {@code NativeOps.h}.
  */
 OpaqueNDArray pipelineSchedulerHandoff(OpaqueNDArray source, int srcDevice, int dstDevice,
                                                boolean gradients);
 /**
  * Test hook: the schedule a PipelineScheduler with {@code numStages} stages and {@code numMicroBatches} micro-batches
  * generates for {@code schedule} (PipelineSchedule ordinal: 0 GPIPE, 1 ONE_F_ONE_B, 2 INTERLEAVED_1F1B, 3 ZERO_BUBBLE,
  * 4 ASYNC). Writes up to {@code capacity} entries to {@code out} in list order, four ints each: timeStep, stageId,
  * microBatchId, isForward (1/0). Returns the entry count, or -1 with the error context set; see {@code NativeOps.h}.
  */
 int pipelineSchedulerSchedule(int numStages, int numMicroBatches, int schedule, int[] out, int capacity);
 void dbTickHostRead(OpaqueDataBuffer dataBuffer);
 void dbTickHostWrite(OpaqueDataBuffer dataBuffer);
 void dbTickDeviceRead(OpaqueDataBuffer dataBuffer);
 void dbTickDeviceWrite(OpaqueDataBuffer dataBuffer);
 void dbExpand(OpaqueDataBuffer dataBuffer, long elements);
 void dbClose(OpaqueDataBuffer dataBuffer);
 void dbFreeBuffersOnly(OpaqueDataBuffer dataBuffer);
 void dbFreeBuffersOnStream(OpaqueDataBuffer dataBuffer, Pointer stream);
 boolean dbIsOwner(OpaqueDataBuffer dataBuffer);
 void dbCloseGetDiagnostics(LongPointer outStats);
 void dbCloseResetDiagnostics();
 /**
  * Backend-neutral host-read counter: device-to-host refreshes of a DataBuffer's host copy
  * (sd::DataBuffer::recordHostRead). Read through
  * {@code org.eclipse.deeplearning4j.nd4j.diagnostics.HostReadCounter}; see {@code NativeOps.h}.
  */
 long dbHostReadCount();
 long dbHostReadBytes();
 long dbHostWideReadCount();
 void dbSetHostWideReadThreshold(long elements);
 void dbResetHostReadStats();
 int dbDeviceId(OpaqueDataBuffer dataBuffer);
 void dbSetDeviceId(OpaqueDataBuffer dataBuffer, int deviceId);
 int dbLocality(OpaqueDataBuffer dataBuffer);
 @NoDeallocator
 OpaqueDataBuffer dbCreateView(OpaqueDataBuffer dataBuffer, long length);
 @NoDeallocator
 OpaqueDataBuffer dbAllocateDataBuffer(long elements, int dataType, boolean allocateBoth);
 @NoDeallocator
 OpaqueDataBuffer dbCreateExternalDataBuffer(long elements, int dataType, Pointer primary, Pointer special);

 /**
  * Create an externalized data buffer that is ALREADY marked as constant.
  * This is critical for preventing race conditions where the Java GC can
  * finalize the buffer before setConstant() is called.
  *
  * The constant flag is set IN NATIVE CODE before returning to Java,
  * eliminating the race window between buffer creation and marking constant.
  *
  * Use this instead of dbCreateExternalDataBuffer() + setConstant() for constant buffers.
  *
  * @param elements Number of elements
  * @param dataType Data type integer
  * @param primary Primary (host) pointer
  * @param special Special (device) pointer
  * @return Buffer that is already marked as constant and will never be deallocated
  */
 @NoDeallocator
 OpaqueDataBuffer dbCreateConstantExternalDataBuffer(long elements, int dataType, Pointer primary, Pointer special);

 /**
  * Set the constant flag on an OpaqueDataBuffer.
  * Constant buffers (like shape info) should never be freed by the deallocator.
  * This propagates the flag from Java to the native InteropDataBuffer.
  * @param dataBuffer The buffer to mark
  * @param isConstant True to mark as constant (will not be freed)
  * @return true if the flag was successfully set, false if the buffer was invalid
  *         (already closed or freed by GC). If false is returned, the buffer has
  *         been deallocated and should not be used.
  */
 boolean dbSetConstant(OpaqueDataBuffer dataBuffer, boolean isConstant);

 /**
  * Check if a buffer is marked as constant.
  * @param dataBuffer The buffer to check
  * @return True if the buffer is marked as constant
  */
 boolean dbIsConstant(OpaqueDataBuffer dataBuffer);

 // =====================================================
 // DSP Lifecycle Gates — see libnd4j/include/graph/DspLifecycleContext.h
 //
 // These let InferenceSession.executeCustomOp (the slot-by-slot path) ask
 // the native DSP layer whether its intended mutation (resync, close, tick)
 // will race an in-flight DSP capture or replay. When it would, the mutation
 // is deferred to DSP's own reconciliation path.
 // =====================================================

 /** True if this DataBuffer has one or more frozen DSP plan references. */
 boolean dbIsFrozenPlanRegistered(OpaqueDataBuffer dataBuffer);

 /** True if `dataBuffer` is DSP-protected (frozen plan ref OR constant flag). */
 boolean dbDspProtects(OpaqueDataBuffer dataBuffer);

 /** True iff the current thread is inside a DSP graph capture session. */
 boolean dspIsCaptureActive();

 /** True iff the current thread is executing under a DSP-owned stream. */
 boolean dspIsReplayActive();

 /** True iff DSP owns the current thread's execution (capture OR replay). */
 boolean dspIsOwned();

 /**
  * True iff the slot-by-slot path should skip issuing a pre-exec
  * dbSyncToSpecial on this buffer (DSP owns the thread + buffer is protected).
  */
 boolean dspShouldSkipResync(OpaqueDataBuffer dataBuffer);

 /**
  * True iff a slot-by-slot close() on this buffer must be deferred to avoid
  * freeing memory DSP still references.
  */
 boolean dspShouldDeferClose(OpaqueDataBuffer dataBuffer);

 /**
  * Process-wide DspExecutionMode.
  *   0 = LEGACY_UNAWARE (all gates become no-ops; bisect regressions)
  *   1 = COEXIST_SAFE (default; slot-by-slot defers state mutations that
  *       would race a live DSP capture or replay)
  *   2 = STRICT_ISOLATED (same as COEXIST_SAFE plus hard refusal to touch
  *       DSP-protected buffers while DSP owns the thread — test-only)
  */
 int  dspGetExecutionMode();
 void dspSetExecutionMode(int mode);

 void setShapeBuffer(LongPointer inputShapeData, int dt, LongPointer bufferToSet, char order, int elementWiseStride, boolean isEmpty, boolean isView);

 OpaqueConstantShapeBuffer cacheAndStoreShapeBuffer(long[] shapeInfo);


 OpaqueConstantShapeBuffer shapeBufferEx(int rank, LongPointer shape, LongPointer strides, int dtype, char order, long ews, long extras);

 @NoDeallocator
 OpaqueDataBuffer allocateDataBuffer(long elements, int dataType, boolean allocateBoth);
 Pointer numpyHeaderForNd4j(Pointer data, Pointer shapeBuffer, long wordSize, LongPointer headerSize);
 Pointer numpyHeaderForNd4j(Pointer data, Pointer shapeBuffer, long wordSize, LongBuffer headerSize);
 Pointer numpyHeaderForNd4j(Pointer data, Pointer shapeBuffer, long wordSize, long[] headerSize);
 Pointer numpyFromNd4j(Pointer data, Pointer shapeBuffer, long wordSize);
 Pointer loadNpyFromHeader(Pointer data);
 Pointer numpyFromFile(BytePointer path);
 Pointer numpyFromFile(String path);
 Pointer mapFromNpzFile(BytePointer path);
 Pointer mapFromNpzFile(String path);
 int getNumNpyArraysInMap(Pointer map);
 LongPointer mmapFile(PointerPointer extraPointers, String fileName, long length);
 String getNpyArrayNameFromMap(Pointer map, int index, BytePointer nameBuffer);
 BytePointer getNpyArrayNameFromMap(Pointer map, int index, String nameBuffer);
 Pointer getNpyArrayFromMap(Pointer map, int index);
 Pointer getNpyArrayData(Pointer npArray);
 int getNpyArrayRank(Pointer npArray);
 LongPointer getNpyArrayShape(Pointer npArray);
 char getNpyArrayOrder(Pointer npArray);
 int getNpyArrayElemSize(Pointer npArray);
 void deleteNPArrayStruct(Pointer npArray);
 void deleteNPArrayMap(Pointer map);
 int elementSizeForNpyArray(Pointer npyArray);
 int elementSizeForNpyArrayHeader(Pointer npyArray);
 void releaseNumpy(Pointer npyArray);
 Pointer dataPointForNumpyHeader(Pointer npyArray);
 Pointer dataPointForNumpyStruct(Pointer npyArrayStruct);
 Pointer dataPointForNumpy(Pointer npyArray);
 PointerPointer intermediateResults(OpaqueContext contextPointer);
 PointerPointer intermediateResultsShapeInfo(OpaqueContext contextPointer);
 void setIntermediateResult(OpaqueContext contextPointer, int index, OpaqueDataBuffer buffer, OpaqueDataBuffer shapeInfo, long dataOffset);
 void pushIntermediateResult(OpaqueContext contextPointer, OpaqueDataBuffer buffer, OpaqueDataBuffer shapeInfo, long offset);
 @NoDeallocator
 OpaqueDataBuffer intermediateResultDataAt(int index, OpaqueContext contextPointer);
 LongPointer intermediateResultShapeInfoAt(int index, OpaqueContext contextPointer);
 String lastErrorMessage();
 OpaqueLaunchContext defaultLaunchContext();
 String buildInfo();

 /**
  * Single-line canonical form of {@link #buildInfo()} for cache fingerprinting.
  * buildInfo() is a multi-line human-readable report; line-oriented consumers
  * (key=value sidecar files such as the DSP plan cache .meta) truncate
  * multi-line values on read, so fingerprints must use this form.
  * Default throws for backend bindings generated before this API existed —
  * callers fall back to flattening {@link #buildInfo()} themselves
  * (see DspPlanDiskCache.getNativeBuildFingerprint()).
  */
 String buildInfoFingerprint();

 boolean isFuncTrace();

 /**
  * Triggers LeakSanitizer to perform a leak check immediately.
  * Only functional when libnd4j is built with ASAN/LSAN enabled.
  * No-op when built without sanitizers.
  */
 void triggerLeakCheck();

 /**
  * Initializes lifecycle crash handlers to capture crash dumps.
  * <p>
  * This must be called AFTER JVM is fully initialized to ensure
  * the crash handler properly chains to JVM's hs_err generation.
  * </p>
  * <p>
  * This fixes the signal handler installation race condition where crash handlers
  * were being installed during library load (too early), capturing SIG_DFL instead
  * of JVM's actual crash handler. This prevented hs_err file generation.
  * </p>
  * <p>
  * After this fix, crashes will generate BOTH:
  * <ul>
  * <li>sd_crash_*.log - Lifecycle tracker dump (NDArray allocations, etc.)</li>
  * <li>hs_err_pid*.log - JVM crash dump (full stack trace, thread info, etc.)</li>
  * </ul>
  * <p>
  * Safe to call multiple times - only initializes once.
  * </p>
  * <p>
  * NOTE: Only available when built with {@code -Dlibnd4j.calltrace=ON}. No-op otherwise.
  * </p>
  */
 void initializeLifecycleCrashHandlers();

 /**
  * Enables NDArray lifecycle tracking (allocation/deallocation monitoring).
  */
 void enableNDArrayTracking();

 /**
  * Disables NDArray lifecycle tracking.
  */
 void disableNDArrayTracking();

 /**
  * Enables DataBuffer lifecycle tracking.
  */
 void enableDataBufferTracking();

 /**
  * Disables DataBuffer lifecycle tracking.
  */
 void disableDataBufferTracking();

 /**
  * Enables TADCache lifecycle tracking.
  */
 void enableTADCacheTracking();

 /**
  * Disables TADCache lifecycle tracking.
  */
 void disableTADCacheTracking();

 /**
  * Enables ShapeCache lifecycle tracking.
  */
 void enableShapeCacheTracking();

 /**
  * Disables ShapeCache lifecycle tracking.
  */
 void disableShapeCacheTracking();

 /**
  * Enables OpContext lifecycle tracking.
  */
 void enableOpContextTracking();

 /**
  * Disables OpContext lifecycle tracking.
  */
 void disableOpContextTracking();

 /**
  * Enables operation execution logging for crash detection.
  * <p>
  * When enabled (and libnd4j is built with -Dlibnd4j.calltrace=ON), all operation executions
  * are logged to a file with full unified C++/Java stack traces. The log file survives crashes
  * and can be used for post-mortem debugging.
  * </p>
  * <p>
  * Log files are located at: {@code /tmp/nd4j_op_execution_<PID>.log}
  * (or {@code $SD_OP_LOG_DIR} if set)
  * </p>
  * <p>
  * NOTE: Only available when built with {@code -Dlibnd4j.calltrace=ON}. No-op otherwise.
  * </p>
  *
  * @see #disableOpExecutionLogging()
  * @see #getOpExecutionLogPath()
  * @see #getOpExecutionLogContents(long, boolean)
  */
 void enableOpExecutionLogging();

 /**
  * Disables operation execution logging.
  * <p>
  * No-op if SD_GCC_FUNCTRACE is not defined.
  * </p>
  *
  * @see #enableOpExecutionLogging()
  */
 void disableOpExecutionLogging();

 /**
  * Check if operation execution logging is currently enabled.
  *
  * @return true if logging is enabled, false otherwise
  */
 boolean isOpExecutionLoggingEnabled();

 /**
  * Get the current operation execution log file path.
  * <p>
  * Returns empty string if logging is not enabled or not available.
  * </p>
  *
  * @return String containing the log file path
  */
 String getOpExecutionLogPath();

 /**
  * The Vulkan SPIR-V disk-cache ABI version string (every cache {@code .meta}'s
  * {@code cacheAbi} field; native: {@code graph::VulkanSpirvDiskCache::abiVersion()}).
  * Read-only native identity, not a settable configuration option. Returns an
  * empty string on a backend with no Vulkan SPIR-V disk cache (CPU, CUDA, ...).
  * Contract tests assert against this accessor instead of regex-scraping the
  * literal out of {@code VulkanSpirvDiskCache.cpp}'s source text.
  *
  * @return the ABI string on a Vulkan build; "" otherwise.
  */
 String vulkanSpirvDiskCacheAbi();

 /**
  * Size report of every persistent native disk cache the loaded artifact owns
  * (Vulkan SPIR-V entries and pipeline binaries, Triton kernels and dumps, DSP
  * replay artifacts): tab-separated {@code DISK_CACHE_TIER},
  * {@code DISK_CACHE_STALE} and {@code DISK_CACHE_OP} lines. Read it through
  * {@link org.nd4j.linalg.factory.DiskCaches}, which adds the Java-side tiers.
  *
  * @param topOps largest ops listed per tier; negative lists every op
  */
 String nativeDiskCacheReport(int topOps);

 /**
  * Remove native disk-cache entries.
  *
  * @param tier   a tier name from {@link #nativeDiskCacheReport(int)}, or "all"
  * @param scope  "all", "stale" or "op"
  * @param opName the op whose entries scope "op" removes
  * @return bytes removed, or -1 for an unknown tier/scope or an "op" scope without op
  */
 long purgeNativeDiskCache(String tier, String scope, String opName);

 /**
  * Get the current operation execution log contents as a string.
  * <p>
  * Useful for retrieving recent execution history for debugging.
  * </p>
  *
  * @param maxBytes Maximum bytes to read (0 = read entire file)
  * @param fromEnd If true, read from end of file (most recent entries)
  * @return String containing the log contents (empty if logging not enabled)
  */
 String getOpExecutionLogContents(long maxBytes, boolean fromEnd);

 /**
  * Force a flush of the operation execution log to disk.
  * <p>
  * The logger flushes after each operation by default, but this
  * can be called manually for explicit checkpointing.
  * </p>
  */
 void dumpOpExecutionLog();

 /**
  * Manually dump current state to the operation execution log.
  * <p>
  * Useful for checkpointing at specific points in code.
  * </p>
  *
  * @param message Optional message to include in the dump (can be null)
  */
 void dumpOpExecutionState(String message);

 // ═══════════════════════════════════════════════════════════════
 // Allocation Logging API (SD_GCC_FUNCTRACE only)
 // Similar to OpExecutionLogging, but focuses on tracking NDArray
 // and OpContext allocations for understanding memory growth patterns
 // ═══════════════════════════════════════════════════════════════

 /**
  * Get the current allocation log file path.
  * <p>
  * Allocation logging is always active in functrace builds (SD_GCC_FUNCTRACE).
  * Returns empty string if functrace is not enabled.
  * </p>
  * <p>
  * Log file location: /tmp/nd4j_allocations_&lt;PID&gt;.log (configurable via SD_ALLOCATION_LOG_DIR)
  * </p>
  *
  * @return String containing the log file path
  */
 String getAllocationLogPath();

 /**
  * Generates a comprehensive leak source analysis report combining data from ALL lifecycle trackers.
  * <p>
  * This method analyzes undeleted allocations across all 5 lifecycle trackers:
  * <ul>
  *   <li>NDArrayLifecycleTracker</li>
  *   <li>DataBufferLifecycleTracker</li>
  *   <li>TADCacheLifecycleTracker</li>
  *   <li>ShapeCacheLifecycleTracker</li>
  *   <li>OpContextLifecycleTracker</li>
  * </ul>
  * <p>
  * For each allocation source (Java method or C++ function), the report shows:
  * <ul>
  *   <li>Total number of undeleted allocations</li>
  *   <li>Breakdown by object type (NDArray, DataBuffer, TAD, Shape, OpContext)</li>
  *   <li>Total bytes leaked</li>
  *   <li>Example stack traces (both Java and C++)</li>
  * </ul>
  * <p>
  * Results are sorted by total leak count, making it easy to identify the top leak sources.
  *
  * @param outputDir Directory where report files should be written (e.g., "./leak_reports").
  *                  If null or empty, uses current directory.
  *
  * <p>Output files generated:</p>
  * <ul>
  *   <li>comprehensive_leak_report.txt - Detailed report with top 50 leak sources</li>
  *   <li>Console output shows top 20 leak sources summary</li>
  * </ul>
  *
  * <p>Example usage:</p>
  * <pre>{@code
  * // Enable tracking
  * Nd4j.getNativeOps().enableNDArrayTracking();
  * Nd4j.getNativeOps().enableDataBufferTracking();
  * Nd4j.getNativeOps().enableTADCacheTracking();
  * Nd4j.getNativeOps().enableShapeCacheTracking();
  * Nd4j.getNativeOps().enableOpContextTracking();
  *
  * // Run workload
  * runYourWorkload();
  *
  * // Generate analysis
  * Nd4j.getNativeOps().generateComprehensiveLeakAnalysis("./leak_reports");
  * }</pre>
  *
  * @see #enableNDArrayTracking()
  * @see #enableDataBufferTracking()
  */
 void generateComprehensiveLeakAnalysis(String outputDir);

 /**
  * Clears all cached TAD packs to prevent memory leaks.
  * This is particularly useful when running memory leak tests or
  * during application shutdown to free accumulated cache memory.
  * NOTE: Will return early without action if setTADCacheShutdownInProgress(true) was called.
  */
 void clearTADCache();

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
 void setTADCacheShutdownInProgress(boolean inProgress);

 /**
  * Check if TAD cache shutdown is in progress.
  * @return true if shutdown is marked as in progress
  */
 boolean isTADCacheShutdownInProgress();

 /**
  * Clears all cached shape buffers to prevent memory leaks.
  * This is called during application shutdown to free accumulated cache memory.
  * NOTE: Will return early without action if setShapeCacheShutdownInProgress(true) was called.
  */
 void clearShapeCache();

 /**
  * Marks that shutdown is in progress for the shape cache.
  * When set to true, clearShapeCache() becomes a no-op to avoid segfaults
  * during JVM shutdown when buffers may still have external references.
  *
  * @param inProgress true to mark shutdown in progress, false otherwise
  */
 void setShapeCacheShutdownInProgress(boolean inProgress);

 /**
  * Check if shape cache shutdown is in progress.
  *
  * @return true if setShapeCacheShutdownInProgress(true) was called
  */
 boolean isShapeCacheShutdownInProgress();

 /**
  * Get the total number of cached shape buffer entries.
  *
  * @return Total number of cached shape buffers across all stripes
  */
 long getShapeCachedEntries();

 /**
  * Get the total memory used by cached shape buffers in bytes.
  *
  * @return Total memory used in bytes
  */
 long getShapeCachedBytes();

 /**
  * Get the peak number of shape entries that were cached simultaneously.
  *
  * @return Peak number of cached shape buffers
  */
 long getShapePeakCachedEntries();

 /**
  * Get the peak memory usage by cached shape buffers in bytes.
  *
  * @return Peak memory usage in bytes
  */
 long getShapePeakCachedBytes();

 /**
  * Get the total number of cached TAD pack entries.
  *
  * @return Total number of cached TAD packs across all stripes
  */
 long getTADCachedEntries();

 /**
  * Get the total memory used by cached TAD packs in bytes.
  * This includes both shape_info and offset buffer sizes.
  *
  * @return Total memory used in bytes
  */
 long getTADCachedBytes();

 /**
  * Get the peak number of TAD pack entries that were cached simultaneously.
  *
  * @return Peak number of cached TAD packs
  */
 long getTADPeakCachedEntries();

 /**
  * Get the peak memory usage by cached TAD packs in bytes.
  *
  * @return Peak memory usage in bytes
  */
 long getTADPeakCachedBytes();

 /**
  * Get a string representation of the shape cache for debugging.
  * Shows the trie structure with cached shape buffers.
  * The returned string must be freed using freeString().
  *
  * @param maxDepth Maximum depth to traverse (default: 10, -1 for unlimited)
  * @param maxEntries Maximum number of entries to show (default: 100, -1 for unlimited)
  * @return String representation of the shape cache
  */
 String getShapeCacheString(int maxDepth, int maxEntries);

 /**
  * Get a string representation of the TAD cache for debugging.
  * Shows the trie structure with cached TAD packs.
  * The returned string must be freed using freeString().
  *
  * @param maxDepth Maximum depth to traverse (default: 10, -1 for unlimited)
  * @param maxEntries Maximum number of entries to show (default: 100, -1 for unlimited)
  * @return String representation of the TAD cache
  */
 String getTADCacheString(int maxDepth, int maxEntries);

 /**
  * Check and cleanup caches at configurable intervals.
  * Called after operations to prevent cache accumulation.
  */
 void checkAndCleanupCaches();

 // NEW: Temporal leak analysis
 void generateNDArrayTemporalLeakReport(String outputPath, int windowCount, double windowDurationSec);
 void generateTADCacheTemporalLeakReport(String outputPath, int windowCount, double windowDurationSec);

 // NEW: Snapshot differential analysis
 long captureNDArrayLeakSnapshot();
 long captureTADCacheLeakSnapshot();
 void generateNDArraySnapshotDiff(long snapshot1, long snapshot2, String outputPath);
 void generateTADCacheSnapshotDiff(long snapshot1, long snapshot2, String outputPath);
 void clearNDArraySnapshots();
 void clearTADCacheSnapshots();

 // ===============================
 // DeallocatorService Lifecycle Tracking
 // Records Java-side deallocation statistics from DeallocatorService
 // to be merged with C++ lifecycle trackers in UnifiedMemoryReporter
 // ===============================

 /**
  * Records a snapshot of DeallocatorService statistics for integration with C++ lifecycle tracking.
  * <p>
  * This method is called by the Java DeallocatorService to push its time-series
  * tracking data to the C++ DeallocatorServiceLifecycleTracker, which is then
  * merged into the UnifiedMemoryReporter.
  * </p>
  * <p>
  * Only functional when built with SD_GCC_FUNCTRACE. No-op otherwise.
  * </p>
  *
  * @param totalAllocations Total number of allocations tracked
  * @param totalDeallocations Total number of deallocations tracked
  * @param totalBytesAllocated Total bytes allocated
  * @param totalBytesDeallocated Total bytes deallocated
  * @param peakLiveCount Peak number of live objects observed
  * @param peakBytes Peak bytes in use observed
  */
 void recordDeallocatorServiceSnapshot(long totalAllocations, long totalDeallocations,
                                       long totalBytesAllocated, long totalBytesDeallocated,
                                       long peakLiveCount, long peakBytes);

 /**
  * Enables DeallocatorService lifecycle tracking on the C++ side.
  * <p>
  * When enabled, the DeallocatorServiceLifecycleTracker will store snapshots
  * pushed from Java and include them in UnifiedMemoryReporter output.
  * </p>
  */
 void enableDeallocatorServiceTracking();

 /**
  * Disables DeallocatorService lifecycle tracking on the C++ side.
  */
 void disableDeallocatorServiceTracking();

 /**
  * Checks if DeallocatorService tracking is enabled.
  *
  * @return true if tracking is enabled
  */
 boolean isDeallocatorServiceTrackingEnabled();

 /**
  * Gets the current live count from DeallocatorService tracker.
  *
  * @return current live count (allocations - deallocations)
  */
 long getDeallocatorServiceLiveCount();

 /**
  * Gets the current bytes in use from DeallocatorService tracker.
  *
  * @return current bytes in use (allocated - deallocated)
  */
 long getDeallocatorServiceBytesInUse();

 /**
  * Free a string returned by native code.
  *
  * @param ptr String pointer to free
  */
 void freeString(String ptr);

 // ===============================
 // Allocation Context for Lifecycle Tracking
 // Allows Java code to tag allocations with operation names
 // ===============================

 /**
  * Set the current allocation context (operation name) for lifecycle tracking.
  * <p>
  * This allows tagging native memory allocations with the operation that triggered them,
  * providing much better granularity in leak reports. For example, instead of seeing
  * "720 leaks from data_buffer_alloc", you'll see "50 leaks from Sum", "30 leaks from Mean", etc.
  * </p>
  * <p>
  * The context is thread-local, so each thread can have its own context.
  * Call {@link #clearAllocationContext()} when the operation is complete.
  * </p>
  * <p>
  * Only functional when built with SD_GCC_FUNCTRACE. No-op otherwise.
  * </p>
  *
  * @param opName The operation name to associate with allocations (e.g., "Sum", "Mean", "Concat")
  */
 void setAllocationContext(String opName);

 /**
  * Clear the current allocation context for this thread.
  * <p>
  * Call this after op creation/execution to stop tagging allocations with the operation name.
  * </p>
  */
 void clearAllocationContext();


 void recordJavaNDArrayAllocation(OpaqueNDArray array, long size, int dataType, boolean isView);

 void recordJavaNDArrayDeallocation(OpaqueNDArray array);

 void recordJavaDataBufferAllocation(OpaqueDataBuffer buffer, long size, int dataType, boolean isWorkspace);

 void recordJavaDataBufferDeallocation(OpaqueDataBuffer buffer);

 void recordJavaOpContextAllocation(OpaqueContext context, int nodeId, long fastpathInSize, long fastpathOutSize, long intermediateResultsSize, long handlesSize, boolean hasWorkspace, boolean isFastPath);

 void recordJavaOpContextDeallocation(OpaqueContext context);

 /**
  * Update the Java stack trace for an existing NDArray allocation record.
  * <p>
  * This is called from Java after creating an OpaqueNDArray to provide the full Java stack trace
  * captured before the JNI boundary. This gives much better context than capturing the stack
  * trace from within native code.
  * </p>
  * <p>
  * Only functional when built with SD_GCC_FUNCTRACE. No-op otherwise.
  * </p>
  *
  * @param array The OpaqueNDArray whose allocation record should be updated
  * @param javaStackTrace The full Java stack trace as a string
  */
 void updateAllocationJavaStackTrace(OpaqueNDArray array, String javaStackTrace);

 // ===============================
 // Op Timing Tracker API
 // Low-overhead op execution timing with phase breakdown,
 // histograms, and export capabilities
 // ===============================

 /**
  * Enable op timing tracker.
  * @param enabled 1 to enable, 0 to disable
  * @param detailed 1 for phase-level timing, 0 for total-only
  */
 void setOpTimingEnabled(int enabled, int detailed);

 /**
  * Enable op timing with Chrome trace export.
  * @param detailed 1 for phase-level timing, 0 for total-only
  */
 void setOpTimingEnabledWithTrace(int detailed);

 /**
  * Check if op timing is enabled.
  * @return 1 if enabled, 0 if disabled
  */
 int isOpTimingEnabled();

 /**
  * Flush ring buffer to aggregated stats.
  * Call before reading any stats.
  */
 void flushOpTiming();

 /**
  * Print top N ops by total time to stdout.
  * @param topN number of ops to show
  */
 void printOpTimingStats(int topN);

 /**
  * Print phase breakdown for a specific op to stdout.
  * @param opName name of the op to analyze
  */
 void printOpTimingBreakdown(String opName);

 /**
  * Print timing histogram for a specific op to stdout.
  * @param opName name of the op to analyze
  */
 void printOpTimingHistogram(String opName);

 /**
  * Print per-thread timing statistics to stdout.
  */
 void printOpTimingThreadStats();

 /**
  * Reset all timing data.
  */
 void resetOpTiming();

 /**
  * Get number of unique ops tracked.
  * @return number of unique ops
  */
 int getOpTimingNumOps();

 /**
  * Get total number of op executions tracked.
  * @return total execution count
  */
 long getOpTimingTotalExecutions();

 /**
  * Export timing data to Chrome trace JSON format.
  * Visualizable in chrome://tracing or Perfetto.
  * @param filename output file path
  * @return 1 on success, 0 on failure
  */
 int exportOpTimingChromeTrace(String filename);

 /**
  * Export timing data to CSV format.
  * @param filename output file path
  * @return 1 on success, 0 on failure
  */
 int exportOpTimingCSV(String filename);

 // ========================
 // Workspace Management API
 // ========================

 /**
  * Create a native workspace for bump-allocated memory.
  * @param initialSize initial allocation in bytes
  * @return opaque workspace pointer
  */
 Pointer createNativeWorkspace(long initialSize);

 /**
  * Destroy a native workspace and free all memory.
  */
 void destroyNativeWorkspace(Pointer workspace);

 /**
  * Enter workspace scope - resets offsets for new allocation cycle.
  */
 void workspaceScopeIn(Pointer workspace);

 /**
  * Exit workspace scope - resets offsets, making memory reusable.
  */
 void workspaceScopeOut(Pointer workspace);

 /**
  * Attach a workspace to an op execution context.
  */
 void attachWorkspaceToContext(OpaqueContext ctx, Pointer workspace);

 /**
  * Detach workspace from context.
  */
 void detachWorkspaceFromContext(OpaqueContext ctx);

 /**
  * Get the current used size (offset) of the workspace.
  */
 long getWorkspaceCurrentOffset(Pointer workspace);

 /**
  * Get the total allocated size of the workspace.
  */
 long getWorkspaceAllocatedSize(Pointer workspace);

 // ========================
 // Multi-Backend Workspace API
 // ========================

 /**
  * Create a multi-backend workspace with device awareness.
  */
 Pointer createNativeMultiBackendWorkspace(long initialSize, int primaryDeviceType, int primaryDeviceIndex);

 /**
  * Create a multi-backend workspace with full configuration, including crossDeviceMirroring:
  * when true, allocating on one device keeps every other device that already holds a valid
  * copy SHARED instead of invalidating it; when false (the 3-arg
  * {@link #createNativeMultiBackendWorkspace}'s behavior), a new allocation claims its device
  * EXCLUSIVE and invalidates the rest.
  */
 Pointer createNativeMultiBackendWorkspaceWithConfig(long initialSize, long maxSize,
         boolean crossDeviceMirroring, boolean asyncTransfers, int primaryDeviceType,
         int primaryDeviceIndex, String id);

 /**
  * Destroy a multi-backend workspace.
  */
 void destroyNativeMultiBackendWorkspace(Pointer handle);

 /**
  * Allocate bytes from multi-backend workspace on primary device.
  */
 Pointer nativeMbwAllocateBytes(Pointer handle, long numBytes);

 /**
  * Multi-backend workspace scope in.
  */
 void nativeMbwScopeIn(Pointer handle);

 /**
  * Multi-backend workspace scope out.
  */
 void nativeMbwScopeOut(Pointer handle);

 /**
  * Transfer data between devices in multi-backend workspace.
  */
 void nativeMbwTransferTo(Pointer handle, int srcDeviceType, int srcDeviceIndex,
                          int dstDeviceType, int dstDeviceIndex);

 /**
  * Get coherence state for a device.
  */
 int nativeMbwGetCoherenceState(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Set coherence state for a device directly. Callers are expected to only claim SHARED,
  * EXCLUSIVE or MODIFIED for a device that actually holds an allocation
  * ({@link #nativeMbwHasDeviceAllocation}); marking a device INVALID is always safe, including
  * for a device with no allocation (a no-op).
  */
 void nativeMbwSetCoherenceState(Pointer handle, int deviceType, int deviceIndex, int state);

 /**
  * Enable or disable crossDeviceMirroring after construction. Takes effect on the next
  * allocation; it does not retroactively change the coherence state of existing copies.
  */
 void nativeMbwSetCrossDeviceMirroring(Pointer handle, boolean enabled);

 /**
  * Get total allocated size across all devices.
  */
 long nativeMbwGetTotalAllocatedSize(Pointer handle);

 /**
  * Allocate bytes on a specific device in a multi-backend workspace.
  * @param handle multi-backend workspace handle
  * @param numBytes bytes to allocate
  * @param deviceType device type (0=CPU, 1=CUDA)
  * @param deviceIndex device index
  * @return pointer to allocated memory, or null on failure
  */
 Pointer nativeMbwAllocateBytesOnDevice(Pointer handle, long numBytes, int deviceType, int deviceIndex);

 /**
  * Sync a specific device (e.g., cudaDeviceSynchronize for CUDA devices).
  */
 void nativeMbwSyncDevice(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Sync all devices in the workspace.
  */
 void nativeMbwSyncAllDevices(Pointer handle);

 /**
  * Get the allocated size on a specific device.
  */
 long nativeMbwGetAllocatedSizeOnDevice(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Get the current workspace offset on the primary device.
  */
 long nativeMbwGetCurrentOffset(Pointer handle);

 /**
  * Get the current offset on a specific device.
  */
 long nativeMbwGetCurrentOffsetOnDevice(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Release the allocation on a specific device (freeing its region entirely, not merely
  * invalidating it). The primary device's allocation must not be released this way; destroy the
  * whole workspace instead.
  */
 void nativeMbwReleaseOnDevice(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Get the number of devices that currently hold an allocation.
  */
 int nativeMbwGetActiveDeviceCount(Pointer handle);

 /**
  * Check whether a specific device currently holds an allocation.
  */
 boolean nativeMbwHasDeviceAllocation(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Make one device's copy valid, transferring from the newest valid device when needed.
  */
 void nativeMbwEnsureValidOn(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Ensure one device has a workspace of at least minSize bytes. A region that holds allocations
  * is not reallocated; a new workspace is INVALID while another device holds a valid copy.
  */
 void nativeMbwEnsureWorkspaceOnDevice(Pointer handle, int deviceType, int deviceIndex, long minSize);

 /**
  * Record a write to one device's copy: it becomes the newest copy and every other device's
  * copy becomes stale. A device with no allocations is left alone.
  */
 void nativeMbwMarkModified(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Mark one device's copy stale.
  */
 void nativeMbwInvalidateDevice(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Invalidate every device's copy except the one given.
  */
 void nativeMbwInvalidateAllExcept(Pointer handle, int deviceType, int deviceIndex);

 /**
  * Test-only fault injection: make the next cross-device transfer on this workspace fail
  * after the target is marked INVALID and before any byte moves, leaving the target INVALID
  * and the source untouched. Consumed by the first transfer attempt that follows. CPU is
  * single-device and never reaches the check, so this is a documented no-op there.
  */
 void nativeMbwSetFailNextTransfer(Pointer handle, boolean fail);

 // ─── Native Graph Executor (DynamicShapePlan) ────────────────────────────

 /**
  * Create a native plan cache. The returned handle owns the lifetimes of all
  * shape-keyed plan handles dispatched from it. Call {@link #freeNativePlanCache(Pointer)}
  * to release. Usually one cache per SameDiff instance.
  */
 Pointer createNativePlanCache();

 /**
  * Free a native plan cache, releasing all compiled plan handles it owns and
  * all associated GPU memory (capture buffers, workspaces, replay state).
  * While a borrower (executor or execution binding) still holds a plan lease the cache
  * is kept: its unleased plans are freed now, the leased ones when their last lease is
  * released.
  *
  * @return 1 when the cache was destroyed, 0 when a lease kept it, -1 when the teardown
  *         failed: the cache is kept and {@link #lastErrorMessage()} says why
  */
 int freeNativePlanCache(Pointer cache);

 /**
  * Free a native plan cache whose owning graph was collected without freeing it.
  * Every borrower of a cache references the graph that owns it, so none survives the
  * graph: the plan leases they never released are dropped and every plan is freed.
  * During JVM shutdown the teardown is skipped and the process reclaims the cache.
  * Never call this for a cache a live borrower may still use.
  *
  * @return 1 when the cache is gone, 0 when a plan or lease survived the teardown: the
  *         cache is kept and {@link #lastErrorMessage()} says why
  */
 int freeAbandonedNativePlanCache(Pointer cache);

 /**
  * Clear the cache's in-memory map of shape-keyed plan handles WITHOUT freeing
  * the cache itself. Typically called when the graph structure changes so stale
  * shape-keyed handles don't linger.
  */
 void clearNativePlanCacheHandle(Pointer cache);

 /**
  * Configure the process-wide native plan cache byte budget (0 = auto).
  */
 default void setNativePlanCacheMaxBytes(long maxBytes) {
 }

 /**
  * Query the configured process-wide native plan cache byte budget (0 = auto).
  */
 default long getNativePlanCacheMaxBytes() {
  return 0L;
 }

 /**
  * Passivate unpinned plans, trim pooled buffers, and evict LRU unpinned plans
  * in {@code cache} until estimated total owned bytes {@code <= targetMaxBytes}
  * ({@code 0} evicts all unpinned plans). Returns estimated bytes reclaimed.
  */
 default long trimNativePlanCacheHandle(Pointer cache, long targetMaxBytes) {
  return 0L;
 }

 /**
  * Query total estimated native bytes held by all plans in {@code cache}.
  */
 default long getNativePlanCacheEstimatedBytes(Pointer cache) {
  return 0L;
 }

 /**
  * Number of failed persistent device allocations ({@code CudaMemoryPool::allocateDirect})
  * on {@code deviceId} since process start; a negative device sums every device.
  * Backends without persistent device allocations return 0.
  */
 long getDirectAllocationFailureCount(int deviceId);

 /**
  * Number of failed per-plan cuBLAS capture-workspace allocations on {@code deviceId}
  * since process start; a negative device sums every device. Such a failure does not
  * stop execution (cuBLAS runs without the dedicated workspace), so callers asserting
  * clean execution check this counter. Backends without cuBLAS return 0.
  */
 long getCublasWorkspaceAllocationFailureCount(int deviceId);

 /**
  * Number of DSP faults of {@code kind} since process start (0 = plan teardown, 1 = seal window, 2 = capture claim). A fault is an invariant violation the
  * DSP failed closed on. Always on: independent of DSP diagnostics and of a later successful execute. A negative kind sums all; backends without a producer
  * return 0.
  */
 long getDspFaultCount(int kind);

 /**
  * Reason literal of the most recent fault of {@code kind}; empty when none (never null).
  */
 String getDspLastFaultReason(int kind);

 /**
  * Dispatch a serialized DynamicShapePlan against a set of placeholder shapes.
  * Looks up (or compiles on miss) a handle keyed by the placeholder shape signature
  * and returns it. The returned handle is owned by the cache and must not be freed
  * by the caller; it remains valid until the cache is cleared or freed.
  *
  * @param cache            cache handle from {@link #createNativePlanCache()}
  * @param planBytes        pointer to the serialized plan bytes
  * @param planBytesLen     size of the serialized plan in bytes
  * @param outputNames      {@code char**} of null-terminated output variable names
  * @param numOutputs       number of output names
  * @param phShapeInfoPtrs  {@code LongType**} of placeholder shape-info pointers
  *                         (e.g., from ConstantShapeHelper), in the order declared by the plan
  * @param numPlaceholders  number of placeholder shape-info pointers
  * @return handle to the compiled plan for this shape signature (cache-owned), or null on failure
  */
 Pointer dispatchNativePlan(Pointer cache,
                                    Pointer planBytes, long planBytesLen,
                                    Pointer outputNames, long numOutputs,
                                    Pointer phShapeInfoPtrs, long numPlaceholders,
                                    int graphExecutionMode, int newBorrower);

 /**
  * Acquire one independent cache lease without redispatch or plan-resource mutation.
  * The native cache validates membership without dereferencing the plan handle.
  * Pair every successful retain with one {@link #unpinNativePlan} call.
  * The caller must keep the cache alive; this protects cache residency only,
  * not executor resource retirement, execution, or external-buffer lifetimes.
  *
  * @return 1 if acquired; 0 for null handles, nonmembers, shutdown,
  *         clear-pending caches, or lease-count overflow
  */
 int retainNativePlan(Pointer cacheHandle, Pointer planHandle);

 /**
  * Unpin a plan handle, making it eligible for LRU eviction.
  * Must be called once for each lease acquired by {@link #dispatchNativePlan}
  * or {@link #retainNativePlan}. The plan remains protected until the last
  * lease is released.
  *
  * @param cacheHandle cache from createNativePlanCache (non-null)
  * @param planHandle  plan handle from dispatchNativePlan (null is safe — no-op)
  */
 void unpinNativePlan(Pointer cacheHandle, Pointer planHandle);

 /**
  * Mark the native plan cache subsystem as shutting down.
  * When set, unpinPlan() and plan eviction skip plan deletion entirely —
  * the OS reclaims all memory on process exit.
  *
  * This prevents SIGSEGV from CUDA API calls (cudaStreamDestroy, cudaFree,
  * cudaGraphExecDestroy) racing with JVM shutdown tearing down the CUDA context.
  *
  * Must be called from the JVM shutdown hook BEFORE DeallocatorService shutdown.
  *
  * @param inProgress true to mark shutdown in progress, false otherwise
  */
 void setPlanCacheShutdownInProgress(boolean inProgress);

 /**
  * Compile a serialized DynamicShapePlan into a native C++ executor.
  * @param serializedPlan pointer to the serialized plan bytes
  * @param planSize size of the serialized plan in bytes
  * @return opaque handle to the compiled plan, or null on failure
  * @deprecated Use {@link #dispatchNativePlan(Pointer, Pointer, long, Pointer, long, Pointer, long, int, int)}
  *             with a native plan cache instead — shape-keyed dispatch is required to avoid
  *             in-plan slot mutation across differing input shapes.
  */
 @Deprecated
 Pointer compileDynamicShapePlan(Pointer serializedPlan, long planSize);

 /**
  * Execute a compiled native plan.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param opContext OpaqueContext with inputs/outputs set via setGraphContextInputArray/setGraphContextOutputArray
  * @param stream backend execution stream pointer, or null for the backend default
  * @return 0 on success, non-zero on failure
  */
 int executeDynamicShapePlan(Pointer planHandle,
                                    OpaqueContext opContext,
                                    Pointer stream);

 /** Bind the current Java invocation's custom-op integer arguments to this
  * checkout. Slot indices are sorted serialized-plan ordinals; offsets has
  * count+1 entries, values has valueCount entries. Central metadata validates
  * all changes before any commit. Returns 0 on success, nonzero with lastError
  * on failure. No cache invalidation or pointer-generation change. */
 int updatePlanRuntimeIArgs(Pointer planHandle, OpaqueContext invocation, int count,
                           int[] slotIndices, int[] offsets, int valueCount, long[] values);

 /**
  * Free a compiled native plan.
  * @param planHandle handle from compileDynamicShapePlan()
  */
 void freeDynamicShapePlan(Pointer planHandle);

 /**
  * Bind every slot context of a compiled native plan to the given native random generator
  * (normally {@code Nd4j.getRandom().getStatePointer()}), so random ops executed by the plan
  * draw from - and advance - the same generator as eager execution. On CUDA the generator's
  * state is device-resident and advances inside captured graphs; host reseeds are uploaded
  * with an ordered device write before the next graph launch. Cheap (O(1)) when the binding
  * is unchanged. The default is a no-op for backends whose bindings do not expose it yet.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param rng native random generator to bind; null is ignored
  */
 void setPlanRandomGenerator(Pointer planHandle, OpaqueRandomGenerator rng);

 /**
  * Clear shape caches in a compiled plan. Must be called on session reset.
  * @param planHandle handle from compileDynamicShapePlan()
  */
 void clearDynamicShapePlanCaches(Pointer planHandle);

 /**
  * Force-clear ALL shape caches unconditionally (including static slots).
  * @param planHandle handle from compileDynamicShapePlan()
  */
 void clearAllDynamicShapePlanCachesForce(Pointer planHandle);

 /**
  * Release all GPU memory held by intermediate computation results while keeping
  * the plan structure alive. Frees CUDA graph replay handles and associated
  * replay resources,
  * cuBLAS workspace, and non-weight output slot NDArrays. The plan enters a
  * "cold" state and will re-warm on the next execute() call.
  *
  * @param planHandle handle from compileDynamicShapePlan()
  * @return the number of intermediate NDArrays freed
  */
 /** Caller guarantees completed independent output copies and no borrowed native output pointers. */
 int releaseGpuIntermediatesAfterOutputCopy(Pointer planHandle);

 int releaseGpuIntermediates(Pointer planHandle);

/**
  * Get constant cache bytes for a specific device.
  * @param deviceId the device ID
  * @return number of bytes cached for constants
  */
 long getConstantCacheBytes(int deviceId);

 /**
  * Get TAD cache entry count.
  * @return number of cached TAD entries
  */
 long getTadCacheEntries();

 /**
  * Get TAD cache memory usage in bytes.
  * @return number of bytes used by TAD cache
  */
 long getTadCacheBytes();

 /**
  * Clear constant cache for all devices.
  */
 void clearConstantCache();

 /**
  * Clear TAD cache.
  */
 void clearTadCache();

 /**
  * Returns true if Triton backend support is compiled and available at runtime.
  */
 boolean isTritonAvailable();

 /**
  * Get the total number of Triton kernel launches since the backend was initialized.
  * Returns 0 if Triton is not available. Used by tests to verify Triton execution.
  */
 long getTritonKernelLaunchCount();

 /**
  * Get the total number of Triton PTX cache hits since the backend was initialized.
  * Returns 0 if Triton is not available.
  */
 long getTritonCacheHitCount();

 /**
  * Reset all Triton execution counters to zero.
  */
 void resetTritonCounters();

 /**
  * Total Vulkan compute pipelines compiled (pipeline-cache misses) since the last
  * {@link #resetVulkanPipelineCompileCount()}. Returns -1 on backends without the
  * Vulkan pipeline cache.
  */
 long getVulkanPipelineCompileCount();

 /**
  * Total SPIR-V modules compiled from MLIR (in-memory and disk cache misses) since the
  * last {@link #resetVulkanPipelineCompileCount()}. Returns -1 on backends without the
  * Vulkan pipeline cache.
  */
 long getVulkanSpirvCompileCount();

 /**
  * Reset the Vulkan pipeline and SPIR-V compile counters to zero.
  */
 void resetVulkanPipelineCompileCount();

 /**
  * Retire every Vulkan pipeline whose recorder label ({@code "rowdispatch:<kernel>:<stage>"},
  * {@code "rowdispatchrange:<start>-<end>:<stage>"}) is the prefix or extends it at a ':' boundary, from the
  * live, evicted-SPIR-V and Tier-1 disk tiers. Returns how many distinct pipelines were retired (0 when nothing
  * matches). Throws for an empty prefix, and on backends without the Vulkan pipeline cache.
  */
 int invalidateVulkanPipelinesNamed(String pipelineKeyPrefix);

 /**
  * Forget every dispatch's per-stage emitted-primitive slots, so a stage reused from a cache tier afterwards
  * publishes its {@code UNWITNESSED} line. Every backend.
  */
 void forgetEmittedWitnesses();

 /**
  * Bytes of compiled device modules currently resident on the given device: Triton
  * CUmodules on CUDA, SPIR-V behind resident VkPipelines on Vulkan. This is the
  * quantity the module-residency budget and its LRU eviction apply to. Returns -1 on
  * backends without compiled device modules.
  */
 long getModuleResidencyBytes(int deviceId);

 /**
  * The pinned subset of {@link #getModuleResidencyBytes(int)}: bytes of resident compiled
  * modules on the given device held by a live capture or recording (Triton CUmodules
  * referenced by a CUDA graph capture handle, VkPipelines pinned by a plan or replay
  * handle). Returns to its pre-plan value once every plan and handle is released,
  * independent of the residency budget. Returns -1 on backends without compiled device
  * modules.
  */
 long getModuleResidencyPinnedBytes(int deviceId);

 /**
  * Explicit module-residency LRU flush on the given device: the same budget sweep a module
  * load/acquire runs, with no module excluded (Vulkan first retires every deferred pin
  * release whose submission completed). Never waits on the device. Under a budget smaller
  * than any module this leaves exactly the pinned set resident. Returns
  * {@link #getModuleResidencyBytes(int)} afterwards, or -1 on backends without compiled
  * device modules.
  */
 long enforceModuleResidencyBudget(int deviceId);

 /**
  * Read-only diagnostic: the content identity of every compiled module resident on the
  * given device (exactly the modules {@link #getModuleResidencyBytes(int)} sums), one
  * {@code "<content-key> pinned=<0|1>"} line per module, sorted. CUDA: the Triton disk-cache
  * content hash; Vulkan: {@code <spirv-hash>/<push-constant-bytes>}. Empty when none is
  * resident; {@code null} on backends without compiled device modules.
  */
 String getModuleResidencyKeys(int deviceId);

 /**
  * Invalidate all cached Triton compiled kernels (frees CUmodule GPU memory).
  */
 void invalidateTritonCache();

 /**
  * Export the Triton kernel disk cache to a shareable .tkcache bundle (STORED ZIP).
  * @param outputPath path to write the bundle file
  * @return number of kernels exported, or negative on error
  */
 int exportTritonCacheBundle(String outputPath);

 /**
  * Import a .tkcache bundle into the Triton override directory.
  * Kernels from bundles take priority over on-disk cache.
  * @param bundlePath path to the bundle file
  * @param validateArch if true, reject bundles for incompatible GPU architectures
  * @return number of kernels imported, -1 on error, -2 on arch mismatch
  */
 int importTritonCacheBundle(String bundlePath, boolean validateArch);

 /**
  * Read and return the manifest JSON from a .tkcache bundle without importing.
  * @param bundlePath path to the bundle file
  * @return JSON string with bundle manifest, or error JSON
  */
 String inspectTritonCacheBundle(String bundlePath);

 /**
  * Load a model from an SDZ or SDNB file entirely in C++.
  * @param filePath path to the .sdz or .sdnb file
  * @return opaque handle to the loaded model, or null on failure
  */
 Pointer loadModelFromFile(String filePath);

 /**
  * Compile a loaded model into a native execution plan.
  * @param modelHandle handle from loadModelFromFile()
  * @param requestedOutputNames pointer to array of C strings (const char**)
  * @param numOutputs number of requested outputs
  * @return opaque plan handle, or null on failure
  */
 Pointer compileModelPlan(Pointer modelHandle, Pointer requestedOutputNames, int numOutputs);

 /**
  * Convenience overload that converts String[] to native pointer array.
  */
 default Pointer compileModelPlan(Pointer modelHandle, String[] requestedOutputNames, int numOutputs) {
     PointerPointer<BytePointer> pp =
         new PointerPointer<>(numOutputs);
     for (int i = 0; i < numOutputs; i++) {
         pp.put(i, new BytePointer(requestedOutputNames[i]));
     }
     return compileModelPlan(modelHandle, (Pointer) pp, numOutputs);
 }

 /**
  * Free a loaded model.
  * @param modelHandle handle from loadModelFromFile()
  */
 void freeLoadedModel(Pointer modelHandle);

 /**
  * Read the declared FlatGraph shape of a variable in a model loaded via
  * {@link #loadModelFromFile(String)}, including placeholders that do not own an
  * NDArray (dynamic dimensions are reported as -1). Pass {@code dimensions == null}
  * and {@code maxRank == 0} to query the rank before allocating the output array.
  * Maps the {@code getLoadedModelVariableShape} export of NativeOpsDsp.h; the generated
  * backend bindings override this default with their native method.
  *
  * @param modelHandle  handle from loadModelFromFile()
  * @param variableName variable name in the loaded model
  * @param dimensions   output buffer for the shape (may be null when maxRank is 0)
  * @param maxRank      capacity of {@code dimensions}
  * @return the declared rank, or -1 when the variable/shape is unavailable or
  *         {@code dimensions} is too small
  */
 int getLoadedModelVariableShape(Pointer modelHandle, String variableName, long[] dimensions, int maxRank);

 /**
  * Look up a model-owned NDArray (constant or variable) of a model loaded via
  * {@link #loadModelFromFile(String)}. Maps the {@code getLoadedModelVariable} export of
  * NativeOpsDsp.h; the generated backend bindings override this default with their native method.
  *
  * @param modelHandle  handle from loadModelFromFile()
  * @param variableName variable name in the loaded model
  * @return the borrowed model-owned array (valid only while {@code modelHandle} remains loaded),
  *         or null / a null pointer when the model does not own that variable
  */
 OpaqueNDArray getLoadedModelVariable(Pointer modelHandle, String variableName);

 /**
  * Get the name of one external input of a compiled plan. Maps the
  * {@code getPlanExternalInputName} export of NativeOpsDsp.h; the generated backend bindings
  * override this default with their native method.
  *
  * @param planHandle handle from compileDynamicShapePlan() / compileModelPlan()
  * @param index      external input index in {@code [0, getPlanNumExternalInputs(planHandle))}
  * @return the external input name, or null when the index is invalid
  */
 String getPlanExternalInputName(Pointer planHandle, int index);

 /**
  * Report the number of inputs and outputs of the op compiled into one plan slot. Maps the
  * {@code getPlanSlotIOCounts} export of NativeOpsDsp.h; the generated backend bindings
  * override this default with their native method.
  *
  * @param planHandle    handle from compileDynamicShapePlan() / compileModelPlan()
  * @param slotIdx       op slot index
  * @param numInputsOut  receives the input count in element 0
  * @param numOutputsOut receives the output count in element 0
  * @return 0 on success, -1 when the handle or slot is invalid
  */
 int getPlanSlotIOCounts(Pointer planHandle, int slotIdx, int[] numInputsOut, int[] numOutputsOut);

 /**
  * Get the number of external inputs required by a compiled plan.
  * @param planHandle handle from compileDynamicShapePlan()
  * @return number of external inputs, or -1 on error
  */
 int getPlanNumExternalInputs(Pointer planHandle);

 /**
  * Get the number of requested outputs in a compiled plan.
  * @param planHandle handle from compileDynamicShapePlan()
  * @return number of requested outputs, or -1 on error
  */
 int getPlanNumRequestedOutputs(Pointer planHandle);

 /**
  * Get the number of slots (ops) in a compiled plan.
  * @param planHandle handle from compileDynamicShapePlan()
  * @return number of slots, or -1 on error
  */
 int getPlanNumSlots(Pointer planHandle);

 // ── External input introspection ─────────────────────────────────────────

 /** True if ext[extIdx] is classified as variable (participates in staging D2D). */
 boolean getPlanIsExternalInputVariable(Pointer planHandle, int extIdx);

 /** True if ext[extIdx] is classified as placeholder (forces H2D sync). */
 boolean getPlanIsExternalInputPlaceholder(Pointer planHandle, int extIdx);

 /** Count of external inputs currently classified as variable. */
 int getPlanNumVariableExternalInputs(Pointer planHandle);

 /**
  * Device address of the plan-owned staging buffer for ext[extIdx] in the table of the device
  * whose segment staged last, or 0 if none. A multi-device plan keeps one staging table per
  * CUDA device; use {@link #getPlanStagingBufferAddressOnDevice} to ask about one device.
  */
 long getPlanStagingBufferAddress(Pointer planHandle, int extIdx);

 /**
  * Device address of the plan-owned staging buffer for ext[extIdx] on CUDA device
  * {@code deviceId}, or 0 if that device holds none. A negative deviceId means the calling
  * thread's current device.
  */
 long getPlanStagingBufferAddressOnDevice(Pointer planHandle, int extIdx, int deviceId);

 /** Device address the graph will read from for ext[extIdx] (staging or original). */
 long getPlanEffectiveExternalAddress(Pointer planHandle, int extIdx);

 /** Number of variable ext inputs with allocated staging buffers. */
 int getPlanNumStagingBuffers(Pointer planHandle);

 /** Current plan execution count. */
 int getPlanExecuteCount(Pointer planHandle);

 /** Number of cached variable ext input indices (fast-path list). */
 int getPlanNumCachedVariableExtIndices(Pointer planHandle);

 /** Get the i-th cached variable ext input index. Returns -1 if out of range. */
 int getPlanCachedVariableExtIndex(Pointer planHandle, int i);

 /** Get the staging buffer NDArray for ext[extIdx]. Returns null if none. */
 OpaqueNDArray getPlanStagingBufferArray(Pointer planHandle, int extIdx);

 /**
  * Atomically copy staging buffer content for ext[extIdx] into dstBuffer.
  * Avoids the stale-pointer race of extracting specialBuffer() then copying separately.
  * Returns: 0=success, -1=no staging, -2=invalid staging, -3=copy failed.
  */
 int copyPlanStagingToBuffer(Pointer planHandle, int extIdx, OpaqueDataBuffer dstBuffer);

 /** Device address of the last externalArrays[extIdx] passed to execute(). */
 long getPlanLastExternalInputAddress(Pointer planHandle, int extIdx);

 /**
  * Enable or disable CUDA Graphs for a compiled plan.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param enabled true to enable CUDA Graph capture/replay
  */
 void setPlanCudaGraphsEnabled(Pointer planHandle, boolean enabled);

 /**
  * Set the minimum segment size for CUDA graph capture.
  * Segments smaller than this are executed slot-by-slot. Default: 10.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param minSize minimum number of slots (clamped to &gt;=1)
  */
 void setPlanMinCaptureSegmentSize(Pointer planHandle, int minSize);

 /**
  * Set maximum segment size for CUDA graph capture to prevent OOM during capture.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param maxSize maximum slots per capture segment (0 for unlimited)
  */
 void setPlanMaxCaptureSegmentSize(Pointer planHandle, int maxSize);

 /**
  * Enable/disable "shapes frozen" mode for a compiled plan.
  * When frozen, shape inference and cache clearing are skipped between executions.
  * Use during static KV decode where external input shapes are guaranteed constant.
  * @param planHandle handle from compileDynamicShapePlan()
  * @param frozen true to enable, false to disable
  */
 void setPlanShapesFrozen(Pointer planHandle, boolean frozen);

  /**
   * Enable/disable shape-only dry-run mode for a compiled plan.
   * When enabled, executeSlot() runs all dispatch infrastructure (shape caching,
   * frozen detection, output allocation, segment dispatch) but skips op kernel execution.
   * Use to measure pure dispatch/infrastructure overhead separately from compute.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param enabled true to enable shape-only mode, false to disable
   */
  void setPlanShapeOnlyMode(Pointer planHandle, boolean enabled);

  /**
   * Enable/disable execution timing breakdown logging for a compiled plan.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param enabled true to enable timing, false to disable
   */
  void setPlanExecutionTimingEnabled(Pointer planHandle, boolean enabled);

  /**
   * Enable/disable trace logging for DSP execution decisions.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param enabled true to enable trace, false to disable
   */
  void setPlanTraceEnabled(Pointer planHandle, boolean enabled);

  /**
   * Mark the plan's slot devices as pinned by the caller (see
   * {@code DynamicShapePlan#applyExplicitPlacement}). A pinned placement is never moved by the
   * native capacity check: one its devices cannot hold fails as out of memory before anything
   * is allocated.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param pinned true when the caller placed the slots explicitly
   */
  void setPlanExplicitPlacement(Pointer planHandle, boolean pinned);

  /**
   * Set the JIT compilation mode for DSP segment execution.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param mode 0 = GRAPH_ONLY (default), 1 = JIT_ONLY, 2 = GRAPH_PLUS_JIT
   */
  void setPlanJitMode(Pointer planHandle, int mode);

  /**
   * Allow or forbid backend code generation while executing this plan (GraphCompilationPolicy).
   * When forbidden (bundle-only), a backend artifact the bundle directory and the persistent
   * artifact tiers cannot serve is never compiled at run time: a compiled build fails, and an
   * admission whose emission probe has no artifact declines the slot. Applies only before the
   * plan's first execute (the plan ignores it, with a DSP PHASE VIOLATION diagnostic, afterwards).
   * @param planHandle handle from compileDynamicShapePlan()
   */
  void setPlanRuntimeCompilationAllowed(Pointer planHandle, boolean allowed);

  /**
   * Set the bundle-owned directory of precompiled backend artifacts. The plan copies the path;
   * an empty or null path names no bundle. Applies only before the plan's first execute.
   * @param planHandle handle from compileDynamicShapePlan()
   */
  void setPlanRuntimeArtifactDirectory(Pointer planHandle, String directory);

  /**
   * Offline bundle generation: publish every backend artifact the plan builds or loads into
   * {@code directory}, in the layout {@link #setPlanRuntimeArtifactDirectory} reads back. The plan
   * copies the path; an empty or null path exports nothing. Applies only before the plan's first
   * execute.
   * @param planHandle handle from compileDynamicShapePlan()
   */
  void setPlanArtifactOutputDirectory(Pointer planHandle, String directory);

  /**
   * Set the graph execution mode for DSP execution.
   * Controls which backend is used for segment execution.
   * @param planHandle handle from compileDynamicShapePlan()
   * @param mode 0=AUTO, 1=SLOT_BY_SLOT, 2=CUDA_GRAPHS, 3=NVRTC_JIT, 4=PTX_JIT,
   *             5=TRITON, 6=MLX, 7=ARM_HYBRID, 8=NNAPI, 9=HIP_GRAPHS (removed),
   *             10=LEVEL_ZERO, 11=VULKAN, 12=METAL, 13=TPU, 14=HEXAGON,
   *             15=OPENVINO, 16=TVM (deprecated), 17=EMULATED_REPLAY,
   *             18=SHAPE_INFERENCE_ONLY, 19=PORTABLE_REPLAY, 20=ONEDNN
   */
  void setPlanGraphExecutionMode(Pointer planHandle, int mode);

  /** Applied graph execution mode, or -1 when unavailable. */
  int getPlanGraphExecutionMode(Pointer planHandle);

  /**
   * Set maximum sizes for specific output slots (KV cache pre-allocation).
   * When set, these slots will be pre-allocated at the specified maximum size,
   * keeping buffer addresses stable across all subsequent steps.
   * This enables CUDA graph capture for models with growing KV caches.
   * 
   * @param planHandle handle from compileDynamicShapePlan()
   * @param numSlots number of slot entries
   * @param slotIndices output slot indices
   * @param maxSizes maximum sizes (in number of elements)
   */
  void setPlanOutputSlotMaxSizes(Pointer planHandle, long numSlots,
                                          int[] slotIndices, long[] maxSizes);

  /**
   * Configure plan-managed KV scatter for CUDA-graph-compatible decode loops.
   *
   * After this call the plan executes a batched KV scatter after each execute(),
   * updating static KV buffers at the current position and incrementing the
   * position scalar. Eliminates the Java-side scatterNewEntries() round-trip.
   *
   * @param planHandle          handle from compileDynamicShapePlan()
   * @param presentSlotIndices  int[] of output slot indices for present KV tensors
   * @param staticKvBufferPtrs  Pointer[] of NDArray native handles for static KV buffers
   * @param numPairs            number of (present, static) pairs
   * @param dtypeInt            DataType code of the KV tensors
   * @param heads               number of attention heads
   * @param srcSeqLen           present sequence length (typically 1 for decode)
   * @param dstSeqLen           static buffer sequence length (= maxKvLen)
   * @param dim                 head dimension
   * @param kvPositionPtr       LongPointer to device-accessible int64 position scalar
   */
  default void configurePlanKvScatter(Pointer planHandle,
                                       int[] presentSlotIndices,
                                       Pointer[] staticKvBufferPtrs,
                                       long numPairs,
                                       int dtypeInt,
                                       long heads,
                                       long srcSeqLen,
                                       long dstSeqLen,
                                       long dim,
                                       LongPointer kvPositionPtr) {
      // Array-convenience overload. This signature can never be the JavaCPP-generated
      // native binding itself: JavaCPP has no "array of generic Pointer" mapping for a
      // `const sd::Pointer*` (T**) parameter -- only PointerPointer. Every backend
      // generates presentSlotIndices/kvPositionPtr in lockstep Pointer/Buffer/array
      // families (IntPointer+LongPointer, IntBuffer+LongBuffer, int[]+long[]), while the
      // pointer-to-pointer parameter stays PointerPointer in all three. So this method
      // must marshal to the IntPointer/PointerPointer/LongPointer overload below (the
      // one the native bindings actually implement) rather than being a silent no-op.
      IntPointer slotIndicesPtr = new IntPointer(presentSlotIndices);
      PointerPointer staticBufPtr = new PointerPointer(staticKvBufferPtrs);
      try {
          configurePlanKvScatter(planHandle, slotIndicesPtr, staticBufPtr, numPairs, dtypeInt,
                  heads, srcSeqLen, dstSeqLen, dim, kvPositionPtr);
      } finally {
          slotIndicesPtr.deallocate();
          staticBufPtr.deallocate();
      }
  }

  /**
   * Native-binding-matching overload of {@link #configurePlanKvScatter(Pointer, int[], Pointer[],
   * long, int, long, long, long, long, LongPointer)}. Backends that support plan-managed KV
   * scatter implement this exact signature as a native method; backends that do not simply
   * inherit this no-op default.
   */
  void configurePlanKvScatter(Pointer planHandle,
                                       IntPointer presentSlotIndices,
                                       PointerPointer staticKvBufferPtrs,
                                       long numPairs,
                                       int dtypeInt,
                                       long heads,
                                       long srcSeqLen,
                                       long dstSeqLen,
                                       long dim,
                                       LongPointer kvPositionPtr);

  /**
   * Reset the KV cache position managed by the plan (e.g., after prefill).
   *
   * @param planHandle  handle from compileDynamicShapePlan()
   * @param position    new cache position value
   */
  void resetPlanKvCachePosition(Pointer planHandle, long position);

  /**
   * Get the current KV cache position managed by the plan.
   *
   * @param planHandle  handle from compileDynamicShapePlan()
   * @return current position, or -1 if KV scatter not configured
   */
  long getPlanKvCachePosition(Pointer planHandle);

  /**
   * Get the number of graph segments in a compiled plan.
   * @param planHandle handle from compileDynamicShapePlan()
   * @return number of segments, or -1 on error
   */
  int getPlanNumSegments(Pointer planHandle);

 /**
  * Get the number of segments captured as CUDA graphs.
  * @param planHandle handle from compileDynamicShapePlan()
  * @return number of captured segments
  */
 int getPlanNumCapturedGraphSegments(Pointer planHandle);

 /**
  * Get the total number of CUDA graph replays across all segments.
  * @param planHandle handle from compileDynamicShapePlan()
  * @return total replay count
  */
 int getPlanTotalGraphReplays(Pointer planHandle);

 /**
  * Validate that the captured CUDA graph covers all ops in the plan segment.
  * Must be called AFTER at least one execution with CUDA graphs enabled
  * and debug/verbose mode active (so the capture audit was collected).
  *
  * @param planHandle handle from compileDynamicShapePlan()
  * @return true if all ops contributed at least one CUDA graph node,
  *         false if any ops are host-only (their work won't replay)
  */
 boolean validatePlanCapturedGraph(Pointer planHandle);

 /**
  * Get the number of host-only ops detected during the last CUDA graph capture.
  * Host-only ops do work during capture but produce zero CUDA graph nodes,
  * meaning their results will be STALE on graph replay.
  *
  * @param planHandle handle from compileDynamicShapePlan()
  * @return count of host-only ops, or 0 if no audit data
  */
 int getPlanNumHostOnlyOps(Pointer planHandle);

 /**
  * Get the names of host-only ops from the last CUDA graph capture audit,
  * as a pipe-delimited string (e.g. "shape_of|reduce_sum").
  *
  * @param planHandle handle from compileDynamicShapePlan()
  * @return pipe-delimited op names, or empty string if none
  */
 String getPlanHostOnlyOpNames(Pointer planHandle);

 /**
  * Print the full CUDA graph contents and capture audit to stderr.
  * Shows per-node details (kernel names, memcpy sizes) and per-op
  * CUDA node contribution. Flags host-only ops with warnings.
  *
  * @param planHandle handle from compileDynamicShapePlan()
  */
 void printPlanCapturedGraphDebug(Pointer planHandle);

  /**
   * Get detailed capture statistics as a formatted string.
   * Returns: "captured=N|oomRetrying=N|permFailed=N|nonCapt=N|tooSmall=N|addrUnstable=N"
   *
   * @param planHandle  Handle from compileDynamicShapePlan()
   * @return Thread-local static buffer with stats string
   */
  String getPlanCaptureStats(Pointer planHandle);

  // =============================================================================
  // Per-Segment Replay State
  // =============================================================================

  int getPlanSegmentReplayState(Pointer planHandle, int segmentIdx);
  int getPlanSegmentReplayCount(Pointer planHandle, int segmentIdx);
  String getPlanSegmentBackendName(Pointer planHandle, int segmentIdx);
  String getPlanSegmentStatisticsJson(Pointer planHandle, int segmentIdx);
  int getPlanSegmentExecutionCount(Pointer planHandle, int segmentIdx);
  /**
   * Get the current execution phase for a segment.
   * Returns the ExecutionPhase ordinal: 0=WARMUP, 1=COMPILING, 2=COMPILED, 3=REPLAYING, 4=SLOT_BY_SLOT.
   * Returns -1 if the plan handle or segment index is invalid.
   */
  int getPlanSegmentExecutionPhase(Pointer planHandle, int segmentIdx);

  /**
   * Get the plan-level phase.
   * Returns PlanPhase as int: 0=SLOT_BY_SLOT, 1=SHAPES_FROZEN, 2=REPLAYING
   */
  int getPlanPhase(Pointer planHandle);

  /**
   * Get one immutable point-in-time snapshot of the native plan lifecycle.
   * Returns a compact key/value payload consumed by DspLifecycleSnapshot.
   */
  String getPlanLifecycleSnapshot(Pointer planHandle);

  /**
   * Get the replay schedule signature hash for a segment.
   * Returns the FNV-1a hash encoding of the ordered replay unit list.
   * Zero if the segment has no replay.
   */
  long getPlanReplaySignatureHash(Pointer planHandle, int segIdx);

  /**
   * Get the number of replay units for a segment after consolidation.
   * Returns the count of ordered replay units. Zero if no replay.
   */
  int getPlanReplayUnitCount(Pointer planHandle, int segIdx);

  /**
   * Get the number of GAP units in the segment's composite replay schedule.
   * Returns 0 if the segment has no composite schedule.
   */
  int getPlanSegmentGapUnitCount(Pointer planHandle, int segIdx);

  /**
   * Get the number of TRITON_ISLAND units in the segment's composite replay schedule.
   * Returns 0 if the segment has no composite schedule.
   */
  int getPlanSegmentIslandUnitCount(Pointer planHandle, int segIdx);

  /**
   * Get total gap slot count (sum of all gap unit ranges) in the segment.
   * Returns 0 if no gaps.
   */
  int getPlanSegmentGapSlotCount(Pointer planHandle, int segIdx);

  /**
   * Check if a specific island's composite replay handle is ready.
   * @param islandIdx  Island index (0-based)
   * @return 1=ready, 0=not ready or null, -1=invalid index
   */
  int getPlanSegmentIslandHandleReady(Pointer planHandle, int segIdx, int islandIdx);

  /**
   * Get the replay mode for this segment.
   * Returns: 0=NONE, 1=MONOLITHIC, 2=COMPOSITE, 3=SLOT_BY_SLOT,
   * 4=FROZEN_CONSTANT (no dispatch), 5=DIRECT_COMPILED (ready backend artifact).
   * These codes are independent of segment execution-phase codes.
   */
  int getPlanSegmentReplayMode(Pointer planHandle, int segIdx);

  /**
   * Check if the monolithic replay handle is ready.
   * Returns 1=ready, 0=not ready, -1=invalid.
   */
  int getPlanSegmentMonolithicHandleReady(Pointer planHandle, int segIdx);

  /**
   * Get the execution count for a specific segment.
   * Returns -1 on error.
   */
  int getSegmentExecutionCount(Pointer planHandle, int segIdx);

  /**
   * Get the number of segments in the plan.
   * Returns -1 on error.
   */
  int getPlanSegmentCount(Pointer planHandle);

  /**
   * Check whether the plan's compilation has been sealed (first phaseCompile()
   * finished). Returns 1 if sealed, 0 if not, -1 if the handle is invalid.
   */
  int isPlanCompilationSealed(Pointer planHandle);

  /**
   * Count of compileSegment() calls that occurred AFTER the plan was sealed.
   * Any value &gt; 0 indicates a mid-execution recompile — a correctness red
   * flag because it breaks freeze/capture invariants.
   * Returns -1 if the handle is invalid.
   */
  long getPlanMidExecutionCompileCount(Pointer planHandle);

  /**
   * Reset the mid-execution compile counter to zero. Used by tests that want
   * to bracket a section and assert zero recompiles happened inside it.
   */
  void resetPlanMidExecutionCompileCount(Pointer planHandle);

  // ═══���═══════════════════════════════════════════════════════════════════════
  // FrozenPlan API — new unified execution entry point (Step 6 hierarchy)
  // ════════════════════════════���══════════════════════════════════════════════

  /**
   * Execute a FrozenPlan. This is the single entry point for DSP execution
   * in the new hierarchy. Internally handles warmup, compilation, capture,
   * and replay phases automatically.
   *
   * @param planHandle handle from dispatchNativePlan() (internally a FrozenPlan*)
   * @param opContext OpaqueContext with inputs/outputs set
   * @param stream backend execution stream pointer, or null for the backend default
   * @return 0 on success, non-zero on failure
   */
  int executeFrozenPlan(Pointer planHandle,
                                OpaqueContext opContext,
                                Pointer stream);

  /**
   * Check whether a FrozenPlan is sealed (all segments completed build phase
   * and are in steady-state replay).
   *
   * @param planHandle plan handle
   * @return 1 if sealed, 0 if still building, -1 if invalid handle
   */
  int isFrozenPlanSealed(Pointer planHandle);

  /**
   * Get the build pass count for a FrozenPlan.
   * 0 = needs warmup, 1 = needs compile/capture, 2+ = sealed (replay only).
   *
   * @param planHandle plan handle
   * @return build pass count, or -1 if invalid handle
   */
  int getFrozenPlanBuildPassCount(Pointer planHandle);

  /**
   * Get the segment executor phase for a specific segment in a FrozenPlan.
   * Returns: 0=BUILDING, 1=SEALED, 2=FAILED, -1=invalid.
   *
   * @param planHandle plan handle
   * @param segIdx segment index
   * @return phase code
   */
  int getSegmentExecutorPhase(Pointer planHandle, int segIdx);

  // ════��══════════════════════════���═══════════════════════════════════════════

  /**
   * Check if all buffer pointers are stable (same addresses across executions).
   * Returns 1 if stable, 0 if not, -1 if invalid handle.
   */
  int getPlanPointersStable(Pointer planHandle);

  /**
   * Get the number of executions since shapes were frozen.
   * Returns -1 if shapes are not frozen.
   */
  int getPlanFrozenExecutionCount(Pointer planHandle);

  /**
   * Get the slot state for a specific slot.
   * Returns SlotState as int: 0=UNINITIALIZED, 1=WARMUP, 2=SHAPE_CACHED,
   *   3=COMPILED, 4=FROZEN, 5=FROZEN_CONSTANT. Returns -1 if invalid.
   */
  int getPlanSlotState(Pointer planHandle, int slotIdx);

  /** Get the op name for a specific slot. */
  String getPlanSlotOpName(Pointer planHandle, int slotIdx);

  /**
   * Get per-slot flags as a bitmask. See NativeOps.h for bit definitions.
   * bit 0: viewCapable, 1: dataDependent, 2: shapeDependsOnValues,
   * 3: identity, 4: inPlaceFused, 5: fusedChainHead, 6: fusedChainTail,
   * 7: needsZeroedOutput, 8: needsIntLongSync, 9: shapeStatic, 10: frozenConstant
   */
  int getPlanSlotFlags(Pointer planHandle, int slotIdx);

  /**
   * CUDA device the slot is placed on, as the native plan holds it now (native placement can
   * rewrite what Java assigned). -1 = the executing thread's device, -2 = invalid slot.
   */
  int getPlanSlotTargetDevice(Pointer planHandle, int slotIdx);

  /**
   * CUDA device the segment binds before it runs: its first slot's placement.
   * -1 = the executing thread's device, -2 = invalid segment.
   */
  int getPlanSegmentTargetDevice(Pointer planHandle, int segmentIdx);

  /**
   * Get the monotonic write-generation counter for a slot.
   * Incremented on kernel dispatch, prezero, nullify, fused chain emit, view install.
   * Returns -1 if invalid.
   */
  int getPlanSlotGeneration(Pointer planHandle, int slotIdx);

  boolean isPlanSegmentCapturable(Pointer planHandle, int segmentIdx);
  boolean isPlanSegmentCaptureFailed(Pointer planHandle, int segmentIdx);

  // =============================================================================
  // Per-execution stats from last PlanExecutionContext
  // =============================================================================

  /** Segment stats from last execute(). Returns -1 if no context available. */
  int getLastExecSegmentsWarmup(Pointer planHandle);
  int getLastExecSegmentsCaptured(Pointer planHandle);
  int getLastExecSegmentsReplayed(Pointer planHandle);
  int getLastExecSegmentsSlotBySlot(Pointer planHandle);
  int getLastExecSegmentsFailed(Pointer planHandle);
  int getLastExecSegmentsTotal(Pointer planHandle);

  /** Sync level from last execute(): 0=NONE, 1=EVENT, 2=STREAM, 3=FULL_DEVICE, -1=unavailable. */
  int getLastExecSyncLevel(Pointer planHandle);

  /** Stream sync count from last execute(). */
  int getLastExecStreamSyncCount(Pointer planHandle);

  /** Consecutive executions where no variable ext input changed. */
  int getLastExecConsecutiveUnchangedCount(Pointer planHandle);

  // =============================================================================
  // DspHandle API — Direct Plan Replay and Slot Inspection
  // =============================================================================

  /** Mark external input extIdx as variable (D2D staging buffer allocated). */
  void markPlanExternalInputVariable(Pointer planHandle, int extIdx);

  /** Mark external input extIdx as placeholder (variable + H2D sync forced). */
  void markPlanExternalInputPlaceholder(Pointer planHandle, int extIdx);

  /**
   * Enter the native steady-state execution API with ordinary context input/output mapping.
   * The native plan controls lifecycle admission, including build phases on early calls.
   * Returns 0 on success, non-zero on native failure. Unsupported backends must throw,
   * not silently substitute executeDynamicShapePlan. Output arrays remain plan-owned.
   */
  int executeSteadyStatePlan(Pointer planHandle, OpaqueContext opContext, Pointer stream);

  /**
   * Get the OpaqueNDArray at the given output slot index.
   * Non-owning view — valid until next execute(). Returns null if out of range or empty,
   * and for a slot holding a caller's input array (an identity of an external input) or a
   * plan view over one, whose array or storage the caller may have deleted since the execute.
   */
  OpaqueNDArray getPlanSlotOutputArray(Pointer planHandle, int slotIdx);

  /**
   * What {@link #getPlanSlotOutputArray} returns for a slot, and why: 0 = empty, 1 = readable,
   * 2 = holds a value that is withheld (a caller's input array or a plan view over one),
   * -1 = invalid handle or slot.
   */
  int getPlanSlotOutputDisposition(Pointer planHandle, int slotIdx);

  /**
   * Bytes of the arrays the plan itself allocated; workspaces and compiled
   * artifacts are not included. Counts owners only, so it is safe between calls,
   * when a slot may still reference a caller's input that the caller has freed.
   */
  long getPlanOwnedArrayBytes(Pointer planHandle);

  /**
   * Get total number of output slots (all intermediate + final).
   * Returns -1 if handle is invalid.
   */
  int getTotalPlanOutputSlots(Pointer planHandle);

  /**
   * Device bytes a compiled plan retains: owned intermediates, staging, compiled artifacts
   * and workspaces, each buffer counted once, callers' inputs excluded. Reads no slot
   * array, so it is safe after callers deleted their inputs. Returns 0 if unsupported.
   */
  long getPlanEstimatedOwnedBytes(Pointer planHandle);

  // =============================================================================
  // Per-Segment Pointer Tracking
  // =============================================================================

  String getPlanSegmentTrackedPointers(Pointer planHandle, int segmentIdx);
  int getPlanSegmentNumCaptureBuffers(Pointer planHandle, int segmentIdx);
  String getPlanSegmentCaptureBuffersJson(Pointer planHandle, int segmentIdx);
  int getPlanSegmentNumHostPointers(Pointer planHandle, int segmentIdx);

  // =============================================================================
  // Replay Cache Management
  // =============================================================================

  boolean isReplayCacheEnabled();
  int getReplayCacheHits();
  int getReplayCacheMisses();
  void clearReplayCache();
  String getReplayCacheDir();
  String getReplayCacheDeviceStatsJson();
  int getReplayCacheDeviceEntryCount(int deviceType, int deviceIndex);
  void clearReplayCacheForDevice(int deviceType, int deviceIndex);
  boolean migrateReplayCache(int fromType, int fromIdx, int toType, int toIdx);
  int pruneStaleReplayCacheDevices();
  int loadReplayCacheForDevice(Pointer planHandle, int deviceType, int deviceIndex);
  String getReplayCachedDevicesJson();

  // =============================================================================
  // Backend Plan Management
  // =============================================================================

  String getPlanAvailableBackends(Pointer planHandle);
  String getPlanSegmentCompiledBackend(Pointer planHandle, int segIdx);
  String getPlanSegmentCompilationAudit(Pointer planHandle, int segIdx);
  void invalidatePlanSegmentCache(Pointer planHandle, int segIdx);
  void invalidatePlanBackendCaches(Pointer planHandle, String backendName);
  String getPlanBackendCacheStats(Pointer planHandle);
  void setPlanSegmentBackendOverride(Pointer planHandle, int segIdx, String backendName);
  void setPlanBackendPriority(Pointer planHandle, String priorityList);

  /**
   * Get a JSON summary of all segments in the plan, including slot ranges,
   * execution counts, compilation status, and op counts.
   * Useful for testing and debugging segment structure after freeze transitions.
   * @param planHandle handle from compileDynamicShapePlan()
   * @return JSON array of segment info objects
   */
  String getPlanSegmentsSummaryJson(Pointer planHandle);

  /**
   * Set DSP freeze merge segments flag at runtime.
   * When true, setShapesFrozen(true) merges all segments into one mega-segment.
   * When false (default), existing segment boundaries are preserved.
   * @param enable true to enable segment merging on freeze
   */
  void setDspFreezeMergeSegments(boolean enable);

  /**
   * Set DSP freeze recompile flag at runtime.
   * When true, Triton recompilation is forced after freeze warmup.
   * When false (default), existing compilations are reused.
   * @param enable true to force recompilation
   */
  void setDspFreezeRecompile(boolean enable);

  /**
   * Get current DSP freeze merge segments setting.
   */
  boolean getDspFreezeMergeSegments();

  /**
   * Get current DSP freeze recompile setting.
   */
  boolean getDspFreezeRecompile();

  /**
   * Set the autoregressive_decode speculative multi-row commit flag (default true).
   * Process-wide; applies to the next autoregressive_decode call. Initial value comes from the
   * {@code SD_MTP_MULTI_ROW_COMMIT} environment variable ({@code 0} / {@code false} / {@code OFF}
   * is the explicit single-row commit switch; unset keeps the ON default).
   */
  void setMtpMultiRowCommit(boolean enable);

  /**
   * Get the current autoregressive_decode MTP multi-row commit flag.
   */
  boolean getMtpMultiRowCommit();

  /**
   * Export the CUDA graph visualization to Chrome trace format.
   * The output JSON file can be loaded in chrome://tracing for detailed timeline analysis.
   * Similar to PyTorch's torch.cuda.CUDAGraph.debug_dump() functionality.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   * @param outputPath Output file path (should end with .json)
   * @return true on success
   */
  boolean exportPlanCudaGraphChromeTrace(Pointer planHandle, String outputPath);

  /**
   * Export the CUDA graph visualization to HTML format.
   * Creates a standalone HTML file with interactive visualization.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   * @param outputPath Output HTML file path
   * @return true on success
   */
  boolean exportPlanCudaGraphHtml(Pointer planHandle, String outputPath);

  /**
   * Dump all CUDA graph debug files (DOT, JSON, HTML, nodes JSON).
   * Creates: {outputPath}.dot, {outputPath}.json, {outputPath}.html, {outputPath}_nodes.json
   * PyTorch-style debug dump similar to torch.cuda.CUDAGraph.debug_dump().
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   * @param outputPath Base path for output files (without extension)
   * @return true on success
   */
  boolean debugDumpPlanCudaGraph(Pointer planHandle, String outputPath);

  /**
   * Get the CUDA graph execution timeline as a JSON string in Chrome trace format.
   * For programmatic access to the timeline data.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   * @return JSON string, or empty string if no graph data
   */
  String getPlanCudaGraphChromeTraceJson(Pointer planHandle);

  /**
   * Clear the CUDA graph execution timeline history.
   * Useful to reset timing data between profiling sessions.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   */
  void clearPlanCudaGraphTimeline(Pointer planHandle);

  // ==========================================================================
  // NCCL Collective Communication Operations
  // ==========================================================================

  /**
   * Initialize an NCCL communicator for a group of GPUs (single-process).
   *
   * @param numRanks  number of ranks (GPUs) in the communicator
   * @param rankId    this process's rank (0-indexed)
   * @param deviceId  CUDA device ID for this rank
   * @return opaque handle to the NCCL communicator, or null on failure
   */
  Pointer ncclCommInit(int numRanks, int rankId, int deviceId);

  /**
   * Initialize an NCCL communicator from a unique ID (multi-process).
   *
   * @param numRanks  number of ranks
   * @param rankId    this process's rank
   * @param uniqueId  pointer to ncclUniqueId (128 bytes)
   * @return opaque handle to the NCCL communicator
   */
  Pointer ncclCommInitWithId(int numRanks, int rankId, Pointer uniqueId);

  /**
   * Generate a unique NCCL ID for multi-process initialization.
   *
   * @return pointer to a newly allocated ncclUniqueId
   */
  Pointer ncclGetUniqueId();

  /**
   * Destroy an NCCL communicator and release resources.
   *
   * @param commHandle handle from ncclCommInit
   */
  void ncclCommDestroy(Pointer commHandle);

  /**
   * AllReduce: sum all tensors across ranks, result available on all ranks.
   *
   * @param commHandle   NCCL communicator handle
   * @param sendBuf      send buffer pointer (device memory)
   * @param recvBuf      receive buffer pointer (can be same as sendBuf for in-place)
   * @param numElements  number of elements
   * @param dataType     collective datatype code (ncclDataType_t): 1=HALF, 2=INT8, 3=INT32, 5=FLOAT,
   *                     6=UINT8, 7=DOUBLE, 9=INT64, 16=BFLOAT16 (the same codes on every backend)
   * @param reduceOp     0=SUM, 1=PROD, 2=MAX, 3=MIN, 4=AVG
   * @param stream       CUDA stream pointer (null for default)
   * @return 0 on success, non-zero on failure
   */
  int ncclDoAllReduce(Pointer commHandle,
                               Pointer sendBuf, Pointer recvBuf,
                               long numElements, int dataType,
                               int reduceOp, Pointer stream);

  /**
   * AllGather: gather data from all ranks, result available on all ranks.
   *
   * @param commHandle   NCCL communicator handle
   * @param sendBuf      send buffer (this rank's data)
   * @param recvBuf      receive buffer (numRanks * sendCount elements)
   * @param sendCount    number of elements per rank
   * @param dataType     collective datatype code, as for {@link #ncclDoAllReduce}
   * @param stream       CUDA stream pointer
   * @return 0 on success, non-zero on failure
   */
  int ncclDoAllGather(Pointer commHandle,
                               Pointer sendBuf, Pointer recvBuf,
                               long sendCount, int dataType,
                               Pointer stream);

  /**
   * ReduceScatter: reduce then scatter result across ranks.
   *
   * @param commHandle   NCCL communicator handle
   * @param sendBuf      send buffer
   * @param recvBuf      receive buffer (this rank's shard)
   * @param recvCount    number of elements per rank after scatter
   * @param dataType     collective datatype code, as for {@link #ncclDoAllReduce}
   * @param reduceOp     reduction operation
   * @param stream       CUDA stream pointer
   * @return 0 on success, non-zero on failure
   */
  int ncclDoReduceScatter(Pointer commHandle,
                                   Pointer sendBuf, Pointer recvBuf,
                                   long recvCount, int dataType,
                                   int reduceOp, Pointer stream);

  /**
   * Send data to a specific peer rank.
   *
   * @param commHandle   NCCL communicator handle
   * @param sendBuf      send buffer
   * @param numElements  number of elements
   * @param dataType     collective datatype code, as for {@link #ncclDoAllReduce}
   * @param peerRank     destination rank
   * @param stream       CUDA stream pointer
   * @return 0 on success, non-zero on failure
   */
  int ncclDoSend(Pointer commHandle,
                          Pointer sendBuf, long numElements,
                          int dataType, int peerRank, Pointer stream);

  /**
   * Receive data from a specific peer rank.
   *
   * @param commHandle   NCCL communicator handle
   * @param recvBuf      receive buffer
   * @param numElements  number of elements
   * @param dataType     collective datatype code, as for {@link #ncclDoAllReduce}
   * @param peerRank     source rank
   * @param stream       CUDA stream pointer
   * @return 0 on success, non-zero on failure
   */
  int ncclDoRecv(Pointer commHandle,
                          Pointer recvBuf, long numElements,
                          int dataType, int peerRank, Pointer stream);

  /**
   * Begin a group of NCCL operations (for fusing multiple collectives).
   * @return 0 on success
   */
  int ncclGroupStart();

  /**
   * End a group of NCCL operations.
   * @return 0 on success
   */
  int ncclGroupEnd();

  // ─── DSP Diagnostics ─────────────────────────────────────────────────────

  /**
   * Set the enabled diagnostic categories (replaces current mask).
   * @param mask bitfield of DspDiagCategory values
   */
  void dspDiagSetCategories(int mask);

  /**
   * Enable additional diagnostic categories (OR with current mask).
   * @param mask bitfield of DspDiagCategory values to enable
   */
  void dspDiagEnableCategories(int mask);

  /**
   * Disable specific diagnostic categories (AND NOT with current mask).
   * @param mask bitfield of DspDiagCategory values to disable
   */
  void dspDiagDisableCategories(int mask);

  /**
   * Get the currently enabled diagnostic category mask.
   * @return bitfield of enabled DspDiagCategory values
   */
  int dspDiagGetEnabledMask();

  /**
   * Set the diagnostic detail level.
   * @param level 0=SUMMARY, 1=DETAILED, 2=FULL
   */
  void dspDiagSetLevel(int level);

  /**
   * Get the active diagnostic detail level.
   * @return 0=SUMMARY, 1=DETAILED, 2=FULL
   */
  int dspDiagGetLevel();

  /**
   * Set the file path for JSON diagnostic output.
   * @param path absolute file path, or null to disable
   */
  void dspDiagSetJsonPath(String path);

  /**
   * Record a diagnostic event from Java code into the C++ ring buffer.
   * @param category DspDiagCategory bitfield value
   * @param slotId slot index or -1
   * @param segmentId segment index or -1
   * @param opName op name or null
   * @param timingUs timing in microseconds or 0
   * @param message event message
   */
  void dspDiagRecordJavaEvent(int category, int slotId, int segmentId,
                                       String opName, long timingUs, String message);

  /**
   * Get the structured text plan report from the C++ diagnostics singleton.
   * @return formatted diagnostic report, or empty string if no data
   */
  String dspDiagGetPlanReport();

  /**
   * Get the JSON plan report from the C++ diagnostics singleton.
   * @return JSON string, or empty string if no data
   */
  String dspDiagGetJsonReport();

  /** Persist the current diagnostic ring to its configured JSON path. */
  void dspDiagFlushJson();

  /**
   * Cross-check the native op table (ADR-0116, ADR-0141): every row's contract, every
   * canonical row against its op-local descriptor, and every fused binding.
   * @return issue count, or -1 if spec registration or the check failed
   */
  int kernelSpecCatalogIssueCount();

  /**
   * @return the formatted KernelSpec catalog cross-check report
   */
  String kernelSpecCatalogReport();

  /** Same catalog report, also writing the native-identity coverage matrix as JSON. */
  String kernelSpecCatalogReport(String exportPath);

  /**
   * The registration half of {@link #kernelSpecCatalogIssueCount()}: everything decided by what
   * is registered (row contracts, op descriptors, fused bindings, primitive policies, RowGraph
   * data and dispatch, delegation registration defects, lane traits). It runs no lane emission
   * and no (lane, row, dtype) sweep, so it is the check to run before a test batch.
   * @return issue count, or -1 if spec registration or the check failed
   */
  int kernelSpecCatalogRegistrationIssueCount();

  /**
   * @return the formatted report of {@link #kernelSpecCatalogRegistrationIssueCount()}'s issues
   */
  String kernelSpecCatalogRegistrationReport();

  /**
   * The device-type legalization section of {@link #kernelSpecCatalogReport()} alone: the
   * {@code DEVICE_TYPE_LEGALIZATION} policy rows and totals, the
   * {@code DEVICE_TYPE_LEGALIZATION_SELF_CHECK} verdict and its timing row, the
   * {@code DEVICE_PROFILE_OVERRIDE} line and the {@code DEVICE_PARITY_CORPUS} lines, the same text the
   * full report carries. It runs no coverage sweep and no reference lane. A failure is one
   * {@code DEVICE_TYPE_LEGALIZATION_ERROR} line.
   * @return the formatted section
   */
  String kernelSpecDeviceTypeLegalizationReport();

  /**
   * ADR-0202: one section of {@link #kernelSpecCatalogReport()} alone, byte-identical to that section's text in the
   * full report and rendered by the same section table, after the same preconditions. {@code section} is one of
   * {@code consistency}, {@code coverage}, {@code reference}, {@code library_semantics}, {@code checkable_expr},
   * {@code delegation_projection}, {@code selector_overlap}, {@code dtype_sweep_gap}, {@code delegation_vocab},
   * {@code route_verdict_fallback}, {@code device_type_legalization}. {@code delegation_vocab} and
   * {@code route_verdict_fallback} read process-accumulated state and run every preceding section first. An unknown
   * section is one {@code KERNELSPEC_CATALOG_SECTION_ERROR <section> <what>} line.
   * @param section the section name
   * @return the section's text
   */
  String kernelSpecCatalogSectionReport(String section);

  /**
   * The operand-dtype census (libnd4j graph/kernelspec/OperandTypeSample.h): for every row, input
   * position and dtype native admits there that the catalog's dtype sweep never binds there, what
   * each registered lane does with that call. One {@code OPERAND_DTYPE_DECLINE <engine> <row>
   * base=<dtype> input<i>=<dtype> <cause> <reason>} line per call native accepts that a lane
   * declines for a reason its base cell does not already state, and one
   * {@code OPERAND_DTYPE_CENSUS_TOTAL} line accounting for every lane cell. Each lane cell is a
   * dry-run emission; computed once per coverage fingerprint.
   * @return the formatted census
   */
  String kernelSpecOperandDtypeCensusReport();

  /**
   * The catalog inventory alone: the lines {@link #kernelSpecCatalogReport()} renders after its
   * issue list ({@code CONTRACT_ROW} and the other registry index lines, {@code ENGINE_FMA_POLICY},
   * {@code CONTRACT_ROW_ULP}, {@code COVERAGE_DELEGATION_*}, the exprOp and promote tables),
   * followed by the coverage report's lane-table lines ({@code COVERAGE_TABLE_LANES}, {@code
   * COVERAGE_LANE_PROFILES}, {@code COVERAGE_LANE_NATIVE_REGIONS}, {@code COVERAGE_LANE_KIND},
   * {@code COVERAGE_TENSOR_OP}), which name the registered lanes and what their tables declare. It
   * runs no cross-check and no lane sweep and is rendered on each call, so reading one row's
   * declared facts, or which lanes exist, does not re-run the catalog check. A failure is one
   * {@code CATALOG_INVENTORY_ERROR} line.
   * @return the formatted inventory
   */
  String kernelSpecCatalogInventoryReport();

  /**
   * The row sweep for the named rows only: {@link #kernelSpecCatalogInventoryReport()}'s inventory,
   * the {@code COVERAGE <engine> <row> <dtype> <verdict> ...} lines of those rows on every
   * registered lane, and the {@code COVERAGE_BUILD*} section. Beside them (ADR-0202), byte-identical to
   * the full report's lines for those rows: {@code COVERAGE_EXPECTED} / {@code COVERAGE_BASE_NOT_A_CELL},
   * each cell's {@code COVERAGE_PROFILE} and {@code COVERAGE_CELL_MAPPING}, and the {@code COVERAGE_NATIVE}
   * and {@code COVERAGE_NATIVE_LANE} lines of every native identity whose row is named. Rows that are not named are never put
   * through a lane. It carries no catalog issue list and none of the full report's other sections.
   * An empty list, an unregistered name or an alias yields one {@code ROW_SWEEP_ERROR} line.
   * @param rows comma-separated registered row names
   * @return the formatted row sweep
   */
  String kernelSpecRowSweepReport(String rows);

  /**
   * The eager-delegation census of every row alone: the {@code COVERAGE_DELEGATION_EAGER}, {@code
   * COVERAGE_DELEGATION_EAGER_ROUTES}, {@code COVERAGE_DELEGATION_EAGER_DTYPE}, {@code
   * COVERAGE_DELEGATION_EAGER_DTYPE_DECLINE}, {@code COVERAGE_DELEGATION_SAMPLE_UNRESOLVED_UNSERVED} and
   * {@code COVERAGE_DELEGATION_DECLINE} lines {@link #kernelSpecCatalogReport()} renders, with no lane
   * cell swept and no catalog check. A failure is one {@code DELEGATION_CENSUS_ERROR} line.
   * @return the formatted delegation census
   */
  String kernelSpecDelegationCensusReport();

  /**
   * The reference-lane cells of the named rows only: the {@code REFERENCE_CELL},
   * {@code REFERENCE_CELL_DETAIL}, {@code REFERENCE_GRAPH} and {@code REFERENCE_TOTALS} lines
   * {@link #kernelSpecCatalogReport()} carries for every row, for these rows alone. Rows that are not
   * named are never sampled or run. Each cell executes the row's native op, so this is its own entry and
   * no section of {@link #kernelSpecRowSweepReport(String)}. An empty list, an unregistered name or an
   * alias yields one {@code REFERENCE_ERROR} line.
   * @param rows comma-separated registered row names
   * @return the reference-lane cells of those rows
   */
  String kernelSpecReferenceLaneRowsReport(String rows);

  /**
   * The vendor-helper value sweep (libnd4j graph/reference/DelegationValueSweep.h): every platform
   * helper registered for the named rows, on every helper engine compiled into the backend, run
   * against the row's own native kernel on the same inputs and compared element by element. The
   * cases are the registrations themselves: each helper at every dtype native admits, every
   * reference sample shape, the optional bias, three value classes (ordinary values, the ends of
   * the storage type, non-finite values), and one input at a time retyped. One
   * {@code DELEGATION_VALUE <engine> <row> <dtype> <variant> <values> <verdict> <detail>} line per
   * cell that is a rounding difference or a defect, one {@code DELEGATION_VALUE_ROW} line per
   * registered (engine, row), {@code DELEGATION_VALUE_TOTALS} lines, and one
   * {@code DELEGATION_VALUE_SWEEP helpers=<n> cells=<n> ran=<n> retyped=<n> millis=<n>} line.
   *
   * <p>Unlike the catalog and registration reports this executes vendor primitives, and it replaces
   * the process's disabled-helper-engine set while it runs, so it must not run beside other work in
   * the same process. An unregistered name or a failure yields one {@code DELEGATION_VALUE_ERROR}
   * line.
   * @param rows comma-separated registered row names; empty sweeps every row that has a helper
   * @return the formatted sweep
   */
  String kernelSpecDelegationValueSweepReport(String rows);

  /**
   * The CONTRACT_EPILOGUE/1 producer: xw_plus_b's region with the registered activation row
   * {@code activationRow}'s own body applied to its stored result, run as an unregistered row through
   * {@code device}'s derived xw_plus_b delegation at storage type {@code dtype} over an edge grid, beside
   * native (xw_plus_b, then the activation's op). No registered row produces such a call. One
   * {@code EPILOGUE_PROBE_RUN} line and one {@code EPILOGUE_PROBE_VALUE <index> <x> <native> <vendor>}
   * line per element (float32 bits, hex); or one {@code EPILOGUE_PROBE_NOT_COMPUTED} line when the device
   * registers no such mapping at that storage type; or one {@code EPILOGUE_PROBE_ERROR <stage> <what>} line.
   * Executes a vendor primitive.
   * @param device the vendor's DeviceProfile engine name, e.g. {@code oneDNN}
   * @param activationRow a registered activation row name, e.g. {@code sigmoid} or {@code transform_strict/GELU}
   * @param dtype the storage type's {@code DataType.toInt()}
   * @return the formatted probe
   */
  String kernelSpecDelegationEpilogueProbeReport(String device, String activationRow, int dtype);

  /**
   * ADR-0160: the Level Zero device profile this process would admit with, re-measured on
   * each call. Starts with a stable leading token: "levelzero=absent", "levelzero=compiled
   * device=absent", "levelzero=compiled device=declined" or "levelzero=compiled
   * device=admitted" (followed by the profile's key=value fields).
   *
   * <p>An admitted report then states the DSP replay lane's verdict on this host: {@code
   * replayLane=executable} when the Level Zero device the calling thread addresses is admitted (the
   * lane's capability, the capability matrix's {@code levelZero.recorderAvailable}) or {@code
   * replayLane=unavailable}, and {@code laneAdmitted=<admitted>/<listed>} for the devices the first
   * driver lists. Asking registers every admitted device's measured canonical profile in the
   * DeviceProfile registry, the same call the capability matrix makes, and the verdict is resolved
   * once per device-profile override spec.
   *
   * <p>An admitted report then carries the SPIR-V target receipt a Level Zero replay handle on that
   * device binds when it initializes the device, read back from a real handle. It starts with
   * {@code receipt=bound} (then {@code deviceInit=ok|failed}, {@code receiptDeviceId=<canonical
   * profile id>}, {@code receiptFlavor=KERNEL}, {@code receiptSpirv=v<major>.<minor>} for the
   * bound target, {@code deviceSpirv=v<major>.<minor>} for the version the device itself reports
   * accepting, and {@code receiptGate=open|closed} for whether recordSlotProgram()'s receipt gate
   * admits a slot described on that canonical profile) or with {@code receipt=unbound
   * receiptReason=<named failure>}; a build without MLIR reports {@code receipt=absent}. A closed
   * gate adds {@code receiptReason=levelzero_spirv_target_profile_receipt_unavailable...}.
   *
   * <p>When a listed device was declined by the lane, {@code laneReason=device <ordinal>: <why>}
   * (joined by "; " per declined device) is the report's last field.
   */
  String levelZeroDeviceProfileReport();

  /**
   * Every row of this artifact's graph-backend catalog with whether its backend is available on this host: one
   * {@code GRAPH_BACKEND\t<name>\t<1|0>} line per row, the flag being {@code GraphBackend::isAvailable()}. A
   * compiled-in backend whose runtime or device is absent reports 0. A failure is one
   * {@code GRAPH_BACKEND_REPORT_ERROR} line.
   * @return the formatted report
   */
  String graphBackendAvailabilityReport();

  /**
   * ADR-0141 Phase 2: one issue per engine in registeredLaneTables() that declares no
   * probeEmission (a static, registration-time fact, independent of which admitSlot calls ran
   * earlier in this process). checkableLaneTables() (ACL/NNAPI's SDK-free metadata projections)
   * is excluded entirely: a checkable-only lane's emission is never instantiated on any host, so
   * asking it to implement a dry-run of that emission is a category error, not a coverage gap. As
   * of this writing every registered lane implements probeEmission except ACL on an
   * ARM-Compute-enabled build (KernelSpecConsistency.cpp's crossCheckProbeCoverage), so this count
   * is also folded directly into kernelSpecCatalogIssueCount()'s own blocking count (the
   * platform-tests preflight for every batch); this accessor remains for the standalone,
   * same-data everyRegisteredLaneProbesEmission test.
   * @return issue count, or -1 if the check itself failed
   */
  int kernelSpecProbeCoverageIssueCount();

  /**
   * @return the formatted probe-coverage report
   */
  String kernelSpecProbeCoverageReport();

  /**
   * The plan-level self-check of the KernelSpec programs (libnd4j graph/kernelspec/ProgramPrimitives.h
   * formatProgramPlanSelfCheckReport), computed on each call. Lines:
   * {@code PROGRAM_DISTINCT identical=<0|1> computeCastConst=<0|1> positionCarrierConst=<0|1>
   * bothPolicies=<0|1>} (two programs that differ only in a node's computeCastConst or positionCarrierConst
   * are different programs), {@code PERMUTATION_SLICES rows=<n> power=<p> extent=<rounds|unbounded>
   * source=<provider or stage> slices=<n> longest=<rounds> fits=<0|1> permutation=<0|1> composed=<0|1>}
   * (the random_shuffle program of more rows than a trace extent holds, cut for the extent MLX's provider
   * declares, for the unbounded extent and for the streamed stage; every slice fits its extent and the
   * composed slices equal the one-stage permutation element by element) and one {@code PROGRAM_DISTINCT_ISSUES
   * count=<n>} / {@code PERMUTATION_SLICES_ISSUES count=<n>} line per group, 0 when the check holds.
   * @return the formatted self-check
   */
  String kernelSpecProgramPlanSelfCheckReport();

  /**
   * The island-precision self-check of the OpenVINO backend (libnd4j graph/cpu/OpenVinoGraphBackend.h
   * islandPrecisionSelfCheckReport), computed on each call. An island is compiled under one inference precision
   * decided over all of its dispatches; the check builds islands from the dispatches the OpenVINO lane admits for
   * the catalog's rows and judges the precision the island build picks for each. Lines:
   * {@code ISLAND_PRECISION_SELF_CHECK openvino=compiled nativeBf16=<0|1> devices=<n> bf16Dispatches=<n>
   * f32Companion=<row or none>}, one {@code ISLAND_PRECISION <OK|FAIL> shape=<shape> members=<n> devices=<ids>
   * rows=<names or *> compute=<types> precision=<bf16|f32> allowed=<sets> member=<0|1> mostSpecialised=<0|1>}
   * line per island, one {@code ISLAND_PRECISION_SHAPE shape=<shape> cases=<n> failures=<n>} line per island shape
   * and {@code ISLAND_PRECISION_ISSUES count=<n>}, the number of FAIL lines. The shapes are empty (no central
   * dispatch), f32-alone (one FLOAT32-compute dispatch), bf16-alone (each BFLOAT16-compute dispatch by itself),
   * bf16-then-f32 and f32-then-bf16 (each BFLOAT16-compute dispatch ahead of and behind the FLOAT32 one) and
   * bf16-all (every BFLOAT16-compute dispatch together). {@code member} is 1 when the chosen precision is in the
   * set of every dispatch of the island, {@code mostSpecialised} is 1 when it is bf16 whenever every set holds bf16
   * and f32 otherwise, and the line is FAIL unless both are 1. {@code nativeBf16} is whether the host's ISA
   * computes BFLOAT16, the fact that puts bf16 into a BFLOAT16-compute dispatch's set. A build without the OpenVINO
   * backend returns the one line {@code openvino=absent reason=HAVE_OPENVINO not compiled into this build}, and a
   * failure of the check itself one {@code ISLAND_PRECISION_SELF_CHECK_ERROR} line. The backend's refusal-names
   * self-check follows (OpenVinoGraphBackend.h refusalNamesSelfCheckReport): one {@code
   * OPENVINO_REFUSAL_NAMES_SELF_CHECK <OK|FAIL> trigger=<op> refused=<0|1> named=<n> rawDiffers=<0|1>
   * reportedEqual=<0|1> counterFree=<0|1> reported=<text>} line over an invalid v1::Select constructed twice, or one
   * {@code OPENVINO_REFUSAL_NAMES_SELF_CHECK_ERROR} line.
   * @return the formatted self-check
   */
  String openVinoIslandPrecisionSelfCheckReport();

  /**
   * W3 (ADR-0141): the per-lane, per-PRIMITIVE declaration catalog
   * (libnd4j graph/reference/KernelPrimitiveConformance.h). For every lane
   * actually registered in this build (RowDispatch.h registerLaneTables -- a
   * lane whose backend was not compiled into this artifact never appears,
   * which this report treats as that lane's own NOT_RUN), walks every
   * ExprOp/TensorOp/DataType the lane's tables declare and reports whether it
   * is translated/composed/declined. Declaration/legality only, never a
   * correctness claim. Cached after the first call.
   * @return formatted {@code PRIMITIVE_DECL}/{@code PRIMITIVE_DECL_TOTALS} report
   */
  String kernelSpecPrimitiveDeclarationReport();

  /**
   * {@link #kernelSpecPrimitiveDeclarationReport()} under a build budget and a row filter. The native build stops itself
   * once it has run longer than {@code budgetMs} (0 = unbounded), failing with the section, row and cell it was in: a
   * Java timeout cannot interrupt the call. {@code rows} (comma-separated registered row names, empty = every row)
   * narrows the PRIMITIVE_CLOSURE / row-fact rows; a filtered report starts with a {@code REPORT_ROWS_FILTER} line and is
   * never cached, an unfiltered one is the cached report.
   */
  String kernelSpecPrimitiveDeclarationReport(long budgetMs, String rows);

  /**
   * W3 (ADR-0141): the fast, bit-exact per-PRIMITIVE conformance report
   * (libnd4j graph/reference/KernelPrimitiveConformance.h). Runs a small,
   * curated, named set of primitive probes -- one minimal existing KernelSpec
   * row per ExprOp/TensorOp/contraction-policy primitive this suite targets
   * -- each through {@code evaluateOnReferenceLane} (RefWholeLane vs
   * RefStreamedLane, required to bit-agree with each other) and diffed
   * against the row's own native execution. No SameDiff graph, no
   * DynamicShapePlan; runs in milliseconds. Cached after the first call.
   * @return formatted {@code PRIMITIVE_CELL}/{@code PRIMITIVE_CELL_TOTALS} report
   */
  String kernelSpecPrimitiveConformanceReport();

  /** {@link #kernelSpecPrimitiveConformanceReport()} under a build budget (0 = unbounded); the same cached report. */
  String kernelSpecPrimitiveConformanceReport(long budgetMs);

  /**
   * PRIMITIVE_TRANSIENT_PROBE conformance report (libnd4j
   * graph/reference/KernelPrimitiveLaneProbe.h). Unlike
   * {@code kernelSpecPrimitiveConformanceReport} above (a curated, named set
   * of existing catalog rows, reference-lane-only), this builds one
   * isolating, unregistered KernelSpec per (ExprOp, dtype) -- every primitive
   * the lane's own dtypeDomain declares, independent of whether any catalog
   * row happens to reach it -- and runs it through that lane's REAL
   * production execution path, diffed against the reference oracle. Cached
   * after the first call.
   * @param engine lane engine name (see {@code kernelSpecPrimitiveProbeEngines})
   * @param family {@code EXPR} or {@code TENSOR}
   * @param primitive the ExprOp/TensorOp name ({@code exprOpName}/{@code tensorOpName} spelling)
   * @param dtypeLabel one of {@code kernelDTypeBitNames()}'s short codes (e.g. {@code F32})
   * @return one verdict: {@code MATCH}, {@code MISMATCH:...}, {@code DECLINED:...},
   *         {@code NOT_REGISTERED}, {@code THREW:...}, or {@code NOT_RUN:...}
   */
  String kernelSpecPrimitiveLaneProbe(String engine, String family, String primitive, String dtypeLabel);

  /**
   * Every lane engine name {@code kernelSpecPrimitiveLaneProbe} can be asked
   * about in this build (libnd4j RowDispatch.h registeredLaneTables(),
   * newline-joined, in registration order). Cached after the first call.
   * @return newline-joined engine names
   */
  String kernelSpecPrimitiveProbeEngines();

  /**
   * Catalog-dtype-derivation Phase 1 (.kompile/plans/catalog-dtype-derivation.md,
   * libnd4j graph/kernelspec/NativeTypePolicy.h): a divergence report between each
   * registered KernelSpec row's hand-declared dtype mask (and, where mechanically
   * derivable, its reduction accumulator) and what the row's own native source states.
   * One {@code DTYPE_POLICY <row> NATIVE <mask> CATALOG <mask> MISSING <mask> EXTRA <mask>}
   * line per row, then one
   * {@code ACC_POLICY <row> <dtype> NATIVE_ACC <type> CATALOG_ACC <type>} or
   * {@code ACC_POLICY <row> [<dtype>] UNDERIVABLE <reason>} line per (REDUCTION row, dtype)
   * pair the row's own registered signature resolves unambiguously, and a trailing
   * {@code DTYPE_NARROWER_THAN_NATIVE_COUNT <n>} line counting rows whose CATALOG mask omits
   * a dtype NATIVE accepts -- reported here only, NOT folded into
   * {@link #kernelSpecCatalogIssueCount()}'s blocking count in this phase. Cached after the
   * first call.
   * @return the formatted {@code DTYPE_POLICY}/{@code ACC_POLICY} report
   */
  String kernelSpecDtypePolicyReport();

  /**
   * Structured, machine-readable KernelSpec op contract: one JSON document covering every
   * registered row's name/aliases/identity/category and every KernelTypeSignature variant
   * (per-input dtype sets, sameInputTypes, output dtype set, outputRule, compute,
   * independentOutputType, bodyDescribes, predicate/index input positions), plus its
   * scalar/iArg/literal-int parameters -- built from one walk of the native
   * {@code KernelSpecRegistry::all()}, never a second hand-maintained table. Unlike
   * {@link #kernelSpecCatalogReport()} (a diagnostic audit string), this is meant to be parsed
   * programmatically, e.g. by {@code org.nd4j.linalg.api.ops.contract.KernelSpecContract}. Each
   * dtype is reported as both its native ordinal code ({@code DataType.fromInt()}-compatible)
   * and a debug/display name that does not spell every Java {@code DataType} constant (e.g.
   * {@code FLOAT32} reports as {@code "FLOAT"} -- resolve dtypes via the code, not the name).
   * Registers the builtin rows first. Cached after the first call.
   * @return the KernelSpec contract as a JSON document
   */
  String kernelSpecContractReport();

  /**
   * Resolves the output {@code DataType} ordinal (same {@code DataType.fromInt()} convention)
   * that {@code opNameOrAlias}'s own signatures would allocate for a call whose concrete,
   * per-position input dtypes are {@code inputDtypeCodes[0..numInputs)} (same convention).
   * Genuinely differing input dtypes are joined via the ADR-0166
   * {@code DataType.resultType}/{@code DataTypeUtils::resultType} promotion join, never
   * narrowed to {@code inputDtypeCodes[0]}. Exposed for the one case
   * {@link #kernelSpecContractReport()}'s own per-signature {@code outputRule}/{@code output}
   * fields cannot resolve unassisted: an {@code ANY_IN_MASK} signature whose output set both
   * has more than one member and does not contain the (possibly-joined) input dtype (e.g.
   * reduce_mean's float-promotion rule, or a mixed-dtype signature's promoted output). Every
   * other {@code outputRule}/{@code output} shape resolves directly from the JSON without
   * calling this.
   * @return the resolved output dtype's ordinal code, or -1 if opNameOrAlias does not resolve
   *     or numInputs is not positive
   */
  int kernelSpecResolveOutputTypeCode(String opNameOrAlias, int[] inputDtypeCodes, int numInputs);

  /**
   * Structured JSON sibling of {@link #kernelSpecCatalogReport()}'s own
   * {@code "COVERAGE <engine> <row> <dtypeShortName> <verdict> [<cause>] [<detail>]"} lines --
   * one flat {@code {"coverage":[{"engine":"..","row":"..","dtype":{"code":..,"name":".."},
   * "verdict":"..","cause":"..","detail":".."}, ...]}} document, re-rendering the SAME admission
   * predicate that report's COVERAGE section already computed (never a second one). {@code
   * verdict} is one of {@code CENTRAL_TYPED_ADMISSION}/{@code SUPPLY}/{@code DECLINE}/{@code
   * NATIVE_DEFERRED}/{@code DEVICE_BUILD_UNVERIFIED}; {@code cause} is {@code ""} for {@code
   * CENTRAL_TYPED_ADMISSION}; {@code detail} is populated for {@code DECLINE}/{@code
   * NATIVE_DEFERRED}/{@code DEVICE_BUILD_UNVERIFIED} only. Backs {@code
   * org.nd4j.linalg.api.ops.contract.KernelSpecContract#coverage}/{@code #admits}.
   * @return the coverage census as a JSON document
   */
  String kernelSpecCoverageCensusReport();

  /**
   * {@link #kernelSpecCoverageCensusReport()}'s document for the named rows only: the admission
   * of every other row is not run, so asking about one (engine, row, dtype) cell costs that
   * row's cells and not the whole sweep.
   * After {@code "coverage"}, an {@code "alternatives"} array holds the cell of every swept
   * alternative of the named rows -- alternative extent sets (ADR-0194) and each RowGraph of a row
   * that declares several (ADR-0141) -- its {@code "row"} the census row token
   * {@code "<row>@<selector>"}.
   * @param rows comma-separated registered row names (not aliases)
   * @return the document; {@code {"coverage":[],"error":"..."}} when no row is named or a name
   *     is not a registered row
   */
  String kernelSpecRowCoverageCensusReport(String rows);

  /**
   * ADR-0202: {@link #kernelSpecCoverageCensusReport()}'s document for the named registered lanes and rows only
   * (comma-separated; empty names every lane / every row). Lanes and rows not named are never asked; the cells are
   * the same cached cells. A row selection also carries the {@code "alternatives"} array of
   * {@link #kernelSpecRowCoverageCensusReport(String)}.
   * @param engines comma-separated registered lane names, or empty for every lane
   * @param rows comma-separated registered row names (not aliases), or empty for every row
   * @return the document; {@code {"coverage":[],"error":"..."}} when a name is not a registered lane or row
   */
  String kernelSpecLaneCoverageCensusReport(String engines, String rows);

  /**
   * ADR-0202 Decision 6: the key the coverage sweep files its cells under in this process's current state (the
   * registered row count, every registered lane with its coverage profiles, the dispatch-epoch fingerprint), one per
   * line, then an {@code inputs=} line with each dispatch input's value hash. A coverage section or census rendered now
   * answers for exactly this text; equal texts in two processes key identical cells. No cell is asked.
   * @return the fingerprint text; one {@code KERNELSPEC_COVERAGE_FINGERPRINT_ERROR} line on failure
   */
  String kernelSpecCoverageFingerprint();

  /**
   * ADR-0202: {@link #kernelSpecCatalogReport()}'s {@code COVERAGE_LANE_TOTALS}, {@code COVERAGE_RUNTIME_AGREEMENT}
   * and {@code COVERAGE_RUNTIME_DISAGREEMENT} lines of the named registered lanes, byte-identical to the full
   * report's, from only those lanes' identity cells.
   * @param engines comma-separated registered lane names, or empty for every lane
   * @return the lines; one {@code COVERAGE_RUNTIME_AGREEMENT_ERROR} line for an unknown lane or a failure
   */
  String kernelSpecRuntimeAgreementReport(String engines);

  /**
   * ADR-0202: {@link #kernelSpecCatalogReport()}'s {@code COVERAGE_OBSERVED} lines alone, with no sweep.
   * @return the lines; one {@code COVERAGE_OBSERVED_ERROR} line on failure
   */
  String kernelSpecObservedCoverageReport();

  /**
   * ADR-0141: which RowGraph the dispatcher selects for one call of opNameOrAlias's row (native
   * {@code selectedRowGraphOfCall}). Per input: its type code, its rank and dims (dims concatenated
   * in {@code inputShapes}), and its value count ({@code -1} for runtime data, else that many
   * values concatenated in {@code inputValues}); the call's tArgs and iArgs; one type code per
   * output it types ({@code -1} leaves an output at native's type). Backs {@code
   * org.nd4j.linalg.api.ops.contract.KernelSpecContract#selectedRowGraph}.
   * @return {@code "GRAPH <token>"} (the census row token of the selected graph's cell),
   *     {@code "NATIVE <reason>"} (native refuses the call or every graph declines it) or
   *     {@code "-1 <reason>"} (the call cannot be decided)
   */
  String kernelSpecSelectedRowGraph(String opNameOrAlias, int[] inputTypeCodes, long[] inputShapes, int[] inputRanks,
                                    long[] inputValues, int[] inputValueCounts, int numInputs, double[] tArgs,
                                    int numTArgs, long[] iArgs, int numIArgs, int[] outputTypeCodes, int numOutputs);

  /**
   * The census's own cell for one call of opNameOrAlias's row on lane {@code engine} (native {@code
   * laneCoverageOfCall}): the verdict the census would book for that very call, never the row's
   * representative sample's. The call is passed as {@link #kernelSpecSelectedRowGraph}'s flat arrays.
   * Backs {@code org.nd4j.linalg.api.ops.contract.KernelSpecContract#laneCoverageOfCall}.
   * @return {@code "CELL <verdict> <cause|-> <reason>"}, {@code "NATIVE <reason>"} (native refuses
   *     the call) or {@code "-1 <reason>"} (the call cannot be described as itself, or no such lane)
   */
  String kernelSpecLaneCallCoverage(String engine, String opNameOrAlias, int[] inputTypeCodes, long[] inputShapes,
                                    int[] inputRanks, long[] inputValues, int[] inputValueCounts, int numInputs,
                                    double[] tArgs, int numTArgs, long[] iArgs, int numIArgs, int[] outputTypeCodes,
                                    int numOutputs);

  /**
   * ADR-0184 row registry: per row, its form (BODY = a composition over primitives, RECIPE = an
   * op-shaped kind a C++ recipe builds, NONE = no central program), its kinds and the primitives
   * its program asks, one line per lowering lane of this build (and NOT_IN_ARTIFACT for the lanes
   * another build compiles), and one line per vendor helper with the vendor function it resolves.
   * Line grammar: libnd4j graph/reference/KernelSpecRowRegistry.h.
   * @param rows comma-separated registered row names (not aliases); empty selects every row
   * @return the KSREGISTRY text; one {@code KSREGISTRY_ERROR <what>} line on a bad name
   */
  String kernelSpecRowRegistryReport(String rows);

  /**
   * ADR-0184 delegation vendor op list: for every delegation backend of this build, one {@code
   * DELEGATION_BACKEND} ... {@code DELEGATION_BACKEND_END} block. The backends are the registered
   * graph lanes of kind DELEGATION (oneDNN Graph, OpenVINO, ACL, NNAPI) and the eager vendors that
   * registered a mapping table (oneDNN, ACL, cuDNN, MIOpen, Accelerate, ...). A block lists the
   * vendor ops the backend implements ({@code DELEGATION_VENDOR_OP}: the vendor op or API entry,
   * the central token or region it covers, the route and the dtypes), the tokens whose table names
   * no vendor op ({@code DELEGATION_VENDOR_OP_UNNAMED}), what the vendor lacks ({@code
   * DELEGATION_REJECT}), what a native kernel supplies ({@code DELEGATION_SUPPLY}) and what a lane
   * composes ({@code DELEGATION_COMPOSED}). The report reads registration data only; it admits,
   * probes and dispatches nothing. Line grammar: libnd4j graph/kernelspec/DelegationVendorOpList.h.
   * @return the report text, ending with one {@code DELEGATION_OPLIST_END backends=<n>} line; one
   *     {@code DELEGATION_OPLIST_ERROR <what>} line when a registration cannot be read
   */
  String delegationVendorOpListReport();

  /**
   * ADR-0141 Phase 2: evaluates {@code hash}'s KernelSpec row on the backend-free reference
   * lane (libnd4j graph/reference/ReferenceLaneHarness.h) over {@code opContext}'s own bound
   * inputs/iArgs/tArgs/bArgs/dArgs and output NDArrays -- the same context shape
   * {@link #execCustomOp2} executes. On success, writes the reference lane's computed bits
   * directly into {@code opContext}'s already-shaped/dtype'd outputs and returns {@code ""}.
   * Otherwise the outputs are left unwritten and the return is one of: {@code "REJECTED:<reason>"}
   * (the hash does not resolve to a registered op), {@code "NO_PROGRAM"} (a native-only row),
   * {@code "REFERENCE_UNIMPLEMENTED:<kind>"}, {@code "REFERENCE_DECLINES:<reason>"},
   * {@code "CONTRACT_VIOLATION:<what>"}, {@code "LANE_THREW:<what>"}, {@code "MODE_DIVERGENCE"}
   * (the two reference lanes disagree with each other), or {@code "REFERENCE_ERROR:<what>"}.
   * Used by {@code KernelSpecLaneRowParityTest} as its EMIT/CENTRAL_TYPED_ADMISSION oracle in
   * place of the native helper; SUPPLY rows keep the native helper as their oracle.
   */
  String evaluateOpOnReferenceLane(PointerPointer extraPointers, long hash, OpaqueContext opContext);

  /**
   * ADR-0141 leaf envelope: how far the declared tolerances of {@code hash}'s approximate leaves
   * (EXP, SIN, COS, ERF, ERFC) can move output {@code outputIndex} of the row on the reference
   * lane (libnd4j graph/reference/LeafEnvelope.h). The row's own expression graph is replayed on
   * the reference interpreter once per integer lattice displacement of those leaves, over
   * {@code opContext}'s bound inputs, arguments and already-shaped output NDArrays exactly as
   * {@link #evaluateOpOnReferenceLane} binds them. {@code envelope} receives, per element of
   * output {@code outputIndex} in C order, the largest distance any replay reaches from the
   * undisplaced result; {@code length} must equal that output's element count. {@code laneEngine}
   * names the registered lane under test (only the leaves that lane composes are displaced);
   * {@code null} is the delegate reading, where every declared leaf counts.
   *
   * <p>Returns {@code ""} on success: {@code envelope} is written and {@code opContext}'s outputs
   * hold the undisplaced reference result. Otherwise {@code envelope} is left unwritten and the
   * return is {@code "ENVELOPE_DECLINES:<reason>"} (the envelope does not apply to this call: no
   * declared leaf, a row that is not a pointwise map, a leaf feeding a decision, a displacement
   * grid beyond the budget, a reference evaluation that is not repeatable), the reference lane's
   * own verdict for the evaluation ({@code "NO_PROGRAM"}, {@code "REFERENCE_DECLINES:<reason>"},
   * {@code "CONTRACT_VIOLATION:<what>"}, {@code "LANE_THREW:<what>"}, {@code "MODE_DIVERGENCE"}),
   * {@code "REJECTED:<reason>"} (the hash does not resolve to a registered op, or the context is
   * null) or {@code "REFERENCE_ERROR:<what>"}.
   */
  String evaluateOpLeafEnvelopeOnReferenceLane(PointerPointer extraPointers, long hash, OpaqueContext opContext,
                                               String laneEngine, int outputIndex, DoublePointer envelope,
                                               long length);

  /**
   * ADR-0203 section 9 ladder precision envelope of output {@code outputIndex} of {@code hash}'s call (libnd4j
   * graph/reference/ReferenceLaneHarness.h precisionEnvelopeOfEagerCall): per element in C order, {@code centre} and
   * {@code radius} such that the exact real value of the row's program over {@code opContext}'s operands, and
   * native's own reading of it in the call's types, both lie within the radius of the centre. A RowGraph row is
   * walked through its composite error envelope with the EXACT evaluator; a row whose program is a MAP over its
   * expression body is walked per element, each node rounding in the MAP's compute type and the store in the output
   * storage. {@code centreIsNativeWalk} receives 1 when the centre is native's RowGraph walk (the radius bounds a
   * faithful evaluation's distance from that walk) and 0 for the body walk (the radius bounds {@code |native - exact|}
   * directly). A radius with its sign bit set marks an ADR-0141 case-(3) element. {@code opContext} is bound exactly as
   * for {@link #evaluateOpOnReferenceLane}; {@code length} must equal the output's element count; nothing is written
   * to the outputs. Read by NativeDeclarableDtypeSweepTest's ladder only.
   *
   * <p>Returns {@code ""} on success. Otherwise {@code centre} and {@code radius} are left unwritten and the return
   * is {@code "PRECISION_ENVELOPE_DECLINES:<why>"} (the ladder keeps its own comparison), {@code
   * "CONTRACT_VIOLATION:<what>"}, {@code "REJECTED:<reason>"} (the hash does not resolve to a registered op, or the
   * context is null) or {@code "REFERENCE_ERROR:<what>"}.
   */
  String evaluateOpPrecisionEnvelopeOnReferenceLane(PointerPointer extraPointers, long hash, OpaqueContext opContext,
                                                    int outputIndex, DoublePointer centre, DoublePointer radius,
                                                    IntPointer centreIsNativeWalk, long length);

  /**
   * ADR-0151 section 3: enable or disable the native op-coverage execution ledger. Off by
   * default and costs one relaxed atomic load when off.
   */
  void opCoverageLedgerSetEnabled(boolean enabled);

  /** @return whether the op-coverage execution ledger is currently recording. */
  boolean opCoverageLedgerIsEnabled();

  /**
   * Drains the accumulated op-coverage execution ledger (every native op and compiled-lane
   * segment execution recorded since the last drain) as a {@code dl4j.op-coverage.ledger}
   * {@code cells} JSON array, and clears it.
   */
  String opCoverageLedgerDrainJson();

  /**
   * Records one legacy-op execution reached directly through the NativeOps exec* JNI entry
   * points (legacy Op/ScalarOp/BroadcastOp/ReduceOp/IndexAccumulation/Variance/RandomOp
   * dispatch), never through the DeclarableOp graph path -- that path is recorded
   * automatically and must not be double-counted by also calling this. {@code familyCode} is
   * a native {@code sd::graph::LegacyOpTypeCode} value; {@code dtypeValue} is
   * {@link org.nd4j.linalg.api.buffer.DataType#toInt()}. No-op when the ledger is disabled, or
   * when (familyCode, opNum) names no census identity.
   */
  void opCoverageLedgerRecordLegacy(int familyCode, int opNum, int dtypeValue, boolean failed,
                                     String failureMessage);

  /**
   * Round-trips every registered graph backend's own display name back through the ledger's
   * lane-name resolver.
   *
   * @return empty when every registered backend resolves to the lane it registered under;
   *     otherwise one description per mismatch, newline-joined.
   */
  String opCoverageLedgerLaneAudit();

  /**
   * Loads a JSON kernel-spec bundle into KernelSpecRegistry (and OpRegistrator for new ops).
   * Returns "" on success or an error message starting with "ERROR:".
   */
  default String loadCustomKernelSpecsFromJson(String json, String sourceHint) {
    throw new UnsupportedOperationException("loadCustomKernelSpecsFromJson requires rebuilt native bindings");
  }

  /**
   * Reads and loads a JSON kernel-spec bundle file from disk.
   * Returns "" on success or an error message starting with "ERROR:".
   */
  default String loadCustomKernelSpecsFromFile(String path) {
    throw new UnsupportedOperationException("loadCustomKernelSpecsFromFile requires rebuilt native bindings");
  }

  /**
   * Unloads a previously loaded side-loaded bundle by bundleId, restoring in-tree defaults.
   * Returns "" on success or an error message starting with "ERROR:".
   */
  default String unloadCustomKernelSpecBundle(String bundleId) {
    throw new UnsupportedOperationException("unloadCustomKernelSpecBundle requires rebuilt native bindings");
  }

  /**
   * Unloads all side-loaded kernel-spec bundles and restores all in-tree defaults.
   */
  default void resetCustomKernelSpecs() {
    throw new UnsupportedOperationException("resetCustomKernelSpecs requires rebuilt native bindings");
  }

  /**
   * Returns a human-readable summary of active side-loaded bundles, overrides, and digest.
   */
  default String describeSideLoadedKernelSpecs() {
    throw new UnsupportedOperationException("describeSideLoadedKernelSpecs requires rebuilt native bindings");
  }

  // =========================================================================
  // SSD / Tiered Mixture-of-Experts Streaming Store
  // =========================================================================

  default long createExpertStreamStore(
      int tierMode,
      long deviceCacheBytes,
      long hostCacheBytes,
      long memoryFloorBytes,
      boolean useIoUring,
      boolean useODirect,
      boolean apstKeepAlive,
      String mirrorDir,
      int mirrorHeadPpm,
      int mirrorMinExperts,
      String histogramPath,
      boolean autoHistogram,
      long autoHistogramFlushTokens,
      boolean carEnabled,
      float carTau0,
      float carTau,
      int carMaxTokens,
      int deviceId) {
    throw new UnsupportedOperationException("createExpertStreamStore requires rebuilt native bindings");
  }

  default int registerExpertStreamLayer(
      long storeId,
      int layerIdx,
      int numExperts,
      int topK,
      long dIn,
      long hExp,
      boolean fusedGateUp,
      String gateShardPath,
      long gateBaseOffset,
      long gateExpertStride,
      long gatePieceBytes,
      long gateRows,
      long gateRowBytes,
      int gateQuantType,
      int gateDataType,
      String upShardPath,
      long upBaseOffset,
      long upExpertStride,
      long upPieceBytes,
      long upRows,
      long upRowBytes,
      int upQuantType,
      int upDataType,
      String downShardPath,
      long downBaseOffset,
      long downExpertStride,
      long downPieceBytes,
      long downRows,
      long downRowBytes,
      int downQuantType,
      int downDataType) {
    throw new UnsupportedOperationException("registerExpertStreamLayer requires rebuilt native bindings");
  }

  default int finalizeExpertStreamStore(long storeId) {
    throw new UnsupportedOperationException("finalizeExpertStreamStore requires rebuilt native bindings");
  }

  default int prefetchExpertStreamLayer(long storeId, int layerIdx, int[] expertIds, int count, int maxLoads) {
    throw new UnsupportedOperationException("prefetchExpertStreamLayer requires rebuilt native bindings");
  }

  default int seedExpertStreamHistogram(long storeId, String histogramPath) {
    throw new UnsupportedOperationException("seedExpertStreamHistogram requires rebuilt native bindings");
  }

  default int saveExpertStreamHistogram(long storeId, String histogramPath) {
    throw new UnsupportedOperationException("saveExpertStreamHistogram requires rebuilt native bindings");
  }

  default long releaseExpertStreamBytes(long storeId, long bytesToRelease) {
    throw new UnsupportedOperationException("releaseExpertStreamBytes requires rebuilt native bindings");
  }

  default void restoreExpertStreamCapacity(long storeId) {
    throw new UnsupportedOperationException("restoreExpertStreamCapacity requires rebuilt native bindings");
  }

  default void setExpertStreamCarConfig(long storeId, boolean enabled, float tau0, float tau, int maxTokens) {
    throw new UnsupportedOperationException("setExpertStreamCarConfig requires rebuilt native bindings");
  }

  default void setExpertStreamActiveTokenLimit(long storeId, int maxTokens) {
    // Safe no-op on older native binaries so padded prefill remains functional.
  }

  default String getExpertStreamStoreStatsJson(long storeId) {
    throw new UnsupportedOperationException("getExpertStreamStoreStatsJson requires rebuilt native bindings");
  }

  default void destroyExpertStreamStore(long storeId) {
    throw new UnsupportedOperationException("destroyExpertStreamStore requires rebuilt native bindings");
  }

  /**
   * Clear all diagnostic events and stats.
   */
  void dspDiagClear();

  /**
   * Get the total number of steps executed by the diagnostic singleton.
   */
  int dspDiagGetStepCount();

  /**
   * Get the total event count across all diagnostic categories.
   */
  long dspDiagGetTotalEventCount();

  /**
   * Get the event count for a specific diagnostic category by index (0..18).
   * @param categoryIndex  index into the category stats array
   * @return event count, 0 for invalid indices
   */
  long dspDiagGetCategoryEventCount(int categoryIndex);

  /**
   * Validate plan outputs after execution. Checks each output for NaN, Inf, all-zeros, or null.
   * Flags are bitmask: 1=NULL, 2=NaN, 4=Inf, 8=ALL_ZERO.
   *
   * @param planHandle  Handle from compileDynamicShapePlan()
   * @param flagsOut    int array of size numRequestedOutputs, filled with validation bitmask per output
   * @return number of outputs with validation issues
   */
  int dspValidateOutputs(Pointer planHandle, int[] flagsOut);

  /**
   * Detect stale outputs by comparing current outputs against previous step norms.
   *
   * @param planHandle  Handle from compileDynamicShapePlan()
   * @param prevNorms   float array of size numRequestedOutputs (updated in-place with current norms)
   * @param staleOut    boolean array of size numRequestedOutputs, set to true for stale outputs
   * @param epsilon     threshold below which norm difference is considered stale
   * @return number of stale outputs detected
   */
  int dspDetectStaleOutputs(Pointer planHandle, float[] prevNorms, boolean[] staleOut, float epsilon);

  // ─── DSP Cross-Stream Testing API ──────────────────────────────────────────

  /**
   * Create an independent CUDA stream for testing cross-stream sync behavior.
   * @return Opaque pointer to a cudaStream_t, or null on CPU builds
   */
  Pointer dspCreateTestStream();

  /**
   * Destroy a test stream created by dspCreateTestStream().
   */
  void dspDestroyTestStream(Pointer streamPtr);

  /**
   * Write data from host to an external input's device buffer on the LC default stream.
   * Marks device as authoritative after write (isPrimaryActual() returns false).
   * @return 0 on success, -1 on error, -2 on CPU (no-op)
   */
  int dspWriteDeviceBufferOnDefaultStream(
      Pointer planHandle, int extIdx, Pointer srcHost, long numBytes);

  /**
   * Write data from host to an external input's device buffer on an explicit stream.
   * Creates the cross-stream hazard that performPreReplaySync must handle.
   * @return 0 on success, -1 on error, -2 on CPU (no-op)
   */
  int dspWriteDeviceBufferOnExplicitStream(
      Pointer planHandle, int extIdx, Pointer srcHost, long numBytes, Pointer streamPtr);

  /**
   * Synchronize a CUDA stream (cudaStreamSynchronize).
   * @param streamPtr  Pointer to stream, or null for default stream
   * @return 0 on success, CUDA error code on failure, -2 on CPU (no-op)
   */
  int dspSyncStream(Pointer streamPtr);

  /**
   * Query whether an external input's device buffer is authoritative.
   * @return 1 if device authoritative, 0 if host authoritative, -1 on error
   */
  int dspIsExtInputDeviceAuthoritative(Pointer planHandle, int extIdx);

  /**
   * Get the DSP execution stream pointer for a plan.
   * @return Opaque pointer to the DSP stream, or null
   */
  Pointer dspGetExecutionStream(Pointer planHandle);

  /**
   * Get the LaunchContext default stream pointer.
   * @return Opaque pointer to the default stream, or null
   */
  Pointer dspGetDefaultStream();

  /**
   * Returns 1 if the segment's arg table needs refreshing (argTableGeneration != capturedArgGeneration),
   * 0 if up-to-date, -1 on error.
   */
  int getPlanSegmentNeedsArgRefresh(Pointer planHandle, int segIdx);

  /**
   * Returns the segment's argTableGeneration counter (incremented by bumpArgGeneration).
   * Returns -1 on error.
   */
  long getPlanSegmentArgGeneration(Pointer planHandle, int segIdx);

  /**
   * Returns the segment's capturedArgGeneration counter (set by markArgsCurrent at capture).
   * Returns -1 on error.
   */
  long getPlanSegmentCapturedArgGeneration(Pointer planHandle, int segIdx);

  /**
   * Returns the capturedInputAddrKey for the segment (hash of non-variable external input
   * device addresses recorded at graph capture time). Returns 0 if not yet captured, -1 on error.
   */
  long getPlanSegmentCapturedInputAddrKey(Pointer planHandle, int segIdx);

  // ── Buffer coloring introspection ──────────────────────────────────────────

  /** Whether buffer coloring is currently applied on this plan. */
  boolean getPlanBufferColoringApplied(Pointer planHandle);

  /** Number of colors assigned by coloring (0 if not computed). */
  int getPlanBufferColoringNumColors(Pointer planHandle);

  /** Estimated bytes saved by coloring. */
  long getPlanBufferColoringBytesSaved(Pointer planHandle);

  /** Color assigned to a specific slot (-1 if uncolored). */
  int getPlanSlotColor(Pointer planHandle, int slotIdx);

  // ── Buffer pool introspection ──────────────────────────────────────────────

  /** Total bytes currently pooled on the given device. */
  long getBufferPoolPooledBytes(int deviceId);

  /** Number of buffers currently in the pool on the given device. */
  int getBufferPoolPooledCount(int deviceId);

  /** Lifetime acquire count on the given device. */
  long getBufferPoolTotalAcquired(int deviceId);

  /** Lifetime reuse count (acquires satisfied from pool) on the given device. */
  long getBufferPoolTotalReused(int deviceId);

  // ── Buffer fingerprint ring (BUF_FP_RING=1) ───────────────────────────────

  /**
   * Drain the device fingerprint ring to host after the decode loop ends.
   * No-op if BUF_FP_RING was not set or plan is null.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   */
  void drainPlanFingerprintRing(Pointer planHandle);

  /**
   * Return per-step XOR fingerprints as a JSON string.
   * Call after drainPlanFingerprintRing(). Returns "null" if not enabled.
   *
   * @param planHandle Handle from compileDynamicShapePlan()
   * @return JSON string or "null"
   */
  String getPlanFingerprintJson(Pointer planHandle);

  // ── Direct CUDA runtime / cuBLAS / cuSOLVER bridge (implemented natively by Nd4jCuda) ──

  default int cudaGetDeviceCountRaw(IntPointer count) {
    throw new UnsupportedOperationException("cudaGetDeviceCountRaw requires a CUDA backend");
  }

  default String cudaGetErrorStringRaw(int errorCode) {
    throw new UnsupportedOperationException("cudaGetErrorStringRaw requires a CUDA backend");
  }

  default int cudaBlasSdot(Pointer handle, Pointer stream, int n,
                           FloatPointer x, int incx, FloatPointer y, int incy, FloatPointer result) {
    throw new UnsupportedOperationException("cudaBlasSdot requires a CUDA backend");
  }

  default int cudaBlasDdot(Pointer handle, Pointer stream, int n,
                           DoublePointer x, int incx, DoublePointer y, int incy, DoublePointer result) {
    throw new UnsupportedOperationException("cudaBlasDdot requires a CUDA backend");
  }

  default int cudaBlasSnrm2(Pointer handle, Pointer stream, int n,
                            FloatPointer x, int incx, FloatPointer result) {
    throw new UnsupportedOperationException("cudaBlasSnrm2 requires a CUDA backend");
  }

  default int cudaBlasDnrm2(Pointer handle, Pointer stream, int n,
                            DoublePointer x, int incx, DoublePointer result) {
    throw new UnsupportedOperationException("cudaBlasDnrm2 requires a CUDA backend");
  }

  default int cudaBlasIsamax(Pointer handle, Pointer stream, int n,
                             FloatPointer x, int incx, IntPointer result) {
    throw new UnsupportedOperationException("cudaBlasIsamax requires a CUDA backend");
  }

  default int cudaBlasIdamax(Pointer handle, Pointer stream, int n,
                             DoublePointer x, int incx, IntPointer result) {
    throw new UnsupportedOperationException("cudaBlasIdamax requires a CUDA backend");
  }

  default int cudaBlasSswap(Pointer handle, Pointer stream, int n,
                            FloatPointer x, int incx, FloatPointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasSswap requires a CUDA backend");
  }

  default int cudaBlasDswap(Pointer handle, Pointer stream, int n,
                            DoublePointer x, int incx, DoublePointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasDswap requires a CUDA backend");
  }

  default int cudaBlasScopy(Pointer handle, Pointer stream, int n,
                            FloatPointer x, int incx, FloatPointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasScopy requires a CUDA backend");
  }

  default int cudaBlasDcopy(Pointer handle, Pointer stream, int n,
                            DoublePointer x, int incx, DoublePointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasDcopy requires a CUDA backend");
  }

  default int cudaBlasSscal(Pointer handle, Pointer stream, int n,
                            float alpha, FloatPointer x, int incx) {
    throw new UnsupportedOperationException("cudaBlasSscal requires a CUDA backend");
  }

  default int cudaBlasDscal(Pointer handle, Pointer stream, int n,
                            double alpha, DoublePointer x, int incx) {
    throw new UnsupportedOperationException("cudaBlasDscal requires a CUDA backend");
  }

  default int cudaBlasSgemv(Pointer handle, Pointer stream, int trans, int m, int n,
                            float alpha, FloatPointer A, int lda,
                            FloatPointer x, int incx, float beta, FloatPointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasSgemv requires a CUDA backend");
  }

  default int cudaBlasDgemv(Pointer handle, Pointer stream, int trans, int m, int n,
                            double alpha, DoublePointer A, int lda,
                            DoublePointer x, int incx, double beta, DoublePointer y, int incy) {
    throw new UnsupportedOperationException("cudaBlasDgemv requires a CUDA backend");
  }

  default int cudaBlasHgemm(Pointer handle, Pointer stream, int transA, int transB,
                            int m, int n, int k, float alpha,
                            Pointer A, int lda, Pointer B, int ldb,
                            float beta, Pointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasHgemm requires a CUDA backend");
  }

  default int cudaBlasSgemm(Pointer handle, Pointer stream, int transA, int transB,
                            int m, int n, int k, float alpha,
                            FloatPointer A, int lda, FloatPointer B, int ldb,
                            float beta, FloatPointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasSgemm requires a CUDA backend");
  }

  default int cudaBlasDgemm(Pointer handle, Pointer stream, int transA, int transB,
                            int m, int n, int k, double alpha,
                            DoublePointer A, int lda, DoublePointer B, int ldb,
                            double beta, DoublePointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasDgemm requires a CUDA backend");
  }

  default int cudaBlasSsymm(Pointer handle, Pointer stream, int side, int uplo,
                            int m, int n, float alpha,
                            FloatPointer A, int lda, FloatPointer B, int ldb,
                            float beta, FloatPointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasSsymm requires a CUDA backend");
  }

  default int cudaBlasDsymm(Pointer handle, Pointer stream, int side, int uplo,
                            int m, int n, double alpha,
                            DoublePointer A, int lda, DoublePointer B, int ldb,
                            double beta, DoublePointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasDsymm requires a CUDA backend");
  }

  default int cudaBlasSsyrk(Pointer handle, Pointer stream, int uplo, int trans,
                            int n, int k, float alpha,
                            FloatPointer A, int lda, float beta, FloatPointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasSsyrk requires a CUDA backend");
  }

  default int cudaBlasDsyrk(Pointer handle, Pointer stream, int uplo, int trans,
                            int n, int k, double alpha,
                            DoublePointer A, int lda, double beta, DoublePointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasDsyrk requires a CUDA backend");
  }

  default int cudaBlasDsyr2k(Pointer handle, Pointer stream, int uplo, int trans,
                             int n, int k, double alpha,
                             DoublePointer A, int lda, DoublePointer B, int ldb,
                             double beta, DoublePointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasDsyr2k requires a CUDA backend");
  }

  default int cudaBlasDtrmm(Pointer handle, Pointer stream, int side, int uplo,
                            int transA, int diag, int m, int n, double alpha,
                            DoublePointer A, int lda, DoublePointer B, int ldb,
                            DoublePointer C, int ldc) {
    throw new UnsupportedOperationException("cudaBlasDtrmm requires a CUDA backend");
  }

  default int cudaBlasStrsm(Pointer handle, Pointer stream, int side, int uplo,
                            int transA, int diag, int m, int n, float alpha,
                            FloatPointer A, int lda, FloatPointer B, int ldb) {
    throw new UnsupportedOperationException("cudaBlasStrsm requires a CUDA backend");
  }

  default int cudaBlasDtrsm(Pointer handle, Pointer stream, int side, int uplo,
                            int transA, int diag, int m, int n, double alpha,
                            DoublePointer A, int lda, DoublePointer B, int ldb) {
    throw new UnsupportedOperationException("cudaBlasDtrsm requires a CUDA backend");
  }

  default int cudaSolverSetStream(Pointer handle, Pointer stream) {
    throw new UnsupportedOperationException("cudaSolverSetStream requires a CUDA backend");
  }

  default int cudaSolverSgetrfBufferSize(Pointer handle, int m, int n,
                                         FloatPointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSgetrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverSgetrf(Pointer handle, int m, int n,
                               FloatPointer A, int lda, FloatPointer workspace,
                               IntPointer devIpiv, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSgetrf requires a CUDA backend");
  }

  default int cudaSolverDgetrfBufferSize(Pointer handle, int m, int n,
                                         DoublePointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDgetrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverDgetrf(Pointer handle, int m, int n,
                               DoublePointer A, int lda, DoublePointer workspace,
                               IntPointer devIpiv, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDgetrf requires a CUDA backend");
  }

  default int cudaSolverSgeqrfBufferSize(Pointer handle, int m, int n,
                                         FloatPointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSgeqrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverSgeqrf(Pointer handle, int m, int n,
                               FloatPointer A, int lda, FloatPointer tau,
                               FloatPointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSgeqrf requires a CUDA backend");
  }

  default int cudaSolverDgeqrfBufferSize(Pointer handle, int m, int n,
                                         DoublePointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDgeqrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverDgeqrf(Pointer handle, int m, int n,
                               DoublePointer A, int lda, DoublePointer tau,
                               DoublePointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDgeqrf requires a CUDA backend");
  }

  default int cudaSolverSorgqrBufferSize(Pointer handle, int m, int n, int k,
                                         FloatPointer A, int lda, FloatPointer tau, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSorgqrBufferSize requires a CUDA backend");
  }

  default int cudaSolverSorgqr(Pointer handle, int m, int n, int k,
                               FloatPointer A, int lda, FloatPointer tau,
                               FloatPointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSorgqr requires a CUDA backend");
  }

  default int cudaSolverDorgqrBufferSize(Pointer handle, int m, int n, int k,
                                         DoublePointer A, int lda, DoublePointer tau, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDorgqrBufferSize requires a CUDA backend");
  }

  default int cudaSolverDorgqr(Pointer handle, int m, int n, int k,
                               DoublePointer A, int lda, DoublePointer tau,
                               DoublePointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDorgqr requires a CUDA backend");
  }

  default int cudaSolverSpotrfBufferSize(Pointer handle, int uplo, int n,
                                         FloatPointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSpotrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverSpotrf(Pointer handle, int uplo, int n,
                               FloatPointer A, int lda, FloatPointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSpotrf requires a CUDA backend");
  }

  default int cudaSolverDpotrfBufferSize(Pointer handle, int uplo, int n,
                                         DoublePointer A, int lda, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDpotrfBufferSize requires a CUDA backend");
  }

  default int cudaSolverDpotrf(Pointer handle, int uplo, int n,
                               DoublePointer A, int lda, DoublePointer workspace, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDpotrf requires a CUDA backend");
  }

  default int cudaSolverSgetrs(Pointer handle, int trans, int n, int nrhs,
                               FloatPointer A, int lda, IntPointer devIpiv,
                               FloatPointer B, int ldb, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSgetrs requires a CUDA backend");
  }

  default int cudaSolverDgetrs(Pointer handle, int trans, int n, int nrhs,
                               DoublePointer A, int lda, IntPointer devIpiv,
                               DoublePointer B, int ldb, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDgetrs requires a CUDA backend");
  }

  default int cudaSolverSgesvdBufferSize(Pointer handle, int m, int n, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSgesvdBufferSize requires a CUDA backend");
  }

  default int cudaSolverSgesvd(Pointer handle, int jobu, int jobvt, int m, int n,
                               FloatPointer A, int lda, FloatPointer S,
                               FloatPointer U, int ldu, FloatPointer VT, int ldvt,
                               FloatPointer work, int lwork, FloatPointer rwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSgesvd requires a CUDA backend");
  }

  default int cudaSolverDgesvdBufferSize(Pointer handle, int m, int n, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDgesvdBufferSize requires a CUDA backend");
  }

  default int cudaSolverDgesvd(Pointer handle, int jobu, int jobvt, int m, int n,
                               DoublePointer A, int lda, DoublePointer S,
                               DoublePointer U, int ldu, DoublePointer VT, int ldvt,
                               DoublePointer work, int lwork, DoublePointer rwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDgesvd requires a CUDA backend");
  }

  default int cudaSolverSsyevdBufferSize(Pointer handle, int jobz, int uplo, int n,
                                         FloatPointer A, int lda, FloatPointer W, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverSsyevdBufferSize requires a CUDA backend");
  }

  default int cudaSolverSsyevd(Pointer handle, int jobz, int uplo, int n,
                               FloatPointer A, int lda, FloatPointer W,
                               FloatPointer work, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverSsyevd requires a CUDA backend");
  }

  default int cudaSolverDsyevdBufferSize(Pointer handle, int jobz, int uplo, int n,
                                         DoublePointer A, int lda, DoublePointer W, IntPointer lwork) {
    throw new UnsupportedOperationException("cudaSolverDsyevdBufferSize requires a CUDA backend");
  }

  default int cudaSolverDsyevd(Pointer handle, int jobz, int uplo, int n,
                               DoublePointer A, int lda, DoublePointer W,
                               DoublePointer work, int lwork, IntPointer devInfo) {
    throw new UnsupportedOperationException("cudaSolverDsyevd requires a CUDA backend");
  }

}
