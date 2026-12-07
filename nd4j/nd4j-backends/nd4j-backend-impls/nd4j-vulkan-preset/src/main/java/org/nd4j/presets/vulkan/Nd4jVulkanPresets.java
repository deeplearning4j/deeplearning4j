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

package org.nd4j.presets.vulkan;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.LoadEnabled;
import org.bytedeco.javacpp.annotation.Platform;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.tools.*;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.presets.OpExclusionUtils;
import org.nd4j.presets.SharedCompilerRuntime;

import static org.nd4j.presets.OpExclusionUtils.getSkipClasses;

/**
 * JavaCPP preset for the standalone Vulkan compute backend (libnd4jvulkan).
 *
 * <p>The binding exposes the same shared NativeOps ABI used by CUDA, with
 * {@code nd4jvulkan}/{@code jnind4jvulkan} library identity. Vulkan graph
 * execution is admitted by DSP and dispatched through VulkanReplayHandle; the
 * binding does not inherit a host BLAS preset or expose CPU execution services.</p>
 */
@Properties(target = "org.nd4j.linalg.vulkan.bindings.Nd4jVulkan", helper = "org.nd4j.presets.vulkan.Nd4jVulkanHelper",
        value = {@Platform(define = {"SD_ALL_OPS", "SD_VULKAN", "SD_BACKEND_NAMESPACE sd_vulkan"}, include = {
                //note, order matters here
                //config.h MUST come first to define type availability macros (SD_SELECTIVE_TYPES, HAS_*)
                "config.h",
                // Subsystem config classes + Environment.h MUST be listed BEFORE any
                // header that transitively #includes them. TadPack.h → NDArray.h →
                // DataTypeUtils.h → Environment.h → all config headers, which would
                // cause header guards to silently skip the explicit parse below.
                // DataType.h must come first because CoreConfig references sd::DataType.
                "array/DataType.h",
                "system/config/CoreConfig.h",
                "system/config/TritonConfig.h",
                "system/config/DspConfig.h",
                "system/config/LifecycleConfig.h",
                "system/config/MemoryConfig.h",
                "system/config/PrintConfig.h",
                "system/config/PjrtConfig.h",
                "system/config/DeviceProfileConfig.h",
                "system/config/VulkanConfig.h",
                "system/Environment.h",
                "generated/include_ops.h",
                "memory/MemoryType.h",
                "array/DataBuffer.h",
                "array/PointerDeallocator.h",
                "array/PointerWrapper.h",
                "array/ConstantDataBuffer.h",
                "array/ConstantShapeBuffer.h",
                "array/ConstantOffsetsBuffer.h",
                "array/ConstantDescriptor.h",
                "array/TadPack.h",
                "execution/ErrorReference.h",
                "execution/Engine.h",
                "execution/ExecutionMode.h",
                "ops/declarable/EmptyHandling.h",
                "types/utf8string.h",
                "legacy/NativeOps.h",
                "legacy/vulkan/NativeOpsVulkan.h",
                "dsp/NativeOpsDsp.h",
                "build_info.h",
                "memory/ExternalWorkspace.h",
                "memory/Workspace.h",
                "indexing/NDIndex.h",
                "indexing/IndicesList.h",
                "graph/VariableType.h",
                "graph/ArgumentsList.h",
                "types/pair.h",
                "array/NDArray.h",
                "array/NDArrayList.h",
                "array/ResultSet.h",
                "types/pair.h",
                "graph/RandomGenerator.h",
                "graph/Variable.h",
                "graph/VariablesSet.h",
                "graph/Intervals.h",
                "graph/Stash.h",
                "graph/GraphState.h",
                "graph/VariableSpace.h",
                "helpers/helper_generator.h",
                "graph/profiling/GraphProfile.h",
                "graph/profiling/NodeProfile.h",
                "graph/Context.h",
                "graph/ContextPrototype.h",
                "helpers/shape.h",
                "helpers/OpArgsHolder.h",
                "array/ShapeList.h",
                "system/type_boilerplate.h",
                "system/op_boilerplate.h",
                "ops/InputType.h",
                "ops/declarable/OpDescriptor.h",
                "helpers/HelperVersionRegistry.h",
                "ops/declarable/PlatformHelper.h",
                "ops/declarable/BroadcastableOp.h",
                "ops/declarable/BroadcastableBoolOp.h",
                "ops/declarable/DeclarableOp.h",
                "ops/declarable/DeclarableListOp.h",
                "ops/declarable/DeclarableReductionOp.h",
                "ops/declarable/DeclarableCustomOp.h",
                "ops/declarable/BooleanOp.h",
                "ops/declarable/LogicOp.h",
                "ops/declarable/OpRegistrator.h",
                "ops/declarable/CustomOperations.h",
                "ops/declarable/headers/activations.h",
                "ops/declarable/headers/boolean.h",
                "ops/declarable/headers/broadcastable.h",
                "ops/declarable/headers/convo.h",
                "ops/declarable/headers/list.h",
                "ops/declarable/headers/recurrent.h",
                "ops/declarable/headers/transforms.h",
                "ops/declarable/headers/parity_ops.h",
                "ops/declarable/headers/shape.h",
                "ops/declarable/headers/random.h",
                "ops/declarable/headers/nn.h",
                "ops/declarable/headers/blas.h",
                "ops/declarable/headers/tests.h",
                "ops/declarable/headers/bitwise.h",
                "ops/declarable/headers/loss.h",
                "ops/declarable/headers/datatypes.h",
                "execution/ContextBuffers.h",
                "execution/LaunchContext.h",
                "array/ShapeDescriptor.h",
                "array/TadDescriptor.h",
                "helpers/DebugInfo.h",

                //note: this is for the generated operations
                //libnd4j should be built with an include/generated/include_ops.h
                //before initiating a build, generally this will just default to
                //#define SD_ALL_OPS true but can also be the list of op definitions
                //declared for the cmake build
                "ops/declarable/headers/third_party.h"},
                exclude = {"ops/declarable/headers/activations.h",
                        "ops/declarable/headers/boolean.h",
                        "ops/declarable/headers/convo.h",
                        "ops/declarable/headers/list.h",
                        "ops/declarable/headers/recurrent.h",
                        "ops/declarable/headers/transforms.h",
                        "ops/declarable/headers/parity_ops.h",
                        "ops/declarable/headers/shape.h",
                        "ops/declarable/headers/random.h",
                        "ops/declarable/headers/nn.h",
                        "ops/declarable/headers/blas.h",
                        "ops/declarable/headers/bitwise.h",
                        "ops/declarable/headers/tests.h",
                        "ops/declarable/headers/loss.h",
                        "ops/declarable/headers/datatypes.h",
                        "ops/declarable/headers/third_party.h",
                        "cnpy/cnpy.h",

                },
                compiler = {"cpp17", "nowarnings"},
                library = "jnind4jvulkan", link = "nd4jvulkan", preload = "libnd4jvulkan"),
                @Platform(value = "linux", link = {"nd4jvulkan", "dl"}, preload = "gomp@.1", preloadpath = {"/lib64/", "/lib/", "/usr/lib64/", "/usr/lib/"}),
                @Platform(value = "linux-arm64", preload = "gomp@.1", preloadpath = {"/usr/aarch64-linux-gnu/lib/", "/usr/lib/aarch64-linux-gnu/"}),
                @Platform(value = "windows", preload = {"libwinpthread-1", "libgcc_s_seh-1", "libgomp-1", "libstdc++-6", "libnd4jvulkan"}),
                @Platform(value = "android-arm64",
                        preload = {"libnd4jvulkan"}),
                @Platform(extension = {"-compile"})
        })
public class Nd4jVulkanPresets implements LoadEnabled, BuildEnabled, InfoMapper {

    private Logger logger;
    private java.util.Properties properties;
    private String encoding;

    @Override
    public void init(Logger logger, java.util.Properties properties, String encoding) {
        this.logger = logger;
        this.properties = properties;
        this.encoding = encoding;
    }

    @Override
    public void init(ClassProperties properties) {
        // On Windows MinGW, JavaCPP bundles libnd4jvulkan.dll into the JAR through platform.preload
        // (matching Nd4jCpuPresets); keep it on Windows and only drop the duplicate entry elsewhere.
        String platform = properties.getProperty("platform");
        if (platform == null || !platform.startsWith("windows")) {
            properties.get("platform.preload").remove("libnd4jvulkan");
        }
        SharedCompilerRuntime.configure(
                properties,
                Nd4jVulkanPresets.class,
                "org/nd4j/linalg/vulkan/bindings/");
    }

    @Override
    public void map(InfoMap infoMap) {
        // Implemented by Vulkan's NativeOps_dsp_plan.cpp with Vulkan stream completion.
        // Do not map the bare function name as an annotation/C++ attribute.
        infoMap.put(new Info("executeSteadyStatePlan").javaText(
                "@Override public native int executeSteadyStatePlan(@Cast(\"sd::Pointer\") Pointer planHandle, org.nd4j.nativeblas.OpaqueContext opContext, @Cast(\"sd::Pointer\") Pointer stream);"));
        //whether to include the SD_GCC_FUNCTRACE definition in the build. Not needed if we're not enabling the profiler.
        String calltraceProperty = System.getProperty(ND4JSystemProperties.LIBND4J_CALLTRACE, "OFF");
        boolean funcTrace = calltraceProperty.equalsIgnoreCase("ON");

        logger.info("==============================================");
        logger.info("JavaCPP Preset (Vulkan) - Functrace Configuration:");
        logger.info("  libnd4j.calltrace property: " + calltraceProperty);
        logger.info("  SD_GCC_FUNCTRACE will be: " + (funcTrace ? "DEFINED" : "UNDEFINED"));
        logger.info("==============================================");
        infoMap.put(new Info("thread_local", "SD_LIB_EXPORT", "SD_LIB_HIDDEN", "SD_INLINE", "SD_TLS_EXPORT",
                        "SD_HOST", "SD_DEVICE", "SD_KERNEL", "SD_HOST_DEVICE", "SD_ALL_OPS", "NOT_EXCLUDED", "DEFAULT_ENGINE").cppTypes().annotations())
                .put(new Info("NativeOps.h", "NativeOpsVulkan.h", "build_info.h").objectify())
                .put(new Info("OpaqueNDArray").pointerTypes("org.nd4j.nativeblas.OpaqueNDArray"))
                .put(new Info("OpaqueNDArrayArr").pointerTypes("org.nd4j.nativeblas.OpaqueNDArrayArr"))

                .put(new Info("createOpaqueNDArray").javaNames("create"))
                .put(new Info("OpaqueTadPack").pointerTypes("org.nd4j.nativeblas.OpaqueTadPack"))
                .put(new Info("OpaqueShapeList").pointerTypes("org.nd4j.nativeblas.OpaqueShapeList"))
                .put(new Info("OpaqueVariablesSet").pointerTypes("org.nd4j.nativeblas.OpaqueVariablesSet"))
                .put(new Info("OpaqueVariable").pointerTypes("org.nd4j.nativeblas.OpaqueVariable"))
                .put(new Info("OpaqueConstantDataBuffer").pointerTypes("org.nd4j.nativeblas.OpaqueConstantDataBuffer"))
                .put(new Info("OpaqueConstantShapeBuffer").pointerTypes("org.nd4j.nativeblas.OpaqueConstantShapeBuffer"))
                .put(new Info("OpaqueConstantOffsetsBuffer").pointerTypes("org.nd4j.nativeblas.OpaqueConstantOffsetsBuffer"))
                .put(new Info("OpaqueDataBuffer").pointerTypes("org.nd4j.nativeblas.OpaqueDataBuffer"))
                // Add @NoDeallocator to OpaqueDataBuffer-returning methods to prevent JavaCPP
                // from attaching a NativeDeallocator. ND4J's DeallocatorService manages buffer lifecycle.
                // Without this, JavaCPP's deallocator races with DeallocatorService causing use-after-free.
                .put(new Info("dbCreateExternalDataBuffer").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer dbCreateExternalDataBuffer(@Cast(\"sd::LongType\") long elements, int dataType, @Cast(\"sd::Pointer\") Pointer primary, @Cast(\"sd::Pointer\") Pointer special);"))
                // This function marks the buffer constant in native code before returning to Java,
                // eliminating the race window between buffer creation and marking constant.
                .put(new Info("dbCreateConstantExternalDataBuffer").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer dbCreateConstantExternalDataBuffer(@Cast(\"sd::LongType\") long elements, int dataType, @Cast(\"sd::Pointer\") Pointer primary, @Cast(\"sd::Pointer\") Pointer special);"))
                .put(new Info("dbAllocateDataBuffer").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer dbAllocateDataBuffer(@Cast(\"sd::LongType\") long elements, int dataType, @Cast(\"bool\") boolean allocateBoth);"))
                .put(new Info("allocateDataBuffer").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer allocateDataBuffer(@Cast(\"sd::LongType\") long elements, int dataType, @Cast(\"bool\") boolean allocateBoth);"))
                .put(new Info("dbCreateView").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer dbCreateView(org.nd4j.nativeblas.OpaqueDataBuffer dataBuffer, @Cast(\"sd::LongType\") long length);"))
                .put(new Info("intermediateResultDataAt").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer intermediateResultDataAt(int index, org.nd4j.nativeblas.OpaqueContext contextPointer);"))
                .put(new Info("OpaqueContext").pointerTypes("org.nd4j.nativeblas.OpaqueContext"))
                .put(new Info("OpaqueWorkspace").cast().pointerTypes("Pointer"))
                // Workspace management functions - explicit javaText to ensure correct pointer semantics
                .put(new Info("createNativeWorkspace").javaText(
                        "public native @Cast(\"OpaqueWorkspace\") Pointer createNativeWorkspace(@Cast(\"sd::LongType\") long initialSize);"))
                .put(new Info("destroyNativeWorkspace").javaText(
                        "public native void destroyNativeWorkspace(@Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("workspaceScopeIn").javaText(
                        "public native void workspaceScopeIn(@Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("workspaceScopeOut").javaText(
                        "public native void workspaceScopeOut(@Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("attachWorkspaceToContext").javaText(
                        "public native void attachWorkspaceToContext(org.nd4j.nativeblas.OpaqueContext ctx, @Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("detachWorkspaceFromContext").javaText(
                        "public native void detachWorkspaceFromContext(org.nd4j.nativeblas.OpaqueContext ctx);"))
                .put(new Info("getWorkspaceCurrentOffset").javaText(
                        "public native @Cast(\"sd::LongType\") long getWorkspaceCurrentOffset(@Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("getWorkspaceAllocatedSize").javaText(
                        "public native @Cast(\"sd::LongType\") long getWorkspaceAllocatedSize(@Cast(\"OpaqueWorkspace\") Pointer workspace);"))
                .put(new Info("OpaqueMultiBackendWorkspace").cast().pointerTypes("Pointer"))
                .put(new Info("OpaqueRandomGenerator").pointerTypes("org.nd4j.nativeblas.OpaqueRandomGenerator"))
                // Ensure RandomGenerator functions don't use @ByVal - they should return/accept pointers
                .put(new Info("createRandomGenerator").javaText(
                        "public native org.nd4j.nativeblas.OpaqueRandomGenerator createRandomGenerator(@Cast(\"sd::LongType\") long rootSeed, @Cast(\"sd::LongType\") long nodeSeed);"))
                .put(new Info("getGraphContextRandomGenerator").javaText(
                        "public native org.nd4j.nativeblas.OpaqueRandomGenerator getGraphContextRandomGenerator(org.nd4j.nativeblas.OpaqueContext ptr);"))
                .put(new Info("OpaqueLaunchContext").pointerTypes("org.nd4j.nativeblas.OpaqueLaunchContext"))
                .put(new Info("std::vector<std::string>", "std::vector<std::string>*").cast().pointerTypes("PointerPointer"))
                .put(new Info("ExecTrace").pointerTypes("Pointer"))
                .put(new Info("std::vector<sd::ops::ExecTrace*>", "OpExecTrace**")
                        .pointerTypes("org.nd4j.nativeblas.OpExecTraceVector"))
                .put(new Info("const char").valueTypes("byte").pointerTypes("@Cast(\"char*\") String",
                        "@Cast(\"char*\") BytePointer"))
                .put(new Info("char").valueTypes("char").pointerTypes("@Cast(\"char*\") BytePointer",
                        "@Cast(\"char*\") String"))
                .put(new Info("sd::Pointer").cast().valueTypes("Pointer").pointerTypes("PointerPointer"))
                .put(new Info("sd::LongType").cast().valueTypes("long").pointerTypes("LongPointer", "LongBuffer",
                        "long[]"))
                .put(new Info("sd::UnsignedLong").cast().valueTypes("long").pointerTypes("LongPointer", "LongBuffer",
                        "long[]"))
                .put(new Info("sd::Status").cast().valueTypes("int").pointerTypes("IntPointer", "IntBuffer",
                        "int[]"))
                .put(new Info("sd::Unsigned").cast()
                        .valueTypes("int").pointerTypes("IntPointer", "IntBuffer", "int[]"))
                .put(new Info("float16").cast().valueTypes("short").pointerTypes("ShortPointer", "ShortBuffer",
                        "short[]"))
                .put(new Info("bfloat16").cast().valueTypes("short").pointerTypes("ShortPointer", "ShortBuffer", "short[]"))

                // Map types.h typedefs - these are the CANONICAL types used in generated instantiations
                .put(new Info("SignedChar").cast().valueTypes("byte").pointerTypes("BytePointer", "ByteBuffer", "byte[]"))
                .put(new Info("UnsignedChar").cast().valueTypes("byte").pointerTypes("BytePointer", "ByteBuffer", "byte[]"))
                .put(new Info("Int8Type").cast().valueTypes("byte").pointerTypes("BytePointer", "ByteBuffer", "byte[]"))
                .put(new Info("UInt8Type").cast().valueTypes("byte").pointerTypes("BytePointer", "ByteBuffer", "byte[]"))
                .put(new Info("Int16Type").cast().valueTypes("short").pointerTypes("ShortPointer", "ShortBuffer", "short[]"))
                .put(new Info("UInt16Type").cast().valueTypes("short").pointerTypes("ShortPointer", "ShortBuffer", "short[]"))
                .put(new Info("Int32Type").cast().valueTypes("int").pointerTypes("IntPointer", "IntBuffer", "int[]"))
                .put(new Info("UInt32Type").cast().valueTypes("int").pointerTypes("IntPointer", "IntBuffer", "int[]"))
                .put(new Info("UInt64Type").cast().valueTypes("long").pointerTypes("LongPointer", "LongBuffer", "long[]"))
                // Vulkan exposes the shared core, Triton, and DSP configuration only. CUDA device
                // configuration and host-BLAS controls are intentionally absent from this binding.
                .put(new Info(
                        "sd::config::CudaDeviceConfig",
                        "sd::CudaLimitType",
                        "sd::Environment::cuda",
                        "sd::Environment::blasMajorVersion",
                        "sd::Environment::blasMinorVersion",
                        "sd::Environment::blasPatchVersion",
                        "sd::Environment::capabilities",
                        "sd::Environment::cudaDeviceCount",
                        "sd::Environment::cudaCurrentDevice",
                        "sd::Environment::setCudaCurrentDevice",
                        "sd::Environment::cudaMemoryPinned",
                        "sd::Environment::setCudaMemoryPinned",
                        "sd::Environment::cudaUseManagedMemory",
                        "sd::Environment::setCudaUseManagedMemory",
                        "sd::Environment::cudaMemoryPoolSize",
                        "sd::Environment::setCudaMemoryPoolSize",
                        "sd::Environment::cudaForceP2P",
                        "sd::Environment::setCudaForceP2P",
                        "sd::Environment::cudaAllocatorEnabled",
                        "sd::Environment::setCudaAllocatorEnabled",
                        "sd::Environment::cudaMaxBlocks",
                        "sd::Environment::setCudaMaxBlocks",
                        "sd::Environment::cudaMaxThreadsPerBlock",
                        "sd::Environment::setCudaMaxThreadsPerBlock",
                        "sd::Environment::cudaAsyncExecution",
                        "sd::Environment::setCudaAsyncExecution",
                        "sd::Environment::cudaStreamLimit",
                        "sd::Environment::setCudaStreamLimit",
                        "sd::Environment::cudaUseDeviceHost",
                        "sd::Environment::setCudaUseDeviceHost",
                        "sd::Environment::cudaEventLimit",
                        "sd::Environment::setCudaEventLimit",
                        "sd::Environment::cudaCachingAllocatorLimit",
                        "sd::Environment::setCudaCachingAllocatorLimit",
                        "sd::Environment::cudaPinnedHostLimit",
                        "sd::Environment::setCudaPinnedHostLimit",
                        "sd::Environment::cudaSoftLimitPercent",
                        "sd::Environment::setCudaSoftLimitPercent",
                        "sd::Environment::cudaUseUnifiedMemory",
                        "sd::Environment::setCudaUseUnifiedMemory",
                        "sd::Environment::cudaPrefetchSize",
                        "sd::Environment::setCudaPrefetchSize",
                        "sd::Environment::cudaGraphOptimization",
                        "sd::Environment::setCudaGraphOptimization",
                        "sd::Environment::cudaTensorCoreEnabled",
                        "sd::Environment::setCudaTensorCoreEnabled",
                        "sd::Environment::cudaBlockingSync",
                        "sd::Environment::setCudaBlockingSync",
                        "sd::Environment::cudaDeviceSchedule",
                        "sd::Environment::setCudaDeviceSchedule",
                        "sd::Environment::cudaStackSize",
                        "sd::Environment::setCudaStackSize",
                        "sd::Environment::cudaMallocHeapSize",
                        "sd::Environment::setCudaMallocHeapSize",
                        "sd::Environment::cudaPrintfFifoSize",
                        "sd::Environment::setCudaPrintfFifoSize",
                        "sd::Environment::cudaDevRuntimeSyncDepth",
                        "sd::Environment::setCudaDevRuntimeSyncDepth",
                        "sd::Environment::cudaDevRuntimePendingLaunchCount",
                        "sd::Environment::setCudaDevRuntimePendingLaunchCount",
                        "sd::Environment::cudaMaxL2FetchGranularity",
                        "sd::Environment::setCudaMaxL2FetchGranularity",
                        "sd::Environment::cudaPersistingL2CacheSize",
                        "sd::Environment::setCudaPersistingL2CacheSize",
                        "sd::Environment::setCudaDeviceLimit",
                        "sd::Environment::initCudaEnvironment",
                        "sd::Environment::initCudaDeviceLimits",
                        "sd::config::DspConfig::cublasTf32Enabled",
                        "sd::config::DspConfig::setCublasTf32Enabled",
                        "sd::config::DspConfig::cublasCaptureWorkspace",
                        "sd::config::DspConfig::setCublasCaptureWorkspace",
                        "sd::config::DspConfig::cublasWorkspaceMb",
                        "sd::config::DspConfig::setCublasWorkspaceMb",
                        "sd::Environment::cublasTf32Enabled",
                        "sd::Environment::setCublasTf32Enabled",
                        // cublasCaptureWorkspace is NOT skipped: despite its name, the
                        // field (Environment.h / DspConfig.h) carries no CUDA ifdef guard
                        // and is compiled into every backend including Vulkan. Only its
                        // READS are CUDA-specific (NativeDynamicShapePlan_cublas.cu,
                        // NativeDynamicShapePlan_gpubackend.cu); generic DSP test/prod
                        // code sets it unconditionally across all backends (e.g.
                        // TestDspViewCaptureCorrectness), so VulkanEnvironment must be able
                        // to delegate to a real native accessor instead of throwing.
                        "sd::Environment::dspCublasWorkspaceMb",
                        "sd::Environment::setDspCublasWorkspaceMb",
                        "sd::config::CoreConfig::blasFallback",
                        "sd::Environment::blasFallback").skip());

        infoMap.put(funcTrace ? new Info("__CUDACC__", "MAX_UINT", "HAVE_ONEDNN", "__CUDABLAS__", "__NEC__").define(false)
                        : new Info("__CUDACC__", "MAX_UINT", "HAVE_ONEDNN", "__CUDABLAS__", "__NEC__", "SD_GCC_FUNCTRACE").define(false))
                .put(funcTrace ? new Info("__JAVACPP_HACK__", "SD_ALL_OPS", "SD_VULKAN", "SD_GCC_FUNCTRACE").define(true) :
                        new Info("__JAVACPP_HACK__", "SD_ALL_OPS", "SD_VULKAN").define(true))
                .put(new Info("SD_PADDED_NEW_DELETE").cppText("#define SD_PADDED_NEW_DELETE"))
                .put(new Info("SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN")
                        .cppText("#define SD_BACKEND_ROOT_INLINE_NAMESPACE_BEGIN"))
                .put(new Info("SD_BACKEND_ROOT_INLINE_NAMESPACE_END")
                        .cppText("#define SD_BACKEND_ROOT_INLINE_NAMESPACE_END"))
                .put(new Info("SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN")
                        .cppText("#define SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN"))
                .put(new Info("SD_BACKEND_OPS_INLINE_NAMESPACE_END")
                        .cppText("#define SD_BACKEND_OPS_INLINE_NAMESPACE_END"))
                .put(new Info("SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN")
                        .cppText("#define SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN"))
                .put(new Info("SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END")
                        .cppText("#define SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END"))
                .put(new Info("SD_DECLARABLE_OP_EXECUTION_METHODS")
                        .cppText("#define SD_DECLARABLE_OP_EXECUTION_METHODS"))
                .put(new Info("SD_VALIDATE_PTR", "SD_VALIDATE_THIS", "SD_VALIDATE_ALIGNED", "SD_VALIDATE_MAGIC").cppText(""))
                .put(new Info("OpTraits").cast().valueTypes("int").pointerTypes("IntPointer"))
                // Skip raw template class definitions from loop headers
                // JavaCPP should only see explicit instantiations from javacpp_instantiations.h
                .put(new Info("functions::scalar::ScalarTransform",
                        "functions::scalar::ScalarBoolTransform",
                        "functions::scalar::ScalarIntTransform",
                        "functions::pairwise_transforms::PairWiseTransform",
                        "functions::pairwise_transforms::PairWiseBoolTransform",
                        "functions::pairwise_transforms::PairWiseIntTransform",
                        "functions::broadcast::Broadcast",
                        "functions::broadcast::BroadcastBool",
                        "functions::broadcast::BroadcastInt",
                        "functions::transform::TransformAny",
                        "functions::transform::TransformBool",
                        "functions::transform::TransformFloat",
                        "functions::transform::TransformSame",
                        "functions::transform::TransformStrict",
                        "functions::reduce::ReduceFloatFunction",
                        "functions::reduce::ReduceSameFunction",
                        "functions::reduce::ReduceBoolFunction",
                        "functions::reduce::ReduceLongFunction",
                        "functions::reduce::Reduce3",
                        "functions::indexreduce::IndexReduce",
                        "functions::summarystats::SummaryStatsReduce",
                        "functions::random::RandomFunction").purify())
                .put(funcTrace ? new Info("std::initializer_list", "cnpy::NpyArray", "sd::NDArray::applyLambda", "sd::NDArray::applyPairwiseLambda",
                        "sd::graph::FlatResult",
                        "sd::graph::FlatVariable", "sd::NDArray::subarray", "std::shared_ptr", "sd::PointerWrapper",
                        "sd::PointerDeallocator").skip()
                        : new Info("std::initializer_list", "cnpy::NpyArray", "sd::NDArray::applyLambda", "sd::NDArray::applyPairwiseLambda",
                        "sd::graph::FlatResult",
                        "instrumentFile",
                        "setInstrumentOut",
                        "closeInstrumentOut",
                        "__cyg_profile_func_exit",
                        "__cyg_profile_func_enter",
                        "sd::graph::FlatVariable", "sd::NDArray::subarray", "std::shared_ptr", "sd::PointerWrapper",
                        "sd::PointerDeallocator").skip())
                .put(new Info("std::string").annotations("@StdString").valueTypes("BytePointer", "String")

                        .pointerTypes("@Cast({\"char*\", \"std::string*\"}) BytePointer"))
                .put(new Info("std::pair<int,int>").pointerTypes("IntIntPair").define())
                .put(new Info("std::vector<std::vector<sd::LongType> >").pointerTypes("LongVectorVector").define())
                .put(new Info("std::vector<const sd::NDArray*>").pointerTypes("ConstNDArrayVector").define())
                .put(new Info("std::vector<sd::NDArray*>").pointerTypes("NDArrayVector").define())
                .put(new Info("bool").cast().valueTypes("boolean").pointerTypes("BooleanPointer", "boolean[]"))
                .put(new Info("shape::cuMalloc").skip())
                .put(new Info("permutei").skip())
                .put(new Info(OpExclusionUtils.getPrefixedSkipOps()).skip())
                .put(new Info("sd::LaunchContext").skip())
                .put(new Info(OpExclusionUtils.getPrefixedShapeFunctions()).skip())
                .put(new Info(getSkipClasses()).skip())
                .put(new Info("ErrorResult").skip())
                // Skip thread-local variables from DataBuffer.h — not callable from Java
                .put(new Info("sd::tl_graphExecutionActive", "sd::tl_captureWorkspace",
                        "sd::tl_captureWorkspaceSize", "sd::tl_captureWorkspaceOffset",
                        "sd::tl_capturedHostPtrs", "sd::tl_captureReplicateCache",
                        "sd::tl_graphCaptureStream").skip());

        OpExclusionUtils.processOps(logger, properties, infoMap);


        infoMap.put(new Info("sd::ops::OpRegistrator::updateMSVC").skip());
        // Hidden-visibility Vulkan op-routing entry (DeclarableOp.h): internal to libnd4j, no Java API.
        infoMap.put(new Info("sd::ops::vulkanRouteOrdinaryOpExecution").skip());
        // ADR-0163: Java selects helper engines through CoreConfig's string forms only; the
        // samediff::Engine-typed accessors are C++-internal (CoreConfig.h is parsed before Engine.h).
        infoMap.put(new Info("sd::config::CoreConfig::isHelperEngineDisabled",
                "sd::config::CoreConfig::setHelperEngineDisabled",
                "sd::config::CoreConfig::helperEnginePriorityOrder").skip());
        infoMap.put(new Info("sd::ops::platforms::VersionProviderCallback",
                "sd::ops::platforms::VersionProviderRegistrar",
                "sd::ops::platforms::HelperVersionRegistry::registerProvider",
                "sd::ops::platforms::HelperVersionRegistry::getAllHelperInfo").skip());
        infoMap.put(new Info("sd::ops::platforms::HelperVersion::toString").javaNames("toVersionString"));
        infoMap.put(new Info("sd::ops::platforms::HelperInfo::getDetailedStatus").javaNames("getDetailedStatusString"));
        // Subsystem config classes — exposed to Java via env.triton(), env.dsp(), etc.
        // JavaCPP can't parse std::atomic<T>, so tell it to ignore those private members.
        // The public getter/setter methods return plain int/bool/int64_t and bind fine.
        infoMap.put(new Info("std::atomic<bool>", "std::atomic<int>", "std::atomic<int64_t>",
                "std::atomic<float>", "std::atomic<double>", "std::atomic<long>",
                "std::atomic<sd::DataType>", "std::atomic<size_t>").cast().skip());

    }


}
