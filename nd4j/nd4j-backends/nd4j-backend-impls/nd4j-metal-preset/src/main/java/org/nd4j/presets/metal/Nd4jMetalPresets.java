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

package org.nd4j.presets.metal;

import org.bytedeco.javacpp.ClassProperties;
import org.bytedeco.javacpp.LoadEnabled;
import org.bytedeco.javacpp.annotation.Platform;
import org.bytedeco.javacpp.annotation.Properties;
import org.bytedeco.javacpp.tools.*;

/**
 * JavaCPP Presets for the ND4J Metal/MLX backend (Apple Silicon).
 *
 * <p>This class defines the native library bindings for Apple Silicon GPU operations
 * via the Metal framework (per-op MPS helpers + Metal ICB replay) and MLX
 * (lazy graph evaluation via mlx::core, dispatching to Metal shaders).</p>
 *
 * <h2>Native build requirements</h2>
 * <ul>
 *   <li>macOS arm64 (Apple Silicon M1+)</li>
 *   <li>Xcode Command Line Tools (clang with Objective-C++ / .mm support)</li>
 *   <li>Metal framework (system-provided on macOS 10.11+)</li>
 *   <li>MetalPerformanceShaders framework (system-provided on macOS 10.13+)</li>
 *   <li>MLX library: install from https://github.com/ml-explore/mlx or via
 *       {@code -DSD_MLX=ON} in the libnd4j CMake build which fetches + builds MLX</li>
 * </ul>
 *
 * <h2>Cmake build command (macOS arm64)</h2>
 * <pre>{@code
 * /path/to/mvn -Pcpu -Dlibnd4j.chip=cpu -Dlibnd4j.helper=mps \
 *   -Dlibnd4j.platform=macosx-arm64 -Djavacpp.platform=macosx-arm64 \
 *   -DSD_MLX=ON -Dlibnd4j.triton=ON \
 *   -pl libnd4j,:nd4j-native clean install -DskipTests 2>&1 | tee metal-build.log
 * }</pre>
 *
 * <p>The portable NativeOps and Environment headers can be parsed on any host.
 * Native compilation and Metal execution still require the macOS arm64 toolchain.</p>
 */
@Properties(target = "org.nd4j.linalg.metal.bindings.Nd4jMetal",
        helper = "org.nd4j.presets.metal.Nd4jMetalHelper",
        value = {@Platform(
                define = {"SD_ALL_OPS", "SD_METAL", "HAVE_MPS", "HAVE_MLX"},
                // Compiled only on macOS arm64 — requires Metal + MLX headers
                // include list will mirror Nd4jCpu + add MPS/MLX-specific headers:
                //   "graph/metal/MetalReplayHandle.h",
                //   "graph/cpu/MlxGraphBackend.h",
                //   "ops/declarable/platform/mps/mpsUtils.h"
                include = {
                        "config.h",
                        "array/DataType.h",
                        "system/config/CoreConfig.h",
                        "system/config/CudaDeviceConfig.h",
                        "system/config/TritonConfig.h",
                        "system/config/DspConfig.h",
                        "system/config/LifecycleConfig.h",
                        "system/config/MemoryConfig.h",
                        "system/config/PrintConfig.h",
                        "system/config/PjrtConfig.h",
                        "system/config/DeviceProfileConfig.h",
                        "system/Environment.h",
                        "generated/include_ops.h",
                        "array/DataBuffer.h",
                        "array/PointerDeallocator.h",
                        "array/PointerWrapper.h",
                        "array/ConstantDescriptor.h",
                        "array/ConstantDataBuffer.h",
                        "array/ConstantShapeBuffer.h",
                        "array/ConstantOffsetsBuffer.h",
                        "array/TadPack.h",
                        "execution/ErrorReference.h",
                        "execution/Engine.h",
                        "execution/ExecutionMode.h",
                        "memory/MemoryType.h",
                        "system/CudaLimitType.h",
                        "types/utf8string.h",
                        "legacy/NativeOps.h",
                        "dsp/NativeOpsDsp.h",
                        "build_info.h",
                        "memory/ExternalWorkspace.h",
                        "memory/Workspace.h",
                        "types/pair.h"
                        // TODO when Metal bindings land:
                        // "graph/metal/MetalReplayHandle.h",
                        // "graph/cpu/MlxGraphBackend.h"
                },
                compiler = {"default", "-fobjc-arc"},   // ARC required for .mm files
                link = {"nd4jcpu"},
                // macOS-only: link Metal + MPS + Accelerate frameworks
                // These are added by buildnativeoperations.sh when -Dlibnd4j.helper=mps
                // frameworkPath applies on macOS; link value is the .dylib name
                preload = {"nd4jcpu"}
        )})
public class Nd4jMetalPresets implements LoadEnabled, InfoMapper {

    @Override
    public void init(ClassProperties properties) {
        // Keep the portable headers available to the generate-sources parser on Linux.
        // Off-platform Java packaging skips the native compiler via javacpp.compiler.skip,
        // not by clearing the parser's input headers.
    }

    @Override
    public void map(InfoMap infoMap) {
        // The MPS/MLX profile uses MainBuildFlow's CPU-derived NativeOps DSP owner.
        infoMap.put(new Info("thread_local", "SD_LIB_EXPORT", "SD_LIB_HIDDEN", "SD_INLINE", "SD_TLS_EXPORT",
                        "SD_HOST", "SD_DEVICE", "SD_HOST_DEVICE", "SD_KERNEL", "SD_ALL_OPS",
                        "NOT_EXCLUDED", "DEFAULT_ENGINE").cppTypes().annotations())
                .put(new Info("NativeOps.h", "NativeOpsDsp.h", "build_info.h").objectify())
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
                .put(new Info("dbCreateExternalDataBuffer").javaText(
                        "@org.bytedeco.javacpp.annotation.NoDeallocator public native org.nd4j.nativeblas.OpaqueDataBuffer dbCreateExternalDataBuffer(@Cast(\"sd::LongType\") long elements, int dataType, @Cast(\"sd::Pointer\") Pointer primary, @Cast(\"sd::Pointer\") Pointer special);"))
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
                .put(new Info("OpaqueWorkspace", "OpaqueMultiBackendWorkspace").cast().pointerTypes("Pointer"))
                .put(new Info("OpaqueRandomGenerator").pointerTypes("org.nd4j.nativeblas.OpaqueRandomGenerator"))
                .put(new Info("createRandomGenerator").javaText(
                        "public native org.nd4j.nativeblas.OpaqueRandomGenerator createRandomGenerator(@Cast(\"sd::LongType\") long rootSeed, @Cast(\"sd::LongType\") long nodeSeed);"))
                .put(new Info("getGraphContextRandomGenerator").javaText(
                        "public native org.nd4j.nativeblas.OpaqueRandomGenerator getGraphContextRandomGenerator(org.nd4j.nativeblas.OpaqueContext ptr);"))
                .put(new Info("OpaqueLaunchContext").pointerTypes("org.nd4j.nativeblas.OpaqueLaunchContext"))
                // Match CPU/Vulkan: the public ABI uses OpaqueLaunchContext, not the native-only class.
                .put(new Info("sd::LaunchContext").skip())
                .put(new Info("std::vector<std::string>", "std::vector<std::string>*").cast().pointerTypes("PointerPointer"))
                .put(new Info("ExecTrace").pointerTypes("Pointer"))
                .put(new Info("std::vector<sd::ops::ExecTrace*>", "OpExecTrace**")
                        .pointerTypes("org.nd4j.nativeblas.OpExecTraceVector"))
                .put(new Info("sd::Pointer").cast().valueTypes("Pointer").pointerTypes("PointerPointer"))
                .put(new Info("sd::LongType", "sd::UnsignedLong").cast().valueTypes("long")
                        .pointerTypes("LongPointer", "LongBuffer", "long[]"))
                .put(new Info("sd::Status", "sd::Unsigned").cast().valueTypes("int")
                        .pointerTypes("IntPointer", "IntBuffer", "int[]"))
                .put(new Info("float16", "bfloat16").cast().valueTypes("short")
                        .pointerTypes("ShortPointer", "ShortBuffer", "short[]"))
                .put(new Info("SignedChar", "UnsignedChar", "Int8Type", "UInt8Type").cast()
                        .valueTypes("byte").pointerTypes("BytePointer", "ByteBuffer", "byte[]"))
                .put(new Info("Int16Type", "UInt16Type").cast().valueTypes("short")
                        .pointerTypes("ShortPointer", "ShortBuffer", "short[]"))
                .put(new Info("Int32Type", "UInt32Type").cast().valueTypes("int")
                        .pointerTypes("IntPointer", "IntBuffer", "int[]"))
                .put(new Info("UInt64Type").cast().valueTypes("long")
                        .pointerTypes("LongPointer", "LongBuffer", "long[]"))
                // Return const char* as String, matching NativeOps plan-name methods.
                .put(new Info("const char").valueTypes("byte")
                        .pointerTypes("@Cast(\"char*\") String", "@Cast(\"char*\") BytePointer"))
                .put(new Info("char").valueTypes("char")
                        .pointerTypes("@Cast(\"char*\") BytePointer", "@Cast(\"char*\") String"))
                .put(new Info("std::string").annotations("@StdString").valueTypes("BytePointer", "String")
                        .pointerTypes("@Cast({\"char*\", \"std::string*\"}) BytePointer"))
                .put(new Info("bool").cast().valueTypes("boolean").pointerTypes("BooleanPointer", "boolean[]"))
                .put(new Info("std::initializer_list", "sd::PointerWrapper", "sd::PointerDeallocator").skip())
                .put(new Info("std::pair<int,int>").pointerTypes("IntIntPair").define())
                // Hide native-only TLS/container state and allocation macros from the parser.
                .put(new Info("__JAVACPP_HACK__", "SD_ALL_OPS", "SD_METAL", "HAVE_MPS", "HAVE_MLX").define(true))
                .put(new Info("__CUDACC__", "__CUDABLAS__", "__NEC__", "HAVE_ONEDNN", "SD_GCC_FUNCTRACE").define(false))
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
                .put(new Info("SD_VALIDATE_PTR", "SD_VALIDATE_THIS", "SD_VALIDATE_ALIGNED", "SD_VALIDATE_MAGIC").cppText(""))
                .put(new Info("std::atomic<bool>", "std::atomic<int>", "std::atomic<int64_t>",
                        "std::atomic<float>", "std::atomic<double>", "std::atomic<long>",
                        "std::atomic<sd::DataType>", "std::atomic<size_t>").cast().skip())
                // ADR-0163: Java selects helper engines through CoreConfig's string forms only; the
                // samediff::Engine-typed accessors are C++-internal (CoreConfig.h is parsed before Engine.h).
                .put(new Info("sd::config::CoreConfig::isHelperEngineDisabled",
                        "sd::config::CoreConfig::setHelperEngineDisabled",
                        "sd::config::CoreConfig::helperEnginePriorityOrder").skip())
                // Do not map the bare function name as an annotation/C++ attribute.
                .put(new Info("executeSteadyStatePlan").javaText(
                        "@Override public native int executeSteadyStatePlan(@Cast(\"sd::Pointer\") Pointer planHandle, org.nd4j.nativeblas.OpaqueContext opContext, @Cast(\"sd::Pointer\") Pointer stream);"));
    }
}
