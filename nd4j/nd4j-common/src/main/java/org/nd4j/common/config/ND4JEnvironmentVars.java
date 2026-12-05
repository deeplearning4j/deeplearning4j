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

package org.nd4j.common.config;

public class ND4JEnvironmentVars {



    /**
     * Applicability: nd4j-native, when multiple backends are on classpath<br>
     * Description: Defines the priority that the CPU/Native backend should be loaded (or attempt to be loaded). If this
     * is set to a higher value than {@link #BACKEND_PRIORITY_GPU} (which has default value 100) the native backend
     * will be loaded in preference to the CUDA backend, when both are on the classpath. Default value: 0
     */
    public static final String BACKEND_PRIORITY_CPU = "BACKEND_PRIORITY_CPU";
    /**
     * Applicability: nd4j-cuda-xx, when multiple backends are on classpath<br>
     * Description: Defines the priority that the CUDA (GPU) backend should be loaded (or attempt to be loaded). If this
     * is set to a higher value than {@link #BACKEND_PRIORITY_CPU} (which has default value 0) the GPU backend
     * will be loaded in preference to the CUDA backend, when both are on the classpath. Default value: 100 - hence
     * by default, the CUDA backend will be loaded when both it and the CPU/native backend are on the classpath
     */
    public static final String BACKEND_PRIORITY_GPU = "BACKEND_PRIORITY_GPU";


    /**
     * Applicability: nd4j-aurora-xx, when multiple backends are on classpath<br>
     * Description: Defines the priority that the CUDA (GPU) backend should be loaded (or attempt to be loaded). If this
     * is set to a higher value than {@link #BACKEND_PRIORITY_CPU} (which has default value 0) the Aurora backend
     * will be loaded in preference to the AURORA backend, when both are on the classpath. Default value: 100 - hence
     * by default, the AURORA backend will be loaded when both it and the CPU/native backend are on the classpath
     */
    public static final String BACKEND_PRIORITY_AURORA = "BACKEND_PRIORITY_AURORA";

    /**
     * Applicability: always - but only if an ND4J backend cannot be found/loaded via standard ServiceLoader mechanisms<br>
     * Description: Set this environment variable to a set fully qualified JAR files to attempt to load before failing on
     * not loading a backend. JAR files should be semi-colon delimited; i.e., "/some/file.jar;/other/path.jar".
     * This should rarely be required in practice - for example, only in dynamic class loading/dynamic classpath scenarios<br>
     * For equivalent system property, see {@link ND4JSystemProperties#DYNAMIC_LOAD_CLASSPATH_PROPERTY} for the equivalent
     * system property (that will take precidence if both are set)
     */
    public static final String BACKEND_DYNAMIC_LOAD_CLASSPATH = "ND4J_DYNAMIC_LOAD_CLASSPATH";
    /**
     * Applicability: nd4j-native backend<br>
     * Description: Sets the number of OpenMP parallel threads for ND4J native operations (and also native BLAS libraries
     * such as Intel MKL and OpenBLAS).
     * By default, this will be set to the number of physical cores (i.e., excluding hyperthreading cores), which usually
     * provides optimal performance. Setting this to a larger value than the number of physical cores (for example, equal
     * to number of logical cores - i.e., setting to 16 on an 8-core + hypethreading processor) - can result in reduced
     * performance<br>
     * Note that if you have a significant number of parallel Java threads (for example, Spark or ParallelWrapper), or
     * you want to keep some cores free for other programs - you may want to reduce this value.
     *
     * @see #ND4J_SKIP_BLAS_THREADS
     */
    public static final String OMP_NUM_THREADS = "OMP_NUM_THREADS";
    /**
     * Applicability: nd4j-native backend<br>
     * Description: Skips the setting of the {@link #OMP_NUM_THREADS} property for ND4J ops. Note that this property
     * will usually still take effect for native BLAS libraries (MKL, OpenBLAS) even if this property is set
     */
    public static final String ND4J_SKIP_BLAS_THREADS = "ND4J_SKIP_BLAS_THREADS";
    /**
     * Applicability: nd4j-native backend<br>
     * Description: Whether build-in BLAS matrix multiplication (GEMM) should be used instead of the native BLAS
     * library such as MKL or OpenBLAS. This can have a noticable performance impact for these ops.
     * Note that this is typically only useful as a workaround (or test) for bugs in these underlying native libraries,
     * which are rare (but do occasionally occur on some platforms)
     */
    public static final String ND4J_FALLBACK = "ND4J_FALLBACK";
    /**
     * Applicability: nd4j-parameter-server<br>
     * Usage: A fallback for determining the local IP the parameter server, if other approaches fail to determine the
     * local IP
     */
    public static final String DL4J_VOID_IP = "DL4J_VOID_IP";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MAX_BLOCK_SIZE = "ND4J_CUDA_MAX_BLOCK_SIZE";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MIN_BLOCK_SIZE = "ND4J_CUDA_MIN_BLOCK_SIZE";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MAX_GRID_SIZE = "ND4J_CUDA_MAX_GRID_SIZE";

    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description: This variable defines how many concurrent threads will be able to use same device. Keep in mind, this doesn't affect natural CUDA limitations
     */
    public static final String ND4J_CUDA_MAX_CONTEXTS = "ND4J_CUDA_MAX_CONTEXTS";

    /**
     * Applicability: nd4j-cuda-xx used on multi-GPU systems<br>
     * Description: If set, only a single GPU will be used by ND4J, even if multiple GPUs are available in the system
     */
    public static final String ND4J_CUDA_FORCE_SINGLE_GPU = "ND4J_CUDA_FORCE_SINGLE_GPU";
    /**
     * Applicability: nd4j-cuda-xx used on multi-GPU systems<br>
     * Description: If set to true, ND4J will allow use of multiple GPUs by default when no explicit device list is provided.
     * When false (default), ND4J will select a single best GPU unless devices are explicitly configured.
     */
    public static final String ND4J_CUDA_ALLOW_MULTI_GPU = "ND4J_CUDA_ALLOW_MULTI_GPU";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_USE_PREALLOCATION = "ND4J_CUDA_USE_PREALLOCATION";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MAX_DEVICE_CACHE = "ND4J_CUDA_MAX_DEVICE_CACHE";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MAX_HOST_CACHE = "ND4J_CUDA_MAX_HOST_CACHE";
    /**
     * Applicability: nd4j-cuda-xx<br>
     * Description:
     */
    public static final String ND4J_CUDA_MAX_DEVICE_ALLOCATION = "ND4J_CUDA_MAX_DEVICE_ALLOCATION";

    /**
     * Applicability: nd4j-native
     */
    public static final String ND4J_MKL_FALLBACK = "ND4J_MKL_FALLBACK";

    public static final String ND4J_RESOURCES_CACHE_DIR = "ND4J_RESOURCES_CACHE_DIR";

    /**
     * Applicability: nd4j-native<br>
     * Description: Set to true to avoid logging AVX warnings (i.e., running generic x86 binaries on an AVX2 system)
     */
    public static final String ND4J_IGNORE_AVX = "ND4J_IGNORE_AVX";

    /**
     * This variable defines how many threads will be used in ThreadPool for parallel execution of linear algebra.
     * Default value: number of threads supported by this system.
     */
    public static final String SD_MAX_THREADS = "SD_MAX_THREADS";

    /**
     * This variable defines how many threads will be used for any 1 linear algebra operation.
     * Default value: number of threads supported by this system.
     */
    public static final String SD_MASTER_THREADS = "SD_MASTER_THREADS";

    /**
     * If set, this variable disables use of optimized platform helpers (i.e. mkldnn or cuDNN)
     */
    public static final String SD_FORBID_HELPERS = "SD_FORBID_HELPERS";

    /**
     * If set, this variables defines how much memory application is allowed to use off-heap.
     * PLEASE NOTE: this option is separate from JVM XMS/XMX options
     */
    public static final String SD_MAX_PRIMARY_BYTES = "SD_MAX_PRIMARY_BYTES";

    /**
     * If set, this variable defines how much memory application is allowed to use ON ALL computational devices COMBINED.
     */
    public static final String SD_MAX_SPECIAL_BYTES = "SD_MAX_SPECIAL_BYTES";

    /**
     * If set, this variable defines how much memory application is allowed to use on any one computational device
     */
    public static final String SD_MAX_DEVICE_BYTES = "SD_MAX_DEVICE_BYTES";

    /**
     * Applicability: nd4j-native backend with OpenBLAS<br>
     * Description: Sets the number of threads used by OpenBLAS for BLAS operations (GEMM, GEMV, etc.).
     * This is separate from {@link #OMP_NUM_THREADS} which controls ND4J's own parallel operations.
     * <p>
     * Default value: 1 (single-threaded). This default prevents SEGV_ACCERR crashes caused by
     * OpenBLAS's thread-local storage (TLS) corruption when called from Java thread pools.
     * OpenBLAS uses TLS for per-thread scratch buffers, and when Java threads are recycled,
     * the TLS state can become stale or corrupted, leading to crashes in BLAS kernels.
     * <p>
     * Setting this to a higher value may improve performance for large matrix operations,
     * but can cause stability issues in multi-threaded Java applications. Only increase this
     * if you understand the implications and have tested thoroughly.
     * <p>
     * This can also be set via the native environment variable OPENBLAS_NUM_THREADS before
     * JVM startup, which takes precedence over this setting.
     */
    public static final String ND4J_OPENBLAS_THREADS = "ND4J_OPENBLAS_THREADS";

    /**
     * Controls whether BLAS calls are serialized to prevent OpenBLAS TLS corruption
     * and race conditions in multi-threaded environments.
     * <p>
     * Default value: "true" (serialization enabled). When enabled, external BLAS calls
     * are serialized using a mutex, while OpenBLAS can still use multiple threads internally
     * for each call. This prevents the Thread Local Storage (TLS) corruption that occurs
     * when multiple Java threads call OpenBLAS concurrently.
     * <p>
     * Set to "false" only if:
     * - Using a thread-safe BLAS implementation like Intel MKL
     * - You have verified your workload doesn't trigger OpenBLAS race conditions
     * - You need maximum throughput and accept the crash risk
     * <p>
     * Valid values: "true", "false", "1", "0", "yes", "no"
     */
    public static final String ND4J_BLAS_SERIALIZE = "ND4J_BLAS_SERIALIZE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Number of parallel threads for Triton kernel compilation.
     * Higher values compile more sub-kernels concurrently but use more memory (~1-2GB per thread).
     * Valid values: 1-16, default: 1
     */
    public static final String ND4J_TRITON_BUILD_THREADS = "ND4J_TRITON_BUILD_THREADS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Enable disk cache for compiled Triton kernels (PTX files).
     * Valid values: "true", "false", default: "true"
     */
    public static final String ND4J_TRITON_CACHE_ENABLE = "ND4J_TRITON_CACHE_ENABLE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Target cooperative grid size (in blocks) for sectioned Triton kernels.
     * Controls launch granularity tuning to keep cooperative launches within device capacity.
     * Set to 0 for automatic device-based default.
     */
    public static final String ND4J_TRITON_COOP_TARGET_BLOCKS = "ND4J_TRITON_COOP_TARGET_BLOCKS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Enable verbose Triton diagnostics logging.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_VERBOSE = "ND4J_TRITON_VERBOSE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Dump Triton section breakdown diagnostics.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_DUMP_SECTIONS = "ND4J_TRITON_DUMP_SECTIONS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Dump Triton argument mapping diagnostics.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_DUMP_ARGS = "ND4J_TRITON_DUMP_ARGS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Log every detected Triton fusion pattern instead of only the best match.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_LOG_ALL_PATTERNS = "ND4J_TRITON_LOG_ALL_PATTERNS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Cap adaptive Triton sub-segment size by number of ops.
     * Value 0 keeps adaptive auto behavior.
     */
    public static final String ND4J_TRITON_MAX_SUBSEGMENT_OPS = "ND4J_TRITON_MAX_SUBSEGMENT_OPS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Cap adaptive Triton sub-segment size by number of sections.
     * Value 0 keeps adaptive auto behavior.
     */
    public static final String ND4J_TRITON_MAX_SUBSEGMENT_SECTIONS = "ND4J_TRITON_MAX_SUBSEGMENT_SECTIONS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Custom directory for ND4J Triton PTX cache.
     */
    public static final String ND4J_TRITON_CACHE_DIR = "ND4J_TRITON_CACHE_DIR";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Directory for dumped Triton artifacts (.ttir/.ptx/.meta) when kernel dump is enabled.
     */
    public static final String ND4J_TRITON_DUMP_DIR = "ND4J_TRITON_DUMP_DIR";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Directory for override Triton kernels loaded by hash ({@code ttir_<hash>.ptx}).
     */
    public static final String ND4J_TRITON_OVERRIDE_DIR = "ND4J_TRITON_OVERRIDE_DIR";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Force recompilation for every kernel invocation (bypass disk cache lookup).
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_ALWAYS_COMPILE = "ND4J_TRITON_ALWAYS_COMPILE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Dump compiled Triton artifacts to ND4J_TRITON_DUMP_DIR.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_KERNEL_DUMP = "ND4J_TRITON_KERNEL_DUMP";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 1)
     * Description: Enable/disable the SPIR-V module disk cache.
     * Valid values: "true", "false", default: "true"
     */
    public static final String ND4J_VULKAN_SPIRV_CACHE_ENABLE = "ND4J_VULKAN_SPIRV_CACHE_ENABLE";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 1)
     * Description: Directory for cached SPIR-V modules ({@code spv_<hash>.spv} + {@code .meta}).
     * Default: ~/.kompile/cache/vulkan/spirv_cache/
     */
    public static final String ND4J_VULKAN_SPIRV_CACHE_DIR = "ND4J_VULKAN_SPIRV_CACHE_DIR";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 1)
     * Description: Read-only pre-seed directory checked before the cache dir
     * (APK/deployment path). Never written.
     * Default: ~/.kompile/cache/vulkan/spirv_override/
     */
    public static final String ND4J_VULKAN_SPIRV_OVERRIDE_DIR = "ND4J_VULKAN_SPIRV_OVERRIDE_DIR";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 1)
     * Description: Bypass SPIR-V disk cache reads and skip writes
     * (Triton ND4J_TRITON_ALWAYS_COMPILE semantics).
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_VULKAN_ALWAYS_COMPILE = "ND4J_VULKAN_ALWAYS_COMPILE";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 2)
     * Description: Enable/disable VkPipelineCache driver-blob persistence.
     * Valid values: "true", "false", default: "true"
     */
    public static final String ND4J_VULKAN_PIPELINE_CACHE_ENABLE = "ND4J_VULKAN_PIPELINE_CACHE_ENABLE";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 2)
     * Description: Directory for persisted driver pipeline-cache blobs
     * ({@code vkpc_<hash>.bin}, one per physical device).
     * Default: ~/.kompile/cache/vulkan/pipeline_cache/
     */
    public static final String ND4J_VULKAN_PIPELINE_CACHE_DIR = "ND4J_VULKAN_PIPELINE_CACHE_DIR";

    /**
     * Applicability: nd4j-vulkan backend (ADR 0115 Tier 1)
     * Description: Dump the input MLIR module ({@code <key>.mlir}) next to stored
     * SPIR-V cache entries.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_VULKAN_KERNEL_DUMP = "ND4J_VULKAN_KERNEL_DUMP";

    /**
     * Applicability: nd4j-vulkan backend
     * Description: Create Vulkan logical devices without shaderFloat64 even where the
     * physical device has it, so a desktop GPU runs the code paths of a device that lacks
     * it (MoltenVK and most mobile GPUs). Read when a device context is created.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_VULKAN_DISABLE_SHADER_FLOAT64 = "ND4J_VULKAN_DISABLE_SHADER_FLOAT64";

    /**
     * Applicability: nd4j-vulkan backend
     * Description: Create Vulkan logical devices without shaderInt64 even where the
     * physical device has it, so a desktop GPU runs the code paths of a device that lacks
     * it (MoltenVK and most mobile GPUs). Read when a device context is created.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_VULKAN_DISABLE_SHADER_INT64 = "ND4J_VULKAN_DISABLE_SHADER_INT64";

    /**
     * Applicability: nd4j-tpu backend (PJRT CPU oracle target of the StableHLO lane, ADR 0072)
     * Description: Path of the PJRT CPU plugin that makes the PJRT CPU client the execution target in place of the
     * TPU runtime: a shared-object file, a directory containing one of the well-known CPU plugin file names
     * (pjrt_c_api_cpu_plugin.so, libpjrt_c_api_cpu_dynamic.so, libpjrt_c_api_cpu_plugin.so), or a bare shared-object
     * name. The nd4j.environment.pjrtCpuPlugin system property wins over this variable. A plugin that cannot be
     * loaded makes the oracle unavailable; it never falls back to a TPU plugin.
     * Default: unset (TPU target)
     */
    public static final String ND4J_PJRT_CPU_PLUGIN = "ND4J_PJRT_CPU_PLUGIN";

    /**
     * Applicability: every backend (device-profile override, ADR 0189)
     * Description: Removes capabilities from the device profile every lane sees, so a capable device runs the exact
     * legalizing paths a device that lacks the feature runs (soft FP64, wide integers, packed 8- / 16-bit storage,
     * FP8 widen / narrow). Value: {@code engine=item[,item...][;engine=item...]} with an engine name (or {@code *})
     * and items {@code -CAP}, {@code +CAP} (assertion) or a canonical profile name such as {@code vulkan:mali}. It only
     * ever removes: an assertion or profile that needs a capability the hardware lacks, and any unknown name, is
     * rejected when the native environment is created, which also happens before most devices registered: a
     * {@code +CAP} item or canonical profile name for an engine without a registered device cannot be checked and is
     * rejected, so give explicit {@code -CAP} items here. The nd4j.environment.deviceProfileOverride system property
     * wins over this variable.
     * Default: unset (the hardware profile)
     */
    public static final String ND4J_DEVICE_PROFILE_OVERRIDE = "ND4J_DEVICE_PROFILE_OVERRIDE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Load prebuilt Triton kernels from ND4J_TRITON_OVERRIDE_DIR by content hash.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_KERNEL_OVERRIDE = "ND4J_TRITON_KERNEL_OVERRIDE";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Override compiled Triton kernel warps (0 keeps auto).
     */
    public static final String ND4J_TRITON_NUM_WARPS = "ND4J_TRITON_NUM_WARPS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Override compiled Triton kernel pipeline stages (0 keeps auto).
     */
    public static final String ND4J_TRITON_NUM_STAGES = "ND4J_TRITON_NUM_STAGES";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Override Triton cluster CTAs for TTIR-to-TTGIR conversion (default: 1).
     */
    public static final String ND4J_TRITON_NUM_CTAS = "ND4J_TRITON_NUM_CTAS";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Optional max register budget per thread (0 disables override).
     */
    public static final String ND4J_TRITON_MAXNREG = "ND4J_TRITON_MAXNREG";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Override target architecture string (e.g. "sm_90", "gfx942", "pvc").
     */
    public static final String ND4J_TRITON_OVERRIDE_ARCH = "ND4J_TRITON_OVERRIDE_ARCH";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Enable floating-point fusion in LLVM code generation.
     * Valid values: "true", "false", default: "true"
     */
    public static final String ND4J_TRITON_ENABLE_FP_FUSION = "ND4J_TRITON_ENABLE_FP_FUSION";

    /**
     * Applicability: nd4j-cuda with Triton GPU backend
     * Description: Disable line-info generation when loading PTX via CUDA JIT.
     * Valid values: "true", "false", default: "false"
     */
    public static final String ND4J_TRITON_DISABLE_LINE_INFO = "ND4J_TRITON_DISABLE_LINE_INFO";

    /**
     * Applicability: all backends (DSP diagnostics)
     * Description: DSP diagnostic categories, the environment mirror of
     * {@link ND4JSystemProperties#DSP_DIAGNOSTICS} (platform-tests' surefire maps -Dnd4j.dsp.diagnostics onto it).
     * Native DspConfig reads it at library load, and the categories it names are the operator's floor:
     * no setter lowers the mask below them (INC-c5fa1c56be30).
     */
    public static final String DSP_DIAGNOSTICS = "ND4J_DSP_DIAGNOSTICS";

    /**
     * Applicability: all backends (DSP diagnostics)
     * Description: DSP diagnostic level (summary, detailed, full), the environment mirror of
     * {@link ND4JSystemProperties#DSP_DIAGNOSTICS_LEVEL}. When configured it is the operator's floor: no setter
     * lowers the level below it (INC-c5fa1c56be30).
     */
    public static final String DSP_DIAGNOSTICS_LEVEL = "ND4J_DSP_DIAGNOSTICS_LEVEL";

    /**
     * Applicability: all backends (DSP diagnostics)
     * Description: DSP diagnostic JSON report path, the environment mirror of
     * {@link ND4JSystemProperties#DSP_DIAGNOSTICS_FILE}.
     */
    public static final String DSP_DIAGNOSTICS_FILE = "ND4J_DSP_DIAGNOSTICS_FILE";

    /**
     * Applicability: all backends (DSP diagnostics)
     * Description: native per-op output dumps, the environment mirror of
     * {@link ND4JSystemProperties#DSP_NATIVE_DUMP_OUTPUTS}.
     */
    public static final String DSP_NATIVE_DUMP_OUTPUTS = "ND4J_DSP_NATIVE_DUMP_OUTPUTS";

    private ND4JEnvironmentVars() {
    }
}
