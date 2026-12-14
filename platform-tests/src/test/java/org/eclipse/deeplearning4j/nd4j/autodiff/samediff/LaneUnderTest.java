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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.bytedeco.javacpp.Loader;
import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.LegacyOpIdentity;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * One descriptor per registered graph-backend KernelExpr lane (ADR-0141). NVRTC
 * and PTX plug into the shared
 * {@code (lane, dtype, op)} hand-catalog harness ({@link KernelExprLaneDtypeParityTest}); every
 * lane the native coverage registry
 * ({@code KernelLaneCoverage.h}/{@code .cpp}, {@code NativeOps.kernelSpecCatalogReport()}) can
 * report on is covered here, so the catalog-driven harness ({@link KernelSpecLaneRowParityTest}) has one
 * place that knows, for every lane: how to force {@code SameDiff}'s DSP compiler down it (or
 * whether it cannot be forced and must be left to {@code AUTO}'s own resolution), which backend
 * artifact loads it, and how to prove -- from the lane's own existing sibling parity test, never
 * a newly invented mechanism -- that a given op actually ran inside it.
 *
 * <p><b>Two families, confirmed by reading each lane's own sibling test and its production
 * {@code DSP_DIAG} call sites (never guessed):</b>
 * <ul>
 *   <li>{@link RanInLaneStrategy#FORCED_MODE_AUDIT} -- {@link #mode} is an explicit, non-AUTO
 *       {@link GraphExecutionMode} that excludes every other lane from compiling the segment, so
 *       a {@code "opName":"<op>","wasCompiled":true} entry in that segment's
 *       {@code DspHandle.segmentCompilationAudit(i)} is, by itself, proof this lane compiled it.
 *       NVRTC, PTX ({@link NvrtcKernelExprLaneParityTest}, {@link PtxKernelExprLaneParityTest},
 *       {@link KernelExprLaneDtypeParityTest}), Triton ({@code TritonClipByValueBoundsTest},
 *       {@code TritonLegacyClipByValueParityTest} -- both check
 *       {@code segmentCompiledBackend(i).contains("Triton")} directly, consistent with this
 *       family even though the forced-mode exclusivity alone would already suffice), and oneDNN
 *       Graph ({@code OneDnnGraphKernelExprLaneParityTest}, forces
 *       {@code GraphExecutionMode.ONEDNN}) all belong here.
 *   <li>{@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} -- {@link #mode} is
 *       {@link GraphExecutionMode#AUTO}: the lane has no explicit mode constant
 *       ({@code CpuMlirKernelExprLaneParityTest} never calls {@code setGraphExecutionMode} at
 *       all) or its sibling test simply never forces one ({@code DspOpenVinoIntegerPrecisionTest}
 *       always runs under {@code AUTO}). Because AUTO is not exclusive to one lane, both sibling
 *       tests additionally require {@code segmentCompiledBackend(i).contains(tag)}
 *       ({@code "MLIR"} / {@code "OpenVINO"}) before trusting the per-op audit
 *       ({@code assertLaneGeneratedWhenMlirCompiled}, {@code assertRanInOpenVino}). CPU-MLIR and
 *       OpenVINO belong here.
 * </ul>
 *
 * <p>Vulkan belongs to neither family: its {@code DspHandle} segments carry the recorder's
 * fixed {@code segmentCompiledBackend} name (its {@link #segmentBackend}), not a lane tag, and
 * its lane source
 * ({@code graph/vulkan/VulkanOpLowerings.cpp}) never logs the
 * {@code "<LaneClass>: X is generated from KernelSpec Y"} line the KernelSpec lanes' emission
 * path logs. {@code VulkanKernelEmitterStrictReplayTest} instead proves
 * a real Vulkan dispatch through {@code DspDiagnostics}' own JSON backend-event markers
 * ({@code "vulkan_backend CAPTURE_DONE"} / {@code "vulkan_backend REPLAY_DONE"}, plus a
 * {@code num_dispatches} metric) -- see {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}.
 *
 * <p><b>TPU</b> is included because {@code platform-tests/pom.xml} has a real {@code tpu} profile
 * ({@code backend.artifactId=nd4j-tpu}, {@code sd.test.backend=tpu}), {@code TpuGraphBackend} is a
 * registered {@code GraphBackend}, and
 * {@code GraphExecutionMode.TPU} exists -- but no sibling parity test anywhere forces it against a
 * real op graph ({@code GraphExecutionModeTest} only checks the enum's native-code value). Its
 * emitter ({@code graph/tpu/StableHloKernelExprEmitter.cpp}) DOES reach the shared
 * "is generated from KernelSpec" line -- through {@code kernelspec::emitDispatchRange}/
 * {@code emitDispatch} (see the {@code TPU} constant's own doc comment below for the exact call
 * sites); it is just never logged as a class-named line local to that file, the same as every
 * other lane {@link #logsOwnGeneratedLine} excludes. Its {@link RanInLaneStrategy#FORCED_MODE_AUDIT}
 * classification is structural analogy; <b>nothing in this repository's history has executed it</b>. It
 * runs on a real {@code nd4j-tpu} device or, with no TPU, on the <b>PJRT CPU oracle</b>
 * ({@code -Dnd4j.environment.pjrtCpuPlugin=<plugin>}, {@link PjrtCpuOracle}, ADR 0072): the same lane and
 * the same TPU capability profile, with the lowered StableHLO compiled and executed by a real PJRT
 * implementation on a CPU client. That artifact has no libnd4j CPU kernels, so a native-defined row's
 * reference comes from an nd4j-native JVM through {@link NativeReferenceReceipt}.
 * StableHLO itself is TPU's internal lowering IR ({@code HloIRBuilder.*}), not an independently
 * selectable {@link GraphExecutionMode} or lane -- there is deliberately no separate STABLEHLO
 * constant here.
 */
public enum LaneUnderTest {

    ARM_ACL(GraphExecutionMode.AUTO, "ARM ACL", "acl", "AclKernelExprLane", "AclGraphBackend",
            null, RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT, "nd4j-native"),
    ANDROID_NNAPI(GraphExecutionMode.AUTO, "Android NNAPI", "nnapi", "NnapiKernelExprLane", "NnapiGraphBackend",
            null, RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT, "nd4j-native"),

    /**
     * NVRTC KernelExpr lane ({@code NvrtcKernelExprLane}, ADR-0141 M1): a KernelSpec lowering
     * lane whose registered tables ({@code registerLaneTables(kEngineNvrtc, ...)}) the central
     * dispatcher admits and emits through. Which ops it compiles is the registry's live coverage
     * verdict ({@link #coverageVerdict}), never a hand list: a program reaching a primitive the
     * lane's tables do not translate (REDUCE, CONTRACT, LOOP, ...) runs native. A segment
     * central admission accepted but compileSegment could not build logs
     * {@code "NvrtcGraphBackend: admitted segment [a-b] failed: <reason>"}; a pinned segment the
     * central dispatcher declines throws {@code "... backend override 'NVRTC' does not admit the
     * segment's slot range: NVRTC: <reason>"}.
     */
    NVRTC(GraphExecutionMode.NVRTC_JIT, "NVRTC", "nvrtc", "NvrtcKernelExprLane", "NvrtcGraphBackend",
            "NvrtcGraphBackend: admitted segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-cuda-12.9",
            "backend override 'NVRTC' does not admit the segment's slot range: "),

    /**
     * PTX KernelExpr lane ({@code PtxKernelExprLane}): a KernelSpec lowering lane whose
     * registered tables ({@code registerLaneTables(kEnginePtx, ...)}) the central dispatcher
     * admits and emits through. PTX text has only {@code .approx} transcendental instructions
     * (ex2/lg2/sin/cos/rsqrt/rcp), which are never used for a correctly-rounded transcendental or
     * POW/ATAN2/FMOD body: instead, {@code PtxLibmModule} splices a separately-NVRTC-compiled
     * {@code .visible .func} body (targeting the exact concrete {@code sm_XX} arch so it cannot
     * select an instruction newer than that arch's own minimum ISA) ahead of the module's stage
     * entries, and {@code ptxLibmCall} (PtxKernelExprLane.h) calls it per element -- see
     * {@code PtxLibmModule.h}'s header comment for the splice derivation. Which ops it compiles
     * is the registry's live coverage verdict ({@link #coverageVerdict}), never a hand list: a
     * program reaching a primitive the lane's tables do not translate (REDUCE, CONTRACT, LOOP,
     * ...) runs native. A segment central admission accepted but compileSegment could not build
     * logs {@code "PtxGraphBackend: admitted segment [a-b] failed: <reason>"}; a pinned segment
     * the central dispatcher declines throws {@code "... backend override 'PTX Template' does not
     * admit the segment's slot range: PTX Template: <reason>"}.
     */
    PTX(GraphExecutionMode.PTX_JIT, "PTX", "ptx", "PtxKernelExprLane", "PtxGraphBackend",
            "PtxGraphBackend: admitted segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-cuda-12.9",
            "backend override 'PTX Template' does not admit the segment's slot range: "),

    /**
     * Triton KernelExpr lane ({@code TritonKernelExprLane.cpp}, built into kernels by the
     * {@code TritonGraphBackend_*.cu} TUs on CUDA). Triton is multi-backend, not CUDA-only
     * (isTritonAvailable() is the one gate -- see {@link #available()}): a CPU artifact built with
     * {@code HAVE_TRITON_CPU} compiles the same lane through {@code TritonCpuGraphBackend}
     * (graph/gpu/TritonCpuGraphBackend.cpp, TritonCpuTarget + CpuKernelLauncher), the CPU analog of
     * the CUDA {@code TritonGraphBackend}; on CPU {@code isTritonAvailable()} is that backend's
     * backend-init self-check (one kernel compiled, executed and verified), not a build flag.
     * Forced exclusively via {@code GraphExecutionMode.TRITON}; ran-in-lane is the forced-mode audit
     * ({@code "wasCompiled":true} in a segment whose {@code segmentCompiledBackend(i)} contains
     * "Triton"). A segment the backend could not build logs
     * {@code "TritonGraphBackend: segment [a-b] failed: <reason>"} (TritonGraphBackend_compile.cu:346)
     * or, on CPU, {@code "TritonCpuGraphBackend: segment [a-b] failed: <reason>"}. The decline
     * fragments are the other producers a failure
     * message should show: slots the central dispatcher left native
     * (TritonGraphBackend_compile.cu:541), a range the planner could not extend (:560/:568/:575), a
     * range whose stage build failed (:670), the binary build and load failures
     * (TritonGraphBackend_binary.cpp:115/119/456/471/500/522), a failed
     * TritonTargetDispatch::compile pass (TritonTargetDispatch.cpp:551/1052/1253/1426/1462), and the
     * central decline of a segment pinned to this backend (NativeDynamicShapePlan.cpp:10287/10308;
     * the backend's name is "Triton GPU" on CUDA, TritonGraphBackend.h:74, and "Triton CPU" on CPU,
     * TritonCpuGraphBackend.h).
     */
    TRITON(GraphExecutionMode.TRITON, "Triton", "triton", "TritonKernelExprLane", "TritonGraphBackend",
            "Triton(?:Cpu)?GraphBackend: segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-cuda-12.9",
            "Triton(?:Cpu)?GraphBackend: slots \\[\\d+-\\d+\\] run natively: ",
            "TritonGraphBackend: range \\[\\d+-\\d+\\] does not extend to slot \\d+",
            "TritonGraphBackend: range \\[\\d+-\\d+\\] \\(\\d+ member\\(s\\)\\) FAILED",
            "TritonGraphBackend: (?:MLIR verification FAILED|Triton compilation FAILED|module load failed"
                    + "|shared memory setup failed|shared module install failed)",
            "TritonTargetDispatch::compile\\[\\d+\\]: [^\"]*FAILED",
            "backend override 'Triton (?:GPU|CPU)' does not admit the segment's slot range: "),

    /**
     * MLX KernelExpr lane ({@code MlxKernelExprLane.cpp}, compiled by {@code MlxGraphBackend}). MLX is
     * multi-backend, not CPU-only: a CPU artifact built with {@code -Dlibnd4j.mlx=ON} runs MLX's CPU backend and a
     * CUDA artifact built with it runs MLX's CUDA backend (MainBuildFlow.cmake keeps the Mlx*.cpp sources in the
     * CUDA artifact under HAVE_MLX). Forced via {@code GraphExecutionMode.MLX}; available only when the live
     * coverage report carries {@code COVERAGE mlx} rows. Its backend logs no segment-level decline line.
     */
    MLX(GraphExecutionMode.MLX, "MLX", "mlx", "MlxKernelExprLane", "MlxGraphBackend", null,
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-native or nd4j-cuda-12.9 built with -Dlibnd4j.mlx=ON"),

    /**
     * oneDNN Graph KernelExpr lane ({@code OneDnnGraphKernelExprLane.cpp}, compiled by
     * {@code OneDnnGraphBackend.cpp}), CPU/native backend. Forced via
     * {@code GraphExecutionMode.ONEDNN} ({@code OneDnnGraphKernelExprLaneParityTest}); requires
     * {@code HAVE_ONEDNN} in the native build's {@code Nd4j.getBackend().buildInfo()}. Its backend
     * logs no segment-level decline line.
     */
    ONEDNN_GRAPH(GraphExecutionMode.ONEDNN, "OneDNN", "onednn_graph", "OneDnnGraphKernelExprLane",
            "OneDnnGraphBackend", null, RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-native"),

    /**
     * CPU-MLIR KernelExpr lane ({@code CpuKernelExprLane.cpp}, compiled by
     * {@code MlirCpuGraphBackend.cpp}), CPU/native backend. Unlike every CUDA JIT lane, this lane
     * has no explicit {@link GraphExecutionMode} constant of its own:
     * {@code CpuMlirKernelExprLaneParityTest} never calls {@code setGraphExecutionMode} at all;
     * under {@code AUTO} it names "MLIR CPU JIT" in the plan's priority and pins every segment to
     * it ({@link #selectForPlan}). {@link #tag} ({@code "MLIR"}) is matched against
     * {@code segmentCompiledBackend(i)} before trusting the per-op audit
     * ({@code assertLaneGeneratedWhenMlirCompiled}, same file) -- see
     * {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT}. A segment the MLIR module builder's
     * admission re-check declines logs {@code "CpuIRBuilder::buildModule: segment [a-b] declined:
     * <reason>"}.
     */
    CPU_MLIR(GraphExecutionMode.AUTO, "MLIR", "cpu_mlir", "CpuKernelExprLane", "MlirCpuGraphBackend",
            "CpuIRBuilder::buildModule: segment \\[\\d+-\\d+\\] declined: ([^\"\\\\]*)",
            RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT, "nd4j-native"),

    /**
     * OpenVINO KernelExpr lane ({@code OpenVinoKernelExprLane.cpp}, compiled by
     * {@code OpenVinoGraphBackend.cpp}), CPU/native backend. A delegation lane (ADR-0184): a vendor op
     * list plus the central translation. A slot range it takes is compiled whole into one OpenVINO graph;
     * a range holding any op the list does not take (or a type the plugin cannot compute exactly) is
     * refused whole at admission and runs on another lane or native, so its coverage verdict is
     * {@code CENTRAL_TYPED_ADMISSION} or {@code DECLINE}, never {@code SUPPLY}. Like CPU-MLIR,
     * {@code DspOpenVinoIntegerPrecisionTest} never calls {@code setGraphExecutionMode(OPENVINO)}
     * -- it runs under {@code AUTO}, pins every segment to the lane, and proves the lane ran via
     * {@code segmentCompiledBackend(0).contains("OpenVINO")} ({@code assertRanInOpenVino}), or proves it
     * declined (the pin refused with the central admission refusal and no audited slot reporting as
     * compiled, {@code assertDeclinedByOpenVino}). An island the backend declines logs
     * {@code "OpenVINO: <reason> -- declining island"}.
     */
    OPENVINO(GraphExecutionMode.AUTO, "OpenVINO", "openvino", "OpenVinoKernelExprLane", "OpenVinoGraphBackend",
            "OpenVINO: ([^\"\\\\]*?) -- declining island", RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT,
            "nd4j-native"),

    /**
     * Vulkan lane ({@code graph/vulkan/VulkanOpLowerings.cpp} + {@code VulkanSegmentRecorder.*}),
     * {@code nd4j-vulkan} backend. Forced via {@code -Dnd4j.dsp.graphExecutionMode=VULKAN}
     * (checked at {@code @BeforeAll} in {@code VulkanKernelEmitterStrictReplayTest} -- Vulkan
     * device/pipeline selection is a process-wide concern, not something a test method re-forces
     * per case the way {@code setGraphExecutionMode} is for the other lanes). {@link #tag} here
     * is {@code "vulkan_backend"}, the {@code DspDiagnostics} JSON event prefix
     * ({@code "vulkan_backend CAPTURE_DONE"} / {@code "vulkan_backend REPLAY_DONE"}), not a
     * {@code segmentCompiledBackend} substring -- Vulkan's {@code DspHandle} segments carry the
     * catalog backend name {@code "Vulkan"} ({@code VulkanGraphBackend::name()}) instead, its
     * {@link #segmentBackend} (see {@link #ownsCompiledSegment}).
     * See {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}.
     */
    VULKAN(GraphExecutionMode.VULKAN, "vulkan_backend", "Vulkan", "vulkan", null, null, null,
            RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT, "nd4j-vulkan"),

    /**
     * TPU lane ({@code graph/tpu/StableHloKernelExprEmitter.cpp}, compiled by
     * {@code TpuGraphBackend.cpp}), {@code nd4j-tpu} backend
     * ({@code platform-tests/pom.xml}'s {@code tpu} profile: {@code backend.artifactId=nd4j-tpu},
     * {@code sd.test.backend=tpu}, {@code pjrt.path=${env.PJRT_PATH}}).
     *
     * <p><b>Executable on the PJRT CPU oracle:</b> with {@code -Dnd4j.environment.pjrtCpuPlugin=<plugin>}
     * the nd4j-tpu backend executes this lane through a PJRT CPU plugin instead of a TPU (the TPU capability
     * profile still decides admission), so the lane-enumerating harnesses ({@link KernelPrimitiveValueTest},
     * {@link KernelSpecLaneRowParityTest}) run it on any machine. {@link PjrtCpuOracle} owns plugin discovery,
     * the honest availability check and the plugin-acquisition notes (ADR 0072); the TPU artifact has no libnd4j
     * CPU kernels, so a native-defined row's reference comes from {@link NativeReferenceReceipt}.
     *
     * <p><b>Not verified by execution in this repository's history:</b> no sibling parity test
     * exists for this lane -- {@code GraphExecutionModeTest} only checks the enum's native-code
     * value (13), and no test anywhere calls {@code setGraphExecutionMode(TPU)} against a real op
     * graph. The {@code "is generated from KernelSpec"} DSP_DIAG line DOES fire for this lane:
     * {@code StableHloKernelExprEmitter.cpp}'s real emission entry ({@code emitDispatches()},
     * :2391) and its admission probe ({@code probeEmission()}, :2450) both call into the shared
     * {@code kernelspec::emitDispatchRange}/{@code emitDispatch} template family
     * ({@code RowDispatchTemplates.h}), whose last stage logs the line unconditionally on success
     * ({@code row_dispatch::logGenerated}, invoked from {@code emitDispatchStage}/
     * {@code emitDispatchRangeStage} at {@code RowDispatchTemplates.h:2930,3049}); every early
     * return between those call sites and that success path is a pre-emission decline or a
     * caught exception, which correctly never logs the line. A literal grep of
     * {@code StableHloKernelExprEmitter.cpp} alone finds no match only because the line itself
     * lives in the shared template, same as every other lane {@link #logsOwnGeneratedLine}
     * excludes -- it is still the one witness this lane's own emission path reaches. No confirmed
     * decline-text fragment exists for the emitter itself; the one segment-level failure line the backend logs is
     * {@code "TpuGraphBackend: admitted segment [a-b] failed: <PJRT diagnostic>"} (a segment central admission
     * accepted but the real PJRT compile rejected; the rejected module's text rides on the segment's first audit
     * reason, so a failure is loud and names the module). This
     * entry reuses {@link RanInLaneStrategy#FORCED_MODE_AUDIT} by structural
     * analogy only ({@code TpuGraphBackend} is a registered {@code GraphBackend}, and
     * {@code DspHandle.segmentCompilationAudit}/
     * {@code segmentCompiledBackend} are generic {@code NativeDynamicShapePlan.cpp} mechanisms,
     * not something each {@code GraphBackend} subclass separately wires) -- confirming actual
     * execution still requires a real {@code nd4j-tpu} run before relying on it. One fact here IS
     * confirmed from source, not analogy: {@code StableHloKernelExprEmitter.cpp} registers its
     * static op-coverage classifier under {@code kernelspec::kEngineStableHlo} ({@code "stablehlo"}),
     * not {@code "tpu"} -- see {@link #coverageEngineName}.
     */
    TPU(GraphExecutionMode.TPU, "TPU", "stablehlo", null, "TpuGraphBackend",
            "TpuGraphBackend: admitted segment \\[\\d+-\\d+\\] failed: ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-tpu"),

    /**
     * Level Zero lane (Intel): mutable command-list replay built by
     * {@code LevelZeroReplayHandle} (graph/levelzero/LevelZeroReplayHandle.{h,cpp}) from the
     * SPIR-V kernels {@code LevelZeroKernelProducer} compiles. Forced via
     * {@code GraphExecutionMode.LEVEL_ZERO}; there is no {@code LevelZeroGraphBackend} class —
     * the lane's replay handle is created by {@code GraphReplayFactory} for a captured plan
     * ({@code NativeDynamicShapePlan.cpp:10650+}) and its segments carry the backend name
     * {@code "Level Zero"} ({@code laneBackendName}, NativeDynamicShapePlan.cpp:10665). The lane
     * TABLES register under {@code kernelspec::kEngineLevelZero}
     * ({@code LevelZeroLaneTables} re-registers the central CPU-MLIR tables), which is what the
     * availability probe reads. A capture failure declines transactionally and logs
     * {@code "dispatchSegment: Level Zero seg[a-b] <stage> failed: <reason> -- transactional
     * fallback to slot-by-slot"} (NativeDynamicShapePlan.cpp:10680). The Level Zero artifact is
     * {@code nd4j-levelzero} ({@code -Ptest-levelzero}); a device-admitted executable lane is the
     * tests' own assumption ({@code levelZeroDeviceProfileReport()} starting
     * {@code "levelzero=compiled device=admitted"} with {@code replayLane=executable}, as
     * {@code LevelZeroDspReplayLaneTest} reads it) — the probe here answers only whether the
     * artifact carries the lane.
     */
    LEVEL_ZERO(GraphExecutionMode.LEVEL_ZERO, "levelzero", "Level Zero", "levelzero", null, null,
            "dispatchSegment: Level Zero seg\\[\\d+-\\d+\\] [^\"\\\\]*failed: ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-levelzero",
            "backend override 'Level Zero' does not admit the segment's slot range: "),

    /**
     * Hexagon-MLIR lane (Qualcomm NPU): {@code HexagonGraphBackend.cpp} +
     * {@code HexagonIRBuilder}/{@code HexagonRuntimeManager}, {@code nd4j-hexagon} backend
     * ({@code -Ptest-hexagon}; {@code HexagonBackendSmokeTest} documents the wiring tier).
     * Forced via {@code GraphExecutionMode.HEXAGON}. A segment the backend could not build logs
     * {@code "HexagonGraphBackend::compileSegment: [a, b] <reason>"} (HexagonGraphBackend.cpp:432's
     * failCompile); a pinned segment the central dispatcher declines throws the generic
     * {@code backend override '<name>' does not admit the segment's slot range: <reason>}.
     * The lane tables register on CPU/Hexagon artifacts as the AOT artifact-export lane
     * ({@code HexagonLaneTables.cpp}: CPU-MLIR's tables re-registered as
     * {@code kernelspec::kEngineHexagon} with {@code dataDependentExtents=false}), which the
     * availability probe reads; the runtime's own readiness (hexagon-mlir bindings, an NPU) is
     * the tests' assumption ({@code HexagonBackend.canRun()} is a stub until the bindings land).
     * {@code RanInLaneStrategy#FORCED_MODE_AUDIT} by structural analogy: the backend is a
     * registered {@code GraphBackend}, and {@code DspHandle.segmentCompilationAudit}/
     * {@code segmentCompiledBackend} are generic {@code NativeDynamicShapePlan.cpp} mechanisms;
     * confirming actual execution requires a real nd4j-hexagon run before relying on it.
     */
    HEXAGON(GraphExecutionMode.HEXAGON, "hexagon", "Hexagon MLIR", "hexagon", null, "HexagonGraphBackend",
            "HexagonGraphBackend::compileSegment: \\[\\d+, \\d+\\] ([^\"\\\\]*)",
            RanInLaneStrategy.FORCED_MODE_AUDIT, "nd4j-hexagon",
            "backend override 'Hexagon MLIR' does not admit the segment's slot range: ");

    /** How a harness proves an op actually ran inside this lane, without inventing a new idiom. */
    enum RanInLaneStrategy {
        /** {@link #mode} is explicit and exclusive: a per-op {@code "wasCompiled":true} audit
         *  entry on its own is proof. NVRTC, PTX, Triton, oneDNN Graph, (unverified) TPU. */
        FORCED_MODE_AUDIT,
        /** {@link #mode} is {@code AUTO}; the backend's own resolution picks the lane, so the
         *  per-op audit alone is not exclusive proof -- also require
         *  {@code segmentCompiledBackend(i).contains(tag)}. CPU-MLIR, OpenVINO. */
        AUTO_MODE_TAGGED_AUDIT,
        /** No {@code segmentCompiledBackend} tag exists for this lane at all; proof instead comes
         *  from {@code DspDiagnostics} JSON backend-event markers ({@code "<tag> CAPTURE_DONE"} /
         *  {@code "<tag> REPLAY_DONE"}). Vulkan. */
        DIAGNOSTICS_BACKEND_EVENT
    }

    /** Forces {@code SameDiff}'s DSP compiler down this lane instead of letting AUTO pick; AUTO
     *  itself for a lane with no explicit mode constant (see {@link RanInLaneStrategy}). */
    final GraphExecutionMode mode;
    /** {@link RanInLaneStrategy#FORCED_MODE_AUDIT}/{@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT}:
     *  matched against {@code DspHandle.segmentCompiledBackend(i)}.
     *  {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}: the {@code DspDiagnostics} JSON
     *  backend-event prefix. Always also used as a short human-readable label in failure text. */
    final String tag;
    /** The name a segment this lane compiled carries in {@code DspHandle.segmentCompiledBackend(i)}
     *  (see {@link #ownsCompiledSegment}): {@link #tag} for every lane whose backend names its
     *  segments after the lane, Vulkan's catalog backend name {@code "Vulkan"}
     *  ({@code graph/vulkan/VulkanGraphBackend.h}). */
    final String segmentBackend;
    /** The {@code engineName} this lane registers itself under in the native coverage registry
     *  ({@code KernelLaneCoverage.cpp}'s {@code registerLaneCoverage(engineName, fn)}), i.e. the
     *  exact {@code <lane>} token a {@code COVERAGE <lane> <row> <dtype> <verdict>} report line
     *  carries -- confirmed verbatim from {@code KernelExprEmitter.h}'s {@code kEngine*} string
     *  constants ({@code kEngineNvrtc="nvrtc"}, {@code kEnginePtx="ptx"},
     *  {@code kEngineTriton="triton"}, {@code kEngineOneDnnGraph="onednn_graph"},
     *  {@code kEngineCpuMlir="cpu_mlir"}, {@code kEngineOpenVino="openvino"},
     *  {@code kEngineVulkan="vulkan"}), <b>except TPU</b>: its registration call site
     *  ({@code graph/tpu/StableHloKernelExprEmitter.cpp}) registers under
     *  {@code kEngineStableHlo="stablehlo"}, not {@code "tpu"} -- the coverage registry names the
     *  lane after its StableHLO lowering IR, while {@link #mode} (forcing execution) and
     *  {@link OpExecutioner.ExecutionerType#TPU} (detecting the active backend) both say "TPU".
     *  This field, not {@link #tag} or {@link #name()}, is what a catalog-driven harness must
     *  match against a parsed {@code COVERAGE} line's lane token. */
    final String coverageEngineName;
    /** The lane's {@code *KernelExprLane} class, named in skip messages and, for the lanes whose own
     *  source still logs a class-named generated line ({@link #logsOwnGeneratedLine}), accepted by
     *  {@link #laneGeneratedPattern}; {@code null} for Vulkan and TPU. */
    final String laneClassName;
    /** The {@code *GraphBackend} class name the {@code DSP_DIAG(COMPILE/BACKEND/SEGMENT, ...)}
     *  audit lines embed; {@code null} when not applicable (Vulkan). */
    final String backendClassName;
    /** The regex, reason in capture group 1, of the segment-level decline/failure line this
     *  lane's backend logs under {@code DSP_DIAG(COMPILE, ...)}: NVRTC/PTX
     *  {@code "<Backend>: admitted segment [a-b] failed: <reason>"}, Triton
     *  {@code "Triton(Cpu)GraphBackend: segment [a-b] failed: <reason>"}, CPU-MLIR
     *  {@code "CpuIRBuilder::buildModule: segment [a-b] declined: <reason>"}, OpenVINO
     *  {@code "OpenVINO: <reason> -- declining island"}. {@code null} for a lane whose backend logs
     *  no such line; {@link #segmentDeclinedPattern()} then never matches. */
    final String segmentDeclineRegex;
    /** How a harness proves this op ran inside this lane; see {@link RanInLaneStrategy}. */
    final RanInLaneStrategy strategy;
    /** Backend artifact that loads this lane ({@code -Dbackend.artifactId=...}). */
    final String backendArtifactId;
    /** Decline-text alternatives {@link #compileDecisionPattern()} lists beyond
     *  {@link #segmentDeclineRegex}: the central dispatcher's decline of a segment pinned to this
     *  lane ({@code "segment N [a-b] backend override '<name>' does not admit the segment's slot
     *  range: <reason>"}). Empty for every other lane. */
    final String[] extraDeclineFragments;

    LaneUnderTest(GraphExecutionMode mode, String tag, String coverageEngineName, String laneClassName,
                  String backendClassName, String segmentDeclineRegex, RanInLaneStrategy strategy,
                  String backendArtifactId, String... extraDeclineFragments) {
        this(mode, tag, tag, coverageEngineName, laneClassName, backendClassName, segmentDeclineRegex, strategy,
                backendArtifactId, extraDeclineFragments);
    }

    LaneUnderTest(GraphExecutionMode mode, String tag, String segmentBackend, String coverageEngineName,
                  String laneClassName, String backendClassName, String segmentDeclineRegex,
                  RanInLaneStrategy strategy, String backendArtifactId, String... extraDeclineFragments) {
        this.mode = mode;
        this.tag = tag;
        this.segmentBackend = segmentBackend;
        this.coverageEngineName = coverageEngineName;
        this.laneClassName = laneClassName;
        this.backendClassName = backendClassName;
        this.segmentDeclineRegex = segmentDeclineRegex;
        this.strategy = strategy;
        this.backendArtifactId = backendArtifactId;
        this.extraDeclineFragments = extraDeclineFragments;
    }

    /**
     * The lanes {@link KernelExprLaneDtypeParityTest}'s hand-written {@code LaneOp}/{@code IntOp}
     * catalogs were authored against: the two CUDA JIT lanes, whose operand sweeps compare against
     * eager native CUDA under a forced {@link #mode}. Every case there is held to the lane's live
     * {@link #coverageVerdict} for its row, so the catalog carries no per-lane expectation of its
     * own; every other lane is exercised by the catalog-driven {@link KernelSpecLaneRowParityTest},
     * which sources its rows from the live COVERAGE report instead of a hand list.
     */
    static LaneUnderTest[] legacyHandListLanes() {
        return new LaneUnderTest[] {NVRTC, PTX};
    }

    /**
     * Whether a segment {@code DspHandle.segmentCompiledBackend(i)} reports as {@code compiledBackend}
     * was compiled by this lane: it carries this lane's {@link #segmentBackend}.
     */
    boolean ownsCompiledSegment(String compiledBackend) {
        return compiledBackend != null && compiledBackend.contains(segmentBackend);
    }

    /**
     * The lane that compiled a segment {@code DspHandle.segmentCompiledBackend(i)} reports as {@code compiledBackend}
     * ({@link #ownsCompiledSegment}), or {@code null} when no lane did (a {@code FunctionalReplay} segment: native ran
     * it). FAILS when more than one lane's {@link #segmentBackend} names it, since the owner is then not determined.
     */
    public static LaneUnderTest owningLane(String compiledBackend) {
        LaneUnderTest owner = null;
        for (LaneUnderTest lane : values()) {
            if (!lane.ownsCompiledSegment(compiledBackend)) continue;
            if (owner != null) {
                throw new AssertionError("segment backend '" + compiledBackend + "' is named by both " + owner.name()
                        + " and " + lane.name());
            }
            owner = lane;
        }
        return owner;
    }

    /** {@link #coverageEngineName}, the table's engine spelling, for a harness outside this package (the
     *  {@code engine} argument of {@link KernelCatalogComparison#assertFoldMatchesNative}). */
    public String engineName() {
        return coverageEngineName;
    }

    // Whether a lane exists is fixed for the process (lane tables register statically), so it is
    // answered once per lane, never per case.
    private static final Map<LaneUnderTest, Boolean> AVAILABLE = new ConcurrentHashMap<>();

    boolean available() {
        return AVAILABLE.computeIfAbsent(this, LaneUnderTest::probeAvailable);
    }

    /**
     * The {@code Nd4jBackend#getBackendId()} of {@link #backendArtifactId}: the artifact name without its
     * {@code nd4j-} prefix, and without the toolkit version for a versioned CUDA artifact (JCublasBackend answers
     * "cuda", CpuBackend "native", VulkanBackend "vulkan", LevelZeroBackend "levelzero", JTpuBackend "tpu",
     * HexagonBackend "hexagon").
     */
    String backendId() {
        String id = backendArtifactId.startsWith("nd4j-") ? backendArtifactId.substring("nd4j-".length()) : backendArtifactId;
        return id.startsWith("cuda") ? "cuda" : id;
    }

    /** Whether this JVM's batch is this lane's own backend batch: gated on the backend, which is set once at init,
     *  never on an executioner's class name (the DeviceAwareOpExecutioner wrapper renames it). */
    boolean ownBackendBatch() {
        return backendId().equals(Nd4j.getBackend().getBackendId()) && hostCarriesLane();
    }

    /**
     * Whether the build of {@link #backendArtifactId} for this JVM's host platform (JavaCPP's {@link Loader#getPlatform()},
     * the classifier whose native library this JVM loads) carries this lane at all. Lanes whose admission is a target
     * platform rather than an artifact: ARM Compute links only into an AArch64 target (libnd4j cmake/Dependencies.cmake
     * setup_armcompute: the linux-aarch64 package, or the Tensor G3 Android AArch64 DSO), and HAVE_NNAPI is on only for
     * an Android target (cmake/Options.cmake). On such a host a missing lane is a gap in its own batch; on any other
     * host the artifact can never hold it. Every other lane is carried wherever its artifact is.
     */
    boolean hostCarriesLane() {
        String platform = Loader.getPlatform();
        switch (this) {
            case ARM_ACL:
                return platform.endsWith("-arm64");
            case ANDROID_NNAPI:
                return platform.startsWith("android-");
            default:
                return true;
        }
    }

    /**
     * The gate of a case that runs (executes or compiles on) this lane. In the lane's own backend batch, a lane that
     * is unavailable or cannot execute ({@link #executionRefusal()}) FAILS: a required lane missing from its own
     * artifact is a gap, never a skip. In any other batch the case is skipped with {@link #assumptionMessage()} (or
     * the refusal).
     */
    void requireRunnable() {
        String refusal = runRefusal();
        if (!admittedHere(refusal)) assumeTrue(false, refusal);
    }

    /**
     * The gate of a case that only reads this lane's catalog (its coverage census, admission verdicts, descriptors)
     * and never executes or compiles on it. {@link #executionRefusal()} does not apply: an export-only lane's tables
     * are its catalog, so refusing them would drop real coverage. An unavailable lane still FAILS in its own batch and
     * is skipped elsewhere, as for {@link #requireRunnable()}.
     */
    void requireCatalog() {
        String refusal = available() ? null : assumptionMessage();
        if (!admittedHere(refusal)) assumeTrue(false, refusal);
    }

    /**
     * {@link #requireRunnable()} for a case that walks several lanes in one test: {@code true} when this lane runs
     * here; {@code false} (skip this lane, keep walking the others) when it cannot and this is not its own batch. In
     * its own batch a lane that cannot run FAILS. An assumption inside such a loop would instead abort every lane
     * after the first one this batch does not carry.
     */
    boolean runnableHere() {
        return admittedHere(runRefusal());
    }

    /** Why this lane cannot execute here ({@link #assumptionMessage()} or {@link #executionRefusal()}), or null. */
    private String runRefusal() {
        return available() ? executionRefusal() : assumptionMessage();
    }

    /** {@code true} for no refusal; FAILS on a refusal in the lane's own backend batch; {@code false} elsewhere. */
    private boolean admittedHere(String refusal) {
        if (refusal == null) return true;
        if (ownBackendBatch())
            fail("lane " + name() + " cannot run in its own backend batch (" + backendArtifactId + "): " + refusal);
        return false;
    }

    // Whether an available lane can execute is fixed for the process (the catalog is compile-time, a backend's
    // availability self-check runs once), so it is answered once per lane; "" means it can.
    private static final Map<LaneUnderTest, String> EXECUTION_REFUSAL = new ConcurrentHashMap<>();

    /** The prefix of every {@link #executionRefusal()}: the lane is present but untested here (ADR-0151's tally). */
    static final String ADMITTED_UNTESTED = "ADMITTED_UNTESTED: lane present, runtime not runnable on this host: ";

    /**
     * Why an {@link #available()} lane cannot execute a forced plan in this JVM, or {@code null} when it can. The one
     * runnability predicate of every execution-based test: the lane's tables registered ({@link #available()}) AND a
     * row of this artifact's compiled-in graph-backend catalog belongs to the lane ({@link #ownsCompiledSegment} of the
     * row's name, {@code graphBackendCatalogEntries}) AND that backend's {@code isAvailable()} holds on this host
     * ({@code NativeOps#graphBackendAvailabilityReport}). Lane tables can register without the backend: HEXAGON's
     * register on every CPU artifact as the AOT export lane while its graph backend compiles only under
     * {@code HAVE_HEXAGON_MLIR}. LEVEL_ZERO has no catalog backend (its replay handle executes the lane); its own
     * device report states whether the lane is executable. A refusal starts with {@link #ADMITTED_UNTESTED}, so a
     * case it skips is reported as admitted-but-untested, never as a status-50 failure. Coverage and inventory tests
     * read {@link #available()} and never ask here.
     */
    String executionRefusal() {
        final String refusal = EXECUTION_REFUSAL.computeIfAbsent(this, LaneUnderTest::probeExecutionRefusal);
        return refusal.isEmpty() ? null : refusal;
    }

    /** Whether this lane is available AND executes here ({@link #executionRefusal()} is null); never fails. */
    boolean executable() {
        return available() && executionRefusal() == null;
    }

    private String probeExecutionRefusal() {
        if (this == LEVEL_ZERO) {
            final String report = Nd4j.getNativeOps().levelZeroDeviceProfileReport();
            if (report.startsWith("levelzero=compiled device=admitted") && report.contains("replayLane=executable"))
                return "";
            return ADMITTED_UNTESTED + "the Level Zero replay lane is not executable: " + report;
        }
        final String report = Nd4j.getNativeOps().graphBackendAvailabilityReport();
        if (report.startsWith("GRAPH_BACKEND_REPORT_ERROR")) fail(report);
        final List<String> owned = new ArrayList<>();
        for (String line : report.split("\n")) {
            final String[] fields = line.split("\t");
            if (fields.length != 3 || !"GRAPH_BACKEND".equals(fields[0]) || !ownsCompiledSegment(fields[1])) continue;
            if ("1".equals(fields[2])) return "";
            owned.add(fields[1]);
        }
        if (owned.isEmpty()) {
            return ADMITTED_UNTESTED + "this artifact compiles no graph backend for lane " + name() + " (its tables "
                    + "registered; compiled-in graph backends: " + Nd4j.getEnvironment().compiledInGraphBackends() + ")";
        }
        return ADMITTED_UNTESTED + "lane " + name() + "'s graph backend " + owned
                + " is compiled in but reports isAvailable()=false on this host";
    }

    private boolean probeAvailable() {
        switch (this) {
            case NVRTC:
            case PTX:
                // NVRTC/PTX are genuinely CUDA-only JIT technologies (the CUDA Runtime
                // Compiler and a hand-written PTX template), unlike Triton below.
                return Nd4j.backends().isCudaAvailable();
            case TRITON:
                // Triton is multi-backend, not CUDA-only: isTritonAvailable() (backed by
                // TritonGraphBackend::isAvailable() on CUDA and TritonCpuGraphBackend's
                // self-check on CPU) is the gate, never isCudaAvailable(). The Vulkan backend
                // answers it true for its own MLIR/SPIR-V compiler (NativeOps_dsp_runtime.cpp) and
                // services a forced TRITON segment with its catalog VulkanGraphBackend (it resolves
                // GEM_TRITON) -- that is the
                // VULKAN lane, which registers no "triton" lane tables; as for MLX, the tables this
                // artifact registered (inventoryListsLane) decide whether this lane exists.
                return Nd4j.getNativeOps().isTritonAvailable() && inventoryListsLane(coverageEngineName);
            case MLX:
                // MLX is multi-backend like Triton (its CPU backend on a CPU artifact, its CUDA backend on a
                // CUDA artifact): the mlx tables this artifact registered (HAVE_MLX) decide whether the lane
                // exists, never isCudaAvailable().
                return inventoryListsLane(coverageEngineName);
            case ARM_ACL:
                return !Nd4j.backends().isCudaAvailable()
                        && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ARMCOMPUTE");
            case ANDROID_NNAPI:
                return !Nd4j.backends().isCudaAvailable()
                        && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_NNAPI");
            case ONEDNN_GRAPH:
                return !Nd4j.backends().isCudaAvailable()
                        && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN");
            case CPU_MLIR:
            case OPENVINO:
                // As for MLX and Triton, the lane tables this artifact registered decide whether the lane
                // exists: a non-CUDA artifact need not carry them (the Vulkan artifact registers no
                // cpu_mlir tables), and a lane reported available without them makes every lane-scoped
                // source demand coverage rows the artifact cannot produce.
                return !Nd4j.backends().isCudaAvailable() && inventoryListsLane(coverageEngineName);
            case VULKAN:
                return Nd4j.getExecutioner().type() == OpExecutioner.ExecutionerType.VULKAN;
            case LEVEL_ZERO:
                // The artifact carries the lane where its tables registered (LevelZeroLaneTables
                // under kEngineLevelZero); the device being admitted AND the replay lane being
                // executable is the tests' own assumption (levelZeroDeviceProfileReport), not the
                // lane's existence.
                return inventoryListsLane(coverageEngineName);
            case HEXAGON:
                // The artifact-export lane's tables register on every non-CUDA/non-Vulkan artifact
                // (HexagonLaneTables.cpp's own gate); whether the hexagon-mlir runtime is ready is
                // HexagonBackend.canRun()'s business, checked by the tests that need a device.
                return !Nd4j.backends().isCudaAvailable()
                        && Nd4j.getExecutioner().type() != OpExecutioner.ExecutionerType.VULKAN
                        && inventoryListsLane(coverageEngineName);
            case TPU:
                // The lane exists where nd4j-tpu has an execution target -- a TPU, or the PJRT CPU oracle
                // (-Dnd4j.environment.pjrtCpuPlugin) -- and is the primary executioner. A TPU-only JVM with
                // neither cannot initialize Nd4j at all, so the backend is asked before Nd4j is touched.
                return PjrtCpuOracle.tpuLaneAvailable();
            default:
                return false;
        }
    }

    /**
     * Applies the process-wide environment this lane needs before its emitters can be reached for
     * every section type the coverage registry says it EMITs, and returns the restorer. Triton's
     * section router ({@code SectionTypeConfig.h}'s {@code shouldStayNativeOrdered}) compiles only
     * ELEMENTWISE, IDENTITY and RECURRENT_SCAN sections unless {@code tritonCompileAll} is on; a
     * REDUCTION, NORM, or other section otherwise runs native ordered and never reaches the Triton
     * emitter under test. {@code tritonCompileAll} alone does not reach every category:
     * {@code TritonCompileScope.cpp}'s {@code tritonCategoryAlwaysNativeOrdered} keeps
     * CONSTANT_GENERATION, SHAPE_MANIPULATION and layout DATA_MOVEMENT native-ordered unless the
     * category is named in {@code tritonIncludeTypes}, and a non-empty include list restricts every
     * unlisted non-per-element category. The include list is therefore every category the live
     * catalog names ({@code category=} in {@code kernelSpecCatalogInventoryReport()}'s index rows), so no
     * category the registry can row is scoped out and none is hardcoded here. Every other lane's
     * admission is already fully determined by its mode or pin.
     */
    Runnable applyEnvironment() {
        if (this != TRITON) return () -> { };
        Environment env = Nd4j.getEnvironment();
        boolean previousCompileAll = env.tritonCompileAll();
        String previousIncludeTypes = env.tritonIncludeTypes();
        env.setTritonCompileAll(true);
        env.setTritonIncludeTypes(catalogCategoryNames());
        return () -> {
            env.setTritonCompileAll(previousCompileAll);
            env.setTritonIncludeTypes(previousIncludeTypes);
        };
    }

    // The catalog inventory (kernelSpecCatalogInventoryReport): the registry's index rows and the
    // lane tables' own lines (COVERAGE_TABLE_LANES, COVERAGE_TENSOR_OP), read off the registry and
    // the tables with no admission and no emission. Which lanes registered tables, a row's
    // category and a lane's tensor-token translation are facts of the compiled artifact, the same
    // under every dispatch epoch, so it is read once per JVM. kernelSpecCatalogReport() prints
    // the same lines but only after a whole coverage census (minutes), and a case that has just
    // changed tritonIncludeTypes would ask for that census under its own new compile scope.
    private static volatile String catalogInventory;

    private static String catalogInventory() {
        String inventory = catalogInventory;
        if (inventory == null) {
            inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
            assertTrue(inventory != null && !inventory.isEmpty(), "kernelSpecCatalogInventoryReport() returned nothing");
            // The native entry reports its own failure as text; without this it reads as a missing line.
            assertFalse(inventory.startsWith("CATALOG_INVENTORY_ERROR"), inventory);
            catalogInventory = inventory;
        }
        return inventory;
    }

    private static final Pattern COVERAGE_TABLE_LANES = Pattern.compile("^COVERAGE_TABLE_LANES (.*)$", Pattern.MULTILINE);

    /** Whether {@code engine} registered lane tables in this artifact: the inventory's {@code
     *  COVERAGE_TABLE_LANES <engine>,...} line, the set of lanes the coverage census sweeps. */
    private static boolean inventoryListsLane(String engine) {
        Matcher m = COVERAGE_TABLE_LANES.matcher(catalogInventory());
        assertTrue(m.find(), "kernelSpecCatalogInventoryReport() carries no COVERAGE_TABLE_LANES line");
        return Arrays.asList(m.group(1).trim().split(",")).contains(engine);
    }

    private static final Pattern CATALOG_CATEGORY = Pattern.compile(" category=([A-Z_]+)");

    private static volatile String catalogCategories;

    /** Comma-joined distinct {@code KernelCategory} names the catalog inventory's index rows carry. */
    private static String catalogCategoryNames() {
        String joined = catalogCategories;
        if (joined == null) {
            Set<String> names = new TreeSet<>();
            Matcher m = CATALOG_CATEGORY.matcher(catalogInventory());
            while (m.find()) names.add(m.group(1));
            assertFalse(names.isEmpty(), "kernelSpecCatalogInventoryReport() names no row category");
            joined = String.join(",", names);
            catalogCategories = joined;
        }
        return joined;
    }

    /** The {@code GraphBackend::name()} an {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} lane is
     *  selected by in a plan's backend priority and segment pins; {@code null} for a lane its
     *  {@link #mode} already selects. */
    String segmentBackendName() {
        switch (this) {
            case CPU_MLIR:
                return "MLIR CPU JIT";
            case OPENVINO:
                return "OpenVINO";
            case ARM_ACL:
                return "ARM ACL";
            case ANDROID_NNAPI:
                return "Android NNAPI";
            default:
                return null;
        }
    }

    /**
     * What {@link #pinBeforeFirstCompile} set for one case: the routing keys it pinned and how to restore the
     * previous rule text. {@link #close} restores it and throws no checked exception.
     */
    static final class LanePin implements AutoCloseable {
        private final LaneUnderTest lane;
        private final List<String> keys;
        private final Runnable restore;
        // A forced lane's EXCLUSIVE pin (pinBeforeFirstCompile): the census does not decline the cell, so the lane must
        // lower it.
        private final boolean admittedOnForcedLane;

        private LanePin(LaneUnderTest lane, List<String> keys, Runnable restore) {
            this(lane, keys, restore, false);
        }

        private LanePin(LaneUnderTest lane, List<String> keys, Runnable restore, boolean admittedOnForcedLane) {
            this.lane = lane;
            this.keys = keys;
            this.restore = restore;
            this.admittedOnForcedLane = admittedOnForcedLane;
        }

        /**
         * A call that failed under this pin, attributed: when the failure's message chain names the pinned rule of an
         * op other than {@code rowOpKey} (ADR-0167's fail-closed text names the rule "key=backend"), the red is that
         * op's on this lane -- a HARNESS op's, never the row's, when a row op is given; null when the caller has no
         * row op -- and is thrown as an AssertionError saying so. Every other failure is returned unchanged for the
         * caller to rethrow.
         */
        RuntimeException attributed(RuntimeException failure, String rowOpKey, String context) {
            for (Throwable t = failure; t != null; t = t.getCause()) {
                String message = t.getMessage();
                if (message == null) continue;
                for (String key : keys) {
                    if (!key.equals(rowOpKey) && message.contains(key + "=")) {
                        String who = rowOpKey == null ? "op " + key : "HARNESS op " + key + " (not row op " + rowOpKey + ")";
                        throw new AssertionError(context + ": " + who + " failed on lane " + lane.name()
                                + " under its pin: " + message, failure);
                    }
                }
            }
            // A lane that lowers every range failing closed on a cell its census admits is a contradiction between the
            // census and the lane's admission of this call, never routing.
            if (admittedOnForcedLane && lane.requiresCompleteLowering()) {
                for (Throwable t = failure; t != null; t = t.getCause()) {
                    String message = t.getMessage();
                    if (message != null && message.contains("complete graph lowering required"))
                        throw new AssertionError(context + ": lane " + lane.name() + " failed closed for want of a "
                                + "lowering although its census admits the cell: " + message, failure);
                }
            }
            return failure;
        }

        @Override
        public void close() {
            restore.run();
        }
    }

    /**
     * Pins this lane for the plan's FIRST, compiling execution, so no other backend's admission (and the ADR-0141
     * emission probe behind it) ever runs on, or decides, a case pinned to this lane. A forced-mode lane is already
     * selected by {@link #mode}: its pin is a no-op. An {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} lane gets,
     * before the first {@code sd.output(...)}:
     * <ul>
     *   <li>the plan priority naming its backend ({@link DspHandle#setBackendPriority}, which works before the first
     *       output), so an explicit-only backend such as "MLIR CPU JIT" is in the candidate chain;</li>
     *   <li>an exclusive {@code nd4j.dsp.opBackendPriority} rule naming only its backend for EVERY op of the graph --
     *       the row op and the harness ops around it -- so each slot is a pinned slot: buildSegments narrows the
     *       admission question to this backend alone, and a slot it cannot realize fails closed naming the rule.</li>
     * </ul>
     * {@link #selectForPlan} still runs after the first call, as the decline proof. Close the pin (the caller's
     * finally) to restore the previous rule text.
     */
    LanePin pinBeforeFirstCompile(SameDiff sd, String context) {
        if (strategy != RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT)
            return new LanePin(this, new ArrayList<>(), () -> { }, true);
        return pinOpsToBackend(sd, segmentBackendName(), context);
    }

    /**
     * Pins every op in {@code sd} to {@code backend} via ADR-0167 {@code nd4j.dsp.opBackendPriority} and
     * {@link DspHandle#setBackendPriority} while staying in {@link GraphExecutionMode#AUTO}. Useful for
     * AUTO-mode parity tests that need a backend's default compile-scope floor lifted without forcing a
     * non-AUTO execution mode.
     */
    LanePin pinOpsToBackend(SameDiff sd, String backend, String context) {
        Set<String> keys = new LinkedHashSet<>();
        for (DifferentialFunction op : sd.ops()) keys.add(routingKeyOf(op, context));
        assertFalse(keys.isEmpty(), context + ": lane " + name() + " has no op to pin");
        List<String> own = new ArrayList<>();
        for (String key : keys) own.add(key + "=" + backend);
        return composePin(sd, backend, keys, own);
    }

    /**
     * Names {@code backend} in the plan's priority and composes {@code own} (ADR-0167 rule fragments) AHEAD of the rules
     * already in force -- another live plan's pin, a test's own rule -- never replacing them: RoutingPolicy::resolve
     * takes the first rule of the highest specificity, so the newest pin wins a shared key and every other pin still
     * holds for its own plan. The pin's close() removes exactly {@code own} from the text in force at that moment
     * ({@link #withoutRules}), so pins may close in any order.
     */
    LanePin composePin(SameDiff sd, String backend, Set<String> keys, List<String> own) {
        Environment env = Nd4j.getEnvironment();
        String previous = env.dspOpBackendPriority();
        sd.dsp().setBackendPriority(backend);
        String rules = String.join(";", own);
        env.setDspOpBackendPriority(previous == null || previous.trim().isEmpty() ? rules : rules + ";" + previous);
        return new LanePin(this, new ArrayList<>(keys),
                () -> env.setDspOpBackendPriority(withoutRules(env.dspOpBackendPriority(), own)));
    }

    /**
     * {@code text} (';'-separated ADR-0167 rules) without ONE occurrence of each rule of {@code own}, every other rule
     * kept in its order: what a closing pin leaves in force, whichever pins opened or closed since it was set. A rule of
     * {@code own} that is no longer in force fails: something replaced the rule text under a live pin.
     */
    static String withoutRules(String text, List<String> own) {
        List<String> remaining = new ArrayList<>();
        if (text != null)
            for (String rule : text.split(";"))
                if (!rule.trim().isEmpty()) remaining.add(rule.trim());
        for (String rule : own)
            assertTrue(remaining.remove(rule), "LanePin.close: rule '" + rule + "' is no longer in force (" + text
                    + "): something replaced the pinned rule text under a live pin");
        return String.join(";", remaining);
    }

    /** The ADR-0167 routing key of a declarable op named {@code opName}: {@code declarable/<opName>}. */
    static String declarableRoutingKey(String opName) {
        return "declarable/" + opName;
    }

    /**
     * The ADR-0167 routing key a graph op's slot resolves: {@code declarable/<opName>} for a custom op, else
     * {@code legacy/<FAMILY>/<opNum>} with the native family string ({@link #nativeLegacyFamily}). An op with neither
     * fails here rather than being left unpinned.
     */
    static String routingKeyOf(DifferentialFunction op, String context) {
        if (op instanceof CustomOp) return declarableRoutingKey(op.opName());
        if (op instanceof Op) {
            LegacyOpIdentity.Identity identity = LegacyOpIdentity.classify((Op) op);
            if (!identity.isLegacy())
                throw new IllegalStateException(context + ": legacy op " + op.getOwnName() + " ("
                        + op.getClass().getSimpleName() + ") has no LegacyOpIdentity wire identity, so it has no "
                        + "ADR-0167 routing key to pin");
            return "legacy/" + nativeLegacyFamily(identity.legacyOpType, op, context) + "/" + identity.legacyOpNum;
        }
        throw new IllegalStateException(context + ": op " + op.getOwnName() + " (" + op.getClass().getSimpleName()
                + ") is neither a custom op nor a legacy op, so it has no ADR-0167 routing key to pin");
    }

    /**
     * The native legacy family string of a {@link LegacyOpIdentity} wire code: the {@code #family} of
     * {@code SD_COVERAGE_LEGACY} (KernelLaneCoverage.cpp:624-645). The code comes from
     * {@link LegacyOpIdentity#classify}, the classifier the compiled slot's identity uses, never from the Java
     * {@link Op.Type}: a two-input TRANSFORM_SAME/TRANSFORM_ANY op (RemainderOp, Set, PowPairwise) executes as
     * PAIRWISE although its Java type says otherwise.
     */
    private static String nativeLegacyFamily(int legacyOpType, DifferentialFunction op, String context) {
        switch (legacyOpType) {
            case DynamicShapeSlot.LEGACY_TRANSFORM_SAME: return "TRANSFORM_SAME";
            case DynamicShapeSlot.LEGACY_TRANSFORM_STRICT: return "TRANSFORM_STRICT";
            case DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT: return "TRANSFORM_FLOAT";
            case DynamicShapeSlot.LEGACY_TRANSFORM_BOOL: return "TRANSFORM_BOOL";
            case DynamicShapeSlot.LEGACY_TRANSFORM_ANY: return "TRANSFORM_ANY";
            case DynamicShapeSlot.LEGACY_SCALAR: return "SCALAR";
            case DynamicShapeSlot.LEGACY_SCALAR_BOOL: return "SCALAR_BOOL";
            case DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM: return "PAIRWISE";
            case DynamicShapeSlot.LEGACY_PAIRWISE_BOOL: return "PAIRWISE_BOOL";
            case DynamicShapeSlot.LEGACY_BROADCAST: return "BROADCAST";
            case DynamicShapeSlot.LEGACY_BROADCAST_BOOL: return "BROADCAST_BOOL";
            case DynamicShapeSlot.LEGACY_REDUCE_SAME: return "REDUCE_SAME";
            case DynamicShapeSlot.LEGACY_REDUCE_FLOAT: return "REDUCE_FLOAT";
            case DynamicShapeSlot.LEGACY_REDUCE_BOOL: return "REDUCE_BOOL";
            case DynamicShapeSlot.LEGACY_REDUCE_LONG: return "REDUCE_LONG";
            case DynamicShapeSlot.LEGACY_REDUCE_3: return "REDUCE3";
            case DynamicShapeSlot.LEGACY_STATS: return "STATS";
            case DynamicShapeSlot.LEGACY_INDEX_REDUCE: return "INDEX_REDUCE";
            case DynamicShapeSlot.LEGACY_RANDOM: return "RANDOM";
            default:
                throw new IllegalStateException(context + ": legacy op " + op.getOwnName() + " has legacy wire code "
                        + legacyOpType + ", which names no native legacy family");
        }
    }

    /**
     * Selects this lane for a plan after the plan's first, compiling execution. A forced-mode lane
     * is already selected by {@link #mode}. AUTO is not exclusive, and "MLIR CPU JIT" is
     * explicit-only -- it enters a plan's candidates only when the plan's priority names it
     * ({@code NativeDynamicShapePlan_segments.cpp}) -- so an
     * {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} lane is named in the plan's priority and
     * every segment is pinned to it, the way {@code CpuMlirKernelExprLaneParityTest} and
     * {@code DspOpenVinoIntegerPrecisionTest} select their lanes.
     *
     * @return the lane's own reason for each segment it does not admit (the pin's
     *         {@code IllegalStateException}); such a segment keeps AUTO's choice. Empty when every
     *         segment was pinned -- callers decide whether a decline is legitimate.
     */
    List<String> selectForPlan(DspHandle handle, String context) {
        List<String> declines = new ArrayList<>();
        if (strategy != RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) return declines;
        String backend = segmentBackendName();
        DspPlanCompilation.requireCompiled(handle, context);
        handle.setBackendPriority(backend);
        assertTrue(handle.availableBackends().contains(backend),
                context + ": lane " + name() + " (" + backend + ") is unavailable: " + handle.availableBackends());
        for (int i = 0; i < handle.numSegments(); i++) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), i, backend);
            } catch (IllegalStateException declined) {
                declines.add("segment " + i + ": " + declined.getMessage());
                continue;
            }
            handle.invalidateSegmentCache(i);
        }
        return declines;
    }

    /**
     * Runs {@code call} once so the plan compiles, selects this lane for it ({@link #selectForPlan}),
     * then repeats {@code call} until every segment's compiled lane executed post-freeze
     * ({@link DspPlanCompilation#executeUntilLaneExecuted}) and returns that call's result -- the
     * lane's own output, never the warm-up's. Fails when the lane declines a segment; a test that
     * expects a decline calls {@link #selectForPlan} itself.
     */
    <T> T executeInLane(SameDiff sd, Supplier<T> call, String context) {
        // Pinned before the first, compiling call (pinBeforeFirstCompile): no other backend's admission or
        // emission probe runs on, or decides, this lane's case.
        try (LanePin pin = pinBeforeFirstCompile(sd, context)) {
            try {
                call.get();
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, null, context);
            }
            DspHandle handle = sd.dsp();
            List<String> declines = selectForPlan(handle, context);
            assertTrue(declines.isEmpty(), context + ": lane " + name() + " declined a pinned segment: " + declines);
            return DspPlanCompilation.executeUntilLaneExecuted(handle, call, context);
        }
    }

    /** This lane's ADR-0141 coverage verdict ({@code EMIT}, {@code SUPPLY} or {@code DECLINE}) for
     *  KernelSpec {@code row} probed at {@code dtype}, read from the live coverage census via
     *  {@link KernelSpecContract#coverage} (the structured JSON sibling of
     *  {@code kernelSpecCatalogReport()}'s own {@code COVERAGE} lines -- same admission
     *  predicate, no more regex-scraping here); {@code DECLINE} when the census has no such
     *  cell. */
    String coverageVerdict(String row, DataType dtype) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, coverageEngineName, dtype);
        return cell == null ? "DECLINE" : cell.getVerdict();
    }

    /** Whether the coverage census carries a cell for {@code row} at {@code dtype} on this lane: the cell
     *  {@link #coverageVerdict} and {@link #coverageCause} read. A label the census does not resolve (no cell) reads
     *  as {@code DECLINE} there, so a witness whose subject is that cell's verdict asserts this first. */
    boolean hasCoverageCell(String row, DataType dtype) {
        return KernelSpecContract.coverage(row, coverageEngineName, dtype) != null;
    }

    /** Whether this lane takes {@code row} at {@code dtype}: its coverage verdict is
     *  {@code CENTRAL_TYPED_ADMISSION}, the lane's own compiled emission. Under every other verdict
     *  (a decline, a native supply, no cell) the call runs the native op, which is the op's ordinary
     *  execution and carries no lane assertion (ADR-0168 section 8): a caller holding a lane to its
     *  output returns when this is false. */
    boolean takes(String row, DataType dtype) {
        return "CENTRAL_TYPED_ADMISSION".equals(coverageVerdict(row, dtype));
    }

    /**
     * The PREFERRED pin, for a cell the CENTRAL coverage census does not admit (verdict {@code DECLINE}, or no cell),
     * set before the plan's first, compiling call: the plan priority names this lane's backend, and every op of the
     * graph gets the ADR-0167 rule {@code key=<backend>,native}. The rule lists a graph backend ahead of {@code native},
     * so each slot is offered to this lane ALONE ({@code applyGraphLaneRoutingPolicy}) -- no other backend's admission
     * or emission probe runs on, or decides, the case -- and a slot the lane declines runs native, which is a legitimate
     * choice for a non-admitted cell (an ordered preference is not exclusive: RoutingPolicySegmentHelpers.h). A cell the
     * census admits takes the EXCLUSIVE {@link #pinBeforeFirstCompile} instead, whose rule excludes native: a decline
     * there is a defect, never routing, so this method refuses such a cell. {@link #selectForPlan} still runs after the
     * first call as the decline proof. A forced-mode lane is already selected by {@link #mode}: its pin is a no-op.
     * Close the pin (the caller's finally) to restore the previous rule text.
     */
    LanePin preferBeforeFirstCompile(SameDiff sd, String row, DataType dtype, String context) {
        String verdict = coverageVerdict(row, dtype);
        assertEquals("DECLINE", verdict, context + ": lane " + name() + " admits " + row + " at " + dtype + " ("
                + verdict + ": " + coverageCause(row, dtype) + "), so it takes the EXCLUSIVE pin "
                + "(pinBeforeFirstCompile): a decline on an admitted cell is a defect, never routing");
        return preferredPin(sd, context);
    }

    /**
     * The PREFERRED pin itself ({@code key=<backend>,native} for every op of the graph, composed by {@link #composePin}),
     * once the caller has established that the cell is a {@code DECLINE}. A forced-mode lane's pin is a no-op.
     */
    LanePin preferredPin(SameDiff sd, String context) {
        if (strategy != RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) return new LanePin(this, new ArrayList<>(), () -> { });
        String backend = segmentBackendName();
        Set<String> keys = new LinkedHashSet<>();
        for (DifferentialFunction op : sd.ops()) keys.add(routingKeyOf(op, context));
        assertFalse(keys.isEmpty(), context + ": lane " + name() + " has no op to prefer");
        List<String> own = new ArrayList<>();
        for (String key : keys) own.add(key + "=" + backend + ",native");
        return composePin(sd, backend, keys, own);
    }

    /**
     * The pin the CENTRAL coverage verdict of {@code row} at {@code dtype} calls for, set before the first, compiling
     * call: PREFERRED ({@link #preferBeforeFirstCompile}) for a {@code DECLINE} cell, whose decline is routing and runs
     * native; EXCLUSIVE ({@link #pinBeforeFirstCompile}) for every other verdict, where the lane takes the cell and a
     * decline fails closed naming its rule. Never a test's local belief that a decline is expected.
     */
    LanePin pinForVerdict(SameDiff sd, String row, DataType dtype, String context) {
        return "DECLINE".equals(coverageVerdict(row, dtype)) ? preferBeforeFirstCompile(sd, row, dtype, context)
                : pinBeforeFirstCompile(sd, context);
    }

    /**
     * Whether this lane's forced {@link #mode} requires complete graph lowering. Its backend's planning policy sets
     * {@code requiresCompleteLowering} for exactly that mode ({@code OneDnnGraphBackend.h} under {@code GEM_ONEDNN},
     * {@code TpuGraphBackend.cpp} under {@code GEM_TPU}, {@code HexagonGraphBackend.cpp} under {@code GEM_HEXAGON}), so
     * a range the lane admits none of never runs native: the plan fails with status 50, "complete graph lowering
     * required" ({@code NativeDynamicShapePlan.cpp}'s rejectUnloweredExecution). Every other lane's mode runs a
     * declined slot as a native range.
     */
    boolean requiresCompleteLowering() {
        // Held to the native planning policies by assertCompleteLoweringAgreesWithNative.
        switch (this) {
            case ONEDNN_GRAPH:
            case TPU:
            case HEXAGON:
                return true;
            default:
                return false;
        }
    }

    /** The {@code GraphBackend::name()} a lane that requires complete lowering quotes its slot rejections under. */
    /**
     * Holds {@link #requiresCompleteLowering} to native: the plan's graph backends report their planning policy's
     * {@code requiresCompleteLowering} under the plan's execution mode ({@code getPlanAvailableBackends}), and this
     * lane requires complete lowering exactly when one of them does. A backend that starts or stops requiring it
     * reds every case of its lane here instead of silently changing what a DECLINE cell means.
     */
    void assertCompleteLoweringAgreesWithNative(DspHandle handle, String context) {
        List<String> requiring = new ArrayList<>();
        for (BackendPlanManager.BackendInfo info : BackendPlanManager.getAvailableBackends(handle.getNativePlanHandle())) {
            if (info.requiresCompleteLowering) requiring.add(info.name);
        }
        assertEquals(requiresCompleteLowering(), !requiring.isEmpty(), context + ": lane " + name() + " under mode "
                + mode + ": LaneUnderTest says requiresCompleteLowering=" + requiresCompleteLowering()
                + ", the plan's backends requiring it are " + requiring + " (" + handle.availableBackends() + ")");
    }

    private String completeLoweringBackendName() {
        switch (this) {
            case ONEDNN_GRAPH:
                return "OneDNN Graph";
            case TPU:
                return "TPU StableHLO";
            case HEXAGON:
                return "Hexagon MLIR";
            default:
                throw new IllegalStateException("lane " + name() + " does not require complete lowering");
        }
    }

    /**
     * Whether the census DECLINE of {@code row} at {@code dtype} (or the absence of a cell) fails the plan closed on this
     * lane rather than running the native op: the lane's mode {@link #requiresCompleteLowering}. Such a case is held to
     * {@link #assertDeclineFailsClosed}, never to native parity; when the lane gains the cell the verdict flips and the
     * case asserts parity again.
     */
    boolean declineFailsClosed(String row, DataType dtype) {
        return requiresCompleteLowering() && "DECLINE".equals(coverageVerdict(row, dtype));
    }

    /**
     * Holds a {@link #declineFailsClosed} case to its loud outcome. {@code call}, the plan's first, compiling execution,
     * must fail for want of a lowering ("complete graph lowering required", "no_backend_admitted_segment"), and the
     * failure must quote this lane's own, non-empty decline of slot op {@code opName} ("op '<opName>' <backend>:
     * <reason>", segmentUncapturableReason). The reason is not held to the census detail: the census decides the cell at
     * the row's sample call, and the real call may decline for a further reason of its own (a strict-prefix read of a
     * longer operand), so the message names both and pins neither. Nothing ran, so no output is compared.
     */
    void assertDeclineFailsClosed(SameDiff sd, Supplier<?> call, String row, DataType dtype, String opName,
                                  String context) {
        assertTrue(declineFailsClosed(row, dtype), context + ": lane " + name() + " does not fail closed on " + row
                + " at " + dtype + " (" + coverageVerdict(row, dtype) + ")");
        String what = context + ": " + row + " at " + dtype + " on lane " + name() + " (census DECLINE: "
                + coverageCause(row, dtype) + ")";
        RuntimeException failure = null;
        try {
            call.get();
        } catch (RuntimeException thrown) {
            failure = thrown;
        }
        if (failure == null)
            fail(what + " ran although mode " + mode + " requires complete lowering");
        assertCompleteLoweringAgreesWithNative(sd.dsp(), what);
        StringBuilder chain = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (t.getMessage() != null) chain.append(t.getMessage()).append('\n');
        }
        String text = chain.toString();
        if (!text.contains("complete graph lowering required") || !text.contains("no_backend_admitted_segment"))
            throw new AssertionError(what + " failed, but not for want of a lowering: " + text, failure);
        String backendPrefix = completeLoweringBackendName() + ": ";
        String directQuote = "op '" + opName + "' " + backendPrefix;
        int at = text.indexOf(directQuote);
        int reasonStart = at >= 0 ? at + directQuote.length() : -1;
        if (reasonStart < 0) {
            int opAt = text.indexOf("op '" + opName + "'");
            if (opAt >= 0) {
                int semiBackend = text.indexOf("; " + backendPrefix, opAt);
                if (semiBackend >= 0) {
                    reasonStart = semiBackend + 2 + backendPrefix.length();
                }
            }
        }
        if (reasonStart < 0)
            throw new AssertionError(what + ": the failure quotes no decline of op '" + opName + "' by "
                    + completeLoweringBackendName() + ": " + text, failure);
        String laneReason = text.substring(reasonStart);
        for (String end : new String[] {"; slot ", " [executeDynamicShapePlan", "\n"}) {
            int cut = laneReason.indexOf(end);
            if (cut >= 0) laneReason = laneReason.substring(0, cut);
        }
        if (laneReason.startsWith("admits the slot"))
            throw new AssertionError(what + ": the lane admits op '" + opName + "' yet the range failed closed: " + text,
                    failure);
        if (laneReason.trim().isEmpty())
            throw new AssertionError(what + ": the failure quotes an empty decline of op '" + opName + "': " + text,
                    failure);
    }

    /**
     * Holds a post-compile decline proof ({@link #selectForPlan}) to the CENTRAL verdict of {@code row} at
     * {@code dtype}: a decline on a cell the census does not decline is a defect and fails here; on a {@code DECLINE}
     * cell it is routing, and the census cause is returned for the caller's skip or log message. Null when nothing was
     * declined.
     */
    String declineRoutingCause(String row, DataType dtype, List<String> declines, String context) {
        if (declines.isEmpty()) return null;
        String verdict = coverageVerdict(row, dtype);
        if (!"DECLINE".equals(verdict))
            fail(context + ": lane " + name() + " declined " + row + " at " + dtype + " although the census admits it ("
                    + verdict + "): " + declines);
        return "DECLINE: " + coverageCause(row, dtype);
    }

    /** The cause and explanation the coverage census gives for {@link #coverageVerdict}'s cell
     *  (its {@code cause} token and free-form {@code detail}, combined into one string exactly
     *  as the old regex-scraped line's trailing text read). */
    String coverageCause(String row, DataType dtype) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, coverageEngineName, dtype);
        if (cell == null) return "no COVERAGE cell in the catalog report";
        String cause = cell.getCause();
        String detail = cell.getDetail();
        if (cause.isEmpty()) return detail;
        return detail.isEmpty() ? cause : cause + ' ' + detail;
    }

    // ---- (dtype, target) keyed cells -----------------------------------------------------------
    // A row whose output type is a call argument (cast, bitcast, ggml_dequantize) has one census cell per
    // (dtype, target) pair, spelled "<DTYPE>><TARGET>" on its COVERAGE line; the dtype-only accessors above
    // throw for it (KernelSpecContract#coverage(String, String, DataType)).

    /** {@link #coverageVerdict(String, DataType)} for the keyed cell of {@code row} reading {@code dtype} and
     *  writing output 0 at {@code target}; {@code DECLINE} when the census has no such cell. */
    String coverageVerdict(String row, DataType dtype, DataType target) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, coverageEngineName, dtype, target);
        return cell == null ? "DECLINE" : cell.getVerdict();
    }

    /** {@link #takes(String, DataType)} for a keyed cell. */
    boolean takes(String row, DataType dtype, DataType target) {
        return "CENTRAL_TYPED_ADMISSION".equals(coverageVerdict(row, dtype, target));
    }

    /** {@link #coverageCause(String, DataType)} for a keyed cell. */
    String coverageCause(String row, DataType dtype, DataType target) {
        KernelSpecContract.CoverageCell cell = KernelSpecContract.coverage(row, coverageEngineName, dtype, target);
        if (cell == null) return "no COVERAGE cell " + coverageKeyToken(dtype, target) + " in the catalog report";
        String cause = cell.getCause();
        String detail = cell.getDetail();
        if (cause.isEmpty()) return detail;
        return detail.isEmpty() ? cause : cause + ' ' + detail;
    }

    /** The PREFERRED pin for a keyed cell the census declines (see the dtype-only overload); refuses an
     *  admitted cell, which takes the EXCLUSIVE {@link #pinBeforeFirstCompile}. */
    LanePin preferBeforeFirstCompile(SameDiff sd, String row, DataType dtype, DataType target, String context) {
        String verdict = coverageVerdict(row, dtype, target);
        assertEquals("DECLINE", verdict, context + ": lane " + name() + " admits " + row + " "
                + coverageKeyToken(dtype, target) + " (" + verdict + ": " + coverageCause(row, dtype, target)
                + "), so it takes the EXCLUSIVE pin (pinBeforeFirstCompile): a decline on an admitted cell is a "
                + "defect, never routing");
        return preferredPin(sd, context);
    }

    /** The pin the keyed cell's CENTRAL verdict calls for: PREFERRED for {@code DECLINE}, EXCLUSIVE otherwise. */
    LanePin pinForVerdict(SameDiff sd, String row, DataType dtype, DataType target, String context) {
        return "DECLINE".equals(coverageVerdict(row, dtype, target))
                ? preferBeforeFirstCompile(sd, row, dtype, target, context)
                : pinBeforeFirstCompile(sd, context);
    }

    /** {@link #declineRoutingCause(String, DataType, List, String)} for a keyed cell: a decline on a cell the
     *  census does not decline fails; on a {@code DECLINE} cell the census cause is returned. Null when nothing
     *  was declined. */
    String declineRoutingCause(String row, DataType dtype, DataType target, List<String> declines, String context) {
        if (declines.isEmpty()) return null;
        String verdict = coverageVerdict(row, dtype, target);
        if (!"DECLINE".equals(verdict))
            fail(context + ": lane " + name() + " declined " + row + " " + coverageKeyToken(dtype, target)
                    + " although the census admits it (" + verdict + "): " + declines);
        return "DECLINE: " + coverageCause(row, dtype, target);
    }

    /** The verdict of the census cell a CALL of {@code row} reading {@code dtype} and writing output 0 at
     *  {@code output} belongs to: the keyed (dtype, output) cell for a row whose output type is a call argument
     *  ({@link KernelSpecContract#coverageKeyed}) and a call that states it, the dtype cell for every other call.
     *  A null {@code output} is a call that passes no output-type argument, native's default call. A free-dArg
     *  keyed row (tanh, argmax, matmul: D_ARG(0) may request the output type) has that call as its untargeted cell
     *  (KernelLaneCoverage.cpp coverageKeysOf, untargetedCall), which the dtype overload answers. A row whose output
     *  type is a required argument (cast, bitcast) has no such call, and the dtype overload throws naming the missing
     *  target. */
    String callVerdict(String row, DataType dtype, DataType output) {
        if (output == null || !KernelSpecContract.coverageKeyed(row)) return coverageVerdict(row, dtype);
        return coverageVerdict(row, dtype, output);
    }

    /** {@link #coverageCause} of the cell {@link #callVerdict} reads. */
    String callCause(String row, DataType dtype, DataType output) {
        if (output == null || !KernelSpecContract.coverageKeyed(row)) return coverageCause(row, dtype);
        return coverageCause(row, dtype, output);
    }

    /** Whether this lane takes the cell {@link #callVerdict} reads. */
    boolean takesCall(String row, DataType dtype, DataType output) {
        return "CENTRAL_TYPED_ADMISSION".equals(callVerdict(row, dtype, output));
    }

    // ---- one call of a composite row (ADR-0141) ------------------------------------------------
    // A row that declares several RowGraphs (norm, the clip norms, pointwise_conv2d, ...) has one census cell per graph,
    // "<row>@<selector>", beside its own conjunction cell. A call's verdict is the cell of the graph the dispatcher
    // selects for it (KernelSpecContract#selectedRowGraph), never the row's default sample's.

    /** The census predicate evaluated on {@code call} itself for this lane (KernelSpecContract#laneCoverageOfCall):
     *  the cell the census would book for exactly that call -- its per-role operand types, call form and extents --
     *  never the row's representative cell. */
    KernelSpecContract.LaneCallCoverage coverageOfCall(String row, KernelSpecContract.RowCall call) {
        return KernelSpecContract.laneCoverageOfCall(coverageEngineName, row, call);
    }

    /** {@link #callVerdict(String, DataType, DataType)} of the census cell of the graph the dispatcher selects for
     *  {@code call}; {@code DECLINE} when no graph takes the call, since native then runs it on every lane. Throws when
     *  native cannot decide the selection. */
    String callVerdict(String row, DataType dtype, DataType output, KernelSpecContract.RowCall call) {
        KernelSpecContract.RowGraphSelection selection = KernelSpecContract.selectedRowGraph(row, call);
        return selection.isSelected() ? callVerdict(selection.getToken(), dtype, output) : "DECLINE";
    }

    /** The cause of the cell {@link #callVerdict(String, DataType, DataType, KernelSpecContract.RowCall)} reads, named
     *  by its census row token, or the dispatcher's reason no graph takes the call. */
    String callCause(String row, DataType dtype, DataType output, KernelSpecContract.RowCall call) {
        KernelSpecContract.RowGraphSelection selection = KernelSpecContract.selectedRowGraph(row, call);
        return selection.isSelected() ? selection.getToken() + ": " + callCause(selection.getToken(), dtype, output)
                : "NATIVE: " + selection.getNativeReason();
    }

    /** Whether this lane takes {@code call}: the cell of the graph the dispatcher selects for it is a
     *  {@code CENTRAL_TYPED_ADMISSION}. */
    boolean takesCall(String row, DataType dtype, DataType output, KernelSpecContract.RowCall call) {
        return "CENTRAL_TYPED_ADMISSION".equals(callVerdict(row, dtype, output, call));
    }

    // ---- the census cell of the call a graph makes (ADR-0194 section 6e) ---------------------------------------
    // A census cell is about one call: the row's own sample, an alternative sample set that states a longer call
    // ("<row>@alt<i>", a convolution with its bias), or the RowGraph the dispatcher selects. The cell a test reads is
    // the one of the call its graph makes, resolved centrally (KernelSpecContract#censusCellOfCall) from that call:
    // never pinned by hand, and never the row's own cell for another call.

    /** The census cell of the call {@code sd} makes of {@code op}'s row. Fails when the graph holds no such call, when
     *  it calls the row at two operand counts (one cell cannot judge both), or when no census sample is that call. */
    static KernelSpecContract.RowGraphSelection callCell(SameDiff sd, String op) {
        DifferentialFunction call = soleCallOf(sd, op);
        SDVariable[] args = call.args();
        long[][] shapes = new long[args.length][];
        for (int i = 0; i < args.length; i++) shapes[i] = args[i].getShape();
        return KernelSpecContract.censusCellOfCall(op, shapes, () -> rowCallOf(call, op));
    }

    /** This lane's verdict on the call {@code sd} makes of {@code op}'s row ({@link #callCell}); {@code DECLINE} when
     *  the row's RowGraphs decline the call, since native then runs it on every lane. */
    String callVerdict(SameDiff sd, String op, DataType dtype) {
        KernelSpecContract.RowGraphSelection cell = callCell(sd, op);
        return cell.isSelected() ? coverageVerdict(cell.getToken(), dtype) : "DECLINE";
    }

    /** The cause of the cell {@link #callVerdict(SameDiff, String, DataType)} reads, named by its census row token,
     *  or the dispatcher's reason no RowGraph takes the call. */
    String callCause(SameDiff sd, String op, DataType dtype) {
        KernelSpecContract.RowGraphSelection cell = callCell(sd, op);
        return cell.isSelected() ? cell.getToken() + ": " + coverageCause(cell.getToken(), dtype)
                : "NATIVE: " + cell.getNativeReason();
    }

    /** Whether this lane takes the call {@code sd} makes of {@code op}'s row: that call's cell is a
     *  {@code CENTRAL_TYPED_ADMISSION}. */
    boolean takesCall(SameDiff sd, String op, DataType dtype) {
        return "CENTRAL_TYPED_ADMISSION".equals(callVerdict(sd, op, dtype));
    }

    /** The graph's call of {@code op}'s row: the op whose contract is {@code op}'s (an alias resolves to its row). */
    private static DifferentialFunction soleCallOf(SameDiff sd, String op) {
        KernelSpecContract row = KernelSpecContract.contract(op);
        assertNotNull(row, "no KernelSpec contract registered for op '" + op + "'");
        DifferentialFunction found = null;
        List<String> ops = new ArrayList<>();
        for (DifferentialFunction fn : sd.ops()) {
            ops.add(fn.opName());
            if (KernelSpecContract.contract(fn.opName()) != row) continue;
            if (found == null) {
                found = fn;
            } else if (found.args().length != fn.args().length) {
                fail("the graph calls " + op + " with " + found.args().length + " and " + fn.args().length
                        + " operands: one census cell cannot judge both calls");
            }
        }
        assertNotNull(found, "the graph holds no call of row " + row.getName() + " (its ops: " + ops
                + "): a census cell is read for the call the graph makes");
        return found;
    }

    /** {@code call} as the planner's slot holds it, for a row that declares several RowGraphs: each operand's type and
     *  shape, the integer values of the row's declared literal operands, the call's arguments and output types. */
    private static KernelSpecContract.RowCall rowCallOf(DifferentialFunction call, String op) {
        SDVariable[] args = call.args();
        Set<Integer> literals = new TreeSet<>();
        for (KernelSpecContract.LiteralIntInput literal : KernelSpecContract.contract(op).getLiteralIntInputs())
            literals.add(literal.getOperandIndex());
        DataType[] types = new DataType[args.length];
        long[][] shapes = new long[args.length][];
        long[][] values = new long[args.length][];
        for (int i = 0; i < args.length; i++) {
            types[i] = args[i].dataType();
            shapes[i] = args[i].getShape();
            assertNotNull(shapes[i], op + ": operand " + i + " (" + args[i].name() + ") has no shape before execution,"
                    + " and a RowGraph row's call is selected from its operand shapes");
            INDArray value = literals.contains(i) ? args[i].getArr() : null;
            values[i] = value == null ? null : value.toLongVector();
        }
        double[] tArgs = call instanceof CustomOp ? ((CustomOp) call).tArgs() : new double[0];
        long[] iArgs = call instanceof CustomOp ? ((CustomOp) call).iArgs() : new long[0];
        SDVariable[] outs = call.outputVariables();
        DataType[] outputTypes = new DataType[outs.length];
        for (int k = 0; k < outs.length; k++) outputTypes[k] = outs[k].dataType();
        return new KernelSpecContract.RowCall(types, shapes, values, tArgs, iArgs, outputTypes);
    }

    /** {@link #preferBeforeFirstCompile} for the cell {@link #callVerdict} reads: the keyed overload for a keyed row's
     *  call that states its output type, the dtype overload for every other call (a null {@code output} is the
     *  default call; see {@link #callVerdict(String, DataType, DataType)}). */
    LanePin preferCallBeforeFirstCompile(SameDiff sd, String row, DataType dtype, DataType output, String context) {
        if (output == null || !KernelSpecContract.coverageKeyed(row)) return preferBeforeFirstCompile(sd, row, dtype, context);
        return preferBeforeFirstCompile(sd, row, dtype, output, context);
    }

    /** {@link #declineRoutingCause} for the cell {@link #callVerdict} reads: a decline on a cell the census does not
     *  decline fails; on a {@code DECLINE} cell the census cause is returned. Null when nothing was declined. */
    String declineCallRoutingCause(String row, DataType dtype, DataType output, List<String> declines, String context) {
        if (output == null || !KernelSpecContract.coverageKeyed(row)) return declineRoutingCause(row, dtype, declines, context);
        return declineRoutingCause(row, dtype, output, declines, context);
    }

    /** The COVERAGE token of the cell {@link #callVerdict} reads. */
    static String callToken(String row, DataType dtype, DataType output) {
        return KernelSpecContract.coverageKeyed(row) && output != null ? coverageKeyToken(dtype, output)
                : coverageDtypeCode(dtype);
    }

    /** The COVERAGE line's token of a keyed cell: {@code "<DTYPE>><TARGET>"}, e.g. {@code F32>I64}. */
    static String coverageKeyToken(DataType dtype, DataType target) {
        return coverageDtypeCode(dtype) + ">" + coverageDtypeCode(target);
    }

    private static final Pattern COVERAGE_TENSOR_OP =
            Pattern.compile("^COVERAGE_TENSOR_OP (\\S+) (\\S+) (.*)$", Pattern.MULTILINE);
    private static volatile Map<String, String> tensorOpCoverage;

    /** Whether this lane's own {@code TensorLaneTable} EMITs {@code op} (the catalog inventory's
     *  {@code COVERAGE_TENSOR_OP <lane> <op> TRANSLATED|COMPOSED|NOT_TRANSLATED <dtypes...|ALL|NONE>}
     *  line, {@code KernelLaneCoverage.cpp}, read straight off {@code TensorLaneTable::mode}/
     *  {@code coveredTypes}) with its {@code covers(op, ...)} declaration admitting {@code dtype} to
     *  that EMIT -- {@code TRANSLATED} with either {@code ALL} (covers() never restricted the token)
     *  or {@code dtype}'s own short code listed. A token that is not {@code TRANSLATED} (EXPANDed,
     *  natively supplied, rejected, or unassigned) never covers any dtype this way, regardless of the
     *  dtype list. Never a hand-maintained per-lane dtype list in the test itself. */
    boolean tensorOpEmitsCovering(String op, DataType dtype) {
        Map<String, String> coverage = tensorOpCoverage;
        if (coverage == null) {
            coverage = new HashMap<>();
            Matcher m = COVERAGE_TENSOR_OP.matcher(catalogInventory());
            while (m.find()) coverage.put(m.group(1) + ' ' + m.group(2), m.group(3).trim());
            assertFalse(coverage.isEmpty(), "kernelSpecCatalogInventoryReport() carries no COVERAGE_TENSOR_OP line");
            tensorOpCoverage = coverage;
        }
        String cell = coverage.get(coverageEngineName + ' ' + op);
        if (cell == null) return false;
        String[] tokens = cell.split("\\s+");
        if (tokens.length == 0 || !"TRANSLATED".equals(tokens[0])) return false;
        if (tokens.length < 2) return false;
        if ("ALL".equals(tokens[1])) return true;
        if ("NONE".equals(tokens[1])) return false;
        String code = coverageDtypeCode(dtype);
        for (int i = 1; i < tokens.length; i++) if (code.equals(tokens[i])) return true;
        return false;
    }

    /** The {@code COVERAGE} report's dtype code ({@code nativeCoverageDtypes()}: the {@code kernelDTypeBitNames()}
     *  codes, F8/F8_E5M2 among them, plus the native-only UTF* names) for {@code dtype}. */
    static String coverageDtypeCode(DataType dtype) {
        switch (dtype) {
            case FLOAT: return "F32";
            case HALF: return "F16";
            case BFLOAT16: return "BF16";
            case DOUBLE: return "F64";
            case BYTE: return "I8";
            case SHORT: return "I16";
            case INT: return "I32";
            case LONG: return "I64";
            case UBYTE: return "U8";
            case UINT16: return "U16";
            case UINT32: return "U32";
            case UINT64: return "U64";
            case BOOL: return "BOOL";
            case FLOAT8: return "F8";
            case FLOAT8_E5M2: return "F8_E5M2";
            case UTF8: return "UTF8";
            case UTF16: return "UTF16";
            case UTF32: return "UTF32";
            default: throw new IllegalArgumentException("no COVERAGE dtype code for " + dtype);
        }
    }

    /** {@code DataTypeUtils::asString}'s spelling of {@code dtype}, the name a native decline
     *  reason carries. */
    static String nativeDtypeName(DataType dtype) {
        switch (dtype) {
            case BYTE: return "INT8";
            case SHORT: return "INT16";
            case INT: return "INT32";
            case LONG: return "INT64";
            case UBYTE: return "UINT8";
            default: return dtype.name();
        }
    }

    /**
     * True when this lane left {@code opUnderTest} out of its compiled body for a reason naming
     * {@code dtype}: a {@code "wasCompiled":false} audit entry whose reason carries the native
     * spelling of {@code dtype}, or a segment decline from {@link #selectForPlan} that does.
     */
    boolean declinedForDtype(DspHandle handle, String opUnderTest, List<String> segmentDeclines, DataType dtype) {
        Pattern named = Pattern.compile("\\b" + Pattern.quote(nativeDtypeName(dtype)) + "\\b");
        for (String decline : segmentDeclines) {
            if (named.matcher(decline).find()) return true;
        }
        Pattern entry = Pattern.compile("\"opName\":\"" + Pattern.quote(opUnderTest)
                + "\",\"wasCompiled\":false,[^{}]*?\"reason\":\"([^\"]*)\"");
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit == null) continue;
            Matcher m = entry.matcher(audit);
            while (m.find()) {
                if (named.matcher(m.group(1)).find()) return true;
            }
        }
        return false;
    }

    /** {@code context} plus the coverage cell an assertion is held to, so a failure states what the
     *  registry promised for {@code row} at {@code dtype}. */
    String coverageContext(String context, String row, DataType dtype, String verdict) {
        return context + " (COVERAGE " + coverageEngineName + " " + row + " " + coverageDtypeCode(dtype) + " "
                + verdict + ")";
    }

    /**
     * Holds {@code opUnderTest} to {@code verdict}, this lane's live coverage verdict for its row,
     * once the plan executed post-freeze: SUPPLY must run native inside the lane's plan, DECLINE must
     * not be compiled by the lane, EMIT must run in the lane's compiled body. {@code unprobedDtype}
     * is a dtype the registry never judged for the row (null when the tested dtype is the probe
     * itself); a decline naming it is held to DECLINE's expectation instead.
     */
    void assertCoverageVerdict(DspHandle handle, String opUnderTest, String verdict, DataType unprobedDtype,
                               List<String> segmentDeclines, String diagnosticJson, String context) {
        assertCompleteLoweringAgreesWithNative(handle, context);
        if (!segmentDeclines.isEmpty()) context += " segment declines " + segmentDeclines;
        if ("DECLINE".equals(verdict) || (unprobedDtype != null
                && declinedForDtype(handle, opUnderTest, segmentDeclines, unprobedDtype))) {
            assertNotCompiledInLane(handle, opUnderTest, context);
        } else if ("SUPPLY".equals(verdict)) {
            assertSuppliedNative(handle, opUnderTest, context);
        } else {
            assertEquals("CENTRAL_TYPED_ADMISSION", verdict,
                    context + ": unverified admission must not be silently treated as emission");
            assertEmittedInLane(handle, opUnderTest, diagnosticJson, context);
        }
    }

    /**
     * The coverage contract for a graph whose op under test is {@code opUnderTest} at its probe
     * dtype {@code probe}. When the verdict admits the row, this lane is selected for the plan
     * ({@link #selectForPlan}) and {@code call} repeats until the lane's compiled segments executed
     * post-freeze; that in-lane result goes to {@code checkInLane}, the caller's oracle. The plan is
     * then held to the verdict ({@link #assertCoverageVerdict}); a DECLINE is held on the plan as
     * its own mode compiled it. The ring records {@link #proofDiagnosticCategories} for the whole
     * run, so the proof never depends on the caller's own diagnostics scope.
     */
    <T> void assertCoverageContract(SameDiff sd, String opUnderTest, DataType probe, Supplier<T> call,
                                    Consumer<T> checkInLane, String context) {
        // The cell of the call the graph makes (callCell, ADR-0194 6e): a row's own cell is about its own sample only.
        KernelSpecContract.RowGraphSelection cell = callCell(sd, opUnderTest);
        String verdict = cell.isSelected() ? coverageVerdict(cell.getToken(), probe) : "DECLINE";
        String cellContext = coverageContext(context, cell.isSelected() ? cell.getToken() : opUnderTest, probe, verdict)
                + (cell.isSelected() ? "" : " (no RowGraph takes the call: " + cell.getNativeReason() + ")");
        List<String> declines = new ArrayList<>();
        try (DspDiagnostics.Scope proof = DspDiagnostics.scope(proofDiagnosticCategories())) {
            if (!"DECLINE".equals(verdict)) {
                declines = selectForPlan(sd.dsp(), cellContext);
                checkInLane.accept(DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(), call, cellContext));
            } else {
                // A declined row's proof reads the plan after it executed post-freeze (assertNotCompiledInLane);
                // the caller's calls so far may only have compiled it.
                DspPlanCompilation.executeUntilFrozenExecuted(sd.dsp(), call, cellContext);
            }
            assertCoverageVerdict(sd.dsp(), opUnderTest, verdict, null, declines, DspDiagnostics.getJsonReport(),
                    cellContext);
        }
    }

    /** The line the SPIR-V lanes' select statement records (COMPILE) when the two arms of an
     *  {@code arith.select} it emits hold different types ({@code SpirvExprLane.h}'s kexprSelect,
     *  {@code KernelExprIeeeMlir.h}'s diagnoseSelectArmAudit). */
    private static final String SELECT_ARM_AUDIT = "select-arm audit: arith.select arms disagree";

    /** The {@code DspDiagnostics} categories {@link #assertEmittedInLane} reads its proof from:
     *  {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}'s capture/replay markers are
     *  {@code GRAPH_REPLAY} events ({@code VulkanReplayHandle.cpp}), and its select-arm check reads
     *  the {@code COMPILE} audit line; the audit strategies read the plan handle, not the ring. */
    int proofDiagnosticCategories() {
        return strategy == RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT
                ? DspDiagnostics.GRAPH_REPLAY | DspDiagnostics.COMPILE : DspDiagnostics.NONE;
    }

    /** Names both the lane and the backend it needs, per ADR-0141 round rules: a lane the active
     *  backend does not load must skip via a JUnit assumption that says which lane and which
     *  backend, never silently pass with no explanation. */
    String assumptionMessage() {
        String message = "Requires lane " + name() + " (" + (laneClassName != null ? laneClassName : backendClassName)
                + ") on backend artifact " + backendArtifactId + "; active backend is " + activeBackendName();
        if (!hostCarriesLane()) {
            message += "; host platform " + Loader.getPlatform() + " builds no " + name() + " into " + backendArtifactId
                    + (this == ARM_ACL ? " (ARM Compute links only into an arm64 target)"
                                       : " (NNAPI builds only into an android target)");
        }
        // The TPU lane's missing piece is an execution target, not just an artifact: say how to provide one.
        return this == TPU && !available() ? message + "; " + PjrtCpuOracle.availabilityHint() : message;
    }

    /** The active backend's simple class name, or why Nd4j has none (a TPU-only JVM without an execution target). */
    private static String activeBackendName() {
        try {
            return Nd4j.getBackend().getClass().getSimpleName();
        } catch (Throwable noBackend) {
            return "none (Nd4j could not initialize a backend: " + noBackend + ")";
        }
    }

    /** A regex that matches nothing: the pattern of a diagnostic this lane has no producer for. */
    private static final String NO_PRODUCER = "\\x00NO_PRODUCER\\x00";

    /** {@code "<engine>: X is generated from KernelSpec Y"} -- logged under {@code DSP_DIAG(COMPILE, ...)}
     *  by the central emission path (RowDispatchTemplates.h:1116) once for every member emitted from
     *  a KernelSpec row, naming the lane by its sealed engine name ({@link #coverageEngineName}). A
     *  lane whose own source still logs the line under its {@code *KernelExprLane} class
     *  ({@link #logsOwnGeneratedLine}) is matched in that spelling too; once every lane emits through
     *  the central path only the engine name remains. Group 1 is the op, group 2 the row. */
    public Pattern laneGeneratedPattern() {
        String engine = "(?<![\\w])" + Pattern.quote(coverageEngineName);
        String lane = logsOwnGeneratedLine() ? "(?:" + Pattern.quote(laneClassName) + "|" + engine + ")" : engine;
        return Pattern.compile(lane + ": (\\S+) is generated from KernelSpec ([^\"\\s\\\\]+)");
    }

    /** True for the lanes whose own source still logs a class-named generated line:
     *  NvrtcGraphBackend.cu:282 and PtxGraphBackend.cu:188 (the cache-hit line),
     *  OneDnnGraphKernelExprLane.cpp:2220, NnapiKernelExprLane.cpp:1638 and
     *  OpenVinoKernelExprLane.cpp:3182. Every other lane's only generated line is the central one. */
    private boolean logsOwnGeneratedLine() {
        switch (this) {
            case NVRTC:
            case PTX:
            case ONEDNN_GRAPH:
            case ANDROID_NNAPI:
            case OPENVINO:
                return true;
            default:
                return false;
        }
    }

    /**
     * Every segment-level decision text a failure message should show for this lane: its backend's
     * own segment decline/failure line ({@link #segmentDeclineRegex}) and the central decline of a
     * segment pinned to it ({@link #extraDeclineFragments}). Never matches for a lane that logs
     * neither.
     */
    Pattern compileDecisionPattern() {
        List<String> alternatives = new ArrayList<>();
        if (segmentDeclineRegex != null) alternatives.add(segmentDeclineRegex);
        for (String extra : extraDeclineFragments) alternatives.add(extra);
        if (alternatives.isEmpty()) return Pattern.compile(NO_PRODUCER);
        return Pattern.compile("(?:" + String.join("|", alternatives) + ")[^\"]*");
    }

    /**
     * Every segment-level decline or build failure the backend ever recorded this run, independent
     * of the final {@code segmentCompilationAudit()} snapshot -- which cannot by itself distinguish a
     * clean first-attempt compile from one that silently retried after an earlier decline. Group 1
     * is the reason. Never matches for a lane with no {@link #segmentDeclineRegex}.
     */
    Pattern segmentDeclinedPattern() {
        return Pattern.compile(segmentDeclineRegex != null ? segmentDeclineRegex : NO_PRODUCER);
    }

    /**
     * Catalog-driven ran-in-lane proof for an EMIT verdict (the row's own KernelSpec body was
     * compiled into this lane's segment), dispatching on {@link #strategy} -- never a
     * per-lane-reinvented check. Mirrors, exactly, the mechanics each lane's own sibling test
     * already uses (see this enum's class javadoc for the derivation of each strategy).
     *
     * @param handle        the plan handle ({@code sd.dsp()}) after at least one post-freeze execution
     * @param opUnderTest    the real op name ({@code opName} the audit JSON keys on)
     * @param diagnosticJson {@code DspDiagnostics.getJsonReport()} captured for this run
     * @param context        human-readable prefix for every assertion message
     */
    void assertEmittedInLane(DspHandle handle, String opUnderTest, String diagnosticJson, String context) {
        assertEmittedInLane(handle, opUnderTest, diagnosticJson, context, 1, 1);
    }

    /**
     * Same proof as the 4-arg overload above, plus the per-call replay-count check every
     * strategy's own audit/diagnostics text structurally cannot express: {@link
     * #assertCompiledInAnySegment} (FORCED_MODE_AUDIT/AUTO_MODE_TAGGED_AUDIT) reads a segment's
     * {@code wasCompiled} audit, which is a COMPILE-time fact recorded once and replayed
     * unchanged on every subsequent call, and the DIAGNOSTICS_BACKEND_EVENT branch's {@code
     * diagnosticJson.contains(...)} is a plain existence check -- neither can distinguish "ran
     * on every one of the caller's N requested invocations" from "ran once, N-1 calls silently
     * fell back." Coordinator finding (Group M, primitive-defect-pretriage.md): a caller that
     * tracks its own per-call execution receipt (e.g. {@code
     * KernelSpecLaneRowParityTest#runEmitCase}'s {@code executedCount}/{@code
     * REQUESTED_EMITTED_INVOCATIONS}) must pass that count here so a partial-proof run (lane
     * only executed 2 of 4 requested calls) fails inside this one shared assertion instead of
     * silently passing it and relying on a separate, easy-to-omit caller-side guard. The 4-arg
     * overload passes {@code 1, 1} for callers whose settle loop already proved execution
     * ({@code KernelSpecLegacyIdentityParityTest} runs {@link DspPlanCompilation#executeUntilLaneExecuted}
     * first); it never makes a single warmup-only call sufficient.
     *
     * @param observedInvocations how many of the caller's own requested invocations actually
     *                            executed in this lane, by the caller's own per-call receipt
     * @param requiredInvocations how many invocations the caller required
     */
    void assertEmittedInLane(DspHandle handle, String opUnderTest, String diagnosticJson, String context,
                              int observedInvocations, int requiredInvocations) {
        if (observedInvocations < requiredInvocations) {
            // The per-call receipt is read from these audits; name each segment's receipt fields so a short
            // proof says which one (generation, executedByBackend vs compiledByBackend, op entry) failed.
            StringBuilder audits = new StringBuilder();
            if (handle.isCompiled()) {
                for (int i = 0; i < handle.numSegments(); i++) {
                    audits.append("\n  ").append(handle.segmentCompilationAudit(i));
                }
            }
            fail(context + ": lane " + name() + " only proved execution on " + observedInvocations + "/"
                    + requiredInvocations + " calls; segment audits:" + audits);
        }
        switch (strategy) {
            case FORCED_MODE_AUDIT:
                assertCompiledInAnySegment(handle, opUnderTest, context, true);
                return;
            case AUTO_MODE_TAGGED_AUDIT: {
                assertTrue(handle.numSegments() > 0, context + ": no DSP segment was compiled");
                boolean tagged = false;
                for (int i = 0; i < handle.numSegments(); i++) {
                    String backend = handle.segmentCompiledBackend(i);
                    if (backend != null && backend.contains(tag)) {
                        tagged = true;
                        break;
                    }
                }
                assertTrue(tagged, context + ": expected lane " + name() + " (tag=" + tag + ") to own a "
                        + "segment, but no segmentCompiledBackend() entry contained it");
                assertCompiledInAnySegment(handle, opUnderTest, context, true);
                return;
            }
            case DIAGNOSTICS_BACKEND_EVENT:
                assertTrue(diagnosticJson != null && diagnosticJson.contains(tag + " CAPTURE_DONE"),
                        context + ": no real " + tag + " capture event was emitted:\n" + diagnosticJson);
                assertTrue(diagnosticJson.contains(tag + " REPLAY_DONE"),
                        context + ": no real " + tag + " replay event was emitted:\n" + diagnosticJson);
                // A SELECT of a float walk whose arms are held in different types (a decided arm beside an
                // undecided one) reaches the lane's select statement in the one type the typed plan reads
                // both arms in, so the emitted arith.select never takes two types.
                assertFalse(diagnosticJson.contains(SELECT_ARM_AUDIT),
                        context + ": a " + tag + " select statement emitted an arith.select whose arms hold "
                                + "different types:\n" + diagnosticJson);
                return;
        }
    }

    /**
     * Catalog-driven proof for a SUPPLY verdict (the row's math ran through a native slot region
     * inside this lane's plan, not this lane's own compiled body) -- {@code "wasCompiled":false}
     * for {@code opUnderTest} in some segment's audit, the check any audit-based lane's sibling test makes
     * of a native-handled slot. A delegation lane (OpenVINO, ADR-0184) never has this verdict: it declines a
     * range whole instead. Not defined for
     * {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT} (Vulkan has no per-op audit entry to
     * read at all) -- callers must not invoke this for that lane.
     */
    void assertSuppliedNative(DspHandle handle, String opUnderTest, String context) {
        assertTrue(handle.numSegments() > 0, context + ": no DSP segment was compiled");
        assertCompiledInAnySegment(handle, opUnderTest, context, false);
    }

    /**
     * Holds the segment that carries {@code opUnderTest} to the lane under test: it must have been compiled
     * by this lane's own backend ({@link #ownsCompiledSegment} of {@code DspHandle.segmentCompiledBackend(i)}),
     * whatever {@link #strategy} proves the op ran. Callers invoke it after the case's last call, so it reads the
     * plan as pinned ({@link #selectForPlan}), never AUTO's warm-up compile. This is the one all-lane form of the
     * owner check: {@link #assertCompiledInAnySegment} reads only the per-op audit entry, so for a
     * {@link RanInLaneStrategy#FORCED_MODE_AUDIT} lane no backend name is ever read, and
     * {@link #assertEmittedInLane}'s {@link RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} branch asks only that SOME
     * segment carries {@link #tag}. A segment another backend owns is reported here, naming the backend that
     * did compile it, instead of surfacing as a value mismatch under this lane's name.
     *
     * <p>Every segment whose audit lists the op must be owned and at least one must list it.
     * {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT} (Vulkan) records no per-op audit entry, so the op
     * cannot be tied to a segment: for it at least one segment must be owned by the lane. That is weaker than
     * the per-op form, a coverage-instrumentation gap recorded in the slot-6 report: Vulkan segment audits
     * should carry per-op membership like the other lanes'.
     *
     * @param handle      the plan handle ({@code sd.dsp()}) after the case's last call
     * @param opUnderTest the real op name the audit's {@code opName} keys on
     * @param context     names the lane, row and dtype of the case; the failure adds the actual backend
     */
    void assertOpSegmentCompiledByLane(DspHandle handle, String opUnderTest, String context) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        final int count = handle.numSegments();
        assertTrue(count > 0, context + ": no DSP segment was compiled");
        final boolean perOpAudit = strategy != RanInLaneStrategy.DIAGNOSTICS_BACKEND_EVENT;
        Pattern carriesOp = Pattern.compile("\"opName\":\"" + Pattern.quote(opUnderTest) + "\"");
        String[] backends = new String[count];
        boolean[] carries = new boolean[count];
        StringBuilder segments = new StringBuilder();
        for (int i = 0; i < count; i++) {
            backends[i] = handle.segmentCompiledBackend(i);
            String audit = handle.segmentCompilationAudit(i);
            carries[i] = perOpAudit && audit != null && carriesOp.matcher(audit).find();
            segments.append("\n  segment ").append(i).append(": compiled by '").append(backends[i]).append('\'')
                    .append(carries[i] ? ", carries " + opUnderTest : "");
        }
        int carrying = 0;
        boolean owned = false;
        for (int i = 0; i < count; i++) {
            owned |= ownsCompiledSegment(backends[i]);
            if (!carries[i]) continue;
            carrying++;
            assertTrue(ownsCompiledSegment(backends[i]), context + ": lane " + name()
                    + " must own the segment carrying " + opUnderTest + " (a backend whose name contains '"
                    + segmentBackend + "'), but segment " + i + " was compiled by '" + backends[i]
                    + "'. Segments:" + segments);
        }
        if (perOpAudit) {
            assertTrue(carrying > 0, context + ": no segment audit carries " + opUnderTest
                    + ", so no segment is shown to hold it for lane " + name() + ". Segments:" + segments);
        } else {
            assertTrue(owned, context + ": no segment was compiled by lane " + name()
                    + " (a backend whose name contains '" + segmentBackend + "'). Segments:" + segments);
        }
    }

    /**
     * Proof for a DECLINE verdict: the plan froze and replayed with no failed segment, and no segment
     * this lane owns compiled {@code opUnderTest} into its body. The op may run natively inside the
     * lane's plan ({@code "wasCompiled":false}) or in a segment the lane does not own -- a declined
     * op is not obliged to appear in this lane's audit at all. Not defined for
     * {@link RanInLaneStrategy#DIAGNOSTICS_BACKEND_EVENT}, which has no per-op audit entry.
     */
    void assertNotCompiledInLane(DspHandle handle, String opUnderTest, String context) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern compiled = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":true");
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String backend = handle.segmentCompiledBackend(i);
            if (strategy == RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT && (backend == null || !backend.contains(tag))) {
                continue;
            }
            String audit = handle.segmentCompilationAudit(i);
            assertFalse(audit != null && compiled.matcher(audit).find(), context + ": the registry says "
                    + opUnderTest + " is not this lane's to compile, but lane " + name() + " compiled it in segment "
                    + i + ": " + audit);
        }
    }

    private void assertCompiledInAnySegment(DspHandle handle, String opUnderTest, String context,
                                             boolean expectCompiledTrue) {
        assertTrue(handle.isCompiled(), context + ": plan never compiled");
        assertTrue(handle.lifecycleSnapshot().isShapesFrozenOrReplaying(), context + ": never froze");
        assertTrue(handle.frozenExecCount() > 0, context + ": no post-freeze execution");
        assertEquals(0, handle.lastExecSegmentsFailed(), context);
        Pattern auditEntry = Pattern.compile(
                "\"opName\":\"" + Pattern.quote(opUnderTest) + "\",\"wasCompiled\":" + expectCompiledTrue);
        StringBuilder combinedAudit = new StringBuilder();
        boolean found = false;
        for (int i = 0; i < handle.numSegments(); i++) {
            assertFalse(handle.isSegmentCaptureFailed(i), context + " segment " + i);
            String audit = handle.segmentCompilationAudit(i);
            if (audit != null) combinedAudit.append(audit).append('\n');
            if (audit != null && auditEntry.matcher(audit).find()) found = true;
        }
        assertTrue(found, context + ": expected a \"wasCompiled\":" + expectCompiledTrue + " audit entry for "
                + opUnderTest + ". Audits: " + combinedAudit);
    }
}
