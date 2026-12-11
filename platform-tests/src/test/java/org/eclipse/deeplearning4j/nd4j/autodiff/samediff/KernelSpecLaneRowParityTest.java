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

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison.ExpectedSide;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogLayout.InputLayout;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogLayout.LaidOut;
import org.eclipse.deeplearning4j.nd4j.backends.PjrtCpuOracle;
import org.eclipse.deeplearning4j.tests.extensions.CaseFilterExtension;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.impl.loss.DistillationKLLoss;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.DotProductAttentionV2;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.BiConsumer;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogReference.*;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ONE catalog-driven {@code (lane, row, dtype)} parity harness (ADR-0141). Unlike
 * {@link KernelExprLaneDtypeParityTest}, whose {@code (lane, dtype, op)} cases come from a
 * hand-written {@link LaneOp} catalog authored against two lanes (NVRTC, PTX), every case here is
 * sourced at test-collection time directly from the live native coverage report
 * (the named rows' {@code kernelSpecRowSweepReport}, or unfiltered, the inventory plus the catalog's
 * coverage section -- {@code KernelLaneCoverage.cpp}'s
 * {@code COVERAGE}/{@code COVERAGE_BUILD}/{@code COVERAGE_BUILD_SCALAR}/{@code COVERAGE_BUILD_IARG}/
 * {@code COVERAGE_BUILD_LITERAL_INT} sections, the last two added by task #176): every
 * {@code (lane, row, dtype)} triple a registered lane reports {@code EMIT} or {@code SUPPLY} for,
 * for every lane {@link LaneUnderTest} knows how to force and prove ({@code CPU_MLIR}, {@code OPENVINO},
 * {@code ONEDNN_GRAPH}, {@code TRITON}, {@code NVRTC}, {@code PTX}, {@code VULKAN}, {@code TPU}).
 * This is the shared sibling the {@link LaneUnderTest} class javadoc already names.
 *
 * <h2>Case source</h2>
 * {@code COVERAGE <engine> <row> <dtype> EMIT|SUPPLY|DECLINE} lines are cross-referenced against
 * {@code COVERAGE_BUILD <row> <opName> <identityKind> <category> <numInputs> <scalarCount>
 * GENERIC|NEEDS_BUILDER [reason]}, {@code COVERAGE_BUILD_SCALAR <row> <index> <name> <tArgIndex>
 * <defaultValue> <required> <exactCompare>}, {@code COVERAGE_BUILD_IARG <row> <index> <name>
 * <iArgIndex> <defaultValue>}, and {@code COVERAGE_BUILD_LITERAL_INT <row> <index> <operandIndex>
 * <dtypeCode> <shapeRank> <shape...> <valueCount> <values...>} lines, all emitted from
 * {@code KernelLaneCoverage.h}/{@code .cpp}). {@code DECLINE} rows need no case: there is nothing
 * for that lane to run. A
 * {@code NEEDS_BUILDER} row still gets a {@code Case} (so it is visible in the parameterized test
 * list, never silently absent) but the test body itself turns it into a named, explained
 * {@code assumeTrue(false, ...)} skip -- the same "never silently skip" discipline
 * {@link LaneUnderTest#assumptionMessage()} already uses for an unloaded backend.
 *
 * <h2>Generic construction</h2>
 * A {@code GENERIC} row is built with the one construction recipe every {@code CANONICAL}-identity,
 * descriptor-hash-resolvable op supports: {@code new DynamicCustomOp(opName, sd, inputs, false)}
 * plus one {@code addTArgument(double...)} call carrying every {@code ScalarParamSpec} default (in
 * {@code row-&gt;scalars} order) and, since task #176, one {@code addIArgument(long...)} call
 * carrying every {@code IArgParamSpec} default laid out by {@code iArgIndex} (from
 * {@code COVERAGE_BUILD_IARG}, via {@link #iArgValuesFor}), then every output named
 * ({@code "out"}, {@code "out_1"}, ...: {@link KernelCatalogReference#outputName}), requested, and compared
 * at its own index against the oracle's output of that index. Every served cell also runs with its
 * caller-fed operands stored F-dense and strided ({@link KernelCatalogLayout.InputLayout}, label suffix
 * {@code @LAYOUT}, {@code -Dkernelspec.rowParity.layouts}), held to the oracle over the C-dense operands.
 * A row's {@code literalIntInputs}
 * ({@code COVERAGE_BUILD_LITERAL_INT}) are not op-call arguments at all -- they replace the generic
 * numeric sweep for that one operand's index with the row's own fixed-content, fixed-dtype tensor
 * (see {@link #operandFor}/{@link #literalIntTensor}), because a structural operand like pad's
 * paddings or split_v's sizes is itself an input tensor, not an IArg. This is the same idiom used by
 * {@code DifferentialFunctionClassHolder}-less op construction throughout the framework (see
 * {@code DynamicCustomOp}'s own javadoc); it is never used to invent a structural argument the
 * {@code COVERAGE_BUILD_*} data does not carry -- see "Known limitations" below for what is still
 * not modeled (BArgs/DArgs: {@code OpDescriptor} exposes no declared-count getter for either, so
 * {@code classifyKernelBuildCoverage} cannot floor-check them and no {@code COVERAGE_BUILD_BARG}/
 * {@code _DARG} line exists to supply them). A by-name op has no Java dtype rule, so its output
 * dtypes are the ones the op's native shape function reports for the case's own sample operands,
 * with any structural IArgs/literal-int inputs supplied to the shape-fn probe exactly as the real
 * lane-forced graph will supply them (see {@link KernelCatalogReference#nativeOutputTypes}).
 *
 * <h2>Oracle vs lane-forced run</h2>
 * Exactly the proven {@link KernelExprLaneDtypeParityTest#laneIsBitExactAtDtype} idiom, generalized:
 * one native-eager run with DSP disabled ({@code InferenceSession.setDynamicShapePlanEnabled(false)})
 * <b>and helpers off</b> ({@code Nd4j.getEnvironment().allowHelpers(false)} -- the ADR-0141 oracle
 * contract this round's rules specify), one run with DSP enabled and {@code sd.setGraphExecutionMode
 * (lane.mode)} forcing the lane (an AUTO lane is pinned after the first run by
 * {@link LaneUnderTest#selectForPlan}). {@link LaneUnderTest#assertEmittedInLane} proves the row actually
 * ran inside the forced lane (never a silently-passing native fallback).
 *
 * <p><b>Per-call oracle selection, EMIT only (task #176 fix; revised for the DSP
 * one-application-per-invocation fix):</b> the helpers-off oracle above is correct only for a call
 * the forced lane's own compiled segment actually executed. DSP applies a segment's effects exactly
 * once per invocation ({@code NativeDynamicShapePlan_segments.cpp}'s {@code
 * executeSegmentWithSpecificBackend}/{@code invocationSatisfiedByWarmup}): the call that first
 * compiles a (previously uncompiled, or just cache-invalidated) segment only commits that call's
 * warmup output and defers running the freshly-compiled artifact to the NEXT call -- it never
 * compiles AND executes the new artifact within the same call. So a single AFTER-the-call read of
 * {@link #laneCompiledSignal} is not enough: it already flips from {@code false} to {@code true}
 * on the very call that only warmed up, which is exactly backwards for that call. {@link
 * #runEmitCase} instead reads {@link #laneCompiledSignal} both immediately <em>before</em> and
 * immediately <em>after</em> {@code sd.output()} and combines them with {@link
 * #laneExecutedThisCall(boolean, boolean)}: only when the signal was <em>already</em> {@code true}
 * on entry to the call (i.e. the segment was compiled to this lane's body before this call even
 * started) does this call's output actually come from the compiled, replaying backend -- oracle is
 * then the precomputed helpers-off {@code expected} value. Otherwise (first-ever compile, a
 * just-invalidated segment's warmup-commit, or a same-call {@code SLOT_BY_SLOT} fallback) oracle is
 * {@link KernelCatalogReference#nativePrimitiveReferenceOutputs} (a fresh helpers-on eager reference for that exact
 * call's inputs, mirroring {@code CpuMlirKernelExprLaneParityTest#nativePrimitiveReference},
 * lines 284-306, needed because a FLOAT row with an enabled oneDNN {@code PLATFORM_IMPL} -- sigmoid,
 * tanh, elu(_bp), selu(_bp), softplus(_bp), softmax(_bp) -- differs from the generic {@code sd_*}
 * oracle at that warmup call by design: oneDNN's own rounding/denormal-flushing, not a lane bug).
 * {@link #laneCompiledSignal} itself distinguishes an actual compiled/frozen replay from a same-call
 * {@code SLOT_BY_SLOT} fallback via {@link DspPlanAssertions#getSegmentReplayMode} on segment 0
 * (only ever called once {@code sd.dsp().isCompiled()} is {@code true}, so the handle is known
 * non-null and the call cannot throw). Every call the lane actually executed still gets the full,
 * unweakened bit-exact check; only the oracle source changes, and never from a hardcoded iteration
 * index.
 *
 * <p><b>SUPPLY oracle (task #176 fix, corrected):</b> a {@code SUPPLY} row's math never runs inside
 * this lane's own compiled body -- the slot always splices in the real native op, under whatever
 * helpers setting is active, on every single call including the first. There is no warmup-vs-compiled
 * distinction to make at all, so {@link #runSupplyCase} always compares against {@link
 * KernelCatalogReference#nativePrimitiveReferenceOutputs} recomputed fresh for that call's own inputs, on every
 * iteration.
 * {@code SUPPLY} rows get exactly one more assertion per the round's own scope: {@link
 * LaneUnderTest#assertSuppliedNative} (the op ran, inside this lane's own plan, through a native slot
 * splice -- no second oracle run, per task instructions).
 *
 * <h2>Raw-bit equality vs the CONTRACT/structural bound</h2>
 * Every non-{@code MATMUL}-category row demands raw-bit equality (ADR-0141's requirement for every
 * non-CONTRACT row): {@code Double.doubleToLongBits}/{@code Float.floatToIntBits} equality for float
 * storage, exact value equality for integral/{@code BOOL} storage (an integer has no "rounding" --
 * equal values already are equal bits). {@code MATMUL}-category rows (ADR-0141's {@code CONTRACT}
 * token -- confirmed from the ADR's token-replacement table: {@code CONTRACT | matmul contract,
 * epilogue MAP | MATMUL}) reuse {@code DspOpenVinoMatmulArgumentsTest#contractionBound}'s own
 * reviewed 2-gamma_K bound formula, generalized with a harness-chosen, fixed contraction depth
 * {@code K} (this harness picks the test shapes, so reusing the same formula with a different,
 * explicit {@code K} is not a guess -- it is the same proof applied to different, harness-controlled
 * inputs).
 *
 * <p><b>Deliberate scope decision (not a guess, see final-report "open issues"):</b> {@code
 * REDUCTION}/{@code NORMALIZATION}-category rows are held to the same strict raw-bit equality as
 * MAP rows, not the {@code MATMUL} bound. The round's own wording ("CONTRACT/structural rows") and
 * its only cited precedent (the matmul 2-gamma_K bound) both scope the carve-out to {@code CONTRACT}
 * specifically; inventing a second, never-reviewed bound formula for {@code REDUCTION}/{@code
 * NORMALIZATION} would itself be the kind of guess the round and the global instructions forbid. If
 * a lane's reduction/normalization body genuinely accumulates in a different order than native and
 * is therefore not bit-exact, that is exactly the real, reportable bug the round's "Do NOT defer
 * issues" rule wants surfaced -- this harness intentionally fails loudly on it instead of silently
 * bounding it away.
 *
 * <h2>Known limitations (see final-report "unverified parts")</h2>
 * <ul>
 *   <li>{@code MATMUL}-category rows with more than 2 real contraction operands beyond an optional
 *       third bias-like input use a shape-(1,N) broadcast convention for that third input (and any
 *       further input), mirroring {@code xw_plus_b}'s own real bias shape. A row whose real
 *       semantics differ fails loudly at shape-inference/execution time with that row's own name
 *       attached -- never a silent wrong-shape guess.</li>
 *   <li>{@code NORMALIZATION}-category rows beyond the first input use a shape-(1,COLS) per-feature
 *       affine-parameter convention (mirroring LayerNorm/RMSNorm gamma/beta broadcast). Same
 *       loud-failure contract as above if a specific row disagrees.</li>
 *   <li>{@code REDUCTION}-category rows currently supply zero {@code IArgument}s (no explicit axis),
 *       relying on {@code BaseReduceOp}'s own documented default (reduce over every dimension)
 *       rather than guessing an axis. Because a full reduction of the EDGES-overlaid operand is NaN
 *       for every floating dtype, odd iterations of every many-element-folding category use
 *       {@link KernelCatalogConstruction#finiteOperand} ({@link KernelCatalogConstruction#sweepOperand})
 *       so the arithmetic is proven, not just NaN propagation. This is a fact about today's {@code KernelSpecOpTable.cpp}
 *       registrations (no {@code REDUCTION} row declares an {@code iArgDefaults} entry), not a
 *       harness-side exclusion -- the task #176 {@code addIArgument} wiring above applies uniformly
 *       to every category, so a future row that does register a reduction axis IArg is picked up
 *       automatically with no harness change.</li>
 *   <li>{@code INT64}/{@code UINT64} operand generation is capped to {@code +-2^53} so the Java-side
 *       generator itself never loses precision going through {@code double}; true full-width
 *       64-bit overflow at those dtypes' own extremes is not exercised here.</li>
 * </ul>
 *
 * <h2>The StableHLO lane on the PJRT CPU oracle (ADR 0072)</h2>
 * {@link LaneUnderTest#TPU} is enumerated like every other lane. It is available when the nd4j-tpu executioner is
 * the primary one and has a PJRT execution target: a TPU, or the PJRT CPU plugin named by
 * {@code -Dnd4j.environment.pjrtCpuPlugin} (the oracle: the same lane, with the TPU capability profile as the
 * admission rule, carried by a CPU client). The TPU artifact contains no libnd4j CPU kernels, so what a TPU-lane row
 * is held to has two tiers (see {@link #oracleFor}). The backend-free reference lane answers first (it is compiled
 * into the artifact, runs no PJRT code, and is the oracle outright whenever it answers): that is a bit-exact
 * statement about the lane against the central program, independent of PJRT. Only a row the reference lane
 * declines falls back to the helpers-off eager run of {@link #runEmitCase}, which in that JVM executes through the
 * artifact's own descriptor path (one StableHLO module per op): there the lane's fused DSP segment is held to the
 * unfused op-by-op lowering, a consistency check and <em>not</em> a comparison against native. The
 * bit-exact-against-native verdict of the StableHLO lane (with
 * the declared ULP of {@code TranscendentalUlp}) is {@link KernelPrimitiveValueTest}'s, whose native-defined rows
 * take their reference from a receipt written by an nd4j-native JVM ({@link NativeReferenceReceipt}). When nd4j-tpu
 * is the only backend on the classpath and has no PJRT target, Nd4j cannot initialize at all, and the class skips
 * with the reason ({@link PjrtCpuOracle#assumeNd4jCanInitialize()}).
 */
class KernelSpecLaneRowParityTest {

    /** An nd4j-tpu-only JVM with no PJRT target cannot initialize Nd4j: skip the class with the reason. */
    @BeforeAll
    static void requireInitializableBackend() {
        PjrtCpuOracle.assumeNd4jCanInitialize();
        // ADR-0202 Decision 6: laneCoverageCells and LaneUnderTest's coverage() answer from the batch's shared census
        // when the batch shares one. The cases' own flips (allowHelpers(false), Triton's compile scope) are states of
        // their own, answered natively, never from the census installed under the class's state.
        SharedCatalogReport.useSharedCoverageCensus();
        SharedCatalogReport.requireCensusInstalledExactlyWhenShared();
        SharedCatalogReport.requireFlipReadsNative("allowHelpers", () -> {
            final boolean previous = Nd4j.getEnvironment().helpersAllowed();
            Nd4j.getEnvironment().allowHelpers(!previous);
            return () -> Nd4j.getEnvironment().allowHelpers(previous);
        }, true);
        SharedCatalogReport.requireFlipReadsNative("TRITON applyEnvironment", LaneUnderTest.TRITON::applyEnvironment,
                false);
    }

    /** W1: the native row manifest, not identities or wiring heuristics, carries the ABI. */
    @Test
    void sharedArgumentConventionsAreSelfDescribing() {
        // Only CONTRACT_ROW lines are read: the inventory renders exactly those in milliseconds,
        // where kernelSpecCatalogReport() would sweep every (lane, row, dtype) cell first.
        String report = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertFalse(report.startsWith("CATALOG_INVENTORY_ERROR"), report);
        String[][] conventions = {
                {"xw_plus_b", "matmul=GEMM", "bias=2", "axes=0", "operandLists=0"},
                {"tensormmul", "matmul=GEMM", "axes=1", "operandLists=0"},
                {"batched_gemm", "matmul=GEMM", "axes=0", "operandLists=1"},
                {"ggml_qmatmul", "packedWeightIArg=0"},
                {"fused_rms_norm_swiglu", "rmsNormContractions=1"},
                {"fused_bias_dropout_residual", "stochasticBiasSum=1"},
                {"rope", "rotationData=0", "rotationBackward=0"},
                {"rope_bp", "rotationData=1", "rotationBackward=1"},
                {"fused_rope", "rotationData=0", "rotationBackward=0"},
                {"fused_rope_bp", "rotationData=1", "rotationBackward=1"},
                {"dual_rope", "rotationData=0", "rotationBackward=0", "rotationSelectedFrequencies=1"},
                {"slice", "layout=SLICE", "maskedSlice=0"},
                {"strided_slice", "layout=SLICE", "maskedSlice=1"},
                {"embedding_lookup", "indirect=1", "stackedData=1", "coordinateCompaction=0"},
                {"where_np", "indirect=0", "coordinateCompaction=1"},
                {"im2col", "convolution=IM2COL", "spatialRank=2"},
                {"col2im", "convolution=COL2IM", "spatialRank=2"},
                {"deconv3d", "convolution=DECONV_GEMM_COL2IM", "spatialRank=3"},
                {"causal_conv1d", "convolution=DEPTHWISE_IM2COL_GEMM", "temporalHistory=1", "prefixSnapshot=0"},
                {"causal_conv1d_with_prefix", "convolution=DEPTHWISE_IM2COL_GEMM", "temporalHistory=1",
                        "prefixSnapshot=1"},
                {"batchnorm", "suppliedMoments=1"},
                {"dot_product_attention_v2", "attention=1", "qkv=0,2,1"},
                {"onnx_multi_head_attention", "attention=1", "qkv=0,1,2"},
                {"flash_attention", "attention=1", "qkv=0,1,2"},
                {"grouped_query_attention", "attention=1", "qkv=0,1,2"},
                {"sliding_window_attention", "attention=1", "qkv=0,1,2"}
        };
        for (String[] convention : conventions) {
            String line = sharedContractInventoryRow(report, convention[0]);
            for (int i = 1; i < convention.length; i++) {
                assertTrue((" " + line + " ").contains(" " + convention[i] + " "),
                        convention[0] + " lacks " + convention[i] + ": " + line);
            }
        }
        for (String view : Arrays.asList("reshape", "squeeze", "expand_dims", "flatten",
                "flatten_2d", "reshape_no_copy", "reshapeas")) {
            assertTrue(sharedContractInventoryRow(report, view).contains(" layout=RESHAPE "), view);
        }
    }

    // sharedContractInventoryRow moved to KernelCatalogConstruction; available here via the static
    // import above.

    /** A cell admitted under a call form other than the row's default is built with that form's IArgs
     *  (a scan's explicit axis, which the whole-array default has none of); every other cell keeps the row's. */
    @Test
    void callFormCellCarriesTheAdmittedIArgs() {
        String report = "COVERAGE_BUILD_IARG cumsum 0 exclusive 0 0\n"
                + "COVERAGE_BUILD_IARG cumsum 1 reverse 1 0\n"
                + "COVERAGE_CALL_FORM mlx cumsum F32 axis=1 0=0 1=0 2=1\n";
        List<IArgRow> defaults = parseBuildIArgs(report).get("cumsum");
        Map<String, CallForm> forms = parseCallForms(report);
        List<IArgRow> admitted = iArgsForCell(forms, "mlx", "cumsum", "F32", defaults);
        assertEquals(3, admitted.size());
        assertEquals(2, admitted.get(2).iArgIndex);
        assertEquals(1L, admitted.get(2).defaultValue);
        assertEquals(0L, admitted.get(0).defaultValue);
        assertTrue(defaults == iArgsForCell(forms, "cpu_mlir", "cumsum", "F32", defaults));
    }

    /** ADR-0196: a keyed row's cell token is {@code <BASE>><TARGET>}; its base is the swept dtype, its target
     *  the output type the call names, and its call form is filed under the whole token, so two targets of
     *  one dtype are two cells with two calls. */
    @Test
    void keyedCellTokenAndCallForm() {
        assertEquals(DataType.FLOAT, cellBaseFromCode("F32>I64"));
        assertEquals(DataType.INT64, cellTargetFromCode("F32>I64"));
        assertEquals(DataType.FLOAT, cellBaseFromCode("F32"));
        assertEquals(null, cellTargetFromCode("F32"));
        assertEquals(DataType.FLOAT8_E5M2, cellTargetFromCode("BF16>F8_E5M2"));
        // The census writes string targets too (LaneUnderTest#coverageDtypeCode): a cast into UTF8 / UTF16 / UTF32.
        assertEquals(DataType.FLOAT, cellBaseFromCode("F32>UTF8"));
        assertEquals(DataType.UTF8, cellTargetFromCode("F32>UTF8"));
        assertEquals(DataType.UTF16, cellTargetFromCode("I64>UTF16"));
        assertEquals(DataType.UTF32, cellBaseFromCode("UTF32>F32"));
        for (DataType string : Arrays.asList(DataType.UTF8, DataType.UTF16, DataType.UTF32))
            assertEquals(string, cellTargetFromCode(LaneUnderTest.coverageKeyToken(DataType.FLOAT, string)));
        for (String unreadable : Arrays.asList("F32>", ">I64", "F32>I64>I32", "F32>X", "X>F32", "FLOAT"))
            assertEquals(null, cellBaseFromCode(unreadable), unreadable);
        assertThrows(IllegalArgumentException.class, () -> cellTargetFromCode("F32>X"));
        // DataType.INT64 is an alias of the enum constant LONG, and a label names the constant (as every case does).
        assertEquals("FLOAT>LONG", cellLabel(DataType.FLOAT, DataType.INT64));
        assertEquals("FLOAT", cellLabel(DataType.FLOAT, null));

        String report = "COVERAGE_BUILD_IARG cast 0 dataType 0 5\n"
                + "COVERAGE_CALL_FORM openvino cast F32>I64 dataType=I64 0=7\n"
                + "COVERAGE_CALL_FORM openvino cast F32>I32 dataType=I32 0=6\n";
        List<IArgRow> defaults = parseBuildIArgs(report).get("cast");
        Map<String, CallForm> forms = parseCallForms(report);
        assertEquals(7L, iArgsForCell(forms, "openvino", "cast", "F32>I64", defaults).get(0).defaultValue);
        assertEquals(6L, iArgsForCell(forms, "openvino", "cast", "F32>I32", defaults).get(0).defaultValue);
        assertTrue(defaults == iArgsForCell(forms, "openvino", "cast", "F32", defaults));
    }

    /**
     * ADR-0194 phase-4 gate (coordinator ruling 5f7c7d8f): the {@code "<LANE>:<RowProgramKind>"} families whose
     * swept alternatives must share their row sample's artifact. An OPEN {@link ExtentIdentityWitness} verdict for a
     * family in this set fails the case. A family is added when its lane serves every extent of a row from one
     * artifact. A COLLISION fails every case whether or not its family is listed.
     */
    static final Set<String> EXTENT_IDENTITY_FAILING = Collections.unmodifiableSet(new LinkedHashSet<>(
            Arrays.<String>asList()));

    // auditReplay: four setup invocations, then FOUR required emitted invocations.
    private static final int SETUP_INVOCATIONS = 4;
    private static final int REQUESTED_EMITTED_INVOCATIONS = 4;
    private static final int ITERATIONS = SETUP_INVOCATIONS + REQUESTED_EMITTED_INVOCATIONS;
    // RANDOM_SEED/seedIteration moved to KernelCatalogReference; available here via the static import above.

    // ROWS/COLS/M/K/N/EDGES/EDGE_SCALE/AXPY_TENSOR_ALPHAS moved to KernelCatalogConstruction
    // (shared with DelegationCatalogParityTest); available here via the static import above.

    /** axpy's tArg alpha: not the row default (1.0), exact in HALF. */
    private static final double AXPY_TARG_ALPHA = -1.75;

    /** The three alpha sources of generic/blas/axpy.cpp, in its precedence order. */
    private enum AxpyAlphaForm { TENSOR, TARG, DEFAULT }

    // ── Report parsing ──────────────────────────────────────────────────────────

    private static final Pattern COVERAGE_ROW = Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$", Pattern.MULTILINE);
    // ADR-0194: a registered lane's cell of a row's alternative extent set (KernelLaneCoverage.cpp forEachSweptCell),
    // spelled as a COVERAGE cell with the set's census row token "<row>@alt<i>".
    private static final Pattern COVERAGE_EXTENT_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_CELL (\\S+) (\\S+) (\\S+) (CENTRAL_TYPED_ADMISSION|SUPPLY|DECLINE|NATIVE_DEFERRED|DEVICE_BUILD_UNVERIFIED)(?: (\\S+)(?: (.*))?)?$", Pattern.MULTILINE);
    // COVERAGE_BUILD*/CONTRACT_ROW patterns and BuildRow/ScalarRow/IArgRow/LiteralIntRow/
    // IndexMovementRow/AlignmentRow/MatmulRow/SampleArgs moved to KernelCatalogConstruction (shared
    // with DelegationCatalogParityTest); available here via the static import above.
    // BuildRow/ScalarRow/IArgRow/IndexMovementRow/AlignmentRow/MatmulRow/LiteralIntRow/SampleArgs
    // all moved to KernelCatalogConstruction; available here via the static import above.

    /** {@code Case} is the construction-relevant {@link CatalogRow} (lane/dtype/build/scalars/
     *  iArgs/literalInts/indexMovement/alignments/matmul/sample, all inherited unqualified) plus the
     *  two admission-only fields {@link KernelCatalogConstruction.CatalogRow} deliberately omits. */
    private static final class Case extends CatalogRow {
        final String row;
        final String verdict;
        CoverageCell coverage;
        /** The output type a keyed cell's call names (ADR-0196: cast/bitcast/ggml_dequantize cells are keyed
         *  by (dtype, target)); null for a row whose output type is not a call argument. The call itself
         *  names it through the cell's call form iArgs ({@code iArgsForCell}); this keeps two keyed cells of
         *  one dtype distinct cases. */
        DataType target;
        /** The row op's registerPressureCuts in the lane-owned segment that delivered it, as the audit after the
         *  lane's emission proof states it (OpenVINO: the island sweep's cuts on the slot), one per run the case
         *  makes (a LEGACY reduction row runs two variants); an element is null when no lane-owned compiled entry
         *  stated it, and the list is null until an emitting run finished ({@link #laneRegisterPressureCuts}). */
        List<Integer> laneRegisterPressureCuts;
        /** How the case's caller-fed operands are stored ({@link KernelCatalogLayout}). */
        final InputLayout layout;
        /** The swept alternative the case runs ({@code alt<i>} or {@code form<name>} of the census row token
         *  {@code <row>@<selector>}, ADR-0194); null for the row's own sample. The case builds {@code row}'s op at the
         *  alternative's sample and call form, under the same verdict rules. */
        String extentSet;

        Case(LaneUnderTest lane, String row, DataType dtype, String verdict, BuildRow build,
             List<ScalarRow> scalars, List<IArgRow> iArgs, List<LiteralIntRow> literalInts,
             IndexMovementRow indexMovement, List<AlignmentRow> alignments, MatmulRow matmul,
             SampleArgs sample) {
            this(lane, row, dtype, verdict, build, scalars, iArgs, literalInts, indexMovement, alignments, matmul,
                    sample, InputLayout.C_DENSE);
        }

        private Case(LaneUnderTest lane, String row, DataType dtype, String verdict, BuildRow build,
                     List<ScalarRow> scalars, List<IArgRow> iArgs, List<LiteralIntRow> literalInts,
                     IndexMovementRow indexMovement, List<AlignmentRow> alignments, MatmulRow matmul,
                     SampleArgs sample, InputLayout layout) {
            super(lane, dtype, build, scalars, iArgs, literalInts, indexMovement, alignments, matmul, sample);
            this.row = row;
            this.verdict = verdict;
            this.layout = layout;
        }

        /** This served case, keyed target included, with its caller-fed operands stored in {@code layout}. */
        Case inLayout(InputLayout layout) {
            Case laid = new Case(lane, row, dtype, verdict, build, scalars, iArgs, literalInts, indexMovement,
                    alignments, matmul, sample, layout);
            laid.target = target;
            laid.extentSet = extentSet;
            laid.callDArgs = callDArgs;
            return laid;
        }

        Case(CoverageCell cell) {
            this(laneForEngineName(cell.engine), baseRowOf(cell.row), cellBaseFromCode(cell.dtypeCode), cell.verdict,
                    null, Collections.emptyList(), Collections.emptyList(), Collections.emptyList(),
                    null, Collections.emptyList(), null, SampleArgs.NONE);
            coverage = cell;
            target = cell.target();
            extentSet = extentSetOf(cell.row);
        }

        /** The census row token of the case: {@code row}, or {@code row@<selector>} for a swept alternative. */
        String rowLabel() {
            return extentSet == null ? row : row + "@" + extentSet;
        }

        /** {@code LANE/row/DTYPE/VERDICT} ({@code row@alt<i>} for an alternative extent set's case), then
         *  {@code @LAYOUT} for any layout but C_DENSE. */
        @Override
        public String toString() {
            return coverage == null ? lane.name() + "/" + rowLabel() + "/" + cellLabel(dtype, target) + "/" + verdict
                    + (layout == InputLayout.C_DENSE ? "" : "@" + layout)
                    : coverage.label();
        }
    }

    /**
     * What one census cell asks of this test (ADR-0168, "Acceptance and coverage").
     * <ul>
     *   <li>{@code SERVED}: the lane serves the call, through its own typed translation
     *       ({@code CENTRAL_TYPED_ADMISSION}, the only admission) or as the slot's native op running as a
     *       native region ({@code SUPPLY}, reported and never admitted); the case runs it and proves
     *       parity with native, a SUPPLY one through the supply oracle.</li>
     *   <li>{@code NATIVE}: the lane does not take the call, so the native op runs it. That is the
     *       contract, not a defect and not an expectation: no cause is listed, required or checked
     *       here, and no case is generated for it. A {@code NATIVE_DEFERRED} cell is the same fact for a
     *       body-less plan-level op (ADR-0169: CONTROL, LIST and HOST_EFFECT rows, e.g. the
     *       {@code autoregressive_decode} host loop): the plan runs the op itself, so no lane has a kernel to
     *       prove. Such a cell must name its own row ({@code NATIVE_DEFERRED:<row>}) and state why; one that does
     *       not is a defect.</li>
     *   <li>{@code DEFECT}: the cell cannot be read (unknown dtype code, a verdict that is neither
     *       CENTRAL_TYPED_ADMISSION, SUPPLY, a decline nor a well-formed NATIVE_DEFERRED), or the lane's admission
     *       accepted the call and its emission then failed ({@code EMISSION_DEFECT}) -- an implementation that
     *       exists and is broken.</li>
     * </ul>
     */
    private enum CoverageOutcome { SERVED, NATIVE, DEFECT, CENSUS_ONLY, UNKNOWN_ENGINE }

    /** {@code RouteCause::EMISSION_DEFECT}'s census spelling ({@code EMISSION_DEFECT:<row>}). */
    private static final String EMISSION_DEFECT_CAUSE = "EMISSION_DEFECT";

    /** These registered engines have no execution adapter in LaneUnderTest; their cells are still read. */
    private static final Map<String, String> CENSUS_ONLY_ENGINES = censusOnlyEngines();

    private static Map<String, String> censusOnlyEngines() {
        Map<String, String> engines = new LinkedHashMap<>();
        engines.put("metal", "LaneUnderTest has no Metal execution adapter; census assertions still apply");
        engines.put("levelzero", "LaneUnderTest has no Level Zero execution adapter; census assertions still apply");
        engines.put("hexagon", "LaneUnderTest has no Hexagon execution adapter; census assertions still apply");
        return Collections.unmodifiableMap(engines);
    }

    private static final class CoverageCell {
        final String engine;
        final String row;
        final String dtypeCode;
        final String verdict;
        final String cause;
        final String detail;

        CoverageCell(Matcher match) {
            engine = match.group(1);
            row = match.group(2);
            dtypeCode = match.group(3);
            verdict = match.group(4);
            cause = match.group(5) == null ? "" : match.group(5);
            detail = match.group(6) == null ? "" : match.group(6);
        }

        /** The lane serves the cell: CENTRAL_TYPED_ADMISSION (its own typed translation, the only admission)
         *  or SUPPLY (the native op running as a native region, reported and never admitted). */
        boolean served() {
            return "CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict);
        }

        /** The keyed cell's target ({@code I64} of {@code F32>I64}); null for an unkeyed or unreadable token. */
        DataType target() {
            return cellBaseFromCode(dtypeCode) == null ? null : cellTargetFromCode(dtypeCode);
        }

        /** A NATIVE_DEFERRED cell as the census writes it (KernelLaneCoverage.cpp centralLaneCoverage): the cause names
         *  the row whose plan mechanism runs the op ({@code NATIVE_DEFERRED:<row>}) and the detail states that
         *  mechanism -- the one rule KernelLaneCoverageTest#cellMetadataProblems holds every such cell to. */
        boolean deferredCellNamesItsRow() {
            return cause.equals("NATIVE_DEFERRED:" + row) && !detail.trim().isEmpty();
        }

        CoverageOutcome outcome() {
            if (laneForEngineName(engine) == null && !CENSUS_ONLY_ENGINES.containsKey(engine))
                return CoverageOutcome.UNKNOWN_ENGINE;
            if (cellBaseFromCode(dtypeCode) == null) return CoverageOutcome.DEFECT;
            if (!served()) {
                if ("NATIVE_DEFERRED".equals(verdict))
                    return deferredCellNamesItsRow() ? CoverageOutcome.NATIVE : CoverageOutcome.DEFECT;
                return "DECLINE".equals(verdict) && !cause.startsWith(EMISSION_DEFECT_CAUSE)
                        ? CoverageOutcome.NATIVE : CoverageOutcome.DEFECT;
            }
            return CENSUS_ONLY_ENGINES.containsKey(engine) ? CoverageOutcome.CENSUS_ONLY : CoverageOutcome.SERVED;
        }

        String label() {
            LaneUnderTest lane = laneForEngineName(engine);
            DataType dtype = cellBaseFromCode(dtypeCode);
            return (lane == null ? engine : lane.name()) + "/" + row + "/"
                    + (dtype == null ? dtypeCode : cellLabel(dtype, target())) + "/" + verdict;
        }

        String message() {
            return "COVERAGE " + engine + " " + row + " " + dtypeCode + " " + verdict
                    + " cause=" + cause + " detail=" + detail;
        }

        void assertOutcome() {
            CoverageOutcome result = outcome();
            assertFalse(result == CoverageOutcome.UNKNOWN_ENGINE, message() + ": unknown census engine");
            assertFalse(result == CoverageOutcome.DEFECT, message() + ": census defect");
            if (result == CoverageOutcome.CENSUS_ONLY)
                System.out.println(message() + ": " + CENSUS_ONLY_ENGINES.get(engine));
        }
    }

    private static List<CoverageCell> parseCoverageCells(String report) {
        List<CoverageCell> cells = new ArrayList<>();
        Set<String> identities = new HashSet<>();
        for (String line : report.split("\\R")) {
            if (line.startsWith("COVERAGE ")) {
                Matcher match = COVERAGE_ROW.matcher(line);
                assertTrue(match.matches(), "Malformed census cell: " + line);
                CoverageCell cell = new CoverageCell(match);
                assertTrue(identities.add(cell.engine + "/" + cell.row + "/" + cell.dtypeCode),
                        "Duplicate census cell: " + line);
                cells.add(cell);
            }
        }
        assertFalse(cells.isEmpty(), "Catalog contains no COVERAGE cells");
        return cells;
    }

    /** The report's COVERAGE_EXTENT_CELL cells (ADR-0194): each a cell of a row's alternative extent set, its row
     *  token {@code <row>@alt<i>}. Empty when no row declares a set. */
    private static List<CoverageCell> parseExtentCells(String report) {
        List<CoverageCell> cells = new ArrayList<>();
        Set<String> identities = new HashSet<>();
        for (String line : report.split("\\R")) {
            if (!line.startsWith("COVERAGE_EXTENT_CELL ")) continue;
            Matcher match = COVERAGE_EXTENT_ROW.matcher(line);
            assertTrue(match.matches(), "Malformed extent-set cell: " + line);
            CoverageCell cell = new CoverageCell(match);
            assertTrue(extentSetOf(cell.row) != null,
                    "Swept-alternative cell without a <row>@<alt<i>|form<name>|graph...> token: " + line);
            assertTrue(identities.add(cell.engine + "/" + cell.row + "/" + cell.dtypeCode),
                    "Duplicate extent-set cell: " + line);
            cells.add(cell);
        }
        return cells;
    }

    /** Every census cell cases are generated from: the rows' own COVERAGE cells, then their extent sets'. */
    private static List<CoverageCell> parseCaseCells(String report) {
        List<CoverageCell> cells = new ArrayList<>(parseCoverageCells(report));
        cells.addAll(parseExtentCells(report));
        return cells;
    }

    @Test
    void coverageClassifierRunsDeclinesNativeAndRejectsDefects() {
        List<CoverageCell> cells = parseCoverageCells(
                "COVERAGE acl example F32 DECLINE LANE_REJECT:BOUNDED_LOOP fixed op graph\n"
                + "COVERAGE vulkan example F64 DECLINE CENTRAL_NO_PROGRAM operand placement\n"
                + "COVERAGE stablehlo example I32 DECLINE TEMPLATE:SCAN:UNSPECIFIED no cause this test knows\n"
                + "COVERAGE unexpected_engine example F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE openvino example F32 DECLINE EMISSION_DEFECT:example emission threw\n");
        assertEquals(5, cells.size());
        // A decline is the native op running, whatever its cause: nothing is listed for it.
        for (CoverageCell decline : cells.subList(0, 3)) {
            assertEquals(CoverageOutcome.NATIVE, decline.outcome(), decline.message());
            decline.assertOutcome();
            laneRowParity(new Case(decline));
        }
        assertEquals(CoverageOutcome.UNKNOWN_ENGINE, cells.get(3).outcome());
        assertThrows(AssertionError.class, cells.get(3)::assertOutcome);
        // The lane accepted the call and then failed to emit it: an implementation that is broken.
        assertEquals(CoverageOutcome.DEFECT, cells.get(4).outcome());
        AssertionError defect = assertThrows(AssertionError.class, cells.get(4)::assertOutcome);
        assertTrue(defect.getMessage().contains(cells.get(4).message()));
        for (String verdict : Arrays.asList("NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED")) {
            CoverageCell cell = parseCoverageCells("COVERAGE acl example F32 " + verdict
                    + " LANE_REJECT:BOUNDED_LOOP incomplete evidence\n").get(0);
            assertEquals(CoverageOutcome.DEFECT, cell.outcome());
            assertThrows(AssertionError.class, cell::assertOutcome);
        }
        // A body-less plan-level op's cell (ADR-0169 CONTROL / LIST / HOST_EFFECT): the plan runs the op, so there is
        // no lane kernel to prove -- the same fact as a decline, no case. It must name its own row and say why;
        // a NATIVE_DEFERRED cell naming another row, or giving no reason, is still a census defect.
        CoverageCell deferred = parseCoverageCells("COVERAGE acl example F32 NATIVE_DEFERRED NATIVE_DEFERRED:example "
                + "example is a plan control op: its body ops are plan slots with rows of their own\n").get(0);
        assertEquals(CoverageOutcome.NATIVE, deferred.outcome(), deferred.message());
        deferred.assertOutcome();
        laneRowParity(new Case(deferred));
        for (String malformed : Arrays.asList(
                "COVERAGE acl example F32 NATIVE_DEFERRED NATIVE_DEFERRED:other runs as a native callback\n",
                "COVERAGE acl example F32 NATIVE_DEFERRED NATIVE_DEFERRED:example\n")) {
            CoverageCell cell = parseCoverageCells(malformed).get(0);
            assertEquals(CoverageOutcome.DEFECT, cell.outcome(), cell.message());
            assertThrows(AssertionError.class, cell::assertOutcome);
        }
        assertThrows(AssertionError.class, () -> parseCoverageCells("COVERAGE acl example F32 BAD_VERDICT\n"));
        CoverageCell missingDtype = parseCoverageCells("COVERAGE acl example NEW_TYPE CENTRAL_TYPED_ADMISSION\n").get(0);
        assertEquals(CoverageOutcome.DEFECT, missingDtype.outcome());
        assertThrows(AssertionError.class, missingDtype::assertOutcome);
        for (String engine : CENSUS_ONLY_ENGINES.keySet()) {
            CoverageCell admission = parseCoverageCells("COVERAGE " + engine + " example F32 CENTRAL_TYPED_ADMISSION\n").get(0);
            assertEquals(CoverageOutcome.CENSUS_ONLY, admission.outcome());
            admission.assertOutcome();
            CoverageCell decline = parseCoverageCells("COVERAGE " + engine + " example F32 DECLINE CENTRAL_NO_PROGRAM no program\n").get(0);
            assertEquals(CoverageOutcome.NATIVE, decline.outcome());
            laneRowParity(new Case(decline));
        }
    }

    /** Row-level coverage (ADR-0168, "Acceptance and coverage"): a backend covers a row when a
     *  kernel spec implementation exists for it there, which the census shows as at least one
     *  CENTRAL_TYPED_ADMISSION cell. Which dtypes that implementation takes is not part of the answer.
     *  A SUPPLY cell is the native op running as a native region, never an implementation: a row only
     *  SUPPLY cells serve is a native region, however many dtypes they cover. */
    @Test
    void rowCoverageCountsImplementationsNotDtypeCells() {
        List<CoverageCell> cells = parseCoverageCells(
                "COVERAGE openvino implemented F32 CENTRAL_TYPED_ADMISSION\n"
                + "COVERAGE openvino implemented F64 DECLINE LANE_COMPUTE_TYPE not exact for DOUBLE\n"
                + "COVERAGE openvino implemented I32 SUPPLY NATIVE_SLOT\n"
                + "COVERAGE openvino supplied F32 SUPPLY NATIVE_SLOT\n"
                + "COVERAGE openvino supplied F64 DECLINE LANE_COMPUTE_TYPE not exact for DOUBLE\n"
                + "COVERAGE openvino absent F32 DECLINE CENTRAL_NO_PROGRAM no program\n");
        Map<String, Map<RowCoverage, Set<String>>> coverage = rowCoverage(cells);
        assertEquals(Collections.singleton("openvino"), coverage.keySet());
        Map<RowCoverage, Set<String>> openvino = coverage.get("openvino");
        assertEquals(Collections.singleton("implemented"), openvino.get(RowCoverage.IMPLEMENTED),
                "a row with a CENTRAL_TYPED_ADMISSION cell is implemented, whatever else it supplies or declines");
        assertEquals(Collections.singleton("supplied"), openvino.get(RowCoverage.NATIVE_REGION),
                "a row only SUPPLY cells serve is a native region, never an implementation");
        assertFalse(openvino.get(RowCoverage.IMPLEMENTED).contains("supplied"),
                "a SUPPLY cell is not admission: it never makes its row implemented");
        assertEquals(Collections.singleton("absent"), openvino.get(RowCoverage.NATIVE));
    }

    /** How a backend stands toward one row, whatever the dtype. */
    private enum RowCoverage {
        /** A kernel spec implementation exists on this backend: some call is a CENTRAL_TYPED_ADMISSION there. */
        IMPLEMENTED,
        /** No call is admitted; the backend keeps the row inside its segment as a native region (SUPPLY). */
        NATIVE_REGION,
        /** The native op runs the row. */
        NATIVE
    }

    /** engine -> coverage -> rows, derived from the cells: no list is kept anywhere. */
    private static Map<String, Map<RowCoverage, Set<String>>> rowCoverage(List<CoverageCell> cells) {
        Map<String, Map<String, RowCoverage>> best = new LinkedHashMap<>();
        for (CoverageCell cell : cells) {
            RowCoverage seen = "CENTRAL_TYPED_ADMISSION".equals(cell.verdict) ? RowCoverage.IMPLEMENTED
                    : "SUPPLY".equals(cell.verdict) ? RowCoverage.NATIVE_REGION : RowCoverage.NATIVE;
            best.computeIfAbsent(cell.engine, engine -> new LinkedHashMap<>())
                    .merge(cell.row, seen, (a, b) -> a.compareTo(b) <= 0 ? a : b);
        }
        Map<String, Map<RowCoverage, Set<String>>> result = new LinkedHashMap<>();
        for (Map.Entry<String, Map<String, RowCoverage>> engine : best.entrySet()) {
            Map<RowCoverage, Set<String>> byCoverage = new LinkedHashMap<>();
            for (RowCoverage coverage : RowCoverage.values()) byCoverage.put(coverage, new TreeSet<>());
            for (Map.Entry<String, RowCoverage> row : engine.getValue().entrySet())
                byCoverage.get(row.getValue()).add(row.getKey());
            result.put(engine.getKey(), byCoverage);
        }
        return result;
    }

    // Package-visible (not private): KernelSpecLegacyIdentityParityTest reuses this exact
    // coverageEngineName lookup instead of re-deriving a second one.
    static LaneUnderTest laneForEngineName(String engineName) {
        for (LaneUnderTest lane : LaneUnderTest.values()) {
            if (lane.coverageEngineName.equals(engineName)) return lane;
        }
        return null;
    }

    // dtypeFromCode/parseDefault/parseBuildRows/parseBuildScalars/parseBuildIArgs/
    // parseBuildLiteralInts/parseIndexMovement/parseAlignments/parseMatmulRows/parseSampleArgs/
    // contractField all moved to KernelCatalogConstruction; available here via the static import.

    // ── Case generation ─────────────────────────────────────────────────────────

    /** Comma-separated case names (e.g. {@code CPU_MLIR/moments/FLOAT/EMIT}) to run alone. Surefire's
     *  {@code -Dtest=Class#method[i]} selects no JUnit 5 parameterized invocation, so one case is replayed
     *  through {@code -Dkernelspec.rowParity.cases=...} instead. Unset runs every case. */
    private static final String CASES_PROPERTY = "kernelspec.rowParity.cases";

    /** Comma-separated registered row names (e.g. {@code range,cumprod_bp}) whose cells are the only
     *  ones generated: native sweeps the named rows only ({@code NativeOps#kernelSpecRowSweepReport}).
     *  Unset, the rows are derived from {@link #CASES_PROPERTY} or {@code -Dtest.cases.match}
     *  ({@link #rowsSelectedByFilters}), so a filtered run never pays for the whole-catalog sweep;
     *  only an unfiltered run generates every row. Both filters still apply to what is generated. */
    private static final String ROWS_PROPERTY = "kernelspec.rowParity.rows";

    /** Comma-separated {@link InputLayout} names every served cell is also run in, besides C_DENSE, which
     *  always runs. Unset: every layout. A case label carries {@code @LAYOUT} for any layout but C_DENSE. */
    private static final String LAYOUTS_PROPERTY = "kernelspec.rowParity.layouts";

    /** {@code true}: {@link #reportCoverageCaseGeneration} echoes every census cell's {@code COVERAGE} and
     *  {@code COVERAGE_CELL_REASON} lines, the whole catalog's when {@link #ROWS_PROPERTY} is unset. A named-row
     *  run echoes its rows' lines without it. The reason line is the only one that carries a SUPPLY cell's reason.
     *  The whole catalog's report also has one {@code COVERAGE_ONE_VALUE_WHOLE} line per lane, which is echoed too:
     *  its {@code dropped=} counts the echoed reason lines that carry the one-value whole-form suffix. */
    private static final String ECHO_CELLS_PROPERTY = "kernelspec.rowParity.echoCells";

    /** The layouts {@link #LAYOUTS_PROPERTY} selects, C_DENSE excluded, in declaration order. A name that
     *  is no layout fails ({@code InputLayout.valueOf}) instead of selecting nothing. */
    private static List<InputLayout> nonDenseLayoutsUnderTest() {
        String names = System.getProperty(LAYOUTS_PROPERTY, "").trim();
        List<String> named = names.isEmpty() ? Collections.emptyList() : Arrays.asList(names.split("\\s*,\\s*"));
        for (String name : named) InputLayout.valueOf(name);
        List<InputLayout> layouts = new ArrayList<>();
        for (InputLayout layout : InputLayout.values()) {
            if (layout == InputLayout.C_DENSE) continue;
            if (named.isEmpty() || named.contains(layout.name())) layouts.add(layout);
        }
        return layouts;
    }

    /** The label suffix of each layout a case can carry: none for C_DENSE, {@code @LAYOUT} otherwise. */
    private static List<String> layoutSuffixes() {
        List<String> suffixes = new ArrayList<>();
        suffixes.add("");
        for (InputLayout layout : nonDenseLayoutsUnderTest()) suffixes.add("@" + layout);
        return suffixes;
    }

    /** The catalog text for the cells of {@code rows} alone: the inventory, those rows'
     *  {@code COVERAGE} lines and the {@code COVERAGE_BUILD} section
     *  ({@code NativeOps#kernelSpecRowSweepReport}). A case factory that names its rows reads
     *  this, so native sweeps those rows and not every lane, row and dtype before the first case.
     *  A name that is not a registered row (an alias, a misspelling) fails here instead of
     *  selecting no cell. */
    private static String rowSweepReport(Collection<String> rows, String what) {
        String names = String.join(",", rows);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(names);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), what + " rows " + names + ": " + report);
        return report;
    }

    /** The catalog text an unfiltered case factory reads: the inventory plus the catalog check's
     *  coverage section ({@code kernelSpecCatalogSectionReport("coverage")}: every row's
     *  {@code COVERAGE} lines and the {@code COVERAGE_BUILD} section). That is every line the row
     *  sweep carries, for every row, without the catalog check's other sections, which no case
     *  factory reads. */
    private static String wholeCatalogCoverageReport() {
        // Batch-shared when two or more consumer classes run (SharedCatalogReport, ADR-0202 Decision 6); either
        // section's native failure throws there.
        return SharedCatalogReport.catalogSectionReport(SharedCatalogReport.INVENTORY) + "\n"
                + SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE);
    }

    /** Every verdict a census COVERAGE line carries ({@code NativeOps#kernelSpecCoverageCensusReport}). */
    private static final List<String> COVERAGE_VERDICTS = Arrays.asList(
            "CENTRAL_TYPED_ADMISSION", "SUPPLY", "DECLINE", "NATIVE_DEFERRED", "DEVICE_BUILD_UNVERIFIED");

    /** A registered row's name on the inventory's {@code CONTRACT_ROW "<row>" ...} line. */
    private static final Pattern INVENTORY_ROW = Pattern.compile(
            "^CONTRACT_ROW \"([^\"]+)\"(?:[^\\r\\n]* extentSets=(\\d+))?", Pattern.MULTILINE);

    /** The row of a case label {@code LANE/row/DTYPE/VERDICT}; a row name may itself hold '/'. */
    private static String rowOfLabel(String label) {
        int first = label.indexOf('/');
        int last = label.lastIndexOf('/');
        int dtypeStart = last > 0 ? label.lastIndexOf('/', last - 1) : -1;
        if (first < 0 || dtypeStart <= first)
            throw new IllegalArgumentException("-D" + CASES_PROPERTY + ": '" + label + "' is not LANE/row/DTYPE/VERDICT");
        return label.substring(first + 1, dtypeStart);
    }

    /** Whether {@code pattern} finds a match in some label a cell of {@code row} can carry. A keyed cell's
     *  label holds {@code BASE>TARGET} over the census vocabulary ({@link KernelCatalogConstruction#COVERAGE_DTYPE_CODES});
     *  those labels are enumerated only for a regex that names '>', the one character no unkeyed label holds. */
    private static boolean labelCanMatch(Pattern pattern, List<String> engines, String row) {
        List<String> suffixes = layoutSuffixes();
        for (String engine : engines)
            for (DataType dtype : DataType.values())
                for (String verdict : COVERAGE_VERDICTS)
                    for (String suffix : suffixes)
                        if (pattern.matcher(engine + "/" + row + "/" + dtype + "/" + verdict + suffix).find()) return true;
        if (pattern.pattern().indexOf('>') < 0) return false;
        for (String engine : engines)
            for (String baseCode : COVERAGE_DTYPE_CODES)
                for (String targetCode : COVERAGE_DTYPE_CODES)
                    for (String verdict : COVERAGE_VERDICTS)
                        for (String suffix : suffixes)
                            if (pattern.matcher(engine + "/" + row + "/" + cellLabel(dtypeFromCode(baseCode),
                                    dtypeFromCode(targetCode)) + "/" + verdict + suffix).find()) return true;
        return false;
    }

    /**
     * The rows the active case filters can select, so native sweeps those rows alone
     * ({@code NativeOps#kernelSpecRowSweepReport}) instead of the whole catalog, which costs about
     * an hour on a device backend before the first case exists. {@link #ROWS_PROPERTY} names them
     * directly; {@link #CASES_PROPERTY} names labels whose rows are read off the label; a
     * {@code test.cases.match} regex keeps every registered row ({@code kernelSpecCatalogInventoryReport},
     * which runs no lane) for which some label it can carry matches. Null when no filter narrows
     * the rows: only an unfiltered run is the whole catalog.
     */
    private static Set<String> rowsSelectedByFilters(Set<String> selectedCases) {
        String rows = System.getProperty(ROWS_PROPERTY, "").trim();
        if (!rows.isEmpty()) return new TreeSet<>(Arrays.asList(rows.split(",")));
        if (!selectedCases.isEmpty()) {
            Set<String> named = new TreeSet<>();
            for (String label : selectedCases) named.add(baseRowOf(rowOfLabel(label)));
            return named;
        }
        String match = CaseFilterExtension.matchProperty();
        if (match == null) return null;
        Pattern pattern = Pattern.compile(match);
        List<String> engines = new ArrayList<>();
        for (LaneUnderTest lane : LaneUnderTest.values()) engines.add(lane.name());
        engines.addAll(CENSUS_ONLY_ENGINES.keySet());
        String inventory = Nd4j.getNativeOps().kernelSpecCatalogInventoryReport();
        assertFalse(inventory.startsWith("CATALOG_INVENTORY_ERROR"), inventory);
        Set<String> matched = new TreeSet<>();
        Matcher row = INVENTORY_ROW.matcher(inventory);
        while (row.find()) {
            // A row's alternative extent sets carry their own row tokens ("<row>@alt<i>"); a filter naming one selects
            // its row, whose sweep also sweeps its sets.
            int extentSets = row.group(2) == null ? 0 : Integer.parseInt(row.group(2));
            boolean matches = labelCanMatch(pattern, engines, row.group(1));
            for (int set = 0; set < extentSets && !matches; set++)
                matches = labelCanMatch(pattern, engines, row.group(1) + "@alt" + set);
            if (matches) matched.add(row.group(1));
        }
        return matched;
    }

    private static Stream<Case> casesStream() {
        String only = System.getProperty(CASES_PROPERTY, "").trim();
        Set<String> selected = only.isEmpty() ? Collections.emptySet() : new TreeSet<>(Arrays.asList(only.split(",")));
        // A fromLog rerun selects invocations by index, which only the case list of the logged run
        // reproduces. A log with no failure of this class needs no case; one with failures needs
        // the same row scope the logged run had -- never a silent whole-catalog sweep.
        if (CaseFilterExtension.fromLogProperty() != null
                && !CaseFilterExtension.fromLogNamesClass(KernelSpecLaneRowParityTest.class)) {
            return Stream.empty();
        }
        Set<String> scope = rowsSelectedByFilters(selected);
        if (scope == null && CaseFilterExtension.fromLogProperty() != null) {
            fail("-Dtest.cases.fromLog reruns this class's failures by invocation index, which needs the "
                    + "unfiltered whole-catalog case list (an hour-long sweep on a device backend). Rerun the "
                    + "failed cases by label instead: -D" + CASES_PROPERTY + "=<LANE/row/DTYPE/VERDICT,...>");
        }
        if (scope != null && scope.isEmpty()) return Stream.empty();
        NativeOps nativeOps = Nd4j.getNativeOps();
        String rows = scope == null ? "" : String.join(",", scope);
        String report = rows.isEmpty() ? wholeCatalogCoverageReport() : nativeOps.kernelSpecRowSweepReport(rows);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "rows " + rows + ": " + report);
        return casesOfReport(report, selected).stream();
    }

    /**
     * Every case one catalog or row-sweep report holds, as {@link #casesStream} runs them: a case per served cell
     * (and per other layout of it), a coverage case per DEFECT / UNKNOWN_ENGINE / CENSUS_ONLY cell, none for a
     * NATIVE cell. {@code selected} non-empty keeps only the named labels (an UNKNOWN_ENGINE cell always stays).
     */
    private static List<Case> casesOfReport(String report, Set<String> selected) {
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literalInts = parseBuildLiteralInts(report);
        Map<String, IndexMovementRow> indexMovements = parseIndexMovement(report);
        Map<String, List<AlignmentRow>> alignments = parseAlignments(report);
        Map<String, MatmulRow> matmulRows = parseMatmulRows(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        Map<String, CallForm> callForms = parseCallForms(report);

        List<Case> cases = new ArrayList<>();
        for (CoverageCell cell : parseCaseCells(report)) {
            // A call the lane does not take runs the native op: there is nothing to prove and no case.
            if (cell.outcome() == CoverageOutcome.NATIVE) continue;
            // An alternative extent set's cell (row token "<row>@alt<i>") builds its row's op from the row's metadata,
            // at the set's own sample and call form, both filed under the set's token.
            String row = baseRowOf(cell.row);
            Case c;
            if (cell.outcome() != CoverageOutcome.SERVED) {
                c = new Case(cell);
            } else {
                c = new Case(laneForEngineName(cell.engine), row, cellBaseFromCode(cell.dtypeCode), cell.verdict,
                        builds.get(row), scalars.getOrDefault(row, Collections.emptyList()),
                        iArgsForCell(callForms, cell.engine, cell.row, cell.dtypeCode,
                                iArgs.getOrDefault(row, Collections.emptyList())),
                        literalIntsOfToken(literalInts, cell.row),
                        indexMovements.get(row), alignments.getOrDefault(row, Collections.emptyList()),
                        matmulRows.get(row), sampleOfToken(samples, cell.row));
                c.target = cell.target();
                c.callDArgs = dArgsForCell(callForms, cell.engine, cell.row, cell.dtypeCode);
                c.extentSet = extentSetOf(cell.row);
            }
            if (cell.outcome() == CoverageOutcome.UNKNOWN_ENGINE || selected.isEmpty() || selected.contains(c.toString()))
                cases.add(c);
            // A served cell also runs over each other layout of its caller-fed operands: the same values,
            // stored F-dense or strided, through the lane graph without the identity pad (buildLaneGraph).
            if (cell.outcome() != CoverageOutcome.SERVED) continue;
            for (InputLayout layout : nonDenseLayoutsUnderTest()) {
                Case laid = c.inLayout(layout);
                if (selected.isEmpty() || selected.contains(laid.toString())) cases.add(laid);
            }
        }
        return cases;
    }

    // fmaPolicy: focused native-materialization regression provider.
    // Reuse the existing native oracle, raw-bit edges, four-call execution audit,
    // and lane forcing. Unlike casesStream(), DECLINE/SUPPLY is a failure here.
    static Stream<Object[]> twoProductFmaCases() {
        Set<String> rows = new TreeSet<>(Arrays.asList(
                "rationaltanh_bp", "scalar/SXELogitsSmoother",
                "transform_strict/MishDerivative", "transform_strict/PreciseGELUDerivative",
                "transform_strict/RationalTanhDerivative"));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        if (Nd4j.backends().isCudaAvailable()) {
            lanes.addAll(Arrays.asList(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX));
        } else if (LaneUnderTest.VULKAN.available()) {
            lanes.add(LaneUnderTest.VULKAN);
        } else {
            lanes.add(LaneUnderTest.CPU_MLIR);
        }
        Set<String> missing = new TreeSet<>();
        for (LaneUnderTest lane : lanes)
            for (String row : rows)
                for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.DOUBLE))
                    missing.add(lane.name() + "/" + row + "/" + dtype);
        String report = rowSweepReport(rows, "two-product FMA");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            DataType dtype = cellBaseFromCode(m.group(3));
            DataType target = cellTargetFromCode(m.group(3));
            if (lane == null || !lanes.contains(lane) || !rows.contains(row)
                    || (dtype != DataType.FLOAT && dtype != DataType.DOUBLE)
                    || (target != null && target != dtype)) continue;
            String label = lane.name() + "/" + row + "/" + dtype;
            assertTrue(missing.remove(label), "Duplicate coverage case " + label);
            String verdict = m.group(4);
            Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                    scalars.getOrDefault(row, Collections.emptyList()),
                    iArgs.getOrDefault(row, Collections.emptyList()),
                    literals.getOrDefault(row, Collections.emptyList()),
                    null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
            c.target = target;
            result.add(new Object[] {label, (Runnable) () -> {
                assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label + ": native-derived boundary must emit, not decline/supply");
                new KernelSpecLaneRowParityTest().laneRowParity(c);
            }});
        }
        assertTrue(missing.isEmpty(), "Missing required native two-product cases: " + missing);
        return result.stream();
    }

    // logPoissonClampCases: the LogPoissonLoss / LogPoissonLossFull rows evaluate native's clamped sd_exp of c
    // (sdExp in KernelSpecOpTable.cpp; ops.h LogPoissonLoss and LogPoissonLossFull::op_logic). operandFor sweeps c
    // past the clamp (+-100, +-88.5) and at it, so a row that loses the clamp (the raw exp it had) gives inf, or
    // drops e^-88, where native gives expf(+-88). Every admitted cell of both rows on every available lane, FLOAT,
    // HALF and BFLOAT16; at least one admitted FLOAT cell per row is required, else there is no witness.
    private static final Set<String> LOG_POISSON_ROWS = new TreeSet<>(Arrays.asList(
            "pairwise/LogPoissonLoss", "pairwise/LogPoissonLossFull"));

    static Stream<Object[]> logPoissonClampCases() {
        Set<LaneUnderTest> targetLanes = new TreeSet<>(Arrays.asList(LaneUnderTest.CPU_MLIR,
                LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
                LaneUnderTest.PTX, LaneUnderTest.VULKAN));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : targetLanes) if (lane.available()) lanes.add(lane);
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16);
        String report = rowSweepReport(LOG_POISSON_ROWS, "LogPoissonLoss exp clamp");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        List<Object[]> result = new ArrayList<>();
        Set<String> rowsWithFloatCase = new TreeSet<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            DataType dtype = dtypeFromCode(m.group(3));
            if (lane == null || !lanes.contains(lane) || !LOG_POISSON_ROWS.contains(row) || !dtypes.contains(dtype)) continue;
            String verdict = m.group(4);
            if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) continue;
            if (dtype == DataType.FLOAT) rowsWithFloatCase.add(row);
            String label = lane.name() + "/" + row + "/" + dtype;
            Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                    scalars.getOrDefault(row, Collections.emptyList()),
                    iArgs.getOrDefault(row, Collections.emptyList()),
                    literals.getOrDefault(row, Collections.emptyList()),
                    null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
            result.add(new Object[] {label, (Runnable) () -> new KernelSpecLaneRowParityTest().laneRowParity(c)});
        }
        if (!lanes.isEmpty()) {
            assertEquals(LOG_POISSON_ROWS, rowsWithFloatCase, "LogPoissonLoss exp clamp: every row needs an admitted"
                    + " FLOAT cell on one of " + lanes + " to witness native's clamp");
        }
        return casesOrLanesAbsent(result, targetLanes, "LogPoissonLoss exp clamp" + LOG_POISSON_ROWS);
    }

    // mamba2SsmClampCases: mamba2_ssm's decay is native's clamped sd_exp of A * dt (sdExp in
    // RecurrentScanContract.cpp; helpers/cpu/mamba2_ssm.cpp:108, helpers/cuda/mamba2_ssm.cu:91). operandFor sweeps A
    // and dt so the product passes the clamp on both sides; a program that loses the clamp (the raw exp it had) gives
    // inf or a larger decay where native gives expf(88). Every admitted cell on every available lane, FLOAT, HALF and
    // BFLOAT16, and on every artifact with native kernels a REFERENCE case per dtype: the reference lane runs the
    // row's RecurrentScanContract program itself (RefWholeLane's carried region, ReferenceKernelLane.cpp's
    // scan/token-region asserts; CarriedStageHooks.h's emitRecurrentScanProgram), so it is held bit-exact to native
    // over the same operands whether or not any lane admits the row.
    static Stream<Object[]> mamba2SsmClampCases() {
        Set<LaneUnderTest> targetLanes = new TreeSet<>(Arrays.asList(LaneUnderTest.CPU_MLIR,
                LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO, LaneUnderTest.TRITON, LaneUnderTest.NVRTC,
                LaneUnderTest.PTX, LaneUnderTest.VULKAN));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : targetLanes) if (lane.available()) lanes.add(lane);
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16);
        Set<String> rows = Collections.singleton("mamba2_ssm");
        String report = rowSweepReport(rows, "mamba2_ssm exp clamp");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        List<Object[]> result = new ArrayList<>();
        Map<DataType, Case> referenceCases = new LinkedHashMap<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            DataType dtype = dtypeFromCode(m.group(3));
            if (lane == null || !rows.contains(row) || !dtypes.contains(dtype)) continue;
            String verdict = m.group(4);
            Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                    scalars.getOrDefault(row, Collections.emptyList()),
                    iArgs.getOrDefault(row, Collections.emptyList()),
                    literals.getOrDefault(row, Collections.emptyList()),
                    null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
            if (!referenceCases.containsKey(dtype)) referenceCases.put(dtype, c);
            if (!lanes.contains(lane) || !"CENTRAL_TYPED_ADMISSION".equals(verdict)) continue;
            String label = lane.name() + "/" + row + "/" + dtype;
            result.add(new Object[] {label, (Runnable) () -> new KernelSpecLaneRowParityTest().laneRowParity(c)});
        }
        assertTrue(referenceCases.containsKey(DataType.FLOAT), "the census has no FLOAT cell for mamba2_ssm");
        for (Map.Entry<DataType, Case> entry : referenceCases.entrySet()) {
            String label = "REFERENCE/mamba2_ssm/" + entry.getKey();
            Case c = entry.getValue();
            result.add(new Object[] {label, (Runnable) () -> referenceLaneMatchesNative(label, c)});
        }
        return casesOrLanesAbsent(result, targetLanes, "mamba2_ssm exp clamp" + rows);
    }

    /**
     * The row evaluated on the reference lane ({@link #referenceLaneOracle}) beside native's helpers-off value
     * ({@code nativePrimitiveReferenceOutputs}) over the harness's operands for every iteration and every output, bit
     * for bit. The reference
     * lane must answer the row: a row with a central program that it declines is a failure here, never a skip.
     */
    private static void referenceLaneMatchesNative(String label, Case c) {
        assumeTrue(!PjrtCpuOracle.activeArtifactHasNoNativeKernels(),
                label + ": this artifact has no native kernels to hold the reference lane to");
        int numInputs = numInputsFor(c);
        for (int it = 0; it < ITERATIONS; it++) {
            INDArray[] inputs = new INDArray[numInputs];
            for (int i = 0; i < numInputs; i++) inputs[i] = operandFor(c, i, it);
            INDArray[] expected = nativePrimitiveReferenceOutputs(c, inputs, it);
            ReferenceLaneResult reference = referenceLaneOracle(c, inputs, it);
            assertTrue(reference.outputs != null, label + " iteration=" + it
                    + ": the reference lane must answer the row (its carried region runs RECURRENT_SCAN): "
                    + reference.verdict);
            assertEquals(expected.length, reference.outputs.length,
                    label + " iteration=" + it + ": output count, native vs the reference lane");
            for (int k = 0; k < expected.length; k++) {
                WholeSpaceLaneRun.assertBitExact(label + " iteration=" + it + " output " + k
                        + " reference lane vs native", expected[k], reference.outputs[k]);
            }
        }
    }

    // constantGenProbeSampleCases: focused regression provider for the cov-constant-gen
    // KernelSpec probe/trait fixes -- KernelSpecOpTable.cpp's randomuniform/random_normal/
    // random_bernoulli/random_exponential rows (literalIntInput now fixes operand 0's shape
    // vector instead of letting the generic AFFINE default's 256-element fill get misread as
    // a 256-dimensional shape), random/Linspace (now probed at its argForm: 0 inputs, 2
    // tArgs, iArgs[0]), and sequence_mask.cpp's addTraits() (OP_TRAIT_DYNAMIC_OUTPUT_SIZE
    // removed -- the output extent is always resolved by the shape fn before the op runs, so
    // this was never a Where/Unique/listdiff-style post-launch GROW/SHRINK row). Unlike
    // casesStream(), a DECLINE/DEVICE_BUILD_UNVERIFIED/NATIVE_DEFERRED verdict here is a
    // failure, not a silently-absent case: every one of these rows previously declined on
    // every available lane for a construction-sample or trait reason that had nothing to do
    // with FLOAT being unsupported.
    static Stream<Object[]> constantGenProbeSampleCases() {
        Map<String, DataType> rows = new LinkedHashMap<>();
        rows.put("randomuniform", DataType.FLOAT);
        rows.put("random_normal", DataType.FLOAT);
        rows.put("random_bernoulli", DataType.FLOAT);
        rows.put("random_exponential", DataType.FLOAT);
        rows.put("random/Linspace", DataType.FLOAT);
        rows.put("sequence_mask", DataType.FLOAT);
        Set<LaneUnderTest> targetLanes = new TreeSet<>(Arrays.asList(LaneUnderTest.CPU_MLIR,
                LaneUnderTest.ONEDNN_GRAPH, LaneUnderTest.OPENVINO, LaneUnderTest.TRITON));
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : targetLanes) if (lane.available()) lanes.add(lane);
        Set<String> missing = new TreeSet<>();
        for (LaneUnderTest lane : lanes)
            for (Map.Entry<String, DataType> row : rows.entrySet())
                missing.add(lane.name() + "/" + row.getKey() + "/" + row.getValue());
        String report = rowSweepReport(rows.keySet(), "constant-generation probe sample");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            if (lane == null || !lanes.contains(lane) || !rows.containsKey(row)) continue;
            DataType dtype = dtypeFromCode(m.group(3));
            if (dtype != rows.get(row)) continue;
            String label = lane.name() + "/" + row + "/" + dtype;
            assertTrue(missing.remove(label), "Duplicate coverage case " + label);
            String verdict = m.group(4);
            Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                    scalars.getOrDefault(row, Collections.emptyList()),
                    iArgs.getOrDefault(row, Collections.emptyList()),
                    literals.getOrDefault(row, Collections.emptyList()),
                    null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
            final boolean delegation = OPENVINO_DELEGATION.contains(lane);
            result.add(new Object[] {label, (Runnable) () -> {
                // A delegation lane (ADR-0184) supplies no native region: a call its vendor list does not state runs
                // the native op and is no case here. What the construction-sample and trait fixes guard is still
                // required of every other lane, and of this one for every call it admits.
                if (delegation && !"CENTRAL_TYPED_ADMISSION".equals(verdict)) {
                    assumeTrue(false, label + ": not admitted by the delegation lane (" + verdict + "), so the call "
                            + "runs the native op");
                }
                assertTrue("CENTRAL_TYPED_ADMISSION".equals(verdict) || "SUPPLY".equals(verdict),
                        label + ": must be served by the lane (CENTRAL_TYPED_ADMISSION, or SUPPLY as a native "
                                + "region, which is never admission), got " + verdict
                                + " -- the probe-sample/trait fix must stop this row declining on every available lane");
                new KernelSpecLaneRowParityTest().laneRowParity(c);
            }});
        }
        assertTrue(missing.isEmpty(), "Missing required constant-gen probe-sample coverage cases: " + missing);
        // An artifact with none of these lanes (Vulkan) has no case: one explicit skip, not a JUnit error.
        return casesOrLanesAbsent(result, targetLanes, "constant-generation probe sample" + rows.keySet());
    }

    // eyeOneDnnGraphAdmissionCases / reductionShapeAdmissionCases: focused regression providers
    // for two of the cov-constgen-2 KernelSpec fixes -- RowDispatchTemplates.h's
    // positionIndexType() EYE carve-out (binds the row==col compare's index phase in FLOAT32, the
    // only compute type OneDnnGraphKernelExprLane::bindTypes ever accepts, when the probed row's
    // flat extent fits the float32 exact-integer bound) and ShapeConstantStageHooks.h's removal of
    // a tables.exprs.suppliesType(compute) gate from admitReductionShape/admitBroadcastShape.
    // supplyType/suppliesType (KernelExprEmitter.h) flags types reachable only via a native-region
    // fallback for ordinary per-op dispatch, not general computability -- answering the wrong
    // question here and refusing every lane but onednn_graph regardless of whether valuesFitInt32
    // already proved the real admission check a few lines below would succeed. Unlike
    // casesStream()/constantGenProbeSampleCases(), these do not pre-declare which COVERAGE dtype
    // code the native catalog assigns the row: only that every (lane, row) entry the live report
    // actually carries for the target lanes reaches CENTRAL_TYPED_ADMISSION, and that every
    // targeted lane which is available shows up in the report at all for that row (so a renamed or
    // vanished row is still caught as a failure, not a silent zero-case pass). broadcast_dynamic_shape
    // shares admitReductionShape's sibling admitBroadcastShape fix; its own separate "input is
    // not a frozen-constant slot's output" decline needed a withLiteralInt registration fix
    // (KernelSpecOpTable.cpp), landed alongside this provider, so both rows are proven together.
    private static final Set<String> REDUCTION_AND_BROADCAST_SHAPE_ROWS =
            new LinkedHashSet<>(Arrays.asList("evaluate_reduction_shape", "broadcast_dynamic_shape"));

    // LEGACY_RANDOM_ARITY_ROWS: KernelSpecOpTable.cpp's legacyRandomRow-registered rows (catalog
    // name "random/" + the native class) whose single shape-vector operand was misread as a data
    // tensor under the default numInputs=1 -- the proximate cause of Gaussian/LogNormal's "mean
    // extent differs from output" decline and TruncatedNormal's identical latent arity bug, both
    // fixed with the same .inputs(0) pattern. DropOut/DropOutInverted/AlphaDropOut needed
    // RowDispatchDescribe.cpp's buildRowSampleInstance fix instead (a real floating data input,
    // not a shape vector) but share this provider since none of the six declines had anything to
    // do with FLOAT being unsupported. Deliberately excludes ONEDNN_GRAPH: legacyRow() registers
    // every one of these rows under KDT_COMMON_TYPES (non-float dtypes included, proving
    // TruncatedNormal's "into integer/bool storage" admission end to end), and onednn_graph's
    // bindTypes rejects any storage other than FLOAT32/BOOL by design -- a structural
    // restriction, not a bug.
    private static final Set<String> LEGACY_RANDOM_ARITY_ROWS = new LinkedHashSet<>(Arrays.asList(
            "random/GaussianDistribution", "random/LogNormalDistribution", "random/DropOut",
            "random/DropOutInverted", "random/AlphaDropOut", "random/TruncatedNormalDistribution"));

    // ROTATION_AND_POSITION_BIAS_ROWS: admitRotation/admitPositionBias (ShapeConstantStageHooks.h)
    // -- the same tables.exprs.suppliesType(FLOAT32) gate as
    // admitBroadcastShape/admitReductionShape, unconditionally false for every lane, declined
    // rotation/position-bias on every lane regardless of the real bindLaneTypes+admitGraph
    // admission below it. "rope" (RotationContract.h's makeRotationSpec) and "apply_alibi"
    // (positionBiasProgram()) are both registered under KDT_FLOAT_TYPES only, so onednn_graph's
    // FLOAT32-only storage is never a mismatch here, unlike LEGACY_RANDOM_ARITY_ROWS above.
    private static final Set<String> ROTATION_AND_POSITION_BIAS_ROWS =
            new LinkedHashSet<>(Arrays.asList("rope", "apply_alibi"));

    private static Stream<Object[]> admissionRequiredCases(Set<String> rowNames, Set<LaneUnderTest> targetLanes) {
        return admissionRequiredCases(rowNames, targetLanes, Collections.<LaneUnderTest>emptySet());
    }

    /**
     * {@link #admissionRequiredCases(Set, Set)} with {@code delegationLanes} (ADR-0184: a lane that is the list of
     * ops a vendor library implements). Such a lane stays inside the proof, never inside the coverage requirement:
     * every call it admits goes through the full {@link #laneRowParity} walk, and a call it declines because the
     * vendor list does not state an op the row's body needs, or states it only under a numerics permission, runs the
     * native op and is no case. The row is not required to be {@code COVERED}: a delegation lane supplies no native
     * region to keep a declined row inside its segment, so "the row left the lane" is its ordinary, stated outcome
     * rather than the defect the coverage requirement exists to catch. Each delegation lane must still carry a
     * COVERAGE cell for every required row, so a renamed or vanished row is a failure and not a silent zero-case pass.
     */
    private static Stream<Object[]> admissionRequiredCases(Set<String> rowNames, Set<LaneUnderTest> targetLanes,
                                                           Set<LaneUnderTest> delegationLanes) {
        Set<LaneUnderTest> lanes = new TreeSet<>();
        for (LaneUnderTest lane : targetLanes) if (lane.available()) lanes.add(lane);
        Set<String> missingLaneRow = new TreeSet<>();
        for (LaneUnderTest lane : lanes)
            for (String row : rowNames)
                missingLaneRow.add(lane.name() + "/" + row);
        String report = rowSweepReport(rowNames, "admission-required");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        // What is required is row-level (ADR-0168, "Acceptance and coverage"): the backend has a
        // kernel spec implementation of the row, i.e. some call compiles there. Every call it
        // compiles is then proven against native; a call it does not take runs the native op and
        // is no case here.
        Map<String, List<String>> verdictsByLaneRow = new LinkedHashMap<>();
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            if (lane == null || !lanes.contains(lane) || !rowNames.contains(row)) continue;
            DataType dtype = cellBaseFromCode(m.group(3));
            assertNotNull(dtype, "Unreadable census cell token '" + m.group(3) + "': " + m.group());
            DataType target = cellTargetFromCode(m.group(3));
            missingLaneRow.remove(lane.name() + "/" + row);
            String verdict = m.group(4);
            if (!delegationLanes.contains(lane)) {
                verdictsByLaneRow.computeIfAbsent(lane.name() + "/" + row, key -> new ArrayList<>())
                        .add(cellLabel(dtype, target) + "=" + verdict);
            }
            if (!"CENTRAL_TYPED_ADMISSION".equals(verdict)) continue;
            String label = lane.name() + "/" + row + "/" + cellLabel(dtype, target);
            Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                    scalars.getOrDefault(row, Collections.emptyList()),
                    iArgs.getOrDefault(row, Collections.emptyList()),
                    literals.getOrDefault(row, Collections.emptyList()),
                    null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
            c.target = target;
            result.add(new Object[] {label, (Runnable) () -> new KernelSpecLaneRowParityTest().laneRowParity(c)});
        }
        assertTrue(missingLaneRow.isEmpty(),
                "No COVERAGE entry at all for required lane/row pair(s): " + missingLaneRow
                        + " -- row renamed, lane unavailable in an unexpected way, or report format changed");
        // The backend keeps the row when it admits some call of it (CENTRAL_TYPED_ADMISSION, the only
        // admission) or keeps it inside its segment as a native region (SUPPLY, reported and never
        // admitted). Only a row the backend takes in neither way has left it. A delegation lane
        // (delegationLanes, ADR-0184) supplies no native region, so it is not held to this: it has no
        // COVERED case here, only the proof of every call it admits.
        for (Map.Entry<String, List<String>> laneRow : verdictsByLaneRow.entrySet()) {
            String label = laneRow.getKey() + "/COVERED";
            List<String> verdicts = laneRow.getValue();
            result.add(new Object[] {label, (Runnable) () -> {
                boolean covered = false;
                for (String verdict : verdicts)
                    covered |= verdict.endsWith("=CENTRAL_TYPED_ADMISSION") || verdict.endsWith("=SUPPLY");
                assertTrue(covered, label + ": the backend neither admits a call of this row nor keeps it"
                        + " as a native region (SUPPLY) " + verdicts);
            }});
        }
        return casesOrLanesAbsent(result, targetLanes, "admission" + rowNames);
    }

    // OPENVINO_DOUBLE_CONVERSION_CELLS (OpenVinoKernelExprLane.cpp doubleCompareOnLimbs): the k13c census cells whose
    // DOUBLE conversion built an 8-byte Eltwise the CPU plugin refused in compile_model -- fill and strided_slice
    // F16>F64 (composeFloatWiden's NaN test of the widened value, "unsupported src_prc: i64") and random_gamma
    // F64>F32/F16/BF16 (narrowRealDeviceNan's overflow patch, "unsupported src_prc: f64"). Each must be admitted on
    // OpenVINO (CENTRAL_TYPED_ADMISSION) and pass the full laneRowParity proof, so the witness can never be green by
    // absence. One cell alone: -Dtest.cases.match="^OPENVINO/random_gamma/".
    private static final Object[][] OPENVINO_DOUBLE_CONVERSION_CELLS = {
            {"fill", DataType.HALF, DataType.DOUBLE},
            {"strided_slice", DataType.HALF, DataType.DOUBLE},
            {"random_gamma", DataType.DOUBLE, DataType.FLOAT},
            {"random_gamma", DataType.DOUBLE, DataType.HALF},
            {"random_gamma", DataType.DOUBLE, DataType.BFLOAT16}};

    static Stream<Object[]> openVinoDoubleConversionCensusCases() {
        return openVinoCensusCellCases(OPENVINO_DOUBLE_CONVERSION_CELLS, "OpenVINO DOUBLE conversion census cells",
                "openvino-double-conversion");
    }

    // OPENVINO_REGISTER_PRESSURE_CELLS (OpenVinoKernelExprLane.cpp SlotBody::propagatePrecision): the k13c census cells
    // the CPU plugin refused with "Can't allocate registers for a snippet" (assign_registers.cpp:190) after the register
    // sweep had admitted them, because the sweep did not count the converts PropagatePrecision adds around values the
    // x64 emitters cannot read: rationaltanh_bp to HALF from every input type the census sweeps (held f16 storage
    // between its steps), and scalar_bool/MatchCondition at FLOAT, HALF and BFLOAT16 (the u8 truth chain of its mode
    // select). Each must be admitted on OpenVINO (CENTRAL_TYPED_ADMISSION) and pass the full laneRowParity proof, so
    // the witness can never be green by absence. One row: -Dtest.cases.match="^OPENVINO/rationaltanh_bp/".
    private static final Object[][] OPENVINO_REGISTER_PRESSURE_CELLS = {
            {"rationaltanh_bp", DataType.HALF, DataType.HALF},
            {"rationaltanh_bp", DataType.INT, DataType.HALF},
            {"rationaltanh_bp", DataType.LONG, DataType.HALF},
            {"rationaltanh_bp", DataType.BYTE, DataType.HALF},
            {"rationaltanh_bp", DataType.BOOL, DataType.HALF},
            {"rationaltanh_bp", DataType.SHORT, DataType.HALF},
            {"rationaltanh_bp", DataType.UBYTE, DataType.HALF},
            {"rationaltanh_bp", DataType.UINT16, DataType.HALF},
            {"rationaltanh_bp", DataType.UINT32, DataType.HALF},
            {"rationaltanh_bp", DataType.UINT64, DataType.HALF},
            {"scalar_bool/MatchCondition", DataType.FLOAT, null},
            {"scalar_bool/MatchCondition", DataType.HALF, null},
            {"scalar_bool/MatchCondition", DataType.BFLOAT16, null}};

    // registerPressureCuts each OPENVINO_REGISTER_PRESSURE_CELLS cell's slot gets from the island sweep (ADR-0141 "The
    // register sweep runs once per island"), keyed by the case label. Every cell prints its count
    // ("OPENVINO_REGISTER_PRESSURE_CUTS <label> cuts=<n>"); the witness batch runs the cells on the jar before the
    // island sweep and on the one after, and the after counts are pinned here, every cell's, a drop against before
    // recorded in ADR-0141.
    private static final Map<String, List<Integer>> OPENVINO_REGISTER_PRESSURE_CUT_PINS = Collections.emptyMap();

    static Stream<Object[]> openVinoRegisterPressureCensusCases() {
        return laneCensusCellCases(LaneUnderTest.OPENVINO, OPENVINO_REGISTER_PRESSURE_CELLS,
                "OpenVINO register-pressure census cells", "openvino-register-pressure", (label, c) -> {
                    assertNotNull(c.laneRegisterPressureCuts, label + ": the case finished no emitting lane run");
                    assertFalse(c.laneRegisterPressureCuts.contains(null), label
                            + ": no lane-owned compiled audit entry stated the row op's registerPressureCuts: "
                            + c.laneRegisterPressureCuts);
                    System.out.println("OPENVINO_REGISTER_PRESSURE_CUTS " + label + " cuts=" + c.laneRegisterPressureCuts);
                    final List<Integer> pinned = OPENVINO_REGISTER_PRESSURE_CUT_PINS.get(label);
                    if (pinned != null)
                        assertEquals(pinned, c.laneRegisterPressureCuts, label + ": registerPressureCuts against its pin");
                });
    }

    private static Stream<Object[]> openVinoCensusCellCases(Object[][] cells, String what, String reportTag) {
        return laneCensusCellCases(LaneUnderTest.OPENVINO, cells, what, reportTag);
    }

    // ONEDNN_COMPARISON_CELLS (OneDnnGraphKernelExprLane.cpp oneDnnExactCompare, ADR-0201 Decision 7): every comparison
    // row, and select (whose truthy condition is CMP_NE over the raw predicate), at the three float storages. Each
    // comparison is the static builder over its operands' FLOAT32 words, a BFLOAT16 / HALF operand widened exactly
    // first, so every cell is admitted and native's answer on NaN (either side), +-0, subnormals and +-inf, which the
    // sample's EDGES overlay holds. The select HALF / BFLOAT16 cells failed emission before ("a comparison read operands
    // that are not both the lane's compute type"). One cell alone: -Dtest.cases.match="^ONEDNN_GRAPH/select/HALF$".
    private static final Object[][] ONEDNN_COMPARISON_CELLS = comparisonCells("greater", "greater_equal", "less",
            "less_equal", "equals", "not_equals", "select");

    private static Object[][] comparisonCells(String... rows) {
        final DataType[] dtypes = {DataType.FLOAT, DataType.HALF, DataType.BFLOAT16};
        final Object[][] cells = new Object[rows.length * dtypes.length][];
        int i = 0;
        for (String row : rows)
            for (DataType dtype : dtypes) cells[i++] = new Object[] {row, dtype, null};
        return cells;
    }

    static Stream<Object[]> oneDnnComparisonCensusCases() {
        return laneCensusCellCases(LaneUnderTest.ONEDNN_GRAPH, ONEDNN_COMPARISON_CELLS,
                "oneDNN Graph comparison census cells", "onednn-comparison");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("oneDnnComparisonCensusCases")
    void oneDnnComparisonCensusCellsMatchNative(String label, Runnable parity) {
        parity.run();
    }

    // Each {row, dtype, target} cell (a null target: the cell is keyed by its dtype alone) must be admitted on `lane`
    // by the census and pass the full laneRowParity proof against the native op.
    private static Stream<Object[]> laneCensusCellCases(LaneUnderTest lane, Object[][] cells, String what,
                                                        String reportTag) {
        return laneCensusCellCases(lane, cells, what, reportTag, (label, c) -> { });
    }

    // As above; `afterParity` then checks what the passing case recorded (its label and Case).
    private static Stream<Object[]> laneCensusCellCases(LaneUnderTest lane, Object[][] cells, String what,
                                                        String reportTag, BiConsumer<String, Case> afterParity) {
        final Set<LaneUnderTest> lanes = new TreeSet<>(Collections.singletonList(lane));
        if (!lane.available())
            return casesOrLanesAbsent(new ArrayList<>(), lanes, what);
        final Set<String> rows = new LinkedHashSet<>();
        for (Object[] cell : cells) rows.add((String) cell[0]);
        final String report = rowSweepReport(rows, reportTag);
        final Map<String, BuildRow> builds = parseBuildRows(report);
        final Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        final Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        final Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        final Map<String, SampleArgs> samples = parseSampleArgs(report);
        // row + "/" + cell label -> the census verdict on this lane.
        final Map<String, String> verdicts = new HashMap<>();
        final Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            if (laneForEngineName(m.group(1)) != lane || !rows.contains(m.group(2))) continue;
            verdicts.put(m.group(2) + "/" + cellLabel(cellBaseFromCode(m.group(3)), cellTargetFromCode(m.group(3))),
                    m.group(4));
        }
        final List<Object[]> result = new ArrayList<>();
        for (Object[] cell : cells) {
            final String row = (String) cell[0];
            final DataType dtype = (DataType) cell[1];
            final DataType target = (DataType) cell[2];
            final String label = lane.name() + "/" + row + "/" + cellLabel(dtype, target);
            final String verdict = verdicts.get(row + "/" + cellLabel(dtype, target));
            result.add(new Object[] {label, (Runnable) () -> {
                assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label + ": the census must admit this cell; it reads "
                        + (verdict == null ? "no COVERAGE cell"
                                : verdict + ": " + (target == null ? lane.coverageCause(row, dtype)
                                        : lane.coverageCause(row, dtype, target))));
                final Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                        scalars.getOrDefault(row, Collections.emptyList()),
                        iArgs.getOrDefault(row, Collections.emptyList()),
                        literals.getOrDefault(row, Collections.emptyList()),
                        null, Collections.emptyList(), null, samples.getOrDefault(row, SampleArgs.NONE));
                c.target = target;
                new KernelSpecLaneRowParityTest().laneRowParity(c);
                afterParity.accept(label, c);
            }});
        }
        return result.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("openVinoDoubleConversionCensusCases")
    void openVinoDoubleConversionCensusCellsMatchNative(String label, Runnable parity) {
        parity.run();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("openVinoRegisterPressureCensusCases")
    void openVinoRegisterPressureCensusCellsMatchNative(String label, Runnable parity) {
        parity.run();
    }

    // OPENVINO_WIDE_INDEX_ROWS x OPENVINO_WIDE_INDEX_TYPES (admitOpenVinoNodePolicy, OpenVinoKernelExprLane.cpp): a block
    // rearrange of 8-byte elements is an INT64/UINT64 walk (carriedBits == 64) whose every node is a position statement
    // (exprRunsOnPositionCarrier: it runs on the i32 carrier, OvPositionCarrierScope), a leaf, or a gather of the stored
    // 8-byte element -- no Eltwise at the 8-byte type. Each cell must be admitted on OpenVINO (CENTRAL_TYPED_ADMISSION)
    // and pass the full laneRowParity proof; a missing cell fails, so the witness is never green by absence. One row:
    // -Dtest.cases.match="^OPENVINO/depth_to_space/".
    private static final List<String> OPENVINO_WIDE_INDEX_ROWS = Arrays.asList("depth_to_space", "space_to_depth",
            "batch_to_space", "batch_to_space_nd", "space_to_batch", "space_to_batch_nd");
    private static final List<DataType> OPENVINO_WIDE_INDEX_TYPES = Arrays.asList(DataType.LONG, DataType.UINT64);

    // Built through laneCensusCellCases, the one census-cell case builder: these cells are keyed by their dtype alone
    // (a null target), whose cause is the dtype-only coverageCause. The hand-copied builder this replaces asked the
    // keyed coverageCause(row, dtype, null) while building its assertion message, which every cell with a verdict
    // does whether or not it is admitted, so coverageDtypeCode(null) threw on all twelve.
    static Stream<Object[]> openVinoWideIndexCensusCases() {
        final List<Object[]> cells = new ArrayList<>();
        for (String row : OPENVINO_WIDE_INDEX_ROWS)
            for (DataType dtype : OPENVINO_WIDE_INDEX_TYPES) cells.add(new Object[] {row, dtype, null});
        return laneCensusCellCases(LaneUnderTest.OPENVINO, cells.toArray(new Object[0][]),
                "OpenVINO 8-byte index-math census cells", "openvino-wide-index");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("openVinoWideIndexCensusCases")
    void openVinoWideIndexCensusCellsMatchNative(String label, Runnable parity) {
        parity.run();
    }

    /** checkComposedExprLane's operand-bound decline (KernelExprEmitter.h), the e0c32031cb rule. */
    private static final String POSITION_OPERAND_DECLINE = "reads beside a position is not proven within";

    /**
     * A position statement that reads UINT32 data beside a position (a comparison of a coordinate with a stored
     * value, or a MIN / MAX / DIV / FMOD of one) is admitted on OpenVINO only where the value is proven within the
     * i32 carrier the position rests on (checkComposedExprLane's operand bound). An unproven one leaves the vendor
     * table: the census carries at least one such OPENVINO UINT32 cell declined for that reason, and none of the
     * OPENVINO UINT32 cells is an admitted call whose emission then failed (EMISSION_DEFECT), which is what the same
     * call was before the rule. The whole census is asked for the rule's own decline, so the witness never depends on
     * guessing which row's sample reaches it, and an empty match fails.
     */
    @Test
    void openVinoPositionBesideUint32DataIsNotAdmitted() {
        final LaneUnderTest lane = LaneUnderTest.OPENVINO;
        lane.requireRunnable();
        final List<String> declined = new ArrayList<>();
        final List<String> defects = new ArrayList<>();
        for (KernelSpecContract.CoverageCell cell : KernelSpecContract.laneCoverageCells(lane.coverageEngineName)) {
            if (!lane.coverageEngineName.equals(cell.getEngine()) || cell.getDtype() != DataType.UINT32) continue;
            final String cause = cell.getCause() == null ? "" : cell.getCause();
            final String detail = cell.getDetail() == null ? "" : cell.getDetail();
            final String line = cell.getRow() + "/" + cell.getKey() + " " + cell.getVerdict() + " " + cause + " " + detail;
            if (cause.startsWith("EMISSION_DEFECT")) defects.add(line);
            if (!"CENTRAL_TYPED_ADMISSION".equals(cell.getVerdict()) && detail.contains(POSITION_OPERAND_DECLINE))
                declined.add(line);
        }
        System.out.println("openVinoPositionBesideUint32DataIsNotAdmitted declined=" + declined);
        assertTrue(defects.isEmpty(), "OPENVINO UINT32 cells admitted and then failed to emit: " + defects);
        assertFalse(declined.isEmpty(), "no OPENVINO UINT32 census cell is declined for a UINT32 value read beside a "
                + "position (" + POSITION_OPERAND_DECLINE + ")");
    }

    static Stream<Object[]> eyeOneDnnGraphAdmissionCases() {
        return admissionRequiredCases(Collections.singleton("eye"),
                new TreeSet<>(Arrays.asList(LaneUnderTest.ONEDNN_GRAPH)));
    }

    // CONSTANT_POSITION_ONEDNN_ROWS: the position programs whose controls are all arguments (no TAKE), which the
    // oneDNN Graph lane builds whole once it EXPANDs OFFSET from its IOTA (f32 positions below 2^24, the lane's
    // floatOnlyIndexArithmetic): min_max_datatype (DTYPE_LIMIT) and the legacy random/Linspace (its f32 heldAs body).
    // Each declined LANE_REJECT:OFFSET before that. lin_space is not here: native computes it in double
    // (lin_space.cpp), so its body's DOUBLE nodes stay declined on an f32 lane (LANE_COMPUTE_TYPE).
    private static final Set<String> CONSTANT_POSITION_ONEDNN_ROWS =
            new LinkedHashSet<>(Arrays.asList("min_max_datatype", "random/Linspace"));

    static Stream<Object[]> constantPositionOneDnnGraphAdmissionCases() {
        return admissionRequiredCases(CONSTANT_POSITION_ONEDNN_ROWS,
                new TreeSet<>(Arrays.asList(LaneUnderTest.ONEDNN_GRAPH)));
    }

    // SLICE_WINDOW_ROWS (ADR-0194 section 6g): the slice gradients, described as the slice-window MAP. Each call below
    // runs over x = [6, 5] with its own window and dL/dz shape. The cases are every lane the census admits the row's
    // default call on, at F32/F16/BF16/F64 and INT32. Each case goes through the full laneRowParity proof: bit-exact
    // with the native op, emitted inside the lane. One call is replayed alone with
    // -Dtest.cases.match="/strided_slice_bp/FLOAT/strideMinus2$".
    private static final Set<String> SLICE_WINDOW_ROWS =
            new LinkedHashSet<>(Arrays.asList("slice_bp", "strided_slice_bp"));
    private static final Set<DataType> SLICE_WINDOW_DTYPES = new LinkedHashSet<>(Arrays.asList(
            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.INT));
    private static final long[] SLICE_WINDOW_X = {6, 5};

    /** One slice-gradient call over x = [6, 5]: its label, dL/dz's shape (the forward's output) and its IArgs. */
    private static final class SliceWindowCall {
        final String label;
        final long[] gradShape;
        final long[] iArgs;

        SliceWindowCall(String label, long[] gradShape, long... iArgs) {
            this.label = label;
            this.gradShape = gradShape;
            this.iArgs = iArgs;
        }

        List<IArgRow> iArgRows() {
            List<IArgRow> rows = new ArrayList<>();
            for (int i = 0; i < iArgs.length; i++) rows.add(new IArgRow(i, "window" + i, i, iArgs[i]));
            return rows;
        }
    }

    private static List<SliceWindowCall> sliceWindowCalls(String row) {
        if ("slice_bp".equals(row)) {
            // [begin0, begin1, size0, size1]
            return Arrays.asList(
                    new SliceWindowCall("inner", new long[] {4, 3}, 1, 2, 4, 3),
                    new SliceWindowCall("rest", new long[] {4, 5}, 2, 0, -1, -1),
                    new SliceWindowCall("single", new long[] {1, 1}, 5, 4, 1, 1),
                    new SliceWindowCall("empty", new long[] {0, 5}, 6, 0, 0, 5),
                    // A rank-0 dL/dz: NDArray::assign broadcasts it into the window.
                    new SliceWindowCall("scalarBroadcast", new long[0], 1, 1, 2, 2));
        }
        // [begin_mask, ellipsis_mask, end_mask, new_axis_mask, shrink_axis_mask, b0, b1, e0, e1, s0, s1]
        return Arrays.asList(
                new SliceWindowCall("stride1", new long[] {4, 5}, 0, 0, 0, 0, 0, 1, 0, 5, 5, 1, 1),
                new SliceWindowCall("stride2", new long[] {3, 2}, 0, 0, 0, 0, 0, 0, 1, 6, 5, 2, 2),
                new SliceWindowCall("strideMinus1", new long[] {4, 4}, 0, 0, 0, 0, 0, 4, 4, 0, 0, -1, -1),
                new SliceWindowCall("strideMinus2", new long[] {3, 3}, 0, 0, 0, 0, 0, 5, 4, -7, -6, -2, -2),
                new SliceWindowCall("stride3", new long[] {2, 2}, 0, 0, 0, 0, 0, 0, 0, 6, 5, 3, 3),
                new SliceWindowCall("beginEndMask", new long[] {4, 4}, 1, 0, 2, 0, 0, 3, 1, 4, 0, 1, 1),
                new SliceWindowCall("shrink", new long[] {5}, 0, 0, 0, 0, 1, 2, 0, 3, 5, 1, 1),
                new SliceWindowCall("newAxis", new long[] {1, 3, 5}, 0, 0, 0, 1, 0, 0, 1, 0, 4, 1, 1),
                new SliceWindowCall("ellipsis", new long[] {6, 2}, 0, 1, 0, 0, 0, 0, 1, 0, 4, 1, 2),
                new SliceWindowCall("empty", new long[] {0, 5}, 0, 0, 0, 0, 0, 2, 0, 2, 5, 1, 1),
                new SliceWindowCall("shrinkBoth", new long[0], 0, 0, 0, 0, 3, 2, 4, 3, 5, 1, 1));
    }

    /** The row's own sample arguments with x fixed at [6, 5] and dL/dz at the call's shape. */
    private static SampleArgs sliceWindowSample(SampleArgs rowSample, SliceWindowCall call) {
        SampleArgs sample = new SampleArgs();
        sample.tArgs = rowSample.tArgs;
        sample.probeTArgs = rowSample.probeTArgs;
        sample.bArgs = rowSample.bArgs;
        sample.strings.addAll(rowSample.strings);
        sample.constants.addAll(rowSample.constants);
        sample.operandTypes.putAll(rowSample.operandTypes);
        sample.shapes.putAll(rowSample.shapes);
        sample.shapes.put(0, SLICE_WINDOW_X.clone());
        sample.shapes.put(1, call.gradShape.clone());
        return sample;
    }

    static Stream<Object[]> sliceWindowScatterCases() {
        String report = rowSweepReport(SLICE_WINDOW_ROWS, "slice-window");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        Set<LaneUnderTest> lanes = new TreeSet<>();
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            String row = m.group(2);
            if (lane == null || !SLICE_WINDOW_ROWS.contains(row)) continue;
            DataType dtype = cellBaseFromCode(m.group(3));
            assertNotNull(dtype, "Unreadable census cell token '" + m.group(3) + "': " + m.group());
            if (!SLICE_WINDOW_DTYPES.contains(dtype)) continue;
            DataType target = cellTargetFromCode(m.group(3));
            String verdict = m.group(4);
            lanes.add(lane);
            for (SliceWindowCall call : sliceWindowCalls(row)) {
                String label = lane.name() + "/" + row + "/" + cellLabel(dtype, target) + "/" + call.label;
                Case c = new Case(lane, row, dtype, verdict, builds.get(row),
                        scalars.getOrDefault(row, Collections.emptyList()), call.iArgRows(),
                        literals.getOrDefault(row, Collections.emptyList()), null, Collections.emptyList(), null,
                        sliceWindowSample(samples.getOrDefault(row, SampleArgs.NONE), call));
                c.target = target;
                result.add(new Object[] {label, (Runnable) () -> {
                    lane.requireRunnable();
                    assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict), label + ": the lane does not compile "
                            + row + "'s default call (" + verdict + "), so its window calls run the native op");
                    new KernelSpecLaneRowParityTest().laneRowParity(c);
                }});
            }
        }
        return casesOrLanesAbsent(result, lanes, "slice-window" + SLICE_WINDOW_ROWS);
    }

    // TRACE_ROW (ADR-0194, ruling a6ef380a): trace's composite. Its matrix_diag_part part reads M and N as
    // SCALAR_INTEGRAL values, which ride the composite's own SHAPE_TABLE. Cases: every lane the census admits trace's
    // default call on, at F32/F16/BF16/F64, over ranks 2 and 3 with M < N, M > N and M = N. Each goes through the full
    // laneRowParity proof, bit-exact with the native op.
    private static final String TRACE_ROW = "trace";
    private static final Set<DataType> TRACE_DTYPES = new LinkedHashSet<>(Arrays.asList(
            DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE));
    private static final long[][] TRACE_SHAPES = {
            {3, 5}, {5, 3}, {4, 4}, {2, 3, 5}, {2, 5, 3}, {2, 4, 4}};

    private static String traceShapeLabel(long[] shape) {
        StringBuilder label = new StringBuilder("x");
        for (long extent : shape) label.append('_').append(extent);
        return label.toString();
    }

    static Stream<Object[]> traceRowCallPartCases() {
        Set<String> rows = Collections.singleton(TRACE_ROW);
        String report = rowSweepReport(rows, "trace-row-call-part");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<LiteralIntRow>> literals = parseBuildLiteralInts(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        Set<LaneUnderTest> lanes = new TreeSet<>();
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            if (lane == null || !TRACE_ROW.equals(m.group(2))) continue;
            DataType dtype = cellBaseFromCode(m.group(3));
            assertNotNull(dtype, "Unreadable census cell token '" + m.group(3) + "': " + m.group());
            if (!TRACE_DTYPES.contains(dtype)) continue;
            DataType target = cellTargetFromCode(m.group(3));
            String verdict = m.group(4);
            lanes.add(lane);
            for (long[] shape : TRACE_SHAPES) {
                String label = lane.name() + "/" + TRACE_ROW + "/" + cellLabel(dtype, target) + "/" + traceShapeLabel(shape);
                SampleArgs rowSample = samples.getOrDefault(TRACE_ROW, SampleArgs.NONE);
                SampleArgs sample = new SampleArgs();
                sample.tArgs = rowSample.tArgs;
                sample.probeTArgs = rowSample.probeTArgs;
                sample.bArgs = rowSample.bArgs;
                sample.strings.addAll(rowSample.strings);
                sample.constants.addAll(rowSample.constants);
                sample.operandTypes.putAll(rowSample.operandTypes);
                sample.shapes.putAll(rowSample.shapes);
                sample.shapes.put(0, shape.clone());
                Case c = new Case(lane, TRACE_ROW, dtype, verdict, builds.get(TRACE_ROW),
                        scalars.getOrDefault(TRACE_ROW, Collections.emptyList()), Collections.emptyList(),
                        literals.getOrDefault(TRACE_ROW, Collections.emptyList()), null, Collections.emptyList(), null,
                        sample);
                c.target = target;
                result.add(new Object[] {label, (Runnable) () -> {
                    lane.requireRunnable();
                    assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict), label + ": the lane does not compile "
                            + "trace's default call (" + verdict + "), so these calls run the native op");
                    new KernelSpecLaneRowParityTest().laneRowParity(c);
                }});
            }
        }
        return casesOrLanesAbsent(result, lanes, "row-call-part[" + TRACE_ROW + "]");
    }

    // OPENVINO_DELEGATION: the lanes of the sets below that are a vendor op list (ADR-0184): OpenVINO's opset is the
    // list, the central composition is translated onto it, and no native region stands in for an op it does not
    // state. Such a lane is held to the proof of every call it admits (laneRowParity: bit-exact with native, or inside
    // the bound the central tables declare), not to coverage of a row whose body reaches an op the list lacks or lists
    // only under a numerics permission (Exp and Tanh, until TranscendentalUlpBounds.h declares a bound for the lane).
    private static final Set<LaneUnderTest> OPENVINO_DELEGATION = Collections.singleton(LaneUnderTest.OPENVINO);

    static Stream<Object[]> reductionShapeAdmissionCases() {
        return admissionRequiredCases(REDUCTION_AND_BROADCAST_SHAPE_ROWS,
                new TreeSet<>(Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX, LaneUnderTest.OPENVINO,
                        LaneUnderTest.TRITON)), OPENVINO_DELEGATION);
    }

    static Stream<Object[]> legacyRandomArityAdmissionCases() {
        return admissionRequiredCases(LEGACY_RANDOM_ARITY_ROWS, new TreeSet<>(
                Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.OPENVINO, LaneUnderTest.TRITON)),
                OPENVINO_DELEGATION);
    }

    static Stream<Object[]> rotationPositionBiasAdmissionCases() {
        return admissionRequiredCases(ROTATION_AND_POSITION_BIAS_ROWS,
                new TreeSet<>(Arrays.asList(LaneUnderTest.CPU_MLIR, LaneUnderTest.MLX, LaneUnderTest.OPENVINO,
                        LaneUnderTest.TRITON, LaneUnderTest.ONEDNN_GRAPH)), OPENVINO_DELEGATION);
    }

    // WHOLE_LANE_RECURRENCE_ROWS: the RECURRENT_SCAN rows (gated_delta_rule, gated_delta_rule_with_prefix) and the
    // DENSE_RECURRENCE rows (lstmLayer, gru, static_rnn, dynamic_rnn) on the whole-tensor lanes that declare a
    // TensorizedCarriedRegionProvider and emit the tokens the program-primitive table's WHOLE answer names
    // (CarriedStageHooks.h carriesRecurrenceRegion): MLX cuts the region's loops into stages of its trace extent,
    // StableHLO (the TPU lane) lowers them to one stablehlo.while. Every call a lane compiles of these rows is
    // proven against native by the full laneRowParity walk, and the row stays inside the lane. OpenVINO declares the
    // same provider (its Loop is ov::op::v5::Loop) and is a delegation lane (ADR-0184): every call it admits is proven
    // the same way, and a call it declines (a gate or activation reaching Exp or Tanh, which the opset states only
    // under the approximate-transcendental permission until a bound is declared for the lane) runs native and is no
    // case; ACL, NNAPI and oneDNN Graph declare no provider and keep these rows native.
    private static final Set<String> WHOLE_LANE_RECURRENCE_ROWS = new LinkedHashSet<>(Arrays.asList(
            "gated_delta_rule", "gated_delta_rule_with_prefix", "lstmLayer", "gru", "static_rnn", "dynamic_rnn"));

    static Stream<Object[]> wholeLaneRecurrenceAdmissionCases() {
        return admissionRequiredCases(WHOLE_LANE_RECURRENCE_ROWS,
                new TreeSet<>(Arrays.asList(LaneUnderTest.MLX, LaneUnderTest.OPENVINO, LaneUnderTest.TPU)),
                OPENVINO_DELEGATION);
    }

    // vision_embedding_merge on Triton (ADR-0161): Emitter::select takes one held form for both of its
    // arms, so the vision rows (narrowed into the stage's storage form) and the text rows meet in that
    // one form, and the Triton lane emits a select whose arms hold the same type at every storage
    // dtype the row admits, never a select of an f32 arm and an f16 arm. Each call the lane compiles
    // of the row is proven against native by the full laneRowParity walk, and the row stays inside
    // the lane (compiled, or kept as a native region). One case is replayed alone with
    // -Dtest.cases.match="^TRITON/vision_embedding_merge/" (display names are lane/row/dtype).
    private static final String VISION_EMBEDDING_MERGE_ROW = "vision_embedding_merge";

    static Stream<Object[]> visionEmbeddingMergeTritonCases() {
        return admissionRequiredCases(Collections.singleton(VISION_EMBEDDING_MERGE_ROW),
                new TreeSet<>(Collections.singletonList(LaneUnderTest.TRITON)));
    }

    // axpy alpha forms: the axpy row's alpha is a scalar-bound input with a default
    // (KernelSpec::scalarBoundInputDefaults). Native reads it from the scalar input 2 when wired,
    // else tArg 0, else 1.0 (generic/blas/axpy.cpp). The coverage row is computed for the wired
    // form only, so each form gets its own case on the same lane set as twoProductFmaCases():
    // TENSOR (3 operands, no tArg, a different alpha every call), TARG (2 operands, tArg
    // AXPY_TARG_ALPHA) and DEFAULT (2 operands, no tArg). Each runs the full laneRowParity
    // proof (native oracle, emitted-in-lane audit on every requested call). DECLINE/SUPPLY
    // is a failure, as in twoProductFmaCases().
    static Stream<Object[]> axpyAlphaFormCases() {
        Set<LaneUnderTest> lanes = new TreeSet<>();
        if (Nd4j.backends().isCudaAvailable()) {
            lanes.addAll(Arrays.asList(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX));
        } else if (LaneUnderTest.VULKAN.available()) {
            lanes.add(LaneUnderTest.VULKAN);
        } else {
            lanes.add(LaneUnderTest.CPU_MLIR);
        }
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.DOUBLE);
        Set<String> missing = new TreeSet<>();
        for (LaneUnderTest lane : lanes)
            for (DataType dtype : dtypes)
                for (AxpyAlphaForm form : AxpyAlphaForm.values())
                    missing.add(lane.name() + "/axpy/" + dtype + "/" + form);

        String report = rowSweepReport(Collections.singleton("axpy"), "axpy alpha form");
        BuildRow build = parseBuildRows(report).get("axpy");
        assertTrue(build != null, "the catalog has no COVERAGE_BUILD row for axpy");
        assertEquals(3, build.numInputs, "axpy's row arity is (x, y, alpha)");
        // alpha is a scalar-bound input of the row (COVERAGE_BUILD_SCALAR_BOUND), not a scalar
        // param: operand 2 when wired, else tArg <ordinal>, else the row's default.
        List<ScalarBoundRow> bounds = parseScalarBounds(report).getOrDefault("axpy", Collections.emptyList());
        assertEquals(1, bounds.size(), "axpy declares exactly one scalar-bound input (alpha)");
        ScalarBoundRow alpha = bounds.get(0);
        assertEquals(2, alpha.inputIndex, "axpy's alpha is operand 2");
        assertEquals(Double.valueOf(1.0), alpha.defaultValue, "axpy's alpha default is generic/blas/axpy.cpp's 1.0");
        SampleArgs rowSample = parseSampleArgs(report).getOrDefault("axpy", SampleArgs.NONE);
        List<AlignmentRow> alignments = parseAlignments(report).getOrDefault("axpy", Collections.emptyList());

        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            DataType dtype = dtypeFromCode(m.group(3));
            if (lane == null || !lanes.contains(lane) || !"axpy".equals(m.group(2)) || !dtypes.contains(dtype)) continue;
            String verdict = m.group(4);
            for (AxpyAlphaForm form : AxpyAlphaForm.values()) {
                String label = lane.name() + "/axpy/" + dtype + "/" + form;
                assertTrue(missing.remove(label), "Duplicate coverage case " + label);
                Case c = axpyAlphaFormCase(lane, dtype, verdict, build, alpha, rowSample, alignments, form);
                result.add(new Object[] {label, (Runnable) () -> {
                    assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label + ": the axpy row must emit, not decline/supply");
                    new KernelSpecLaneRowParityTest().laneRowParity(c);
                }});
            }
        }
        assertTrue(missing.isEmpty(), "Missing required axpy alpha-form cases: " + missing);
        return result.stream();
    }

    /** One axpy alpha form as a Case: operands 0 and 1 keep the row's own sample shapes; the
     *  TENSOR form adds a rank-0 alpha operand, the TARG form one tArg, the DEFAULT form neither. */
    private static Case axpyAlphaFormCase(LaneUnderTest lane, DataType dtype, String verdict, BuildRow row,
                                          ScalarBoundRow alpha, SampleArgs rowSample, List<AlignmentRow> alignments,
                                          AxpyAlphaForm form) {
        SampleArgs sample = new SampleArgs();
        for (int i = 0; i < 2; i++) {
            long[] shape = rowSample.shapes.get(i);
            if (shape != null) sample.shapes.put(i, shape);
        }
        if (form == AxpyAlphaForm.TENSOR) sample.shapes.put(2, new long[0]);
        // Each form is a call this test constructs, so its tArgs are its own: the TARG form's one alpha, none else.
        sample.callTArgs = form == AxpyAlphaForm.TARG ? new double[] {AXPY_TARG_ALPHA} : new double[0];
        List<ScalarRow> formScalars = form == AxpyAlphaForm.TARG
                ? Collections.singletonList(new ScalarRow(alpha.ordinal, "alpha", AXPY_TARG_ALPHA))
                : Collections.emptyList();
        BuildRow formBuild = new BuildRow(row.row, row.opName, row.identityKind, row.category,
                form == AxpyAlphaForm.TENSOR ? 3 : 2, formScalars.size(), row.verdict,
                row.cellIsOutput, row.cellIndex, row.reason);
        return new Case(lane, row.row, dtype, verdict, formBuild, formScalars, Collections.emptyList(),
                Collections.emptyList(), null, alignments, null, sample);
    }

    // apply_sgd, 3-operand form (generic/nn/apply_sgd.cpp:42-44): lr is operand 2, read as a double from element 0.
    // The lr-as-tArg form (2 operands) matches no 3-input row arity and runs native. Each FLOAT/HALF/DOUBLE cell on the
    // lanes of {@link #axpyAlphaFormCases()} runs the full {@link #laneRowParity} proof. DECLINE/SUPPLY is a failure.
    static Stream<Object[]> applySgdLrFormCases() {
        Set<LaneUnderTest> lanes = new TreeSet<>();
        if (Nd4j.backends().isCudaAvailable()) {
            lanes.addAll(Arrays.asList(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX));
        } else if (LaneUnderTest.VULKAN.available()) {
            lanes.add(LaneUnderTest.VULKAN);
        } else {
            lanes.add(LaneUnderTest.CPU_MLIR);
        }
        List<DataType> dtypes = Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.DOUBLE);
        Set<String> missing = new TreeSet<>();
        for (LaneUnderTest lane : lanes)
            for (DataType dtype : dtypes)
                missing.add(lane.name() + "/apply_sgd/" + dtype);

        String report = rowSweepReport(Collections.singleton("apply_sgd"), "apply_sgd lr form");
        BuildRow build = parseBuildRows(report).get("apply_sgd");
        assertTrue(build != null, "the catalog has no COVERAGE_BUILD row for apply_sgd");
        assertEquals(3, build.numInputs, "apply_sgd's row arity is (x, y, lr)");
        assertTrue(parseScalarBounds(report).getOrDefault("apply_sgd", Collections.emptyList()).isEmpty(),
                "apply_sgd binds no scalar: lr is operand 2");
        SampleArgs rowSample = parseSampleArgs(report).getOrDefault("apply_sgd", SampleArgs.NONE);
        List<AlignmentRow> alignments = parseAlignments(report).getOrDefault("apply_sgd", Collections.emptyList());

        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            DataType dtype = dtypeFromCode(m.group(3));
            if (lane == null || !lanes.contains(lane) || !"apply_sgd".equals(m.group(2)) || !dtypes.contains(dtype)) continue;
            String verdict = m.group(4);
            String label = lane.name() + "/apply_sgd/" + dtype;
            assertTrue(missing.remove(label), "Duplicate coverage case " + label);
            Case c = applySgdLrFormCase(lane, dtype, verdict, build, rowSample, alignments);
            result.add(new Object[] {label, (Runnable) () -> {
                assertEquals("CENTRAL_TYPED_ADMISSION", verdict, label + ": the apply_sgd row must emit, not decline/supply");
                new KernelSpecLaneRowParityTest().laneRowParity(c);
            }});
        }
        assertTrue(missing.isEmpty(), "Missing required apply_sgd cases: " + missing);
        return result.stream();
    }

    /** One apply_sgd cell as a Case: operands 0 and 1 keep the row's own sample shapes, operand 2 is a rank-0 lr. */
    private static Case applySgdLrFormCase(LaneUnderTest lane, DataType dtype, String verdict, BuildRow row,
                                           SampleArgs rowSample, List<AlignmentRow> alignments) {
        SampleArgs sample = new SampleArgs();
        for (int i = 0; i < 2; i++) {
            long[] shape = rowSample.shapes.get(i);
            if (shape != null) sample.shapes.put(i, shape);
        }
        sample.shapes.put(2, new long[0]);
        return new Case(lane, row.row, dtype, verdict, row, Collections.emptyList(), Collections.emptyList(),
                Collections.emptyList(), null, alignments, null, sample);
    }

    // Primitive probes share the census parser, exact typed-limit inventory and
    // fail-closed decline assertions with the complete row parity matrix.
    // Only cells of the rows named by rowDtypes become cases, so native sweeps
    // those rows alone (NativeOps#kernelSpecRowSweepReport) instead of every
    // lane, row and dtype. A key that is not a registered row name (an alias,
    // a misspelling) fails here; it used to select no cell and pass with no
    // case. An unknown census engine shows in every row's cells, so the named
    // rows still report it.
    static Stream<Object[]> primitiveConformanceCases(Map<String, Set<DataType>> rowDtypes,
            Set<LaneUnderTest> lanes) {
        String report = (rowDtypes.isEmpty()
                || SharedCatalogReport.hasSharedSections(SharedCatalogReport.INVENTORY, SharedCatalogReport.COVERAGE))
                ? wholeCatalogCoverageReport()
                : rowSweepReport(rowDtypes.keySet(), "primitive conformance");
        Map<String, BuildRow> builds = parseBuildRows(report);
        Map<String, List<ScalarRow>> scalars = parseBuildScalars(report);
        Map<String, List<IArgRow>> iArgs = parseBuildIArgs(report);
        Map<String, List<LiteralIntRow>> literalInts = parseBuildLiteralInts(report);
        Map<String, IndexMovementRow> indexMovements = parseIndexMovement(report);
        Map<String, List<AlignmentRow>> alignments = parseAlignments(report);
        Map<String, MatmulRow> matmulRows = parseMatmulRows(report);
        Map<String, SampleArgs> samples = parseSampleArgs(report);
        Map<String, CallForm> callForms = parseCallForms(report);
        List<Object[]> result = new ArrayList<>();
        for (CoverageCell cell : parseCaseCells(report)) {
            // A call the lane does not take runs the native op: there is nothing to prove and no case.
            if (cell.outcome() == CoverageOutcome.NATIVE) continue;
            LaneUnderTest lane = laneForEngineName(cell.engine);
            DataType dtype = cellBaseFromCode(cell.dtypeCode);
            Set<DataType> wanted = rowDtypes.get(baseRowOf(cell.row));
            boolean selected = wanted != null && lane != null && lanes.contains(lane)
                    && (dtype == null || wanted.contains(dtype));
            if (cell.outcome() == CoverageOutcome.UNKNOWN_ENGINE || selected) {
                Case c;
                if (cell.outcome() != CoverageOutcome.SERVED) {
                    c = new Case(cell);
                } else {
                    // An alternative extent set's cell: its row's metadata, the set's sample and call form.
                    String row = baseRowOf(cell.row);
                    c = new Case(lane, row, dtype, cell.verdict, builds.get(row),
                            scalars.getOrDefault(row, Collections.emptyList()),
                            iArgsForCell(callForms, cell.engine, cell.row, cell.dtypeCode,
                                    iArgs.getOrDefault(row, Collections.emptyList())),
                            literalIntsOfToken(literalInts, cell.row),
                            indexMovements.get(row), alignments.getOrDefault(row, Collections.emptyList()),
                            matmulRows.get(row), sampleOfToken(samples, cell.row));
                    c.target = cell.target();
                    c.callDArgs = dArgsForCell(callForms, cell.engine, cell.row, cell.dtypeCode);
                    c.extentSet = extentSetOf(cell.row);
                }
                result.add(new Object[] {cell.label(), (Runnable) () -> new KernelSpecLaneRowParityTest().laneRowParity(c)});
            }
        }
        return casesOrLanesAbsent(result, lanes, "conformance" + new TreeSet<>(rowDtypes.keySet()));
    }

    // A lane-scoped @MethodSource yields no case when this artifact's census has no non-native
    // cell of its rows on its lanes (a CUDA artifact registers no CPU-side lane table, a CPU
    // artifact no CUDA one). JUnit reports an empty source as a configuration error, not the
    // skip it is, so the source answers one explicit skipped case naming its lanes instead.
    static Stream<Object[]> casesOrLanesAbsent(List<Object[]> cases, Set<LaneUnderTest> lanes, String source) {
        if (!cases.isEmpty()) return cases.stream();
        Runnable absent = () -> assumeTrue(false, source + ": this artifact's census has no non-native cell of the "
                + "requested rows on lanes " + lanes);
        return Stream.<Object[]>of(new Object[] {source + "/lanes-absent", absent});
    }

    static Stream<Object[]> integerRangeWidthCases() {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        rowDtypes.put("range", new HashSet<>(Arrays.asList(DataType.INT64, DataType.UINT64)));
        return primitiveConformanceCases(rowDtypes, new TreeSet<>(Arrays.asList(LaneUnderTest.values())));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("integerRangeWidthCases")
    void integerRangeComputeWidth(String label, Runnable assertion) {
        assertion.run();
    }

    // ADR-0141 probe group 3: TritonKernelExprLane's index-arithmetic shape unification
    // (unifyShapes/unifyIndices) only accepted equal shapes or a true scalar operand, so a
    // GEMM-tile index build combining a [BLOCK_M,1] row index with a [1,BLOCK_N] column index
    // threw "index operands of incompatible shapes" instead of broadcasting -- for HALF
    // specifically on the MATMUL-family rows, and for BF16/HALF/FLOAT on
    // dot_product_attention_bp's stage 4. Triton now broadcasts to the numpy-style combined
    // shape the same way every other Index op already does; these dtypes must emit and match
    // native on the Triton lane instead of declining.
    static Stream<Object[]> tritonIndexOperandBroadcastCases() {
        Map<String, Set<DataType>> rowDtypes = new LinkedHashMap<>();
        for (String row : Arrays.asList("batched_gemm", "quantized_matmul", "einsum",
                "fused_attention_projection", "fused_gemm_swiglu", "matmul", "matmul_bp",
                "tensormmul", "xw_plus_b"))
            rowDtypes.put(row, new HashSet<>(Collections.singletonList(DataType.HALF)));
        rowDtypes.put("dot_product_attention_bp",
                new HashSet<>(Arrays.asList(DataType.BFLOAT16, DataType.HALF, DataType.FLOAT)));
        return primitiveConformanceCases(rowDtypes,
                new TreeSet<>(Collections.singletonList(LaneUnderTest.TRITON)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("tritonIndexOperandBroadcastCases")
    void tritonIndexOperandBroadcastMatchesNative(String label, Runnable parity) {
        parity.run();
    }

    // ADR-0141 probe group 8: paged_kv_append/token_sample route a multiply-of-less 0/1 integer
    // chain (coordinatesInside's pattern) into io.select as the condition; TritonExprLane::select
    // built arith.select directly from that non-i1 integer instead of coercing it the way
    // CpuKernelExprLane::select and SpirvSimtLane::select already do, so the stage-0 scratch
    // module built successfully but failed mlir::verify() on every dtype. Fixed at the source
    // (select() now compares != 0 first); these rows must emit and match native on Triton.
    static Stream<Object[]> tritonKvCacheAndSamplingScratchModuleCases() {
        Map<String, Set<DataType>> rowDtypes = new LinkedHashMap<>();
        Set<DataType> allFour = new HashSet<>(Arrays.asList(
                DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE));
        rowDtypes.put("paged_kv_append", allFour);
        rowDtypes.put("token_sample", allFour);
        return primitiveConformanceCases(rowDtypes,
                new TreeSet<>(Collections.singletonList(LaneUnderTest.TRITON)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("tritonKvCacheAndSamplingScratchModuleCases")
    void tritonKvCacheAndSamplingScratchModuleMatchesNative(String label, Runnable parity) {
        parity.run();
    }

    // ADR-0141 probe group 2: Emitter::loop()/when() (KernelTemplates.h) threaded no declared
    // carry type, so a carried slot's committed type (from `initial`) could disagree with the
    // body's result type at a later exit -- NvrtcKernelExprLane.h's and PtxKernelExprLane.h's
    // assign() (realizing TensorOp::LOOP's repeat() / TensorOp::WHEN's conditional()) threw
    // "control-flow changed a carried register type" on real emission for these 17 rows. The
    // drift sources were pooling_templates::scan() seeding an integer identity while
    // emitPoolingStage's part==3/part==4 paths returned a different kind (PoolingTemplates.h),
    // AttentionStageHooks.h's window_family::representationOf relabeling HALF/BFLOAT16 to
    // FLOAT32 as a second, disagreeing type authority, and (for gated_delta_rule_with_prefix)
    // the recurrent state carry never being widened to the accumulator's declared type. The fix
    // threads one declared carry type per slot through loop()/when() (KernelTemplates.h's
    // TensorLaneTable::apply/carryTypedBody) and compares every body exit against it before the
    // lane's own assign() ever sees the carry. carryTypedBody never attempts a WIDEN-and-retry on
    // a mismatch (an earlier draft of that funnel passed the mismatch's TARGET type as WIDEN's
    // `type` argument, which the token's own contract, KernelTemplates.h:102, defines as the
    // SOURCE storage type -- WIDEN always produces the lane's bound compute type regardless, so it
    // could never have been steered to the declared type that way); it throws unconditionally
    // instead, naming the lane, the slot and both types. Every case in this family was traced
    // (PoolingTemplates.h's scan()/emitPoolingStage, ScanTemplates.h's emitRecurrentScanProgram,
    // RandomStageHooks.h's repeat()) and none of them ever produces a carried result whose type
    // differs from its slot's declared type -- every one of those bodies already converts its own
    // result to match before returning, so the mismatch-vs-declared check never fires for any row
    // here; it is a pure defensive backstop. Every cell below must now reach
    // CENTRAL_TYPED_ADMISSION on its previously-declining lane instead of DECLINE'ing with the
    // carried-register-type reason -- fixed by threading the declared type through at all, not by
    // any conversion this funnel performs.
    static Stream<Object[]> carryTypeWideningProbeGroup2Cases() {
        Map<String, Set<DataType>> rowDtypes = new LinkedHashMap<>();
        Set<DataType> floatFamily = new HashSet<>(Arrays.asList(
                DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE));
        Set<DataType> windowFamily = new HashSet<>(Arrays.asList(
                DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE,
                DataType.BYTE, DataType.SHORT, DataType.INT, DataType.LONG,
                DataType.UBYTE, DataType.UINT16, DataType.UINT32, DataType.UINT64));
        // adaptive_maxpool2d_bp_bp: NVRTC only declined, on the float family.
        rowDtypes.put("adaptive_maxpool2d_bp_bp", floatFamily);
        // avgpool2d / avgpool2d_bp / avgpool3dnew / avgpool3dnew_bp / max_pool_with_argmax /
        // maxpool2d / maxpool2d_bp / maxpool3dnew / maxpool3dnew_bp: NVRTC declined the full
        // float+integer window; PTX declined the integer subset (its float family already
        // emitted through a different, already-widening path).
        for (String row : Arrays.asList("avgpool2d", "avgpool2d_bp", "avgpool3dnew", "avgpool3dnew_bp",
                "max_pool_with_argmax", "maxpool2d", "maxpool2d_bp", "maxpool3dnew", "maxpool3dnew_bp")) {
            rowDtypes.put(row, windowFamily);
        }
        // depthwise_conv2d: NVRTC declined float family plus BYTE; PTX declined BYTE.
        rowDtypes.put("depthwise_conv2d", new HashSet<>(Arrays.asList(
                DataType.BFLOAT16, DataType.HALF, DataType.FLOAT, DataType.DOUBLE, DataType.BYTE)));
        // gated_delta_rule_with_prefix: both NVRTC and PTX declined the float family -- the
        // recurrent state carry (RecurrentScanDriver.h / ScanTemplates.h) was never widened.
        rowDtypes.put("gated_delta_rule_with_prefix", floatFamily);
        // pnormpool2d / pnormpool2d_bp: NVRTC only declined, float family.
        rowDtypes.put("pnormpool2d", floatFamily);
        rowDtypes.put("pnormpool2d_bp", floatFamily);
        // random/BinomialDistribution, random/BinomialDistributionEx, random_poisson: both
        // NVRTC and PTX declined the float family (the sampled-count accumulator carry). These
        // three rows ARE this package's existing random lane-test checks for the carry-type
        // funnel: primitiveConformanceCases()/laneRowParity() below runs admission
        // (CoverageCell#served() requires the verdict read back from
        // LaneUnderTest#coverageVerdict to be CENTRAL_TYPED_ADMISSION or SUPPLY, never DECLINE)
        // and then the real ran-in-lane proof (LaneUnderTest#assertEmittedInLane) for every
        // row/lane/dtype triple, so no separate random-row helper is needed or added here.
        rowDtypes.put("random/BinomialDistribution", floatFamily);
        rowDtypes.put("random/BinomialDistributionEx", floatFamily);
        rowDtypes.put("random_poisson", floatFamily);
        // No row in this family reaches carryTypedBody's declared/produced mismatch check
        // (KernelTemplates.h, TensorLaneTable::apply/carryTypedBody) at all -- see the trace in
        // the class comment above this method. There is therefore no carryConversionIsWidening
        // predicate anymore (removed as dead code once the trace confirmed no admitted row ever
        // drives a mismatch through it) and no bare-predicate unit case to add. Two of the six
        // D4-named rows have NO reaching row for "one admitted integer dtype" because the catalog
        // never admits an integer dtype for them at all, so no row/lane/dtype triple can ever
        // drive an int-carry through the funnel:
        //   - pnormpool2d / pnormpool2d_bp: KernelSpecOpTable.cpp:2445 registers
        //     withDtypes(..., KDT_FLOAT_TYPES) -- float-only catalog-wide, no integer row exists.
        //   - gated_delta_rule_with_prefix: KernelSpecOpTable.cpp:3602 registers
        //     .dtypes(KDT_FLOAT_TYPES) -- float-only catalog-wide (gate values are fractional
        //     in [0,1]; there is no integer-admitted row to request).
        // avgpool2d, maxpool2d, max_pool_with_argmax and depthwise_conv2d DO have a reaching
        // integer row: none of their KernelSpecOpTable.cpp registrations (:2318 depthwise_conv2d,
        // :2399 maxpool2d, :2423 max_pool_with_argmax, :2429 avgpool2d) call withDtypes(...) at
        // all, so they fall through to the catalog-wide default dtype set, which is why
        // windowFamily's BYTE/SHORT/INT/LONG/UBYTE/UINT16/UINT32/UINT64 above (and depthwise_conv2d's
        // BYTE) are real, reaching rows -- matching this test class's own comment above (:1490-1500)
        // that NVRTC/PTX previously declined exactly "the full float+integer window" / "the integer
        // subset" on these same rows before the D1 central funnel fix.
        Set<LaneUnderTest> lanes = new TreeSet<>(Arrays.asList(
                LaneUnderTest.NVRTC, LaneUnderTest.PTX, LaneUnderTest.VULKAN,
                LaneUnderTest.TRITON, LaneUnderTest.CPU_MLIR));
        return primitiveConformanceCases(rowDtypes, lanes);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("carryTypeWideningProbeGroup2Cases")
    void carryTypeWideningEmitsInsteadOfDecliningOnCarriedRegisterType(String label, Runnable parity) {
        parity.run();
    }

    // Spatial-transform rows exercise source-coordinate reads and native-region
    // supply through the same strict census gate as the complete row matrix.
    static Stream<Object[]> spatialTransformAclNnapiCases() {
        Map<String, Set<DataType>> rowDtypes = new HashMap<>();
        rowDtypes.put("affine_grid", new HashSet<>(Arrays.asList(DataType.FLOAT, DataType.HALF)));
        rowDtypes.put("grid_sample", new HashSet<>(Arrays.asList(DataType.FLOAT, DataType.HALF)));
        Set<LaneUnderTest> lanes = new TreeSet<>(Arrays.asList(LaneUnderTest.ARM_ACL, LaneUnderTest.ANDROID_NNAPI,
                LaneUnderTest.OPENVINO, LaneUnderTest.ONEDNN_GRAPH));
        return primitiveConformanceCases(rowDtypes, lanes);
    }

    // ── Test ────────────────────────────────────────────────────────────────────

    @ParameterizedTest(name = "{0}")
    @MethodSource("casesStream")
    void laneRowParity(Case c) {
        // Named before any native call: a native abort kills the fork with no JUnit record of the case.
        System.out.println("KernelSpecLaneRowParityTest case: " + c);
        if (c.coverage != null) {
            c.coverage.assertOutcome();
            return;
        }
        c.lane.requireRunnable();
        assumeTrue(c.build != null, c + ": no COVERAGE_BUILD entry for row '" + c.row + "' -- catalog "
                + "drift between formatKernelLaneCoverageReport()'s COVERAGE and COVERAGE_BUILD sections");
        // A LEGACY-identity row: classifyKernelBuildCoverage (KernelLaneCoverage.cpp) marks it
        // NEEDS_BUILDER because the native census has no Java builder. The builder is
        // KernelSpecLegacyIdentityParityTest's one (family,opNum) -> LegacyOpMapper -> family-arity
        // construction (seeded RNG for RANDOM, ADR-0126), so the cell runs there, never skips here.
        if ("LEGACY".equals(c.build.identityKind)) {
            // The cell's own call: an alternative set's TArgs (an @alt<i> cell is that call, never the row's own
            // again) and the row's declared sample relations, both in c.sample.
            c.laneRegisterPressureCuts = KernelSpecLegacyIdentityParityTest.runLegacyRowCell(c.lane, c.row,
                    c.build.reason, c.dtype, c.verdict, c.extentSet, c.sample, c.scalars);
            return;
        }
        // numInputsFor widens the generic recipe to the native-computed input-count floor for the
        // one NEEDS_BUILDER shortfall shape that is safely addressable without inventing undeclared
        // row data (see KernelCatalogConstruction#inputFloorFromReason). A NATIVE_FUSED row whose
        // reason exports a FusedBindingProfile (fusedMemberConstructionFromReason != null) is the
        // second safely addressable shape: numInputsFor/iArgValuesFor/effectiveOpNameFor already
        // consume that export generically (see their own javadoc), so buildGenericGraph can attempt
        // it exactly like a GENERIC row. Every other NEEDS_BUILDER shape still skips here, named by
        // category/descriptor rather than echoed raw.
        assumeTrue(!"NEEDS_BUILDER".equals(c.build.verdict) || inputFloorFromReason(c.build.reason) > 0
                        || fusedMemberConstructionFromReason(c.build.reason) != null,
                c + ": KernelSpec row '" + c.row + "' (op=" + c.build.opName + ", identity="
                        + c.build.identityKind + ") is NEEDS_BUILDER -- " + c.build.reason + "; missing "
                        + missingBuilderKind(c.build));

        final long startNanos = System.nanoTime();
        Runnable restoreLaneEnvironment = c.lane.applyEnvironment();
        boolean previousPrimitiveHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
            if ("SUPPLY".equals(c.verdict)) {
                runSupplyCase(c);
            } else {
                runEmitCaseWithoutFrozenConstantFolding(c);
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousPrimitiveHelpers);
            restoreLaneEnvironment.run();
            // The case's wall time (a cold case includes its pipeline compiles) and the process's resident memory, so a
            // compile-time or memory budget on a lane is read from the log rather than inferred.
            System.out.println("KernelSpecLaneRowParityTest memory: " + c + " wallMs="
                    + (System.nanoTime() - startNanos) / 1_000_000L + " " + processMemory());
        }
    }

    // ── Per-lane compile cost (INC-f0fdb2a808ad condition 1, ADR-0179 "lgamma leaf") ─────────────────────────────

    /** The rows measured: lgamma's composition (about 2500 ExprGraph nodes) and betainc, which carries three LGAMMA
     *  tokens. Each lane lowers the composition its own way, so the count a lane emits is read from the lane. */
    private static final List<String> COMPILE_COST_ROWS = Arrays.asList("lgamma", "betainc");
    private static final List<DataType> COMPILE_COST_DTYPES = Arrays.asList(DataType.FLOAT, DataType.DOUBLE);

    /**
     * {label, case, declined cell}: one entry per lane x row x dtype of {@link #COMPILE_COST_ROWS} at
     * {@link #COMPILE_COST_DTYPES} in this artifact's census. A served cell (C-dense, the row's own sample) is a case;
     * a cell the lane declines (NATIVE) is reported with its cause; a DEFECT / UNKNOWN_ENGINE cell is its coverage
     * case, which fails as in {@link #laneRowParity}.
     */
    static Stream<Object[]> compileCostCases() {
        String rows = String.join(",", COMPILE_COST_ROWS);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(rows);
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), "rows " + rows + ": " + report);
        List<Object[]> cases = new ArrayList<>();
        for (Case c : casesOfReport(report, Collections.emptySet())) {
            if (c.layout != InputLayout.C_DENSE || c.extentSet != null) continue;
            if (c.dtype != null && !COMPILE_COST_DTYPES.contains(c.dtype)) continue;
            cases.add(new Object[] {c.toString(), c, null});
        }
        for (CoverageCell cell : parseCaseCells(report)) {
            if (cell.outcome() != CoverageOutcome.NATIVE || extentSetOf(cell.row) != null) continue;
            if (!COMPILE_COST_DTYPES.contains(cellBaseFromCode(cell.dtypeCode))) continue;
            cases.add(new Object[] {cell.label(), null, cell});
        }
        return cases.stream();
    }

    /**
     * One {@code LANE_COMPILE_COST} line per lane x row x dtype: for an admitted cell, the ExprOp total the lane's
     * EMITTED_COUNTS witness reports for the row's op, the wall time of every pinned call (the first call holds the
     * plan compile, so compile cost is read as the first against the steady ones), the backend that compiled each
     * segment, any segment the lane declined at plan selection, and the process memory; for a declined cell, the
     * census cause and detail. It fails only when an admitted lane throws at emission or compile: a lane that compiles
     * but measurably exceeds a register or compile-time budget is the follow-up's typed decline, named from these
     * lines. Values are laneRowParity's to prove, not this test's.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("compileCostCases")
    void laneCompileCost(String label, Case c, CoverageCell declined) {
        if (declined != null) {
            System.out.println("LANE_COMPILE_COST " + label + " DECLINE cause=" + declined.cause + " detail="
                    + declined.detail);
            return;
        }
        System.out.println("KernelSpecLaneRowParityTest compile-cost case: " + c);
        if (c.coverage != null) {
            c.coverage.assertOutcome();
            return;
        }
        c.lane.requireRunnable();
        assumeTrue(c.build != null, c + ": no COVERAGE_BUILD entry for row '" + c.row + "'");
        Runnable restoreLaneEnvironment = c.lane.applyEnvironment();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousFrozenConstantFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        DspDiagnostics.Scope diagScope = null;
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = openDiagnosticsScope(c.lane);
            List<LaidOut> allInputs = caseInputs(c);
            SDVariable[] placeholders = buildPlaceholders(sd, c, allInputs.get(0).operands);
            buildLaneGraph(sd, c, placeholders, allInputs.get(0).operands);
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            pin = c.lane.pinBeforeFirstCompile(sd, c.toString());

            List<Long> callMs = new ArrayList<>();
            for (int it = 0; it < ITERATIONS; it++) {
                seedIteration(it);
                long start = System.nanoTime();
                try {
                    pinnedOutputs(sd, pin, c, placeholders, allInputs.get(it).operands);
                } catch (RuntimeException thrown) {
                    fail(c + ": the admitted lane " + c.lane + " threw at emission or compile on call " + it + " after "
                            + (System.nanoTime() - start) / 1_000_000L + " ms: " + thrown.getMessage(), thrown);
                }
                callMs.add((System.nanoTime() - start) / 1_000_000L);
            }
            String compiled = compiledBy(sd);
            List<String> segmentDeclines = c.lane.selectForPlan(sd.dsp(), c.toString());
            String diagnostics = DspDiagnostics.getJsonReport();
            String opName = effectiveOpNameFor(c);
            long exprNodes = emittedExprTotal(c.lane, opName, diagnostics);
            if (exprNodes < 0 && !opName.equals(c.row)) exprNodes = emittedExprTotal(c.lane, c.row, diagnostics);
            System.out.println("LANE_COMPILE_COST " + c + " ADMIT exprNodes="
                    + (exprNodes < 0 ? "unreported" : Long.toString(exprNodes)) + " callMs=" + callMs + " " + compiled
                    + " segmentDeclines=" + segmentDeclines + " " + processMemory());
        } finally {
            if (pin != null) pin.close();
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            Nd4j.getEnvironment().setDspFrozenConstantFolding(previousFrozenConstantFolding);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
            restoreLaneEnvironment.run();
        }
    }

    /**
     * The ExprOp total of the {@code "<engine>: <op> EMITTED_COUNTS expr=[name:n,...] tensor=[...]"} record
     * (RowDispatchTemplates.h logGenerated / logGeneratedFromCache) {@code diagnostics} holds for {@code opName} on
     * {@code lane}, or -1 when the lane published none. The probe's dry run, the real emission and a cached reuse
     * of one dispatch each publish the same record; the largest is returned.
     */
    private static long emittedExprTotal(LaneUnderTest lane, String opName, String diagnostics) {
        Pattern line = Pattern.compile("(?<![\\w])" + Pattern.quote(lane.coverageEngineName) + ": "
                + Pattern.quote(opName) + " EMITTED_COUNTS expr=\\[([^\\]]*)\\]", Pattern.CASE_INSENSITIVE);
        Matcher m = line.matcher(diagnostics == null ? "" : diagnostics);
        long total = -1;
        while (m.find()) {
            long sum = 0;
            for (String entry : m.group(1).split(",")) {
                int colon = entry.lastIndexOf(':');
                if (colon > 0) sum += Long.parseLong(entry.substring(colon + 1).trim());
            }
            total = Math.max(total, sum);
        }
        return total;
    }

    /** "rssMb=n peakRssMb=n" from /proc/self/status (VmRSS, VmHWM; the peak is monotone over the JVM's life). */
    private static String processMemory() {
        long rssKb = -1L;
        long peakKb = -1L;
        try {
            for (String line : Files.readAllLines(Paths.get("/proc/self/status"))) {
                if (line.startsWith("VmRSS:")) {
                    rssKb = statusKilobytes(line);
                } else if (line.startsWith("VmHWM:")) {
                    peakKb = statusKilobytes(line);
                }
            }
        } catch (IOException e) {
            return "rssMb=? peakRssMb=? (/proc/self/status unreadable: " + e.getMessage() + ")";
        }
        return "rssMb=" + (rssKb < 0 ? "?" : String.valueOf(rssKb / 1024L))
                + " peakRssMb=" + (peakKb < 0 ? "?" : String.valueOf(peakKb / 1024L));
    }

    /** The kilobyte count of a /proc/self/status line such as "VmHWM:   123456 kB". */
    private static long statusKilobytes(String line) {
        String[] fields = line.trim().split("\\s+");
        return fields.length >= 2 ? Long.parseLong(fields[1]) : -1L;
    }

    /** axpy's three alpha sources (fed tensor, tArg, row default) x FLOAT/HALF/DOUBLE on the lanes of
     *  {@link #axpyAlphaFormCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("axpyAlphaFormCases")
    void axpyAlphaFormParity(String label, Runnable parity) {
        parity.run();
    }

    /** apply_sgd's FLOAT/HALF/DOUBLE cells on the lanes of {@link #applySgdLrFormCases()}, each through the full
     *  {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("applySgdLrFormCases")
    void applySgdLrFormParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #logPoissonClampCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("logPoissonClampCases")
    void logPoissonClampParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #mamba2SsmClampCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("mamba2SsmClampCases")
    void mamba2SsmClampParity(String label, Runnable parity) {
        parity.run();
    }

    // token_sample's decode-policy tail ([minNewTokens, generatedOffset, stopCount, stopIds...] after topK and
    // seed; helpers::parseTokenSamplePolicyTail) with pairwise DISTINCT minNewTokens, generatedOffset and stopCount,
    // so a lane whose GENERATED_OFFSET operand reads any other tail ordinal decides the stop gate differently from
    // native: offset 1 < 4 opens it, stopCount V - 1 >= 4 would close it (TokenSamplerContract's
    // generatedOffsetIArg once named stopCount). The stop ids are every column but one kept column, so the open gate
    // forces the pick to that column whatever logits the sample draws; a closed gate's pick does not depend on the
    // kept column, so with two kept columns it can match at most one of them. The token_sample row's own default call
    // states no tail (KernelSpecOpTable.cpp registers no iArgDefaults), so the row sweep never reaches
    // GENERATED_OFFSET: this is the call that does. One lane: -Dtest.cases.match='^<LANE>/token_sample/'.
    private static final String TOKEN_SAMPLE_ROW = "token_sample";
    private static final int TOKEN_SAMPLE_TAIL_VOCAB = 17;
    private static final long TOKEN_SAMPLE_TAIL_SEED = (1L << 32) + 7L;
    private static final int TOKEN_SAMPLE_TAIL_MIN_NEW = 4;
    private static final int TOKEN_SAMPLE_TAIL_OFFSET = 1;
    private static final int[] TOKEN_SAMPLE_TAIL_KEPT = {5, 11};

    static Stream<Object[]> tokenSampleStopTailCases() {
        final int stopCount = TOKEN_SAMPLE_TAIL_VOCAB - 1;
        assertTrue(TOKEN_SAMPLE_TAIL_OFFSET < TOKEN_SAMPLE_TAIL_MIN_NEW && stopCount >= TOKEN_SAMPLE_TAIL_MIN_NEW
                        && TOKEN_SAMPLE_TAIL_OFFSET != stopCount,
                "the tail must open the gate at its generatedOffset and close it at every other tail ordinal");
        String report = rowSweepReport(Collections.singleton(TOKEN_SAMPLE_ROW), "token_sample stop tail");
        BuildRow build = parseBuildRows(report).get(TOKEN_SAMPLE_ROW);
        assertTrue(build != null, "the catalog has no COVERAGE_BUILD row for token_sample");
        assertEquals(1, build.numInputs, "the stop-tail call is token_sample's logits-only form (no token mask)");
        List<ScalarRow> scalars = parseBuildScalars(report).getOrDefault(TOKEN_SAMPLE_ROW, Collections.emptyList());
        List<LiteralIntRow> literals =
                parseBuildLiteralInts(report).getOrDefault(TOKEN_SAMPLE_ROW, Collections.emptyList());
        List<AlignmentRow> alignments = parseAlignments(report).getOrDefault(TOKEN_SAMPLE_ROW, Collections.emptyList());
        SampleArgs sample = tokenSampleStopTailSample(parseSampleArgs(report).getOrDefault(TOKEN_SAMPLE_ROW, SampleArgs.NONE));
        List<Object[]> result = new ArrayList<>();
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find()) {
            LaneUnderTest lane = laneForEngineName(m.group(1));
            if (lane == null || !TOKEN_SAMPLE_ROW.equals(m.group(2))) continue;
            DataType dtype = dtypeFromCode(m.group(3));
            if (dtype != DataType.FLOAT) continue;
            String verdict = m.group(4);
            for (int kept : TOKEN_SAMPLE_TAIL_KEPT) {
                String label = lane.name() + "/" + TOKEN_SAMPLE_ROW + "/" + dtype + "/stopTail/kept=" + kept;
                Case c = new Case(lane, TOKEN_SAMPLE_ROW, dtype, verdict, build, scalars,
                        tokenSampleStopTailIArgs(kept), literals, null, alignments, null, sample);
                result.add(new Object[] {label, (Runnable) () -> {
                    lane.requireRunnable();
                    assumeTrue("CENTRAL_TYPED_ADMISSION".equals(verdict), label + ": the lane does not compile "
                            + "token_sample's default call (" + verdict + "), so its stop-tail call runs the native op");
                    new KernelSpecLaneRowParityTest().laneRowParity(c);
                }});
            }
        }
        return result.stream();
    }

    /** [topK 0, seed, minNewTokens, generatedOffset, stopCount, every id but {@code kept}] at IArg ordinals 0..n. */
    private static List<IArgRow> tokenSampleStopTailIArgs(int kept) {
        List<Long> values = new ArrayList<>(Arrays.asList(0L, TOKEN_SAMPLE_TAIL_SEED, (long) TOKEN_SAMPLE_TAIL_MIN_NEW,
                (long) TOKEN_SAMPLE_TAIL_OFFSET, (long) (TOKEN_SAMPLE_TAIL_VOCAB - 1)));
        for (int id = 0; id < TOKEN_SAMPLE_TAIL_VOCAB; id++) if (id != kept) values.add((long) id);
        String[] names = {"topK", "seed", "minNewTokens", "generatedOffset", "stopCount"};
        List<IArgRow> iArgs = new ArrayList<>();
        for (int i = 0; i < values.size(); i++)
            iArgs.add(new IArgRow(i, i < names.length ? names[i] : "stopId", i, values.get(i)));
        return iArgs;
    }

    /** The row's own sample arguments with the logits fixed at [2, TOKEN_SAMPLE_TAIL_VOCAB]: the stop ids name its columns. */
    private static SampleArgs tokenSampleStopTailSample(SampleArgs rowSample) {
        SampleArgs sample = new SampleArgs();
        sample.tArgs = rowSample.tArgs;
        sample.probeTArgs = rowSample.probeTArgs;
        sample.bArgs = rowSample.bArgs;
        sample.strings.addAll(rowSample.strings);
        sample.constants.addAll(rowSample.constants);
        sample.operandTypes.putAll(rowSample.operandTypes);
        sample.shapes.putAll(rowSample.shapes);
        sample.shapes.put(0, new long[] {2, TOKEN_SAMPLE_TAIL_VOCAB});
        return sample;
    }

    /** {@link #tokenSampleStopTailCases()}, each through the full {@link #laneRowParity} proof. Select with
     *  {@code -Dtest=KernelSpecLaneRowParityTest#tokenSampleStopTailParity*}. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("tokenSampleStopTailCases")
    void tokenSampleStopTailParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #constantGenProbeSampleCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("constantGenProbeSampleCases")
    void constantGenProbeSampleParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #eyeOneDnnGraphAdmissionCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("eyeOneDnnGraphAdmissionCases")
    void eyeOneDnnGraphAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #constantPositionOneDnnGraphAdmissionCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("constantPositionOneDnnGraphAdmissionCases")
    void constantPositionOneDnnGraphAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #sliceWindowScatterCases()}, each through the full {@link #laneRowParity} proof. Select with
     *  {@code -Dtest=KernelSpecLaneRowParityTest#sliceWindowScatterParity*}. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("sliceWindowScatterCases")
    void sliceWindowScatterParity(String label, Runnable parity) {
        parity.run();
    }

    private static final Pattern SLICE_WINDOW_IDENTITY =
            Pattern.compile("^SLICE_WINDOW_IDENTITY (\\S+) (\\S+) (.*)$", Pattern.MULTILINE);

    /**
     * ADR-0194 section 6g: calls of a slice-gradient row that differ only in their window control values resolve one
     * program and one compilation identity. That holds for begins, a begin mask, and strides 1, 3 and -2, at one x
     * shape, one dL/dz shape, one rank and one mask structure (KernelLaneCoverage.cpp's SLICE_WINDOW_IDENTITY lines).
     * A compiled artifact is therefore reused across them.
     */
    @Test
    void sliceWindowIdentityIgnoresControlValues() {
        String report = rowSweepReport(SLICE_WINDOW_ROWS, "slice-window-identity");
        Map<String, Map<String, String>> byRow = new LinkedHashMap<>();
        Matcher m = SLICE_WINDOW_IDENTITY.matcher(report);
        while (m.find()) byRow.computeIfAbsent(m.group(1), key -> new LinkedHashMap<>()).put(m.group(2), m.group(3));
        for (String row : SLICE_WINDOW_ROWS) {
            Map<String, String> calls = byRow.get(row);
            assertNotNull(calls, row + ": no SLICE_WINDOW_IDENTITY line in the build coverage report");
            assertTrue(calls.size() >= 2, row + ": fewer than two window calls to compare: " + calls);
            for (Map.Entry<String, String> call : calls.entrySet())
                assertTrue(call.getValue().startsWith("program="),
                        row + "/" + call.getKey() + " did not describe the slice-window program: " + call.getValue());
            Set<String> identities = new LinkedHashSet<>(calls.values());
            assertEquals(1, identities.size(), row + ": calls that differ only in their window control values resolve "
                    + "different program or compilation identities: " + calls);
        }
    }

    private static final Pattern WHOLE_PROGRAM_STRUCTURE =
            Pattern.compile("^WHOLE_PROGRAM_STRUCTURE (\\S+) (\\S+) (.*)$", Pattern.MULTILINE);
    private static final List<String> SPECULATIVE_VERIFY_ROWS = Collections.singletonList("speculative_verify");

    /**
     * ADR-0194 section 6h: speculative_verify's whole-space program asks the same expression sources at its K = 4,
     * V = 4 extent set as at its own K = 1, V = 10 sample, on every swept dtype and under every lane-condition subset
     * (KernelLaneCoverage.cpp's WHOLE_PROGRAM_STRUCTURE lines): its draft rounds are tensor ops over the [K] axis,
     * never unrolled, so no extent enters the program's structure. Artifact identity across K on MLX and OpenVINO is
     * the section's open item, not this claim.
     */
    @Test
    void speculativeVerifyWholeStructureIgnoresDraftLength() {
        String report = rowSweepReport(SPECULATIVE_VERIFY_ROWS, "whole-program-structure");
        Matcher m = WHOLE_PROGRAM_STRUCTURE.matcher(report);
        int lines = 0;
        while (m.find()) {
            if (!m.group(1).startsWith("speculative_verify@")) continue;
            lines++;
            String verdict = m.group(3);
            assertTrue(verdict.startsWith("SAME "), m.group(1) + "/" + m.group(2) + ": " + verdict);
            assertFalse(verdict.endsWith(" sources=0"), m.group(1) + "/" + m.group(2) + " states no source: " + verdict);
        }
        assertTrue(lines > 0, "no WHOLE_PROGRAM_STRUCTURE line for speculative_verify's extent set");
    }

    /**
     * Census delta: the slice gradients' sample calls resolve (they were DELEGATION_ROW_SAMPLE_UNRESOLVED on the
     * delegation lanes while the LAYOUT SLICE program rejected every gradient row), and every census cell of them
     * names a verdict rather than a sample the description cannot resolve.
     */
    @Test
    void sliceWindowRowsResolveTheirSample() {
        String report = rowSweepReport(SLICE_WINDOW_ROWS, "slice-window-census");
        List<String> unresolved = new ArrayList<>();
        for (String line : report.split("\n")) {
            if (!line.contains("SAMPLE_UNRESOLVED")) continue;
            for (String row : SLICE_WINDOW_ROWS)
                if (line.contains(" " + row + " ") || line.contains("'" + row + "'")) unresolved.add(line);
        }
        assertTrue(unresolved.isEmpty(), "slice-gradient census cells still leave their sample unresolved: "
                + unresolved);
        boolean admitted = false;
        Matcher m = COVERAGE_ROW.matcher(report);
        while (m.find())
            admitted |= SLICE_WINDOW_ROWS.contains(m.group(2)) && "CENTRAL_TYPED_ADMISSION".equals(m.group(4));
        assertTrue(admitted, "no lane admits a slice-gradient row's sample call as the slice-window program");
    }

    /** {@link #traceRowCallPartCases()}, each through the full {@link #laneRowParity} proof. Select with
     *  {@code -Dtest=KernelSpecLaneRowParityTest#traceRowCallPartParity*}. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("traceRowCallPartCases")
    void traceRowCallPartParity(String label, Runnable parity) {
        parity.run();
    }

    private static final Pattern ROWCALL_PART_IDENTITY =
            Pattern.compile("^ROWCALL_PART_IDENTITY (\\S+) (\\S+) (.*)$", Pattern.MULTILINE);

    /**
     * ADR-0194 (ruling a6ef380a): a composite's row-call part reads its extents as SCALAR_INTEGRAL values carried by
     * the composite's own SHAPE_TABLE. So calls of trace that differ only in M and N (x = [2, 3, 5], [2, 3, 7],
     * [2, 3, 4]) describe the composite, carry one table with its part's two words, and resolve the same part programs
     * (KernelLaneCoverage.cpp's ROWCALL_PART_IDENTITY lines). A part artifact is therefore reused across them.
     */
    @Test
    void rowCallPartIdentityIgnoresExtents() {
        String report = rowSweepReport(Collections.singleton(TRACE_ROW), "row-call-part-identity");
        Map<String, String> calls = new LinkedHashMap<>();
        Matcher m = ROWCALL_PART_IDENTITY.matcher(report);
        while (m.find()) if (TRACE_ROW.equals(m.group(1))) calls.put(m.group(2), m.group(3));
        assertTrue(calls.size() >= 2, "fewer than two trace calls to compare: " + calls);
        for (Map.Entry<String, String> call : calls.entrySet()) {
            assertTrue(call.getValue().startsWith("parts="),
                    "trace/" + call.getKey() + " did not describe its composite: " + call.getValue());
            assertTrue(call.getValue().endsWith(" table=1"),
                    "trace/" + call.getKey() + " carries no SHAPE_TABLE for its part's extents: " + call.getValue());
        }
        assertEquals(1, new LinkedHashSet<>(calls.values()).size(),
                "trace calls that differ only in M and N resolve different part programs: " + calls);
    }

    private static final Pattern ROWCALL_PART_SPACE_OUTPUTS =
            Pattern.compile("^ROWCALL_PART_SPACE matmul_bp_bp vector (outputs=\\S+|DECLINED .*|THROWS .*)$", Pattern.MULTILINE);
    private static final Pattern ROWCALL_PART_SPACE_STAGE = Pattern.compile(
            "^ROWCALL_PART_SPACE matmul_bp_bp vector stage=(\\d+) part=(\\d+) lanes=(\\S+) own=(\\S+)$", Pattern.MULTILINE);

    /**
     * A composed part's flattened stage runs in the part's own index space, rank 0 included (RowDispatchStages.cpp's
     * appendPartStages, KernelStage::spaceStated). matmul_bp_bp's eps-scalar vector branch writes rank-0 intermediates
     * (its two sums, their add and its alpha scaling) beside two [6] real outputs. Before, every lane resolved a part
     * stage against the composite's outputs[part] (else outputs[0]), so the rank-0 parts ran in a [6] space. Every
     * flattened part stage's lane space (KernelLaneCoverage.cpp's ROWCALL_PART_SPACE lines) must be the part's own
     * result, and at least one such stage must be rank 0 beside a non-scalar real output.
     */
    @Test
    void rowCallPartStageStatesItsOwnSpace() {
        String report = rowSweepReport(Collections.singleton("matmul_bp_bp"), "row-call-part-space");
        Matcher header = ROWCALL_PART_SPACE_OUTPUTS.matcher(report);
        assertTrue(header.find(), "no ROWCALL_PART_SPACE line for matmul_bp_bp's vector branch");
        String outputs = header.group(1);
        assertTrue(outputs.startsWith("outputs="), "matmul_bp_bp's vector branch did not describe its composite: " + outputs);
        assertTrue(Arrays.stream(outputs.substring("outputs=".length()).split("\\],"))
                        .anyMatch(shape -> !shape.replace("]", "").equals("[")),
                "the composite has no non-scalar real output to stand beside a rank-0 part: " + outputs);
        Matcher stage = ROWCALL_PART_SPACE_STAGE.matcher(report);
        int stages = 0;
        int rankZero = 0;
        while (stage.find()) {
            stages++;
            String lanes = stage.group(3);
            String own = stage.group(4);
            assertEquals(own, lanes, "matmul_bp_bp vector stage " + stage.group(1) + " (part " + stage.group(2)
                    + ") runs in " + lanes + ", not its part's own result " + own);
            if ("[]".equals(own)) rankZero++;
        }
        assertTrue(stages > 0, "no flattened part stage reported for matmul_bp_bp's vector branch: " + outputs);
        assertTrue(rankZero > 0, "no part of matmul_bp_bp's vector branch writes a rank-0 result");
    }

    private static final Pattern SLOT_BROADCAST_OUTPUT =
            Pattern.compile("^SLOT_BROADCAST_OUTPUT add (\\S+) ?(.*)$", Pattern.MULTILINE);
    private static final Set<String> JIT_LANES = new HashSet<>(Arrays.asList("triton", "nvrtc", "ptx"));

    /**
     * ADR-0141 "One strided element address", asked once at the slot (ADR-0201 deletion log): add's call with a
     * broadcast output view (output [3, 4] with stride 0 on axis 0) describes no program, so every registered lane --
     * at least one of them a non-JIT, whole-tensor lane -- declines it as NO_PROGRAM before reading its own tables,
     * while the same call with a dense output describes its program (KernelLaneCoverage.cpp's SLOT_BROADCAST_OUTPUT
     * lines). The JIT lanes' own execute-time backstop is JitPerAxisStoreGuardRegressionTest's.
     */
    @Test
    void broadcastOutputViewIsRefusedAtTheSlot() {
        String report = rowSweepReport(Collections.singleton("add"), "slot-broadcast-output");
        Map<String, String> lines = new LinkedHashMap<>();
        Matcher m = SLOT_BROADCAST_OUTPUT.matcher(report);
        while (m.find()) lines.put(m.group(1), m.group(2));
        assertEquals("program=1", lines.get("dense"), "the dense control did not describe add's program: " + lines);
        String broadcast = lines.get("broadcast");
        assertNotNull(broadcast, "no SLOT_BROADCAST_OUTPUT line for the broadcast call: " + lines);
        assertTrue(broadcast.startsWith("program=0 "), "a broadcast output view described a program: " + broadcast);
        assertTrue(broadcast.contains("zero_stride"), "the slot refusal does not name the zero stride: " + broadcast);
        int nonJit = 0;
        for (Map.Entry<String, String> line : lines.entrySet()) {
            if (!line.getKey().startsWith("lane=")) continue;
            String lane = line.getKey().substring("lane=".length());
            assertEquals("DECLINED NO_PROGRAM", line.getValue(),
                    lane + " did not decline the refused slot as NO_PROGRAM");
            if (!JIT_LANES.contains(lane)) nonJit++;
        }
        assertTrue(nonJit > 0, "no non-JIT lane is registered to witness the slot refusal: " + lines);
    }

    /** Census delta: trace's sample call no longer leaves a census cell DELEGATION_ROW_SAMPLE_UNRESOLVED. */
    @Test
    void traceResolvesItsSample() {
        String report = rowSweepReport(Collections.singleton(TRACE_ROW), "trace-census");
        List<String> unresolved = new ArrayList<>();
        for (String line : report.split("\n"))
            if (line.contains("SAMPLE_UNRESOLVED") && (line.contains(" " + TRACE_ROW + " ") || line.contains("'" + TRACE_ROW + "'")))
                unresolved.add(line);
        assertTrue(unresolved.isEmpty(), "trace's census cells still leave its sample unresolved: " + unresolved);
    }

    /** {@link #reductionShapeAdmissionCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("reductionShapeAdmissionCases")
    void reductionShapeAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #legacyRandomArityAdmissionCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("legacyRandomArityAdmissionCases")
    void legacyRandomArityAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #rotationPositionBiasAdmissionCases()}, each through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("rotationPositionBiasAdmissionCases")
    void rotationPositionBiasAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    /** {@link #wholeLaneRecurrenceAdmissionCases()}, each through the full {@link #laneRowParity} proof: the
     *  recurrence rows run on the whole-tensor lane's tensorized carried region and match native at every dtype
     *  and call the lane compiles of them. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("wholeLaneRecurrenceAdmissionCases")
    void wholeLaneRecurrenceAdmissionParity(String label, Runnable parity) {
        parity.run();
    }

    // The MLX EMISSION_DEFECT cluster of the k13c census: argmax/argmin into a BFLOAT16 output (MLX's uint32 pick,
    // which the round-to-odd integer->BFLOAT16 narrow reinterpreted at the position's declared 8-byte width;
    // MlxKernelExprLane.cpp reduceKept now holds the position at INT64), indexreduce/FirstIndex and LastIndex (the
    // count leaf a float walk held in its compute instead of the plan's INT64, mlxCountLeaf), sconv2d_bp's
    // pointwise-wired alternatives sconv2d_bp@alt0/@alt1 (a data-less gradient view's region metadata read input -1,
    // RowDispatch.cpp dispatchProgramMetadata) and the dense recurrences at FLOAT8/FLOAT8_E5M2 (the storage-only output
    // fill binding MlxExprLane::bindTypes refused). Every MLX cell of these rows, their alternative extent sets'
    // included, is a case exactly as casesStream makes it (casesOfReport): a census defect fails its coverage case,
    // every admitted cell is proven against native bit for bit by laneRowParity, and a decline is the native op and no
    // case. Only these rows are swept. Replay one with -Dtest.cases.match="^MLX/sconv2d_bp@".
    // The recurrent scans share the dense recurrences' tensorized whole-output fill (TensorizedRegion::fullOutput:
    // ScanTemplates.h emitRecurrentScanProgram's y, prefix checkpoints and stateOut), so their cells are swept too.
    private static final Set<String> MLX_EMISSION_CLUSTER_ROWS = new LinkedHashSet<>(Arrays.asList("argmax", "argmin",
            "indexreduce/FirstIndex", "indexreduce/LastIndex", "sconv2d_bp", "dynamic_rnn", "gru", "lstmLayer", "sru",
            "static_rnn", "gated_delta_rule", "gated_delta_rule_with_prefix", "mamba2_ssm", "rwkv_wkv6", "rwkv_wkv7"));

    // The recurrent-scan rows whose FP8 cells must be admitted on MLX: gated_delta_rule fills y and stateOut whole,
    // gated_delta_rule_with_prefix also its prefix checkpoints.
    private static final List<String> MLX_RECURRENT_SCAN_FP8_ROWS =
            Arrays.asList("gated_delta_rule", "gated_delta_rule_with_prefix");

    static Stream<Object[]> mlxEmissionClusterCases() {
        Set<LaneUnderTest> lanes = Collections.singleton(LaneUnderTest.MLX);
        List<Object[]> result = new ArrayList<>();
        if (LaneUnderTest.MLX.available()) {
            String report = rowSweepReport(MLX_EMISSION_CLUSTER_ROWS, "mlx-emission-cluster");
            for (Case c : casesOfReport(report, Collections.<String>emptySet())) {
                if (c.lane != LaneUnderTest.MLX) continue;
                result.add(new Object[] {c.toString(), (Runnable) () -> new KernelSpecLaneRowParityTest().laneRowParity(c)});
            }
        }
        return casesOrLanesAbsent(result, lanes, "mlx-emission-cluster" + MLX_EMISSION_CLUSTER_ROWS);
    }

    /** {@link #mlxEmissionClusterCases()}: no MLX cell of the cluster's rows is a census defect, and every admitted
     *  one matches native bit for bit through the full {@link #laneRowParity} proof. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("mlxEmissionClusterCases")
    void mlxEmissionClusterParity(String label, Runnable parity) {
        parity.run();
    }

    static Stream<Object[]> mlxRecurrentScanFp8Cells() {
        List<Object[]> cells = new ArrayList<>();
        for (String row : MLX_RECURRENT_SCAN_FP8_ROWS)
            for (DataType type : new DataType[] {DataType.FLOAT8, DataType.FLOAT8_E5M2})
                cells.add(new Object[] {"MLX/" + row + "/" + type, row, type});
        return cells.stream();
    }

    /** A recurrent scan at FLOAT8 / FLOAT8_E5M2 on MLX: its tensorized region fills y, the prefix checkpoints and
     *  stateOut whole at the output's FP8 storage (a storage-only binding MLX holds as the UINT8 code, 0x00 for the
     *  +0 fill), and admission asks that binding (admitFamilyStage<RECURRENT_SCAN>). The cell is admitted -- never an
     *  emission defect, a decline or a missing cell -- and {@link #mlxEmissionClusterParity} proves it against native
     *  bit for bit. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("mlxRecurrentScanFp8Cells")
    void mlxRecurrentScanFp8FillIsAdmitted(String label, String row, DataType type) {
        assumeTrue(LaneUnderTest.MLX.available(), LaneUnderTest.MLX.assumptionMessage());
        assertEquals("CENTRAL_TYPED_ADMISSION", LaneUnderTest.MLX.coverageVerdict(row, type),
                label + ": " + LaneUnderTest.MLX.coverageCause(row, type));
    }

    /** {@link #visionEmbeddingMergeTritonCases()}, each through the full {@link #laneRowParity} proof: the
     *  row's select holds one stated form in both arms on Triton and matches native at every dtype the
     *  lane compiles of it. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("visionEmbeddingMergeTritonCases")
    void visionEmbeddingMergeTritonParity(String label, Runnable parity) {
        parity.run();
    }

    /** affine_grid/grid_sample on ARM_ACL/ANDROID_NNAPI/OPENVINO/ONEDNN_GRAPH
     *  ({@link #spatialTransformAclNnapiCases()}), gated (never silently) on each lane's own build-info
     *  availability check inside {@link #laneRowParity} ({@link LaneUnderTest#available()}): no cases
     *  are generated at all off a build where none of the four lanes' GraphBackend registers.
     *  ONEDNN_GRAPH's own INPUT_GATHER gap (unrelated to OUTPUT_COORD) still lands its case on the
     *  SUPPLY path rather than CENTRAL_TYPED_ADMISSION; every other lane here reaches a real
     *  compiled admission. A call a lane does not take runs the native op and is no case here
     *  -- see {@link #spatialTransformAclNnapiCases()}. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("spatialTransformAclNnapiCases")
    void spatialTransformAclNnapiParity(String label, Runnable parity) {
        parity.run();
    }

    /** affine_grid at FLOAT, HALF and BFLOAT16 on the MLX and Triton lanes. The row's source coordinates are a
     *  DOUBLE-scoped walk over narrower image storage, so its STORAGE_ROUND reads a DOUBLE operand. KernelExpr.h
     *  defines the node's value as the operand rounded to the storage precision and held in the walk's compute
     *  type, and the typed plan (KernelExprTyping.cpp) holds the node in that type. Both lanes answer
     *  {@code exprValueType}, so a statement that returns another type makes the cell an EMISSION_DEFECT decline
     *  ("... but the typed plan holds it as ...") and fails the admission assertion of
     *  {@link #affineGridStorageRoundAdmitsAndMatchesNative}. Select it with
     *  {@code -Dtest=KernelSpecLaneRowParityTest#affineGridStorageRoundAdmitsAndMatchesNative*
     *  -Dtest.cases.match='^(MLX|TRITON)/affine_grid/'}; the trailing wildcard is what makes Surefire match a
     *  parameterized method. */
    static Stream<Object[]> affineGridStorageRoundCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.MLX, LaneUnderTest.TRITON))
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16))
                cases.add(new Object[] {lane.name() + "/affine_grid/" + dtype + "/storage-round", lane, dtype});
        return cases.stream();
    }

    /** One {@link #affineGridStorageRoundCases()} cell. The lane admits the row: its census cell is a
     *  CENTRAL_TYPED_ADMISSION, neither a decline nor an EMISSION_DEFECT. The parity harness's case for that
     *  cell, the full {@link #laneRowParity} proof, then emits the row in the lane and matches native. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("affineGridStorageRoundCases")
    void affineGridStorageRoundAdmitsAndMatchesNative(String label, LaneUnderTest lane, DataType dtype) {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict("affine_grid", dtype),
                label + ": " + lane.coverageCause("affine_grid", dtype));
        Map<String, Set<DataType>> rows = Collections.singletonMap("affine_grid", Collections.singleton(dtype));
        List<Object[]> cells = primitiveConformanceCases(rows, Collections.singleton(lane))
                .collect(Collectors.toList());
        assertEquals(1, cells.size(), label + ": the admitted cell must be a case of the parity harness");
        ((Runnable) cells.get(0)[1]).run();
    }

    /** The data-movement rows whose elements the lane only carries (a body-less position program, a compaction
     *  select, a carried full output): no arithmetic reads the value, so a narrow float storage type needs no
     *  compute type of its own. NVRTC and PTX declined every one of them at HALF and BFLOAT16 ("no compute type")
     *  while the Triton and CPU lanes carried them through the walk's struct-type tracking. */
    private static final List<String> STORAGE_CARRY_MOVEMENT_ROWS = Collections.unmodifiableList(Arrays.asList(
            "reshape", "reshape_no_copy", "permute", "expand_dims", "squeeze", "strided_slice", "slice", "tile",
            "stack", "concat", "split", "flatten", "broadcast_to", "Where"));

    /** {@link #STORAGE_CARRY_MOVEMENT_ROWS} at HALF and BFLOAT16 on the NVRTC and PTX lanes. Select it with
     *  {@code -Dtest=KernelSpecLaneRowParityTest#storageCarryMovementAdmitsAndMatchesNative*
     *  -Dtest.cases.match='^(NVRTC|PTX)/'}; the trailing wildcard is what makes Surefire match a parameterized
     *  method. */
    static Stream<Object[]> storageCarryMovementCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.NVRTC, LaneUnderTest.PTX))
            for (String row : STORAGE_CARRY_MOVEMENT_ROWS)
                for (DataType dtype : Arrays.asList(DataType.HALF, DataType.BFLOAT16))
                    cases.add(new Object[] {lane.name() + "/" + row + "/" + dtype + "/storage-carry", lane, row,
                            dtype});
        return cases.stream();
    }

    /** One {@link #storageCarryMovementCases()} cell. The lane admits the row: its census cell is a
     *  CENTRAL_TYPED_ADMISSION, neither a decline nor a native supply. The parity harness's case for that
     *  cell, the full {@link #laneRowParity} proof, then emits the row in the lane and holds its output to the
     *  native eager run's raw bits. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("storageCarryMovementCases")
    void storageCarryMovementAdmitsAndMatchesNative(String label, LaneUnderTest lane, String row, DataType dtype) {
        lane.requireRunnable();
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict(row, dtype),
                label + ": " + lane.coverageCause(row, dtype));
        Map<String, Set<DataType>> rows = Collections.singletonMap(row, Collections.singleton(dtype));
        List<Object[]> cells = primitiveConformanceCases(rows, Collections.singleton(lane))
                .collect(Collectors.toList());
        assertEquals(1, cells.size(), label + ": the admitted cell must be a case of the parity harness");
        ((Runnable) cells.get(0)[1]).run();
    }

    /** ctc_loss at every float dtype on the stage-loop lanes. Its composite (kCtcLossGraph) holds a RowGraph LOOP
     *  whose body runs once per time step (ADR-0184 decision 3): a lane admits it only when its executor repeats
     *  the body's stage range (LaneTableTraits::stageLoops, RowDispatchStages.cpp), and Triton and both JIT text
     *  lanes launch their stages in kernelspec::stageLaunchOrder. The loop body's own wiring was the first
     *  decline ("add takes 2 inputs, the invocation binds 3"); the stage-loop gate is the second on NVRTC and
     *  PTX. Select it with {@code -Dtest=KernelSpecLaneRowParityTest#ctcLossStageLoopAdmitsAndMatchesNative*
     *  -Dtest.cases.match='^(TRITON|NVRTC|PTX)/ctc_loss/'}; the trailing wildcard is what makes Surefire match a
     *  parameterized method. */
    static Stream<Object[]> ctcLossStageLoopCases() {
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.TRITON, LaneUnderTest.NVRTC, LaneUnderTest.PTX))
            for (DataType dtype : Arrays.asList(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE))
                cases.add(new Object[] {lane.name() + "/ctc_loss/" + dtype + "/stage-loop", lane, dtype});
        return cases.stream();
    }

    /** One {@link #ctcLossStageLoopCases()} cell. The lane admits the row: its census cell is a
     *  CENTRAL_TYPED_ADMISSION, neither a decline nor a native supply. The parity harness's case for that cell,
     *  the full {@link #laneRowParity} proof, then runs the repeated body on the lane and holds its output to the
     *  native eager run's raw bits. */
    @ParameterizedTest(name = "{0}")
    @MethodSource("ctcLossStageLoopCases")
    void ctcLossStageLoopAdmitsAndMatchesNative(String label, LaneUnderTest lane, DataType dtype) {
        assumeTrue(lane.available(), lane.assumptionMessage());
        assertEquals("CENTRAL_TYPED_ADMISSION", lane.coverageVerdict("ctc_loss", dtype),
                label + ": " + lane.coverageCause("ctc_loss", dtype));
        Map<String, Set<DataType>> rows = Collections.singletonMap("ctc_loss", Collections.singleton(dtype));
        List<Object[]> cells = primitiveConformanceCases(rows, Collections.singleton(lane))
                .collect(Collectors.toList());
        assertEquals(1, cells.size(), label + ": the admitted cell must be a case of the parity harness");
        ((Runnable) cells.get(0)[1]).run();
    }

    /** NEEDS_BUILDER rows and out-of-scope engine names must stay visible, never silently dropped. */
    @Test
    void reportCoverageCaseGeneration() {
        // A -Dkernelspec.rowParity.rows run summarizes the named rows' cells only (the row sweep
        // carries their COVERAGE lines and the COVERAGE_BUILD section); unset, every row.
        String namedRows = System.getProperty(ROWS_PROPERTY, "").trim();
        String report = namedRows.isEmpty() ? wholeCatalogCoverageReport()
                : rowSweepReport(Arrays.asList(namedRows.split(",")), "reportCoverageCaseGeneration");
        Map<String, BuildRow> builds = parseBuildRows(report);
        assertFalse(builds.isEmpty(), "COVERAGE_BUILD section missing from the coverage report:\n" + report);

        List<BuildRow> needsBuilder = new ArrayList<>();
        int generic = 0;
        for (BuildRow b : builds.values()) {
            if ("NEEDS_BUILDER".equals(b.verdict)) needsBuilder.add(b);
            else generic++;
        }

        Set<String> engines = new TreeSet<>();
        Set<String> unmatchedEngines = new TreeSet<>();
        Map<CoverageOutcome, Integer> outcomes = new LinkedHashMap<>();
        List<CoverageCell> cells = parseCoverageCells(report);
        // Admission is CENTRAL_TYPED_ADMISSION alone. A SUPPLY cell is the native op running as a native
        // region: it is a served case below but is counted apart, never as admitted.
        int admittedCells = 0;
        int suppliedCells = 0;
        for (CoverageCell cell : cells) {
            engines.add(cell.engine);
            outcomes.merge(cell.outcome(), 1, Integer::sum);
            if ("CENTRAL_TYPED_ADMISSION".equals(cell.verdict)) admittedCells++;
            else if ("SUPPLY".equals(cell.verdict)) suppliedCells++;
            if (cell.outcome() == CoverageOutcome.UNKNOWN_ENGINE) unmatchedEngines.add(cell.engine);
        }

        StringBuilder sb = new StringBuilder();
        sb.append("KernelSpecLaneRowParityTest case-generation summary.\n");
        sb.append("Engines present in report: ").append(engines).append('\n');
        sb.append("Unknown census engines: ").append(unmatchedEngines).append('\n');
        sb.append("Census-only engine reasons: ").append(CENSUS_ONLY_ENGINES).append('\n');
        sb.append("Cell outcomes: ").append(outcomes).append('\n');
        sb.append("Cell verdicts: admitted=").append(admittedCells).append(" supplied=").append(suppliedCells)
                .append(" (supplied cells are native regions, not admitted)\n");
        // Coverage is row-level: a backend covers a row when a kernel spec implementation exists
        // for it there. The dtype cells above are only where that was read from.
        for (Map.Entry<String, Map<RowCoverage, Set<String>>> engine : rowCoverage(cells).entrySet()) {
            Map<RowCoverage, Set<String>> rows = engine.getValue();
            int implemented = rows.get(RowCoverage.IMPLEMENTED).size();
            int nativeRegion = rows.get(RowCoverage.NATIVE_REGION).size();
            int nativeOnly = rows.get(RowCoverage.NATIVE).size();
            sb.append("ROW_COVERAGE ").append(engine.getKey()).append(" implemented=").append(implemented)
                    .append(" nativeRegion=").append(nativeRegion).append(" native=").append(nativeOnly)
                    .append(" rows=").append(implemented + nativeRegion + nativeOnly).append('\n');
            sb.append("  native rows: ").append(rows.get(RowCoverage.NATIVE)).append('\n');
        }
        sb.append("COVERAGE_BUILD rows: GENERIC=").append(generic)
                .append(" NEEDS_BUILDER=").append(needsBuilder.size()).append('\n');
        for (BuildRow b : needsBuilder) {
            sb.append("  NEEDS_BUILDER ").append(b.row).append(" op=").append(b.opName)
                    .append(" identity=").append(b.identityKind).append(" category=").append(b.category)
                    .append(" -- ").append(b.reason).append('\n');
        }
        sb.append("Census cells: ").append(cells.size()).append("; parameterized cases (every cell a lane takes): ")
                .append(cells.size() - outcomes.getOrDefault(CoverageOutcome.NATIVE, 0)).append('\n');
        // A named-row run (or -Dkernelspec.rowParity.echoCells=true) also echoes the cell lines with their cause
        // and detail, and each non-admitted cell's whole reason (COVERAGE_CELL_REASON, which a SUPPLY cell's
        // COVERAGE line does not carry): a row whose every cell is native yields no laneRowParity case, and this is
        // where its decline reasons are read.
        if (!namedRows.isEmpty() || Boolean.getBoolean(ECHO_CELLS_PROPERTY)) {
            for (String line : report.split("\n"))
                if (line.startsWith("COVERAGE ") || line.startsWith("COVERAGE_CELL_REASON ")
                        || line.startsWith("COVERAGE_ONE_VALUE_WHOLE "))
                    sb.append("  ").append(line).append('\n');
        }
        System.out.println(sb);

        assertTrue(unmatchedEngines.isEmpty(), "Unknown engines in coverage census: " + unmatchedEngines + "\n" + sb);
    }

    /**
     * matrix_band_part's 3-input tensor-bound form (lower/upper supplied as scalar tensor operands
     * instead of the 2-IArg form) has no {@code KernelSpec} row of its own --
     * {@code KernelSpecOpTable.cpp} (read-only, task #176) only registers the 2-IArg form
     * ({@code numLower=-1, numUpper=-1}), so {@code classifyKernelBuildCoverage} never emits a case
     * for it and the catalog-driven {@link #laneRowParity} loop above cannot reach this branch.
     * Covered here as a direct, non-catalog comparison instead: the same bounds fed through both
     * forms of {@code matrix_band_part.cpp} (lines 37-51) must produce bit-identical output, since
     * both forms funnel into the exact same {@code helpers::matrixBandPart(... minLower, maxUpper)}
     * call once the bounds are read. Bounds are chosen strictly in-range and non-negative on both
     * sides (lower=1 &lt; ROWS=4, upper=2 &lt; COLS=64) -- the harder branch of matrix_band_part.cpp's
     * own {@code REQUIRE_TRUE(minLower < 0 || minLower < N, ...)} / {@code REQUIRE_TRUE(maxUpper < 0
     * || maxUpper < M, ...)} checks -- rather than the always-valid negative "keep all bands"
     * shortcut, so the real bound math in {@code helpers::matrixBandPart} is actually exercised.
     */
    @Test
    void matrixBandPartThreeTensorForm() {
        long lower = 1;  // < ROWS (4), non-negative
        long upper = 2;  // < COLS (64), non-negative
        INDArray x = operand(DataType.FLOAT, ROWS, COLS, 0, 0);

        INDArray viaIArgs = Nd4j.exec(DynamicCustomOp.builder("matrix_band_part")
                .addInputs(x.dup())
                .addIntegerArguments(lower, upper)
                .build())[0];

        INDArray viaTensors = Nd4j.exec(DynamicCustomOp.builder("matrix_band_part")
                .addInputs(x.dup(), Nd4j.scalar(DataType.INT, lower), Nd4j.scalar(DataType.INT, upper))
                .build())[0];

        KernelCatalogComparison.assertBitExact(
                "matrix_band_part: 3-input tensor-bound form must match the 2-IArg form for the same "
                        + "in-range bounds (lower=" + lower + ", upper=" + upper + ")", viaIArgs, viaTensors);
    }

    /**
     * Gamma has a pole at every non-positive integer, so digamma = Gamma'/Gamma and
     * lgamma = log|Gamma| are a true +infinity there on every floating dtype, HALF and BFLOAT16
     * included, never the dtype's finite maximum ({@code gammaMathFunc.h} diGammaScalarAcc's
     * {@code infinityOrMax<AccT>()}, {@code templatemath.h} sd_lgamma). Native eager only: this is
     * the oracle side of the lane parity contract, which {@link #EDGES} then compares every lane
     * against.
     */
    @Test
    void digammaAndLgammaPolesAreTrueInfinityAcrossDtypes() {
        double[] poles = {0.0, -1.0, -2.0};
        DataType[] dtypes = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        for (DataType dtype : dtypes) {
            for (double pole : poles) {
                INDArray x = Nd4j.scalar(pole).castTo(dtype);

                double digammaValue = Nd4j.math().digamma(x.dup())
                        .castTo(DataType.DOUBLE).getDouble(0);
                assertTrue(Double.isInfinite(digammaValue) && digammaValue > 0,
                        "digamma(" + pole + ") at dtype=" + dtype + " must be true +infinity "
                                + "(Gamma has a pole here), got " + digammaValue);

                double lgammaValue = Nd4j.math().lgamma(x.dup())
                        .castTo(DataType.DOUBLE).getDouble(0);
                assertTrue(Double.isInfinite(lgammaValue) && lgammaValue > 0,
                        "lgamma(" + pole + ") at dtype=" + dtype + " must be true +infinity "
                                + "(log|Gamma| diverges at a pole), got " + lgammaValue);
            }
        }
    }

    /**
     * The non-finite inputs of lgamma and digamma on every floating dtype. lgamma(+inf) = +inf and
     * lgamma(-inf) = +inf (C99 Annex F: every double from -2^52 down is a negative integer, a pole,
     * so -infinity is one too). digamma(+inf) = +inf (psi(x) ~ log x); digamma(-inf) is NaN: the
     * poles of digamma have no sign (-1/(x+n) changes sign across each), and the reflection's
     * tan(pi x) is NaN there. NaN stays NaN.
     */
    @Test
    void lgammaAndDigammaAtInfinityAndNaNAcrossDtypes() {
        DataType[] dtypes = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        for (DataType dtype : dtypes) {
            INDArray x = Nd4j.createFromArray(Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN)
                    .castTo(dtype);
            double[] lgamma = Nd4j.math().lgamma(x.dup()).castTo(DataType.DOUBLE).toDoubleVector();
            double[] digamma = Nd4j.math().digamma(x.dup()).castTo(DataType.DOUBLE).toDoubleVector();

            assertEquals(Double.POSITIVE_INFINITY, lgamma[0], "lgamma(+inf) at dtype=" + dtype);
            assertEquals(Double.POSITIVE_INFINITY, lgamma[1], "lgamma(-inf) at dtype=" + dtype);
            assertTrue(Double.isNaN(lgamma[2]), "lgamma(NaN) at dtype=" + dtype + ", got " + lgamma[2]);

            assertEquals(Double.POSITIVE_INFINITY, digamma[0], "digamma(+inf) at dtype=" + dtype);
            assertTrue(Double.isNaN(digamma[1]), "digamma(-inf) at dtype=" + dtype + ", got " + digamma[1]);
            assertTrue(Double.isNaN(digamma[2]), "digamma(NaN) at dtype=" + dtype + ", got " + digamma[2]);
        }
    }

    /**
     * Directive A regression for the (a)-classification {@code infOrMax} -> {@code infinityOrMax}
     * fix in {@code segment_semantics.h}'s {@code SegMax}/{@code SegMin} {@code identity()}: a
     * value-based reduce's own identity element for an all-+/-infinity HALF/BFLOAT16 input must be a
     * true infinity, matching FLOAT/DOUBLE -- the "reduce_max/min of an all-+/-inf array" example
     * from this directive's own wording. {@code segmentMax}/{@code segmentMin} are exercised here as
     * a plain value reduce (as opposed to an index reduce like {@code IndexMax}/{@code IndexMin},
     * fixed the same way in {@code ops.h} this round), with every element in one segment so the
     * whole input participates in the single reduction and its result IS the identity-seeded
     * reduction result for an all-infinity input.
     */
    @Test
    void segmentMaxMinIdentityIsTrueInfinityAcrossDtypes() {
        DataType[] dtypes = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        for (DataType dtype : dtypes) {
            // One segment, whole input. Each graph gets its own ids array: SameDiff.close() closes
            // the constants it was given, so sdMax would free an array shared with sdMin.
            try (SameDiff sdMax = SameDiff.create()) {
                INDArray allPositiveInf = Nd4j.valueArrayOf(new long[]{4}, Double.POSITIVE_INFINITY, dtype);
                SDVariable dataVar = sdMax.var("data", allPositiveInf);
                SDVariable segVar = sdMax.constant("segIds", Nd4j.zeros(DataType.INT32, 4));
                double maxValue = sdMax.segmentMax(dataVar, segVar).eval()
                        .castTo(DataType.DOUBLE).getDouble(0);
                assertTrue(Double.isInfinite(maxValue) && maxValue > 0,
                        "segmentMax over an all +infinity " + dtype + " segment must report true "
                                + "+infinity, got " + maxValue);
            }

            try (SameDiff sdMin = SameDiff.create()) {
                INDArray allNegativeInf = Nd4j.valueArrayOf(new long[]{4}, Double.NEGATIVE_INFINITY, dtype);
                SDVariable dataVar = sdMin.var("data", allNegativeInf);
                SDVariable segVar = sdMin.constant("segIds", Nd4j.zeros(DataType.INT32, 4));
                double minValue = sdMin.segmentMin(dataVar, segVar).eval()
                        .castTo(DataType.DOUBLE).getDouble(0);
                assertTrue(Double.isInfinite(minValue) && minValue < 0,
                        "segmentMin over an all -infinity " + dtype + " segment must report true "
                                + "-infinity, got " + minValue);
            }
        }
    }

    /**
     * Directive A/E's literal "reduce_max/min of an all-+/-inf HALF/BF16 array equals +/-inf"
     * example: {@code INDArray.maxNumber()}/{@code minNumber()} are the direct entry points to
     * {@code ops.h}'s plain value {@code Max}/{@code Min} {@code DECLARE_REDUCE_OP} structs (as
     * opposed to the index-returning {@code IndexMax}/{@code IndexMin} covered by {@link
     * #digammaAndLgammaPolesAreTrueInfinityAcrossDtypes} indirectly and {@link
     * #segmentMaxMinIdentityIsTrueInfinityAcrossDtypes} by a different value-reduce op) -- both
     * already route their identity through {@code infinityOrMax<X>()}, never the old generic
     * {@code infOrMax<X>()} fallback that silently substituted a finite {@code max<T>()} for
     * HALF/BFLOAT16.
     */
    @Test
    void wholeArrayMaxMinOfAllInfinityIsTrueInfinityAcrossDtypes() {
        DataType[] dtypes = {DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
        for (DataType dtype : dtypes) {
            INDArray allPositiveInf = Nd4j.valueArrayOf(new long[]{4}, Double.POSITIVE_INFINITY, dtype);
            double maxValue = allPositiveInf.maxNumber().doubleValue();
            assertTrue(Double.isInfinite(maxValue) && maxValue > 0,
                    "maxNumber() over an all +infinity " + dtype + " array must report true "
                            + "+infinity, got " + maxValue);

            INDArray allNegativeInf = Nd4j.valueArrayOf(new long[]{4}, Double.NEGATIVE_INFINITY, dtype);
            double minValue = allNegativeInf.minNumber().doubleValue();
            assertTrue(Double.isInfinite(minValue) && minValue < 0,
                    "minNumber() over an all -infinity " + dtype + " array must report true "
                            + "-infinity, got " + minValue);
        }
    }

    // ── Shared diagnostics setup ────────────────────────────────────────────────

    /**
     * Opens the categories this harness needs (COMPILE/FUSION/JIT/FALLBACK) OR'd onto whatever the
     * operator already configured via {@code -Dnd4j.dsp.diagnostics}/{@code ND4J_DSP_DIAGNOSTICS},
     * and raises the level to at least {@code LEVEL_DETAILED} without ever lowering a {@code
     * -Dnd4j.dsp.diagnostics.level=full} the operator asked for (coordinator finding: the previous
     * unconditional {@code setCategories}/{@code setLevel(LEVEL_DETAILED)} silently replaced --
     * never OR'd onto -- an operator-configured {@code ALL}/{@code full}, so a one-off debugging
     * rerun printed no real-time {@code DSP_DIAG} lines even though every event was still counted
     * into the ring). {@link DspDiagnostics#scope} already restores both the mask and the level
     * captured at open time when the returned {@link DspDiagnostics.Scope} closes; this helper only
     * adds the one missing piece -- raising the level -- on top of it. Callers must close the
     * returned scope (ideally in the same {@code finally} that restores {@code
     * InferenceSession.setDynamicShapePlanEnabled}). The lane's own {@link
     * LaneUnderTest#proofDiagnosticCategories} are always included, so a lane whose ran-in-lane
     * proof is a ring event (Vulkan's {@code GRAPH_REPLAY} capture/replay markers) never depends on
     * the operator's {@code -Dnd4j.dsp.diagnostics}.
     */
    // Package-visible (not private): KernelSpecLegacyIdentityParityTest reuses this exact scope
    // setup instead of re-deriving a second one.
    static DspDiagnostics.Scope openDiagnosticsScope(LaneUnderTest lane) {
        int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
        DspDiagnostics.Scope scope = DspDiagnostics.scope(
                DspDiagnostics.COMPILE | DspDiagnostics.FUSION | DspDiagnostics.JIT | DspDiagnostics.FALLBACK
                        | lane.proofDiagnosticCategories());
        DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
        return scope;
    }

    // SUPPLY and EMIT both use canonical native primitive math. A vendor
    // helper may intentionally approximate expf; mixing it into the oracle
    // would test helpers-on versus helpers-off instead of this lane's body.
    // SUPPLY still requires native ownership, lifecycle and raw-bit parity.
    private static void runSupplyCase(Case c) {
        List<LaidOut> allInputs = caseInputs(c);

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.Scope diagScope = null;
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = openDiagnosticsScope(c.lane);

            SDVariable[] placeholders = buildPlaceholders(sd, c, allInputs.get(0).operands);
            buildLaneGraph(sd, c, placeholders, allInputs.get(0).operands);
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // The lane is pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile), so no
            // other backend's admission or emission probe runs on, or decides, this case.
            pin = c.lane.pinBeforeFirstCompile(sd, c.toString());

            String context = c.toString();
            for (int it = 0; it < ITERATIONS; it++) {
                seedIteration(it);
                LaidOut inputs = allInputs.get(it);
                INDArray[] actual = pinnedOutputs(sd, pin, c, placeholders, inputs.operands);
                INDArray[] oracle = nativePrimitiveReferenceOutputs(c, inputs.built, it);
                assertCallMatches(c, it, "[" + compiledBy(sd) + "]", inputs.built, oracle, actual);
                if (it == 0) {
                    List<String> declines = c.lane.selectForPlan(sd.dsp(), context);
                    assertTrue(declines.isEmpty(), c + ": the registry says SUPPLY but the lane declined: " + declines);
                }
            }
            // Every row case holds the lane to the backend that actually compiled the op's segment (every lane,
            // EMIT and SUPPLY alike), read after the pinned calls: a segment another backend compiled fails here.
            c.lane.assertOpSegmentCompiledByLane(sd.dsp(), effectiveOpNameFor(c), laneRowDtype(c));
            // effectiveOpNameFor: the trace/audit records the op actually constructed and
            // compiled, which for a NATIVE_FUSED row is its FusedBindingProfile's host op, never
            // the row's own non-constructible name (see effectiveOpNameFor's javadoc).
            c.lane.assertSuppliedNative(sd.dsp(), effectiveOpNameFor(c), context);
        } finally {
            if (pin != null) pin.close();
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // nativePrimitiveReferenceOutputs lives in KernelCatalogReference; available here via the static import above.

    /**
     * The operands of every iteration ({@code operandFor}), stored in the case's layout
     * ({@link KernelCatalogLayout#layOut}). A literal-int operand and a graph constant keep their built
     * storage. A layout that stores no operand differently than C_DENSE (F_DENSE over operands of at
     * most one non-unit axis, say) has nothing to prove and skips, named.
     */
    private static List<LaidOut> caseInputs(Case c) {
        int numInputs = numInputsFor(c);
        boolean[] fixed = new boolean[numInputs];
        for (int i = 0; i < numInputs; i++)
            fixed[i] = literalIntRowFor(c, i) != null || c.sample.constants.contains(i);
        List<LaidOut> allInputs = new ArrayList<>();
        for (int it = 0; it < ITERATIONS; it++) {
            INDArray[] xs = new INDArray[numInputs];
            for (int i = 0; i < numInputs; i++) xs[i] = operandFor(c, i, it);
            allInputs.add(KernelCatalogLayout.layOut(c.layout, xs, fixed));
        }
        assumeTrue(c.layout == InputLayout.C_DENSE || allInputs.get(0).changed,
                c + ": layout " + c.layout + " stores no operand differently than C_DENSE (operand shapes "
                        + KernelCatalogLayout.shapesOf(allInputs.get(0).operands) + ")");
        return allInputs;
    }

    /**
     * The graph a lane runs. C_DENSE operands feed the identity-padded row op ({@link
     * KernelCatalogReference#buildGenericGraph}), so the op reads a value its own segment produced. Any other
     * layout feeds the row op alone (the oracle's graph, {@link KernelCatalogReference#buildReferenceGraph}):
     * the pad would hand the op a dense intermediate, and the layout under test would never reach it.
     */
    private static void buildLaneGraph(SameDiff sd, Case c, SDVariable[] placeholders, INDArray[] sample) {
        if (c.layout == InputLayout.C_DENSE) {
            buildGenericGraph(sd, c, placeholders, sample);
        } else {
            buildReferenceGraph(sd, c, placeholders, sample, false);
        }
    }

    /**
     * {@code true} only when segment 0 is, AT THIS INSTANT, compiled to the forced lane's own body
     * -- read any time, before or after a {@code sd.output()} call, never a hardcoded iteration
     * index. {@code isCompiled()} itself is safe to
     * call at any time (it never throws, pre- or post-compile); once it reports {@code true} the
     * native plan handle is guaranteed non-null, so it is then safe to refine the answer with
     * {@link DspPlanAssertions#getSegmentReplayMode} on segment 0 -- which DOES throw if called
     * while the handle is still null -- to rule out a same-call {@code SLOT_BY_SLOT} fallback on an
     * otherwise already-compiled plan.
     *
     * <p>Coordinator finding (task #217): a compiled, non-slot-by-slot segment 0 only proves THIS
     * lane's body is installed when the lane's own {@link LaneUnderTest.RanInLaneStrategy} is
     * exclusive ({@code FORCED_MODE_AUDIT} -- an explicit, non-AUTO {@code GraphExecutionMode} that
     * excludes every other lane from compiling the segment, confirmed by {@code "wasCompiled":true}
     * alone). {@code AUTO_MODE_TAGGED_AUDIT} lanes (CPU_MLIR, OpenVINO) run under plain {@code AUTO},
     * now pinned before the first compiling call ({@link LaneUnderTest#pinBeforeFirstCompile}); before
     * that pin existed, AUTO's own cascade was free at iteration 0 to resolve segment 0 to a completely
     * different backend, and the tag check below remains the proof that it did not (observed then: {@code
     * CPU_MLIR/elu/FLOAT/EMIT} iteration 0 compiled under {@code backend=OpenVINO}, probe {@code
     * /tmp/probe-217-elu.log} lines 2417-2520). That segment is real, compiled, and replaying -- so
     * the old check reported {@code true} -- but it is not this lane's own body, so the oracle this
     * signal feeds into ({@link #oracleFor}) must not switch to the helpers-off precomputed value
     * for that call. Mirror {@link LaneUnderTest#assertEmittedInLane}'s own {@code
     * segmentCompiledBackend(...).contains(tag)} proof exactly instead of reinventing a second idiom.
     *
     * <p>Renamed from {@code laneExecutedThisCall} (DSP one-application-per-invocation semantics):
     * this is a point-in-time "is it compiled to the lane's body right now" signal,
     * not proof that a just-returned call actually dispatched through that body. {@code
     * NativeDynamicShapePlan_segments.cpp}'s {@code executeSegmentWithSpecificBackend} /
     * {@code invocationSatisfiedByWarmup} now also defer execution on a FIRST-call warmup (not only
     * the pre-existing shape-drift case), so the call that flips this signal from {@code false} to
     * {@code true} is itself still running the pre-compile warmup body, not the compiled artifact --
     * see {@link #laneExecutedThisCall(boolean, boolean)} for the actual per-call proof.
     */
    private static boolean laneCompiledSignal(SameDiff sd, Case c) {
        if (!sd.dsp().isCompiled()) {
            // Plan has not finished compiling yet: nothing to check. DspPlanAssertions
            // .getSegmentReplayMode() requires a non-null native plan handle and throws otherwise,
            // so isCompiled() is the only safe signal to read before that.
            return false;
        }
        int mode = DspPlanAssertions.getSegmentReplayMode(sd, 0);
        if (mode == DspPlanAssertions.REPLAY_MODE_NONE || mode == DspPlanAssertions.REPLAY_MODE_SLOT_BY_SLOT) {
            return false;
        }
        if (c.lane.strategy == LaneUnderTest.RanInLaneStrategy.AUTO_MODE_TAGGED_AUDIT) {
            String backend = sd.dsp().segmentCompiledBackend(0);
            return backend != null && backend.contains(c.lane.tag);
        }
        return true;
    }

    /**
     * The actual per-call proof that a compiled lane body dispatched through the backend THIS call,
     * rather than merely finishing a warmup-commit (DSP one-application-per-invocation fix,
     * {@code NativeDynamicShapePlan_segments.cpp}'s {@code invocationSatisfiedByWarmup}). {@code
     * signalBeforeThisCall} is {@link #laneCompiledSignal} read before {@code sd.output()} was
     * called; {@code signalAfterThisCall} is the same signal read immediately after. A call that
     * only warms up and compiles a previously-uncompiled (or just-invalidated) segment flips the
     * signal from {@code false} to {@code true} within that SAME call -- it never actually runs the
     * freshly-compiled artifact, so it must not count. Only a call that is ALREADY compiled to the
     * lane's body on entry (signal true before AND after) proves that call's output came from the
     * compiled, replaying backend.
     *
     * <p>Delegates to the shared {@link DspPlanCompilation#laneExecutedThisCall(boolean, boolean)}
     * primitive -- the same before&&after proof {@code RandomFamilyRawBitParityTest} and
     * {@code CpuMlirParallelLoweringTest}'s settle loops are built on, kept here only as a
     * same-named alias so existing javadoc links in this file keep resolving.
     */
    private static boolean laneExecutedThisCall(boolean signalBeforeThisCall, boolean signalAfterThisCall) {
        return DspPlanCompilation.laneExecutedThisCall(signalBeforeThisCall, signalAfterThisCall);
    }

    /**
     * Exact audit reason every lane records for a slot that resolved to a view or a forward
     * identity alias (RoutingPolicySegmentHelpers.h, slotRecordsDeviceWork: a zero-compute metadata
     * alias for which no lane runs anything; written by VulkanGraphBackend.cpp and
     * NativeDynamicShapePlan.cpp). A row op whose slot carries exactly this reason inside a segment
     * the lane owns and executed this invocation was delivered by that lane: its output is the
     * view, and every value is still compared bit-exact against the oracle. Any other
     * native-handled reason is not a receipt.
     */
    private static final String RESOLVED_VIEW_METADATA_ALIAS_REASON = "metadata alias; no emitted device dispatch";

    private static boolean isResolvedViewMetadataAlias(JsonObject op) {
        return !op.get("wasCompiled").getAsBoolean()
                && op.get("isNativeHandled").getAsBoolean()
                && op.has("reason")
                && !op.get("reason").isJsonNull()
                && RESOLVED_VIEW_METADATA_ALIAS_REASON.equals(op.get("reason").getAsString());
    }

    // The delivery receipt (invocationGeneration/backendExecutionGeneration/
    // backendExecutedThisInvocation/executedByBackend/emittedExecutedThisInvocation) is stamped
    // generically by NativeDynamicShapePlan::recordBackendExecution, called from the one shared
    // executeSegmentWithSpecificBackend seam every graph backend's steady-state execution goes
    // through (NativeDynamicShapePlan_segments.cpp; the CPU-build frozen fast path in
    // NativeDynamicShapePlan_cuda_stubs.cpp and Vulkan's own graph/vulkan/NativeDynamicShapePlan.cpp
    // call the same recordBackendExecution). So every lane uses this same strong per-invocation
    // proof -- never the weaker compilation-state straddle. ownsCompiledSegment() (this lane's own
    // segmentBackend substring check, already used by assertEmittedInLane/assertNotCompiledInLane)
    // replaces a hardcoded per-lane tag mapping.
    private static boolean emittedReceiptForCurrentInvocation(SameDiff sd, Case c,
            boolean before, boolean after) {
        return rowOpDeliveredThisInvocation(sd, c, true);
    }

    /**
     * Whether a compiled backend delivered the row op's value in the call that just returned: a segment that
     * backend executed this invocation (the per-invocation delivery receipt above) holds the row op compiled and
     * executed, or as a resolved-view metadata alias. {@code laneOwnedOnly} restricts it to segments the lane
     * under test owns (the lane's own receipt); without it any backend counts, AUTO's own warm-up choice
     * included. False means native's own kernels computed the value: a DSP warm-up, or a segment native runs
     * slot by slot or replays ({@link #oracleFor}).
     */
    private static boolean rowOpDeliveredThisInvocation(SameDiff sd, Case c, boolean laneOwnedOnly) {
        // effectiveOpNameFor: the audit's own "opName" is whatever op was actually constructed and compiled -- a
        // NATIVE_FUSED row's host op, never its own non-constructible row name (see effectiveOpNameFor's javadoc).
        return deliveredEntry(sd, laneOwnedOnly ? c.lane : null, effectiveOpNameFor(c)) != null;
    }

    /**
     * The audit entry by which a compiled backend delivered {@code opName} in the call that just returned: in a
     * segment that backend executed this invocation, the op compiled and executed, or a resolved-view metadata
     * alias. A non-null {@code lane} restricts it to segments that lane owns; null otherwise.
     */
    private static JsonObject deliveredEntry(SameDiff sd, LaneUnderTest lane, String opName) {
        if (!sd.dsp().isCompiled()) return null;
        for (int segment = 0; segment < sd.dsp().numSegments(); ++segment) {
            JsonObject audit = new JsonParser()
                    .parse(sd.dsp().segmentCompilationAudit(segment)).getAsJsonObject();
            assertTrue(audit.has("invocationGeneration"), "missing delivery receipt: " + audit);
            if (!audit.get("backendExecutedThisInvocation").getAsBoolean()) continue;
            assertEquals(audit.get("invocationGeneration").getAsLong(),
                    audit.get("backendExecutionGeneration").getAsLong(), audit.toString());
            if (lane != null && !lane.ownsCompiledSegment(audit.get("executedByBackend").getAsString())) continue;
            for (JsonElement element : audit.getAsJsonArray("operations")) {
                JsonObject op = element.getAsJsonObject();
                if (!opName.equals(op.get("opName").getAsString())) continue;
                if (op.get("wasCompiled").getAsBoolean()
                        && !op.get("isNativeHandled").getAsBoolean()
                        && op.get("emittedExecutedThisInvocation").getAsBoolean()) return op;
                // ADR-0194 ruling: a resolved view is metadata on every lane, so the lane-owned
                // segment that executed this invocation delivered it.
                if (isResolvedViewMetadataAlias(op)) return op;
            }
        }
        return null;
    }

    /**
     * registerPressureCuts of {@code opName}'s compiled entry in a segment {@code lane} owns and executed in the call
     * that just returned (OpenVINO: the island sweep's cuts on the slot); null when the lane delivered no compiled
     * entry for it (not delivered, or delivered as a metadata alias). Read once after the lane's emission proof.
     */
    static Integer laneRegisterPressureCuts(SameDiff sd, LaneUnderTest lane, String opName) {
        JsonObject entry = deliveredEntry(sd, lane, opName);
        return entry == null || !entry.get("wasCompiled").getAsBoolean() ? null
                : entry.get("registerPressureCuts").getAsInt();
    }


    /**
     * One reference-lane evaluation (ADR-0141 Phase 2) and its verdict. {@code outputs} (every output of
     * the op, in output order) is non-null only on a clean MATCH between RefWholeLane and RefStreamedLane
     * (the native {@code evaluateOpOnReferenceLane} call already enforces that before writing anything); a
     * null {@code outputs} always carries a non-empty {@code verdict} naming why.
     */
    private static final class ReferenceLaneResult {
        final INDArray[] outputs;
        final String verdict;

        ReferenceLaneResult(INDArray[] outputs, String verdict) {
            this.outputs = outputs;
            this.verdict = verdict;
        }

        /**
         * The reference lane has no opinion on this row at all (no central program, an unresolved
         * descriptor hash, or admission declining it on this lane) -- never a disagreement. Every
         * {@code RowProgramKind} with a central program is interpreted.
         */
        boolean unsupported() {
            return verdict.startsWith("NO_PROGRAM") || verdict.startsWith("REFERENCE_DECLINES:")
                    || verdict.startsWith("REJECTED:");
        }
    }

    /** An oracle's value of every output and which side each is, so a failure names the reference lane
     *  as the reference lane and still shows native's helpers-off value of that output ({@link ExpectedSide}). */
    private static final class Oracle {
        private final INDArray[] values;
        private final ExpectedSide[] sides;

        private Oracle(INDArray[] values, ExpectedSide[] sides) {
            this.values = values;
            this.sides = sides;
        }

        /** Every output from one side. */
        static Oracle of(INDArray[] values, ExpectedSide side) {
            ExpectedSide[] sides = new ExpectedSide[values.length];
            Arrays.fill(sides, side);
            return new Oracle(values, sides);
        }

        /** The reference lane's outputs, each shown beside native's helpers-off value of the same output. */
        static Oracle referenceLane(INDArray[] reference, INDArray[] nativeHelpersOff) {
            ExpectedSide[] sides = new ExpectedSide[reference.length];
            for (int k = 0; k < reference.length; k++) {
                sides[k] = ExpectedSide.referenceLaneOracle(
                        nativeHelpersOff != null && k < nativeHelpersOff.length ? nativeHelpersOff[k] : null);
            }
            return new Oracle(reference, sides);
        }

        int outputs() {
            return values.length;
        }

        INDArray values(int output) {
            return values[output];
        }

        ExpectedSide side(int output) {
            return sides[output];
        }
    }

    /**
     * ADR-0141 Phase 2 EMIT/CENTRAL_TYPED_ADMISSION oracle: evaluates the row's real op (via
     * {@link #buildEagerOp}, which resolves {@code effectiveOpNameFor(c)} -- a NATIVE_FUSED row's
     * host op, not its own non-constructible row name) on the backend-free reference lane
     * (libnd4j {@code graph/reference/}) over {@code inputs},
     * through the exact {@code iArgs}/{@code tArgs}/{@code bArgs}/{@code sArgs} this row's generic
     * construction uses ({@link KernelCatalogReference#buildGenericGraph}'s own recipe, minus the identity pad --
     * an oracle states the row's answer for the operands fed, as the native oracle graph does
     * ({@link KernelCatalogReference#buildReferenceGraph}); the pad belongs only to the graph a
     * lane runs, and on a device whose arithmetic flushes subnormals it is not even an identity). This mirrors
     * {@code CustomOpsTests#testOpContextExecution_1}'s own manual {@code OpContext} pattern,
     * substituting the new {@code evaluateOpOnReferenceLane} native call for {@code execCustomOp2}.
     * Never falls back silently: the caller ({@link #oracleFor}) decides what an unsupported or
     * broken verdict means.
     */
    private static final int MAX_REFERENCE_ORACLE_CACHE = 256;

    private static final class ReferenceOracleKey {
        final String opName;
        final long opHash;
        final int iteration;
        final long[] iArgs;
        final double[] tArgs;
        final boolean[] bArgs;
        final String[] strings;
        final DataType[] callDArgs;
        final DataType[] inputTypes;
        final long[][] inputShapes;
        final byte[][] inputBytes;
        final int hash;

        ReferenceOracleKey(String opName, long opHash, int iteration, long[] iArgs, double[] tArgs, boolean[] bArgs,
                           String[] strings, DataType[] callDArgs, DataType[] inputTypes, long[][] inputShapes,
                           byte[][] inputBytes) {
            this.opName = opName;
            this.opHash = opHash;
            this.iteration = iteration;
            this.iArgs = iArgs;
            this.tArgs = tArgs;
            this.bArgs = bArgs;
            this.strings = strings;
            this.callDArgs = callDArgs;
            this.inputTypes = inputTypes;
            this.inputShapes = inputShapes;
            this.inputBytes = inputBytes;
            int h = opName.hashCode();
            h = 31 * h + Long.hashCode(opHash);
            h = 31 * h + iteration;
            h = 31 * h + Arrays.hashCode(iArgs);
            h = 31 * h + Arrays.hashCode(tArgs);
            h = 31 * h + Arrays.hashCode(bArgs);
            h = 31 * h + Arrays.hashCode(strings);
            h = 31 * h + Arrays.hashCode(callDArgs);
            h = 31 * h + Arrays.hashCode(inputTypes);
            h = 31 * h + Arrays.deepHashCode(inputShapes);
            h = 31 * h + Arrays.deepHashCode(inputBytes);
            this.hash = h;
        }

        @Override
        public int hashCode() {
            return hash;
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof ReferenceOracleKey)) return false;
            ReferenceOracleKey other = (ReferenceOracleKey) o;
            return hash == other.hash
                    && opHash == other.opHash
                    && iteration == other.iteration
                    && opName.equals(other.opName)
                    && Arrays.equals(iArgs, other.iArgs)
                    && Arrays.equals(tArgs, other.tArgs)
                    && Arrays.equals(bArgs, other.bArgs)
                    && Arrays.equals(strings, other.strings)
                    && Arrays.equals(callDArgs, other.callDArgs)
                    && Arrays.equals(inputTypes, other.inputTypes)
                    && Arrays.deepEquals(inputShapes, other.inputShapes)
                    && Arrays.deepEquals(inputBytes, other.inputBytes);
        }
    }

    private static final Map<ReferenceOracleKey, ReferenceLaneResult> REFERENCE_ORACLE_CACHE =
            new LinkedHashMap<ReferenceOracleKey, ReferenceLaneResult>(320, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<ReferenceOracleKey, ReferenceLaneResult> eldest) {
                    if (size() <= MAX_REFERENCE_ORACLE_CACHE) return false;
                    ReferenceLaneResult evicted = eldest.getValue();
                    if (evicted != null && evicted.outputs != null) {
                        for (INDArray arr : evicted.outputs) {
                            if (arr != null && !arr.wasClosed()) arr.close();
                        }
                    }
                    return true;
                }
            };

    private static ReferenceOracleKey referenceOracleCacheKey(Case c, DynamicCustomOp op, INDArray[] inputs,
                                                              int iteration) {
        final DataType[] inputTypes = new DataType[inputs.length];
        final long[][] inputShapes = new long[inputs.length][];
        final byte[][] inputBytes = new byte[inputs.length][];
        for (int i = 0; i < inputs.length; i++) {
            INDArray in = inputs[i];
            if (in == null) continue;
            if (!in.isEmpty() && (in.isView() || in.ordering() != 'c')) return null;
            inputTypes[i] = in.dataType();
            inputShapes[i] = in.shape();
            inputBytes[i] = in.isEmpty() ? new byte[0] : in.data().asBytes();
        }
        final String[] strings = c.sample != null && c.sample.strings != null
                ? c.sample.strings.toArray(new String[0]) : null;
        final DataType[] callDArgs = c.callDArgs != null ? c.callDArgs.clone() : null;
        return new ReferenceOracleKey(op.opName(), op.opHash(), iteration, op.iArgs(), op.tArgs(), op.bArgs(),
                strings, callDArgs, inputTypes, inputShapes, inputBytes);
    }

    private static ReferenceLaneResult referenceLaneOracle(Case c, INDArray[] inputs, int iteration) {
        // Same (tArgs, iArgs, bArgs, sArgs) recipe buildGenericGraph/DelegationCatalogParityTest use.
        DynamicCustomOp op = buildEagerOp(c, inputs);

        final boolean cacheEligible = !scatterIndexOverrideDuplicate
                && scatterIndexOverrideDepth < 0
                && !scatterIndexOverrideOutOfRange;
        final ReferenceOracleKey cacheKey = cacheEligible ? referenceOracleCacheKey(c, op, inputs, iteration) : null;
        if (cacheKey != null) {
            synchronized (REFERENCE_ORACLE_CACHE) {
                ReferenceLaneResult cached = REFERENCE_ORACLE_CACHE.get(cacheKey);
                if (cached != null) {
                    return new ReferenceLaneResult(
                            cached.outputs == null ? null : copies(cached.outputs),
                            cached.verdict);
                }
            }
        }

        // OpContext#close() declares `throws Exception` (AutoCloseable's own signature, never
        // narrowed), so a plain try-with-resources here would force this method (and every one of
        // its callers up through oracleFor/runEmitCase) to declare it too; close explicitly in a
        // finally instead, same as NativeOpExecutioner.exec(CustomOp)'s own non-caller-injected path.
        OpContext context = KernelCatalogConstruction.eagerContextWithOutputs(op);
        int rngBinding = DefaultOpExecutioner.RNG_UNBOUND;
        try {
            // A drawing row's reference value is a function of the generator it starts from.
            // Native and the compiled lane each began at seedIteration(iteration); the compiled call
            // has since advanced the framework generator (the plan publishes its stream back at
            // execute() exit, ADR-0126), so restart it and bind it to this context exactly as the
            // executioner binds a real eager call. Native decides whether the op draws for these
            // arguments (bindGraphContextRandomGenerator): a non-drawing op stays RNG_UNBOUND.
            seedIteration(iteration);
            rngBinding = DefaultOpExecutioner.bindRandomGenerator(op, context);
            String verdict = Nd4j.getNativeOps().evaluateOpOnReferenceLane(null, op.opHash(), context.contextPointer());
            final ReferenceLaneResult result;
            if (!verdict.isEmpty()) {
                result = new ReferenceLaneResult(null, verdict);
            } else {
                List<INDArray> outs = context.getOutputArrays();
                result = new ReferenceLaneResult(copies(outs.toArray(new INDArray[0])), "");
            }
            if (cacheKey != null) {
                ReferenceLaneResult stored = new ReferenceLaneResult(
                        result.outputs == null ? null : copies(result.outputs),
                        result.verdict);
                synchronized (REFERENCE_ORACLE_CACHE) {
                    REFERENCE_ORACLE_CACHE.put(cacheKey, stored);
                }
            }
            return result;
        } finally {
            DefaultOpExecutioner.releaseRandomGenerator(context, rngBinding);
            try {
                context.close();
            } catch (Exception e) {
                throw new RuntimeException(c + ": failed to close reference-lane OpContext", e);
            }
        }
    }

    /**
     * EMIT/CENTRAL_TYPED_ADMISSION oracle (ADR-0141 Phase 2). The reference lane is a pure
     * function of {@code iterationInputs} -- unlike native, it has no DSP replay/warmup lifecycle
     * to straddle -- so when it has an opinion on this row, that opinion is the oracle outright,
     * every iteration, regardless of {@code laneExecutedThisCall}. When the reference lane is an
     * honest scope gap for this row ({@link ReferenceLaneResult#unsupported()}: Phase 1 does not
     * yet interpret this row's {@code RowProgramKind}, or admission declined it), this falls back
     * to the pre-existing native (helpers-off) oracle byte-for-byte -- the ORIGINAL oracle this
     * function used before Phase 2, kept exactly for exactly the rows Phase 1 cannot judge yet.
     * This is a documented scope boundary, never a tolerance: any row the reference lane DOES
     * answer for must still match bit-exact, and a reference lane that disagrees with native or
     * throws for its OWN reasons (not "unsupported") is a central-program/reference-lane bug, not
     * a lane-under-test bug -- it fails loudly here instead of silently falling back, so it is
     * triaged instead of masked. The returned side labels the oracle in failure text:
     * oracle(reference) plus native's helpers-off value when the reference lane answered, native
     * otherwise.
     */
    private static Oracle oracleFor(Case c, INDArray[] iterationInputs, int iteration, INDArray[] helpersOffExpected,
                                     boolean laneExecutedThisCall, boolean rowOpDeliveredByBackend) {
        return oracleFor(c, iterationInputs, iteration, () -> helpersOffExpected, laneExecutedThisCall,
                rowOpDeliveredByBackend, false);
    }

    private static Oracle oracleFor(Case c, INDArray[] iterationInputs, int iteration,
                                     Supplier<INDArray[]> helpersOffSupplier, boolean laneExecutedThisCall,
                                     boolean rowOpDeliveredByBackend, boolean deferHelpersOffWhenReferenceAnswers) {
        // A call whose row op no compiled backend delivered ran native's own kernels (a DSP warm-up, or a segment
        // native runs slot by slot or replays), so its value is native's and is held bit-exact to native's
        // helpers-off run of the same graph in the same configuration. That configuration keeps BLAS delegation on
        // (allowHelpers(false) does not turn it off), and a vendor GEMM orders its own K fold, which no reference
        // program reproduces. Whether the central program agrees with native is the KernelSpec gate's reference
        // report, which runs native under BlasHelper::ThreadDelegationOff; this test holds the backend that
        // delivered the value. A descriptor artifact (TPU, Vulkan) has no native kernels: its eager run is its own
        // lane, so holding a call to it would compare the lane with itself, and the reference stays the oracle.
        if (!rowOpDeliveredByBackend && !PjrtCpuOracle.activeArtifactHasNoNativeKernels()) {
            return Oracle.of(helpersOffSupplier.get(), ExpectedSide.NATIVE);
        }
        ReferenceLaneResult reference = referenceLaneOracle(c, iterationInputs, iteration);
        if (reference.outputs != null) {
            return Oracle.referenceLane(reference.outputs,
                    deferHelpersOffWhenReferenceAnswers ? null : helpersOffSupplier.get());
        }
        if (reference.unsupported()) {
            // In the TPU artifact (no libnd4j CPU kernels) the "native" run is the artifact's own eager path, so the
            // side is labelled as what it is: a consistency check, never a native value.
            return Oracle.of(laneExecutedThisCall ? helpersOffSupplier.get()
                    : nativePrimitiveReferenceOutputs(c, iterationInputs, iteration),
                    PjrtCpuOracle.activeArtifactHasNoNativeKernels() ? ExpectedSide.ARTIFACT_EAGER
                            : ExpectedSide.NATIVE);
        }
        // Native's own value of every output and the inputs beside the verdict: a MODE_DIVERGENCE names the
        // element where the two reference lanes part, and these say which of them native agrees with.
        INDArray[] nativeValues = nativePrimitiveReferenceOutputs(c, iterationInputs, iteration);
        StringBuilder evidence = new StringBuilder();
        for (int k = 0; k < nativeValues.length; k++)
            evidence.append(" native(helpers off) output ").append(k).append("=").append(evidenceValues(nativeValues[k]));
        for (int k = 0; k < iterationInputs.length; k++)
            evidence.append(" in").append(k).append("=").append(evidenceValues(iterationInputs[k]));
        throw new AssertionError(c + ": reference lane oracle failed with a non-\"unsupported\" verdict ("
                + reference.verdict + ";" + evidence + ") -- this means the reference lane disagrees with native, the two "
                + "reference lanes (whole/streamed) disagree with each other, or the reference lane itself "
                + "threw; this is a central-program or graph/reference/ bug to triage (declare it via "
                + "KernelSpec::nativeDivergenceReason if native is fundamentally correct and the spec's "
                + "rounding is merely different), never a reason to weaken this assertion.");
    }

    /**
     * An operand's values for a failure's evidence: its elements, or its shape when it holds none (an empty array has no
     * buffer, so its data() is null) or is absent.
     */
    private static String evidenceValues(INDArray array) {
        if (array == null) return "null";
        if (array.isEmpty()) return "empty" + Arrays.toString(array.shape());
        return Arrays.toString(array.dup().data().asDouble());
    }

    // ── EMIT: oracle vs lane-forced, raw-bit (or CONTRACT-bound) parity ────────

    /**
     * Exact text of the one {@code OneDnnGraphBackend.cpp} audit reason this harness treats as
     * "correct production behavior, not a lane bug" rather than a straight {@code
     * assertEmittedInLane} failure (coordinator scope addition): oneDNN's own partition builder may
     * fuse the relu/maximum/minimum lane's ordered Maximum/Minimum idiom as a post-op of this
     * harness's input-0 {@code mul_scalar} producer (always slot 0, immediately preceding the op
     * under test), which would swap which operand supplies the NaN/tie value, so {@code
     * OneDnnGraphBackend} conservatively demotes that slot to a {@code NativeSlotRegion} splice
     * instead of lane-mapping it (ADR-0141: a lane may only admit what it can actually emit).
     * The text is OneDnnGraphBackend's ordered-operand demotion reason, which names the operand
     * index and its producer slot. {@link #hasExactOnednnOrderedSelectDemotion} tolerates any
     * scalar fields (such as {@code "emittedExecutedThisInvocation"}) inserted between {@code
     * isNativeHandled} and {@code reason} within the same {@code operations[]} entry; any other
     * non-compiled reason text must still fail the normal, unweakened assertion.
     */
    private static final String ONEDNN_ORDERED_MAX_MIN_DEMOTION_REASON =
            "supplied op — executed as one NativeSlotRegion (ordered Maximum/Minimum operand 0 is "
                    + "produced by slot 0 ('mul_scalar'), which this range maps onto oneDNN Graph -- a "
                    + "post-op fusion would make it the accumulator and swap which operand supplies the "
                    + "NaN/tie value)";

    /**
     * Regex sibling of {@link #ONEDNN_ORDERED_MAX_MIN_DEMOTION_REASON}: the other shape the SAME
     * central, shared rule ({@code orderedPickBindingRejection}, {@code FusionHazards.cpp}) produces
     * when the ordered pick's at-risk operand is computed INSIDE the op's own slot body rather than
     * by an earlier, separately-mapped producer slot ({@code KernelExprEmitter.h}'s per-statement
     * post-op-fusion check at the "{@code an ordered pick's second operand ... is computed inside the
     * slot}" return, reached through {@code OneDnnGraphKernelExprLane.cpp}'s {@code
     * oneDnnOrderedOperandSupply} and wrapped by {@code OneDnnGraphBackend.cpp}'s {@code "supplied op
     * — executed as one NativeSlotRegion (" + regionReason + ")"}). Observed for {@code
     * hinge_loss/FLOAT}: its {@code relu(E, 0)} idiom (ADR-0141 MIN/MAX cleanup --
     * {@code hinge_loss.cpp} calls {@code RELU}, composed from an ordered Maximum) computes {@code E}
     * inside the slot, so oneDNN's own partition builder may bind it as a fused Maximum's
     * accumulator; {@code FusionHazards.cpp}'s {@code orderedPickBindingRejection} then proves that
     * binding's NaN/tie winner would not match native's and the lane conservatively demotes to a
     * {@code NativeSlotRegion} splice instead (ADR-0141: a lane may only admit what it can actually
     * emit). Only the tensor id, the vendor pick rule name ({@code RETURNS_FIRST_SLOT} /
     * {@code RETURNS_SECOND_SLOT} / {@code PROPAGATES_NAN} / {@code DROPS_NAN} / {@code UNSPECIFIED}),
     * which of NaN/tie fired, and the winning operand index vary call to call; the English around them
     * is the one shared rule's wording for every lane and pick, not a oneDNN-specific or
     * {@code hinge_loss}-specific decline.
     */
    private static final String ONEDNN_ORDERED_PICK_INTERNAL_OPERAND_DEMOTION_REASON_REGEX =
            "supplied op — executed as one NativeSlotRegion \\(an ordered pick's second operand "
                    + "\\(tensor \\d+\\) is computed inside the slot and can become a fused post-op's "
                    + "accumulator: [^()]+ \\((?:NaN|tie) rule (?:RETURNS_FIRST_SLOT|RETURNS_SECOND_SLOT|"
                    + "PROPAGATES_NAN|DROPS_NAN|UNSPECIFIED)\\) does not return the operand native's pick "
                    + "returns for (?:a NaN|\\+0 against -0) \\(operand \\d+\\)\\)";

    /**
     * {@code true} only when {@code opUnderTest}'s own {@code "wasCompiled":false} audit entry, in
     * any segment of {@code handle}'s plan, carries exactly {@link
     * #ONEDNN_ORDERED_MAX_MIN_DEMOTION_REASON} or a match of {@link
     * #ONEDNN_ORDERED_PICK_INTERNAL_OPERAND_DEMOTION_REASON_REGEX} as its {@code reason} -- never a
     * loose "any non-compiled reason" match. The {@code [^}]*} gaps after {@code wasCompiled} and
     * after {@code isNativeHandled} tolerate additional scalar fields (e.g. {@code
     * registerPressureCuts}, {@code emittedExecutedThisInvocation}) inserted into the same {@code
     * operations[]} entry without reordering the {@code opName, wasCompiled, isNativeHandled, reason}
     * fields this match still requires; they cannot cross an entry boundary because {@code }} never
     * appears inside those scalar field values. Callers
     * that get {@code false} (including a clean {@code wasCompiled:true}, or a non-compiled entry
     * with any other reason) must still run the normal {@link LaneUnderTest#assertEmittedInLane}
     * check unmodified; this only decides whether the known, reviewed oneDNN ordered-select demotion
     * warrants the output-padded retry run instead of an immediate failure.
     */
    private static boolean hasExactOnednnOrderedSelectDemotion(DspHandle handle, String opUnderTest) {
        String entryPrefix = "\"opName\":\"" + Pattern.quote(opUnderTest)
                + "\",\"wasCompiled\":false,[^}]*\"isNativeHandled\":true,[^}]*\"reason\":\"";
        Pattern exact = Pattern.compile(entryPrefix + Pattern.quote(ONEDNN_ORDERED_MAX_MIN_DEMOTION_REASON) + "\"");
        Pattern internalOperand = Pattern.compile(
                entryPrefix + ONEDNN_ORDERED_PICK_INTERNAL_OPERAND_DEMOTION_REASON_REGEX + "\"");
        for (int i = 0; i < handle.numSegments(); i++) {
            String audit = handle.segmentCompilationAudit(i);
            if (audit == null) continue;
            if (exact.matcher(audit).find() || internalOperand.matcher(audit).find()) return true;
        }
        return false;
    }

    /**
     * Runs {@link #runEmitCase} with plan-owned frozen-constant folding off. With folding on, a row
     * whose outputs depend on no operand value (rank, shape_of, size, size_at) is sealed
     * FROZEN_CONSTANT after warmup and its segment is never dispatched, so the lane's compiled
     * kernel does not run and the {@link #REQUESTED_EMITTED_INVOCATIONS}-receipt gate sees none.
     * With folding off every segment is dispatched on every call, so the gate observes each admitted
     * row's compiled kernel executing. The option is read when a plan classifies its slots and
     * every case builds a fresh SameDiff, so setting it before {@link #runEmitCase} covers the
     * case's plan; the previous value is restored afterwards.
     */
    private static void runEmitCaseWithoutFrozenConstantFolding(Case c) {
        final boolean previousFrozenConstantFolding = Nd4j.getEnvironment().dspFrozenConstantFolding();
        Nd4j.getEnvironment().setDspFrozenConstantFolding(false);
        try {
            runEmitCase(c);
        } finally {
            Nd4j.getEnvironment().setDspFrozenConstantFolding(previousFrozenConstantFolding);
        }
    }

    private static List<INDArray[]> computeHelpersOffExpected(Case c, List<LaidOut> allInputs) {
        List<INDArray[]> expected = new ArrayList<>();
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            Nd4j.getEnvironment().allowHelpers(false);
            SDVariable[] placeholders = buildPlaceholders(reference, c, allInputs.get(0).built);
            buildReferenceGraph(reference, c, placeholders, allInputs.get(0).built, false);
            for (int it = 0; it < ITERATIONS; it++) {
                seedIteration(it);
                expected.add(copies(outputsOf(reference, feedsFor(placeholders, allInputs.get(it).built))));
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
        return expected;
    }

    private static void runEmitCase(Case c) {
        List<LaidOut> allInputs = caseInputs(c);

        // The helpers-off oracle over the C-dense operands (LaidOut.built): a laid-out case owes the dense answer.
        // On descriptor artifacts (Vulkan, TPU), there are no native CPU kernels: eager execution compiles and runs
        // the artifact's own lane, which oracleFor never uses whenever referenceLaneOracle answers. Defer computing it
        // on descriptor artifacts so reference-covered cases do not pay a redundant 8-iteration eager GPU compile/run.
        final boolean deferHelpersOff = PjrtCpuOracle.activeArtifactHasNoNativeKernels();
        final List<INDArray[]>[] expectedHolder = new List[] {deferHelpersOff ? null : computeHelpersOffExpected(c, allInputs)};
        final Supplier<List<INDArray[]>> expectedAll = () -> {
            if (expectedHolder[0] == null) expectedHolder[0] = computeHelpersOffExpected(c, allInputs);
            return expectedHolder[0];
        };

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.Scope diagScope = null;
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = openDiagnosticsScope(c.lane);

            SDVariable[] placeholders = buildPlaceholders(sd, c, allInputs.get(0).operands);
            buildLaneGraph(sd, c, placeholders, allInputs.get(0).operands);
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // The lane is pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile), so no
            // other backend's admission or emission probe runs on, or decides, this case.
            pin = c.lane.pinBeforeFirstCompile(sd, c.toString());

            int executedCount = 0;
            // Coordinator finding (DSP one-application-per-invocation fix): laneSignal is read both
            // before and after each call and compared by laneExecutedThisCall(boolean, boolean) --
            // never a single AFTER-only read -- because the call that first compiles a (previously
            // uncompiled, or just cache-invalidated) segment flips this signal false-to-true WITHIN
            // that same call via its warmup-commit, without actually running the compiled artifact.
            boolean laneSignal = laneCompiledSignal(sd, c);
            for (int it = 0; it < ITERATIONS; it++) {
                boolean signalBeforeThisCall = laneSignal;
                seedIteration(it);
                LaidOut inputs = allInputs.get(it);
                byte[][] callerInputBytes = callerInputBytes(inputs.storage);
                INDArray[] actual = pinnedOutputs(sd, pin, c, placeholders, inputs.operands);
                assertCallerInputsUnchanged(c, it, callerInputBytes, inputs.storage);
                // Coordinator finding (task #217): run the emitted-in-lane proof (selectForPlan's
                // decline check) BEFORE this call's value comparison, so a row the lane declines
                // fails with its specific reason rather than a misleading bit mismatch against
                // whichever oracle laneExecutedThisCall guessed for a declined plan. It must still
                // follow the first output(): selectForPlan requires the plan that call compiles
                // (DspPlanCompilation.requireCompiled), and its pin only affects later calls. For an
                // AUTO_MODE_TAGGED_AUDIT lane this also invalidates every pinned segment's cache, so
                // laneSignal must be re-read below (after this block), not before it.
                if (it == 0) {
                    List<String> declines = c.lane.selectForPlan(sd.dsp(), c.toString());
                    assertTrue(declines.isEmpty(), c + ": the registry says EMIT but the lane declined: " + declines);
                }
                // Decide the oracle from whether the
                // forced lane's own compiled segment actually executed THIS call -- straddling
                // signals read before and after the call, never a before-call isCompiled() guess or
                // a hardcoded "it == 0" assumption. See laneExecutedThisCall(boolean,boolean) /
                // oracleFor() for the full rationale.
                laneSignal = laneCompiledSignal(sd, c);
                boolean laneExecutedThisCall = emittedReceiptForCurrentInvocation(
                        sd, c, signalBeforeThisCall, laneSignal);
                if (laneExecutedThisCall && it >= SETUP_INVOCATIONS) executedCount++;
                final int iterationIndex = it;
                Oracle oracle = oracleFor(c, inputs.built, it, () -> expectedAll.get().get(iterationIndex),
                        laneExecutedThisCall, rowOpDeliveredThisInvocation(sd, c, false), deferHelpersOff);
                assertCallMatches(c, it, callState(sd, laneExecutedThisCall), inputs.built, oracle, actual);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            String context = c.toString();
            // ADR-0194 phase 4: the case's artifact-cache lookups. A swept alternative is compared with its row's own
            // sample (ExtentIdentityWitness). A collision always fails, and an OPEN verdict fails for a gated family.
            List<String> identityFailures = ExtentIdentityWitness.witness(c.lane.name(), c.row, c.extentSet,
                    c.lane.name() + "/" + c.row + "/" + cellLabel(c.dtype, c.target) + "/" + c.layout, diagnostics,
                    EXTENT_IDENTITY_FAILING);
            assertTrue(identityFailures.isEmpty(), context + ": " + identityFailures);
            // Every row case holds the lane to the backend that actually compiled the op's segment, read after
            // the pinned calls and before the audit proof below: a segment another backend compiled fails here,
            // naming that backend.
            c.lane.assertOpSegmentCompiledByLane(sd.dsp(), effectiveOpNameFor(c), laneRowDtype(c));
            // Coordinator scope addition: oneDNN's own correct partition fusion can demote the
            // relu/hardsigmoid ordered Maximum/Minimum idiom to a native slot splice when this
            // harness's input-0 padding lets oneDNN fuse the lane's Maximum onto that Multiply. The
            // bit-parity loop above already proved the input-padded run matches native exactly, so
            // that proof stands unmodified; only the exact, known demotion reason gets a second,
            // output-padded run instead of an immediate, misleading "lane never compiled" failure --
            // any other reason still fails the normal assertion below, unrelaxed.
            // effectiveOpNameFor: the audit's own "opName" is always the op actually constructed
            // and compiled (see effectiveOpNameFor's javadoc), same as every assertEmittedInLane/
            // assertSuppliedNative/emittedReceiptForCurrentInvocation site in this class.
            if (hasExactOnednnOrderedSelectDemotion(sd.dsp(), effectiveOpNameFor(c))) {
                runEmitCaseOutputPaddedRetry(c, allInputs, expectedAll.get());
            } else {
                // auditReplay: setup feeds were checked too, but cannot pay for any
                // of the FOUR requested emitted calls. Every requested call must execute.
                // effectiveOpNameFor: the trace records the op actually constructed and
                // compiled, which for a NATIVE_FUSED row is its FusedBindingProfile's host op,
                // never the row's own non-constructible name (see effectiveOpNameFor's javadoc).
                // The 6-arg assertEmittedInLane overload (LaneUnderTest, Group M fix) now carries
                // its own partial-proof check, so the caller-side fail() safety net above it is
                // retired -- this call fails on its own when executedCount is short.
                c.lane.assertEmittedInLane(sd.dsp(), effectiveOpNameFor(c), diagnostics, context,
                        executedCount, REQUESTED_EMITTED_INVOCATIONS);
                c.laneRegisterPressureCuts = Collections.singletonList(
                        laneRegisterPressureCuts(sd, c.lane, effectiveOpNameFor(c)));
            }
        } finally {
            if (pin != null) pin.close();
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /**
     * Coordinator scope addition: when the input-padded run above demoted {@code opUnderTest} to a
     * native slot for exactly {@link #ONEDNN_ORDERED_MAX_MIN_DEMOTION_REASON}, the lane's standalone
     * fused form is proved instead by moving the identity pad from input 0 to the op's own output --
     * same two-member graph (row op + identity pad), but the fusible partition now
     * starts at the row op itself rather than at a preceding Multiply, so oneDNN never needs to
     * reorder the Maximum/Minimum operands onto an unrelated accumulator. Requires {@code
     * wasCompiled:true} via the normal, unweakened {@link LaneUnderTest#assertEmittedInLane} --
     * never relaxed -- plus full bit parity against the same helpers-off/helpers-on oracle selection
     * {@link #oracleFor} already uses, every iteration.
     */
    private static void runEmitCaseOutputPaddedRetry(Case c, List<LaidOut> allInputs, List<INDArray[]> expected) {
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.Scope diagScope = null;
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = openDiagnosticsScope(c.lane);

            SDVariable[] placeholders = buildPlaceholders(sd, c, allInputs.get(0).operands);
            buildGenericGraph(sd, c, placeholders, allInputs.get(0).operands, true);
            sd.setGraphExecutionMode(c.lane.mode);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // The lane is pinned before the first, compiling call (LaneUnderTest#pinBeforeFirstCompile), so no
            // other backend's admission or emission probe runs on, or decides, this case.
            pin = c.lane.pinBeforeFirstCompile(sd, c.toString());

            String context = c.toString() + " [output-padded retry: oneDNN ordered-select demotion]";
            int executedCount = 0;
            // Same straddling-signal design as runEmitCase (DSP one-application-per-invocation fix):
            // a call that only warms up/compiles a segment flips laneSignal false-to-true WITHIN
            // that call, so laneExecutedThisCall(boolean,boolean) requires the signal to already be
            // true on entry.
            boolean laneSignal = laneCompiledSignal(sd, c);
            for (int it = 0; it < ITERATIONS; it++) {
                boolean signalBeforeThisCall = laneSignal;
                seedIteration(it);
                LaidOut inputs = allInputs.get(it);
                byte[][] callerInputBytes = callerInputBytes(inputs.storage);
                INDArray[] actual = pinnedOutputs(sd, pin, c, placeholders, inputs.operands);
                assertCallerInputsUnchanged(c, it, callerInputBytes, inputs.storage);
                // Coordinator finding (task #217): same order as runEmitCase -- the decline proof
                // follows the compiling first output() and precedes this call's value comparison.
                if (it == 0) {
                    List<String> declines = c.lane.selectForPlan(sd.dsp(), context);
                    assertTrue(declines.isEmpty(), c + ": the registry says EMIT but the output-padded "
                            + "retry lane declined: " + declines);
                }
                laneSignal = laneCompiledSignal(sd, c);
                boolean laneExecutedThisCall = emittedReceiptForCurrentInvocation(
                        sd, c, signalBeforeThisCall, laneSignal);
                if (laneExecutedThisCall && it >= SETUP_INVOCATIONS) executedCount++;
                Oracle oracle = oracleFor(c, inputs.built, it, expected.get(it), laneExecutedThisCall,
                        rowOpDeliveredThisInvocation(sd, c, false));
                assertCallMatches(c, it, callState(sd, laneExecutedThisCall), inputs.built, oracle, actual);
            }
            String diagnostics = DspDiagnostics.getJsonReport();
            // Same owner check as runEmitCase, after the pinned calls and ahead of this retry's audit proof.
            c.lane.assertOpSegmentCompiledByLane(sd.dsp(), effectiveOpNameFor(c), laneRowDtype(c));
            // auditReplay: require all FOUR measured emitted invocations after setup.
            // effectiveOpNameFor: same reasoning as runEmitCase's own assertEmittedInLane calls
            // above -- the trace records the op actually constructed and compiled.
            // The 6-arg assertEmittedInLane overload (LaneUnderTest, Group M fix) now carries its
            // own partial-proof check; see runEmitCase's matching call for the full rationale.
            c.lane.assertEmittedInLane(sd.dsp(), effectiveOpNameFor(c), diagnostics, context,
                    executedCount, REQUESTED_EMITTED_INVOCATIONS);
        } finally {
            if (pin != null) pin.close();
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    // ── Generic graph construction ──────────────────────────────────────────────

    // buildPlaceholders/feedsFor/buildGenericGraph/identityPadAdmitted/nativeOutputTypes moved to
    // KernelCatalogReference (so NativeDeclarableDtypeSweepTest shares the same recipe); available here
    // via the static import above.

    // iArgValuesFor moved to KernelCatalogConstruction; available here via the static import above.

    // ── Inputs ──────────────────────────────────────────────────────────────────

    // numInputsFor moved to KernelCatalogConstruction; available here via the static import above.

    /**
     * Narrow content-override hook consulted ONLY by {@link #operandFor}'s own scatter_nd /
     * scatter_nd_update / generic-indexMovement branches below -- NOT a general harness extension
     * point. {@code KernelSpecDataMovementCoverageTest} arms this immediately before, and disarms
     * it immediately after, a single already-built conformance-case {@code Runnable.run()} call, so
     * it re-exercises the exact same case-construction/execution machinery with a COLLIDING
     * (duplicate-destination) index tensor and/or a deeper coordinate-tuple depth instead of the
     * unique-ascending-permutation content {@link #operandFor} builds by default. This harness runs
     * cases sequentially within one JVM (see {@link #casesStream()}), so there is no concurrent
     * re-entrancy to guard against; the fields are plain statics, not volatile, on that basis.
     */
    static boolean scatterIndexOverrideDuplicate;
    static int scatterIndexOverrideDepth = -1;
    /** Index rows 2 and 3 name no slice of the output ({@code KernelCatalogConstruction.scatterIndexRow}). */
    static boolean scatterIndexOverrideOutOfRange;

    static void armScatterIndexOverride(boolean duplicate, int depth) {
        armScatterIndexOverride(duplicate, depth, false);
    }

    static void armScatterIndexOverride(boolean duplicate, int depth, boolean outOfRange) {
        scatterIndexOverrideDuplicate = duplicate;
        scatterIndexOverrideDepth = depth;
        scatterIndexOverrideOutOfRange = outOfRange;
    }

    static void disarmScatterIndexOverride() {
        scatterIndexOverrideDuplicate = false;
        scatterIndexOverrideDepth = -1;
        scatterIndexOverrideOutOfRange = false;
    }

    // operandFor (and its literalIntRowFor/shapeFor/operand/longShape/lengthOf/alignmentFor/
    // literalIntTensor/isIntegralDtype/integralBounds helpers below) moved to
    // KernelCatalogConstruction; available here via the static import above.

    // longShape/lengthOf/literalIntRowFor/alignmentFor/literalIntTensor/shapeFor/operand/
    // isIntegralDtype/integralBounds moved to KernelCatalogConstruction; available here via the
    // static import above.

    // ── Comparison ──────────────────────────────────────────────────────────────
    // assertOutputMatches' dispatch, assertContractionBound, assertConvolutionContractionBound
    // (both overloads), assertRawBitExact, finiteMasked, isFloatingDtype and scalarDefault moved to
    // KernelCatalogComparison so DelegationCatalogParityTest shares the exact same policy.

    /**
     * Every output of one call against the oracle's output of the same index, with the call's state in
     * the failure: what compiled the plan and whether the lane executed this very call, so a mismatch on
     * a call that only warmed up or compiled is never read as the lane's own compiled output. Each output
     * is compared at its own index, so {@link KernelCatalogComparison#assertOutputMatches} applies that
     * output's policy (a multi-output row's outputs differ in shape, dtype and bound).
     */
    private static void assertOutputsMatch(Case c, int iteration, String state, INDArray[] inputs,
                                           Oracle oracle, INDArray[] actual) {
        String context = c + " iteration=" + iteration + " " + state;
        assertEquals(oracle.outputs(), actual.length, context + ": output count, oracle vs the lane's graph");
        for (int k = 0; k < actual.length; k++) {
            final String outputContext = context + " output " + k + " (" + outputName(k) + ")";
            final OpenVinoSdpaFusionEdge.Stated sdpa = openVinoSdpaStated(c, k);
            if (sdpa != null && oracle.values(k).dataType().isFPType()) {
                final INDArray adjusted = withSdpaFusionEdges(c, sdpa, outputContext, inputs, oracle.values(k),
                        actual[k]);
                assertWithinOpenVinoSdpaBound(c, sdpa, outputContext, inputs, oracle.values(k), oracle.side(k),
                        adjusted);
            } else {
                KernelCatalogComparison.assertOutputMatches(c, outputContext, inputs, oracle.values(k), oracle.side(k),
                        actual[k], k);
            }
        }
    }

    /**
     * The OpenVINO SDPA fusion contract stated by {@code applyOpenVinoFusionRules} for output {@code outputIndex}
     * (output 0 only), or {@code null} when the lane did not fuse this op into
     * {@code ov::op::v13::ScaledDotProductAttention}.
     */
    private static OpenVinoSdpaFusionEdge.Stated openVinoSdpaStated(Case c, int outputIndex) {
        if (c.lane != LaneUnderTest.OPENVINO || outputIndex != 0) return null;
        final String diagnostics = DspDiagnostics.getJsonReport();
        final String opName = effectiveOpNameFor(c);
        OpenVinoSdpaFusionEdge.Stated stated = OpenVinoSdpaFusionEdge.stated(diagnostics, opName);
        if (stated == null && !opName.equals(c.row)) stated = OpenVinoSdpaFusionEdge.stated(diagnostics, c.row);
        return stated;
    }

    /**
     * {@code actual} with every element the OpenVINO SDPA fusion rule's declared vendor edge accepts replaced by
     * {@code expected}'s, when this case's island build fused the op (the rule's COMPILE event, which states the
     * contract it fused: {@link OpenVinoSdpaFusionEdge}). Its fact (NONFINITE_ROW_MAX on the catalog's
     * COVERAGE_DELEGATION_EDGE line) reads each element's FLOAT32 line maximum, folded from the stated contract
     * over this call's inputs.
     */
    private static INDArray withSdpaFusionEdges(Case c, OpenVinoSdpaFusionEdge.Stated stated, String context,
                                                INDArray[] inputs, INDArray expected, INDArray actual) {
        if (stated.outputLength() != actual.length()) {
            fail(context + ": the SDPA rule stated " + stated + " for an output of " + actual.length() + " element(s)");
        }
        return KernelCatalogComparison.withDeclaredVendorEdges(c.lane.coverageEngineName, c.build.row, context, inputs,
                expected, actual, OpenVinoSdpaFusionEdge.rowMax(stated, inputs, context));
    }

    /**
     * Compares an OpenVINO vendor-fused {@code ov::op::v13::ScaledDotProductAttention} output against {@code expected}
     * within the central attention contraction bound ({@link MatmulContractionBound#attentionBound}): as documented in
     * {@code OpenVinoKernelExprLane.cpp} ({@code applyOpenVinoFusionRules}), the fused op evaluates softmax exp and
     * row reductions in the plugin's own order and is bound-close, never bit-identical. Special values (NaN / Inf)
     * not masked by {@link #withSdpaFusionEdges} are still held exact by {@link MatmulContractionBound#assertWithin}.
     */
    private static void assertWithinOpenVinoSdpaBound(Case c, OpenVinoSdpaFusionEdge.Stated stated, String context,
                                                      INDArray[] inputs, INDArray expected,
                                                      KernelCatalogComparison.ExpectedSide side, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), context + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), context + ": dtype");
        assertEquals(expected.isEmpty(), actual.isEmpty(), context + ": emptiness");
        if (expected.isEmpty()) return;
        final INDArray qHeadMajor = inputs[stated.query].castTo(DataType.DOUBLE).dup('c')
                .reshape('c', stated.batch, stated.seqQ, stated.qHeads, stated.headDim).permute(0, 2, 1, 3).dup('c');
        final INDArray kHeadMajor = inputs[stated.key].castTo(DataType.DOUBLE).dup('c')
                .reshape('c', stated.batch, stated.seqK, stated.kvHeads, stated.headDim).permute(0, 2, 1, 3).dup('c');
        final INDArray vHeadMajor = inputs[stated.value].castTo(DataType.DOUBLE).dup('c')
                .reshape('c', stated.batch, stated.seqK, stated.kvHeads, stated.valueDim).permute(0, 2, 1, 3).dup('c');
        final INDArray bound = MatmulContractionBound.attentionBound(qHeadMajor, kHeadMajor, vHeadMajor, null,
                        stated.scale, MatmulContractionBound.unitRoundoff(expected.dataType()),
                        MatmulContractionBound.vendorExpUlp(LaneUnderTest.OPENVINO, c.build.row, expected.dataType()))
                .permute(0, 2, 1, 3).dup('c').reshape('c', expected.shape());
        MatmulContractionBound.assertWithin(context + " [OpenVINO SDPA bound]", expected, actual, bound, null,
                side.label(), i -> "");
    }

    /**
     * The value check of one row-case call. Every call runs under the lane's pin -- an
     * {@link LaneUnderTest.RanInLaneStrategy#AUTO_MODE_TAGGED_AUDIT} lane is pinned before the first, compiling
     * call ({@link LaneUnderTest#pinBeforeFirstCompile}) -- so every call is the lane's verdict and fails here.
     */
    private static void assertCallMatches(Case c, int iteration, String state, INDArray[] inputs,
                                          Oracle oracle, INDArray[] actual) {
        assertOutputsMatch(c, iteration, state, inputs, oracle, actual);
    }

    /** {@link #assertCallMatches} against native's value, for a SUPPLY row (no reference-lane oracle). */
    private static void assertCallMatches(Case c, int iteration, String state, INDArray[] inputs,
                                          INDArray[] expected, INDArray[] actual) {
        assertCallMatches(c, iteration, state, inputs, Oracle.of(expected, ExpectedSide.NATIVE), actual);
    }

    /**
     * One row-case call under the lane's pin, every graph output requested ({@link KernelCatalogReference#outputsOf},
     * in output order). A failure the pin attributes to a harness op (its pinned rule named in the failure) is that
     * op's red on this lane, not the row's ({@link LaneUnderTest.LanePin#attributed}).
     */
    private static INDArray[] pinnedOutputs(SameDiff sd, LaneUnderTest.LanePin pin, Case c, SDVariable[] placeholders,
                                            INDArray[] inputs) {
        try {
            return outputsOf(sd, feedsFor(placeholders, inputs));
        } catch (RuntimeException failure) {
            throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(effectiveOpNameFor(c)), c.toString());
        }
    }

    /** An EMIT call's state: whether the lane's compiled body executed it, and what compiled each segment. */
    private static String callState(SameDiff sd, boolean laneExecutedThisCall) {
        return "[lane executed this call=" + laneExecutedThisCall + ", " + compiledBy(sd) + "]";
    }

    /** The backend that compiled each segment right now. */
    private static String compiledBy(SameDiff sd) {
        if (!sd.dsp().isCompiled()) return "plan not compiled";
        StringBuilder backends = new StringBuilder("compiled by: ");
        for (int i = 0; i < sd.dsp().numSegments(); i++) {
            if (i > 0) backends.append(", ");
            backends.append("segment ").append(i).append(" '").append(sd.dsp().segmentCompiledBackend(i)).append('\'');
        }
        return backends.toString();
    }

    /** The case's lane, row and dtype, as the prefix of an owner-check failure. */
    private static String laneRowDtype(Case c) {
        return c + " [lane=" + c.lane + ", row=" + c.row + ", dtype=" + c.dtype + "]";
    }

    /** The raw storage bytes of each caller-fed operand's allocation ({@link LaidOut#storage}: the operand
     *  itself when dense, its whole allocation, skipped cells included, when not), taken before the call. */
    private static byte[][] callerInputBytes(INDArray[] inputs) {
        byte[][] bytes = new byte[inputs.length][];
        for (int i = 0; i < inputs.length; i++) {
            bytes[i] = inputs[i] == null || inputs[i].isEmpty() ? null : inputs[i].dup('c').data().asBytes();
        }
        return bytes;
    }

    /**
     * A compiled lane never writes the memory of an operand the caller fed it (OpenVinoGraphBackend
     * runIsland refuses an output aliasing an externally-sourced input for exactly this reason). A
     * write there also corrupts every later read of that operand within the same call, so it is
     * reported as its own failure rather than as the output mismatch it causes.
     */
    private static void assertCallerInputsUnchanged(Case c, int iteration, byte[][] before, INDArray[] inputs) {
        for (int i = 0; i < inputs.length; i++) {
            if (before[i] == null) continue;
            byte[] after = inputs[i].dup('c').data().asBytes();
            if (Arrays.equals(before[i], after)) continue;
            int first = 0;
            while (first < Math.min(before[i].length, after.length) && before[i][first] == after[first]) first++;
            fail(c + " iteration=" + iteration + ": the call wrote caller-owned input " + i
                    + " (first differing storage byte " + first + " of " + before[i].length + ")");
        }
    }

    private static final long DISTILLATION_ROWS = 4, DISTILLATION_CLASSES = 6;
    private static final long[] DISTILLATION_HARD_LABELS = {2, 5, -1, 0};

    /**
     * distillation_kl_loss_grad's hard-label cross-entropy term
     * {@code ceGrad_c = validRow * (1-alpha) * (softmax(student)_c - onehot(label)_c)} at every
     * native floating storage type ({@code DataTypeUtils::isR}). Checked against an
     * analytic gradient computed directly from INDArray primitives in DOUBLE
     * ({@code distillationAnalyticReference}), never through the op itself. Row index 2 carries an
     * out-of-range label (-1) to prove onehot's own out-of-range-zeroes-the-row behavior is what
     * masks that row's cross-entropy term to zero, not just the in-range math.
     */
    @ParameterizedTest(name = "distillationKlLossGradHardLabel_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void distillationKlLossGradHardLabelMatchesAnalytic(DataType dtype) {
        runDistillationKlLossGradCase(dtype, DISTILLATION_HARD_LABELS, 0.3);
    }

    /**
     * distillation_kl_loss_grad's pure-KL path (no hard labels), across every native floating
     * storage type, checked against the same analytic reference the hard-label case uses.
     */
    @ParameterizedTest(name = "distillationKlLossGradNoHardLabel_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void distillationKlLossGradNoHardLabelMatchesAnalytic(DataType dtype) {
        runDistillationKlLossGradCase(dtype, null, 0.5);
    }

    private void runDistillationKlLossGradCase(DataType dtype, long[] hardLabels, double alpha) {
        double temperature = 4.0;
        int length = (int) (DISTILLATION_ROWS * DISTILLATION_CLASSES);
        float[] studentData = new float[length];
        float[] teacherData = new float[length];
        int state = 0x6a09e667;
        for (int i = 0; i < length; i++) {
            state = state * 1664525 + 1013904223;
            studentData[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
            state = state * 1664525 + 1013904223;
            teacherData[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
        }
        INDArray student = Nd4j.createFromArray(studentData).reshape(DISTILLATION_ROWS, DISTILLATION_CLASSES)
                .castTo(dtype);
        INDArray teacher = Nd4j.createFromArray(teacherData).reshape(DISTILLATION_ROWS, DISTILLATION_CLASSES)
                .castTo(dtype);
        INDArray hardLabelsArray = hardLabels == null ? null : Nd4j.createFromArray(hardLabels);
        Map<String, INDArray> analytic = distillationAnalyticReference(student, teacher, hardLabels, temperature,
                alpha);
        INDArray dLdStudent = Nd4j.create(dtype, DISTILLATION_ROWS, DISTILLATION_CLASSES);
        INDArray dLdTeacher = Nd4j.create(dtype, DISTILLATION_ROWS, DISTILLATION_CLASSES);
        try {
            DistillationKLLossBp op = new DistillationKLLossBp();
            op.addInputArgument(student, teacher);
            if (hardLabelsArray != null) op.addInputArgument(hardLabelsArray);
            op.addOutputArgument(dLdStudent, dLdTeacher);
            op.addTArgument(temperature, alpha);
            Nd4j.exec(op);

            double eps = distillationTolerance(dtype);
            INDArray expectedStudent = analytic.get("dLdStudent");
            INDArray expectedTeacher = analytic.get("dLdTeacher");
            assertTrue(expectedStudent.equalsWithEps(dLdStudent.castTo(DataType.DOUBLE), eps),
                    "distillation_kl_loss_grad dLdStudent (" + dtype + ", hardLabels=" + (hardLabels != null)
                            + "): " + dLdStudent + " != analytic " + expectedStudent);
            assertTrue(expectedTeacher.equalsWithEps(dLdTeacher.castTo(DataType.DOUBLE), eps),
                    "distillation_kl_loss_grad dLdTeacher (" + dtype + ", hardLabels=" + (hardLabels != null)
                            + "): " + dLdTeacher + " != analytic " + expectedTeacher);
        } finally {
            for (INDArray value : analytic.values()) value.close();
            student.close();
            teacher.close();
            if (hardLabelsArray != null) hardLabelsArray.close();
            dLdStudent.close();
            dLdTeacher.close();
        }
    }

    /**
     * distillation_kl_loss's forward value, independent of input rank: native always returns a
     * true scalar ({@code distillation_kl_loss.cpp}'s {@code DECLARE_SHAPE_FN} -- always
     * {@code ConstantShapeHelper::scalarShapeInfo}), which is exactly the invariant
     * {@code ReduceContract.cpp}'s {@code ALL_AXES} axes mode now states structurally for this row
     * ({@code KernelSpecOpTable.cpp}'s row previously used {@code LAST_AXIS}, which only agreed
     * with the scalar output by the keepDims-length coincidence the row's own comment documents).
     * Checked against an analytic loss computed directly from INDArray primitives in DOUBLE
     * ({@code distillationAnalyticLoss}), never through the op itself -- the forward-value sibling
     * of {@code distillationAnalyticReference} above, derived by integrating that same gradient.
     */
    @ParameterizedTest(name = "distillationKlLossHardLabel_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void distillationKlLossHardLabelMatchesAnalytic(DataType dtype) {
        runDistillationKlLossForwardCase(dtype, DISTILLATION_HARD_LABELS, 0.3);
    }

    /**
     * distillation_kl_loss's pure-KL forward value (no hard labels), across every native floating
     * storage type, checked against the same analytic loss the hard-label case uses.
     */
    @ParameterizedTest(name = "distillationKlLossNoHardLabel_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void distillationKlLossNoHardLabelMatchesAnalytic(DataType dtype) {
        runDistillationKlLossForwardCase(dtype, null, 0.5);
    }

    private void runDistillationKlLossForwardCase(DataType dtype, long[] hardLabels, double alpha) {
        double temperature = 4.0;
        int length = (int) (DISTILLATION_ROWS * DISTILLATION_CLASSES);
        float[] studentData = new float[length];
        float[] teacherData = new float[length];
        int state = 0x6a09e667;
        for (int i = 0; i < length; i++) {
            state = state * 1664525 + 1013904223;
            studentData[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
            state = state * 1664525 + 1013904223;
            teacherData[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
        }
        INDArray student = Nd4j.createFromArray(studentData).reshape(DISTILLATION_ROWS, DISTILLATION_CLASSES)
                .castTo(dtype);
        INDArray teacher = Nd4j.createFromArray(teacherData).reshape(DISTILLATION_ROWS, DISTILLATION_CLASSES)
                .castTo(dtype);
        INDArray hardLabelsArray = hardLabels == null ? null : Nd4j.createFromArray(hardLabels);
        double expected = distillationAnalyticLoss(student, teacher, hardLabels, temperature, alpha);
        INDArray loss = Nd4j.scalar(dtype, 0.0);
        INDArray expectedArr = Nd4j.scalar(DataType.DOUBLE, expected);
        try {
            DistillationKLLoss op = new DistillationKLLoss();
            op.addInputArgument(student, teacher);
            if (hardLabelsArray != null) op.addInputArgument(hardLabelsArray);
            op.addOutputArgument(loss);
            op.addTArgument(temperature, alpha);
            Nd4j.exec(op);

            double eps = distillationTolerance(dtype);
            assertTrue(expectedArr.equalsWithEps(loss.castTo(DataType.DOUBLE), eps),
                    "distillation_kl_loss (" + dtype + ", hardLabels=" + (hardLabels != null) + "): "
                            + loss + " != analytic " + expected);
        } finally {
            student.close();
            teacher.close();
            if (hardLabelsArray != null) hardLabelsArray.close();
            loss.close();
            expectedArr.close();
        }
    }

    private static double distillationAnalyticLoss(INDArray studentIn, INDArray teacherIn, long[] hardLabels,
                                                     double temperature, double alpha) {
        INDArray student = studentIn.castTo(DataType.DOUBLE);
        INDArray teacher = teacherIn.castTo(DataType.DOUBLE);
        long rows = student.size(0);
        long classes = student.size(1);

        INDArray ps = softmaxRows(student.div(temperature));
        INDArray pt = softmaxRows(teacher.div(temperature));
        INDArray lps = Transforms.log(ps);
        INDArray lpt = Transforms.log(pt);
        double klSum = pt.mul(lpt.sub(lps)).sumNumber().doubleValue();
        double loss = alpha * temperature * temperature * (klSum / (double) rows);

        if (hardLabels != null && alpha < 1.0) {
            INDArray ps1 = softmaxRows(student);
            double ceSum = 0.0;
            for (int r = 0; r < rows; r++) {
                long label = hardLabels[r];
                if (label >= 0 && label < classes) {
                    ceSum += -Math.log(ps1.getDouble(r, label));
                }
            }
            loss += (1.0 - alpha) * (ceSum / (double) rows);
        }
        return loss;
    }

    private static INDArray randomArray(DataType dtype, long... shape) {
        long length = 1;
        for (long dim : shape) length *= dim;
        float[] data = new float[(int) length];
        int state = 0x9e3779b9 ^ Arrays.hashCode(shape);
        for (int i = 0; i < data.length; i++) {
            state = state * 1664525 + 1013904223;
            data[i] = (((state >>> 8) & 0xffff) / 65536.0f - 0.5f) * 2.0f;
        }
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /**
     * dot_product_attention_v2 across every native floating storage type: the op is several ops
     * (QK, softmax, PV), not one vendor op, so no vendor delegates it (ADR-0184) and native runs
     * at every dtype. Checks that native path at each widened dtype against the same op run at
     * FLOAT32 on the same underlying values.
     */
    @ParameterizedTest(name = "dotProductAttentionV2_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void dotProductAttentionV2MatchesFloatReference(DataType dtype) {
        long[] qShape = {1, 2, 4}, kvShape = {1, 3, 4};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kvShape);
        INDArray vF = randomArray(DataType.FLOAT, kvShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray refOut = null, dtypeOut = null;
        try {
            refOut = Nd4j.exec(new DotProductAttentionV2(qF, vF, kF, null, null, 1.0, 0.0, false, false))[0];
            dtypeOut = Nd4j.exec(new DotProductAttentionV2(q, v, k, null, null, 1.0, 0.0, false, false))[0];
            double eps = float32ReferenceTolerance(dtype);
            assertTrue(refOut.castTo(DataType.DOUBLE).equalsWithEps(dtypeOut.castTo(DataType.DOUBLE), eps),
                    "dot_product_attention_v2 (" + dtype + "): " + dtypeOut + " != FLOAT32 reference " + refOut);
        } finally {
            qF.close(); kF.close(); vF.close();
            q.close(); k.close(); v.close();
            if (refOut != null) refOut.close();
            if (dtypeOut != null) dtypeOut.close();
        }
    }

    /**
     * onnx_multi_head_attention across every native floating storage type: like
     * dot_product_attention_v2 it is several ops, not one vendor op, so this checks the same
     * native path for a widened Q/K/V/output dtype against the FLOAT32 reference.
     */
    @ParameterizedTest(name = "onnxMultiHeadAttention_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void onnxMultiHeadAttentionMatchesFloatReference(DataType dtype) {
        long[] qShape = {1, 2, 4}, kvShape = {1, 3, 4};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kvShape);
        INDArray vF = randomArray(DataType.FLOAT, kvShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray refOut = null, dtypeOut = null;
        try {
            refOut = Nd4j.exec(new OnnxMultiHeadAttention(qF, kF, vF, null, null, null, 1, 1.0, false, 1))[0];
            dtypeOut = Nd4j.exec(new OnnxMultiHeadAttention(q, k, v, null, null, null, 1, 1.0, false, 1))[0];
            double eps = float32ReferenceTolerance(dtype);
            assertTrue(refOut.castTo(DataType.DOUBLE).equalsWithEps(dtypeOut.castTo(DataType.DOUBLE), eps),
                    "onnx_multi_head_attention (" + dtype + "): " + dtypeOut + " != FLOAT32 reference " + refOut);
        } finally {
            qF.close(); kF.close(); vF.close();
            q.close(); k.close(); v.close();
            if (refOut != null) refOut.close();
            if (dtypeOut != null) dtypeOut.close();
        }
    }

    /**
     * multi_head_dot_product_attention across every native floating storage type: the op is the
     * projection GEMMs, an attention step and the output projection, not one vendor op, so no
     * vendor delegates it (ADR-0184) and a widened dtype runs end to end through native. Single
     * head (numHeads=1) keeps the projection/weight shapes unambiguous.
     */
    @ParameterizedTest(name = "multiHeadDotProductAttention_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void multiHeadDotProductAttentionMatchesFloatReference(DataType dtype) {
        long[] qShape = {1, 4, 2}, kShape = {1, 4, 3}, vShape = {1, 4, 3};
        long[] wqShape = {1, 3, 4}, wkShape = {1, 3, 4}, wvShape = {1, 2, 4}, woShape = {2, 5};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kShape);
        INDArray vF = randomArray(DataType.FLOAT, vShape);
        INDArray wqF = randomArray(DataType.FLOAT, wqShape);
        INDArray wkF = randomArray(DataType.FLOAT, wkShape);
        INDArray wvF = randomArray(DataType.FLOAT, wvShape);
        INDArray woF = randomArray(DataType.FLOAT, woShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray wq = wqF.castTo(dtype), wk = wkF.castTo(dtype), wv = wvF.castTo(dtype), wo = woF.castTo(dtype);
        INDArray refOut = null, dtypeOut = null;
        try {
            refOut = Nd4j.exec(new MultiHeadDotProductAttention(qF, kF, vF, wqF, wkF, wvF, woF, null, true))[0];
            dtypeOut = Nd4j.exec(new MultiHeadDotProductAttention(q, k, v, wq, wk, wv, wo, null, true))[0];
            double eps = float32ReferenceTolerance(dtype);
            assertTrue(refOut.castTo(DataType.DOUBLE).equalsWithEps(dtypeOut.castTo(DataType.DOUBLE), eps),
                    "multi_head_dot_product_attention (" + dtype + "): " + dtypeOut + " != FLOAT32 reference "
                            + refOut);
        } finally {
            qF.close(); kF.close(); vF.close(); wqF.close(); wkF.close(); wvF.close(); woF.close();
            q.close(); k.close(); v.close(); wq.close(); wk.close(); wv.close(); wo.close();
            if (refOut != null) refOut.close();
            if (dtypeOut != null) dtypeOut.close();
        }
    }

    /**
     * multi_head_dot_product_attention_bp across every native floating storage type: the op is
     * several GEMMs and an attention backward step, not one vendor op, so no vendor delegates it
     * (ADR-0184) and a widened dtype runs native end to end -- checked against the FLOAT32
     * reference for all 7 gradients (dLdq, dLdk, dLdv, dLdWq, dLdWk, dLdWv, dLdWo). Reuses
     * multiHeadDotProductAttentionMatchesFloatReference's exact shapes plus an eps shaped like
     * that forward's own output.
     */
    @ParameterizedTest(name = "multiHeadDotProductAttentionBp_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void multiHeadDotProductAttentionBpMatchesFloatReference(DataType dtype) {
        long[] qShape = {1, 4, 2}, kShape = {1, 4, 3}, vShape = {1, 4, 3};
        long[] wqShape = {1, 3, 4}, wkShape = {1, 3, 4}, wvShape = {1, 2, 4}, woShape = {2, 5};
        long[] epsShape = {1, 5, 2};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kShape);
        INDArray vF = randomArray(DataType.FLOAT, vShape);
        INDArray wqF = randomArray(DataType.FLOAT, wqShape);
        INDArray wkF = randomArray(DataType.FLOAT, wkShape);
        INDArray wvF = randomArray(DataType.FLOAT, wvShape);
        INDArray woF = randomArray(DataType.FLOAT, woShape);
        INDArray epsF = randomArray(DataType.FLOAT, epsShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray wq = wqF.castTo(dtype), wk = wkF.castTo(dtype), wv = wvF.castTo(dtype), wo = woF.castTo(dtype);
        INDArray eps = epsF.castTo(dtype);
        INDArray[] refGrads = null, dtypeGrads = null;
        try {
            MultiHeadDotProductAttentionBp refOp = new MultiHeadDotProductAttentionBp();
            refOp.addInputArgument(qF, kF, vF, wqF, wkF, wvF, woF, epsF);
            refOp.addIArgument(1);
            refGrads = Nd4j.exec(refOp);

            MultiHeadDotProductAttentionBp dtypeOp = new MultiHeadDotProductAttentionBp();
            dtypeOp.addInputArgument(q, k, v, wq, wk, wv, wo, eps);
            dtypeOp.addIArgument(1);
            dtypeGrads = Nd4j.exec(dtypeOp);

            double epsTol = float32ReferenceTolerance(dtype);
            String[] names = {"dLdq", "dLdk", "dLdv", "dLdWq", "dLdWk", "dLdWv", "dLdWo"};
            for (int i = 0; i < names.length; i++) {
                assertTrue(refGrads[i].castTo(DataType.DOUBLE).equalsWithEps(dtypeGrads[i].castTo(DataType.DOUBLE),
                        epsTol),
                        "multi_head_dot_product_attention_bp " + names[i] + " (" + dtype + "): " + dtypeGrads[i]
                                + " != FLOAT32 reference " + refGrads[i]);
            }
        } finally {
            qF.close(); kF.close(); vF.close(); wqF.close(); wkF.close(); wvF.close(); woF.close(); epsF.close();
            q.close(); k.close(); v.close(); wq.close(); wk.close(); wv.close(); wo.close(); eps.close();
            if (refGrads != null) for (INDArray g : refGrads) g.close();
            if (dtypeGrads != null) for (INDArray g : dtypeGrads) g.close();
        }
    }

    /**
     * dot_product_attention (generic/nn/dot_product_attention.cpp) with Tq != Tk (cross attention:
     * query timesteps independent of key/value timesteps, native's own "Queries and Keys must have
     * the same feature size" / "Keys and Values must have the same timestep length" checks never
     * compare Q's own timestep count to K/V's) and Values' own feature size different from
     * Keys/Queries' (dV != dK). This is the exact [batch, features, timesteps] channel-first shape
     * family AttentionContract.cpp's takeHeads() decodes for this op's KernelSpec row
     * (AttentionArgSpec::channelFirst) -- a rank-3 Q=[2,3,4]/K=[2,3,6]/V=[2,5,6] sample analogous to
     * the row's own registered one, run across every native floating storage type against the
     * FLOAT32 reference.
     */
    @ParameterizedTest(name = "dotProductAttentionCrossAttention_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void dotProductAttentionCrossAttentionMatchesFloatReference(DataType dtype) {
        long[] qShape = {2, 3, 4}, kShape = {2, 3, 6}, vShape = {2, 5, 6};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kShape);
        INDArray vF = randomArray(DataType.FLOAT, vShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray refOut = null, dtypeOut = null;
        try {
            refOut = Nd4j.exec(new DotProductAttention(qF, kF, vF, null, true, false))[0];
            dtypeOut = Nd4j.exec(new DotProductAttention(q, k, v, null, true, false))[0];
            double eps = float32ReferenceTolerance(dtype);
            assertTrue(refOut.castTo(DataType.DOUBLE).equalsWithEps(dtypeOut.castTo(DataType.DOUBLE), eps),
                    "dot_product_attention cross-attention (" + dtype + "): " + dtypeOut
                            + " != FLOAT32 reference " + refOut);
        } finally {
            qF.close(); kF.close(); vF.close();
            q.close(); k.close(); v.close();
            if (refOut != null) refOut.close();
            if (dtypeOut != null) dtypeOut.close();
        }
    }

    /**
     * multi_head_dot_product_attention with Tq != Tk and Wv's own head size different from Wk's/
     * Wq's (dV != dK) -- exercises the attention step over the projected rank-4
     * [batch, heads, headSize, seq] (channel-first) tensors, the same AttentionContract.cpp
     * takeHeads() decode as the plain op above. Distinct
     * shapes from multiHeadDotProductAttentionMatchesFloatReference so the asymmetry here cannot
     * be mistaken for incidental: Tq=3/Tk=7, headSize(Q/K)=3, headSize(V)=5.
     */
    @ParameterizedTest(name = "multiHeadDotProductAttentionCrossAttention_{0}")
    @EnumSource(value = DataType.class, names = {"HALF", "BFLOAT16", "FLOAT", "DOUBLE"})
    void multiHeadDotProductAttentionCrossAttentionMatchesFloatReference(DataType dtype) {
        long[] qShape = {1, 4, 3}, kShape = {1, 4, 7}, vShape = {1, 4, 7};
        long[] wqShape = {2, 3, 4}, wkShape = {2, 3, 4}, wvShape = {2, 5, 4}, woShape = {10, 6};
        INDArray qF = randomArray(DataType.FLOAT, qShape);
        INDArray kF = randomArray(DataType.FLOAT, kShape);
        INDArray vF = randomArray(DataType.FLOAT, vShape);
        INDArray wqF = randomArray(DataType.FLOAT, wqShape);
        INDArray wkF = randomArray(DataType.FLOAT, wkShape);
        INDArray wvF = randomArray(DataType.FLOAT, wvShape);
        INDArray woF = randomArray(DataType.FLOAT, woShape);
        INDArray q = qF.castTo(dtype), k = kF.castTo(dtype), v = vF.castTo(dtype);
        INDArray wq = wqF.castTo(dtype), wk = wkF.castTo(dtype), wv = wvF.castTo(dtype), wo = woF.castTo(dtype);
        INDArray refOut = null, dtypeOut = null;
        try {
            refOut = Nd4j.exec(new MultiHeadDotProductAttention(qF, kF, vF, wqF, wkF, wvF, woF, null, true))[0];
            dtypeOut = Nd4j.exec(new MultiHeadDotProductAttention(q, k, v, wq, wk, wv, wo, null, true))[0];
            double eps = float32ReferenceTolerance(dtype);
            assertTrue(refOut.castTo(DataType.DOUBLE).equalsWithEps(dtypeOut.castTo(DataType.DOUBLE), eps),
                    "multi_head_dot_product_attention cross-attention (" + dtype + "): " + dtypeOut
                            + " != FLOAT32 reference " + refOut);
        } finally {
            qF.close(); kF.close(); vF.close(); wqF.close(); wkF.close(); wvF.close(); woF.close();
            q.close(); k.close(); v.close(); wq.close(); wk.close(); wv.close(); wo.close();
            if (refOut != null) refOut.close();
            if (dtypeOut != null) dtypeOut.close();
        }
    }

    private static double distillationTolerance(DataType dtype) {
        switch (dtype) {
            case DOUBLE:
                return 1e-9;
            case FLOAT:
                return 1e-4;
            case HALF:
                return 5e-3;
            case BFLOAT16:
                return 5e-2;
            default:
                throw new IllegalArgumentException("unexpected dtype " + dtype);
        }
    }

    /**
     * Absolute tolerance for an op run at {@code dtype} against the same op run at FLOAT32 on the same
     * underlying values (the {@code ...MatchesFloatReference} tests). Not {@link #distillationTolerance}: that
     * one is for a reference computed at the dtype's own precision (a DOUBLE analytic value), and the FLOAT32
     * reference is the LESS precise side of a DOUBLE comparison. {@code INDArray#equalsWithEps} is an absolute
     * {@code |a - b| < eps} test, and FLOAT32 values with {@code 2^-5 <= |v| < 2^-4} (the 0.0385 and -0.0490 of
     * multi_head_dot_product_attention_bp's dLdq) lie 2^-28 = 3.7e-9 apart, so a correct DOUBLE result misses a
     * 1e-9 tolerance about half the time on such an element through the reference's output rounding alone,
     * before the ~16 dependent FLOAT32 roundings of the backward chain (2^-24 = 6e-8 each, on O(1)
     * intermediates: a first-order bound of about 4e-6) are counted. DOUBLE therefore gets 1e-5; the narrower
     * dtypes keep their own tolerance, which already exceeds the FLOAT32 reference's error.
     */
    private static double float32ReferenceTolerance(DataType dtype) {
        return dtype == DataType.DOUBLE ? 1e-5 : distillationTolerance(dtype);
    }

    /**
     * distillation_kl_loss_grad's analytic gradient (DistillationKlTemplates.h's own derivation),
     * computed directly from INDArray primitives in DOUBLE, never through the op itself:
     *   ps = softmax(student/T), pt = softmax(teacher/T), lps = log(ps), lpt = log(pt)
     *   kl_r = sum_c pt*(lpt-lps)                                       (per row)
     *   dT   = alpha*T*pt*((lpt-lps)-kl_r) / rows
     * and, when hardLabels is non-null, per row r with label l = hardLabels[r]:
     *   validRow = (0 &lt;= l &lt; classes) ? 1 : 0
     *   onehot   = validRow ? one-hot(l) : all-zero row
     *   ps1      = softmax(student)                                    (T = 1)
     *   ceGrad   = validRow * (1-alpha) * (ps1 - onehot)
     *   dS       = (alpha*T*(ps-pt) + ceGrad) / rows
     * (dS reduces to alpha*T*(ps-pt)/rows when hardLabels is null or alpha &gt;= 1).
     */
    private static Map<String, INDArray> distillationAnalyticReference(INDArray studentIn, INDArray teacherIn,
                                                                         long[] hardLabels, double temperature,
                                                                         double alpha) {
        INDArray student = studentIn.castTo(DataType.DOUBLE);
        INDArray teacher = teacherIn.castTo(DataType.DOUBLE);
        long rows = student.size(0);
        long classes = student.size(1);

        INDArray ps = softmaxRows(student.div(temperature));
        INDArray pt = softmaxRows(teacher.div(temperature));
        INDArray lps = Transforms.log(ps);
        INDArray lpt = Transforms.log(pt);
        INDArray diff = lpt.sub(lps);
        INDArray klRow = pt.mul(diff).sum(1).reshape(rows, 1);

        INDArray dS = ps.sub(pt).mul(alpha * temperature);
        if (hardLabels != null && alpha < 1.0) {
            INDArray ps1 = softmaxRows(student);
            INDArray onehot = Nd4j.zeros(DataType.DOUBLE, rows, classes);
            INDArray validMaskFull = Nd4j.zeros(DataType.DOUBLE, rows, classes);
            for (int r = 0; r < rows; r++) {
                long label = hardLabels[r];
                if (label >= 0 && label < classes) {
                    onehot.putScalar(new long[] {r, label}, 1.0);
                    for (int c = 0; c < classes; c++) validMaskFull.putScalar(new long[] {r, c}, 1.0);
                }
            }
            INDArray ceGrad = ps1.sub(onehot).mul(validMaskFull).mul(1.0 - alpha);
            dS = dS.add(ceGrad);
        }
        dS = dS.div((double) rows);

        INDArray dT = pt.mul(diff.subColumnVector(klRow)).mul(alpha * temperature / (double) rows);

        Map<String, INDArray> reference = new LinkedHashMap<>();
        reference.put("dLdStudent", dS);
        reference.put("dLdTeacher", dT);
        return reference;
    }

    private static INDArray softmaxRows(INDArray logits) {
        INDArray exp = Transforms.exp(logits);
        INDArray sum = exp.sum(1).reshape(logits.size(0), 1);
        return exp.divColumnVector(sum);
    }
}
