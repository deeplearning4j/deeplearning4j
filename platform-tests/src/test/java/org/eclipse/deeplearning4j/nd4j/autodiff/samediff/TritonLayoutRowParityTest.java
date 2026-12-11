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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.custom.LinearCopy;
import org.nd4j.linalg.api.ops.custom.Roll;
import org.nd4j.linalg.api.ops.custom.WinPart;
import org.nd4j.linalg.api.ops.custom.WinUnpart;
import org.nd4j.linalg.api.ops.impl.shape.StridedSlice;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPE;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RoPEBp;
import org.nd4j.linalg.api.ops.impl.transforms.Pad;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Fill;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Raw-bit Triton parity gate for the six {@code LayoutExpansion} rows that, before this test,
 * had no reachable Triton emitter: {@code PAD}, {@code REVERSE}, {@code ROLL},
 * {@code WINDOW} ({@code win_part}/{@code win_unpart}), fill-{@code BROADCAST}, and the real
 * (non-no-op) {@code BUFFER_BYTES} storage-action rows ({@code linear_copy}/{@code bitcast}).
 *
 * <p>Modeled directly on {@link TritonUnstackRepeatRawBitParityTest}'s harness (oracle =
 * {@code InferenceSession.setDynamicShapePlanEnabled(false)} + {@code Environment.allowHelpers(false)},
 * actual = {@code tritonAlwaysCompile} (no shared-module reuse, TritonGraphBackend_binary.cpp:366/409)
 * + {@code GraphExecutionMode.TRITON}). Every row under test is planned by the central dispatcher
 * from its own KernelSpec row ({@code KernelSpecOpTable.cpp}'s registrations), with the layout
 * index program from {@code kernelspec/LayoutIndexTemplates.h}; the Triton lane only supplies the
 * primitives. No section type or include list selects them: {@code tritonCompileAll} and
 * {@code tritonIncludeTypes} only feed the module cache key (TritonGraphBackend_compile.cu:430-432),
 * so this class does not set them.
 *
 * <p>Comparison is bit-exact, not value-level: FLOAT/HALF/BFLOAT16 compare via
 * {@code Float.floatToRawIntBits} on the lossless upcast to {@code float} (HALF/BFLOAT16 -&gt;
 * FLOAT32 is a precision-preserving widen for every representable value, so the upcast bit
 * pattern is a faithful proxy for the original bit pattern), DOUBLE compares via
 * {@code Double.doubleToRawLongBits}, and every other dtype compares via exact
 * {@code getLong(i)} equality. This is required because pure data-movement ops must preserve
 * the exact bit pattern of every element they move/copy/reinterpret, including payload-bearing
 * NaNs and signed zero, which a value-level {@code equals} would not distinguish.
 *
 * <p>Per-op native dtype restrictions (from each op's own {@code DECLARE_TYPES}, not a test
 * choice): {@code pad}/{@code reverse}/{@code roll}/{@code linear_copy}/{@code bitcast} allow
 * {@code ANY} (all 10 dtypes under test); {@code win_part}/{@code win_unpart} allow only
 * {@code ALL_FLOATS} (HALF/BFLOAT16/FLOAT/DOUBLE); {@code fill}'s output excludes {@code BOOL}
 * (9 of 10 dtypes). {@code fill} has no layout axis to vary -- its only operands are a shape
 * vector and a scalar value, both always dense -- so {@link #testFillBroadcast} does not loop
 * {@link LayoutVariant}.
 */
@Slf4j
@Tag("dsp")
@DisplayName("Triton layout-row raw-bit parity against native CUDA (helpers off): pad/reverse/roll/window/fill-broadcast/buffer-bytes")
public class TritonLayoutRowParityTest {

    private static final int TRITON_STEPS = 8;
    private static final List<DataType> ALL_DTYPES = Arrays.asList(
            DataType.BOOL, DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.INT,
            DataType.LONG, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE);

    private static final List<DataType> ALL_FLOAT_DTYPES = Arrays.asList(
            DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE);

    @BeforeEach
    public void setUp() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
    }

    // ───────────────────────── pad ─────────────────────────

    static final class PadCase {
        final DataType dtype;
        final Pad.Mode mode;

        PadCase(DataType dtype, Pad.Mode mode) {
            this.dtype = dtype;
            this.mode = mode;
        }

        @Override
        public String toString() {
            return "pad[" + dtype + " mode=" + mode + "]";
        }
    }

    static Stream<PadCase> padCases() {
        List<PadCase> cases = new ArrayList<>();
        for (DataType dtype : ALL_DTYPES) {
            for (Pad.Mode mode : Pad.Mode.values()) {
                cases.add(new PadCase(dtype, mode));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("padCases")
    @DisplayName("pad: raw-bit exact for CONSTANT/REFLECT/SYMMETRIC, every dtype, every layout")
    void testPad(PadCase c) {
        assumeTriton();
        long[] shape = {4, 3};
        // REFLECT requires pad <= dimSize-1 (3,2); SYMMETRIC requires pad <= dimSize (4,3);
        // CONSTANT has no such bound. pad=1 on both axes is valid for every mode at this shape.
        try (INDArray canonical = deterministicInput(c.dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " layout=" + layout, new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, shape);
                        SDVariable padding = sd.constant(Nd4j.createFromArray(new int[][]{{1, 1}, {1, 1}}));
                        SDVariable out = new Pad(sd, in, padding, c.mode, 0.0).outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), "pad");
                }
            }
        }
    }

    // ───────────────────────── reverse ─────────────────────────

    static Stream<DataType> allDtypes() {
        return ALL_DTYPES.stream();
    }

    @ParameterizedTest(name = "reverse_{0}")
    @MethodSource("allDtypes")
    @DisplayName("reverse: raw-bit exact across every dtype, every layout")
    void testReverse(DataType dtype) {
        assumeTriton();
        long[] shape = {4, 3};
        try (INDArray canonical = deterministicInput(dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative("reverse[" + dtype + " layout=" + layout + "]",
                            new String[]{"out"}, () -> {
                                SameDiff sd = SameDiff.create();
                                SDVariable in = sd.placeHolder("input", dtype, shape);
                                sd.reverse("out", in, 0L, 1L);
                                return sd;
                            }, () -> singlePlaceholder("input", input), "reverse");
                }
            }
        }
    }

    // ───────────────────────── roll ─────────────────────────

    static final class RollCase {
        final DataType dtype;
        final boolean linear; // true: rollFunctorLinear (1 iArg, shift only)
                               // false: rollFunctorFull (2+ iArgs, shift + axis)

        RollCase(DataType dtype, boolean linear) {
            this.dtype = dtype;
            this.linear = linear;
        }

        @Override
        public String toString() {
            return "roll[" + dtype + " submode=" + (linear ? "linear" : "full") + "]";
        }
    }

    static Stream<RollCase> rollCases() {
        List<RollCase> cases = new ArrayList<>();
        for (DataType dtype : ALL_DTYPES) {
            cases.add(new RollCase(dtype, true));
            cases.add(new RollCase(dtype, false));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("rollCases")
    @DisplayName("roll: raw-bit exact for rollFunctorLinear and rollFunctorFull submodes, every dtype, every layout")
    void testRoll(RollCase c) {
        assumeTriton();
        long[] shape = {4, 3};
        try (INDArray canonical = deterministicInput(c.dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " layout=" + layout, new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, shape);
                        // Roll(SameDiff, SDVariable, int) wires exactly 1 SDVariable input + 1 iArg
                        // (shift) via its own constructor, so shift alone reproduces
                        // rollFunctorLinear; rollFunctorFull additionally needs the axis iArg
                        // appended below. Roll overrides calculateOutputDataTypes to pass through
                        // input[0]'s dtype; the DynamicCustomOp base provides no output-dtype
                        // propagation, so this override is what keeps the Triton row on the
                        // input dtype.
                        Roll op = new Roll(sd, in, c.linear ? 2 : 1); // shift
                        if (!c.linear) {
                            op.addIArgument(0); // rollFunctorFull: axis=0
                        }
                        SDVariable out = op.outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), "roll");
                }
            }
        }
    }

    // ───────────────────────── matrix_band_part (BAND_MASK, static iArg bounds) ─────────────────────────

    static final class BandCase {
        final DataType dtype;
        final long lower, upper;

        BandCase(DataType dtype, long lower, long upper) {
            this.dtype = dtype;
            this.lower = lower;
            this.upper = upper;
        }

        @Override
        public String toString() {
            return "band[" + dtype + " lower=" + lower + " upper=" + upper + "]";
        }
    }

    static Stream<BandCase> bandCases() {
        List<BandCase> cases = new ArrayList<>();
        for (DataType dtype : ALL_DTYPES) {
            for (long[] bounds : new long[][]{{1, 2}, {0, 0}, {-1, 1}, {2, -1}, {-1, -1}}) {
                cases.add(new BandCase(dtype, bounds[0], bounds[1]));
            }
        }
        return cases.stream();
    }

    /**
     * matrix_band_part's static iArg form (ADR-0145): the central dispatcher admits it, while
     * the tensor-bound form (3 inputs) stays declined -- see {@code hasSingleSourceLayoutProgram}'s
     * {@code BAND_MASK} branch in {@code LayoutContract.cpp} and ADR-0145's capture-safety analysis of
     * why a runtime-valued bound cannot be read on this lane without a sync host readback that would
     * poison CUDA graph capture/replay. Both bounds here are already-validated iArgs baked into the
     * plan at compile time, the same "static control" shape ROLL's own shift/axis iArgs use above, and
     * the equation itself lives only in {@code kernelspec::bandLayoutKeep} (LayoutIndexTemplates.h:214,
     * applied by its BAND_MASK case at :477-488) -- the Triton lane supplies index primitives only,
     * never a re-derived band comparison.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("bandCases")
    @DisplayName("matrix_band_part (static iArg bounds): raw-bit exact across every dtype, every layout")
    void testMatrixBandPartStaticBounds(BandCase c) {
        assumeTriton();
        long[] shape = {4, 6};
        try (INDArray canonical = deterministicInput(c.dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " layout=" + layout, new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, shape);
                        DynamicCustomOp op = new DynamicCustomOp("matrix_band_part", sd, new SDVariable[]{in}) {
                            @Override
                            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                                return Collections.singletonList(c.dtype);
                            }
                        };
                        op.addIArgument(c.lower, c.upper);
                        SDVariable out = op.outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), "matrix_band_part");
                }
            }
        }
    }

    // ────────────── matrix_band_part (BAND_MASK, tensor-bound form, ADR-0145) ──────────────

    static final class TensorBoundCase {
        final DataType dtype;
        final DataType boundDtype;

        TensorBoundCase(DataType dtype, DataType boundDtype) {
            this.dtype = dtype;
            this.boundDtype = boundDtype;
        }

        @Override
        public String toString() {
            return "tensorBound[" + dtype + " bound=" + boundDtype + "]";
        }
    }

    static Stream<TensorBoundCase> tensorBoundCases() {
        List<TensorBoundCase> cases = new ArrayList<>();
        for (DataType dtype : new DataType[]{DataType.FLOAT, DataType.INT}) {
            for (DataType boundDtype : new DataType[]{DataType.INT, DataType.LONG}) {
                cases.add(new TensorBoundCase(dtype, boundDtype));
            }
        }
        return cases.stream();
    }

    private static DynamicCustomOp bandPartTensorBoundOp(SameDiff sd, DataType outType, SDVariable in,
            SDVariable lower, SDVariable upper) {
        return new DynamicCustomOp("matrix_band_part", sd, new SDVariable[]{in, lower, upper}) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return Collections.singletonList(outType);
            }
        };
    }

    /**
     * matrix_band_part's tensor-bound form (3 inputs) with a frozen-constant-sourced bound
     * (ADR-0145 case i): {@code slot.wiring.inputSourceTypes} for both bound operands resolves
     * to {@code SOURCE_CONSTANT}, so the central in-plan-operand decline
     * ({@code kernelspec::inPlanCheckOperandRejection}, RowDispatchDescribe.cpp:122-135) never
     * triggers and the row is admitted. The bound is validated host-side by the central runtime
     * guard ({@code kernelspec::checkSlotRuntimeGuardsOnHost}'s band branch,
     * IndexMovement.cpp:312-316), never by the lane. Covers both
     * integer widths matrix_band_part accepts for the bound tensor (INT, LONG).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("tensorBoundCases")
    @DisplayName("matrix_band_part (tensor-bound form, frozen constant): raw-bit exact, admitted into Triton")
    void testMatrixBandPartConstantBoundInRangeAdmittedIntoTriton(TensorBoundCase c) {
        assumeTriton();
        long[] shape = {4, 6};
        long lower = 1, upper = 2; // in-range: lower < ROWS(4), upper < COLS(6)
        try (INDArray canonical = deterministicInput(c.dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " constant-bound in-range layout=" + layout,
                            new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, shape);
                        SDVariable lowerC = sd.constant("lower", Nd4j.scalar(c.boundDtype, lower));
                        SDVariable upperC = sd.constant("upper", Nd4j.scalar(c.boundDtype, upper));
                        SDVariable out = bandPartTensorBoundOp(sd, c.dtype, in, lowerC, upperC).outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), "matrix_band_part");
                }
            }
        }
    }

    /**
     * Out-of-range frozen-constant bound (ADR-0145 case i): {@code compileSegment}'s one-time
     * host-side check ({@code kernelspec::checkLayoutRuntimeGuardsOnHost}) must raise
     * matrix_band_part.cpp's own {@code REQUIRE_TRUE} message text and must never admit the row
     * into a replayable segment -- the plan must fail at build/first-execute, not compute a
     * result with an invalid bound baked in for the plan's entire life.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, frozen constant): out-of-range bound throws native's exact message")
    void testMatrixBandPartConstantBoundOutOfRangeThrows() {
        assumeTriton();
        long[] shape = {4, 6}; // ROWS=4, COLS=6
        Environment env = Nd4j.getEnvironment();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        try {
            env.setTritonAlwaysCompile(true);
            try (SameDiff sd = SameDiff.create();
                 INDArray input = deterministicInput(DataType.FLOAT, shape)) {
                SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
                SDVariable lowerC = sd.constant("lower", Nd4j.scalar(DataType.INT, 5L)); // ROWS + 1: out of range
                SDVariable upperC = sd.constant("upper", Nd4j.scalar(DataType.INT, 1L));
                SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lowerC, upperC).outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                sd.setGraphExecutionMode(GraphExecutionMode.TRITON);

                RuntimeException thrown = assertThrows(RuntimeException.class,
                        () -> sd.output(singlePlaceholder("input", input), "out"),
                        "an out-of-range frozen-constant bound must throw, not compute");
                assertTrue(causeChainText(thrown).contains("lower diagonal count"),
                        "expected native's lower-bound message, got: " + causeChainText(thrown));
            }
        } finally {
            env.setTritonAlwaysCompile(alwaysCompileBefore);
        }
    }

    /**
     * Placeholder-sourced bound (ADR-0145 case ii): {@code slot.wiring.inputSourceTypes}
     * resolves to {@code SOURCE_PLACEHOLDER}, so the row is admitted the same way a
     * frozen-constant bound is, but {@code TritonGraphBackend_kernel.cu}'s
     * {@code refreshArgTablesForReplay} re-validates the bound on every arg-table refresh
     * instead of once -- a placeholder's value can legitimately change between calls the same
     * way its pointer identity does. The first call (in-range) must compute bit-exact against
     * an independent native reference; the second call, on the very same compiled plan, with
     * only the bound changed to out-of-range, must fail that refresh closed with native's exact
     * message and must not compute a (wrong) result by reusing the first call's validated bound.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, placeholder): in-range then out-of-range across two calls on the same plan")
    void testMatrixBandPartPlaceholderBoundChangesBetweenCalls() {
        assumeTriton();
        long[] shape = {4, 6}; // ROWS=4, COLS=6
        Environment env = Nd4j.getEnvironment();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        try {
            env.setTritonAlwaysCompile(true);

            Supplier<SameDiff> factory = () -> {
                SameDiff sd = SameDiff.create();
                SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
                SDVariable lowerPh = sd.placeHolder("lower", DataType.INT);
                SDVariable upperPh = sd.placeHolder("upper", DataType.INT);
                SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lowerPh, upperPh).outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                return sd;
            };

            try (INDArray input = deterministicInput(DataType.FLOAT, shape)) {
                Map<String, INDArray> firstCall = new LinkedHashMap<>();
                firstCall.put("input", input.dup());
                firstCall.put("lower", Nd4j.scalar(DataType.INT, 1));
                firstCall.put("upper", Nd4j.scalar(DataType.INT, 2));

                INDArray reference;
                boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
                boolean helpersBefore = env.helpersAllowed();
                try {
                    env.allowHelpers(false);
                    InferenceSession.setDynamicShapePlanEnabled(false);
                    try (SameDiff nativeGraph = factory.get()) {
                        reference = nativeGraph.output(firstCall, "out").get("out").dup();
                    }
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(dspBefore);
                    env.allowHelpers(helpersBefore);
                }

                try (SameDiff tritonGraph = factory.get()) {
                    tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                    Map<String, INDArray> firstResult = tritonGraph.output(firstCall, "out");
                    assertBitExact("placeholder-bound in-range first call", reference, firstResult.get("out"));

                    Map<String, INDArray> secondCall = new LinkedHashMap<>();
                    secondCall.put("input", input.dup());
                    secondCall.put("lower", Nd4j.scalar(DataType.INT, 5)); // ROWS + 1: out of range now
                    secondCall.put("upper", Nd4j.scalar(DataType.INT, 2));
                    RuntimeException thrown = assertThrows(RuntimeException.class,
                            () -> tritonGraph.output(secondCall, "out"),
                            "an out-of-range placeholder bound on the second call must throw, not compute");
                    assertTrue(causeChainText(thrown).contains("lower diagonal count"),
                            "expected native's lower-bound message on the second call, got: " + causeChainText(thrown));
                }
            }
        } finally {
            env.setTritonAlwaysCompile(alwaysCompileBefore);
        }
    }

    /**
     * Device-produced bound (ADR-0145 case iii): the lower bound is {@code sd.math().abs()} of
     * an upstream placeholder, so {@code slot.wiring.inputSourceTypes} resolves to
     * {@code SOURCE_OP_OUTPUT} -- there is no sync-free way for any lane to read a bound
     * produced on-device by another op, so the central dispatcher declines this row for every lane
     * ({@code kernelspec::inPlanCheckOperandRejection}, RowDispatchDescribe.cpp:127-133). The op must still execute
     * correctly (natively) and the end-to-end result must equal the independent native
     * reference exactly; no segment in this plan may report a Triton backend.
     */
    @Test
    @DisplayName("matrix_band_part (tensor-bound form, device-produced bound): Triton declines, falls back to native, result still exact")
    void testMatrixBandPartDeviceProducedBoundDeclinedByTriton() {
        assumeTriton();
        long[] shape = {4, 6};
        Environment env = Nd4j.getEnvironment();
        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        try {
            env.setTritonAlwaysCompile(true);

            Supplier<SameDiff> factory = () -> {
                SameDiff sd = SameDiff.create();
                SDVariable in = sd.placeHolder("input", DataType.FLOAT, shape);
                SDVariable lowerSeed = sd.placeHolder("lowerSeed", DataType.INT);
                SDVariable lower = sd.math().abs(lowerSeed); // SOURCE_OP_OUTPUT: produced on-device by abs
                SDVariable upper = sd.constant("upper", Nd4j.scalar(DataType.INT, 2L));
                SDVariable out = bandPartTensorBoundOp(sd, DataType.FLOAT, in, lower, upper).outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                return sd;
            };
            try (INDArray input = deterministicInput(DataType.FLOAT, shape)) {
                Map<String, INDArray> placeholders = new LinkedHashMap<>();
                placeholders.put("input", input.dup());
                placeholders.put("lowerSeed", Nd4j.scalar(DataType.INT, 1));

                INDArray reference;
                boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
                boolean helpersBefore = env.helpersAllowed();
                try {
                    env.allowHelpers(false);
                    InferenceSession.setDynamicShapePlanEnabled(false);
                    try (SameDiff nativeGraph = factory.get()) {
                        reference = nativeGraph.output(placeholders, "out").get("out").dup();
                    }
                } finally {
                    InferenceSession.setDynamicShapePlanEnabled(dspBefore);
                    env.allowHelpers(helpersBefore);
                }

                try (SameDiff tritonGraph = factory.get()) {
                    tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                    Map<String, INDArray> actual = tritonGraph.output(placeholders, "out");
                    assertBitExact("device-produced bound result", reference, actual.get("out"));

                    DspHandle h = tritonGraph.dsp();
                    int totalSegments = h.lastExecSegmentsTotal();
                    boolean anySegmentIsTriton = false;
                    for (int i = 0; i < totalSegments; i++) {
                        String backend = h.segmentBackendName(i);
                        if (backend != null && backend.toLowerCase().contains("triton")) {
                            anySegmentIsTriton = true;
                        }
                    }
                    assertFalse(anySegmentIsTriton,
                            "matrix_band_part's device-produced bound must decline Triton admission -- "
                                    + "no segment in this graph should report a Triton backend");
                }
            }
        } finally {
            env.setTritonAlwaysCompile(alwaysCompileBefore);
        }
    }

    /** Flattens an exception's own message plus every cause's message into one searchable string. */
    private static String causeChainText(Throwable thrown) {
        StringBuilder text = new StringBuilder();
        Throwable current = thrown;
        while (current != null) {
            if (current.getMessage() != null) text.append(current.getMessage()).append(' ');
            current = current.getCause();
        }
        return text.toString();
    }

    // ───────────────────────── window (win_part / win_unpart) ─────────────────────────

    static final class WindowCase {
        final String opName;
        final DataType dtype;

        WindowCase(String opName, DataType dtype) {
            this.opName = opName;
            this.dtype = dtype;
        }

        @Override
        public String toString() {
            return "window[" + opName + " " + dtype + "]";
        }
    }

    static Stream<WindowCase> windowCases() {
        List<WindowCase> cases = new ArrayList<>();
        for (DataType dtype : ALL_FLOAT_DTYPES) {
            cases.add(new WindowCase("win_part", dtype));
            cases.add(new WindowCase("win_unpart", dtype));
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("windowCases")
    @DisplayName("window: raw-bit exact for win_part/win_unpart, ALL_FLOATS only (native DECLARE_TYPES restriction), every layout")
    void testWindow(WindowCase c) {
        assumeTriton();
        final int w = 2, H = 4, W = 4;
        // win_part: [N,H,W,C] -> [N*(H/w)*(W/w), w, w, C]; win_unpart is its exact inverse shape.
        long[] shape = c.opName.equals("win_part") ? new long[]{1, H, W, 2} : new long[]{4, w, w, 2};
        try (INDArray canonical = deterministicInput(c.dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " layout=" + layout, new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.dtype, shape);
                        SDVariable out = c.opName.equals("win_part")
                                ? new WinPart(sd, in, w).outputVariable()
                                : new WinUnpart(sd, in, w, H, W).outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), c.opName);
                }
            }
        }
    }

    @ParameterizedTest(name = "negative_slice_{0}")
    @MethodSource("allDtypes")
    @DisplayName("SLICE: shared masked negative strides across physical layouts")
    void testSharedNegativeSlice(DataType dtype) {
        assumeTriton();
        final long[] shape = {4, 5};
        try (INDArray canonical = deterministicInput(dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative("negative_slice[" + dtype + " " + layout + "]",
                            new String[]{"out"}, () -> {
                                SameDiff sd = SameDiff.create();
                                SDVariable in = sd.placeHolder("input", dtype, shape);
                                SDVariable out = new StridedSlice(sd, in,
                                        new long[]{0, 0}, new long[]{0, 0}, new long[]{-1, -2},
                                        3, 3, 0, 0, 0).outputVariable();
                                sd.updateVariableNameAndReference(out, "out");
                                return sd;
                            }, () -> singlePlaceholder("input", input), "strided_slice");
                }
            }
        }
    }

    static Stream<DataType> sharedRotationDtypes() {
        return ALL_FLOAT_DTYPES.stream();
    }

    @ParameterizedTest(name = "shared_rotation_{0}")
    @MethodSource("sharedRotationDtypes")
    @DisplayName("Rotation row programs: aggregate precision, both pair layouts and inverse data role")
    void testSharedRotationPrograms(DataType dtype) {
        assumeTriton();
        final long[] shape = {2, 3, 8};
        try (INDArray canonical = deterministicInput(dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    for (int mode : new int[]{0, 1}) {
                        for (boolean backward : new boolean[]{false, true}) {
                            String op = backward ? "rope_bp" : "rope";
                            assertTritonMatchesNative(op + "[" + dtype + " " + layout + " mode=" + mode + "]",
                                    new String[]{"out"}, () -> {
                                        SameDiff sd = SameDiff.create();
                                        SDVariable in = sd.placeHolder("input", dtype, shape);
                                        SDVariable out = backward
                                                ? new RoPEBp(sd, sd.constant(Nd4j.zeros(dtype, shape)), in,
                                                        mode, 7, 8, 10000.0, 0.7).outputVariable()
                                                : new RoPE(sd, in, mode, 7, 8, 10000.0, 0.7).outputVariable();
                                        sd.updateVariableNameAndReference(out, "out");
                                        return sd;
                                    }, () -> singlePlaceholder("input", input), op);
                        }
                    }
                }
            }
        }
    }

    // ───────────────────────── fill (BROADCAST) ─────────────────────────

    static Stream<DataType> nonBoolDtypes() {
        return ALL_DTYPES.stream().filter(d -> d != DataType.BOOL);
    }

    @ParameterizedTest(name = "fill_{0}")
    @MethodSource("nonBoolDtypes")
    @DisplayName("fill (BROADCAST): raw-bit exact across every dtype except BOOL (native fill output excludes BOOL)")
    void testFillBroadcast(DataType dtype) {
        assumeTriton();
        long[] shape = {4, 3};
        // fill's only operands are a shape vector and a scalar value (TArg) -- neither has a
        // layout to vary, so this intentionally does not loop LayoutVariant. The shape operand
        // MUST be wired as a placeholder, not sd.constant(): a graph whose only input is a
        // constant has no external dependency anywhere in its transitive input chain, so DSP's
        // dependsOnExternal propagation (NativeDynamicShapePlan_slotexec.cpp's slot
        // classification) legitimately folds the whole op to FROZEN_CONSTANT -- computed once
        // during warmup via native/eager evaluation and never re-executed, hence never routed
        // through Triton compilation at all. Every
        // sibling row in this class (pad/reverse/roll/window/linear_copy/bitcast) avoids this by
        // wiring its primary tensor as a placeholder; fill has no tensor operand at all, so the
        // shape vector takes that role here, fed the same shape every step.
        assertTritonMatchesNative("fill[" + dtype + "]", new String[]{"out"}, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable shapeVar = sd.placeHolder("shape", DataType.LONG, shape.length);
            SDVariable out = new Fill(sd, shapeVar, dtype, -3.5).outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            return sd;
        }, () -> singlePlaceholder("shape", Nd4j.createFromArray(shape)), "fill");
    }

    // ───────────────────────── buffer bytes: linear_copy ─────────────────────────

    @ParameterizedTest(name = "linear_copy_{0}")
    @MethodSource("allDtypes")
    @DisplayName("linear_copy (BUFFER_BYTES): raw-bit exact across every dtype, every layout")
    void testLinearCopy(DataType dtype) {
        assumeTriton();
        long[] shape = {4, 3};
        try (INDArray canonical = deterministicInput(dtype, shape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative("linear_copy[" + dtype + " layout=" + layout + "]",
                            new String[]{"out"}, () -> {
                                SameDiff sd = SameDiff.create();
                                SDVariable in = sd.placeHolder("input", dtype, shape);
                                SDVariable shapeVar = sd.constant(Nd4j.createFromArray(shape));
                                SDVariable out = new LinearCopy(sd, in, shapeVar).outputVariable();
                                sd.updateVariableNameAndReference(out, "out");
                                return sd;
                            }, () -> singlePlaceholder("input", input), "linear_copy");
                }
            }
        }
    }

    // ───────────────────────── buffer bytes: bitcast ─────────────────────────

    static final class BitcastCase {
        final DataType from;
        final DataType to;
        final long[] inputShape;

        BitcastCase(DataType from, DataType to, long[] inputShape) {
            this.from = from;
            this.to = to;
            this.inputShape = inputShape;
        }

        @Override
        public String toString() {
            return "bitcast[" + from + "->" + to + " shape=" + Arrays.toString(inputShape) + "]";
        }
    }

    static Stream<BitcastCase> bitcastCases() {
        List<BitcastCase> cases = new ArrayList<>();
        // same-width: shape unchanged, only the dtype tag on the reinterpreted bytes changes.
        cases.add(new BitcastCase(DataType.INT, DataType.FLOAT, new long[]{4, 3}));    // 4-byte
        cases.add(new BitcastCase(DataType.LONG, DataType.DOUBLE, new long[]{4, 3}));  // 8-byte
        cases.add(new BitcastCase(DataType.SHORT, DataType.HALF, new long[]{4, 3}));   // 2-byte
        cases.add(new BitcastCase(DataType.BYTE, DataType.UBYTE, new long[]{4, 3}));   // 1-byte
        // narrow (inputSize > outputSize): output rank = inputRank+1, appended dim = inputSize/outputSize.
        cases.add(new BitcastCase(DataType.DOUBLE, DataType.FLOAT, new long[]{4, 3})); // 8->4, +dim 2
        cases.add(new BitcastCase(DataType.FLOAT, DataType.HALF, new long[]{4, 3}));   // 4->2, +dim 2
        // widen (inputSize < outputSize): requires input's last dim == outputSize/inputSize,
        // output rank = inputRank-1 (that last dim is consumed into the wider element).
        cases.add(new BitcastCase(DataType.FLOAT, DataType.DOUBLE, new long[]{4, 2}));  // 4->8, last dim 2 consumed
        cases.add(new BitcastCase(DataType.HALF, DataType.FLOAT, new long[]{4, 2}));    // 2->4, last dim 2 consumed
        return cases.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("bitcastCases")
    @DisplayName("bitcast (BUFFER_BYTES): raw-bit exact for same-width/narrow/widen reinterpretation, every layout")
    void testBitcast(BitcastCase c) {
        assumeTriton();
        try (INDArray canonical = deterministicInput(c.from, c.inputShape)) {
            for (LayoutVariant layout : LayoutVariant.values()) {
                try (INDArray input = layout.apply(canonical)) {
                    assertTritonMatchesNative(c + " layout=" + layout, new String[]{"out"}, () -> {
                        SameDiff sd = SameDiff.create();
                        SDVariable in = sd.placeHolder("input", c.from, c.inputShape);
                        SDVariable out = new BitCast(sd, in, c.to).outputVariable();
                        sd.updateVariableNameAndReference(out, "out");
                        return sd;
                    }, () -> singlePlaceholder("input", input), "bitcast");
                }
            }
        }
    }

    // ───────────────────────── shared harness ─────────────────────────

    /** Contiguous C-order, contiguous F-order, and an offset+non-default-stride view sharing an
     *  oversized backing buffer -- exercising arbitrary strided/offset/F-order views per the
     *  task's requirement that bufferAsT/specialBuffer's existing offset/stride handling (never
     *  re-added via an extra offset() in the emitter) is what every row must rely on. */
    private enum LayoutVariant {
        C_CONTIGUOUS {
            @Override
            INDArray apply(INDArray canonical) {
                return canonical.dup('c');
            }
        },
        F_CONTIGUOUS {
            @Override
            INDArray apply(INDArray canonical) {
                return canonical.dup('f');
            }
        },
        OFFSET_STRIDED {
            @Override
            INDArray apply(INDArray canonical) {
                return offsetStridedView(canonical);
            }
        };

        abstract INDArray apply(INDArray canonical);
    }

    /** Doubles every default C-order stride and adds a nonzero element offset, so a kernel that
     *  assumes packed/contiguous storage or a zero offset cannot pass by accident. */
    private static INDArray offsetStridedView(INDArray canonical) {
        long[] shape = canonical.shape();
        long[] strides = new long[shape.length];
        long acc = 1;
        for (int i = shape.length - 1; i >= 0; i--) {
            strides[i] = acc * 2;
            acc *= Math.max(1, shape[i]);
        }
        long offset = 5;
        long bufferLen = offset + acc * 2;
        DataBuffer buffer = Nd4j.createBuffer(canonical.dataType(), bufferLen, true);
        INDArray view = Nd4j.create(buffer, shape, strides, offset, 'c');
        view.assign(canonical);
        return view;
    }

    private static void assumeTriton() {
        assumeTrue(Nd4j.backends().isCudaAvailable(), "raw-bit parity targets native CUDA — skipping without CUDA");
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton unavailable — skipping");
    }

    private static Map<String, INDArray> singlePlaceholder(String name, INDArray value) {
        Map<String, INDArray> ph = new LinkedHashMap<>();
        ph.put(name, value.dup());
        return ph;
    }

    private static long minValueFor(DataType dtype) {
        if (dtype == DataType.BYTE) return Byte.MIN_VALUE;
        if (dtype == DataType.UBYTE) return 0;
        if (dtype == DataType.SHORT) return Short.MIN_VALUE;
        if (dtype == DataType.INT) return Integer.MIN_VALUE;
        return Long.MIN_VALUE; // LONG
    }

    private static long maxValueFor(DataType dtype) {
        if (dtype == DataType.BYTE) return Byte.MAX_VALUE;
        if (dtype == DataType.UBYTE) return 255;
        if (dtype == DataType.SHORT) return Short.MAX_VALUE;
        if (dtype == DataType.INT) return Integer.MAX_VALUE;
        return Long.MAX_VALUE; // LONG
    }

    /** Deterministic input covering both ends of the dtype's range plus, for floating dtypes,
     *  NaN / -0.0 / +-Inf so a bit-exact (not value-level) comparison has something to catch. */
    private static INDArray deterministicInput(DataType dtype, long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        Random random = new Random(42);
        if (dtype == DataType.BOOL) {
            long[] data = new long[(int) length];
            for (int i = 0; i < data.length; i++) data[i] = random.nextBoolean() ? 1 : 0;
            return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
        }
        if (dtype == DataType.FLOAT || dtype == DataType.DOUBLE || dtype == DataType.HALF || dtype == DataType.BFLOAT16) {
            float[] data = new float[(int) length];
            for (int i = 0; i < data.length; i++) data[i] = random.nextFloat() * 200f - 100f;
            if (data.length > 0) data[0] = Float.NaN;
            if (data.length > 1) data[1] = -0.0f;
            if (data.length > 2) data[2] = Float.POSITIVE_INFINITY;
            if (data.length > 3) data[3] = Float.NEGATIVE_INFINITY;
            return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
        }
        // BYTE, UBYTE, SHORT, INT, LONG: exact integer edges, built as LONG first so
        // castTo(dtype) performs the same narrowing truncation the native op's own
        // buffer holds -- no floating-point precision loss on the way in.
        long[] data = new long[(int) length];
        for (int i = 0; i < data.length; i++) data[i] = random.nextLong();
        if (data.length > 0) data[0] = minValueFor(dtype);
        if (data.length > 1) data[1] = maxValueFor(dtype);
        return Nd4j.createFromArray(data).reshape(shape).castTo(dtype);
    }

    /** Bit-exact comparison: FLOAT/HALF/BFLOAT16 via Float.floatToRawIntBits on the lossless
     *  upcast to float32 (every HALF/BFLOAT16 value upcasts losslessly and deterministically,
     *  so the upcast bit pattern is a faithful proxy for the narrow type's own bit pattern),
     *  DOUBLE via Double.doubleToRawLongBits, every other dtype via exact getLong(i) equality. */
    private static void assertBitExact(String label, INDArray ref, INDArray act) {
        assertEquals(ref.dataType(), act.dataType(), label + " dtype");
        assertEquals(ref.length(), act.length(), label + " length");
        DataType dt = ref.dataType();
        if (dt == DataType.FLOAT || dt == DataType.HALF || dt == DataType.BFLOAT16) {
            try (INDArray refC = ref.dup('c'); INDArray actC = act.dup('c')) {
                float[] r = refC.data().asFloat();
                float[] a = actC.data().asFloat();
                for (int i = 0; i < r.length; i++) {
                    assertEquals(Float.floatToRawIntBits(r[i]), Float.floatToRawIntBits(a[i]),
                            label + " element " + i + ": native=" + r[i] + " triton=" + a[i]);
                }
            }
        } else if (dt == DataType.DOUBLE) {
            try (INDArray refC = ref.dup('c'); INDArray actC = act.dup('c')) {
                double[] r = refC.data().asDouble();
                double[] a = actC.data().asDouble();
                for (int i = 0; i < r.length; i++) {
                    assertEquals(Double.doubleToRawLongBits(r[i]), Double.doubleToRawLongBits(a[i]),
                            label + " element " + i + ": native=" + r[i] + " triton=" + a[i]);
                }
            }
        } else {
            for (long i = 0; i < ref.length(); i++) {
                assertEquals(ref.getLong(i), act.getLong(i), label + " element " + i);
            }
        }
    }

    /** Native SLOT_BY_SLOT reference (DSP off, helpers off) vs GraphExecutionMode.TRITON,
     *  replayed {@link #TRITON_STEPS} times. Never forces a GraphExecutionMode on the oracle
     *  side -- that would still route through DSP, which is not an independent reference
     *  (AGENTS.md's banned "hardcode GraphExecutionMode" pattern). */
    private static void assertTritonMatchesNative(String label, String[] outputNames,
            Supplier<SameDiff> factory, Supplier<Map<String, INDArray>> placeholders, String opName) {
        Environment env = Nd4j.getEnvironment();
        boolean helpersBefore = env.helpersAllowed();
        Map<String, INDArray> reference;
        try {
            env.allowHelpers(false);
            boolean dspBefore = InferenceSession.isDynamicShapePlanEnabled();
            InferenceSession.setDynamicShapePlanEnabled(false);
            try (SameDiff nativeGraph = factory.get()) {
                Map<String, INDArray> raw = nativeGraph.output(placeholders.get(), outputNames);
                reference = new LinkedHashMap<>();
                for (String n : outputNames) reference.put(n, raw.get(n).dup());
            } finally {
                InferenceSession.setDynamicShapePlanEnabled(dspBefore);
            }
        } finally {
            env.allowHelpers(helpersBefore);
        }

        boolean alwaysCompileBefore = env.tritonAlwaysCompile();
        Runnable restoreTritonEnv = LaneUnderTest.TRITON.applyEnvironment();
        try {
            env.setTritonAlwaysCompile(true);
            try (SameDiff tritonGraph = factory.get()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    Map<String, INDArray> actual = tritonGraph.output(placeholders.get(), outputNames);
                    for (String n : outputNames) {
                        assertBitExact(label + " output " + n + " step " + step, reference.get(n), actual.get(n));
                    }
                }
                assertRanUnderDsp(label + " (" + opName + ")", tritonGraph, opName);
            }
        } finally {
            env.setTritonAlwaysCompile(alwaysCompileBefore);
            restoreTritonEnv.run();
        }
    }

    private static void assertRanUnderDsp(String label, SameDiff tritonGraph, String opName) {
        DspPlanAssertions.assertOpPresentInPlan(tritonGraph, opName, label);
        DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, "Triton GPU", label);
        DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN, label);
        DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, label);
    }
}
