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

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.function.DoubleUnaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.bool.Any;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsInf;
import org.nd4j.linalg.api.ops.impl.reduce.bool.IsNaN;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountNonZero;
import org.nd4j.linalg.api.ops.impl.reduce.longer.CountZero;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Contract coverage for the TF/ONNX {@code noop_with_empty_axes} identity fix applied to
 * {@code LegacyReduce{Same,Float,Bool,Long}Op.cpp} ({@code calculateOutputShape} +
 * {@code validateAndExecute}): a WIRED ({@code block.width() > 1}) axes input that is
 * genuinely empty at runtime must return the input unchanged -- shape, dtype, AND
 * values -- not reduce all dimensions.
 *
 * <p>This is a deliberately different contract from D7 (width == 1, no axis input wired
 * at all), which still reduces all dimensions for an empty/omitted axis. The two
 * contracts share the same "empty axis" surface area but must never bleed into each
 * other; {@link #d7ReduceSumEmptyAxesStillReducesAll} pins that this fix (scoped to the
 * four Legacy*Op native files only) did not regress the independent D7
 * ({@code reduce_sum} DynamicCustomOp) path.
 *
 * <p>Covers all four native op families that share the identical shape-identity fix
 * pattern, each deliberately fed an input dtype that DIFFERS from the family's forced
 * non-identity output dtype, so a regression that drops the identity dtype contract
 * would be visible as a dtype (not just a value) mismatch:
 * <ul>
 *   <li>Same family (sum)          -&gt; LegacyReduceSameOp  -- native shape function
 *       NEVER forces a dtype (identity or non-identity), so identity output dtype is
 *       always the raw INPUT dtype. Fed FLOAT; identity stays FLOAT unchanged.</li>
 *   <li>Float family (mean)        -&gt; LegacyReduceFloatOp -- native shape function
 *       ALSO never forces a dtype at the native layer in either branch (the Java-side
 *       {@code calculateOutputDataTypes()} FP-promotion declaration is a pre-existing,
 *       native-vs-Java gap in the NORMAL reduction case too, and is out of scope here).
 *       Fed INT32; identity output dtype must stay INT32, matching native ground truth,
 *       NOT the promoted floating dtype {@code calculateOutputDataTypes()} declares.</li>
 *   <li>Bool family (any/isInf/isNaN) -&gt; LegacyReduceBoolOp -- native shape function
 *       ALWAYS forces BOOL, in the identity branch
 *       ({@code ShapeBuilders::createShapeInfo(inShape, BOOL, ...)}, a fresh dense
 *       descriptor -- see below) exactly as in the normal non-identity branch. Identity
 *       VALUES are produced by running the op's own native kernel over a trailing
 *       unit-axis view of the input (one singleton reduction group per input element),
 *       NOT by casting the raw value with {@code assign()}. For {@code any}, a
 *       singleton-group reduction coincidentally equals a nonzero cast, but
 *       {@code isInf}/{@code isNaN} do NOT: {@code isInf(5.0)} and {@code isInf(NaN)}
 *       are both {@code false} even though {@code 5.0 != 0} and {@code NaN != 0} are
 *       both {@code true}. A regression back to a cast-based identity would flip those
 *       rows while leaving {@code any} looking correct -- which is exactly why this
 *       family includes ops where the cast and the real kernel disagree.</li>
 *   <li>Long family (countNonZero/countZero) -&gt; LegacyReduceLongOp -- native shape
 *       function ALWAYS forces INT64, symmetric with Bool above, and identity VALUES
 *       are likewise produced by the op's own native kernel over a trailing unit-axis
 *       view, not a truncating cast. {@code countNonZero}/{@code countZero} on a
 *       singleton group can only ever be 0 or 1 (never the raw magnitude) -- e.g.
 *       {@code countNonZero(2.5) == 1}, not {@code (long) 2.5 == 2}; {@code
 *       countZero(-1.25) == 0}, not {@code (long) -1.25 == -1}.</li>
 * </ul>
 *
 * <p>Shape-construction safety: the identity branch's output shape descriptor is built
 * densely from the input's dims only ({@code ShapeBuilders::createShapeInfo}), never by
 * copying the input shapeinfo's strides ({@code ShapeBuilders::copyShapeInfoWithNewType}
 * would be unsafe here -- a non-dense input view's strides do not address a correctly
 * sized freshly-allocated dense buffer). Every {@link FamilyCase} is therefore run
 * against all three {@link Layout} variants of the same logical values -- dense
 * C-order, a genuinely non-contiguous stepped VIEW, and a dense F-order COPY -- via
 * {@link FamilyCase#input(Layout)}; expected identity values never depend on layout.</p>
 *
 * <p>Each family/keepDims combination is run under BOTH the eager path
 * (InferenceSession DSP disabled) and the DSP-compiled path (AUTO + native
 * auto-compile). The two paths are independently implemented but must agree on dtype
 * AND values: {@code InferenceSession.executeStandardOp}'s {@code emptyReduce} branch
 * bypasses the native shape function entirely for this case and allocates the output
 * with {@code input.dataType()} for Same/Float (then a plain passthrough), or
 * {@code calculateOutputDataTypes()}'s forced BOOL/LONG for Bool/Long -- for those,
 * it now runs the op's own kernel (via a temporarily-redirected {@code OpContext}
 * input and dimensions) over an {@code Nd4j.expandDims} unit-axis view, the eager-path
 * analog of the native fix, rather than {@code outputArray.assign(input)}; the DSP
 * native plan executor wires the (non-null, runtime-empty) axes array into
 * {@code block.width() == 2} and relies entirely on this fix's native
 * {@code calculateOutputShape}/{@code validateAndExecute} changes for shape, dtype,
 * AND values (the native shape function is the sole dtype authority for DSP buffer
 * allocation -- confirmed by reading {@code DynamicShapePlanCompiler.java}, which
 * never calls the Java-side {@code calculateOutputDataTypes()}). Both paths must
 * therefore independently produce the identical identity contract: shape always
 * unchanged; dtype raw-input for Same/Float, forced BOOL/INT64 for Bool/Long; values
 * the input unchanged for Same/Float, the per-element singleton-kernel result (NOT a
 * cast) for Bool/Long.
 */
@Tag("dsp")
class LegacyReduceEmptyAxesContractTest {

    private static final long[] SHAPE = {2, 3};

    interface GraphBuilder {
        void build(SameDiff sd, SDVariable in, SDVariable axes, boolean keepDims);
    }

    /** The three physical memory layouts every {@link FamilyCase} input is run
     *  against, all holding the identical logical values -- expected identity
     *  values (see {@link FamilyCase#expectedValue(double)}) must never depend
     *  on which of these is used. Named (not boolean) so each is independently
     *  selectable and shows up distinctly in {@code -Dtest=...#method*} runs. */
    enum Layout {
        /** Fresh dense, default (row-major) memory layout. */
        C_ORDER,
        /** A genuinely non-contiguous (stride 2, non-zero offset 1) VIEW -- not
         *  a copy -- obtained via {@code NDArrayIndex.interval(1, 2, 6)} over an
         *  interleaved filler buffer. Exercises the exact risk the shape-
         *  construction fix guards against: the identity branch's freshly-built
         *  dense output descriptor must not inherit a non-dense input's
         *  strides. */
        STEPPED_VIEW,
        /** A genuine F-order (column-major) dense COPY of the same logical
         *  values, obtained via {@code INDArray.dup('f')}. Exercises the
         *  identity branch against an input whose own physical strides are the
         *  transpose of a dense C-order layout. */
        F_ORDER
    }

    static final class FamilyCase {
        final String name;
        final DataType inputType;
        /** Dtype the identity output MUST have. {@code null} means "same as the
         *  input dtype" (Same/Float families: native shape function never forces
         *  a dtype). Non-null means the family's native layer unconditionally
         *  forces this dtype (Bool -&gt; BOOL, Long -&gt; INT64), in both the
         *  identity branch and the normal non-identity branch. */
        final DataType forcedIdentityType;
        final double[] values;
        final GraphBuilder builder;
        /** The family's TRUE per-element singleton-reduction semantics (what the
         *  op's own native kernel produces for a group of exactly one element),
         *  NOT a generic per-dtype-class cast. This is deliberately a per-{@link
         *  FamilyCase} function rather than a shared forcedIdentityType-keyed
         *  switch, because the whole point of several rows below (isInf, isNaN,
         *  countZero) is that the real kernel result and a naive cast disagree. */
        final DoubleUnaryOperator expectedValueFn;

        FamilyCase(String name, DataType inputType, DataType forcedIdentityType, double[] values,
                   GraphBuilder builder, DoubleUnaryOperator expectedValueFn) {
            this.name = name;
            this.inputType = inputType;
            this.forcedIdentityType = forcedIdentityType;
            this.values = values;
            this.builder = builder;
            this.expectedValueFn = expectedValueFn;
        }

        INDArray input(Layout layout) {
            INDArray dense = Nd4j.createFromArray(values).castTo(inputType).reshape(SHAPE);
            switch (layout) {
                case C_ORDER:
                    return dense;
                case F_ORDER:
                    // Genuine F-order (column-major) dense COPY of the same
                    // logical values/shape: physical strides are the transpose
                    // of the dense C-order case. NOTE: INDArray.getDouble(long) is
                    // linear-index order-dependent (row-major for 'c', column-major
                    // for 'f' -- see BaseNDArray.getDouble(long)), so it does NOT
                    // stay layout-independent for this case; assertIdentity reads
                    // elements via a canonical ind2subC(...) multi-index instead of
                    // the raw linear getDouble(i) specifically to stay correct here.
                    return dense.dup('f');
                case STEPPED_VIEW: {
                    // SHAPE is fixed at {2, 3} (6 elements) for every
                    // FamilyCase. Build a (2, 6) dense buffer with a filler
                    // column interleaved between each real value, then select
                    // every other column (begin=1, stride=2, end=6 -&gt; column
                    // indices 1,3,5) via INDArray.get(...). That is a
                    // genuinely non-contiguous (stride 2, non-zero offset 1),
                    // non-dense (2, 3) VIEW -- not a copy -- holding exactly
                    // the same logical values, in the same C-order flat
                    // sequence, as the dense case. .get(NDArrayIndex...) is
                    // documented (AGENTS.md CUDA notes: "Views from
                    // .get()/.getRow() ... may have stale device buffers") to
                    // produce real views rather than copies, which is exactly
                    // what this row needs to exercise: the identity branch's
                    // freshly-built dense output descriptor must not inherit
                    // this view's non-dense strides.
                    double[] interleaved = new double[]{
                            -999.0, values[0], -999.0, values[1], -999.0, values[2],
                            -999.0, values[3], -999.0, values[4], -999.0, values[5]
                    };
                    INDArray big = Nd4j.createFromArray(interleaved).castTo(inputType).reshape(2, 6);
                    return big.get(NDArrayIndex.all(), NDArrayIndex.interval(1, 2, 6));
                }
                default:
                    throw new IllegalArgumentException("Unhandled layout: " + layout);
            }
        }

        DataType expectedIdentityType() {
            return forcedIdentityType != null ? forcedIdentityType : inputType;
        }

        /** Expected identity value at flat index {@code i}: the family's own
         *  singleton-reduction kernel semantics, NOT a cast. */
        double expectedValue(double raw) {
            return expectedValueFn.applyAsDouble(raw);
        }

        @Override
        public String toString() {
            return name;
        }
    }

    private static List<FamilyCase> families() {
        List<FamilyCase> out = new ArrayList<>();
        out.add(new FamilyCase("sum_same_FLOAT", DataType.FLOAT, null,
                new double[]{1.5, -2.25, 3.0, 0.0, 4.75, -1.0},
                (sd, in, axes, keepDims) -> sd.math().sum("out", in, axes, keepDims),
                raw -> raw));
        out.add(new FamilyCase("mean_float_INT32", DataType.INT32, null,
                new double[]{1, 2, 3, 4, 5, 6},
                (sd, in, axes, keepDims) -> sd.math().mean("out", in, axes, keepDims),
                raw -> raw));
        out.add(new FamilyCase("any_bool_INT32", DataType.INT32, DataType.BOOL,
                new double[]{0, 5, 0, -3, 7, 0},
                (sd, in, axes, keepDims) -> sd.updateVariableNameAndReference(
                        new Any(sd, in, axes, keepDims).outputVariable(), "out"),
                // any() of a singleton group is "is this element nonzero" -- this
                // happens to equal a nonzero cast, so this row alone cannot
                // distinguish the cast bug from the real fix (isInf/isNaN below
                // are the rows that actually discriminate).
                raw -> raw != 0.0 ? 1.0 : 0.0));
        out.add(new FamilyCase("countNonZero_long_FLOAT", DataType.FLOAT, DataType.INT64,
                new double[]{0.0, 2.5, 0.0, -1.25, 3.0, 0.0},
                (sd, in, axes, keepDims) -> sd.updateVariableNameAndReference(
                        new CountNonZero(sd, in, axes, keepDims).outputVariable(), "out"),
                // countNonZero of a singleton group is "is this element nonzero"
                // (0 or 1) -- NEVER the raw truncated value. A truncating cast
                // would wrongly produce (long) 2.5 == 2 instead of 1, and
                // (long) -1.25 == -1 instead of 1.
                raw -> raw != 0.0 ? 1.0 : 0.0));
        out.add(new FamilyCase("countZero_long_FLOAT", DataType.FLOAT, DataType.INT64,
                new double[]{0.0, 2.5, 0.0, -1.25, 3.0, -0.0},
                (sd, in, axes, keepDims) -> sd.updateVariableNameAndReference(
                        new CountZero(sd, in, axes, keepDims).outputVariable(), "out"),
                // countZero of a singleton group is "is this element zero" (0 or
                // 1). A truncating cast would wrongly produce (long) -1.25 == -1
                // instead of 0, and (long) 3.0 == 3 instead of 0.
                raw -> raw == 0.0 ? 1.0 : 0.0));
        out.add(new FamilyCase("isInf_bool_FLOAT", DataType.FLOAT, DataType.BOOL,
                new double[]{5.0, Double.POSITIVE_INFINITY, 0.0, Double.NEGATIVE_INFINITY,
                        Double.NaN, -3.0},
                (sd, in, axes, keepDims) -> sd.updateVariableNameAndReference(
                        new IsInf(sd, in, axes, keepDims).outputVariable(), "out"),
                // isInf of a singleton group is "is this element infinite". A
                // nonzero cast would wrongly mark 5.0, NaN (NaN != 0.0 is true),
                // and -3.0 as "true" -- exactly the cast-vs-kernel divergence
                // this whole fix targets.
                raw -> Double.isInfinite(raw) ? 1.0 : 0.0));
        out.add(new FamilyCase("isNaN_bool_FLOAT", DataType.FLOAT, DataType.BOOL,
                new double[]{5.0, Double.NaN, 0.0, Double.POSITIVE_INFINITY, -3.0,
                        Double.NEGATIVE_INFINITY},
                (sd, in, axes, keepDims) -> sd.updateVariableNameAndReference(
                        new IsNaN(sd, in, axes, keepDims).outputVariable(), "out"),
                // isNaN of a singleton group is "is this element NaN". A nonzero
                // cast would wrongly mark 5.0, +inf, -3.0, and -inf as "true".
                raw -> Double.isNaN(raw) ? 1.0 : 0.0));
        return out;
    }

    static Stream<Arguments> familyKeepDimsCombos() {
        List<Arguments> out = new ArrayList<>();
        for (FamilyCase f : families()) {
            for (boolean keepDims : new boolean[]{true, false}) {
                for (Layout layout : Layout.values()) {
                    out.add(Arguments.of(f, keepDims, layout));
                }
            }
        }
        return out.stream();
    }

    private static INDArray emptyAxes() {
        return Nd4j.emptyWithShape(new long[]{0}, DataType.INT64);
    }

    private static SameDiff graph(FamilyCase f, boolean keepDims) {
        SameDiff sd = SameDiff.create();
        SDVariable in = sd.placeHolder("x", f.inputType, SHAPE);
        SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
        f.builder.build(sd, in, axes, keepDims);
        sd.setOutputs("out");
        return sd;
    }

    private static INDArray runEager(FamilyCase f, boolean keepDims, INDArray x) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = graph(f, keepDims)) {
            return sd.output(Map.of("x", x, "axes", emptyAxes()), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static INDArray runDsp(FamilyCase f, boolean keepDims, INDArray x) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = graph(f, keepDims)) {
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            // Warm up once so the plan is actually compiled/replayed rather than
            // only exercising the first-call (possibly still-eager) path.
            sd.output(Map.of("x", x, "axes", emptyAxes()), "out");
            return sd.output(Map.of("x", x, "axes", emptyAxes()), "out").get("out").dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }

    private static void assertIdentity(FamilyCase f, INDArray x, INDArray out, String when) {
        assertArrayEquals(x.shape(), out.shape(),
                f.name + " (" + when + "): a wired-but-empty axes input must return the INPUT shape "
                        + "unchanged (identity), not a reduction -- keepDims must not alter this");
        assertEquals(f.expectedIdentityType(), out.dataType(),
                f.name + " (" + when + "): identity output dtype must match this family's native "
                        + "ground truth -- the raw input dtype for Same/Float (native shape function never "
                        + "forces a dtype), or the family's forced dtype for Bool/Long (native shape "
                        + "function always forces BOOL/INT64, identity branch included)");
        // INDArray.getDouble(long) is linear-index order-dependent BY DESIGN
        // (BaseNDArray.getDouble(long): "Convert linear index to subscripts based on
        // array ordering ... For F-order, linear index traverses column-first; for
        // C-order, row-first") -- it is NOT the layout-independent canonical-position
        // read this method originally assumed. x and out can have different
        // orderings (x may be the F_ORDER fixture; out is whatever order the
        // producing path allocated), so comparing x.getDouble(i) against
        // out.getDouble(i) for the same raw i silently compares two DIFFERENT logical
        // elements whenever their orderings differ. Decode i into a canonical
        // (row-major) multi-dimensional subscript once, then read both arrays via
        // the multi-index getter, which resolves through each array's own actual
        // strides regardless of its ordering flag and therefore always addresses
        // the same logical element in both.
        long[] shape = x.shape();
        for (int i = 0; i < x.length(); i++) {
            long[] subscript = Shape.ind2subC(shape, i);
            assertEquals(f.expectedValue(x.getDouble(subscript)), out.getDouble(subscript), 1e-9,
                    f.name + " (" + when + "): identity element " + i + " must equal this family's true "
                            + "per-element singleton-reduction semantics (unchanged for Same/Float, the "
                            + "op's own kernel result -- NOT a cast -- for Bool/Long)");
        }
    }

    @ParameterizedTest(name = "{0} keepDims={1} layout={2}")
    @MethodSource("familyKeepDimsCombos")
    void emptyRuntimeAxesIsIdentityBothPaths(FamilyCase f, boolean keepDims, Layout layout) {
        // layout selects one of three physical memory layouts for the identical
        // logical values -- see Layout and FamilyCase#input(Layout). Expected
        // identity values (f.expectedValue(...), used inside assertIdentity)
        // must never depend on layout.
        INDArray x = f.input(layout);
        if (layout == Layout.F_ORDER) {
            assertEquals('f', x.ordering(),
                    f.name + ": F_ORDER fixture must actually be F-order -- a silent "
                            + "reorder back to C-order would silently defeat this layout's coverage");
        }

        INDArray eagerOut = runEager(f, keepDims, x);
        assertIdentity(f, x, eagerOut, "eager/" + layout);

        INDArray dspOut = runDsp(f, keepDims, x);
        assertIdentity(f, x, dspOut, "dsp/" + layout);
    }

    /**
     * D7 control row: the DynamicCustomOp {@code reduce_sum} (ReductionExportHook's
     * DynamicCustomOp branch, NOT the BaseReduceOp/Legacy{Same,Float,Bool,Long}Op branch
     * this test class otherwise targets) deliberately keeps a DIFFERENT contract -- D7
     * migrated reduce_sum/reduce_max/reduce_min/reduce_prod/reduce_norm1/reduce_norm2 to
     * reduce ALL dimensions for an empty axes tensor (matching the ONNX default when
     * {@code noop_with_empty_axes} is absent/0), rather than returning identity. This
     * pins that the fix above -- scoped to LegacyReduceSameOp.cpp/LegacyReduceFloatOp.cpp/
     * LegacyReduceBoolOp.cpp/LegacyReduceLongOp.cpp only -- did not accidentally change
     * reduce_sum's independent native shape/execute path, under either execution path.
     */
    @ParameterizedTest(name = "dsp={0}")
    @ValueSource(booleans = {false, true})
    void d7ReduceSumEmptyAxesStillReducesAll(boolean dsp) {
        boolean enabled = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(dsp);
        try (SameDiff sd = SameDiff.create()) {
            SDVariable in = sd.placeHolder("x", DataType.FLOAT, SHAPE);
            SDVariable axes = sd.placeHolder("axes", DataType.INT64, 0);
            DynamicCustomOp op = new DynamicCustomOp("reduce_sum", sd, new SDVariable[]{in, axes}) {
                @Override
                public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
                    return Collections.singletonList(dataTypes.get(0));
                }
            };
            op.addBArgument(false);
            sd.updateVariableNameAndReference(op.outputVariable(), "out");
            sd.setOutputs("out");

            if (dsp) {
                sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
            }

            INDArray x = Nd4j.createFromArray(1.0, 2.0, 3.0, 4.0, 5.0, 6.0).reshape(SHAPE);
            INDArray out = sd.output(Map.of("x", x, "axes", emptyAxes()), "out").get("out");

            assertEquals(1, out.length(),
                    "D7 reduce_sum with empty axes must reduce ALL dimensions down to a single scalar "
                            + "element (unchanged D7 contract), not return the 6-element input unchanged");
            assertEquals(21.0, out.getDouble(0), 1e-6,
                    "D7 reduce_sum with empty axes must sum every element (unchanged D7 contract), "
                            + "not act as an identity");
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(enabled);
        }
    }
}
