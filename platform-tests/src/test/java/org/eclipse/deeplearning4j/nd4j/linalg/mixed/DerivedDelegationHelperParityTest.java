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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.ContractionUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldMagnitude;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.VendorEdgeContract;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.TranscendentalUlp;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cosh;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.GELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.LogSigmoid;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Mish;
import org.nd4j.linalg.api.ops.impl.transforms.strict.PreciseGELU;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.DoublePredicate;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity for derived delegation helpers (ADR-0155). The oneDNN reduce_sum / reduce_mean / reduce_prod helpers are
 * no longer hand-written PLATFORM_IMPLs: each is a DerivedDelegationHelper registered from the central REDUCE/1
 * region and oneDNN's ProgramApiMapping table (platform/mkldnn/reductions.cpp). Every case runs the op with helpers
 * on and off and checks two things:
 * <ul>
 *     <li>admission: op timing proves the helper ran exactly when the derived admission should take the call --
 *     a FLOAT32 keep-dims reduction that collapses a dimension -- and never otherwise (no mapping for reduce_max,
 *     a DOUBLE operand, a dropped dimension, rank-1 and rank-3 reduce_mean, an empty axes input);</li>
 *     <li>values: the helper matches helpers-off native bit for bit (ADR-0184 decision 5). A reduction is neither
 *     a transcendental leaf nor a contraction, so it has no declared special case: oneDNN's association has to
 *     be native's fold.</li>
 * </ul>
 * The oneDNN ELEMENTWISE/1 helpers (platform/mkldnn/onednnPrimitives.cpp) are keyed on the central activation
 * classifier and are always admitted: the vendor kernel runs on every element, and its accuracy is the row's declared
 * delegation bound, not a per-element domain scan. The exact (non-approximate) rows -- relu, clamp, leaky_relu -- are
 * held to value parity by {@link #derivedOneDnnElementwiseMatchesNative}, which runs the whole edge grid with helpers
 * on and off: the values must agree, and a signed-zero or NaN-payload convention that differs is reported, never a
 * failure. The declarable sigmoid-family activations silu, sigmoid and tanh have derived entries too (eltwise_swish,
 * eltwise_logistic, eltwise_tanh): each is held to its row's declared delegation bound on the ordinary grid by
 * {@link #canonicalActivationRunsWithinItsBound} and reports its edge conventions in
 * {@link #canonicalActivationsRunOutsideTheirDomain}. The approximate activations reached only through
 * a legacy call (exp, mish, log_sigmoid, precise_gelu, swish, gelu) are covered by
 * {@link #approximateOneDnnTransformRuns} (the ordinary grid) and {@link #approximateOneDnnTransformRunsOutsideItsDomain}
 * (the edge grid). The rows that still carry a hand-written helper are held to the same values, which is the parity
 * those helpers must keep when they are converted.
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class DerivedDelegationHelperParityTest {

    /**
     * The FLOAT32 rounding unit of the closed-form references' own error models (the attention and batchnorm
     * oracles below). No lane or delegation comparison against native uses it.
     */
    private static final double FLOAT_EPSILON = Math.ulp(1.0f);

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static boolean oneDnnCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ONEDNN");
    }

    private static INDArray input(DataType type, long[] shape, String op) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            // Products stay near 1 so a long reduce_prod neither overflows nor flushes to zero.
            values[i] = op.equals("reduce_prod") ? 1.0 + ((i % 7) - 3) * 0.01 : ((i * 37) % 101) / 17.0 - 2.9;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray reduce(String op, boolean helpers, INDArray x, int[] axes, boolean keepDims) {
        return withHelpers(helpers, () -> {
            INDArray axesArray = axes.length == 0 ? Nd4j.empty(DataType.INT) : Nd4j.createFromArray(axes);
            DynamicCustomOp reduce = DynamicCustomOp.builder(op)
                    .addInputs(x, axesArray)
                    .addBooleanArguments(keepDims)
                    .build();
            return Nd4j.exec(reduce)[0].dup();
        });
    }

    /**
     * Runs {@code body} with native op timing and returns whether a oneDNN-engine helper executed for {@code op}
     * (engine-specific: an MLIR helper running the same op is not the derived oneDNN row).
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ONEDNN, body);
    }

    static Stream<Arguments> cases() {
        List<Arguments> out = new ArrayList<>();
        long[] rank2 = {6, 9};
        long[] rank3 = {3, 4, 16};
        long[] rank4 = {2, 3, 4, 5};
        long[] rank1 = {33};
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_prod"}) {
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{0, 1}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{1, 2}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{0, 3}, true, true));
            // oneDNN's reduction is rank-generic for every algorithm, mean included.
            out.add(Arguments.of(op, DataType.FLOAT, rank3, new int[]{1}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank1, new int[]{0}, true, true));
            // oneDNN computes no DOUBLE reduction, so the row is not registered for DOUBLE.
            out.add(Arguments.of(op, DataType.DOUBLE, rank2, new int[]{1}, true, false));
            // keepDims=false is the keepDims=true result with the reduced unit axes dropped.
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, false, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{1, 2}, false, true));
            // Every reduced axis has extent 1, so the result is the input. dnnl::reduction has no such
            // form ("doesn't support identity operation"); the row runs it as oneDNN's copy.
            out.add(Arguments.of(op, DataType.FLOAT, new long[]{1, 9}, new int[]{0}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, new long[]{1, 9}, new int[]{0}, false, true));
            out.add(Arguments.of(op, DataType.FLOAT, new long[]{3, 1, 16}, new int[]{1}, false, true));
            out.add(Arguments.of(op, DataType.FLOAT, new long[]{1, 1, 5}, new int[]{0, 1}, true, true));
            // reduce_mean keeps TF noop-on-empty-axes (emptyAxesIsIdentity=true -> input unchanged, declined by
            // oneDNN); reduce_sum and reduce_prod treat an empty axes tensor as "reduce all dimensions" at the
            // native level (emptyAxesIsIdentity=false -> full-tensor reduction, admitted by oneDNN).
            boolean emptyAxesAdmitted = !op.equals("reduce_mean");
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[0], true, emptyAxesAdmitted));
        }
        // No oneDNN mapping for MAX: its NaN handling differs from native.
        out.add(Arguments.of("reduce_max", DataType.FLOAT, rank2, new int[]{1}, true, false));
        return out.stream();
    }

    private static INDArray[] moments(boolean helpers, INDArray x, int[] axes) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp moments = DynamicCustomOp.builder("moments")
                    .addInputs(x, Nd4j.createFromArray(axes))
                    .addBooleanArguments(true)
                    .build();
            INDArray[] out = Nd4j.exec(moments);
            return new INDArray[]{out[0].dup(), out[1].dup()};
        });
    }

    /**
     * moments' central region is the mean's REDUCE/1 alone, but an eager helper replaces the whole op: a derived
     * helper that resolved only that region would leave the variance unwritten. No derived helper may take it.
     */
    @Test
    void derivedHelperNeverTakesAMultiOutputOpItCoversOnlyPartly() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{6, 9}, "moments");
        int[] axes = {1};
        INDArray[] nativeOut = moments(false, x, axes);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan("moments", () -> helperOut[0] = moments(true, x, axes));
        assertFalse(ran, "a helper ran for moments, whose variance no derived REDUCE/1 call writes");
        assertArrayEquals(nativeOut[0].data().asFloat(), helperOut[0][0].data().asFloat(), "moments mean");
        assertArrayEquals(nativeOut[1].data().asFloat(), helperOut[0][1].data().asFloat(), "moments variance");
    }

    @ParameterizedTest(name = "{0} {1} shape={2} axes={3} keepDims={4} admitted={5}")
    @MethodSource("cases")
    void derivedOneDnnReduceMatchesNative(String op, DataType type, long[] shape, int[] axes, boolean keepDims,
                                          boolean admitted) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(type, shape, op);
        String what = op + " " + type + " " + Arrays.toString(shape) + " axes=" + Arrays.toString(axes)
                + " keepDims=" + keepDims;

        INDArray nativeOut = reduce(op, false, x, axes, keepDims);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, axes, keepDims));

        boolean expectRan = admitted && oneDnnCompiledIn();
        assertEquals(expectRan, ran, what + ": derived oneDNN helper " + (expectRan ? "never ran" : "ran")
                + " (HAVE_ONEDNN=" + oneDnnCompiledIn() + ")");
        if (!ran) {
            KernelCatalogComparison.assertBitExact(what, nativeOut, helperOut[0]);
            return;
        }
        // An eager vendor folds a reduction in its own order (FoldUlpBounds.h: an eager helper's fold order is
        // VENDOR), so it owes native the bits only where the inventory says both orders are the framework's, and is
        // otherwise held to the fold envelope ceiling(n) * M, as CudnnDerivedDelegationParityTest's reductions are.
        long[] dims;
        long n = 1;
        if (axes.length == 0) {
            dims = new long[shape.length];
            for (int i = 0; i < shape.length; i++) {
                dims[i] = i;
                n *= shape[i];
            }
        } else {
            dims = new long[axes.length];
            for (int i = 0; i < axes.length; i++) {
                dims[i] = axes[i];
                n *= shape[axes[i]];
            }
        }
        FoldUlp.Family family;
        INDArray magnitude;
        switch (op) {
            case "reduce_sum":
                family = FoldUlp.Family.SUM;
                magnitude = FoldMagnitude.absSum(x, keepDims, dims);
                break;
            case "reduce_mean":
                family = FoldUlp.Family.MEAN;
                magnitude = FoldMagnitude.absMean(x, keepDims, dims);
                break;
            case "reduce_prod":
                family = FoldUlp.Family.PROD;
                magnitude = FoldMagnitude.absProduct(x, keepDims, dims);
                break;
            case "reduce_norm1":
                family = FoldUlp.Family.NORM1;
                magnitude = FoldMagnitude.absSum(x, keepDims, dims);
                break;
            case "reduce_norm2":
                family = FoldUlp.Family.NORM2;
                magnitude = FoldMagnitude.l2Norm(x, keepDims, dims);
                break;
            default:
                throw new IllegalArgumentException(what + ": no fold family for " + op);
        }
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), family, what, nativeOut, helperOut[0],
                magnitude, n, 0.0);
    }

    /** The inventory's engine of the oneDNN eager helpers: the CONTRACTION_HELPER_ENGINE alias of the "oneDNN" device. */
    private static String oneDnnFoldEngine() {
        String engine = ContractionUlp.helperEngine("oneDNN", ContractionUlp.inventoryReport());
        assertNotNull(engine, "the catalog inventory carries no CONTRACTION_HELPER_ENGINE alias for oneDNN");
        return engine;
    }

    /**
     * The eager-delegation census (kernelSpecCatalogReport's COVERAGE_DELEGATION_EAGER lines, keyed by the
     * backend's device engine and the row) states every row a vendor table resolves and whether the derived helper
     * or a hand-written one serves it: the oneDNN reductions, relu, lrelu, sigmoid, tanh and prelu are derived (no
     * hand-written oneDNN activation helper remains), reduce_max and cosh have no mapping at all (reduce_max's NaN
     * propagation is a different result, not a rounding difference, and cosh's five-primitive composition is not one
     * ELEMENTWISE/1 entry either), and exp/mish/logsigmoid/precise_gelu/swish/gelu are derived too -- through the
     * legacy-keyed bridge (DerivedDelegationLegacyHelper, ADR-0155 Section 9 item 3), since every one of them
     * reaches oneDNN only through a TRANSFORM_STRICT legacy call, never a canonical descriptorHash lookup.
     * Registration records these as DERIVED; every vendor row is always admitted at resolve(), so the census does not
     * depend on which test ran before it.
     */
    /** Census key prefix for the oneDNN delegation backend: its device engine (onednnOps.cpp oneDnnDeviceProfile). */
    private static final String ONEDNN_CENSUS = "oneDNN ";

    /**
     * Every row eagerDelegationCensusStatesDerivedAndHandWrittenRows states a census answer for, DERIVED or
     * absent. Each must be a registered row name: the row sweep rejects an unregistered name or an alias.
     */
    private static final String[] CENSUS_ROWS = {
            "reduce_sum", "reduce_mean", "reduce_prod", "relu", "lrelu", "lrn", "resize_nearest_neighbor",
            "split", "split_v", "unstack", "squeeze", "flatten", "flatten_2d", "transpose", "permute", "concat",
            "conv2d", "conv2d_bp", "conv3dnew", "conv3dnew_bp", "depthwise_conv2d", "depthwise_conv2d_bp",
            "deconv2d", "deconv2d_bp", "deconv3d", "deconv3d_bp", "deconv2d_tf",
            "square", "cube", "transform_strict/Erf", "transform_strict/Erfc", "selu", "xw_plus_b",
            "selu_bp", "prelu", "axpy", "squaredsubtract", "transform_float/RSqrt", "sconv2d", "xw_plus_b_bp",
            "mergeadd",
            "flash_attention", "sliding_window_attention", "dot_product_attention", "dot_product_attention_v2",
            "transform_strict/Exp", "transform_strict/Mish", "transform_strict/LogSigmoid",
            "transform_strict/PreciseGELU", "transform_strict/Swish", "transform_strict/GELU",
            "transform_strict/SoftPlus", "reduce_max",
            "sigmoid", "tanh", "transform_strict/Cosh"};

    /**
     * The eager-delegation census of the named rows as "engine row" to DERIVED or HAND_WRITTEN. Read from the
     * row sweep (kernelSpecRowSweepReport), which renders the same COVERAGE_DELEGATION_EAGER lines for the named
     * rows alone. The full catalog report re-renders every row's lane and reference cells, about half an hour
     * cold, to answer a question about a few rows.
     */
    private static Map<String, String> eagerCensusStates(String... rows) {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(String.join(",", rows));
        assertFalse(report.startsWith("ROW_SWEEP_ERROR"), report);
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(report);
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        return states;
    }

    @Test
    void eagerDelegationCensusStatesDerivedAndHandWrittenRows() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "the oneDNN eager census needs HAVE_ONEDNN");
        Map<String, String> states = eagerCensusStates(CENSUS_ROWS);
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_prod", "relu", "lrelu", "lrn"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // ADR-0159 Section 3e-2: mkldnn/resize.cpp is deleted, so the RESAMPLE/1 row it shadowed registers.
        assertEquals("DERIVED", states.get(ONEDNN_CENSUS + "resize_nearest_neighbor"),
                "resize_nearest_neighbor: " + states);
        // ADR-0159 §3k: mkldnn/split.cpp's hand PLATFORM_IMPL(split|split_v) helpers are
        // retired (they shadowed the LAYOUT/1 reorder_split/reorder_split_v rows), and the three
        // split-like rows take their output count from the central LAYOUT decode instead of declining
        // on the descriptor's declared -1. HAND_WRITTEN here means a hand helper crept back.
        for (String op : new String[]{"split", "split_v", "unstack"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // Same pass: mkldnn/reshape.cpp (squeeze, flatten, flatten_2d), transpose.cpp (transpose, permute)
        // and concat.cpp are retired, so their reorder_* LAYOUT/1 rows register.
        for (String op : new String[]{"squeeze", "flatten", "flatten_2d", "transpose", "permute", "concat"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // ADR-0159 Section 3a: conv2d.cpp, conv3d.cpp, depthwiseConv2d.cpp,
        // deconv2d.cpp, deconv3d.cpp and deconv2d_tf.cpp are deleted -- their (op, engine, dtype)
        // combinations are onednnConvolution.cpp CONVOLUTION/1 rows now, so
        // registerDerivedDelegationHelpers no longer finds a hand-written helper occupying the
        // (descriptorHash, engine) slot and registers the derived row instead. A regression here
        // (HAND_WRITTEN or absent) means a hand file crept back, or the row stopped resolving and
        // the op silently fell back to native with no central epilogue fusion.
        for (String op : new String[]{"conv2d", "conv2d_bp", "conv3dnew", "conv3dnew_bp", "depthwise_conv2d",
                "depthwise_conv2d_bp", "deconv2d", "deconv2d_bp", "deconv3d", "deconv3d_bp", "deconv2d_tf"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // ADR-0159 Section 3a: square and cube are now the shared
        // buildIntegerPowMultiply primitive (onednnPrimitives.cpp) instead of a dedicated
        // eltwise_square row / a hand PLATFORM_IMPL(cube, ...); erf/erfc are the VML-backed
        // OneDnnVmlErfPrimitive; xw_plus_b is the plain OneDnnMatmulPrimitive CONTRACT/1
        // row now that the central contract_presentation fold covers its rank>2 case.
        // erf and erfc are aliases of the legacy rows transform_strict/Erf and transform_strict/Erfc: the census
        // names a row, never an alias.
        for (String op : new String[]{"square", "cube", "transform_strict/Erf", "transform_strict/Erfc",
                "xw_plus_b"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // ADR-0184: a vendor row is ONE vendor op. dnnl has no selu algorithm (selu would be eltwise_elu with a
        // trailing eltwise_linear, selu_bp eltwise_backward then eltwise_linear over an intermediate); axpy,
        // squared_difference and rsqrt are several dnnl primitives chained over one output, and the multi-call
        // compositions (sconv2d, xw_plus_b_bp, mergeadd) are removed from
        // delegation: none is in the eager census, and each op runs natively. Attention is not a vendor op
        // either: oneDNN's SDPA is a partition of MatMul / scale / mask / SoftMax / MatMul that the Graph lane
        // fuses as a lowering rule, so no eager attention row exists (flash_attention, sliding_window_attention,
        // dot_product_attention and dot_product_attention_v2 run natively).
        // rsqrt is an alias of the legacy row transform_float/RSqrt; squared_difference's row is squaredsubtract.
        for (String op : new String[]{"selu", "selu_bp", "axpy", "squaredsubtract", "transform_float/RSqrt", "sconv2d",
                "xw_plus_b_bp", "mergeadd", "flash_attention", "sliding_window_attention", "dot_product_attention",
                "dot_product_attention_v2"})
            assertNull(states.get(ONEDNN_CENSUS + op), op + " has no oneDNN row: " + states);
        // Legacy rows are named <family>/<functor> (KernelSpecOpTable.cpp legacyRow), not by their op alias.
        for (String functor : new String[]{"Exp", "Mish", "LogSigmoid", "PreciseGELU", "Swish", "GELU", "SoftPlus"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + "transform_strict/" + functor), functor + ": " + states);
        assertNull(states.get(ONEDNN_CENSUS + "reduce_max"), "reduce_max has no oneDNN mapping: " + states);
        // sigmoid and tanh are declarable rows (transform_strict/Sigmoid and /Tanh are legacy alias tuples of
        // them, not row names) served by oneDnnOps()'s eltwise_logistic and eltwise_tanh rows; prelu is the
        // single dnnl::prelu_forward primitive (OneDnnPreluPrimitive).
        for (String op : new String[]{"sigmoid", "tanh", "prelu"})
            assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), op + ": " + states);
        // cosh is an alias of the legacy row transform_strict/Cosh.
        assertNull(states.get(ONEDNN_CENSUS + "transform_strict/Cosh"), "cosh has no oneDNN mapping: " + states);
    }

    // ───────────────────────── lrn: NORM/1 LOCAL_RESPONSE (ADR-0159) ─────────────────────────
    //
    // lrn's own PLATFORM_IMPL(lrn, ENGINE_ONEDNN) (mkldnn/lrn.cpp) predates this pass and is UNCHANGED: it
    // serves eager (non-DSP) execution as a hand-written helper keyed on the op's own descriptorHash. The
    // new work here is a SEPARATE composed-backend row (lrnRegionMapping / OneDnnLrnPrimitive,
    // onednnPrimitives.h/.cpp, onednnOps.cpp's normMappings()) reached through the SAME eager
    // registerDelegationBackendProvider path these tests already exercise for relu/reduce_sum. The census
    // above reports "lrn" DERIVED (not HAND_WRITTEN), which registerDerivedDelegationHelpers would refuse
    // to record if the hand file's PLATFORM_IMPL still occupied that (descriptorHash, engine) slot --
    // confirming these assertions exercise the new NORM/1 row, not the pre-existing hand file.
    //
    // lrnRegionMapping declares approximateTranscendental (the vendor's pow(f_i, -beta) is a few ulp from
    // native's libm), so its accuracy is the row's declared delegation bound, as for every other approximate
    // row in this file (silu / exp / mish / log_sigmoid / precise_gelu / swish / gelu above).

    private static INDArray lrnInput(DataType type, long[] shape) {
        return input(type, shape, "lrn");
    }

    private static INDArray lrn(boolean helpers, INDArray x, int depthBefore, int depthAfter, double bias,
                                double alpha, double beta) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("lrn")
                    .addInputs(x)
                    .addFloatingPointArguments(bias, alpha, beta)
                    .addIntegerArguments(depthBefore, depthAfter)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    /** depth_radius 1/2/5, each with a channel count that is NOT a multiple of its window (2*depth+1). */
    static Stream<Arguments> lrnSymmetricCases() {
        return Stream.of(
                Arguments.of(1, 10L),   // window 3,  10 % 3  = 1
                Arguments.of(2, 11L),   // window 5,  11 % 5  = 1
                Arguments.of(5, 13L));  // window 11, 13 % 11 = 2
    }

    @ParameterizedTest(name = "lrn depth={0} channels={1} runs within bound")
    @MethodSource("lrnSymmetricCases")
    void oneDnnLrnRunsWithinBound(int depth, long channels) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = lrnInput(DataType.FLOAT, new long[]{1, 2, 2, channels});
        String what = "lrn depth=" + depth + " channels=" + channels;

        INDArray nativeOut = lrn(false, x, depth, depth, 2.0, 1e-4, 0.75);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan("lrn", () -> helperOut[0] = lrn(true, x, depth, depth, 2.0, 1e-4, 0.75)),
                what + ": the derived oneDNN LRN helper did not run");
        // lrn is an LRN fold oneDNN orders itself: held to the fold envelope ceiling(window, beta) * |result|.
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), FoldUlp.Family.LRN, what, nativeOut,
                helperOut[0], FoldMagnitude.magnitudeOfResult(nativeOut), 2 * depth + 1, 0.75);
    }

    /** depthAfter != depthBefore (asymmetric window): oneDNN's lrn_across_channels has no such form. */
    @Test
    void oneDnnLrnAsymmetricWindowDeclines() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = lrnInput(DataType.FLOAT, new long[]{1, 2, 2, 10});
        String what = "lrn depthBefore=1 depthAfter=2 (asymmetric)";

        INDArray nativeOut = lrn(false, x, 1, 2, 2.0, 1e-4, 0.75);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn", () -> helperOut[0] = lrn(true, x, 1, 2, 2.0, 1e-4, 0.75));
        assertFalse(ran, what + ": the derived oneDNN LRN helper ran for an asymmetric window");
        float[] e = nativeOut.data().asFloat();
        float[] a = helperOut[0].data().asFloat();
        for (int i = 0; i < e.length; i++)
            assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]), what + " @ " + i);
    }

    private static INDArray lrnSingleDepth(boolean helpers, INDArray x, int depth, double bias, double alpha,
                                           double beta) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("lrn")
                    .addInputs(x)
                    .addFloatingPointArguments(bias, alpha, beta)
                    .addIntegerArguments(depth)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    /**
     * helpers/lrn.h reads INT_ARG(1) (depthAfter) as INT_ARG(0) (depthBefore) when only one integer is passed, so
     * {@code {d}} is the symmetric window {@code {d, d}}. Every case above passes both depths; the retired C++ case of
     * MklDnnTests.cpp (lrn_asymmetric_window_rejected_by_helper) passed {@code {2}} alone, and the oneDNN row must admit
     * that form exactly like the explicit pair: same declared bound. CPU backend and the oneDNN
     * engine are stated explicitly (assumeTrue, helperRan, the "oneDNN" vendor engine of the bound).
     */
    @ParameterizedTest(name = "lrn one INT arg depth={0} channels={1} is the symmetric window")
    @MethodSource("lrnSymmetricCases")
    void oneDnnLrnSingleIntArgIsTheSymmetricWindow(int depth, long channels) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = lrnInput(DataType.FLOAT, new long[]{1, 2, 2, channels});
        String what = "lrn depth=" + depth + " (one INT arg) channels=" + channels;

        INDArray nativeOut = lrnSingleDepth(false, x, depth, 2.0, 1e-4, 0.75);
        // native reads {d} as {d, d}: the explicit pair gives the same bits
        KernelCatalogComparison.assertBitExact(what + ": native {d} vs {d, d}",
                lrn(false, x, depth, depth, 2.0, 1e-4, 0.75), nativeOut);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan("lrn", () -> helperOut[0] = lrnSingleDepth(true, x, depth, 2.0, 1e-4, 0.75)),
                what + ": the derived oneDNN LRN helper did not run for the single-INT-arg window");
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), FoldUlp.Family.LRN, what, nativeOut,
                helperOut[0], FoldMagnitude.magnitudeOfResult(nativeOut), 2 * depth + 1, 0.75);
    }

    /**
     * Edge classes (NaN, signed zeros, infinities, subnormals, bound ties, the exp clamp and the sigmoid tails), followed
     * by an ordinary sweep. Every oneDNN row runs on this grid.
     */
    private static INDArray activationInput(DataType type) {
        List<Double> values = new ArrayList<>(Arrays.asList(
                Double.NaN, -Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                (double) Float.MIN_VALUE, (double) -Float.MIN_VALUE, 1e-40, -1e-40,
                (double) Float.MIN_NORMAL, (double) -Float.MIN_NORMAL,
                1.0, -1.0, 6.0, -6.0, 2.5, -1.5, 0.5, -0.5,
                -51.0, -51.5, -88.0, -88.5, -90.0, 87.0, 89.0, 100.0, -100.0, 1e30, -1e30));
        for (int i = 0; i < 97; i++) values.add(((i * 37) % 97) / 8.0 - 6.0);
        double[] raw = values.stream().mapToDouble(Double::doubleValue).toArray();
        return Nd4j.createFromArray(raw).castTo(type);
    }

    /**
     * The input grid of the approximate activation {@code op}, restricted to the multiples of 0.125 between -6 and 6 that
     * {@link #approximateDomainInput} draws from: mish (MISH) takes x >= 0, precise_gelu (GELU_TANH) takes
     * 0 <= x < 1e4, log_sigmoid (LOG_SIGMOID) takes -87 < x <= 0.34, and silu, swish (SILU, GELU_SIGMOID and SWISH at
     * any beta used here), gelu and exp take the whole sweep (x > -87 or x > -51, and -87 < x < 88).
     */
    private static DoublePredicate approximateDomain(String op) {
        switch (op) {
            case "mish":
            case "precise_gelu":
                return v -> v >= 0.0;
            case "log_sigmoid":
                return v -> v <= 0.25;
            default:
                return v -> true;
        }
    }

    /** The ordinary sweep of {@link #activationInput} (multiples of 0.125 from -6 to 6, zero included) that {@code inDomain} admits. */
    private static INDArray approximateDomainInput(DoublePredicate inDomain) {
        List<Float> values = new ArrayList<>();
        for (int i = 0; i < 97; i++) {
            double v = ((i * 37) % 97) / 8.0 - 6.0;
            if (inDomain.test(v)) values.add((float) v);
        }
        float[] raw = new float[values.size()];
        for (int i = 0; i < raw.length; i++) raw[i] = values.get(i);
        return Nd4j.createFromArray(raw);
    }

    private static INDArray activation(String op, double[] tArgs, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder(op)
                    .addInputs(x)
                    .addFloatingPointArguments(Arrays.stream(tArgs).boxed().toArray(Double[]::new))
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    static Stream<Arguments> activationCases() {
        return Stream.of(
                // silu, sigmoid and tanh run on oneDNN for FLOAT and are held to their rows' declared bounds by
                // canonicalActivationRunsWithinItsBound, not to value parity here. oneDNN computes no DOUBLE
                // eltwise, so none of the three rows is registered for DOUBLE and native runs (false = never ran).
                Arguments.of("silu", new double[0], DataType.DOUBLE, false),
                Arguments.of("sigmoid", new double[0], DataType.DOUBLE, false),
                Arguments.of("tanh", new double[0], DataType.DOUBLE, false),
                // Exact rows: values over the whole edge grid (null = admission is not asserted).
                Arguments.of("relu", new double[]{0.0}, DataType.FLOAT, null),
                Arguments.of("relu6", new double[]{0.0}, DataType.FLOAT, null),
                Arguments.of("lrelu", new double[]{0.01}, DataType.FLOAT, null),
                Arguments.of("hardtanh", new double[0], DataType.FLOAT, null),
                Arguments.of("clipbyvalue", new double[]{-1.5, 2.5}, DataType.FLOAT, null),
                Arguments.of("clipbyvalue", new double[]{0.0, 6.0}, DataType.FLOAT, null));
    }

    @ParameterizedTest(name = "{0} tArgs={1} {2} derivedAdmitted={3}")
    @MethodSource("activationCases")
    void derivedOneDnnElementwiseMatchesNative(String op, double[] tArgs, DataType type, Boolean derivedAdmitted) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        String what = op + " tArgs=" + Arrays.toString(tArgs) + " " + type;

        INDArray nativeOut = activation(op, tArgs, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = activation(op, tArgs, true, x));
        if (derivedAdmitted != null) {
            boolean expectRan = derivedAdmitted && oneDnnCompiledIn();
            assertEquals(expectRan, ran, what + ": derived oneDNN ELEMENTWISE helper "
                    + (expectRan ? "never ran" : "ran") + " (HAVE_ONEDNN=" + oneDnnCompiledIn() + ")");
        }

        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype mismatch");
        double[] in = x.castTo(DataType.DOUBLE).data().asDouble();
        // Widening FLOAT to DOUBLE is exact and keeps zero signs, so one comparison serves both storage types.
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        // The row runs as the vendor op: its declared edges (VendorEdgeContract), at the call's own clamp bounds or
        // alpha, are set aside first.
        INDArray[] inputs = {x};
        double[] a = KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", op, what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp(op, type, tArgs, inputs), nativeOut, helperOut[0],
                        null)
                .castTo(DataType.DOUBLE).data().asDouble();
        // IEEE 754 leaves a NaN result's sign and payload unspecified, and the sign of a zero result is a vendor
        // convention: both are reported differences. Every other element must be native's value exactly.
        StringBuilder differences = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            boolean bothNaN = Double.isNaN(e[i]) && Double.isNaN(a[i]);
            assertTrue(bothNaN || e[i] == a[i],
                    what + " @ " + i + " x=" + in[i] + ": native=" + e[i] + " helper=" + a[i]);
            if (Double.doubleToRawLongBits(e[i]) != Double.doubleToRawLongBits(a[i]))
                differences.append("\n  x=").append(in[i]).append(" native=").append(e[i])
                        .append(" oneDNN=").append(a[i]);
        }
        if (differences.length() > 0)
            System.out.println("REPORTED_DIFFERENCE oneDNN " + what + ":" + differences);
    }

    private static INDArray clampFamily(String op, double[] tArgs, boolean helpers, INDArray... inputs) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder(op)
                    .addInputs(inputs)
                    .addFloatingPointArguments(Arrays.stream(tArgs).boxed().toArray(Double[]::new))
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    static Stream<Arguments> clampFamilyCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            out.add(Arguments.of("relu", new double[]{0.0}, false, type));
            // relu(x, t) = max(x, t): a threshold other than +0 is the one-sided clamp [t, +inf] on oneDNN's
            // eltwise_clip (-0.0 included: its ties and negatives return -0, which clampFixup recomputes).
            out.add(Arguments.of("relu", new double[]{-1.5}, false, type));
            out.add(Arguments.of("relu", new double[]{0.5}, false, type));
            out.add(Arguments.of("relu", new double[]{-0.0}, false, type));
            out.add(Arguments.of("relu6", new double[]{0.0}, false, type));
            out.add(Arguments.of("hardtanh", new double[0], false, type));
            out.add(Arguments.of("clipbyvalue", new double[]{-1.5, 2.5}, false, type));
            out.add(Arguments.of("clipbyvalue", new double[]{0.0, 6.0}, false, type));
            out.add(Arguments.of("relu_bp", new double[0], true, type));
            out.add(Arguments.of("relu6_bp", new double[0], true, type));
            out.add(Arguments.of("hardtanh_bp", new double[0], true, type));
        }
        return out.stream();
    }

    /**
     * The clamp family (relu, relu6, hardtanh, clipbyvalue and the relu / relu6 / hardtanh gradients) runs on oneDNN's
     * eltwise_relu / eltwise_clip and their eltwise_backward as the vendor op, whose NaN pick and +-0 tie are the
     * vendor's own convention, declared on their rows (onednnOps.cpp; VendorEdgeContract sets them aside at the
     * call's own bounds). Every element outside a declared edge gives native's value: NaN wherever native gives NaN
     * (its sign and payload are reported) and native's exact value everywhere else -- the clip bound, a zero
     * gradient. FLOAT must run on oneDNN whenever it is compiled in; HALF and BFLOAT16 run where this
     * CPU's ISA computes them, and must match native either way. dLdz carries the same edge classes as x in the
     * opposite order, so every NaN / infinite / subnormal gradient meets every class of x.
     */
    @ParameterizedTest(name = "{0} tArgs={1} {3}")
    @MethodSource("clampFamilyCases")
    void clampFamilyNaNThroughOneDnnEqualsNative(String op, double[] tArgs, boolean gradient, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput(type);
        double[] in = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] reversed = new double[in.length];
        for (int i = 0; i < reversed.length; i++) reversed[i] = in[in.length - 1 - i];
        INDArray gradO = Nd4j.createFromArray(reversed).castTo(type);
        INDArray[] inputs = gradient ? new INDArray[]{x, gradO} : new INDArray[]{x};
        String what = op + " tArgs=" + Arrays.toString(tArgs) + " " + type;

        INDArray nativeOut = clampFamily(op, tArgs, false, inputs);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = clampFamily(op, tArgs, true, inputs));
        if (type == DataType.FLOAT && oneDnnCompiledIn())
            assertTrue(ran, what + ": the oneDNN eltwise helper did not run");
        System.out.println("oneDNN clamp family " + what + ": helper ran=" + ran);

        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype mismatch");
        double[] dz = gradO.castTo(DataType.DOUBLE).data().asDouble();
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", op, what, inputs,
                        VendorEdgeContract.CallParams.ofDeclarableOp(op, type, tArgs, inputs), nativeOut, helperOut[0],
                        null)
                .castTo(DataType.DOUBLE).data().asDouble();
        StringBuilder differences = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            String where = what + " @ " + i + " x=" + in[i] + (gradient ? " dLdz=" + dz[i] : "");
            assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), where + ": native=" + e[i] + " helper=" + a[i]);
            assertTrue(Double.isNaN(e[i]) || e[i] == a[i], where + ": native=" + e[i] + " helper=" + a[i]);
            if (Double.doubleToRawLongBits(e[i]) != Double.doubleToRawLongBits(a[i]))
                differences.append("\n  ").append(where).append(" native=").append(e[i]).append(" oneDNN=").append(a[i]);
        }
        if (differences.length() > 0)
            System.out.println("REPORTED_DIFFERENCE oneDNN " + what + ":" + differences);
    }

    static Stream<Arguments> inPlaceEltwiseCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            out.add(Arguments.of("relu", new double[]{0.0}, type));
            out.add(Arguments.of("relu6", new double[]{0.0}, type));
            out.add(Arguments.of("clipbyvalue", new double[]{-1.5, 2.5}, type));
        }
        return out.stream();
    }

    /**
     * The exact in-place alias (x == z, one buffer, one packed layout) is admitted by
     * kernelspec::packedOperandsDisjointOrIdentical (DelegationBackend.h, ADR-0201 DWU-1.2): oneDNN's eltwise reads
     * each element before it writes it. An in-place call through oneDNN must therefore equal the out-of-place native
     * result bit for bit (NaN for NaN) on the full edge grid outside the row's declared edges, which read the
     * pre-call operand.
     */
    @ParameterizedTest(name = "{0} tArgs={1} {2} in place")
    @MethodSource("inPlaceEltwiseCases")
    void eltwiseInPlaceThroughOneDnnEqualsNative(String op, double[] tArgs, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        String what = op + " tArgs=" + Arrays.toString(tArgs) + " " + type + " in place";
        INDArray nativeOut = clampFamily(op, tArgs, false, activationInput(type));
        INDArray x = activationInput(type);
        Double[] boxed = Arrays.stream(tArgs).boxed().toArray(Double[]::new);
        boolean ran = helperRan(op, () -> withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder(op)
                .addInputs(x).addOutputs(x).addFloatingPointArguments(boxed).build())));
        if (type == DataType.FLOAT && oneDnnCompiledIn())
            assertTrue(ran, what + ": the oneDNN eltwise helper did not run on the exact in-place alias");
        INDArray[] inputs = {activationInput(type)};
        assertInPlaceEqualsNative(what, nativeOut, KernelCatalogComparison.withDeclaredVendorEdges("oneDNN", op, what,
                inputs, VendorEdgeContract.CallParams.ofDeclarableOp(op, type, tArgs, inputs), nativeOut, x, null));
    }

    private static void assertInPlaceEqualsNative(String what, INDArray nativeOut, INDArray inPlace) {
        assertArrayEquals(nativeOut.shape(), inPlace.shape(), what + ": shape mismatch");
        assertEquals(nativeOut.dataType(), inPlace.dataType(), what + ": dtype mismatch");
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = inPlace.castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            String where = what + " @ " + i + ": native=" + e[i] + " in-place helper=" + a[i];
            assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), where);
            if (!Double.isNaN(e[i]))
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]), where);
        }
    }

    static Stream<Arguments> tanhSaturationCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            out.add(Arguments.of("tanh", false, type));
            out.add(Arguments.of("tanh_bp", true, type));
        }
        return out.stream();
    }

    /**
     * tanh / tanh_bp on oneDNN's eltwise_tanh rows, exact-only (onednnPrimitives.cpp tanhFixup / tanhBpFixup): the
     * vendor result stands only at |x| >= 10 and the infinities, where both sides are exactly +-1 (forward) or dLdz
     * times zero, dLdz's signed zero (gradient, dLdz usable). Every other element -- NaN, the injector's tiny-|x|
     * identity band (4e-4), its polynomial band (0.5, +-9.5) -- is recomputed natively, so the helper equals native
     * bit for bit (NaN for NaN) at every storage type. dLdz is x's cells reversed: x = +-10 meets an infinite dLdz
     * (native) and x = +-inf a finite one (vendor). FLOAT runs on oneDNN whenever it is compiled in; HALF and
     * BFLOAT16 run where this CPU's ISA computes them, and match native either way.
     */
    @ParameterizedTest(name = "{0} {2}")
    @MethodSource("tanhSaturationCases")
    void tanhThroughOneDnnEqualsNative(String op, boolean gradient, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        float[] cells = {9.5f, -9.5f, 10f, -10f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN, 4e-4f,
                0.5f};
        float[] reversed = new float[cells.length];
        for (int i = 0; i < cells.length; i++) reversed[i] = cells[cells.length - 1 - i];
        INDArray x = Nd4j.createFromArray(cells).castTo(type);
        INDArray gradO = Nd4j.createFromArray(reversed).castTo(type);
        INDArray[] inputs = gradient ? new INDArray[]{x, gradO} : new INDArray[]{x};
        String what = op + " " + type;

        INDArray nativeOut = clampFamily(op, new double[0], false, inputs);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = clampFamily(op, new double[0], true, inputs));
        if (type == DataType.FLOAT && oneDnnCompiledIn())
            assertTrue(ran, what + ": the oneDNN eltwise helper did not run");
        System.out.println("oneDNN tanh " + what + ": helper ran=" + ran);

        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype mismatch");
        double[] in = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] dz = gradO.castTo(DataType.DOUBLE).data().asDouble();
        // Widening to DOUBLE is exact and keeps zero signs.
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            String where = what + " @ " + i + " x=" + in[i] + (gradient ? " dLdz=" + dz[i] : "") + ": native=" + e[i]
                    + " helper=" + a[i];
            assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), where);
            if (!Double.isNaN(e[i]))
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]), where);
        }
    }

    /** The activation rows a oneDNN matmul region may carry (onednnEpilogueProfile), with the member each classifies as. */
    static Stream<Arguments> contractEpilogueCases() {
        String[][] rows = {{"sigmoid", "SIGMOID"}, {"silu", "SILU"}, {"transform_strict/GELU", "GELU_SIGMOID"},
                {"tanh", "TANH"}, {"transform_strict/PreciseGELU", "GELU_TANH"}, {"relu", "RELU"},
                {"relu6", "CLAMP"}, {"lrelu", "LEAKY_RELU"}};
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
            for (String[] row : rows)
                out.add(Arguments.of(row[0], row[1], type));
        return out.stream();
    }

    /**
     * The oneDNN matmul with an activation member of its own region (CONTRACT_EPILOGUE/1, bias then activation), a
     * call no registered row produces: the native producer (kernelSpecDelegationEpilogueProbeReport) builds
     * xw_plus_b's region with the activation row's own body over its stored result as an unregistered row and runs
     * it through the registered derived oneDNN xw_plus_b delegation, x the edge grid as an [n, 1] column, w = [[1]],
     * b = [-0] (x + (-0) = x for every x, -0 included), so the contraction is exact and the activation alone meets
     * the edge values. OneDnnMatmulPrimitive runs the activation unfused over its stored result through the
     * standalone eltwise, with that row's native fix-up where its edges are not yet declared, so the result equals
     * native (xw_plus_b, then the activation's op) through the activation row's declared edges and bound on every
     * element. The call must carry the bias and the
     * activation as members.
     *
     * <p>Whether the call runs is predicted, never tolerated: CONTRACT_EPILOGUE/1 is registered over
     * {@code kernelspec::oneDnnIsaHalfTypes({FLOAT32})} (onednnOps.cpp matmulEpilogueRows, mkldnnUtils.cpp
     * onednnEpilogueProfile's storage), i.e. where {@code oneDnnIsaComputesAt(dtype, DATA_TYPE, effective ISA)}
     * holds. The probe evaluates that predicate natively and states it as {@code expected=0|1} on its verdict line;
     * the call must run exactly where it is 1 and report NOT_COMPUTED exactly where it is 0, so a registration that
     * silently drops a storage type fails here.
     */
    @ParameterizedTest(name = "{0} {2}")
    @MethodSource("contractEpilogueCases")
    void matmulContractEpilogueThroughOneDnnEqualsNative(String activationRow, String member, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        String what = "oneDNN matmul + " + activationRow + " " + type;
        String report = Nd4j.getNativeOps().kernelSpecDelegationEpilogueProbeReport("oneDNN", activationRow,
                type.toInt());
        String[] lines = report.split("\n");
        String head = lines.length > 0 ? lines[0] : "";
        boolean ran = head.startsWith("EPILOGUE_PROBE_RUN ");
        boolean notComputed = head.startsWith("EPILOGUE_PROBE_NOT_COMPUTED ");
        assertTrue(ran || notComputed, what + ": " + report);
        Matcher expectedField = Pattern.compile(" expected=(0|1)( |$)").matcher(head);
        assertTrue(expectedField.find(), what + ": the probe stated no expected=0|1 prediction: " + head);
        boolean expected = "1".equals(expectedField.group(1));
        System.out.println("oneDNN matmul epilogue " + what + ": expected ran=" + expected + " ran=" + ran + " | "
                + head);
        assertEquals(expected, ran, what + ": the CONTRACT_EPILOGUE/1 call " + (ran ? "ran" : "was not computed")
                + " where oneDnnIsaComputesAt(" + type + ", DATA_TYPE, effective ISA) is " + expected + ": " + head);
        if (!ran) return;
        assertTrue(head.contains(",bias=1,act=" + member), what + ": the call did not carry bias and " + member
                + " as its own epilogue members: " + head);
        List<Float> x = new ArrayList<>();
        List<Float> nativeValues = new ArrayList<>();
        List<Float> vendorValues = new ArrayList<>();
        for (String line : lines) {
            if (!line.startsWith("EPILOGUE_PROBE_VALUE ")) continue;
            String[] f = line.split(" ");
            x.add(Float.intBitsToFloat(Integer.parseUnsignedInt(f[2], 16)));
            nativeValues.add(Float.intBitsToFloat(Integer.parseUnsignedInt(f[3], 16)));
            vendorValues.add(Float.intBitsToFloat(Integer.parseUnsignedInt(f[4], 16)));
        }
        assertTrue(!x.isEmpty(), what + ": the probe reported no values: " + report);
        float[] xBits = new float[x.size()];
        float[] nativeBits = new float[nativeValues.size()];
        float[] vendorBits = new float[vendorValues.size()];
        for (int i = 0; i < nativeBits.length; i++) {
            xBits[i] = x.get(i);
            nativeBits[i] = nativeValues.get(i);
            vendorBits[i] = vendorValues.get(i);
        }
        // Every value was stored at `type`, so the cast back is exact. w = [[1]] and b = [-0] make the matmul's
        // result x itself on both sides, so the activation's input is x: the activation row's own declared edges
        // read it as their INPUT0 (the region's PRE_ACTIVATION), at the row's sample parameters (relu6's [0, 6],
        // lrelu's 0.01).
        INDArray[] activationInputs = {Nd4j.createFromArray(xBits).castTo(type)};
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", activationRow, what + " edge grid x=" + x,
                activationInputs,
                VendorEdgeContract.CallParams.ofDeclarableOp(activationRow, type, new double[0], activationInputs),
                Nd4j.createFromArray(nativeBits).castTo(type), Nd4j.createFromArray(vendorBits).castTo(type));
    }

    /**
     * The canonical (non-legacy) counterpart of {@link #approximateOneDnnTransformRuns} for the declarable
     * sigmoid-family activations silu, sigmoid and tanh ({@code platform/mkldnn/onednnOps.cpp}'s eltwise_swish,
     * eltwise_logistic and eltwise_tanh rows), reached through {@link #activation} / {@link #helperRan} exactly as
     * {@link #derivedOneDnnElementwiseMatchesNative} does. On the ordinary grid (x from -6 to 6) the helper runs and
     * every element is within the row's declared delegation bound of native (bit-exact when the row declares none);
     * the edge grid is {@link #canonicalActivationsRunOutsideTheirDomain}'s.
     */
    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"silu", "sigmoid", "tanh"})
    void canonicalActivationRunsWithinItsBound(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = approximateDomainInput(approximateDomain(op));
        INDArray nativeOut = activation(op, new double[0], false, x);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan(op, () -> helperOut[0] = activation(op, new double[0], true, x)),
                op + ": the oneDNN helper did not run on the ordinary grid");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", op, op, nativeOut, helperOut[0]);
    }

    /** 1.0 is SILU's own shape, 1.702 is GELU_SIGMOID's, 0.5 is neither. */
    static Stream<Arguments> swishBetas() {
        return Stream.of(Arguments.of(1.0), Arguments.of(1.702), Arguments.of(0.5));
    }

    /**
     * swish (generic runtime beta, ADR-0159 G18 part 3): the central, parameterized {@code
     * EpilogueActivation::SWISH} row on {@code OneDnnEltwisePrimitive} ({@code kOnednnActivationTable}'s ALPHA
     * rule, the SAME {@code eltwise_swish} algorithm SILU/GELU_SIGMOID use). "swish" has no declarable: the KernelSpec
     * name is an alias of the legacy row transform_strict/Swish, so the call is the legacy Swish transform with beta in
     * its extraArgs ({@link #legacySwish}) -- distinct from {@link #approximateOneDnnTransformRuns}'s
     * zero-extraArgs "swish" call (beta defaults to 1.0 there). Mirrors
     * {@link #canonicalActivationRunsWithinItsBound} for "swish", parameterized over every beta
     * the task names. The grid (x from -6 to 6) sits inside the vendor-exact domain of all three shapes: SILU
     * (x > -87), GELU_SIGMOID (x > -51) and SWISH at beta 0.5 (x > -174).
     */
    @ParameterizedTest(name = "beta={0}")
    @MethodSource("swishBetas")
    void canonicalSwishRuns(double beta) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = approximateDomainInput(approximateDomain("swish"));
        INDArray nativeOut = legacySwish(beta, false, x);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(legacyHelperRan("swish", () -> helperOut[0] = legacySwish(beta, true, x)),
                "swish beta=" + beta + ": the oneDNN helper did not run on its vendor-exact domain");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow("swish"), "swish beta=" + beta,
                nativeOut, helperOut[0]);
    }

    /**
     * The canonical sigmoid-family activations: op and tArgs (silu, sigmoid, tanh; swish at SILU's, GELU_SIGMOID's
     * and SWISH's beta).
     */
    static Stream<Arguments> canonicalActivations() {
        return Stream.of(Arguments.of("silu", new double[0]), Arguments.of("sigmoid", new double[0]),
                Arguments.of("tanh", new double[0]), Arguments.of("swish", new double[]{1.0}),
                Arguments.of("swish", new double[]{1.702}), Arguments.of("swish", new double[]{0.5}));
    }

    /**
     * The edge grid (NaN, infinities, subnormals, the sigmoid tails) holds elements outside the vendor-exact domain
     * of every sigmoid-tail activation. The helper runs on the whole grid. silu, sigmoid and swish run as the vendor
     * op, whose exp flush is declared on their rows (onednnOps.cpp oneDnnSigmoidEdges / oneDnnSwishEdges) and set
     * aside here, and tanh recomputes every element short of |x| = 10 natively (tanhFixup), so each equals native
     * through the row's declared bound.
     */
    @ParameterizedTest(name = "{0} tArgs={1}")
    @MethodSource("canonicalActivations")
    void canonicalActivationsRunOutsideTheirDomain(String op, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = activationInput(DataType.FLOAT);
        // silu is a declarable; swish is the legacy transform_strict/Swish row (no declarable), beta in its extraArgs.
        boolean legacy = "swish".equals(op);
        INDArray nativeOut = legacy ? legacySwish(tArgs[0], false, x) : activation(op, tArgs, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacy
                ? legacyHelperRan(op, () -> helperOut[0] = legacySwish(tArgs[0], true, x))
                : helperRan(op, () -> helperOut[0] = activation(op, tArgs, true, x));
        String what = op + " tArgs=" + Arrays.toString(tArgs);
        assertTrue(ran, what + ": the oneDNN helper did not run on the edge grid");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacy ? legacyRow(op) : op,
                what + " edge grid", new INDArray[]{x}, nativeOut, helperOut[0]);
    }

    /**
     * The oneDNN helpers whose kernel is not correctly rounded
     * run on a grid inside their vendor-exact domain ({@link #approximateDomain}), and stay within the row's
     * declared delegation bound ({@code COVERAGE_DELEGATION_ULP}) of native on every element. The edge grid, which
     * leaves the domain, is {@link #approximateOneDnnTransformRunsOutsideItsDomain}'s.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("approximateTransforms")
    void approximateOneDnnTransformRuns(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = approximateDomainInput(approximateDomain(op));
        INDArray nativeOut = legacyTransform(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(legacyHelperRan(op, () -> helperOut[0] = legacyTransform(op, true, x)),
                op + ": the oneDNN helper did not run on its vendor-exact domain");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow(op), op, nativeOut, helperOut[0]);
    }

    static Stream<Arguments> approximateTransforms() {
        // swish and gelu run too: eltwiseDerived.cpp's ELEMENTWISE/1 table
        // declares eltwise_swish approximateTranscendental for both activations, admitted inside the
        // sigmoid-tail domain of onednnPrimitives.cpp's forwardDomainRejection. gelu classifies as
        // GELU_SIGMOID (alpha fixed at 1.702, a plain constant -- no SCALAR_PARAM in its body); swish
        // classifies as the central, parameterized SWISH (ADR-0159 G18 part 3) rather
        // than SILU, since "Swish"'s own KernelSpec row always carries a genuine SCALAR_PARAM
        // beta node (KernelSpecFusedMembers.cpp), structurally distinct from SILU's fixed-shape body
        // regardless of this legacy call's own beta (defaults to 1.0, numerically identical to SILU's
        // own fixed beta=1 either way). cosh is NOT here: its former oneDNN helper (eltwise_trig.cpp) composed five separate
        // primitives for one algorithm, never one ELEMENTWISE/1 entry, and was removed with no replacement (ADR-0155
        // Section 9 item 5), so it has no helper to run here.
        return Stream.of("precise_gelu", "mish", "log_sigmoid", "exp", "swish", "gelu").map(Arguments::of);
    }

    /** The registered row name of a legacy transform: {@code <family>/<functor>} (KernelSpecOpTable.cpp legacyRow). */
    private static String legacyRow(String op) {
        switch (op) {
            case "swish": return "transform_strict/Swish";
            case "gelu": return "transform_strict/GELU";
            case "precise_gelu": return "transform_strict/PreciseGELU";
            case "mish": return "transform_strict/Mish";
            case "log_sigmoid": return "transform_strict/LogSigmoid";
            case "exp": return "transform_strict/Exp";
            default: throw new IllegalArgumentException(op);
        }
    }

    /**
     * The edge grid (NaN, infinities, subnormals, the exp clamp and sigmoid tails, negative elements) holds elements
     * outside the vendor-exact domain of every approximate transform. The helper runs on the whole grid. exp, swish
     * and gelu run as the vendor op, their exp flush, cap and NaN declared on their rows (onednnOps.cpp oneDnnExpEdges
     * / oneDnnSwishEdges) and set aside here; precise_gelu, mish and log_sigmoid recompute natively every element
     * outside the vendor's trusted band (onednnPrimitives.cpp), so each equals native through the row's declared bound.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("approximateTransforms")
    void approximateOneDnnTransformRunsOutsideItsDomain(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = activationInput(DataType.FLOAT);
        INDArray nativeOut = legacyTransform(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(legacyHelperRan(op, () -> helperOut[0] = legacyTransform(op, true, x)),
                op + ": the oneDNN helper did not run on the edge grid");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow(op), op + " edge grid",
                new INDArray[]{x}, nativeOut, helperOut[0]);
    }

    /**
     * Exp's KernelSpec body (expEquation) is {@code select(r == +inf, 65504, r)} over
     * {@code r = storageRound(sd_exp(x))}: sd_exp&lt;float16&gt;'s overflow cap. EpilogueDescriptor's classifier
     * peels that cap as EPILOGUE_HALF_OVERFLOW_CAP, which admitEpilogue treats as honoured for every storage type
     * but HALF (no other type overflows from exp(88)) -- before, the top-level select matched no activation and
     * Exp had no oneDNN row at all. FLOAT32 inside the vendor's trusted band (-86 &lt;= x &lt; 88) runs the helper
     * within the row's declared delegation bound of native. The clamp tails (x = 100, 88.5, -88.5, -100) run as the
     * vendor op too: its exponent-field flush (+0 below -86.989, where sd_exp keeps e^-88) and its ln FLT_MAX clamp
     * (e^x past native's e^88 cap, +inf from ln FLT_MAX) are declared on the row (onednnOps.cpp oneDnnExpEdges) and set
     * aside. HALF x=12: exp(12) overflows HALF and native caps it at 65504; where this CPU's ISA computes HALF the
     * oneDNN Exp row runs and its FLOAT32 e^12 overflows the HALF store to +inf, the row's HALF overflow cap.
     */
    @Test
    void expHalfOverflowCapIsPeeledAndHonoured() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        INDArray x = Nd4j.createFromArray(new float[]{87f, -51f, -51.5f, 6f, -6f, 1f, 0f});
        INDArray nativeOut = legacyTransform("exp", false, x);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(legacyHelperRan("exp", () -> helperOut[0] = legacyTransform("exp", true, x)),
                "FLOAT32 exp: the oneDNN Exp row did not run (is the HALF cap still unrecognised?)");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow("exp"), "FLOAT32 exp",
                nativeOut, helperOut[0]);

        INDArray tails = Nd4j.createFromArray(new float[]{100f, -100f, 88.5f, -88.5f, 0f});
        INDArray tailsNative = legacyTransform("exp", false, tails);
        INDArray[] tailsHelper = new INDArray[1];
        assertTrue(legacyHelperRan("exp", () -> tailsHelper[0] = legacyTransform("exp", true, tails)),
                "FLOAT32 exp: the oneDNN Exp row did not run on the clamp tails");
        float[] tailNative = tailsNative.data().asFloat();
        float[] tailVendor = tailsHelper[0].data().asFloat();
        // The vendor's own tails (x = 100, -100, 88.5, -88.5): +inf past ln FLT_MAX, the flushed +0 below -86.989, and
        // e^88.5 above native's e^88 cap.
        assertEquals(Float.POSITIVE_INFINITY, tailVendor[0], "FLOAT32 exp(100) on the vendor");
        assertEquals(0, Float.floatToRawIntBits(tailVendor[1]), "FLOAT32 exp(-100) on the vendor: the flushed +0");
        assertTrue(Float.isFinite(tailVendor[2]) && tailVendor[2] > tailNative[2],
                "FLOAT32 exp(88.5) on the vendor: e^88.5 past native's e^88 cap, helper " + tailVendor[2]);
        assertEquals(0, Float.floatToRawIntBits(tailVendor[3]), "FLOAT32 exp(-88.5) on the vendor: the flushed +0");
        KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow("exp"), "FLOAT32 exp clamp tails",
                new INDArray[]{tails}, tailsNative, tailsHelper[0]);

        INDArray h = Nd4j.createFromArray(new float[]{12f, -1f, 0f}).castTo(DataType.HALF);
        INDArray halfNative = legacyTransform("exp", false, h);
        INDArray[] halfHelper = new INDArray[1];
        boolean halfRan = legacyHelperRan("exp", () -> halfHelper[0] = legacyTransform("exp", true, h));
        assertEquals(65504f, halfNative.getFloat(0), "native HALF exp(12) must cap at 65504, not overflow");
        float[] halfVendor = halfHelper[0].data().asFloat();
        if (halfRan) {
            assertEquals(Float.POSITIVE_INFINITY, halfVendor[0], "HALF exp(12) on the vendor: its FLOAT32 e^12 "
                    + "overflows the HALF store, where native caps at 65504");
            KernelCatalogComparison.assertDelegationMatchesNative("oneDNN", legacyRow("exp"), "HALF exp",
                    new INDArray[]{h}, halfNative, halfHelper[0]);
        } else {
            // This CPU's ISA computes no HALF eltwise, so the HALF row is not registered and native runs.
            assertArrayEquals(halfNative.data().asFloat(), halfVendor,
                    "HALF exp without a HALF-capable ISA must equal native's capped result");
        }
    }

    /**
     * Runs {@code body} with native op timing and returns whether a oneDNN-engine legacy helper executed. A legacy
     * transform records op timing only when its helper runs (OpRegistrator::invokeLegacyHelpers), so absence
     * of a oneDNN helper row is the decline (an MLIR legacy helper is a different engine, never credited here).
     */
    private static boolean legacyHelperRan(String op, Runnable body) {
        return HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ONEDNN, body);
    }

    private static INDArray legacyTransform(String op, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
            switch (op) {
                case "swish": Nd4j.getExecutioner().exec(new Swish(x, z)); break;
                case "gelu": Nd4j.getExecutioner().exec(new GELU(x, z)); break;
                case "precise_gelu": Nd4j.getExecutioner().exec(new PreciseGELU(x, z)); break;
                case "mish": Nd4j.getExecutioner().exec(new Mish(x, z)); break;
                case "log_sigmoid": Nd4j.getExecutioner().exec(new LogSigmoid(x, z)); break;
                case "exp": Nd4j.getExecutioner().exec(new Exp(x, z)); break;
                case "cosh": Nd4j.getExecutioner().exec(new Cosh(x, z)); break;
                default: throw new IllegalArgumentException(op);
            }
            return z;
        });
    }

    /**
     * The legacy transform_strict/Swish with a runtime beta, carried in the op's extraArgs (Swish(x, z, beta)) and read
     * natively as params[0]. "swish" has no declarable to call by name: its KernelSpec name is an alias of this row.
     */
    private static INDArray legacySwish(double beta, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
            Nd4j.getExecutioner().exec(new Swish(x, z, beta));
            return z;
        });
    }

    // ── LAYOUT/1 (ADR-0159 Section 3e/3e-2) ─────────────────────────────────────

    /**
     * The SmolDocling patch-embedding regression, reproduced generically rather than by
     * reconstructing the exact checkpoint weight: oneDNN's reorder primitive mis-materialized a
     * non-contiguous permuted VIEW for a {@code [768,3,16,16] -> [16,16,3,768]} permute,
     * producing {@code 0.00411987} where the correct (and CUDA) value is {@code 0.01147461}
     * (transpose.cpp's own comment, onednnLayoutPrimitives.cpp's doc comment,
     * DelegationBackend.h's {@code denseInDeclaredOrder()} doc comment). transpose.cpp's existing
     * fix -- and the new LAYOUT/1 {@code oneDnnLayoutPrimitive}, which deliberately keeps the
     * identical body -- never call oneDNN's reorder for PERMUTE/TRANSPOSE at all; they always
     * materialize through {@code NDArray::permute} + {@code assign}, which is correct for any
     * input layout. This test pins that parity property directly: a non-contiguous (already
     * permuted) input permuted AGAIN must agree bit-for-bit between helpers on and off, for both
     * the rank-4, NCHW-shaped case this regression came from and a few other ranks.
     */
    @ParameterizedTest(name = "rank={0}")
    @ValueSource(ints = {3, 4, 5})
    void transposeOnNonContiguousViewIsBitExact(int rank) {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long[] baseShape = new long[rank];
        for (int i = 0; i < rank; i++) baseShape[i] = 3 + i;
        long length = Arrays.stream(baseShape).reduce(1L, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 17.0 - 2.9;
        INDArray base = Nd4j.createFromArray(values).reshape(baseShape);

        // Reverse the axes once to obtain a genuinely non-contiguous VIEW (no copy), then permute
        // that view again with a different permutation -- the exact shape of the regression:
        // transpose/permute's own INPUT, not just its output, is non-contiguous.
        long[] firstPermutation = new long[rank];
        for (int i = 0; i < rank; i++) firstPermutation[i] = rank - 1 - i;
        INDArray nonContiguous = base.permute(firstPermutation);
        assertFalse(nonContiguous.ordering() == 'c' && nonContiguous.elementWiseStride() == 1,
                "test harness bug: expected a genuine non-contiguous view after the first permute");

        int[] secondPermutation = new int[rank];
        for (int i = 0; i < rank; i++) secondPermutation[i] = (i + 1) % rank;

        INDArray withHelpersOff = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("permute")
                .addInputs(nonContiguous).addIntegerArguments(secondPermutation).build())[0].dup());
        INDArray withHelpersOn = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("permute")
                .addInputs(nonContiguous).addIntegerArguments(secondPermutation).build())[0].dup());

        assertArrayEquals(withHelpersOff.shape(), withHelpersOn.shape());
        for (long i = 0; i < withHelpersOff.length(); i++) {
            assertEquals(withHelpersOff.getDouble(i), withHelpersOn.getDouble(i),
                    "rank " + rank + " element " + i + ": LAYOUT/1 permute on a non-contiguous input must be "
                            + "bit-exact between helpers on/off (the SmolDocling regression class)");
        }
    }

    /**
     * SPLIT's existing fix for the same bug class as transpose (split.cpp's own comment, same
     * numbers): a non-contiguous input is densified (dup('c')) before reaching oneDNN's reorder,
     * rather than bypassed. Parity between helpers on/off over a non-contiguous (permuted-view)
     * FLOAT32 input pins that fix.
     */
    @Test
    void splitOnNonContiguousViewIsBitExact() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long[] baseShape = {4, 6, 5};
        long length = Arrays.stream(baseShape).reduce(1L, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 17.0 - 2.9;
        // FLOAT32 base: split_v's output dtype is its input's, and the oneDNN SPLIT_V row is FLOAT32.
        INDArray base = Nd4j.createFromArray(values).reshape(baseShape).castTo(DataType.FLOAT);
        // [4,6,5] permuted to [6,4,5] (axis 2 kept last): a non-contiguous view split along axis 1.
        INDArray nonContiguous = base.permute(1, 0, 2);

        INDArray axis = Nd4j.scalar(1);
        INDArray sizes = Nd4j.createFromArray(new int[]{2, 2});

        // Sizes {2,2} along axis 1 of [6,4,5]: two [6,2,5] parts.
        INDArray[] off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("split_v")
                .addInputs(nonContiguous, sizes, axis).addOutputs(
                        Nd4j.createUninitialized(DataType.FLOAT, 6, 2, 5),
                        Nd4j.createUninitialized(DataType.FLOAT, 6, 2, 5))
                .build()));
        INDArray[][] onHolder = new INDArray[1][];
        boolean ran = helperRan("split_v", () -> onHolder[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("split_v")
                        .addInputs(nonContiguous, sizes, axis).addOutputs(
                                Nd4j.createUninitialized(DataType.FLOAT, 6, 2, 5),
                                Nd4j.createUninitialized(DataType.FLOAT, 6, 2, 5))
                        .build())));
        INDArray[] on = onHolder[0];
        assertTrue(ran, "the derived oneDNN LAYOUT SPLIT_V helper never ran for a non-contiguous FLOAT32 view");

        for (int part = 0; part < off.length; part++) {
            for (long i = 0; i < off[part].length(); i++) {
                assertEquals(off[part].getDouble(i), on[part].getDouble(i),
                        "split_v part " + part + " element " + i + ": non-contiguous input must be bit-exact "
                                + "between helpers on/off");
            }
        }
    }

    /**
     * concat.cpp's own dtype table (FLOAT32, HALF, BFLOAT16, UINT8, INT8). Mixed dtypes are never
     * admitted by the op itself (concat requires every input and the output to share one dtype --
     * concat.cpp's own {@code allOfSameType} REQUIRE_TRUE), so "mixed dtypes from its table" means
     * sweeping every dtype the table independently supports, not literally mixing dtypes within
     * one call.
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "UBYTE", "BYTE"})
    void concatOverSupportedDtypesIsBitExact(DataType type) {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray a = input(type == DataType.FLOAT ? DataType.DOUBLE : type, new long[]{3, 4}, "concat").castTo(type);
        INDArray b = input(type == DataType.FLOAT ? DataType.DOUBLE : type, new long[]{3, 4}, "concat").castTo(type);

        INDArray off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("concat")
                .addInputs(a, b).addIntegerArguments(1).build())[0].dup());
        INDArray on = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("concat")
                .addInputs(a, b).addIntegerArguments(1).build())[0].dup());

        assertArrayEquals(off.shape(), on.shape());
        for (long i = 0; i < off.length(); i++) {
            assertEquals(off.getDouble(i), on.getDouble(i),
                    type + " element " + i + ": concat must be bit-exact between helpers on/off");
        }
    }

    /**
     * SQUEEZE/FLATTEN/FLATTEN_2D's existing dense-row-major-only FLOAT32 admission
     * (reshape.cpp's {@code denseRowMajorPair}), unaffected by the RESHAPE/EXPAND_DIMS deletion in
     * the same change (those two were always declined -- dead code, never reached a oneDNN call
     * either before or after).
     */
    @Test
    void squeezeAndFlattenAreBitExact() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{1, 4, 1, 5}, "squeeze");

        INDArray squeezeOff = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("squeeze")
                .addInputs(x).addIntegerArguments(0, 2).build())[0].dup());
        INDArray squeezeOn = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("squeeze")
                .addInputs(x).addIntegerArguments(0, 2).build())[0].dup());
        assertArrayEquals(squeezeOff.shape(), squeezeOn.shape());
        for (long i = 0; i < squeezeOff.length(); i++)
            assertEquals(squeezeOff.getDouble(i), squeezeOn.getDouble(i), "squeeze element " + i);

        INDArray y = input(DataType.FLOAT, new long[]{2, 3, 4}, "flatten");
        INDArray flattenOff = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("flatten")
                .addInputs(y).addIntegerArguments('c').build())[0].dup());
        INDArray flattenOn = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("flatten")
                .addInputs(y).addIntegerArguments('c').build())[0].dup());
        assertArrayEquals(flattenOff.shape(), flattenOn.shape());
        for (long i = 0; i < flattenOff.length(); i++)
            assertEquals(flattenOff.getDouble(i), flattenOn.getDouble(i), "flatten element " + i);
    }

    /**
     * Same bug class as {@link #transposeOnNonContiguousViewIsBitExact}, but for SQUEEZE/FLATTEN: the row's
     * {@code denseRowMajorPair} admission check (reshape.cpp's retired comment, carried verbatim into
     * onednnLayoutPrimitives.cpp) must DECLINE a non-contiguous (permuted-view) input rather than hand it to
     * oneDNN's reorder, which assumes dense row-major storage and would mis-materialize it exactly like the
     * SmolDocling permute regression. This pins both halves of that contract: the derived oneDNN helper never
     * runs for a non-contiguous input (decline fires), and the native fallback it declines to still produces
     * the bit-exact result.
     */
    @Test
    void squeezeAndFlattenDeclineNonContiguousInput() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");

        long[] squeezeBase = {4, 5, 1, 3};
        double[] squeezeValues = new double[4 * 5 * 1 * 3];
        for (int i = 0; i < squeezeValues.length; i++) squeezeValues[i] = ((i * 37) % 101) / 17.0 - 2.9;
        INDArray squeezeBaseArr = Nd4j.createFromArray(squeezeValues).reshape(squeezeBase);
        // A full permutation across all 4 axes: a genuinely non-contiguous view with a size-1 axis to squeeze.
        INDArray squeezeView = squeezeBaseArr.permute(3, 0, 2, 1); // shape [3,4,1,5]
        assertFalse(squeezeView.ordering() == 'c' && squeezeView.elementWiseStride() == 1,
                "test harness bug: expected a genuine non-contiguous view after permute");

        INDArray squeezeOffResult = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("squeeze")
                .addInputs(squeezeView).addIntegerArguments(2).build())[0].dup());
        INDArray[] squeezeOnHolder = new INDArray[1];
        boolean squeezeRan = helperRan("squeeze", () -> squeezeOnHolder[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("squeeze")
                        .addInputs(squeezeView).addIntegerArguments(2).build())[0].dup()));
        assertFalse(squeezeRan, "the derived oneDNN LAYOUT squeeze helper ran for a non-contiguous input; "
                + "denseRowMajorPair should have declined it");
        assertArrayEquals(squeezeOffResult.shape(), squeezeOnHolder[0].shape());
        for (long i = 0; i < squeezeOffResult.length(); i++)
            assertEquals(squeezeOffResult.getDouble(i), squeezeOnHolder[0].getDouble(i),
                    "squeeze element " + i + ": declined non-contiguous input must still match the native result");

        long[] flattenBase = {2, 3, 4, 5};
        double[] flattenValues = new double[2 * 3 * 4 * 5];
        for (int i = 0; i < flattenValues.length; i++) flattenValues[i] = ((i * 37) % 101) / 17.0 - 2.9;
        INDArray flattenBaseArr = Nd4j.createFromArray(flattenValues).reshape(flattenBase);
        INDArray flattenView = flattenBaseArr.permute(3, 1, 0, 2); // shape [5,3,2,4]
        assertFalse(flattenView.ordering() == 'c' && flattenView.elementWiseStride() == 1,
                "test harness bug: expected a genuine non-contiguous view after permute");

        INDArray flattenOffResult = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("flatten")
                .addInputs(flattenView).addIntegerArguments('c').build())[0].dup());
        INDArray[] flattenOnHolder = new INDArray[1];
        boolean flattenRan = helperRan("flatten", () -> flattenOnHolder[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("flatten")
                        .addInputs(flattenView).addIntegerArguments('c').build())[0].dup()));
        assertFalse(flattenRan, "the derived oneDNN LAYOUT flatten helper ran for a non-contiguous input; "
                + "denseRowMajorPair should have declined it");
        assertArrayEquals(flattenOffResult.shape(), flattenOnHolder[0].shape());
        for (long i = 0; i < flattenOffResult.length(); i++)
            assertEquals(flattenOffResult.getDouble(i), flattenOnHolder[0].getDouble(i),
                    "flatten element " + i + ": declined non-contiguous input must still match the native result");
    }

    // ── LAYOUT/1 variadic arity (ADR-0159 G6) ──────────────────────────────────

    /**
     * {@link #concatOverSupportedDtypesIsBitExact} above only ever calls concat with 2 inputs, which a
     * FIXED-arity mapping (one literal operand permutation of size 2) could satisfy by coincidence. This
     * pins the actual point of G6: {@code concatLayoutMapping}'s {@code variadicOperands} resolution path,
     * which {@code resolveProgramRegionMapping}'s {@code project()} only reaches when the registered
     * mapping's operand count does NOT equal the call's -- here, 4 real inputs against a mapping that
     * registers none at all (RowDispatch.cpp's {@code variadicOperands} branch binds every actual input in
     * call order instead).
     */
    @Test
    void concatOverFourInputsIsBitExact() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray a = input(DataType.FLOAT, new long[]{2, 3}, "concat4");
        INDArray b = input(DataType.FLOAT, new long[]{2, 3}, "concat4");
        INDArray c = input(DataType.FLOAT, new long[]{2, 3}, "concat4");
        INDArray d = input(DataType.FLOAT, new long[]{2, 3}, "concat4");

        INDArray off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("concat")
                .addInputs(a, b, c, d).addIntegerArguments(0).build())[0].dup());
        INDArray on = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("concat")
                .addInputs(a, b, c, d).addIntegerArguments(0).build())[0].dup());

        assertArrayEquals(off.shape(), on.shape());
        assertEquals(8, off.shape()[0], "test harness bug: expected 4 * 2 rows along the concat axis");
        for (long i = 0; i < off.length(); i++) {
            assertEquals(off.getDouble(i), on.getDouble(i),
                    "element " + i + ": a 4-input (variadicOperands) concat must be bit-exact between helpers on/off");
        }
    }

    /**
     * Plain SPLIT (equal chunks, no explicit sizes tensor) -- {@link #splitOnNonContiguousViewIsBitExact}
     * above only exercises split_v. Both share {@code splitLikeLayoutMapping}'s {@code variadicResults}
     * path (3 outputs here, against a mapping registering none), but SPLIT and SPLIT_V are registered as
     * two distinct rows (two distinct {@code LayoutExpansion} constraint values on the same
     * {@code oneDnnLayoutPrimitive()}), so this exercises SPLIT's own row independently.
     */
    @Test
    void splitWithEqualChunksIsBitExact() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{6, 4}, "split_equal");
        INDArray axis = Nd4j.scalar(0);

        INDArray[] off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("split")
                .addInputs(axis, x).addIntegerArguments(3)
                .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 2, 4), Nd4j.createUninitialized(DataType.FLOAT, 2, 4),
                        Nd4j.createUninitialized(DataType.FLOAT, 2, 4))
                .build()));
        INDArray[] on = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("split")
                .addInputs(axis, x).addIntegerArguments(3)
                .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 2, 4), Nd4j.createUninitialized(DataType.FLOAT, 2, 4),
                        Nd4j.createUninitialized(DataType.FLOAT, 2, 4))
                .build()));

        for (int part = 0; part < off.length; part++) {
            for (long i = 0; i < off[part].length(); i++) {
                assertEquals(off[part].getDouble(i), on[part].getDouble(i),
                        "split part " + part + " element " + i + ": must be bit-exact between helpers on/off");
            }
        }
    }

    /**
     * UNSTACK: SPLIT that additionally squeezes the split axis away (KernelSpec.h's own
     * {@code LayoutExpansion} doc comment) -- a third, independently registered row sharing the same
     * variadicResults path and the same {@code oneDnnLayoutPrimitive()} body.
     */
    @Test
    void unstackIsBitExact() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{3, 2, 4}, "unstack");

        INDArray[] off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("unstack")
                .addInputs(x).addIntegerArguments(0, 3)
                .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 2, 4), Nd4j.createUninitialized(DataType.FLOAT, 2, 4),
                        Nd4j.createUninitialized(DataType.FLOAT, 2, 4))
                .build()));
        INDArray[] on = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("unstack")
                .addInputs(x).addIntegerArguments(0, 3)
                .addOutputs(Nd4j.createUninitialized(DataType.FLOAT, 2, 4), Nd4j.createUninitialized(DataType.FLOAT, 2, 4),
                        Nd4j.createUninitialized(DataType.FLOAT, 2, 4))
                .build()));

        for (int part = 0; part < off.length; part++) {
            assertArrayEquals(off[part].shape(), on[part].shape(), "unstack part " + part + " shape");
            for (long i = 0; i < off[part].length(); i++) {
                assertEquals(off[part].getDouble(i), on[part].getDouble(i),
                        "unstack part " + part + " element " + i + ": must be bit-exact between helpers on/off");
            }
        }
    }

    // ── The declared -1 output-arity class (ADR-0159 §3k) ──────────
    //
    // split / split_v / unstack and dot_product_attention(_v2) declare a runtime output count (-1).
    // DerivedDelegationHelper's contractOutputArity takes that count from the op's own central decode
    // (argumentVariadicArity: num_split, the sizes operand's LENGTH, the unstack axis extent or count,
    // withWeights, dropout -- arguments and shapes only, never values); before, a derived row declined
    // every such call and the hand split/split_v helpers (now retired) were the only oneDNN path. Every
    // case below lets the framework allocate the outputs, so the count the op writes is the one its
    // shape function produced, and the helper's own count must agree with it.

    /** Runs {@code op} with helpers on or off, the framework allocating every output; returns copies. */
    private static INDArray[] execAllocated(boolean helpers, Supplier<DynamicCustomOp> op) {
        return withHelpers(helpers, () -> {
            INDArray[] out = Nd4j.exec(op.get());
            INDArray[] copies = new INDArray[out.length];
            for (int i = 0; i < out.length; i++) copies[i] = out[i].dup();
            return copies;
        });
    }

    private static void assertPartsBitExact(String op, INDArray[] off, INDArray[] on) {
        assertEquals(off.length, on.length, op + ": the output count differs between helpers on/off");
        for (int part = 0; part < off.length; part++) {
            assertArrayEquals(off[part].shape(), on[part].shape(), op + " part " + part + " shape");
            for (long i = 0; i < off[part].length(); i++)
                assertEquals(off[part].getDouble(i), on[part].getDouble(i),
                        op + " part " + part + " element " + i + ": must be bit-exact between helpers on/off");
        }
    }

    /**
     * split_v with unequal sizes along axis 1: the derived reorder_split_v row (the only oneDNN split_v
     * path now that split.cpp's hand helper is retired) must run, with one output per sizes entry.
     */
    @Test
    void splitVWithUnequalSizesRunsTheDerivedRow() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{3, 7}, "split_v_unequal");
        INDArray sizes = Nd4j.createFromArray(new int[]{1, 2, 4});
        INDArray axis = Nd4j.scalar(1);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("split_v").addInputs(x, sizes, axis).build();

        INDArray[] off = execAllocated(false, op);
        INDArray[][] on = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("split_v", HelperEngineTiming.ONEDNN,
                () -> on[0] = execAllocated(true, op));

        assertEquals(3, off.length, "split_v writes one output per sizes entry");
        assertTrue(ran, "the derived oneDNN LAYOUT SPLIT_V row never ran for a dense FLOAT32 split_v");
        assertPartsBitExact("split_v", off, on[0]);
    }

    /**
     * split (TF form: axis tensor first, num_split = iArg 0): the derived reorder_split row must run
     * with num_split outputs.
     */
    @Test
    void splitRunsTheDerivedRowWithNumSplitOutputs() {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{4, 6}, "split_derived");
        INDArray axis = Nd4j.scalar(1);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("split").addInputs(axis, x)
                .addIntegerArguments(3).build();

        INDArray[] off = execAllocated(false, op);
        INDArray[][] on = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("split", HelperEngineTiming.ONEDNN,
                () -> on[0] = execAllocated(true, op));

        assertEquals(3, off.length, "split writes num_split outputs");
        assertTrue(ran, "the derived oneDNN LAYOUT SPLIT row never ran for a dense FLOAT32 split");
        assertPartsBitExact("split", off, on[0]);
    }

    /**
     * unstack with only its axis: the output count is the input's extent along the (wrapped) axis, which
     * the decode reads from the input SHAPE. Every axis, the negative form included.
     */
    @ParameterizedTest(name = "axis={0}")
    @ValueSource(ints = {0, 1, 2, -1})
    void unstackTakesItsCountFromTheAxisExtent(int axis) {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "unstack_extent");
        long extent = x.size(axis < 0 ? axis + 3 : axis);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("unstack").addInputs(x)
                .addIntegerArguments(axis).build();

        INDArray[] off = execAllocated(false, op);
        INDArray[][] on = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("unstack", HelperEngineTiming.ONEDNN,
                () -> on[0] = execAllocated(true, op));

        assertEquals(extent, off.length, "unstack writes one output per slice along the axis");
        assertTrue(ran, "the derived oneDNN LAYOUT UNSTACK row never ran for a dense FLOAT32 unstack (axis "
                + axis + ")");
        assertPartsBitExact("unstack", off, on[0]);
    }

    /**
     * dot_product_attention writes the weights as a second output exactly when withWeights (iArg 1) is
     * set; the case pins the count both ways. No vendor maps the op itself, but its native body
     * (dot_product_attention.cpp) runs nested sd::ops::matmul (K^T Q), softmax over the keys axis and matmul (V P):
     * with helpers on both matmuls resolve to oneDNN's CONTRACT/1 row and the softmax to its NORM/1 softmax row, so
     * both K-contractions are VENDOR-computed (INC-6a8e4357f777) and the pair is held to the shared attention bound
     * (MatmulContractionBound.attentionBound / attentionWeightsBound) with the oneDNN softmax row's declared exp share,
     * never to a flat figure.
     */
    @ParameterizedTest(name = "withWeights={0}")
    @ValueSource(booleans = {false, true})
    void dotProductAttentionOutputCountFollowsWithWeights(boolean withWeights) {
        // [batch, features, time]: queries and keys share features, keys and values share time.
        INDArray q = input(DataType.FLOAT, new long[]{2, 4, 3}, "dpa_q");
        INDArray k = input(DataType.FLOAT, new long[]{2, 4, 5}, "dpa_k");
        INDArray v = input(DataType.FLOAT, new long[]{2, 6, 5}, "dpa_v");
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("dot_product_attention").addInputs(q, k, v)
                .addIntegerArguments(1, withWeights ? 1 : 0).build();

        INDArray[] off = execAllocated(false, op);
        INDArray[] on = execAllocated(true, op);

        assertEquals(withWeights ? 2 : 1, off.length, "dot_product_attention output count (withWeights=" +
                withWeights + ")");
        assertEquals(off.length, on.length, "dot_product_attention: the output count differs between helpers on/off");
        for (int part = 0; part < off.length; part++) {
            assertArrayEquals(off[part].shape(), on[part].shape(), "dot_product_attention part " + part + ": shape");
            assertEquals(off[part].dataType(), on[part].dataType(), "dot_product_attention part " + part + ": dtype");
        }

        // Head-major [B, 1, T, D] operands: Q = q^T, K = k^T, V = v^T. normalization (iArg 0 = 1) divides the
        // logits by sqrt(features) = 2, exactly.
        INDArray query = q.permute(0, 2, 1).dup('c').reshape('c', 2, 1, 3, 4);
        INDArray key = k.permute(0, 2, 1).dup('c').reshape('c', 2, 1, 5, 4);
        INDArray value = v.permute(0, 2, 1).dup('c').reshape('c', 2, 1, 5, 6);
        double scale = 1.0 / Math.sqrt(4);
        double u = MatmulContractionBound.unitRoundoff(DataType.FLOAT);
        double expUlp = oneDnnSoftmaxExpUlp(DataType.FLOAT);

        // output [B, Dv, Tq] <- the bound's [B, 1, Tq, Dv]
        INDArray outputBound = MatmulContractionBound.attentionBound(query, key, value, null, scale, u, expUlp)
                .reshape('c', 2, 3, 6).permute(0, 2, 1).dup('c');
        MatmulContractionBound.assertWithin("dot_product_attention output", off[0], on[0], outputBound);
        if (withWeights) {
            // weights [B, Tk, Tq] <- the bound's [B, 1, Tq, Tk], scaled by native's stored weights
            INDArray nativeWeights = off[1].permute(0, 2, 1).dup('c').reshape('c', 2, 1, 3, 5);
            INDArray weightsBound = MatmulContractionBound.attentionWeightsBound(query, key, null, scale, u, expUlp,
                    nativeWeights).reshape('c', 2, 3, 5).permute(0, 2, 1).dup('c');
            MatmulContractionBound.assertWithin("dot_product_attention weights", off[1], on[1], weightsBound);
        }
    }

    /**
     * The per-exponential deviation of the oneDNN softmax row at {@code dtype}, in ULP: the declared exp bound
     * (TranscendentalUlpBounds.h, the catalog's TRANSCENDENTAL_ULP line) of the evaluator the row names
     * (COVERAGE_DELEGATION_TRANSCENDENTAL_EVALUATOR: ONEDNN_ELTWISE, since jit_uni_softmax.cpp evaluates exp with
     * the jit eltwise injector). It is the per-exp figure attentionBound takes, because its rho already counts the
     * numerator and the normalizer's sum; the whole-row COVERAGE_DELEGATION_ULP figure would count each exp twice.
     * {@code 0} when the row names no evaluator: its exp is held to native's. The vendor-transcendental class of
     * ADR-0179 and the PROPOSED part of ADR-0196: a declared bound until the user rules on that class.
     */
    private static double oneDnnSoftmaxExpUlp(DataType dtype) {
        String inventory = TranscendentalUlp.inventoryReport();
        String evaluator = TranscendentalUlp.delegationEvaluatorOf("oneDNN", "softmax", inventory);
        TranscendentalUlp.Declared exp = TranscendentalUlp.declared(evaluator, "exp", dtype, inventory);
        return exp == null ? 0.0 : exp.ulp;
    }

    /**
     * dot_product_attention_v2 writes output, scores and logits, plus the dropout mask when dropout
     * (tArg 1) is positive -- inference here (training = false), so no mask is drawn and the op is
     * deterministic. No oneDNN row maps attention (ADR-0184), so helpers on and off run the same native op:
     * the three value outputs agree within the shared attention bound fitted to these operands
     * ({@link MatmulContractionBound#attentionBound} / {@code attentionWeightsBound} / {@code bound}), and the mask
     * output (never drawn in inference) is checked for shape only.
     */
    @ParameterizedTest(name = "dropout={0}")
    @ValueSource(doubles = {0.0, 0.5})
    void dotProductAttentionV2OutputCountFollowsDropout(double dropout) {
        // [batch, time, features]; input order is queries, values, keys.
        INDArray q = input(DataType.FLOAT, new long[]{2, 3, 4}, "dpa_v2_q").mul(0.25);
        INDArray v = input(DataType.FLOAT, new long[]{2, 5, 6}, "dpa_v2_v").mul(0.25);
        INDArray k = input(DataType.FLOAT, new long[]{2, 5, 4}, "dpa_v2_k").mul(0.25);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("dot_product_attention_v2").addInputs(q, v, k)
                .addFloatingPointArguments(0.5, dropout).addBooleanArguments(false, false).build();

        INDArray[] off = execAllocated(false, op);
        INDArray[] on = execAllocated(true, op);

        int expected = dropout > 0 ? 4 : 3;
        assertEquals(expected, off.length, "dot_product_attention_v2 output count, helpers off (dropout=" +
                dropout + ")");
        assertEquals(expected, on.length, "dot_product_attention_v2 output count, helpers on (dropout=" +
                dropout + ")");
        for (int part = 0; part < expected; part++) {
            assertArrayEquals(off[part].shape(), on[part].shape(), "dot_product_attention_v2 part " + part + " shape");
            if (part == 3) continue;
            assertEquals(off[part].dataType(), on[part].dataType(), "dot_product_attention_v2 part " + part + " dtype");
        }

        // FlashAttentionHelper's rank-3 forward runs MmulHelper::matmul for scale * Q K^T and P V -- oneDNN's batched
        // matmul with helpers on (VENDOR-computed K-contractions, INC-6a8e4357f777) -- around native's own row
        // softmax on both sides (exp share 0). Head-major [B, 1, T, D] operands; scale 0.5.
        INDArray query = q.reshape('c', 2, 1, 3, 4);
        INDArray key = k.reshape('c', 2, 1, 5, 4);
        INDArray value = v.reshape('c', 2, 1, 5, 6);
        double scale = 0.5;
        double u = MatmulContractionBound.unitRoundoff(DataType.FLOAT);
        MatmulContractionBound.assertWithin("dot_product_attention_v2 output", off[0], on[0],
                MatmulContractionBound.attentionBound(query, key, value, null, scale, u, 0.0).reshape('c', 2, 3, 6));
        MatmulContractionBound.assertWithin("dot_product_attention_v2 scores", off[1], on[1],
                MatmulContractionBound.attentionWeightsBound(query, key, null, scale, u, 0.0,
                        off[1].reshape('c', 2, 1, 3, 5)).reshape('c', 2, 3, 5));
        MatmulContractionBound.assertWithin("dot_product_attention_v2 logits", off[2], on[2],
                MatmulContractionBound.bound(q, k, false, true, false, scale, u));
    }

    // ── Integer LAYOUT/1 rows (ADR-0159 §3k, hand concat/transpose/permute retired) ──

    static Stream<Arguments> integerLayoutCases() {
        return Stream.of("concat", "transpose", "permute")
                .flatMap(op -> Stream.of(DataType.INT, DataType.UBYTE).map(type -> Arguments.of(op, type)));
    }

    /** Integer values in [0, 100], representable exactly in both INT32 and UINT8. */
    private static INDArray integerInput(DataType type, long[] shape, int seed) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        int[] values = new int[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = (i * 37 + seed * 11) % 101;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static DynamicCustomOp integerLayoutOp(String op, INDArray a, INDArray b) {
        switch (op) {
            case "concat":
                return DynamicCustomOp.builder("concat").addInputs(a, b).addIntegerArguments(1).build();
            case "transpose":
                return DynamicCustomOp.builder("transpose").addInputs(a).build();
            default:
                return DynamicCustomOp.builder("permute").addInputs(a).addIntegerArguments(2, 0, 1).build();
        }
    }

    /**
     * The retired hand concat/transpose/permute helpers took integer storage, so the derived reorder_* rows
     * must too: each runs on the oneDNN engine at INT32 and UINT8 and is bit-exact against native (layout
     * ops copy elements without arithmetic).
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("integerLayoutCases")
    void integerLayoutRowsRunOnOneDnnAndAreBitExact(String op, DataType type) {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray a = integerInput(type, new long[]{2, 3, 4}, 1);
        INDArray b = integerInput(type, new long[]{2, 3, 4}, 2);
        Supplier<DynamicCustomOp> call = () -> integerLayoutOp(op, a, b);

        INDArray[] off = execAllocated(false, call);
        INDArray[][] on = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ONEDNN,
                () -> on[0] = execAllocated(true, call));

        assertTrue(ran, "the derived oneDNN LAYOUT " + op + " row never ran at " + type);
        assertPartsBitExact(op + " " + type, off, on[0]);
    }

    // ── RESAMPLE/1 (ADR-0159 Section 3e-2) ──────────────────────────────────────

    /**
     * oneDNN's NEAREST row (onednnResamplePrimitives.cpp's {@code OneDnnResamplePrimitive}): its own
     * {@code capability()} exhaustively re-verifies, for THIS call's exact (in, out, alignCorners,
     * halfPixelCenters), that oneDNN's fixed nearest-index formula agrees with the op's own
     * {@code resizeNearestSourceIndex} for every output index (ported verbatim from the existing
     * hand-written resize.cpp). Sweeps the three legal flag combinations (align_corners with
     * half_pixel_centers is not one resize program -- excluded, matching the op's own rejection) over an
     * upsample and a downsample, both non-square, so a transposed row/column mismatch would show.
     */
    @ParameterizedTest(name = "alignCorners={0} halfPixelCenters={1}")
    @MethodSource("resizeNearestFlagCases")
    void resizeNearestNeighborIsBitExact(boolean alignCorners, boolean halfPixelCenters) {
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = input(DataType.FLOAT, new long[]{1, 5, 7, 3}, "resize_nearest");
        INDArray newShape = Nd4j.createFromArray(new int[]{8, 4});

        INDArray off = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("resize_nearest_neighbor")
                .addInputs(x, newShape).addBooleanArguments(alignCorners, halfPixelCenters).build())[0].dup());
        INDArray on = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("resize_nearest_neighbor")
                .addInputs(x, newShape).addBooleanArguments(alignCorners, halfPixelCenters).build())[0].dup());

        assertArrayEquals(off.shape(), on.shape());
        for (long i = 0; i < off.length(); i++) {
            assertEquals(off.getDouble(i), on.getDouble(i),
                    "alignCorners=" + alignCorners + " halfPixelCenters=" + halfPixelCenters + " element " + i
                            + ": resize_nearest_neighbor must be bit-exact between helpers on/off");
        }

        // Same-size resize: every nearest rule reads source index y for output index y, so the RESAMPLE/1 row
        // is always admitted -- proves the derived row (not a hand helper, resize.cpp is deleted) serves it.
        INDArray sameShape = Nd4j.createFromArray(new int[]{5, 7});
        INDArray sameOff = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("resize_nearest_neighbor")
                .addInputs(x, sameShape).addBooleanArguments(alignCorners, halfPixelCenters).build())[0].dup());
        INDArray[] sameOn = new INDArray[1];
        boolean ran = helperRan("resize_nearest_neighbor", () -> sameOn[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("resize_nearest_neighbor").addInputs(x, sameShape)
                        .addBooleanArguments(alignCorners, halfPixelCenters).build())[0].dup()));
        assertTrue(ran, "alignCorners=" + alignCorners + " halfPixelCenters=" + halfPixelCenters
                + ": the oneDNN RESAMPLE/1 row did not run for a same-size resize");
        for (long i = 0; i < sameOff.length(); i++)
            assertEquals(sameOff.getDouble(i), sameOn[0].getDouble(i), "same-size element " + i);
    }

    private static Stream<Arguments> resizeNearestFlagCases() {
        return Stream.of(
                Arguments.of(false, false),
                Arguments.of(true, false),
                Arguments.of(false, true));
    }

    // ── sconv2d: no oneDNN row, two convolutions are not one vendor op (ADR-0184) ──

    /** Deterministic values in roughly [-3, 3] with no two neighbours equal. */
    private static INDArray sconvValues(long[] shape, int stride, int modulus) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * stride) % modulus) / (modulus / 6.0) - 3.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    /** sconv2d with wFormat 0 weights: depthwise [kH, kW, iC, mC], pointwise [1, 1, iC*mC, oC]. */
    static INDArray sconv2dRun(boolean helpers, INDArray x, INDArray depth, INDArray point, INDArray bias, long dilation,
                               int paddingMode, boolean nhwc) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder op = DynamicCustomOp.builder("sconv2d").addInputs(x, depth);
            if (point != null) op.addInputs(point);
            if (bias != null) op.addInputs(bias);
            op.addIntegerArguments(depth.size(0), depth.size(1), 1L, 1L, 0L, 0L, dilation, dilation, (long) paddingMode,
                    nhwc ? 1L : 0L, 0L);
            return Nd4j.exec(op.build())[0].dup();
        });
    }

    /** pointwise x bias x layout x padding mode (0 VALID, 1 SAME, 2 CAUSAL) x (depth multiplier, dilation). */
    static Stream<Arguments> sconv2dMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (boolean pointwise : new boolean[]{true, false})
            for (boolean bias : new boolean[]{true, false})
                for (boolean nhwc : new boolean[]{false, true})
                    for (int paddingMode : new int[]{0, 1, 2})
                        for (long[] multiplierDilation : new long[][]{{1, 1}, {2, 2}})
                            cases.add(Arguments.of(pointwise, bias, nhwc, paddingMode, multiplierDilation[0],
                                    multiplierDilation[1]));
        return cases.stream();
    }

    /**
     * sconv2d has no single-region vendor mapping (its SEPARABLE_IM2COL_GEMM region matches no row), and serving
     * it from oneDNN would take a depthwise convolution followed by a pointwise convolution over one output: two
     * vendor ops. The oneDNN table registers neither, so no oneDNN helper runs, the census lists no sconv2d row,
     * and the result is the native op's bit for bit at every padding mode, layout and bias form.
     */
    @ParameterizedTest(name = "sconv2d pointwise={0} bias={1} nhwc={2} paddingMode={3} mC={4} dilation={5}")
    @MethodSource("sconv2dMatrix")
    void oneDnnLeavesSconv2dToNative(boolean pointwise, boolean withBias, boolean nhwc, int paddingMode,
                                     long mC, long dilation) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long bS = 2, iC = 3, iH = 7, iW = 6, kH = 3, kW = 2, oC = 4;
        long depthChannels = iC * mC;
        INDArray x = sconvValues(nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW}, 37, 97);
        INDArray depth = sconvValues(new long[]{kH, kW, iC, mC}, 29, 61);
        INDArray point = pointwise ? sconvValues(new long[]{1, 1, depthChannels, oC}, 17, 43) : null;
        INDArray bias = withBias ? sconvValues(new long[]{pointwise ? oC : depthChannels}, 11, 23) : null;
        String what = "sconv2d pointwise=" + pointwise + " bias=" + withBias + " nhwc=" + nhwc + " paddingMode="
                + paddingMode + " mC=" + mC + " dilation=" + dilation;

        INDArray expected = sconv2dRun(false, x, depth, point, bias, dilation, paddingMode, nhwc);
        INDArray[] actual = new INDArray[1];
        boolean ran = helperRan("sconv2d",
                () -> actual[0] = sconv2dRun(true, x, depth, point, bias, dilation, paddingMode, nhwc));
        assertFalse(ran, what + ": a oneDNN helper ran for an op that takes two convolutions");
        assertSelectBitExact(expected, actual[0], what);
        assertNull(eagerCensusStates("sconv2d").get(ONEDNN_CENSUS + "sconv2d"), what + ": the oneDNN census lists a row");
    }

    // ───────────────────────── select / Where: TERNARY_SELECT/1 (ADR-0159 G18) ─────────────────────────
    //
    // select(c, x, y) and the three-input Where share the body truth(c) ? x : y, which the central
    // TERNARY_SELECT/1 region (TernarySelectRegion.h) projects from the MAP's three tensor streams. oneDNN
    // registers binary_select rows (onednnOps.cpp) for a BOOL condition and three identically shaped operands.
    // The pick is a copy, so the helper must be bit-exact over NaN (both signs), signed zeros, infinities and
    // subnormals. HALF/BFLOAT16 admission depends on the ISA (onednnUtils::operandRejection), so only FLOAT
    // asserts that the helper ran; every dtype asserts bit-exact parity.

    private static INDArray selectRun(String op, boolean helpers, INDArray condition, INDArray x, INDArray y) {
        return withHelpers(helpers, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(condition, x, y).build())[0].dup());
    }

    private static INDArray selectValues(DataType type, int length, double shift) {
        double[] edges = {Double.NaN, -Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                Float.MIN_VALUE, -Float.MIN_VALUE};
        double[] values = new double[length];
        for (int i = 0; i < length; i++)
            values[i] = i < edges.length ? edges[(i + (int) shift) % edges.length] : ((i * 37) % 101) / 7.0 - 7.0 + shift;
        return Nd4j.createFromArray(values).castTo(type);
    }

    private static boolean[] selectFlags(int length) {
        boolean[] flags = new boolean[length];
        for (int i = 0; i < length; i++) flags[i] = (i * 7) % 3 == 0;
        return flags;
    }

    private static void assertSelectBitExact(INDArray expected, INDArray actual, String what) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        // HALF/BFLOAT16 round-trip exactly through float, so float bits compare the stored values.
        float[] e = expected.castTo(DataType.FLOAT).data().asFloat();
        float[] a = actual.castTo(DataType.FLOAT).data().asFloat();
        for (int i = 0; i < e.length; i++)
            assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                    what + " @ " + i + ": native=" + e[i] + " helper=" + a[i]);
    }

    static Stream<Arguments> oneDnnSelectCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"select", "Where"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} is derived and bit-exact")
    @MethodSource("oneDnnSelectCases")
    void oneDnnSelectIsDerivedAndBitExact(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        int rows = 3, cols = 37;
        INDArray condition = Nd4j.createFromArray(selectFlags(rows * cols)).reshape(rows, cols);
        INDArray x = selectValues(type, rows * cols, 0).reshape(rows, cols);
        INDArray y = selectValues(type, rows * cols, 3).reshape(rows, cols);
        String what = op + " " + type;

        INDArray nativeOut = selectRun(op, false, condition, x, y);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = selectRun(op, true, condition, x, y));
        if (type == DataType.FLOAT)
            assertTrue(ran, what + ": the derived oneDNN TERNARY_SELECT/1 helper never ran");
        assertSelectBitExact(nativeOut, helperOut[0], what);

        Map<String, String> states = eagerCensusStates(op);
        assertEquals("DERIVED", states.get(ONEDNN_CENSUS + op), what + " should be DERIVED in the oneDNN census: " + states);
    }

    /**
     * select's one-flag-per-row condition is a BROADCAST placement aligned to [rows, 1]: the binary_select_broadcast
     * row (onednnOps.cpp, dnnl binary_md_check lets src2's extent on an axis be 1) claims it, and the vendor result is
     * native's bit for bit.
     */
    @Test
    void oneDnnSelectBroadcastsPerRowCondition() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        int rows = 4, cols = 9;
        INDArray condition = Nd4j.createFromArray(new boolean[]{true, false, false, true});
        INDArray x = selectValues(DataType.FLOAT, rows * cols, 0).reshape(rows, cols);
        INDArray y = selectValues(DataType.FLOAT, rows * cols, 3).reshape(rows, cols);

        INDArray nativeOut = selectRun("select", false, condition, x, y);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("select", () -> helperOut[0] = selectRun("select", true, condition, x, y));
        assertTrue(ran, "the oneDNN binary_select_broadcast row did not run for a per-row condition");
        assertSelectBitExact(nativeOut, helperOut[0], "select per-row condition");
    }

    // ───────────── axpy: ELEMENTWISE_BINARY/1 IDIOM AXPY (ADR-0159 G18 part 2) ─────────────
    //
    // z = a * y + x, with the product rounded to f32 before the add (native pairwise::Axpy). The oneDNN row
    // composes binary_mul into a dense f32 intermediate and then binary_add, so no FMA can contract the two.
    // It replaces scale_add.cpp's hand helper, whose single scaled binary_add was never proved free of
    // contraction. The scale comes from the scalar input 2, else tArg 0, else 1.0. Each source must run the
    // derived helper and be bit-exact against native. The sweep uses fractional values, where a fused product
    // would round differently, plus signed zeros, infinities, NaN and subnormals.

    private static INDArray axpyRun(boolean helpers, INDArray x, INDArray y, INDArray alpha, Double[] tArgs) {
        INDArray[] inputs = alpha == null ? new INDArray[]{x, y} : new INDArray[]{x, y, alpha};
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("axpy").addInputs(inputs)
                .addFloatingPointArguments(tArgs).build())[0].dup());
    }

    private static INDArray axpyValues(int length, int shift) {
        double[] edges = {0.0, -0.0, Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_NORMAL, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NaN, 1.0e30, -3.0e-38};
        double[] values = new double[length];
        for (int i = 0; i < length; i++)
            values[i] = i < edges.length ? edges[(i + shift) % edges.length]
                    : ((i * 37 + shift * 11) % 101) / 7.0 - 7.0 + (i % 3 + 1) / 3.0;
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT);
    }

    static Stream<Arguments> oneDnnAxpyScaleSources() {
        return Stream.of(Arguments.of("tensor", Nd4j.scalar(DataType.FLOAT, 1.1), new Double[0]),
                Arguments.of("tArg", null, new Double[]{-0.7}),
                Arguments.of("default", null, new Double[0]));
    }

    /**
     * axpy is binary_mul then binary_add over one output: two dnnl primitives, never one vendor op, so the oneDNN
     * table has no row for it. No oneDNN helper runs, the census lists no oneDNN axpy row, and the result is the
     * native op's bit for bit.
     */
    @ParameterizedTest(name = "axpy scale from {0} is left to native")
    @MethodSource("oneDnnAxpyScaleSources")
    void oneDnnLeavesAxpyToNative(String source, INDArray alpha, Double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        int rows = 3, cols = 41;
        INDArray x = axpyValues(rows * cols, 0).reshape(rows, cols);
        INDArray y = axpyValues(rows * cols, 4).reshape(rows, cols);
        String what = "axpy scale from " + source;

        INDArray nativeOut = axpyRun(false, x, y, alpha, tArgs);
        INDArray[] helperOut = new INDArray[1];
        assertFalse(helperRan("axpy", () -> helperOut[0] = axpyRun(true, x, y, alpha, tArgs)),
                what + ": a oneDNN helper ran for an op that takes two dnnl primitives");
        assertSelectBitExact(nativeOut, helperOut[0], what);
        assertNull(eagerCensusStates("axpy").get(ONEDNN_CENSUS + "axpy"), what + ": the oneDNN census lists an axpy row");
    }

    // ───────────── prelu: ELEMENTWISE_BINARY/1 IDIOM PRELU (one dnnl::prelu_forward) ─────────────
    //
    // z = x < 0 ? x * alpha : x. oneDNN's row is the single dnnl::prelu_forward primitive
    // (onednnIdiomPrimitives.cpp's OneDnnPreluPrimitive), which computes min(0, x) * alpha + max(0, x). Wherever x
    // and alpha are finite, x is normal and native's result is normal or infinite, that is native's value bit for
    // bit: one rounding of x * alpha, or x itself. Elsewhere the vendor's convention is a reported difference, never
    // a decline: a signed zero, a NaN payload, a subnormal, or an infinite or NaN alpha against x >= 0, where
    // 0 * alpha is NaN. alpha takes the input's dimensions after the first, with each shared axis set to 1, and every
    // form below is one of the row's FULL / BROADCAST / SINGLE_ELEMENT alpha placements, so each must run the oneDNN
    // helper, and the census lists the prelu row DERIVED.

    private static INDArray preluRun(boolean helpers, INDArray x, INDArray alpha, long[] sharedAxes) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("prelu").addInputs(x, alpha)
                .addIntegerArguments(sharedAxes).build())[0].dup());
    }

    static Stream<Arguments> oneDnnPreluAlphaForms() {
        return Stream.of(
                Arguments.of("broadcast alpha", new long[]{4, 3, 7}, new long[]{3, 7}, new long[0]),
                Arguments.of("shared-axis alpha", new long[]{4, 3, 7}, new long[]{1, 7}, new long[]{1}),
                Arguments.of("full alpha", new long[]{1, 3, 7}, new long[]{3, 7}, new long[0]),
                Arguments.of("single alpha", new long[]{4, 3, 7}, new long[]{1, 1}, new long[]{1, 2}),
                Arguments.of("rank-4 channel alpha", new long[]{2, 5, 3, 4}, new long[]{5, 1, 1}, new long[]{2, 3}));
    }

    @ParameterizedTest(name = "prelu {0} runs on oneDNN")
    @MethodSource("oneDnnPreluAlphaForms")
    void oneDnnRunsPrelu(String form, long[] xShape, long[] alphaShape, long[] sharedAxes) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long xLength = 1, alphaLength = 1;
        for (long d : xShape) xLength *= d;
        for (long d : alphaShape) alphaLength *= d;
        INDArray x = axpyValues((int) xLength, 2).reshape(xShape);
        INDArray alpha = axpyValues((int) alphaLength, 5).reshape(alphaShape);
        String what = "prelu " + form;

        INDArray nativeOut = preluRun(false, x, alpha, sharedAxes);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan("prelu", () -> helperOut[0] = preluRun(true, x, alpha, sharedAxes)),
                what + ": the oneDNN prelu helper did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype");
        // alpha read at every x position: x's rank, a leading unit axis, then alpha's own shape.
        long[] alignedAlpha = new long[xShape.length];
        alignedAlpha[0] = 1;
        System.arraycopy(alphaShape, 0, alignedAlpha, 1, alphaShape.length);
        float[] xs = x.dup().data().asFloat();
        float[] as = alpha.reshape(alignedAlpha).broadcast(xShape).dup().data().asFloat();
        float[] e = nativeOut.data().asFloat();
        float[] a = helperOut[0].data().asFloat();
        StringBuilder differences = new StringBuilder();
        for (int i = 0; i < e.length; i++) {
            boolean exact = Float.isFinite(xs[i]) && Float.isFinite(as[i]) && Math.abs(xs[i]) >= Float.MIN_NORMAL
                    && Math.abs(e[i]) >= Float.MIN_NORMAL;
            if (exact)
                assertEquals(Float.floatToRawIntBits(e[i]), Float.floatToRawIntBits(a[i]),
                        what + " @ " + i + " x=" + xs[i] + " alpha=" + as[i] + ": native=" + e[i] + " oneDNN=" + a[i]);
            else if (Float.floatToRawIntBits(e[i]) != Float.floatToRawIntBits(a[i]))
                differences.append("\n  x=").append(xs[i]).append(" alpha=").append(as[i]).append(" native=")
                        .append(e[i]).append(" oneDNN=").append(a[i]);
        }
        if (differences.length() > 0)
            System.out.println("REPORTED_DIFFERENCE oneDNN " + what + ":" + differences);
        assertEquals("DERIVED", eagerCensusStates("prelu").get(ONEDNN_CENSUS + "prelu"), what + ": census");
    }

    // ───────────── xw_plus_b_bp: no oneDNN row (ADR-0184) ─────────────
    //
    // xw_plus_b_bp is dLdx = dLdz . W^T and dLdw = x^T . dLdz as two CONTRACT/1 products plus
    // dLdb = REDUCE_SUM(dLdz, 0): three vendor calls over three outputs, which delegation does not compose.
    // The oneDNN table has no row, so the op runs natively and equals the helpers-off result bit for bit.
    // Every operand holds small integers, so each product and partial sum is exact in f32 and the comparison
    // is meaningful at every accumulation order. Both weight layouts are covered: [K, N], and [N, K]
    // under iArg(1) = 1.

    private static INDArray smallIntegers(long[] shape, int seed) {
        long length = 1;
        for (long d : shape) length *= d;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 7 + seed * 5) % 9) - 4;
        return Nd4j.createFromArray(values).castTo(DataType.FLOAT).reshape(shape);
    }

    @ParameterizedTest(name = "xw_plus_b_bp weightsTransposed={0} is left to native, bit-exact")
    @ValueSource(booleans = {false, true})
    void oneDnnLeavesXwPlusBBackwardToNative(boolean weightsTransposed) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long m = 6, k = 5, n = 7;
        INDArray x = smallIntegers(new long[]{m, k}, 1);
        INDArray w = smallIntegers(weightsTransposed ? new long[]{n, k} : new long[]{k, n}, 2);
        INDArray b = smallIntegers(new long[]{n}, 3);
        INDArray dLdz = smallIntegers(new long[]{m, n}, 4);
        long[] iArgs = weightsTransposed ? new long[]{0, 1} : new long[0];
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("xw_plus_b_bp").addInputs(x, w, b, dLdz)
                .addIntegerArguments(iArgs).build();

        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("xw_plus_b_bp", () -> helperOut[0] = execAllocated(true, op)),
                "xw_plus_b_bp: a oneDNN helper ran for an op whose outputs come from several vendor calls");
        assertPartsBitExact("xw_plus_b_bp", nativeOut, helperOut[0]);
        assertNull(eagerCensusStates("xw_plus_b_bp").get(ONEDNN_CENSUS + "xw_plus_b_bp"),
                "xw_plus_b_bp: the oneDNN census lists a row");
    }

    // ───────────── mergeadd / add: mergeadd has no row; add is one exact binary_add (ADR-0184) ─────────────
    //
    // mergeadd folds acc = 0 + x0 + x1 + ... in input order: one vendor binary_add per input over a single
    // output, a chain delegation does not compose, so the oneDNN table has no mergeadd row and the op runs
    // natively. The sweep includes the case where every input is -0: native's 0 seed makes that +0, and an
    // unseeded x0 + x1 chain would keep -0. A view input and an f-order input cover strided operands. Each
    // case must run no oneDNN helper and equal native bit for bit.

    private static INDArray[] mergeAddInputs(int count, long[] shape, boolean allNegativeZero) {
        INDArray[] inputs = new INDArray[count];
        for (int i = 0; i < count; i++)
            inputs[i] = allNegativeZero ? Nd4j.valueArrayOf(shape, -0.0f) : axpyValues((int) (shape[0] * shape[1]), i)
                    .reshape(shape);
        return inputs;
    }

    @ParameterizedTest(name = "mergeadd of {0} inputs (all -0: {1}) is left to native, bit-exact")
    @MethodSource("oneDnnMergeAddCases")
    void oneDnnLeavesMergeAddToNative(int count, boolean allNegativeZero) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray[] inputs = mergeAddInputs(count, new long[]{3, 11}, allNegativeZero);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("mergeadd").addInputs(inputs).build();

        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("mergeadd", () -> helperOut[0] = execAllocated(true, op)),
                "mergeadd: a oneDNN helper ran for a chain of vendor adds");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], "mergeadd x" + count);
        assertNull(eagerCensusStates("mergeadd").get(ONEDNN_CENSUS + "mergeadd"), "mergeadd: the oneDNN census lists a row");
    }

    static Stream<Arguments> oneDnnMergeAddCases() {
        return Stream.of(Arguments.of(2, false), Arguments.of(3, false), Arguments.of(5, false),
                Arguments.of(2, true), Arguments.of(4, true));
    }

    /** A strided view input and an f-order input: native computes both, equal to the helpers-off result. */
    @Test
    void oneDnnLeavesMergeAddOverViewsToNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray wide = axpyValues(6 * 11, 3).reshape(6, 11);
        INDArray view = wide.get(NDArrayIndex.interval(0, 2, 6), NDArrayIndex.all());
        INDArray other = axpyValues(3 * 11, 1).reshape(3, 11);
        INDArray fOrder = axpyValues(3 * 11, 2).reshape(3, 11).dup('f');
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("mergeadd").addInputs(view, other, fOrder).build();

        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("mergeadd", () -> helperOut[0] = execAllocated(true, op)),
                "mergeadd over a view: a oneDNN helper ran for a chain of vendor adds");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], "mergeadd view/f-order");
    }

    /** add itself now derives on oneDNN through the same exact binary_add row: full and one-element operands. */
    @ParameterizedTest(name = "add with a {0} right operand runs oneDNN binary_add, bit-exact")
    @ValueSource(strings = {"full", "single"})
    void oneDnnAddIsDerivedAndBitExact(String form) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray a = axpyValues(3 * 17, 0).reshape(3, 17);
        INDArray b = "full".equals(form) ? axpyValues(3 * 17, 6).reshape(3, 17) : Nd4j.createFromArray(-0.375f);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("add").addInputs(a, b).build();

        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertTrue(helperRan("add", () -> helperOut[0] = execAllocated(true, op)),
                "add (" + form + "): the derived oneDNN binary_add row never ran");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], "add " + form);
    }

    static Stream<Arguments> oneDnnBinaryArithmeticCases() {
        return Stream.of(Arguments.of("add", "broadcast"), Arguments.of("multiply", "full"),
                Arguments.of("multiply", "single"), Arguments.of("multiply", "broadcast"));
    }

    /**
     * The same exact primitive serves multiply (one vmulps per element) and a broadcast right operand bound at its
     * right-aligned shape.
     */
    @ParameterizedTest(name = "{0} with a {1} right operand runs oneDNN binary arithmetic, bit-exact")
    @MethodSource("oneDnnBinaryArithmeticCases")
    void oneDnnBinaryArithmeticIsDerivedAndBitExact(String op, String form) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray a = axpyValues(3 * 17, 0).reshape(3, 17);
        INDArray b;
        if ("full".equals(form)) b = axpyValues(3 * 17, 6).reshape(3, 17);
        else if ("broadcast".equals(form)) b = axpyValues(17, 4).reshape(1, 17);
        else b = Nd4j.createFromArray(-0.375f);
        Supplier<DynamicCustomOp> call = () -> DynamicCustomOp.builder(op).addInputs(a, b).build();

        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        assertTrue(helperRan(op, () -> helperOut[0] = execAllocated(true, call)),
                op + " (" + form + "): the derived oneDNN binary arithmetic row never ran");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], op + " " + form);
    }

    /**
     * Every arithmetic op the oneDNN binary primitive computes exactly, by every way its two operands can be
     * placed over the result: {@code full} (both result-shaped), a one-element or a broadcast operand on the right
     * or on the left, and both operands broadcast. The primitive treats its sources alike and differs between ops
     * only in the algorithm it names, so each cell is one registered row. {@code realdiv}, {@code reversesubtract}
     * and {@code reversedivide} are rows over the same bodies; the reverse ops bind their operands in the body's
     * order, not the call's, so an operand swap shows in every non-symmetric cell. They come after the four plain
     * ops so those keep their invocation indices.
     */
    static Stream<Arguments> oneDnnBinaryPlacementCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"add", "subtract", "multiply", "divide", "realdiv", "reversesubtract",
                "reversedivide"})
            for (String form : new String[]{"full", "single", "broadcast", "singleLeft", "broadcastLeft",
                    "broadcastBoth"})
                cases.add(Arguments.of(op, form));
        return cases.stream();
    }

    @ParameterizedTest(name = "{0} operands={1} runs oneDNN binary arithmetic, bit-exact")
    @MethodSource("oneDnnBinaryPlacementCases")
    void oneDnnBinaryPlacementIsDerivedAndBitExact(String op, String form) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray whole = axpyValues(3 * 17, 0).reshape(3, 17);
        INDArray other = axpyValues(3 * 17, 6).reshape(3, 17);
        INDArray row = axpyValues(17, 4).reshape(1, 17);
        INDArray column = axpyValues(3, 2).reshape(3, 1);
        INDArray one = Nd4j.createFromArray(-0.375f);
        INDArray a, b;
        switch (form) {
            case "full": a = whole; b = other; break;
            case "single": a = whole; b = one; break;
            case "broadcast": a = whole; b = row; break;
            case "singleLeft": a = one; b = whole; break;
            case "broadcastLeft": a = row; b = whole; break;
            case "broadcastBoth": a = column; b = row; break;
            default: throw new IllegalArgumentException("unknown operand form " + form);
        }
        Supplier<DynamicCustomOp> call = () -> DynamicCustomOp.builder(op).addInputs(a, b).build();

        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        assertTrue(helperRan(op, () -> helperOut[0] = execAllocated(true, call)),
                op + " (" + form + "): the derived oneDNN binary arithmetic row never ran");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], op + " " + form);
    }

    /** squeeze and flatten at every storage the oneDNN flat-copy rows register on any host. */
    static Stream<Arguments> oneDnnFlatCopyCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String op : new String[]{"squeeze", "flatten"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.INT32, DataType.INT8, DataType.UINT8})
                cases.add(Arguments.of(op, type));
        return cases.stream();
    }

    /**
     * The flat copy moves elements without arithmetic, so it runs at each of those storages and writes native's
     * elements. The values are distinct integers every one of the four types holds exactly.
     */
    @ParameterizedTest(name = "{0} of a dense {1} operand runs the oneDNN flat copy")
    @MethodSource("oneDnnFlatCopyCases")
    void oneDnnFlatCopyRunsAtEveryCopyStorage(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        boolean squeeze = "squeeze".equals(op);
        long[] shape = squeeze ? new long[]{1, 4, 1, 5} : new long[]{2, 3, 4};
        int[] values = new int[(int) Arrays.stream(shape).reduce(1, (a, b) -> a * b)];
        for (int i = 0; i < values.length; i++) values[i] = 3 * i + 1;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(type);
        Supplier<DynamicCustomOp> call = () -> squeeze
                ? DynamicCustomOp.builder("squeeze").addInputs(x).addIntegerArguments(0, 2).build()
                : DynamicCustomOp.builder("flatten").addInputs(x).addIntegerArguments('c').build();

        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        assertTrue(helperRan(op, () -> helperOut[0] = execAllocated(true, call)),
                op + " " + type + ": the derived oneDNN flat-copy row never ran");
        assertEquals(type, helperOut[0][0].dataType(), op + " " + type + ": result type");
        assertArrayEquals(nativeOut[0].shape(), helperOut[0][0].shape(), op + " " + type + ": shape");
        assertArrayEquals(nativeOut[0].castTo(DataType.INT32).data().asInt(),
                helperOut[0][0].castTo(DataType.INT32).data().asInt(), op + " " + type + ": elements");
    }

    /** strided_slice's five masks (begin, ellipsis, end, new axis, shrink axis) and then its begin/end/stride lists. */
    private static DynamicCustomOp stridedSlice(INDArray x, long newAxisMask, long shrinkAxisMask, long[] begin,
                                                long[] end, long[] stride) {
        long[] args = new long[5 + 3 * begin.length];
        args[3] = newAxisMask;
        args[4] = shrinkAxisMask;
        System.arraycopy(begin, 0, args, 5, begin.length);
        System.arraycopy(end, 0, args, 5 + begin.length, begin.length);
        System.arraycopy(stride, 0, args, 5 + 2 * begin.length, begin.length);
        return DynamicCustomOp.builder("strided_slice").addInputs(x).addIntegerArguments(args).build();
    }

    /** The window {@code form} names, over a [4, 5, 6] input. */
    private static DynamicCustomOp sliceCall(String form, INDArray x) {
        switch (form) {
            case "window":
            case "windowOfView":
            case "windowOfColumnMajor":
                return DynamicCustomOp.builder("slice").addInputs(x).addIntegerArguments(1, 0, 2, 2, -1, 3).build();
            case "stepped":
            case "steppedOfView":
                return stridedSlice(x, 0, 0, new long[]{0, 1, 0}, new long[]{4, 5, 6}, new long[]{2, 2, 3});
            case "shrunk":
                return stridedSlice(x, 0, 1, new long[]{1, 0, 0}, new long[]{2, 5, 6}, new long[]{1, 2, 1});
            case "newAxis":
                return stridedSlice(x, 1, 0, new long[]{0, 0, 1}, new long[]{0, 4, 5}, new long[]{1, 2, 1});
            case "element":
                return stridedSlice(x, 0, 7, new long[]{1, 2, 3}, new long[]{2, 3, 4}, new long[]{1, 1, 1});
            case "reversed":
                return stridedSlice(x, 0, 0, new long[]{3, 4, 5}, new long[]{0, 0, 0}, new long[]{-1, -2, -1});
            default:
                throw new IllegalArgumentException("unknown slice form " + form);
        }
    }

    /**
     * A [4, 5, 6] input of distinct values every copy storage holds exactly: dense row-major, or for the
     * {@code OfView} forms a permuted view of a [6, 4, 5] array, or for {@code OfColumnMajor} a column-major copy.
     */
    private static INDArray sliceInput(String form, DataType type) {
        int[] values = new int[4 * 5 * 6];
        for (int i = 0; i < values.length; i++) values[i] = i + 1;
        if (form.endsWith("OfView")) return Nd4j.createFromArray(values).reshape(6, 4, 5).castTo(type).permute(1, 2, 0);
        INDArray dense = Nd4j.createFromArray(values).reshape(4, 5, 6).castTo(type);
        return form.endsWith("OfColumnMajor") ? dense.dup('f') : dense;
    }

    /**
     * slice and strided_slice at every storage the oneDNN copy rows register on any host. {@code form} names the
     * window and the layout it is read from: a dense window, a stepped one, an axis shrunk away, a new axis, every
     * axis shrunk to the one element, and the dense and the stepped window read from a permuted view and from a
     * column-major array.
     */
    static Stream<Arguments> oneDnnSliceCases() {
        List<Arguments> cases = new ArrayList<>();
        for (String form : new String[]{"window", "stepped", "shrunk", "newAxis", "element", "windowOfView",
                "steppedOfView", "windowOfColumnMajor"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.INT32, DataType.INT8, DataType.UINT8})
                cases.add(Arguments.of(form, type));
        return cases.stream();
    }

    /**
     * Both ops resolve to one window, which the oneDNN row copies as a strided view of the input: no arithmetic, so
     * each cell runs on oneDNN and writes native's elements.
     */
    @ParameterizedTest(name = "{0} of a {1} input runs the oneDNN slice copy")
    @MethodSource("oneDnnSliceCases")
    void oneDnnSliceRunsAtEveryCopyStorage(String form, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = sliceInput(form, type);
        Supplier<DynamicCustomOp> call = () -> sliceCall(form, x);
        String op = call.get().opName();

        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        assertTrue(helperRan(op, () -> helperOut[0] = execAllocated(true, call)),
                op + " " + form + " " + type + ": the derived oneDNN slice row never ran");
        assertEquals(type, helperOut[0][0].dataType(), op + " " + form + " " + type + ": result type");
        assertArrayEquals(nativeOut[0].shape(), helperOut[0][0].shape(), op + " " + form + " " + type + ": shape");
        assertArrayEquals(nativeOut[0].castTo(DataType.INT32).data().asInt(),
                helperOut[0][0].castTo(DataType.INT32).data().asInt(), op + " " + form + " " + type + ": elements");
    }

    /** oneDNN memory has no negative stride, so a reversed window stays on the generic op. */
    @Test
    void oneDnnSliceOfAReversedWindowRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = sliceInput("reversed", DataType.FLOAT);
        Supplier<DynamicCustomOp> call = () -> sliceCall("reversed", x);

        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("strided_slice", () -> helperOut[0] = execAllocated(true, call)),
                "strided_slice of a reversed window ran on oneDNN");
        assertArrayEquals(new long[]{3, 2, 5}, helperOut[0][0].shape(), "reversed window shape");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], "strided_slice reversed");
    }

    // ───────────── attention: no oneDNN eager helper exists (ADR-0184, ADR-0159 §3t) ─────────────
    //
    // flash_attention's and dot_product_attention_v2's hand helpers are retired, and so are the eager ATTENTION/1
    // rows that replaced them: an eager helper row is ONE vendor op, and oneDNN's SDPA is a partition of several
    // (MatMul, scale, mask Add, SoftMax, MatMul) that the Graph lane fuses as a LOWERING rule over consecutive
    // listed ops (oneDnnCountSdpaChains), never as an attention mapping of its own. Every attention call
    // therefore runs the native op with helpers on or off, and each case below asserts exactly that: no oneDNN
    // helper ran, helpers-on output is bit-exact against helpers-off, and the native result sits inside the FLOAT32
    // bound of an independent double reference. The variants a vendor SDPA could not take (grouped KV heads,
    // bottom-right causal alignment, a sliding window, HALF storage, published scores/logits, value masks, dropout,
    // an additive bias, an in-place KV-cache write) stay as cases so a helper that reappears for any of them fails
    // here rather than silently changing numerics.

    /** Values in [-0.75, 0.75), distinct per seed. */
    private static INDArray attentionInput(long[] shape, int seed) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = (((i * 37 + seed * 53) % 101) / 101.0 - 0.5) * 1.5;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    /** AttentionContract's forward in double, with each output element's FLOAT32 evaluation bound. */
    private static final class AttentionReference {
        double[] out, outBound, logits, logitsBound, scores, scoresBound;
    }

    private static double attentionBiasAt(INDArray bias, int b, int h, int r, int j) {
        switch (bias.rank()) {
            case 4:
                return bias.getDouble(bias.size(0) == 1 ? 0 : b, bias.size(1) == 1 ? 0 : h, r, j);
            case 3:
                return bias.getDouble(0, r, j);
            default:
                return bias.getDouble(r, j);
        }
    }

    /**
     * q [B, Sq, H, D] (or [B, Sq, D], one head), k / v [B, Sk, kvH, D] (or [B, Sk, D]). Query head h reads KV head
     * h / (H / kvH); causal: query row r sees keys up to r + max(Sk - Sq, 0); bias (nullable) [.., Sq, >= Sk] with
     * its first Sk columns applied. out is in q's layout; logits / scores are [B, H, Sq, Sk] ([B, Sq, Sk] for rank 3).
     */
    private static AttentionReference attentionReference(INDArray q, INDArray k, INDArray v, double scale,
                                                         boolean causal, INDArray bias) {
        boolean rank4 = q.rank() == 4;
        int batch = (int) q.size(0), seqQ = (int) q.size(1), seqK = (int) k.size(1);
        int heads = rank4 ? (int) q.size(2) : 1, kvHeads = rank4 ? (int) k.size(2) : 1;
        int headDim = (int) q.size(rank4 ? 3 : 2);
        INDArray qd = q.castTo(DataType.DOUBLE), kd = k.castTo(DataType.DOUBLE), vd = v.castTo(DataType.DOUBLE);
        INDArray bd = bias == null ? null : bias.castTo(DataType.DOUBLE);
        int group = heads / kvHeads;
        int offset = Math.max(seqK - seqQ, 0);
        AttentionReference ref = new AttentionReference();
        ref.out = new double[batch * seqQ * heads * headDim];
        ref.outBound = new double[ref.out.length];
        ref.logits = new double[batch * heads * seqQ * seqK];
        ref.logitsBound = new double[ref.logits.length];
        ref.scores = new double[ref.logits.length];
        ref.scoresBound = new double[ref.logits.length];
        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                int kh = h / group;
                for (int r = 0; r < seqQ; r++) {
                    double[] logit = new double[seqK];
                    double[] logitError = new double[seqK];
                    boolean[] visible = new boolean[seqK];
                    double max = Double.NEGATIVE_INFINITY, maxError = 0.0;
                    for (int j = 0; j < seqK; j++) {
                        visible[j] = !causal || j <= r + offset;
                        double dot = 0.0, magnitude = 0.0;
                        for (int d = 0; d < headDim; d++) {
                            double qv = rank4 ? qd.getDouble(b, r, h, d) : qd.getDouble(b, r, d);
                            double kv = rank4 ? kd.getDouble(b, j, kh, d) : kd.getDouble(b, j, d);
                            dot += qv * kv;
                            magnitude += Math.abs(qv * kv);
                        }
                        double l = scale * dot;
                        // The D-term dot product and the scale each round in FLOAT32.
                        double error = (headDim + 2) * FLOAT_EPSILON * Math.abs(scale) * magnitude;
                        if (bd != null) {
                            double biasValue = attentionBiasAt(bd, b, h, r, j);
                            l += biasValue;
                            error += 2 * FLOAT_EPSILON * Math.abs(biasValue);
                        }
                        logit[j] = visible[j] ? l : Double.NEGATIVE_INFINITY;
                        logitError[j] = error + FLOAT_EPSILON * Math.abs(l);
                        if (visible[j]) {
                            max = Math.max(max, l);
                            maxError = Math.max(maxError, logitError[j]);
                        }
                    }
                    double sum = 0.0;
                    for (int j = 0; j < seqK; j++) if (visible[j]) sum += Math.exp(logit[j] - max);
                    // A logit error e moves a softmax weight by a relative ~2e; exp and the row sum add their own.
                    double softmaxError = 2 * maxError + (2 * seqK + 8) * FLOAT_EPSILON;
                    int row = ((b * heads + h) * seqQ + r) * seqK;
                    double[] p = new double[seqK];
                    for (int j = 0; j < seqK; j++) {
                        p[j] = visible[j] && sum > 0 ? Math.exp(logit[j] - max) / sum : 0.0;
                        ref.logits[row + j] = logit[j];
                        ref.logitsBound[row + j] = visible[j] ? logitError[j] : 0.0;
                        ref.scores[row + j] = p[j];
                        ref.scoresBound[row + j] = p[j] * softmaxError + Float.MIN_NORMAL;
                    }
                    for (int d = 0; d < headDim; d++) {
                        double o = 0.0, magnitude = 0.0;
                        for (int j = 0; j < seqK; j++) {
                            double vv = rank4 ? vd.getDouble(b, j, kh, d) : vd.getDouble(b, j, d);
                            o += p[j] * vv;
                            magnitude += p[j] * Math.abs(vv);
                        }
                        int index = rank4 ? ((b * seqQ + r) * heads + h) * headDim + d : (b * seqQ + r) * headDim + d;
                        ref.out[index] = o;
                        ref.outBound[index] = 2 * magnitude * (softmaxError + (seqK + 2) * FLOAT_EPSILON) + Float.MIN_NORMAL;
                    }
                }
            }
        }
        return ref;
    }

    private static void assertWithinAttentionBounds(double[] reference, double[] bound, INDArray actual, String what) {
        double[] a = actual.castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(reference.length, a.length, what + ": length");
        for (int i = 0; i < a.length; i++) {
            if (Double.isInfinite(reference[i])) {
                assertEquals(reference[i], a[i], what + " @ " + i + ": an excluded key's logit must be -inf");
                continue;
            }
            assertTrue(Math.abs(a[i] - reference[i]) <= bound[i],
                    what + " @ " + i + ": " + a[i] + " vs reference " + reference[i] + " exceeds bound " + bound[i]);
        }
    }

    static Stream<Arguments> flashAttentionCases() {
        // label, Q shape, K/V shape, causal, scale (<= 0: 1 / sqrt(D))
        return Stream.of(
                Arguments.of("self-attention causal (TOP_LEFT)", new long[]{2, 5, 3, 8}, new long[]{2, 5, 3, 8}, true, 0.0),
                Arguments.of("self-attention non-causal", new long[]{2, 5, 3, 8}, new long[]{2, 5, 3, 8}, false, 0.25),
                Arguments.of("cross-attention Sq < Sk non-causal", new long[]{1, 3, 2, 8}, new long[]{1, 7, 2, 8}, false, 0.0),
                Arguments.of("decode Sq = 1 causal (every key visible)", new long[]{2, 1, 4, 16}, new long[]{2, 9, 4, 16}, true,
                        0.0),
                Arguments.of("Sq > Sk causal (TOP_LEFT)", new long[]{1, 6, 2, 8}, new long[]{1, 4, 2, 8}, true, 0.0));
    }

    /**
     * flash_attention has no oneDNN eager row: no oneDNN helper runs, helpers-on is bit-exact against helpers-off, and the native
     * output sits inside the FLOAT32 bound of the double reference.
     */
    @ParameterizedTest(name = "flash_attention {0}: native serves it, within the FLOAT32 bound")
    @MethodSource("flashAttentionCases")
    void oneDnnFlashAttentionRunsNative(String label, long[] qShape, long[] kvShape, boolean causal, double scale) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(qShape, 1);
        INDArray k = attentionInput(kvShape, 2);
        INDArray v = attentionInput(kvShape, 3);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("flash_attention").addInputs(q, k, v)
                .addFloatingPointArguments(scale).addBooleanArguments(causal).build();
        double resolvedScale = scale > 0 ? scale : 1.0 / Math.sqrt(qShape[qShape.length - 1]);
        AttentionReference ref = attentionReference(q, k, v, resolvedScale, causal, null);

        assertNativeRan("flash_attention", label, op, out -> headMajor(q, k, v, null, resolvedScale, null));
        INDArray[] nativeOut = execAllocated(false, op);
        assertWithinAttentionBounds(ref.out, ref.outBound, nativeOut[0], "flash_attention " + label + " native");
    }

    /**
     * flash_attention on a causal shape: no oneDNN helper runs, and helpers-on stays within the attention bound fitted
     * to its operands ({@link #assertNativeRan}).
     */
    @Test
    void oneDnnFlashAttentionRunsNativeOnCausalShape() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long[] shape = {1, 4, 2, 8};
        INDArray q = attentionInput(shape, 1), k = attentionInput(shape, 2), v = attentionInput(shape, 3);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("flash_attention").addInputs(q, k, v)
                .addFloatingPointArguments(0.0).addBooleanArguments(true).build();
        assertNativeRan("flash_attention", "causal", op, out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /**
     * What an attention call attends, head-major, for the bound fitted to its own operands:
     * <ul>
     *   <li>{@code query [B, heads, Tq, D]}, {@code key [B, kvHeads, Tk, D]} and {@code value [B, kvHeads, Tk, Dv]},
     *       with every key the call may attend. MatmulContractionBound.attentionBound counts each one, a superset of
     *       what a causal, windowed, masked or written-prefix call admits; every term is monotone in the key set, so
     *       the bound only widens.</li>
     *   <li>The additive bias {@code [B, heads, Tq, Tk]}, or {@code null}.</li>
     *   <li>The resolved logits scale.</li>
     *   <li>The dropout keep scale {@code [B, heads, Tq, Tk]} (keep mask times {@code 1 / (1 - p)}), or {@code null}
     *       when no weight is dropped.</li>
     * </ul>
     */
    private static final class AttentionOperands {
        final INDArray query, key, value, bias, keepScale;
        final double scale;

        AttentionOperands(INDArray query, INDArray key, INDArray value, INDArray bias, double scale,
                          INDArray keepScale) {
            this.query = query;
            this.key = key;
            this.value = value;
            this.bias = bias;
            this.scale = scale;
            this.keepScale = keepScale;
        }
    }

    /**
     * {@link AttentionOperands} from the caller-layout q / k / v: rank 4 BSHD {@code [B, S, H, D]}, or rank 3
     * {@code [B, S, D]} with one head. {@code bias} and {@code keepScale} are already head-major.
     */
    private static AttentionOperands headMajor(INDArray q, INDArray k, INDArray v, INDArray bias, double scale,
                                               INDArray keepScale) {
        return new AttentionOperands(headMajorSequence(q), headMajorSequence(k), headMajorSequence(v), bias, scale,
                keepScale);
    }

    /** {@code [B, S, H, D] -> [B, H, S, D]}; {@code [B, S, D] -> [B, 1, S, D]}. */
    private static INDArray headMajorSequence(INDArray x) {
        return x.rank() == 4 ? x.permute(0, 2, 1, 3).dup('c')
                : x.dup('c').reshape('c', x.size(0), 1, x.size(1), x.size(2));
    }

    /** dot_product_attention_v2's scores / logits / mask: rank 4 {@code [B, H, Tq, Tk]} as is, rank 3 {@code [B, Tq, Tk]} as {@code [B, 1, Tq, Tk]}. */
    private static INDArray headMajorScores(INDArray scores) {
        return scores.rank() == 4 ? scores.dup('c')
                : scores.dup('c').reshape('c', scores.size(0), 1, scores.size(1), scores.size(2));
    }

    /** A head-major {@code [B, H, Tq, Dv]} output bound in the output's own layout (BSHD, or {@code [B, Tq, Dv]}). */
    private static INDArray inOutputLayout(INDArray headMajorBound, INDArray output) {
        return output.rank() == 4 ? headMajorBound.permute(0, 2, 1, 3).dup('c')
                : headMajorBound.dup('c').reshape('c', output.shape());
    }

    /**
     * Runs attention {@code op} helpers off and on; no oneDNN helper may run for the op itself. Its nested
     * contractions do run oneDNN's batched matmul when helpers are on (MmulHelper), around native's own softmax on
     * both sides (exp share 0). So every output is held to the bound fitted to the call's own operands:
     * <ul>
     *   <li>the output to MatmulContractionBound.attentionBound;</li>
     *   <li>the published weights (output 1) to attentionWeightsBound;</li>
     *   <li>the logits (output 2) to attentionLogitsBound, where an excluded key's -inf must match exactly;</li>
     *   <li>the dropout mask (output 3) bit for bit, since both sides draw it from one seeded state.</li>
     * </ul>
     * {@code operands} receives the native outputs, because a training-dropout call's keep scale is its published
     * mask, and runs after both executions, so a KV-cache call can hand over its post-write caches.
     */
    private static void assertNativeRan(String op, String why, Supplier<DynamicCustomOp> call,
                                        Function<INDArray[], AttentionOperands> operands) {
        INDArray[] nativeOut = execAllocated(false, call);
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan(op, () -> helperOut[0] = execAllocated(true, call));
        assertFalse(ran, op + " (" + why + "): a oneDNN helper ran for an op no oneDNN row maps (ADR-0184); it must run natively");
        String what = op + " (" + why + ")";
        INDArray[] on = helperOut[0];
        assertEquals(nativeOut.length, on.length, what + ": output count");
        assertTrue(nativeOut.length <= 4, what + ": attention publishes at most the output, weights, logits and mask");
        for (int i = 0; i < nativeOut.length; i++) {
            assertArrayEquals(nativeOut[i].shape(), on[i].shape(), what + " output " + i + ": shape");
            assertEquals(nativeOut[i].dataType(), on[i].dataType(), what + " output " + i + ": dtype");
        }
        if (nativeOut.length > 3) assertSelectBitExact(nativeOut[3], on[3], what + " dropout mask");

        AttentionOperands a = operands.apply(nativeOut);
        double u = MatmulContractionBound.unitRoundoff(nativeOut[0].dataType());
        MatmulContractionBound.assertWithin(what + " output", nativeOut[0], on[0], inOutputLayout(
                MatmulContractionBound.attentionBound(a.query, a.key, a.value, a.bias, a.scale, u, 0.0, a.keepScale),
                nativeOut[0]));
        if (nativeOut.length > 1)
            MatmulContractionBound.assertWithin(what + " weights", nativeOut[1], on[1],
                    MatmulContractionBound.attentionWeightsBound(a.query, a.key, a.bias, a.scale, u, 0.0, a.keepScale,
                            headMajorScores(nativeOut[1])).reshape('c', nativeOut[1].shape()));
        if (nativeOut.length > 2)
            MatmulContractionBound.assertWithin(what + " logits", nativeOut[2], on[2],
                    MatmulContractionBound.attentionLogitsBound(a.query, a.key, a.bias, a.scale, u)
                            .reshape('c', nativeOut[2].shape()));
    }

    /** Grouped KV heads (4 query heads over 2 KV heads): native serves it; no oneDNN helper runs. */
    @Test
    void oneDnnGroupedKvAttentionRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{1, 4, 4, 8}, 1);
        INDArray k = attentionInput(new long[]{1, 4, 2, 8}, 2);
        INDArray v = attentionInput(new long[]{1, 4, 2, 8}, 3);
        assertNativeRan("flash_attention", "grouped KV heads",
                () -> DynamicCustomOp.builder("flash_attention").addInputs(q, k, v).addFloatingPointArguments(0.0)
                        .addBooleanArguments(false).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /** 1 < Sq < Sk causal is BOTTOM_RIGHT aligned (oneDNN's implicit causal mask is top-left only): native serves it. */
    @Test
    void oneDnnBottomRightCausalAttentionRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{1, 3, 2, 8}, 1);
        INDArray k = attentionInput(new long[]{1, 6, 2, 8}, 2);
        INDArray v = attentionInput(new long[]{1, 6, 2, 8}, 3);
        assertNativeRan("flash_attention", "bottom-right causal",
                () -> DynamicCustomOp.builder("flash_attention").addInputs(q, k, v).addFloatingPointArguments(0.0)
                        .addBooleanArguments(true).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /** A sliding window (window 3 over 6 positions): native serves it; no oneDNN helper runs. */
    @Test
    void oneDnnSlidingWindowAttentionRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long[] shape = {1, 6, 2, 8};
        INDArray q = attentionInput(shape, 1), k = attentionInput(shape, 2), v = attentionInput(shape, 3);
        // No tArg: scale 0 = auto, 1 / sqrt(headDim) (FlashAttentionHelper's rule).
        assertNativeRan("sliding_window_attention", "window 3",
                () -> DynamicCustomOp.builder("sliding_window_attention").addInputs(q, k, v)
                        .addIntegerArguments(3).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /** HALF storage: native serves it; no oneDNN helper runs. */
    @Test
    void oneDnnHalfAttentionRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long[] shape = {1, 4, 2, 8};
        INDArray q = attentionInput(shape, 1).castTo(DataType.HALF);
        INDArray k = attentionInput(shape, 2).castTo(DataType.HALF);
        INDArray v = attentionInput(shape, 3).castTo(DataType.HALF);
        assertNativeRan("flash_attention", "HALF storage",
                () -> DynamicCustomOp.builder("flash_attention").addInputs(q, k, v).addFloatingPointArguments(0.0)
                        .addBooleanArguments(false).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    static Stream<Arguments> dotProductAttentionCompositionCases() {
        // label, Q shape, K/V shape, causal, scale (<= 0: 1 / sqrt(D))
        return Stream.of(
                Arguments.of("rank 3 causal", new long[]{2, 5, 8}, new long[]{2, 5, 8}, true, 0.0),
                Arguments.of("rank 3 non-causal Sq < Sk", new long[]{2, 3, 8}, new long[]{2, 6, 8}, false, 0.5),
                Arguments.of("rank 4 causal", new long[]{2, 4, 3, 8}, new long[]{2, 4, 3, 8}, true, 0.0),
                Arguments.of("rank 4 causal Sq < Sk (right-aligned mask)", new long[]{1, 3, 2, 8}, new long[]{1, 6, 2, 8},
                        true, 0.0),
                Arguments.of("rank 4 non-causal scale 1 (no scale step)", new long[]{1, 4, 2, 8}, new long[]{1, 5, 2, 8},
                        false, 1.0));
    }

    /**
     * Eager dot_product_attention_v2 publishes scores and logits, and delegation does not compose Q.K^T, scale,
     * mask, softmax and .V from several vendor ops. No oneDNN helper runs: the native op serves it, equal to
     * helpers off bit for bit and within the FLOAT32 bound of the double reference for out, scores and logits (an
     * excluded key's logit -inf and its weight 0).
     */
    @ParameterizedTest(name = "dot_product_attention_v2 {0}: scores and logits published, native serves it")
    @MethodSource("dotProductAttentionCompositionCases")
    void oneDnnLeavesDotProductAttentionWithScoresAndLogitsToNative(String label, long[] qShape, long[] kvShape,
                                                                   boolean causal, double scale) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(qShape, 1);
        INDArray k = attentionInput(kvShape, 2);
        INDArray v = attentionInput(kvShape, 3);
        // Input order is queries, values, keys; inference, so no keep mask is drawn.
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("dot_product_attention_v2").addInputs(q, v, k)
                .addFloatingPointArguments(scale, 0.0).addBooleanArguments(causal, false).build();
        double resolvedScale = scale > 0 ? scale : 1.0 / Math.sqrt(qShape[qShape.length - 1]);
        AttentionReference ref = attentionReference(q, k, v, resolvedScale, causal, null);
        String what = "dot_product_attention_v2 " + label;

        assertNativeRan("dot_product_attention_v2", "scores and logits published", op,
                out -> headMajor(q, k, v, null, resolvedScale, null));
        INDArray[] nativeOut = execAllocated(false, op);
        assertEquals(3, nativeOut.length, what + ": output, scores and logits");
        assertWithinAttentionBounds(ref.out, ref.outBound, nativeOut[0], what + " output");
        assertWithinAttentionBounds(ref.scores, ref.scoresBound, nativeOut[1], what + " scores");
        assertWithinAttentionBounds(ref.logits, ref.logitsBound, nativeOut[2], what + " logits");
    }

    /** A rank-2 value mask: the shared contract declines "query/value mask" for every lane, so native runs. */
    @Test
    void oneDnnAttentionWithValueMasksRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{2, 3, 8}, 1);
        INDArray k = attentionInput(new long[]{2, 4, 8}, 2);
        INDArray v = attentionInput(new long[]{2, 4, 8}, 3);
        INDArray valueMask = Nd4j.createFromArray(new float[][]{{1, 1, 0, 1}, {1, 0, 1, 1}});
        // The masked keys' -inf logits and zero weights must match exactly; the bound counts every key.
        assertNativeRan("dot_product_attention_v2", "value mask",
                () -> DynamicCustomOp.builder("dot_product_attention_v2")
                        .addInputs(q, v, k, Nd4j.empty(DataType.FLOAT), valueMask)
                        .addFloatingPointArguments(0.0, 0.0).addBooleanArguments(false, false).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /** Training dropout draws a keep mask: the contract declines "dropout", so native runs (same RNG seed). */
    @Test
    void oneDnnAttentionWithTrainingDropoutRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{2, 3, 8}, 1);
        INDArray k = attentionInput(new long[]{2, 4, 8}, 2);
        INDArray v = attentionInput(new long[]{2, 4, 8}, 3);
        assertNativeRan("dot_product_attention_v2", "training dropout", () -> {
            Nd4j.getRandom().setSeed(12345);
            return DynamicCustomOp.builder("dot_product_attention_v2").addInputs(q, v, k)
                    .addFloatingPointArguments(0.0, 0.5).addBooleanArguments(false, true).build();
        }, out -> {
            // forwardMasked step 3: a kept weight is scaled by 1 / (1 - p) = 2 (p = 0.5); the published mask
            // (output 3, checked bit-exact first) is the keep mask, so the keep scale is mask * 2.
            INDArray keepScale = headMajorScores(out[3]).castTo(DataType.DOUBLE).muli(1.0 / (1.0 - 0.5));
            return headMajor(q, k, v, null, 1.0 / Math.sqrt(8), keepScale);
        });
    }

    /**
     * Inference with dropout > 0 publishes a fourth (all-ones keep-mask) output that no vendor op writes, so
     * native runs.
     */
    @Test
    void oneDnnAttentionWithThePublishedKeepMaskRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{2, 3, 8}, 1);
        INDArray k = attentionInput(new long[]{2, 4, 8}, 2);
        INDArray v = attentionInput(new long[]{2, 4, 8}, 3);
        // Inference: no weight is dropped (the all-ones mask is checked bit-exact), so no keep scale.
        assertNativeRan("dot_product_attention_v2", "inference keep-mask output",
                () -> DynamicCustomOp.builder("dot_product_attention_v2").addInputs(q, v, k)
                        .addFloatingPointArguments(0.0, 0.25).addBooleanArguments(false, false).build(),
                out -> headMajor(q, k, v, null, 1.0 / Math.sqrt(8), null));
    }

    /**
     * An additive bias with scores/logits published: no oneDNN helper takes the call (a vendor softmax returns
     * NaN for a row the bias excludes entirely, where native returns zeros), so native runs.
     */
    @Test
    void oneDnnAttentionWithScoresAndAdditiveBiasRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{1, 3, 2, 8}, 1);
        INDArray k = attentionInput(new long[]{1, 4, 2, 8}, 2);
        INDArray v = attentionInput(new long[]{1, 4, 2, 8}, 3);
        INDArray bias = attentionInput(new long[]{1, 2, 3, 4}, 4);
        // bias [B, H, Tq, Tk] = [1, 2, 3, 4] is already head-major.
        assertNativeRan("dot_product_attention_v2", "additive bias with scores/logits",
                () -> DynamicCustomOp.builder("dot_product_attention_v2")
                        .addInputs(q, v, k, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), bias)
                        .addFloatingPointArguments(0.0, 0.0).addBooleanArguments(false, false).build(),
                out -> headMajor(q, k, v, bias, 1.0 / Math.sqrt(8), null));
    }

    /**
     * The in-place KV-cache write (caches 5/6 at cache position 7): no vendor op writes a cache, so native runs;
     * both caches and every output match helpers off.
     */
    @Test
    void oneDnnAttentionWithInPlaceKvCacheWriteRunsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray q = attentionInput(new long[]{1, 1, 2, 8}, 1);
        INDArray k = attentionInput(new long[]{1, 1, 2, 8}, 2);
        INDArray v = attentionInput(new long[]{1, 1, 2, 8}, 3);
        INDArray keyCacheSeed = attentionInput(new long[]{1, 6, 2, 8}, 4);
        INDArray valueCacheSeed = attentionInput(new long[]{1, 6, 2, 8}, 5);
        INDArray position = Nd4j.createFromArray(new long[]{3});
        INDArray[][] caches = new INDArray[2][];
        boolean[] second = {false};
        Supplier<DynamicCustomOp> call = () -> {
            INDArray keyCache = keyCacheSeed.dup();
            INDArray valueCache = valueCacheSeed.dup();
            caches[second[0] ? 1 : 0] = new INDArray[]{keyCache, valueCache};
            second[0] = true;
            return DynamicCustomOp.builder("dot_product_attention_v2")
                    .addInputs(q, v, k, Nd4j.empty(DataType.FLOAT), Nd4j.empty(DataType.FLOAT), keyCache, valueCache,
                            position)
                    .addFloatingPointArguments(0.0, 0.0).addBooleanArguments(true, false).build();
        };
        // Attention reads the post-write caches (Tv = the cache length, the shape function's in-place rule); the
        // native run's caches[0] is every key either side may attend (the bound counts the whole cache).
        assertNativeRan("dot_product_attention_v2", "in-place KV-cache write", call,
                out -> headMajor(q, caches[0][0], caches[0][1], null, 1.0 / Math.sqrt(8), null));
        assertSelectBitExact(caches[0][0], caches[1][0], "key cache after the in-place write");
        assertSelectBitExact(caches[0][1], caches[1][1], "value cache after the in-place write");
    }

    // ───────────── retired oneDNN helpers: identity and gruCell (ADR-0159) ─────────────
    //
    // identity's hand reorder copy is retired: a vendor copy adds nothing over native's, and no region states a
    // pure copy (the cuDNN identity precedent, §3o). gruCell's hand helper is retired too: the op publishes r, u
    // and c, which no vendor RNN primitive exposes, and the helper's eltwise_logistic / tanh post-ops were outside
    // the trust domain. Both must now run natively, with no oneDNN helper, and match helpers-off bit for bit.

    @Test
    void oneDnnIdentityHelperIsRetired() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        INDArray x = axpyValues(4 * 9, 1).reshape(4, 9);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("identity").addInputs(x).build();
        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("identity", () -> helperOut[0] = execAllocated(true, op)),
                "identity: no oneDNN helper may run (the hand reorder copy is retired)");
        assertSelectBitExact(nativeOut[0], helperOut[0][0], "identity");
    }

    @Test
    void oneDnnGruCellHelperIsRetired() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "oneDNN not compiled in");
        long bS = 3, nIn = 4, nU = 5;
        INDArray x = smallIntegers(new long[]{bS, nIn}, 1).divi(8);
        INDArray hI = smallIntegers(new long[]{bS, nU}, 2).divi(8);
        INDArray wru = smallIntegers(new long[]{nIn + nU, 2 * nU}, 3).divi(16);
        INDArray wc = smallIntegers(new long[]{nIn + nU, nU}, 4).divi(16);
        INDArray bru = smallIntegers(new long[]{2 * nU}, 5).divi(16);
        INDArray bc = smallIntegers(new long[]{nU}, 6).divi(16);
        Supplier<DynamicCustomOp> op = () -> DynamicCustomOp.builder("gruCell").addInputs(x, hI, wru, wc, bru, bc).build();
        INDArray[] nativeOut = execAllocated(false, op);
        INDArray[][] helperOut = new INDArray[1][];
        assertFalse(helperRan("gruCell", () -> helperOut[0] = execAllocated(true, op)),
                "gruCell: no oneDNN helper may run (no vendor RNN primitive publishes r / u / c)");
        assertEquals(4, helperOut[0].length, "gruCell publishes r, u, c and h");
        // gruCell itself has no helper (asserted above), but its native body invokes applyTransform(Sigmoid/Tanh),
        // which dispatches to oneDNN eltwise_logistic/eltwise_tanh (1-2 ULP) when helpers are enabled.
        for (int i = 0; i < 4; i++) {
            assertArrayEquals(nativeOut[i].shape(), helperOut[0][i].shape(), "gruCell output " + i + ": shape");
            assertEquals(nativeOut[i].dataType(), helperOut[0][i].dataType(), "gruCell output " + i + ": dtype");
            float[] e = nativeOut[i].castTo(DataType.FLOAT).data().asFloat();
            float[] a = helperOut[0][i].castTo(DataType.FLOAT).data().asFloat();
            for (int j = 0; j < e.length; j++) {
                float tol = Math.max(4f * Math.ulp(e[j]), 1e-6f);
                assertTrue(Math.abs(e[j] - a[j]) <= tol,
                        "gruCell output " + i + " @ " + j + ": native=" + e[j] + " helper=" + a[j] + " tol=" + tol);
            }
        }
    }

    // ───────────── xw_plus_b: CONTRACT_EPILOGUE/1's own BIAS epilogue (ADR-0159) ─────────────
    //
    // eagerContractEpilogueMappings once constrained epilogue_family/epilogue_bias without projecting them, so
    // decodeContractEpilogue found no own epilogue on the resolved call and the oneDNN matmul ran the bare
    // contraction: the bias was silently dropped while the helper still recorded itself as having run. The DSP
    // epilogue-fusion parity tests never reach that decode (their matmul is a plain CONTRACT/1 region that claims a
    // downstream offer), so this pins it eagerly: the helper must run, agree with native, and differ from the bare
    // product by exactly the bias (the negative control a dropped bias fails).

    private static INDArray xwPlusB(boolean helpers, INDArray x, INDArray w, INDArray b) {
        return withHelpers(helpers,
                () -> Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x, w, b).build())[0].dup());
    }

    static Stream<Arguments> xwPlusBShapes() {
        return Stream.of(Arguments.of((Object) new long[]{5, 7}), Arguments.of((Object) new long[]{2, 5, 7}));
    }

    @ParameterizedTest(name = "xw_plus_b x={0} applies its own bias through oneDNN")
    @MethodSource("xwPlusBShapes")
    void oneDnnXwPlusBAppliesItsOwnBias(long[] xShape) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        final int k = 7;
        final int n = 3;
        INDArray x = input(DataType.FLOAT, xShape, "xw_plus_b");
        INDArray w = input(DataType.FLOAT, new long[]{k, n}, "xw_plus_b");
        float[] bias = {3.0f, -5.0f, 7.0f};
        INDArray b = Nd4j.createFromArray(bias);
        String what = "xw_plus_b x=" + Arrays.toString(xShape);

        INDArray nativeOut = xwPlusB(false, x, w, b);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan("xw_plus_b", () -> helperOut[0] = xwPlusB(true, x, w, b)),
                what + ": the derived oneDNN CONTRACT_EPILOGUE/1 helper did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");

        double[] bare = withHelpers(false, () -> x.castTo(DataType.DOUBLE).reshape(-1, k)
                .mmul(w.castTo(DataType.DOUBLE))).data().asDouble();
        double[] sumAbs = withHelpers(false, () -> Transforms.abs(x.castTo(DataType.DOUBLE), true).reshape(-1, k)
                .mmul(Transforms.abs(w.castTo(DataType.DOUBLE), true))).data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(bare.length, a.length, what + ": length mismatch");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), what + ": dtype mismatch");
        double[] magnitude = new double[a.length];
        for (int i = 0; i < a.length; i++) magnitude[i] = sumAbs[i] + Math.abs(bias[i % n]);
        // The vendor's summation order is not exposed, so the helper is held to the contraction envelope of native's
        // result (ADR-0184 decision 5): the k products and the bias are k + 1 rounded terms.
        double[] limit = MatmulContractionBound.boundFromMagnitude(Nd4j.createFromArray(magnitude), k + 1,
                MatmulContractionBound.unitRoundoff(DataType.FLOAT)).dup('c').data().asDouble();
        MatmulContractionBound.assertWithin(what, nativeOut, helperOut[0], Nd4j.createFromArray(limit));
        for (int i = 0; i < a.length; i++) {
            double biasValue = bias[i % n];
            assertTrue(Math.abs((a[i] - bare[i]) - biasValue) <= limit[i],
                    what + " @ " + i + ": helper=" + a[i] + " is not the bare product " + bare[i] + " plus bias "
                            + biasValue + " (a dropped CONTRACT_EPILOGUE/1 bias)");
        }
    }

    // ───────────── batchnorm: the channel axis comes from NormRegion::featureAxes (ADR-0159 §3q) ─────────────
    //
    // NormContract's SUPPLIED_MOMENTS sets the region's `axes` to the REDUCED complement of batchnorm's feature axes
    // (native's excludedAxes). OneDnnBatchNormPrimitive read that list as the channel axis, so every real batchnorm
    // call ({0,2,3} for NCHW) declined and stayed native. decodeNormRegion now derives featureAxes once; this pins
    // that the oneDNN helper RUNS for channels-first, channels-last and rank-2 calls, agrees with an
    // independent double reference within the FLOAT32 rounding bound, and equals native bit for bit.

    private static INDArray batchnorm(boolean helpers, INDArray x, INDArray mean, INDArray variance, INDArray gamma,
                                      INDArray beta, double epsilon, int axis) {
        return withHelpers(helpers, () -> {
            boolean affine = gamma != null;
            DynamicCustomOp.DynamicCustomOpsBuilder op = DynamicCustomOp.builder("batchnorm")
                    .addIntegerArguments(affine ? 1 : 0, affine ? 1 : 0, axis)
                    .addFloatingPointArguments(epsilon);
            if (affine) {
                op.addInputs(x, mean, variance, gamma, beta);
            } else {
                op.addInputs(x, mean, variance);
            }
            return Nd4j.exec(op.build())[0].dup();
        });
    }

    static Stream<Arguments> batchnormLayouts() {
        return Stream.of(
                Arguments.of(new long[]{2, 3, 4, 5}, 1, true),
                Arguments.of(new long[]{2, 3, 4, 5}, 1, false),
                Arguments.of(new long[]{2, 4, 5, 3}, 3, true),
                Arguments.of(new long[]{4, 8}, 1, true),
                Arguments.of(new long[]{2, 3, 2, 4, 5}, 1, true));
    }

    @ParameterizedTest(name = "batchnorm x={0} channel axis {1} affine={2} runs through oneDNN")
    @MethodSource("batchnormLayouts")
    void oneDnnBatchnormRunsOnItsChannelAxis(long[] shape, int axis, boolean affine) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(oneDnnCompiledIn(), "HAVE_ONEDNN is not compiled in");
        final double epsilon = 1e-5;
        final int channels = (int) shape[axis];
        INDArray x = input(DataType.FLOAT, shape, "batchnorm");
        double[] meanValues = new double[channels];
        double[] varianceValues = new double[channels];
        double[] gammaValues = new double[channels];
        double[] betaValues = new double[channels];
        for (int c = 0; c < channels; c++) {
            meanValues[c] = 0.25 * c - 0.5;
            varianceValues[c] = 0.5 + 0.375 * c;
            gammaValues[c] = 1.5 - 0.25 * c;
            betaValues[c] = 0.125 * c - 0.75;
        }
        INDArray mean = Nd4j.createFromArray(meanValues).castTo(DataType.FLOAT);
        INDArray variance = Nd4j.createFromArray(varianceValues).castTo(DataType.FLOAT);
        INDArray gamma = affine ? Nd4j.createFromArray(gammaValues).castTo(DataType.FLOAT) : null;
        INDArray beta = affine ? Nd4j.createFromArray(betaValues).castTo(DataType.FLOAT) : null;
        String what = "batchnorm x=" + Arrays.toString(shape) + " axis=" + axis + " affine=" + affine;

        INDArray nativeOut = batchnorm(false, x, mean, variance, gamma, beta, epsilon, axis);
        INDArray[] helperOut = new INDArray[1];
        assertTrue(helperRan("batchnorm",
                        () -> helperOut[0] = batchnorm(true, x, mean, variance, gamma, beta, epsilon, axis)),
                what + ": the derived oneDNN NORM/1 batchnorm helper did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");

        long channelStride = 1;
        for (int d = axis + 1; d < shape.length; d++) channelStride *= shape[d];
        // The FLOAT32-stored inputs, read back exactly, so the reference sees what both paths saw.
        double[] xs = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] ms = mean.castTo(DataType.DOUBLE).data().asDouble();
        double[] vs = variance.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < xs.length; i++) {
            int c = (int) ((i / channelStride) % channels);
            double g = affine ? (float) gammaValues[c] : 1.0;
            double b = affine ? (float) betaValues[c] : 0.0;
            double inv = 1.0 / Math.sqrt(vs[c] + epsilon);
            double reference = (xs[i] - ms[c]) * inv * g + b;
            // (x - mean), the inverse std, the scale and the shift each round once in FLOAT32, in either order.
            double bound = 8.0 * FLOAT_EPSILON * ((Math.abs(xs[i]) + Math.abs(ms[c])) * inv * Math.abs(g) + Math.abs(b));
            assertTrue(Math.abs(a[i] - reference) <= bound,
                    what + " @ " + i + ": helper=" + a[i] + " reference=" + reference + " exceeds bound " + bound);
        }
        // batchnorm with supplied moments is the BATCH_NORM fold family (FoldFamilyOfRow.h): no fold, but the vendor
        // evaluates the elementwise epilogue in its own order, so it is held to ceiling * M with
        // M = |gamma_c| r_c |x - mean_c| + |beta_c| (FoldMagnitude.batchNorm, which reads the channel last).
        int rank = shape.length;
        long[] toLast = new long[rank];
        long[] back = new long[rank];
        for (int d = 0, j = 0; d < rank; d++) if (d != axis) toLast[j++] = d;
        toLast[rank - 1] = axis;
        for (int d = 0; d < rank; d++) back[(int) toLast[d]] = d;
        INDArray magnitude = FoldMagnitude.batchNorm(x.permute(toLast), mean, variance, gamma, beta, epsilon)
                .permute(back);
        KernelCatalogComparison.assertFoldMatchesNative(oneDnnFoldEngine(), FoldUlp.Family.BATCH_NORM,
                what + " helper vs native", nativeOut, helperOut[0], magnitude, 1, 0.0);
    }
}
