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
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.enums.WeightsFormat;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.layers.convolution.Pooling2D.Divisor;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.DeConv3DConfig;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.BackendManager;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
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
 * Parity for cuDNN's ADR-0155 derived-delegation migration (CUDA backend, cuDNN compiled in). Mirrors
 * {@link DerivedDelegationHelperParityTest}'s oneDNN coverage, scoped to what the cuDNN migration pass actually
 * changed or inventoried:
 * <ul>
 *     <li>{@code relu} (platform/cudnn/activations.cu): converted this pass from a hand-written
 *     PLATFORM_IMPL/PLATFORM_CHECK to a DerivedDelegationHelper over the central ELEMENTWISE/1 region
 *     (kernelspec::elementwiseRegionMapping, HALF/FLOAT32/DOUBLE, EpilogueActivation::RELU, no approximate-
 *     transcendental declaration needed: CUDNN_ACTIVATION_RELU is max(x, 0), exact). {@link #cudnnReluIsDerivedAndBitExact}
 *     proves admission through op timing, the DERIVED census state, and bit-exact agreement over NaN, signed
 *     zeros, infinities, subnormals and an ordinary sweep.</li>
 *     <li>{@code reduce_sum} / {@code reduce_mean} / {@code reduce_prod} (platform/cudnn/reduce.cu): already
 *     derived before this pass (REDUCE/1, {@code CudnnReduceExecutor}). {@link #cudnnReduceIsDerivedAndWithinBound}
 *     is this pass's regression baseline for that existing conversion -- it was NOT touched, and this test proves
 *     it still is not broken by the relu edit in the same directory.</li>
 *     <li>{@code sigmoid} / {@code tanh} (platform/cudnn/activations.cu): converted
 *     to approximate-transcendental ELEMENTWISE/1 entries (HALF/FLOAT32/DOUBLE, no exact-domain claim --
 *     none is proven for cuDNN's forward sigmoid/tanh). {@link #cudnnSigmoidTanhRunWithinDeclaredBound} proves
 *     the admission (within the declared delegation bound), plus the DERIVED census
 *     state. {@code silu}
 *     (platform/cudnn/transform.cu) joined the same two parameterized tests. Its former hand-written
 *     PLATFORM_IMPL ran CUDNN_ACTIVATION_SWISH with no
 *     approximate-transcendental check at all (a numerics bypass, unlike every sibling row here);
 *     it is now an elementwiseRegionMapping row that declares its approximate-transcendental bit like sigmoid/tanh.</li>
 *     <li>{@code reduce_norm1} / {@code reduce_norm2} / {@code reduce_norm_max}: REDUCE/1 rows with an ABS or
 *     SQUARE premap ({@code kernelspec::reducePreMapRegionMapping}), registered for HALF, FLOAT32 and DOUBLE.
 *     {@link #cudnnReduceNormIsDerivedAndWithinBound} proves each runs through cuDNN, agrees with native
 *     (bit-exactly for norm_max), and reports DERIVED in the census. {@code elu_bp} (activations.cu) is an
 *     ACTIVATION_GRADIENT row ({@code kernelspec::activationGradientMapping},
 *     {@code CudnnActivationGradientPrimitive}); see {@link #cudnnEluBpIsDerivedAndAgrees}, which proves it
 *     reports DERIVED.</li>
 *     <li>{@code avgpool2d} / {@code maxpool2d}: NOT converted. The central POOL/1 builder
 *     ({@code kernelspec::windowRegionMapping}, graph/kernelspec/impl/RowDispatch.cpp) has no dtype parameter at
 *     all and hardcodes FLOAT32 storage/compute; the hand-written cuDNN pooling helpers admit HALF/FLOAT32/DOUBLE
 *     (cudnnUtils.cu's {@code pooling2dCudnnUsable}). Converting now would either silently drop cuDNN
 *     acceleration for HALF/DOUBLE pooling, or require registering both a derived and a hand-written helper for
 *     the same op on ENGINE_CUDA, which {@code OpRegistrator::registerHelper} rejects by throwing
 *     (DerivedDelegationHelper.h's own doc comment). {@link #handWrittenCudnnRowsStillRunAndAgree} also covers
 *     maxpool2d/avgpool2d at HALF and DOUBLE to make that FLOAT32-only central gap concrete: those dtypes still
 *     run the (untouched) hand-written helper and still agree with native, and the census carries no
 *     {@code cudnn_pool_eager} rows at all because none were registered.</li>
 *     <li><b>ADR-0159 revision:</b> every row above now runs through ONE composed backend
 *     ({@code kernelspec::registerDelegationBackendProvider}, {@code cudnnPrimitives.h}/{@code cudnnOps.cu}) under
 *     a single device profile {@code cudnn_delegation_eager} (replacing the per-family
 *     {@code cudnn_elementwise_eager} / {@code cudnn_reduce_eager} profiles the paragraphs above still name), so
 *     every census key below reads {@code "cudnn_delegation_eager " + row}. {@code add} / {@code subtract} /
 *     {@code multiply} (platform/cudnn/optensor.cu, deleted) and {@code biasadd} (platform/cudnn/biasadd.cu,
 *     deleted) are new ELEMENTWISE_BINARY/1 rows on the same backend ({@link #cudnnOpTensorIsDerivedAndWithinBound}
 *     and {@link #cudnnBiasaddAgreesWithNativeWhenDerived}). The census-key assumption here (that
 *     {@code registerDelegationBackend} reports through the same {@code COVERAGE_DELEGATION_EAGER} census as
 *     {@code registerDerivedDelegationHelpers}) is UNVERIFIED pending the coordinator's DelegationBackend.cpp.</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class CudnnDerivedDelegationParityTest {

    private static boolean cudaBackendWithCudnn() {
        return !Nd4j.getEnvironment().isCPU()
                && Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_CUDNN");
    }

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

    /** The cuDNN delegation helper's device engine: the {@code <device>} of the catalog's COVERAGE_DELEGATION_ULP lines. */
    private static final String CUDNN_DELEGATION_DEVICE = "cudnn_delegation_eager";

    /**
     * Runs {@code body} with native op timing and returns whether a CUDA-engine helper (cuDNN registers its
     * delegation backend on ENGINE_CUDA, cudnnOps.cu) executed for {@code op}.
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.CUDA, body);
    }

    /** {@code COVERAGE_DELEGATION_EAGER <device> <engine> <row> <DERIVED|HAND_WRITTEN>} lines, keyed "device row". */
    private static Map<String, String> delegationCensus() {
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        return states;
    }

    // ───────────────────────── relu: converted this pass ─────────────────────────

    /** NaN (both signs), signed zeros, infinities, subnormals, a tie at the cutoff, and an ordinary sweep. */
    private static INDArray reluInput(DataType type) {
        List<Double> values = new ArrayList<>(Arrays.asList(
                Double.NaN, -Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                (double) Float.MIN_VALUE, (double) -Float.MIN_VALUE, 1e-40, -1e-40,
                (double) Float.MIN_NORMAL, (double) -Float.MIN_NORMAL,
                1.0, -1.0, 1e30, -1e30, 1e300, -1e300));
        for (int i = 0; i < 97; i++) values.add(((i * 37) % 97) / 8.0 - 6.0);
        double[] raw = values.stream().mapToDouble(Double::doubleValue).toArray();
        return Nd4j.createFromArray(raw).castTo(type);
    }

    private static INDArray relu(boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("relu").addInputs(x).addFloatingPointArguments(0.0).build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    static Stream<Arguments> reluCases() {
        return Stream.of(
                Arguments.of(DataType.HALF), Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    @ParameterizedTest(name = "relu {0}")
    @MethodSource("reluCases")
    void cudnnReluIsDerivedAndBitExact(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = reluInput(type);
        String what = "relu " + type;

        INDArray nativeOut = relu(false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("relu", () -> helperOut[0] = relu(true, x));
        assertTrue(ran, what + ": the derived cuDNN ELEMENTWISE helper never ran");

        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        double[] in = x.castTo(DataType.DOUBLE).data().asDouble();
        if (type == DataType.DOUBLE) {
            double[] e = nativeOut.data().asDouble();
            double[] a = helperOut[0].data().asDouble();
            for (int i = 0; i < e.length; i++)
                assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]),
                        what + " @ " + i + " x=" + in[i] + ": native=" + e[i] + " helper=" + a[i]);
        } else {
            // HALF round-trips through float data() on this backend; compare as float bits either way, which is
            // also exactly what RELU can change (max(x, 0) never introduces a rounding difference beyond storage).
            float[] e = nativeOut.castTo(DataType.FLOAT).data().asFloat();
            float[] a = helperOut[0].castTo(DataType.FLOAT).data().asFloat();
            for (int i = 0; i < e.length; i++)
                assertEquals(Float.floatToIntBits(e[i]), Float.floatToIntBits(a[i]),
                        what + " @ " + i + " x=" + in[i] + ": native=" + e[i] + " helper=" + a[i]);
        }

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager relu"),
                "relu should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── REDUCE/1 rows: reduce_{sum,mean,prod,norm1,norm2,max,min,norm_max} ─────────────────────────

    private static INDArray reduceInput(DataType type, long[] shape, String op) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++)
            values[i] = op.equals("reduce_prod") ? 1.0 + ((i % 7) - 3) * 0.01 : ((i * 37) % 101) / 17.0 - 2.9;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray reduce(String op, boolean helpers, INDArray x, int[] axes, boolean keepDims) {
        return withHelpers(helpers, () -> {
            INDArray axesArray = axes.length == 0 ? Nd4j.empty(DataType.INT) : Nd4j.createFromArray(axes);
            DynamicCustomOp call = DynamicCustomOp.builder(op).addInputs(x, axesArray)
                    .addBooleanArguments(keepDims).build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    private static Stream<Arguments> cudnnReduceCasesFor(String... ops) {
        List<Arguments> out = new ArrayList<>();
        long[] rank2 = {6, 9};
        long[] rank4 = {2, 3, 4, 5};
        for (String op : ops) {
            for (DataType type : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE}) {
                out.add(Arguments.of(op, type, rank2, new int[]{1}, true));
                out.add(Arguments.of(op, type, rank2, new int[]{1}, false));
                out.add(Arguments.of(op, type, rank4, new int[]{1, 2}, true));
            }
        }
        return out.stream();
    }

    // Library-order folds (ADR-0180): cudnnReduceRows() registers reduce_tensor_add/avg/mul/norm1/norm2 as SUM or
    // PROD folds, and cudnnReduceTensor folds in its own order, not native's sequential one
    // (kCudnnReduceSemantics, nativeFoldOrder = false). A floating sum or product rounds by order, so every row
    // admits and is held to the vendor fold envelope (cudnnLibraryOrderReduceWithinFoldBound).
    static Stream<Arguments> cudnnLibraryOrderReduceCases() {
        return cudnnReduceCasesFor("reduce_sum", "reduce_mean", "reduce_prod", "reduce_norm1", "reduce_norm2");
    }

    // NaN rule (ADR-0182): native reduce_max / reduce_min / reduce_norm_max keep the FIRST NaN with its exact bits,
    // and the rows pin that policy, while reduceTensorCUDNN launches MAX/MIN/AMAX with CUDNN_NOT_PROPAGATE_NAN, which
    // skips a NaN element (kCudnnReduceSemantics, SKIPS_TO_IDENTITY). Admission is value-independent, so these rows
    // decline at every floating dtype.
    static Stream<Arguments> cudnnNanSkipReduceCases() {
        return cudnnReduceCasesFor("reduce_max", "reduce_min", "reduce_norm_max");
    }

    @ParameterizedTest(name = "{0} {1} keepDims={4}")
    @MethodSource("cudnnNanSkipReduceCases")
    void cudnnNanSkipReduceDeclines(String op, DataType type, long[] shape, int[] axes, boolean keepDims) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = reduceInput(type, shape, op);
        String what = op + " " + type + " keepDims=" + keepDims;

        INDArray nativeOut = reduce(op, false, x, axes, keepDims);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, axes, keepDims));
        assertFalse(ran, what + ": the cuDNN REDUCE/1 row ran although "
                + "CUDNN_NOT_PROPAGATE_NAN skips the NaN native keeps");
        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should stay registered (DERIVED) in the eager-delegation census: " + states);
    }

    // The library-order rows admit (ADR-0180). cuDNN's engine is an eager
    // vendor, whose fold order is VENDOR (FoldUlpBounds.h), so each result is held to the worst-case fold envelope at
    // the call's own length, scaled by the fold's magnitude M (KernelCatalogComparison.assertFoldMatchesNative).
    @ParameterizedTest(name = "{0} {1} keepDims={4}")
    @MethodSource("cudnnLibraryOrderReduceCases")
    void cudnnLibraryOrderReduceWithinFoldBound(String op, DataType type, long[] shape, int[] axes,
                                                boolean keepDims) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = reduceInput(type, shape, op);
        String what = op + " " + type + " keepDims=" + keepDims;

        INDArray nativeOut = reduce(op, false, x, axes, keepDims);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, axes, keepDims));
        assertTrue(ran, what + ": the cuDNN REDUCE/1 row did not run");

        long[] dims = new long[axes.length];
        long n = 1;
        for (int i = 0; i < axes.length; i++) {
            dims[i] = axes[i];
            n *= shape[axes[i]];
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
        String engine = ContractionUlp.helperEngine(CUDNN_DELEGATION_DEVICE, ContractionUlp.inventoryReport());
        assertNotNull(engine, what + ": the catalog inventory carries no CONTRACTION_HELPER_ENGINE alias for "
                + CUDNN_DELEGATION_DEVICE);
        KernelCatalogComparison.assertFoldMatchesNative(engine, family, what, nativeOut, helperOut[0], magnitude,
                n, 0.0);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── matmul: CONTRACT/1 row via the backend graph API ─────────────────────────
    //
    // FLOAT, HALF (storage computed at FLOAT32, cudnnMatmulComputesHalf()-gated) and BFLOAT16 (storage
    // computed at FLOAT32, cudnnMatmulComputesBfloat16()-gated -- sm_80+/Ampere only, checked below via
    // the device's own real getComputeCapability() since that gate is per-device, not per-library-version
    // -- cudnnOps.cu's cudnnMatmulRows()), with and without transposeA/transposeB, through
    // CudnnMatmulPrimitive (cudnnPrimitives.h/.cu). transposeA/transposeB are the matmul op's own iArgs
    // (Mmul.java); the operand STORED shape swaps row/col so the op's declared transpose produces an
    // [m, n] result in every case. Batch-broadcast cases (rank-mismatched prefixes, size-1 batch dims)
    // are covered separately below (cudnnMatmulBroadcastCases) since they need batched operands, not a
    // bare 2D pair.

    private static INDArray matmulOperand(DataType type, long rows, long cols, int seed) {
        long length = rows * cols;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37 + seed) % 101) / 17.0 - 2.9;
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(type);
    }

    private static INDArray matmulOperand(DataType type, long[] batch, long rows, long cols, int seed) {
        long[] shape = new long[batch.length + 2];
        System.arraycopy(batch, 0, shape, 0, batch.length);
        shape[batch.length] = rows;
        shape[batch.length + 1] = cols;
        long length = 1;
        for (long d : shape) length *= d;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37 + seed) % 101) / 17.0 - 2.9;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray matmul(boolean helpers, INDArray a, INDArray b, boolean transposeA, boolean transposeB) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("matmul").addInputs(a, b)
                    .addIntegerArguments(transposeA ? 1 : 0, transposeB ? 1 : 0).build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    private static boolean cudaDeviceComputesBfloat16Matmul() {
        DeviceDescriptor device = BackendManager.getInstance().device(DeviceType.CUDA_GPU, 0);
        return device != null && device.getComputeCapability() >= 8.0;
    }

    static Stream<Arguments> cudnnMatmulCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16}) {
            out.add(Arguments.of(type, false, false));
            out.add(Arguments.of(type, true, false));
            out.add(Arguments.of(type, false, true));
            out.add(Arguments.of(type, true, true));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "matmul {0} transposeA={1} transposeB={2}")
    @MethodSource("cudnnMatmulCases")
    void cudnnMatmulIsDerivedAndWithinBound(DataType type, boolean transposeA, boolean transposeB) {
        // cudnnMatmulComputesHalf() (cudnnPrimitives.cu) is a C++-only capability gate with no JNI binding;
        // cudaBackendWithCudnn()'s own HAVE_CUDNN check already implies it on every build this project ships
        // (CudnnVersionProvider's FLOAT16_COMPUTE capability is unconditional whenever cuDNN is available), so
        // the HALF row is registered whenever this assumption holds.
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        // BFLOAT16 is a per-device compute-capability gate (sm_80+/Ampere), unlike HALF's per-library-version
        // one, so it cannot be implied by cudaBackendWithCudnn() alone -- cudnnMatmulComputesBfloat16()
        // (cudnnPrimitives.cu) is also C++-only with no JNI binding, so this reads the SAME sm fact through
        // the device's own Java-visible DeviceDescriptor.getComputeCapability() instead.
        if (type == DataType.BFLOAT16)
            assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 matmul");
        final long m = 6, k = 9, n = 5;
        INDArray a = matmulOperand(type, transposeA ? k : m, transposeA ? m : k, 0);
        INDArray b = matmulOperand(type, transposeB ? n : k, transposeB ? k : n, 11);
        String what = "matmul " + type + " transposeA=" + transposeA + " transposeB=" + transposeB;

        INDArray nativeOut = matmul(false, a, b, transposeA, transposeB);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("matmul", () -> helperOut[0] = matmul(true, a, b, transposeA, transposeB));
        assertTrue(ran, what + ": the cuDNN CONTRACT/1 matmul row never ran");

        MatmulContractionBound.assertWithin(what, nativeOut, helperOut[0], MatmulContractionBound.boundFromMagnitude(
                matmul(false, Transforms.abs(a, true), Transforms.abs(b, true), transposeA, transposeB), k,
                MatmulContractionBound.unitRoundoff(type)));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager matmul"),
                what + ": matmul should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────── matmul batch broadcast: rank-mismatched prefixes and size-1 batch dims ─────────────────
    //
    // The backend graph API has no broadcast attribute of its own (CudnnMatmulPrimitive::capability()'s own
    // comment); CudnnMatmulPrimitive encodes a broadcast batch axis as a zero-stride tensor-descriptor axis
    // instead. batchA/batchB are each operand's own batch prefix (before the trailing [rows, cols] pair);
    // an empty prefix is a bare 2D operand (implicit batch of one, left-padded exactly like a rank-mismatched
    // prefix is). FLOAT32 only -- broadcast is a batch-shape fact, independent of the dtype rows already
    // covered above.
    static Stream<Arguments> cudnnMatmulBroadcastCases() {
        List<Arguments> out = new ArrayList<>();
        long[][][] shapes = {
                {{2, 3}, {}},   // [2,3,4,5] x [5,6]       -> [2,3,4,6]: b has no batch prefix at all
                {{1}, {3}},     // [1,4,5]   x [3,5,6]     -> [3,4,6]:   a's size-1 prefix broadcasts
                {{3, 1}, {2}},  // [3,1,4,5] x [2,5,6]     -> [3,2,4,6]: rank-mismatched AND size-1, together
        };
        for (long[][] pair : shapes) {
            for (boolean transposeA : new boolean[]{false, true}) {
                for (boolean transposeB : new boolean[]{false, true}) {
                    out.add(Arguments.of(pair[0], pair[1], transposeA, transposeB));
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "matmul broadcast batchA={0} batchB={1} transposeA={2} transposeB={3}")
    @MethodSource("cudnnMatmulBroadcastCases")
    void cudnnMatmulBroadcastIsDerivedAndWithinBound(long[] batchA, long[] batchB, boolean transposeA,
                                                     boolean transposeB) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        final long m = 4, k = 5, n = 6;
        INDArray a = matmulOperand(DataType.FLOAT, batchA, transposeA ? k : m, transposeA ? m : k, 0);
        INDArray b = matmulOperand(DataType.FLOAT, batchB, transposeB ? n : k, transposeB ? k : n, 11);
        String what = "matmul broadcast batchA=" + Arrays.toString(batchA) + " batchB=" + Arrays.toString(batchB)
                + " transposeA=" + transposeA + " transposeB=" + transposeB;

        INDArray nativeOut = matmul(false, a, b, transposeA, transposeB);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("matmul", () -> helperOut[0] = matmul(true, a, b, transposeA, transposeB));
        assertTrue(ran, what + ": the cuDNN CONTRACT/1 matmul row never ran");

        MatmulContractionBound.assertWithin(what, nativeOut, helperOut[0], MatmulContractionBound.boundFromMagnitude(
                matmul(false, Transforms.abs(a, true), Transforms.abs(b, true), transposeA, transposeB), k,
                MatmulContractionBound.unitRoundoff(DataType.FLOAT)));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager matmul"),
                what + ": matmul should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── lrn: NORM/1 LOCAL_RESPONSE (ADR-0159) ─────────────────────────
    //
    // The forward hand helper PLATFORM_IMPL(lrn, ENGINE_CUDA) (cudnn/lrn.cu, lrnCUDNN) is deleted (ADR-0159
    // G16 pass): DerivedDelegationHelper skips a derived row whose (hash, engine) a hand PLATFORM_IMPL already
    // holds, so while it existed it shadowed the composed-backend row (lrnRegionMapping / CudnnLrnPrimitive,
    // cudnnPrimitives.h/.cu, cudnnOps.cu's cudnnLrnRows()) together with that row's approximate-transcendental
    // declaration, and the census reported HAND_WRITTEN. The "DERIVED" census entry for "lrn" below therefore
    // confirms these assertions exercise the NORM/1 row, not a hand file.
    // lrn_bp is the NORM/1 LOCAL_RESPONSE_BP row (lrnBackwardRegionMapping / lrn.cu's CudnnLrnBackwardPrimitive)
    // under the same declared approximate-transcendental bit -- see the lrn_bp tests below.
    //
    // lrnRegionMapping declares approximateTranscendental (the vendor's pow(f_i, -beta) is a few ulp from
    // native's libm), so every admission case is held to the declared delegation bound, mirroring sigmoid/tanh below.
    // FLOAT32 and DOUBLE only (CudnnLrnPrimitive's own capability(): HALF is not claimed without a proven
    // domain for it, matching the LRN campaign's stated parity scope).

    private static INDArray lrnInput(DataType type, long[] shape) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 17.0 - 2.9;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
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

    /** depth_radius 1/2/5 x {FLOAT, DOUBLE}, each with a channel count NOT a multiple of its window (2*depth+1). */
    static Stream<Arguments> lrnSymmetricCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(1, 10L, type));   // window 3,  10 % 3  = 1
            out.add(Arguments.of(2, 11L, type));   // window 5,  11 % 5  = 1
            out.add(Arguments.of(5, 13L, type));   // window 11, 13 % 11 = 2
        }
        return out.stream();
    }

    @ParameterizedTest(name = "lrn depth={0} channels={1} {2} runs within bound")
    @MethodSource("lrnSymmetricCases")
    void cudnnLrnRunsWithinBound(int depth, long channels, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = lrnInput(type, new long[]{1, 2, 2, channels});
        String what = "lrn depth=" + depth + " channels=" + channels + " " + type;

        INDArray nativeOut = lrn(false, x, depth, depth, 2.0, 1e-4, 0.75);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn", () -> helperOut[0] = lrn(true, x, depth, depth, 2.0, 1e-4, 0.75));
        assertTrue(ran, what + ": the derived cuDNN LRN helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "lrn", what, nativeOut,
                helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager lrn"),
                what + ": lrn should be DERIVED in the eager-delegation census: " + states);
    }

    /** depthAfter != depthBefore (asymmetric window): cuDNN's cudnnSetLRNDescriptor has no such form. */
    @ParameterizedTest(name = "lrn depthBefore=1 depthAfter=2 (asymmetric) {0} declines")
    @MethodSource("lrnAsymmetricDtypes")
    void cudnnLrnAsymmetricWindowDeclines(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = lrnInput(type, new long[]{1, 2, 2, 10});
        String what = "lrn depthBefore=1 depthAfter=2 " + type + " (asymmetric)";

        INDArray nativeOut = lrn(false, x, 1, 2, 2.0, 1e-4, 0.75);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn", () -> helperOut[0] = lrn(true, x, 1, 2, 2.0, 1e-4, 0.75));
        assertFalse(ran, what + ": the derived cuDNN LRN helper ran for an asymmetric window");

        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++)
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]), what + " @ " + i);
    }

    static Stream<Arguments> lrnAsymmetricDtypes() {
        return Stream.of(Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    // ───────────────────────── lrn_bp: NORM/1 LOCAL_RESPONSE_BP (ADR-0159) ─────────────────────────
    //
    // The hand PLATFORM_IMPL/PLATFORM_CHECK(lrn_bp, ENGINE_CUDA) is deleted. lrn_bp is the KernelSpec row
    // NormExpansion::LRN_BP; NormRegion.cpp projects it as LOCAL_RESPONSE_BP (x and gradO as operands) and cuDNN
    // registers lrnBackwardRegionMapping rows (HALF/FLOAT32/DOUBLE) over cudnnLRNCrossChannelBackward. The mapping
    // declares approximateTranscendental like the forward row, so the derived helper is held to the declared
    // delegation bound. The census must report lrn_bp DERIVED.

    /** The forward cases plus HALF (the deleted hand CHECK admitted HALF; the derived rows keep it). */
    static Stream<Arguments> lrnBpCases() {
        List<Arguments> out = lrnSymmetricCases().collect(Collectors.toList());
        out.add(Arguments.of(1, 10L, DataType.HALF));
        out.add(Arguments.of(2, 11L, DataType.HALF));
        return out.stream();
    }

    private static INDArray lrnBp(boolean helpers, INDArray x, INDArray gradO, int depth) {
        return lrnBp(helpers, x, gradO, depth, depth);
    }

    private static INDArray lrnBp(boolean helpers, INDArray x, INDArray gradO, int depthBefore, int depthAfter) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("lrn_bp")
                    .addInputs(x, gradO)
                    .addFloatingPointArguments(2.0, 1e-4, 0.75)
                    .addIntegerArguments(depthBefore, depthAfter)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    @ParameterizedTest(name = "lrn_bp depth={0} channels={1} {2} runs within bound")
    @MethodSource("lrnBpCases")
    void cudnnLrnBpRunsWithinBound(int depth, long channels, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 2, channels};
        INDArray x = lrnInput(type, shape);
        INDArray gradO = lrnInput(type, shape).muli(0.5).addi(0.25);
        String what = "lrn_bp depth=" + depth + " channels=" + channels + " " + type;

        INDArray nativeOut = lrnBp(false, x, gradO, depth);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn_bp", () -> helperOut[0] = lrnBp(true, x, gradO, depth));
        assertTrue(ran, what + ": cuDNN lrn_bp did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "lrn_bp", what, nativeOut,
                helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager lrn_bp"),
                what + ": lrn_bp should be DERIVED in the eager-delegation census: " + states);
    }

    /** depthAfter != depthBefore: the LOCAL_RESPONSE_BP row declines it. */
    @ParameterizedTest(name = "lrn_bp depthBefore=1 depthAfter=2 (asymmetric) {0} declines")
    @MethodSource("lrnAsymmetricDtypes")
    void cudnnLrnBpAsymmetricWindowDeclines(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 2, 10};
        INDArray x = lrnInput(type, shape);
        INDArray gradO = lrnInput(type, shape).muli(0.5).addi(0.25);
        String what = "lrn_bp depthBefore=1 depthAfter=2 " + type + " (asymmetric)";

        INDArray nativeOut = lrnBp(false, x, gradO, 1, 2);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn_bp", () -> helperOut[0] = lrnBp(true, x, gradO, 1, 2));
        assertFalse(ran, what + ": the derived cuDNN lrn_bp helper ran for an asymmetric window");

        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = helperOut[0].castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++)
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]), what + " @ " + i);
    }

    // ───────────────────────── lrn / lrn_bp: the single-INT-arg window ─────────────────────────
    //
    // helpers/lrn.h reads INT_ARG(1) (depthAfter) as INT_ARG(0) (depthBefore) when only one integer is passed, so
    // {d} is the symmetric window {d, d}. Every case above passes both depths explicitly; the retired C++ cases of
    // CuDnnTests.cu (lrn_bp_non_uniform_gradO, lrn_asymmetric_window) passed {depth} alone, and the cuDNN rows must
    // admit that one-argument form exactly like the explicit pair: same rows, same declared bound.
    // CUDA backend explicitly (assumeTrue(cudaBackendWithCudnn())), cuDNN's engine through helperRan.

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

    private static INDArray lrnBpSingleDepth(boolean helpers, INDArray x, INDArray gradO, int depth) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("lrn_bp")
                    .addInputs(x, gradO)
                    .addFloatingPointArguments(2.0, 1e-4, 0.75)
                    .addIntegerArguments(depth)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    @ParameterizedTest(name = "lrn one INT arg depth={0} channels={1} {2} is the symmetric window")
    @MethodSource("lrnSymmetricCases")
    void cudnnLrnSingleIntArgIsTheSymmetricWindow(int depth, long channels, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = lrnInput(type, new long[]{1, 2, 2, channels});
        String what = "lrn depth=" + depth + " (one INT arg) channels=" + channels + " " + type;

        INDArray nativeOut = lrnSingleDepth(false, x, depth, 2.0, 1e-4, 0.75);
        // native reads {d} as {d, d}: the explicit pair gives the same bits
        KernelCatalogComparison.assertBitExact(what + ": native {d} vs {d, d}",
                lrn(false, x, depth, depth, 2.0, 1e-4, 0.75), nativeOut);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn", () -> helperOut[0] = lrnSingleDepth(true, x, depth, 2.0, 1e-4, 0.75));
        assertTrue(ran, what + ": the derived cuDNN LRN helper did not run for the single-INT-arg window");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "lrn", what, nativeOut,
                helperOut[0]);
    }

    @ParameterizedTest(name = "lrn_bp one INT arg depth={0} channels={1} {2} is the symmetric window")
    @MethodSource("lrnBpCases")
    void cudnnLrnBpSingleIntArgIsTheSymmetricWindow(int depth, long channels, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 2, channels};
        INDArray x = lrnInput(type, shape);
        INDArray gradO = lrnInput(type, shape).muli(0.5).addi(0.25);
        String what = "lrn_bp depth=" + depth + " (one INT arg) channels=" + channels + " " + type;

        INDArray nativeOut = lrnBpSingleDepth(false, x, gradO, depth);
        KernelCatalogComparison.assertBitExact(what + ": native {d} vs {d, d}", lrnBp(false, x, gradO, depth),
                nativeOut);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("lrn_bp", () -> helperOut[0] = lrnBpSingleDepth(true, x, gradO, depth));
        assertTrue(ran, what + ": cuDNN lrn_bp did not run for the single-INT-arg window");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "lrn_bp", what, nativeOut,
                helperOut[0]);
    }

    // ───────────────────── affine_grid / grid_sample: SPATIAL_TRANSFORM/1 (ADR-0159) ─────────────────────
    //
    // The hand PLATFORM_IMPL/PLATFORM_CHECK(affine_grid|grid_sample, ENGINE_CUDA) is gone from spatial_transformer.cu.
    // Both ops are body-less DATA_MOVEMENT rows stating spatialTransformProgram(); RowDispatchSelect describes them
    // through describeSpatialTransformerContract and RowDispatch.cpp projects SPATIAL_TRANSFORM/1, which cuDNN
    // registers through spatialTransformRegionMapping (affine_grid and grid_sample: every CudnnFamily::AFFINE_GRID /
    // CudnnFamily::GRID_SAMPLE storage type, HALF/FLOAT32/DOUBLE). Native's affine_grid admits every float theta and
    // returns a grid of theta's type (generic/images/affine_grid.cpp:86-94).
    // cuDNN's grid generator and bilinear sampler compute exactly align_corners = 1 (and zero padding for the
    // sampler), so CudnnSpatialTransformPrimitive admits only that configuration: alignCorners = 0, mode != 0,
    // paddingMode != 0 and grid extents of 1 (native writes 0 there; cuDNN divides by W - 1) stay native, bit-exact.

    private static INDArray spatialValues(DataType type, long[] shape, double scale, double offset) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = (((i * 37) % 101) / 100.0) * scale + offset;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    /** theta [N, 2, 3] of {@code type}: a near-identity affine map with a small rotation/shear and translation per batch. */
    private static INDArray affineTheta(long n, DataType type) {
        double[] values = new double[(int) (n * 6)];
        for (int b = 0; b < n; b++) {
            double t = 0.1 * (b + 1);
            double[] row = {0.9 + t, -0.2 * t, 0.05 * b, 0.15 * t, 1.1 - t, -0.05 * b};
            System.arraycopy(row, 0, values, b * 6, 6);
        }
        return Nd4j.createFromArray(values).reshape(n, 2, 3).castTo(type);
    }

    private static INDArray affineGrid(boolean helpers, INDArray theta, long[] size, int alignCorners) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("affine_grid")
                    .addInputs(theta, Nd4j.createFromArray(Arrays.stream(size).mapToInt(v -> (int) v).toArray()))
                    .addIntegerArguments(alignCorners)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    private static INDArray gridSample(boolean helpers, INDArray input, INDArray grid, int mode, int paddingMode,
                                       int alignCorners) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder("grid_sample")
                    .addInputs(input, grid)
                    .addIntegerArguments(mode, paddingMode, alignCorners)
                    .build();
            return Nd4j.exec(call)[0].dup();
        });
    }

    private static void assertBitExact(String what, INDArray expected, INDArray actual) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    /** {@code |arr|} as DOUBLE, which holds every storage type exactly: an operand of a contraction's magnitude. */
    private static INDArray absoluteDouble(INDArray arr) {
        return Transforms.abs(arr.castTo(DataType.DOUBLE), true);
    }

    /**
     * ADR-0141's contraction bound for a vendor convolution-family result: {@code actual} agrees with the native
     * {@code expected} within {@code 2 gamma_K M + 4u M}, where {@code k} bounds the products one element accumulates
     * and {@code magnitude} is {@code M = sum|x||w|}, the same native op run over the absolute operands in DOUBLE.
     * Shape and dtype must match exactly.
     */
    private static void assertWithinContraction(String what, DataType type, long k, INDArray magnitude,
                                                INDArray expected, INDArray actual) {
        assertArrayEquals(expected.shape(), actual.shape(), what + ": shape");
        assertEquals(expected.dataType(), actual.dataType(), what + ": dtype");
        MatmulContractionBound.assertWithin(what, expected, actual, MatmulContractionBound.boundFromMagnitude(
                magnitude, k, MatmulContractionBound.unitRoundoff(type)));
    }

    /** theta type x size [N, C, H, W] for affine_grid; H, W >= 2 so cuDNN's (W - 1) divisor is defined. */
    static Stream<Arguments> affineGridCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, new long[]{2, 1, 4, 5}));
            out.add(Arguments.of(type, new long[]{1, 3, 7, 3}));
            out.add(Arguments.of(type, new long[]{3, 2, 2, 2}));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "affine_grid {0} size={1} alignCorners=1 is derived and agrees with native")
    @MethodSource("affineGridCases")
    void cudnnAffineGridIsDerivedAndAgrees(DataType type, long[] size) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray theta = affineTheta(size[0], type);
        String what = "affine_grid " + type + " size=" + Arrays.toString(size);

        INDArray nativeOut = affineGrid(false, theta, size, 1);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("affine_grid", () -> helperOut[0] = affineGrid(true, theta, size, 1));
        assertTrue(ran, what + ": the derived cuDNN affine_grid helper did not run");
        assertEquals(type, helperOut[0].dataType(), what + ": the grid must take theta's type");
        // Base-grid linspace plus a 3-term dot product over the [-2, 2] grid range, evaluated in theta's own type
        // (helpers/cuda/affine_grid.cu:58-59): both lanes must produce the same bits, so a grid generator that
        // narrowed DOUBLE data to float differs.
        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager affine_grid"),
                what + ": affine_grid should be DERIVED in the eager-delegation census: " + states);
    }

    /** alignCorners = 0 and a grid extent of 1: both outside what cuDNN's grid generator computes. */
    static Stream<Arguments> affineGridDeclineCases() {
        return Stream.of(
                Arguments.of(new long[]{2, 1, 4, 5}, 0),
                Arguments.of(new long[]{2, 1, 1, 5}, 1),
                Arguments.of(new long[]{2, 1, 4, 1}, 1));
    }

    @ParameterizedTest(name = "affine_grid size={0} alignCorners={1} declines and stays native")
    @MethodSource("affineGridDeclineCases")
    void cudnnAffineGridDeclinesOutsideItsConfiguration(long[] size, int alignCorners) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray theta = affineTheta(size[0], DataType.FLOAT);
        String what = "affine_grid size=" + Arrays.toString(size) + " alignCorners=" + alignCorners;

        INDArray nativeOut = affineGrid(false, theta, size, alignCorners);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("affine_grid", () -> helperOut[0] = affineGrid(true, theta, size, alignCorners));
        assertFalse(ran, what + ": the derived cuDNN affine_grid helper ran outside align_corners=1 / extents >= 2");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    /** input [N, C, H, W], grid [N, Ho, Wo, 2] x {HALF, FLOAT, DOUBLE}; grid values in [-1.2, 1.2] exercise the
     *  zero padding at and beyond the borders. */
    static Stream<Arguments> gridSampleCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, new long[]{2, 3, 4, 5}, new long[]{2, 3, 4, 2}));
            out.add(Arguments.of(type, new long[]{1, 2, 6, 3}, new long[]{1, 5, 5, 2}));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "grid_sample {0} input={1} grid={2} bilinear/zeros/alignCorners=1 is derived and agrees")
    @MethodSource("gridSampleCases")
    void cudnnGridSampleIsDerivedAndAgrees(DataType type, long[] inputShape, long[] gridShape) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray input = spatialValues(type, inputShape, 4.0, -2.0);
        INDArray grid = spatialValues(type, gridShape, 2.4, -1.2);
        String what = "grid_sample " + type + " input=" + Arrays.toString(inputShape)
                + " grid=" + Arrays.toString(gridShape);

        INDArray nativeOut = gridSample(false, input, grid, 0, 0, 1);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("grid_sample", () -> helperOut[0] = gridSample(true, input, grid, 0, 0, 1));
        assertTrue(ran, what + ": the derived cuDNN grid_sample helper did not run");
        // Bilinear: four weighted taps whose weights come from the grid coordinate; both lanes round the coordinate
        // and the output in the sample's own type, so the bits must agree.
        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager grid_sample"),
                what + ": grid_sample should be DERIVED in the eager-delegation census: " + states);
    }

    /** (mode, paddingMode, alignCorners) configurations cuDNN's bilinear zero-padded sampler does not compute. */
    static Stream<Arguments> gridSampleDeclineCases() {
        return Stream.of(
                Arguments.of(0, 0, 0),   // align_corners = 0
                Arguments.of(1, 0, 1),   // nearest
                Arguments.of(0, 1, 1),   // border padding
                Arguments.of(0, 2, 1));  // reflection padding
    }

    @ParameterizedTest(name = "grid_sample mode={0} paddingMode={1} alignCorners={2} declines and stays native")
    @MethodSource("gridSampleDeclineCases")
    void cudnnGridSampleDeclinesOutsideItsConfiguration(int mode, int paddingMode, int alignCorners) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] inputShape = {2, 3, 4, 5};
        long[] gridShape = {2, 3, 4, 2};
        INDArray input = spatialValues(DataType.FLOAT, inputShape, 4.0, -2.0);
        INDArray grid = spatialValues(DataType.FLOAT, gridShape, 2.4, -1.2);
        String what = "grid_sample mode=" + mode + " paddingMode=" + paddingMode + " alignCorners=" + alignCorners;

        INDArray nativeOut = gridSample(false, input, grid, mode, paddingMode, alignCorners);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("grid_sample",
                () -> helperOut[0] = gridSample(true, input, grid, mode, paddingMode, alignCorners));
        assertFalse(ran, what + ": the derived cuDNN grid_sample helper ran outside bilinear/zeros/align_corners=1");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    // ───────────────────────── argmax / argmin: REDUCE index rows (ADR-0159 G16) ─────────────────────────
    //
    // cudnnOps.cu's cudnnIndexReduceRows() registers argmax/argmin as indexReduceRegionMapping rows (storage
    // FLOAT32/DOUBLE x declared index type INT64/INT32), each binding its result through denseAs(INT32): the core
    // hands CudnnIndexReducePrimitive a dense INT32 scratch and widens it into the op's own index dtype on commit.
    // CudnnIndexReducePrimitive::capability() asks the central reduceMonoidLegality with cuDNN's semantics
    // {nan: UNPROVEN, tie: UNPROVEN} (FLATTENED_INDICES' merge order across parallel blocks is not documented),
    // so EVERY case must decline today: the rows are registered (census DERIVED) and the helper never runs. If
    // a future parity receipt promotes the cuDNN facts, the decline assertions flip to admission assertions and
    // the reference checks below are the bar it has to meet.

    /**
     * Rank-2 {5, 7}: ties (first maximal/minimal wins), NaN mixed in, an all-NaN row, an all -inf row, and
     * infinities of both signs.
     */
    private static INDArray indexReduceInput(DataType type) {
        double nan = Double.NaN, inf = Double.POSITIVE_INFINITY;
        double[][] rows = {
                {1, 3, 3, 2, 3, 0, -1},
                {nan, 2, 5, 5, nan, -4, -4},
                {nan, nan, nan, nan, nan, nan, nan},
                {-inf, -inf, -inf, -inf, -inf, -inf, -inf},
                {-inf, inf, 7, inf, -inf, nan, 0}};
        return Nd4j.createFromArray(rows).castTo(type);
    }

    /**
     * Native's documented IndexMax/IndexMin fold (helpers/cpu/indexReductions.hpp, ADR-0182): the first NaN's
     * position wins when the slice has any NaN; otherwise seed -inf/+inf at position 0 and adopt a candidate only on
     * a strict improvement. So the first extreme wins a tie, an all-NaN slice reports its first NaN (0), and a slice
     * with nothing strictly better than the seed (all -inf for argmax) reports 0.
     */
    private static long[] referenceIndexReduce(double[][] values, boolean max, Integer axis) {
        int rows = values.length, cols = values[0].length;
        int outer = axis == null ? 1 : axis == 1 ? rows : cols;
        int inner = axis == null ? rows * cols : axis == 1 ? cols : rows;
        long[] out = new long[outer];
        for (int o = 0; o < outer; o++) {
            double current = max ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
            long position = 0;
            for (int k = 0; k < inner; k++) {
                double v = axis == null ? values[k / cols][k % cols] : axis == 1 ? values[o][k] : values[k][o];
                if (Double.isNaN(v)) {
                    position = k;
                    break;
                }
                if (max ? v > current : v < current) {
                    current = v;
                    position = k;
                }
            }
            out[o] = position;
        }
        return out;
    }

    private static INDArray indexReduce(String op, boolean helpers, INDArray x, Integer axis, DataType indexType) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x)
                    .addBooleanArguments(false);
            if (axis != null) builder.addIntegerArguments(axis.intValue());
            DynamicCustomOp call = builder.build();
            if (indexType != null) call.addDArgument(indexType);
            return Nd4j.exec(call)[0].dup();
        });
    }

    static Stream<Arguments> indexReduceCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE})
                for (Integer axis : new Integer[]{1, 0, null})
                    for (DataType indexType : new DataType[]{null, DataType.INT32})
                        out.add(Arguments.of(op, type, axis, indexType));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} axis={2} index dArg={3}")
    @MethodSource("indexReduceCases")
    void cudnnIndexReduceRowsAreRegisteredAndDecline(String op, DataType type, Integer axis, DataType indexType) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = indexReduceInput(type);
        String what = op + " " + type + " axis=" + axis + " dArg=" + indexType;
        DataType expectedType = indexType == null ? DataType.INT64 : indexType;

        INDArray nativeOut = indexReduce(op, false, x, axis, indexType);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, axis, indexType));
        assertFalse(ran, what + ": the cuDNN index-reduce row ran although its tie/NaN semantics are UNPROVEN");

        assertEquals(expectedType, nativeOut.dataType(), what + ": native index dtype");
        assertEquals(expectedType, helperOut[0].dataType(), what + ": helpers-on index dtype");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        long[] expected = referenceIndexReduce(x.castTo(DataType.DOUBLE).toDoubleMatrix(), op.equals("argmax"), axis);
        long[] e = nativeOut.castTo(DataType.LONG).data().asLong();
        long[] a = helperOut[0].castTo(DataType.LONG).data().asLong();
        assertArrayEquals(expected, e, what + ": native disagrees with the documented first-tie / NaN-first fold");
        assertArrayEquals(e, a, what + ": helpers-on disagrees with native");

        // Registered, not shadowed: a HAND_WRITTEN or missing entry means a hand PLATFORM_IMPL(argmax/argmin)
        // came back, or registration rejected the rows (e.g. delegateUniform's index-result guard).
        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
        // A delegation row registration rejected is a registration issue (delegationRegistrationDefects).
        assertEquals(0, Nd4j.getNativeOps().kernelSpecCatalogRegistrationIssueCount(),
                () -> "the KernelSpec catalog registration reports issues: "
                        + Nd4j.getNativeOps().kernelSpecCatalogRegistrationReport());
    }

    /**
     * The measurement behind kCudnnIndexReduceSemantics (cudnnPrimitives.cu). cudnnFlattenedIndicesProbe runs the
     * production FLATTENED_INDICES launch on the shared crafted slices (kernelspec::indexReduceProbeBatches, 6
     * lengths from 7 to 65537 straddling warp and block boundaries; ties at both ends, spread across warps and
     * blocks, constant slices; NaN before/after a unique extreme, interleaved, all-NaN), 4 repeats, FLOAT32 and
     * DOUBLE, ARGMAX and ARGMIN. The core classifies the positions against native's fold and reports
     * {@code LIBRARY_SEMANTICS cudnn FLATTENED_INDICES <monoid> <storage> ... verdict=<MATCH|PROMOTE|CONTRADICTED>}.
     * PROMOTE means this device measured a rule the declaration leaves UNPROVEN: promote the declaration (scoped
     * to the measured cuDNN version) and flip cudnnIndexReduceRowsAreRegisteredAndDecline to an admission test.
     * CONTRADICTED means a declared rule is false on this device.
     */
    @Test
    void cudnnFlattenedIndicesSemanticsProbeMatchesDeclaration() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        String report = Nd4j.getNativeOps().kernelSpecCatalogSectionReport("library_semantics");
        assertFalse(report.contains("LIBRARY_SEMANTICS_ERROR"), "a library semantics probe failed:\n" + report);

        Matcher line = Pattern.compile("^LIBRARY_SEMANTICS cudnn FLATTENED_INDICES (\\S+) (\\S+) (.*)$",
                Pattern.MULTILINE).matcher(report);
        Map<String, String> measured = new HashMap<>();
        while (line.find()) {
            String key = line.group(1) + " " + line.group(2);
            assertNull(measured.put(key, line.group(3)), "the probe reports " + key + " twice");
        }
        for (String monoid : new String[]{"ARGMAX", "ARGMIN"}) {
            // DataTypeUtils::asString's tokens (FLOAT32 prints as "FLOAT").
            for (String storage : new String[]{"FLOAT", "DOUBLE"}) {
                String key = monoid + " " + storage;
                String fields = measured.get(key);
                assertTrue(fields != null, "no cuDNN FLATTENED_INDICES measurement for " + key + ":\n" + report);
                assertTrue(fields.contains(" trials=") && !fields.contains(" trials=0 "),
                        key + ": the probe ran no trials: " + fields);
                assertTrue(fields.contains(" verdict=MATCH "),
                        key + ": cuDNN's measured tie/NaN behaviour disagrees with kCudnnIndexReduceSemantics "
                                + "(PROMOTE: declare the measured rule for this cuDNN version; CONTRADICTED: a declared "
                                + "rule is false): " + fields);
            }
        }
    }

    // ───────────────────────── rows this pass leaves hand-written: run + census only ─────────────────────────

    private static INDArray activationInput(DataType type) {
        List<Double> values = new ArrayList<>(Arrays.asList(
                Double.NaN, 0.0, -0.0, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                (double) Float.MIN_VALUE, 1e-40, 1.0, -1.0, 6.0, -6.0, 2.5, -1.5));
        for (int i = 0; i < 37; i++) values.add(((i * 37) % 97) / 8.0 - 6.0);
        double[] raw = values.stream().mapToDouble(Double::doubleValue).toArray();
        return Nd4j.createFromArray(raw).castTo(type);
    }

    private static INDArray unary(String op, boolean helpers, INDArray x) {
        return withHelpers(helpers, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).build())[0].dup());
    }

    // sigmoid/tanh moved to the approximate-transcendental table (see
    // cudnnSigmoidTanhRunWithinDeclaredBound below). elu_bp
    // (this bucket's last remaining row through that revision) moved to an activationGradientMapping row in the
    // ADR-0159 revision -- see cudnnEluBpIsDerivedAndAgrees below. No "hand-written, no central mapping at all"
    // row is currently left for cuDNN's activation family, so the handWrittenCudnnRowsStillRunAndAgree test that
    // used to cover it was removed rather than left with an empty @MethodSource (JUnit 5 reports a parameterized
    // test with zero invocations as a failure).

    private static INDArray eluBp(boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("elu_bp")
                .addInputs(x, x.dup()).build())[0].dup());
    }

    // ───────────────────────── elu_bp: converted in the ADR-0159 revision (ACTIVATION_GRADIENT) ─────────────────────────
    //
    // elu_bp was hand-written (platform/cudnn/activations.cu's PLATFORM_IMPL/PLATFORM_CHECK(elu_bp, ENGINE_CUDA))
    // through the conversion mentioned above. It is now an ELEMENTWISE_BINARY/1 ACTIVATION_GRADIENT row
    // (kernelspec::activationGradientMapping, entry "cudnn_elu_bp", HALF/FLOAT32/DOUBLE) run by
    // CudnnActivationGradientPrimitive (cudnnPrimitives.cu), replacing that deleted PLATFORM_IMPL/PLATFORM_CHECK.
    // The capability no longer declines alpha != 1; the cases here use native elu_bp's default alpha.

    static Stream<Arguments> eluBpCases() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    @ParameterizedTest(name = "elu_bp {0} is derived and agrees with native")
    @MethodSource("eluBpCases")
    void cudnnEluBpIsDerivedAndAgrees(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        String what = "elu_bp " + type;
        INDArray x = activationInput(type);

        INDArray nativeOut = eluBp(false, x);
        // The row is approximate (device exp, gradO * (y + alpha)): it is held to the declared delegation bound.
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("elu_bp", () -> helperOut[0] = eluBp(true, x));
        assertTrue(ran, what + ": the derived cuDNN ACTIVATION_GRADIENT helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "elu_bp", what, nativeOut,
                helperOut[0]);

        // recordCensus (DerivedDelegationHelper.cpp) keys the census by the native KernelSpec row's own name
        // ("elu_bp"), never by the ProgramApiMapping's internal entry string ("cudnn_elu_bp", cudnnOps.cu).
        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager elu_bp"),
                what + ": elu_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── sigmoid / tanh / silu: approximate-transcendental activations ──────────────────
    // silu joined this group: the former PLATFORM_IMPL(silu, ENGINE_CUDA) in
    // transform.cu ran CUDNN_ACTIVATION_SWISH unconditionally with NO approximate-transcendental check
    // (a numerics bypass); it is now an elementwiseRegionMapping row (cudnnOps.cu) that declares the
    // approximate-transcendental bit like sigmoid/tanh below, so it belongs in the SAME parameterized run test -- the method
    // body is op-generic (unary(op, helpers, x)), not sigmoid/tanh-specific.
    static Stream<Arguments> sigmoidTanhCases() {
        return Stream.of(
                Arguments.of("sigmoid", DataType.HALF), Arguments.of("sigmoid", DataType.FLOAT),
                Arguments.of("sigmoid", DataType.DOUBLE),
                Arguments.of("tanh", DataType.HALF), Arguments.of("tanh", DataType.FLOAT),
                Arguments.of("tanh", DataType.DOUBLE),
                Arguments.of("silu", DataType.HALF), Arguments.of("silu", DataType.FLOAT),
                Arguments.of("silu", DataType.DOUBLE));
    }

    /**
     * The derived entry must run and stay within its declared bound of native (bit-exact where none is declared),
     * and the census must report it DERIVED.
     */
    @ParameterizedTest(name = "{0} {1} runs within its declared bound")
    @MethodSource("sigmoidTanhCases")
    void cudnnSigmoidTanhRunWithinDeclaredBound(String op, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = activationInput(type);
        String what = op + " " + type;

        INDArray nativeOut = unary(op, false, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = unary(op, true, x));
        assertTrue(ran, what + ": the derived cuDNN ELEMENTWISE helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, op, what, nativeOut,
                helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── swish: generic runtime beta (ADR-0159 G18 part 3) ──────────────────
    // The central, parameterized EpilogueActivation::SWISH, reaching the SAME activationSwishCUDNN as SILU
    // above (cudnnPrimitives.cu) with beta read from offered.activationAlpha instead of SILU's fixed 1.0.
    // A separate case/method pair from sigmoidTanhCases above: swish carries a beta tArg sigmoid/tanh/silu do
    // not, so it cannot share their 2-tuple (op, type) MethodSource shape.

    /** 1.0 is SILU's own shape, 1.702 is GELU_SIGMOID's, 0.5 is neither. */
    static Stream<Arguments> swishCases() {
        return Stream.of(
                Arguments.of(DataType.HALF, 1.0), Arguments.of(DataType.FLOAT, 1.0),
                Arguments.of(DataType.DOUBLE, 1.0), Arguments.of(DataType.HALF, 1.702),
                Arguments.of(DataType.FLOAT, 1.702), Arguments.of(DataType.DOUBLE, 1.702),
                Arguments.of(DataType.HALF, 0.5), Arguments.of(DataType.FLOAT, 0.5),
                Arguments.of(DataType.DOUBLE, 0.5));
    }

    /**
     * "swish" has no declarable (its KernelSpec name is an alias of the legacy row transform_strict/Swish), so
     * DynamicCustomOp.builder("swish") throws "Unknown operations requested": the legacy Swish transform carries the
     * runtime beta in its extraArgs.
     */
    private static INDArray swish(boolean helpers, INDArray x, double beta) {
        return withHelpers(helpers, () -> {
            INDArray z = Nd4j.createUninitialized(x.dataType(), x.shape());
            Nd4j.getExecutioner().exec(new Swish(x, z, beta));
            return z;
        });
    }

    /**
     * The derived entry must run and stay within its declared bound of native (bit-exact where none is declared),
     * and the census must report it DERIVED.
     */
    @ParameterizedTest(name = "swish {0} beta={1} runs within its declared bound")
    @MethodSource("swishCases")
    void cudnnSwishRunWithinDeclaredBound(DataType type, double beta) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = activationInput(type);
        String what = "swish " + type + " beta=" + beta;

        INDArray nativeOut = swish(false, x, beta);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("swish", () -> helperOut[0] = swish(true, x, beta));
        assertTrue(ran, what + ": the derived cuDNN ELEMENTWISE helper did not run");

        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, "swish", what, nativeOut,
                helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager swish"),
                what + ": swish should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * avgpool2d / maxpool2d at HALF and DOUBLE, and maxpool3d at FLOAT32: closes the POOL/1 coverage regression a
     * prior round of this migration introduced. {@code windowRegionMapping} (graph/kernelspec/impl/RowDispatch.cpp)
     * originally hardcoded FLOAT32 storage/compute with no dtype parameter; it now takes {@code storage}/
     * {@code compute} (equal for a pool, per the struct's own comment: PoolingTemplates.h's
     * {@code PoolingProgram::computeType()} never widens a pooling accumulator past storage). cudnnPoolRows()
     * (cudnnOps.cu) now loops {@code storage} over HALF/FLOAT32/DOUBLE and {@code rank} over 2/3 for every pool
     * expansion (including MAX_POOL/MAX_POOL_BP, which this fix also re-pins to an explicit rank per dtype instead
     * of leaving it unpinned -- an unpinned rank leaves dilations unconstrained, and cuDNN pooling has no dilation
     * parameter at all, so a native call with dilation != 1 would have silently ignored it). This test proves
     * HALF/DOUBLE 2D pooling is DERIVED and agrees with native (replacing the stale
     * poolRowsAtHalfAndDoubleRunNativeOnly assertion, which is no longer true); {@link #maxPool3dIsDerivedAndAgrees}
     * below covers the 3D side of the same fix.
     */
    static Stream<Arguments> halfDoublePoolCases() {
        return Stream.of(
                Arguments.of("maxpool2d", DataType.HALF), Arguments.of("maxpool2d", DataType.DOUBLE),
                Arguments.of("avgpool2d", DataType.HALF), Arguments.of("avgpool2d", DataType.DOUBLE));
    }

    @ParameterizedTest(name = "{0} {1} is derived and agrees with native (HALF/DOUBLE coverage fix)")
    @MethodSource("halfDoublePoolCases")
    void poolRowsAtHalfAndDoubleAreDerivedAndAgree(String op, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {2, 3, 8, 8};
        double[] values = new double[2 * 3 * 8 * 8];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(type);
        String what = op + " " + type;

        // Pooling2D.addArgs()'s iArgs order: kH, kW, sH, sW, pH, pW, dH, dW, paddingMode (0 = VALID),
        // divisor/extra (0 = EXCLUDE_PADDING for avg, ignored for max), isNHWC (0 = NCHW, matching the {N,C,H,W}
        // shape above).
        int[] iargs = {2, 2, 1, 1, 0, 0, 1, 1, 0, 0, 0};
        INDArray nativeOut = withHelpers(false, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).addIntegerArguments(iargs).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = withHelpers(true, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).addIntegerArguments(iargs).build())[0].dup()));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 helper never ran for this dtype");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    @Test
    void maxPool3dIsDerivedAndAgrees() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 4, 5, 6};
        double[] values = new double[1 * 2 * 4 * 5 * 6];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
        String what = "maxpool3dnew FLOAT32";

        // maxpool3dnew's own CUSTOM_OP_IMPL iArgs order: kD,kH,kW, sD,sH,sW, pD,pH,pW, dD,dH,dW,
        // isSameMode(0=VALID), extraParam0; omitting the optional 15th arg defaults isNCDHW to true
        // (channels-first), matching the {bS, iC, iD, iH, iW} shape above.
        int[] iargs = {2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0};
        INDArray nativeOut = withHelpers(false, () ->
                Nd4j.exec(DynamicCustomOp.builder("maxpool3dnew").addInputs(x).addIntegerArguments(iargs)
                        .build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("maxpool3dnew", () -> helperOut[0] = withHelpers(true, () ->
                Nd4j.exec(DynamicCustomOp.builder("maxpool3dnew").addInputs(x).addIntegerArguments(iargs)
                        .build())[0].dup()));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 helper never ran for spatial rank 3");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager maxpool3dnew"),
                what + ": maxpool3dnew should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── max/avg pooling 2d (+bp): ADR-0159 POOL/1 rows (FLOAT32 only) ─────────────────────────
    //
    // Converted in the ADR-0159 pass from the deleted maxpool2d.cu/avgpool2d.cu/maxpool3d.cu/avgpool3d.cu
    // hand-written forward PLATFORM_IMPL/PLATFORM_CHECK pairs to POOL/1 rows (kernelspec::windowRegionMapping,
    // mirroring platform/mkldnn/onednnPrimitives.cpp's own WindowRegionTuple table) run by
    // CudnnPoolingPrimitive (cudnnPrimitives.cu). Backward (maxpool2d_bp/avgpool2d_bp) is also a POOL/1 row
    // (MAX_POOL_BP/AVG_POOL_BP) through the SAME primitive -- unlike CONVOLUTION/1, POOL/1 backward needed no
    // new central direction region (pooling has no weights, so the existing gradient-operand shape already
    // covers it), so forward and backward both convert together. FLOAT32 only: see
    // poolRowsAtHalfAndDoubleRunNativeOnly above for the HALF/DOUBLE coverage gap this leaves.

    static Stream<Arguments> cudnnPool2dForwardCases() {
        return Stream.of(Arguments.of("maxpool2d"), Arguments.of("avgpool2d"));
    }

    private static INDArray cudnnPool2d(boolean helpers, String op, INDArray x) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false)
                    .divisor(Divisor.EXCLUDE_PADDING)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            SDVariable out = op.equals("maxpool2d") ? sd.cnn().maxPooling2d("out", xVar, config)
                                                     : sd.cnn().avgPooling2d("out", xVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    @ParameterizedTest(name = "{0} FLOAT32 is derived and agrees with native")
    @MethodSource("cudnnPool2dForwardCases")
    void cudnnPoolRowsAreDerivedAndAgree(String op) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 5, 6};
        double[] values = new double[1 * 2 * 5 * 6];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
        String what = op + " FLOAT32";

        INDArray nativeOut = cudnnPool2d(false, op, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = cudnnPool2d(true, op, x));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 helper never ran");

        assertBitExact(what, nativeOut, helperOut[0]);

        // recordCensus (DerivedDelegationHelper.cpp) keys the census by the native KernelSpec row's own name
        // (row.name, i.e. the DynamicCustomOp op name whose sample resolved the mapping) -- never by the
        // ProgramApiMapping's internal `entry` string ("cudnn_pooling_max"/etc, cudnnOps.cu). Use `op` directly.
        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    static Stream<Arguments> cudnnPool2dBackwardCases() {
        return Stream.of(Arguments.of("maxpool2d_bp", "maxpool2d"), Arguments.of("avgpool2d_bp", "avgpool2d"));
    }

    private static INDArray cudnnPool2dGrad(boolean helpers, String fwdOp, INDArray x) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            Pooling2DConfig config = Pooling2DConfig.builder()
                    .kH(2).kW(2).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .isNHWC(false)
                    .divisor(Divisor.EXCLUDE_PADDING)
                    .paddingMode(PaddingMode.VALID)
                    .build();
            SDVariable out = fwdOp.equals("maxpool2d") ? sd.cnn().maxPooling2d("out", xVar, config)
                                                        : sd.cnn().avgPooling2d("out", xVar, config);
            sd.setLossVariables(sd.sum("loss", sd.math().square(out)).name());
            Map<String, INDArray> grads = sd.calculateGradients(Collections.emptyMap(), "x");
            return grads.get("x").dup();
        });
    }

    @ParameterizedTest(name = "{0} FLOAT32 is derived and agrees with native")
    @MethodSource("cudnnPool2dBackwardCases")
    void cudnnPoolBackwardRowsAreDerivedAndAgree(String bpOp, String fwdOp) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {1, 2, 4, 4};
        double[] values = new double[1 * 2 * 4 * 4];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
        String what = bpOp + " FLOAT32";

        INDArray nativeOut = cudnnPool2dGrad(false, fwdOp, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(bpOp, () -> helperOut[0] = cudnnPool2dGrad(true, fwdOp, x));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 backward helper never ran");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + bpOp),
                what + ": " + bpOp + " should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── max/avg pooling 2d (+bp) BFLOAT16: backend graph RESAMPLE port ─────────────────────────
    //
    // CudnnPoolingPrimitive moved off the legacy, deprecated cudnnPoolingForward/Backward onto the backend graph
    // API's CUDNN_BACKEND_RESAMPLE_DESCRIPTOR family (cudnnPrimitives.cu), which -- unlike the legacy API -- lets
    // capability() actually probe (finalize + heuristics, never execute) whether a combination is supported
    // instead of trusting a hardcoded dtype allowlist. cudnnPoolRows() (cudnnOps.cu) now loops BFLOAT16 alongside
    // HALF/FLOAT32/DOUBLE. BFLOAT16 is a per-device compute-capability gate (sm_80+/Ampere), the SAME fact
    // cudnnDeviceComputesBfloat16() (cudnnPrimitives.cu, C++-only, no JNI binding) answers for matmul/convolution,
    // so this reads it through the device's own Java-visible DeviceDescriptor.getComputeCapability() exactly like
    // cudnnMatmulIsDerivedAndWithinBound does above.

    @ParameterizedTest(name = "{0} BFLOAT16 is derived and agrees with native (RESAMPLE port)")
    @MethodSource("cudnnPool2dForwardCases")
    void cudnnPoolRowsAtBfloat16AreDerivedAndAgree(String op) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 pooling");
        long[] shape = {1, 2, 5, 6};
        double[] values = new double[1 * 2 * 5 * 6];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(DataType.BFLOAT16);
        String what = op + " BFLOAT16";

        INDArray nativeOut = cudnnPool2d(false, op, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = cudnnPool2d(true, op, x));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 helper never ran (a native fallback is a test failure)");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    @ParameterizedTest(name = "{0} BFLOAT16 is derived and agrees with native (RESAMPLE port)")
    @MethodSource("cudnnPool2dBackwardCases")
    void cudnnPoolBackwardRowsAtBfloat16AreDerivedAndAgree(String bpOp, String fwdOp) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 pooling");
        long[] shape = {1, 2, 4, 4};
        double[] values = new double[1 * 2 * 4 * 4];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(DataType.BFLOAT16);
        String what = bpOp + " BFLOAT16";

        INDArray nativeOut = cudnnPool2dGrad(false, fwdOp, x);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(bpOp, () -> helperOut[0] = cudnnPool2dGrad(true, fwdOp, x));
        assertTrue(ran, what + ": the derived cuDNN POOL/1 backward helper never ran "
                + "(a native fallback is a test failure)");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + bpOp),
                what + ": " + bpOp + " should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── add / subtract / multiply / biasadd: ADR-0159 composed builder ─────────────────────────
    //
    // Converted in the ADR-0159 pass from the deleted optensor.cu (add/subtract/multiply) and biasadd.cu
    // (biasadd) hand-written PLATFORM_IMPL/PLATFORM_CHECK pairs to ELEMENTWISE_BINARY/1 rows
    // (kernelspec::binaryElementwiseMapping) run by the single CudnnOpTensorPrimitive (cudnnPrimitives.cu). add
    // and subtract and multiply are two FULL-placement operands; biasadd is ADD with its second operand BROADCAST
    // (per-channel) -- decodeElementwiseBinaryRegion's own aligned shape/strides carry the broadcast, so the
    // primitive never re-derives a channel axis. No approximate-transcendental declaration: all four are exact for HALF/FLOAT32/
    // DOUBLE (cudnnOpTensor computes in FLOAT for HALF, matching native's own HALF widening).

    private static INDArray binaryLhs(DataType type, long[] shape) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 11.0 - 4.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray binaryRhs(DataType type, long[] shape) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 53) % 97) / 13.0 - 3.0 + (i == 0 ? 0.0 : 0.25);
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray binary(String op, boolean helpers, INDArray a, INDArray b) {
        return withHelpers(helpers, () ->
                Nd4j.exec(DynamicCustomOp.builder(op).addInputs(a, b).build())[0].dup());
    }

    static Stream<Arguments> addSubMulCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"add", "subtract", "multiply"})
            for (DataType type : new DataType[]{DataType.HALF, DataType.FLOAT, DataType.DOUBLE})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} is derived and bit-exact (within HALF widening)")
    @MethodSource("addSubMulCases")
    void cudnnOpTensorIsDerivedAndWithinBound(String op, DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {4, 5};
        INDArray a = binaryLhs(type, shape);
        INDArray b = binaryRhs(type, shape);
        String what = op + " " + type;

        INDArray nativeOut = binary(op, false, a, b);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = binary(op, true, a, b));
        assertTrue(ran, what + ": the derived cuDNN ELEMENTWISE_BINARY helper never ran "
                + "(the KernelSpec row's body may not classify as a plain two-operand " + op + " -- see "
                + "ADR-0159 cudnnOps.cu's biasadd/op_tensor comment)");

        assertBitExact(what, nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager " + op),
                what + ": " + op + " should be DERIVED in the eager-delegation census: " + states);
    }

    private static INDArray biasadd(boolean helpers, INDArray x, INDArray bias, boolean nchw) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("biasadd").addInputs(x, bias)
                .addBooleanArguments(nchw).build())[0].dup());
    }

    static Stream<Arguments> biasaddCases() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    /**
     * biasadd broadcasts its second operand along the channel axis (axis 1, NCHW). If the KernelSpec row's body
     * does not classify as a plain {@code ADD(input, bias)} under {@code classifyBinaryElementwiseBody}
     * (unverified in this pass -- see ADR-0159 cudnnOps.cu's own comment), the mapping simply never resolves and
     * native runs unchanged: this test only asserts agreement, not that the helper necessarily ran, so it stays
     * meaningful either way the coordinator's verification lands.
     */
    @ParameterizedTest(name = "biasadd {0} agrees with native (derived if the row resolves)")
    @MethodSource("biasaddCases")
    void cudnnBiasaddAgreesWithNativeWhenDerived(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long[] shape = {2, 4, 3, 3};
        INDArray x = binaryLhs(type, shape);
        INDArray bias = binaryRhs(type, new long[]{4});
        String what = "biasadd " + type;

        INDArray nativeOut = biasadd(false, x, bias, true);
        INDArray helperOut = withHelpers(true, () -> biasadd(true, x, bias, true));

        assertBitExact(what, nativeOut, helperOut);
    }

    // ───────────────────────── conv2d / conv2d_bp: CONVOLUTION/1 forward AND backward ─────────────────────────
    //
    // conv2d_bp (CONV_IM2COL_GEMM_BP, backward=true) is a CONVOLUTION/1 row through the SAME
    // CudnnConvolutionPrimitive, wired via decodeWindowRegion's roles/extended (region.roles[0]=x, [1]=w, [2]=bias;
    // region.extended[1]=gradO input index, [2]=gradI/[3]=gradW/[5]=gradB output indices). The tests use a dense
    // OIYX (wFormat 1, matching NCHW) weight array, the only canonical layout this row admits (see
    // CudnnConvolutionPrimitive::capability's weightLayoutMatchesData check) and VALID padding (symmetric, so the
    // asymmetric-padding decline never triggers). A forward convolution bound to a bias operand is two vendor calls
    // (cudnnConvolutionForward, cudnnAddTensor) for one op, so the forward rows serve the bias-free form and decline
    // the biased form before the call (the *WithBiasHasNoVendorRow tests). The backward rows keep the bias gradient:
    // cudnnConvolutionBackwardBias is the one vendor call that produces the bias-gradient output.

    private static INDArray conv2dWeights(DataType type, long oC, long iC, long kH, long kW) {
        long length = oC * iC * kH * kW;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 41) % 89) / 23.0 - 1.9;
        return Nd4j.createFromArray(values).reshape(new long[]{oC, iC, kH, kW}).castTo(type);
    }

    /** A null {@code bias} builds the bias-free conv2d; a non-null one binds it as the op's third operand. */
    private static INDArray conv2dRun(boolean helpers, INDArray x, INDArray w, INDArray bias) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = bias == null ? null : sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(w.size(2)).kW(w.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    /**
     * The gradients of {@code sum(out * gradO)} for conv2d: a constant upstream gradient makes the backward stage the
     * one contraction the vendor helper replaces, whatever the forward stage computes.
     */
    private static Map<String, INDArray> conv2dGradients(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                                         INDArray gradO) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(w.size(2)).kW(w.size(3)).sH(1).sW(1).pH(0).pW(0).dH(1).dW(1)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(Conv2DConfig.NCHW)
                    .weightsFormat(WeightsFormat.OIYX)
                    .build();
            SDVariable out = sd.cnn().conv2d("out", xVar, wVar, bVar, config);
            sd.setLossVariables(sd.sum("loss", out.mul(sd.constant("g", gradO))).name());
            return sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    @Test
    void cudnnConv2dForwardIsDerivedAndAgrees() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(DataType.FLOAT);
        INDArray w = conv2dWeights(DataType.FLOAT, oC, iC, kH, kW);
        String what = "conv2d FLOAT32";

        INDArray nativeOut = conv2dRun(false, x, w, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] = conv2dRun(true, x, w, null));
        assertTrue(ran, what + ": the derived cuDNN CONVOLUTION/1 forward helper never ran");

        assertWithinContraction(what, DataType.FLOAT, iC * kH * kW,
                conv2dRun(false, absoluteDouble(x), absoluteDouble(w), null), nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager conv2d"),
                what + ": conv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * A bias operand makes a forward convolution two vendor calls (cudnnConvolutionForward, then cudnnAddTensor)
     * for one op, so {@code CudnnConvolutionPrimitive::capability} declines it before the call: no CUDA-engine
     * helper runs and the result is bit-identical to the helpers-off native result.
     */
    @Test
    void cudnnConv2dForwardWithBiasHasNoVendorRow() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(DataType.FLOAT);
        INDArray w = conv2dWeights(DataType.FLOAT, oC, iC, kH, kW);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{oC});
        String what = "conv2d FLOAT32 with a bias operand";

        INDArray nativeOut = conv2dRun(false, x, w, bias);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] = conv2dRun(true, x, w, bias));
        assertFalse(ran, what + ": a CUDA-engine helper ran a convolution plus a bias add, which is two vendor "
                + "calls for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    // conv2d BFLOAT16: admission goes entirely through cudnnConvBflat16AlgoExists (cudnnUtils.cu) --
    // cudnnGetConvolutionForwardAlgorithm_v7 run as a non-executing, capture-safe heuristic query (never
    // cudnnFindConvolutionForwardAlgorithm, which benchmarks real kernel launches) reporting at least one
    // CUDNN_STATUS_SUCCESS candidate at the descriptor's own math type, gated additionally on
    // cudnnDeviceComputesBfloat16() (sm_80+/Ampere). This proves the algo-probe route itself admits and executes a
    // real conv2d, not just that the dtype is in an allowlist.
    @Test
    void cudnnConv2dForwardAtBfloat16IsDerivedAndAgrees() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 conv2d");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(DataType.BFLOAT16);
        INDArray w = conv2dWeights(DataType.BFLOAT16, oC, iC, kH, kW);
        String what = "conv2d BFLOAT16";

        INDArray nativeOut = conv2dRun(false, x, w, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("conv2d", () -> helperOut[0] = conv2dRun(true, x, w, null));
        assertTrue(ran, what + ": the derived cuDNN CONVOLUTION/1 forward helper never ran through the algo probe "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, DataType.BFLOAT16, iC * kH * kW,
                conv2dRun(false, absoluteDouble(x), absoluteDouble(w), null), nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager conv2d"),
                what + ": conv2d should be DERIVED in the eager-delegation census: " + states);
    }

    @Test
    void cudnnConv2dBackwardIsDerivedAndAgrees() {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        long bS = 1, iC = 2, iH = 6, iW = 7, oC = 3, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 53) % 97) / 11.0 - 4.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(DataType.FLOAT);
        INDArray w = conv2dWeights(DataType.FLOAT, oC, iC, kH, kW);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{oC});
        String what = "conv2d_bp FLOAT32";

        INDArray gradO = binaryLhs(DataType.FLOAT, conv2dRun(false, x, w, null).shape());
        Map<String, INDArray> nativeGrads = conv2dGradients(false, x, w, bias, gradO);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("conv2d_bp", () -> helperGrads[0] = conv2dGradients(true, x, w, bias, gradO));
        assertTrue(ran, what + ": the derived cuDNN CONVOLUTION/1 backward helper never ran");

        Map<String, INDArray> magnitude = conv2dGradients(false, absoluteDouble(x), absoluteDouble(w),
                absoluteDouble(bias), absoluteDouble(gradO));
        long positions = gradO.size(0) * gradO.size(2) * gradO.size(3);
        long[] products = {oC * kH * kW, positions, positions};
        String[] variables = {"x", "w", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", DataType.FLOAT, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager conv2d_bp"),
                what + ": conv2d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────── depthwise_conv2d / depthwise_conv2d_bp: DEPTHWISE_IM2COL_GEMM(_BP) ─────────────────────
    //
    // conv2d/conv2d_bp above only exercise cudnnConvolutionRows()'s plain (ungrouped) rows.
    // cudnnDepthwiseConvolutionRows() is a SEPARATE
    // DelegatedOp set (grouped denseWeights(/*grouped=*/true) binding, depthMultiplier-aware capability() in
    // CudnnConvolutionPrimitive) that this file never exercised -- only ConvExplicitPaddingParityTest's own
    // VALID/explicit-padding sweep touched depthwise_conv2d at all, and that test checks numeric parity against a
    // pad-then-VALID reference, never the DERIVED census state or that the cuDNN helper (vs. a decline to native)
    // actually ran. Covers multiplier (mC) > 1, NCHW and NHWC, and dilation 1 and 2, forward and backward.
    // WindowRegionTuple.dilation defaults to WindowDilation::ANY (RowDispatch.h) and is not narrowed by either
    // cudnnDepthwiseConvolutionRows()'s positional literal (which only sets expansion/entry/inputs/outputs/pool/
    // average/backward/rank/includePad) or by any `dilations[i] != 1` guard in CudnnConvolutionPrimitive's
    // capability() (only cuDNN POOL declines on dilation, at `< 0`) -- dilation 2 is expected to admit, not decline.

    private static INDArray depthwiseWeights(DataType type, long kH, long kW, long iC, long mC) {
        long length = kH * kW * iC * mC;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 43) % 83) / 19.0 - 2.1;
        return Nd4j.createFromArray(values).reshape(new long[]{kH, kW, iC, mC}).castTo(type);
    }

    /** A null {@code bias} builds the bias-free depthwise_conv2d; a non-null one binds it as the third operand. */
    private static INDArray depthwiseConv2dRun(boolean helpers, INDArray x, INDArray dw, INDArray bias,
                                                String dataFormat, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable dwVar = sd.constant("dw", dw);
            SDVariable bVar = bias == null ? null : sd.constant("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(dw.size(0)).kW(dw.size(1)).sH(1).sW(1).pH(0).pW(0).dH(dH).dW(dW)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().depthWiseConv2d("out", xVar, dwVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    /** The gradients of {@code sum(out * gradO)} for depthwise_conv2d, as {@link #conv2dGradients} builds them. */
    private static Map<String, INDArray> depthwiseConv2dGradients(boolean helpers, INDArray x, INDArray dw,
                                                                  INDArray bias, INDArray gradO, String dataFormat,
                                                                  long dilation) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable dwVar = sd.var("dw", dw);
            SDVariable bVar = sd.var("b", bias);
            Conv2DConfig config = Conv2DConfig.builder()
                    .kH(dw.size(0)).kW(dw.size(1)).sH(1).sW(1).pH(0).pW(0).dH(dilation).dW(dilation)
                    .paddingMode(PaddingMode.VALID)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().depthWiseConv2d("out", xVar, dwVar, bVar, config);
            sd.setLossVariables(sd.sum("loss", out.mul(sd.constant("g", gradO))).name());
            return sd.calculateGradients(Collections.emptyMap(), "x", "dw", "b");
        });
    }

    static Stream<Arguments> depthwiseDilationLayoutMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{Conv2DConfig.NCHW, Conv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                cases.add(Arguments.of(dataFormat, dilation));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "depthwise_conv2d forward dataFormat={0} dilation={1}")
    @MethodSource("depthwiseDilationLayoutMatrix")
    void cudnnDepthwiseConv2dForwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);
        long bS = 1, iC = 2, iH = 7, iW = 8, mC = 2, kH = 2, kW = 3;
        long[] xShape = nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 59) % 101) / 9.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray dw = depthwiseWeights(DataType.FLOAT, kH, kW, iC, mC);
        String what = "depthwise_conv2d FLOAT32 " + dataFormat + " dilation=" + dilation;

        INDArray nativeOut = depthwiseConv2dRun(false, x, dw, null, dataFormat, dilation, dilation);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("depthwise_conv2d",
                () -> helperOut[0] = depthwiseConv2dRun(true, x, dw, null, dataFormat, dilation, dilation));
        assertTrue(ran, what + ": the derived cuDNN DEPTHWISE_IM2COL_GEMM forward helper never ran");

        assertWithinContraction(what, DataType.FLOAT, kH * kW,
                depthwiseConv2dRun(false, absoluteDouble(x), absoluteDouble(dw), null, dataFormat, dilation, dilation),
                nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager depthwise_conv2d"),
                what + ": depthwise_conv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * The forward depthwise row binds no bias operand: a bias add after the vendor convolution is a second vendor
     * call (cudnnAddTensor). The biased form declines before the call, no CUDA-engine helper runs, and the result is
     * bit-identical to the helpers-off native result.
     */
    @ParameterizedTest(name = "depthwise_conv2d forward with bias has no vendor row dataFormat={0} dilation={1}")
    @MethodSource("depthwiseDilationLayoutMatrix")
    void cudnnDepthwiseConv2dForwardWithBiasHasNoVendorRow(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);
        long bS = 1, iC = 2, iH = 7, iW = 8, mC = 2, kH = 2, kW = 3;
        long[] xShape = nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 59) % 101) / 9.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray dw = depthwiseWeights(DataType.FLOAT, kH, kW, iC, mC);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{iC * mC});
        String what = "depthwise_conv2d FLOAT32 with a bias operand " + dataFormat + " dilation=" + dilation;

        INDArray nativeOut = depthwiseConv2dRun(false, x, dw, bias, dataFormat, dilation, dilation);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("depthwise_conv2d",
                () -> helperOut[0] = depthwiseConv2dRun(true, x, dw, bias, dataFormat, dilation, dilation));
        assertFalse(ran, what + ": a CUDA-engine helper ran a depthwise convolution plus a bias add, which is two "
                + "vendor calls for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    @ParameterizedTest(name = "depthwise_conv2d backward dataFormat={0} dilation={1}")
    @MethodSource("depthwiseDilationLayoutMatrix")
    void cudnnDepthwiseConv2dBackwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nhwc = dataFormat.equals(Conv2DConfig.NHWC);
        long bS = 1, iC = 2, iH = 7, iW = 8, mC = 2, kH = 2, kW = 3;
        long[] xShape = nhwc ? new long[]{bS, iH, iW, iC} : new long[]{bS, iC, iH, iW};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 59) % 101) / 9.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray dw = depthwiseWeights(DataType.FLOAT, kH, kW, iC, mC);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{iC * mC});
        String what = "depthwise_conv2d_bp FLOAT32 " + dataFormat + " dilation=" + dilation;

        INDArray gradO = binaryLhs(DataType.FLOAT,
                depthwiseConv2dRun(false, x, dw, null, dataFormat, dilation, dilation).shape());
        Map<String, INDArray> nativeGrads = depthwiseConv2dGradients(false, x, dw, bias, gradO, dataFormat, dilation);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("depthwise_conv2d_bp",
                () -> helperGrads[0] = depthwiseConv2dGradients(true, x, dw, bias, gradO, dataFormat, dilation));
        assertTrue(ran, what + ": the derived cuDNN DEPTHWISE_IM2COL_GEMM backward helper never ran");

        Map<String, INDArray> magnitude = depthwiseConv2dGradients(false, absoluteDouble(x), absoluteDouble(dw),
                absoluteDouble(bias), absoluteDouble(gradO), dataFormat, dilation);
        long positions = gradO.length() / (iC * mC);
        long[] products = {mC * kH * kW, positions, positions};
        String[] variables = {"x", "dw", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", DataType.FLOAT, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager depthwise_conv2d_bp"),
                what + ": depthwise_conv2d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────────── deconv2d / deconv2d_bp: DECONV_GEMM_COL2IM(_BP) ─────────────────────────
    //
    // deconv2d has NO cuDNN deconvolution primitive -- CudnnConvolutionPrimitive::runDeconvForward/
    // runDeconvBackward service it via cudnnConvolutionBackwardData (forward) and cudnnConvolutionForward +
    // cudnnConvolutionBackwardFilter + cudnnConvolutionBackwardBias (backward). Weight shape [kH,kW,oC,iC]
    // (DeConv2DConfig's default weightsFormat, same literal order ConvExplicitPaddingParityTest's own deconv2d
    // tests use) -- the
    // DECONV region's own wFormat-1 convention ([iC,oC,k...] internally) is resolved by the SAME windowWeights()/
    // denseWeights(/*grouped=*/false) machinery as plain conv2d above, with no separate adapter. Covers NCHW and
    // NHWC and dilation 1 and 2 (same WindowDilation::ANY reasoning as the depthwise section above), forward and
    // backward, VALID padding (symmetric, so the asymmetric-SAME-remainder decline never triggers here). The forward
    // row serves the bias-free deconvolution; a bias operand adds a second vendor call (cudnnAddTensor), so the biased
    // forward form declines before the call. The backward row produces each of gradI, gradW and gradB with its own
    // vendor call.

    private static INDArray deconv2dWeights(DataType type, long kH, long kW, long oC, long iC) {
        long length = kH * kW * oC * iC;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 47) % 79) / 17.0 - 2.3;
        return Nd4j.createFromArray(values).reshape(new long[]{kH, kW, oC, iC}).castTo(type);
    }

    /** A null {@code bias} builds the bias-free deconv2d; a non-null one binds it as the third operand. */
    private static INDArray deconv2dRun(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                         String dataFormat, long dH, long dW) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.constant("x", x);
            SDVariable wVar = sd.constant("w", w);
            SDVariable bVar = bias == null ? null : sd.constant("b", bias);
            DeConv2DConfig config = DeConv2DConfig.builder()
                    .kH(w.size(0)).kW(w.size(1)).sH(1).sW(1).pH(0).pW(0).dH(dH).dW(dW)
                    .isSameMode(false)
                    .dataFormat(dataFormat)
                    .build();
            sd.cnn().deconv2d("out", xVar, wVar, bVar, config);
            return sd.outputSingle(Collections.emptyMap(), "out").dup();
        });
    }

    /** The gradients of {@code sum(out * gradO)} for deconv2d, as {@link #conv2dGradients} builds them. */
    private static Map<String, INDArray> deconv2dGradients(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                                           INDArray gradO, String dataFormat, long dilation) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable xVar = sd.var("x", x);
            SDVariable wVar = sd.var("w", w);
            SDVariable bVar = sd.var("b", bias);
            DeConv2DConfig config = DeConv2DConfig.builder()
                    .kH(w.size(0)).kW(w.size(1)).sH(1).sW(1).pH(0).pW(0).dH(dilation).dW(dilation)
                    .isSameMode(false)
                    .dataFormat(dataFormat)
                    .build();
            SDVariable out = sd.cnn().deconv2d("out", xVar, wVar, bVar, config);
            sd.setLossVariables(sd.sum("loss", out.mul(sd.constant("g", gradO))).name());
            return sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    static Stream<Arguments> deconvDilationLayoutMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{DeConv2DConfig.NCHW, DeConv2DConfig.NHWC}) {
            for (long dilation : new long[]{1, 2}) {
                cases.add(Arguments.of(dataFormat, dilation));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "deconv2d forward dataFormat={0} dilation={1}")
    @MethodSource("deconvDilationLayoutMatrix")
    void cudnnDeconv2dForwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nchw = dataFormat.equals(DeConv2DConfig.NCHW);
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        long[] xShape = nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 61) % 103) / 10.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray w = deconv2dWeights(DataType.FLOAT, kH, kW, oC, iC);
        String what = "deconv2d FLOAT32 " + dataFormat + " dilation=" + dilation;

        INDArray nativeOut = deconv2dRun(false, x, w, null, dataFormat, dilation, dilation);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv2d",
                () -> helperOut[0] = deconv2dRun(true, x, w, null, dataFormat, dilation, dilation));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM forward helper never ran");

        assertWithinContraction(what, DataType.FLOAT, iC * kH * kW,
                deconv2dRun(false, absoluteDouble(x), absoluteDouble(w), null, dataFormat, dilation, dilation),
                nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv2d"),
                what + ": deconv2d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * A bias operand makes a forward deconvolution two vendor calls (cudnnConvolutionBackwardData, then
     * cudnnAddTensor): the biased form declines before the call, no CUDA-engine helper runs, and the result is
     * bit-identical to the helpers-off native result.
     */
    @ParameterizedTest(name = "deconv2d forward with bias has no vendor row dataFormat={0} dilation={1}")
    @MethodSource("deconvDilationLayoutMatrix")
    void cudnnDeconv2dForwardWithBiasHasNoVendorRow(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nchw = dataFormat.equals(DeConv2DConfig.NCHW);
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        long[] xShape = nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 61) % 103) / 10.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray w = deconv2dWeights(DataType.FLOAT, kH, kW, oC, iC);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{oC});
        String what = "deconv2d FLOAT32 with a bias operand " + dataFormat + " dilation=" + dilation;

        INDArray nativeOut = deconv2dRun(false, x, w, bias, dataFormat, dilation, dilation);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv2d",
                () -> helperOut[0] = deconv2dRun(true, x, w, bias, dataFormat, dilation, dilation));
        assertFalse(ran, what + ": a CUDA-engine helper ran a deconvolution plus a bias add, which is two vendor "
                + "calls for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    @ParameterizedTest(name = "deconv2d backward dataFormat={0} dilation={1}")
    @MethodSource("deconvDilationLayoutMatrix")
    void cudnnDeconv2dBackwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean nchw = dataFormat.equals(DeConv2DConfig.NCHW);
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        long[] xShape = nchw ? new long[]{bS, iC, iH, iW} : new long[]{bS, iH, iW, iC};
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 61) % 103) / 10.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(xShape).castTo(DataType.FLOAT);
        INDArray w = deconv2dWeights(DataType.FLOAT, kH, kW, oC, iC);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{oC});
        String what = "deconv2d_bp FLOAT32 " + dataFormat + " dilation=" + dilation;

        INDArray gradO = binaryLhs(DataType.FLOAT,
                deconv2dRun(false, x, w, null, dataFormat, dilation, dilation).shape());
        Map<String, INDArray> nativeGrads = deconv2dGradients(false, x, w, bias, gradO, dataFormat, dilation);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("deconv2d_bp",
                () -> helperGrads[0] = deconv2dGradients(true, x, w, bias, gradO, dataFormat, dilation));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM backward helper never ran");

        Map<String, INDArray> magnitude = deconv2dGradients(false, absoluteDouble(x), absoluteDouble(w),
                absoluteDouble(bias), absoluteDouble(gradO), dataFormat, dilation);
        long[] products = {oC * kH * kW, x.length() / iC, gradO.length() / oC};
        String[] variables = {"x", "w", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", DataType.FLOAT, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv2d_bp"),
                what + ": deconv2d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────── deconv2d(_bp) HALF/BFLOAT16/DOUBLE: F2's role-mapped probe widening ─────────────────────
    //
    // cudnnDeconvolutionRows() (cudnnOps.cu) widened from a bare FLOAT32-only WindowRegionTuple to the same
    // appendType({HALF,BFLOAT16,FLOAT32,DOUBLE}) loop cudnnConvolutionRows()/cudnnDepthwiseConvolutionRows() use;
    // CudnnConvolutionPrimitive::capability()'s deconv forward/backward branches pick probeInput/probeOutput/
    // direction (role-mapped, (z,w,x) forward / (gradO,w,x) backward) and call the SAME cudnnConvBflat16AlgoExists/
    // cudnnConvDoubleUsable probes plain conv uses -- the probe decides admission, not a hardcoded exclusion. NCHW,
    // dilation=1 only (the dataFormat/dilation matrix above already covers FLOAT32; this isolates dtype coverage).

    static Stream<Arguments> deconvDtypeCases() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.BFLOAT16), Arguments.of(DataType.DOUBLE));
    }

    @ParameterizedTest(name = "deconv2d forward {0}")
    @MethodSource("deconvDtypeCases")
    void cudnnDeconv2dForwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        if (type == DataType.BFLOAT16)
            assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 deconv");
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 61) % 103) / 10.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(type);
        INDArray w = deconv2dWeights(type, kH, kW, oC, iC);
        String what = "deconv2d " + type;

        INDArray nativeOut = deconv2dRun(false, x, w, null, DeConv2DConfig.NCHW, 1, 1);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv2d", () -> helperOut[0] = deconv2dRun(true, x, w, null, DeConv2DConfig.NCHW, 1, 1));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM forward helper never ran "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, type, iC * kH * kW,
                deconv2dRun(false, absoluteDouble(x), absoluteDouble(w), null, DeConv2DConfig.NCHW, 1, 1),
                nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv2d"),
                what + ": deconv2d should be DERIVED in the eager-delegation census: " + states);
    }

    @ParameterizedTest(name = "deconv2d backward {0}")
    @MethodSource("deconvDtypeCases")
    void cudnnDeconv2dBackwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        if (type == DataType.BFLOAT16)
            assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 deconv");
        long bS = 1, iC = 2, oC = 3, iH = 6, iW = 7, kH = 2, kW = 3;
        double[] xValues = new double[(int) (bS * iC * iH * iW)];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 61) % 103) / 10.0 - 5.0;
        INDArray x = Nd4j.createFromArray(xValues).reshape(new long[]{bS, iC, iH, iW}).castTo(type);
        INDArray w = deconv2dWeights(type, kH, kW, oC, iC);
        INDArray bias = binaryRhs(type, new long[]{oC});
        String what = "deconv2d_bp " + type;

        INDArray gradO = binaryLhs(type, deconv2dRun(false, x, w, null, DeConv2DConfig.NCHW, 1, 1).shape());
        Map<String, INDArray> nativeGrads = deconv2dGradients(false, x, w, bias, gradO, DeConv2DConfig.NCHW, 1);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("deconv2d_bp",
                () -> helperGrads[0] = deconv2dGradients(true, x, w, bias, gradO, DeConv2DConfig.NCHW, 1));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM backward helper never ran "
                + "(a native fallback is a test failure)");

        Map<String, INDArray> magnitude = deconv2dGradients(false, absoluteDouble(x), absoluteDouble(w),
                absoluteDouble(bias), absoluteDouble(gradO), DeConv2DConfig.NCHW, 1);
        long[] products = {oC * kH * kW, x.length() / iC, gradO.length() / oC};
        String[] variables = {"x", "w", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", type, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv2d_bp"),
                what + ": deconv2d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────── deconv3d / deconv3d_bp: derived DECONV_GEMM_COL2IM(_BP) at spatial rank 3 ─────────────────────
    //
    // ADR-0159: platform/cudnn/deconv3d.cu is deleted. cudnnDeconvolutionRows() registers the rank-3
    // DECONV_GEMM_COL2IM(_BP) rows on the same CudnnConvolutionPrimitive the deconv2d rows above use
    // (runDeconvForward/runDeconvBackward build spatial+2 descriptors). Weights [kD, kH, kW, oC, iC] (SDCNN.deconv3d's
    // documented layout, wFormat 0), NCDHW and NDHWC, dilation 1 and 2, VALID padding. Native deconv3d with helpers
    // off is the oracle; the bounds are the deconv2d rows' own. As for deconv2d, the forward row serves the bias-free
    // deconvolution and declines the biased form before the call (a bias add is a second vendor call).

    /** A null {@code bias} builds the bias-free deconv3d; a non-null one binds it as the third operand. */
    private static INDArray deconv3dRun(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                         DeConv3DConfig config) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable biasVar = bias == null ? null : sd.constant("b", bias);
            SDVariable out = sd.cnn().deconv3d("out", sd.constant("x", x), sd.constant("w", w), biasVar, config);
            return sd.outputSingle(Collections.emptyMap(), out.name()).dup();
        });
    }

    /** The gradients of {@code sum(out * gradO)} for deconv3d, as {@link #conv2dGradients} builds them. */
    private static Map<String, INDArray> deconv3dGradients(boolean helpers, INDArray x, INDArray w, INDArray bias,
                                                           INDArray gradO, String dataFormat, long dilation) {
        return withHelpers(helpers, () -> {
            SameDiff sd = SameDiff.create();
            SDVariable out = sd.cnn().deconv3d("out", sd.var("x", x), sd.var("w", w), sd.var("b", bias),
                    deconv3dConfig(w, dataFormat, dilation));
            sd.setLossVariables(sd.sum("loss", out.mul(sd.constant("g", gradO))).name());
            return sd.calculateGradients(Collections.emptyMap(), "x", "w", "b");
        });
    }

    private static INDArray deconv3dWeights(long kD, long kH, long kW, long oC, long iC) {
        long length = kD * kH * kW * oC * iC;
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 47) % 79) / 17.0 - 2.3;
        return Nd4j.createFromArray(values).reshape(new long[]{kD, kH, kW, oC, iC}).castTo(DataType.FLOAT);
    }

    private static INDArray deconv3dInput(boolean ncdhw, long bS, long iC, long iD, long iH, long iW) {
        long[] shape = ncdhw ? new long[]{bS, iC, iD, iH, iW} : new long[]{bS, iD, iH, iW, iC};
        double[] values = new double[(int) (bS * iC * iD * iH * iW)];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 61) % 103) / 10.0 - 5.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    private static DeConv3DConfig deconv3dConfig(INDArray w, String dataFormat, long dilation) {
        return DeConv3DConfig.builder()
                .kD(w.size(0)).kH(w.size(1)).kW(w.size(2))
                .sD(1).sH(1).sW(1).pD(0).pH(0).pW(0)
                .dD(dilation).dH(dilation).dW(dilation)
                .isSameMode(false)
                .dataFormat(dataFormat)
                .build();
    }

    static Stream<Arguments> deconv3dDilationLayoutMatrix() {
        List<Arguments> cases = new ArrayList<>();
        for (String dataFormat : new String[]{DeConv3DConfig.NCDHW, DeConv3DConfig.NDHWC}) {
            for (long dilation : new long[]{1, 2}) {
                cases.add(Arguments.of(dataFormat, dilation));
            }
        }
        return cases.stream();
    }

    @ParameterizedTest(name = "deconv3d forward dataFormat={0} dilation={1}")
    @MethodSource("deconv3dDilationLayoutMatrix")
    void cudnnDeconv3dForwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean ncdhw = dataFormat.equals(DeConv3DConfig.NCDHW);
        INDArray x = deconv3dInput(ncdhw, 1, 2, 3, 4, 5);
        INDArray w = deconv3dWeights(2, 2, 3, 3, 2);
        String what = "deconv3d FLOAT32 " + dataFormat + " dilation=" + dilation;

        Function<Boolean, INDArray> run = (helpers) ->
                deconv3dRun(helpers, x, w, null, deconv3dConfig(w, dataFormat, dilation));
        INDArray nativeOut = run.apply(false);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv3d", () -> helperOut[0] = run.apply(true));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM rank-3 forward helper never ran");

        assertWithinContraction(what, DataType.FLOAT, w.size(0) * w.size(1) * w.size(2) * w.size(4),
                deconv3dRun(false, absoluteDouble(x), absoluteDouble(w), null,
                        deconv3dConfig(w, dataFormat, dilation)),
                nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv3d"),
                what + ": deconv3d should be DERIVED in the eager-delegation census: " + states);
    }

    /**
     * A bias operand makes a forward deconvolution two vendor calls (cudnnConvolutionBackwardData, then
     * cudnnAddTensor): the biased form declines before the call, no CUDA-engine helper runs, and the result is
     * bit-identical to the helpers-off native result.
     */
    @ParameterizedTest(name = "deconv3d forward with bias has no vendor row dataFormat={0} dilation={1}")
    @MethodSource("deconv3dDilationLayoutMatrix")
    void cudnnDeconv3dForwardWithBiasHasNoVendorRow(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean ncdhw = dataFormat.equals(DeConv3DConfig.NCDHW);
        INDArray x = deconv3dInput(ncdhw, 1, 2, 3, 4, 5);
        INDArray w = deconv3dWeights(2, 2, 3, 3, 2);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{3});
        String what = "deconv3d FLOAT32 with a bias operand " + dataFormat + " dilation=" + dilation;

        Function<Boolean, INDArray> run = (helpers) ->
                deconv3dRun(helpers, x, w, bias, deconv3dConfig(w, dataFormat, dilation));
        INDArray nativeOut = run.apply(false);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv3d", () -> helperOut[0] = run.apply(true));
        assertFalse(ran, what + ": a CUDA-engine helper ran a deconvolution plus a bias add, which is two vendor "
                + "calls for one op");
        assertBitExact(what, nativeOut, helperOut[0]);
    }

    @ParameterizedTest(name = "deconv3d backward dataFormat={0} dilation={1}")
    @MethodSource("deconv3dDilationLayoutMatrix")
    void cudnnDeconv3dBackwardIsDerivedAndAgrees(String dataFormat, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        boolean ncdhw = dataFormat.equals(DeConv3DConfig.NCDHW);
        INDArray x = deconv3dInput(ncdhw, 1, 2, 3, 4, 5);
        INDArray w = deconv3dWeights(2, 2, 3, 3, 2);
        INDArray bias = binaryRhs(DataType.FLOAT, new long[]{3});
        String what = "deconv3d_bp FLOAT32 " + dataFormat + " dilation=" + dilation;

        INDArray gradO = binaryLhs(DataType.FLOAT,
                deconv3dRun(false, x, w, null, deconv3dConfig(w, dataFormat, dilation)).shape());
        Map<String, INDArray> nativeGrads = deconv3dGradients(false, x, w, bias, gradO, dataFormat, dilation);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("deconv3d_bp",
                () -> helperGrads[0] = deconv3dGradients(true, x, w, bias, gradO, dataFormat, dilation));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM_BP rank-3 backward helper never ran");

        Map<String, INDArray> magnitude = deconv3dGradients(false, absoluteDouble(x), absoluteDouble(w),
                absoluteDouble(bias), absoluteDouble(gradO), dataFormat, dilation);
        long kernelVolume = w.size(0) * w.size(1) * w.size(2);
        long[] products = {w.size(3) * kernelVolume, x.length() / w.size(4), gradO.length() / w.size(3)};
        String[] variables = {"x", "w", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", DataType.FLOAT, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv3d_bp"),
                what + ": deconv3d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────── deconv3d(_bp) HALF/BFLOAT16/DOUBLE: F2's role-mapped probe widening ─────────────────────
    //
    // Same cudnnDeconvolutionRows()/CudnnConvolutionPrimitive::capability() widening as the deconv2d dtype sweep
    // above, at spatial rank 3. NCDHW, dilation=1 only (the dataFormat/dilation matrix above already covers
    // FLOAT32; this isolates dtype coverage).

    @ParameterizedTest(name = "deconv3d forward {0}")
    @MethodSource("deconvDtypeCases")
    void cudnnDeconv3dForwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        if (type == DataType.BFLOAT16)
            assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 deconv");
        INDArray x = deconv3dInput(true, 1, 2, 3, 4, 5).castTo(type);
        INDArray w = deconv3dWeights(2, 2, 3, 3, 2).castTo(type);
        String what = "deconv3d " + type;

        Function<Boolean, INDArray> run = (helpers) ->
                deconv3dRun(helpers, x, w, null, deconv3dConfig(w, DeConv3DConfig.NCDHW, 1));
        INDArray nativeOut = run.apply(false);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("deconv3d", () -> helperOut[0] = run.apply(true));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM rank-3 forward helper never ran "
                + "(a native fallback is a test failure)");

        assertWithinContraction(what, type, w.size(0) * w.size(1) * w.size(2) * w.size(4),
                deconv3dRun(false, absoluteDouble(x), absoluteDouble(w), null,
                        deconv3dConfig(w, DeConv3DConfig.NCDHW, 1)),
                nativeOut, helperOut[0]);

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv3d"),
                what + ": deconv3d should be DERIVED in the eager-delegation census: " + states);
    }

    @ParameterizedTest(name = "deconv3d backward {0}")
    @MethodSource("deconvDtypeCases")
    void cudnnDeconv3dBackwardAtWidenedDtypesIsDerivedAndAgrees(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        if (type == DataType.BFLOAT16)
            assumeTrue(cudaDeviceComputesBfloat16Matmul(), "needs an sm_80+ (Ampere) device for cuDNN BFLOAT16 deconv");
        INDArray x = deconv3dInput(true, 1, 2, 3, 4, 5).castTo(type);
        INDArray w = deconv3dWeights(2, 2, 3, 3, 2).castTo(type);
        INDArray bias = binaryRhs(type, new long[]{3});
        String what = "deconv3d_bp " + type;

        INDArray gradO = binaryLhs(type,
                deconv3dRun(false, x, w, null, deconv3dConfig(w, DeConv3DConfig.NCDHW, 1)).shape());
        Map<String, INDArray> nativeGrads = deconv3dGradients(false, x, w, bias, gradO, DeConv3DConfig.NCDHW, 1);
        Map<String, INDArray>[] helperGrads = new Map[1];
        boolean ran = helperRan("deconv3d_bp",
                () -> helperGrads[0] = deconv3dGradients(true, x, w, bias, gradO, DeConv3DConfig.NCDHW, 1));
        assertTrue(ran, what + ": the derived cuDNN DECONV_GEMM_COL2IM_BP rank-3 backward helper never ran "
                + "(a native fallback is a test failure)");

        Map<String, INDArray> magnitude = deconv3dGradients(false, absoluteDouble(x), absoluteDouble(w),
                absoluteDouble(bias), absoluteDouble(gradO), DeConv3DConfig.NCDHW, 1);
        long kernelVolume = w.size(0) * w.size(1) * w.size(2);
        long[] products = {w.size(3) * kernelVolume, x.length() / w.size(4), gradO.length() / w.size(3)};
        String[] variables = {"x", "w", "b"};
        for (int v = 0; v < variables.length; v++)
            assertWithinContraction(what + " grad(" + variables[v] + ")", type, products[v],
                    magnitude.get(variables[v]), nativeGrads.get(variables[v]), helperGrads[0].get(variables[v]));

        Map<String, String> states = delegationCensus();
        assertEquals("DERIVED", states.get("cudnn_delegation_eager deconv3d_bp"),
                what + ": deconv3d_bp should be DERIVED in the eager-delegation census: " + states);
    }

    // ───────────────────── identity: hand helper retired, no derived row ─────────────────────
    //
    // ADR-0159: platform/cudnn/transform.cu is deleted. Its PLATFORM_IMPL(identity, ENGINE_CUDA) was a
    // cudnnTransformTensor copy (alpha 1, beta 0): the native copy's exact memory traffic plus host descriptor setup, so
    // it could only slow down the op it preempted, and no cuDNN row states a pure copy. identity must run natively and
    // stay bit-exact.

    static Stream<Arguments> identityDtypes() {
        return Stream.of(Arguments.of(DataType.HALF), Arguments.of(DataType.FLOAT), Arguments.of(DataType.DOUBLE));
    }

    @ParameterizedTest(name = "identity {0} runs native with no cuDNN helper")
    @MethodSource("identityDtypes")
    void cudnnIdentityHelperIsRetired(DataType type) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        INDArray x = reluInput(type);
        INDArray[] out = new INDArray[1];
        boolean ran = helperRan("identity", () -> out[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(x).build())[0].dup()));
        assertFalse(ran, "identity " + type + ": a CUDA-engine helper ran for a pure copy");

        double[] e = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = out[0].castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(e.length, a.length, "identity " + type + ": length mismatch");
        for (int i = 0; i < e.length; i++)
            assertEquals(Double.doubleToLongBits(e[i]), Double.doubleToLongBits(a[i]), "identity " + type + " @ " + i);
        assertNull(delegationCensus().get("cudnn_delegation_eager identity"),
                "identity " + type + ": the census lists a cuDNN identity row");
    }

    // ───────────────────── sconv2d: no cuDNN row ─────────────────────
    //
    // sconv2d is a depthwise convolution followed by a pointwise convolution: two cuDNN ops, not one, so cuDNN lists
    // no sconv2d row (cudnnOps.cu); fusing the two stages is the job of a backend lowering. With helpers on, sconv2d
    // runs its native body, bit-identical to the helpers-off run, and the census lists no cuDNN sconv2d row.

    private static INDArray sconvValues(long[] shape, int stride, int modulus) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * stride) % modulus) / (modulus / 6.0) - 3.0;
        return Nd4j.createFromArray(values).reshape(shape).castTo(DataType.FLOAT);
    }

    /** sconv2d with wFormat 0 weights: depthwise [kH, kW, iC, mC], pointwise [1, 1, iC*mC, oC]. */
    private static INDArray sconv2dRun(boolean helpers, INDArray x, INDArray depth, INDArray point, INDArray bias,
                                       long dilation, int paddingMode, boolean nhwc) {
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

    @ParameterizedTest(name = "sconv2d pointwise={0} bias={1} nhwc={2} paddingMode={3} mC={4} dilation={5}")
    @MethodSource("sconv2dMatrix")
    void cudnnSconv2dHasNoVendorRow(boolean pointwise, boolean withBias, boolean nhwc, int paddingMode,
                                    long mC, long dilation) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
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
        assertFalse(ran, what + ": a CUDA-engine helper ran sconv2d, which is two cuDNN convolutions rather than "
                + "one op");

        assertBitExact(what, expected, actual[0]);
        assertNull(delegationCensus().get("cudnn_delegation_eager sconv2d"),
                what + ": the census lists a cuDNN sconv2d row");
    }

    // ───────────── batchnorm: the channel axes come from NormRegion::featureAxes (ADR-0159 §3q) ─────────────
    //
    // The NORM/1 region's `axes` is batchnorm's REDUCED complement. CudnnNormPrimitive used it as the feature axes,
    // so an NCHW call ({0,2,3}) passed its "every non-batch axis" check and ran cuDNN in PER-ACTIVATION mode against
    // per-channel moments. It now reads featureAxes: spatial for one channel axis (1, or last via a permuted view),
    // per-activation only when every non-batch axis is a feature axis. Every case must RUN the cuDNN helper, agree
    // with an independent double reference, and match native bit for bit.

    // gamma and beta are independent (applyScale / applyOffset): a null one is not passed and its flag is 0.
    private static INDArray batchnormRun(boolean helpers, INDArray x, INDArray mean, INDArray variance,
                                         INDArray gamma, INDArray beta, double epsilon, int[] axes) {
        return withHelpers(helpers, () -> {
            int[] iArgs = new int[axes.length + 2];
            iArgs[0] = gamma != null ? 1 : 0;
            iArgs[1] = beta != null ? 1 : 0;
            System.arraycopy(axes, 0, iArgs, 2, axes.length);
            List<INDArray> inputs = new ArrayList<>(Arrays.asList(x, mean, variance));
            if (gamma != null) inputs.add(gamma);
            if (beta != null) inputs.add(beta);
            DynamicCustomOp.DynamicCustomOpsBuilder op = DynamicCustomOp.builder("batchnorm")
                    .addIntegerArguments(iArgs)
                    .addFloatingPointArguments(epsilon)
                    .addInputs(inputs.toArray(new INDArray[0]));
            return Nd4j.exec(op.build())[0].dup();
        });
    }

    // {shape, feature axes, applyScale, applyOffset}: every layout with gamma and beta, and the NCHW / NHWC spatial
    // layouts also with gamma only, beta only (the params == 3 rows, affine_terms naming which) and neither.
    static Stream<Arguments> cudnnBatchnormLayouts() {
        return Stream.of(
                Arguments.of(new long[]{2, 3, 4, 5}, new int[]{1}, true, true),
                Arguments.of(new long[]{2, 3, 4, 5}, new int[]{1}, true, false),
                Arguments.of(new long[]{2, 3, 4, 5}, new int[]{1}, false, true),
                Arguments.of(new long[]{2, 3, 4, 5}, new int[]{1}, false, false),
                Arguments.of(new long[]{2, 4, 5, 3}, new int[]{3}, true, true),
                Arguments.of(new long[]{2, 4, 5, 3}, new int[]{3}, true, false),
                Arguments.of(new long[]{2, 4, 5, 3}, new int[]{3}, false, true),
                Arguments.of(new long[]{2, 4, 5, 3}, new int[]{3}, false, false),
                Arguments.of(new long[]{2, 3, 2, 4, 5}, new int[]{1}, true, true),
                Arguments.of(new long[]{2, 3, 4, 5}, new int[]{1, 2, 3}, true, true));
    }

    @ParameterizedTest(name = "batchnorm x={0} feature axes {1} gamma={2} beta={3} runs through cuDNN")
    @MethodSource("cudnnBatchnormLayouts")
    void cudnnBatchnormRunsOnItsFeatureAxes(long[] shape, int[] axes, boolean applyScale, boolean applyOffset) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        final double epsilon = 1e-5;
        final double floatEpsilon = Math.ulp(1.0f);
        // Moments: the feature dims keep their extent, every other dim is 1 (rank-1 for one feature axis).
        long[] momentShape;
        if (axes.length == 1) {
            momentShape = new long[]{shape[axes[0]]};
        } else {
            momentShape = new long[shape.length];
            Arrays.fill(momentShape, 1L);
            for (int axis : axes) momentShape[axis] = shape[axis];
        }
        int moments = (int) Arrays.stream(momentShape).reduce(1, (p, q) -> p * q);
        double[] meanValues = new double[moments];
        double[] varianceValues = new double[moments];
        double[] gammaValues = new double[moments];
        double[] betaValues = new double[moments];
        for (int c = 0; c < moments; c++) {
            meanValues[c] = 0.25 * (c % 7) - 0.5;
            varianceValues[c] = 0.5 + 0.375 * (c % 5);
            gammaValues[c] = 1.5 - 0.25 * (c % 6);
            betaValues[c] = 0.125 * (c % 9) - 0.75;
        }
        long length = Arrays.stream(shape).reduce(1, (p, q) -> p * q);
        double[] xValues = new double[(int) length];
        for (int i = 0; i < xValues.length; i++) xValues[i] = ((i * 37) % 101) / 17.0 - 2.9;
        INDArray x = Nd4j.createFromArray(xValues).reshape(shape).castTo(DataType.FLOAT);
        INDArray mean = Nd4j.createFromArray(meanValues).reshape(momentShape).castTo(DataType.FLOAT);
        INDArray variance = Nd4j.createFromArray(varianceValues).reshape(momentShape).castTo(DataType.FLOAT);
        INDArray gamma =
                applyScale ? Nd4j.createFromArray(gammaValues).reshape(momentShape).castTo(DataType.FLOAT) : null;
        INDArray beta =
                applyOffset ? Nd4j.createFromArray(betaValues).reshape(momentShape).castTo(DataType.FLOAT) : null;
        String what = "batchnorm x=" + Arrays.toString(shape) + " axes=" + Arrays.toString(axes) + " gamma="
                + applyScale + " beta=" + applyOffset;

        INDArray expected = batchnormRun(false, x, mean, variance, gamma, beta, epsilon, axes);
        INDArray[] actual = new INDArray[1];
        assertTrue(helperRan("batchnorm",
                        () -> actual[0] = batchnormRun(true, x, mean, variance, gamma, beta, epsilon, axes)),
                what + ": the derived cuDNN NORM/1 batchnorm helper did not run");
        assertBitExact(what, expected, actual[0]);

        double[] xs = x.castTo(DataType.DOUBLE).data().asDouble();
        double[] ms = mean.castTo(DataType.DOUBLE).data().asDouble();
        double[] vs = variance.castTo(DataType.DOUBLE).data().asDouble();
        double[] gs = applyScale ? gamma.castTo(DataType.DOUBLE).data().asDouble() : null;
        double[] bs = applyOffset ? beta.castTo(DataType.DOUBLE).data().asDouble() : null;
        double[] a = actual[0].castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < xs.length; i++) {
            // The moment element of x[i]: its coordinates on the feature axes, in C order over those axes.
            long rest = i;
            long[] coords = new long[shape.length];
            for (int d = shape.length - 1; d >= 0; d--) {
                coords[d] = rest % shape[d];
                rest /= shape[d];
            }
            int m = 0;
            for (int axis : axes) m = (int) (m * shape[axis] + coords[axis]);
            double g = applyScale ? gs[m] : 1.0;
            double b = applyOffset ? bs[m] : 0.0;
            double inv = 1.0 / Math.sqrt(vs[m] + epsilon);
            double reference = (xs[i] - ms[m]) * inv * g + b;
            // Each FLOAT32 step rounds once; cuDNN's rsqrt adds a few ulp of its own.
            double bound = 16.0 * floatEpsilon * ((Math.abs(xs[i]) + Math.abs(ms[m])) * inv * Math.abs(g) + Math.abs(b));
            assertTrue(Math.abs(a[i] - reference) <= bound,
                    what + " @ " + i + ": helper=" + a[i] + " reference=" + reference + " exceeds bound " + bound);
        }
    }

    // ───────── softmax / log_softmax forward: cuDNN rows ─────────
    //
    // cudnnNormRows (cudnnOps.cu) lists cudnn_softmax / cudnn_log_softmax (cudnnSoftmaxForward ACCURATE / LOG), so both
    // run on cuDNN whatever the operand holds. A row with a non-finite logit is where a vendor softmax differs from the
    // central softmax policy (kRowSoftmaxBoundedPolicy): that row is a reported vendor difference, never a decline,
    // and every finite row is held to native through the declared delegation bound.

    private static INDArray softmaxExceptionalInput(DataType type, long[] shape, long exceptionalRow,
                                                     double exceptionalValue) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = ((i * 37) % 101) / 17.0 - 2.9;
        INDArray x = Nd4j.createFromArray(values).reshape(shape).castTo(type);
        x.putScalar(new long[]{exceptionalRow, 0}, exceptionalValue);
        return x;
    }

    private static INDArray softmaxForward(String op, boolean helpers, INDArray x, int dim) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x)
                .addIntegerArguments(dim).build())[0].dup());
    }

    static Stream<Arguments> cudnnSoftmaxExceptionalRowCases() {
        return Stream.of(
                Arguments.of("softmax", DataType.FLOAT, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.FLOAT, Double.NaN),
                Arguments.of("log_softmax", DataType.FLOAT, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.HALF, Double.POSITIVE_INFINITY),
                Arguments.of("softmax", DataType.BFLOAT16, Double.POSITIVE_INFINITY));
    }

    @ParameterizedTest(name = "{0} {1} runs on cuDNN with an exceptional value ({2}) in one row")
    @MethodSource("cudnnSoftmaxExceptionalRowCases")
    void cudnnSoftmaxForwardRunsOnTheVendorRow(String op, DataType type, double exceptionalValue) {
        assumeTrue(cudaBackendWithCudnn(), "needs the CUDA backend with HAVE_CUDNN");
        String what = op + " " + type + " exceptional=" + exceptionalValue;
        long[] shape = {4, 5};
        int dim = 1;
        INDArray x = softmaxExceptionalInput(type, shape, 2, exceptionalValue);

        INDArray nativeOut = softmaxForward(op, false, x, dim);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = softmaxForward(op, true, x, dim));
        assertTrue(ran, what + ": no CUDA-engine helper ran " + op + ", which cuDNN lists a forward row for");

        // Rows 0, 1 and 3 are finite: held to native. Row 2 holds the exceptional logit: a reported vendor difference.
        KernelCatalogComparison.assertDelegationMatchesNative(CUDNN_DELEGATION_DEVICE, op, what + " finite rows",
                nativeOut.getRows(0, 1, 3), helperOut[0].getRows(0, 1, 3));
        System.out.println(what + " exceptional row: native=" + nativeOut.getRow(2) + " cuDNN=" + helperOut[0].getRow(2));
        assertEquals("DERIVED", delegationCensus().get("cudnn_delegation_eager " + op),
                what + ": the census does not list the cuDNN " + op + " row");
    }
}
