/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.RmsNormLinear;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedGemmSwiglu;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/** Production proof: audited emitted/executed MLIR, never a native SUPPLEMENT. */
@Tag("cpu")
class CpuMlirMatmulContractTest {
    static Stream<Arguments> contracts() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16).flatMap(t ->
            Stream.of(
                Arguments.of(t, new long[]{3,17}, new long[]{17,5}, false, false, false),
                Arguments.of(t, new long[]{17,3}, new long[]{17,5}, true, false, false),
                Arguments.of(t, new long[]{3,17}, new long[]{5,17}, false, true, false),
                Arguments.of(t, new long[]{3,17}, new long[]{17,5}, false, false, true),
                Arguments.of(t, new long[]{2,3,17}, new long[]{17,5}, false, false, false),
                Arguments.of(t, new long[]{3,17}, new long[]{2,17,5}, false, false, false),
                Arguments.of(t, new long[]{2,3,17}, new long[]{2,17,5}, false, false, false),
                Arguments.of(t, new long[]{17}, new long[]{17,5}, false, false, false),
                Arguments.of(t, new long[]{3,17}, new long[]{17}, false, false, false),
                Arguments.of(t, new long[]{17}, new long[]{17}, false, false, false)));
    }

    static INDArray data(DataType type, long[] shape) {
        long length = 1;
        for (long n : shape) length *= n;
        return Nd4j.linspace(-0.25, 0.75, length, type).reshape('c', shape);
    }

    static SameDiff gemm(DataType type, long[] a, long[] b, boolean ta, boolean tb, boolean tz,
                         boolean serial, double alpha, double beta) {
        SameDiff sd = SameDiff.create();
        SDVariable x = sd.placeHolder("x", type, a), y = sd.placeHolder("y", type, b);
        Mmul op;
        if (serial) {
            op = new Mmul(sd, x, y, MMulTranspose.builder().transposeA(ta).transposeB(tb)
                    .transposeResult(tz).build(), Mmul.Arithmetic.SERIAL_FMA);
        } else if (tz) {
            op = new Mmul(sd, x, y, MMulTranspose.builder().transposeA(ta).transposeB(tb)
                    .transposeResult(true).build());
        } else {
            op = new Mmul(sd, x, y, alpha, beta, ta, tb);
        }
        op.outputVariable().rename("out");
        return sd;
    }

    static INDArray eager(Supplier<SameDiff> factory, Map<String,INDArray> feeds) {
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = factory.get()) { return sd.output(feeds, "out").get("out").dup(); }
        finally { InferenceSession.setDynamicShapePlanEnabled(dsp); }
    }

    static void parity(Supplier<SameDiff> factory, Map<String,INDArray> feeds, boolean fixedInputs) {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR qualification uses nd4j-native");
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        boolean blas = Nd4j.getEnvironment().isEnableBlas();
        Nd4j.getEnvironment().allowHelpers(false);
        Nd4j.getEnvironment().setEnableBlas(false);
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = factory.get()) {
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.output(feeds, "out");
            DspHandle handle = sd.dsp();
            DspPlanCompilation.requireCompiled(handle, "CPU contraction warmup");
            DspPlanCompilation.requireSegmentBackend(handle, "MLIR CPU JIT");
            assertTrue(handle.numSegments() > 0);
            for (int s = 0; s < handle.numSegments(); ++s) {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                handle.invalidateSegmentCache(s);
            }
            for (int replay = 0; replay < 3; ++replay) {
                INDArray expected = eager(factory, feeds);
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "out").get("out").dup(), 5, "CPU contraction replay " + replay);
                KernelCatalogComparison.assertBitExact("CPU contraction replay " + replay, expected, actual);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"));
                    String audit = handle.segmentCompilationAudit(s);
                    assertTrue(audit.contains("\"wasCompiled\":true"), audit);
                    assertFalse(audit.contains("\"wasCompiled\":false"), audit);
                }
                // Value changes must not reuse a captured native pointer or stale packed panel.
                if (!fixedInputs) feeds.get("x").addi(0.03125);
            }
        } finally {
            Nd4j.getEnvironment().setEnableBlas(blas);
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    @ParameterizedTest @MethodSource("contracts")
    void productionGeometry(DataType t, long[] a, long[] b, boolean ta, boolean tb, boolean tz) {
        Map<String,INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x", data(t, a).dup('f'));
        feeds.put("y", data(t, b));
        parity(() -> gemm(t,a,b,ta,tb,tz,false,1,0), feeds, false);
    }

    static Stream<Arguments> tileBoundaries() {
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16).flatMap(type ->
                Stream.of(1L, 2L, 3L, 31L, 32L, 33L, 63L, 64L, 65L)
                        .map(k -> Arguments.of(type, k)));
    }

    @ParameterizedTest
    @MethodSource("tileBoundaries")
    void sharedContractTileTails(DataType type, long k) {
        // Independent input strides: a stepped left view and an F-order right
        // operand. Padding must mask values, not read beyond either operand.
        INDArray parent = data(type, new long[]{3, 2 * k});
        INDArray left = parent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * k));
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x", left);
        feeds.put("y", data(type, new long[]{k, 5}).dup('f'));
        parity(() -> gemm(type, new long[]{3, k}, new long[]{k, 5},
                false, false, false, false, 0.75, 0), feeds, false);
    }

    // Both native gradient products must use the central operand routing,
    // including transZ (which reverses the role order of a synthetic GEMM).
    static Stream<Arguments> backwardContracts() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)
                .flatMap(type -> Stream.of(0, 1, 2, 3, 4, 5, 6, 7).flatMap(flags ->
                        Stream.of(0, 1).flatMap(part -> Stream.of(-0.5, 0.75).map(alpha ->
                                Arguments.of(type, (flags & 1) != 0, (flags & 2) != 0,
                                        (flags & 4) != 0, part, alpha)))));
    }

    @ParameterizedTest @MethodSource("backwardContracts")
    void sharedBackwardContractions(DataType type, boolean ta, boolean tb, boolean tz, int part, double alpha) {
        long[] a = ta ? new long[]{7, 3} : new long[]{3, 7};
        long[] b = tb ? new long[]{5, 7} : new long[]{7, 5};
        long[] g = tz ? new long[]{5, 3} : new long[]{3, 5};
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x", data(type, a).dup('f'));
        feeds.put("y", data(type, b));
        feeds.put("g", data(type, g).dup('f'));
        parity(() -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", type, a);
            SDVariable y = sd.placeHolder("y", type, b);
            SDVariable eps = sd.placeHolder("g", type, g);
            new MmulBp(sd, x, y, eps, MMulTranspose.builder().transposeA(ta).transposeB(tb)
                    .transposeResult(tz).build(), alpha).outputVariables()[part].rename("out");
            return sd;
        }, feeds, false);
    }

    @Test void steppedViewsAndTypedBeta() {
        INDArray backing = data(DataType.FLOAT, new long[]{3,34});
        INDArray x = backing.get(NDArrayIndex.all(), NDArrayIndex.interval(0,2,34));
        Map<String,INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x", x); feeds.put("y", data(DataType.FLOAT, new long[]{17,5}).dup('f'));
        parity(() -> gemm(DataType.FLOAT,x.shape(),new long[]{17,5},false,false,false,false,0.75,3), feeds, false);
    }

    @Test void serialFmaIsNotMultiplyThenAdd() {
        INDArray x = Nd4j.createFromArray(new float[]{1.0f, 1.0000001192092896f}).reshape(1,2);
        INDArray y = Nd4j.createFromArray(new float[]{-1.0f, 0.9999999403953552f}).reshape(2,1);
        Map<String,INDArray> feeds = new LinkedHashMap<>(); feeds.put("x",x); feeds.put("y",y);
        parity(() -> gemm(DataType.FLOAT,x.shape(),y.shape(),false,false,false,true,1,0), feeds, true);
    }

    @Test void independentlyNarrowOperandsAccumulateInFloat() {
        Map<String,INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x",data(DataType.HALF,new long[]{3,17}));
        feeds.put("y",data(DataType.BFLOAT16,new long[]{17,5}).dup('f'));
        parity(() -> {
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x",DataType.HALF,3,17);
            SDVariable y = sd.placeHolder("y",DataType.BFLOAT16,17,5);
            new Mmul(sd,x,y,MMulTranspose.allFalse(),Mmul.Arithmetic.SERIAL_FMA,DataType.FLOAT)
                    .outputVariable().rename("out");
            return sd;
        },feeds,true);
    }

    @Test void betaOverflowAndSignedZero() {
        for (double beta : new double[]{0,1,Double.MAX_VALUE}) {
            Map<String,INDArray> feeds = new LinkedHashMap<>();
            feeds.put("x",Nd4j.createFromArray(new float[]{-0.0f}).reshape(1,1));
            feeds.put("y",Nd4j.ones(DataType.FLOAT,1,1));
            parity(() -> gemm(DataType.FLOAT,new long[]{1,1},new long[]{1,1},false,false,false,false,1,beta),feeds,true);
        }
    }

    @Test void sharedCompositePrograms() {
        for (String kind : new String[]{"rms","swiglu"}) {
            for (DataType type : new DataType[]{DataType.FLOAT,DataType.DOUBLE,DataType.HALF,DataType.BFLOAT16}) {
                Map<String,INDArray> feeds = new LinkedHashMap<>();
                feeds.put("x",data(type,new long[]{3,33}));
                feeds.put("w",data(type,new long[]{33,5}).dup('f'));
                feeds.put("p",data(type,kind.equals("rms") ? new long[]{33} : new long[]{33,5}));
                parity(() -> {
                    SameDiff sd = SameDiff.create();
                    SDVariable x = sd.placeHolder("x",type,3,33), w = sd.placeHolder("w",type,33,5);
                    SDVariable p = sd.placeHolder("p",type,feeds.get("p").shape());
                    (kind.equals("rms") ? new RmsNormLinear(sd,x,p,w,1e-6).outputVariable()
                            : new FusedGemmSwiglu(sd,x,w,p).outputVariable()).rename("out");
                    return sd;
                },feeds,false);
            }
        }
    }

    @Test void boundedWeightPanelHasTail() {
        Map<String,INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x",data(DataType.FLOAT,new long[]{2,1024}));
        feeds.put("y",data(DataType.FLOAT,new long[]{1024,4097}));
        parity(() -> gemm(DataType.FLOAT,new long[]{2,1024},new long[]{1024,4097},false,false,false,false,1,0),feeds,false);
    }

    /**
     * Pins the CONTRACT accumulator-dtype fix (MLIR CPU lowering audit finding #5): the CPU-MLIR
     * KernelSpec capability table (CpuKernelExprMetadata.h's {@code SD_CPU_TENSOR_CAPABILITIES})
     * previously declared HALF as a legal CONTRACT accumulator dtype, contradicting both
     * {@code bindTypes}' own rejection of HALF accumulators and native's actual accumulation rule
     * ({@code MatmulContract::accumulatorType} / {@code gemmAccumulator}, and
     * {@code AggregateType<T>::type} in {@code op_types.h}, both of which widen HALF/BFLOAT16
     * operands to FLOAT32 for accumulation -- unlike {@link #independentlyNarrowOperandsAccumulateInFloat},
     * which pins an EXPLICIT {@code DataType.FLOAT} compute-type override, this pins the IMPLICIT
     * default a plain same-dtype HALF x HALF -&gt; HALF contraction resolves to.
     *
     * <p>A long contraction (k=4096) summing many equal small terms is precision-sensitive enough
     * that a FLOAT32 accumulator and a true HALF-precision running sum produce measurably
     * different results: each 0.001-magnitude term is smaller than HALF's own ULP once the
     * running sum passes ~2.0, so a HALF accumulator would lose the great majority of those
     * increments and land far below the true sum, while a FLOAT32 accumulator (both lanes'
     * documented rule) carries them losslessly: the HALF result is native eager's own bits
     * (ADR-0184, decision 5), which a HALF accumulator could not reproduce.
     */
    @Test void halfContractAccumulatesInFloat32NotHalf() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "CPU-MLIR qualification uses nd4j-native");
        final int k = 4096;
        DataType type = DataType.HALF;
        Map<String, INDArray> feeds = new LinkedHashMap<>();
        feeds.put("x", Nd4j.ones(type, 1, k));
        feeds.put("y", Nd4j.valueArrayOf(new long[]{k, 1}, 0.001, type));

        boolean helpers = Nd4j.getEnvironment().helpersAllowed();
        boolean blas = Nd4j.getEnvironment().isEnableBlas();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        Nd4j.getEnvironment().allowHelpers(false);
        Nd4j.getEnvironment().setEnableBlas(false);
        try {
            Supplier<SameDiff> factory =
                    () -> gemm(type, new long[]{1, k}, new long[]{k, 1}, false, false, false, false, 1, 0);
            INDArray expected = eager(factory, feeds);

            InferenceSession.setDynamicShapePlanEnabled(true);
            try (SameDiff sd = factory.get()) {
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(feeds, "out");
                DspHandle handle = sd.dsp();
                DspPlanCompilation.requireCompiled(handle, "HALF accumulator warmup");
                DspPlanCompilation.requireSegmentBackend(handle, "MLIR CPU JIT");
                for (int s = 0; s < handle.numSegments(); ++s) {
                    BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "MLIR CPU JIT");
                    handle.invalidateSegmentCache(s);
                }
                INDArray actual = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feeds, "out").get("out").dup(), 5, "HALF accumulator replay");

                KernelCatalogComparison.assertBitExact("CPU-MLIR CONTRACT lane HALF x HALF -> HALF (k=" + k
                        + ") against native eager's own HALF matmul; this regresses if either lane's accumulator "
                        + "narrows to HALF instead of FLOAT32 (MatmulContract::accumulatorType / "
                        + "AggregateType<T>::type).", expected, actual);
                for (int s = 0; s < handle.numSegments(); ++s) {
                    assertTrue(handle.segmentCompiledBackend(s).contains("MLIR CPU JIT"));
                }
            }
        } finally {
            Nd4j.getEnvironment().setEnableBlas(blas);
            Nd4j.getEnvironment().allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }
}
