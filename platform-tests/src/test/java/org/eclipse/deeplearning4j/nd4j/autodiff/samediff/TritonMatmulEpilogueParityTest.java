/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.junit.jupiter.api.Named;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.reduce.TensorMmul;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Triton lowers matmul through a per-element K-loop that projects each output coordinate through every operand's
 * own strides (transposes, transZ, batch axes, F-order operands) and scales by alpha. Section fusion absorbs the
 * elementwise ops that follow a matmul or a normalization into the producer's section, where they run in the
 * producer output's row-major lanes and must broadcast their other operands into those lanes. A consumer whose
 * section type is not compiled stays a native ordered range in the same segment and must read the Triton
 * matmul's output, not a stale or relocated buffer, at every phase.
 *
 * <p>Native execution is the reference. Every compiled output must keep native's raw bits through warmup,
 * freeze and replay, and every segment must really compile with Triton. Small integer matmul operands keep each
 * product and partial sum exact, so native results are also checked against a plain-Java reference.</p>
 */
@Tag("dsp")
class TritonMatmulEpilogueParityTest {
    private static final int TRITON_STEPS = 20;
    private static final int M = 3;
    private static final int K = 5;
    private static final int N = 4;
    private static final int BATCH = 2;

    /**
     * The Triton backend this artifact compiles with: Triton is multi-target, "Triton GPU" on CUDA
     * (TritonGraphBackend.h) and "Triton CPU" on the CPU artifact (TritonCpuGraphBackend.h). Gated by
     * isTritonAvailable() alone, never by the artifact.
     */
    private static String tritonBackend() {
        return Nd4j.backends().isCudaAvailable() ? "Triton GPU" : "Triton CPU";
    }

    enum Epilogue {
        /** relu(mm + bias[last axis]): exact, checked against the Java reference too. */
        BIAS_RELU,
        /** sigmoid(mm * 0.5) with a rank-0 constant scale. */
        SCALE_SIGMOID,
        /**
         * sum(mm) over the last axis: exact, checked against the Java reference too. REDUCTION is not in the
         * include list, so the sum is a native ordered range reading the Triton matmul's output.
         */
        ROW_SUM,
        /**
         * reverse(mm) along the last axis: exact, checked against the Java reference too. reverse has no Triton
         * section emitter, so it is a SHAPE_MANIPULATION native ordered range reading the Triton matmul's output.
         */
        REVERSE
    }

    /** Which operands carry a leading batch axis of {@link #BATCH}. */
    enum Batch {
        NONE(false, false), A_ONLY(true, false), BOTH(true, true), B_ONLY(false, true);

        final boolean a;
        final boolean b;

        Batch(boolean a, boolean b) {
            this.a = a;
            this.b = b;
        }
    }

    static Stream<Arguments> matmulCases() {
        List<MatmulCase> cases = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16,
                DataType.DOUBLE}) {  // ADR-0141 ref#567: HALF/BFLOAT16 added alongside FLOAT/DOUBLE
            for (int t = 0; t < 4; t++) {
                for (Epilogue epilogue : Epilogue.values()) {
                    cases.add(new MatmulCase(type, (t & 1) != 0, (t & 2) != 0, false, 1.0, 'c', 'c',
                            Batch.NONE, epilogue));
                }
            }
        }
        for (Epilogue epilogue : Epilogue.values()) {
            cases.add(new MatmulCase(DataType.FLOAT, false, false, true, 1.0, 'c', 'c', Batch.NONE, epilogue));
            cases.add(new MatmulCase(DataType.FLOAT, true, false, true, 1.0, 'c', 'c', Batch.NONE, epilogue));
        }
        // INT32 matmul through the central CONTRACT template (KernelTemplates.h admitContract
        // :3331 / emitContract :3374, planned by describeMatmul, RowDispatchSelect.cpp:515):
        // every epilogue well-defined over integers. SCALE_SIGMOID is float-valued by
        // construction (mm * 0.5 truncates to mm * 0 for an INT32 scale constant) and is
        // not a meaningful integer-matmul check, so it is left to the float/double dtypes
        // above.
        for (Epilogue epilogue : new Epilogue[]{Epilogue.BIAS_RELU, Epilogue.ROW_SUM, Epilogue.REVERSE}) {
            cases.add(new MatmulCase(DataType.INT32, false, false, false, 1.0, 'c', 'c', Batch.NONE, epilogue));
        }
        cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 2.0, 'c', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, true, true, false, -1.5, 'c', 'c', Batch.NONE, Epilogue.SCALE_SIGMOID));
        cases.add(new MatmulCase(DataType.DOUBLE, true, false, false, 2.0, 'c', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 1.0, 'f', 'c', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.FLOAT, true, false, false, 1.0, 'f', 'f', Batch.NONE, Epilogue.BIAS_RELU));
        cases.add(new MatmulCase(DataType.DOUBLE, false, true, false, 1.0, 'c', 'f', Batch.NONE, Epilogue.SCALE_SIGMOID));
        for (Batch batch : new Batch[]{Batch.A_ONLY, Batch.BOTH, Batch.B_ONLY}) {
            cases.add(new MatmulCase(DataType.FLOAT, false, false, false, 1.0, 'c', 'c', batch, Epilogue.BIAS_RELU));
        }
        cases.add(new MatmulCase(DataType.FLOAT, true, true, false, 1.0, 'c', 'c', Batch.BOTH, Epilogue.SCALE_SIGMOID));
        return cases.stream().map(c -> Arguments.of(Named.of(c.toString(), c)));
    }

    static Stream<Arguments> serialVectorCases() {
        return Stream.of(DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE)
                .flatMap(type -> Stream.of(0, 1, 2).map(side -> Arguments.of(type, side)));
    }

    @ParameterizedTest(name = "serial_vector_{0}_side_{1}")
    @MethodSource("serialVectorCases")
    void serialVectorLayoutsReallyCompile(DataType type, int side) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        // Offset/stepped views exercise the vector's own K stride, not a
        // dense rank-2 reshape accidentally standing in for its layout.
        try (INDArray vectorParent = array(type, integers(2 * K + 2, 3), new long[]{2 * K + 2}, 'c');
             INDArray leftParent = array(type, integers(M * 2 * K, 4), new long[]{M, 2 * K}, 'c');
             INDArray rightParent = array(type, integers(K * 2 * N, 5), new long[]{K, 2 * N}, 'c')) {
            INDArray vector = vectorParent.get(NDArrayIndex.interval(1, 2, 2 * K + 1));
            INDArray left = leftParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * K));
            INDArray right = rightParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * N));
            INDArray a = side == 0 || side == 2 ? vector : left;
            INDArray b = side == 1 || side == 2 ? vector : right;
            try (INDArray expected = Nd4j.exec(new Mmul(a, b, null, 1.0, 0.0,
                    MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = new Mmul(graph, av, bv, MMulTranspose.allFalse(),
                        Mmul.Arithmetic.SERIAL_FMA).outputVariable().rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, type + " vector side=" + side + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "matmul", "serial vector " + side);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),"serial vector " + side);
                DspPlanAssertions.assertOpLoweredOn(graph, "matmul", tritonBackend(),"serial vector " + side);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    @ParameterizedTest(name = "standard_vector_{0}_side_{1}")
    @MethodSource("serialVectorCases")
    // ADR-0141 ref#567: LEGACY-arithmetic twin of serialVectorLayoutsReallyCompile
    void standardVectorLayoutsReallyCompile(DataType type, int side) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        // Same fixtures as serialVectorLayoutsReallyCompile, forcing Mmul.Arithmetic.LEGACY
        // instead of SERIAL_FMA: HALF/BFLOAT16/FLOAT resolve through resolveTiledGemm's
        // tt.dot (EMIT) template; DOUBLE is declined by tt.dot's dtype gate regardless of
        // arithmetic mode and resolves through resolveSerialGemm's EXPAND template instead --
        // one method proving both templates agree with native on the same shapes/views.
        try (INDArray vectorParent = array(type, integers(2 * K + 2, 3), new long[]{2 * K + 2}, 'c');
             INDArray leftParent = array(type, integers(M * 2 * K, 4), new long[]{M, 2 * K}, 'c');
             INDArray rightParent = array(type, integers(K * 2 * N, 5), new long[]{K, 2 * N}, 'c')) {
            INDArray vector = vectorParent.get(NDArrayIndex.interval(1, 2, 2 * K + 1));
            INDArray left = leftParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * K));
            INDArray right = rightParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, 2, 2 * N));
            INDArray a = side == 0 || side == 2 ? vector : left;
            INDArray b = side == 1 || side == 2 ? vector : right;
            try (INDArray expected = Nd4j.exec(new Mmul(a, b, null, 1.0, 0.0,
                    MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = new Mmul(graph, av, bv, MMulTranspose.allFalse(),
                        Mmul.Arithmetic.LEGACY).outputVariable().rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, type + " standard vector side=" + side + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "matmul", "standard vector " + side);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),"standard vector " + side);
                DspPlanAssertions.assertOpLoweredOn(graph, "matmul", tritonBackend(),"standard vector " + side);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    static Stream<Arguments> multiDimBatchCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            out.add(Arguments.of(type, Mmul.Arithmetic.LEGACY));
            out.add(Arguments.of(type, Mmul.Arithmetic.SERIAL_FMA));
        }
        // SERIAL_FMA's matmulSerialStorageSupported gate (matmul.cpp:66) does not cover
        // INT32 -- the same restriction matmulCases() already documents for its own INT32
        // rows -- so INT32 only exercises LEGACY here.
        out.add(Arguments.of(DataType.INT32, Mmul.Arithmetic.LEGACY));
        return out.stream();
    }

    @ParameterizedTest(name = "multi_dim_batch_{0}_{1}")
    @MethodSource("multiDimBatchCases")
    // A dense, multi-axis batch -- here [BATCH1, BATCH2] -- is described once by the central
    // matmul layout (kernelspec::describeMatmulLayout, MatmulContract.cpp:916, from
    // describeMatmul, RowDispatchSelect.cpp:529) rather than declined for
    // batchShape.size() > 1; SERIAL_FMA EXPANDs the K loop serially
    // (RowDispatchSelect.cpp:518-523), LEGACY keeps the CONTRACT.
    void multiDimBatchLayoutsReallyCompile(DataType type, Mmul.Arithmetic arithmetic) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        final int BATCH1 = 2;
        final int BATCH2 = 3;
        try (INDArray a = array(type, integers(BATCH1 * BATCH2 * M * K, 2), new long[]{BATCH1, BATCH2, M, K}, 'c');
             INDArray b = array(type, integers(BATCH1 * BATCH2 * K * N, 6), new long[]{BATCH1, BATCH2, K, N}, 'c')) {
            try (INDArray expected = Nd4j.exec(new Mmul(a, b, null, 1.0, 0.0,
                    MMulTranspose.allFalse(), arithmetic))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = new Mmul(graph, av, bv, MMulTranspose.allFalse(), arithmetic)
                        .outputVariable().rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, type + " multi-dim batch " + arithmetic + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "matmul", "multi-dim batch " + arithmetic);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),"multi-dim batch " + arithmetic);
                DspPlanAssertions.assertOpLoweredOn(graph, "matmul", tritonBackend(),"multi-dim batch " + arithmetic);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    static Stream<Arguments> singleAxisBatchCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE}) {
            for (Batch batch : new Batch[]{Batch.A_ONLY, Batch.B_ONLY, Batch.BOTH}) {
                for (Mmul.Arithmetic arithmetic : Mmul.Arithmetic.values()) {
                    out.add(Arguments.of(type, batch, arithmetic));
                }
            }
        }
        // Same SERIAL_FMA/INT32 restriction as multiDimBatchCases() above.
        for (Batch batch : new Batch[]{Batch.A_ONLY, Batch.B_ONLY, Batch.BOTH}) {
            out.add(Arguments.of(DataType.INT32, batch, Mmul.Arithmetic.LEGACY));
        }
        return out.stream();
    }

    /**
     * Batch.A_ONLY/B_ONLY are the ONNX-style rank-mismatch broadcast matmul.cpp itself
     * validates and builds (matmul.cpp:118-133, ShapeUtils::evalShapeForMatmul's
     * lowerRank==2 branch, ShapeUtils.cpp:1199-1293): one operand stays a bare 2D matrix
     * while the other alone carries the batch axis -- B_ONLY is "batched-varying-right",
     * A_ONLY its "batched-varying-left" mirror. (Native matmul has no equal-rank partial
     * batch-axis broadcast at all: ShapeUtils.cpp:1303-1310 requires every batch dim to
     * match exactly once ranks agree, so that shape is not a reachable case through this
     * op and is not exercised here.) Batch.BOTH repeats multiDimBatchLayoutsReallyCompile's
     * equal-rank case at a single batch axis. All three batch shapes sweep every dtype
     * matmulCases() proves for the unbatched op plus the SERIAL_FMA/LEGACY arithmetic
     * toggle multiDimBatchLayoutsReallyCompile proves for the two-axis batch -- the same
     * central matmul layout (MatmulContract.cpp:916) handles every one of these shapes.
     */
    @ParameterizedTest(name = "single_axis_batch_{0}_{1}_{2}")
    @MethodSource("singleAxisBatchCases")
    void singleAxisBatchLayoutsReallyCompile(DataType type, Batch batch, Mmul.Arithmetic arithmetic) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        long[] aShape = batch.a ? new long[]{BATCH, M, K} : new long[]{M, K};
        long[] bShape = batch.b ? new long[]{BATCH, K, N} : new long[]{K, N};
        String ctx = "single-axis batch " + type + " " + batch + " " + arithmetic;
        try (INDArray a = array(type, integers((int) shapeLength(aShape), 61), aShape, 'c');
             INDArray b = array(type, integers((int) shapeLength(bShape), 67), bShape, 'c')) {
            try (INDArray expected = Nd4j.exec(new Mmul(a, b, null, 1.0, 0.0,
                    MMulTranspose.allFalse(), arithmetic))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, aShape);
                SDVariable bv = graph.placeHolder("b", type, bShape);
                SDVariable out = new Mmul(graph, av, bv, MMulTranspose.allFalse(), arithmetic)
                        .outputVariable().rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, ctx + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "matmul", ctx);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),ctx);
                DspPlanAssertions.assertOpLoweredOn(graph, "matmul", tritonBackend(),ctx);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    static Stream<Arguments> multiDimBatchOrderAndViewCases() {
        return Stream.of(
                Arguments.of(DataType.FLOAT, 'f', 'c', false),
                Arguments.of(DataType.FLOAT, 'c', 'f', false),
                Arguments.of(DataType.DOUBLE, 'f', 'f', false),
                Arguments.of(DataType.FLOAT, 'c', 'c', true));
    }

    /**
     * Same [BATCH1, BATCH2] two-axis batch multiDimBatchLayoutsReallyCompile proves, but
     * sweeping F-order operands and a genuine strided view (a slice out of a larger parent
     * along BATCH2, so the batch axis's own stride is not the default row-major one): the
     * per-axis batch-coordinate decomposition (matmulWholePresentation's indexed ExprGraph
     * fallback, RowDispatch.cpp:1096-1126) reads every operand through its own strides, not
     * through an assumed-contiguous batch layout.
     */
    @ParameterizedTest(name = "multi_dim_batch_order_view_{0}_aOrder={1}_bOrder={2}_view={3}")
    @MethodSource("multiDimBatchOrderAndViewCases")
    void multiDimBatchOrderAndViewCompiles(DataType type, char aOrder, char bOrder, boolean view) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        final int BATCH1 = 2;
        final int BATCH2 = 3;
        String ctx = "multi-dim batch order/view " + type + " aOrder=" + aOrder + " bOrder=" + bOrder
                + " view=" + view;
        INDArray aParent = null;
        INDArray bParent = null;
        INDArray a;
        INDArray b;
        if (view) {
            aParent = array(type, integers(BATCH1 * (BATCH2 + 1) * M * K, 71),
                    new long[]{BATCH1, BATCH2 + 1, M, K}, 'c');
            bParent = array(type, integers(BATCH1 * (BATCH2 + 1) * K * N, 73),
                    new long[]{BATCH1, BATCH2 + 1, K, N}, 'c');
            a = aParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, BATCH2), NDArrayIndex.all(),
                    NDArrayIndex.all());
            b = bParent.get(NDArrayIndex.all(), NDArrayIndex.interval(0, BATCH2), NDArrayIndex.all(),
                    NDArrayIndex.all());
        } else {
            a = array(type, integers(BATCH1 * BATCH2 * M * K, 71), new long[]{BATCH1, BATCH2, M, K}, aOrder);
            b = array(type, integers(BATCH1 * BATCH2 * K * N, 73), new long[]{BATCH1, BATCH2, K, N}, bOrder);
        }
        try {
            try (INDArray expected = Nd4j.exec(new Mmul(a, b, null, 1.0, 0.0,
                    MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = new Mmul(graph, av, bv, MMulTranspose.allFalse(), Mmul.Arithmetic.LEGACY)
                        .outputVariable().rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, ctx + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "matmul", ctx);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),ctx);
                DspPlanAssertions.assertOpLoweredOn(graph, "matmul", tritonBackend(),ctx);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
            a.close();
            b.close();
            if (aParent != null) aParent.close();
            if (bParent != null) bParent.close();
        }
    }

    static Stream<DataType> xwPlusBDtypes() {
        // xw_plus_b.cpp's DECLARE_TYPES allows ANY input type but always promotes the
        // output to a floating type (pickFloatingType), so INT32 is a valid input here
        // even though assertRawBitsEqual then compares a promoted floating output, not
        // an INT32 one -- native and Triton still must agree on that promoted result.
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.INT32);
    }

    @ParameterizedTest(name = "xw_plus_b_{0}")
    @MethodSource("xwPlusBDtypes")
    // Dtype parity for xw_plus_b (matmul's bias-carrying expansion, resolveTiledGemm's/
    // resolveSerialGemm's EVALUATES_EPILOGUE param role) across the tt.dot (EMIT, FLOAT/
    // HALF) and serial (EXPAND, DOUBLE) templates.
    void xwPlusBKeepsNativeRawBits(DataType type) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", array(type, integers(M * K, 2), new long[]{M, K}, 'c'));
        placeholders.put("w", array(type, integers(K * N, 5), new long[]{K, N}, 'c'));
        placeholders.put("bias", array(type, integers(N, 3), new long[]{N}, 'c'));
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = SameDiff.create()) {
                SDVariable x = nativeGraph.placeHolder("x", type, M, K);
                SDVariable w = nativeGraph.placeHolder("w", type, K, N);
                SDVariable bias = nativeGraph.placeHolder("bias", type, N);
                SDVariable out = new XwPlusB(nativeGraph, x, w, bias).outputVariable().rename("out");
                nativeGraph.setOutputs(out.name());
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = SameDiff.create()) {
                SDVariable x = tritonGraph.placeHolder("x", type, M, K);
                SDVariable w = tritonGraph.placeHolder("w", type, K, N);
                SDVariable bias = tritonGraph.placeHolder("bias", type, N);
                SDVariable out = new XwPlusB(tritonGraph, x, w, bias).outputVariable().rename("out");
                tritonGraph.setOutputs(out.name());
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, "xw_plus_b " + type + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "xw_plus_b", "xw_plus_b " + type);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),"xw_plus_b " + type);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    static Stream<DataType> tensorMmulDtypes() {
        // tensormmul.cpp's DECLARE_TYPES allows only FLOAT32/DOUBLE/HALF on every slot --
        // BFLOAT16 and INT32 are rejected by the op itself, so this is already the
        // complete native-supported dtype set, not a gap.
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.DOUBLE);
    }

    @ParameterizedTest(name = "tensor_mmul_{0}")
    @MethodSource("tensorMmulDtypes")
    // tensormmul's DECLARE_SYN(tensordot, tensormmul) (tensormmul.cpp) makes "tensormmul" the
    // canonical registered op, but the Java-facing op class (TensorMmul.opName()) returns
    // "tensordot" -- that literal string is what gets serialized into the compiled plan's
    // FlatGraph node and read back by NativePlanCompiler.cpp (node->opName()->str()) into
    // slot.ident.opName, which that file's own comment calls "diagnostics-only."
    // KernelSpecRegistry::find(LongType descriptorHash) ("names are diagnostic/authoring
    // only") is what production admission/build actually key off, so the op resolves and
    // compiles identically either way; only DspPlanAssertions.assertOpPresentInPlan (which reads
    // that same diagnostics-only ident.opName through getPlanSlotOpName) must match the
    // literal serialized string "tensordot", not the KernelSpecOpTable.cpp row name
    // "tensormmul".
    void tensorMmulKeepsNativeRawBits(DataType type) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        int[] dimensionsX = {1};
        int[] dimensionsY = {0};
        try (INDArray a = array(type, integers(M * K, 7), new long[]{M, K}, 'c');
             INDArray b = array(type, integers(K * N, 8), new long[]{K, N}, 'c')) {
            try (INDArray expected = Nd4j.exec(
                    new TensorMmul(a, b, new int[][]{dimensionsX, dimensionsY}))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = graph.tensorMmul(av, bv, dimensionsX, dimensionsY, false, false, false)
                        .rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, "tensormmul " + type + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "tensordot", "tensormmul " + type);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),"tensormmul " + type);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    static Stream<DataType> tensorMmulMultiAxisDtypes() {
        // Same tensormmul.cpp DECLARE_TYPES ceiling as tensorMmulDtypes() above.
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.DOUBLE);
    }

    @ParameterizedTest(name = "tensor_mmul_multi_axis_{0}")
    @MethodSource("tensorMmulMultiAxisDtypes")
    // Genuine tensor contraction over two axes per side (not matmul's single trailing K):
    // a[2,3,4] . b[3,4,5] contracted on a's axes {1,2} against b's axes {0,1} -> [2,5].
    // The central dispatcher describes it through describeMatmulContractionLayout
    // (RowDispatchSelect.cpp:531-532, MatmulContract.cpp:619), which builds the left/right
    // permutations from the contracted axis list directly -- the production path this case
    // exercises.
    void tensorMmulMultiAxisContraction(DataType type) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        int[] dimensionsX = {1, 2};
        int[] dimensionsY = {0, 1};
        try (INDArray a = array(type, integers(2 * 3 * 4, 9), new long[]{2, 3, 4}, 'c');
             INDArray b = array(type, integers(3 * 4 * 5, 11), new long[]{3, 4, 5}, 'c')) {
            try (INDArray expected = Nd4j.exec(
                    new TensorMmul(a, b, new int[][]{dimensionsX, dimensionsY}))[0];
                 SameDiff graph = SameDiff.create()) {
                SDVariable av = graph.placeHolder("a", type, a.shape());
                SDVariable bv = graph.placeHolder("b", type, b.shape());
                SDVariable out = graph.tensorMmul(av, bv, dimensionsX, dimensionsY, false, false, false)
                        .rename("out");
                graph.setOutputs(out.name());
                environment.setTritonCompileAll(true);
                environment.setTritonIncludeTypes("MATMUL");
                environment.setTritonSectionFusion(true);
                graph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = graph.output(Map.of("a", a, "b", b), "out").get("out");
                    assertRawBitsEqual(expected, actual, "tensormmul multi-axis " + type + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(graph, "tensordot", "tensormmul multi-axis " + type);
                DspPlanAssertions.assertAllSegmentsCompiledWith(graph, tritonBackend(),"tensormmul multi-axis " + type);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
        }
    }

    private static long shapeLength(long[] shape) {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }

    static Stream<Arguments> matmulBpTransposeCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            for (boolean transA : new boolean[]{false, true}) {
                for (boolean transB : new boolean[]{false, true}) {
                    for (boolean transZ : new boolean[]{false, true}) {
                        out.add(Arguments.of(type, transA, transB, transZ));
                    }
                }
            }
        }
        return out.stream();
    }

    /**
     * matmul_bp composes two forward GEMMs (dLdx=CONTRACT(eps,y), dLdy=CONTRACT(x,eps),
     * kernelspec::describeMatmulBackwardProgram, MatmulContract.cpp:145, gated on the
     * matmulBackwardPair row flag) through the same central matmul layout
     * standardVectorLayoutsReallyCompile already proves; this sweeps every transA/transB/transZ
     * combination the native matmul_bp kernel itself special-cases (matmul.cpp's dLdx/dLdy
     * formula table) across FLOAT/DOUBLE. Small-integer fixtures keep every product and
     * K-term partial sum exact, so raw bits -- not MatmulContractionBound's tolerance --
     * are the right check here, unlike BackpropLossLaneParityTest#matmulBpTriton's own
     * randomish() fixtures.
     */
    @ParameterizedTest(name = "matmul_bp_transpose_{0}_A={1}_B={2}_Z={3}")
    @MethodSource("matmulBpTransposeCases")
    void matmulBpTritonTransposeSweep(DataType type, boolean transA, boolean transB, boolean transZ) {
        long[] xShape = transA ? new long[]{K, M} : new long[]{M, K};
        long[] yShape = transB ? new long[]{N, K} : new long[]{K, N};
        long[] epsShape = transZ ? new long[]{N, M} : new long[]{M, N};
        runMatmulBpCase(type, xShape, yShape, epsShape, transA, transB, transZ,
                "matmul_bp transpose " + type + " A=" + transA + " B=" + transB + " Z=" + transZ);
    }

    static Stream<Arguments> matmulBpVectorOperandCases() {
        List<Arguments> out = new ArrayList<>();
        for (DataType type : new DataType[]{DataType.FLOAT, DataType.DOUBLE}) {
            out.add(Arguments.of(type, false));
            out.add(Arguments.of(type, true));
        }
        return out.stream();
    }

    /**
     * One of matmul_bp's two forward operands is a genuine rank-1 vector -- the same
     * vector-operand geometry standardVectorLayoutsReallyCompile/serialVectorLayoutsReallyCompile
     * prove for forward matmul, exercised here through matmul_bp's own dLdx=CONTRACT(eps,y)/
     * dLdy=CONTRACT(x,eps) decomposition (a leftVector/rightVector operand is admitted by the
     * central matmul layout; KernelTemplates.h's emitStreamedContract, :3617, reshapes before it
     * broadcasts).
     */
    @ParameterizedTest(name = "matmul_bp_vector_{0}_yIsVector={1}")
    @MethodSource("matmulBpVectorOperandCases")
    void matmulBpTritonVectorOperand(DataType type, boolean yIsVector) {
        long[] xShape = yIsVector ? new long[]{M, K} : new long[]{K};
        long[] yShape = yIsVector ? new long[]{K} : new long[]{K, N};
        long[] epsShape = yIsVector ? new long[]{M} : new long[]{N};
        runMatmulBpCase(type, xShape, yShape, epsShape, false, false, false,
                "matmul_bp vector " + type + " yIsVector=" + yIsVector);
    }

    static Stream<DataType> matmulBpMultiDimBatchDtypes() {
        // matmul.cpp's DECLARE_TYPES(matmul_bp) allows only ALL_FLOATS on every slot (no
        // INT32), so FLOAT/HALF/BFLOAT16/DOUBLE is the complete native-supported set.
        // matmul_bp's own REQUIRE_TRUE (matmul.cpp:267-268) rejects SERIAL_FMA outright
        // ("SERIAL_FMA is an inference-only arithmetic contract"), so unlike forward
        // matmul's multiDimBatchCases()/singleAxisBatchCases(), there is no LEGACY/
        // SERIAL_FMA toggle to sweep here -- backward always runs LEGACY.
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE);
    }

    /**
     * Both matmul_bp operands carry a two-axis batch -- the same [BATCH1, BATCH2] geometry
     * multiDimBatchLayoutsReallyCompile proves for forward matmul, through matmul_bp's own
     * backward decomposition (the central matmul layout, MatmulContract.cpp:916).
     */
    @ParameterizedTest(name = "matmul_bp_multi_dim_batch_{0}")
    @MethodSource("matmulBpMultiDimBatchDtypes")
    void matmulBpTritonMultiDimBatch(DataType type) {
        final int BATCH1 = 2;
        final int BATCH2 = 3;
        long[] xShape = {BATCH1, BATCH2, M, K};
        long[] yShape = {BATCH1, BATCH2, K, N};
        long[] epsShape = {BATCH1, BATCH2, M, N};
        runMatmulBpCase(type, xShape, yShape, epsShape, false, false, false,
                "matmul_bp multi-dim batch " + type);
    }

    private static void runMatmulBpCase(DataType type, long[] xShape, long[] yShape, long[] epsShape,
                                         boolean transA, boolean transB, boolean transZ, String ctx) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("x", array(type, integers((int) shapeLength(xShape), 13), xShape, 'c'));
        placeholders.put("y", array(type, integers((int) shapeLength(yShape), 17), yShape, 'c'));
        placeholders.put("eps", array(type, integers((int) shapeLength(epsShape), 19), epsShape, 'c'));
        MMulTranspose mt = MMulTranspose.builder().transposeA(transA).transposeB(transB)
                .transposeResult(transZ).build();
        INDArray expectedDldx = null;
        INDArray expectedDldy = null;
        try {
            String dldxName;
            String dldyName;
            try (SameDiff nativeGraph = SameDiff.create()) {
                SDVariable x = nativeGraph.placeHolder("x", type, xShape);
                SDVariable y = nativeGraph.placeHolder("y", type, yShape);
                SDVariable eps = nativeGraph.placeHolder("eps", type, epsShape);
                SDVariable[] outs = new MmulBp(nativeGraph, x, y, eps, mt).outputVariables();
                dldxName = outs[0].name();
                dldyName = outs[1].name();
                nativeGraph.setOutputs(dldxName, dldyName);
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                Map<String, INDArray> refOut = nativeGraph.output(placeholders, dldxName, dldyName);
                expectedDldx = refOut.get(dldxName).dup();
                expectedDldy = refOut.get(dldyName).dup();
            }
            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = SameDiff.create()) {
                SDVariable x = tritonGraph.placeHolder("x", type, xShape);
                SDVariable y = tritonGraph.placeHolder("y", type, yShape);
                SDVariable eps = tritonGraph.placeHolder("eps", type, epsShape);
                SDVariable[] outs = new MmulBp(tritonGraph, x, y, eps, mt).outputVariables();
                dldxName = outs[0].name();
                dldyName = outs[1].name();
                tritonGraph.setOutputs(dldxName, dldyName);
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    Map<String, INDArray> actual = tritonGraph.output(placeholders, dldxName, dldyName);
                    assertRawBitsEqual(expectedDldx, actual.get(dldxName), ctx + " dLdx step=" + step);
                    assertRawBitsEqual(expectedDldy, actual.get(dldyName), ctx + " dLdy step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "matmul_bp", ctx);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),ctx);
                DspPlanAssertions.assertOpLoweredOn(tritonGraph, "matmul_bp", tritonBackend(),ctx);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
            if (expectedDldx != null) expectedDldx.close();
            if (expectedDldy != null) expectedDldy.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    static Stream<DataType> fusedAttentionProjectionDtypes() {
        // fused_llm_ops.cpp's DECLARE_TYPES(fused_attention_projection) allows only
        // ALL_FLOATS (no INT32), so FLOAT/HALF/BFLOAT16/DOUBLE is the complete
        // native-supported set.
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE);
    }

    /**
     * fused_attention_projection (libnd4j's fused_llm_ops.cpp) had no Java/SameDiff API before
     * this change -- codegen/op-codegen's new Op("fusedAttentionProjection") entry
     * (NeuralNetwork.kt) plus the hand-written FusedAttentionProjection.java op class (mirrors
     * FlashAttention.java's structure) close that gap; this exercises the generated
     * SDNN.fusedAttentionProjection(...) method (sd.nn()). KernelSpecOpTable.cpp already categorizes
     * the op as a MATMUL/GEMM row ({"fused_attention_projection", MATMUL, 3,
     * MatmulExpansion::GEMM}), so no native or Triton admission change was needed -- only the
     * missing Java surface and this test.
     */
    @ParameterizedTest(name = "fused_attention_projection_{0}")
    @MethodSource("fusedAttentionProjectionDtypes")
    void fusedAttentionProjectionKeepsNativeRawBits(DataType type) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        final int hidden = K;
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("attn", array(type, integers(BATCH * M * hidden, 23), new long[]{BATCH, M, hidden}, 'c'));
        placeholders.put("wo", array(type, integers(hidden * N, 29), new long[]{hidden, N}, 'c'));
        placeholders.put("bias", array(type, integers(N, 31), new long[]{N}, 'c'));
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = SameDiff.create()) {
                SDVariable attn = nativeGraph.placeHolder("attn", type, BATCH, M, hidden);
                SDVariable wo = nativeGraph.placeHolder("wo", type, hidden, N);
                SDVariable bias = nativeGraph.placeHolder("bias", type, N);
                SDVariable out = nativeGraph.nn().fusedAttentionProjection("out", attn, wo, bias);
                nativeGraph.setOutputs(out.name());
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = SameDiff.create()) {
                SDVariable attn = tritonGraph.placeHolder("attn", type, BATCH, M, hidden);
                SDVariable wo = tritonGraph.placeHolder("wo", type, hidden, N);
                SDVariable bias = tritonGraph.placeHolder("bias", type, N);
                SDVariable out = tritonGraph.nn().fusedAttentionProjection("out", attn, wo, bias);
                tritonGraph.setOutputs(out.name());
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, "fused_attention_projection " + type + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "fused_attention_projection",
                        "fused_attention_projection " + type);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),
                        "fused_attention_projection " + type);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    static Stream<DataType> einsumBatchedDtypes() {
        return Stream.of(DataType.FLOAT, DataType.HALF, DataType.BFLOAT16, DataType.DOUBLE, DataType.INT32);
    }

    /**
     * einsum's KernelSpec row (KernelSpecOpTable.cpp "einsum", ADR-0141 Sec 1) only wires
     * real Triton build for EinsumContract's "isPlainBatchedGemm" case (EinsumContract.h:
     * ~214): batch labels present in both operands and the output, no permute, no
     * broadcast axis. "bhik,bhkj-&gt;bhij" is exactly that case -- b,h are batch labels, k
     * is the sole contracted label, i/j are the free labels -- the same [BATCH1, BATCH2]
     * two-axis batch multiDimBatchLayoutsReallyCompile proves for plain matmul, reached
     * here through einsum's own op and KernelSpec row instead of matmul's.
     */
    @ParameterizedTest(name = "einsum_batched_{0}")
    @MethodSource("einsumBatchedDtypes")
    void einsumBatchedMatmulKeepsNativeRawBits(DataType type) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Environment environment = Nd4j.getEnvironment();
        boolean all = environment.tritonCompileAll();
        String include = environment.tritonIncludeTypes();
        boolean sections = environment.tritonSectionFusion();
        final int BATCH1 = 2;
        final int BATCH2 = 3;
        long[] aShape = {BATCH1, BATCH2, M, K};
        long[] bShape = {BATCH1, BATCH2, K, N};
        String ctx = "einsum batched " + type;
        Map<String, INDArray> placeholders = new LinkedHashMap<>();
        placeholders.put("a", array(type, integers((int) shapeLength(aShape), 79), aShape, 'c'));
        placeholders.put("b", array(type, integers((int) shapeLength(bShape), 83), bShape, 'c'));
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = SameDiff.create()) {
                SDVariable a = nativeGraph.placeHolder("a", type, aShape);
                SDVariable b = nativeGraph.placeHolder("b", type, bShape);
                SDVariable out = nativeGraph.linalg().einsum("out", new SDVariable[]{a, b}, "bhik,bhkj->bhij");
                nativeGraph.setOutputs(out.name());
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = SameDiff.create()) {
                SDVariable a = tritonGraph.placeHolder("a", type, aShape);
                SDVariable b = tritonGraph.placeHolder("b", type, bShape);
                SDVariable out = tritonGraph.linalg().einsum("out", new SDVariable[]{a, b}, "bhik,bhkj->bhij");
                tritonGraph.setOutputs(out.name());
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, ctx + " step=" + step);
                }
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "einsum", ctx);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),ctx);
                DspPlanAssertions.assertOpLoweredOn(tritonGraph, "einsum", tritonBackend(),ctx);
            }
        } finally {
            environment.setTritonCompileAll(all);
            environment.setTritonIncludeTypes(include);
            environment.setTritonSectionFusion(sections);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    static Stream<Arguments> normCases() {
        List<NormCase> cases = new ArrayList<>();
        cases.add(new NormCase(new long[]{4, 8}, true, false));
        cases.add(new NormCase(new long[]{4, 12}, false, true));
        cases.add(new NormCase(new long[]{BATCH, 4, 12}, true, true));
        cases.add(new NormCase(new long[]{BATCH, 3, 16}, true, false));
        return cases.stream().map(c -> Arguments.of(Named.of(c.toString(), c)));
    }

    @ParameterizedTest
    @MethodSource("matmulCases")
    void matmulEpilogueKeepsNativeRawBits(MatmulCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Map<String, INDArray> placeholders = c.placeholders();
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        boolean sectionFusionBefore = environment.tritonSectionFusion();
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = c.graph()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = NativeKernelReference.compute(
                        () -> nativeGraph.output(placeholders, "out").get("out").dup());
            }
            assertArrayEquals(c.outputShape(), reference.shape(), c + ": native output shape");
            double[] expected = c.epilogue == Epilogue.BIAS_RELU ? c.expectedBiasRelu()
                    : c.epilogue == Epilogue.ROW_SUM ? c.expectedRowSum()
                    : c.epilogue == Epilogue.REVERSE ? c.expectedReverse() : null;
            if (expected != null) {
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], reference.getDouble(i), c + ": native element " + i);
                }
            }

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("MATMUL,ELEMENTWISE");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = c.graph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, c + " TRITON step " + step);
                }
                String context = c + " TRITON matmul";
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "matmul", context);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),context);
                DspPlanAssertions.assertOpLoweredOn(tritonGraph, "matmul", tritonBackend(),context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            environment.setTritonSectionFusion(sectionFusionBefore);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    @ParameterizedTest
    @MethodSource("normCases")
    void rmsNormEpilogueKeepsNativeRawBits(NormCase c) {
        assumeTrue(Nd4j.getNativeOps().isTritonAvailable(), "Triton graph compilation is not available");
        Map<String, INDArray> placeholders = c.placeholders();
        Environment environment = Nd4j.getEnvironment();
        boolean compileAllBefore = environment.tritonCompileAll();
        String includeTypesBefore = environment.tritonIncludeTypes();
        boolean sectionFusionBefore = environment.tritonSectionFusion();
        INDArray reference = null;
        try {
            try (SameDiff nativeGraph = c.graph()) {
                nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
                reference = nativeGraph.output(placeholders, "out").get("out").dup();
            }
            assertArrayEquals(c.shape, reference.shape(), c + ": native output shape");

            environment.setTritonCompileAll(true);
            environment.setTritonIncludeTypes("NORMALIZATION,REDUCTION,ELEMENTWISE");
            environment.setTritonSectionFusion(true);
            try (SameDiff tritonGraph = c.graph()) {
                tritonGraph.setGraphExecutionMode(GraphExecutionMode.TRITON);
                for (int step = 0; step < TRITON_STEPS; step++) {
                    INDArray actual = tritonGraph.output(placeholders, "out").get("out");
                    assertRawBitsEqual(reference, actual, c + " TRITON step " + step);
                }
                String context = c + " TRITON rms_norm";
                DspPlanAssertions.assertOpPresentInPlan(tritonGraph, "rms_norm", context);
                DspPlanAssertions.assertAllSegmentsCompiledWith(tritonGraph, tritonBackend(),context);
                DspPlanAssertions.assertPhaseReached(tritonGraph, PlanPhase.SHAPES_FROZEN,
                        context + " after " + TRITON_STEPS + " steps");
                DspPlanAssertions.assertNoPhaseContractViolations(tritonGraph, context);
            }
        } finally {
            environment.setTritonCompileAll(compileAllBefore);
            environment.setTritonIncludeTypes(includeTypesBefore);
            environment.setTritonSectionFusion(sectionFusionBefore);
            if (reference != null) reference.close();
            for (INDArray array : placeholders.values()) array.close();
        }
    }

    /**
     * Every mismatching element, so the pattern (lane, row, column) shows which projection is wrong.
     * Elements are compared at the same logical coordinates: getDouble(long) walks an array in its
     * own ordering, and matmul's output is 'f' whenever an operand is 'f' while the reference is a
     * 'c' dup, so a linear walk would compare different elements.
     */
    private static void assertRawBitsEqual(INDArray expected, INDArray actual, String context) {
        assertEquals(expected.dataType(), actual.dataType(), context + ": output type");
        assertArrayEquals(expected.shape(), actual.shape(), context + ": output shape");
        StringBuilder mismatches = new StringBuilder();
        int count = 0;
        for (long i = 0; i < expected.length(); i++) {
            long[] at = Shape.ind2subC(expected.shape(), i);
            double expectedValue = expected.getDouble(at);
            double actualValue = actual.getDouble(at);
            if (Double.doubleToRawLongBits(expectedValue) != Double.doubleToRawLongBits(actualValue)) {
                if (count < 12) {
                    mismatches.append(" ").append(Arrays.toString(at)).append(" native=").append(expectedValue)
                            .append(" triton=").append(actualValue);
                }
                count++;
            }
        }
        assertEquals(0, count, context + ": " + count + "/" + expected.length() + " elements differ (native order "
                + expected.ordering() + ", triton order " + actual.ordering() + "):" + mismatches);
    }

    /** Small integers in [-2, 2]: every product and K-term partial sum is exact in FLOAT. */
    private static double[] integers(int length, int seed) {
        double[] values = new double[length];
        for (int i = 0; i < length; i++) {
            values[i] = ((i * 7 + seed * 3 + (i / 3) * seed) % 5) - 2;
        }
        return values;
    }

    private static INDArray array(DataType type, double[] values, long[] shape, char order) {
        INDArray c = Nd4j.createFromArray(values).castTo(type).reshape('c', shape);
        if (order == 'c') return c;
        INDArray f = c.dup('f');
        c.close();
        return f;
    }

    static final class MatmulCase {
        final DataType type;
        final boolean tx;
        final boolean ty;
        final boolean tz;
        final double alpha;
        final char aOrder;
        final char bOrder;
        final Batch batch;
        final Epilogue epilogue;

        MatmulCase(DataType type, boolean tx, boolean ty, boolean tz, double alpha, char aOrder, char bOrder,
                   Batch batch, Epilogue epilogue) {
            if (tz && alpha != 1.0) throw new IllegalArgumentException("transZ cases use the default alpha");
            this.type = type;
            this.tx = tx;
            this.ty = ty;
            this.tz = tz;
            this.alpha = alpha;
            this.aOrder = aOrder;
            this.bOrder = bOrder;
            this.batch = batch;
            this.epilogue = epilogue;
        }

        long[] aShape() {
            long[] matrix = tx ? new long[]{K, M} : new long[]{M, K};
            return batch.a ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        long[] bShape() {
            long[] matrix = ty ? new long[]{N, K} : new long[]{K, N};
            return batch.b ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        long[] productShape() {
            long[] matrix = tz ? new long[]{N, M} : new long[]{M, N};
            return batch.a || batch.b ? new long[]{BATCH, matrix[0], matrix[1]} : matrix;
        }

        long[] outputShape() {
            long[] product = productShape();
            return epilogue == Epilogue.ROW_SUM ? Arrays.copyOf(product, product.length - 1) : product;
        }

        int lastAxis() {
            return tz ? M : N;
        }

        double[] aValues() {
            return integers((batch.a ? BATCH : 1) * M * K, 1);
        }

        double[] bValues() {
            return integers((batch.b ? BATCH : 1) * K * N, 4);
        }

        double[] biasValues() {
            double[] bias = new double[lastAxis()];
            for (int j = 0; j < bias.length; j++) bias[j] = (j % 3) - 1;
            return bias;
        }

        Map<String, INDArray> placeholders() {
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("a", array(type, aValues(), aShape(), aOrder));
            placeholders.put("b", array(type, bValues(), bShape(), bOrder));
            if (epilogue == Epilogue.BIAS_RELU) {
                placeholders.put("bias", array(type, biasValues(), new long[]{lastAxis()}, 'c'));
            }
            return placeholders;
        }

        SameDiff graph() {
            SameDiff sd = SameDiff.create();
            SDVariable a = sd.placeHolder("a", type, aShape());
            SDVariable b = sd.placeHolder("b", type, bShape());
            SDVariable mm = alpha != 1.0
                    ? new Mmul(sd, a, b, alpha, 0.0, tx, ty).outputVariable()
                    : sd.mmul("mm", a, b, tx, ty, tz);
            if (epilogue == Epilogue.BIAS_RELU) {
                SDVariable bias = sd.placeHolder("bias", type, lastAxis());
                sd.nn.relu("out", mm.add("biased", bias), 0.0);
            } else if (epilogue == Epilogue.ROW_SUM) {
                mm.sum("out", -1);
            } else if (epilogue == Epilogue.REVERSE) {
                sd.reverse("out", mm, -1);
            } else {
                SDVariable scale = sd.constant("scale", Nd4j.scalar(type, 0.5));
                sd.nn.sigmoid("out", mm.mul("scaled", scale));
            }
            return sd;
        }

        /** relu(product + bias), C-order over {@link #outputShape()}. */
        double[] expectedBiasRelu() {
            double[] out = expectedProduct();
            double[] bias = biasValues();
            for (int i = 0; i < out.length; i++) {
                out[i] = Math.max(out[i] + bias[i % bias.length], 0.0);
            }
            return out;
        }

        /** The product summed over its last axis, C-order over {@link #outputShape()}. */
        double[] expectedRowSum() {
            double[] product = expectedProduct();
            int width = lastAxis();
            double[] out = new double[product.length / width];
            for (int row = 0; row < out.length; row++) {
                double sum = 0;
                for (int col = 0; col < width; col++) sum += product[row * width + col];
                out[row] = sum;
            }
            return out;
        }

        /** The product reversed along its last axis, C-order over {@link #outputShape()}. */
        double[] expectedReverse() {
            double[] product = expectedProduct();
            int width = lastAxis();
            double[] out = new double[product.length];
            for (int i = 0; i < out.length; i++) {
                int row = i / width;
                out[i] = product[row * width + (width - 1 - i % width)];
            }
            return out;
        }

        /** alpha * op(A) op(B) (transposed when transZ), C-order over {@link #productShape()}. */
        double[] expectedProduct() {
            double[] a = aValues();
            double[] b = bValues();
            int batches = batch.a || batch.b ? BATCH : 1;
            double[] out = new double[batches * M * N];
            for (int p = 0; p < batches; p++) {
                int aBase = batch.a ? p * M * K : 0;
                int bBase = batch.b ? p * K * N : 0;
                for (int i = 0; i < M; i++) {
                    for (int j = 0; j < N; j++) {
                        double sum = 0;
                        for (int k = 0; k < K; k++) {
                            double av = a[aBase + (tx ? k * M + i : i * K + k)];
                            double bv = b[bBase + (ty ? j * K + k : k * N + j)];
                            sum += av * bv;
                        }
                        int index = tz ? p * M * N + j * M + i : p * M * N + i * N + j;
                        out[index] = alpha * sum;
                    }
                }
            }
            return out;
        }

        @Override
        public String toString() {
            return type + (tx ? " tX" : "") + (ty ? " tY" : "") + (tz ? " tZ" : "")
                    + (alpha != 1.0 ? " alpha=" + alpha : "")
                    + (aOrder == 'f' ? " A:f" : "") + (bOrder == 'f' ? " B:f" : "")
                    + (batch != Batch.NONE ? " batch=" + batch : "") + " " + epilogue;
        }
    }

    static final class NormCase {
        final long[] shape;
        final boolean bias;
        final boolean relu;

        NormCase(long[] shape, boolean bias, boolean relu) {
            this.shape = shape;
            this.bias = bias;
            this.relu = relu;
        }

        int width() {
            return (int) shape[shape.length - 1];
        }

        Map<String, INDArray> placeholders() {
            int length = 1;
            for (long d : shape) length *= (int) d;
            double[] input = new double[length];
            int state = 0x2545f491;
            for (int i = 0; i < length; i++) {
                state = state * 1664525 + 1013904223;
                float mantissa = 0.5f + ((state >>> 8) & 2047) / 2048.0f;
                float value = Math.scalb(mantissa, ((state >>> 21) & 7) - 4);
                input[i] = (state & 1) == 0 ? value : -value;
            }
            double[] gamma = new double[width()];
            double[] beta = new double[width()];
            for (int i = 0; i < gamma.length; i++) {
                gamma[i] = 0.5 + ((i * 7) & 15) / 16.0;
                beta[i] = ((i % 5) - 2) * 0.25;
            }
            Map<String, INDArray> placeholders = new LinkedHashMap<>();
            placeholders.put("input", array(DataType.FLOAT, input, shape, 'c'));
            placeholders.put("gamma", array(DataType.FLOAT, gamma, new long[]{width()}, 'c'));
            if (bias) placeholders.put("bias", array(DataType.FLOAT, beta, new long[]{width()}, 'c'));
            return placeholders;
        }

        SameDiff graph() {
            SameDiff sd = SameDiff.create();
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, shape);
            SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, width());
            SDVariable value = sd.nn.rmsNorm("rms_norm", input, gamma, 1e-6);
            if (bias) {
                value = value.add(relu ? "biased" : "out", sd.placeHolder("bias", DataType.FLOAT, width()));
            }
            if (relu) sd.nn.relu("out", value, 0.0);
            return sd;
        }

        @Override
        public String toString() {
            return "rms_norm" + Arrays.toString(shape) + (bias ? " +bias" : "") + (relu ? " relu" : "");
        }
    }
}
