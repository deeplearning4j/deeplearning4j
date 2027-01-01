/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.contract.KernelSpecContract;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.factory.Nd4j;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end tests for the meta-emitter side loader ({@link KernelSpecSideLoader}):
 * new custom ops (elementwise, broadcast binary, reduction triple, RowGraph composite,
 * authored normalization), surgical math overrides of in-tree ops with clean unload/restore,
 * file loading, SameDiff/DSP execution, and atomic rejection of invalid bundles.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelSpecSideLoaderTest {

    @AfterEach
    public void tearDown() {
        KernelSpecSideLoader.reset();
    }

    @Test
    public void newUnaryElementwiseOpWithScalarsAndLetDag() {
        String opName = "sideload_scaled_silu_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"test-unary-silu\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\", \"F64\"],"
                + "  \"numInputs\": 1,"
                + "  \"scalars\": [{\"name\": \"beta\", \"tArgIndex\": 0, \"default\": 1.0, \"required\": false}],"
                + "  \"body\": {"
                + "    \"let\": {"
                + "      \"x\": {\"input\": 0},"
                + "      \"b\": {\"op\": \"STORAGE_ROUND\", \"args\": [{\"scalar\": 0}]},"
                + "      \"sig\": {\"op\": \"DIV\", \"args\": [{\"const\": 1.0}, {\"op\": \"ADD\", \"args\": [{\"const\": 1.0}, {\"op\": \"EXP\", \"args\": [{\"op\": \"NEG\", \"args\": [{\"ref\": \"x\"}]}]}]}]}"
                + "    },"
                + "    \"root\": {\"op\": \"MUL\", \"args\": [{\"ref\": \"b\"}, {\"op\": \"MUL\", \"args\": [{\"ref\": \"x\"}, {\"ref\": \"sig\"}]}]}"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(json, "unit-test-unary");

        assertTrue(OpTraits.isRegistered(opName), "side-loaded op must be visible in OpTraits");
        assertTrue(Nd4j.getExecutioner().getCustomOperations().containsKey(opName),
                "side-loaded op must be visible in getCustomOperations()");
        assertNotNull(KernelSpecContract.contract(opName), "side-loaded op must have a KernelSpecContract");

        float[] data = new float[]{-2.0f, -0.5f, 0.0f, 1.0f, 3.0f};
        INDArray x = Nd4j.create(data, new long[]{5}, DataType.FLOAT);
        double beta = 2.5;

        // 1. Eager execution via DynamicCustomOp
        DynamicCustomOp op = DynamicCustomOp.builder(opName)
                .addInputs(x)
                .addFloatingPointArguments(beta)
                .build();
        INDArray[] eagerOut = Nd4j.exec(op);
        assertEquals(1, eagerOut.length);
        assertArrayEquals(new long[]{5}, eagerOut[0].shape());

        for (int i = 0; i < data.length; i++) {
            double v = data[i];
            double expected = beta * v / (1.0 + Math.exp(-v));
            assertEquals(expected, eagerOut[0].getDouble(i), 1e-5, "eager mismatch at " + i);
        }

        // 2. SameDiff graph execution (DSP lowering)
        SameDiff sd = SameDiff.create();
        SDVariable sdX = sd.placeHolder("x", DataType.FLOAT, 5);
        DynamicCustomOp sdOp = new DynamicCustomOp(opName, sd, new SDVariable[]{sdX});
        sdOp.addTArgument(beta);
        SDVariable[] sdOuts = sdOp.outputVariables();
        INDArray graphOut = sd.outputSingle(Collections.singletonMap("x", x), sdOuts[0].name());
        for (int i = 0; i < data.length; i++) {
            double v = data[i];
            double expected = beta * v / (1.0 + Math.exp(-v));
            assertEquals(expected, graphOut.getDouble(i), 1e-5, "SameDiff mismatch at " + i);
        }

        // 3. DOUBLE dtype parity
        INDArray xD = Nd4j.create(new double[]{-1.5, 0.25, 2.0}, new long[]{3}, DataType.DOUBLE);
        INDArray[] dOut = Nd4j.exec(DynamicCustomOp.builder(opName).addInputs(xD).build());
        for (int i = 0; i < 3; i++) {
            double v = xD.getDouble(i);
            double expected = v / (1.0 + Math.exp(-v));
            assertEquals(expected, dOut[0].getDouble(i), 1e-12, "DOUBLE mismatch at " + i);
        }
    }

    @Test
    public void newBinaryElementwiseOpWithBroadcast() {
        String opName = "sideload_lerp_blend_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"test-binary-blend\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"BINARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 2,"
                + "  \"shapeRule\": \"BROADCAST_INPUTS\","
                + "  \"scalars\": [{\"name\": \"alpha\", \"tArgIndex\": 0, \"default\": 0.25}],"
                + "  \"body\": {"
                + "    \"let\": {"
                + "      \"a\": {\"op\": \"STORAGE_ROUND\", \"args\": [{\"scalar\": 0}]},"
                + "      \"oneMinusA\": {\"op\": \"SUB\", \"args\": [{\"const\": 1.0}, {\"ref\": \"a\"}]}"
                + "    },"
                + "    \"root\": {\"op\": \"ADD\", \"args\": ["
                + "      {\"op\": \"MUL\", \"args\": [{\"ref\": \"oneMinusA\"}, {\"input\": 0}]},"
                + "      {\"op\": \"MUL\", \"args\": [{\"ref\": \"a\"}, {\"input\": 1}]}"
                + "    ]}"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(json);

        INDArray x = Nd4j.create(new float[][]{{1, 2, 3}, {4, 5, 6}});
        INDArray y = Nd4j.create(new float[][]{{10, 20, 30}});
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder(opName)
                .addInputs(x, y)
                .addFloatingPointArguments(0.4)
                .build());
        assertArrayEquals(new long[]{2, 3}, out[0].shape());
        INDArray expected = x.mul(0.6f).add(y.mul(0.4f));
        assertTrue(expected.equalsWithEps(out[0], 1e-5), "expected " + expected + " got " + out[0]);
    }

    @Test
    public void newReductionTripleOp() {
        String opName = "sideload_sum_squares_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"test-reduce-sumsq\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"REDUCTION\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 1,"
                + "  \"reduceArgs\": {\"axes\": \"INPUT_THEN_IARGS\", \"keepDims\": \"BARG_THEN_TARG\"},"
                + "  \"reduction\": {"
                + "    \"init\": {\"const\": 0.0},"
                + "    \"combine\": {\"op\": \"ADD\", \"args\": [{\"input\": 0}, {\"op\": \"MUL\", \"args\": [{\"input\": 1}, {\"input\": 1}]}]},"
                + "    \"finalize\": {\"input\": 0}"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(json);

        INDArray x = Nd4j.create(new float[][]{{1, 2, 3}, {4, 5, 6}});
        // Reduce along axis 1
        INDArray[] axisOut = Nd4j.exec(DynamicCustomOp.builder(opName)
                .addInputs(x)
                .addIntegerArguments(1)
                .addBooleanArguments(false)
                .build());
        assertArrayEquals(new long[]{2}, axisOut[0].shape());
        assertEquals(14.0, axisOut[0].getDouble(0), 1e-5);
        assertEquals(77.0, axisOut[0].getDouble(1), 1e-5);

        // Full reduction
        INDArray[] fullOut = Nd4j.exec(DynamicCustomOp.builder(opName)
                .addInputs(x)
                .addBooleanArguments(false)
                .build());
        assertEquals(91.0, fullOut[0].getDouble(0), 1e-5);
    }

    @Test
    public void newRowGraphCompositeOp() {
        String opName = "sideload_scaled_gemm_add_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"test-rowgraph-composite\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"MATMUL\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 3,"
                + "  \"shapeRule\": \"ROW_GRAPH_PROPAGATE\","
                + "  \"composite\": {"
                + "    \"rank\": 2,"
                + "    \"realInputs\": 3,"
                + "    \"realOutputs\": 1,"
                + "    \"nodes\": ["
                + "      {\"row\": \"matmul\", \"operands\": [{\"input\": 0}, {\"input\": 1}]},"
                + "      {\"row\": \"mul_scalar\", \"operands\": [{\"node\": 0}], \"tArgs\": [{\"parentTArg\": 0, \"default\": 1.0}]},"
                + "      {\"row\": \"add\", \"operands\": [{\"node\": 1}, {\"input\": 2}]}"
                + "    ]"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(json);

        INDArray x = Nd4j.create(new float[][]{{1, 2}, {3, 4}});
        INDArray w = Nd4j.create(new float[][]{{5, 6, 7}, {8, 9, 10}});
        INDArray b = Nd4j.create(new float[][]{{1, 1, 1}, {2, 2, 2}});
        double scale = 0.5;

        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder(opName)
                .addInputs(x, w, b)
                .addFloatingPointArguments(scale)
                .build());
        assertArrayEquals(new long[]{2, 3}, out[0].shape());
        INDArray expected = x.mmul(w).mul(scale).add(b);
        assertTrue(expected.equalsWithEps(out[0], 1e-4), "expected " + expected + " got " + out[0]);
    }

    @Test
    public void newAuthoredNormOp() {
        String opName = "sideload_custom_rms_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"test-authored-norm\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"NORMALIZATION\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 2,"
                + "  \"shapeRule\": \"SAME_AS_INPUT0\","
                + "  \"normAuthored\": {"
                + "    \"dataInput\": 0,"
                + "    \"numParams\": 1,"
                + "    \"axisIArg\": -1,"
                + "    \"readsEpsilon\": true,"
                + "    \"epsilonDefault\": 1e-6,"
                + "    \"program\": {"
                + "      \"streams\": 1,"
                + "      \"passes\": [{"
                + "        \"monoid\": \"SUM\","
                + "        \"map\": {\"op\": \"MUL\", \"args\": [{\"input\": 0}, {\"input\": 0}]},"
                + "        \"finalize\": {\"op\": \"DIV\", \"args\": [{\"input\": 0}, {\"input\": 1}]}"
                + "      }],"
                + "      \"epilogue\": {"
                + "        \"let\": {"
                + "          \"x\": {\"input\": 0},"
                + "          \"meanSq\": {\"input\": 1},"
                + "          \"gain\": {\"input\": 2},"
                + "          \"eps\": {\"scalar\": 0},"
                + "          \"invRms\": {\"op\": \"DIV\", \"args\": [{\"const\": 1.0}, {\"op\": \"SQRT\", \"args\": [{\"op\": \"ADD\", \"args\": [{\"ref\": \"meanSq\"}, {\"ref\": \"eps\"}]}]}]}"
                + "        },"
                + "        \"root\": {\"op\": \"MUL\", \"args\": [{\"op\": \"MUL\", \"args\": [{\"ref\": \"x\"}, {\"ref\": \"invRms\"}]}, {\"ref\": \"gain\"}]}"
                + "      }"
                + "    }"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(json);

        INDArray x = Nd4j.create(new float[][]{{3.0f, 4.0f}, {1.0f, 1.0f}});
        INDArray gain = Nd4j.create(new float[]{2.0f, 0.5f});
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder(opName)
                .addInputs(x, gain)
                .addFloatingPointArguments(1e-6)
                .build());
        assertArrayEquals(new long[]{2, 2}, out[0].shape());

        // Row 0: meanSq = (9 + 16)/2 = 12.5, rms = sqrt(12.5 + 1e-6)
        double rms0 = Math.sqrt(12.5 + 1e-6);
        assertEquals(3.0 / rms0 * 2.0, out[0].getDouble(0, 0), 1e-4);
        assertEquals(4.0 / rms0 * 0.5, out[0].getDouble(0, 1), 1e-4);
        // Row 1: meanSq = 1.0
        double rms1 = Math.sqrt(1.0 + 1e-6);
        assertEquals(1.0 / rms1 * 2.0, out[0].getDouble(1, 0), 1e-4);
        assertEquals(1.0 / rms1 * 0.5, out[0].getDouble(1, 1), 1e-4);
    }

    @Test
    public void overrideInTreeOpMathAndRestoreDefault() {
        INDArray x = Nd4j.create(new float[]{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f});

        // Baseline in-tree elu: for x < 0, exp(x) - 1
        INDArray baseline = Nd4j.exec(DynamicCustomOp.builder("elu").addInputs(x).build())[0].dup();
        assertEquals(Math.expm1(-2.0), baseline.getDouble(0), 1e-5);
        assertEquals(2.0, baseline.getDouble(4), 1e-5);

        // Surgical math override on in-tree "elu": select(x >= 0, x, 0.5 * x)
        String overrideJson = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"override-elu-linear\","
                + "\"ops\": [{"
                + "  \"name\": \"elu\","
                + "  \"override\": \"math\","
                + "  \"body\": {"
                + "    \"let\": {\"x\": {\"input\": 0}},"
                + "    \"root\": {\"op\": \"SELECT\", \"args\": ["
                + "      {\"op\": \"CMP_GE\", \"args\": [{\"ref\": \"x\"}, {\"const\": 0.0}]},"
                + "      {\"ref\": \"x\"},"
                + "      {\"op\": \"MUL\", \"args\": [{\"const\": 0.5}, {\"ref\": \"x\"}]}"
                + "    ]}"
                + "  }"
                + "}]}";

        KernelSpecSideLoader.loadFromJson(overrideJson);
        String summary = KernelSpecSideLoader.describe();
        assertTrue(summary.contains("override-elu-linear"), "summary should list loaded bundle: " + summary);
        assertTrue(summary.contains("activeOverrides=1"), "summary should report active override: " + summary);

        // Eager execution must reflect overridden math
        INDArray overriddenEager = Nd4j.exec(DynamicCustomOp.builder("elu").addInputs(x).build())[0];
        assertEquals(-1.0, overriddenEager.getDouble(0), 1e-5);
        assertEquals(-0.5, overriddenEager.getDouble(1), 1e-5);
        assertEquals(0.0, overriddenEager.getDouble(2), 1e-5);
        assertEquals(1.0, overriddenEager.getDouble(3), 1e-5);
        assertEquals(2.0, overriddenEager.getDouble(4), 1e-5);

        // SameDiff graph execution must also reflect overridden math
        SameDiff sdOver = SameDiff.create();
        SDVariable sdX = sdOver.placeHolder("x", DataType.FLOAT, 5);
        SDVariable sdY = sdOver.nn().elu("y", sdX);
        INDArray overriddenGraph = sdOver.outputSingle(Collections.singletonMap("x", x), sdY.name());
        assertEquals(-1.0, overriddenGraph.getDouble(0), 1e-5);
        assertEquals(-0.5, overriddenGraph.getDouble(1), 1e-5);

        // Unload bundle and verify in-tree default is restored cleanly
        KernelSpecSideLoader.unloadBundle("override-elu-linear");
        INDArray restored = Nd4j.exec(DynamicCustomOp.builder("elu").addInputs(x).build())[0];
        assertTrue(baseline.equalsWithEps(restored, 1e-5), "unloading override must restore in-tree elu");
    }

    @Test
    public void loadFromJsonFileOnDisk(@TempDir Path tempDir) throws Exception {
        String opName = "sideload_file_cube_v1";
        String json = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"file-bundle\","
                + "\"ops\": [{"
                + "  \"name\": \"" + opName + "\","
                + "  \"category\": \"UNARY_ELEMENTWISE\","
                + "  \"dtypes\": [\"F32\"],"
                + "  \"numInputs\": 1,"
                + "  \"body\": {"
                + "    \"let\": {\"x\": {\"input\": 0}},"
                + "    \"root\": {\"op\": \"MUL\", \"args\": [{\"op\": \"MUL\", \"args\": [{\"ref\": \"x\"}, {\"ref\": \"x\"}]}, {\"ref\": \"x\"}]}"
                + "  }"
                + "}]}";
        Path file = tempDir.resolve("custom_cube.json");
        Files.write(file, json.getBytes(StandardCharsets.UTF_8));

        KernelSpecSideLoader.loadFromFile(file);
        INDArray x = Nd4j.create(new float[]{-2.0f, 3.0f});
        INDArray[] out = Nd4j.exec(DynamicCustomOp.builder(opName).addInputs(x).build());
        assertEquals(-8.0, out[0].getDouble(0), 1e-5);
        assertEquals(27.0, out[0].getDouble(1), 1e-5);
    }

    @Test
    public void malformedAndUnauthorizedBundlesRejectedAtomically() {
        // 1. Malformed JSON
        assertThrows(IllegalArgumentException.class, () -> KernelSpecSideLoader.loadFromJson("{not valid json"));

        // 2. Unauthorized override of existing in-tree op (override omitted / false)
        String unauthorized = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"bad-override\","
                + "\"ops\": [{"
                + "  \"name\": \"elu\","
                + "  \"body\": {\"input\": 0}"
                + "}]}";
        assertThrows(IllegalArgumentException.class, () -> KernelSpecSideLoader.loadFromJson(unauthorized));

        // 3. Unknown ExprOp in second op of a bundle must reject the entire bundle atomically
        String badBundle = "{"
                + "\"schemaVersion\": 1,"
                + "\"bundleId\": \"atomic-rollback\","
                + "\"ops\": ["
                + "  {\"name\": \"sideload_should_not_exist_v1\", \"category\": \"UNARY_ELEMENTWISE\", \"dtypes\": [\"F32\"], \"body\": {\"input\": 0}},"
                + "  {\"name\": \"sideload_bad_op_v1\", \"category\": \"UNARY_ELEMENTWISE\", \"dtypes\": [\"F32\"], \"body\": {\"op\": \"NON_EXISTENT_OP\", \"args\": [{\"input\": 0}]}}"
                + "]}";
        assertThrows(IllegalArgumentException.class, () -> KernelSpecSideLoader.loadFromJson(badBundle));
        assertTrue(KernelSpecContract.contract("sideload_should_not_exist_v1") == null,
                "atomic failure must not leave earlier ops from the failed bundle registered");
    }

    @Test
    public void loadAndExecutePythonNumpyDslBundle() throws Exception {
        String json;
        try (InputStream is = KernelSpecSideLoaderTest.class.getResourceAsStream("/kernelspec/numpy_dsl_bundle.json")) {
            assertNotNull(is, "Python/NumPy DSL fixture /kernelspec/numpy_dsl_bundle.json must exist on test classpath");
            ByteArrayOutputStream buf = new ByteArrayOutputStream();
            byte[] chunk = new byte[4096];
            int n;
            while ((n = is.read(chunk)) >= 0) {
                buf.write(chunk, 0, n);
            }
            json = new String(buf.toByteArray(), StandardCharsets.UTF_8);
        }

        KernelSpecSideLoader.loadFromJson(json);

        // 1. dsl_np_mish_v1: x * tanh(log1p(exp(x)))
        INDArray mx = Nd4j.create(new float[]{-2.0f, -0.5f, 0.0f, 1.0f, 2.5f});
        INDArray mOut = Nd4j.exec(DynamicCustomOp.builder("dsl_np_mish_v1").addInputs(mx).build())[0];
        for (int i = 0; i < 5; i++) {
            double v = mx.getDouble(i);
            double expected = v * Math.tanh(Math.log1p(Math.exp(v)));
            assertEquals(expected, mOut.getDouble(i), 1e-4, "mish mismatch at " + i);
        }

        // 2. dsl_np_clamp_v1: x if (x >= lo and x <= 2.0) else (lo if x < lo else 2.0)
        INDArray cx = Nd4j.create(new float[]{-3.0f, -1.0f, 0.5f, 2.0f, 5.0f});
        INDArray cOut = Nd4j.exec(DynamicCustomOp.builder("dsl_np_clamp_v1")
                .addInputs(cx)
                .addFloatingPointArguments(-1.0)
                .build())[0];
        double[] cExp = {-1.0, -1.0, 0.5, 2.0, 2.0};
        for (int i = 0; i < cExp.length; i++) {
            assertEquals(cExp[i], cOut.getDouble(i), 1e-5, "clamp mismatch at " + i);
        }

        // 3. dsl_np_rms_reduce_v1: sqrt(mean(x * x, axis=1))
        INDArray rx = Nd4j.create(new float[][]{{3.0f, 4.0f}, {1.0f, 1.0f}});
        INDArray rOut = Nd4j.exec(DynamicCustomOp.builder("dsl_np_rms_reduce_v1")
                .addInputs(rx)
                .addIntegerArguments(1)
                .build())[0];
        assertArrayEquals(new long[]{2}, rOut.shape());
        assertEquals(Math.sqrt(12.5), rOut.getDouble(0), 1e-4);
        assertEquals(1.0, rOut.getDouble(1), 1e-4);

        // 4. dsl_np_lora_v1: (x @ w) + ((x @ a) @ b) * scale
        INDArray lx = Nd4j.create(new float[][]{{1, 2}, {3, 4}});
        INDArray lw = Nd4j.create(new float[][]{{1, 0, -1}, {0, 1, 2}});
        INDArray la = Nd4j.create(new float[][]{{2, -1}, {1, 3}});
        INDArray lb = Nd4j.create(new float[][]{{0.5f, 1.0f, -0.5f}, {1.0f, -1.0f, 2.0f}});
        double scale = 0.25;
        INDArray lOut = Nd4j.exec(DynamicCustomOp.builder("dsl_np_lora_v1")
                .addInputs(lx, lw, la, lb)
                .addFloatingPointArguments(scale)
                .build())[0];
        INDArray lExp = lx.mmul(lw).add(lx.mmul(la).mmul(lb).mul(scale));
        assertArrayEquals(new long[]{2, 3}, lOut.shape());
        assertTrue(lExp.equalsWithEps(lOut, 1e-4), "lora expected " + lExp + " got " + lOut);
    }
}
