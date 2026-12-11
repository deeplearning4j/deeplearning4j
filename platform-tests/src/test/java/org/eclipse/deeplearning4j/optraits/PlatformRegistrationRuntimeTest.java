/* ******************************************************************************
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.optraits;

import org.eclipse.deeplearning4j.nd4j.NativeKernelReference;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Sin;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Cos;
import org.nd4j.linalg.api.ops.impl.transforms.same.Abs;
import org.nd4j.linalg.api.ops.impl.transforms.same.Negative;
import org.nd4j.linalg.api.ops.impl.transforms.floating.Sqrt;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.List;
import java.util.Map;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;

import static org.junit.jupiter.api.Assertions.*;

/** Canonical native contracts retained by the platform-registration cleanup. */
public class PlatformRegistrationRuntimeTest extends BaseNd4jTestWithBackends {
    @Override
    public char ordering() {
        return 'c';
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void customRegistryDoesNotInventBlasOrAttentionOps(Nd4jBackend backend) {
        var operations = Nd4j.getExecutioner().getCustomOperations();
        for (String name : List.of("scal", "ger", "swap", "rotg", "rot", "symm", "syrk", "trmm", "trsm",
                "multi_head_attention", "multi_head_attention_bp", "self_attention", "additive_attention")) {
            assertFalse(operations.containsKey(name), "Phantom custom operation: " + name);
        }
        assertTrue(operations.containsKey("copy"));
        assertEquals(operations.get("assign").getHash(), operations.get("copy").getHash(), "Canonical copy/assign descriptor");
        assertTrue(operations.containsKey("multi_head_dot_product_attention"));
        assertTrue(operations.containsKey("multi_head_dot_product_attention_bp"));
    }

    private static Op unary(String name, INDArray input, INDArray output) {
        switch (name) {
            case "exp": return new Exp(input, output);
            case "log": return new Log(input, output);
            case "sqrt": return new Sqrt(input, output);
            case "abs": return new Abs(input, output);
            case "neg": return new Negative(input, output);
            case "sin": return new Sin(input, output);
            case "cos": return new Cos(input, output);
            default: throw new AssertionError(name);
        }
    }

    private static double reference(String name, double value) {
        switch (name) {
            case "exp": return Math.exp(Math.max(-88, Math.min(88, value)));
            case "log": return Math.log(value == 0 ? 1e-5 : value);
            case "sqrt": return Math.sqrt(value);
            case "abs": return Math.abs(value);
            case "neg": return -value;
            case "sin": return Math.sin(value);
            case "cos": return Math.cos(value);
            default: throw new AssertionError(name);
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void typedLegacyUnaryRoutesPreserveDtypeLayoutsViewsAndCallerOutputs(Nd4jBackend backend) {
        // Above the MLIR admission threshold so this also exercises its bridge.
        final int length = 1536;
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16)) {
            for (String name : List.of("exp", "log", "sqrt", "abs", "neg", "sin", "cos")) {
                for (int layout = 0; layout < 5; ++layout) {
                    INDArray input, output, backing = null;
                    if (layout < 2 || layout == 4) {
                        char inputOrder = layout == 0 ? 'c' : 'f';
                        char outputOrder = layout == 1 ? 'f' : 'c';
                        input = Nd4j.create(dtype, new long[]{32, 48}, inputOrder);
                        output = Nd4j.create(dtype, new long[]{32, 48}, outputOrder).assign(-999);
                    } else {
                        int stride = layout == 2 ? 1 : 2;
                        int start = layout == 2 ? 2 : 0;
                        int capacity = stride * length + (layout == 2 ? 4 : 0);
                        input = Nd4j.create(dtype, capacity).get(NDArrayIndex.interval(start, stride, start + stride * length));
                        backing = Nd4j.create(dtype, capacity).assign(-999);
                        output = backing.get(NDArrayIndex.interval(start, stride, start + stride * length));
                    }
                    double[] values = new double[length];
                    for (int i = 0; i < length; ++i) {
                        values[i] = (name.equals("sqrt") || name.equals("log")) ? (i % 16 + 1) / 8.0 : (i % 16 - 7) / 8.0;
                    }
                    input.assign(Nd4j.create(values, new long[]{length}, dtype).reshape(input.shape()));
                    double[] expected = new double[length];
                    double[] actualInput = input.dup('c').toDoubleVector();
                    for (int i = 0; i < length; ++i) expected[i] = reference(name, actualInput[i]);
                    Nd4j.getExecutioner().exec(unary(name, input, output));
                    assertEquals(dtype, output.dataType());
                    double tolerance = dtype == DataType.BFLOAT16 ? 0.02 : dtype == DataType.HALF ? 0.003 : dtype == DataType.DOUBLE ? 1e-10 : 1e-5;
                    assertArrayEquals(expected, output.dup('c').toDoubleVector(), tolerance,
                            name + "/" + dtype + "/layout=" + layout);
                    if (layout == 2) {
                        double guard = dtype == DataType.BFLOAT16 ? -1000 : -999;
                        assertEquals(guard, backing.getDouble(0));
                        assertEquals(guard, backing.getDouble(length + 3));
                    } else if (layout == 3) {
                        double[] all = backing.toDoubleVector();
                        // BF16 rounds the guard itself; compare to its stored value.
                        double guard = all[1];
                        assertEquals(dtype == DataType.BFLOAT16 ? -1000 : -999, guard);
                        for (int i = 1; i < all.length; i += 2) assertEquals(guard, all[i]);
                    }
                    // Aliasing is either admitted safely or declined to the native path.
                    INDArray inplace = input.dup('c');
                    Nd4j.getExecutioner().exec(unary(name, inplace, inplace));
                    assertArrayEquals(expected, inplace.toDoubleVector(), tolerance, "in-place " + name);
                }
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void sameDiffLegacyUnaryContextRouteMatchesTheDirectRoute(Nd4jBackend backend) {
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            INDArray input = Nd4j.linspace(0.125, 2, 1536, dtype).reshape(32, 48);
            SameDiff graph = SameDiff.create();
            SDVariable x = graph.var("x", input);
            graph.math().exp("exp", x);
            graph.math().log("log", x);
            graph.math().sqrt("sqrt", x);
            graph.math().abs("abs", x);
            graph.math().neg("neg", x);
            graph.math().sin("sin", x);
            graph.math().cos("cos", x);
            String[] names = {"exp", "log", "sqrt", "abs", "neg", "sin", "cos"};
            Map<String, INDArray> results = graph.output(Map.of(), names);
            for (String name : names) {
                INDArray direct = Nd4j.create(dtype, 32, 48);
                Nd4j.getExecutioner().exec(unary(name, input, direct));
                assertEquals(dtype, results.get(name).dataType());
                assertArrayEquals(direct.dup('c').toDoubleVector(), results.get(name).dup('c').toDoubleVector(),
                        dtype == DataType.DOUBLE ? 1e-10 : 1e-5, name);
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void nativeUnaryExceptionalDomainsAndMixedFloatOutputAreNotVendorAliases(Nd4jBackend backend) {
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            INDArray x = Nd4j.create(new double[]{-100, 100, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY}, new long[]{5}, dtype);
            INDArray z = Nd4j.create(dtype, 5);
            final INDArray expX = x;
            final INDArray expZ = z;
            // Native Exp itself (helpers off): with helpers on, nd4j-native serves FLOAT32 Exp with oneDNN's
            // eltwise_exp which declares vendor edges (FLUSH_TO_ZERO below -86, OVERFLOW_CAP, NAN_NOT_PROPAGATED).
            NativeKernelReference.compute(() -> {
                Nd4j.getExecutioner().exec(new Exp(expX, expZ));
                return null;
            });
            assertEquals(Math.exp(-88), z.getDouble(0), Math.exp(-88) * 1e-5);
            assertEquals(Math.exp(88), z.getDouble(1), Math.exp(88) * 1e-5);
            assertTrue(Double.isNaN(z.getDouble(2)));
            assertEquals(Math.exp(88), z.getDouble(3), Math.exp(88) * 1e-5);
            assertEquals(Math.exp(-88), z.getDouble(4), Math.exp(-88) * 1e-5);
            x = Nd4j.create(new double[]{0, -0.0, -1, Double.POSITIVE_INFINITY, 1}, new long[]{5}, dtype);
            Nd4j.getExecutioner().exec(new Log(x, z));
            assertEquals(Math.log(1e-5), z.getDouble(0), 1e-5);
            assertEquals(Math.log(1e-5), z.getDouble(1), 1e-5);
            assertTrue(Double.isNaN(z.getDouble(2)));
            assertEquals(Double.POSITIVE_INFINITY, z.getDouble(3));
            x = Nd4j.create(new double[]{0.0, -0.0}, new long[]{2}, dtype);
            z = Nd4j.create(dtype, 2);
            Nd4j.getExecutioner().exec(new Negative(x, z));
            assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(z.getDouble(0)));
            assertEquals(Double.doubleToRawLongBits(0.0), Double.doubleToRawLongBits(z.getDouble(1)));
        }
        INDArray integer = Nd4j.createFromArray(1, 4, 9, 16);
        INDArray floating = Nd4j.create(DataType.FLOAT, 4);
        Nd4j.getExecutioner().exec(new Sqrt(integer, floating));
        assertArrayEquals(new float[]{1, 2, 3, 4}, floating.toFloatVector(), 0);
        SameDiff graph = SameDiff.create();
        graph.math().sqrt("sqrt", graph.var("integer", integer));
        INDArray graphOutput = graph.outputSingle(Map.of(), "sqrt");
        assertEquals(Nd4j.defaultFloatingPointType(), graphOutput.dataType());
        assertArrayEquals(new float[]{1, 2, 3, 4}, graphOutput.toFloatVector(), 0);
        integer = Nd4j.createFromArray(-3, 2, -1, 0);
        INDArray same = Nd4j.create(DataType.INT, 4);
        Nd4j.getExecutioner().exec(new Abs(integer, same));
        assertArrayEquals(new int[]{3, 2, 1, 0}, same.toIntVector());
        Nd4j.getExecutioner().exec(new Negative(integer, same));
        assertArrayEquals(new int[]{3, -2, 1, 0}, same.toIntVector());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void scalarAndEmptyLegacyTransformsDeclineOptionalHelpersWithoutLosingNativeCoverage(Nd4jBackend backend) {
        for (String name : List.of("exp", "log", "sqrt", "abs", "neg", "sin", "cos")) {
            for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
                INDArray input = Nd4j.scalar(dtype, 4);
                INDArray output = Nd4j.scalar(dtype, -999);
                Nd4j.getExecutioner().exec(unary(name, input, output));
                assertEquals(reference(name, 4), output.getDouble(0), dtype == DataType.DOUBLE ? 1e-10 : 1e-5);
                assertEquals(dtype, output.dataType());
                INDArray empty = Nd4j.empty(dtype);
                INDArray emptyOutput = Nd4j.empty(dtype);
                Nd4j.getExecutioner().exec(unary(name, empty, emptyOutput));
                assertTrue(emptyOutput.isEmpty());
                assertEquals(dtype, emptyOutput.dataType());
            }
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void canonicalCopyAliasUsesAssignSourceOperand(Nd4jBackend backend) {
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            INDArray destination = Nd4j.create(dtype, 2, 3).assign(-7);
            INDArray source = Nd4j.create(new double[]{2, 3, 5, 7, 11, 13}, new long[]{2, 3}, dtype);
            INDArray output = Nd4j.create(dtype, 2, 3).assign(-99);
            Nd4j.exec(DynamicCustomOp.builder("copy").addInputs(destination, source).addOutputs(output).build());
            assertEquals(dtype, output.dataType());
            assertTrue(output.equalsWithEps(source, 0.0), "copy must consume Y, not the destination X");
            assertTrue(destination.equalsWithEps(Nd4j.create(dtype, 2, 3).assign(-7), 0.0));
        }
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    void canonicalSevenInputAttentionUsesProjectionDerivedHeadsAndFeatureMajorLayout(Nd4jBackend backend) {
        for (DataType dtype : List.of(DataType.FLOAT, DataType.DOUBLE)) {
            for (char order : new char[]{'c', 'f'}) {
                INDArray queries = Nd4j.create(dtype, 1, 2, 2).assign(0).dup(order);
                INDArray keys = Nd4j.create(dtype, 1, 2, 3).assign(0).dup(order);
                INDArray values = Nd4j.create(new double[]{2, 4, 6, 10, 20, 30}, new long[]{1, 2, 3}, dtype).dup(order);
                // Two heads, one projected feature per head; not numHeads=IArg(0).
                INDArray projection = Nd4j.create(new double[]{1, 0, 0, 1}, new long[]{2, 1, 2}, dtype).dup(order);
                INDArray outputProjection = Nd4j.create(new double[]{2, 0, 0, 0.5}, new long[]{2, 2}, dtype).dup(order);
                for (boolean masked : new boolean[]{false, true}) {
                    for (int returnWeights : new int[]{0, 1}) {
                        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("multi_head_dot_product_attention")
                                .addInputs(queries, keys, values, projection, projection, projection, outputProjection)
                                .addIntegerArguments(1, returnWeights); // normalization, returnWeights
                        if (masked) {
                            builder.addInputs(Nd4j.create(new double[]{1, 1, 0}, new long[]{1, 3}, dtype));
                        }
                        INDArray[] outputs = Nd4j.exec(builder.build());
                        assertEquals(returnWeights + 1, outputs.length);
                        assertEquals(dtype, outputs[0].dataType());
                        assertArrayEquals(new long[]{1, 2, 2}, outputs[0].shape());
                        INDArray expected = Nd4j.create(masked ? new double[]{6, 6, 7.5, 7.5}
                                : new double[]{8, 8, 10, 10}, new long[]{1, 2, 2}, dtype);
                        assertTrue(outputs[0].equalsWithEps(expected, 1e-5), "Seven-input native projection contract: "
                                + dtype + "/" + order + "/mask=" + masked + "/weights=" + returnWeights);
                        if (returnWeights != 0) {
                            assertEquals(dtype, outputs[1].dataType());
                            assertArrayEquals(new long[]{1, 2, 3, 2}, outputs[1].shape());
                            INDArray expectedWeights = Nd4j.create(masked
                                    ? new double[]{0.5, 0.5, 0.5, 0.5, 0, 0, 0.5, 0.5, 0.5, 0.5, 0, 0}
                                    : new double[]{1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3,
                                            1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3, 1.0 / 3},
                                    new long[]{1, 2, 3, 2}, dtype);
                            assertTrue(outputs[1].equalsWithEps(expectedWeights, 1e-5));
                        }
                    }
                }
            }
        }
    }
}
