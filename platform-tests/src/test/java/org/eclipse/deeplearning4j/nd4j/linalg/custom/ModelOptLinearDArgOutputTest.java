/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Locale;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Witness for ADR-0202 CWU-1.2 C4 widening: {@code modelopt_fp8_linear} and
 * {@code modelopt_nvfp4_linear} accept {@code D_ARG(0)} across all 14 declared numeric output
 * dtypes ({@code ALL_FLOATS}, {@code ALL_INTS}, {@code FLOAT8}, {@code FLOAT8_E5M2}) for floating,
 * integer, and FP8 activations without hitting a {@code REQUIRE} against any declared type, and
 * route WeightOnly-eligible shapes ({@code K=32, N=8}) through {@code WeightOnlyGemm} on CUDA for
 * {@code DOUBLE} while falling back cleanly to the native {@code sd_cast} kernels for integer and
 * FP8 outputs.
 */
class ModelOptLinearDArgOutputTest {

    private static final DataType[] ALL_DECLARED_OUTPUTS = {
            DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE,
            DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64,
            DataType.UINT8, DataType.UINT16, DataType.UINT32, DataType.UINT64,
            DataType.FLOAT8, DataType.FLOAT8_E5M2
    };

    private static final DataType[] ACTIVATION_DTYPES = {
            DataType.FLOAT, DataType.FLOAT16, DataType.DOUBLE, DataType.INT8, DataType.FLOAT8
    };

    private static final DataType[] WEIGHT_ONLY_ROUTE_TARGETS = {
            DataType.DOUBLE, DataType.INT32, DataType.UINT8, DataType.FLOAT8
    };

    private static INDArray makeSignedDyadicActivation(DataType activationType, int k) {
        // Row 0 = all +1, Row 1 = all -1 -> exact power-of-two dot products (+16/-16 or +32/-32 for FP8,
        // +4/-4 or +8/-8 for NVFP4), exact in every declared float, FP8, signed int, and unsigned int
        // (clamped to 0 on row 1) with no rounding ties.
        float[][] data = new float[2][k];
        Arrays.fill(data[0], 1.0f);
        Arrays.fill(data[1], -1.0f);
        // castTo of the array's own type returns the array itself: close the FLOAT source only when the cast made a
        // new one, never the activation this method returns.
        INDArray f32 = Nd4j.create(data);
        INDArray activation = f32.castTo(activationType);
        if (activation != f32) f32.close();
        return activation;
    }

    private static boolean isWeightOnlyGemmCapable() {
        String backendName = Nd4j.getBackend().getClass().getName().toLowerCase(Locale.ROOT);
        if (Nd4j.getEnvironment().isCPU() || (!backendName.contains("cuda") && !backendName.contains("jcublas"))) {
            return false;
        }
        if (!Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_CUTLASS")) {
            return false;
        }
        int device = Nd4j.getAffinityManager().getDeviceForCurrentThread();
        return Nd4j.getNativeOps().getDeviceMajor(device) >= 8;
    }

    private static void verifyOutputs(
            String opName, INDArray x, INDArray w, INDArray scale, INDArray secondScale,
            long[] expectedShape, DataType[] targets, boolean assertWeightOnlyRouting) {
        DynamicCustomOp refOp = DynamicCustomOp.builder(opName)
                .addInputs(x, w, scale, secondScale)
                .addIntegerArguments(1)
                .build();
        INDArray[] refOut = Nd4j.exec(refOp);
        boolean expectWeightOnlyForDouble = assertWeightOnlyRouting && isWeightOnlyGemmCapable();
        try {
            for (DataType target : targets) {
                String diag = "";
                INDArray[] out;
                if (assertWeightOnlyRouting) {
                    int previousLevel = Nd4j.getNativeOps().dspDiagGetLevel();
                    try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.BACKEND)) {
                        DspDiagnostics.clear();
                        DspDiagnostics.setLevel(Math.max(previousLevel, DspDiagnostics.LEVEL_DETAILED));
                        DynamicCustomOp op = DynamicCustomOp.builder(opName)
                                .addInputs(x, w, scale, secondScale)
                                .addIntegerArguments(0)
                                .build();
                        op.addDArgument(target);
                        out = Nd4j.exec(op);
                        diag = DspDiagnostics.getJsonReport();
                    } finally {
                        DspDiagnostics.setLevel(previousLevel);
                    }
                } else {
                    DynamicCustomOp op = DynamicCustomOp.builder(opName)
                            .addInputs(x, w, scale, secondScale)
                            .addIntegerArguments(0)
                            .build();
                    op.addDArgument(target);
                    out = Nd4j.exec(op);
                }
                try {
                    String label = opName + " K=" + x.size(1) + " N=" + expectedShape[1]
                            + " x=" + x.dataType() + " D_ARG=" + target;
                    assertEquals(1, out.length, label);
                    assertEquals(target, out[0].dataType(), label);
                    assertArrayEquals(expectedShape, out[0].shape(), label);
                    INDArray expected = refOut[0].castTo(target);
                    try {
                        for (long i = 0; i < out[0].length(); ++i) {
                            double diff = Math.abs(out[0].getDouble(i) - expected.getDouble(i));
                            assertTrue(diff <= 1e-3,
                                    label + " idx=" + i + " actual=" + out[0].getDouble(i)
                                            + " expected=" + expected.getDouble(i) + " diff=" + diff);
                        }
                    } finally {
                        if (expected != refOut[0]) {
                            expected.close();
                        }
                    }
                    if (assertWeightOnlyRouting) {
                        if (expectWeightOnlyForDouble && target == DataType.DOUBLE) {
                            assertTrue(diag.contains("WeightOnlyGemm"),
                                    label + ": expected WeightOnlyGemm BACKEND diag on SM80+ CUTLASS CUDA, got: " + diag);
                        } else {
                            assertFalse(diag.contains("WeightOnlyGemm"),
                                    label + ": unexpected WeightOnlyGemm BACKEND diag (capable="
                                            + expectWeightOnlyForDouble + "), got: " + diag);
                        }
                    }
                } finally {
                    for (INDArray a : out) {
                        if (a != null) a.close();
                    }
                }
            }
        } finally {
            for (INDArray a : refOut) {
                if (a != null) a.close();
            }
        }
    }

    @Test
    void modelOptFp8LinearAcceptsDArg0AcrossAllDeclaredOutputDtypes() {
        long[] expectedShape = {2, 4};
        try (INDArray w = Nd4j.ones(DataType.FLOAT8, 4, 16);
             INDArray wScale = Nd4j.scalar(1.0f);
             INDArray xScale = Nd4j.scalar(1.0f)) {
            for (DataType activationType : ACTIVATION_DTYPES) {
                try (INDArray x = makeSignedDyadicActivation(activationType, 16)) {
                    verifyOutputs("modelopt_fp8_linear", x, w, wScale, xScale,
                            expectedShape, ALL_DECLARED_OUTPUTS, false);
                }
            }
        }
    }

    @Test
    void modelOptNvfp4LinearAcceptsDArg0AcrossAllDeclaredOutputDtypes() {
        long[] expectedShape = {2, 4};
        try (INDArray w = Nd4j.ones(DataType.UINT8, 4, 8);
             INDArray blockScales = Nd4j.ones(DataType.FLOAT8, 4, 1);
             INDArray globalScale = Nd4j.scalar(1.0f)) {
            for (DataType activationType : ACTIVATION_DTYPES) {
                try (INDArray x = makeSignedDyadicActivation(activationType, 16)) {
                    verifyOutputs("modelopt_nvfp4_linear", x, w, blockScales, globalScale,
                            expectedShape, ALL_DECLARED_OUTPUTS, false);
                }
            }
        }
    }

    @Test
    void weightOnlyEligibleShapeRoutesDoubleThroughWeightOnlyAndDeclinesIntsAndFp8() {
        long[] expectedShape = {2, 8};
        try (INDArray wFp8 = Nd4j.ones(DataType.FLOAT8, 8, 32);
             INDArray wScale = Nd4j.scalar(1.0f);
             INDArray xScale = Nd4j.scalar(1.0f)) {
            for (DataType activationType : new DataType[] {DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT}) {
                try (INDArray x = makeSignedDyadicActivation(activationType, 32)) {
                    verifyOutputs("modelopt_fp8_linear", x, wFp8, wScale, xScale,
                            expectedShape, WEIGHT_ONLY_ROUTE_TARGETS, true);
                }
            }
        }
        try (INDArray wNvfp4 = Nd4j.ones(DataType.UINT8, 8, 16);
             INDArray blockScales = Nd4j.ones(DataType.FLOAT8, 8, 2);
             INDArray globalScale = Nd4j.scalar(1.0f)) {
            for (DataType activationType : new DataType[] {DataType.FLOAT16, DataType.BFLOAT16}) {
                try (INDArray x = makeSignedDyadicActivation(activationType, 32)) {
                    verifyOutputs("modelopt_nvfp4_linear", x, wNvfp4, blockScales, globalScale,
                            expectedShape, WEIGHT_ONLY_ROUTE_TARGETS, true);
                }
            }
        }
    }
}
