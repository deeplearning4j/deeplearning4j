/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.vlm.model.loading;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression test for the exception path of
 * {@link SameDiffOptimizationCache#optimizeWithCache(SameDiff, File, boolean)}. Per its javadoc,
 * when {@code GraphOptimizer.optimize} throws instead of returning a distinct graph, the
 * superseded input graph must still be released (closed, with its weight buffers freed) and the
 * original exception must propagate unchanged.
 */
public class SameDiffOptimizationCacheExceptionPathTest {

    @Test
    public void supersededGraphIsReleasedWhenOptimizeThrows() {
        String previousWeightDtype = System.getProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE);
        try {
            // A dense (non-packed) FP32 weight forced through int4 quantization is a reliable,
            // already-exercised way to make GraphOptimizer.optimize() throw deterministically
            // (see TestOptimizerOutputRedirect#testQuantizationOptRejectsDenseInt4Weights).
            System.setProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE, "int4");

            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 32);
            SDVariable w = sd.var("w", Nd4j.rand(DataType.FLOAT, 32, 64));
            sd.mmul("result", x, w);
            sd.setOutputs("result");

            // Simulate the poisoned state production weights are normally left in (model loading
            // marks weight buffers constant / non-closeable), so this exercises the same
            // unpoison-then-free path that a real model load relies on, not a plain close().
            INDArray weightArray = sd.getVariablesArrays().getArray("w");
            assertNotNull(weightArray);
            weightArray.data().setConstant(true);
            weightArray.setCloseable(false);
            assertFalse(weightArray.wasClosed());

            File sourceFile = new File("optimize-with-cache-exception-path-test.onnx");
            IllegalStateException failure = assertThrows(IllegalStateException.class,
                    () -> SameDiffOptimizationCache.optimizeWithCache(sd, sourceFile, true));
            assertTrue(failure.getMessage() != null
                            && failure.getMessage().contains("format-aware packed-weight importer"),
                    "unexpected optimizer failure message: " + failure.getMessage());

            // The documented contract: even though optimize() threw instead of returning a
            // distinct graph, the superseded sd is still released on the way out.
            assertTrue(weightArray.wasClosed(),
                    "superseded graph's weight array must be released on the optimize() exception path");
        } finally {
            if (previousWeightDtype == null) {
                System.clearProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE);
            } else {
                System.setProperty(ND4JSystemProperties.OPTIMIZER_WEIGHT_DTYPE, previousWeightDtype);
            }
        }
    }
}
