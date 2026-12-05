/*
 *  ******************************************************************************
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

package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.reduce.Mmul;
import org.nd4j.linalg.api.ops.impl.transforms.custom.EqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GreaterThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThan;
import org.nd4j.linalg.api.ops.impl.transforms.custom.LessThanOrEqual;
import org.nd4j.linalg.api.ops.impl.transforms.custom.NotEqualTo;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Rint;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.indexing.conditions.Conditions;

import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Bit-exact parity tests for the StableHLO/PJRT lane additions: the matmul
 * HIGHEST-precision fix, and the ExprOp lane entries mapped/composed onto the
 * TPU engine (ATAN2, RINT, ASINH, ACOSH, ATANH, TRUNC via CompareAndSet's
 * conditionMode). Every case runs the identical graph twice -- once forced
 * onto SLOT_BY_SLOT (native CPU kernels, the parity oracle this backend is
 * mandated to match) and once forced onto TPU (StableHLO/PJRT) -- and asserts
 * the two outputs are IDENTICAL, not merely within an epsilon, plus that the
 * TPU run actually compiled through the StableHLO backend rather than
 * silently falling back to a NativeSlotRegion.
 *
 * <p>The one exception is the declared transcendental class: ATAN2, ASINH,
 * ACOSH and ATANH reach XLA's own elementary-function library (directly, or
 * through the log / sqrt it evaluates), which native's libm cannot reproduce
 * bit for bit. Those four cases are held to the ULP bound declared once for the
 * StableHLO evaluator (TranscendentalUlpBounds.h, ADR-0179) on the output
 * dtype's lattice, with NaN, infinity and signed zero still exact; every other
 * case here has no declared share and stays bit-exact.
 */
@Tag(TagNames.TPU)
public class TpuStableHloBitExactTest {

    // The engine the StableHLO lane registers its tables under (kernelspec::kEngineStableHlo), not "tpu".
    private static final String STABLEHLO_ENGINE = "stablehlo";

    @Test
    public void testMatmulHighestPrecisionIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // x stored as (K=4, M=3); transposeX makes the logical operand x^T = (3,4),
    // matching the untransposed-shape product below. Exercises dot_general's
    // contracting-dim selection on x.
    @Test
    public void testMatmulTransposeXIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(4, 3));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 3);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            SDVariable out = new Mmul(sd, x, y, true, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // y stored as (N=5, K=4); transposeY makes the logical operand y^T = (4,5).
    @Test
    public void testMatmulTransposeYIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(5, 4));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 5, 4);
            SDVariable out = new Mmul(sd, x, y, false, true, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // Both operands transposed relative to storage at once, to catch any
    // cross-term mistake in the xContractDim/yContractDim derivation.
    @Test
    public void testMatmulTransposeXAndYIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(4, 3));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(5, 4));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 4, 3);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 5, 4);
            SDVariable out = new Mmul(sd, x, y, true, true, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // transposeZ folds into matmul.cpp as an operand swap plus flipped transpose
    // flags, not a post-hoc output transpose; output comes out as Z^T, shape (5,3).
    @Test
    public void testMatmulTransposeZIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            SDVariable out = new Mmul(sd, x, y, false, false, true).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // alpha != 1.0 (beta stays 0) is emitted as a post-multiply on the
    // dot_general result; this confirms that multiply doesn't disturb the
    // HIGHEST-precision accumulation already proven exact above.
    @Test
    public void testMatmulAlphaScaledIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            SDVariable out = new Mmul(sd, x, y, 2.5, 0.0, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // rank-3 batched matmul with identical batch dims on both operands,
    // exercising dot_general's batching_dims generalization beyond rank 2.
    @Test
    public void testMatmulBatchedRank3IsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 24, 24, DataType.FLOAT).reshape(2, 3, 4));
        inputs.put("y", Nd4j.linspace(1, 40, 40, DataType.FLOAT).reshape(2, 4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    @Test
    public void testAtan2IsWithinDeclaredBoundOfNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("y", Nd4j.createFromArray(1.0f, -1.0f, 0.5f, -3.25f, 2.0f, 0.0f));
        inputs.put("x", Nd4j.createFromArray(2.0f, 1.0f, -0.5f, 4.0f, -2.0f, -1.0f));
        assertWithinDeclaredBoundOfNative(sd -> {
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 6);
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 6);
            sd.math().atan2("output", y, x);
        }, inputs, "output", "tf_atan2");
    }

    @Test
    public void testAsinhIsWithinDeclaredBoundOfNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(-5.0f, -1.0f, -0.0001f, 0.0f, 0.0001f, 1.0f, 5.0f, 40.0f));
        assertWithinDeclaredBoundOfNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8);
            sd.math().asinh("output", x);
        }, inputs, "output", "asinh");
    }

    @Test
    public void testAcoshIsWithinDeclaredBoundOfNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1.0f, 1.0001f, 1.5f, 2.0f, 5.0f, 40.0f));
        assertWithinDeclaredBoundOfNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 6);
            sd.math().acosh("output", x);
        }, inputs, "output", "acosh");
    }

    @Test
    public void testAtanhIsWithinDeclaredBoundOfNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(-0.99f, -0.5f, -0.0001f, 0.0f, 0.0001f, 0.5f, 0.99f));
        assertWithinDeclaredBoundOfNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 7);
            sd.math().atanh("output", x);
        }, inputs, "output", "atanh");
    }

    @Test
    public void testRintIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.25f, -3.25f));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8);
            SDVariable out = new Rint(sd, x, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // The StableHLO lowering carries a DOUBLE as its 64-bit IEEE pattern in a
    // ui64 tensor (stableHloCarrierType) and computes on it with the exact soft
    // binary64, so a device without FP64 (the TPU profiles) still produces the
    // bits native computes. This test confirms the whole path (lowering,
    // compile, PJRT buffer transfer of the carrier) returns exactly those bits
    // rather than a narrowed result.
    @Test
    public void testDoublePrecisionMatmulIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.DOUBLE).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.DOUBLE).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // MmulHelper's mixed-storage gate is aType!=bType||aType!=cType, not just
    // x vs y: matmulOutputType(FLOAT,DOUBLE) picks the wider type (DOUBLE), so
    // z's dtype already differs from x on its own. mixedGemmComputeType then
    // picks DOUBLE (any operand DOUBLE) as the type both operands convert up
    // to before the dot_general; no narrowing convert is needed afterward
    // since the compute type already equals z's real dtype.
    @Test
    public void testMatmulMixedFloatDoubleIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.DOUBLE).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // HALF x FLOAT: matmulOutputType picks FLOAT (wider of the two floating
    // types), and mixedGemmComputeType also picks FLOAT32 (no DOUBLE
    // involved). Only x needs a convert-up; y is already the compute type.
    @Test
    public void testMatmulMixedHalfFloatIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.HALF).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.HALF, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // Two different integer storage types with neither float nor double:
    // matmulOutputType picks the wider int (INT32) as z's real dtype, but
    // mixedGemmComputeType widens the actual contraction all the way to
    // INT64 (its "every operand integer" branch) regardless of how wide the
    // inputs already are, then narrows back down to INT32 afterward.
    @Test
    public void testMatmulMixedIntWidensToInt64ComputeIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12).reshape(3, 4)
                .castTo(DataType.INT32));
        inputs.put("y", Nd4j.createFromArray(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
                .reshape(4, 5).castTo(DataType.INT16));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.INT32, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.INT16, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // alpha != 1.0 combined with mixed storage: confirms alpha is applied
    // inside the compute type (DOUBLE here), before the convert-down to z's
    // real dtype -- the same order MmulHelper's mmulMxM(alpha, beta) then
    // NDArray::assign uses.
    @Test
    public void testMatmulAlphaScaledMixedDtypeIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.DOUBLE).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 4, 5);
            SDVariable out = new Mmul(sd, x, y, 2.5, 0.0, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // beta != 0 reads the output buffer's own pre-existing content as an
    // extra operand: native computes z_new = alpha*A.B + beta*z_old, with
    // z_old being whatever is currently in the output array. A single
    // output() call starts from a freshly allocated (zero) buffer, so beta's
    // contribution would be trivially zero and the accumulation path would
    // go untested; assertBitExactAgainstNativeAcrossRepeatedExecution() below
    // instead runs the SAME SameDiff instance's output() twice without
    // resetting state, so the second call's beta*z_old genuinely reads the
    // first call's real result -- on both backends, independently.
    @Test
    public void testMatmulAlphaBetaAccumulationIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNativeAcrossRepeatedExecution(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            SDVariable out = new Mmul(sd, x, y, 2.5, 1.5, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // Same alpha/beta accumulation, but x and y also carry different storage
    // types, so the lowering must cast x, y AND the bound beta*C operand up
    // to mixedGemmComputeType before accumulating, then narrow once at the end.
    @Test
    public void testMatmulAlphaBetaAccumulationMixedDtypeIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.DOUBLE).reshape(4, 5));
        assertBitExactAgainstNativeAcrossRepeatedExecution(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, 4, 5);
            SDVariable out = new Mmul(sd, x, y, 2.0, 0.5, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // Same alpha/beta accumulation over the ONNX-broadcast shape (2D x batched
    // rank-3 y): beta*C must apply to the FINAL broadcast-rank output, not to
    // either pre-broadcast operand.
    @Test
    public void testMatmulAlphaBetaAccumulationBroadcastIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 40, 40, DataType.FLOAT).reshape(2, 4, 5));
        assertBitExactAgainstNativeAcrossRepeatedExecution(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 4, 5);
            SDVariable out = new Mmul(sd, x, y, 1.5, 2.0, false, false).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // SERIAL_FMA (matmulSerialElement, matmul.h): per output element,
    // sum = fma(x[k], y[k], sum) in strictly increasing-k order -- a true
    // per-step single-rounded fused multiply-add, not the legacy path's
    // plain multiply-then-accumulate. The StableHLO lowering emulates each
    // fma with an exact f64 product plus a TwoSum/round-to-odd addition,
    // narrowed to f32 exactly once per step via a stablehlo.while loop
    // (the only StableHLO construct with a spec-guaranteed sequential
    // order). Homogeneous FLOAT storage is the simplest reachable case.
    @Test
    public void testMatmulSerialFmaHomogeneousFloatIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            SDVariable out = new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // Homogeneous BFLOAT16 storage: AggregateType<BFLOAT16> (op_types.h) is
    // FLOAT, so the fma chain still accumulates at f32 precision, but the
    // operands are loaded from -- and the final result is narrowed back
    // down to -- BFLOAT16 storage, unlike the FLOAT-storage case above.
    @Test
    public void testMatmulSerialFmaHomogeneousBfloat16IsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.BFLOAT16).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.BFLOAT16).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.BFLOAT16, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.BFLOAT16, 4, 5);
            SDVariable out = new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // The explicit D_ARG output-storage contract (Mmul.java: "FLOAT output
    // accepts independently HALF/BFLOAT16/FLOAT operands... without
    // materializing converted operands"): x and y each carry a different
    // low-precision storage type, both independently promoted to FLOAT32
    // (AccT) before the fma chain, with an explicit FLOAT D_ARG selecting
    // the output storage instead of requiring x/y/z to match.
    @Test
    public void testMatmulSerialFmaMixedHalfBfloat16ToFloatIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.HALF).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.BFLOAT16).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.HALF, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.BFLOAT16, 4, 5);
            SDVariable out = new Mmul(sd, x, y, MMulTranspose.allFalse(), Mmul.Arithmetic.SERIAL_FMA,
                    DataType.FLOAT).outputVariable();
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // matmul.cpp's ONNX-broadcast branch: a 2D x against a batched (rank-3) y
    // pairs x with every batch slice of y. Exercises the explicit
    // broadcast_in_dim lifting x up to rank 3 before the dot_general.
    @Test
    public void testMatmulBroadcastTwoDTimesBatchedRank3IsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 40, 40, DataType.FLOAT).reshape(2, 4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // The mirror image: a batched (rank-3) x against a 2D y, so it is y that
    // gets broadcast up to rank 3 this time.
    @Test
    public void testMatmulBroadcastBatchedRank3TimesTwoDIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 24, 24, DataType.FLOAT).reshape(2, 3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // Same ONNX-broadcast contract at rank 4, with two leading batch dims
    // instead of one, to confirm the batching_dims list generalizes past a
    // single batch axis.
    @Test
    public void testMatmulBroadcastTwoDTimesBatchedRank4IsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 12, 12, DataType.FLOAT).reshape(3, 4));
        inputs.put("y", Nd4j.linspace(1, 80, 80, DataType.FLOAT).reshape(2, 2, 4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 2, 2, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // The rank-4 mirror image: a batched (rank-4) x against a 2D y.
    @Test
    public void testMatmulBroadcastBatchedRank4TimesTwoDIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.linspace(1, 48, 48, DataType.FLOAT).reshape(2, 2, 3, 4));
        inputs.put("y", Nd4j.linspace(1, 20, 20, DataType.FLOAT).reshape(4, 5));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 2, 3, 4);
            SDVariable y = sd.placeHolder("y", DataType.FLOAT, 4, 5);
            sd.mmul("output", x, y);
        }, inputs, "output");
    }

    // Exercises ExprOp::TRUNC via KernelSpecOpTable's conditionMode, the only
    // path that reaches the TPU lane's composed TRUNC: CompareAndSet reads its
    // mode scalar param as a truncated-to-int float, same as every other
    // mode-table op (CompareAndSetTransform, MatchCondition, MatchConditionBool).
    @Test
    public void testCompareAndSetTruncComposeIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("update", Nd4j.createFromArray(-3.0f, -1.0f, 0.0f, 1.0f, 3.0f, 5.0f));
        assertBitExactAgainstNative(sd -> {
            SDVariable update = sd.placeHolder("update", DataType.FLOAT, 6);
            SDVariable out = sd.replaceWhere(update, 99.0, Conditions.lessThan(0.0));
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // SCAN family: cumsum maps to KernelCategory::SCAN (KernelSpecOpTable.cpp,
    // the "cumsum" categoryRow), admitted on StableHloLane through
    // ScanStageHooks.h's tensorized carried-region path (StableHloLane
    // declares TensorizedCarriedRegionProvider, so
    // carried::HasTensorizedCarriedRegion<StableHloLane>::value is true) --
    // a whole-tensor Hillis-Steele fold through the shared ADD ScanProgram
    // combine graph, not the streamed per-row path. Plain inclusive,
    // forward, single axis.
    @Test
    public void testCumSumInclusiveIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f).reshape(2, 3));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable out = sd.cumsum(x, false, false, 1);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // Exclusive + reverse exercises the fold's pad-direction/identity-seed
    // combination together: tensorized::emit's reverseAxis + padAxis must
    // compose correctly with the ADD monoid's identity (0), not just the
    // plain inclusive forward case above.
    @Test
    public void testCumSumExclusiveReverseIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f).reshape(2, 3));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable out = sd.cumsum(x, true, true, 1);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // MUL monoid: the same tensorized fold, a different ScanProgram and
    // identity (1 instead of 0) -- confirms the dispatch isn't hardcoded to
    // ADD's identity/program.
    @Test
    public void testCumProdInclusiveIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1.0f, 2.0f, 3.0f, 2.0f, 1.0f, 2.0f).reshape(2, 3));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, 2, 3);
            SDVariable out = sd.cumprod(x, false, false, 1);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // The dispatch task asked for an integer "cummax" row. ScanContract.h's
    // ScanMonoid only defines ADD/MUL/AFFINE (grepping kernelspec for
    // CumMax/MAX turns up nothing), so there is no scan program a cummax
    // could lower through -- it is not part of the SCAN token this lane
    // dispatches at all. This substitutes an integer-dtype ADD cumsum
    // (cumsum.cpp/KernelSpecOpTable.cpp's "cumsum" row explicitly allows
    // KDT_FLOAT_TYPES | KDT_INTEGER_TYPES), the nearest real coverage to
    // what was asked for: the same tensorized fold at an INT32 compute type.
    @Test
    public void testCumSumIntegerIsBitExactWithNative() throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", Nd4j.createFromArray(1, 2, 3, 4, 5, 6).reshape(2, 3));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.INT32, 2, 3);
            SDVariable out = sd.cumsum(x, false, false, 1);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // ── DOUBLE rows over the host self-check corpus (DeviceTypeLegalization.cpp's buildSoftCorpus) ──────────
    // emitCompare, emitUnary, emitBinary and the ConversionLane route a DOUBLE to the exact soft binary64 over
    // its ui64 pattern; the compare arm is what keeps CMP_*/MIN/MAX and every composition built on them (a relu
    // clamp) off the raw FLOAT compare_type over the ui64 carrier. The operand values are the corpus the host
    // self-check proved its reference on, exported through the catalog report, so these rows and the self-check
    // cannot drift apart: edge values (+-0, +-1, +-2, +-0.5, +-infinity, quiet and signaling NaNs, subnormals,
    // largest finite, ties) and pseudo-random patterns of every kind.

    private static final String PARITY_CORPUS_PREFIX = "DEVICE_PARITY_CORPUS kind=values words=";

    private static String cachedCatalogReport;

    /**
     * The full catalog report, once per class: the DEVICE_PARITY_CORPUS rows belong to its DEVICE_TYPE_LEGALIZATION
     * section, which the registration report (registration issues alone) does not carry.
     */
    private static synchronized String catalogReport() {
        // DEVICE_PARITY_CORPUS is part of the device-type legalization section, which has its own entry.
        if (cachedCatalogReport == null) cachedCatalogReport = Nd4j.getNativeOps().kernelSpecDeviceTypeLegalizationReport();
        return cachedCatalogReport;
    }

    /** The host self-check's binary64 corpus, from the catalog report's DEVICE_PARITY_CORPUS export. */
    private static double[] deviceParityCorpus() {
        for (String line : catalogReport().split("\n")) {
            if (!line.startsWith(PARITY_CORPUS_PREFIX)) continue;
            String[] words = line.substring(PARITY_CORPUS_PREFIX.length()).trim().split(",");
            double[] values = new double[words.length];
            for (int i = 0; i < words.length; i++) {
                // DeviceTypeLegalization.cpp's hexWord writes "0x%016llx": the radix-16 parse takes the digits after it.
                String word = words[i].trim();
                if (word.startsWith("0x") || word.startsWith("0X")) word = word.substring(2);
                values[i] = Double.longBitsToDouble(Long.parseUnsignedLong(word, 16));
            }
            return values;
        }
        throw new IllegalStateException("the catalog report carries no " + PARITY_CORPUS_PREFIX.trim()
                + " row: the host self-check corpus export is missing");
    }

    /** The corpus rotated by {@code offset}: pairwise cases over the same values without a second corpus. */
    private static INDArray corpusColumn(double[] corpus, int offset) {
        double[] rotated = new double[corpus.length];
        for (int i = 0; i < corpus.length; i++) rotated[i] = corpus[(i + offset) % corpus.length];
        return Nd4j.createFromArray(rotated);
    }

    private void assertDoubleRowBitExact(String label, double[] corpus, int xOffset, int yOffset,
                                         BiFunction<SameDiff, SDVariable[], SDVariable> build) throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", corpusColumn(corpus, xOffset));
        inputs.put("y", corpusColumn(corpus, yOffset));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, corpus.length);
            SDVariable y = sd.placeHolder("y", DataType.DOUBLE, corpus.length);
            SDVariable out = build.apply(sd, new SDVariable[] {x, y});
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    private interface DoubleUnaryBuilder {
        SDVariable build(SameDiff sd, SDVariable x);
    }

    private void assertDoubleUnaryRowBitExact(String label, double[] corpus, DoubleUnaryBuilder build)
            throws Exception {
        Map<String, INDArray> inputs = new HashMap<>();
        inputs.put("x", corpusColumn(corpus, 0));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.DOUBLE, corpus.length);
            SDVariable out = build.build(sd, x);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    // The six ordered comparisons: false on NaN except NE (IEEE compareQuietNotEqual), signed through the
    // pattern's sign bit, so +-0 compare equal and a subnormal orders below the smallest normal.
    @Test
    public void testDoubleCompareIsBitExactWithNativeOverTheHostCorpus() throws Exception {
        double[] corpus = deviceParityCorpus();
        Map<String, BinaryComparisonBuilder> comparisons = new LinkedHashMap<>();
        comparisons.put("CMP_LT", (sd, x, y) -> new LessThan(sd, x, y).outputVariable());
        comparisons.put("CMP_LE", (sd, x, y) -> new LessThanOrEqual(sd, x, y).outputVariable());
        comparisons.put("CMP_GT", (sd, x, y) -> new GreaterThan(sd, x, y).outputVariable());
        comparisons.put("CMP_GE", (sd, x, y) -> new GreaterThanOrEqual(sd, x, y).outputVariable());
        comparisons.put("CMP_EQ", (sd, x, y) -> new EqualTo(sd, x, y).outputVariable());
        comparisons.put("CMP_NE", (sd, x, y) -> new NotEqualTo(sd, x, y).outputVariable());
        for (Map.Entry<String, BinaryComparisonBuilder> comparison : comparisons.entrySet()) {
            for (int[] offsets : new int[][] {{0, 1}, {0, 0}, {1, 0}}) {
                assertDoubleRowBitExact(comparison.getKey() + " " + offsets[0] + "/" + offsets[1], corpus,
                        offsets[0], offsets[1],
                        (sd, xy) -> comparison.getValue().build(sd, xy[0], xy[1]));
            }
        }
    }

    // MIN and MAX compose over the compare (composeMinTernary/composeMaxTernary), and a relu clamp is the
    // maximum against zero: the compare arm's exactness decides all three.
    @Test
    public void testDoubleMinMaxClampIsBitExactWithNativeOverTheHostCorpus() throws Exception {
        double[] corpus = deviceParityCorpus();
        for (int[] offsets : new int[][] {{0, 1}, {1, 0}}) {
            assertDoubleRowBitExact("MAX " + offsets[0] + "/" + offsets[1], corpus, offsets[0], offsets[1],
                    (sd, xy) -> sd.math().max("output", xy[0], xy[1]));
            assertDoubleRowBitExact("MIN " + offsets[0] + "/" + offsets[1], corpus, offsets[0], offsets[1],
                    (sd, xy) -> sd.math().min("output", xy[0], xy[1]));
        }
        assertDoubleUnaryRowBitExact("RELU_CLAMP", corpus, (sd, x) -> sd.nn().relu("output", x, 0.0));
    }

    // The exact soft division and square root: every quotient (a zero divisor gives the signed infinity, 0/0
    // the quiet NaN) and every root (a negative operand the quiet NaN, -0 the signed zero) native computes.
    @Test
    public void testDoubleDivSqrtIsBitExactWithNativeOverTheHostCorpus() throws Exception {
        double[] corpus = deviceParityCorpus();
        for (int[] offsets : new int[][] {{0, 1}, {1, 0}, {0, 0}}) {
            assertDoubleRowBitExact("DIV " + offsets[0] + "/" + offsets[1], corpus, offsets[0], offsets[1],
                    (sd, xy) -> xy[0].div("output", xy[1]));
        }
        assertDoubleUnaryRowBitExact("SQRT", corpus, (sd, x) -> sd.math().sqrt("output", x));
    }

    // The conversions: DOUBLE -> FLOAT narrows once per element (round-to-nearest-even, the overflow
    // infinities, the quiet NaN), FLOAT -> DOUBLE widens exactly; the soft path is the central composition
    // native itself performs.
    @Test
    public void testDoubleConvertIsBitExactWithNativeOverTheHostCorpus() throws Exception {
        double[] corpus = deviceParityCorpus();
        assertDoubleUnaryRowBitExact("CONVERT_DOUBLE_TO_FLOAT", corpus, (sd, x) -> x.castTo(DataType.FLOAT));
        assertDoubleUnaryRowBitExact("CONVERT_DOUBLE_TO_HALF", corpus, (sd, x) -> x.castTo(DataType.HALF));
        Map<String, INDArray> inputs = new HashMap<>();
        float[] narrowed = new float[corpus.length];
        for (int i = 0; i < corpus.length; i++) narrowed[i] = (float) corpus[i];
        inputs.put("x", Nd4j.createFromArray(narrowed));
        assertBitExactAgainstNative(sd -> {
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, corpus.length);
            SDVariable out = x.castTo(DataType.DOUBLE);
            sd.updateVariableNameAndReference(out, "output");
        }, inputs, "output");
    }

    private interface BinaryComparisonBuilder {
        SDVariable build(SameDiff sd, SDVariable x, SDVariable y);
    }

    private void assertBitExactAgainstNative(Consumer<SameDiff> graphBuilder, Map<String, INDArray> inputs,
                                              String outputName) throws Exception {
        assertAgainstNative(graphBuilder, inputs, outputName, null);
    }

    // The StableHLO lane evaluates a transcendental with XLA's own elementary-function library, so a case
    // whose row depends on one is held to the ULP bound declared once for that evaluator
    // (TranscendentalUlpBounds.h, read through KernelCatalogComparison): parity is bit-exact except for that
    // declared bound. A row with no declared share stays bit-exact, as does every other case here.
    private void assertWithinDeclaredBoundOfNative(Consumer<SameDiff> graphBuilder, Map<String, INDArray> inputs,
                                                    String outputName, String row) throws Exception {
        assertAgainstNative(graphBuilder, inputs, outputName, row);
    }

    // row == null: bit-exact. Otherwise the KernelSpec row (name or alias) the output is produced by: the
    // declared bound of that row on the StableHLO engine when it has one, bit-exact when it has none.
    private void assertAgainstNative(Consumer<SameDiff> graphBuilder, Map<String, INDArray> inputs,
                                     String outputName, String row) throws Exception {
        assumeTpuBackend();

        SameDiff nativeGraph = SameDiff.create();
        graphBuilder.accept(nativeGraph);
        nativeGraph.setOutputs(outputName);
        nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        INDArray expected = nativeGraph.output(inputs, outputName).get(outputName);
        assertNotNull(expected, "native SLOT_BY_SLOT oracle produced no output");

        SameDiff tpuGraph = SameDiff.create();
        graphBuilder.accept(tpuGraph);
        tpuGraph.setOutputs(outputName);
        tpuGraph.setGraphExecutionMode(GraphExecutionMode.TPU);
        INDArray actual = tpuGraph.output(inputs, outputName).get(outputName);
        assertNotNull(actual, "TPU/StableHLO run produced no output");

        assertTrue(DspPlanAssertions.getSegmentCompiledBackend(tpuGraph, 0).contains("TPU"),
                "segment was not compiled by the TPU/StableHLO backend -- it silently fell back");
        if (row != null && KernelCatalogComparison.assertWithinDeclaredEngineBound(STABLEHLO_ENGINE,
                Collections.singletonList(row), "StableHLO vs native SLOT_BY_SLOT " + row, expected, actual)) {
            return;
        }
        KernelCatalogComparison.assertBitExact("StableHLO output is not bit-exact with native SLOT_BY_SLOT",
                expected, actual);
    }

    // Runs the SAME SameDiff instance's output() call twice, with no state
    // reset in between, so the second call's matmul beta term reads back
    // whatever the first call actually wrote into the output buffer -- on
    // both backends, independently, each against its own instance/buffer.
    // This is what a beta != 0 test needs: a single output() call always
    // starts from a freshly allocated (zero) array (ADR-0131), which would
    // make beta's contribution trivially zero.
    private void assertBitExactAgainstNativeAcrossRepeatedExecution(Consumer<SameDiff> graphBuilder,
                                                                      Map<String, INDArray> inputs,
                                                                      String outputName) throws Exception {
        assumeTpuBackend();

        SameDiff nativeGraph = SameDiff.create();
        graphBuilder.accept(nativeGraph);
        nativeGraph.setOutputs(outputName);
        nativeGraph.setGraphExecutionMode(GraphExecutionMode.SLOT_BY_SLOT);
        nativeGraph.output(inputs, outputName);
        INDArray expected = nativeGraph.output(inputs, outputName).get(outputName);
        assertNotNull(expected, "native SLOT_BY_SLOT oracle produced no output");

        SameDiff tpuGraph = SameDiff.create();
        graphBuilder.accept(tpuGraph);
        tpuGraph.setOutputs(outputName);
        tpuGraph.setGraphExecutionMode(GraphExecutionMode.TPU);
        tpuGraph.output(inputs, outputName);
        INDArray actual = tpuGraph.output(inputs, outputName).get(outputName);
        assertNotNull(actual, "TPU/StableHLO run produced no output");

        assertTrue(DspPlanAssertions.getSegmentCompiledBackend(tpuGraph, 0).contains("TPU"),
                "segment was not compiled by the TPU/StableHLO backend -- it silently fell back");
        KernelCatalogComparison.assertBitExact(
                "StableHLO output is not bit-exact with native SLOT_BY_SLOT across repeated execution", expected,
                actual);
    }

    private void assumeTpuBackend() {
        Nd4jBackend backend = RegisteredBackends.require("org.nd4j.linalg.jtpu.JTpuBackend",
                "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu");
        assumeTrue(backend.canRun(), "No addressable TPU PJRT device is available");
    }
}
