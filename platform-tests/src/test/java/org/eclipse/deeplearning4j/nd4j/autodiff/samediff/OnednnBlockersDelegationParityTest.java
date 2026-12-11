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

import org.eclipse.deeplearning4j.nd4j.linalg.mixed.HelperEngineTiming;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.BitCast;
import org.nd4j.linalg.api.ops.custom.LinearCopy;
import org.nd4j.linalg.api.ops.impl.loss.bp.DistillationKLLossBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttention;
import org.nd4j.linalg.api.ops.impl.transforms.custom.MultiHeadDotProductAttentionBp;
import org.nd4j.linalg.api.ops.impl.transforms.custom.OnnxMultiHeadAttention;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.Map;
import java.util.function.Supplier;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Parity coverage for the onednn-blockers fixes (continuation of onednn-rows's three named
 * blockers):
 * <ul>
 *     <li>{@code bitcast}/{@code linear_copy} (LayoutContract.cpp / RowDispatchSelect.cpp): the
 *     registration census's {@code MaterializedPlan} used to leave every non-value-known slot's
 *     array {@code nullptr}, so {@code describeLayoutBufferCopy}'s raw-byte LAYOUT describer
 *     declined every probed row. The fix materializes a real buffer-backed {@code NDArray} for
 *     every slot. This is a DSP (lane-level) classification fix, so the parity check here runs
 *     each op inside a real {@code GraphExecutionMode.AUTO} compiled plan, replayed 3 times, and
 *     compares against a plain eager call -- the same methodology
 *     {@link DspReduceSqueezeCompositionParityTest} uses for its own reduction.</li>
 *     <li>{@code multi_head_dot_product_attention}/{@code _bp}, {@code onnx_multi_head_attention}
 *     and {@code distillation_kl_loss_grad}: each is several ops (projection matmuls, an SDPA
 *     step and an output projection; or a chain of softmax/subtract/multiply/reduce_sum
 *     primitives), not one oneDNN op, so delegation has no row for any of them (ADR-0184: a
 *     delegation row is an op a vendor implements plus the translation of the op call to that
 *     vendor op). Their native bodies run each inner op through ordinary declarable dispatch,
 *     where a vendor helper serves the inner op on its own merits. These are ENGINE-level
 *     (PlatformHelper) checks: each op runs once with helpers off (native) and once with
 *     helpers on, asserting through op timing ({@link HelperEngineTiming#helperRanOn}) that no
 *     oneDNN helper replaced the op's own body, and comparing the two outputs.</li>
 * </ul>
 *
 * <p><b>Run:</b>
 * <pre>
 *   cd platform-tests &amp;&amp; mvn test \
 *       -Dtest=OnednnBlockersDelegationParityTest \
 *       -Dbackend.artifactId=nd4j-native \
 *       2&gt;&amp;1 | tee /tmp/onednn-blockers-delegation-parity.log
 * </pre>
 */
@Isolated("Toggles the process-wide helper switch, op timing and the DSP AUTO execution mode")
public class OnednnBlockersDelegationParityTest {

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

    @Test
    @Tag("dsp")
    @DisplayName("bitcast inside a DSP AUTO plan matches an eager native bitcast, 3 replays")
    void bitcastInsideDspAutoPlanMatchesEagerReference() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        long[] shape = {2, 3, 4};
        INDArray xData = Nd4j.rand(DataType.FLOAT, shape);
        try {
            INDArray reference = Nd4j.exec(new BitCast(xData.dup(), DataType.INT32))[0].dup();
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            new BitCast(sd, x, DataType.INT32).outputVariables()[0].rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int step = 0; step < 3; step++) {
                INDArray actual = sd.output(Collections.singletonMap("x", xData), "out").get("out");
                KernelCatalogComparison.assertBitExact("step=" + step + ": bitcast inside a DSP AUTO plan must match the eager reference, got "
                                + actual + " != " + reference, reference.castTo(DataType.DOUBLE), actual.castTo(DataType.DOUBLE));
            }
        } finally {
            xData.close();
        }
    }

    @Test
    @Tag("dsp")
    @DisplayName("linear_copy inside a DSP AUTO plan matches an eager native linear_copy, 3 replays")
    void linearCopyInsideDspAutoPlanMatchesEagerReference() {
        System.setProperty(ND4JSystemProperties.DYNAMIC_SHAPE_PLAN_ENABLED, "true");
        InferenceSession.setDynamicShapePlanEnabled(true);
        long[] shape = {2, 3, 4};
        INDArray xData = Nd4j.rand(DataType.FLOAT, shape);
        INDArray shapeData = Nd4j.createFromArray(2, 3, 4);
        try {
            INDArray reference = Nd4j.exec(new LinearCopy(xData.dup(), shapeData.dup()))[0].dup();
            SameDiff sd = SameDiff.create();
            SDVariable x = sd.placeHolder("x", DataType.FLOAT, shape);
            SDVariable shapeVar = sd.constant("shape", shapeData);
            new LinearCopy(sd, x, shapeVar).outputVariables()[0].rename("out");
            sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
            for (int step = 0; step < 3; step++) {
                INDArray actual = sd.output(Collections.singletonMap("x", xData), "out").get("out");
                KernelCatalogComparison.assertBitExact("step=" + step + ": linear_copy inside a DSP AUTO plan must match the eager reference, got "
                                + actual + " != " + reference, reference.castTo(DataType.DOUBLE), actual.castTo(DataType.DOUBLE));
            }
        } finally {
            xData.close();
        }
    }

    /**
     * Every floating storage the composite ops declare (ALL_FLOATS). The op's own body is native in each of them,
     * and an inner op (matmul, softmax, ...) is served by a vendor helper or runs native depending on this host's
     * mappings for that storage, so the helpers-on run must match native in every storage.
     */
    static Stream<DataType> floatingStorages() {
        return Stream.of(DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16);
    }

    /** No oneDNN helper replaces a composite op's own body: it is several ops, so it has no delegation row. */
    private static void assertNotDelegated(boolean ranOnOneDnn, DataType dtype, String op) {
        assertFalse(ranOnOneDnn, "a oneDNN helper replaced " + op + "'s own body at " + dtype
                + ", but no vendor implements it as one op (ADR-0184)");
    }

    private static void assertParity(INDArray expected, INDArray actual, DataType dtype, boolean ran, String what) {
        assertTrue(expected.dataType() == actual.dataType(),
                what + ": delegated dtype " + actual.dataType() + " != native dtype " + expected.dataType());
        if (!ran && dtype == DataType.FLOAT) {
            // Composite op itself was not delegated; inner matmul/softmax helpers can differ by <= 1e-5 from helpers-off.
            assertTrue(expected.equalsWithEps(actual, 1e-5),
                    what + " (" + dtype + ", helper ran=" + ran + "): delegated " + actual + " != native " + expected);
            return;
        }
        KernelCatalogComparison.assertBitExact(what + " (" + dtype + ", helper ran=" + ran + "): delegated " + actual + " != native " + expected, expected.castTo(DataType.DOUBLE), actual.castTo(DataType.DOUBLE));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingStorages")
    @DisplayName("multi_head_dot_product_attention: no oneDNN row (projections + SDPA + output projection is "
            + "not one op); the helpers-on result matches native")
    void multiHeadDotProductAttentionForwardIsNotDelegatedAndMatchesNative(DataType dtype) {
        INDArray queries = Nd4j.rand(dtype, 1, 4, 3);
        INDArray keys = Nd4j.rand(dtype, 1, 4, 5);
        INDArray values = Nd4j.rand(dtype, 1, 4, 5);
        INDArray wq = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wk = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wv = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wo = Nd4j.rand(dtype, 8, 6);

        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new MultiHeadDotProductAttention(
                queries.dup(), keys.dup(), values.dup(), wq.dup(), wk.dup(), wv.dup(), wo.dup(), null, false))[0]);

        INDArray[] delegatedOut = new INDArray[1];
        boolean ran = HelperEngineTiming.helperRanOn("multi_head_dot_product_attention", HelperEngineTiming.ONEDNN,
                () -> delegatedOut[0] = withHelpers(true, () -> Nd4j.exec(new MultiHeadDotProductAttention(
                        queries.dup(), keys.dup(), values.dup(), wq.dup(), wk.dup(), wv.dup(), wo.dup(), null,
                        false))[0]));

        assertNotDelegated(ran, dtype, "multi_head_dot_product_attention");
        assertParity(nativeOut, delegatedOut[0], dtype, ran, "multi_head_dot_product_attention");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingStorages")
    @DisplayName("multi_head_dot_product_attention_bp: no oneDNN row; the helpers-on result matches native for "
            + "all 7 gradient outputs")
    void multiHeadDotProductAttentionBackwardIsNotDelegatedAndMatchesNative(DataType dtype) {
        INDArray queries = Nd4j.rand(dtype, 1, 4, 3);
        INDArray keys = Nd4j.rand(dtype, 1, 4, 5);
        INDArray values = Nd4j.rand(dtype, 1, 4, 5);
        INDArray wq = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wk = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wv = Nd4j.rand(dtype, 2, 4, 4);
        INDArray wo = Nd4j.rand(dtype, 8, 6);
        INDArray eps = Nd4j.rand(dtype, 1, 6, 3);

        INDArray[] nativeOut = withHelpers(false, () -> runBackward(queries, keys, values, wq, wk, wv, wo, eps));

        INDArray[][] delegatedOut = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("multi_head_dot_product_attention_bp", HelperEngineTiming.ONEDNN,
                () -> delegatedOut[0] = withHelpers(true,
                        () -> runBackward(queries, keys, values, wq, wk, wv, wo, eps)));

        assertNotDelegated(ran, dtype, "multi_head_dot_product_attention_bp");
        String[] names = {"dQ", "dK", "dV", "dWq", "dWk", "dWv", "dWo"};
        for (int i = 0; i < names.length; i++)
            assertParity(nativeOut[i], delegatedOut[0][i], dtype, ran, names[i]);
    }

    private static INDArray[] runBackward(INDArray queries, INDArray keys, INDArray values, INDArray wq,
                                          INDArray wk, INDArray wv, INDArray wo, INDArray eps) {
        SameDiff sd = SameDiff.create();
        SDVariable q = sd.var("queries", queries.dup());
        SDVariable k = sd.var("keys", keys.dup());
        SDVariable v = sd.var("values", values.dup());
        SDVariable wqVar = sd.var("wq", wq.dup());
        SDVariable wkVar = sd.var("wk", wk.dup());
        SDVariable wvVar = sd.var("wv", wv.dup());
        SDVariable woVar = sd.var("wo", wo.dup());
        SDVariable epsVar = sd.var("eps", eps.dup());
        SDVariable[] outs = new MultiHeadDotProductAttentionBp(sd, q, k, v, wqVar, wkVar, wvVar, woVar, epsVar, null,
                false).outputVariables();
        String[] names = {"dQ", "dK", "dV", "dWq", "dWk", "dWv", "dWo"};
        for (int i = 0; i < names.length; i++) outs[i].rename(names[i]);
        Map<String, INDArray> result = sd.output(Collections.emptyMap(), names);
        INDArray[] out = new INDArray[names.length];
        for (int i = 0; i < names.length; i++) out[i] = result.get(names[i]);
        return out;
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingStorages")
    @DisplayName("onnx_multi_head_attention: no oneDNN row (qk/scale/causal/softmax/pv is not one op); the "
            + "helpers-on result matches native, including present_key/present_value")
    void onnxMultiHeadAttentionIsNotDelegatedAndMatchesNative(DataType dtype) {
        int numHeads = 2;
        INDArray query = Nd4j.rand(dtype, 1, 3, 6);
        INDArray key = Nd4j.rand(dtype, 1, 3, 6);
        INDArray value = Nd4j.rand(dtype, 1, 3, 6);

        INDArray[] nativeOut = withHelpers(false, () -> Nd4j.exec(new OnnxMultiHeadAttention(
                query.dup(), key.dup(), value.dup(), null, null, null, numHeads, 0.0, true)));

        INDArray[][] delegatedOut = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("onnx_multi_head_attention", HelperEngineTiming.ONEDNN,
                () -> delegatedOut[0] = withHelpers(true, () -> Nd4j.exec(new OnnxMultiHeadAttention(
                        query.dup(), key.dup(), value.dup(), null, null, null, numHeads, 0.0, true))));

        assertNotDelegated(ran, dtype, "onnx_multi_head_attention");
        String[] names = {"out", "present_key", "present_value"};
        for (int i = 0; i < names.length; i++)
            assertParity(nativeOut[i], delegatedOut[0][i], dtype, ran, names[i]);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingStorages")
    @DisplayName("distillation_kl_loss_grad: no oneDNN row (softmax/log_softmax/subtract/multiply/reduce_sum is "
            + "not one op); the helpers-on result matches native for both gradient outputs")
    void distillationKlLossGradIsNotDelegatedAndMatchesNative(DataType dtype) {
        INDArray student = Nd4j.rand(dtype, 4, 6);
        INDArray teacher = Nd4j.rand(dtype, 4, 6);

        INDArray[] nativeOut = withHelpers(false, () -> runDistillationKlLossGrad(student, teacher));

        INDArray[][] delegatedOut = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("distillation_kl_loss_grad", HelperEngineTiming.ONEDNN,
                () -> delegatedOut[0] = withHelpers(true, () -> runDistillationKlLossGrad(student, teacher)));

        assertNotDelegated(ran, dtype, "distillation_kl_loss_grad");
        assertParity(nativeOut[0], delegatedOut[0][0], dtype, ran, "dLdStudent");
        assertParity(nativeOut[1], delegatedOut[0][1], dtype, ran, "dLdTeacher");
    }

    /**
     * A masked teacher class (logit -inf) has no mass: native's distillationKlTerm/distillationTeacherGradient
     * select 0 for it whatever its log, so neither the row's KL sum nor any teacher gradient is NaN. Row 0
     * masks one class in the teacher only (lpt = -inf); row 1 masks the same class in both (lpt = lps = -inf,
     * so lpt - lps is NaN); rows 2-3 are unmasked.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("floatingStorages")
    @DisplayName("distillation_kl_loss_grad: a masked teacher class contributes 0, as native, not NaN, and no "
            + "oneDNN helper replaces the op")
    void distillationKlLossGradMaskedTeacherClassMatchesNative(DataType dtype) {
        INDArray student = Nd4j.rand(dtype, 4, 6);
        INDArray teacher = Nd4j.rand(dtype, 4, 6);
        teacher.putScalar(0, 2, Double.NEGATIVE_INFINITY);
        teacher.putScalar(1, 4, Double.NEGATIVE_INFINITY);
        student.putScalar(1, 4, Double.NEGATIVE_INFINITY);

        INDArray[] nativeOut = withHelpers(false, () -> runDistillationKlLossGrad(student, teacher));
        for (int i = 0; i < 2; i++)
            assertTrue(!nativeOut[i].isNaN().any(), "native output " + i + " must hold no NaN for a masked class: "
                    + nativeOut[i]);

        INDArray[][] delegatedOut = new INDArray[1][];
        boolean ran = HelperEngineTiming.helperRanOn("distillation_kl_loss_grad", HelperEngineTiming.ONEDNN,
                () -> delegatedOut[0] = withHelpers(true, () -> runDistillationKlLossGrad(student, teacher)));

        assertNotDelegated(ran, dtype, "distillation_kl_loss_grad");
        assertParity(nativeOut[0], delegatedOut[0][0], dtype, ran, "dLdStudent");
        assertParity(nativeOut[1], delegatedOut[0][1], dtype, ran, "dLdTeacher");
    }

    private static INDArray[] runDistillationKlLossGrad(INDArray student, INDArray teacher) {
        SameDiff sd = SameDiff.create();
        SDVariable studentVar = sd.var("student", student.dup());
        SDVariable teacherVar = sd.var("teacher", teacher.dup());
        SDVariable[] outs = new DistillationKLLossBp(sd, studentVar, teacherVar, 4.0, 0.5).outputVariables();
        outs[0].rename("dLdStudent");
        outs[1].rename("dLdTeacher");
        Map<String, INDArray> result = sd.output(Collections.emptyMap(), "dLdStudent", "dLdTeacher");
        return new INDArray[]{result.get("dLdStudent"), result.get("dLdTeacher")};
    }
}
